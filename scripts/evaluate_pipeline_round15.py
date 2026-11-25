"""Complete screening matrix and sealed confirmation using actual auxiliary forwards."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from scripts.fit_pipeline_round15 import old_answers, load_new_aux
from src.cinic_confirmation import digest
from src.cross_layer_reliability import cutoff_at_90
from src.evaluate_baselines import write_json
from src.final_data import CORRUPTIONS, SEVERITIES, corruption_slice, verify_corruption_files, validate_labels
from src.round14_data import read_json, array_digest
from src.round14_execution import gpu_settings
from src.round14_pipeline import (load_members, collect_records, paired_images, save_records, source_rows)
from src.round14_reliability import PipelineRuntime
from src.round15_execution import (ROOT, SOURCES, TRAINING, FITTING, BASE, bindings, start, complete, completed,
                                   load_npz, save_npz)
from src.round15_reliability import (COMBINATIONS, AUXILIARIES, GATES, OUTPUTS, matrices, score_lr, anomaly,
                                    exact_quota_route, score_answer, random_probe_signal, calibrate_probe)
from src.round15_metrics import method_metrics
from src.round15_runtime import Runtime, collect_actual
from src.round15_training import predict


def score_sources():
    return [Path(__file__), ROOT / 'scripts/fit_pipeline_round15.py', ROOT / 'src/round15_runtime.py',
            ROOT / 'src/round15_reliability.py', ROOT / 'src/round15_metrics.py',
            ROOT / 'src/round14_reliability.py', ROOT / 'src/round14_pipeline.py',
            ROOT / 'src/round15_execution.py', ROOT / 'docs/experiments/round15/plan.md']


def domain_images(preparation, domain, new_source=None):
    if domain == 'selection':
        pixels, ids, targets, groups = source_rows(SOURCES, 'cinic-train')
        with np.load(preparation / 'development-indices.npz', allow_pickle=False) as saved:
            rows = saved['selection'].copy()
        return paired_images(pixels[rows], ids[rows]), ids[rows], targets[rows], groups[rows], False
    if domain == 'stl-new':
        source = completed(new_source)
        if not source['source_gate_pass']:
            raise ValueError('New STL source failed; scoring is forbidden before sufficient independent groups.')
        rows = read_json(new_source / 'included.json')
        pixels = np.load(new_source / 'pixels.npy', mmap_mode='r', allow_pickle=False)[[r['pixel_row'] for r in rows]]
        ids = np.asarray([r['original_id'] for r in rows], np.int64)
        targets = np.asarray([r['label'] for r in rows], np.int64)
        groups = np.asarray([r['group_id'] for r in rows], np.int64)
        return paired_images(pixels, ids), ids, targets, groups, False
    if domain in ('cifar-clean', 'cinic-valid', 'stl'):
        pixels, ids, targets, groups = source_rows(SOURCES, domain)
        return paired_images(pixels, ids), ids, targets, groups, False
    _, ids, targets, groups = source_rows(SOURCES, 'cifar-clean')
    pre_sliced, _, _ = verify_corruption_files(ROOT / 'data/cifar10-c')
    validate_labels(np.load(ROOT / 'data/cifar10-c/labels.npy', allow_pickle=False), targets)
    kind, level = domain.rsplit('-', 1)
    filename = f'{domain}.npy' if pre_sliced else f'{kind}.npy'
    pixels = corruption_slice(np.load(ROOT / 'data/cifar10-c' / filename, mmap_mode='r', allow_pickle=False), int(level), pre_sliced)
    view = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32) / 255
    return np.stack((view, view)), ids, targets, groups, True


def export_answer(folder, name, answer, ids, targets, main, auxiliary, cutoff, reference):
    answer = {key: value for key, value in answer.items() if key not in ('pooled', 'main_logits', 'main_risk', 'anomaly')}
    metrics, accepted, curves = method_metrics(ids, targets, answer, cutoff, main, auxiliary, reference)
    save_npz(folder / (name.replace('/', '__') + '-decisions.npz'), {**answer, 'errors': answer['predictions'] != targets,
             'ranked_accepted': accepted, 'ids': ids, 'targets': targets},
             {'method': name, 'samples': len(ids), 'cutoff': cutoff, 'actual_output_labels': True})
    np.savez_compressed(folder / (name.replace('/', '__') + '-risk-coverage.npz'),
                        coverage=np.arange(1, len(ids) + 1) / len(ids), risk=curves)
    return metrics


def evaluate_group(preparation, training, fitting, evaluation, group, domain, auxiliaries=AUXILIARIES,
                   new_source=None, seal=None):
    if domain != 'selection' and seal is None:
        raise ValueError('Final evaluation requires the all-five pre-scoring seal, including the qualified new source.')
    fitted = completed(fitting / f'group-{group}')
    if seal is not None:
        sealed = read_json(seal)
        if (sealed.get('kind') != 'round15-five-group-pre-scoring-seal-v1'
                or set(sealed.get('fitted_groups', {})) != {'1', '2', '3', '4', '5'}
                or not sealed.get('all_model_scaler_cutoff_inclusion_sealed')
                or sealed.get('final_scores_seen') is not False):
            raise ValueError('Final scoring requires the complete declared five-group pre-scoring seal.')
        selected_auxiliary = sealed['recipe'].split('/')[0]
        if domain != 'selection' and list(auxiliaries) != [selected_auxiliary]:
            raise ValueError('Confirmation evaluates only the already selected auxiliary recipe and its fixed controls.')
        if digest(fitting / f'group-{group}/manifest.json') != sealed['fitted_groups'][str(group)]:
            raise ValueError('Fitted weights/LRs/thresholds changed after the five-group pre-scoring seal.')
        if new_source is None or digest(new_source / 'manifest.json') != sealed['new_source_manifest_sha256']:
            raise ValueError('Qualified new-source inclusion must remain bound for every final evaluation domain.')
        if domain == 'stl-new' and digest(new_source / 'manifest.json') != sealed['new_source_manifest_sha256']:
            raise ValueError('New source inclusion changed after all-five sealing.')
    folder = evaluation / domain / f'group-{group}'
    config = {'kind': 'round15-evaluation-group-v1', 'group': group, 'domain': domain,
              'fitted_manifest_sha256': digest(fitting / f'group-{group}/manifest.json'), 'auxiliaries': list(auxiliaries),
              'seal_sha256': digest(seal) if seal else None, 'source_sha256': bindings(score_sources()),
              'new_source_manifest_sha256': digest(new_source / 'manifest.json') if new_source else None}
    if (folder / 'summary.json').exists():
        return completed(folder, config)
    trajectory = start(folder, config)
    images, ids, targets, groups, single_view = domain_images(preparation, domain, new_source)
    gpu_settings()
    members, summaries, states = load_members(TRAINING, group)
    old_calibration = read_json(FITTING / f'group-{group}/calibration.json')
    old_bundles = {name: joblib.load(FITTING / f'group-{group}/{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    old_runtime = PipelineRuntime(members, old_bundles, old_calibration['call_threshold'], old_calibration['cutoffs'])
    records = collect_records(old_runtime, images, ids, targets, groups,
                              {'domain': domain, 'group': group, 'official_corruption_single_view': single_view,
                               'checkpoint_sha256': {role: row['checkpoint_sha256'] for role, row in summaries.items()}})
    save_records(folder / 'original-records.npz', records)
    answers = old_answers(records, group)
    cutoffs = read_json(fitting / f'group-{group}/cutoffs.json')
    reference = answers['Current']
    points = {name: export_answer(folder, name, answer, ids, targets, records['logits'][0],
                                  records['logits'][1], cutoffs[name], reference)
              for name, answer in answers.items()}
    bank, _ = load_npz(fitting / f'group-{group}/train-reference.npz')
    prototype = bank['prototypes']
    for auxiliary in auxiliaries:
        auxiliary_folder = fitting / f'group-{group}' / auxiliary
        bundles = {name: joblib.load(auxiliary_folder / f'{name}.joblib') for name in ('R0', 'main', 'average')}
        gates = read_json(auxiliary_folder / 'gates.json')
        if auxiliary == 'original':
            model, full_logits = members['aux-A'], records['logits'][1]
        else:
            model, loaded_summary = load_new_aux(training, group, auxiliary)
            if loaded_summary['checkpoint_sha256'] != fitted['auxiliaries'][auxiliary]['checkpoint_sha256']:
                raise ValueError('Loaded auxiliary weights differ from the fitted and pre-scoring sealed classifier.')
            full_logits = np.stack([predict(model, images[v])[0] for v in range(2)])
        save_npz(folder / f'{auxiliary}-full-logits.npz', {'logits': full_logits, 'ids': ids},
                 {'auxiliary': auxiliary, 'checkpoint_sha256': fitted['auxiliaries'][auxiliary]['checkpoint_sha256']})
        for gate_name in (*GATES, 'all'):
            for output_rule in OUTPUTS:
                name = f'{auxiliary}/{gate_name}/{output_rule}'
                runtime = Runtime(members['main'], model, bundles, prototype, gates[gate_name], output_rule, cutoffs[name])
                answer = collect_actual(runtime, images, always=gate_name == 'all')
                np.testing.assert_array_equal(answer['main_logits'], records['logits'][0])
                np.testing.assert_array_equal(answer['pooled'], records['pooled'])
                points[name] = export_answer(folder, name, answer, ids, targets, records['logits'][0], full_logits,
                                            cutoffs[name], reference)
                trajectory.add('method_scored', method=name, M=points[name]['M'])
                print({'event': 'method_scored', 'group': group, 'domain': domain, 'method': name,
                       'M': points[name]['M'], 'calls': [points[name][v]['gate']['call_rate'] for v in ('clean', 'augmented')]}, flush=True)
        if domain == 'selection':
            base = matrices(records['logits'][0], full_logits, records['pooled'])[0]
            risk = score_lr(bundles['R0'], base.reshape(-1, 4)).reshape(2, -1)
            msp = __import__('scipy').special.softmax(records['logits'][0].astype(float), axis=-1).max(-1)
            signal = np.stack([anomaly(records['pooled'][v], records['logits'][0, v].argmax(1), prototype) for v in range(2)])
            random_gate = gates['random-probe']
            for diagnostic in ('offline-risk', 'offline-probe', 'offline-random-probe', 'random-probe'):
                if diagnostic == 'random-probe':
                    from src.round15_reliability import route
                    forced = route(risk, msp, np.stack([random_probe_signal(ids)] * 2), random_gate)
                else:
                    routes = [exact_quota_route(ids, risk[v], msp[v], signal[v], diagnostic != 'offline-risk',
                                               random=diagnostic == 'offline-random-probe') for v in range(2)]
                    forced = (np.stack([r[0] for r in routes]), np.stack([r[1] for r in routes]))
                for output_rule in OUTPUTS:
                    name = f'{auxiliary}/{diagnostic}/{output_rule}'
                    answer = score_answer(records['logits'][0], full_logits, records['pooled'], bundles,
                                          gates['probe'], output_rule, prototype, ids, forced=forced)
                    points[name] = export_answer(folder, name, answer, ids, targets, records['logits'][0], full_logits,
                                                cutoffs[name], reference)
                    points[name]['diagnostic_only'] = True
                    points[name]['latency_evidence'] = False
        if auxiliary != 'original':
            del model, runtime
            torch.cuda.empty_cache()
    for role, model in members.items():
        for key, tensor in model.state_dict().items():
            if not torch.equal(tensor.cpu(), states[role][key]):
                raise ValueError('Evaluation changed a frozen classifier or BatchNorm state.')
    write_json(folder / 'metrics.json', points)
    summary = {'kind': config['kind'], 'group': group, 'domain': domain, 'samples': len(ids),
               'metrics': points, 'methods': list(points), 'official_corruption_single_view': single_view,
               'selection_only': domain == 'selection', 'seal_sha256': config['seal_sha256'],
               'fitted_manifest_sha256': config['fitted_manifest_sha256'], 'actual_conditional_forward': True}
    return complete(folder, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('preparation', 'training', 'fitting', 'evaluation'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--domains', nargs='+', default=['selection'])
    parser.add_argument('--auxiliaries', nargs='+', choices=AUXILIARIES, default=list(AUXILIARIES))
    parser.add_argument('--new-source', type=Path)
    parser.add_argument('--seal', type=Path)
    args = parser.parse_args()
    for domain in args.domains:
        for group in args.groups:
            evaluate_group(args.preparation.resolve(), args.training.resolve(), args.fitting.resolve(),
                           args.evaluation.resolve(), group, domain, args.auxiliaries, args.new_source, args.seal)
