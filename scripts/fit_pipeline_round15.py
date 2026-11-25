"""Fit answer-specific models, Train prototypes and calibration-only frozen gates."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
import torch

from scripts.train_pipeline_round15 import auxiliary_path
from src.cinic_confirmation import digest
from src.cross_layer_reliability import cutoff_at_90
from src.evaluate_baselines import write_json
from src.round14_data import read_json, verify_split, array_digest
from src.round14_execution import gpu_settings
from src.round14_pipeline import check_source_files, load_records, load_members, paired_images, source_rows
from src.round14_reliability import METHODS as OLD_METHODS, score_records as old_scores
from src.round15_execution import (ROOT, BASE, SOURCES, TRAINING, FITTING, bindings, start, complete, completed,
                                   save_npz, load_npz)
from src.round15_reliability import (AUXILIARIES, GATES, OUTPUTS, anomaly, calibrate_probe, fit_answer_models,
                                    matrices, prototypes, score_lr, score_answer, random_probe_signal, route, exact_quota_route)
from src.round15_training import build, predict
from src.round15_runtime import Runtime, collect_actual


def model_sources():
    return [ROOT / 'scripts/fit_pipeline_round15.py', ROOT / 'src/round15_reliability.py',
            ROOT / 'src/round15_runtime.py', ROOT / 'src/round15_training.py', ROOT / 'src/round15_metrics.py',
            ROOT / 'src/round15_execution.py', ROOT / 'src/round14_reliability.py',
            ROOT / 'src/round14_pipeline.py', ROOT / 'src/independent_model_reliability.py',
            ROOT / 'src/reliability_features.py', ROOT / 'docs/experiments/round15/plan.md']


def old_records(group, domain):
    folder = FITTING / f'group-{group}'
    name = 'fit-records.npz' if domain == 'fit' else 'calibration-records.npz'
    manifest = read_json(folder / 'manifest.json')
    if digest(folder / name) != manifest[name]:
        raise ValueError('Frozen round14 Fit/development prediction bytes changed.')
    records = load_records(folder / name)
    if records['metadata']['checkpoint_sha256'] != read_json(folder / 'calibration.json')['checkpoint_sha256']:
        raise ValueError('Old raw predictions do not bind the declared member checkpoints.')
    return records, folder / name


def old_answers(records, group):
    folder = FITTING / f'group-{group}'
    calibration = read_json(folder / 'calibration.json')
    bundles = {name: joblib.load(folder / f'{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    for name in bundles:
        if digest(folder / f'{name}.joblib') != read_json(folder / 'manifest.json')[f'{name}.joblib']:
            raise ValueError('Round14 comparator LR changed.')
    scored = old_scores(records, bundles, calibration['call_threshold'])
    names = {'C25-A': 'Current', 'R1-A': 'Original-always', 'R1-B': 'Original-B-always', 'C25-B': 'Current-B'}
    result = {}
    for i, old_name in enumerate(OLD_METHODS):
        name = names.get(old_name, old_name)
        called = scored['called'] if old_name.startswith('C25') else np.ones(scored['called'].shape, bool) if old_name in ('Deep Ensemble', 'R1-A', 'R1-B') else np.zeros(scored['called'].shape, bool)
        result[name] = {'scores': scored['scores'][i], 'error_probabilities': scored['error_probabilities'][i],
                        'predictions': scored['predictions'][i], 'class_probabilities': scored['class_probabilities'][int(old_name == 'Deep Ensemble')],
                        'called': called, 'probe': np.zeros(called.shape, bool)}
    return result


def slice_records(records, rows):
    return {**records, 'ids': records['ids'][rows], 'targets': records['targets'][rows], 'groups': records['groups'][rows],
            'logits': records['logits'][:, :, rows], 'pooled': records['pooled'][:, rows],
            **({name: records[name][..., rows] if name == 'conditional_scores' else records[name][:, rows]
                for name in ('conditional_scores', 'conditional_called') if name in records})}


def load_new_aux(training, group, auxiliary):
    directory = auxiliary_path(training, group, auxiliary)
    summary = completed(directory)
    if summary['epochs'] != 200 or summary['group'] != group or summary['role'] != auxiliary or summary['seed'] != 100 * group + 43:
        raise ValueError('Fitting requires a complete approved auxiliary, not a smoke or historical model.')
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    if digest(directory / 'best.pt') != summary['checkpoint_sha256']:
        raise ValueError('New auxiliary best weights changed before fitting.')
    model = build(summary['architecture']).to('cuda')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False), summary


def fit_group(preparation, training, fitting, group, auxiliaries=AUXILIARIES):
    output = fitting / f'group-{group}'
    old_fit, fit_path = old_records(group, 'fit')
    old_dev, dev_path = old_records(group, 'development')
    with np.load(preparation / 'development-indices.npz', allow_pickle=False) as saved:
        cal_rows = saved['calibration'].copy()
    config = {'kind': 'round15-fitted-group-v1', 'group': group, 'auxiliaries': list(auxiliaries),
              'split_sha256': digest(SOURCES / 'split-manifest.json'),
              'partition_manifest_sha256': digest(preparation / 'partition-manifest.json'),
              'old_fit_predictions_sha256': digest(fit_path), 'old_development_predictions_sha256': digest(dev_path),
              'old_calibration_sha256': digest(FITTING / f'group-{group}/calibration.json'),
              'source_sha256': bindings(model_sources()),
              'new_auxiliary_checkpoints': {name: completed(auxiliary_path(training, group, name))['checkpoint_sha256']
                                            for name in auxiliaries if name != 'original'}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    gpu_settings()
    members, member_summaries, states = load_members(TRAINING, group)
    train_ids = np.asarray(verify_split(read_json(SOURCES / 'split-manifest.json'))['train'], np.int64)
    check_source_files(SOURCES, ['cifar-pixels.npy', 'cifar-origins.npz'])
    pixels = np.load(SOURCES / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False)
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as saved:
        train_targets = saved['targets'][train_ids]
    if not (output / 'train-reference.npz').exists():
        z, h = predict(members['main'], np.ascontiguousarray(pixels[train_ids].transpose(0, 3, 1, 2)), pooled=True)
        bank = prototypes(h, train_targets, train_ids, train_ids)
        save_npz(output / 'train-reference.npz', {'ids': train_ids, 'targets': train_targets, 'logits': z, 'pooled': h,
                 'prototypes': bank['prototypes'], 'class_counts': bank['class_counts']},
                 {'group': group, 'split_sha256': config['split_sha256'], 'source': 'Train only, clean main pooled vectors',
                  'main_checkpoint_sha256': member_summaries['main']['checkpoint_sha256']})
    bank, _ = load_npz(output / 'train-reference.npz')
    proto = bank['prototypes']
    dev_pixels, dev_ids, dev_targets, dev_groups = source_rows(SOURCES, 'cinic-train')
    np.testing.assert_array_equal(dev_ids, old_dev['ids'])
    cal_images = paired_images(dev_pixels[cal_rows], dev_ids[cal_rows])
    from src.round14_pipeline import collect_records, save_records
    from src.round14_reliability import PipelineRuntime
    legacy = read_json(FITTING / f'group-{group}/calibration.json')
    old_bundles = {name: joblib.load(FITTING / f'group-{group}/{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    old_runtime = PipelineRuntime(members, old_bundles, legacy['call_threshold'], legacy['cutoffs'])
    cal = collect_records(old_runtime, cal_images, dev_ids[cal_rows], dev_targets[cal_rows], dev_groups[cal_rows],
                           {'domain': 'round15-calibration', 'group': group,
                            'checkpoint_sha256': {role: row['checkpoint_sha256'] for role, row in member_summaries.items()}})
    save_records(output / 'calibration-original-records.npz', cal)
    cal_answers = old_answers(cal, group)
    cutoffs = {name: cutoff_at_90(answer['scores'][0]) for name, answer in cal_answers.items()}
    risk_gate = {'gate': 'risk', 'risk_threshold': legacy['call_threshold'],
                 'source': 'round14 frozen call threshold; acceptance recalibrated on round15 clean calibration'}
    fitted = {}
    # Decode paired images only when new model predictions are needed.
    fit_images = dev_images = None
    for auxiliary in auxiliaries:
        destination = output / auxiliary
        destination.mkdir(exist_ok=True)
        if auxiliary == 'original':
            fit_aux, dev_aux = old_fit['logits'][1], old_dev['logits'][1]
            cal_aux = cal['logits'][1]
            model = members['aux-A']
            auxiliary_sha = member_summaries['aux-A']['checkpoint_sha256']
        else:
            if fit_images is None:
                p, i, _, _ = source_rows(SOURCES, 'fit')
                np.testing.assert_array_equal(i, old_fit['ids'])
                fit_images = paired_images(p, i)
                p, i, _, _ = source_rows(SOURCES, 'cinic-train')
                np.testing.assert_array_equal(i, old_dev['ids'])
                dev_images = paired_images(p, i)
            model, summary = load_new_aux(training, group, auxiliary)
            fit_aux = np.stack([predict(model, fit_images[v])[0] for v in range(2)])
            dev_aux = np.stack([predict(model, dev_images[v])[0] for v in range(2)])
            cal_aux = np.stack([predict(model, cal_images[v])[0] for v in range(2)])
            auxiliary_sha = summary['checkpoint_sha256']
        save_npz(destination / 'auxiliary-predictions.npz', {'fit_logits': fit_aux, 'development_logits': dev_aux},
                 {'group': group, 'auxiliary': auxiliary, 'checkpoint_sha256': auxiliary_sha,
                  'fit_source_sha256': digest(fit_path), 'development_source_sha256': digest(dev_path)})
        bundles = fit_answer_models(old_fit['logits'][0], fit_aux, old_fit['pooled'], old_fit['targets'], old_fit['ids'], group,
                                    {'main': member_summaries['main']['checkpoint_sha256'], 'auxiliary': auxiliary_sha,
                                     'fit_predictions': digest(fit_path), 'split': config['split_sha256']})
        original_r0 = joblib.load(FITTING / f'group-{group}/R0.joblib')
        for key in ('mean_', 'scale_', 'var_'):
            np.testing.assert_array_equal(getattr(bundles['R0']['scaler'], key), getattr(original_r0['scaler'], key))
        np.testing.assert_array_equal(bundles['R0']['model'].coef_, original_r0['model'].coef_)
        np.testing.assert_array_equal(bundles['R0']['model'].intercept_, original_r0['model'].intercept_)
        for name, bundle in bundles.items():
            joblib.dump(bundle, destination / f'{name}.joblib')
            write_json(destination / f'{name}-parameters.json', {
                **{k: v for k, v in bundle.items() if k not in ('model', 'scaler', 'train_ids')},
                'train_ids': bundle['train_ids'].tolist(), 'coef': bundle['model'].coef_.tolist(),
                'intercept': bundle['model'].intercept_.tolist(), 'scaler_mean': bundle['scaler'].mean_.tolist(),
                'scaler_scale': bundle['scaler'].scale_.tolist(), 'scaler_samples': float(bundle['scaler'].n_samples_seen_)})
        base = matrices(cal['logits'][0], cal_aux, cal['pooled'])[0]
        risk = score_lr(bundles['R0'], base.reshape(-1, 4)).reshape(2, -1)
        signal = np.stack([anomaly(cal['pooled'][v], cal['logits'][0, v].argmax(1), proto) for v in range(2)])
        probe_gate = calibrate_probe(risk, softmax(cal['logits'][0].astype(np.float64), axis=-1).max(-1), signal)
        random_signal = np.stack([random_probe_signal(cal['ids'])] * 2)
        random_gate = calibrate_probe(risk, softmax(cal['logits'][0].astype(np.float64), axis=-1).max(-1), random_signal)
        gates = {'risk': risk_gate, 'probe': probe_gate, 'all': {'gate': 'all'}}
        for gate_name, gate in gates.items():
            for answer_rule in OUTPUTS:
                runtime = Runtime(members['main'], model, bundles, proto, gate, answer_rule, 0.)
                answer = collect_actual(runtime, cal_images, always=gate_name == 'all')
                name = f'{auxiliary}/{gate_name}/{answer_rule}'
                cutoffs[name] = cutoff_at_90(answer['scores'][0])
                save_npz(destination / f'calibration-{gate_name}-{answer_rule}.npz', answer,
                         {'group': group, 'method': name, 'ids_sha256': array_digest(cal['ids']),
                          'actual_conditional_forward': True, 'clean_acceptance_threshold': cutoffs[name]})
                if gate_name == 'probe' and np.any(answer['called'].sum(1) > probe_gate['total_quota']):
                    raise ValueError('Actual calibration main signals differ from the frozen 25% gate budget.')
        gates['random-probe'] = random_gate
        random_forced = route(risk, softmax(cal['logits'][0].astype(np.float64), axis=-1).max(-1), random_signal, random_gate)
        for answer_rule in OUTPUTS:
            random_answer = score_answer(cal['logits'][0], cal_aux, cal['pooled'], bundles, probe_gate,
                                         answer_rule, proto, cal['ids'], forced=random_forced)
            cutoffs[f'{auxiliary}/random-probe/{answer_rule}'] = cutoff_at_90(random_answer['scores'][0])
        cal_msp = softmax(cal['logits'][0].astype(np.float64), axis=-1).max(-1)
        for diagnostic in ('offline-risk', 'offline-probe', 'offline-random-probe'):
            routes = [exact_quota_route(cal['ids'], risk[v], cal_msp[v], signal[v], diagnostic != 'offline-risk',
                                       random=diagnostic == 'offline-random-probe') for v in range(2)]
            forced = np.stack([r[0] for r in routes]), np.stack([r[1] for r in routes])
            for answer_rule in OUTPUTS:
                offline = score_answer(cal['logits'][0], cal_aux, cal['pooled'], bundles, probe_gate,
                                       answer_rule, proto, cal['ids'], forced=forced)
                cutoffs[f'{auxiliary}/{diagnostic}/{answer_rule}'] = cutoff_at_90(offline['scores'][0])
        write_json(destination / 'gates.json', gates)
        fitted[auxiliary] = {'checkpoint_sha256': auxiliary_sha, 'Fit_originals': len(old_fit['ids']),
                             'R0_exactly_matches_frozen_round14': True, 'probe_gate': probe_gate}
        trajectory.add('answer_models_fitted', auxiliary=auxiliary, checkpoint_sha256=auxiliary_sha)
        print({'event': 'group_fitted', 'group': group, 'auxiliary': auxiliary, 'probe_calls': probe_gate['calibration_call_counts']}, flush=True)
        if auxiliary != 'original':
            del model, runtime
            torch.cuda.empty_cache()
    write_json(output / 'cutoffs.json', cutoffs)
    write_json(output / 'raw-records-binding.json', {'fit': fit_path.relative_to(ROOT).as_posix(),
               'development': dev_path.relative_to(ROOT).as_posix(), 'fit_sha256': digest(fit_path),
               'development_sha256': digest(dev_path), 'calibration_rows_sha256': array_digest(cal_rows)})
    for role, model in members.items():
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor.cpu(), states[role][name]):
                raise ValueError('Fitting modified a frozen round14 classifier or BatchNorm state.')
    summary = {'kind': config['kind'], 'group': group, 'auxiliaries': fitted,
               'fit_originals': len(old_fit['ids']), 'calibration_originals': len(cal_rows),
               'prototype_train_originals': len(train_ids), 'selection_labels_used_for_fit': False,
               'final_evaluation_seen': False, 'source_sha256': config['source_sha256'],
               'split_sha256': config['split_sha256'], 'checkpoint_sha256': {role: row['checkpoint_sha256'] for role, row in member_summaries.items()}}
    return complete(output, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--fitting', type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--auxiliaries', nargs='+', choices=AUXILIARIES, default=list(AUXILIARIES))
    args = parser.parse_args()
    for group in args.groups:
        fit_group(args.preparation.resolve(), args.training.resolve(), args.fitting.resolve(), group, args.auxiliaries)
