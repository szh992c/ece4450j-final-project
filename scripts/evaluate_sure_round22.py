"""Evaluate six frozen round22 models on paired development and historical views."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.cinic_confirmation import digest
from src.cross_layer_reliability import tie_keys
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.round14_execution import gpu_settings
from src.round19_evaluation import evaluation_inputs, predict, classify, ROUND18
from src.round19_statistics import accepted_overlap
from src.round14_data import array_digest
from src.round15_execution import WakeGuard
from src.sure_training import build_sure

SEEDS = (142, 242)
METHODS = ('sure', 'pair', 'pair_asymmetric')
ROOT = Path(__file__).resolve().parents[1]


def bootstrap(records, conditions):
    first = records[SEEDS[0], conditions[0], METHODS[0]][1]
    ids, labels, groups = (first[key] for key in ('ids', 'targets', 'groups'))
    unique, first_index, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first_index]
    np.testing.assert_array_equal(labels, group_labels[inverse])
    rng = np.random.default_rng(20261202)
    weights = np.zeros((2000, len(unique)), dtype=np.int16)
    for label in np.unique(group_labels):
        indices = np.flatnonzero(group_labels == label)
        weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=2000)
    result = np.empty((2000, len(conditions), len(SEEDS), len(METHODS)))
    keys = tie_keys(ids)
    for ci, condition in enumerate(conditions):
        for si, seed in enumerate(SEEDS):
            for mi, method in enumerate(METHODS):
                _, item = records[seed, condition, method]
                for name, value in (('ids', ids), ('targets', labels), ('groups', groups)):
                    np.testing.assert_array_equal(item[name], value)
                order = np.lexsort((keys, item['scores']))
                for start in range(0, 2000, 64):
                    counts = weights[start:start+64, inverse].astype(np.int64)
                    errors, budget = accepted_overlap(counts, order, item['errors'])
                    result[start:start+64, ci, si, mi] = errors / budget
    return result, weights, unique, group_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'outputs/experiments/round22/runs/pilot-20261202')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.run.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Use a fresh evaluation output; preserve failed attempts.')
    checkpoints = {}
    histories = {}
    configs = {}
    for seed in SEEDS:
        for method in METHODS:
            path = root/'training'/method/f'seed-{seed}'
            summary = verify_run(path)
            if summary['seed'] != seed or summary['variant'] != method or summary['epochs'] != 60:
                raise ValueError('Incomplete or mismatched model')
            if digest(path/'best.pt') != summary['checkpoint_sha256']:
                raise ValueError('Checkpoint digest mismatch')
            checkpoints[seed, method] = path
            histories[seed, method] = json.loads((path/'history.json').read_text(encoding='utf-8'))
            configs[seed, method] = json.loads((path/'config.json').read_text(encoding='utf-8'))
        reference = configs[seed, 'sure']
        for method in METHODS[1:]:
            for name in ('train_ids_sha256', 'validation_ids_sha256', 'initial_state_sha256'):
                if configs[seed, method][name] != reference[name]:
                    raise ValueError(f'{method}/{seed} differs in {name}')
            for original, candidate in zip(histories[seed, 'sure'], histories[seed, method], strict=True):
                for name in ('rng_before', 'rng_after', 'first_batch_sha256'):
                    if original['train'][name] != candidate['train'][name]:
                        raise ValueError(f'{method}/{seed} diverged at epoch {candidate["epoch"]}: {name}')
                if original['rng_after_epoch'] != candidate['rng_after_epoch']:
                    raise ValueError(f'{method}/{seed} epoch sampling diverged')
    replay = {}
    reference_sources = configs[142, 'sure']['source_sha256']
    for key, config in configs.items():
        if config['source_sha256'] != reference_sources:
            raise ValueError(f'Training sources differ for {key}.')
    oldroot = ROOT/'outputs/experiments/round17/runs/experiment-20261129/pilot/training'
    for seed in SEEDS:
        for method in ('sure', 'pair'):
            original = oldroot/method/f'seed-{seed}'
            verify_run(original)
            old_state = torch.load(original/'best.pt', map_location='cpu', weights_only=True)
            new_state = torch.load(checkpoints[seed,method]/'best.pt', map_location='cpu', weights_only=True)
            equal = all(torch.equal(value, new_state['model_state_dict'][key])
                        for key, value in old_state['model_state_dict'].items())
            replay[f'{seed}/{method}'] = {'old_checkpoint_sha256': digest(original/'best.pt'),
                                        'old_epoch': old_state['epoch'], 'new_epoch': new_state['epoch'],
                                        'weights_bitwise_equal': bool(equal)}
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    trajectory.add('started')
    gpu_settings()
    inputs, hashes = evaluation_inputs()
    records = {}
    for seed in SEEDS:
        for method in METHODS:
            checkpoint = torch.load(checkpoints[seed, method]/'best.pt', map_location='cpu', weights_only=True)
            model = build_sure().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            folder = output / f'seed-{seed}' / method
            folder.mkdir(parents=True)
            for condition, (pixels, ids, labels, groups) in inputs.items():
                logits, _ = predict(model, pixels, False)
                stats, decision = classify(ids, labels, logits)
                order = np.lexsort((tie_keys(ids), decision['scores']))
                for coverage in (.8, .95):
                    count = int(np.ceil(coverage * len(ids)))
                    stats[f'risk{int(100*coverage)}'] = float(decision['errors'][order[:count]].mean())
                arrays = {'ids': ids, 'targets': labels, 'groups': groups, 'logits': logits, **decision}
                path = folder/f'{condition}.npz'
                np.savez_compressed(path, **arrays)
                with np.load(path, allow_pickle=False) as saved:
                    prediction = saved['logits'].argmax(1)
                    np.testing.assert_array_equal(prediction, saved['prediction'])
                    error = prediction != saved['targets']
                    np.testing.assert_array_equal(error, saved['errors'])
                    np.testing.assert_array_equal(saved['scores'], 1-saved['msp'])
                    keys = tie_keys(ids)
                    independently = sorted(range(len(ids)), key=lambda i: (saved['scores'][i], keys[i]))
                    keep = int(np.ceil(.9*len(ids)))
                    mask = np.zeros(len(ids), dtype=bool)
                    mask[independently[:keep]] = True
                    np.testing.assert_array_equal(mask, saved['accepted'])
                    assert int(error[independently[:keep]].sum()) == stats['accepted_errors']
                    assert stats['risk90'] == int(error[independently[:keep]].sum()) / keep
                    np.testing.assert_array_equal(saved['curve'],
                        np.cumsum(error[independently]) / np.arange(1, len(ids)+1))
                    if error.any() and not error.all():
                        negatives = np.sort(saved['scores'][~error])
                        lower = np.searchsorted(negatives, saved['scores'][error], side='left')
                        upper = np.searchsorted(negatives, saved['scores'][error], side='right')
                        np.testing.assert_allclose(stats['auroc'], (lower+upper).mean()/(2*len(negatives)),
                                                   rtol=0, atol=1e-15)
                    np.testing.assert_allclose(saved['msp'],
                        1 / np.exp(saved['logits'].astype(np.float64) - saved['logits'].max(1, keepdims=True)).sum(1),
                        atol=1e-15, rtol=0)
                    for threshold in (.95, .99):
                        mask = saved['msp'] >= threshold
                        result = stats[f'high_{threshold}']
                        assert int(mask.sum()) == result['H']
                        assert int((mask & error).sum()) == result['E']
                        assert int((mask & error & saved['accepted']).sum()) == result['accepted_high_errors']
                records[seed, condition, method] = stats, arrays
            print(f'Evaluated and audited {method} seed {seed}', flush=True)
            del model
    dev, dev_weights, dev_groups, dev_labels = bootstrap(records, ['validation-clean', 'validation-augmented'])
    history_names = [name for name in inputs if name not in ('validation-clean', 'validation-augmented')]
    history, history_weights, history_groups, history_labels = bootstrap(records, history_names)
    np.savez_compressed(output/'bootstrap.npz', development=dev, history=history,
                        development_conditions=['validation-clean', 'validation-augmented'], history_conditions=history_names,
                        seeds=SEEDS, methods=METHODS, seed=20261202,
                        development_multiplicity=dev_weights, development_group_ids=dev_groups,
                        development_group_labels=dev_labels, history_multiplicity=history_weights,
                        history_group_ids=history_groups, history_group_labels=history_labels)
    rows = {f'{seed}/{condition}/{method}': records[seed, condition, method][0]
            for seed in SEEDS for condition in inputs for method in METHODS}
    write_json(output/'metrics.json', rows)
    delta = dev[:, 1, :, 2] - dev[:, 1, :, 1]
    ci = np.quantile(delta.mean(1), [.025, .975]).tolist()
    ref = [records[s, 'validation-augmented', 'pair'][0] for s in SEEDS]
    base = [records[s, 'validation-augmented', 'sure'][0] for s in SEEDS]
    candidate = [records[s, 'validation-augmented', 'pair_asymmetric'][0] for s in SEEDS]
    risks = np.array([r['risk90'] for r in candidate])
    risk_delta = risks - [r['risk90'] for r in ref]
    clean = {m: np.mean([records[s, 'validation-clean', m][0]['accuracy'] for s in SEEDS]) for m in METHODS}
    def high(rows):
        h = sum(r['high_0.95']['H'] for r in rows)
        e = sum(r['high_0.95']['E'] for r in rows)
        return h, e
    h, e = high(candidate)
    high_ok = all(r['high_0.95']['H'] > 0 for r in candidate)
    for rows_ref in (base, ref):
        h0, e0 = high(rows_ref)
        high_ok = high_ok and h0 > 0 and e <= e0 and e*h0 <= e0*h
    gate = {'risk_vs_pair': bool((risk_delta <= 0).all() and risk_delta.mean() <= -.002),
            'risk_vs_sure': bool((risks <= [r['risk90'] for r in base]).all()),
            'clean_accuracy': bool(all(clean['pair_asymmetric'] - clean[m] >= -.003 for m in ('sure','pair'))),
            'high_confidence': bool(high_ok), 'risk_delta_by_seed': risk_delta.tolist(),
            'mean_delta': float(risk_delta.mean()), 'ci95': ci, 'statistically_uncertain': ci[0] <= 0 <= ci[1]}
    gate['engineering_pass'] = all(gate[k] for k in ('risk_vs_pair','risk_vs_sure','clean_accuracy','high_confidence'))
    write_json(output/'gate.json', gate)
    trajectory.add('evaluated', gate=gate)
    finalize(output, {'kind': 'round22-evaluation', 'pass': gate['engineering_pass'],
                      'gate': gate, 'conditions': list(inputs), 'corruption_hashes': hashes,
                      'sample_manifest_sha256': digest(ROUND18/'sample-ids.json'),
                      'round17_replay': replay,
                      'input_sha256': {name: {key: array_digest(value) for key, value in
                          zip(('pixels', 'ids', 'targets', 'groups'), values)}
                          for name, values in inputs.items()},
                      'checkpoints': {f'{seed}/{method}': digest(path/'summary.json')
                                      for (seed, method), path in checkpoints.items()},
                      'evaluation_source_sha256': {name: digest(ROOT/name) for name in (
                          'scripts/evaluate_sure_round22.py', 'src/round19_evaluation.py',
                          'src/round19_statistics.py', 'src/round17_evaluation.py',
                          'src/cross_layer_reliability.py', 'src/rm_evaluation.py',
                          'src/augmentation.py', 'src/final_data.py')}}, trajectory)
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == '__main__':
    with WakeGuard():
        main()
