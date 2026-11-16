"""Fixed-route quality, calibration and training-gap diagnostics on used data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import torch

from scripts.early_exit_round7_evaluation import diagnose
from scripts.run_early_exit_round8 import (CONFIRMATION, DEVELOPMENT, METHODS, ROOT, accepted90,
    arrays, collect_method, context, read_json)
from scripts.run_reliability_round3 import assert_classifier_unchanged, augmented_pixels
from src.early_exit_reliability import SEEDS, metrics, paired_bootstrap
from src.early_exit_runtime import cpu_msp
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory


def calibration(logits, targets):
    z = np.asarray(logits, dtype=np.float64)
    confidence = cpu_msp(z)
    correct = z.argmax(1) == targets
    losses = logsumexp(z, axis=1)-z[np.arange(len(z)), targets]
    buckets = []
    edges = [0, .5, .8, .9, .95, .975, .99, .999, 1.0000001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        buckets.append({'lower': lo, 'upper': min(1., hi), 'samples': int(mask.sum()),
                        'errors': int((mask & ~correct).sum()),
                        'mean_confidence': float(confidence[mask].mean()) if mask.any() else None,
                        'accuracy': float(correct[mask].mean()) if mask.any() else None})
    early = confidence >= .975
    return {'samples': len(z), 'accuracy': float(correct.mean()), 'cross_entropy': float(losses.mean()),
            'early_samples': int(early.sum()), 'early_errors': int((early & ~correct).sum()),
            'early_mean_confidence': float(confidence[early].mean()) if early.any() else None,
            'early_accuracy': float(correct[early].mean()) if early.any() else None, 'buckets': buckets}


def label(name, seed):
    return f'{name}-seed{seed}' if name.startswith('E-') else name


def save_pair(output, name, ids, targets, pair):
    folder = output/name
    folder.mkdir(parents=True, exist_ok=True)
    stats = {}
    for view, result in zip(('clean', 'augmented'), pair):
        np.savez_compressed(folder/f'{view}.npz', ids=ids, targets=targets, **result)
        stat = metrics(result, targets)
        mask = accepted90(result, ids)
        stat['accepted90_errors'] = int(((result['prediction'] != targets) & mask).sum()) if mask is not None else None
        stat['accepted90_count'] = int(mask.sum()) if mask is not None else None
        stats[view] = stat
    risks = [stats[v]['risk_at_90'] for v in ('clean', 'augmented')]
    stats['M'] = float(np.mean(risks)) if all(r is not None for r in risks) else None
    write_json(folder/'metrics.json', stats)
    return stats


def condition(output, name, ids, targets, pairs):
    folder = output/'quality'/name
    folder.mkdir(parents=True, exist_ok=True)
    stats = {key: save_pair(folder, key, ids, targets, pair) for key, pair in pairs.items()}
    comparisons = {}
    baseline = pairs['F-A']
    for key, pair in pairs.items():
        if key in ('F-MSP', 'F-A'):
            continue
        draws, interval = paired_bootstrap(pair, baseline, targets)
        numerical_screen = interval.pop('supports_noninferiority')
        np.savez_compressed(folder/key/'bootstrap.npz', deltas=draws)
        differences = {v: stats[key][v]['risk_at_90']-stats['F-A'][v]['risk_at_90']
                       if stats[key][v]['risk_at_90'] is not None and stats['F-A'][v]['risk_at_90'] is not None
                       else None for v in ('clean', 'augmented')}
        differences['M'] = stats[key]['M']-stats['F-A']['M'] if stats[key]['M'] is not None and stats['F-A']['M'] is not None else None
        comparisons[key] = {'deltas': differences, **interval,
            'point_pass': bool(all(differences[k] is not None and differences[k] <= .001+1e-14 for k in ('clean', 'M'))),
            'numerical_interval_screen_pass': numerical_screen,
            'supports_independent_noninferiority': False,
            'independent_confirmation': False}
    decompositions = {}
    for seed in SEEDS:
        a, margin = pairs[label('E-A', seed)], pairs[label('E-Margin', seed)]
        rows = []
        for index, view in enumerate(('clean', 'augmented')):
            old_mask = accepted90(baseline[index], ids)
            route_mask = accepted90(a[index], ids)
            margin_mask = accepted90(margin[index], ids)
            old_class, early_class = baseline[index]['prediction'], a[index]['prediction']
            def error_count(prediction, mask):
                return int(((prediction != targets) & mask).sum()) if mask is not None else None
            rows.append({'view': view, 'full_A_errors': int(((old_class != targets) & old_mask).sum()),
                'protected_route_final_labels_A_errors': error_count(old_class, route_mask),
                'protected_route_actual_labels_A_errors': error_count(early_class, route_mask),
                'protected_route_actual_labels_Margin_errors': error_count(margin[index]['prediction'], margin_mask),
                'not_a_causal_module_ablation': True})
        decompositions[str(seed)] = rows
    write_json(folder/'comparisons.json', comparisons)
    write_json(folder/'fixed-route-decomposition.json', decompositions)
    print(f'quality complete: {name}, {len(ids)} originals', flush=True)
    return {'metrics': stats, 'comparisons': comparisons, 'decomposition': decompositions,
            'data_status': 'historical previously used' if name == 'historical-confirmation' else 'previously used development'}


def run(output):
    frozen = read_json(output/'frozen-implementation.json')
    for path, expected in frozen['frozen_input_sha256'].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f'Frozen quality input changed: {path}')
    (output/'quality').mkdir(exist_ok=False)
    trajectory = Trajectory(output/'quality')
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context(output)
    reliability = arrays(output/'reliability-inputs.npz')
    partitions = arrays(DEVELOPMENT/'split-ids.npz')
    all_pairs = {}
    for name in METHODS:
        for seed in (SEEDS if name.startswith('E-') else (42,)):
            key = label(name, seed)
            all_pairs[key] = []
            for view in ('clean', 'augmented'):
                saved = arrays(output/'equivalence'/key/f'{view}-{frozen["versions"][name]}.npz')
                np.testing.assert_array_equal(saved['ids'], reliability['ids'])
                np.testing.assert_array_equal(saved['targets'], reliability['targets'])
                all_pairs[key].append({k: v for k, v in saved.items() if k not in ('ids', 'targets')})
    summary = {}
    for name, ids in partitions.items():
        rows = np.flatnonzero(np.isin(reliability['ids'], ids))
        pairs = {key: [{k: v[rows] for k, v in r.items()} for r in pair] for key, pair in all_pairs.items()}
        summary[name] = condition(output, name, reliability['ids'][rows], reliability['targets'][rows], pairs)
        trajectory.add('quality_condition', condition=name, originals=len(rows))
    historical = arrays(ROOT/'data/cifar10.2/cifar102_train.npz')
    ids = np.arange(len(historical['images']))+300000
    targets = historical['labels']
    images = [torch.from_numpy(historical['images'].transpose(0, 3, 1, 2).copy()),
              augmented_pixels(historical['images'], ids, 20261125)]
    pairs = {}
    for name in METHODS:
        for seed in (SEEDS if name.startswith('E-') else (42,)):
            pairs[label(name, seed)] = [collect_method(runtimes[frozen['versions'][name]], name, view, seed) for view in images]
    summary['historical-confirmation'] = condition(output, 'historical-confirmation', ids, targets, pairs)
    trajectory.add('quality_condition', condition='historical-confirmation', originals=len(ids), new_confirmation=False)
    head_map = {f'layer3-seed{seed}': routes[seed].head for seed in SEEDS}
    diagnostics = {}
    train_ids = np.sort(np.asarray(splits['classifier_train']))
    train_images = torch.from_numpy(dataset.data[train_ids].transpose(0, 3, 1, 2).copy())
    train = diagnose(teacher, head_map, train_images)
    np.savez_compressed(output/'quality'/'train-clean-head-logits.npz', ids=train_ids,
                        targets=np.asarray(dataset.targets)[train_ids], **{k: v for k, v in train.items() if k != 'pooled'})
    calibration_keys = [*head_map, 'final_logits']
    diagnostics['train-clean'] = {key: calibration(train[key], np.asarray(dataset.targets)[train_ids]) for key in calibration_keys}
    for view_name, view in zip(('clean', 'augmented'), images):
        raw = diagnose(teacher, head_map, view)
        np.savez_compressed(output/'quality'/f'historical-{view_name}-diagnostic.npz', ids=ids, targets=targets, **raw)
        diagnostics[f'historical-{view_name}'] = {key: calibration(raw[key], targets) for key in calibration_keys}
    for view_name in ('clean', 'augmented'):
        raw = diagnose(teacher, head_map, torch.from_numpy(reliability[view_name]))
        np.savez_compressed(output/'quality'/f'reliability-{view_name}-diagnostic.npz', ids=reliability['ids'],
                            targets=reliability['targets'], **raw)
        for partition, chosen_ids in partitions.items():
            rows = np.flatnonzero(np.isin(reliability['ids'], chosen_ids))
            diagnostics[f'{partition}-{view_name}'] = {key: calibration(raw[key][rows], reliability['targets'][rows]) for key in calibration_keys}
    training = Path(read_json(DEVELOPMENT/'frozen-protocol.json')['training'])
    checkpoints = sorted(p.name for p in training.glob('layer3-*.pt'))
    with (training/'history.csv').open(encoding='utf-8', newline='') as handle:
        history = csv.DictReader(handle)
        history_columns = history.fieldnames
        history_rows = sum(1 for _ in history)
    events = [json.loads(line) for line in (training/'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    holdout_curves = any(any(token in key.lower() for token in ('validation', 'policy', 'check', 'fit_'))
                        for key in history_columns)
    write_json(output/'quality'/'head-calibration.json', diagnostics)
    write_json(output/'quality'/'evidence-audit.json', {
        'classifier_train_reliability_overlap': len(set(train_ids) & set(reliability['ids'])),
        'partition_overlaps': {f'{a}/{b}': len(set(partitions[a]) & set(partitions[b]))
                              for a, b in [('fit', 'policy'), ('fit', 'check'), ('policy', 'check')]},
        'original_A_fit_includes_all_reliability_6000': True,
        'available_layer3_checkpoints': checkpoints, 'per_epoch_holdout_curves_available': holdout_curves,
        'training_history_columns': history_columns, 'training_history_rows': history_rows,
        'training_trajectory_events': len(events),
        'epoch25_only_no_late_epoch_overfit_conclusion': True,
        'same_clean_preprocessing_train_vs_holdout': True, 'all_early_head_logits_saved': True,
        'historical_confirmation_manifest': str(CONFIRMATION/'manifest.json'),
        'new_independent_confirmation_samples': 0,
        'quality_failure_is_not_proof_of_new_LR_overfitting': True})
    write_json(output/'quality'/'summary.json', {'conditions': summary, 'new_confirmation': False,
                                               'calibration_conditions': list(diagnostics)})
    trajectory.add('quality_and_overfit_diagnostics_completed', new_fits=0, new_confirmation=False)
    assert_classifier_unchanged(teacher, state)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.source.resolve())
