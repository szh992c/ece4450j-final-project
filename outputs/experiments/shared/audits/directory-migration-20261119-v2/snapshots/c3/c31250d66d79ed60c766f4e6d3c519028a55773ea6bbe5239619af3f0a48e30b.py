"""Diagnose existing train/validation signals without opening final test data.

Run from the project root with python -m scripts.diagnose_reliability.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.augmented_model import fit_augmented_models
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, score_records, verify_run
from src.reliability_features import load_reliability_cache, make_reliability_features
from src.reliability_model import fit_clean_models
from src.rm_evaluation import calibration_ece, paired_bootstrap, weighted_metrics


METHODS = ('MSP', 'Margin', 'RM-Clean', 'RM-NoNorm', 'RM-Augmented', 'RM-Augmented-NoNorm')
PAIRS = (('RM-Clean', 'MSP'), ('RM-Clean', 'Margin'),
         ('RM-Augmented', 'RM-Clean'), ('RM-Augmented-NoNorm', 'RM-NoNorm'),
         ('RM-Augmented', 'RM-Augmented-NoNorm'))


def aligned_views(clean, augmented):
    for key in ('original_image_id', 'targets'):
        if not np.array_equal(clean[key], augmented[key]):
            raise ValueError(f'Original views are not paired: {key}')


def stratified_subset(labels, size, seed):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if size % len(classes) or size < len(classes) or size > len(labels):
        raise ValueError('Subset size must be feasible and divisible by the class count.')
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(labels == label))[:size // len(classes)]
                           for label in classes])


def transition_counts(clean, augmented):
    return {'both_correct': int(((clean == 1) & (augmented == 1)).sum()),
            'new_errors': int(((clean == 1) & (augmented == 0)).sum()),
            'recovered_errors': int(((clean == 0) & (augmented == 1)).sum()),
            'both_wrong': int(((clean == 0) & (augmented == 0)).sum())}


def load_records(path):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files
                  if key not in ('feature_names', 'score_names', 'error_scores')}
    np.testing.assert_array_equal(arrays['correct'], arrays['logits'].argmax(axis=1) == arrays['targets'])
    np.testing.assert_array_equal(arrays['features'],
                                  make_reliability_features(arrays['logits'], arrays['pooled_features']))
    return arrays


def read_kinds(path, records):
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(row['original_image_id']) for row in rows], records['original_image_id'])
    np.testing.assert_array_equal([int(row['augmented_correct']) for row in rows], records['correct'])
    return np.array([row['kind'] for row in rows])


def slice_rows(name, records, clean, mask, bundle, thresholds):
    sub = {key: value[mask] for key, value in records.items()}
    scores, probabilities, metrics = score_records(bundle, sub)
    z = bundle['scaler'].transform(sub['features'])
    y = sub['correct']
    correlations, undefined = {}, {}
    pairs = {'msp_entropy_spearman': (sub['features'][:, 0], sub['features'][:, 1]),
             'msp_margin_spearman': (sub['features'][:, 0], sub['features'][:, 2]),
             'norm_margin_spearman': (sub['features'][:, 3], sub['features'][:, 2]),
             'score_spearman_clean_vs_margin': (scores['RM-Clean'], scores['Margin'])}
    for key, (a, b) in pairs.items():
        if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
            correlations[key] = None
            undefined[key] = 'Constant input.' if len(a) >= 2 else 'Fewer than two samples.'
        else:
            value = float(spearmanr(a, b).statistic)
            correlations[key] = value if np.isfinite(value) else None
            if not np.isfinite(value):
                undefined[key] = 'Numerically undefined.'
    summary = {'slice': name, 'samples': len(y), 'errors': int((1 - y).sum()),
               'error_rate': float(1 - y.mean()), 'missing_feature_values': int(np.isnan(sub['features']).sum()),
               'standardized_feature_mean': z.mean(axis=0).tolist(),
               'norm_mean': float(sub['features'][:, 3].mean()),
               'norm_correct_mean': float(sub['features'][y == 1, 3].mean()) if np.any(y == 1) else None,
               'norm_wrong_mean': float(sub['features'][y == 0, 3].mean()) if np.any(y == 0) else None,
               **correlations, 'undefined_correlations': undefined,
               'high_msp_errors': int(((sub['features'][:, 0] >= .99) & (y == 0)).sum()),
               'transitions': transition_counts(clean['correct'][mask], y)}
    rows = []
    for method in METHODS:
        accept = scores[method] <= thresholds[method]['error_score_max']
        rows.append({'slice': name, 'method': method, 'samples': len(y), 'errors': summary['errors'],
                     **metrics[method], 'frozen_coverage': float(accept.mean()),
                     'frozen_risk': float((1 - y[accept]).mean()) if accept.any() else None,
                     'accepted_errors': int(((y == 0) & accept).sum()),
                     'rejected_correct': int(((y == 1) & ~accept).sum())})
    a = scores['RM-Clean'] <= thresholds['RM-Clean']['error_score_max']
    b = scores['RM-Augmented'] <= thresholds['RM-Augmented']['error_score_max']
    summary['threshold_changes_augmented_vs_clean'] = {
        'newly_rejected_errors': int(((y == 0) & a & ~b).sum()),
        'newly_accepted_errors': int(((y == 0) & ~a & b).sum()),
        'newly_rejected_correct': int(((y == 1) & a & ~b).sum()),
        'newly_accepted_correct': int(((y == 1) & ~a & b).sum())}
    return summary, rows, sub, scores


def comparisons(records, scores, repeats, trajectory, name):
    selected = {method: scores[method] for method in METHODS}
    draws, metadata = paired_bootstrap(records['correct'], selected, records['targets'], repeats=repeats)
    counts = np.ones((1, len(records['correct'])), dtype=np.int64)
    point = {method: weighted_metrics(records['correct'], selected[method], counts)[0] for method in METHODS}
    result = {}
    for a, b in PAIRS:
        delta = draws[:, METHODS.index(a)] - draws[:, METHODS.index(b)]
        result[f'{a} minus {b}'] = {
            metric: {'delta': float(point[a][i] - point[b][i]),
                     'ci95': np.quantile(delta[:, i], [.025, .975]).tolist()}
            for i, metric in enumerate(metadata['metric_order'])}
    trajectory.add('slice_bootstrap_completed', slice=name, samples=len(records['correct']), repeats=repeats)
    return {'metadata': metadata, 'comparisons': result}, draws


def learning_curve(clean, augmented, validation, repeats, trajectory):
    """Exploratory subset fits; scalers fit on each clean training subset only."""
    rows = []
    for size in (1500, 3000, 4500, 6000):
        for repeat in range(1 if size == 6000 else repeats):
            indices = stratified_subset(clean['targets'], size, 20261114 + repeat)
            subset = {key: value[indices] for key, value in clean.items()}
            aug = {key: value[indices] for key, value in augmented.items()}
            bundle = fit_clean_models(subset['features'], subset['correct'])
            bundle = fit_augmented_models(bundle, subset, aug)
            for condition, records in validation.items():
                scores, probabilities, _ = score_records(bundle, records)
                counts = np.ones((1, len(records['correct'])), dtype=np.int64)
                for method in bundle['models']:
                    metrics = weighted_metrics(records['correct'], scores[method], counts)[0]
                    columns = bundle['feature_indices'][method]
                    rows.append({'originals': size, 'repeat': repeat, 'condition': condition, 'method': method,
                                 'clean_train_errors': int((1 - subset['correct']).sum()),
                                 'augmented_train_errors': int((1 - aug['correct']).sum()),
                                 'auroc': float(metrics[0]), 'aurc': float(metrics[1]),
                                 'ece': calibration_ece(records['correct'], probabilities[method]),
                                 'norm_coefficient': float(bundle['models'][method].coef_[0, columns.index(3)])
                                                     if 3 in columns else None})
            trajectory.add('subset_fit_completed', originals=size, repeat=repeat)
    return rows


def plot_results(output, rows, slices, curve):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    conditions = ('validation_clean', 'validation_augmented', 'validation_gaussian_noise',
                  'validation_gaussian_blur', 'validation_brightness')
    x = np.arange(len(conditions))
    for method in ('Margin', 'RM-Clean', 'RM-Augmented', 'RM-Augmented-NoNorm'):
        axes[0].plot(x, [next(row['error_auroc'] for row in rows
                             if row['slice'] == cond and row['method'] == method) for cond in conditions],
                     marker='o', label=method)
    axes[0].set(xticks=x, xticklabels=['Clean', 'Aug. mix', 'Noise', 'Blur', 'Brightness'],
                ylabel='Error AUROC', title='Existing validation: rankings')
    axes[0].legend(fontsize=8)
    for kind in ('gaussian_noise', 'gaussian_blur', 'brightness'):
        names = [f'train_{kind}', f'validation_{kind}']
        axes[1].plot([0, 1], [slices[name]['standardized_feature_mean'][3] for name in names],
                     marker='o', label=kind)
    axes[1].set(xticks=[0, 1], xticklabels=['Train augmented', 'Validation augmented'],
                ylabel='Norm mean in clean-train standard deviations', title='Augmentation shifts Feature Norm')
    axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[1].legend(fontsize=8)
    for method in ('RM-Clean', 'RM-Augmented', 'RM-Augmented-NoNorm'):
        means, deviations = [], []
        for size in (1500, 3000, 4500, 6000):
            values = [row['auroc'] for row in curve if row['originals'] == size
                      and row['condition'] == 'clean' and row['method'] == method]
            means.append(np.mean(values))
            deviations.append(np.std(values))
        axes[2].errorbar([1500, 3000, 4500, 6000], means, yerr=deviations, marker='o', label=method)
    axes[2].set(xlabel='Training originals', ylabel='Clean validation AUROC',
                title='Subsets: mean +/- SD; full fit: n=1')
    axes[2].legend(fontsize=8)
    fig.savefig(output / 'bottlenecks.png', dpi=180)
    fig.savefig(output / 'bottlenecks.svg')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-run', type=Path, required=True)
    parser.add_argument('--augmented-run', type=Path, required=True)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--subset-repeats', type=int, default=10)
    args = parser.parse_args(argv)
    if args.bootstrap < 1 or args.subset_repeats < 1:
        parser.error('Replicate counts must be positive.')
    verify_run(args.clean_run)
    verify_run(args.augmented_run)
    clean, provenance = load_reliability_cache(args.train_cache)
    bundle = joblib.load(args.augmented_run / 'models.joblib')
    clean_bundle = joblib.load(args.clean_run / 'models.joblib')
    if clean_bundle['input_sha256'].get(str(args.train_cache.resolve())) != file_sha256(args.train_cache):
        raise ValueError('The clean models were not trained on this cache.')
    augmented_config = json.loads((args.augmented_run / 'config.json').read_text())
    for path, digest in augmented_config['input_sha256'].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f'Augmented source input changed: {path}')
    for key in ('mean_', 'scale_'):
        np.testing.assert_array_equal(getattr(bundle['scaler'], key), getattr(clean_bundle['scaler'], key))
    augmented = load_records(args.augmented_run / 'train-augmented.npz')
    validation = load_records(args.clean_run / 'validation-features.npz')
    shifted = load_records(args.augmented_run / 'validation-augmented.npz')
    if len(clean['correct']) != 6000 or len(validation['correct']) != 4000:
        raise ValueError('Expected full project Reliability Train and Validation splits.')
    aligned_views(clean, augmented)
    aligned_views(validation, shifted)
    if np.intersect1d(clean['original_image_id'], validation['original_image_id']).size:
        raise ValueError('Training and validation originals overlap.')
    kinds = {'train': read_kinds(args.augmented_run / 'train-augmentations.csv', augmented),
             'validation': read_kinds(args.augmented_run / 'validation-augmentations.csv', shifted)}
    thresholds = json.loads((args.augmented_run / 'thresholds.json').read_text())
    output = args.output_dir or Path('outputs') / f'reliability-diagnostics-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Existing train/validation only; no final test data or production model changes.')
    input_paths = [args.train_cache, args.clean_run / 'manifest.json', args.augmented_run / 'manifest.json',
                   args.augmented_run / 'models.joblib', args.augmented_run / 'thresholds.json']
    inputs = {str(path.resolve()): file_sha256(path) for path in input_paths}
    write_json(output / 'config.json', {'input_sha256': inputs, 'bootstrap': args.bootstrap,
               'subset_repeats': args.subset_repeats, 'source_sha256': file_sha256(Path(__file__)),
               'test_data_used': False, 'new_main_model_selected': False,
               'learning_curve': 'Class-stratified nested-size subsets; paired original views; subset-clean scaler.',
               'interval_scope': 'Exploratory percentile bootstrap; fixed models; no multiple-comparison correction.',
               'checkpoint_sha256': provenance['checkpoint_sha256']})
    try:
        slices, metric_rows, intervals, draws = {}, [], {}, {}
        groups = [('train_clean', clean, clean, np.ones(len(clean['correct']), dtype=bool)),
                  ('train_augmented', augmented, clean, np.ones(len(clean['correct']), dtype=bool)),
                  ('validation_clean', validation, validation, np.ones(len(validation['correct']), dtype=bool)),
                  ('validation_augmented', shifted, validation, np.ones(len(validation['correct']), dtype=bool))]
        groups += [(f'{split}_{kind}', records, original, kinds[split] == kind)
                   for split, records, original in [('train', augmented, clean), ('validation', shifted, validation)]
                   for kind in ('gaussian_noise', 'gaussian_blur', 'brightness')]
        with threadpool_limits(limits=1):
            for name, records, original, mask in groups:
                summary, rows, sub, scores = slice_rows(name, records, original, mask, bundle, thresholds)
                slices[name] = summary
                metric_rows.extend(rows)
                if name.startswith('validation'):
                    intervals[name], draws[name] = comparisons(sub, scores, args.bootstrap, trajectory, name)
            curve = learning_curve(clean, augmented, {'clean': validation, 'augmented': shifted},
                                   args.subset_repeats, trajectory)
        write_csv(output / 'slice-metrics.csv', metric_rows)
        write_csv(output / 'learning-curve.csv', curve)
        write_json(output / 'slices.json', slices)
        write_json(output / 'comparisons.json', intervals)
        np.savez_compressed(output / 'bootstrap-draws.npz', **draws)
        plot_results(output, metric_rows, slices, curve)
        for path, digest in inputs.items():
            if file_sha256(Path(path)) != digest:
                raise RuntimeError(f'Diagnostic input changed: {path}')
        finalize(output, {'slices': slices, 'comparisons': intervals, 'test_data_used': False,
                          'main_models_unchanged': True, 'input_sha256': inputs}, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), 'slices': len(slices), 'learning_curve_rows': len(curve)}, indent=2))


if __name__ == '__main__':
    main()
