"""Independently audit cached baseline metrics and bootstrap paired differences.

No classifier training or test-set access. Reference metrics do not import the
production scoring/metric module. Bootstrap sampling preserves the ten class
strata of the Validation design; all methods use the same sampled image IDs.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import entr, softmax


METHODS = ['MSP', 'Margin', 'DOCTOR', 'Entropy']
METRICS = ['error_auroc', 'aurc', 'risk_at_90pct_coverage']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_metrics(errors, scores):
    """AUROC by all error/correct pairs, AURC by each retained prefix."""
    positive, negative = scores[errors == 1], scores[errors == 0]
    auc = (np.mean(positive[:, None] > negative[None, :])
           + 0.5 * np.mean(positive[:, None] == negative[None, :]))
    # The real run has no mixed-label score ties; reject unexpected input here.
    assert len(np.unique(scores)) == len(scores)
    ranked_errors = errors[np.argsort(scores)]
    cumulative = np.cumsum(ranked_errors)
    cutoff = int(np.ceil(len(scores) * 0.9))
    return np.array([auc, np.mean(cumulative / np.arange(1, len(scores) + 1)),
                     cumulative[cutoff - 1] / cutoff])


def bootstrap(errors, scores, targets, repeats, seed, batch_size=100):
    """Class-stratified paired bootstrap, conditional on this trained classifier."""
    n = len(errors)
    groups = [np.flatnonzero(targets == value) for value in np.unique(targets)]
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(METHODS), len(METRICS)))
    accuracy = np.empty(repeats)
    prefixes = np.arange(1, n + 1)
    cutoff = int(np.ceil(n * 0.9))
    for start in range(0, repeats, batch_size):
        size = min(batch_size, repeats - start)
        indices = np.concatenate([
            group[rng.integers(len(group), size=(size, len(group)))] for group in groups
        ], axis=1)
        sampled_errors = errors[indices]
        n_error = sampled_errors.sum(axis=1)
        assert np.all((n_error > 0) & (n_error < n)), 'Undefined AUROC in bootstrap draw.'
        accuracy[start:start + size] = 1 - n_error / n
        for method in range(len(METHODS)):
            order = np.argsort(scores[method, indices], axis=1)
            ranked_errors = np.take_along_axis(sampled_errors, order, axis=1)
            cumulative_errors = np.cumsum(ranked_errors, axis=1)
            # Duplicate scores are copies of the same original image and label,
            # so their internal ordering cannot affect AUROC or prefix risks.
            cumulative_correct = prefixes - cumulative_errors
            auc = (ranked_errors * cumulative_correct).sum(axis=1) / (n_error * (n - n_error))
            draws[start:start + size, method, 0] = auc
            draws[start:start + size, method, 1] = (cumulative_errors / prefixes).mean(axis=1)
            draws[start:start + size, method, 2] = cumulative_errors[:, cutoff - 1] / cutoff
        if (start + size) % 2000 == 0 or start + size == repeats:
            print(f'Bootstrap: {start + size}/{repeats}', flush=True)
    return draws, accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--repeats', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261114)
    args = parser.parse_args()
    if args.repeats < 100:
        parser.error('Use at least 100 replicates.')
    output = args.output_dir or Path('outputs') / f'baseline-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    if output.exists():
        raise FileExistsError(output)
    run = args.run_dir
    with np.load(run / 'predictions.npz', allow_pickle=False) as saved:
        logits = saved['logits'].astype(np.float64)
        targets = saved['targets']
        ids = saved['original_image_id']
        provenance = json.loads(saved['provenance_json'].item())
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    reported = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    assert logits.shape == (4000, 10) and np.isfinite(logits).all()
    assert targets.shape == ids.shape == (4000,) and len(np.unique(ids)) == 4000
    assert np.array_equal(np.unique(targets, return_counts=True), [np.arange(10), [400] * 10])
    split = json.loads(Path(provenance['split_manifest']).read_text(encoding='utf-8'))['indices']
    assert ids.tolist() == split['validation']
    assert not set(ids).intersection(split['classifier_train'])
    assert not set(ids).intersection(split['reliability_train'])
    assert provenance == config['provenance']
    for path, expected in config['evaluation_source_sha256'].items():
        assert sha256(path) == expected, path
    assert sha256(provenance['checkpoint_path']) == provenance['checkpoint_sha256']
    assert sha256(provenance['split_manifest']) == provenance['split_manifest_sha256']
    probs = softmax(logits, axis=1)
    ordered_logits = np.sort(logits, axis=1)
    scores = np.stack([
        1 - probs.max(axis=1),
        ordered_logits[:, -2] - ordered_logits[:, -1],
        1 / np.square(probs).sum(axis=1) - 1,
        entr(probs).sum(axis=1),
    ])
    errors = (logits.argmax(axis=1) != targets).astype(np.int64)
    assert int(errors.sum()) == reported['errors'] == 180
    assert 1 - errors.mean() == reported['accuracy']
    point = np.stack([reference_metrics(errors, score) for score in scores])
    for i, method in enumerate(METHODS):
        np.testing.assert_allclose(point[i], [reported['methods'][method][metric]
                                              for metric in METRICS], rtol=0, atol=1e-12)
    # Independent closed-form fixture before using the batched bootstrap kernel.
    tiny_errors = np.array([0, 0, 1, 1])
    np.testing.assert_allclose(reference_metrics(tiny_errors, np.arange(4)), [1, 5 / 24, 0.5])
    draws, accuracy = bootstrap(errors, scores, targets, args.repeats, args.seed)
    absolute, comparisons = {}, {}
    for i, method in enumerate(METHODS):
        absolute[method] = {
            metric: {'estimate': float(point[i, j]),
                     'ci95': np.quantile(draws[:, i, j], [0.025, 0.975]).tolist()}
            for j, metric in enumerate(METRICS)
        }
        if i:
            comparisons[method] = {
                metric: {'delta_vs_msp': float(point[i, j] - point[0, j]),
                         'paired_ci95': np.quantile(draws[:, i, j] - draws[:, 0, j],
                                                    [0.025, 0.975]).tolist()}
                for j, metric in enumerate(METRICS)
            }
            comparisons[method]['relative_aurc_reduction'] = float(1 - point[i, 1] / point[0, 1])
    result = {
        'source_run': str(run.resolve()), 'cache_sha256': sha256(run / 'predictions.npz'),
        'audit_script_sha256': sha256(__file__), 'created_at': datetime.now().astimezone().isoformat(),
        'checks': {'source_and_artifact_hashes_match': True, 'validation_ids_match_and_disjoint': True,
                   'finite_logits': True, 'missing_values': 0, 'independent_metrics_match': True},
        'bootstrap': {'replicates': args.repeats, 'seed': args.seed,
                      'sampling': 'Resample original image IDs with replacement within each true class; '
                                  '400 images per class; shared draws across all methods.',
                      'interval': 'Two-sided percentile 95%; numpy quantile linear interpolation.',
                      'scope': 'Exploratory, conditional on this selected classifier/Validation set. '
                               'No model-selection or multiple-comparison correction; '
                               'no inference about corruption robustness or repeated training.'},
        'accuracy': {'estimate': float(1 - errors.mean()),
                     'ci95': np.quantile(accuracy, [0.025, 0.975]).tolist()},
        'absolute_metrics': absolute, 'comparisons_vs_msp': comparisons,
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'bootstrap-draws.npz', metrics=draws, accuracy=accuracy,
                        methods=np.array(METHODS), metric_names=np.array(METRICS))
    (output / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (output / 'comparisons.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'metric', 'delta_vs_msp', 'paired_ci95_low', 'paired_ci95_high'])
        for method, metrics in comparisons.items():
            for metric in METRICS:
                values = metrics[metric]
                writer.writerow([method, metric, values['delta_vs_msp'], *values['paired_ci95']])
    print(json.dumps({'output_dir': str(output), **result}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
