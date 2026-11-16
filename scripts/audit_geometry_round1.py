"""Replay saved geometry results and independently check metrics and exact neighbors."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import predict_models
from src.rm_evaluation import paired_bootstrap


def read_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def independent_metrics(correct, scores):
    """Rank-sum AUC and vectorized expected prefix risks; no production metric helper."""
    errors = 1 - np.asarray(correct, dtype=int)
    n, positives = len(errors), int(errors.sum())
    ranks = rankdata(scores, method='average')
    auc = (ranks[errors == 1].sum() - positives * (positives + 1) / 2) / (positives * (n - positives))
    order = np.argsort(scores)
    _, starts, counts = np.unique(np.asarray(scores)[order], return_index=True, return_counts=True)
    group_errors = np.add.reduceat(errors[order], starts)
    before = np.cumsum(group_errors) - group_errors
    positions = np.arange(1, n + 1)
    expected_errors = (np.repeat(before, counts)
                       + (positions - np.repeat(starts, counts)) * np.repeat(group_errors / counts, counts))
    risks = expected_errors / positions
    return np.array([auc, risks.mean(), risks[int(np.ceil(.9 * n)) - 1]]), risks


def replay_counts(classes, repeats, seed):
    """Reconstruct the declared chunked stratified RNG stream as original-row counts."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(classes == label) for label in np.unique(classes)]
    result = np.empty((repeats, len(classes)), dtype=np.int32)
    for start in range(0, repeats, 100):
        size = min(100, repeats - start)
        indices = np.concatenate([group[rng.integers(len(group), size=(size, len(group)))]
                                  for group in groups], axis=1)
        for row in range(size):
            result[start + row] = np.bincount(indices[row], minlength=len(classes))
    return result


def audit(run, output):
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Saved development artifacts only; no image data or final test access.')
    summary = verify_run(run)
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    parameters = json.loads((run / 'models.json').read_text(encoding='utf-8'))
    bundle = joblib.load(run / 'models.joblib')
    for path, digest in config['source_sha256'].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f'Run source changed: {path}')
    inputs = [Path(path) for path in config['input_sha256']]
    train_cache = next(path for path in inputs if path.name == 'features.npz')
    validation_paths = {path.parent.name: path for path in inputs if path.name == 'records.npz'}
    cache_paths = {'reliability_train': train_cache, **validation_paths}
    for path in cache_paths.values():
        if file_sha256(path) != config['input_sha256'][str(path)]:
            raise ValueError(f'Query input cache changed: {path}')
    reference = read_arrays(run / 'reference-records.npz')
    order = np.argsort(reference['original_image_id'])
    vectors = reference['pooled_features'][order].astype(np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    labels, ids = reference['targets'][order], reference['original_image_id'][order]
    prototypes = np.stack([vectors[labels == c].mean(axis=0) for c in range(10)])
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    np.testing.assert_allclose(prototypes, read_arrays(run / 'prototypes.npz')['prototypes'], atol=2e-14, rtol=0)
    counts = None
    findings = {}
    expected_csv = []
    mean, scale = np.array(parameters['scaler_mean']), np.array(parameters['scaler_scale'])
    for name, path in cache_paths.items():
        records = read_arrays(path)
        signal = read_arrays(run / f'{name}-geometry.npz')
        np.testing.assert_array_equal(records['original_image_id'], signal['original_image_id'])
        if np.intersect1d(ids, records['original_image_id']).size:
            raise ValueError('Reference overlaps query originals.')
        rows = np.linspace(1, len(records['correct']) - 2, 32, dtype=int)
        queries = records['pooled_features'][rows].astype(np.float64)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        similarities = queries @ vectors.T
        for j, row in enumerate(rows):
            neighbors = np.lexsort((ids, -similarities[j]))[:config['k']]
            np.testing.assert_array_equal(ids[neighbors], signal['neighbor_ids'][row])
            np.testing.assert_allclose(similarities[j, neighbors], signal['neighbor_similarities'][row], atol=2e-14, rtol=0)
            predicted = records['predicted_labels'][row]
            np.testing.assert_equal(np.mean(labels[neighbors] == predicted), signal['knn_agreement'][row])
            distance = 1 - queries[j] @ prototypes.T
            np.testing.assert_allclose(np.delete(distance, predicted).min() - distance[predicted],
                                       signal['prototype_margin'][row], atol=2e-14, rtol=0)
        x = np.column_stack([records['features'][:, :3], signal['prototype_margin'], signal['knn_agreement']])
        reloaded = predict_models(bundle, x)
        probabilities = {'Constant': np.full(len(x), 1 - parameters['train_errors'] / bundle['train_samples']),
                         'MSP': x[:, 0]}
        for method, model in parameters['models'].items():
            columns = parameters['columns'][method]
            p = expit(((x - mean) / scale)[:, columns] @ np.array(model['coef'])[0] + model['intercept'][0])
            np.testing.assert_array_equal(p, reloaded[method])
            probabilities[method] = p
        errors = records['correct'] == 0
        agreement = signal['knn_agreement']
        findings[name] = {
            'samples': len(x), 'errors': int(errors.sum()), 'independent_neighbor_queries': len(rows),
            'knn_all_agree_samples': int((agreement == 1).sum()),
            'knn_all_agree_errors': int(((agreement == 1) & errors).sum()),
            'knn_unique_values': int(len(np.unique(agreement))),
            'knn_mean_correct': float(agreement[~errors].mean()), 'knn_mean_wrong': float(agreement[errors].mean()),
            'prototype_margin_spearman': float(spearmanr(x[:, 2], x[:, 3]).statistic),
        }
        if name == 'reliability_train':
            np.testing.assert_allclose(mean, x.mean(axis=0), atol=1e-13, rtol=0)
            expected_scale = x.std(axis=0)
            expected_scale[expected_scale == 0] = 1
            np.testing.assert_allclose(scale, expected_scale, atol=1e-13, rtol=0)
            continue
        saved = read_arrays(run / name / 'scores.npz')
        np.testing.assert_array_equal(x, saved['features'])
        np.testing.assert_array_equal(records['correct'], saved['correct'])
        np.testing.assert_array_equal(records['original_image_id'], saved['original_image_id'])
        np.testing.assert_array_equal(records['targets'], saved['targets'])
        score_map = {'Constant': 1 - probabilities['Constant'], 'MSP': 1 - probabilities['MSP'],
                     'Margin': -x[:, 2], 'Prototype-only': -x[:, 3], 'kNN-only': 1 - x[:, 4],
                     **{method: 1 - reloaded[method] for method in parameters['models']}}
        np.testing.assert_array_equal(list(score_map), saved['method_names'])
        np.testing.assert_array_equal(np.column_stack(list(score_map.values())), saved['error_scores'])
        metrics = json.loads((run / name / 'metrics.json').read_text())['methods']
        if summary['metrics'][name] != metrics:
            raise ValueError(f'Summary disagrees with verified metrics: {name}')
        expected_csv.extend({'condition': name, 'method': method, **values} for method, values in metrics.items())
        curves = np.genfromtxt(run / name / 'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        predictions = np.genfromtxt(run / name / 'predictions.csv', delimiter=',', names=True, dtype=None, encoding='utf-8', deletechars='')
        np.testing.assert_array_equal(predictions['original_image_id'], records['original_image_id'])
        for method, scores in score_map.items():
            values, risks = independent_metrics(records['correct'], scores)
            np.testing.assert_allclose(values, [metrics[method][key] for key in ('error_auroc', 'aurc', 'risk_at_90pct_coverage')], atol=1e-12, rtol=0)
            np.testing.assert_allclose(curves[curves['method'] == method]['risk'], risks, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(predictions[method], scores)
            cutoff = np.sort(scores)[int(np.ceil(.9 * len(scores))) - 1]
            acceptance = (scores < cutoff).astype(float)
            acceptance[scores == cutoff] = (int(np.ceil(.9 * len(scores))) - acceptance.sum()) / (scores == cutoff).sum()
            np.testing.assert_array_equal(predictions[method + '_acceptance_at_90pct'], acceptance)
            high_errors = errors & (x[:, 0] >= .99)
            expected = {'accepted_errors_at_90pct': np.sum(acceptance * errors),
                        'rejected_correct_at_90pct': np.sum((1 - acceptance) * (~errors)),
                        'high_msp_errors_rejected_at_90pct': np.sum((1 - acceptance) * high_errors)}
            for key, value in expected.items():
                np.testing.assert_allclose(metrics[method][key], value, atol=1e-12, rtol=0)
            if method in probabilities:
                p = probabilities[method]
                bins = np.minimum((p * 15).astype(int), 14)
                ece = sum(abs(np.sum(records['correct'][bins == b] - p[bins == b])) for b in range(15)) / len(p)
                q = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
                loss = -np.mean(records['correct'] * np.log(q) + errors * np.log1p(-q))
                np.testing.assert_allclose([metrics[method]['ece_15_bins'], metrics[method]['binary_log_loss']],
                                           [ece, loss], atol=1e-12, rtol=0)
        draw_file = read_arrays(run / name / 'bootstrap-draws.npz')
        draws, metadata = paired_bootstrap(records['correct'], score_map, records['targets'],
                                           repeats=config['bootstrap_repeats'], seed=config['bootstrap_seed'])
        np.testing.assert_array_equal(draws, draw_file['draws'])
        np.testing.assert_array_equal(list(score_map), draw_file['methods'])
        np.testing.assert_array_equal(metadata['metric_order'], draw_file['metrics'])
        if metadata['valid_replicates'] != config['bootstrap_repeats']:
            raise ValueError('Audit expects no dropped bootstrap draws.')
        reconstructed = replay_counts(records['targets'], config['bootstrap_repeats'], config['bootstrap_seed'])
        if counts is None:
            counts = reconstructed
            np.savez_compressed(output / 'reconstructed-bootstrap-counts.npz', counts=counts,
                                original_image_id=records['original_image_id'])
        else:
            np.testing.assert_array_equal(counts, reconstructed)
        selected = np.linspace(0, len(draws) - 1, 20, dtype=int)
        for row in selected:
            sample = np.repeat(np.arange(len(x)), counts[row])
            for column, scores in enumerate(score_map.values()):
                values, _ = independent_metrics(records['correct'][sample], scores[sample])
                np.testing.assert_allclose(values, draws[row, column], atol=1e-12, rtol=0)
        comparisons = json.loads((run / name / 'comparisons.json').read_text())
        if summary['comparisons'][name] != comparisons['comparisons']:
            raise ValueError(f'Summary disagrees with verified comparisons: {name}')
        for pair, values in comparisons['comparisons'].items():
            a, b = pair.split(' minus ')
            delta = draws[:, list(score_map).index(a)] - draws[:, list(score_map).index(b)]
            for column, key in enumerate(metadata['metric_order']):
                np.testing.assert_allclose(values[key]['delta'], metrics[a][key] - metrics[b][key], atol=1e-14, rtol=0)
                np.testing.assert_array_equal(values[key]['ci95'], np.quantile(delta[:, column], [.025, .975]))
        findings[name].update(bootstrap_replicates_replayed=len(draws), independent_bootstrap_checks=len(selected),
                              score_rows_replayed=len(x), methods_checked=len(score_map))
        trajectory.add('view_verified', view=name)
    with (run / 'metrics.csv').open(encoding='utf-8', newline='') as handle:
        actual_csv = list(csv.DictReader(handle))
    if actual_csv != [{key: '' if value is None else str(value) for key, value in row.items()} for row in expected_csv]:
        raise ValueError('Summary CSV disagrees with the independently checked metrics.')
    verify_run(run)
    result = {'run': str(run.resolve()), 'run_manifest_sha256': summary['manifest_sha256'],
              'audit_source_sha256': file_sha256(Path(__file__)), 'checks': findings,
              'paired_views_share_bootstrap_counts': True, 'reloaded_and_json_models_identical': True,
              'images_loaded': False, 'final_test_evaluated': False}
    finalize(output, result, trajectory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run.with_name(f'geometry-audit-{datetime.now():%Y%m%d-%H%M%S-%f}')
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=4):
        result = audit(args.run, output)
    print(json.dumps({'output': str(output), **result}, indent=2))


if __name__ == '__main__':
    main()
