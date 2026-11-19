"""Independently validate round-two distances, stability, predictions and bootstrap."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, softmax, xlogy
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.audit_geometry_round1 import independent_metrics, read_arrays, replay_counts
from scripts.run_reliability_round2 import PAIRS, base_pixels
from src.evaluate_baselines import file_sha256
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import predict_models as predict_round1
from src.models import build_classifier
from src.rm_evaluation import paired_bootstrap
from src.round2_reliability import FEATURE_NAMES, MODEL_COLUMNS, VIEW_NAMES, predict_models
from src.validation_cache import array_sha256


def independent_stability(base_logits, changed_logits):
    p, q = softmax(base_logits.astype(float), axis=1), softmax(changed_logits.astype(float), axis=2)
    predicted = base_logits.argmax(axis=1)
    drop = np.array([p[i, label] - q[i, :, label].mean() for i, label in enumerate(predicted)])
    midpoint = (p[:, None] + q) / 2
    entropy_base = -xlogy(p, p).sum(axis=1)
    entropy_changed = -xlogy(q, q).sum(axis=2)
    entropy_midpoint = -xlogy(midpoint, midpoint).sum(axis=2)
    js = (entropy_midpoint - .5 * (entropy_base[:, None] + entropy_changed)).mean(axis=1)
    return drop, np.maximum(js, 0)


def check_neighbors(vectors, labels, ids, records, distances):
    rows = np.linspace(1, len(records['correct']) - 2, 32, dtype=int)
    queries = records['pooled_features'][rows].astype(float)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    for label in range(10):
        members = np.flatnonzero(labels == label)
        scores = queries @ vectors[members].T
        for j, row in enumerate(rows):
            indices = np.lexsort((ids[members], -scores[j]))[:20]
            np.testing.assert_array_equal(ids[members[indices]], distances['neighbor_ids'][row, label])
            np.testing.assert_allclose(scores[j, indices], distances['neighbor_similarities'][row, label], atol=2e-14, rtol=0)
    np.testing.assert_allclose(distances['class_mean_distances'], (1 - distances['neighbor_similarities']).mean(axis=2), atol=1e-14, rtol=0)
    means = distances['class_mean_distances']
    predicted = records['predicted_labels']
    own = means[np.arange(len(means)), predicted]
    others = np.stack([np.min(np.delete(row, c)) for row, c in zip(means, predicted)])
    np.testing.assert_array_equal(own, distances['predicted_class_distance'])
    np.testing.assert_array_equal(others - own, distances['class_distance_margin'])
    return len(rows)


def check_pixels_and_inference(model, dataset, records, saved, device, augmented):
    # Reproduce one original-size batch to preserve inference arithmetic; fixed selection, no label filtering.
    n = 128
    pixels = base_pixels(dataset, records['original_image_id'][:n], augmented).numpy()
    independent_views = np.stack([pixels[..., ::-1],
        np.pad(pixels, ((0, 0), (0, 0), (0, 0), (2, 0)), mode='reflect')[..., :32],
        np.clip(pixels * .9, 0, 1), np.clip(pixels * 1.1, 0, 1)], axis=1)
    np.testing.assert_array_equal(saved['base_pixel_sha256'][:n], [array_sha256(row) for row in pixels])
    np.testing.assert_array_equal(saved['transformed_pixel_sha256'][:n],
                                  [[array_sha256(view) for view in row] for row in independent_views])
    with torch.inference_mode():
        base = model(torch.from_numpy(pixels.copy() * 2 - 1).to(device)).cpu().numpy()
        changed = np.stack([model(torch.from_numpy(independent_views[:, v].copy() * 2 - 1).to(device)).cpu().numpy()
                            for v in range(4)], axis=1)
    np.testing.assert_array_equal(base, saved['base_logits'][:n])
    np.testing.assert_array_equal(changed, saved['transformed_logits'][:n])
    return {'originals': n, 'forward_images': n * 5, 'logits_identical': True, 'pixel_hashes_identical': True}


def audit(run, output, device):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Round-two development replay and fixed original-order inference audit.')
    summary = verify_run(run)
    config = json.loads((run / 'config.json').read_text())
    if device != config['device']:
        raise ValueError('Exact inference replay requires the original device type.')
    for mapping in ('input_sha256', 'source_sha256'):
        for path, expected in config[mapping].items():
            if file_sha256(Path(path)) != expected:
                raise ValueError(f'Input/source checksum changed: {path}')
    previous = Path(config['round1'])
    verify_run(previous)
    reference = read_arrays(previous / 'reference-records.npz')
    ids, labels = reference['original_image_id'], reference['targets']
    vectors = reference['pooled_features'].astype(float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    checkpoint = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    model = build_classifier().to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    dataset = CIFAR10(config['data_dir'], train=True, download=False)
    bundle = joblib.load(run / 'models.joblib')
    previous_bundle = joblib.load(previous / 'models.joblib')
    parameters = json.loads((run / 'models.json').read_text())
    assert parameters['columns'] == MODEL_COLUMNS == summary['groups']
    assert parameters['feature_names'] == list(FEATURE_NAMES)
    mean, scale = np.array(parameters['scaler_mean']), np.array(parameters['scaler_scale'])
    findings, expected_csv, shared_counts = {}, [], None
    for name, path in config['query_caches'].items():
        records = read_arrays(path)
        folder = run / name
        features, distances, stable = [read_arrays(folder / f'{key}.npz') for key in ('features', 'distances', 'stability')]
        for saved in (features, distances, stable):
            np.testing.assert_array_equal(saved['original_image_id'], records['original_image_id'])
        for key in ('targets', 'correct', 'predicted_labels'):
            np.testing.assert_array_equal(features[key], records[key])
        np.testing.assert_array_equal(stable['view_names'], VIEW_NAMES)
        if np.intersect1d(ids, records['original_image_id']).size:
            raise ValueError('Reference/query originals overlap.')
        neighbor_queries = check_neighbors(vectors, labels, ids, records, distances)
        drop, js = independent_stability(records['logits'], stable['transformed_logits'])
        np.testing.assert_allclose(stable['probability_drop'], drop, atol=1e-14, rtol=0)
        np.testing.assert_allclose(stable['mean_js'], js, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(stable['base_logits'].argmax(axis=1), records['predicted_labels'])
        np.testing.assert_allclose(stable['base_logits'], records['logits'], atol=1e-5, rtol=1e-5)
        inference = check_pixels_and_inference(model, dataset, records, stable, device, name == 'validation_augmented')
        old_geometry = read_arrays(previous / f'{name}-geometry.npz')
        x = np.column_stack([records['features'][:, :3], old_geometry['prototype_margin'],
                             distances['predicted_class_distance'], distances['class_distance_margin'],
                             stable['probability_drop'], stable['mean_js']])
        np.testing.assert_array_equal(x, features['features'])
        predictions = predict_models(bundle, x)
        for method, params in parameters['models'].items():
            manual = expit(((x - mean) / scale)[:, MODEL_COLUMNS[method]] @ np.array(params['coef']) + params['intercept'])
            np.testing.assert_array_equal(manual, predictions[method])
        old_x = np.column_stack([x[:, :4], old_geometry['knn_agreement']])
        np.testing.assert_allclose(predictions['A'], predict_round1(previous_bundle, old_x)['RM-3+Prototype'], atol=1e-10, rtol=0)
        findings[name] = {'samples': len(x), 'independent_neighbor_queries': neighbor_queries,
                          'stability_signals_recomputed': len(x), 'inference': inference}
        if name == 'reliability_train':
            np.testing.assert_allclose(mean, x.mean(axis=0), atol=1e-13, rtol=0)
            expected_scale = x.std(axis=0)
            expected_scale[expected_scale == 0] = 1
            np.testing.assert_allclose(scale, expected_scale, atol=1e-13, rtol=0)
            assert bundle['scaler'].n_samples_seen_ == parameters['train_samples'] == len(x) == 6000
            continue
        probability = {'Constant': np.full(len(x), 1 - parameters['train_errors'] / parameters['train_samples']),
                       'MSP': x[:, 0], **predictions}
        scores = {'Constant': 1 - probability['Constant'], 'MSP': 1 - probability['MSP'],
                  'Margin': -x[:, 2], 'Prototype-only': -x[:, 3], **{m: 1 - predictions[m] for m in MODEL_COLUMNS}}
        saved_scores = read_arrays(folder / 'scores.npz')
        np.testing.assert_array_equal(saved_scores['method_names'], list(scores))
        np.testing.assert_array_equal(saved_scores['original_image_id'], records['original_image_id'])
        np.testing.assert_array_equal(saved_scores['error_scores'], np.column_stack(list(scores.values())))
        metrics = json.loads((folder / 'metrics.json').read_text())['methods']
        if summary['metrics'][name] != metrics:
            raise ValueError('Summary metrics differ from verified per-view records.')
        expected_csv.extend({'condition': name, 'method': method, **values} for method, values in metrics.items())
        curves = np.genfromtxt(folder / 'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        csv_scores = np.genfromtxt(folder / 'predictions.csv', delimiter=',', names=True, dtype=None, encoding='utf-8', deletechars='')
        np.testing.assert_array_equal(csv_scores['original_image_id'], records['original_image_id'])
        for j, key in enumerate(FEATURE_NAMES):
            np.testing.assert_array_equal(csv_scores[key], x[:, j])
        errors = 1 - records['correct']
        for method, values in scores.items():
            point, risk = independent_metrics(records['correct'], values)
            np.testing.assert_allclose(point, [metrics[method][key] for key in ('error_auroc', 'aurc', 'risk_at_90pct_coverage')], atol=1e-12, rtol=0)
            np.testing.assert_allclose(curves[curves['method'] == method]['risk'], risk, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(csv_scores[method], values)
            keep = int(np.ceil(.9 * len(values)))
            cutoff = np.sort(values)[keep - 1]
            acceptance = (values < cutoff).astype(float)
            acceptance[values == cutoff] = (keep - acceptance.sum()) / (values == cutoff).sum()
            np.testing.assert_array_equal(csv_scores[method + '_acceptance_at_90pct'], acceptance)
            high_error = (errors == 1) & (x[:, 0] >= .99)
            expected = {'accepted_errors_at_90pct': np.sum(acceptance * errors),
                        'rejected_correct_at_90pct': np.sum((1 - acceptance) * records['correct']),
                        'high_msp_errors': int(high_error.sum()),
                        'high_msp_errors_rejected_at_90pct': np.sum((1 - acceptance) * high_error)}
            for key, value in expected.items():
                np.testing.assert_allclose(metrics[method][key], value, atol=1e-12, rtol=0)
            if method in probability:
                p = probability[method]
                groups = np.minimum((p * 15).astype(int), 14)
                ece = sum(abs(np.sum(records['correct'][groups == b] - p[groups == b])) for b in range(15)) / len(x)
                q = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
                loss = -np.mean(records['correct'] * np.log(q) + errors * np.log1p(-q))
                np.testing.assert_allclose([metrics[method]['ece_15_bins'], metrics[method]['binary_log_loss']], [ece, loss], atol=1e-12, rtol=0)
        draw_file = read_arrays(folder / 'bootstrap-draws.npz')
        draws, metadata = paired_bootstrap(records['correct'], scores, records['targets'], repeats=config['bootstrap_repeats'], seed=config['bootstrap_seed'])
        np.testing.assert_array_equal(draws, draw_file['draws'])
        np.testing.assert_array_equal(list(scores), draw_file['methods'])
        np.testing.assert_array_equal(metadata['metric_order'], draw_file['metrics'])
        if len(draws) != config['bootstrap_repeats']:
            raise ValueError('Unexpected dropped bootstrap draws.')
        counts = replay_counts(records['targets'], config['bootstrap_repeats'], config['bootstrap_seed'])
        if shared_counts is None:
            shared_counts = counts
            paired_ids = records['original_image_id']
            np.savez_compressed(output / 'reconstructed-bootstrap-counts.npz', counts=counts, original_image_id=paired_ids)
        else:
            np.testing.assert_array_equal(counts, shared_counts)
            np.testing.assert_array_equal(paired_ids, records['original_image_id'])
        for row in np.linspace(0, len(draws) - 1, 20, dtype=int):
            sample = np.repeat(np.arange(len(x)), counts[row])
            for column, values in enumerate(scores.values()):
                point, _ = independent_metrics(records['correct'][sample], values[sample])
                np.testing.assert_allclose(point, draws[row, column], atol=1e-12, rtol=0)
        comparisons = json.loads((folder / 'comparisons.json').read_text())['comparisons']
        if summary['comparisons'][name] != comparisons:
            raise ValueError('Summary comparisons differ from the per-view records.')
        assert set(comparisons) == {f'{a} minus {b}' for a, b in PAIRS}
        for pair, values in comparisons.items():
            a, b = pair.split(' minus ')
            differences = draws[:, list(scores).index(a)] - draws[:, list(scores).index(b)]
            for column, key in enumerate(metadata['metric_order']):
                np.testing.assert_array_equal(values[key]['ci95'], np.quantile(differences[:, column], [.025, .975]))
                np.testing.assert_allclose(values[key]['delta'], metrics[a][key] - metrics[b][key], atol=1e-14, rtol=0)
        findings[name].update(score_rows_replayed=len(x), methods_checked=len(scores),
                              bootstrap_replicates_replayed=len(draws), independent_bootstrap_checks=20)
        trajectory.add('view_verified', view=name)
    with (run / 'metrics.csv').open(encoding='utf-8', newline='') as handle:
        if list(csv.DictReader(handle)) != [{key: '' if value is None else str(value) for key, value in row.items()} for row in expected_csv]:
            raise ValueError('Combined CSV differs from the independently verified metrics.')
    for key, value in model.state_dict().items():
        if not torch.equal(value.cpu(), checkpoint['model_state_dict'][key]):
            raise RuntimeError(f'Classifier changed during audit: {key}')
    verify_run(run)
    result = {'run': str(run.resolve()), 'run_manifest_sha256': summary['manifest_sha256'],
              'audit_source_sha256': file_sha256(Path(__file__)),
              'shared_audit_source_sha256': file_sha256(Path(__file__).with_name('audit_geometry_round1.py')),
              'checks': findings, 'paired_views_share_bootstrap_counts': True,
              'models_reloaded_and_json_verified': True, 'classifier_state_unchanged': True,
              'final_test_evaluated': False}
    finalize(output, result, trajectory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run.with_name(f'reliability-round2-audit-{datetime.now():%Y%m%d-%H%M%S-%f}')
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=4):
        result = audit(args.run, output, args.device)
    print(json.dumps({'output': str(output), **result}, indent=2))


if __name__ == '__main__':
    main()
