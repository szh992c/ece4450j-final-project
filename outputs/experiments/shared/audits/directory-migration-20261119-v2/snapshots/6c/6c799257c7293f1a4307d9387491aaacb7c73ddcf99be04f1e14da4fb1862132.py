"""Replay round-three artifacts with independent ranks, decisions, features and inference."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, softmax, xlogy
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.audit_geometry_round1 import independent_metrics, replay_counts
from scripts.audit_reliability_round2 import independent_stability
from scripts.run_reliability_round3 import (
    augmented_pixels, assert_classifier_unchanged, read_arrays, setup_model, verify_hashes,
)
from src.augmentation import AUGMENTATION_SETTINGS
from src.evaluate_baselines import file_sha256
from src.experiment_utils import Trajectory, finalize, verify_run
from src.reliability_model import FIT_SETTINGS
from src.round3_reliability import BOOTSTRAP_SEED, DRAW_METRICS, METHODS, evaluate
from src.validation_cache import array_sha256


def check_new_features(records, bank, model, pixels, device):
    x, logits, vectors = records['features'], records['logits'], records['pooled_features'].astype(float)
    p = softmax(logits.astype(float), axis=1)
    top = np.sort(logits.astype(float), axis=1)[:, -2:]
    raw = np.column_stack([p.max(axis=1), -xlogy(p, p).sum(axis=1), top[:, 1]-top[:, 0]])
    np.testing.assert_allclose(raw, x[:, :3], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(logits.argmax(axis=1), records['predicted_labels'])
    np.testing.assert_array_equal(records['correct'], logits.argmax(axis=1) == records['targets'])
    drop, js = independent_stability(logits, records['transformed_logits'])
    np.testing.assert_allclose(np.column_stack([drop, js]), x[:, 6:], atol=1e-14, rtol=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarities = vectors @ bank['prototypes'].T
    pred = records['predicted_labels']
    own = similarities[np.arange(len(pred)), pred].copy()
    similarities[np.arange(len(pred)), pred] = -np.inf
    np.testing.assert_allclose(x[:, 3], own-similarities.max(axis=1), atol=1e-14, rtol=0)
    rows = np.linspace(0, len(x)-1, 32, dtype=int)
    independent_distances = np.empty((len(rows), 10))
    for label in range(10):
        scores = vectors[rows] @ bank['vectors'][bank['labels'] == label].T
        independent_distances[:, label] = (1-np.sort(scores, axis=1)[:, -20:]).mean(axis=1)
    np.testing.assert_allclose(independent_distances, records['class_mean_distances'][rows], atol=2e-14, rtol=0)
    own_dist = records['class_mean_distances'][np.arange(len(pred)), pred]
    other_dist = records['class_mean_distances'].copy()
    other_dist[np.arange(len(pred)), pred] = np.inf
    np.testing.assert_allclose(x[:, 4:6], np.column_stack([own_dist, other_dist.min(axis=1)-own_dist]), atol=1e-14, rtol=0)
    pixels = pixels[:128].numpy()
    views = np.stack([pixels[..., ::-1],
        np.pad(pixels, ((0, 0), (0, 0), (0, 0), (2, 0)), mode='reflect')[..., :32],
        np.clip(pixels*.9, 0, 1), np.clip(pixels*1.1, 0, 1)], axis=1)
    np.testing.assert_array_equal(records['base_pixel_sha256'][:128], [array_sha256(p) for p in pixels])
    np.testing.assert_array_equal(records['transformed_pixel_sha256'][:128],
                                  [[array_sha256(v) for v in row] for row in views])
    with torch.inference_mode():
        base = model(torch.from_numpy(pixels.copy()*2-1).to(device)).cpu().numpy()
        changed = np.stack([model(torch.from_numpy(views[:, j].copy()*2-1).to(device)).cpu().numpy()
                            for j in range(4)], axis=1)
    np.testing.assert_array_equal(base, logits[:128])
    np.testing.assert_array_equal(changed, records['transformed_logits'][:128])
    return {'feature_rows': len(x), 'neighbor_queries': len(rows), 'reinference_images': 640,
            'pixels_and_logits_identical': True}


def check_evaluation(run, name, result, bundle, params, thresholds, shared_counts):
    folder = run/name
    records = read_arrays(folder/'records.npz')
    counts = replay_counts(records['targets'], len(shared_counts), BOOTSTRAP_SEED)
    np.testing.assert_array_equal(counts, shared_counts)
    scores, metrics, comparisons, draws = evaluate(records, bundle, thresholds, counts)
    np.testing.assert_array_equal(draws, read_arrays(folder/'bootstrap.npz')['draws'])
    assert metrics == result['metrics'] == json.loads((folder/'metrics.json').read_text())
    assert comparisons == result['comparisons'] == json.loads((folder/'comparisons.json').read_text())
    saved = read_arrays(folder/'scores.npz')
    np.testing.assert_array_equal(saved['original_image_id'], records['original_image_id'])
    np.testing.assert_array_equal(saved['methods'], METHODS)
    np.testing.assert_array_equal(saved['error_scores'], np.column_stack(list(scores.values())))
    x, y = records['features'], records['correct']
    mean, scale = np.array(params['scaler_mean']), np.array(params['scaler_scale'])
    for method, model in params['models'].items():
        p = expit(((x-mean)/scale)[:, params['columns'][method]] @ np.array(model['coef'])+model['intercept'])
        np.testing.assert_array_equal(scores[method], 1-p)
    with (folder/'predictions.csv').open(encoding='utf-8', newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    curves = np.genfromtxt(folder/'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    errors = 1-y
    for j, (method, score) in enumerate(scores.items()):
        point, curve = independent_metrics(y, score)
        np.testing.assert_allclose(point, [metrics[method][key] for key in DRAW_METRICS[:3]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(curves[curves['method'] == method]['risk'], curve, atol=1e-14, rtol=0)
        accept = score <= thresholds[method]
        assert metrics[method]['frozen_accepted_errors'] == int(errors[accept].sum())
        assert metrics[method]['frozen_rejected_correct'] == int(y[~accept].sum())
        assert metrics[method]['frozen_coverage'] == accept.mean()
        assert metrics[method]['high_msp_errors_rejected_frozen'] == int(((x[:, 0] >= .99) & (y == 0) & ~accept).sum())
        expected_risk = float(errors[accept].mean()) if accept.any() else None
        assert metrics[method]['frozen_risk'] == expected_risk
        np.testing.assert_array_equal([float(row[method]) for row in csv_rows], score)
        np.testing.assert_array_equal([row[method+'_accepted_frozen'] == 'True' for row in csv_rows], accept)
        for i in range(20):
            indices = np.repeat(np.arange(len(y)), counts[i])
            independent, _ = independent_metrics(y[indices], score[indices])
            selected = accept[indices]
            independent = np.r_[independent, selected.mean(), errors[indices][selected].mean(),
                                errors[indices][selected].sum()]
            np.testing.assert_allclose(draws[i, j], independent, atol=1e-12, rtol=0, equal_nan=True)
    return {'score_rows': len(y), 'methods': len(METHODS), 'bootstrap_replays': len(counts),
            'independent_expanded_bootstrap_checks_per_method': 20, 'independent_json_model_predictions': True}


def audit(args, output, trajectory):
    run = args.run.resolve()
    summary = verify_run(run)
    config = json.loads((run/'config.json').read_text())
    external = config['kind'] == 'round3-external-v1'
    development = Path(config['development_run']) if external else run
    dev_summary = verify_run(development)
    dev_config = json.loads((development/'config.json').read_text())
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(config[group])
        verify_hashes(dev_config[group])
    for key in ('round1', 'round2', 'augmented_run'):
        verify_run(Path(dev_config[key]))
    if args.device != config['device']:
        raise ValueError('Exact inference audit requires original device.')
    protocol = json.loads((development/'frozen-protocol.json').read_text())
    assert file_sha256(development/'frozen-protocol.json') == summary['frozen_protocol_sha256']
    assert file_sha256(development/'models.joblib') == protocol['models_sha256']
    bundle = joblib.load(development/'models.joblib')
    params = json.loads((development/'models.json').read_text())
    clean = read_arrays(Path(dev_config['round2'])/'reliability_train/features.npz')
    aug = read_arrays(development/'train-augmented.npz')
    np.testing.assert_array_equal(clean['original_image_id'], aug['original_image_id'])
    np.testing.assert_array_equal(clean['targets'], aug['targets'])
    np.testing.assert_allclose(clean['features'].mean(axis=0), params['scaler_mean'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(clean['features'].std(axis=0), params['scaler_scale'], atol=1e-12, rtol=0)
    z = (np.concatenate([clean['features'], aug['features']])-params['scaler_mean'])/params['scaler_scale']
    refitted = LogisticRegression(**FIT_SETTINGS).fit(z[:, params['columns']['C-Augmented']],
        np.r_[clean['correct'], aug['correct']], sample_weight=np.full(12000, .5))
    np.testing.assert_array_equal(refitted.coef_, bundle['models']['C-Augmented'].coef_)
    np.testing.assert_array_equal(refitted.intercept_, bundle['models']['C-Augmented'].intercept_)
    assert params['train_originals'] == params['weight_sum'] == 6000 and params['train_rows'] == 12000
    validation_scores = read_arrays(development/'validation_clean/scores.npz')['error_scores']
    for i, name in enumerate(METHODS):
        assert np.sort(validation_scores[:, i])[3599] == protocol['thresholds'][name]
    model, state, bank = setup_model(dev_config, args.device)
    counts = read_arrays(run/'bootstrap-counts.npz')
    checks = {}
    if not external:
        dataset = CIFAR10(dev_config['data_dir'], train=True, download=False)
        pixels = augmented_pixels(dataset.data[aug['original_image_id'][:128]], aug['original_image_id'][:128],
                                  AUGMENTATION_SETTINGS['train_seed'])
        checks['train_augmented'] = check_new_features(aug, bank, model, pixels, args.device)
    for name, result in summary['results'].items():
        records = read_arrays(run/name/'records.npz')
        np.testing.assert_array_equal(records['original_image_id'], counts['original_image_id'])
        checks[name] = check_evaluation(run, name, result, bundle, params, protocol['thresholds'], counts['counts'])
        if external:
            data_dir = Path(dev_config['data_dir'])/'cifar10.1-v6'
            images = np.load(data_dir/'cifar10.1_v6_data.npy', allow_pickle=False)
            targets = np.load(data_dir/'cifar10.1_v6_labels.npy', allow_pickle=False)
            np.testing.assert_array_equal(records['targets'], targets)
            np.testing.assert_array_equal(records['original_image_id'], np.arange(100000, 102000))
            pixels = (torch.from_numpy(images[:128].transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean')
                      else augmented_pixels(images[:128], records['original_image_id'][:128], 20261116))
            checks[name].update(check_new_features(records, bank, model, pixels, args.device))
    assert_classifier_unchanged(model, state)
    finalize(output, {'run': str(run), 'run_manifest_sha256': summary['manifest_sha256'],
                      'audit_source_sha256': file_sha256(Path(__file__)),
                      'shared_audit_source_sha256': {
                          name: file_sha256(Path(__file__).with_name(name))
                          for name in ('audit_geometry_round1.py', 'audit_reliability_round2.py')},
                      'checks': checks, 'historical_dependency_manifests_verified': True,
                      'weighted_fit_reproduced': True, 'thresholds_verified': True,
                      'classifier_unchanged': True}, trajectory)
    print(json.dumps({'audit_passed': str(output), 'checks': checks}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = Path('outputs')/f'reliability-round3-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', run=str(args.run))
    with threadpool_limits(limits=4):
        audit(args, output, trajectory)


if __name__ == '__main__':
    main()
