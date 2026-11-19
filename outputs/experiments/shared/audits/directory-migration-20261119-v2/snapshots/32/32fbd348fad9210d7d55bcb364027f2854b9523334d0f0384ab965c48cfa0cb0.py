"""Measure frozen reliability pipelines; no fitting or new quality evaluation."""

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import platform
import subprocess
import time

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.train_confidnet import configure_torch
from src.baselines import baseline_error_scores
from src.confidnet_baseline import ConfidNetHead, frozen_teacher_forward
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize
from src.geometry_reliability import normalized_vectors
from src.models import build_classifier
from src.reliability_features import load_reliability_cache, make_reliability_features
from src.round2_reliability import fixed_views, stability_signals


ROOT = Path(__file__).resolve().parent.parent
ROUND2 = ROOT / 'outputs/reliability-round2-20261115-135444-151748'
ROUND1 = ROOT / 'outputs/geometry-round1-20261115-123353-109561'
TRAINING = ROOT / 'outputs/confidnet-r18-train-20261115-203353-588203'
EVALUATION = ROOT / 'outputs/confidnet-r18-evaluation-20261115-204509-932949'
METHODS = ('MSP', 'Margin', 'C-LR', 'ConfidNet-Head')
CONDITIONS = tuple(f'{dataset}_{view}' for dataset in
                   ('validation', 'cifar10_1', 'cifar10_2') for view in ('clean', 'augmented'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_member(directory, name):
    summary = read_json(directory / 'summary.json')
    assert file_sha256(directory / 'manifest.json') == summary['manifest_sha256']
    manifest = read_json(directory / 'manifest.json')
    path = directory / name
    key = next(k for k in manifest if (directory / k).resolve() == path.resolve())
    assert file_sha256(path) == manifest[key], path
    return path


class Pipeline:
    """Only the signals consumed by the selected method are computed."""

    def __init__(self, teacher, head, bundle, prototypes, thresholds):
        self.teacher, self.head = teacher, head
        self.bundle, self.prototypes, self.thresholds = bundle, prototypes, thresholds
        self.columns = bundle['columns']['C']
        self.mean = bundle['scaler'].mean_[self.columns]
        self.scale = bundle['scaler'].scale_[self.columns]
        self.device = next(teacher.parameters()).device

    def rm_score(self, logits, pooled, changed):
        raw = make_reliability_features(logits, pooled)
        predicted = logits.argmax(axis=1)
        similarity = normalized_vectors(pooled) @ self.prototypes.T
        own = similarity[np.arange(len(pooled)), predicted].copy()
        similarity[np.arange(len(pooled)), predicted] = -np.inf
        prototype_margin = own - similarity.max(axis=1)
        stable = stability_signals(logits, changed)
        x = np.column_stack((raw[:, :3], prototype_margin,
                             stable['probability_drop'], stable['mean_js']))
        return 1 - self.bundle['models']['C'].predict_proba((x - self.mean) / self.scale)[:, 1]

    @torch.inference_mode()
    def infer(self, method, images, details=False):
        # Input is a resident CPU uint8 NCHW tensor; preprocessing and transfers are timed.
        pixels = images.float() / 255
        inputs = (pixels * 2 - 1).to(self.device)
        pooled = changed = None
        if method in ('C-LR', 'ConfidNet-Head'):
            logits_t, pooled_t = frozen_teacher_forward(self.teacher, inputs)
            if method == 'ConfidNet-Head':
                score = -self.head(pooled_t).sigmoid().flatten().cpu().numpy()
            else:
                pooled = pooled_t.cpu().numpy()
            logits = logits_t.cpu().numpy()
        else:
            logits = self.teacher(inputs).cpu().numpy()
        if method == 'MSP':
            z = logits.astype(np.float64)
            shifted = z - z.max(axis=1, keepdims=True)
            log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            score = 1 - np.exp(log_p).max(axis=1)
        elif method == 'Margin':
            top = np.sort(logits.astype(np.float64), axis=1)[:, -2:]
            score = top[:, 0] - top[:, 1]
        elif method == 'C-LR':
            views = fixed_views(pixels)
            # Preserve the established sequential-view schedule (five backbone calls).
            changed = np.stack([self.teacher((views[:, j] * 2 - 1).to(self.device))
                                .cpu().numpy() for j in range(4)], axis=1)
            score = self.rm_score(logits, pooled, changed)
        elif method != 'ConfidNet-Head':
            raise ValueError(method)
        result = (logits.argmax(axis=1), score, score <= self.thresholds[method])
        if details:
            return result, (logits, pooled, changed)
        return result


def validate_pipeline(pipeline, pixels, records, historical_features, stability):
    indices = np.arange(128)
    raw_score = pipeline.rm_score(records['logits'][indices], records['pooled_features'][indices],
                                  stability[indices])
    expected = 1 - pipeline.bundle['models']['C'].predict_proba(
        pipeline.bundle['scaler'].transform(historical_features[indices])[:, pipeline.columns])[:, 1]
    np.testing.assert_allclose(raw_score, expected, rtol=0, atol=1e-12)
    cached_error = float(np.max(np.abs(raw_score - expected)))
    comparisons = {}
    for batch_size in (1, 128):
        data = pixels[:batch_size]
        outputs = {}
        for method in METHODS:
            pipeline.head.to(pipeline.device)
            result, (logits, pooled, changed) = pipeline.infer(method, data, details=True)
            outputs[method] = result
            if method in ('MSP', 'Margin'):
                reference = baseline_error_scores(logits)[method]
            elif method == 'C-LR':
                # Independent expression for prototype, per-view JS, scaling and LR.
                z = logits.astype(float)
                p, q = softmax(z, axis=1), softmax(changed.astype(float), axis=2)
                h = pooled.astype(float)
                h /= np.linalg.norm(h, axis=1, keepdims=True)
                sim = h @ pipeline.prototypes.T
                predicted = z.argmax(axis=1)
                own = sim[np.arange(batch_size), predicted].copy()
                sim[np.arange(batch_size), predicted] = -np.inf
                midpoint = (p[:, None] + q) / 2
                js = .5 * ((p[:, None] * np.log(p[:, None] / midpoint)).sum(2)
                           + (q * np.log(q / midpoint)).sum(2))
                top = np.sort(z, axis=1)[:, -2:]
                drop = p[np.arange(batch_size), predicted] - q[
                    np.arange(batch_size)[:, None], np.arange(4)[None], predicted[:, None]].mean(1)
                features = np.column_stack((p.max(1), -(p * np.log(p)).sum(1), top[:, 1] - top[:, 0],
                                            own - sim.max(1), drop, np.maximum(js.mean(1), 0)))
                a = (features - pipeline.mean) / pipeline.scale
                lr = pipeline.bundle['models']['C']
                linear = a @ lr.coef_[0] + lr.intercept_[0]
                reference = 1 - 1 / (1 + np.exp(-linear))
            else:
                with torch.inference_mode():
                    live_logits, live_pooled = frozen_teacher_forward(
                        pipeline.teacher, (data.float() / 255 * 2 - 1).to(pipeline.device))
                    reference = -pipeline.head(live_pooled).sigmoid().flatten().cpu().numpy()
                    np.testing.assert_array_equal(logits, live_logits.cpu().numpy())
            np.testing.assert_allclose(result[1], reference, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(result[2], reference <= pipeline.thresholds[method])
            comparisons[f'{method}/batch{batch_size}'] = float(np.max(np.abs(result[1] - reference)))
        for method in METHODS:
            np.testing.assert_array_equal(outputs[method][0], outputs['MSP'][0])
    pipeline.head.cpu()
    return {'cached_C_score_max_abs_difference': cached_error,
            'live_reference_score_max_abs_differences': comparisons,
            'live_predictions_agree_between_methods': True, 'threshold_decisions_match_reference': True}


def measure(pipeline, method, batches, iterations, warmup):
    pipeline.head.to(pipeline.device if method == 'ConfidNet-Head' else 'cpu')
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for i in range(warmup):
        pipeline.infer(method, batches[i % len(batches)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    milliseconds, checksum = [], 0.
    for i in range(iterations):
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        result = pipeline.infer(method, batches[i % len(batches)])
        torch.cuda.synchronize()
        milliseconds.append((time.perf_counter_ns() - started) / 1e6)
        checksum += float(result[1].sum())
        assert np.isfinite(result[1]).all()
    return {'milliseconds': milliseconds, 'checksum': checksum,
            'resident_allocated_mib': resident / 2**20,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}


def run(args, output, trajectory):
    if not torch.cuda.is_available():
        raise RuntimeError('This protocol requires CUDA; do not substitute a different device silently.')
    configure_torch()
    config_path = checked_member(ROUND2, 'config.json')
    prior = read_json(config_path)
    sources = [config_path, checked_member(ROUND2, 'models.joblib'), checked_member(ROUND1, 'prototypes.npz'),
               checked_member(TRAINING, 'head-best.pt'), checked_member(EVALUATION, 'frozen-protocol.json'),
               checked_member(ROUND2, 'reliability_train/features.npz'),
               checked_member(ROUND2, 'reliability_train/stability.npz'), Path(prior['checkpoint']),
               Path(prior['query_caches']['reliability_train']),
               Path(prior['data_dir']) / 'splits/cifar10-seed42.json']
    records, provenance = load_reliability_cache(sources[-2])
    assert file_sha256(sources[-3]) == provenance['checkpoint_sha256']
    assert file_sha256(sources[-1]) == provenance['split_manifest_sha256']
    checkpoint = torch.load(sources[-3], map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == 194
    assert checkpoint['config']['normalization'] == {'mean': [.5] * 3, 'std': [.5] * 3}
    teacher = build_classifier().to('cuda').eval().requires_grad_(False)
    teacher.load_state_dict(checkpoint['model_state_dict'], strict=True)
    head_state = torch.load(TRAINING / 'head-best.pt', map_location='cpu', weights_only=True)
    assert head_state['encoder'] is None
    head = ConfidNetHead().eval().requires_grad_(False)
    head.load_state_dict(head_state['head'], strict=True)
    bundle = joblib.load(ROUND2 / 'models.joblib')
    with np.load(ROUND1 / 'prototypes.npz', allow_pickle=False) as saved:
        prototypes = saved['prototypes'].copy()
    protocol = read_json(EVALUATION / 'frozen-protocol.json')
    pipeline = Pipeline(teacher, head, bundle, prototypes, protocol['thresholds'])
    dataset = CIFAR10(prior['data_dir'], train=True, download=False)
    ids = records['original_image_id'][:1024]
    pixels = torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy())
    splits = read_json(sources[-1])['indices']
    assert set(ids).issubset(splits['reliability_train'])
    assert not set(ids).intersection(splits['validation'])
    sources += [checked_member(EVALUATION, f'{name}/metrics.json') for name in CONDITIONS]
    sources += [Path(__file__).resolve()] + [ROOT / p for p in (
        'src/models.py', 'src/confidnet_baseline.py', 'src/round2_reliability.py',
        'src/geometry_reliability.py', 'src/reliability_features.py', 'src/baselines.py',
        'scripts/train_confidnet.py', 'src/evaluate_baselines.py', 'src/experiment_utils.py')]
    source_hashes = {str(p): file_sha256(p) for p in sources}
    gpu = torch.cuda.get_device_properties(0)
    config = {'kind': 'reliability-inference-cost-v1', 'mode': 'smoke' if args.smoke else 'full',
        'created_at': datetime.now().astimezone().isoformat(), 'methods': METHODS,
        'rounds': 1 if args.smoke else 3, 'iterations': {'1': 5 if args.smoke else 200,
        '128': 2 if args.smoke else 20}, 'warmup': {'1': 2 if args.smoke else 30,
        '128': 1 if args.smoke else 5}, 'order_seed': 20261130,
        'timing_images': 'first 1024 original Reliability Train IDs; labels not used for timing',
        'input': 'resident CPU uint8 NCHW; includes float conversion, normalization and CPU/GPU transfers',
        'schedule': 'C-LR uses five sequential backbone calls, with four deterministic views',
        'output': 'CPU predicted labels, error scores and frozen-threshold decisions',
        'excludes': ['disk IO', 'model loading', 'training', 'human review', 'queueing'],
        'gpu': gpu.name, 'gpu_total_mib': gpu.total_memory / 2**20, 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'python': platform.python_version(), 'platform': platform.platform(), 'torch_threads': 4,
        'blas_threads': 1, 'precision': 'float32 backbone/head, float64 NumPy reliability features',
        'tf32': False, 'cudnn_benchmark': False, 'cudnn_deterministic': True,
        'source_sha256': source_hashes, 'new_quality_evaluation': False, 'training_executed': False}
    write_json(output / 'config.json', config)
    np.save(output / 'timing-original-ids.npy', ids, allow_pickle=False)
    with np.load(ROUND2 / 'reliability_train/features.npz', allow_pickle=False) as a:
        historical_features = a['features'].copy()
        np.testing.assert_array_equal(a['original_image_id'], records['original_image_id'])
    with np.load(ROUND2 / 'reliability_train/stability.npz', allow_pickle=False) as a:
        stability = a['transformed_logits'].copy()
        np.testing.assert_array_equal(a['original_image_id'], records['original_image_id'])
    checks = validate_pipeline(pipeline, pixels, records, historical_features, stability)
    write_json(output / 'validation.json', checks)
    trajectory.add('pipeline_validated', **checks)
    samples, summaries = [], {}
    rng = np.random.default_rng(config['order_seed'])
    for repeat in range(config['rounds']):
        for batch_size in (1, 128):
            batches = list(pixels.split(batch_size))
            for method in rng.permutation(METHODS).tolist():
                measured = measure(pipeline, method, batches, config['iterations'][str(batch_size)],
                                   config['warmup'][str(batch_size)])
                item = {'repeat': repeat, 'batch_size': batch_size, 'method': method, **measured}
                samples.append(item)
                trajectory.add('measurement_completed', method=method, repeat=repeat,
                               batch_size=batch_size, mean_ms=float(np.mean(measured['milliseconds'])))
                print(json.dumps({k: v for k, v in item.items() if k not in ('milliseconds', 'checksum')}), flush=True)
    write_json(output / 'timing-samples.json', samples)
    for method in METHODS:
        summaries[method] = {}
        for batch_size in (1, 128):
            selected = [x for x in samples if x['method'] == method and x['batch_size'] == batch_size]
            values = np.concatenate([x['milliseconds'] for x in selected])
            summaries[method][str(batch_size)] = {
                'calls': len(values), 'p50_ms': float(np.quantile(values, .5)),
                'p95_ms': float(np.quantile(values, .95)), 'mean_ms': float(values.mean()),
                'images_per_second': float(batch_size * 1000 / values.mean()),
                'per_round_p95_ms': [float(np.quantile(x['milliseconds'], .95)) for x in selected],
                'per_round_mean_ms': [float(np.mean(x['milliseconds'])) for x in selected],
                'peak_allocated_mib': max(x['peak_allocated_mib'] for x in selected),
                'peak_reserved_mib': max(x['peak_reserved_mib'] for x in selected)}
    quality = {}
    for name in CONDITIONS:
        historical = read_json(EVALUATION / name / 'metrics.json')
        quality[name] = {}
        for method in METHODS:
            values = historical[method]
            n = sum(values['confusion_error_positive'].values())
            quality[name][method] = {'samples': n, 'accepted_errors_at_90pct': values['accepted_errors_at_90pct'],
                'risk90': values['risk_at_90pct_coverage'], 'frozen_coverage': values['frozen_coverage'],
                'frozen_accepted_errors': values['frozen_accepted_errors'], 'frozen_risk': values['frozen_risk']}
    write_json(output / 'historical-quality.json', quality)
    for name, value in teacher.state_dict().items():
        assert torch.equal(value.cpu(), checkpoint['model_state_dict'][name]), name
    for name, value in head.state_dict().items():
        assert torch.equal(value.cpu(), head_state['head'][name]), name
    assert all(file_sha256(Path(p)) == h for p, h in source_hashes.items())
    checks.update(model_states_unchanged=True, inputs_and_sources_unchanged=True)
    write_json(output / 'validation.json', checks)
    try:
        telemetry = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,temperature.gpu,power.draw,power.limit',
                                    '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        telemetry = None
    summary = {'status': 'completed', 'mode': config['mode'], 'device': gpu.name,
        'methods': summaries, 'parameter_counts': {'classifier': sum(x.numel() for x in teacher.parameters()),
        'ConfidNet-Head_extra': sum(x.numel() for x in head.parameters()), 'C-LR_extra': 7,
        'C-LR_prototype_scalars': int(prototypes.size)}, 'checks': checks, 'gpu_telemetry_after': telemetry,
        'quality_source': str(EVALUATION), 'quality_results_are_historical': True,
        'memory_note': 'PyTorch allocated/reserved peaks, including active weights; excludes CUDA context and other processes'}
    finalize(output, summary, trajectory)
    print(str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    name = 'rm-cost-smoke' if args.smoke else 'rm-cost-benchmark'
    output = ROOT / 'outputs' / f'{name}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    try:
        with threadpool_limits(limits=1, user_api='blas'):
            run(args, output, trajectory)
    except Exception as exc:
        trajectory.add('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
