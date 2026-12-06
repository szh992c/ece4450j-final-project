"""Unified CPU-to-CPU GPU inference timing for Round 27 Phase 2 (batch 1 / batch 128)."""

from collections.abc import Sequence
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_csv, write_json
from .models import build_classifier
from .round14_data import read_json, verify_split
from .round14_execution import gpu_settings, inference_precision
from .round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from .round15_training import predict
from .round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from .round27_mechanisms import (calibrate_sirc_gate, fit_clean_centroids,
                                 sirc_risk_scores, sirc_shift_scores)
from .round27_sirc_eval import ROUND16_TRAINING
from .round27_training import ALLOWED_SEEDS, build_variant_model
from .sure_round23 import paired_timing_interval, timing_summary
from .sure_training import build_sure


TIMED_METHODS = (
    'r16_msp',
    'r16_ensemble',
    'r16_sure',
    'sure_apr_msp',
    'sure_apr_sirc_norm',
)


def _resolve_sure_apr_dir(runs_dirs: Sequence[Path], seed: int) -> Path:
    for base in runs_dirs:
        cand = Path(base) / f'sure_apr-seed-{seed}'
        if (cand / 'summary.json').exists():
            return cand
    raise FileNotFoundError(f'Missing completed sure_apr run for seed {seed} in {[str(p) for p in runs_dirs]}')


def build_timing_workload(num_originals: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Select class-balanced originals across Clean + 12 CIFAR-10-C domains, interleaved per original."""
    if num_originals % 10 != 0 or num_originals <= 0:
        raise ValueError('num_originals must be a positive multiple of 10.')
    per_class = num_originals // 10
    clean_pixels, clean_ids, clean_targets, _ = domain_rows('cifar-clean')
    keys = np.asarray(tie_keys(clean_ids))
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(clean_targets == label)
        selected.extend(sorted(candidates, key=lambda idx: keys[idx])[:per_class])
    rows = np.asarray(selected, dtype=np.int64)
    if len(rows) != num_originals or len(np.unique(rows)) != num_originals:
        raise ValueError('Timing sample originals must be distinct.')

    per_domain = [np.ascontiguousarray(clean_pixels[rows].transpose(0, 3, 1, 2))]
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        per_domain.append(np.ascontiguousarray(px[rows].transpose(0, 3, 1, 2)))

    # Shape (num_originals, 13, 3, 32, 32) -> (13 * num_originals, 3, 32, 32)
    # so index `i` corresponds to original `i // 13` (matches paired_timing_interval).
    stacked = np.stack(per_domain, axis=1)
    views = np.ascontiguousarray(stacked.reshape(num_originals * 13, 3, 32, 32))
    return views, clean_ids[rows]


@torch.inference_mode()
def timing_infer(method: str, models: list[torch.nn.Module], pixels_u8: np.ndarray,
                 device: str = 'cuda', sirc_gate: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Unified CPU uint8 NCHW -> CPU (prediction, risk_score) inference contract."""
    values = np.asarray(pixels_u8)
    if values.dtype != np.uint8 or values.ndim != 4 or values.shape[1:] != (3, 32, 32):
        raise ValueError('Timing contract requires CPU uint8 NCHW (B, 3, 32, 32) pixels.')
    tensor = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    x = ((tensor.float() / 255.0) - 0.5) / 0.5

    if method == 'r16_ensemble':
        probs = torch.stack([torch.softmax(m(x).float(), dim=1) for m in models], dim=0).mean(dim=0)
        msp, pred = probs.max(dim=1)
        risk = 1.0 - msp
    elif method == 'sure_apr_sirc_norm':
        if sirc_gate is None:
            raise ValueError('sure_apr_sirc_norm requires calibrated sirc_gate.')
        m = models[0]
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
        h = m.avgpool(h).flatten(1)
        logits = m.fc(h)
        probs = torch.softmax(logits.float(), dim=1)
        msp, pred = probs.max(dim=1)
        s2 = torch.linalg.norm(h.float(), dim=1)
        base = (1.0 - msp).clamp_min(1e-12)
        exp_term = torch.exp((-float(sirc_gate['a']) * (s2 - float(sirc_gate['b']))).clamp(-30.0, 30.0))
        risk = base * (1.0 + exp_term)
    else:
        logits = models[0](x)
        probs = torch.softmax(logits.float(), dim=1)
        msp, pred = probs.max(dim=1)
        risk = 1.0 - msp

    return pred.cpu().numpy().astype(np.int64), risk.float().cpu().numpy()


def _load_method_models(method: str, seed: int, runs_dirs: Sequence[Path],
                        train_pixels: np.ndarray, train_targets: np.ndarray,
                        val_pixels: np.ndarray) -> tuple[list[torch.nn.Module], list[dict], dict | None]:
    group = (seed - 42) // 100
    if method == 'r16_msp':
        ckpt_path = TRAINING / f'group-{group}/main-{seed}/best.pt'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model = build_classifier().to('cuda').eval().requires_grad_(False)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        return [model], [ckpt['model_state_dict']], None
    if method == 'r16_ensemble':
        models, expected = [], []
        for role, offset in (('main', 0), ('aux-A', 1), ('aux-B', 2)):
            ckpt_path = TRAINING / f'group-{group}/{role}-{seed + offset}/best.pt'
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model = build_classifier().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            models.append(model)
            expected.append(ckpt['model_state_dict'])
        return models, expected, None
    if method == 'r16_sure':
        ckpt_path = ROUND16_TRAINING / f'seed-{seed}/best.pt'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model = build_sure().to('cuda').eval().requires_grad_(False)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        return [model], [ckpt['model_state_dict']], None
    if method in ('sure_apr_msp', 'sure_apr_sirc_norm'):
        train_dir = _resolve_sure_apr_dir(runs_dirs, seed)
        ckpt = torch.load(train_dir / 'best.pt', map_location='cpu', weights_only=True)
        model = build_variant_model('sure_apr').to('cuda').eval().requires_grad_(False)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        gate = None
        if method == 'sure_apr_sirc_norm':
            _, train_feats = predict(model, train_pixels, batch_size=256, pooled=True)
            centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)
            _, val_feats = predict(model, val_pixels, batch_size=256, pooled=True)
            val_shifts = sirc_shift_scores(val_feats, centroids)
            gate = calibrate_sirc_gate(val_shifts['sirc_norm'])
        return [model], [ckpt['model_state_dict']], gate
    raise ValueError(f'Unknown timing method: {method}')


def _probe_isolated_peak_mib(method: str, seed: int, runs_dirs: Sequence[Path],
                             train_pixels: np.ndarray, train_targets: np.ndarray,
                             val_pixels: np.ndarray, probe_batch: np.ndarray) -> float:
    models, _, gate = _load_method_models(method, seed, runs_dirs, train_pixels, train_targets, val_pixels)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    timing_infer(method, models, probe_batch, 'cuda', gate)
    torch.cuda.synchronize()
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    del models
    torch.cuda.empty_cache()
    return peak_mib


def run_timing_benchmark(runs_dirs: Sequence[Path], output_dir: Path,
                         seeds: Sequence[int] = ALLOWED_SEEDS,
                         num_originals: int = 200, repeats: int = 3,
                         warmup_batches: int = 50, order_seed: int = 20261206) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and (output_dir / 'timing-summary.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed timing: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Round 27 timing requires CUDA.')

    gpu_settings()
    split = verify_split(read_json(SOURCES / 'split-manifest.json'))
    train_ids = np.asarray(split['train'], np.int64)
    val_ids = np.asarray(split['validation'], np.int64)
    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_targets = np.asarray(cifar_train.targets, np.int64)[train_ids]
    train_pixels = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_pixels = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))

    views, chosen_ids = build_timing_workload(num_originals=num_originals)
    np.savez_compressed(output_dir / 'workload-ids.npz', ids=chosen_ids)

    batches = {
        1: [(i, i + 1) for i in range(len(views))],
        128: [(begin, min(begin + 128, len(views))) for begin in range(0, len(views), 128)],
    }

    rng = np.random.default_rng(order_seed)
    all_raw = []
    per_seed_method = {}
    paired_intervals_by_seed = {}

    with WakeGuard():
        for seed in seeds:
            # 1. Isolated peak CUDA memory probe (batch 128) per method
            peak_mib = {}
            for method in TIMED_METHODS:
                peak_mib[method] = _probe_isolated_peak_mib(
                    method, seed, runs_dirs, train_pixels, train_targets, val_pixels, views[:128]
                )

            # 2. Load all 5 methods for interleaved timing on this seed
            loaded = {}
            for method in TIMED_METHODS:
                models, expected, gate = _load_method_models(
                    method, seed, runs_dirs, train_pixels, train_targets, val_pixels
                )
                loaded[method] = (models, expected, gate)

            # Verify SIRC-Norm matches offline reference on probe batch
            _, _, sirc_gate = loaded['sure_apr_sirc_norm']
            pred_msp, _ = timing_infer('sure_apr_msp', loaded['sure_apr_msp'][0], views[:16], 'cuda')
            pred_sirc, score_sirc = timing_infer('sure_apr_sirc_norm', loaded['sure_apr_sirc_norm'][0],
                                                 views[:16], 'cuda', sirc_gate)
            np.testing.assert_array_equal(pred_msp, pred_sirc)
            logits_ref, feats_ref = predict(loaded['sure_apr_sirc_norm'][0][0], views[:16], batch_size=16, pooled=True)
            probs_ref = torch.softmax(torch.from_numpy(logits_ref).double(), dim=1).numpy()
            shifts_ref = sirc_shift_scores(feats_ref, np.zeros((10, feats_ref.shape[1])))
            score_ref = sirc_risk_scores(probs_ref, shifts_ref['sirc_norm'], sirc_gate['a'], sirc_gate['b'])
            np.testing.assert_allclose(score_sirc, score_ref, rtol=1e-5, atol=1e-5)

            # Warmup
            for method in TIMED_METHODS:
                models, _, gate = loaded[method]
                for size in (1, 128):
                    for idx in range(warmup_batches):
                        begin, end = batches[size][idx % len(batches[size])]
                        timing_infer(method, models, views[begin:end], 'cuda', gate)

            seed_records = {m: [] for m in TIMED_METHODS}
            for repeat in range(repeats):
                method_order = list(TIMED_METHODS)
                rng.shuffle(method_order)
                for method in method_order:
                    models, _, gate = loaded[method]
                    for size in (1, 128):
                        for begin, end in batches[size]:
                            torch.cuda.synchronize()
                            started = perf_counter()
                            timing_infer(method, models, views[begin:end], 'cuda', gate)
                            torch.cuda.synchronize()
                            elapsed = perf_counter() - started
                            rec = {
                                'seed': seed,
                                'method': method,
                                'batch_size': size,
                                'repeat': repeat,
                                'begin': begin,
                                'end': end,
                                'rows': int(end - begin),
                                'seconds': elapsed,
                            }
                            seed_records[method].append(rec)
                            all_raw.append(rec)

            # Verify bit-exact weight and BN preservation
            for method, (models, expected, _) in loaded.items():
                for m, exp_state in zip(models, expected):
                    for k, val in m.state_dict().items():
                        if not torch.equal(val.cpu(), exp_state[k]):
                            raise RuntimeError(f'Timing mutated state {k} for {method} seed {seed}.')

            for method in TIMED_METHODS:
                s = timing_summary(seed_records[method], num_originals, repeats)
                b128 = np.asarray([r['seconds'] for r in seed_records[method] if r['batch_size'] == 128])
                s['batch128_mean_ms'] = float(b128.mean() * 1000.0)
                s['batch128_p95_ms'] = float(np.percentile(b128, 95) * 1000.0)
                s['peak_cuda_allocated_mib'] = peak_mib[method]
                s['peak_cuda_allocated_gib'] = peak_mib[method] / 1024.0
                per_seed_method[f'{seed}/{method}'] = s

            # Paired batch-1 intervals per seed
            pairs = (
                ('sure_apr_sirc_norm', 'sure_apr_msp'),
                ('sure_apr_sirc_norm', 'r16_sure'),
                ('sure_apr_sirc_norm', 'r16_ensemble'),
                ('sure_apr_msp', 'r16_msp'),
            )
            for cand, base in pairs:
                ref = [r for r in seed_records[base] if r['batch_size'] == 1]
                can = [r for r in seed_records[cand] if r['batch_size'] == 1]
                paired_intervals_by_seed[f'{seed}/{cand}_minus_{base}'] = paired_timing_interval(
                    ref, can, num_originals, repeats
                )

            del loaded
            torch.cuda.empty_cache()
            print(json.dumps({'event': 'round27_timing_seed_done', 'seed': seed}), flush=True)

    # Aggregate 5-seed mean summary per method
    method_means = {}
    for method in TIMED_METHODS:
        entries = [per_seed_method[f'{seed}/{method}'] for seed in seeds]
        method_means[method] = {
            k: float(np.mean([e[k] for e in entries]))
            for k in (
                'batch1_mean_ms', 'batch1_p95_ms', 'batch128_mean_ms', 'batch128_p95_ms',
                'batch128_throughput_images_per_second', 'peak_cuda_allocated_mib', 'peak_cuda_allocated_gib',
            )
        }

    # Pooled paired intervals across all seeds (each original's delta averaged over repeats * seeds)
    pooled_intervals = {}
    for cand, base in (
        ('sure_apr_sirc_norm', 'sure_apr_msp'),
        ('sure_apr_sirc_norm', 'r16_sure'),
        ('sure_apr_sirc_norm', 'r16_ensemble'),
        ('sure_apr_msp', 'r16_msp'),
    ):
        ref = [{'repeat': r['seed'] * 10 + r['repeat'], 'begin': r['begin'], 'batch_size': 1, 'seconds': r['seconds']}
               for r in all_raw if r['method'] == base and r['batch_size'] == 1]
        can = [{'repeat': r['seed'] * 10 + r['repeat'], 'begin': r['begin'], 'batch_size': 1, 'seconds': r['seconds']}
               for r in all_raw if r['method'] == cand and r['batch_size'] == 1]
        pooled_intervals[f'{cand}_minus_{base}'] = paired_timing_interval(
            ref, can, num_originals, repeats * len(seeds)
        )

    write_csv(output_dir / 'timing-requests.csv', all_raw)
    summary = {
        'kind': 'round27-phase2-timing-v1',
        'seeds': list(seeds),
        'methods': list(TIMED_METHODS),
        'gpu': torch.cuda.get_device_name(),
        'precision': inference_precision(),
        'boundary': 'CPU uint8 NCHW (3,32,32) -> GPU normalize + forward -> CPU prediction and risk score',
        'num_originals': num_originals,
        'views_per_repeat': len(views),
        'repeats_per_seed': repeats,
        'warmup_batches': warmup_batches,
        'total_requests': len(all_raw),
        'method_means': method_means,
        'per_seed_method': per_seed_method,
        'pooled_paired_intervals_batch1': pooled_intervals,
        'per_seed_paired_intervals_batch1': paired_intervals_by_seed,
    }
    write_json(output_dir / 'timing-summary.json', summary)
    return summary
