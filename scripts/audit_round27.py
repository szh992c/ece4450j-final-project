"""Independent recomputation audit for Round 27 Phase 2 (training provenance, SIRC/B3 metrics, and GPU timing)."""

import argparse
from collections.abc import Sequence
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torchvision.datasets import CIFAR10

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.models import build_classifier
from src.round14_data import array_digest, read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from src.round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from src.round27_sirc_eval import ROUND16_TRAINING
from src.round27_training import ALLOWED_SEEDS, build_variant_model
from src.sure_training import build_sure


def _sha256_tie_keys(ids: np.ndarray) -> np.ndarray:
    return np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])


def _independent_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _independent_ece15(correct: np.ndarray, msp: np.ndarray) -> float:
    bins = np.minimum(np.floor(msp * 15.0).astype(np.int64), 14)
    total = 0.0
    n = float(len(correct))
    for b in range(15):
        mask = bins == b
        if np.any(mask):
            total += abs(float(correct[mask].mean()) - float(msp[mask].mean())) * (float(mask.sum()) / n)
    return float(total)


def _independent_b3_metrics(ids: np.ndarray, targets: np.ndarray, probs: np.ndarray, scores: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    correct = preds == targets
    errors = (~correct).astype(np.int64)
    msp = probs.max(axis=1)
    n = len(ids)
    keys = _sha256_tie_keys(ids)
    order = sorted(range(n), key=lambda i: (float(scores[i]), str(keys[i])))
    ordered_errors = errors[order]
    cum_errors = np.cumsum(ordered_errors)
    prefix_risk = cum_errors / np.arange(1, n + 1, dtype=np.float64)

    def risk_at(cov: float) -> float:
        keep = int(np.ceil(cov * n))
        return float(ordered_errors[:keep].sum()) / float(keep)

    hc99 = msp >= 0.99
    hc95 = msp >= 0.95
    return {
        'accuracy': float(correct.mean()),
        'ece_15_bins': _independent_ece15(correct, msp),
        'error_auroc': float(roc_auc_score(errors, scores)),
        'aurc': float(prefix_risk.mean()),
        'risk_at_80': risk_at(0.80),
        'risk_at_90': risk_at(0.90),
        'risk_at_95': risk_at(0.95),
        'total_errors': int(errors.sum()),
        'hc99_errors': int((hc99 & (errors == 1)).sum()),
        'hc99_predictions': int(hc99.sum()),
        'hc95_errors': int((hc95 & (errors == 1)).sum()),
        'hc95_predictions': int(hc95.sum()),
    }


@torch.inference_mode()
def _forward_logits_and_pooled(model: torch.nn.Module, pixels_nchw_u8: np.ndarray, batch_size: int = 256):
    model.eval()
    device = next(model.parameters()).device
    logits_list, feats_list = [], []
    for begin in range(0, len(pixels_nchw_u8), batch_size):
        # Match predict(): normalize uint8 on CPU to IEEE float32 before moving to CUDA.
        x = (torch.as_tensor(pixels_nchw_u8[begin:begin + batch_size]).to(torch.float32) / 255.0 - 0.5) / 0.5
        x = x.to(device=device, dtype=torch.float32)
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
        h = model.avgpool(h).flatten(1)
        z = model.fc(h)
        feats_list.append(h.cpu().numpy())
        logits_list.append(z.cpu().numpy())
    return np.concatenate(logits_list), np.concatenate(feats_list)


def _resolve_run_dir(runs_dirs: Sequence[Path], variant: str, seed: int) -> Path:
    for base in runs_dirs:
        cand = Path(base) / f'{variant}-seed-{seed}'
        if (cand / 'summary.json').exists():
            return cand.resolve()
    raise FileNotFoundError(f'Missing completed run for {variant} seed {seed}')


def audit_training_runs(runs_dirs: Sequence[Path], seeds: Sequence[int], variants: Sequence[str],
                        val_pixels_gpu: torch.Tensor, val_labels_gpu: torch.Tensor) -> dict:
    split_path = SOURCES / 'split-manifest.json'
    split_sha = digest(split_path)
    split = verify_split(read_json(split_path))
    expected_train_sha = array_digest(np.asarray(split['train'], np.int64))
    expected_val_sha = array_digest(np.asarray(split['validation'], np.int64))

    checked = {}
    for variant in variants:
        for s in seeds:
            run_dir = _resolve_run_dir(runs_dirs, variant, s)
            cfg = read_json(run_dir / 'config.json')
            summary = read_json(run_dir / 'summary.json')
            history = read_json(run_dir / 'history.json')

            assert cfg['clean_training_only'] is True and summary['clean_training_only'] is True
            assert cfg['test_data_used'] is False and summary['test_data_used'] is False
            assert cfg['split_sha256'] == split_sha
            assert cfg['train_samples'] == 38992 and cfg['validation_samples'] == 3901
            assert cfg['train_ids_sha256'] == expected_train_sha
            assert cfg['validation_ids_sha256'] == expected_val_sha
            with np.load(run_dir / 'training-ids.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['train'], np.asarray(split['train'], np.int64))
                np.testing.assert_array_equal(z['validation'], np.asarray(split['validation'], np.int64))

            ckpt_path = run_dir / 'best.pt'
            actual_ckpt_sha = digest(ckpt_path)
            assert actual_ckpt_sha == summary['checkpoint_sha256']
            assert len(history) == summary['epochs'] == 200
            expected_best_epoch = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
            assert summary['selected_epoch'] == expected_best_epoch
            expected_model_type = 'online' if expected_best_epoch <= 120 else 'SWA'
            assert summary['selected_model'] == expected_model_type

            group = (s - 42) // 100
            old_cfg = read_json(TRAINING / f'group-{group}/main-{s}/config.json')
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(s)
                ref = build_classifier()
            ref_sum = hashlib.sha256()
            for k, v in sorted(ref.state_dict().items()):
                ref_sum.update(k.encode())
                ref_sum.update(memoryview(np.ascontiguousarray(v.cpu().numpy())).cast('B'))
            assert ref_sum.hexdigest() == old_cfg['initial_state_sha256']

            # Reload best.pt and verify validation accuracy/loss replay under training cuDNN precision
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model = build_variant_model(variant).to('cuda')
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            model.eval().requires_grad_(False)
            prev_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = True
            total_loss = torch.zeros((), dtype=torch.float64, device=val_pixels_gpu.device)
            correct = 0
            try:
                with torch.inference_mode():
                    for begin in range(0, len(val_pixels_gpu), 128):
                        x = (val_pixels_gpu[begin:begin + 128].to(torch.float32) / 255.0 - 0.5) / 0.5
                        y = val_labels_gpu[begin:begin + 128]
                        logits = model(x)
                        total_loss += torch.nn.functional.cross_entropy(logits, y, reduction='sum').double()
                        correct += int((logits.argmax(1) == y).sum().item())
            finally:
                torch.backends.cudnn.allow_tf32 = prev_tf32
            val_acc = correct / len(val_pixels_gpu)
            val_loss = float(total_loss.item() / len(val_pixels_gpu))
            assert abs(val_acc - summary['validation']['accuracy']) <= 1e-12
            assert abs(val_loss - summary['validation']['loss']) <= 1e-7

            checked[f'{variant}_seed_{s}'] = {
                'run_dir': run_dir.resolve().relative_to(ROOT.resolve()).as_posix(),
                'checkpoint_sha256': actual_ckpt_sha,
                'selected_epoch': expected_best_epoch,
                'selected_model': expected_model_type,
                'val_accuracy_replay': val_acc,
                'training_seconds': summary['training_seconds'],
            }
    return checked


def audit_evaluation(eval_dir: Path, runs_dirs: Sequence[Path], val_pixels_nchw: np.ndarray) -> dict:
    eval_summary = read_json(eval_dir / 'summary.json')
    seeds = eval_summary['seeds']
    variants = eval_summary['variants']
    include_r16_sirc = bool(eval_summary.get('include_r16_sirc', False))

    with (eval_dir / 'metrics.csv').open('r', encoding='utf-8', newline='') as f:
        csv_rows = list(csv.DictReader(f))
    lookup = {(int(r['seed']), r['domain'], r['method']): r for r in csv_rows}

    clean_pixels, clean_ids, clean_targets, _ = domain_rows('cifar-clean')
    all_domains = [('cifar-clean', np.ascontiguousarray(clean_pixels.transpose(0, 3, 1, 2)))]
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        all_domains.append((dom, np.ascontiguousarray(px.transpose(0, 3, 1, 2))))

    max_float_diff = 0.0
    int_mismatches = 0
    rows_verified = 0
    max_gate_diff = 0.0

    def verify_model(method_prefix: str, ckpt_path: Path, model_builder, seed: int, calib_key: str,
                     check_centroid: bool = False):
        nonlocal max_float_diff, int_mismatches, rows_verified, max_gate_diff
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model = model_builder().to('cuda').eval().requires_grad_(False)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Independent SIRC-Norm gate calibration on Clean Validation
        _, val_feats = _forward_logits_and_pooled(model, val_pixels_nchw, batch_size=256)
        val_norms = np.linalg.norm(val_feats.astype(np.float64), axis=1)
        mean = float(val_norms.mean())
        std = float(val_norms.std(ddof=0))
        a, b = 1.0 / std, mean - std
        if 'calibration' in eval_summary and calib_key in eval_summary['calibration']:
            rec_gate = eval_summary['calibration'][calib_key]['gates']['sirc_norm']
            max_gate_diff = max(max_gate_diff, abs(a - rec_gate['a']), abs(b - rec_gate['b']))

        for dom_name, dom_nchw in all_domains:
            logits, feats = _forward_logits_and_pooled(model, dom_nchw, batch_size=256)
            probs = _independent_softmax(logits)
            msp_vals = probs.max(axis=1)
            msp_risk = 1.0 - msp_vals
            norms = np.linalg.norm(feats.astype(np.float64), axis=1)
            sirc_norm_risk = np.maximum(1.0 - msp_vals, 1e-12) * (1.0 + np.exp(np.clip(-a * (norms - b), -30.0, 30.0)))

            method_pairs = [(f'{method_prefix}_msp', msp_risk), (f'{method_prefix}_sirc_norm', sirc_norm_risk)]
            if method_prefix == 'r16_sure':
                method_pairs = [('r16_sure_sirc_norm', sirc_norm_risk)]

            for m_name, sc in method_pairs:
                recomputed = _independent_b3_metrics(clean_ids, clean_targets, probs, sc)
                recorded = lookup[(seed, dom_name, m_name)]
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
                    max_float_diff = max(max_float_diff, abs(recomputed[k] - float(recorded[k])))
                for k in ('total_errors', 'hc99_errors', 'hc99_predictions', 'hc95_errors', 'hc95_predictions'):
                    if recomputed[k] != int(recorded[k]):
                        int_mismatches += 1
                rows_verified += 1

        for k, val in model.state_dict().items():
            if not torch.equal(before[k], val.cpu()):
                raise RuntimeError(f'Model state {k} mutated during inference audit.')

    for variant in variants:
        for s in seeds:
            run_dir = _resolve_run_dir(runs_dirs, variant, s)
            verify_model(variant, run_dir / 'best.pt', lambda v=variant: build_variant_model(v),
                         s, f'{variant}_seed_{s}')

    if include_r16_sirc:
        for s in seeds:
            verify_model('r16_sure', ROUND16_TRAINING / f'seed-{s}/best.pt', build_sure,
                         s, f'r16_sure_seed_{s}')

    # Re-aggregate summary_table and high_confidence_totals from metrics.csv
    all_methods = sorted({r['method'] for r in csv_rows})
    max_agg_diff = 0.0
    for split_name, fn in (('clean', lambda r: r['domain'] == 'cifar-clean'),
                           ('corrupted_12_macro', lambda r: r['domain'] != 'cifar-clean'),
                           ('gaussian_noise_3', lambda r: r['domain'] == 'gaussian_noise-3')):
        for m in all_methods:
            sub = [r for r in csv_rows if r['method'] == m and fn(r)]
            for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
                agg = float(np.mean([float(r[k]) for r in sub]))
                max_agg_diff = max(max_agg_diff, abs(agg - eval_summary['summary_table'][split_name][m][k]))
            if 'high_confidence_totals' in eval_summary:
                hc = eval_summary['high_confidence_totals'][split_name][m]
                assert sum(int(r['hc99_errors']) for r in sub) == hc['hc99_errors']
                assert sum(int(r['hc99_predictions']) for r in sub) == hc['hc99_predictions']
                assert sum(int(r['hc95_errors']) for r in sub) == hc['hc95_errors']
                assert sum(int(r['hc95_predictions']) for r in sub) == hc['hc95_predictions']

    assert max_float_diff <= 1e-11, f'Evaluation float diff too high: {max_float_diff}'
    assert max_gate_diff <= 1e-12, f'SIRC gate diff too high: {max_gate_diff}'
    assert max_agg_diff <= 1e-12, f'Summary aggregation diff too high: {max_agg_diff}'
    assert int_mismatches == 0, f'Integer count mismatches: {int_mismatches}'

    return {
        'rows_verified': rows_verified,
        'max_metric_abs_diff': max_float_diff,
        'max_sirc_gate_abs_diff': max_gate_diff,
        'max_summary_agg_abs_diff': max_agg_diff,
        'integer_mismatches': int_mismatches,
        'eval_summary_sha256': digest(eval_dir / 'summary.json'),
        'eval_metrics_sha256': digest(eval_dir / 'metrics.csv'),
    }


def audit_timing(timing_dir: Path) -> dict:
    timing_summary = read_json(timing_dir / 'timing-summary.json')
    with (timing_dir / 'timing-requests.csv').open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == timing_summary['total_requests']

    max_diff = 0.0
    for seed in timing_summary['seeds']:
        for method in timing_summary['methods']:
            sub = [r for r in rows if int(r['seed']) == seed and r['method'] == method]
            b1 = np.array([float(r['seconds']) for r in sub if int(r['batch_size']) == 1], dtype=np.float64)
            b128 = np.array([float(r['seconds']) for r in sub if int(r['batch_size']) == 128], dtype=np.float64)
            b128_rows = np.array([int(r['rows']) for r in sub if int(r['batch_size']) == 128], dtype=np.int64)
            assert (b1 > 0).all() and (b128 > 0).all()

            rec = timing_summary['per_seed_method'][f'{seed}/{method}']
            max_diff = max(
                max_diff,
                abs(float(b1.mean() * 1000.0) - rec['batch1_mean_ms']),
                abs(float(np.percentile(b1, 95) * 1000.0) - rec['batch1_p95_ms']),
                abs(float(b128.mean() * 1000.0) - rec['batch128_mean_ms']),
                abs(float(np.percentile(b128, 95) * 1000.0) - rec['batch128_p95_ms']),
                abs(float(b128_rows.sum() / b128.sum()) - rec['batch128_throughput_images_per_second']),
            )

    for method in timing_summary['methods']:
        entries = [timing_summary['per_seed_method'][f'{s}/{method}'] for s in timing_summary['seeds']]
        for k in ('batch1_mean_ms', 'batch1_p95_ms', 'batch128_mean_ms', 'batch128_p95_ms',
                  'batch128_throughput_images_per_second'):
            max_diff = max(max_diff, abs(float(np.mean([e[k] for e in entries])) - timing_summary['method_means'][method][k]))

    assert max_diff <= 1e-10, f'Timing recomputation diff too high: {max_diff}'
    return {
        'requests_verified': len(rows),
        'max_timing_abs_diff': max_diff,
        'timing_summary_sha256': digest(timing_dir / 'timing-summary.json'),
        'timing_requests_sha256': digest(timing_dir / 'timing-requests.csv'),
    }


def run_audit(runs_dirs: Sequence[Path], eval_dir: Path, timing_dir: Path, output_path: Path) -> dict:
    gpu_settings()
    split = verify_split(read_json(SOURCES / 'split-manifest.json'))
    val_ids = np.asarray(split['validation'], np.int64)
    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    val_pixels_nchw = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    val_pixels_gpu = torch.as_tensor(val_pixels_nchw, device='cuda')
    val_labels_gpu = torch.as_tensor(np.asarray(cifar_train.targets, np.int64)[val_ids], device='cuda')

    eval_summary = read_json(eval_dir / 'summary.json')
    with WakeGuard():
        training_audit = audit_training_runs(
            runs_dirs, eval_summary['seeds'], eval_summary['variants'], val_pixels_gpu, val_labels_gpu
        )
        eval_audit = audit_evaluation(eval_dir, runs_dirs, val_pixels_nchw)
    timing_audit = audit_timing(timing_dir)

    report = {
        'kind': 'round27-phase2-independent-audit-v1',
        'pass': True,
        'training_audit': training_audit,
        'evaluation_audit': eval_audit,
        'timing_audit': timing_audit,
    }
    write_json(output_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--timing-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run_audit(args.runs, args.eval_dir, args.timing_dir, args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
