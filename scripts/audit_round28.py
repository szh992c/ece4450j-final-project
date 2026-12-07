"""Independent zero-trust recomputation audit for Round 28 post-hoc orthogonal ablation."""

import argparse
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .audit_round27 import (_forward_logits_and_pooled, _independent_b3_metrics,
                            _independent_softmax, _resolve_run_dir)
from .eval_blind_round27 import BLIND_DOMAINS, DEFAULT_BLIND_DIR, verify_and_load_blind_domains
from .eval_round28 import DEFAULT_OUT, DEFAULT_RUNS, ROUND28_METHODS
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, WakeGuard
from src.round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from src.round27_training import build_variant_model


DEFAULT_AUDIT_OUT = ROOT / 'outputs/experiments/round28/runs/posthoc-audit-20261208.json'
DEFAULT_EVIDENCE_DIR = ROOT / 'docs/experiments/round28/evidence'


def _independent_fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Independent 1D grid + golden-section NLL minimization on float64 logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    rows = np.arange(len(z))

    def nll(t: float) -> float:
        scaled = z / t
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(lse - scaled[rows, y]))

    grid = np.linspace(0.1, 5.0, 200)
    vals = [nll(float(g)) for g in grid]
    idx = int(np.argmin(vals))
    lo = float(grid[max(0, idx - 1)])
    hi = float(grid[min(len(grid) - 1, idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(60):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    t_star = 0.5 * (lo + hi)
    return 1.0 if nll(1.0) < nll(t_star) else float(t_star)


def audit_round28(
    eval_dir: Path = DEFAULT_OUT,
    blind_dir: Path = DEFAULT_BLIND_DIR,
    runs_dirs: Sequence[Path] = DEFAULT_RUNS,
) -> dict:
    eval_dir = Path(eval_dir)
    eval_summary = read_json(eval_dir / 'summary.json')
    seeds = eval_summary['seeds']
    assert tuple(eval_summary['methods']) == ROUND28_METHODS

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    split = verify_split(read_json(split_path))
    train_ids = np.asarray(split['train'], np.int64)
    val_ids = np.asarray(split['validation'], np.int64)
    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_nchw = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_nchw = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    val_targets = np.asarray(cifar_train.targets, np.int64)[val_ids]

    clean_pixels, clean_ids, clean_targets, _ = domain_rows('cifar-clean')
    all_domains = [('cifar-clean', np.ascontiguousarray(clean_pixels.transpose(0, 3, 1, 2)))]
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        all_domains.append((dom, np.ascontiguousarray(px.transpose(0, 3, 1, 2))))
    blind_nchw, blind_hashes = verify_and_load_blind_domains(blind_dir, clean_targets)
    assert blind_hashes == eval_summary['blind_file_sha256']
    for dom in BLIND_DOMAINS:
        all_domains.append((dom, blind_nchw[dom]))

    with (eval_dir / 'metrics.csv').open('r', encoding='utf-8', newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(ROUND28_METHODS) * len(seeds) * len(all_domains)
    lookup = {(int(r['seed']), r['domain'], r['method']): r for r in csv_rows}

    max_float_diff = 0.0
    max_temp_diff = 0.0
    max_gate_diff = 0.0
    int_mismatches = 0
    rows_verified = 0

    with WakeGuard():
        for s in seeds:
            ckpt_path = _resolve_run_dir(runs_dirs, 'sure_apr', s) / 'best.pt'
            assert digest(ckpt_path) == eval_summary['checkpoint_sha256'][f'sure_apr_seed_{s}']
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model = build_variant_model('sure_apr').to('cuda').eval().requires_grad_(False)
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # Independent PCA & Temperature & Gates
            _, train_feats = _forward_logits_and_pooled(model, train_nchw, batch_size=256)
            tr_f64 = train_feats.astype(np.float64)
            tr_u = tr_f64 / np.maximum(np.linalg.norm(tr_f64, axis=1, keepdims=True), 1e-12)
            mean_u = tr_u.mean(axis=0)
            _, sv, vt = np.linalg.svd(tr_u - mean_u, full_matrices=False)
            cum = np.cumsum(sv ** 2) / np.sum(sv ** 2)
            k = min(max(int(np.searchsorted(cum, 0.95, side='left')) + 1, 1), vt.shape[0] - 1)
            v_perp = vt[k:].T

            val_logits, val_feats = _forward_logits_and_pooled(model, val_nchw, batch_size=256)
            temp = _independent_fit_temperature(val_logits, val_targets)

            rec = eval_summary['calibration'][f'sure_apr_seed_{s}']
            assert k == rec['pca_subspace']['k']
            max_temp_diff = max(max_temp_diff, abs(temp - rec['temperature']['temperature']))

            vf64 = val_feats.astype(np.float64)
            v_norms = np.linalg.norm(vf64, axis=1)
            mn, sn = float(v_norms.mean()), float(v_norms.std(ddof=0))
            an, bn = 1.0 / sn, mn - sn

            vu = vf64 / np.maximum(v_norms[:, None], 1e-12)
            v_res = -np.linalg.norm((vu - mean_u) @ v_perp, axis=1)
            mr, sr = float(v_res.mean()), float(v_res.std(ddof=0))
            ar, br = 1.0 / sr, mr - sr

            max_gate_diff = max(
                max_gate_diff,
                abs(an - rec['gates']['sirc_norm']['a']),
                abs(bn - rec['gates']['sirc_norm']['b']),
                abs(ar - rec['gates']['sirc_res']['a']),
                abs(br - rec['gates']['sirc_res']['b']),
            )

            for dom_name, dom_x in all_domains:
                logits, feats = _forward_logits_and_pooled(model, dom_x, batch_size=256)
                probs_raw = _independent_softmax(logits)
                probs_t = _independent_softmax(logits.astype(np.float64) / rec['temperature']['temperature'])
                f64 = feats.astype(np.float64)
                s_norm = np.linalg.norm(f64, axis=1)
                u = f64 / np.maximum(s_norm[:, None], 1e-12)
                s_res = -np.linalg.norm((u - mean_u) @ v_perp, axis=1)

                base_raw = 1.0 - probs_raw.max(axis=1)
                base_t = 1.0 - probs_t.max(axis=1)
                ent_t = -np.sum(probs_t * np.log(np.clip(probs_t, 1e-15, 1.0)), axis=1) / math.log(10.0)
                gate_n_factor = 1.0 + np.exp(np.clip(-an * (s_norm - bn), -30.0, 30.0))
                gate_r_factor = 1.0 + np.exp(np.clip(-ar * (s_res - br), -30.0, 30.0))

                checks = {
                    'sure_apr_msp': (probs_raw, base_raw),
                    'sure_apr_ts_msp': (probs_t, base_t),
                    'sure_apr_sirc_norm': (probs_raw, np.maximum(base_raw, 1e-12) * gate_n_factor),
                    'sure_apr_sirc_res': (probs_raw, np.maximum(base_raw, 1e-12) * gate_r_factor),
                    'sure_apr_ts_sirc_norm_res': (probs_t, np.maximum(base_t, 1e-12) * gate_n_factor * gate_r_factor),
                    'sure_apr_ts_sirc_ent_norm_res': (probs_t, np.maximum(ent_t, 1e-12) * gate_n_factor * gate_r_factor),
                }
                for m_name, (p_mat, sc_vec) in checks.items():
                    recomputed = _independent_b3_metrics(clean_ids, clean_targets, p_mat, sc_vec)
                    recorded = lookup[(s, dom_name, m_name)]
                    for field in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
                        max_float_diff = max(max_float_diff, abs(recomputed[field] - float(recorded[field])))
                    for field in ('total_errors', 'hc99_errors', 'hc99_predictions', 'hc95_errors', 'hc95_predictions'):
                        if recomputed[field] != int(recorded[field]):
                            int_mismatches += 1
                    rows_verified += 1

            for key, val in model.state_dict().items():
                if not torch.equal(before[key], val.cpu()):
                    raise RuntimeError(f'Model state {key} mutated during Round 28 audit.')

    split_filters = (
        ('clean', lambda r: r['domain'] == 'cifar-clean'),
        ('historical_12_macro', lambda r: r['domain_group'] == 'historical'),
        ('blind_diagnostic_12_macro', lambda r: r['domain_group'] == 'blind_diagnostic'),
        ('gaussian_noise_3', lambda r: r['domain'] == 'gaussian_noise-3'),
        ('frost_5', lambda r: r['domain'] == 'frost-5'),
    )
    max_agg_diff = 0.0
    for split_name, fn in split_filters:
        for m in ROUND28_METHODS:
            sub = [r for r in csv_rows if r['method'] == m and fn(r)]
            for k_name in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
                agg = float(np.mean([float(r[k_name]) for r in sub]))
                max_agg_diff = max(max_agg_diff, abs(agg - eval_summary['summary_table'][split_name][m][k_name]))
            hc = eval_summary['high_confidence_totals'][split_name][m]
            assert sum(int(r['hc99_errors']) for r in sub) == hc['hc99_errors']
            assert sum(int(r['hc99_predictions']) for r in sub) == hc['hc99_predictions']
            assert sum(int(r['hc95_errors']) for r in sub) == hc['hc95_errors']
            assert sum(int(r['hc95_predictions']) for r in sub) == hc['hc95_predictions']

    assert max_float_diff <= 1e-11, f'Evaluation float diff too high: {max_float_diff}'
    assert max_temp_diff <= 1e-6, f'Temperature diff too high: {max_temp_diff}'
    assert max_gate_diff <= 1e-12, f'SIRC gate diff too high: {max_gate_diff}'
    assert max_agg_diff <= 1e-12, f'Summary aggregation diff too high: {max_agg_diff}'
    assert int_mismatches == 0, f'Integer count mismatches: {int_mismatches}'

    return {
        'kind': 'round28-posthoc-orthogonal-audit-v1',
        'pass': True,
        'rows_verified': rows_verified,
        'checkpoints_verified': len(eval_summary['checkpoint_sha256']),
        'max_metric_abs_diff': max_float_diff,
        'max_temperature_abs_diff': max_temp_diff,
        'max_sirc_gate_abs_diff': max_gate_diff,
        'max_summary_agg_abs_diff': max_agg_diff,
        'integer_mismatches': int_mismatches,
        'eval_summary_sha256': digest(eval_dir / 'summary.json'),
        'eval_metrics_sha256': digest(eval_dir / 'metrics.csv'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--blind-dir', type=Path, default=DEFAULT_BLIND_DIR)
    parser.add_argument('--runs', type=Path, nargs='+', default=list(DEFAULT_RUNS))
    parser.add_argument('--output', type=Path, default=DEFAULT_AUDIT_OUT)
    parser.add_argument('--evidence-dir', type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args()
    report = audit_round28(eval_dir=args.eval_dir, blind_dir=args.blind_dir, runs_dirs=args.runs)
    write_json(args.output, report)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.eval_dir / 'summary.json', args.evidence_dir / 'round28-summary.json')
    shutil.copy2(args.eval_dir / 'metrics.csv', args.evidence_dir / 'round28-metrics.csv')
    shutil.copy2(args.output, args.evidence_dir / 'round28-audit.json')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
