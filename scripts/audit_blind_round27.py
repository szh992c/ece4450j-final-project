"""Independent zero-trust recomputation audit for Round 27 confirmatory blind evaluation."""

import argparse
from collections.abc import Sequence
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .audit_round27 import (_forward_logits_and_pooled, _independent_b3_metrics,
                            _independent_softmax, _resolve_run_dir)
from .eval_blind_round27 import (BLIND_DOMAINS, BLIND_METHODS, DEFAULT_BLIND_DIR,
                                 DEFAULT_OUT, DEFAULT_RUNS,
                                 verify_and_load_blind_domains)
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.models import build_classifier
from src.round14_data import read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from src.round16_evaluation import domain_rows
from src.round27_sirc_eval import ROUND16_TRAINING
from src.round27_training import build_variant_model
from src.sure_training import build_sure


DEFAULT_AUDIT_OUT = ROOT / 'outputs/experiments/round27/runs/phase2-blind-audit-20261207.json'


def audit_blind_evaluation(
    eval_dir: Path = DEFAULT_OUT,
    blind_dir: Path = DEFAULT_BLIND_DIR,
    runs_dirs: Sequence[Path] = DEFAULT_RUNS,
) -> dict:
    eval_dir = Path(eval_dir)
    eval_summary = read_json(eval_dir / 'summary.json')
    seeds = eval_summary['seeds']
    assert tuple(eval_summary['domains']) == BLIND_DOMAINS
    assert tuple(eval_summary['methods']) == BLIND_METHODS

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    split = verify_split(read_json(split_path))
    val_ids = np.asarray(split['validation'], np.int64)
    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    val_pixels_nchw = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))

    _, clean_ids, clean_targets, _ = domain_rows('cifar-clean')
    blind_nchw, blind_hashes = verify_and_load_blind_domains(blind_dir, clean_targets)
    assert blind_hashes == eval_summary['blind_file_sha256']

    with (eval_dir / 'metrics.csv').open('r', encoding='utf-8', newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(BLIND_METHODS) * len(seeds) * len(BLIND_DOMAINS)
    lookup = {(int(r['seed']), r['domain'], r['method']): r for r in csv_rows}

    max_float_diff = 0.0
    max_gate_diff = 0.0
    int_mismatches = 0
    rows_verified = 0

    def check_row(seed: int, dom_name: str, method_name: str, probs: np.ndarray, scores: np.ndarray):
        nonlocal max_float_diff, int_mismatches, rows_verified
        recomputed = _independent_b3_metrics(clean_ids, clean_targets, probs, scores)
        recorded = lookup[(seed, dom_name, method_name)]
        for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
            max_float_diff = max(max_float_diff, abs(recomputed[k] - float(recorded[k])))
        for k in ('total_errors', 'hc99_errors', 'hc99_predictions', 'hc95_errors', 'hc95_predictions'):
            if recomputed[k] != int(recorded[k]):
                int_mismatches += 1
        rows_verified += 1

    with WakeGuard():
        for s in seeds:
            group = (s - 42) // 100
            member_specs = [
                ('main', TRAINING / f'group-{group}/main-{s}/best.pt'),
                ('aux_a', TRAINING / f'group-{group}/aux-A-{s + 1}/best.pt'),
                ('aux_b', TRAINING / f'group-{group}/aux-B-{s + 2}/best.pt'),
            ]
            member_models, member_befores = [], []
            for role, ckpt_path in member_specs:
                assert digest(ckpt_path) == eval_summary['checkpoint_sha256'][f'r16_{role}_seed_{s}']
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = build_classifier().to('cuda').eval().requires_grad_(False)
                model.load_state_dict(ckpt['model_state_dict'], strict=True)
                member_models.append(model)
                member_befores.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            for dom_name in BLIND_DOMAINS:
                dom_x = blind_nchw[dom_name]
                member_probs = []
                for idx, model in enumerate(member_models):
                    logits, _ = _forward_logits_and_pooled(model, dom_x, batch_size=256)
                    probs = _independent_softmax(logits)
                    member_probs.append(probs)
                    if idx == 0:
                        check_row(s, dom_name, 'r16_msp', probs, 1.0 - probs.max(axis=1))
                ens_probs = np.mean(np.stack(member_probs, axis=0), axis=0)
                check_row(s, dom_name, 'r16_ensemble', ens_probs, 1.0 - ens_probs.max(axis=1))

            for model, before in zip(member_models, member_befores):
                for k, val in model.state_dict().items():
                    if not torch.equal(before[k], val.cpu()):
                        raise RuntimeError(f'Model state {k} mutated during blind inference audit.')

            # Audit r16_sure and sure_apr
            specs = [
                ('r16_sure', ROUND16_TRAINING / f'seed-{s}/best.pt', build_sure, f'r16_sure_seed_{s}'),
                ('sure_apr', _resolve_run_dir(runs_dirs, 'sure_apr', s) / 'best.pt',
                 lambda: build_variant_model('sure_apr'), f'sure_apr_seed_{s}'),
            ]
            for prefix, ckpt_path, builder, calib_key in specs:
                assert digest(ckpt_path) == eval_summary['checkpoint_sha256'][calib_key]
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = builder().to('cuda').eval().requires_grad_(False)
                model.load_state_dict(ckpt['model_state_dict'], strict=True)
                before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                _, val_feats = _forward_logits_and_pooled(model, val_pixels_nchw, batch_size=256)
                val_norms = np.linalg.norm(val_feats.astype(np.float64), axis=1)
                mean, std = float(val_norms.mean()), float(val_norms.std(ddof=0))
                a, b = 1.0 / std, mean - std
                rec_gate = eval_summary['calibration'][calib_key]['gates']['sirc_norm']
                max_gate_diff = max(max_gate_diff, abs(a - rec_gate['a']), abs(b - rec_gate['b']))

                for dom_name in BLIND_DOMAINS:
                    logits, feats = _forward_logits_and_pooled(model, blind_nchw[dom_name], batch_size=256)
                    probs = _independent_softmax(logits)
                    msp_vals = probs.max(axis=1)
                    msp_risk = 1.0 - msp_vals
                    norms = np.linalg.norm(feats.astype(np.float64), axis=1)
                    sirc_risk = np.maximum(1.0 - msp_vals, 1e-12) * (1.0 + np.exp(np.clip(-a * (norms - b), -30.0, 30.0)))
                    msp_name = 'r16_sure' if prefix == 'r16_sure' else 'sure_apr_msp'
                    sirc_name = f'{prefix}_sirc_norm'
                    check_row(s, dom_name, msp_name, probs, msp_risk)
                    check_row(s, dom_name, sirc_name, probs, sirc_risk)

                for k, val in model.state_dict().items():
                    if not torch.equal(before[k], val.cpu()):
                        raise RuntimeError(f'Model state {k} mutated during blind inference audit.')

    max_agg_diff = 0.0
    for m in BLIND_METHODS:
        sub = [r for r in csv_rows if r['method'] == m]
        for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
            agg = float(np.mean([float(r[k]) for r in sub]))
            max_agg_diff = max(max_agg_diff, abs(agg - eval_summary['summary_table']['blind_12_macro'][m][k]))
        hc = eval_summary['high_confidence_totals']['blind_12_macro'][m]
        assert sum(int(r['hc99_errors']) for r in sub) == hc['hc99_errors']
        assert sum(int(r['hc99_predictions']) for r in sub) == hc['hc99_predictions']
        assert sum(int(r['hc95_errors']) for r in sub) == hc['hc95_errors']
        assert sum(int(r['hc95_predictions']) for r in sub) == hc['hc95_predictions']

    assert max_float_diff <= 1e-11, f'Evaluation float diff too high: {max_float_diff}'
    assert max_gate_diff <= 1e-12, f'SIRC gate diff too high: {max_gate_diff}'
    assert max_agg_diff <= 1e-12, f'Summary aggregation diff too high: {max_agg_diff}'
    assert int_mismatches == 0, f'Integer count mismatches: {int_mismatches}'

    report = {
        'kind': 'round27-phase2-confirmatory-blind-audit-v1',
        'pass': True,
        'rows_verified': rows_verified,
        'checkpoints_verified': len(eval_summary['checkpoint_sha256']),
        'max_metric_abs_diff': max_float_diff,
        'max_sirc_gate_abs_diff': max_gate_diff,
        'max_summary_agg_abs_diff': max_agg_diff,
        'integer_mismatches': int_mismatches,
        'eval_summary_sha256': digest(eval_dir / 'summary.json'),
        'eval_metrics_sha256': digest(eval_dir / 'metrics.csv'),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--blind-dir', type=Path, default=DEFAULT_BLIND_DIR)
    parser.add_argument('--runs', type=Path, nargs='+', default=list(DEFAULT_RUNS))
    parser.add_argument('--output', type=Path, default=DEFAULT_AUDIT_OUT)
    args = parser.parse_args()
    report = audit_blind_evaluation(eval_dir=args.eval_dir, blind_dir=args.blind_dir, runs_dirs=args.runs)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
