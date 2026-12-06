"""Evaluate Round 27 trained models against Round 16 MSP / Deep Ensemble / SURE on Clean + 12 CIFAR-10-C conditions."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torchvision.datasets import CIFAR10

from src.b3_metrics import b3_answer_metrics
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, WakeGuard
from src.round15_training import predict
from src.round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from src.round27_mechanisms import (calibrate_sirc_gate, fit_clean_centroids,
                                    sirc_risk_scores, sirc_shift_scores)
from src.round27_sirc_eval import (ROUND16_EVAL, ROUND16_TRAINING,
                                   _paired_group_bootstrap_diff)
from src.round27_training import ALLOWED_SEEDS, VARIANTS, build_variant_model
from src.sure_training import build_sure


def _resolve_run_dir(runs_dir: Path | Sequence[Path], variant: str, seed: int) -> Path:
    candidates = [Path(runs_dir)] if isinstance(runs_dir, (str, Path)) else [Path(p) for p in runs_dir]
    for base in candidates:
        cand = base / f'{variant}-seed-{seed}'
        if (cand / 'summary.json').exists():
            return cand
    raise FileNotFoundError(f'Missing completed run for {variant} seed {seed} in {[str(c) for c in candidates]}')


def _load_round16_baseline_metrics(seeds):
    """Read Round 16 saved decisions for MSP, Deep Ensemble, and SURE across seeds on Clean + 12 CIFAR-10-C."""
    all_domains = ['cifar-clean', *CORRUPTION_DOMAINS]
    baseline_rows = []
    corrupt_arrays = {s: {} for s in seeds}
    clean_arrays = {s: {} for s in seeds}
    for s in seeds:
        group = (s - 42) // 100
        for method_key, file_stem in (('r16_msp', 'MSP'), ('r16_ensemble', 'Deep Ensemble'), ('r16_sure', 'SURE')):
            corrupt_arrays[s][method_key] = {
                'errors': np.zeros((len(CORRUPTION_DOMAINS), 10000), dtype=bool),
                'scores': np.zeros((len(CORRUPTION_DOMAINS), 10000), dtype=np.float64),
            }
            clean_arrays[s][method_key] = {
                'errors': np.zeros((1, 10000), dtype=bool),
                'scores': np.zeros((1, 10000), dtype=np.float64),
            }
            for dom_idx, dom in enumerate(all_domains):
                eval_dir = ROUND16_EVAL / dom / f'group-{group}'
                with np.load(eval_dir / f'{file_stem}-decisions.npz', allow_pickle=False) as z:
                    ids = z['ids']
                    targets = z['targets']
                    probs = z['class_probabilities']
                    scores = z['scores']
                metrics, decisions = b3_answer_metrics(ids, targets, probs, scores)
                v = metrics['clean']
                hc95 = (probs[0].max(axis=1) >= 0.95) & decisions['errors'][0]
                baseline_rows.append({
                    'seed': s, 'domain': dom, 'method': method_key,
                    'accuracy': v['accuracy'], 'ece_15_bins': v['ece_15_bins'],
                    'error_auroc': v['error_auroc'], 'aurc': v['aurc'],
                    'risk_at_80': v['risk_at_80'], 'risk_at_90': v['risk_at_90'],
                    'risk_at_95': v['risk_at_95'], 'total_errors': v['total_errors'],
                    'hc99_errors': v['high_confidence']['errors'],
                    'hc99_predictions': v['high_confidence']['predictions'],
                    'hc95_errors': int(hc95.sum()),
                    'hc95_predictions': int((probs[0].max(axis=1) >= 0.95).sum()),
                })
                if dom == 'cifar-clean':
                    clean_arrays[s][method_key]['errors'][0] = decisions['errors'][0]
                    clean_arrays[s][method_key]['scores'][0] = scores[0]
                else:
                    c_idx = dom_idx - 1
                    corrupt_arrays[s][method_key]['errors'][c_idx] = decisions['errors'][0]
                    corrupt_arrays[s][method_key]['scores'][c_idx] = scores[0]
    return baseline_rows, corrupt_arrays, clean_arrays


def _record_eval_rows(rows, corrupt_arrays, clean_arrays, seed, dom_idx, dom_name,
                      clean_ids, clean_targets, probs, score_map):
    probs2 = np.stack((probs, probs), axis=0)
    for name, sc in score_map.items():
        sc2 = np.stack((sc, sc), axis=0)
        metrics, decisions = b3_answer_metrics(clean_ids, clean_targets, probs2, sc2)
        v = metrics['clean']
        hc95 = (probs.max(axis=1) >= 0.95) & decisions['errors'][0]
        rows.append({
            'seed': seed, 'domain': dom_name, 'method': name,
            'accuracy': v['accuracy'], 'ece_15_bins': v['ece_15_bins'],
            'error_auroc': v['error_auroc'], 'aurc': v['aurc'],
            'risk_at_80': v['risk_at_80'], 'risk_at_90': v['risk_at_90'],
            'risk_at_95': v['risk_at_95'], 'total_errors': v['total_errors'],
            'hc99_errors': v['high_confidence']['errors'],
            'hc99_predictions': v['high_confidence']['predictions'],
            'hc95_errors': int(hc95.sum()),
            'hc95_predictions': int((probs.max(axis=1) >= 0.95).sum()),
        })
        if dom_name == 'cifar-clean':
            clean_arrays[seed][name]['errors'][0] = decisions['errors'][0]
            clean_arrays[seed][name]['scores'][0] = sc
        else:
            c_idx = dom_idx - 1
            corrupt_arrays[seed][name]['errors'][c_idx] = decisions['errors'][0]
            corrupt_arrays[seed][name]['scores'][c_idx] = sc


def evaluate_round27(runs_dir: Path | Sequence[Path], output_dir: Path, variants=VARIANTS, seeds=(142, 242),
                     bootstrap_repeats: int = 2000, bootstrap_seed: int = 20261205,
                     include_r16_sirc: bool = False) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and (output_dir / 'summary.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed evaluation: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    partitions = verify_split(read_json(split_path))
    train_ids = np.asarray(partitions['train'], np.int64)
    val_ids = np.asarray(partitions['validation'], np.int64)

    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_targets_all = np.asarray(cifar_train.targets, np.int64)
    train_pixels = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_pixels = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    train_targets = train_targets_all[train_ids]

    clean_pixels, clean_ids, clean_targets, clean_groups = domain_rows('cifar-clean')
    clean_nchw = np.ascontiguousarray(clean_pixels.transpose(0, 3, 1, 2))
    corrupt_nchw = {}
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        corrupt_nchw[dom] = np.ascontiguousarray(px.transpose(0, 3, 1, 2))

    rows, corrupt_arrays, clean_arrays = _load_round16_baseline_metrics(seeds)
    training_times = {}
    calibration = {}
    all_domains = [('cifar-clean', clean_nchw), *[(d, corrupt_nchw[d]) for d in CORRUPTION_DOMAINS]]

    with WakeGuard():
        if include_r16_sirc:
            for s in seeds:
                ckpt_path = ROUND16_TRAINING / f'seed-{s}/best.pt'
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = build_sure().to('cuda')
                model.load_state_dict(ckpt['model_state_dict'], strict=True)
                model.eval().requires_grad_(False)

                _, train_feats = predict(model, train_pixels, batch_size=256, pooled=True)
                centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)
                _, val_feats = predict(model, val_pixels, batch_size=256, pooled=True)
                val_shifts = sirc_shift_scores(val_feats, centroids)
                gates = {k: calibrate_sirc_gate(v) for k, v in val_shifts.items()}
                calibration[f'r16_sure_seed_{s}'] = {'checkpoint_sha256': digest(ckpt_path), 'gates': gates}

                corrupt_arrays[s]['r16_sure_sirc_norm'] = {
                    'errors': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=bool),
                    'scores': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=np.float64),
                }
                clean_arrays[s]['r16_sure_sirc_norm'] = {
                    'errors': np.zeros((1, len(clean_ids)), dtype=bool),
                    'scores': np.zeros((1, len(clean_ids)), dtype=np.float64),
                }
                for dom_idx, (dom_name, dom_nchw) in enumerate(all_domains):
                    logits, feats = predict(model, dom_nchw, batch_size=256, pooled=True)
                    probs = softmax(logits.astype(np.float64), axis=-1)
                    shifts = sirc_shift_scores(feats, centroids)
                    score_map = {
                        'r16_sure_sirc_norm': sirc_risk_scores(
                            probs, shifts['sirc_norm'], gates['sirc_norm']['a'], gates['sirc_norm']['b']
                        ),
                    }
                    _record_eval_rows(rows, corrupt_arrays, clean_arrays, s, dom_idx, dom_name,
                                      clean_ids, clean_targets, probs, score_map)
                print(json.dumps({'event': 'round27_r16_sirc_done', 'seed': s}), flush=True)

        for variant in variants:
            score_names = [f'{variant}_msp', f'{variant}_sirc_norm', f'{variant}_sirc_centroid']
            for s in seeds:
                train_dir = _resolve_run_dir(runs_dir, variant, s)
                train_summary = read_json(train_dir / 'summary.json')
                training_times[f'{variant}_seed_{s}'] = train_summary['training_seconds']
                ckpt_path = train_dir / 'best.pt'
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = build_variant_model(variant).to('cuda')
                model.load_state_dict(ckpt['model_state_dict'], strict=True)
                model.eval().requires_grad_(False)

                # Fit clean centroids and clean validation SIRC gates strictly on clean Train/Val
                _, train_feats = predict(model, train_pixels, batch_size=256, pooled=True)
                centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)
                _, val_feats = predict(model, val_pixels, batch_size=256, pooled=True)
                val_shifts = sirc_shift_scores(val_feats, centroids)
                gates = {k: calibrate_sirc_gate(v) for k, v in val_shifts.items()}
                calibration[f'{variant}_seed_{s}'] = {'checkpoint_sha256': digest(ckpt_path), 'gates': gates}

                for name in score_names:
                    corrupt_arrays[s][name] = {
                        'errors': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=bool),
                        'scores': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=np.float64),
                    }
                    clean_arrays[s][name] = {
                        'errors': np.zeros((1, len(clean_ids)), dtype=bool),
                        'scores': np.zeros((1, len(clean_ids)), dtype=np.float64),
                    }

                for dom_idx, (dom_name, dom_nchw) in enumerate(all_domains):
                    logits, feats = predict(model, dom_nchw, batch_size=256, pooled=True)
                    probs = softmax(logits.astype(np.float64), axis=-1)
                    shifts = sirc_shift_scores(feats, centroids)

                    score_map = {
                        f'{variant}_msp': 1.0 - probs.max(axis=1),
                        f'{variant}_sirc_norm': sirc_risk_scores(probs, shifts['sirc_norm'],
                                                                 gates['sirc_norm']['a'], gates['sirc_norm']['b']),
                        f'{variant}_sirc_centroid': sirc_risk_scores(probs, shifts['sirc_centroid'],
                                                                     gates['sirc_centroid']['a'], gates['sirc_centroid']['b']),
                    }
                    _record_eval_rows(rows, corrupt_arrays, clean_arrays, s, dom_idx, dom_name,
                                      clean_ids, clean_targets, probs, score_map)

                print(json.dumps({'event': 'round27_eval_done', 'variant': variant, 'seed': s}), flush=True)

    all_methods = sorted({r['method'] for r in rows})
    summary_table = {}
    high_confidence_totals = {}
    for split_name, fn in (('clean', lambda r: r['domain'] == 'cifar-clean'),
                           ('corrupted_12_macro', lambda r: r['domain'] != 'cifar-clean'),
                           ('gaussian_noise_3', lambda r: r['domain'] == 'gaussian_noise-3')):
        summary_table[split_name] = {}
        high_confidence_totals[split_name] = {}
        for m in all_methods:
            sub = [r for r in rows if r['method'] == m and fn(r)]
            summary_table[split_name][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95')
            }
            hc99_e = int(sum(r['hc99_errors'] for r in sub))
            hc99_p = int(sum(r['hc99_predictions'] for r in sub))
            hc95_e = int(sum(r['hc95_errors'] for r in sub))
            hc95_p = int(sum(r['hc95_predictions'] for r in sub))
            high_confidence_totals[split_name][m] = {
                'events': int(len(sub) * len(clean_ids)),
                'hc99_errors': hc99_e,
                'hc99_predictions': hc99_p,
                'hc99_error_rate': (hc99_e / hc99_p) if hc99_p else None,
                'hc95_errors': hc95_e,
                'hc95_predictions': hc95_p,
                'hc95_error_rate': (hc95_e / hc95_p) if hc95_p else None,
            }

    per_corruption = {}
    for dom in CORRUPTION_DOMAINS:
        per_corruption[dom] = {}
        for m in all_methods:
            sub = [r for r in rows if r['method'] == m and r['domain'] == dom]
            per_corruption[dom][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'risk_at_90')
            }

    def _run_bootstraps(target_arrays):
        out = {}
        bases = ['r16_sure', 'r16_ensemble', 'r16_msp']
        if include_r16_sirc:
            bases.append('r16_sure_sirc_norm')
        for variant in variants:
            for suffix in ('msp', 'sirc_norm'):
                cand = f'{variant}_{suffix}'
                for base in bases:
                    out[f'{cand}_minus_{base}'] = _paired_group_bootstrap_diff(
                        clean_ids, clean_targets, clean_groups, target_arrays,
                        candidate=cand, baseline=base,
                        repeats=bootstrap_repeats, seed=bootstrap_seed,
                    )
            out[f'{variant}_sirc_norm_minus_{variant}_msp'] = _paired_group_bootstrap_diff(
                clean_ids, clean_targets, clean_groups, target_arrays,
                candidate=f'{variant}_sirc_norm', baseline=f'{variant}_msp',
                repeats=bootstrap_repeats, seed=bootstrap_seed,
            )
        if 'sure_apr' in variants and 'sure_apr_fast' in variants:
            out['sure_apr_fast_msp_minus_sure_apr_msp'] = _paired_group_bootstrap_diff(
                clean_ids, clean_targets, clean_groups, target_arrays,
                candidate='sure_apr_fast_msp', baseline='sure_apr_msp',
                repeats=bootstrap_repeats, seed=bootstrap_seed,
            )
            out['sure_apr_fast_sirc_norm_minus_sure_apr_sirc_norm'] = _paired_group_bootstrap_diff(
                clean_ids, clean_targets, clean_groups, target_arrays,
                candidate='sure_apr_fast_sirc_norm', baseline='sure_apr_sirc_norm',
                repeats=bootstrap_repeats, seed=bootstrap_seed,
            )
        return out

    boot = _run_bootstraps(corrupt_arrays)
    boot_clean = _run_bootstraps(clean_arrays)

    write_csv(output_dir / 'metrics.csv', rows)
    summary = {
        'kind': 'round27-evaluation-v1',
        'seeds': list(seeds),
        'variants': list(variants),
        'include_r16_sirc': bool(include_r16_sirc),
        'training_seconds': training_times,
        'calibration': calibration,
        'summary_table': summary_table,
        'high_confidence_totals': high_confidence_totals,
        'per_corruption': per_corruption,
        'bootstrap_12_corrupted': boot,
        'bootstrap_clean': boot_clean,
    }
    write_json(output_dir / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--seeds', type=int, nargs='+', choices=ALLOWED_SEEDS, default=[142, 242])
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--include-r16-sirc', action='store_true')
    args = parser.parse_args()
    summary = evaluate_round27(args.runs, args.output, variants=tuple(args.variants),
                               seeds=tuple(args.seeds), bootstrap_repeats=args.bootstrap_repeats,
                               include_r16_sirc=args.include_r16_sirc)
    print(json.dumps(summary['summary_table'], indent=2))


if __name__ == '__main__':
    main()
