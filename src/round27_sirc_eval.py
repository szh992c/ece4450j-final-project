"""Phase 0 zero-training M2 (SIRC) evaluation on frozen Round 16 5-seed SURE weights."""

import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torchvision.datasets import CIFAR10

from .b3_metrics import b3_answer_metrics
from .cinic_confirmation import digest
from .evaluate_baselines import write_csv, write_json
from .round14_data import read_json, verify_split
from .round14_execution import gpu_settings
from .round15_execution import ROOT, SOURCES, WakeGuard
from .round15_training import predict
from .round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from .round27_mechanisms import (calibrate_sirc_gate, fit_clean_centroids,
                                 sirc_risk_scores, sirc_shift_scores)
from .sure_training import build_sure


ROUND16_TRAINING = ROOT / 'outputs/experiments/round16/runs/training-20261125'
ROUND16_EVAL = ROOT / 'outputs/experiments/round16/runs/comparison-20261126/evaluation'
SEEDS = (142, 242, 342, 442, 542)
SIRC_METHODS = ('sure_msp', 'sirc_norm', 'sirc_centroid')


def _weighted_risk90_and_auroc(order: np.ndarray, scores_sorted: np.ndarray,
                               errors_sorted: np.ndarray, weights: np.ndarray) -> tuple[float, float | None]:
    """Exact O(N) risk@90 and tie-aware AUROC for non-negative integer bootstrap multiplicities."""
    w = weights[order]
    total_n = int(w.sum())
    keep = int(np.ceil(0.9 * total_n))
    e = w * errors_sorted
    neg = w - e

    # Exact risk@90 via cumulative weight lookup on pre-sorted risk order
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, keep, side='left'))
    accepted_errors = int(e[:idx].sum())
    rem = keep - (int(cw[idx - 1]) if idx > 0 else 0)
    if rem > 0 and errors_sorted[idx]:
        accepted_errors += rem
    risk90 = accepted_errors / keep

    # Exact Mann-Whitney U / tie-aware AUROC (matching sklearn roc_auc_score)
    pos_total = int(e.sum())
    neg_total = total_n - pos_total
    if pos_total == 0 or neg_total == 0:
        return risk90, None

    # Fast exact handling: group equal scores only where consecutive scores match
    same_next = np.empty(len(scores_sorted), dtype=bool)
    same_next[:-1] = scores_sorted[:-1] == scores_sorted[1:]
    same_next[-1] = False
    if not same_next.any():
        cum_neg_before = np.cumsum(neg) - neg
        u_stat = float(np.dot(e, cum_neg_before) + 0.5 * np.dot(e, neg))
    else:
        # Run-length group aggregation for exact average-rank ties
        change = np.empty(len(scores_sorted), dtype=bool)
        change[0] = True
        change[1:] = scores_sorted[1:] != scores_sorted[:-1]
        starts = np.flatnonzero(change)
        g_pos = np.add.reduceat(e, starts).astype(np.float64)
        g_neg = np.add.reduceat(neg, starts).astype(np.float64)
        cum_neg_before = np.cumsum(g_neg) - g_neg
        u_stat = float(np.dot(g_pos, cum_neg_before) + 0.5 * np.dot(g_pos, g_neg))
    return risk90, u_stat / (float(pos_total) * float(neg_total))


def _paired_group_bootstrap_diff(ids, targets, groups, per_seed_method_arrays,
                                 candidate: str, baseline: str = 'sure_msp',
                                 repeats: int = 2000, seed: int = 20261205):
    """Exact class-stratified paired group bootstrap over 12 CIFAR-10-C conditions and all seeds."""
    from .cross_layer_reliability import tie_keys

    n = len(ids)
    keys = tie_keys(ids)
    # Build group clusters per class (strictly within class)
    class_groups = []
    for c in range(10):
        mask = targets == c
        unique_g = np.unique(groups[mask])
        clusters = [np.flatnonzero(mask & (groups == g)) for g in unique_g]
        class_groups.append(clusters)

    seed_list = sorted(per_seed_method_arrays.keys())
    n_cond = int(per_seed_method_arrays[seed_list[0]][candidate]['scores'].shape[0])

    # Precompute exact tie-broken sort order ONCE per (seed, condition, method)
    pre = []
    for s in seed_list:
        for c_idx in range(n_cond):
            cand_sc = per_seed_method_arrays[s][candidate]['scores'][c_idx]
            cand_err = per_seed_method_arrays[s][candidate]['errors'][c_idx].astype(np.int64)
            base_sc = per_seed_method_arrays[s][baseline]['scores'][c_idx]
            base_err = per_seed_method_arrays[s][baseline]['errors'][c_idx].astype(np.int64)
            oc = np.lexsort((keys, cand_sc))
            ob = np.lexsort((keys, base_sc))
            pre.append((oc, cand_sc[oc], cand_err[oc], ob, base_sc[ob], base_err[ob]))

    denom = float(len(pre))

    def eval_weights(weights: np.ndarray):
        r_diff = 0.0
        a_diff = 0.0
        a_count = 0
        for oc, c_sc, c_err, ob, b_sc, b_err in pre:
            rc, ac = _weighted_risk90_and_auroc(oc, c_sc, c_err, weights)
            rb, ab = _weighted_risk90_and_auroc(ob, b_sc, b_err, weights)
            r_diff += (rc - rb)
            if ac is not None and ab is not None:
                a_diff += (ac - ab)
                a_count += 1
        return r_diff / denom, (a_diff / a_count if a_count else 0.0)

    ones = np.ones(n, dtype=np.int64)
    obs_risk_diff, obs_auc_diff = eval_weights(ones)

    rng = np.random.default_rng(seed)
    boot_risk = np.empty(repeats, dtype=np.float64)
    boot_auc = np.empty(repeats, dtype=np.float64)
    for r in range(repeats):
        weights = np.zeros(n, dtype=np.int64)
        for clusters in class_groups:
            counts = np.bincount(rng.integers(0, len(clusters), size=len(clusters)), minlength=len(clusters))
            for idx in np.flatnonzero(counts):
                weights[clusters[idx]] += counts[idx]
        boot_risk[r], boot_auc[r] = eval_weights(weights)

    return {
        'observed_risk90_diff': float(obs_risk_diff),
        'risk90_ci95': [float(np.percentile(boot_risk, 2.5)), float(np.percentile(boot_risk, 97.5))],
        'observed_auroc_diff': float(obs_auc_diff),
        'auroc_ci95': [float(np.percentile(boot_auc, 2.5)), float(np.percentile(boot_auc, 97.5))],
        'repeats': repeats,
        'seed': seed,
    }


def run_sirc_phase0(output_dir: Path, seeds=SEEDS, bootstrap_repeats: int = 2000,
                    bootstrap_seed: int = 20261205) -> dict:
    """Run zero-training SIRC evaluation on frozen Round 16 SURE checkpoints."""
    output_dir = Path(output_dir)
    if output_dir.exists() and (output_dir / 'summary.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed run: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    split = read_json(split_path)
    partitions = verify_split(split)
    train_ids = np.asarray(partitions['train'], np.int64)
    val_ids = np.asarray(partitions['validation'], np.int64)

    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_targets_all = np.asarray(cifar_train.targets, np.int64)
    train_pixels = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_pixels = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    train_targets = train_targets_all[train_ids]

    # Load clean test + 12 CIFAR-10-C domains once into CPU memory
    clean_pixels, clean_ids, clean_targets, clean_groups = domain_rows('cifar-clean')
    clean_nchw = np.ascontiguousarray(clean_pixels.transpose(0, 3, 1, 2))
    corrupt_nchw = {}
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        corrupt_nchw[dom] = np.ascontiguousarray(px.transpose(0, 3, 1, 2))

    rows = []
    per_seed_corrupt = {}
    calibration_records = {}
    max_logit_drift = 0.0

    with WakeGuard():
        for seed in seeds:
            t0 = time.perf_counter()
            group = (seed - 42) // 100
            ckpt_path = ROUND16_TRAINING / f'seed-{seed}/best.pt'
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model = build_sure().to('cuda')
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            model.eval().requires_grad_(False)

            # 1. Fit clean centroids strictly on clean Train (38,992)
            _, train_feats = predict(model, train_pixels, batch_size=256, pooled=True)
            centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)

            # 2. Freeze SIRC gate parameters (a, b) strictly on clean Validation (3,901)
            _, val_feats = predict(model, val_pixels, batch_size=256, pooled=True)
            val_shifts = sirc_shift_scores(val_feats, centroids)
            gates = {k: calibrate_sirc_gate(v) for k, v in val_shifts.items()}
            calibration_records[str(seed)] = {
                'checkpoint_sha256': digest(ckpt_path),
                'gates': gates,
            }

            # 3. Score Clean CIFAR-10 Test + 12 CIFAR-10-C conditions
            per_seed_corrupt[seed] = {
                m: {'errors': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=bool),
                    'scores': np.zeros((len(CORRUPTION_DOMAINS), len(clean_ids)), dtype=np.float64)}
                for m in SIRC_METHODS
            }

            all_domains = [('cifar-clean', clean_nchw), *[(d, corrupt_nchw[d]) for d in CORRUPTION_DOMAINS]]
            for dom_idx, (dom_name, dom_nchw) in enumerate(all_domains):
                logits, feats = predict(model, dom_nchw, batch_size=256, pooled=True)
                # Verify against Round 16 saved logits if present
                ref_npz = ROUND16_EVAL / dom_name / f'group-{group}/sure-logits.npz'
                if ref_npz.exists():
                    with np.load(ref_npz, allow_pickle=False) as z:
                        ref_logits = z['logits'][0]
                        drift = float(np.max(np.abs(logits - ref_logits)))
                        max_logit_drift = max(max_logit_drift, drift)

                probs = softmax(logits.astype(np.float64), axis=-1)
                shifts = sirc_shift_scores(feats, centroids)
                method_scores = {
                    'sure_msp': 1.0 - probs.max(axis=1),
                    'sirc_norm': sirc_risk_scores(probs, shifts['sirc_norm'],
                                                  gates['sirc_norm']['a'], gates['sirc_norm']['b']),
                    'sirc_centroid': sirc_risk_scores(probs, shifts['sirc_centroid'],
                                                      gates['sirc_centroid']['a'], gates['sirc_centroid']['b']),
                }
                # b3_answer_metrics expects 2 views; pass duplicated view and read view 'clean'
                probs2 = np.stack((probs, probs), axis=0)
                for m in SIRC_METHODS:
                    sc2 = np.stack((method_scores[m], method_scores[m]), axis=0)
                    metrics, decisions = b3_answer_metrics(clean_ids, clean_targets, probs2, sc2)
                    v = metrics['clean']
                    rows.append({
                        'seed': seed, 'domain': dom_name, 'method': m,
                        'accuracy': v['accuracy'], 'ece_15_bins': v['ece_15_bins'],
                        'error_auroc': v['error_auroc'], 'aurc': v['aurc'],
                        'risk_at_80': v['risk_at_80'], 'risk_at_90': v['risk_at_90'],
                        'risk_at_95': v['risk_at_95'], 'total_errors': v['total_errors'],
                    })
                    if dom_name != 'cifar-clean':
                        c_idx = dom_idx - 1
                        per_seed_corrupt[seed][m]['errors'][c_idx] = decisions['errors'][0]
                        per_seed_corrupt[seed][m]['scores'][c_idx] = method_scores[m]

            elapsed = time.perf_counter() - t0
            print(json.dumps({'event': 'sirc_seed_done', 'seed': seed, 'seconds': round(elapsed, 2)}), flush=True)

    # Aggregate clean & 12-condition macro averages across seeds
    summary_table = {}
    for split_name, filter_fn in (('clean', lambda r: r['domain'] == 'cifar-clean'),
                                  ('corrupted_12_macro', lambda r: r['domain'] != 'cifar-clean')):
        summary_table[split_name] = {}
        for m in SIRC_METHODS:
            sub = [r for r in rows if r['method'] == m and filter_fn(r)]
            summary_table[split_name][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95')
            }

    # Per-corruption breakdown
    per_corruption = {}
    for dom in CORRUPTION_DOMAINS:
        per_corruption[dom] = {}
        for m in SIRC_METHODS:
            sub = [r for r in rows if r['method'] == m and r['domain'] == dom]
            per_corruption[dom][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'error_auroc', 'risk_at_90')
            }

    # Paired group bootstrap on 12 corrupted conditions
    boot = {}
    for cand in ('sirc_norm', 'sirc_centroid'):
        boot[f'{cand}_minus_sure_msp'] = _paired_group_bootstrap_diff(
            clean_ids, clean_targets, clean_groups, per_seed_corrupt,
            candidate=cand, baseline='sure_msp',
            repeats=bootstrap_repeats, seed=bootstrap_seed,
        )

    # Gate evaluation per frozen plan
    gate_verdicts = {}
    for cand in ('sirc_norm', 'sirc_centroid'):
        b = boot[f'{cand}_minus_sure_msp']
        clean_r90_delta = summary_table['clean'][cand]['risk_at_90'] - summary_table['clean']['sure_msp']['risk_at_90']
        clean_auc_delta = summary_table['clean'][cand]['error_auroc'] - summary_table['clean']['sure_msp']['error_auroc']
        corrupt_pass = (b['risk90_ci95'][1] < 0.0) or (b['auroc_ci95'][0] > 0.0)
        clean_pass = (clean_r90_delta <= 0.0005) and (clean_auc_delta >= -0.0005)
        gate_verdicts[cand] = {
            'corrupted_pass': bool(corrupt_pass),
            'clean_pass': bool(clean_pass),
            'keep': bool(corrupt_pass and clean_pass),
            'clean_risk90_delta': float(clean_r90_delta),
            'clean_auroc_delta': float(clean_auc_delta),
        }

    write_csv(output_dir / 'metrics.csv', rows)
    summary = {
        'kind': 'round27-phase0-sirc-v1',
        'seeds': list(seeds),
        'max_logit_drift_vs_round16': max_logit_drift,
        'calibration': calibration_records,
        'summary_table': summary_table,
        'per_corruption': per_corruption,
        'bootstrap_12_corrupted': boot,
        'gate_verdicts': gate_verdicts,
    }
    write_json(output_dir / 'summary.json', summary)
    return summary
