"""Round 28 post-hoc orthogonal 3-signal + temperature scaling ablation on frozen 5-seed sure_apr."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import shutil
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
import torch
from torchvision.datasets import CIFAR10

from .eval_blind_round27 import BLIND_DOMAINS, DEFAULT_BLIND_DIR, verify_and_load_blind_domains
from .eval_round27 import _resolve_run_dir
from src.b3_metrics import b3_answer_metrics
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, WakeGuard
from src.round15_training import predict
from src.round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from src.round27_mechanisms import calibrate_sirc_gate, sirc_risk_scores
from src.round27_sirc_eval import _paired_group_bootstrap_diff
from src.round27_training import ALLOWED_SEEDS, build_variant_model
from src.round28_posthoc import (
    angular_residual_shift,
    fit_normalized_pca_subspace,
    fit_temperature,
    multiplicative_dual_sirc_risk,
    normalized_entropy_risk,
)


ROUND28_METHODS = (
    'sure_apr_msp',
    'sure_apr_ts_msp',
    'sure_apr_sirc_norm',
    'sure_apr_sirc_res',
    'sure_apr_ts_sirc_norm_res',
    'sure_apr_ts_sirc_ent_norm_res',
)
DEFAULT_RUNS = (
    ROOT / 'outputs/experiments/round27/runs/phase1-20261205',
    ROOT / 'outputs/experiments/round27/runs/phase2-20261206',
)
DEFAULT_OUT = ROOT / 'outputs/experiments/round28/runs/posthoc-20261208'
DEFAULT_HIST_SUMMARY = ROOT / 'docs/experiments/round27/evidence/phase2-summary.json'
DEFAULT_BLIND_SUMMARY = ROOT / 'docs/experiments/round27/evidence/phase2-blind-summary.json'


@torch.inference_mode()
def _probe_latency(
    model: torch.nn.Module,
    sample_u8: np.ndarray,
    gate_norm: dict,
    gate_res: dict,
    mean_u: np.ndarray,
    v_perp: np.ndarray,
    temperature: float,
) -> dict:
    """Measure CPU uint8 -> GPU -> CPU (pred, risk) latency for SIRC-Norm vs Temp+Dual-Gate."""
    mean_t = torch.as_tensor(mean_u, device='cuda', dtype=torch.float32)
    vp_t = torch.as_tensor(v_perp, device='cuda', dtype=torch.float32)
    a_n, b_n = float(gate_norm['a']), float(gate_norm['b'])
    a_r, b_r = float(gate_res['a']), float(gate_res['b'])
    inv_t = 1.0 / float(temperature)

    def run_step(x_u8: np.ndarray, dual: bool):
        t0 = perf_counter()
        t = torch.from_numpy(x_u8).to('cuda')
        x = ((t.float() / 255.0) - 0.5) / 0.5
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
        h = model.avgpool(h).flatten(1)
        z = model.fc(h)
        h_f = h.float()
        s_norm = torch.linalg.norm(h_f, dim=1)
        exp_norm = torch.exp((-a_n * (s_norm - b_n)).clamp(-30.0, 30.0))
        if not dual:
            probs = torch.softmax(z.float(), dim=1)
            msp, pred = probs.max(dim=1)
            risk = (1.0 - msp).clamp_min(1e-12) * (1.0 + exp_norm)
        else:
            probs = torch.softmax(z.float() * inv_t, dim=1)
            msp, pred = probs.max(dim=1)
            u = h_f / s_norm.unsqueeze(1).clamp_min(1e-12)
            proj = torch.matmul(u - mean_t, vp_t)
            s_res = -torch.linalg.norm(proj, dim=1)
            exp_res = torch.exp((-a_r * (s_res - b_r)).clamp(-30.0, 30.0))
            risk = (1.0 - msp).clamp_min(1e-12) * (1.0 + exp_norm) * (1.0 + exp_res)
        pred_cpu = pred.cpu().numpy()
        risk_cpu = risk.cpu().numpy()
        torch.cuda.synchronize()
        dt = (perf_counter() - t0) * 1000.0
        return dt, pred_cpu, risk_cpu

    b1_inputs = [np.ascontiguousarray(sample_u8[i:i + 1]) for i in range(1000)]
    b128_input = np.ascontiguousarray(sample_u8[:128])
    results = {}
    for key, dual in (('sure_apr_sirc_norm', False), ('sure_apr_ts_sirc_norm_res', True)):
        for i in range(50):
            run_step(b1_inputs[i], dual)
        b1_times = [run_step(x, dual)[0] for x in b1_inputs]
        for _ in range(20):
            run_step(b128_input, dual)
        b128_times = [run_step(b128_input, dual)[0] for _ in range(100)]
        b128_mean = float(np.mean(b128_times))
        results[key] = {
            'batch1_mean_ms': float(np.mean(b1_times)),
            'batch1_p95_ms': float(np.percentile(b1_times, 95)),
            'batch128_mean_ms': b128_mean,
            'batch128_throughput_images_per_second': float(128000.0 / b128_mean),
        }
    results['delta_batch1_mean_ms'] = (
        results['sure_apr_ts_sirc_norm_res']['batch1_mean_ms'] - results['sure_apr_sirc_norm']['batch1_mean_ms']
    )
    return results


def _plot_ablation(summary: dict, out_fig: Path, course_asset: Path | None = None) -> None:
    plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    methods = [
        ('sure_apr_msp', 'APR+MSP', '#64748b'),
        ('sure_apr_ts_msp', 'APR+TS', '#0284c7'),
        ('sure_apr_sirc_norm', 'APR+Norm', '#059669'),
        ('sure_apr_sirc_res', 'APR+Res', '#d97706'),
        ('sure_apr_ts_sirc_norm_res', 'TS+Norm+Res', '#0f766e'),
        ('sure_apr_ts_sirc_ent_norm_res', 'TS+Ent+N+R', '#7c3aed'),
    ]
    labels = [m[1] for m in methods]
    colors = [m[2] for m in methods]
    x = np.arange(len(methods))
    w = 0.36

    st = summary['summary_table']
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=220)

    # Panel 1: ECE-15 (%)
    ece_h = [st['historical_12_macro'][k]['ece_15_bins'] * 100.0 for k, _, _ in methods]
    ece_b = [st['blind_diagnostic_12_macro'][k]['ece_15_bins'] * 100.0 for k, _, _ in methods]
    axes[0].bar(x - w / 2, ece_h, w, label='Historical 12-C', color='#1e3a8a', alpha=0.85)
    axes[0].bar(x + w / 2, ece_b, w, label='Blind Diag. 12-C', color='#0d9488', alpha=0.85)
    axes[0].set_title('Calibration ECE-15 (%) ↓', fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha='right', fontsize=8.3)
    axes[0].grid(axis='y', linestyle=':', alpha=0.5)
    axes[0].legend(frameon=False, fontsize=8.2)

    # Panel 2: Error AUROC
    auc_h = [st['historical_12_macro'][k]['error_auroc'] for k, _, _ in methods]
    auc_b = [st['blind_diagnostic_12_macro'][k]['error_auroc'] for k, _, _ in methods]
    axes[1].bar(x - w / 2, auc_h, w, label='Historical 12-C', color='#1e3a8a', alpha=0.85)
    axes[1].bar(x + w / 2, auc_b, w, label='Blind Diag. 12-C', color='#0d9488', alpha=0.85)
    axes[1].set_title('Error Detection AUROC ↑', fontweight='bold')
    axes[1].set_ylim(min(min(auc_h), min(auc_b)) - 0.008, max(max(auc_h), max(auc_b)) + 0.005)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha='right', fontsize=8.3)
    axes[1].grid(axis='y', linestyle=':', alpha=0.5)

    # Panel 3: frost-5 risk@90 (%) vs macro risk@90 (%)
    r90_frost = [st['frost_5'][k]['risk_at_90'] * 100.0 for k, _, _ in methods]
    axes[2].bar(x, r90_frost, 0.56, color=colors, alpha=0.9)
    axes[2].axhline(19.67, color='#2563eb', linestyle='--', linewidth=1.2, label='Orig. SURE frost-5 (19.67%)')
    axes[2].set_title('frost-5 risk@90 (%) ↓', fontweight='bold')
    axes[2].set_ylim(min(r90_frost) - 1.0, max(r90_frost) + 1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=25, ha='right', fontsize=8.3)
    axes[2].grid(axis='y', linestyle=':', alpha=0.5)
    axes[2].legend(frameon=False, fontsize=8.2)

    fig.suptitle('Round 28 Post-Hoc Orthogonal Scoring & Temperature Scaling (5-Seed Frozen sure_apr)',
                 fontsize=12, fontweight='bold', color='#0f172a', y=1.02)
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches='tight')
    plt.close(fig)
    if course_asset is not None:
        course_asset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_fig, course_asset)


def evaluate_round28(
    runs_dir: Sequence[Path] = DEFAULT_RUNS,
    blind_dir: Path = DEFAULT_BLIND_DIR,
    output_dir: Path = DEFAULT_OUT,
    hist_summary_path: Path = DEFAULT_HIST_SUMMARY,
    blind_summary_path: Path = DEFAULT_BLIND_SUMMARY,
    seeds: Sequence[int] = ALLOWED_SEEDS,
    bootstrap_repeats: int = 2000,
    bootstrap_seed: int = 20261205,
) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and (output_dir / 'summary.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed Round 28 evaluation: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    partitions = verify_split(read_json(split_path))
    train_ids = np.asarray(partitions['train'], np.int64)
    val_ids = np.asarray(partitions['validation'], np.int64)

    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_pixels = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_pixels = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    val_targets = np.asarray(cifar_train.targets, np.int64)[val_ids]

    clean_pixels, clean_ids, clean_targets, clean_groups = domain_rows('cifar-clean')
    clean_nchw = np.ascontiguousarray(clean_pixels.transpose(0, 3, 1, 2))
    hist_nchw = {}
    for dom in CORRUPTION_DOMAINS:
        px, dom_ids, dom_targets, _ = domain_rows(dom)
        np.testing.assert_array_equal(dom_ids, clean_ids)
        np.testing.assert_array_equal(dom_targets, clean_targets)
        hist_nchw[dom] = np.ascontiguousarray(px.transpose(0, 3, 1, 2))
    blind_nchw, blind_hashes = verify_and_load_blind_domains(blind_dir, clean_targets)

    hist_summary = read_json(hist_summary_path)
    blind_summary = read_json(blind_summary_path)
    frozen_calib = hist_summary.get('calibration', {})

    all_domains = [
        ('cifar-clean', 'clean', clean_nchw),
        *[(d, 'historical', hist_nchw[d]) for d in CORRUPTION_DOMAINS],
        *[(d, 'blind_diagnostic', blind_nchw[d]) for d in BLIND_DOMAINS],
    ]

    rows: list[dict] = []
    split_arrays = {
        split_key: {
            s: {
                m: {
                    'errors': np.zeros((n_doms, len(clean_ids)), dtype=bool),
                    'scores': np.zeros((n_doms, len(clean_ids)), dtype=np.float64),
                }
                for m in ROUND28_METHODS
            }
            for s in seeds
        }
        for split_key, n_doms in (('clean', 1), ('historical', len(CORRUPTION_DOMAINS)),
                                   ('blind_diagnostic', len(BLIND_DOMAINS)))
    }
    split_counters = {'clean': 0, 'historical': 0, 'blind_diagnostic': 0}
    dom_slot = {}
    for dom_name, dom_group, _ in all_domains:
        dom_slot[dom_name] = (dom_group, split_counters[dom_group])
        split_counters[dom_group] += 1

    calibration = {}
    checkpoint_sha256 = {}
    latency_probe = None

    with WakeGuard():
        for s in seeds:
            run_dir = _resolve_run_dir(runs_dir, 'sure_apr', s)
            ckpt_path = run_dir / 'best.pt'
            ckpt_sha = digest(ckpt_path)
            checkpoint_sha256[f'sure_apr_seed_{s}'] = ckpt_sha

            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model = build_variant_model('sure_apr').to('cuda').eval().requires_grad_(False)
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # Clean-only fitting: Train PCA subspace (95% variance) & Clean Val Temp + Gates
            _, train_feats = predict(model, train_pixels, batch_size=256, pooled=True)
            subspace = fit_normalized_pca_subspace(train_feats, variance_threshold=0.95)
            val_logits, val_feats = predict(model, val_pixels, batch_size=256, pooled=True)
            temp_info = fit_temperature(val_logits, val_targets)

            val_norms = np.linalg.norm(val_feats.astype(np.float64), axis=1)
            gate_norm = calibrate_sirc_gate(val_norms)
            if f'sure_apr_seed_{s}' in frozen_calib:
                exp_g = frozen_calib[f'sure_apr_seed_{s}']['gates']['sirc_norm']
                assert abs(gate_norm['a'] - exp_g['a']) <= 1e-12
                assert abs(gate_norm['b'] - exp_g['b']) <= 1e-12

            val_res = angular_residual_shift(val_feats, subspace)
            gate_res = calibrate_sirc_gate(val_res)

            calibration[f'sure_apr_seed_{s}'] = {
                'checkpoint_sha256': ckpt_sha,
                'temperature': temp_info,
                'pca_subspace': {
                    'k': subspace['k'],
                    'residual_dim': subspace['residual_dim'],
                    'explained_variance': subspace['explained_variance'],
                    'variance_threshold': subspace['variance_threshold'],
                },
                'gates': {'sirc_norm': gate_norm, 'sirc_res': gate_res},
            }

            if s == seeds[0]:
                latency_probe = _probe_latency(
                    model, clean_nchw, gate_norm, gate_res,
                    subspace['mean_u'], subspace['v_perp'], temp_info['temperature'],
                )

            temp = temp_info['temperature']
            for dom_name, dom_group, dom_x in all_domains:
                logits, feats = predict(model, dom_x, batch_size=256, pooled=True)
                probs_raw = softmax(logits.astype(np.float64), axis=-1)
                probs_t = softmax(logits.astype(np.float64) / temp, axis=-1)
                np.testing.assert_array_equal(probs_t.argmax(axis=1), probs_raw.argmax(axis=1))

                s_norm = np.linalg.norm(feats.astype(np.float64), axis=1)
                s_res = angular_residual_shift(feats, subspace)

                base_raw = 1.0 - probs_raw.max(axis=1)
                base_t = 1.0 - probs_t.max(axis=1)
                ent_t = normalized_entropy_risk(probs_t)

                method_inputs = {
                    'sure_apr_msp': (probs_raw, base_raw),
                    'sure_apr_ts_msp': (probs_t, base_t),
                    'sure_apr_sirc_norm': (probs_raw, sirc_risk_scores(probs_raw, s_norm, gate_norm['a'], gate_norm['b'])),
                    'sure_apr_sirc_res': (probs_raw, sirc_risk_scores(probs_raw, s_res, gate_res['a'], gate_res['b'])),
                    'sure_apr_ts_sirc_norm_res': (
                        probs_t, multiplicative_dual_sirc_risk(base_t, s_norm, gate_norm, s_res, gate_res)
                    ),
                    'sure_apr_ts_sirc_ent_norm_res': (
                        probs_t, multiplicative_dual_sirc_risk(ent_t, s_norm, gate_norm, s_res, gate_res)
                    ),
                }

                grp, slot_idx = dom_slot[dom_name]
                for m_name, (p_mat, sc_vec) in method_inputs.items():
                    p2 = np.stack((p_mat, p_mat), axis=0)
                    sc2 = np.stack((sc_vec, sc_vec), axis=0)
                    metrics, decisions = b3_answer_metrics(clean_ids, clean_targets, p2, sc2)
                    v = metrics['clean']
                    hc95 = (p_mat.max(axis=1) >= 0.95) & decisions['errors'][0]
                    rows.append({
                        'seed': s,
                        'domain': dom_name,
                        'domain_group': grp,
                        'method': m_name,
                        'accuracy': v['accuracy'],
                        'ece_15_bins': v['ece_15_bins'],
                        'error_auroc': v['error_auroc'],
                        'aurc': v['aurc'],
                        'risk_at_80': v['risk_at_80'],
                        'risk_at_90': v['risk_at_90'],
                        'risk_at_95': v['risk_at_95'],
                        'total_errors': v['total_errors'],
                        'hc99_errors': v['high_confidence']['errors'],
                        'hc99_predictions': v['high_confidence']['predictions'],
                        'hc95_errors': int(hc95.sum()),
                        'hc95_predictions': int((p_mat.max(axis=1) >= 0.95).sum()),
                    })
                    split_arrays[grp][s][m_name]['errors'][slot_idx] = decisions['errors'][0]
                    split_arrays[grp][s][m_name]['scores'][slot_idx] = sc_vec

            for k, val in model.state_dict().items():
                if not torch.equal(before[k], val.cpu()):
                    raise RuntimeError(f'Frozen model state modified during Round 28 eval: {k}')
            print(json.dumps({'event': 'round28_seed_done', 'seed': s, 'temp': round(temp, 4), 'pca_k': subspace['k']}), flush=True)

    split_filters = (
        ('clean', lambda r: r['domain'] == 'cifar-clean'),
        ('historical_12_macro', lambda r: r['domain_group'] == 'historical'),
        ('blind_diagnostic_12_macro', lambda r: r['domain_group'] == 'blind_diagnostic'),
        ('gaussian_noise_3', lambda r: r['domain'] == 'gaussian_noise-3'),
        ('frost_5', lambda r: r['domain'] == 'frost-5'),
        ('shot_noise_3', lambda r: r['domain'] == 'shot_noise-3'),
        ('defocus_blur_5', lambda r: r['domain'] == 'defocus_blur-5'),
    )
    summary_table = {}
    high_confidence_totals = {}
    for split_name, fn in split_filters:
        summary_table[split_name] = {}
        high_confidence_totals[split_name] = {}
        for m in ROUND28_METHODS:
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

    # Exact parity guard against sealed Round 27 summaries
    for m in ('sure_apr_msp', 'sure_apr_sirc_norm'):
        for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
            assert abs(summary_table['clean'][m][k] - hist_summary['summary_table']['clean'][m][k]) <= 1e-12
            assert abs(summary_table['historical_12_macro'][m][k] - hist_summary['summary_table']['corrupted_12_macro'][m][k]) <= 1e-12
            assert abs(summary_table['blind_diagnostic_12_macro'][m][k] - blind_summary['summary_table']['blind_12_macro'][m][k]) <= 1e-12

    per_corruption = {}
    for dom in (*CORRUPTION_DOMAINS, *BLIND_DOMAINS):
        per_corruption[dom] = {}
        for m in ROUND28_METHODS:
            sub = [r for r in rows if r['method'] == m and r['domain'] == dom]
            per_corruption[dom][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'risk_at_90')
            }

    paired_bootstrap = {}
    cands = ('sure_apr_ts_msp', 'sure_apr_sirc_res', 'sure_apr_ts_sirc_norm_res', 'sure_apr_ts_sirc_ent_norm_res')
    for split_key, arr_key in (
        ('clean', 'clean'),
        ('historical_12_macro', 'historical'),
        ('blind_diagnostic_12_macro', 'blind_diagnostic'),
    ):
        paired_bootstrap[split_key] = {}
        for cand in cands:
            for base in ('sure_apr_msp', 'sure_apr_sirc_norm'):
                paired_bootstrap[split_key][f'{cand}_minus_{base}'] = _paired_group_bootstrap_diff(
                    clean_ids, clean_targets, clean_groups, split_arrays[arr_key],
                    candidate=cand, baseline=base,
                    repeats=bootstrap_repeats, seed=bootstrap_seed,
                )

    write_csv(output_dir / 'metrics.csv', rows)
    summary = {
        'kind': 'round28-posthoc-orthogonal-ablation-v1',
        'seeds': list(seeds),
        'methods': list(ROUND28_METHODS),
        'historical_domains': list(CORRUPTION_DOMAINS),
        'blind_diagnostic_domains': list(BLIND_DOMAINS),
        'blind_file_sha256': blind_hashes,
        'checkpoint_sha256': checkpoint_sha256,
        'calibration': calibration,
        'latency_probe': latency_probe,
        'summary_table': summary_table,
        'high_confidence_totals': high_confidence_totals,
        'per_corruption': per_corruption,
        'paired_bootstrap': paired_bootstrap,
        'bootstrap_repeats': bootstrap_repeats,
        'bootstrap_seed': bootstrap_seed,
    }
    write_json(output_dir / 'summary.json', summary)
    _plot_ablation(
        summary,
        ROOT / 'docs/experiments/round28/posthoc-ablation.png',
        ROOT / 'docs/course/assets/r28-posthoc-ablation.png',
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', default=list(DEFAULT_RUNS))
    parser.add_argument('--blind-dir', type=Path, default=DEFAULT_BLIND_DIR)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', choices=ALLOWED_SEEDS, default=list(ALLOWED_SEEDS))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    summary = evaluate_round28(
        runs_dir=args.runs,
        blind_dir=args.blind_dir,
        output_dir=args.output,
        seeds=tuple(args.seeds),
        bootstrap_repeats=args.bootstrap_repeats,
    )
    print(json.dumps({
        'clean': summary['summary_table']['clean'],
        'historical_12_macro': summary['summary_table']['historical_12_macro'],
        'blind_diagnostic_12_macro': summary['summary_table']['blind_diagnostic_12_macro'],
        'frost_5': summary['summary_table']['frost_5'],
        'latency_probe': summary['latency_probe'],
    }, indent=2))


if __name__ == '__main__':
    main()
