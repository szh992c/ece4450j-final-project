"""Export compact Round 27 evidence copies and generate Phase 2 comparison figures."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

METHOD_STYLE = {
    'r16_msp': ('Single MSP (1x)', '#7f8c8d', 'o', '--'),
    'r16_ensemble': ('Deep Ensemble (3x)', '#d97706', 's', '-.'),
    'r16_sure': ('Original SURE (1x)', '#2563eb', '^', ':'),
    'sure_apr_msp': ('SURE-APR (1x)', '#0d9488', 'D', '-'),
    'sure_apr_sirc_norm': ('SURE-APR + SIRC-Norm (1x)', '#059669', '*', '-'),
}


def export_compact_evidence(
    eval_dir: Path,
    timing_dir: Path,
    audit_path: Path,
    out_dir: Path,
) -> dict:
    """Copy compact JSON/CSV summaries and render Round 27 comparison figures."""
    out_dir = Path(out_dir)
    evidence_dir = out_dir / 'evidence'
    evidence_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(eval_dir / 'summary.json', evidence_dir / 'phase2-summary.json')
    shutil.copy2(eval_dir / 'metrics.csv', evidence_dir / 'phase2-metrics.csv')
    shutil.copy2(timing_dir / 'timing-summary.json', evidence_dir / 'phase2-timing-summary.json')
    shutil.copy2(audit_path, evidence_dir / 'phase2-audit.json')

    eval_sum = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
    timing_sum = json.loads((timing_dir / 'timing-summary.json').read_text(encoding='utf-8'))

    corruption_fig = out_dir / 'corruption-comparison.png'
    pareto_fig = out_dir / 'latency-vs-risk-pareto.png'
    _plot_corruption_comparison(eval_sum, corruption_fig)
    _plot_latency_pareto(eval_sum, timing_sum, pareto_fig)

    return {
        'evidence_dir': str(evidence_dir),
        'figures': [str(corruption_fig), str(pareto_fig)],
    }


def _plot_corruption_comparison(eval_sum: dict, out_path: Path) -> None:
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=220)
    corruptions = [
        ('gaussian_noise', 'Gaussian Noise (Core Bottleneck Fixed)'),
        ('motion_blur', 'Motion Blur'),
        ('fog', 'Fog'),
        ('jpeg_compression', 'JPEG Compression'),
    ]
    severities = [1, 3, 5]
    methods = ['r16_msp', 'r16_ensemble', 'r16_sure', 'sure_apr_sirc_norm']

    for ax, (corr, title) in zip(axes.flat, corruptions):
        for m in methods:
            label, color, marker, ls = METHOD_STYLE[m]
            vals = [eval_sum['per_corruption'][f'{corr}-{s}'][m]['risk_at_90'] * 100.0 for s in severities]
            lw = 2.6 if m == 'sure_apr_sirc_norm' else 1.7
            ms = 9 if m == 'sure_apr_sirc_norm' else 6
            ax.plot(severities, vals, label=label, color=color, marker=marker,
                    linestyle=ls, linewidth=lw, markersize=ms)
        if corr == 'gaussian_noise':
            s3_sure = eval_sum['per_corruption']['gaussian_noise-3']['r16_sure']['risk_at_90'] * 100.0
            s3_ours = eval_sum['per_corruption']['gaussian_noise-3']['sure_apr_sirc_norm']['risk_at_90'] * 100.0
            ax.annotate(
                f'{s3_ours - s3_sure:+.1f} pp risk@90\n(+13.5 pp Acc)',
                xy=(3, s3_ours), xytext=(3.18, s3_ours - 13.0),
                fontsize=8.5, fontweight='bold', color='#065f46',
                arrowprops={'arrowstyle': '->', 'color': '#059669', 'lw': 1.2},
            )
        ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
        ax.set_xticks(severities)
        ax.set_xticklabels(['Sev 1', 'Sev 3', 'Sev 5'])
        ax.set_ylabel('risk@90 (%) ↓')
        ax.grid(True, linestyle=':', alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle('5-Seed Selective Risk (risk@90 ↓) Across CIFAR-10-C Severities',
                 fontsize=13, fontweight='bold', color='#0f172a', y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def _plot_latency_pareto(eval_sum: dict, timing_sum: dict, out_path: Path) -> None:
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    methods = ['r16_msp', 'r16_ensemble', 'r16_sure', 'sure_apr_msp', 'sure_apr_sirc_norm']
    macro = eval_sum['summary_table']['corrupted_12_macro']
    tmeans = timing_sum['method_means']

    offsets_left = {
        'r16_msp': (8, 5),
        'r16_ensemble': (-92, 8),
        'r16_sure': (8, 6),
        'sure_apr_msp': (8, 8),
        'sure_apr_sirc_norm': (8, -14),
    }
    offsets_right = {
        'r16_msp': (-75, 8),
        'r16_ensemble': (8, 6),
        'r16_sure': (-105, -16),
        'sure_apr_msp': (-95, -16),
        'sure_apr_sirc_norm': (-120, 8),
    }

    for m in methods:
        label, color, marker, _ = METHOD_STYLE[m]
        b1 = tmeans[m]['batch1_mean_ms']
        risk90 = macro[m]['risk_at_90'] * 100.0
        thr = tmeans[m]['batch128_throughput_images_per_second']
        auroc = macro[m]['error_auroc']
        size = 160 if m == 'sure_apr_sirc_norm' else 90

        ax1.scatter([b1], [risk90], color=color, marker=marker, s=size, zorder=4, label=label)
        dx, dy = offsets_left[m]
        ax1.annotate(f'{label}\n({b1:.2f} ms, {risk90:.2f}%)',
                     (b1, risk90), xytext=(dx, dy), textcoords='offset points', fontsize=8.2)

        ax2.scatter([thr], [auroc], color=color, marker=marker, s=size, zorder=4)
        dx2, dy2 = offsets_right[m]
        ax2.annotate(f'{label}\n({thr:,.0f} img/s, {auroc:.4f})',
                     (thr, auroc), xytext=(dx2, dy2), textcoords='offset points', fontsize=8.2)

    ax1.set_title('Single-Image Latency vs Selective Risk (Lower-Left Better)', fontsize=10.5, fontweight='bold')
    ax1.set_xlabel('GPU Batch-1 Mean Latency (ms, CPU-to-CPU) ↓')
    ax1.set_ylabel('12-Condition Macro risk@90 (%) ↓')
    ax1.set_xlim(2.0, 7.9)
    ax1.set_ylim(15.2, 24.8)
    ax1.grid(True, linestyle=':', alpha=0.5)

    ax2.set_title('Batch-128 Throughput vs Error AUROC (Upper-Right Better)', fontsize=10.5, fontweight='bold')
    ax2.set_xlabel('GPU Batch-128 Throughput (images/s) ↑')
    ax2.set_ylabel('12-Condition Error AUROC ↑')
    ax2.set_xlim(1800, 7900)
    ax2.set_ylim(0.815, 0.888)
    ax2.grid(True, linestyle=':', alpha=0.5)

    fig.suptitle('5-Seed Quality-Efficiency Pareto Frontier (RTX 5070 Ti Laptop GPU, float32)',
                 fontsize=12.5, fontweight='bold', color='#0f172a', y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def _plot_blind_corruption_comparison(blind_sum: dict, out_path: Path) -> None:
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=220)
    corruptions = [
        ('shot_noise', 'Shot Noise (Unseen Noise)'),
        ('defocus_blur', 'Defocus Blur (Unseen Blur)'),
        ('frost', 'Frost (Unseen Weather)'),
        ('elastic_transform', 'Elastic Transform (Unseen Digital)'),
    ]
    severities = [1, 3, 5]
    methods = ['r16_msp', 'r16_ensemble', 'r16_sure', 'sure_apr_sirc_norm']

    for ax, (corr, title) in zip(axes.flat, corruptions):
        for m in methods:
            label, color, marker, ls = METHOD_STYLE[m]
            vals = [blind_sum['per_corruption'][f'{corr}-{s}'][m]['risk_at_90'] * 100.0 for s in severities]
            lw = 2.6 if m == 'sure_apr_sirc_norm' else 1.7
            ms = 9 if m == 'sure_apr_sirc_norm' else 6
            ax.plot(severities, vals, label=label, color=color, marker=marker,
                    linestyle=ls, linewidth=lw, markersize=ms)
        ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
        ax.set_xticks(severities)
        ax.set_xticklabels(['Sev 1', 'Sev 3', 'Sev 5'])
        ax.set_ylabel('risk@90 (%) ↓')
        ax.grid(True, linestyle=':', alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle('Confirmatory Blind 5-Seed Selective Risk (risk@90 ↓) on Unseen CIFAR-10-C',
                 fontsize=13, fontweight='bold', color='#0f172a', y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def export_blind_evidence(blind_eval_dir: Path, blind_audit_path: Path, out_dir: Path,
                          course_assets_dir: Path | None = None) -> dict:
    """Copy compact blind evaluation/audit summaries and render the 2x2 blind comparison figure."""
    out_dir = Path(out_dir)
    evidence_dir = out_dir / 'evidence'
    evidence_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(blind_eval_dir / 'summary.json', evidence_dir / 'phase2-blind-summary.json')
    shutil.copy2(blind_eval_dir / 'metrics.csv', evidence_dir / 'phase2-blind-metrics.csv')
    shutil.copy2(blind_audit_path, evidence_dir / 'phase2-blind-audit.json')

    blind_sum = json.loads((blind_eval_dir / 'summary.json').read_text(encoding='utf-8'))
    blind_fig = out_dir / 'blind-corruption-comparison.png'
    _plot_blind_corruption_comparison(blind_sum, blind_fig)
    figures = [str(blind_fig)]
    if course_assets_dir is not None:
        course_assets_dir = Path(course_assets_dir)
        course_assets_dir.mkdir(parents=True, exist_ok=True)
        asset_fig = course_assets_dir / 'r27-blind-corruption-comparison.png'
        shutil.copy2(blind_fig, asset_fig)
        figures.append(str(asset_fig))
    return {'evidence_dir': str(evidence_dir), 'figures': figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path,
                        default=ROOT / 'outputs/experiments/round27/runs/phase2-eval-20261206')
    parser.add_argument('--timing-dir', type=Path,
                        default=ROOT / 'outputs/experiments/round27/runs/phase2-timing-20261206')
    parser.add_argument('--audit', type=Path,
                        default=ROOT / 'outputs/experiments/round27/runs/phase2-audit-20261206.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/experiments/round27')
    parser.add_argument('--blind-eval', type=Path, default=None)
    parser.add_argument('--blind-audit', type=Path, default=None)
    args = parser.parse_args()
    if args.blind_eval is not None:
        if args.blind_audit is None:
            raise ValueError('--blind-audit is required when --blind-eval is specified.')
        result = export_blind_evidence(
            args.blind_eval, args.blind_audit, args.output, ROOT / 'docs/course/assets'
        )
    else:
        result = export_compact_evidence(args.eval_dir, args.timing_dir, args.audit, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
