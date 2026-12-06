"""Generate verified English visual assets in docs/course/assets/ for the Round 27 presentation and final report."""

from pathlib import Path
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_round27 import _forward_logits_and_pooled, _independent_softmax
from src.models import build_classifier
from src.round14_data import read_json, verify_split
from src.round15_execution import SOURCES, TRAINING
from src.round16_evaluation import domain_rows
from src.round27_sirc_eval import ROUND16_TRAINING
from src.round27_training import build_variant_model
from src.sure_training import build_sure


CIFAR10_CLASSES = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
)


def copy_phase2_figures(assets_dir: Path) -> None:
    r27_dir = ROOT / 'docs/experiments/round27'
    shutil.copy2(r27_dir / 'corruption-comparison.png', assets_dir / 'r27-corruption-comparison.png')
    shutil.copy2(r27_dir / 'latency-vs-risk-pareto.png', assets_dir / 'r27-latency-pareto.png')


def build_sure_paradox_chart(eval_sum: dict, out_path: Path) -> None:
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.9})
    fig, (ax_acc, ax_risk) = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=220)

    domains = ['motion_blur-5', 'gaussian_noise-3']
    domain_labels = ['Motion Blur (Severity 5)\nOriginal SURE Beats Ensemble', 'Gaussian Noise (Severity 3)\nOriginal SURE Bottleneck -> Fixed']
    methods = ['r16_msp', 'r16_ensemble', 'r16_sure', 'sure_apr_sirc_norm']
    labels = ['Single MSP (1x)', 'Deep Ensemble (3x)', 'Original SURE (1x)', 'SURE-APR + SIRC-Norm (1x)']
    colors = ['#64748b', '#d97706', '#2563eb', '#059669']

    x = np.arange(len(domains))
    width = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    for idx, (m, lbl, col) in enumerate(zip(methods, labels, colors)):
        acc_vals = [eval_sum['per_corruption'][d][m]['accuracy'] * 100.0 for d in domains]
        risk_vals = [eval_sum['per_corruption'][d][m]['risk_at_90'] * 100.0 for d in domains]
        aurocs = [eval_sum['per_corruption'][d][m]['error_auroc'] for d in domains]

        bars_a = ax_acc.bar(x + offsets[idx], acc_vals, width=width * 0.92, label=lbl, color=col, edgecolor='white', linewidth=0.6)
        bars_r = ax_risk.bar(x + offsets[idx], risk_vals, width=width * 0.92, label=lbl, color=col, edgecolor='white', linewidth=0.6)

        for b, val in zip(bars_a, acc_vals):
            ax_acc.text(b.get_x() + b.get_width() / 2.0, val + 1.2, f'{val:.1f}%',
                        ha='center', va='bottom', fontsize=8.3, fontweight='bold', color='#1e293b')
        for b, val, auroc in zip(bars_r, risk_vals, aurocs):
            ax_risk.text(b.get_x() + b.get_width() / 2.0, val + 1.1, f'{val:.1f}%\n({auroc:.3f})',
                         ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#1e293b')

    ax_acc.set_title('Classification Accuracy (%) - Higher Is Better', fontweight='bold', color='#0f172a', pad=10)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(domain_labels, fontsize=9.3, fontweight='bold', color='#1e293b')
    ax_acc.set_ylim(0, 96)
    ax_acc.set_ylabel('Accuracy (%)', fontweight='bold', color='#334155')
    ax_acc.grid(axis='y', linestyle='--', alpha=0.35, color='#94a3b8')
    ax_acc.spines['top'].set_visible(False)
    ax_acc.spines['right'].set_visible(False)

    ax_risk.set_title('Selective Risk@90 (%) & (AUROC) - Lower Is Better', fontweight='bold', color='#0f172a', pad=10, fontsize=10.5)
    ax_risk.set_xticks(x)
    ax_risk.set_xticklabels(domain_labels, fontsize=9.3, fontweight='bold', color='#1e293b')
    ax_risk.set_ylim(0, 82)
    ax_risk.set_ylabel('risk@90 (%)', fontweight='bold', color='#334155')
    ax_risk.grid(axis='y', linestyle='--', alpha=0.35, color='#94a3b8')
    ax_risk.spines['top'].set_visible(False)
    ax_risk.spines['right'].set_visible(False)

    # Callout on Gaussian Noise 3 accuracy gap
    ax_acc.annotate('+13.5 pp Acc\nover Orig. SURE',
                    xy=(1 + offsets[3], 50.13), xytext=(1 + offsets[3] - 0.08, 69.5),
                    arrowprops=dict(arrowstyle='->', color='#059669', lw=1.6),
                    fontsize=8.6, fontweight='bold', color='#065f46', ha='center',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#ecfdf5', ec='#059669', lw=0.9))
    ax_risk.annotate('-14.6 pp risk@90\n(+0.060 AUROC)',
                     xy=(1 + offsets[3], 46.51), xytext=(1 + offsets[3], 71.0),
                     arrowprops=dict(arrowstyle='->', color='#059669', lw=1.6),
                     fontsize=8.5, fontweight='bold', color='#065f46', ha='center',
                     bbox=dict(boxstyle='round,pad=0.3', fc='#ecfdf5', ec='#059669', lw=0.9))

    handles, leg_labels = ax_acc.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc='upper center', ncol=4, frameon=True,
               facecolor='#f8fafc', edgecolor='#cbd5e1', bbox_to_anchor=(0.5, 0.99), fontsize=9.3)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_method_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 5.1), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')

    def box(x, y, w, h, title, body, fc='#ffffff', ec='#1e3a5f', title_color='#0f172a', lw=1.5):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5,rounding_size=1.2',
                               facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(patch)
        title_lines = title.count('\n') + 1
        ax.text(x + w / 2.0, y + h - 1.1, title, ha='center', va='top',
                fontsize=9.6, fontweight='bold', color=title_color)
        body_top = y + h - (1.2 + 2.1 * title_lines)
        ax.text(x + w / 2.0, (y + body_top) / 2.0, body, ha='center', va='center',
                fontsize=8.3, color='#334155', linespacing=1.3)

    def arrow(x1, y1, x2, y2, color='#475569', label=None, ly=None):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=1.8, mutation_scale=13))
        if label:
            ax.text((x1 + x2) / 2.0, ly if ly is not None else (y1 + y2) / 2.0 + 1.0, label,
                    ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=color)

    # Outer containers
    train_panel = FancyBboxPatch((1.5, 25.5), 97, 22.5, boxstyle='round,pad=0.4,rounding_size=1.5',
                                 facecolor='#f0fdf4', edgecolor='#0d9488', linewidth=1.4, linestyle='--')
    ax.add_patch(train_panel)
    ax.text(3.2, 46.5, 'TRAINING STAGE (Clean CIFAR-10 Train 38,992 only | 0 Corruption Exposure | 0 Extra Forward Passes vs Orig. SURE)',
            fontsize=9.4, fontweight='bold', color='#0f766e')

    infer_panel = FancyBboxPatch((1.5, 1.5), 97, 21.5, boxstyle='round,pad=0.4,rounding_size=1.5',
                                 facecolor='#eff6ff', edgecolor='#1d4ed8', linewidth=1.4, linestyle='--')
    ax.add_patch(infer_panel)
    ax.text(3.2, 21.6, 'TEST-TIME INFERENCE (1x Forward Pass = 2.912 ms/img | 2.42x Faster than 3x Ensemble | Calibrated Strictly on Clean Val)',
            fontsize=9.4, fontweight='bold', color='#1e40af')

    # Training blocks
    box(3.5, 28.0, 17.5, 15.0,
        'Clean Inputs\n(B images)',
        'Standard norm\nx_i, y_i + partner x_p\nStrict clean split\n(SHA-256 audited)',
        fc='#ffffff', ec='#0f766e')

    box(25.0, 35.8, 28.5, 9.2,
        'M1 Half A: RegMixup (50% Batch)',
        'Linear pixel interpolation:\nlam*x_i + (1-lam)*x_p, lam~Beta(10,10)\nMixes foreground geometry & soft targets',
        fc='#ffffff', ec='#0284c7')

    box(25.0, 26.8, 28.5, 8.2,
        'M1 Half B: Clean-APR (50% Batch)',
        '2D rfft2: keep Phase P(x_i) [label=y_i]\nMix Amp (1-a)|F(x_i)| + a|F(x_p)| -> irfft2',
        fc='#ecfdf5', ec='#059669', title_color='#065f46', lw=2.0)

    box(58.0, 28.0, 19.5, 15.0,
        'Unified Aux Batch\n(Size = B)',
        'Clean and auxiliary batches\nSeparate ResNet-18 forwards\n+ correctness ranking loss\n+ SAM (rho=0.05) + SWA',
        fc='#ffffff', ec='#0f766e')

    box(81.5, 28.0, 15.0, 15.0,
        'SURE-APR Model\n(Single ResNet-18)',
        '16.57 h / 5 seeds\n(Same budget as\nOrig. SURE 16.72 h)\n50.13% GN-3 Acc',
        fc='#dcfce7', ec='#15803d', title_color='#14532d', lw=2.0)

    arrow(21.4, 38.5, 24.7, 40.2, color='#0284c7')
    arrow(21.4, 32.5, 24.7, 30.8, color='#059669')
    arrow(53.9, 40.2, 57.6, 37.5, color='#0284c7')
    arrow(53.9, 30.8, 57.6, 33.5, color='#059669')
    arrow(77.9, 35.5, 81.2, 35.5, color='#15803d')

    # Inference blocks
    box(3.5, 4.0, 16.5, 14.5,
        'Test Sample x\n(Clean / Shift)',
        'CIFAR-10 / 10-C\nSingle 32x32 tensor\nNo TTA, no multi-\nbranch forwarding',
        fc='#ffffff', ec='#1d4ed8')

    box(24.0, 4.0, 21.5, 14.5,
        'ResNet-18 Backbone\n(Single 1x Pass)',
        'Shared Conv + ResBlocks\n-> AvgPool feature h(x)\n-> Cosine head logits z',
        fc='#ffffff', ec='#1d4ed8')

    box(50.0, 12.2, 22.0, 7.2,
        'Path 1: Predictive MSP',
        'p = softmax(z), y_hat = argmax(p)\nBase risk = max(1 - max(p), 1e-12)',
        fc='#ffffff', ec='#2563eb')

    box(49.2, 2.8, 23.6, 8.2,
        'Path 2: Feature Norm s2',
        's2(x) = ||h(x)||_2  (0 extra passes!)\nClean-val gate: a=1/std, b=mu-std',
        fc='#fefce8', ec='#ca8a04', title_color='#854d0e', lw=1.8)

    box(76.5, 4.0, 20.0, 14.5,
        'M2: SIRC-Norm Output\n(Class + Risk Score)',
        'Predicted class y_hat unchanged\nRisk = base risk * (1 + exp(t))\nt = clip(-a(s2-b), -30, 30)\n79.34% accuracy | 16.46% risk@90',
        fc='#dbeafe', ec='#1d4ed8', title_color='#1e3a8a', lw=2.0)

    arrow(20.4, 11.2, 23.7, 11.2, color='#1d4ed8')
    arrow(45.9, 13.8, 49.7, 15.2, color='#2563eb')
    arrow(45.9, 8.8, 49.7, 7.0, color='#ca8a04')
    arrow(72.4, 15.2, 76.2, 13.5, color='#1d4ed8')
    arrow(72.4, 7.0, 76.2, 9.0, color='#ca8a04')

    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


@torch.inference_mode()
def build_corruption_cases(out_path: Path, case_json_path: Path) -> None:
    seed = 142
    split = verify_split(read_json(SOURCES / 'split-manifest.json'))
    ds = CIFAR10(root=str(ROOT / 'data'), train=True, download=False)
    val_ids = np.asarray(split['validation'], dtype=np.int64)
    val_pixels_nchw = np.ascontiguousarray(ds.data[val_ids].transpose(0, 3, 1, 2))

    # Load three seed-142 models strictly in eval mode on CPU/CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    msp_ckpt = torch.load(TRAINING / f'group-1/main-{seed}/best.pt', map_location='cpu', weights_only=True)
    msp_model = build_classifier().to(device).eval().requires_grad_(False)
    msp_model.load_state_dict(msp_ckpt['model_state_dict'], strict=True)

    sure_ckpt = torch.load(ROUND16_TRAINING / f'seed-{seed}/best.pt', map_location='cpu', weights_only=True)
    sure_model = build_sure().to(device).eval().requires_grad_(False)
    sure_model.load_state_dict(sure_ckpt['model_state_dict'], strict=True)

    apr_ckpt_path = ROOT / f'outputs/experiments/round27/runs/phase1-20261205/sure_apr-seed-{seed}/best.pt'
    apr_ckpt = torch.load(apr_ckpt_path, map_location='cpu', weights_only=True)
    apr_model = build_variant_model('sure_apr').to(device).eval().requires_grad_(False)
    apr_model.load_state_dict(apr_ckpt['model_state_dict'], strict=True)

    # Calibrate SIRC-Norm on Clean Validation
    _, val_feats_apr = _forward_logits_and_pooled(apr_model, val_pixels_nchw, batch_size=256)
    val_norms = np.linalg.norm(val_feats_apr.astype(np.float64), axis=1)
    a_gate = 1.0 / float(val_norms.std(ddof=0))
    b_gate = float(val_norms.mean()) - float(val_norms.std(ddof=0))

    def eval_domain(dom: str):
        px, ids, targets, _ = domain_rows(dom)
        nchw = np.ascontiguousarray(px.transpose(0, 3, 1, 2))
        logits_m, _ = _forward_logits_and_pooled(msp_model, nchw, batch_size=256)
        logits_s, _ = _forward_logits_and_pooled(sure_model, nchw, batch_size=256)
        logits_a, feats_a = _forward_logits_and_pooled(apr_model, nchw, batch_size=256)

        probs_m = _independent_softmax(logits_m)
        probs_s = _independent_softmax(logits_s)
        probs_a = _independent_softmax(logits_a)

        msp_m = probs_m.max(axis=1)
        msp_s = probs_s.max(axis=1)
        msp_a = probs_a.max(axis=1)

        norms_a = np.linalg.norm(feats_a.astype(np.float64), axis=1)
        sirc_risk = np.maximum(1.0 - msp_a, 1e-12) * (1.0 + np.exp(np.clip(-a_gate * (norms_a - b_gate), -30.0, 30.0)))
        # Compute risk percentile in this domain (top >90% = rejected at 90% coverage)
        pct_sirc = np.argsort(np.argsort(sirc_risk)) / (len(sirc_risk) - 1) * 100.0
        pct_msp = np.argsort(np.argsort(1.0 - msp_m)) / (len(msp_m) - 1) * 100.0

        return {
            'pixels': px, 'ids': ids, 'targets': targets,
            'pred_m': probs_m.argmax(axis=1), 'msp_m': msp_m, 'pct_m': pct_msp,
            'pred_s': probs_s.argmax(axis=1), 'msp_s': msp_s,
            'pred_a': probs_a.argmax(axis=1), 'msp_a': msp_a,
            'sirc_risk': sirc_risk, 'pct_a': pct_sirc,
        }

    clean = eval_domain('cifar-clean')
    gn3 = eval_domain('gaussian_noise-3')
    mb5 = eval_domain('motion_blur-5')
    fog5 = eval_domain('fog-5')

    # Helper to pick clean interpretable indices
    # 1) Clean image where all 3 are correct with high MSP
    idx_clean = int(np.where(
        (clean['pred_m'] == clean['targets']) &
        (clean['pred_s'] == clean['targets']) &
        (clean['pred_a'] == clean['targets']) &
        (clean['msp_m'] > 0.99) & (clean['msp_a'] > 0.98)
    )[0][2])

    # 2) GN-3 Accuracy recovery: MSP & Orig SURE wrong (MSP overconfident >=0.95), SURE-APR correct & confident
    cand_rec = np.where(
        (gn3['pred_m'] != gn3['targets']) &
        (gn3['pred_s'] != gn3['targets']) &
        (gn3['pred_a'] == gn3['targets']) &
        (gn3['msp_m'] >= 0.95) &
        (gn3['msp_a'] >= 0.85)
    )[0]
    idx_gn_rec = int(cand_rec[0])

    # 3) GN-3 Selective risk detection: Single MSP fails overconfidently (>=0.92 MSP, accepted at 90% cov!),
    #    while SURE-APR + SIRC-Norm assigns top-10% risk (rejected at 90% coverage!)
    cand_rej = np.where(
        (gn3['pred_m'] != gn3['targets']) &
        (gn3['msp_m'] >= 0.95) &
        (gn3['pct_m'] < 85.0) &
        (gn3['pred_a'] != gn3['targets']) &
        (gn3['pct_a'] >= 92.0)
    )[0]
    idx_gn_rej = int(cand_rej[0])

    # 4) Motion Blur 5 recovery: Single MSP & Ensemble-style failure vs SURE-APR recovery
    cand_mb = np.where(
        (mb5['pred_m'] != mb5['targets']) &
        (mb5['msp_m'] >= 0.90) &
        (mb5['pred_a'] == mb5['targets']) &
        (mb5['msp_a'] >= 0.85)
    )[0]
    idx_mb_rec = int(cand_mb[0])

    cases = [
        ('Clean CIFAR-10\n(In-Distribution)', clean, idx_clean, 'Normal Baseline'),
        ('Gaussian Noise 3\n(Accuracy Recovery)', gn3, idx_gn_rec, 'SURE-APR Corrects Prediction'),
        ('Gaussian Noise 3\n(Risk Rejection @90%)', gn3, idx_gn_rej, 'SIRC-Norm Flags & Rejects Error'),
        ('Motion Blur 5\n(Blur Recovery)', mb5, idx_mb_rec, 'SURE-APR Retains Correct Class'),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 4.9), dpi=220)
    saved_records = []

    for ax, (title, dom_res, idx, badge) in zip(axes, cases):
        img = dom_res['pixels'][idx]
        t_cls = CIFAR10_CLASSES[int(dom_res['targets'][idx])]
        pm_cls = CIFAR10_CLASSES[int(dom_res['pred_m'][idx])]
        ps_cls = CIFAR10_CLASSES[int(dom_res['pred_s'][idx])]
        pa_cls = CIFAR10_CLASSES[int(dom_res['pred_a'][idx])]

        ok_m = 'OK' if int(dom_res['pred_m'][idx]) == int(dom_res['targets'][idx]) else 'ERR'
        ok_s = 'OK' if int(dom_res['pred_s'][idx]) == int(dom_res['targets'][idx]) else 'ERR'
        ok_a = 'OK' if int(dom_res['pred_a'][idx]) == int(dom_res['targets'][idx]) else 'ERR'

        ax.imshow(img, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('#059669' if ok_a == 'OK' else '#dc2626')
            sp.set_linewidth(2.0)

        ax.set_title(f'{title}\nTrue: {t_cls} (#{int(dom_res["ids"][idx])})',
                     fontsize=9.2, fontweight='bold', color='#0f172a', pad=6)

        risk_state = 'REJECT (@90%)' if dom_res['pct_a'][idx] >= 90.0 else 'ACCEPT (@90%)'
        info = (
            f'MSP(1x): {pm_cls} ({dom_res["msp_m"][idx]*100:.1f}%) [{ok_m}]\n'
            f'SURE(1x): {ps_cls} ({dom_res["msp_s"][idx]*100:.1f}%) [{ok_s}]\n'
            f'Ours: {pa_cls} ({dom_res["msp_a"][idx]*100:.1f}%) [{ok_a}]\n'
            f'SIRC Risk Pct: {dom_res["pct_a"][idx]:.1f}% -> {risk_state}'
        )
        ax.set_xlabel(info, fontsize=8.0, color='#1e293b', linespacing=1.35, labelpad=7)

        saved_records.append({
            'case': title.replace('\n', ' '),
            'badge': badge,
            'sample_index': idx,
            'image_id': int(dom_res['ids'][idx]),
            'true_label': t_cls,
            'msp_1x': {'pred': pm_cls, 'msp': float(dom_res['msp_m'][idx]), 'correct': ok_m == 'OK', 'risk_pct': float(dom_res['pct_m'][idx])},
            'orig_sure_1x': {'pred': ps_cls, 'msp': float(dom_res['msp_s'][idx]), 'correct': ok_s == 'OK'},
            'sure_apr_sirc_norm': {
                'pred': pa_cls, 'msp': float(dom_res['msp_a'][idx]), 'correct': ok_a == 'OK',
                'sirc_risk': float(dom_res['sirc_risk'][idx]), 'risk_pct': float(dom_res['pct_a'][idx]),
                'decision_at_90_cov': risk_state,
            },
        })

    fig.suptitle('Real CIFAR-10 / CIFAR-10-C Inspection (Seed 142 Models | Actual Test Predictions)',
                 fontsize=10.5, fontweight='bold', color='#0f172a', y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.25, wspace=0.14)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    case_json_path.parent.mkdir(parents=True, exist_ok=True)
    case_json_path.write_text(json.dumps({'seed': seed, 'a_gate': a_gate, 'b_gate': b_gate, 'cases': saved_records}, indent=2), encoding='utf-8')


def main():
    assets_dir = ROOT / 'docs/course/assets'
    assets_dir.mkdir(parents=True, exist_ok=True)
    eval_sum = read_json(ROOT / 'docs/experiments/round27/evidence/phase2-summary.json')

    copy_phase2_figures(assets_dir)
    build_sure_paradox_chart(eval_sum, assets_dir / 'r27-sure-paradox-en.png')
    build_method_diagram(assets_dir / 'r27-method-diagram-en.png')
    build_corruption_cases(
        assets_dir / 'r27-corruption-cases-en.png',
        ROOT / 'outputs/course-materials/case-study-20261206.json',
    )
    print('Generated all 5 English course visual assets in docs/course/assets/.')
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
