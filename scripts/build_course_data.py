"""Prepare verified literal data and paper-sized figures for course materials."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from src.analyze_final import validate_corruption_macro
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run
from src.final_data import CONDITIONS, CORRUPTIONS, SEVERITIES
from src.final_protocol import PRIMARY_METHODS, load_protocol, verify_assets


COLORS = {'MSP': '#0072B2', 'Margin': '#E69F00', 'RM-Clean': '#009E73', 'RM-Augmented': '#CC79A7'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/final-experiments-20261114-235920-226123'))
    parser.add_argument('--analysis', type=Path, default=Path('outputs/final-analysis-20261115-002450-037160'))
    parser.add_argument('--output', type=Path, default=Path('outputs/course-materials'))
    args = parser.parse_args()
    summary = verify_run(args.run)
    verify_run(args.analysis)
    protocol = load_protocol(args.run/'protocol.json')
    verify_assets(protocol)
    metrics = {name: json.loads((args.run/name/'metrics.json').read_text()) for name in CONDITIONS}
    macro = validate_corruption_macro(metrics, summary)
    args.output.mkdir(parents=True, exist_ok=False)
    assets = args.output/'paper-assets'
    assets.mkdir()
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size': 15, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.5), layout='constrained')
    for column, kind in enumerate(CORRUPTIONS):
        axes[0, column].plot(SEVERITIES, [metrics[f'{kind}-{s}']['accuracy'] for s in SEVERITIES], color='#333333', marker='o')
        axes[0, column].axhline(metrics['clean']['accuracy'], color='gray', linestyle='--')
        axes[0, column].set(title=kind.replace('_', '\n'), ylabel='Accuracy', xlabel='Severity', xticks=SEVERITIES, ylim=(0, 1))
        for method in ('MSP', 'RM-Clean', 'RM-Augmented'):
            axes[1, column].plot(SEVERITIES, [metrics[f'{kind}-{s}']['methods'][method]['ece_15_bins'] for s in SEVERITIES],
                                 color=COLORS[method], marker='o', label=method.replace('Augmented', 'Aug'))
        axes[1, column].set(ylabel='ECE (15 bins)', xlabel='Severity', xticks=SEVERITIES, ylim=(0, None))
        for row in range(2):
            axes[row, column].grid(alpha=.2)
    axes[1, 0].legend(fontsize=12)
    fig.savefig(assets/'accuracy-ece.png', dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout='constrained')
    flat = axes.ravel()
    for panel, values, title in [(0, metrics['clean']['methods'], 'Clean'), (5, macro['methods'], '12 条件宏平均')]:
        bars = flat[panel].bar([m.replace('Augmented', 'Aug') for m in PRIMARY_METHODS],
                                [values[m]['error_auroc'] for m in PRIMARY_METHODS], color=[COLORS[m] for m in PRIMARY_METHODS])
        flat[panel].bar_label(bars, labels=[f"{values[m]['error_auroc']:.4f}" for m in PRIMARY_METHODS], fontsize=11, padding=3)
        flat[panel].set(title=title, ylabel='Error AUROC', ylim=(.5, 1))
        flat[panel].tick_params(axis='x', labelsize=12, rotation=25)
    for panel, kind in enumerate(CORRUPTIONS, 1):
        for method in PRIMARY_METHODS:
            flat[panel].plot(SEVERITIES, [metrics[f'{kind}-{s}']['methods'][method]['error_auroc'] for s in SEVERITIES],
                             color=COLORS[method], marker='o', label=method.replace('Augmented', 'Aug'))
        flat[panel].set(title=kind.replace('_', ' '), ylabel='Error AUROC', xlabel='Severity', xticks=SEVERITIES, ylim=(.5, 1))
    flat[1].legend(fontsize=11)
    for ax in flat:
        ax.grid(axis='y', alpha=.2)
    fig.savefig(assets/'auroc.png', dpi=220)
    plt.close(fig)
    curves = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout='constrained')
    for ax, name in zip(axes.ravel(), protocol['policies']['representative_rc']):
        table = pd.read_csv(args.run/name/'risk-coverage.csv')
        curves[name] = {}
        for method in PRIMARY_METHODS:
            rows = table[table.method == method]
            assert len(rows) == 10000
            np.testing.assert_allclose(rows.coverage, np.arange(1, 10001)/10000, rtol=0, atol=1e-14)
            curves[name][method] = {'coverage': rows.coverage.tolist(), 'risk': rows.risk.tolist()}
            ax.plot(rows.coverage, rows.risk, color=COLORS[method], label=method.replace('Augmented', 'Aug'), linewidth=1.8)
            point = metrics[name]['methods'][method]
            ax.scatter(point['frozen_coverage'], point['frozen_risk'], color=COLORS[method], marker='s', s=40)
        ax.set(title=name.replace('_', ' '), xlabel='Coverage', ylabel='Risk', xlim=(0, 1), ylim=(0, None))
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=12)
    fig.savefig(assets/'risk-coverage.png', dpi=220)
    plt.close(fig)
    cases = pd.read_csv(args.analysis/'failure-cases.csv').to_dict('records')
    for i, case in enumerate(cases, 1):
        assert case['found']
        image = args.analysis/f'case-{i}-{case["condition"]}-id{case["original_image_id"]}.png'
        case['image'] = str(image.resolve())
        case['image_sha256'] = file_sha256(image)
    data = {'course_metadata': json.loads(Path('docs/course/course-metadata.json').read_text(encoding='utf-8')),
            'conditions': list(CONDITIONS), 'methods': list(PRIMARY_METHODS), 'metrics': metrics, 'macro': macro,
            'comparisons': json.loads((args.run/'comparisons.json').read_text()), 'curves': curves, 'cases': cases,
            'thresholds': protocol['thresholds'], 'training': json.loads(Path('outputs/train-20261114-154340-749171/config.json').read_text()),
            'source_sha256': {str(p.resolve()): file_sha256(p) for p in
                              [args.run/'manifest.json', args.analysis/'manifest.json', Path('docs/course/course-metadata.json'), Path(__file__)]}}
    write_json(args.output/'course-data.json', data)
    write_json(assets/'manifest.json', {p.name: file_sha256(p) for p in assets.glob('*.png')})
    print(json.dumps({'output': str(args.output), 'paper_figures': 3, 'native_curve_points': 160000, 'cases': 6}, indent=2))


if __name__ == '__main__':
    main()
