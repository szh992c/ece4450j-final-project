"""Render the frozen six-condition ConfidNet baseline comparison."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-run', type=Path, required=True)
    args = parser.parse_args()
    summary = verify_run(args.evaluation_run)
    output = Path('outputs')/f'confidnet-r18-analysis-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    methods = ['MSP', 'Margin', 'C-LR', 'ConfidNet-Head', 'ConfidNet-FT20']
    conditions = [d+'_'+v for d in ('validation', 'cifar10_1', 'cifar10_2') for v in ('clean', 'augmented')]
    labels = ['Val\nclean', 'Val\nperturbed', 'C10.1\nclean', 'C10.1\nperturbed', 'C10.2\nclean', 'C10.2\nperturbed']
    results = summary['results']
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout='constrained')
    colors = ['#7a8596', '#ce9a34', '#167d9a', '#7054ae', '#be4a5c']
    for ax, key, title, scale in zip(axes, ['risk_at_90pct_coverage', 'error_auroc'],
        ['Error risk at 90% coverage (lower is better)', 'Failure AUROC (higher is better)'], [100, 1]):
        for j, method in enumerate(methods):
            values = [results[c]['metrics'][method][key]*scale for c in conditions]
            ax.plot(np.arange(6), values, 'o-', color=colors[j], label=method, linewidth=1.7, markersize=4)
        ax.set_xticks(np.arange(6), labels)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Risk (%)' if scale == 100 else 'AUROC')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('ConfidNet-R18: fixed classifier, one training seed, previously used evaluation data', fontsize=12)
    fig.savefig(output/'comparison.png', dpi=170)
    fig.savefig(output/'comparison.svg')
    plt.close(fig)
    write_json(output/'config.json', {'evaluation_run': str(args.evaluation_run.resolve()), 'methods': methods,
        'conditions': conditions, 'source_sha256': file_sha256(Path(__file__)), 'data_manifest': summary['manifest_sha256']})
    finalize(output, {'figure': 'comparison.png', 'source_comparison': str(args.evaluation_run/'comparison.csv')}, trajectory)
    print(json.dumps({'analysis_completed': str(output)}))


if __name__ == '__main__':
    main()
