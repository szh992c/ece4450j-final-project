"""Plot seed-averaged head curves and assemble a compact comparison table."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from src.confidence_heads import FAMILIES, SEEDS
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


def analyze(args, output, trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev, followup = verify_run(args.development), verify_run(args.followup)
    summaries = {**dev['results'], **followup['results']}
    metrics, high = [], []
    for condition, result in summaries.items():
        for family, values in result['families'].items():
            metrics.append({'condition': condition, 'method': family,
                **{key+'_mean': values[key]['mean'] for key in ('error_auroc', 'aurc', 'accepted_errors_at_90pct',
                    'frozen_coverage', 'frozen_risk', 'frozen_accepted_errors')},
                **{key+'_seed_std': values[key]['seed_std'] for key in ('error_auroc', 'accepted_errors_at_90pct')}})
            denominator = values['high_msp_errors']['mean']
            high.append({'condition': condition, 'method': family, 'high_errors': denominator,
                'rejected90_mean': values['high_msp_errors_rejected_at_90pct']['mean'],
                'rejected_frozen_mean': values['high_msp_errors_rejected_frozen']['mean'],
                'rejected90_fraction': values['high_msp_errors_rejected_at_90pct']['mean']/denominator if denominator else None})
    write_csv(output/'summary-metrics.csv', metrics)
    write_csv(output/'high-confidence.csv', high)
    for prefix, directory in [('validation', args.development), ('cifar10_1', args.followup), ('cifar10_2', args.followup)]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        for ax, view in zip(axes, ('clean', 'augmented')):
            condition = prefix+'_'+view
            with (directory/condition/'risk-coverage.csv').open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            for family in ('MSP', 'Margin', 'C-LR', *FAMILIES):
                methods = [f'{family}-s{seed}' for seed in SEEDS] if family in FAMILIES else [family]
                curves = [[row for row in rows if row['method'] == method] for method in methods]
                coverage = np.array([float(row['coverage']) for row in curves[0]])
                risk = np.array([[float(row['risk']) for row in curve] for curve in curves])
                line = ax.plot(coverage, risk.mean(axis=0), label=family)[0]
                if len(methods)>1:
                    ax.fill_between(coverage, risk.min(axis=0), risk.max(axis=0), color=line.get_color(), alpha=.12)
            ax.set(title=condition.replace('_', ' '), xlabel='Coverage', ylabel='Risk', xlim=(.5, 1), ylim=(0, None))
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('Heads: mean risk over three seeds | shaded area: seed range, not confidence interval')
        fig.savefig(output/(prefix+'-risk-coverage.png'), dpi=180)
        fig.savefig(output/(prefix+'-risk-coverage.svg'))
        plt.close(fig)
    heads = torch.load(args.development/'heads.pt', map_location='cpu', weights_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    losses = {}
    for ax, family in zip(axes, FAMILIES):
        for seed in SEEDS:
            bundle = heads[f'{family}-s{seed}']; values = bundle['loss_history']
            ax.plot(np.arange(1, len(values)+1), values, label=str(seed))
            losses[f'{family}-s{seed}'] = {'epoch': bundle['epoch'], 'first_loss': values[0], 'last_loss': values[-1],
                'loss_20_epochs_before_end': values[-21], 'parameter_count': sum(t.numel() for t in bundle['state'].values())}
        ax.set(title=family, xlabel='Epoch', ylabel='Training MSE' if family == 'MLP-TCP' else 'Training BCE')
        ax.grid(alpha=.2); ax.legend(title='Seed', fontsize=8)
    fig.savefig(output/'training-loss.png', dpi=180); plt.close(fig)
    write_json(output/'training-details.json', losses)
    finalize(output, {'development_run': str(args.development.resolve()), 'followup_run': str(args.followup.resolve()),
        'input_manifest_sha256': {'development': dev['manifest_sha256'], 'followup': followup['manifest_sha256']},
        'source_sha256': file_sha256(Path(__file__)), 'condition_count': len(summaries),
        'family_rows': len(metrics), 'new_independent_test_claimed': False}, trajectory)
    print(json.dumps({'analysis_output': str(output), 'training_details': losses}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--followup', type=Path, required=True)
    args = parser.parse_args()
    output = Path('outputs')/f'reliability-round5-analysis-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output); trajectory.add('started')
    analyze(args, output, trajectory)


if __name__ == '__main__':
    main()
