"""Assemble round-four tables and fixed-selection diagnostic/RC figures."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from src.augmentation import apply_augmentation, make_augmentation_plan
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


def run(args, output, trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    development, external = verify_run(args.development), verify_run(args.external)
    config = json.loads((args.development/'config.json').read_text())
    nonlinear = Path(config['nonlinear_run'])
    nl = verify_run(nonlinear)
    rows, high_confidence, auxiliary_accuracy = [], [], {}
    for group, directory, summary in [('development', args.development, development), ('external', args.external, external)]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        for ax, (name, result) in zip(axes, summary['results'].items()):
            with (directory/name/'risk-coverage.csv').open(encoding='utf-8', newline='') as handle:
                curves = list(csv.DictReader(handle))
            for method, metrics in result['metrics'].items():
                rows.append({'domain': name, 'method': method,
                             **{key: value for key, value in metrics.items() if not isinstance(value, dict)}})
                denominator = metrics['high_msp_errors']
                high_confidence.append({'domain': name, 'method': method, 'high_confidence_errors': denominator,
                    'rejected90': metrics['high_msp_errors_rejected_at_90pct'],
                    'rejected90_fraction': metrics['high_msp_errors_rejected_at_90pct']/denominator if denominator else None,
                    'rejected_frozen': metrics['high_msp_errors_rejected_frozen'],
                    'rejected_frozen_fraction': metrics['high_msp_errors_rejected_frozen']/denominator if denominator else None})
                if method == 'Constant':
                    continue
                selected = [row for row in curves if row['method'] == method]
                ax.plot([float(row['coverage']) for row in selected], [float(row['risk']) for row in selected],
                        label=method, linewidth=2 if method.startswith('Aux') else 1.2)
            ax.set(title=name.replace('_', ' '), xlabel='Coverage', ylabel='Risk', xlim=(.5, 1), ylim=(0, None))
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
            with np.load(directory/name/'records.npz', allow_pickle=False) as saved:
                if 'auxiliary_logits' in saved:
                    main = saved['predicted_labels']
                    auxiliary = saved['auxiliary_logits'].argmax(axis=1)
                    correct = saved['correct'].astype(bool)
                    high_error = (saved['features'][:, 0] >= .99)&~correct
                    auxiliary_accuracy[name] = {'auxiliary_accuracy': float((auxiliary == saved['targets']).mean()),
                        'main_accuracy': float(correct.mean()), 'prediction_disagreement': float((main != auxiliary).mean()),
                        'high_errors_with_disagreement': int((high_error&(main != auxiliary)).sum()),
                        'high_errors': int(high_error.sum())}
        fig.savefig(output/(group+'-risk-coverage.png'), dpi=180)
        fig.savefig(output/(group+'-risk-coverage.svg'))
        plt.close(fig)
    write_csv(output/'metrics.csv', rows)
    write_csv(output/'high-confidence.csv', high_confidence)
    write_json(output/'auxiliary-behavior.json', auxiliary_accuracy)
    with (nonlinear/'diagnostic-errors.csv').open(encoding='utf-8', newline='') as handle:
        errors = list(csv.DictReader(handle))
    groups = [
        ('High confidence, anomalous signal', lambda r: r['domain'] == 'validation_clean' and r['high_confidence'] == 'True' and any(r[k] == 'True' for k in ('prototype_low', 'drop_high', 'js_high'))),
        ('High confidence, no flagged signal', lambda r: r['domain'] == 'validation_clean' and r['high_confidence'] == 'True' and all(r[k] == 'False' for k in ('prototype_low', 'drop_high', 'js_high'))),
        ('Margin rejects, C accepts (corrupted)', lambda r: r['domain'] == 'validation_augmented' and float(r['C_acceptance90']) == 1 and float(r['Margin_acceptance90']) == 0),
    ]
    dataset = CIFAR10(config['prior_config']['data_dir'], train=True, download=False)
    fig, axes = plt.subplots(3, 4, figsize=(11, 9), layout='constrained')
    selected_cases = []
    for row_index, (title, predicate) in enumerate(groups):
        selected = [row for row in errors if predicate(row)][:4]
        for col, ax in enumerate(axes[row_index]):
            ax.axis('off')
            if col >= len(selected):
                continue
            item = selected[col]
            idx = int(item['original_image_id'])
            image = dataset.data[idx]
            if item['domain'].endswith('augmented'):
                image = apply_augmentation(image, make_augmentation_plan(idx, 20261115)).permute(1, 2, 0).numpy()
            ax.imshow(image, interpolation='nearest')
            ax.set_title(f"{title if col == 0 else ''}\nID {idx}: {dataset.classes[int(item['prediction'])]} / true {dataset.classes[int(item['target'])]}\nMSP {float(item['msp']):.4f}, JS {float(item['js']):.5f}", fontsize=8)
            selected_cases.append(item)
    fig.savefig(output/'diagnostic-cases.png', dpi=170)
    plt.close(fig)
    write_csv(output/'diagnostic-cases.csv', selected_cases)
    finalize(output, {'development_run': str(args.development.resolve()), 'external_run': str(args.external.resolve()),
                      'source_manifest_sha256': {'development': development['manifest_sha256'], 'external': external['manifest_sha256']},
                      'analysis_source_sha256': file_sha256(Path(__file__)), 'metrics_rows': len(rows),
                      'selected_cases': len(selected_cases), 'auxiliary_behavior': auxiliary_accuracy}, trajectory)
    print(json.dumps({'analysis_output': str(output), 'auxiliary_behavior': auxiliary_accuracy}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--external', type=Path, required=True)
    args = parser.parse_args()
    output = Path('outputs')/f'reliability-round4-analysis-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started')
    run(args, output, trajectory)


if __name__ == '__main__':
    main()
