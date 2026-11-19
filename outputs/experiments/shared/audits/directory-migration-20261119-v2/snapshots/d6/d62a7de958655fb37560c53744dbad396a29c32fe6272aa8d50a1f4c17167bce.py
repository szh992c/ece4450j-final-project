"""Run the prespecified prototype/kNN study on development data only."""

import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

from src.baselines import risk_coverage_curve
from src.data import load_or_create_splits
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, infer_records, verify_run
from src.geometry_reliability import (
    FEATURE_NAMES, MODEL_COLUMNS, build_reference, feature_matrix, fit_models,
    geometry_signals, predict_models, retention_at_coverage,
)
from src.models import build_classifier
from src.reliability_features import ARRAY_KEYS, load_reliability_cache, make_reliability_features
from src.reliability_model import FIT_SETTINGS, predict_reliability
from src.rm_evaluation import paired_bootstrap
from src.train_reliability import metrics_table


PAIRS = (('RM-3+Prototype', 'RM-3'), ('RM-3+kNN', 'RM-3'), ('RM-3', 'Margin'),
         ('RM-3+Prototype', 'Margin'), ('RM-3+kNN', 'Margin'))


def load_view(path, ids, targets):
    with np.load(path, allow_pickle=False) as saved:
        result = {name: saved[name].copy() for name in ARRAY_KEYS}
    for key, expected in [('original_image_id', ids), ('targets', targets)]:
        np.testing.assert_array_equal(result[key], expected)
    np.testing.assert_array_equal(result['predicted_labels'], result['logits'].argmax(axis=1))
    np.testing.assert_array_equal(result['correct'], result['predicted_labels'] == result['targets'])
    np.testing.assert_array_equal(result['features'], make_reliability_features(result['logits'], result['pooled_features']))
    if result['pooled_features'].shape != (4000, 512):
        raise ValueError('Expected all 4000 validation feature vectors.')
    return result


def independent_geometry_check(bank, records, signals):
    # Fixed evenly spaced queries; no selection by error or improvement.
    rows = np.linspace(0, len(records['correct']) - 1, 32, dtype=int)
    vectors = np.asarray(records['pooled_features'][rows], dtype=np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    full = vectors @ bank['vectors'].T
    maximum = 0.
    for j, row in enumerate(rows):
        order = np.lexsort((bank['original_ids'], -full[j]))[:20]
        np.testing.assert_array_equal(bank['original_ids'][order], signals['neighbor_ids'][row])
        agreement = np.mean(bank['labels'][order] == records['predicted_labels'][row])
        if agreement != signals['knn_agreement'][row]:
            raise ValueError('Independent kNN agreement differs.')
        maximum = max(maximum, float(np.max(np.abs(full[j, order] - signals['neighbor_similarities'][row]))))
        distances = 1 - vectors[j] @ bank['prototypes'].T
        predicted = records['predicted_labels'][row]
        margin = min(np.delete(distances, predicted)) - distances[predicted]
        np.testing.assert_allclose(margin, signals['prototype_margin'][row], atol=2e-14, rtol=0)
    if maximum > 2e-14:
        raise ValueError('CPU/GPU similarity arithmetic differs beyond the declared tolerance.')
    return {'queries': len(rows), 'neighbor_ids_identical': True, 'maximum_similarity_error': maximum}


def evaluate_view(output, name, records, signals, bundle, train_rate, repeats, trajectory):
    folder = output / name
    folder.mkdir()
    x = feature_matrix(records['features'], signals)
    probabilities = {'Constant': np.full(len(x), train_rate), 'MSP': records['features'][:, 0],
                     **predict_models(bundle, x)}
    scores = {'Constant': 1 - probabilities['Constant'], 'MSP': 1 - probabilities['MSP'],
              'Margin': -records['features'][:, 2], 'Prototype-only': -signals['prototype_margin'],
              'kNN-only': 1 - signals['knn_agreement'],
              **{method: 1 - probabilities[method] for method in MODEL_COLUMNS}}
    metrics = metrics_table(records['correct'], scores, probabilities)
    high_error = (records['features'][:, 0] >= .99) & (records['correct'] == 0)
    accepted = {}
    for method, score in scores.items():
        acceptance = retention_at_coverage(score)
        accepted[method] = acceptance
        metrics[method].update(
            accepted_errors_at_90pct=float(np.sum(acceptance * (1 - records['correct']))),
            rejected_correct_at_90pct=float(np.sum((1 - acceptance) * records['correct'])),
            high_msp_errors=int(high_error.sum()),
            high_msp_errors_rejected_at_90pct=float(np.sum((1 - acceptance) * high_error)),
            high_msp_errors_accepted_at_90pct=float(np.sum(acceptance * high_error)),
        )
        expected_risk = metrics[method]['accepted_errors_at_90pct'] / acceptance.sum()
        np.testing.assert_allclose(expected_risk, metrics[method]['risk_at_90pct_coverage'], atol=1e-14, rtol=0)
    write_json(folder / 'metrics.json', {'samples': len(x), 'errors': int((1-records['correct']).sum()),
                                       'methods': metrics})
    np.savez_compressed(folder / 'scores.npz', original_image_id=records['original_image_id'],
                        targets=records['targets'], correct=records['correct'], features=x,
                        method_names=np.array(list(scores)), error_scores=np.column_stack(list(scores.values())))
    write_csv(folder / 'predictions.csv', [
        {'original_image_id': int(records['original_image_id'][i]), 'true_label': int(records['targets'][i]),
         'predicted_label': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
         'msp': float(records['features'][i, 0]), 'prototype_margin': float(signals['prototype_margin'][i]),
         'knn_agreement': float(signals['knn_agreement'][i]),
         **{method: float(score[i]) for method, score in scores.items()},
         **{method + '_acceptance_at_90pct': float(values[i]) for method, values in accepted.items()}}
        for i in range(len(x))])
    curves = []
    for method, score in scores.items():
        coverage, risk = risk_coverage_curve(records['correct'], score)
        curves.extend({'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk))
    write_csv(folder / 'risk-coverage.csv', curves)
    draws, metadata = paired_bootstrap(records['correct'], scores, records['targets'], repeats=repeats,
                                       seed=20261115, on_progress=lambda n: trajectory.add('bootstrap_progress', view=name, completed=n))
    np.savez_compressed(folder / 'bootstrap-draws.npz', draws=draws,
                        methods=np.array(list(scores)), metrics=np.array(metadata['metric_order']))
    comparisons = {}
    for a, b in PAIRS:
        delta = draws[:, list(scores).index(a)] - draws[:, list(scores).index(b)]
        comparisons[f'{a} minus {b}'] = {
            metric: {'delta': metrics[a][metric] - metrics[b][metric],
                     'ci95': np.quantile(delta[:, i], [.025, .975]).tolist()}
            for i, metric in enumerate(metadata['metric_order'])}
    write_json(folder / 'comparisons.json', {'metadata': metadata, 'comparisons': comparisons})
    trajectory.add('view_evaluated', view=name, samples=len(x), errors=int((1-records['correct']).sum()))
    return metrics, comparisons


def plot_results(output, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = ['Margin', *MODEL_COLUMNS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, (name, metrics) in zip(axes, results.items()):
        curves = np.genfromtxt(output / name / 'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        for method in methods:
            rows = curves[curves['method'] == method]
            ax.plot(rows['coverage'], rows['risk'], label=f"{method} ({metrics[method]['aurc']:.5f})")
        ax.set(title=name, xlabel='Coverage', ylabel='Risk', xlim=(.5, 1), ylim=(0, None))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / 'risk-coverage.png', dpi=180)
    fig.savefig(output / 'risk-coverage.svg')
    plt.close(fig)


def run(args, output, trajectory):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != 194 or checkpoint['config']['normalization'] != {'mean': [.5]*3, 'std': [.5]*3}:
        raise ValueError('Expected the frozen project classifier and preprocessing.')
    verify_run(args.augmented_run)
    clean, provenance = load_reliability_cache(args.train_cache)
    if file_sha256(args.checkpoint) != provenance['checkpoint_sha256']:
        raise ValueError('Training cache and reference classifier differ.')
    split_file = args.data_dir / 'splits/cifar10-seed42.json'
    if file_sha256(split_file) != provenance['split_manifest_sha256']:
        raise ValueError('Original split manifest changed.')
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transform)
    splits = load_or_create_splits(split_file, dataset.targets, 42)
    labels = np.asarray(dataset.targets)
    ref_ids, val_ids = np.asarray(splits['classifier_train']), np.asarray(splits['validation'])
    np.testing.assert_array_equal(clean['original_image_id'], splits['reliability_train'])
    np.testing.assert_array_equal(clean['targets'], labels[clean['original_image_id']])
    if len(ref_ids) != 40000 or len(np.unique(np.r_[ref_ids, clean['original_image_id'], val_ids])) != 50000:
        raise ValueError('Reference, RM training and validation originals must partition the train set.')
    views = {name: load_view(args.augmented_run / name / 'records.npz', val_ids, labels[val_ids])
             for name in ['validation_clean', 'validation_augmented']}
    old_config = json.loads((args.augmented_run / 'config.json').read_text(encoding='utf-8'))
    if old_config['input_sha256'].get(str(args.checkpoint.resolve())) != provenance['checkpoint_sha256']:
        raise ValueError('Validation caches were produced by another classifier.')
    root = Path(__file__).resolve().parent.parent
    inputs = [args.checkpoint, args.train_cache, split_file, args.augmented_run / 'manifest.json',
              args.augmented_run / 'config.json', args.augmented_run / 'models.joblib',
              root / 'docs/geometry-round1-plan.md']
    inputs += [args.augmented_run / name / 'records.npz' for name in views]
    inputs += sorted((args.data_dir / 'cifar-10-batches-py').glob('data_batch_*'))
    if len(list((args.data_dir / 'cifar-10-batches-py').glob('data_batch_*'))) != 5:
        raise ValueError('Expected five original CIFAR-10 training batches.')
    sources = [Path(__file__), root / 'src/geometry_reliability.py', root / 'requirements.txt']
    sources += [root / 'src' / name for name in ('data.py', 'models.py', 'baselines.py', 'reliability_features.py',
                'reliability_model.py', 'rm_evaluation.py', 'train_reliability.py', 'experiment_utils.py',
                'prepare_reliability_data.py', 'evaluate_baselines.py', 'validation_cache.py')]
    config = {'created_at': datetime.now().astimezone().isoformat(), 'kind': 'geometry-round1-development-v1',
              'input_sha256': {str(p.resolve()): file_sha256(p) for p in inputs},
              'source_sha256': {str(p.resolve()): file_sha256(p) for p in sources},
              'k': 20, 'reference_samples': 40000, 'rm_train_samples': 6000, 'validation_originals': 4000,
              'reference_preprocessing': 'clean; L2 normalize each pooled vector; normalized class mean prototypes',
              'search': 'exhaustive float64 cosine; exact similarity ties by original ID ascending',
              'query_batch_size': 128, 'device': args.device, 'fit_settings': FIT_SETTINGS,
              'bootstrap_repeats': args.bootstrap, 'bootstrap_seed': 20261115,
              'final_test_evaluated': False, 'enhanced_rm_training': False,
              'versions': {p: importlib.metadata.version(p) for p in ('torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn')},
              'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
              'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None}
    write_json(output / 'config.json', config)
    trajectory.add('design_bound', reference_count=40000, original_splits_disjoint=True, k=20)
    model = build_classifier()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    reference = infer_records(model, checkpoint['model_state_dict'], Subset(dataset, ref_ids.tolist()),
                              ref_ids, labels[ref_ids], torch.device(args.device), trajectory, 'classifier_train_reference')
    np.savez_compressed(output / 'reference-records.npz', **reference)
    bank = build_reference(reference['pooled_features'], reference['targets'], ref_ids)
    np.testing.assert_array_equal(bank['class_counts'], [4000]*10)
    np.savez_compressed(output / 'prototypes.npz', prototypes=bank['prototypes'], class_counts=bank['class_counts'])
    trajectory.add('reference_complete', samples=40000)
    print(json.dumps({'stage': 'reference_complete', 'samples': 40000}), flush=True)
    queries = {'reliability_train': clean, **views}
    signals, audits = {}, {}
    for name, records in queries.items():
        start = time.perf_counter()
        signals[name] = geometry_signals(bank, records['pooled_features'], records['predicted_labels'],
                                         records['original_image_id'], k=20, device=args.device,
                                         on_progress=lambda n, total: trajectory.add('neighbors', view=name, completed=n, total=total))
        np.savez_compressed(output / f'{name}-geometry.npz', original_image_id=records['original_image_id'], **signals[name])
        audits[name] = {**independent_geometry_check(bank, records, signals[name]),
                        'query_seconds': time.perf_counter() - start, 'boundary_ties': signals[name]['boundary_ties']}
        print(json.dumps({'stage': 'geometry_complete', 'view': name, **audits[name]}), flush=True)
    x = feature_matrix(clean['features'], signals['reliability_train'])
    bundle = fit_models(x, clean['correct'])
    joblib.dump(bundle, output / 'models.joblib')
    serialized = {'features': FEATURE_NAMES, 'columns': MODEL_COLUMNS, 'settings': FIT_SETTINGS,
                  'scaler_mean': bundle['scaler'].mean_.tolist(), 'scaler_scale': bundle['scaler'].scale_.tolist(),
                  'models': {name: {'coef': m.coef_.tolist(), 'intercept': m.intercept_.tolist(),
                                    'iterations': m.n_iter_.tolist()} for name, m in bundle['models'].items()},
                  'train_errors': int((1-clean['correct']).sum()), 'missing_values': int(np.isnan(x).sum()),
                  'nonfinite_values': int((~np.isfinite(x)).sum()), 'constant_features': [FEATURE_NAMES[i] for i in np.flatnonzero(np.ptp(x, axis=0) == 0)]}
    write_json(output / 'models.json', serialized)
    old_bundle = joblib.load(args.augmented_run / 'models.joblib')
    baseline_error = 0.
    for name, records in queries.items():
        new = predict_models(bundle, feature_matrix(records['features'], signals[name]))['RM-3']
        old = predict_reliability(old_bundle, records['features'])['RM-NoNorm']
        baseline_error = max(baseline_error, float(np.max(np.abs(new-old))))
    if baseline_error > 1e-10:
        raise ValueError(f'RM-3 fails to reproduce the existing no-Norm baseline: {baseline_error}')
    audits['baseline_max_probability_error'] = baseline_error
    write_json(output / 'geometry-audit.json', audits)
    results, comparisons = {}, {}
    for name, records in views.items():
        results[name], comparisons[name] = evaluate_view(output, name, records, signals[name], bundle,
                                                         float(clean['correct'].mean()), args.bootstrap, trajectory)
        print(json.dumps({'stage': 'evaluation_complete', 'view': name,
                          'auroc': {method: values['error_auroc'] for method, values in results[name].items()}}), flush=True)
    write_csv(output / 'metrics.csv', [{'condition': name, 'method': method, **values}
                                     for name, metrics in results.items() for method, values in metrics.items()])
    plot_results(output, results)
    for mapping in ('input_sha256', 'source_sha256'):
        for path, digest in config[mapping].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError(f'Input or source changed during the run: {path}')
    verify_run(args.augmented_run)
    summary = {'reference_samples': 40000, 'rm_train_samples': 6000, 'validation_originals': 4000,
               'views': list(views), 'k': 20, 'metrics': results, 'comparisons': comparisons,
               'baseline_max_probability_error': baseline_error, 'final_test_evaluated': False,
               'classifier_state_unchanged': True, 'inputs_and_sources_unchanged': True}
    finalize(output, summary, trajectory)
    print(json.dumps({'stage': 'completed', 'output_dir': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/train-20261114-154340-749171/best.pt'))
    parser.add_argument('--train-cache', type=Path, default=Path('outputs/reliability-train-20261114-204959-216744/features.npz'))
    parser.add_argument('--augmented-run', type=Path, default=Path('outputs/rm-augmented-20261114-230651-475966'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    output = args.output_dir or Path('outputs') / f'geometry-round1-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Development-only prototype and kNN signals; frozen classifier.')
    try:
        with threadpool_limits(limits=4):
            run(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
