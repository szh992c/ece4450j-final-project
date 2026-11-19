"""Run prespecified A/B/C/D models with continuous distance and fixed-view stability."""

import argparse
import csv
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from src.augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from src.baselines import risk_coverage_curve
from src.data import load_or_create_splits
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import build_reference, predict_models as predict_round1, retention_at_coverage
from src.models import build_classifier
from src.reliability_features import ARRAY_KEYS, load_reliability_cache, make_reliability_features
from src.reliability_model import FIT_SETTINGS
from src.rm_evaluation import paired_bootstrap
from src.round2_reliability import (
    FEATURE_NAMES, MODEL_COLUMNS, VIEW_NAMES, class_distance_signals, feature_matrix,
    fit_models, fixed_views, predict_models, stability_signals,
)
from src.train_reliability import metrics_table
from src.validation_cache import array_sha256


PAIRS = [('B', 'A'), ('C', 'A'), ('D', 'A'), ('D', 'B'), ('D', 'C')]
PAIRS += [(method, 'Prototype-only') for method in MODEL_COLUMNS]


def read_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def base_pixels(dataset, ids, augmented=False):
    if augmented:
        return torch.stack([apply_augmentation(dataset.data[idx], make_augmentation_plan(int(idx),
                            AUGMENTATION_SETTINGS['validation_seed'])) for idx in ids])
    return torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy()).float() / 255


def collect_stability(model, dataset, records, device, augmented, expected_hashes, progress=None):
    started = time.perf_counter()
    ids = records['original_image_id']
    base_logits = np.empty((len(ids), 10), dtype=np.float32)
    changed_logits = np.empty((len(ids), len(VIEW_NAMES), 10), dtype=np.float32)
    pixel_hashes, changed_hashes = [], []
    with torch.inference_mode():
        for start in range(0, len(ids), 128):
            end = min(start + 128, len(ids))
            pixels = base_pixels(dataset, ids[start:end], augmented)
            hashes = [array_sha256(row.numpy()) for row in pixels]
            if augmented and hashes != [expected_hashes[int(idx)] for idx in ids[start:end]]:
                raise ValueError('Reconstructed augmented pixels differ from the existing experiment.')
            pixel_hashes.extend(hashes)
            views = fixed_views(pixels)
            changed_hashes.extend([[array_sha256(view.numpy()) for view in row] for row in views])
            base_logits[start:end] = model((pixels * 2 - 1).to(device)).cpu().numpy()
            for column in range(len(VIEW_NAMES)):
                changed_logits[start:end, column] = model((views[:, column] * 2 - 1).to(device)).cpu().numpy()
            if progress:
                progress(end, len(ids))
    np.testing.assert_array_equal(base_logits.argmax(axis=1), records['predicted_labels'])
    np.testing.assert_allclose(base_logits, records['logits'], rtol=1e-5, atol=1e-5)
    signals = stability_signals(records['logits'], changed_logits)
    return {**signals, 'base_logits': base_logits, 'transformed_logits': changed_logits,
            'base_pixel_sha256': np.array(pixel_hashes), 'transformed_pixel_sha256': np.array(changed_hashes),
            'view_names': np.array(VIEW_NAMES)}, {
                'seconds': time.perf_counter() - started, 'extra_forward_images': len(ids) * len(VIEW_NAMES),
                'base_verification_images': len(ids),
                'base_logits_max_error': float(np.max(np.abs(base_logits - records['logits']))),
                'base_predictions_identical': True, 'augmented_pixel_hashes_verified': augmented}


def independent_distances(bank, records, signals):
    rows = np.linspace(0, len(records['correct']) - 1, 32, dtype=int)
    x = records['pooled_features'][rows].astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    distances = np.empty((len(rows), 10))
    max_error = 0.
    for label in range(10):
        members = np.flatnonzero(bank['labels'] == label)
        similarities = x @ bank['vectors'][members].T
        for j, row in enumerate(rows):
            order = np.lexsort((bank['original_ids'][members], -similarities[j]))[:20]
            np.testing.assert_array_equal(bank['original_ids'][members[order]], signals['neighbor_ids'][row, label])
            max_error = max(max_error, float(np.max(np.abs(similarities[j, order] - signals['neighbor_similarities'][row, label]))))
            distances[j, label] = np.mean(1 - similarities[j, order])
    np.testing.assert_allclose(distances, signals['class_mean_distances'][rows], rtol=0, atol=2e-14)
    if max_error > 2e-14:
        raise ValueError('Independent CPU/GPU similarities differ beyond tolerance.')
    return {'queries': len(rows), 'classes_per_query': 10, 'neighbor_ids_identical': True,
            'maximum_similarity_error': max_error}


def evaluate_view(folder, records, x, bundle, repeats, trajectory, name):
    probabilities = {'Constant': np.full(len(x), 1 - bundle['train_errors'] / bundle['train_samples']),
                     'MSP': x[:, 0], **predict_models(bundle, x)}
    scores = {'Constant': 1 - probabilities['Constant'], 'MSP': 1 - probabilities['MSP'],
              'Margin': -x[:, 2], 'Prototype-only': -x[:, 3],
              **{method: 1 - probabilities[method] for method in MODEL_COLUMNS}}
    metrics = metrics_table(records['correct'], scores, probabilities)
    accepted, curves = {}, []
    high_error = (x[:, 0] >= .99) & (records['correct'] == 0)
    for method, score in scores.items():
        acceptance = retention_at_coverage(score)
        accepted[method] = acceptance
        metrics[method].update(
            accepted_errors_at_90pct=float(np.sum(acceptance * (1 - records['correct']))),
            rejected_correct_at_90pct=float(np.sum((1 - acceptance) * records['correct'])),
            high_msp_errors=int(high_error.sum()),
            high_msp_errors_rejected_at_90pct=float(np.sum((1 - acceptance) * high_error)))
        np.testing.assert_allclose(metrics[method]['accepted_errors_at_90pct'] / acceptance.sum(),
                                   metrics[method]['risk_at_90pct_coverage'], rtol=0, atol=1e-14)
        coverage, risk = risk_coverage_curve(records['correct'], score)
        curves.extend({'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk))
    write_json(folder / 'metrics.json', {'samples': len(x), 'errors': int((1 - records['correct']).sum()), 'methods': metrics})
    np.savez_compressed(folder / 'scores.npz', original_image_id=records['original_image_id'],
                        method_names=np.array(list(scores)), error_scores=np.column_stack(list(scores.values())))
    write_csv(folder / 'predictions.csv', [
        {'original_image_id': int(records['original_image_id'][i]), 'true_label': int(records['targets'][i]),
         'predicted_label': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
         **{key: float(x[i, j]) for j, key in enumerate(FEATURE_NAMES)},
         **{method: float(values[i]) for method, values in scores.items()},
         **{method + '_acceptance_at_90pct': float(values[i]) for method, values in accepted.items()}}
        for i in range(len(x))])
    write_csv(folder / 'risk-coverage.csv', curves)
    draws, metadata = paired_bootstrap(records['correct'], scores, records['targets'], repeats=repeats,
                                       seed=20261115, on_progress=lambda n: trajectory.add('bootstrap', view=name, completed=n))
    np.savez_compressed(folder / 'bootstrap-draws.npz', draws=draws, methods=np.array(list(scores)),
                        metrics=np.array(metadata['metric_order']))
    comparisons = {}
    for a, b in PAIRS:
        delta = draws[:, list(scores).index(a)] - draws[:, list(scores).index(b)]
        comparisons[f'{a} minus {b}'] = {
            key: {'delta': metrics[a][key] - metrics[b][key], 'ci95': np.quantile(delta[:, j], [.025, .975]).tolist()}
            for j, key in enumerate(metadata['metric_order'])}
    write_json(folder / 'comparisons.json', {'metadata': metadata, 'comparisons': comparisons})
    return metrics, comparisons


def plot_results(output, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'A': 'A: Prototype RM', 'B': 'B: + Distances', 'C': 'C: + Stability', 'D': 'D: + Both',
              'Prototype-only': 'Prototype-only'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for ax, name in zip(axes, results):
        curves = np.genfromtxt(output / name / 'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        for method, label in labels.items():
            rows = curves[curves['method'] == method]
            ax.plot(rows['coverage'], rows['risk'], label=f"{label} ({results[name][method]['aurc']:.5f})")
        ax.set(title=name.replace('_', ' '), xlabel='Coverage', ylabel='Risk', xlim=(.5, 1), ylim=(0, None))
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
    verify_run(args.round1)
    verify_run(args.augmented_run)
    previous_config = json.loads((args.round1 / 'config.json').read_text())
    clean, provenance = load_reliability_cache(args.train_cache)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (checkpoint['epoch'] != 194 or checkpoint['config']['normalization'] != {'mean': [.5]*3, 'std': [.5]*3}
            or file_sha256(args.checkpoint) != provenance['checkpoint_sha256']):
        raise ValueError('Expected the existing frozen classifier and feature provenance.')
    split_file = args.data_dir / 'splits/cifar10-seed42.json'
    if file_sha256(split_file) != provenance['split_manifest_sha256']:
        raise ValueError('Split manifest changed.')
    dataset = CIFAR10(args.data_dir, train=True, download=False)
    splits = load_or_create_splits(split_file, dataset.targets, 42)
    queries = {'reliability_train': clean}
    cache_paths = {'reliability_train': args.train_cache}
    for name in ('validation_clean', 'validation_augmented'):
        cache_paths[name] = args.augmented_run / name / 'records.npz'
        records = read_arrays(cache_paths[name])
        queries[name] = {key: records[key] for key in ARRAY_KEYS}
    for name, records in queries.items():
        expected_ids = splits['reliability_train' if name == 'reliability_train' else 'validation']
        np.testing.assert_array_equal(records['original_image_id'], expected_ids)
        np.testing.assert_array_equal(records['targets'], np.asarray(dataset.targets)[expected_ids])
        np.testing.assert_array_equal(records['logits'].argmax(axis=1), records['predicted_labels'])
        np.testing.assert_array_equal(records['correct'], records['predicted_labels'] == records['targets'])
        np.testing.assert_array_equal(records['features'], make_reliability_features(records['logits'], records['pooled_features']))
    reference = read_arrays(args.round1 / 'reference-records.npz')
    np.testing.assert_array_equal(reference['original_image_id'], splits['classifier_train'])
    np.testing.assert_array_equal(reference['targets'], np.asarray(dataset.targets)[splits['classifier_train']])
    bank = build_reference(reference['pooled_features'], reference['targets'], reference['original_image_id'])
    np.testing.assert_array_equal(bank['class_counts'], [4000] * 10)
    originals = np.r_[reference['original_image_id'], clean['original_image_id'], queries['validation_clean']['original_image_id']]
    if len(originals) != 50000 or len(np.unique(originals)) != 50000:
        raise ValueError('Reference, RM training and validation must partition all original train images.')
    root = Path(__file__).resolve().parent.parent
    inputs = [args.checkpoint, split_file, *cache_paths.values(), args.round1 / 'reference-records.npz',
              args.round1 / 'models.joblib', args.round1 / 'summary.json', args.round1 / 'manifest.json',
              args.round1 / 'config.json', args.augmented_run / 'config.json', args.augmented_run / 'manifest.json',
              args.augmented_run / 'validation-augmentations.csv', root / 'docs/reliability-round2-plan.md']
    inputs += [args.round1 / f'{name}-geometry.npz' for name in queries]
    inputs += sorted((args.data_dir / 'cifar-10-batches-py').glob('data_batch_*'))
    # Bind reused caches, checkpoint and raw training data to the verified first round.
    for path in [args.checkpoint, split_file, *cache_paths.values(), *sorted((args.data_dir / 'cifar-10-batches-py').glob('data_batch_*'))]:
        if previous_config['input_sha256'].get(str(path.resolve())) != file_sha256(path):
            raise ValueError(f'Input differs from first-round provenance: {path}')
    source_files = [Path(__file__), root / 'requirements.txt']
    source_files += [root / 'src' / name for name in ('round2_reliability.py', 'geometry_reliability.py', 'models.py',
                     'data.py', 'augmentation.py', 'baselines.py', 'reliability_features.py', 'reliability_model.py',
                     'train_reliability.py', 'rm_evaluation.py', 'experiment_utils.py', 'evaluate_baselines.py', 'validation_cache.py')]
    config = {'created_at': datetime.now().astimezone().isoformat(), 'kind': 'reliability-round2-development-v1',
              'input_sha256': {str(p.resolve()): file_sha256(p) for p in inputs},
              'source_sha256': {str(p.resolve()): file_sha256(p) for p in source_files},
              'query_caches': {name: str(path.resolve()) for name, path in cache_paths.items()},
              'round1': str(args.round1.resolve()), 'augmented_run': str(args.augmented_run.resolve()),
              'checkpoint': str(args.checkpoint.resolve()), 'data_dir': str(args.data_dir.resolve()),
              'k': 20, 'view_names': VIEW_NAMES, 'columns': MODEL_COLUMNS, 'fit_settings': FIT_SETTINGS,
              'bootstrap_repeats': args.bootstrap, 'bootstrap_seed': 20261115, 'device': args.device,
              'reference_samples': 40000, 'rm_train_samples': 6000, 'validation_originals': 4000,
              'classifier_retrained': False, 'augmented_rm_training': False, 'final_test_evaluated': False,
              'versions': {p: importlib.metadata.version(p) for p in ('torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn')},
              'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
              'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32}
    write_json(output / 'config.json', config)
    trajectory.add('design_bound', training_originals=6000, fixed_views=list(VIEW_NAMES), groups=list(MODEL_COLUMNS))
    with (args.augmented_run / 'validation-augmentations.csv').open(encoding='utf-8', newline='') as handle:
        expected_hashes = {int(row['original_image_id']): row['pixels_sha256'] for row in csv.DictReader(handle)}
    model = build_classifier().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    matrices, checks = {}, {}
    for name, records in queries.items():
        folder = output / name
        folder.mkdir()
        before = time.perf_counter()
        distances = class_distance_signals(bank, records['pooled_features'], records['predicted_labels'],
                                           records['original_image_id'], k=20, device=args.device,
                                           on_progress=lambda n, total: trajectory.add('distance_class', view=name, completed=n, total=total))
        distance_seconds = time.perf_counter() - before
        checks[name] = {'distances': independent_distances(bank, records, distances), 'distance_seconds': distance_seconds}
        np.savez_compressed(folder / 'distances.npz', original_image_id=records['original_image_id'], **distances)
        stable, checks[name]['stability'] = collect_stability(model, dataset, records, args.device,
            name == 'validation_augmented', expected_hashes,
            progress=lambda n, total: trajectory.add('stability_batch', view=name, completed=n, total=total))
        np.savez_compressed(folder / 'stability.npz', original_image_id=records['original_image_id'], **stable)
        geometry = read_arrays(args.round1 / f'{name}-geometry.npz')
        np.testing.assert_array_equal(geometry['original_image_id'], records['original_image_id'])
        x = feature_matrix(records['features'], geometry['prototype_margin'], distances, stable)
        matrices[name] = x
        np.savez_compressed(folder / 'features.npz', features=x, feature_names=np.array(FEATURE_NAMES),
                            **{key: records[key] for key in ('original_image_id', 'targets', 'correct', 'predicted_labels')})
        checks[name]['features'] = {'missing': int(np.isnan(x).sum()), 'nonfinite': int((~np.isfinite(x)).sum()),
                                    'constant_columns': [FEATURE_NAMES[j] for j in np.flatnonzero(np.ptp(x, axis=0) == 0)]}
        print(json.dumps({'stage': 'features_complete', 'view': name, 'checks': checks[name]}), flush=True)
    for key, value in model.state_dict().items():
        if not torch.equal(value.cpu(), checkpoint['model_state_dict'][key]):
            raise RuntimeError(f'Classifier state changed: {key}')
    bundle = fit_models(matrices['reliability_train'], clean['correct'])
    joblib.dump(bundle, output / 'models.joblib')
    parameters = {'feature_names': FEATURE_NAMES, 'columns': MODEL_COLUMNS, 'settings': FIT_SETTINGS,
                  'scaler_mean': bundle['scaler'].mean_.tolist(), 'scaler_scale': bundle['scaler'].scale_.tolist(),
                  'train_samples': bundle['train_samples'], 'train_errors': bundle['train_errors'],
                  'models': {name: {'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
                                    'iterations': model.n_iter_.tolist()} for name, model in bundle['models'].items()}}
    write_json(output / 'models.json', parameters)
    prior = joblib.load(args.round1 / 'models.joblib')
    baseline_error = 0.
    for name, x in matrices.items():
        predictions = predict_models(bundle, x)
        np.testing.assert_array_equal(predictions['A'], predict_models(joblib.load(output / 'models.joblib'), x)['A'])
        old_x = np.column_stack([x[:, :4], read_arrays(args.round1 / f'{name}-geometry.npz')['knn_agreement']])
        baseline_error = max(baseline_error, float(np.max(np.abs(predictions['A'] - predict_round1(prior, old_x)['RM-3+Prototype']))))
    if baseline_error > 1e-10:
        raise ValueError(f'Group A does not reproduce the previous baseline: {baseline_error}')
    results, comparisons = {}, {}
    for name in ('validation_clean', 'validation_augmented'):
        results[name], comparisons[name] = evaluate_view(output / name, queries[name], matrices[name], bundle,
                                                         args.bootstrap, trajectory, name)
        print(json.dumps({'stage': 'evaluation_complete', 'view': name,
                          'groups': {m: {k: results[name][m][k] for k in ('error_auroc', 'aurc', 'accepted_errors_at_90pct')}
                                     for m in MODEL_COLUMNS}}), flush=True)
    write_csv(output / 'metrics.csv', [{'condition': name, 'method': method, **values}
                                      for name, methods in results.items() for method, values in methods.items()])
    plot_results(output, results)
    for mapping in ('input_sha256', 'source_sha256'):
        for path, digest in config[mapping].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError(f'Input/source changed during run: {path}')
    verify_run(args.round1)
    verify_run(args.augmented_run)
    summary = {'metrics': results, 'comparisons': comparisons, 'checks': checks,
               'baseline_max_probability_error': baseline_error, 'classifier_state_unchanged': True,
               'final_test_evaluated': False, 'train_originals': 6000, 'validation_originals': 4000,
               'groups': MODEL_COLUMNS, 'inputs_and_sources_unchanged': True}
    finalize(output, summary, trajectory)
    print(json.dumps({'stage': 'completed', 'output_dir': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round1', type=Path, default=Path('outputs/geometry-round1-20261115-123353-109561'))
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
    output = args.output_dir or Path('outputs') / f'reliability-round2-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Four RM ablations; frozen classifier; development originals only.')
    try:
        with threadpool_limits(limits=4):
            run(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
