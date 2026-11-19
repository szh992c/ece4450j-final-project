"""Run the two frozen final experiments on clean test and all 12 CIFAR-10-C conditions."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from .evaluate_baselines import file_sha256, write_csv, write_json
from .experiment_utils import Trajectory, export_condition, finalize, infer_records
from .final_data import ArrayImages, CONDITIONS, condition_dataset, validate_labels, verify_corruption_files
from .final_protocol import BOOTSTRAP_METHODS, COMPARISONS, POLICIES, load_protocol, save_protocol, verify_assets
from .models import build_classifier
from .rm_evaluation import BOOTSTRAP_METRICS, weighted_metrics


def macro_metrics(conditions):
    if not conditions:
        raise ValueError('Macro-average requires the complete declared condition set.')
    methods = list(conditions[0]['methods'])
    if any(set(item['methods']) != set(methods) for item in conditions):
        raise ValueError('All conditions must compare the same methods.')
    result = {}
    for method in methods:
        fields = ('error_auroc', 'aurc', 'ece_15_bins', 'frozen_coverage', 'frozen_risk')
        result[method] = {}
        for field in fields:
            values = [item['methods'][method].get(field) for item in conditions]
            result[method][field] = float(np.mean(values)) if all(value is not None for value in values) else None
    return result


def joint_bootstrap(conditions, methods, repeats=2000, seed=20261114, on_progress=None):
    """Resample original IDs once per replicate and reuse counts in every condition."""
    first = next(iter(conditions.values()))
    ids, targets = first['original_image_id'], first['targets']
    n = len(ids)
    if repeats < 1 or len(np.unique(ids)) != n or n == 0:
        raise ValueError('Joint bootstrap needs unique original IDs and positive replicate count.')
    for item in conditions.values():
        if (not np.array_equal(item['original_image_id'], ids) or not np.array_equal(item['targets'], targets)
                or item['correct'].shape != (n,)):
            raise ValueError('Every corruption/method must be aligned to the same test originals.')
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(conditions), len(methods), len(BOOTSTRAP_METRICS)))
    for start in range(0, repeats, 100):
        size = min(100, repeats - start)
        sampled = np.concatenate([group[rng.integers(len(group), size=(size, len(group)))] for group in strata], axis=1)
        counts = np.bincount((sampled + np.arange(size)[:, None] * n).ravel(),
                             minlength=size * n).reshape(size, n)
        for condition_index, item in enumerate(conditions.values()):
            for method_index, method in enumerate(methods):
                draws[start:start + size, condition_index, method_index] = weighted_metrics(
                    item['correct'], item['scores'][method], counts)
        if on_progress:
            on_progress(start + size)
    valid = np.isfinite(draws).all(axis=(1, 2, 3))
    return draws[valid], {'requested_replicates': repeats, 'valid_replicates': int(valid.sum()),
                          'dropped_single_class_replicates': int((~valid).sum()), 'seed': seed,
                          'condition_order': list(conditions), 'method_order': list(methods),
                          'metric_order': list(BOOTSTRAP_METRICS),
                          'sampling': POLICIES['bootstrap']['sampling'], 'ci': POLICIES['bootstrap']['ci']}


def comparison_results(metrics, draws, bootstrap):
    result = {}
    names = bootstrap['condition_order']
    methods = bootstrap['method_order']
    for a, b in COMPARISONS:
        pair = {}
        for field_index, field in enumerate(BOOTSTRAP_METRICS):
            sample_delta = draws[:, :, methods.index(a), field_index] - draws[:, :, methods.index(b), field_index]
            values = [item['methods'][a][field] - item['methods'][b][field]
                      if item['methods'][a][field] is not None and item['methods'][b][field] is not None else None
                      for item in metrics]
            per_condition = {name: {'delta': values[i],
                                   'ci95': np.quantile(sample_delta[:, i], [.025, .975]).tolist()
                                           if len(draws) and values[i] is not None else None}
                             for i, name in enumerate(names)}
            corruption_values = values[1:]
            pair[field] = {'clean': per_condition['clean'], 'per_condition': per_condition,
                           'corruption_macro': {'delta': float(np.mean(corruption_values))
                                                if all(value is not None for value in corruption_values) else None,
                                                'ci95': np.quantile(sample_delta[:, 1:].mean(axis=1), [.025, .975]).tolist()
                                                        if len(draws) and all(value is not None for value in corruption_values) else None},
                           'improved_conditions': sum(value > 0 if field == 'error_auroc' else value < 0
                                                      for value in corruption_values if value is not None),
                           'defined_conditions': sum(value is not None for value in corruption_values)}
        result[f'{a} minus {b}'] = pair
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args(argv)
    protocol = load_protocol(args.protocol)
    verify_assets(protocol)  # Before constructing any official test dataset or output directory.
    protocol_sha = file_sha256(args.protocol)
    output = args.output_dir or Path('outputs') / f'final-experiments-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', protocol_sha256=protocol_sha, final_test=True)
    try:
        directory = args.data_dir / 'cifar10-c'
        pre_sliced, source, data_hashes = verify_corruption_files(directory)
        data = CIFAR10(args.data_dir, train=False, download=False)
        targets = np.asarray(data.targets, dtype=np.int64)
        labels = np.load(directory / 'labels.npy', allow_pickle=False)
        validate_labels(labels, targets)
        ids = np.arange(10000, dtype=np.int64)
        test_batch = args.data_dir / 'cifar-10-batches-py' / 'test_batch'
        data_hashes[str(test_batch.resolve())] = file_sha256(test_batch)
        trajectory.add('test_data_verified', samples=10000, corruption_conditions=12,
                       original_label_order_verified=True, source_mode=source.get('mode', 'full_archive'))
        device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                              else 'cpu' if args.device == 'auto' else args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable.')
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        checkpoint = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=True)
        model = build_classifier()
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.to(device).eval().requires_grad_(False)
        bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
        save_protocol(output / 'protocol.json', protocol)
        write_json(output / 'config.json', {'created_at': datetime.now().astimezone().isoformat(),
                   'protocol_path': str(args.protocol.resolve()), 'protocol_sha256': protocol_sha,
                   'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'batch_size': 128, 'workers': 0, 'test_data_sha256': data_hashes,
                   'corruption_source': source, 'trained_or_tuned_on_test': False})
        conditions, metrics = {}, []
        for condition in CONDITIONS:
            if condition == 'clean':
                dataset = ArrayImages(data.data, targets)
                kind, severity = 'none', 0
            else:
                kind, level = condition.rsplit('-', 1)
                severity = int(level)
                dataset = condition_dataset(directory, kind, severity, targets, pre_sliced)
            records = infer_records(model, checkpoint['model_state_dict'], dataset, ids, targets,
                                    device, trajectory, condition)
            scores, result = export_condition(output, condition, bundle, records, protocol['thresholds'],
                                              {'condition': condition, 'split': 'test', 'corruption_kind': kind,
                                               'severity': severity, 'checkpoint_sha256': protocol['checkpoint_sha256']})
            conditions[condition] = {key: records[key] for key in ('original_image_id', 'targets', 'correct')}
            conditions[condition]['scores'] = scores
            metrics.append(result)
            trajectory.add('condition_completed', condition=condition, samples=result['samples'], accuracy=result['accuracy'])
            print(json.dumps({'condition': condition, 'accuracy': result['accuracy']}, allow_nan=False), flush=True)
        with threadpool_limits(limits=1):
            draws, bootstrap = joint_bootstrap(conditions, BOOTSTRAP_METHODS,
                repeats=protocol['policies']['bootstrap']['repeats'], seed=protocol['policies']['bootstrap']['seed'],
                on_progress=lambda done: trajectory.add('bootstrap_progress', completed=done))
        comparison = comparison_results(metrics, draws, bootstrap)
        np.savez_compressed(output / 'bootstrap-draws.npz', draws=draws, condition_names=np.array(CONDITIONS),
                            method_names=np.array(BOOTSTRAP_METHODS), metric_names=np.array(BOOTSTRAP_METRICS))
        write_json(output / 'comparisons.json', {'bootstrap': bootstrap, 'comparisons': comparison})
        write_csv(output / 'metrics.csv', [
            {'condition': item['condition'], 'samples': item['samples'], 'accuracy': item['accuracy'],
             'method': method, **values} for item in metrics for method, values in item['methods'].items()])
        macro = {'conditions': list(CONDITIONS[1:]), 'weight_per_condition': 1 / 12,
                 'accuracy': float(np.mean([item['accuracy'] for item in metrics[1:]])),
                 'methods': macro_metrics(metrics[1:])}
        write_json(output / 'corruption-macro.json', macro)
        verify_assets(protocol)
        if file_sha256(args.protocol) != protocol_sha:
            raise RuntimeError('Frozen protocol changed during final inference.')
        for path, expected in data_hashes.items():
            if file_sha256(Path(path)) != expected:
                raise RuntimeError(f'Test data changed during inference: {path}')
        summary = {'test_records': 130000, 'distinct_originals': 10000, 'conditions': list(CONDITIONS),
                   'clean': metrics[0], 'corruption_macro': macro, 'comparisons': comparison,
                   'bootstrap': bootstrap, 'protocol_sha256': protocol_sha,
                   'classifier_state_unchanged': True, 'fc_projection_verified': True,
                   'model_inputs_and_test_data_unchanged': True, 'trained_or_tuned_on_test': False}
        finalize(output, summary, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), 'corruption_macro': macro,
                      'rq2': comparison['RM-Augmented minus RM-Clean']['error_auroc']['corruption_macro']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
