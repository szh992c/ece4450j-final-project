"""Prepare clean Reliability Train features and a recorded extraction trajectory."""

import argparse
import importlib.metadata
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import load_or_create_splits
from .evaluate_baselines import file_sha256, write_csv, write_json
from .models import build_classifier
from .reliability_features import (
    FEATURE_NAMES, load_reliability_cache, make_reliability_features, save_reliability_cache,
    source_array_hashes,
)


def collect_reliability_records(model, loader, device, on_batch=None) -> tuple:
    """Capture the actual final-layer input during the classifier's normal forward."""
    model.eval().requires_grad_(False)
    captured = []

    def capture_fc_input(module, inputs):
        captured.append(inputs[0].detach().clone())

    hook = model.fc.register_forward_pre_hook(capture_fc_input)
    logits, pooled, targets = [], [], []
    processed = 0
    try:
        with torch.inference_mode():
            for batch, (images, labels) in enumerate(tqdm(loader, desc='reliability features'), 1):
                start = time.perf_counter()
                captured.clear()
                output = model(images.to(device))
                if len(captured) != 1 or captured[0].shape != (len(labels), model.fc.in_features):
                    raise RuntimeError('Expected one flattened pooled vector per image before model.fc.')
                vectors = captured[0]
                if not torch.isfinite(output).all() or not torch.isfinite(vectors).all():
                    raise FloatingPointError('Classifier produced nonfinite logits or pooled features.')
                batch_logits = output.cpu().numpy()
                batch_targets = labels.cpu().numpy()
                logits.append(batch_logits)
                pooled.append(vectors.cpu().numpy())
                targets.append(batch_targets)
                if on_batch is not None:
                    on_batch({'batch': batch, 'row_start': processed,
                              'row_stop': processed + len(labels), 'samples': len(labels),
                              'correct': int((batch_logits.argmax(axis=1) == batch_targets).sum()),
                              'seconds': time.perf_counter() - start})
                processed += len(labels)
    finally:
        hook.remove()
    if not logits:
        raise ValueError('Reliability Train loader is empty.')
    return np.concatenate(logits), np.concatenate(pooled), np.concatenate(targets)


def prepare_data(args, output: Path, record) -> dict:
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    checkpoint_hash = file_sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    training = checkpoint['config']
    if (training['mode'] != 'train' or training['train_samples'] != 40000
            or training['validation_samples'] != 4000
            or training['normalization'] != {'mean': [0.5] * 3, 'std': [0.5] * 3}):
        raise ValueError('Expected the full-training CIFAR checkpoint with fixed project preprocessing.')
    split_path = args.data_dir / 'splits' / f"cifar10-seed{training['seed']}.json"
    split_hash = file_sha256(split_path)  # Existing split required; never create a replacement.
    source_manifest = args.checkpoint.parent / 'source-hashes.json'
    for entry in json.loads(source_manifest.read_text(encoding='utf-8-sig')):
        name = Path(entry['Path']).name
        source = split_path if name == split_path.name else Path(__file__).with_name(name)
        if file_sha256(source).lower() != entry['Hash'].lower():
            raise ValueError(f'Training source or split changed: {source}')
    record('checkpoint_verified', epoch=checkpoint['epoch'], checkpoint_sha256=checkpoint_hash,
           training_source_hashes_verified=True)

    torch.set_num_threads(4)
    torch.manual_seed(training['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transform)
    splits = load_or_create_splits(split_path, dataset.targets, training['seed'])
    ids = np.asarray(splits['reliability_train'], dtype=np.int64)
    if (len(ids) != 6000 or len(np.unique(ids)) != 6000
            or set(ids).intersection(splits['classifier_train'])
            or set(ids).intersection(splits['validation'])):
        raise ValueError('Reliability Train must contain 6000 unique, disjoint original images.')
    expected_targets = np.asarray(dataset.targets)[ids]
    if not np.array_equal(np.bincount(expected_targets, minlength=10), np.full(10, 600)):
        raise ValueError('Reliability Train must have 600 images per class.')
    record('split_verified', split='reliability_train', samples=6000,
           class_counts=[600] * 10, disjoint_from_classifier_train_and_validation=True,
           split_manifest_sha256=split_hash)
    loader = DataLoader(Subset(dataset, ids.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    model = build_classifier()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval().requires_grad_(False)
    record('model_frozen', device=str(device), evaluation_mode=True, gradients_enabled=False,
           pooled_feature_location='input of model.fc, after global average pooling and flatten',
           pooled_dimensions=model.fc.in_features)
    config = {
        'created_at': datetime.now().astimezone().isoformat(),
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_epoch': checkpoint['epoch'], 'split_manifest': str(split_path.resolve()),
        'split_manifest_sha256': split_hash, 'dataset': 'CIFAR10/train', 'split': 'reliability_train',
        'seed': training['seed'], 'samples': 6000, 'class_names': dataset.classes,
        'batch_size': args.batch_size, 'workers': args.workers, 'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'normalization': training['normalization'], 'augmentation': {'type': 'none', 'parameters': {}},
        'feature_names': FEATURE_NAMES,
        'feature_definitions': ['max softmax probability', 'natural-log prediction entropy',
                                'largest logit minus second largest logit',
                                'L2 norm of unnormalized 512-dimensional input to model.fc'],
        'feature_arithmetic_dtype': 'float64', 'model_outputs_dtype': 'float32',
        'correctness_label': '1 if argmax(logits) equals true class; 0 otherwise',
        'standardization_fitted': False, 'rm_training_performed': False,
        'versions': {name: importlib.metadata.version(name) for name in
                     ['torch', 'torchvision', 'numpy', 'scipy', 'Pillow']},
        'source_sha256': {name: file_sha256(Path(__file__).with_name(name)) for name in
                          ['prepare_reliability_data.py', 'reliability_features.py', 'models.py',
                           'data.py', 'validation_cache.py', 'evaluate_baselines.py']},
        'cudnn_deterministic': True, 'cudnn_benchmark': False,
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
    }
    write_json(output / 'config.json', config)
    cumulative_correct = 0

    def batch_event(details):
        nonlocal cumulative_correct
        cumulative_correct += details['correct']
        record('batch_completed', **details, cumulative_correct=cumulative_correct,
               cumulative_errors=details['row_stop'] - cumulative_correct,
               first_original_id=int(ids[details['row_start']]),
               last_original_id=int(ids[details['row_stop'] - 1]))

    logits, pooled, targets = collect_reliability_records(model, loader, device, batch_event)
    if (logits.shape != (6000, 10) or pooled.shape != (6000, 512)
            or not np.array_equal(targets, expected_targets)):
        raise RuntimeError('Extracted records do not match the complete Reliability Train split.')
    for name, value in model.state_dict().items():
        if not torch.equal(value.cpu(), checkpoint['model_state_dict'][name]):
            raise RuntimeError(f'Classifier parameter/buffer changed: {name}')
    with torch.inference_mode():
        reconstructed = torch.nn.functional.linear(torch.from_numpy(pooled),
                                                    checkpoint['model_state_dict']['fc.weight'],
                                                    checkpoint['model_state_dict']['fc.bias'])
    torch.testing.assert_close(reconstructed, torch.from_numpy(logits), rtol=1e-5, atol=1e-5)
    projection_error = float(np.max(np.abs(reconstructed.numpy() - logits)))
    if file_sha256(args.checkpoint) != checkpoint_hash or file_sha256(split_path) != split_hash:
        raise RuntimeError('Checkpoint or split file changed during extraction.')
    record('inference_verified', samples=6000, classifier_state_unchanged=True,
           labels_match_original_ids=True, fc_projection_max_abs_error=projection_error,
           checkpoint_and_split_files_unchanged=True)
    features = make_reliability_features(logits, pooled)
    if not np.isfinite(features).all() or features[:, 3].std() == 0:
        raise ValueError('Features must be finite and raw Feature Norm must not be constant.')
    predicted = logits.argmax(axis=1)
    correct = (predicted == targets).astype(np.uint8)
    counts = {'samples': 6000, 'correct': int(correct.sum()), 'errors': int((1 - correct).sum()),
              'accuracy': float(correct.mean())}
    arrays = {'original_image_id': ids, 'targets': targets, 'logits': logits,
              'pooled_features': pooled, 'predicted_labels': predicted, 'correct': correct,
              'features': features}
    provenance = {
        'dataset': 'CIFAR10/train', 'split': 'reliability_train',
        'checkpoint_path': str(args.checkpoint.resolve()), 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_epoch': checkpoint['epoch'], 'checkpoint_reference_validation': checkpoint['validation'],
        'split_manifest': str(split_path.resolve()), 'split_manifest_sha256': split_hash,
        'augmentation': config['augmentation'], 'feature_names': FEATURE_NAMES,
        'normalization': config['normalization'], 'source_sha256': config['source_sha256'],
        'source_array_hashes': source_array_hashes(arrays),
        'classifier_state_unchanged': True, 'fc_projection_verified': True,
        'fc_projection_max_abs_error': projection_error, 'checkpoint_and_split_files_unchanged': True,
        'observed_reliability_train': counts, 'standardization_fitted': False, 'rm_training_performed': False,
    }
    record('features_computed', feature_names=FEATURE_NAMES, **counts,
           feature_norm_min=float(features[:, 3].min()), feature_norm_max=float(features[:, 3].max()))
    save_reliability_cache(output / 'features.npz', arrays, provenance)
    rows = [
        {'row': i, 'original_image_id': int(ids[i]), 'split': 'reliability_train',
         'augmentation_type': 'none', 'augmentation_parameters': '{}',
         'true_label': int(targets[i]), 'true_class': dataset.classes[targets[i]],
         'predicted_label': int(predicted[i]), 'predicted_class': dataset.classes[predicted[i]],
         'correct': int(correct[i]),
         **{name: float(features[i, j]) for j, name in enumerate(FEATURE_NAMES)},
         'checkpoint_sha256': checkpoint_hash}
        for i in range(6000)
    ]
    write_csv(output / 'samples.csv', rows)
    restored, _ = load_reliability_cache(output / 'features.npz')
    for name, values in arrays.items():
        if not np.array_equal(restored[name], values):
            raise RuntimeError(f'Feature cache roundtrip mismatch: {name}')
    statistics = {}
    for j, name in enumerate(FEATURE_NAMES):
        values = features[:, j]
        statistics[name] = {'min': float(values.min()), 'max': float(values.max()),
                            'mean': float(values.mean()), 'std': float(values.std()),
                            'median_correct': float(np.median(values[correct == 1])) if correct.any() else None,
                            'median_incorrect': float(np.median(values[correct == 0])) if (correct == 0).any() else None}
    class_counts = [{'class': name, 'samples': int((targets == i).sum()),
                     'errors': int(((targets == i) & (correct == 0)).sum())}
                    for i, name in enumerate(dataset.classes)]
    examples = [rows[i] for value in [1, 0] for i in np.flatnonzero(correct == value)[:2]]
    record('artifacts_verified', cache_roundtrip_verified=True, csv_rows=len(rows),
           stored_pooled_dimensions=512, stored_features=4)
    return {**counts, 'class_counts': class_counts, 'feature_statistics': statistics,
            'examples': examples, 'example_rule': 'First two correct and first two incorrect in split order.',
            'fc_projection_max_abs_error': projection_error, 'checkpoint_sha256': checkpoint_hash,
            'cache_roundtrip_verified': True, 'classifier_state_unchanged': True,
            'standardization_fitted': False, 'rm_training_performed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers must be nonnegative.')
    output = args.output_dir or Path('outputs') / f'reliability-train-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = output / 'trajectory.jsonl'
    started = time.perf_counter()
    event_count = 0

    def record(event, **details):
        nonlocal event_count
        event_count += 1
        entry = {'sequence': event_count, 'timestamp': datetime.now().astimezone().isoformat(),
                 'elapsed_seconds': time.perf_counter() - started, 'event': event, **details}
        with trajectory.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(entry, allow_nan=False) + '\n')

    record('started', checkpoint=str(args.checkpoint), requested_device=args.device,
           scope='Prepare clean Reliability Train only; no model fitting.')
    try:
        summary = prepare_data(args, output, record)
        record('completed', samples=summary['samples'], correct=summary['correct'], errors=summary['errors'])
        manifest = {name: file_sha256(output / name) for name in
                    ['config.json', 'features.npz', 'samples.csv', 'trajectory.jsonl']}
        write_json(output / 'manifest.json', manifest)
        summary.update({'trajectory_events': event_count, 'seconds': time.perf_counter() - started,
                        'manifest_sha256': file_sha256(output / 'manifest.json')})
        write_json(output / 'summary.json', summary)
    except Exception as error:
        record('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), **summary}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
