"""Evaluate fixed-classifier confidence baselines on CIFAR-10 Validation only."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .baselines import baseline_error_scores, risk_coverage_curve, score_metrics
from .validation_cache import (
    load_validation_cache, prediction_array_hashes, save_prediction_cache, validation_ids_sha256,
)


PROTOCOL = {
    'positive_class': 'classifier error',
    'score_direction': 'larger means more likely to be wrong',
    'score_dtype': 'float64 (from cached classifier logits)',
    'error_scores': {
        'MSP': '1 - max(softmax(logits))',
        'Margin': '-(largest logit - second largest logit)',
        'DOCTOR': '(1 - sum(p**2)) / sum(p**2); alpha, T=1, no input perturbation',
        'Entropy': '-sum(p * log(p)); natural logarithm',
    },
    'tie_policy': 'Expected risk over uniform random permutations within exact score ties.',
    'aurc': 'mean(risk(k/n), k=1..n); right-endpoint sum, width=1/n; no zero-coverage point',
    'risk_at_90pct_coverage': 'Keep ceil(0.9*n) by score; analysis only, not a frozen threshold.',
    'ece': 'Not computed in this baseline-ranking evaluation.',
}


def file_sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval().requires_grad_(False)
    logits, targets = [], []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc='validation baselines'):
            batch_logits = model(images.to(device))
            if not torch.isfinite(batch_logits).all():
                raise FloatingPointError('Classifier produced nonfinite logits.')
            logits.append(batch_logits.cpu().numpy())
            targets.append(labels.numpy())
    if not logits:
        raise ValueError('Validation loader is empty.')
    return np.concatenate(logits), np.concatenate(targets)


def write_results(output: Path, image_ids, targets, logits, provenance: dict,
                  execution: dict | None = None) -> dict:
    """Save self-contained predictions and derive the tables/plots from those logits."""
    image_ids, targets, logits = map(np.asarray, (image_ids, targets, logits))
    scores = baseline_error_scores(logits)
    if (targets.shape != (len(logits),) or image_ids.shape != targets.shape
            or not np.issubdtype(targets.dtype, np.integer)
            or not np.issubdtype(image_ids.dtype, np.integer)
            or len(np.unique(image_ids)) != len(image_ids)
            or np.any(targets < 0) or np.any(targets >= logits.shape[1])):
        raise ValueError('Expected aligned unique integer image IDs and valid class labels.')
    predicted = logits.argmax(axis=1)
    correct = predicted == targets
    methods = {name: score_metrics(correct, values) for name, values in scores.items()}
    summary = {
        'samples': len(targets), 'correct': int(correct.sum()),
        'errors': int((~correct).sum()), 'accuracy': float(correct.mean()),
        'methods': methods,
    }
    config = {
        'created_at': datetime.now().astimezone().isoformat(),
        'provenance': provenance, 'protocol': PROTOCOL,
        'provenance_scope': 'Historical source classifier inference; not verification performed by replay.',
        'execution': execution or {'mode': 'artifact_generation', 'model_inference_performed': False},
        'versions': {name: importlib.metadata.version(name) for name in
                     ['torch', 'torchvision', 'numpy', 'scikit-learn', 'matplotlib']},
        'evaluation_source_sha256': {str(path): file_sha256(path) for path in
                                     [Path(__file__), Path(__file__).with_name('baselines.py'),
                                      Path(__file__).with_name('validation_cache.py')]},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    save_prediction_cache(output / 'predictions.npz', image_ids, targets, logits, provenance)
    write_csv(output / 'predictions.csv', [
        {'original_image_id': int(image_ids[i]), 'true_label': int(targets[i]),
         'predicted_label': int(predicted[i]), 'correct': int(correct[i]),
         **{f'{name.lower()}_error_score': float(values[i]) for name, values in scores.items()}}
        for i in range(len(targets))
    ])
    write_csv(output / 'metrics.csv', [{'method': name, **metrics}
                                      for name, metrics in methods.items()])
    curves = {name: risk_coverage_curve(correct, values) for name, values in scores.items()}
    write_csv(output / 'risk-coverage.csv', [
        {'method': name, 'accepted': i + 1, 'coverage': float(coverage[i]), 'risk': float(risk[i])}
        for name, (coverage, risk) in curves.items() for i in range(len(targets))
    ])
    plot_curves(output, curves, summary)
    # Completion marker is written only after every artifact has been produced.
    write_json(output / 'summary.json', summary)
    return summary


def plot_curves(output: Path, curves: dict, summary: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    styles = ['-', '--', '-.', ':']
    error_rate = 1 - summary['accuracy']
    for (name, (coverage, risk)), color, style in zip(curves.items(), colors, styles):
        label = f"{name} (AURC={summary['methods'][name]['aurc']:.5f})"
        for ax in axes:
            ax.plot(coverage, risk, color=color, linestyle=style, linewidth=1.8, label=label)
    for ax in axes:
        ax.axhline(error_rate, color='#777777', linewidth=1, linestyle='--',
                   label=f'No rejection: {error_rate:.2%} error')
        ax.set_xlabel('Coverage (fraction retained)')
        ax.set_ylabel('Risk (error rate among retained)')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=0)
    axes[0].set_xlim(0, 1)
    axes[0].set_title('All coverage levels')
    axes[0].legend(fontsize=8, loc='upper left')
    axes[1].set_xlim(0.8, 1)
    zoom_max = max(float(risk[coverage >= 0.8].max()) for coverage, risk in curves.values())
    axes[1].set_ylim(0, max(zoom_max, error_rate, 0.01) * 1.1)
    axes[1].set_title('High coverage (80-100%)')
    fig.suptitle(f"CIFAR-10 Validation | Fixed ResNet-18 | {summary['samples']:,} images\n"
                 f"Accuracy {summary['accuracy']:.2%} | {summary['errors']} classification errors")
    fig.savefig(output / 'risk-coverage.png', dpi=180)
    fig.savefig(output / 'risk-coverage.svg')
    plt.close(fig)


def evaluate_checkpoint(checkpoint_path: Path, data_dir: Path, device_name: str,
                        batch_size: int, workers: int) -> tuple:
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    from .data import load_or_create_splits
    from .models import build_classifier

    checkpoint_hash = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if (config['mode'] != 'train' or config['validation_samples'] != 4000
            or config['normalization'] != {'mean': [0.5] * 3, 'std': [0.5] * 3}
            or checkpoint['validation']['samples'] != 4000):
        raise ValueError('Expected a full-training checkpoint with the project preprocessing.')
    split_path = data_dir / 'splits' / f"cifar10-seed{config['seed']}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f'Reuse the training split manifest: {split_path}')
    split_hash = file_sha256(split_path)
    source_manifest = checkpoint_path.parent / 'source-hashes.json'
    source_hashes_verified = False
    if source_manifest.is_file():
        for entry in json.loads(source_manifest.read_text(encoding='utf-8-sig')):
            name = Path(entry['Path']).name
            source = split_path if name == split_path.name else Path(__file__).with_name(name)
            if file_sha256(source).lower() != entry['Hash'].lower():
                raise ValueError(f'Training source/split changed: {source}')
        source_hashes_verified = True

    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if device_name == 'auto' and torch.cuda.is_available()
                          else 'cpu' if device_name == 'auto' else device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    # Validation is a held-out subset of the official TRAIN set; never load Test/CIFAR-C.
    dataset = datasets.CIFAR10(data_dir, train=True, download=False, transform=transform)
    indices = load_or_create_splits(split_path, dataset.targets, config['seed'])['validation']
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == 'cuda')
    model = build_classifier()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device)
    started = time.perf_counter()
    logits, targets = collect_logits(model, loader, device)
    if logits.shape != (4000, 10) or not np.array_equal(targets, np.asarray(dataset.targets)[indices]):
        raise RuntimeError('Prediction cache does not match the complete Validation split.')
    for name, value in model.state_dict().items():
        if not torch.equal(value.cpu(), checkpoint['model_state_dict'][name]):
            raise RuntimeError(f'Classifier parameter/buffer changed during inference: {name}')
    observed = {
        'samples': len(targets), 'accuracy': float((logits.argmax(axis=1) == targets).mean()),
        'loss': torch.nn.functional.cross_entropy(torch.from_numpy(logits).double(),
                                                  torch.from_numpy(targets)).item(),
    }
    reference = checkpoint['validation']
    if (observed['accuracy'] != reference['accuracy']
            or not math.isclose(observed['loss'], reference['loss'], rel_tol=1e-5, abs_tol=1e-8)):
        raise RuntimeError(f'Checkpoint validation mismatch: {observed} vs {reference}')
    if file_sha256(checkpoint_path) != checkpoint_hash or file_sha256(split_path) != split_hash:
        raise RuntimeError('Checkpoint or split manifest changed during evaluation.')
    provenance = {
        'dataset': 'CIFAR10/train', 'split': 'validation',
        'checkpoint_path': str(checkpoint_path.resolve()), 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_epoch': checkpoint['epoch'],
        'split_manifest': str(split_path.resolve()), 'split_manifest_sha256': split_hash,
        'validation_ids_sha256': validation_ids_sha256(indices),
        'prediction_arrays_sha256': prediction_array_hashes(np.asarray(indices), targets, logits),
        'training_source_hashes_verified': source_hashes_verified,
        'training_config': config, 'recorded_validation': reference, 'observed_validation': observed,
        'checkpoint_validation_reproduced': True, 'classifier_state_unchanged': True,
        'checkpoint_and_split_files_unchanged': True,
        'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'batch_size': batch_size, 'workers': workers, 'inference_seconds': time.perf_counter() - started,
        'cudnn_deterministic': True, 'cudnn_benchmark': False,
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
    }
    return np.asarray(indices), targets, logits, provenance


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path, help='Fixed best.pt from full classifier training.')
    source.add_argument('--cache', type=Path, help='Replay a predictions.npz without loading images/model.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers must be nonnegative.')
    output = args.output_dir or Path('outputs') / f'validation-baselines-{datetime.now():%Y%m%d-%H%M%S-%f}'
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if args.cache:
        image_ids, targets, logits, provenance, verification = load_validation_cache(args.cache)
        execution = {'mode': 'cache_replay', 'model_inference_performed': False,
                     'cache_path': str(args.cache.resolve()), 'cache_sha256': file_sha256(args.cache),
                     'verification': verification}
    else:
        image_ids, targets, logits, provenance = evaluate_checkpoint(
            args.checkpoint, args.data_dir, args.device, args.batch_size, args.workers,
        )
        execution = {'mode': 'checkpoint_inference', 'model_inference_performed': True}
    summary = write_results(output, image_ids, targets, logits, provenance, execution)
    print(json.dumps({'output_dir': str(output), **summary}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
