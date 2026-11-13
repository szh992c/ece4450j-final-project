"""Train the CIFAR classifier without evaluating the held-out test set."""

import argparse
import importlib.metadata
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from .data import load_or_create_splits
from .models import build_classifier


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def run_epoch(model, loader, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc='train' if training else 'validation'):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not math.isfinite(loss.item()):
                raise FloatingPointError('Non-finite loss; training stopped.')
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    if count == 0:
        raise ValueError('Cannot evaluate an empty loader.')
    return {'loss': total_loss / count, 'accuracy': correct / count, 'samples': count}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='1 epoch: 256 train / 128 validation images')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0:
        parser.error('epochs, batch-size and lr must be positive; workers must be nonnegative.')
    if args.seed < 0 or args.seed >= 2**32:
        parser.error('seed must be in [0, 2**32).')
    if args.smoke:
        args.epochs = 1
    return args


def main():
    args = parse_args()
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable.')
    mode = 'smoke' if args.smoke else 'train'
    output = args.output_dir or Path('outputs') / f'{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')

    # Fixed scaling to [-1, 1]; no validation or test statistics are fitted.
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    validation_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_data = datasets.CIFAR10(args.data_dir, train=True, download=args.download,
                                 transform=train_transform)
    validation_data = datasets.CIFAR10(args.data_dir, train=True, download=False,
                                      transform=validation_transform)
    split_path = args.data_dir / 'splits' / f'cifar10-seed{args.seed}.json'
    splits = load_or_create_splits(split_path, train_data.targets, args.seed)
    train_indices = splits['classifier_train'][:256] if args.smoke else splits['classifier_train']
    validation_indices = splits['validation'][:128] if args.smoke else splits['validation']
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
    train_loader = DataLoader(Subset(train_data, train_indices), shuffle=True,
                              generator=generator, **loader_options)
    validation_loader = DataLoader(Subset(validation_data, validation_indices),
                                   shuffle=False, **loader_options)

    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({
        'mode': mode, 'device': str(device), 'output_dir': str(output),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'split_manifest': str(split_path), 'train_samples': len(train_indices),
        'validation_samples': len(validation_indices),
        'normalization': {'mean': [0.5] * 3, 'std': [0.5] * 3},
        'optimizer': {'name': 'SGD', 'lr': args.lr, 'momentum': 0.9, 'weight_decay': 5e-4},
        'scheduler': {'name': 'CosineAnnealingLR', 'T_max': args.epochs},
        'versions': {name: importlib.metadata.version(name) for name in
                     ['torch', 'torchvision', 'numpy', 'scikit-learn', 'Pillow']},
    })
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(config, indent=2), flush=True)
    model = build_classifier().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_accuracy = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, device)
        record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
                  'train': train_metrics, 'validation': validation_metrics,
                  'seconds': time.perf_counter() - start}
        scheduler.step()
        history.append(record)
        (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
        if validation_metrics['accuracy'] > best_accuracy:
            best_accuracy = validation_metrics['accuracy']
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                        'validation': validation_metrics, 'config': config}, output / 'best.pt')
        print(json.dumps(record), flush=True)

    # Check that the artifact can be reconstructed and reproduces its validation metrics.
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    restored = build_classifier().to(device)
    restored.load_state_dict(checkpoint['model_state_dict'])
    restored_metrics = run_epoch(restored, validation_loader, device)
    if (restored_metrics['accuracy'] != checkpoint['validation']['accuracy'] or
            not math.isclose(restored_metrics['loss'], checkpoint['validation']['loss'], rel_tol=1e-5)):
        raise RuntimeError('Reloaded checkpoint did not reproduce validation metrics.')
    summary = {'mode': mode, 'best_epoch': checkpoint['epoch'],
               'validation': restored_metrics, 'checkpoint_reload_verified': True,
               'output_dir': str(output)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
