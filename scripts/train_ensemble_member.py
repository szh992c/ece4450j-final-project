"""Train one independent ResNet-18 while keeping the original split and recipe fixed."""

import argparse
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from src.data import load_or_create_splits
from src.deep_ensemble import gpu_cifar_augmentation, normalize_cifar
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize
from src.models import build_classifier


ROOT = Path(__file__).resolve().parent.parent


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def run_batches(model, pixels, targets, batch_size, generator, optimizer=None):
    training = optimizer is not None
    model.train(training)
    indices = torch.randperm(len(pixels), generator=generator, device=pixels.device) if training else torch.arange(len(pixels), device=pixels.device)
    total_loss = torch.zeros((), dtype=torch.float64, device=pixels.device)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    with torch.set_grad_enabled(training):
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            images = gpu_cifar_augmentation(pixels[batch], generator) if training else normalize_cifar(pixels[batch])
            labels = targets[batch]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach().to(torch.float64) * len(batch)
            correct += (logits.argmax(1) == labels).sum()
    result = {'loss': float(total_loss / len(indices)), 'accuracy': int(correct.item()) / len(indices), 'samples': len(indices)}
    if not np.isfinite(result['loss']):
        raise FloatingPointError('Nonfinite training loss.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(43, 44), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=Path('docs/experiments/b3-ensemble-plan.md'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    if args.resume and not (args.output / 'resume.pt').exists():
        raise FileNotFoundError('Missing complete resume state.')
    if (args.output / 'summary.json').exists():
        raise ValueError('Completed member cannot be resumed or overwritten.')
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the GPU augmentation training implementation.')
    data = CIFAR10(args.data_dir, train=True, download=False)
    split_path = args.data_dir / 'splits/cifar10-seed42.json'
    splits = load_or_create_splits(split_path, data.targets, 42)
    model = build_classifier().to(device)
    initial_digest = state_digest(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    pixel_tensor = torch.tensor(data.data.transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device=device)
    label_tensor = torch.tensor(data.targets, dtype=torch.long, device=device)
    train_ids = torch.tensor(splits['classifier_train'], device=device)
    validation_ids = torch.tensor(splits['validation'], device=device)
    train_pixels, train_targets = pixel_tensor[train_ids], label_tensor[train_ids]
    validation_pixels, validation_targets = pixel_tensor[validation_ids], label_tensor[validation_ids]
    del pixel_tensor, label_tensor
    sources = [Path(__file__), ROOT / 'src/deep_ensemble.py', ROOT / 'src/models.py', ROOT / 'src/data.py', args.plan]
    config = {'kind': 'b3-independent-member-v1', 'mode': 'train', 'seed': args.seed, 'split_seed': 42,
              'epochs': 200, 'batch_size': 128, 'precision': 'float32', 'train_samples': 40000,
              'validation_samples': 4000, 'normalization': {'mean': [.5]*3, 'std': [.5]*3},
              'optimizer': {'name': 'SGD', 'lr': .1, 'momentum': .9, 'weight_decay': .0005},
              'scheduler': {'name': 'CosineAnnealingLR', 'T_max': 200}, 'device': str(device),
              'gpu': torch.cuda.get_device_name(0), 'split_manifest': str(split_path.resolve()),
              'split_sha256': file_sha256(split_path), 'initial_state_sha256': initial_digest,
              'augmentation': 'GPU batch uint8 zero-padding=4, uniform crop32, horizontal flip p=.5; distribution-matched to PIL recipe, distinct RNG implementation',
              'selection': 'highest clean Validation accuracy; earliest epoch on ties', 'test_data_used': False,
              'source_sha256': {str(p.resolve()): file_sha256(p) for p in sources},
              'versions': {'torch': str(torch.__version__), 'numpy': str(np.__version__)}}
    if args.resume:
        existing = json.loads((args.output / 'config.json').read_text(encoding='utf-8'))
        if existing != config:
            raise ValueError('Resume input/source/config changed.')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'config.json', config)
    trajectory = Trajectory(args.output)
    if args.resume:
        existing_events = (args.output / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()
        trajectory.sequence = max(json.loads(line)['sequence'] for line in existing_events)
    history, first_epoch, best_accuracy = [], 1, -1.
    if args.resume:
        saved = torch.load(args.output / 'resume.pt', map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        generator.set_state(saved['generator'].cpu())
        torch.set_rng_state(saved['cpu_rng'].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        history, first_epoch, best_accuracy = saved['history'], saved['epoch'] + 1, saved['best_accuracy']
        trajectory.add('resumed', epoch=saved['epoch'])
    else:
        trajectory.add('started', config=config)
    print(json.dumps({'output': str(args.output), 'seed': args.seed, 'first_epoch': first_epoch}), flush=True)
    try:
        for epoch in range(first_epoch, 201):
            started = time.perf_counter()
            training = run_batches(model, train_pixels, train_targets, 128, generator, optimizer)
            validation = run_batches(model, validation_pixels, validation_targets, 128, generator)
            record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'train': training,
                      'validation': validation, 'seconds': time.perf_counter() - started}
            scheduler.step()
            history.append(record)
            if validation['accuracy'] > best_accuracy:
                best_accuracy = validation['accuracy']
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                            'validation': validation, 'config': config}, args.output / 'best.pt')
            write_json(args.output / 'history.json', history)
            trajectory.add('epoch', **record)
            print(json.dumps(record), flush=True)
            if epoch % 10 == 0 or epoch == 200:
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(), 'generator': generator.get_state(),
                            'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                            'epoch': epoch, 'history': history, 'best_accuracy': best_accuracy}, args.output / 'resume.pending.pt')
                (args.output / 'resume.pending.pt').replace(args.output / 'resume.pt')
        checkpoint = torch.load(args.output / 'best.pt', map_location=device, weights_only=True)
        restored = build_classifier().to(device)
        restored.load_state_dict(checkpoint['model_state_dict'], strict=True)
        metrics = run_batches(restored, validation_pixels, validation_targets, 128, generator)
        if metrics != checkpoint['validation']:
            raise RuntimeError('Best checkpoint did not reproduce its Validation metrics.')
        for path, expected in config['source_sha256'].items():
            if file_sha256(Path(path)) != expected:
                raise RuntimeError(f'Source changed during training: {path}')
        if file_sha256(split_path) != config['split_sha256']:
            raise RuntimeError('Fixed split changed during training.')
        summary = {'kind': config['kind'], 'seed': args.seed, 'split_seed': 42, 'epochs': 200,
                   'best_epoch': checkpoint['epoch'], 'validation': metrics,
                   'training_seconds': sum(row['seconds'] for row in history),
                   'initial_state_sha256': initial_digest, 'checkpoint_sha256': file_sha256(args.output / 'best.pt'),
                   'checkpoint_reload_verified': True, 'trained_or_tuned_on_test': False}
        finalize(args.output, summary, trajectory)
        print(json.dumps(summary), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
