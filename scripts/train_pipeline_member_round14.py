"""Train one declared round14 member with a grouped split and complete RNG recovery."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from scripts.train_ensemble_member import run_batches, state_digest
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize
from src.models import build_classifier
from src.round14_data import array_digest, read_json, verify_split


ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {g: {'main': 100 * g + 42, 'aux-A': 100 * g + 43, 'aux-B': 100 * g + 44} for g in range(1, 6)}


def save_resume(path, model, optimizer, scheduler, generator, epoch, history, best, config):
    pending = path.with_name('resume.pending.pt')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'generator': generator.get_state(),
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'epoch': epoch, 'history': history, 'best': best, 'config': config}, pending)
    pending.replace(path)


def restore_resume(path, model, optimizer, scheduler, generator, config):
    saved = torch.load(path, map_location='cuda', weights_only=False)
    if saved['config'] != config:
        raise ValueError('Resume state configuration/source/split changed.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    generator.set_state(saved['generator'].cpu())
    torch.set_rng_state(saved['cpu_rng'].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    return saved['epoch'], saved['history'], saved['best']


def train(args):
    if MEMBERS.get(args.group, {}).get(args.role) != args.seed:
        raise ValueError('Training seed does not match the declared group/member role.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the fixed GPU augmentation recipe.')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs/experiments/round14'):
        raise ValueError('Training output must be inside round14.')
    if (output / 'summary.json').exists() or (output.exists() and not args.resume):
        raise FileExistsError('Completed member cannot be overwritten; use same-setting recovery for failures.')
    split_path = args.split_manifest.resolve()
    split = read_json(split_path)
    partitions = verify_split(split)
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    targets = np.array(data.targets, np.int64)
    if (array_digest(data.data) != split['all_training_pixels_sha256']
            or array_digest(targets) != split['all_training_targets_sha256']):
        raise ValueError('Training original pixels/targets changed from split source verification.')
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Match the existing GPU float32 recipe: convolution TF32 is cuDNN's
    # default; model/input/optimizer tensors remain float32, no autocast.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_classifier().to(device='cuda', dtype=torch.float32)
    initial_digest = state_digest(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    train_ids = np.array(partitions['train'], np.int64)
    validation_ids = np.array(partitions['validation'], np.int64)
    if args.smoke:
        train_ids = np.concatenate([train_ids[targets[train_ids] == c][:(103 if c < 4 else 102)] for c in range(10)])
        validation_ids = np.concatenate([validation_ids[targets[validation_ids] == c][:(26 if c < 6 else 25)] for c in range(10)])
    epochs = 2 if args.smoke else 200
    source_paths = [Path(__file__), ROOT / 'scripts/train_ensemble_member.py', ROOT / 'src/deep_ensemble.py',
                    ROOT / 'src/models.py', ROOT / 'src/round14_data.py', ROOT / 'src/experiment_utils.py',
                    ROOT / 'docs/experiments/round14/plan.md']
    config = {'kind': 'round14-member-smoke-v1' if args.smoke else 'round14-trained-member-v1',
              'group': args.group, 'role': args.role, 'seed': args.seed, 'split_seed': split['seed'],
              'epochs': epochs, 'batch_size': 128, 'precision': 'float32', 'train_samples': len(train_ids),
              'validation_samples': len(validation_ids), 'train_ids_sha256': array_digest(train_ids),
              'validation_ids_sha256': array_digest(validation_ids),
              'normalization': {'mean': [.5] * 3, 'std': [.5] * 3},
              'augmentation': {'implementation': 'GPU uint8 padding/crop/flip', 'padding': 4, 'crop': 32, 'flip': .5},
              'optimizer': {'name': 'SGD', 'lr': .1, 'momentum': .9, 'weight_decay': .0005},
              'scheduler': {'name': 'CosineAnnealingLR', 'T_max': 200},
              'checkpoint_selection': 'highest clean Validation accuracy; earliest epoch on ties',
              'split_manifest': str(split_path), 'split_sha256': digest(split_path),
              'initial_state_sha256': initial_digest, 'source_sha256': {str(p): digest(p) for p in source_paths},
              'gpu': torch.cuda.get_device_name(), 'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
              'autocast': False, 'cudnn_deterministic': True,
              'versions': {'torch': str(torch.__version__), 'numpy': str(np.__version__)},
              'test_data_used': False, 'fit_data_used': False}
    if args.resume:
        if read_json(output / 'config.json') != config:
            raise ValueError('Resume sources or configuration changed.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        np.savez_compressed(output / 'training-ids.npz', train=train_ids, validation=validation_ids)
        source_dir = output / 'source'
        for path in source_paths:
            destination = source_dir / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    train_pixels = torch.tensor(data.data[train_ids].transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device='cuda')
    validation_pixels = torch.tensor(data.data[validation_ids].transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device='cuda')
    train_targets = torch.tensor(targets[train_ids], dtype=torch.long, device='cuda')
    validation_targets = torch.tensor(targets[validation_ids], dtype=torch.long, device='cuda')
    trajectory = Trajectory(output)
    if args.resume:
        events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text().splitlines()]
        trajectory.sequence = max(row['sequence'] for row in events)
        finished, history, best = restore_resume(output / 'resume.pt', model, optimizer, scheduler, generator, config)
        first_epoch = finished + 1
        # best.pt may have advanced beyond the last complete recovery point.
        # Rebuild from the best snapshot embedded in that point before continuing.
        if best is not None:
            torch.save(best, output / 'best.pt')
        trajectory.add('resumed', completed_epoch=finished)
    else:
        first_epoch, history, best = 1, [], None
        trajectory.add('started', config=config)
    print({'event': 'training_started', 'group': args.group, 'role': args.role, 'seed': args.seed,
           'train': len(train_ids), 'validation': len(validation_ids), 'first_epoch': first_epoch}, flush=True)
    try:
        for epoch in range(first_epoch, epochs + 1):
            started = time.perf_counter()
            training = run_batches(model, train_pixels, train_targets, 128, generator, optimizer)
            validation = run_batches(model, validation_pixels, validation_targets, 128, generator)
            record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'train': training,
                      'validation': validation, 'seconds': time.perf_counter() - started}
            scheduler.step()
            history.append(record)
            if best is None or validation['accuracy'] > best['validation']['accuracy']:
                best = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'epoch': epoch, 'validation': validation, 'config': config}
                torch.save(best, output / 'best.pt')
            write_json(output / 'history.json', history)
            trajectory.add('epoch', **record)
            if epoch % 10 == 0 or epoch == epochs or args.stop_after_epoch == epoch:
                save_resume(output / 'resume.pt', model, optimizer, scheduler, generator, epoch, history, best, config)
            print(json.dumps({'seed': args.seed, **record}), flush=True)
            if args.stop_after_epoch == epoch and epoch < epochs:
                trajectory.add('intentional_recovery_checkpoint', epoch=epoch, formal_result=False)
                return
        restored = build_classifier().to('cuda')
        checkpoint = torch.load(output / 'best.pt', map_location='cuda', weights_only=True)
        restored.load_state_dict(checkpoint['model_state_dict'], strict=True)
        metrics = run_batches(restored, validation_pixels, validation_targets, 128, generator)
        if metrics != checkpoint['validation']:
            raise RuntimeError('Best checkpoint reload does not reproduce clean Validation metrics.')
        expected_epoch = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
        if checkpoint['epoch'] != expected_epoch:
            raise RuntimeError('Selected checkpoint is not the earliest best clean Validation accuracy.')
        for path, expected in config['source_sha256'].items():
            if digest(path) != expected:
                raise RuntimeError(f'Training source changed during this member: {path}')
        if digest(split_path) != config['split_sha256']:
            raise RuntimeError('Grouped split changed during training.')
        summary = {'kind': config['kind'], 'group': args.group, 'role': args.role, 'seed': args.seed,
                   'epochs': epochs, 'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
                   'best_epoch': checkpoint['epoch'], 'validation': metrics,
                   'checkpoint_sha256': digest(output / 'best.pt'), 'checkpoint_reload_verified': True,
                   'earliest_best_verified': True, 'training_seconds': sum(r['seconds'] for r in history),
                   'split_sha256': config['split_sha256'], 'test_data_used': False, 'fit_data_used': False}
        finalize(output, summary, trajectory)
        print(summary, flush=True)
    except Exception as error:
        trajectory.add('failed', type=type(error).__name__, message=str(error))
        # Separate recovery attempts remain visible in the append-only trajectory.
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--group', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--role', choices=('main', 'aux-A', 'aux-B'), required=True)
    parser.add_argument('--split-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    train(parser.parse_args())
