"""Train the conditional independent ResNet-20 on the original classifier partition."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from scripts.run_reliability_round3 import hashes, verify_hashes
from src.auxiliary_classifier import build_auxiliary, training_views
from src.data import load_or_create_splits
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


def train(args, output, trajectory):
    gate = verify_run(args.nonlinear_run)
    if not gate['gate']['auxiliary_required']:
        raise ValueError('Prespecified gate did not authorize the auxiliary branch.')
    previous = json.loads((args.nonlinear_run/'config.json').read_text())
    verify_hashes(previous['source_sha256'])
    verify_hashes(previous['input_sha256'])
    prior = previous['prior_config']
    root = Path(__file__).resolve().parent.parent
    split_path = Path(prior['data_dir'])/'splits/cifar10-seed42.json'
    dataset = CIFAR10(prior['data_dir'], train=True, download=False)
    splits = load_or_create_splits(split_path, dataset.targets, 42)
    ids = np.asarray(splits['classifier_train'], dtype=np.int64)
    if len(ids) != 40000 or len(np.unique(ids)) != 40000:
        raise ValueError('Expected original 40,000 classifier training images.')
    if np.intersect1d(ids, splits['reliability_train']).size or np.intersect1d(ids, splits['validation']).size:
        raise ValueError('Classifier training overlaps RM development originals.')
    targets = np.asarray(dataset.targets)[ids]
    np.testing.assert_array_equal(np.bincount(targets), [4000]*10)
    source_files = [Path(__file__), root/'src/auxiliary_classifier.py', root/'docs/reliability-round4-plan.md']
    config = {'kind': 'round4-auxiliary-classifier-v1', 'created_at': datetime.now().astimezone().isoformat(),
              'nonlinear_run': str(args.nonlinear_run.resolve()), 'architecture': 'CIFAR ResNet-20 projection shortcuts',
              'seed': 314159, 'epochs': 120, 'batch_size': 256, 'device': args.device, 'amp': args.device == 'cuda',
              'optimizer': {'name': 'SGD', 'lr': .1, 'momentum': .9, 'weight_decay': 5e-4},
              'scheduler': 'CosineAnnealingLR T_max=120', 'checkpoint_selection': 'last epoch; no validation selection',
              'train_originals': 40000, 'normalization': {'mean': [.5]*3, 'std': [.5]*3},
              'source_sha256': hashes(source_files), 'input_sha256': {**previous['input_sha256'],
                  **hashes([args.nonlinear_run/'manifest.json', args.nonlinear_run/'summary.json', split_path])}}
    write_json(output/'config.json', config)
    np.save(output/'training-original-ids.npy', ids, allow_pickle=False)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    images = torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy()).to(args.device)
    labels = torch.tensor(targets, dtype=torch.long, device=args.device)
    model = build_auxiliary().to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)
    scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
    initial_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []
    for epoch in range(1, 121):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(images), device=args.device)
        loss_sum, correct = 0., 0
        for start in range(0, len(order), 256):
            batch = order[start:start+256]
            x, y = training_views(images[batch]), labels[batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=args.device == 'cuda'):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite auxiliary training loss.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()*len(batch)
            correct += (logits.argmax(dim=1) == y).sum().item()
        scheduler.step()
        record = {'epoch': epoch, 'train_loss': loss_sum/40000, 'train_accuracy': correct/40000,
                  'seconds': time.perf_counter()-started, 'next_lr': optimizer.param_groups[0]['lr']}
        history.append(record)
        write_json(output/'history.json', history)
        trajectory.add('epoch', **record)
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps(record), flush=True)
        if epoch % 10 == 0 or epoch == 120:
            temporary = output/'last.tmp.pt'
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'config': config}, temporary)
            temporary.replace(output/'last.pt')
    model.eval()
    restored = build_auxiliary().to(args.device).eval()
    restored.load_state_dict(torch.load(output/'last.pt', map_location=args.device, weights_only=True)['model_state_dict'])
    with torch.inference_mode():
        clean = images[:128].float()/127.5-1
        np.testing.assert_array_equal(model(clean).cpu().numpy(), restored(clean).cpu().numpy())
    if all(torch.equal(v.cpu(), initial_state[k]) for k, v in model.state_dict().items()):
        raise ValueError('Auxiliary weights did not train.')
    verify_hashes(config['source_sha256'])
    verify_hashes(config['input_sha256'])
    finalize(output, {'epochs': 120, 'train_originals': 40000, 'checkpoint_reload_identical': True,
                      'parameters': sum(p.numel() for p in model.parameters()), 'last_training': history[-1],
                      'validation_or_test_used': False, 'last_checkpoint_sha256': file_sha256(output/'last.pt')}, trajectory)
    print(json.dumps({'auxiliary_completed': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nonlinear-run', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = Path('outputs')/f'reliability-round4-auxiliary-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', stage='auxiliary_classifier')
    try:
        train(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
