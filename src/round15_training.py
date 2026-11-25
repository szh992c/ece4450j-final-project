"""Declared architectures, OOF teachers and weighted-CE training with full RNG recovery."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from scripts.train_ensemble_member import run_batches, state_digest
from scripts.train_pipeline_member_round14 import save_resume, restore_resume
from .auxiliary_classifier import build_auxiliary
from .cinic_confirmation import digest
from .deep_ensemble import gpu_cifar_augmentation, normalize_cifar
from .evaluate_baselines import write_json
from .models import build_classifier
from .round14_data import array_digest, read_json, verify_split
from .round15_data import training_sources
from .round15_execution import ROOT, SOURCES, TRAINING, bindings, start, complete, completed, bounded, WakeGuard


def build(architecture):
    if architecture == 'ResNet-18':
        return build_classifier()
    if architecture == 'CIFAR-ResNet-20':
        return build_auxiliary()
    raise ValueError('The fixed round15 plan allows only ResNet-18 and CIFAR-ResNet-20.')


def weighted_ce(logits, targets, weights):
    if weights.shape != targets.shape or (weights <= 0).any() or not torch.isfinite(weights).all():
        raise ValueError('Loss weights must be positive, finite and aligned with the true classification labels.')
    return (weights * torch.nn.functional.cross_entropy(logits, targets, reduction='none')).mean()


def weighted_batches(model, pixels, targets, weights, batch_size, generator, optimizer):
    model.train()
    indices = torch.randperm(len(pixels), generator=generator, device=pixels.device)
    total_loss = torch.zeros((), dtype=torch.float64, device=pixels.device)
    plain_loss = torch.zeros_like(total_loss)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        images = gpu_cifar_augmentation(pixels[batch], generator)
        labels = targets[batch]
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        per_sample = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
        loss = (per_sample * weights[batch]).mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.detach().double() * len(batch)
        plain_loss += per_sample.detach().double().sum()
        correct += (logits.argmax(1) == labels).sum()
    result = {'loss': float(total_loss / len(indices)), 'unweighted_ce': float(plain_loss / len(indices)),
              'accuracy': int(correct.item()) / len(indices), 'samples': len(indices)}
    if not np.isfinite(result['loss']):
        raise FloatingPointError('Weighted classification training produced a nonfinite loss.')
    return result


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Round15 uses the approved CUDA augmentation and float32 training recipe.')
    role = args.role
    architecture = 'CIFAR-ResNet-20' if role == 'light' else 'ResNet-18'
    expected_seed = 10000 * args.group + 100 * args.fold + 42 if role == 'teacher' else 100 * args.group + 43
    if args.seed != expected_seed or (role == 'teacher' and args.fold not in (1, 2, 3)):
        raise ValueError('Training architecture/seed/teacher fold must match the declared member role.')
    output = bounded(args.output)
    split_path = SOURCES / 'split-manifest.json'
    split = read_json(split_path)
    partitions = verify_split(split)
    preparation = Path(args.preparation).resolve()
    completed(preparation)
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    targets = np.asarray(data.targets, np.int64)
    if (array_digest(data.data) != split['all_training_pixels_sha256']
            or array_digest(targets) != split['all_training_targets_sha256']):
        raise ValueError('CIFAR original pixels or true labels differ from the approved grouped source.')
    train_ids = np.asarray(partitions['train'], np.int64)
    validation_ids = np.asarray(partitions['validation'], np.int64)
    excluded_fold_ids = np.empty(0, np.int64)
    if role == 'teacher':
        with np.load(preparation / 'train-folds.npz', allow_pickle=False) as saved:
            if not np.array_equal(saved['ids'], train_ids):
                raise ValueError('Teacher fold manifest does not cover the entire retained Train.')
            kept = saved['folds'] != args.fold
            train_ids, excluded_fold_ids = saved['ids'][kept], saved['ids'][~kept]
            if set(map(int, saved['groups'][kept])) & set(map(int, saved['groups'][~kept])):
                raise ValueError('OOF teacher has seen a predicted original or its near-duplicate group.')
        validation_ids = np.empty(0, np.int64)
    weights = np.ones(len(train_ids), np.float32)
    weight_sha, teacher_sources = None, {}
    if role == 'weighted':
        from .round15_execution import load_npz
        if args.weights is None:
            raise ValueError('The hard-sample auxiliary requires verified OOF difficulty weights.')
        weight_arrays, weight_meta = load_npz(args.weights)
        if (not np.array_equal(weight_arrays['ids'], train_ids)
                or not np.array_equal(weight_arrays['targets'], targets[train_ids])
                or weight_meta['group'] != args.group or not weight_meta['out_of_fold_verified']
                or weight_meta['split_sha256'] != digest(split_path)):
            raise ValueError('Weighted auxiliary training IDs/classes/OOF teacher provenance changed.')
        weights = weight_arrays['weights']
        weight_sha = digest(args.weights)
        teacher_sources = weight_meta['teacher_checkpoints_sha256']
    if args.smoke:
        subset = np.concatenate([np.flatnonzero(targets[train_ids] == c)[:32] for c in range(10)])
        train_ids, weights = train_ids[subset], weights[subset]
        if len(validation_ids):
            validation_ids = np.concatenate([validation_ids[targets[validation_ids] == c][:8] for c in range(10)])
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build(architecture).to(device='cuda', dtype=torch.float32)
    initial_sha = state_digest(model.state_dict())
    if role == 'weighted':
        old_config = read_json(TRAINING / f'group-{args.group}/aux-A-{args.seed}/config.json')
        if initial_sha != old_config['initial_state_sha256']:
            raise ValueError('Weighted and original auxiliaries must share the declared initialization.')
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    epochs = 2 if args.smoke else 200
    config = {'kind': 'round15-training-smoke-v1' if args.smoke else 'round15-trained-member-v1',
              'group': args.group, 'role': role, 'architecture': architecture, 'seed': args.seed,
              'fold': args.fold if role == 'teacher' else None, 'epochs': epochs, 'batch_size': 128,
              'precision': 'float32', 'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
              'train_ids_sha256': array_digest(train_ids), 'validation_ids_sha256': array_digest(validation_ids),
              'excluded_fold_ids_sha256': array_digest(excluded_fold_ids),
              'split_manifest': str(split_path), 'split_sha256': digest(split_path),
              'fold_manifest': str(preparation / 'partition-manifest.json'),
              'fold_manifest_sha256': digest(preparation / 'partition-manifest.json'),
              'weights_file_sha256': weight_sha, 'sample_weights_sha256': array_digest(weights),
              'teacher_checkpoints_sha256': teacher_sources,
              'checkpoint_selection': 'fixed final epoch; predicted fold never selects checkpoint' if role == 'teacher'
                  else 'highest clean Validation accuracy; earliest epoch on ties',
              'normalization': {'mean': [.5] * 3, 'std': [.5] * 3},
              'augmentation': {'implementation': 'GPU uint8 padding/crop/flip', 'padding': 4, 'crop': 32, 'flip': .5},
              'optimizer': {'name': 'SGD', 'lr': .1, 'momentum': .9, 'weight_decay': .0005},
              'scheduler': {'name': 'CosineAnnealingLR', 'T_max': 200},
              'loss': 'mean(weight*true_label_CE)' if role == 'weighted' else 'true_label_CE',
              'source_sha256': bindings(training_sources()), 'initial_state_sha256': initial_sha,
              'gpu': torch.cuda.get_device_name(), 'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
              'autocast': False, 'cudnn_deterministic': True,
              'versions': {'torch': str(torch.__version__), 'numpy': str(np.__version__)},
              'fit_data_used': False, 'test_data_used': False, 'predicted_fold_used_for_selection': False}
    if (output / 'summary.json').exists():
        return completed(output, config)
    if output.exists() and not args.resume:
        raise FileExistsError('Incomplete training requires explicit same-setting --resume; evidence is retained.')
    trajectory = start(output, config)
    if not args.resume:
        np.savez_compressed(output / 'training-ids.npz', train=train_ids, validation=validation_ids,
                            excluded_fold=excluded_fold_ids, weights=weights)
    train_pixels = torch.tensor(data.data[train_ids].transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device='cuda')
    train_targets = torch.tensor(targets[train_ids], dtype=torch.long, device='cuda')
    tensor_weights = torch.tensor(weights, device='cuda')
    validation_pixels = torch.tensor(data.data[validation_ids].transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device='cuda')
    validation_targets = torch.tensor(targets[validation_ids], dtype=torch.long, device='cuda')
    if args.resume:
        finished, history, best = restore_resume(output / 'resume.pt', model, optimizer, scheduler, generator, config)
        first = finished + 1
        if best is not None:
            torch.save(best, output / 'best.pt')
        trajectory.add('resumed', completed_epoch=finished)
    else:
        first, history, best = 1, [], None
        trajectory.add('started', config=config)
    print(json.dumps({'event': 'training_started', 'group': args.group, 'role': role, 'seed': args.seed,
                      'train_samples': len(train_ids), 'first_epoch': first}), flush=True)
    with WakeGuard():
        try:
            for epoch in range(first, epochs + 1):
                begin = time.perf_counter()
                if role == 'weighted':
                    training = weighted_batches(model, train_pixels, train_targets, tensor_weights, 128, generator, optimizer)
                else:
                    training = run_batches(model, train_pixels, train_targets, 128, generator, optimizer)
                validation = run_batches(model, validation_pixels, validation_targets, 128, generator) if len(validation_ids) else None
                record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'train': training,
                          'validation': validation, 'seconds': time.perf_counter() - begin}
                scheduler.step()
                history.append(record)
                if validation is not None and (best is None or validation['accuracy'] > best['validation']['accuracy']):
                    best = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            'epoch': epoch, 'validation': validation, 'config': config}
                    torch.save(best, output / 'best.pt')
                write_json(output / 'history.json', history)
                trajectory.add('epoch', **record)
                if epoch % 10 == 0 or epoch == epochs or args.stop_after_epoch == epoch:
                    save_resume(output / 'resume.pt', model, optimizer, scheduler, generator, epoch, history, best, config)
                print(json.dumps({'group': args.group, 'role': role, 'seed': args.seed, **record}), flush=True)
                if args.stop_after_epoch == epoch and epoch < epochs:
                    trajectory.add('intentional_recovery_checkpoint', epoch=epoch, formal_result=False)
                    return {'complete': False, 'epoch': epoch}
            last = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'epoch': epochs, 'config': config}
            torch.save(last, output / 'last.pt')
            selected_name = 'last.pt' if role == 'teacher' else 'best.pt'
            selected = torch.load(output / selected_name, map_location='cpu', weights_only=True)
            restored = build(architecture).to('cuda')
            restored.load_state_dict(selected['model_state_dict'], strict=True)
            replay = run_batches(restored, validation_pixels, validation_targets, 128, generator) if len(validation_ids) else None
            if role != 'teacher':
                expected = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
                if selected['epoch'] != expected or replay != selected['validation']:
                    raise RuntimeError('Auxiliary earliest-best checkpoint or Validation reload failed.')
            elif selected['epoch'] != epochs or not args.smoke and selected['epoch'] != 200:
                raise RuntimeError('OOF teacher must use the fixed final epoch.')
            summary = {'kind': config['kind'], 'group': args.group, 'role': role, 'seed': args.seed,
                       'architecture': architecture, 'fold': config['fold'], 'epochs': epochs,
                       'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
                       'checkpoint_file': selected_name, 'checkpoint_sha256': digest(output / selected_name),
                       'selected_epoch': selected['epoch'], 'validation': replay,
                       'initial_state_sha256': initial_sha, 'checkpoint_reload_verified': True,
                       'earliest_best_verified': role != 'teacher', 'fixed_last_verified': role == 'teacher',
                       'training_seconds': sum(r['seconds'] for r in history),
                       'parameter_count': sum(p.numel() for p in model.parameters()),
                       'split_sha256': config['split_sha256'], 'weights_file_sha256': weight_sha,
                       'test_data_used': False, 'fit_data_used': False,
                       'predicted_fold_used_for_selection': False}
            return complete(output, summary, trajectory)
        except Exception as error:
            trajectory.add('failed', type=type(error).__name__, message=str(error))
            raise


@torch.inference_mode()
def predict(model, pixels, batch_size=128, pooled=False):
    model.eval()
    device = next(model.parameters()).device
    logits, features = [], []
    for begin in range(0, len(pixels), batch_size):
        x = torch.as_tensor(pixels[begin:begin + batch_size])
        if x.dtype == torch.uint8:
            x = normalize_cifar(x)
        else:
            x = (x - .5) / .5
        x = x.to(device=device, dtype=torch.float32)
        if pooled:
            h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
            h = model.avgpool(h).flatten(1)
            z = model.fc(h)
            features.append(h.cpu().numpy())
        else:
            z = model(x)
        logits.append(z.cpu().numpy())
    return np.concatenate(logits), np.concatenate(features) if pooled else None
