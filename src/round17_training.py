"""Grouped data selection, validation-only checkpoints and fixed SURE extensions."""

import json
import random
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, SWALR
from torchvision.datasets import CIFAR10

from scripts.train_ensemble_member import run_batches, state_digest
from .cinic_confirmation import digest
from .deep_ensemble import gpu_cifar_augmentation
from .evaluate_baselines import write_json
from .models import build_classifier
from .round14_data import array_digest, read_json, verify_split
from .round14_pipeline import check_source_files
from .round15_training import predict
from .round17_execution import ROOT, DOCS, SOURCES, TRAINING, bindings, bounded, start, complete, completed, WakeGuard, save_npz
from .sure_training import AUTHOR_COMMIT, build_sure, CorrectnessHistory
from .sure_extensions import (VARIANTS, PERTURBATIONS, STREAM_NAMES, RandomStreams, phase_recipe,
                              perturb_views, train_epoch, update_swa_bn, save_resume, restore_resume)
from .sure_extensions import ROUND22_VARIANTS, ROUND26_VARIANTS


SUBSET_SEED = 20261193
VALIDATION_VIEW_SEED = 20261196
SEEDS = (142, 242)


def grouped_subset(ids, targets, groups, size, seed=SUBSET_SEED):
    """Visit one fixed random per-class group order and keep complete groups."""
    ids = np.asarray(ids, np.int64)
    if size == len(ids):
        return ids.copy()
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(10):
        members = {}
        for original_id in ids[targets[ids] == label]:
            members.setdefault(int(groups[original_id]), []).append(int(original_id))
        budget = size // 10 + int(label < size % 10)
        for group in rng.permutation(sorted(members)):
            values = members[int(group)]
            if len(values) <= budget:
                selected.extend(values)
                budget -= len(values)
            if budget == 0:
                break
        if budget:
            raise ValueError('The declared class budget cannot be reached with complete near-duplicate groups.')
    result = np.asarray(sorted(selected), np.int64)
    selected_groups = set(groups[result].tolist())
    expected = ids[np.isin(groups[ids], list(selected_groups))]
    if len(result) != size or not np.array_equal(result, np.sort(expected)):
        raise ValueError('The training subset split a near-duplicate group or changed its sample budget.')
    return result


def training_data(phase, samples):
    check_source_files(SOURCES, ['split-manifest.json', 'cifar-origins.npz'])
    split = read_json(SOURCES / 'split-manifest.json')
    partitions = verify_split(split)
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    targets = np.asarray(data.targets, np.int64)
    if (array_digest(data.data) != split['all_training_pixels_sha256']
            or array_digest(targets) != split['all_training_targets_sha256']):
        raise ValueError('Actual CIFAR training pixels or labels differ from the frozen grouped split.')
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as archive:
        groups = archive['groups'][:len(targets)].copy()
        np.testing.assert_array_equal(archive['targets'][:len(targets)], targets)
    train_ids = np.asarray(partitions['train'], np.int64)
    validation_ids = np.asarray(partitions['validation'], np.int64)
    if (len(train_ids), len(validation_ids)) != (38992, 3901):
        raise ValueError('The round14 Train/Validation split cardinality changed.')
    if phase == 'smoke':
        train_ids = grouped_subset(train_ids, targets, groups, 1024)
        validation_ids = grouped_subset(validation_ids, targets, groups, 256, seed=SUBSET_SEED + 1)
    elif phase != 'full':
        if samples not in (8000, 12000):
            raise ValueError('The pilot matrix uses exactly 12000 or 8000 Train images.')
        train_ids = grouped_subset(train_ids, targets, groups, samples)
    if set(groups[train_ids].tolist()) & set(groups[validation_ids].tolist()):
        raise ValueError('A near-duplicate group crosses the current Train/Validation boundary.')
    return data, targets, groups, train_ids, validation_ids


def training_sources():
    return [ROOT / name for name in (
        'src/sure_extensions.py', 'src/sure_round22.py', 'src/sure_round26.py', 'src/round17_training.py', 'src/round17_execution.py',
        'src/sure_training.py', 'src/models.py', 'src/deep_ensemble.py', 'src/round14_data.py',
        'src/round14_pipeline.py', 'src/round15_training.py', 'src/round15_execution.py',
        'src/experiment_utils.py', 'scripts/train_ensemble_member.py', 'scripts/train_sure_round17.py',
        'docs/experiments/round17/plan.md')]


def configure_gpu(seed):
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def preview_inputs(output, pixels, labels, train_ids, streams):
    saved = streams.state_dict()
    weak = gpu_cifar_augmentation(pixels[:32], streams.torch['weak'])
    augmented, metadata = perturb_views(weak, streams.torch['perturbation'])
    save_npz(output / 'input-preview.npz',
             {'ids': train_ids[:32], 'targets': labels[:32].cpu().numpy(), 'original': pixels[:32].cpu().numpy(),
              'weak': weak.cpu().numpy(), 'augmented': augmented.cpu().numpy(),
              **{name: value.cpu().numpy() for name, value in metadata.items()}},
             {'input_range': [-1., 1.], 'preview_stream_state_restored': True})
    streams.load_state_dict(saved)


def train(args):
    if not torch.cuda.is_available() or args.seed not in SEEDS:
        raise ValueError('Round17 requires CUDA and one of the two declared development seeds.')
    if args.variant not in ROUND26_VARIANTS or (args.phase == 'full' and args.variant not in ('ce', 'combined')):
        raise ValueError('Variant is outside the approved phase-specific experiment matrix.')
    output = bounded(args.output)
    recipe = phase_recipe(args.phase)
    if getattr(args, 'round22_diagnostics', False):
        recipe['round22_diagnostics'] = True
    data, targets, groups, train_ids, validation_ids = training_data(args.phase, args.samples)
    configure_gpu(args.seed)
    model = build_sure().to(device='cuda', dtype=torch.float32)
    initial_sha = state_digest(model.state_dict())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        reference = build_classifier()
    old = read_json(TRAINING / f'group-{(args.seed - 42) // 100}/main-{args.seed}/config.json')
    if state_digest(reference.state_dict()) != old['initial_state_sha256']:
        raise ValueError('Same-seed ordinary baseline initialization no longer matches ResNet-18.')
    for name, tensor in reference.state_dict().items():
        if name != 'fc.bias' and not torch.equal(tensor, model.state_dict()[name].cpu()):
            raise ValueError(f'The SURE extension changed the same-seed initialization for {name}.')
    del reference
    streams = RandomStreams(args.seed, 'cuda')
    correctness = CorrectnessHistory(len(train_ids), 'cuda')
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'],
                                weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['cosine_T_max'])
    swa = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=recipe['swa_lr'], anneal_epochs=recipe['swa_anneal_epochs'],
                          anneal_strategy=recipe['swa_anneal_strategy'])
    config = {
        'kind': f'round17-{args.phase}-trained-v1', 'phase': args.phase, 'variant': args.variant, 'seed': args.seed,
        'architecture': 'CIFAR-ResNet-18', 'output_classes': 10, 'recipe': recipe,
        'extension': ROUND26_VARIANTS[args.variant], 'author_commit': AUTHOR_COMMIT,
        'split_sha256': digest(SOURCES / 'split-manifest.json'), 'subset_seed': SUBSET_SEED,
        'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
        'train_ids_sha256': array_digest(train_ids), 'validation_ids_sha256': array_digest(validation_ids),
        'train_targets_sha256': array_digest(targets[train_ids]), 'validation_targets_sha256': array_digest(targets[validation_ids]),
        'train_groups_sha256': array_digest(groups[train_ids]), 'validation_groups_sha256': array_digest(groups[validation_ids]),
        'initial_state_sha256': initial_sha, 'source_sha256': bindings(training_sources()),
        'checkpoint_selection': 'earliest highest clean Validation accuracy; online through swa_start, SWA thereafter',
        'normalization': {'mean': [.5] * 3, 'std': [.5] * 3, 'range': [-1., 1.]},
        'weak_augmentation': {'padding': 4, 'crop': 32, 'flip_probability': .5},
        'perturbations': PERTURBATIONS, 'independent_rng_streams': list(STREAM_NAMES) + ['mixup_beta'],
        'mixup_resampled_at_second_sam_step': True, 'pair_correctness_frozen_from_first_sam_step': True,
        'shared_weak_and_augmented_images_across_sam_steps': True, 'correctness_updates_per_batch': 1,
        'sam_bn_forwards_per_batch': 6 if ROUND26_VARIANTS[args.variant]['augmented_forward'] else 4,
        'swa_bn_data': 'retained Train weak augmentation exclusively', 'drop_last': False,
        'precision': 'float32', 'autocast': False, 'cudnn_deterministic': True,
        'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
        'external_pretraining': False, 'test_data_used': False, 'fit_data_used': False,
        'gpu': torch.cuda.get_device_name(), 'versions': {'torch': str(torch.__version__), 'numpy': str(np.__version__)},
    }
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config, resume=args.resume)
    if not args.resume:
        save_npz(output / 'training-ids.npz',
                 {'train': train_ids, 'validation': validation_ids, 'train_targets': targets[train_ids],
                  'validation_targets': targets[validation_ids], 'train_groups': groups[train_ids],
                  'validation_groups': groups[validation_ids]}, {'split_sha256': config['split_sha256']})
    pixels = [torch.as_tensor(np.ascontiguousarray(data.data[ids].transpose(0, 3, 1, 2)), device='cuda')
              for ids in (train_ids, validation_ids)]
    labels = [torch.as_tensor(targets[ids], device='cuda') for ids in (train_ids, validation_ids)]
    if args.resume:
        finished, history, best = restore_resume(output / 'resume.pt', model, optimizer, cosine, swa,
                                                 swa_scheduler, streams, correctness, config)
        first = finished + 1
        if (output / 'history.json').exists():
            observed = read_json(output / 'history.json')
            if len(observed) > len(history):
                write_json(output / f'history-before-recovery-{trajectory.sequence + 1}.json', observed)
        if best is not None:
            torch.save(best, output / 'best.pt')
        trajectory.add('resumed', completed_epoch=finished)
    else:
        first, history, best = 1, [], None
        preview_inputs(output, pixels[0], labels[0], train_ids, streams)
        trajectory.add('started', seed=args.seed, variant=args.variant, phase=args.phase)
    print(json.dumps({'event': 'round17_training_started', 'seed': args.seed, 'variant': args.variant,
                      'phase': args.phase, 'train': len(train_ids), 'validation': len(validation_ids),
                      'first_epoch': first, 'recipe': recipe}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    with WakeGuard():
        try:
            for epoch in range(first, recipe['epochs'] + 1):
                begin = time.perf_counter()
                lr = optimizer.param_groups[0]['lr']
                training = train_epoch(model, pixels[0], labels[0], streams, optimizer, correctness,
                                       epoch, recipe, args.variant)
                training_seconds = time.perf_counter() - begin
                bn_pass = None
                bn_begin = time.perf_counter()
                if epoch > recipe['swa_start']:
                    swa.update_parameters(model)
                    swa_scheduler.step()
                    bn_pass = update_swa_bn(swa, pixels[0], streams, recipe['batch_size'])
                    candidate, model_type = swa.module, 'SWA'
                else:
                    cosine.step()
                    candidate, model_type = model, 'online'
                bn_seconds = time.perf_counter() - bn_begin
                validation_begin = time.perf_counter()
                validation = run_batches(candidate, pixels[1], labels[1], recipe['batch_size'], streams.torch['order'])
                validation_seconds = time.perf_counter() - validation_begin
                record = {'epoch': epoch, 'lr': lr, 'next_lr': optimizer.param_groups[0]['lr'],
                          'train': training, 'validation': validation, 'validation_model': model_type,
                          'swa_n_averaged': int(swa.n_averaged), 'swa_bn': bn_pass,
                          'training_seconds': training_seconds, 'swa_bn_seconds': bn_seconds,
                          'validation_seconds': validation_seconds, 'seconds': time.perf_counter() - begin,
                          'rng_after_epoch': streams.digests()}
                history.append(record)
                if best is None or validation['accuracy'] > best['validation']['accuracy']:
                    best = {'model_state_dict': {name: value.detach().cpu().clone() for name, value in candidate.state_dict().items()},
                            'epoch': epoch, 'validation': validation, 'model_type': model_type,
                            'swa_n_averaged': int(swa.n_averaged), 'config': config}
                    torch.save(best, output / 'best.pt')
                write_json(output / 'history.json', history)
                trajectory.add('epoch', **record)
                if epoch % 5 == 0 or epoch == recipe['epochs'] or args.stop_after_epoch == epoch:
                    save_resume(output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler, streams,
                                correctness, epoch, history, best, config)
                print(json.dumps({'seed': args.seed, 'variant': args.variant, 'phase': args.phase, **record}), flush=True)
                if args.stop_after_epoch == epoch and epoch < recipe['epochs']:
                    trajectory.add('intentional_recovery_boundary', epoch=epoch, formal_result=False)
                    return {'complete': False, 'epoch': epoch}
            torch.save({'model_state_dict': model.state_dict(), 'epoch': recipe['epochs'], 'config': config}, output / 'last-online.pt')
            torch.save({'model_state_dict': swa.state_dict(), 'epoch': recipe['epochs'], 'config': config}, output / 'last-swa.pt')
            save_npz(output / 'correctness-history.npz',
                     {'train_ids': train_ids, 'counts': correctness.counts.cpu().numpy()},
                     {'max_correctness': correctness.max_correctness})
            selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
            restored = build_sure().to('cuda')
            restored.load_state_dict(selected['model_state_dict'], strict=True)
            replay = run_batches(restored, pixels[1], labels[1], recipe['batch_size'], streams.torch['order'])
            earliest = max(range(len(history)), key=lambda index: history[index]['validation']['accuracy']) + 1
            if selected['epoch'] != earliest or replay != selected['validation']:
                raise RuntimeError('Selected checkpoint did not reload with the earliest highest clean Validation accuracy.')
            logits, _ = predict(restored, pixels[1], recipe['batch_size'])
            if int((logits.argmax(1) == targets[validation_ids]).sum()) != round(replay['accuracy'] * len(validation_ids)):
                raise RuntimeError('Saved Validation logits disagree with the reloaded checkpoint accuracy.')
            save_npz(output / 'validation-logits.npz', {'ids': validation_ids, 'targets': targets[validation_ids], 'logits': logits},
                     {'checkpoint_sha256': digest(output / 'best.pt'), 'cudnn_allow_tf32': True})
            summary = {
                'kind': config['kind'], 'phase': args.phase, 'variant': args.variant, 'seed': args.seed,
                'epochs': recipe['epochs'], 'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
                'selected_epoch': selected['epoch'], 'selected_model': selected['model_type'],
                'selected_swa_n_averaged': selected['swa_n_averaged'], 'final_swa_n_averaged': int(swa.n_averaged),
                'checkpoint_sha256': digest(output / 'best.pt'), 'validation': replay,
                'checkpoint_reload_verified': True, 'earliest_best_verified': True,
                'training_seconds': sum(row['seconds'] for row in history),
                'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
                'split_sha256': config['split_sha256'], 'recipe': recipe,
                'swa_bn_only_train_verified': all(row['swa_bn'] is None or row['swa_bn']['samples'] == len(train_ids) for row in history),
                'total_sam_updates': sum(row['train']['sam_steps'] for row in history),
                'external_pretraining': False, 'test_data_used': False, 'fit_data_used': False,
            }
            return complete(output, summary, trajectory)
        except Exception as error:
            trajectory.add('failed', type=type(error).__name__, message=str(error))
            write_json(output / f'failure-{trajectory.sequence}.json',
                       {'type': type(error).__name__, 'message': str(error), 'completed_epochs': len(history),
                        'resume_available': (output / 'resume.pt').exists()})
            raise
