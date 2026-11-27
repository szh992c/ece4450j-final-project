"""Run the fixed SURE recipe with validation-only selection and full recovery."""

import json
import random
import time

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from torch.optim.swa_utils import AveragedModel, SWALR

from scripts.train_ensemble_member import run_batches, state_digest
from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .models import build_classifier
from .round14_data import array_digest, read_json, verify_split
from .round16_execution import (ROOT, BASE, DOCS, SOURCES, TRAINING, bounded, bindings,
                                start, complete, completed, WakeGuard)
from .sure_training import (AUTHOR_COMMIT, RECIPE, build_sure, CorrectnessHistory,
                            train_epoch, update_swa_bn, save_resume, restore_resume)


def training_sources():
    return [ROOT / 'src/sure_training.py', ROOT / 'src/round16_training.py',
            ROOT / 'src/round16_execution.py', ROOT / 'scripts/train_sure_round16.py',
            ROOT / 'src/models.py', ROOT / 'src/deep_ensemble.py', ROOT / 'src/round14_data.py',
            ROOT / 'src/round15_execution.py', ROOT / 'src/experiment_utils.py',
            ROOT / 'scripts/train_ensemble_member.py', DOCS / 'plan.md']


def train(args):
    if not torch.cuda.is_available() or args.seed not in (142, 242, 342, 442, 542):
        raise ValueError('SURE requires CUDA and a predeclared main-model seed.')
    output = bounded(args.output)
    group = (args.seed - 42) // 100
    split_path = SOURCES / 'split-manifest.json'
    split = read_json(split_path)
    partitions = verify_split(split)
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    targets = np.asarray(data.targets, np.int64)
    if (array_digest(data.data) != split['all_training_pixels_sha256']
            or array_digest(targets) != split['all_training_targets_sha256']):
        raise ValueError('Actual training pixels or true labels differ from the frozen grouped split.')
    train_ids, validation_ids = [np.asarray(partitions[name], np.int64) for name in ('train', 'validation')]
    if (len(train_ids), len(validation_ids)) != (38992, 3901):
        raise ValueError('SURE must reuse the fixed Train and Validation cardinality.')
    recipe = dict(RECIPE)
    if args.smoke:
        train_ids = np.concatenate([train_ids[targets[train_ids] == c][:(103 if c < 4 else 102)] for c in range(10)])
        validation_ids = np.concatenate([validation_ids[targets[validation_ids] == c][:(26 if c < 6 else 25)] for c in range(10)])
        recipe.update(epochs=3, swa_start=1)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_sure().to(device='cuda', dtype=torch.float32)
    initial_digest = state_digest(model.state_dict())
    if not args.smoke:
        old = read_json(TRAINING / f'group-{group}/main-{args.seed}/config.json')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            reference = build_classifier()
        reference_sha = state_digest(reference.state_dict())
        if reference_sha != old['initial_state_sha256']:
            raise ValueError('Ordinary same-seed baseline initialization differs from current ResNet-18.')
        for name, value in reference.state_dict().items():
            if name != 'fc.bias' and not torch.equal(model.state_dict()[name].cpu(), value):
                raise ValueError(f'SURE did not preserve the same-seed backbone/head initialization: {name}')
        del reference
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'], weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['cosine_T_max'])
    swa = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=recipe['swa_lr'], anneal_epochs=recipe['swa_anneal_epochs'],
                          anneal_strategy=recipe['swa_anneal_strategy'])
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    correctness = CorrectnessHistory(len(train_ids), 'cuda')
    config = {'kind': 'round16-sure-smoke-v1' if args.smoke else 'round16-sure-trained-v1',
              'group': group, 'seed': args.seed, 'architecture': 'CIFAR-ResNet-18', 'output_classes': 10,
              'recipe': recipe, 'author_commit': AUTHOR_COMMIT, 'split_sha256': digest(split_path),
              'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
              'train_ids_sha256': array_digest(train_ids), 'validation_ids_sha256': array_digest(validation_ids),
              'train_targets_sha256': array_digest(targets[train_ids]),
              'validation_targets_sha256': array_digest(targets[validation_ids]),
              'initial_state_sha256': initial_digest, 'source_sha256': bindings(training_sources()),
              'checkpoint_selection': 'earliest highest clean Validation accuracy; online<=swa_start, SWA afterwards',
              'normalization': {'mean': [.5] * 3, 'std': [.5] * 3, 'range': [-1., 1.]},
              'augmentation': {'padding': 4, 'crop': 32, 'flip_probability': .5, 'implementation': 'GPU uint8'},
              'drop_last': False, 'swa_bn_data': 'retained augmented Train exclusively',
              'sam_bn': 'all four original/mixed forwards update online BN; no BN freezing',
              'mixup_resampled_at_second_sam_step': True, 'unused_author_mixup_draw_removed': True,
              'precision': 'float32', 'autocast': False, 'cudnn_deterministic': True,
              'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
              'external_pretraining': False, 'test_data_used': False, 'fit_data_used': False,
              'gpu': torch.cuda.get_device_name(), 'versions': {'torch': str(torch.__version__), 'numpy': str(np.__version__)}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config, resume=args.resume)
    if not args.resume:
        np.savez_compressed(output / 'training-ids.npz', train=train_ids, validation=validation_ids,
                            train_targets=targets[train_ids], validation_targets=targets[validation_ids])
    pixels, labels = [torch.as_tensor(np.ascontiguousarray(data.data[ids].transpose(0, 3, 1, 2)), device='cuda')
                       for ids in (train_ids, validation_ids)], [torch.as_tensor(targets[ids], device='cuda') for ids in (train_ids, validation_ids)]
    if args.resume:
        finished, history, best = restore_resume(output / 'resume.pt', model, optimizer, cosine, swa,
                                                 swa_scheduler, generator, correctness, config)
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
        trajectory.add('started', config=config)
    print(json.dumps({'event': 'sure_training_started', 'seed': args.seed, 'train': len(train_ids),
                      'validation': len(validation_ids), 'first_epoch': first, 'recipe': recipe}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    with WakeGuard():
        try:
            for epoch in range(first, recipe['epochs'] + 1):
                begin = time.perf_counter()
                lr = optimizer.param_groups[0]['lr']
                training = train_epoch(model, pixels[0], labels[0], generator, optimizer, correctness, epoch)
                bn_pass = None
                if epoch > recipe['swa_start']:
                    swa.update_parameters(model)
                    swa_scheduler.step()
                    bn_pass = update_swa_bn(swa, pixels[0], generator)
                    candidate, model_type = swa.module, 'SWA'
                else:
                    cosine.step()
                    candidate, model_type = model, 'online'
                validation = run_batches(candidate, pixels[1], labels[1], 128, generator)
                record = {'epoch': epoch, 'lr': lr, 'next_lr': optimizer.param_groups[0]['lr'],
                          'train': training, 'validation': validation, 'validation_model': model_type,
                          'swa_n_averaged': int(swa.n_averaged), 'swa_bn': bn_pass,
                          'seconds': time.perf_counter() - begin}
                history.append(record)
                if best is None or validation['accuracy'] > best['validation']['accuracy']:
                    best = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()},
                            'epoch': epoch, 'validation': validation, 'model_type': model_type,
                            'swa_n_averaged': int(swa.n_averaged), 'config': config}
                    torch.save(best, output / 'best.pt')
                write_json(output / 'history.json', history)
                trajectory.add('epoch', **record)
                if epoch % 10 == 0 or epoch == recipe['epochs'] or args.stop_after_epoch == epoch:
                    save_resume(output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler, generator,
                                correctness, epoch, history, best, config)
                print(json.dumps({'seed': args.seed, **record}), flush=True)
                if args.stop_after_epoch == epoch and epoch < recipe['epochs']:
                    trajectory.add('intentional_recovery_boundary', epoch=epoch, formal_result=False)
                    return {'complete': False, 'epoch': epoch}
            torch.save({'model_state_dict': model.state_dict(), 'epoch': recipe['epochs'], 'config': config}, output / 'last-online.pt')
            torch.save({'model_state_dict': swa.state_dict(), 'epoch': recipe['epochs'], 'config': config}, output / 'last-swa.pt')
            np.savez_compressed(output / 'correctness-history.npz', train_ids=train_ids,
                                counts=correctness.counts.cpu().numpy(), max_correctness=correctness.max_correctness)
            selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
            restored = build_sure().to('cuda')
            restored.load_state_dict(selected['model_state_dict'], strict=True)
            replay = run_batches(restored, pixels[1], labels[1], 128, generator)
            expected = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
            if selected['epoch'] != expected or replay != selected['validation']:
                raise RuntimeError('SURE earliest-best selection or actual Validation weight reload failed.')
            from .round15_training import predict
            z, _ = predict(restored, pixels[1])
            np.savez_compressed(output / 'validation-logits.npz', ids=validation_ids, targets=targets[validation_ids], logits=z)
            summary = {'kind': config['kind'], 'seed': args.seed, 'group': group, 'epochs': recipe['epochs'],
                       'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
                       'selected_epoch': selected['epoch'], 'selected_model': selected['model_type'],
                       'selected_swa_n_averaged': selected['swa_n_averaged'], 'final_swa_n_averaged': int(swa.n_averaged),
                       'checkpoint_sha256': digest(output / 'best.pt'), 'validation': replay,
                       'checkpoint_reload_verified': True, 'earliest_best_verified': True,
                       'training_seconds': sum(r['seconds'] for r in history),
                       'parameter_count': sum(p.numel() for p in model.parameters()),
                       'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
                       'split_sha256': config['split_sha256'], 'recipe': recipe,
                       'swa_bn_only_train_verified': all(r['swa_bn'] is None or r['swa_bn']['samples'] == len(train_ids) for r in history),
                       'total_sam_updates': sum(r['train']['sam_steps'] for r in history),
                       'external_pretraining': False, 'test_data_used': False, 'fit_data_used': False}
            return complete(output, summary, trajectory)
        except Exception as error:
            trajectory.add('failed', type=type(error).__name__, message=str(error))
            write_json(output / f'failure-{trajectory.sequence}.json', {'type': type(error).__name__, 'message': str(error),
                        'completed_epochs': len(history), 'resume_available': (output / 'resume.pt').exists()})
            raise
