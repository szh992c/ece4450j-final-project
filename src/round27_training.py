"""Round 27 clean-training pipeline for M1 (sure_apr) and M1+M3 (sure_apr_fast)."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
from torchvision.datasets import CIFAR10

from scripts.train_ensemble_member import state_digest
from .cinic_confirmation import digest
from .deep_ensemble import gpu_cifar_augmentation, normalize_cifar
from .evaluate_baselines import write_json
from .models import build_classifier
from .round14_data import array_digest, read_json, verify_split
from .round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from .round15_training import predict
from .round27_mechanisms import FriendlyLookSAM, hybrid_mixup_apr_batch
from .sure_training import (RECIPE as BASE_RECIPE, CorrectnessHistory, SAM,
                            build_sure, ranking_loss, update_swa_bn)


VARIANTS = ('sure_apr', 'sure_apr_fast')
ALLOWED_SEEDS = (142, 242, 342, 442, 542)


def variant_recipe(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f'Unknown Round 27 variant: {variant}')
    recipe = dict(BASE_RECIPE)
    recipe['variant'] = variant
    recipe['apr_fraction'] = 0.5
    if variant == 'sure_apr_fast':
        recipe.update(
            crl_weight=0.0,
            head='cosine',
            optimizer_kind='friendly_looksam',
            fsam_beta=0.9,
            fsam_sigma=1.0,
            looksam_period=5,
            looksam_alpha=0.1,
        )
    else:
        recipe.update(
            head='cosine',
            optimizer_kind='sam',
        )
    return recipe


def _hybrid_aux_loss(aux_logits: torch.Tensor, targets: torch.Tensor, meta: dict) -> torch.Tensor:
    """Compute sample-weighted CE loss over the 50/50 RegMixup + Clean-APR auxiliary batch."""
    split = meta['split']
    batch_size = len(targets)
    if split == 0:
        return F.cross_entropy(aux_logits, targets)
    lam = meta['lam']
    mix_logits = aux_logits[:split]
    mix_ce = (lam * F.cross_entropy(mix_logits, targets[:split], reduction='sum')
              + (1.0 - lam) * F.cross_entropy(mix_logits, meta['other_targets'], reduction='sum'))
    apr_ce = F.cross_entropy(aux_logits[split:], targets[split:], reduction='sum')
    return (mix_ce + apr_ce) / float(batch_size)


def sure_apr_loss(model: nn.Module, images: torch.Tensor, targets: torch.Tensor,
                  indices: torch.Tensor, history: CorrectnessHistory,
                  generator: torch.Generator, recipe: dict):
    """M1 loss: CE + 0.5 * Hybrid(RegMixup, Clean-APR) + 0.5 * CRL (exact 2 forwards)."""
    logits = model(images)
    ce = F.cross_entropy(logits, targets)
    aux_images, meta = hybrid_mixup_apr_batch(images, targets, generator=generator,
                                              mixup_beta=recipe['mixup_beta'])
    aux_logits = model(aux_images)
    aux = _hybrid_aux_loss(aux_logits, targets, meta)
    crl = ranking_loss(logits, indices, history)
    total = ce + recipe['mixup_weight'] * aux + recipe['crl_weight'] * crl
    return total, (ce, aux, crl), logits


def sure_apr_fast_loss(model: nn.Module, images: torch.Tensor, targets: torch.Tensor,
                       generator: torch.Generator, recipe: dict):
    """M1+M3 loss: CosineClassifier CE + 0.5 * Hybrid(RegMixup, Clean-APR), saturated CRL removed."""
    logits = model(images)
    ce = F.cross_entropy(logits, targets)
    aux_images, meta = hybrid_mixup_apr_batch(images, targets, generator=generator,
                                              mixup_beta=recipe['mixup_beta'])
    aux_logits = model(aux_images)
    aux = _hybrid_aux_loss(aux_logits, targets, meta)
    zero_crl = torch.zeros((), device=images.device, dtype=ce.dtype)
    total = ce + recipe['mixup_weight'] * aux
    return total, (ce, aux, zero_crl), logits


def train_epoch_round27(model: nn.Module, pixels: torch.Tensor, targets: torch.Tensor,
                        generator: torch.Generator, optimizer: torch.optim.Optimizer,
                        variant: str, recipe: dict, epoch: int,
                        correctness: CorrectnessHistory | None = None,
                        looksam: FriendlyLookSAM | None = None,
                        batch_size: int = 128) -> dict:
    model.train()
    order = torch.randperm(len(pixels), generator=generator, device=pixels.device)
    totals = torch.zeros(5, dtype=torch.float64, device=pixels.device)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    sam = SAM(optimizer, recipe['sam_rho']) if variant == 'sure_apr' else None
    first_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    before_bn = int(first_bn.num_batches_tracked)
    steps = 0
    full_sam_steps = 0
    look_reuse_steps = 0

    for begin in range(0, len(order), batch_size):
        indices = order[begin:begin + batch_size]
        images = gpu_cifar_augmentation(pixels[indices], generator)
        labels = targets[indices]
        optimizer.zero_grad(set_to_none=True)

        if variant == 'sure_apr':
            loss, components, logits = sure_apr_loss(model, images, labels, indices,
                                                     correctness, generator, recipe)
            loss.backward()
            norm = sam.first_step()
            second, _, _ = sure_apr_loss(model, images, labels, indices,
                                         correctness, generator, recipe)
            second.backward()
            sam.second_step()
            accurate = logits.detach().argmax(1) == labels
            correctness.update(indices, accurate)
            full_sam_steps += 1
        else:
            if looksam.is_full_sam_step():
                loss, components, logits = sure_apr_fast_loss(model, images, labels, generator, recipe)
                loss.backward()
                norm = looksam.first_step()
                second, _, _ = sure_apr_fast_loss(model, images, labels, generator, recipe)
                second.backward()
                looksam.second_step()
                full_sam_steps += 1
            else:
                loss, components, logits = sure_apr_fast_loss(model, images, labels, generator, recipe)
                loss.backward()
                norm = looksam.look_step()
                look_reuse_steps += 1
            accurate = logits.detach().argmax(1) == labels

        totals += torch.stack((loss.detach(), *[x.detach() for x in components], norm)).double() * len(indices)
        correct += accurate.sum()
        steps += 1

    if correctness is not None:
        correctness.finish_epoch(epoch)

    bn_updates = int(first_bn.num_batches_tracked) - before_bn
    expected_bn = 4 * full_sam_steps + 2 * look_reuse_steps
    active_orig = sam.original if sam is not None else looksam.original
    if bn_updates != expected_bn or active_orig:
        raise RuntimeError(f'BN update count ({bn_updates} vs {expected_bn}) or SAM restoration failed.')

    values = (totals / len(pixels)).cpu().tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError('Round 27 training produced non-finite loss or gradient norm.')

    return {
        **dict(zip(('loss', 'ce', 'aux_mix_apr', 'crl', 'sam_gradient_norm'), values)),
        'accuracy': int(correct) / len(pixels),
        'samples': len(pixels),
        'steps': steps,
        'full_sam_steps': full_sam_steps,
        'look_reuse_steps': look_reuse_steps,
        'bn_forward_updates': bn_updates,
    }


@torch.inference_mode()
def evaluate_validation(model: nn.Module, pixels: torch.Tensor, labels: torch.Tensor,
                        batch_size: int = 128) -> dict:
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=pixels.device)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    for begin in range(0, len(pixels), batch_size):
        x = normalize_cifar(pixels[begin:begin + batch_size])
        y = labels[begin:begin + batch_size]
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction='sum').double()
        correct += (logits.argmax(1) == y).sum()
    return {
        'loss': float(total_loss.item() / len(pixels)),
        'accuracy': int(correct.item()) / len(pixels),
        'samples': len(pixels),
    }


def _save_resume(path: Path, model, optimizer, cosine, swa, swa_scheduler, generator,
                 correctness, looksam, epoch, history, best, config):
    pending = path.with_name('resume.pending.pt')
    torch.save({
        'model': model.state_dict(),
        'sgd': optimizer.state_dict(),
        'cosine': cosine.state_dict(),
        'swa': swa.state_dict(),
        'swa_scheduler': swa_scheduler.state_dict(),
        'generator': generator.get_state(),
        'correctness': correctness.state_dict() if correctness is not None else None,
        'looksam': looksam.state_dict() if looksam is not None else None,
        'cpu_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all(),
        'python_rng': random.getstate(),
        'numpy_rng': np.random.get_state(),
        'epoch': epoch,
        'history': history,
        'best': best,
        'config': config,
    }, pending)
    pending.replace(path)


def _restore_resume(path: Path, model, optimizer, cosine, swa, swa_scheduler, generator,
                    correctness, looksam, config):
    saved = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    if saved['config'] != config:
        raise ValueError('Resume configuration differs from current Round 27 config.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['sgd'])
    cosine.load_state_dict(saved['cosine'])
    swa.load_state_dict(saved['swa'], strict=True)
    swa_scheduler.load_state_dict(saved['swa_scheduler'])
    if correctness is not None:
        correctness.load_state_dict(saved['correctness'])
    if looksam is not None:
        looksam.load_state_dict(saved['looksam'])
    generator.set_state(saved['generator'].cpu())
    torch.set_rng_state(saved['cpu_rng'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    return saved['epoch'], saved['history'], saved['best']


def build_variant_model(variant: str) -> nn.Module:
    if variant in VARIANTS:
        return build_sure()
    raise ValueError(f'Unknown Round 27 variant: {variant}')


def train_round27(variant: str, seed: int, output: Path, smoke: bool = False,
                  resume: bool = False, stop_after_epoch: int | None = None) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError('Round 27 training requires CUDA.')
    if variant not in VARIANTS:
        raise ValueError(f'Unsupported variant: {variant}')
    if seed not in ALLOWED_SEEDS:
        raise ValueError(f'Seed must be one of {ALLOWED_SEEDS}.')

    output = Path(output)
    if output.exists() and (output / 'summary.json').exists():
        raise FileExistsError(f'Completed run already exists at {output}.')

    group = (seed - 42) // 100
    split_path = SOURCES / 'split-manifest.json'
    split = read_json(split_path)
    partitions = verify_split(split)
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    targets = np.asarray(data.targets, np.int64)
    if (array_digest(data.data) != split['all_training_pixels_sha256']
            or array_digest(targets) != split['all_training_targets_sha256']):
        raise ValueError('CIFAR-10 pixels or labels differ from frozen split manifest.')

    train_ids = np.asarray(partitions['train'], np.int64)
    validation_ids = np.asarray(partitions['validation'], np.int64)
    if (len(train_ids), len(validation_ids)) != (38992, 3901):
        raise ValueError('Unexpected Train/Validation split cardinality.')

    recipe = variant_recipe(variant)
    if smoke:
        train_ids = np.concatenate([train_ids[targets[train_ids] == c][:(103 if c < 4 else 102)] for c in range(10)])
        validation_ids = np.concatenate([validation_ids[targets[validation_ids] == c][:(26 if c < 6 else 25)] for c in range(10)])
        recipe.update(epochs=3, swa_start=1)

    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False

    model = build_variant_model(variant).to(device='cuda', dtype=torch.float32)
    initial_digest = state_digest(model.state_dict())

    if not smoke:
        old = read_json(TRAINING / f'group-{group}/main-{seed}/config.json')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            reference = build_classifier()
        if state_digest(reference.state_dict()) != old['initial_state_sha256']:
            raise ValueError('Same-seed ResNet-18 initialization drifted from Round 14/16.')
        for name, value in reference.state_dict().items():
            if name == 'fc.bias':
                continue
            if not torch.equal(model.state_dict()[name].cpu(), value):
                raise ValueError(f'Backbone/head initialization mismatch at {name}.')
        del reference

    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'],
                                momentum=recipe['momentum'], weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['cosine_T_max'])
    swa = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=recipe['swa_lr'],
                          anneal_epochs=recipe['swa_anneal_epochs'],
                          anneal_strategy=recipe['swa_anneal_strategy'])
    generator = torch.Generator(device='cuda').manual_seed(seed)
    correctness = CorrectnessHistory(len(train_ids), 'cuda') if variant == 'sure_apr' else None
    looksam = (FriendlyLookSAM(optimizer, rho=recipe['sam_rho'], beta=recipe['fsam_beta'],
                               sigma=recipe['fsam_sigma'], period=recipe['looksam_period'],
                               alpha=recipe['looksam_alpha'])
               if variant == 'sure_apr_fast' else None)

    config = {
        'kind': f'round27-{variant}-smoke-v1' if smoke else f'round27-{variant}-trained-v1',
        'variant': variant,
        'group': group,
        'seed': seed,
        'architecture': 'CIFAR-ResNet-18',
        'recipe': recipe,
        'split_sha256': digest(split_path),
        'train_samples': len(train_ids),
        'validation_samples': len(validation_ids),
        'train_ids_sha256': array_digest(train_ids),
        'validation_ids_sha256': array_digest(validation_ids),
        'initial_state_sha256': initial_digest,
        'checkpoint_selection': 'earliest highest clean Validation accuracy; online<=swa_start, SWA afterwards',
        'clean_training_only': True,
        'test_data_used': False,
        'gpu': torch.cuda.get_device_name(),
    }

    if resume:
        if not (output / 'resume.pt').exists():
            raise FileNotFoundError(f'Cannot resume without {output / "resume.pt"}')
    else:
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite existing directory without --resume: {output}')
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        np.savez_compressed(output / 'training-ids.npz', train=train_ids, validation=validation_ids,
                            train_targets=targets[train_ids], validation_targets=targets[validation_ids])

    train_pixels = torch.as_tensor(np.ascontiguousarray(data.data[train_ids].transpose(0, 3, 1, 2)), device='cuda')
    val_pixels = torch.as_tensor(np.ascontiguousarray(data.data[validation_ids].transpose(0, 3, 1, 2)), device='cuda')
    train_labels = torch.as_tensor(targets[train_ids], device='cuda')
    val_labels = torch.as_tensor(targets[validation_ids], device='cuda')

    if resume:
        finished, history, best = _restore_resume(
            output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler,
            generator, correctness, looksam, config,
        )
        first = finished + 1
        if best is not None:
            torch.save(best, output / 'best.pt')
    else:
        first, history, best = 1, [], None

    print(json.dumps({'event': 'round27_train_started', 'variant': variant, 'seed': seed,
                      'first_epoch': first, 'epochs': recipe['epochs']}), flush=True)
    torch.cuda.reset_peak_memory_stats()

    with WakeGuard():
        for epoch in range(first, recipe['epochs'] + 1):
            t0 = time.perf_counter()
            lr = optimizer.param_groups[0]['lr']
            train_stats = train_epoch_round27(
                model, train_pixels, train_labels, generator, optimizer,
                variant=variant, recipe=recipe, epoch=epoch,
                correctness=correctness, looksam=looksam,
                batch_size=recipe['batch_size'],
            )
            bn_pass = None
            if epoch > recipe['swa_start']:
                swa.update_parameters(model)
                swa_scheduler.step()
                bn_pass = update_swa_bn(swa, train_pixels, generator, batch_size=recipe['batch_size'])
                candidate, model_type = swa.module, 'SWA'
            else:
                cosine.step()
                candidate, model_type = model, 'online'

            val_stats = evaluate_validation(candidate, val_pixels, val_labels, batch_size=128)
            record = {
                'epoch': epoch,
                'lr': lr,
                'train': train_stats,
                'validation': val_stats,
                'validation_model': model_type,
                'swa_n_averaged': int(swa.n_averaged),
                'swa_bn': bn_pass,
                'seconds': time.perf_counter() - t0,
            }
            history.append(record)
            if best is None or val_stats['accuracy'] > best['validation']['accuracy']:
                best = {
                    'model_state_dict': {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()},
                    'epoch': epoch,
                    'validation': val_stats,
                    'model_type': model_type,
                    'swa_n_averaged': int(swa.n_averaged),
                    'config': config,
                }
                torch.save(best, output / 'best.pt')
            write_json(output / 'history.json', history)
            if epoch % 10 == 0 or epoch == recipe['epochs'] or stop_after_epoch == epoch:
                _save_resume(output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler,
                             generator, correctness, looksam, epoch, history, best, config)
            if epoch % 10 == 0 or epoch <= 3 or epoch == recipe['epochs']:
                print(json.dumps({
                    'variant': variant, 'seed': seed, 'epoch': epoch,
                    'train_acc': round(train_stats['accuracy'], 4),
                    'val_acc': round(val_stats['accuracy'], 4),
                    'val_model': model_type, 'sec': round(record['seconds'], 2),
                }), flush=True)
            if stop_after_epoch == epoch and epoch < recipe['epochs']:
                return {'complete': False, 'epoch': epoch}

    # Final reload verification
    selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    restored = build_variant_model(variant).to('cuda')
    restored.load_state_dict(selected['model_state_dict'], strict=True)
    replay = evaluate_validation(restored, val_pixels, val_labels, batch_size=128)
    expected_epoch = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
    if (selected['epoch'] != expected_epoch
            or abs(replay['accuracy'] - selected['validation']['accuracy']) > 1e-12
            or abs(replay['loss'] - selected['validation']['loss']) > 1e-7):
        raise RuntimeError('Earliest-best checkpoint selection or reload verification failed.')

    val_logits, _ = predict(restored, val_pixels.cpu().numpy(), batch_size=128, pooled=False)
    np.savez_compressed(output / 'validation-logits.npz', ids=validation_ids,
                        targets=targets[validation_ids], logits=val_logits)

    summary = {
        'kind': config['kind'],
        'variant': variant,
        'seed': seed,
        'group': group,
        'epochs': recipe['epochs'],
        'train_samples': len(train_ids),
        'validation_samples': len(validation_ids),
        'selected_epoch': selected['epoch'],
        'selected_model': selected['model_type'],
        'checkpoint_sha256': digest(output / 'best.pt'),
        'validation': replay,
        'checkpoint_reload_verified': True,
        'earliest_best_verified': True,
        'training_seconds': float(sum(r['seconds'] for r in history)),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
        'total_full_sam_steps': sum(r['train']['full_sam_steps'] for r in history),
        'total_look_reuse_steps': sum(r['train']['look_reuse_steps'] for r in history),
        'clean_training_only': True,
        'test_data_used': False,
    }
    write_json(output / 'summary.json', summary)
    return summary
