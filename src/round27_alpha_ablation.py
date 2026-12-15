"""APR alpha-distribution pilot using the frozen Round 27 recipe."""

import copy
import math
import random
import time
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.nn import functional as F

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round14_data import array_digest, read_json, verify_split
from .round15_execution import ROOT, SOURCES
from .round27_ablation import (Streams, atomic_save, augmentation, load_training_data,
    metrics, restore_resume, save_resume, state_hash, validation)
from .sure_training import CorrectnessHistory, RECIPE, SAM, build_sure, ranking_loss


BASE = ROOT / 'outputs/experiments/round27/runs'
BASELINE = BASE / 'apr-ablation-v1-20261212-final/pilot/B/seed-142'
NEW_DISTRIBUTIONS = ('truncated_normal', 'beta_u_shaped')
DISTRIBUTIONS = {
    'uniform': {
        'family': 'Uniform',
        'parameters': {'lower': 0.0, 'upper': 1.0},
        'mean': 0.5,
        'variance': 1.0 / 12.0,
    },
    'truncated_normal': {
        'family': 'TruncatedNormal',
        'parameters': {'mean': 0.5, 'sd': 0.25, 'lower': 0.0, 'upper': 1.0},
        'mean': 0.5,
        'variance': 0.0483588314718702,
    },
    'beta_u_shaped': {
        'family': 'Beta',
        'parameters': {'alpha': 0.5, 'beta': 0.5},
        'mean': 0.5,
        'variance': 0.125,
    },
}
PLAN = 'docs/experiments/round27/apr-alpha-distribution-pilot.md'
SOURCES_BOUND = (
    'src/round27_alpha_ablation.py',
    'scripts/rounds/round27/run_alpha_distribution_ablation.py',
    'src/round27_ablation.py',
    'src/round27_mechanisms.py',
    'src/sure_training.py',
    'src/models.py',
    'src/deep_ensemble.py',
    'src/round14_data.py',
    'src/b3_metrics.py',
    'src/evaluate_baselines.py',
    'src/cinic_confirmation.py',
    PLAN,
)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCES_BOUND}


def runtime_environment():
    return {
        'python': __import__('platform').python_version(),
        'numpy': np.__version__,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'platform': __import__('platform').platform(),
        'cudnn_tf32': True,
        'matmul_tf32': False,
        'cudnn_deterministic': True,
        'cudnn_benchmark': False,
    }


def sample_alpha(shape, distribution, generator, device, dtype):
    """Transform one uniform draw per element into the requested distribution."""
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f'Unknown alpha distribution: {distribution}')
    uniform = torch.rand(shape, generator=generator, device=device, dtype=dtype)
    if distribution == 'uniform':
        return uniform
    clipped = uniform.clamp(1e-7, 1.0 - 1e-7)
    if distribution == 'truncated_normal':
        # N(0.5, 0.25^2) truncated to [0, 1] equals N(0, 1) truncated to [-2, 2].
        cdf_low = 0.5 * (1.0 + math.erf(-2.0 / math.sqrt(2.0)))
        cdf_high = 0.5 * (1.0 + math.erf(2.0 / math.sqrt(2.0)))
        probability = cdf_low + clipped * (cdf_high - cdf_low)
        z = math.sqrt(2.0) * torch.erfinv(
            (2.0 * probability - 1.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        return (0.5 + 0.25 * z).clamp(0.0, 1.0)
    # If U ~ Uniform(0,1), sin(pi*U/2)^2 follows Beta(0.5, 0.5).
    return torch.sin(0.5 * math.pi * clipped).square().clamp(0.0, 1.0)


def apr_with_alpha(images, partner_images, alpha, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    """APR recombination with a caller-supplied alpha and no additional randomness."""
    if images.ndim != 4 or images.shape != partner_images.shape:
        raise ValueError('APR requires aligned nonempty 4D NCHW tensors.')
    channel_mean = images.new_tensor(mean).reshape(1, -1, 1, 1)
    channel_std = images.new_tensor(std).reshape(1, -1, 1, 1)
    source = (images * channel_std + channel_mean).clamp(0.0, 1.0)
    partner = (partner_images * channel_std + channel_mean).clamp(0.0, 1.0)
    freq_source = torch.fft.rfft2(source, norm='ortho')
    freq_partner = torch.fft.rfft2(partner, norm='ortho')
    amp_source = torch.abs(freq_source)
    amp_partner = torch.abs(freq_partner)
    phase_source = freq_source / (amp_source + 1e-8)
    amp_mix = (1.0 - alpha) * amp_source + alpha * amp_partner
    reconstructed = torch.fft.irfft2(
        amp_mix * phase_source, s=source.shape[-2:], norm='ortho')
    return (reconstructed.clamp(0.0, 1.0) - channel_mean) / channel_std


def auxiliary_batch_alpha(images, labels, distribution, streams):
    if not len(images):
        raise ValueError('Empty auxiliary batch.')
    n = len(images)
    m = n // 2
    mix_partner = torch.randperm(n, generator=streams['mix_partner'], device=images.device)
    apr_partner = torch.randperm(n, generator=streams['apr_partner'], device=images.device)
    lam = float(streams.beta.beta(10.0, 10.0))
    mixed = lam * images[:m] + (1.0 - lam) * images[mix_partner[:m]]
    alpha = sample_alpha(
        (n, 1, 1, 1), distribution, streams['alpha'], images.device, images.dtype)
    apr = apr_with_alpha(
        images[m:], images[apr_partner[m:]], alpha[m:])
    return torch.cat((mixed, apr)), {
        'split': m,
        'lam': lam,
        'other_targets': labels[mix_partner[:m]],
        'mix_partner': mix_partner,
        'apr_partner': apr_partner,
        'alpha': alpha,
    }


def auxiliary_loss(logits, labels, meta):
    split, n = meta['split'], len(labels)
    zero = logits.sum() * 0.0
    mix = (
        meta['lam'] * F.cross_entropy(logits[:split], labels[:split], reduction='sum')
        + (1.0 - meta['lam']) * F.cross_entropy(
            logits[:split], meta['other_targets'], reduction='sum')
    ) if split else zero
    apr = F.cross_entropy(logits[split:], labels[split:], reduction='sum') if split < n else zero
    return (mix + apr) / n, torch.stack((mix, apr))


def loss_step_alpha(model, images, labels, indices, correctness, streams, distribution):
    logits = model(images)
    ce = F.cross_entropy(logits, labels)
    auxiliary, meta = auxiliary_batch_alpha(images, labels, distribution, streams)
    aux, branch_sums = auxiliary_loss(model(auxiliary), labels, meta)
    crl = ranking_loss(logits, indices, correctness)
    return ce + 0.5 * aux + 0.5 * crl, torch.stack((ce, aux, crl)), logits, branch_sums, meta['alpha']


def train_epoch_alpha(model, pixels, labels, ids, optimizer, correctness, streams,
                      distribution, epoch, batch_size=128):
    model.train()
    order = torch.randperm(len(pixels), generator=streams['order'])
    device_order = order.to(pixels.device)
    first_bn = next(layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d))
    before_bn = int(first_bn.num_batches_tracked)
    before_counts = correctness.counts.clone()
    totals = torch.zeros((2, 4), dtype=torch.float64, device=pixels.device)
    branches = torch.zeros((2, 2), dtype=torch.float64, device=pixels.device)
    norms = torch.zeros((), dtype=torch.float64, device=pixels.device)
    alpha_sum = torch.zeros((), dtype=torch.float64, device=pixels.device)
    alpha_sq_sum = torch.zeros((), dtype=torch.float64, device=pixels.device)
    alpha_min = torch.tensor(float('inf'), dtype=torch.float64, device=pixels.device)
    alpha_max = torch.tensor(float('-inf'), dtype=torch.float64, device=pixels.device)
    alpha_count = 0
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    parameters = []
    sam = SAM(optimizer, 0.05)
    steps = 0
    for begin in range(0, len(order), batch_size):
        indices = device_order[begin:begin + batch_size]
        images, draws = augmentation(pixels[indices], streams['augment'])
        parameters.append(draws)
        targets = labels[indices]
        optimizer.zero_grad(set_to_none=True)
        loss, components, logits, sums, alpha = loss_step_alpha(
            model, images, targets, indices, correctness, streams, distribution)
        loss.backward()
        norms += sam.first_step().double() * len(indices)
        second, second_components, _, second_sums, second_alpha = loss_step_alpha(
            model, images, targets, indices, correctness, streams, distribution)
        second.backward()
        sam.second_step()
        for value in (alpha.detach().double(), second_alpha.detach().double()):
            alpha_sum += value.sum()
            alpha_sq_sum += value.square().sum()
            alpha_min = torch.minimum(alpha_min, value.min())
            alpha_max = torch.maximum(alpha_max, value.max())
            alpha_count += value.numel()
        accurate = logits.detach().argmax(1) == targets
        correctness.update(indices, accurate)
        correct += accurate.sum()
        totals[0] += torch.cat((loss.detach().reshape(1), components.detach())).double() * len(indices)
        totals[1] += torch.cat((second.detach().reshape(1), second_components.detach())).double() * len(indices)
        branches += torch.stack((sums.detach(), second_sums.detach())).double()
        steps += 1
    correctness.finish_epoch(epoch)
    updates = int(first_bn.num_batches_tracked) - before_bn
    increment = correctness.counts - before_counts
    if updates != 4 * steps or sam.original or not bool(((increment >= 0) & (increment <= 1)).all()):
        raise RuntimeError('SAM restoration, four-forward BN count or local CRL indexing failed.')
    values, sums = (totals / len(pixels)).cpu().numpy(), branches.cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(sums).all():
        raise FloatingPointError('Nonfinite training loss.')
    sample_count = (len(pixels) - len(pixels) // 2, len(pixels) // 2)
    alpha_mean = float((alpha_sum / alpha_count).detach().cpu())
    alpha_variance = max(0.0, float((alpha_sq_sum / alpha_count).detach().cpu()) - alpha_mean ** 2)
    return {
        'samples': len(pixels),
        'steps': steps,
        'training_forwards': 4 * steps,
        'bn_forward_updates': updates,
        'accuracy': int(correct) / len(pixels),
        'sam_gradient_norm': float(norms / len(pixels)),
        'train_order_sha256': array_digest(np.asarray(ids)[order.numpy()]),
        'augmentation_sha256': array_digest(torch.cat(parameters).cpu().numpy()),
        'alpha': {
            'samples': alpha_count,
            'mean': alpha_mean,
            'variance': alpha_variance,
            'min': float(alpha_min.detach().cpu()),
            'max': float(alpha_max.detach().cpu()),
        },
        'sam_passes': [
            {
                'loss': float(values[pass_index, 0]),
                'ce': float(values[pass_index, 1]),
                'aux': float(values[pass_index, 2]),
                'crl': float(values[pass_index, 3]),
                'branches': {
                    name: {
                        'samples': sample_count[branch_index],
                        'loss_sum': float(sums[pass_index, branch_index]),
                        'loss_mean': (
                            float(sums[pass_index, branch_index] / sample_count[branch_index])
                            if sample_count[branch_index] else None
                        ),
                        'effective_coefficient': (
                            0.5 * sample_count[branch_index] / len(pixels)
                        ),
                    }
                    for branch_index, name in enumerate(('regmixup', 'apr'))
                },
            }
            for pass_index in range(2)
        ],
        'max_correctness': correctness.max_correctness,
    }


def prepare(root):
    root = Path(root).resolve()
    if root.parent != BASE.resolve() or not root.name.startswith('apr-alpha-distribution-v1-'):
        raise ValueError('Use an independent apr-alpha-distribution-v1-* directory under Round 27 runs.')
    if not BASELINE.is_dir():
        raise FileNotFoundError(f'Missing uniform baseline run: {BASELINE}')
    baseline_summary = read_json(BASELINE / 'summary.json')
    baseline_history = read_json(BASELINE / 'history.json')
    data, labels, train, val = load_training_data()
    root.mkdir(exist_ok=False)
    inputs = root / 'inputs'
    inputs.mkdir()
    np.savez_compressed(
        inputs / 'split-labels.npz',
        train=train, validation=val,
        train_targets=labels[train], validation_targets=labels[val])
    noise = np.random.Generator(np.random.PCG64(20261212)).standard_normal(
        (len(val), 32, 32, 3), dtype=np.float32)
    gaussian = np.clip(
        data[val].astype(np.float32) / np.float32(255.0) + np.float32(0.10) * noise,
        0.0, 1.0)
    np.savez_compressed(
        inputs / 'gaussian-validation.npz',
        ids=val, targets=labels[val], pixels=gaussian)
    with np.load(BASELINE.parents[2] / 'inputs/gaussian-validation.npz') as baseline_view:
        if (not np.array_equal(baseline_view['ids'], val) or
                not np.array_equal(baseline_view['targets'], labels[val]) or
                not np.array_equal(baseline_view['pixels'], gaussian)):
            raise ValueError('Generated Gaussian validation view differs from the uniform baseline.')
    hashes = source_hashes()
    environment = runtime_environment()
    protocol = {
        'kind': 'round27-apr-alpha-distribution-v1',
        'created': now(),
        'seed': 142,
        'epochs': 40,
        'cosine_T_max': 200,
        'apr_fraction': 0.5,
        'aux_weight': 0.5,
        'distribution_baseline': 'uniform',
        'new_distributions': list(NEW_DISTRIBUTIONS),
        'distributions': DISTRIBUTIONS,
        'baseline_run': BASELINE.relative_to(ROOT).as_posix(),
        'baseline_summary_sha256': digest(BASELINE / 'summary.json'),
        'baseline_history_sha256': digest(BASELINE / 'history.json'),
        'baseline_initial_state_sha256': baseline_summary['initial_state_sha256'],
        'train_samples': len(train),
        'validation_samples': len(val),
        'selection': 'earliest highest clean Validation correct count; online only',
        'primary_development_metric': 'Gaussian Validation risk@90; descriptive only',
        'official_test_accessed': False,
        'test_data_used': False,
        'source_sha256': hashes,
        'environment': environment,
        'split_sha256': digest(SOURCES / 'split-manifest.json'),
        'train_ids_sha256': array_digest(train),
        'validation_ids_sha256': array_digest(val),
        'train_targets_sha256': array_digest(labels[train]),
        'validation_targets_sha256': array_digest(labels[val]),
        'stream_version': 'round27-apr-stream-v1',
        'stream_seeds': Streams('cpu').seeds,
        'gaussian': {
            'seed': 20261212,
            'generator': 'NumPy PCG64',
            'sigma_pixel_units': 0.10,
            'noise_sha256': array_digest(noise),
            'pixels_sha256': array_digest(gaussian),
        },
        'inputs_sha256': {p.name: digest(p) for p in inputs.iterdir() if p.is_file()},
    }
    write_json(root / 'protocol.json', protocol)
    return protocol


def verify_prepared(root):
    root = Path(root)
    protocol = read_json(root / 'protocol.json')
    if source_hashes() != protocol['source_sha256']:
        raise ValueError('Experiment source changed after preparation.')
    if runtime_environment() != protocol['environment']:
        raise ValueError('Actual Python, NumPy, Torch, CUDA, cuDNN, GPU or platform changed.')
    for name, expected in protocol['inputs_sha256'].items():
        if digest(root / 'inputs' / name) != expected:
            raise ValueError(f'Frozen experiment input changed: {name}')
    return protocol


def train_distribution(root, distribution, stage='pilot', resume=False, stop_after_epoch=None):
    if distribution not in NEW_DISTRIBUTIONS or stage not in ('pilot', 'smoke'):
        raise ValueError('Only approved new distributions and pilot/smoke stages are supported.')
    protocol = verify_prepared(root)
    data, labels, train, val = load_training_data()
    recipe = {**RECIPE, 'epochs': 40}
    if stage == 'smoke':
        train = np.concatenate([
            train[labels[train] == cls][:103 if cls < 4 else 102] for cls in range(10)
        ])
        val = np.concatenate([
            val[labels[val] == cls][:26 if cls < 6 else 25] for cls in range(10)
        ])
        recipe.update(epochs=2)
    if not torch.cuda.is_available():
        raise RuntimeError('The approved experiment requires CUDA FP32.')
    torch.set_num_threads(4)
    random.seed(142)
    np.random.seed(142)
    torch.manual_seed(142)
    torch.cuda.manual_seed_all(142)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_sure().to('cuda')
    streams = Streams('cuda')
    initial = state_hash(model.state_dict())
    if initial != protocol['baseline_initial_state_sha256']:
        raise ValueError('Initial model state differs from the uniform baseline.')
    config = {
        'distribution': distribution,
        'seed': 142,
        'stage': stage,
        'recipe': recipe,
        'apr_fraction': 0.5,
        'aux_weight': 0.5,
        'source_sha256': protocol['source_sha256'],
        'environment': protocol['environment'],
        'protocol_sha256': digest(Path(root) / 'protocol.json'),
        'initial_state_sha256': initial,
        'train_ids_sha256': array_digest(train),
        'validation_ids_sha256': array_digest(val),
        'train_targets_sha256': array_digest(labels[train]),
        'validation_targets_sha256': array_digest(labels[val]),
        'stream_version': protocol['stream_version'],
        'stream_seeds': streams.seeds,
        'test_data_used': False,
    }
    output = Path(root) / stage / distribution / 'seed-142'
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        np.savez_compressed(
            output / 'training-ids.npz',
            train=train, validation=val,
            train_targets=labels[train], validation_targets=labels[val])
    elif (output / 'summary.json').exists():
        raise FileExistsError('Completed runs cannot be resumed or overwritten.')
    train_pixels, val_pixels = [
        torch.as_tensor(np.ascontiguousarray(data[ix].transpose(0, 3, 1, 2)), device='cuda')
        for ix in (train, val)
    ]
    train_labels, val_labels = [
        torch.as_tensor(labels[ix], device='cuda') for ix in (train, val)
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    swa = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=0.05, anneal_epochs=10, anneal_strategy='cos')
    correctness = CorrectnessHistory(len(train), 'cuda')
    first, history, best = 1, [], None
    if resume:
        finished, history, best = restore_resume(
            output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler,
            correctness, streams, config)
        first = finished + 1
        if best is not None:
            atomic_save(best, output / 'best.pt')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(json.dumps({
        'event': 'distribution_started', 'distribution': distribution,
        'stage': stage, 'first_epoch': first, 'time': now(),
    }), flush=True)
    for epoch in range(first, recipe['epochs'] + 1):
        epoch_started = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        train_stats = train_epoch_alpha(
            model, train_pixels, train_labels, train, optimizer, correctness,
            streams, distribution, epoch)
        cosine.step()
        candidate = model
        val_stats, logits = validation(candidate, val_pixels, val_labels)
        record = {
            'epoch': epoch,
            'lr': lr,
            'train': train_stats,
            'validation': val_stats,
            'validation_model': 'online',
            'swa_n_averaged': 0,
            'swa_bn': None,
            'seconds': time.perf_counter() - epoch_started,
        }
        history.append(record)
        if best is None or val_stats['correct'] > best['validation']['correct']:
            best = {
                'model_state_dict': {
                    key: value.detach().cpu().clone()
                    for key, value in candidate.state_dict().items()
                },
                'epoch': epoch,
                'model_type': 'online',
                'swa_n_averaged': 0,
                'validation': val_stats,
                'validation_logits': logits,
                'config': config,
            }
            atomic_save(best, output / 'best.pt')
        write_json(output / 'history.json', history)
        save_resume(
            output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler,
            correctness, streams, epoch, history, best, config)
        print(json.dumps({
            'distribution': distribution, 'stage': stage, 'epoch': epoch,
            'val_correct': val_stats['correct'], 'val_acc': val_stats['accuracy'],
            'alpha_mean': train_stats['alpha']['mean'],
            'seconds': record['seconds'], 'time': now(),
        }), flush=True)
        if stop_after_epoch == epoch and epoch < recipe['epochs']:
            return {'complete': False, 'epoch': epoch, 'distribution': distribution}
    verify_prepared(root)
    selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    expected = max(history, key=lambda row: row['validation']['correct'])
    if selected['epoch'] != expected['epoch'] or selected['model_type'] != 'online':
        raise RuntimeError('Earliest-best selection failed.')
    model.load_state_dict(selected['model_state_dict'], strict=True)
    before = state_hash(model.state_dict())
    rng_before = streams.state_dict()
    counts_before = correctness.counts.clone()
    replay, logits = validation(model, val_pixels, val_labels)
    if (replay['correct'] != selected['validation']['correct'] or
            abs(replay['loss'] - selected['validation']['loss']) > 1e-7 or
            not np.array_equal(logits, selected['validation_logits'])):
        raise RuntimeError('Same-device reload/logits audit failed.')
    np.savez_compressed(
        output / 'validation-logits.npz',
        ids=val, targets=labels[val], logits=logits)
    gaussian_metrics = None
    if stage == 'pilot':
        with np.load(Path(root) / 'inputs/gaussian-validation.npz') as view:
            np.testing.assert_array_equal(view['ids'], val)
            np.testing.assert_array_equal(view['targets'], labels[val])
            gaussian = torch.as_tensor(
                np.ascontiguousarray(view['pixels'].transpose(0, 3, 1, 2)), device='cuda')
        _, gaussian_logits = validation(
            model, (gaussian - 0.5) / 0.5, val_labels, normalized=True)
        np.savez_compressed(
            output / 'gaussian-logits.npz',
            ids=val, targets=labels[val], logits=gaussian_logits)
        gaussian_metrics = metrics(val, labels[val], gaussian_logits)
    if state_hash(model.state_dict()) != before or not torch.equal(counts_before, correctness.counts):
        raise RuntimeError('Validation mutated parameters, BN or CRL.')
    after_streams = streams.state_dict()
    if (any(not torch.equal(value, after_streams['generators'][key])
            for key, value in rng_before['generators'].items())
            or rng_before['beta'] != after_streams['beta']):
        raise RuntimeError('Validation consumed training RNG.')
    receipt = {
        'earliest_best_verified': True,
        'strict_reload_verified': True,
        'logits_exact': True,
        'correct_count_equal': True,
        'ce_absolute_difference': abs(replay['loss'] - selected['validation']['loss']),
        'parameters_bn_crl_rng_unchanged': True,
        'selected_state_sha256': before,
        'checkpoint_sha256': digest(output / 'best.pt'),
    }
    write_json(output / 'reload-verification.json', receipt)
    alpha_means = [row['train']['alpha']['mean'] for row in history]
    alpha_vars = [row['train']['alpha']['variance'] for row in history]
    alpha_mean = float(np.mean(alpha_means))
    alpha_variance = float(np.mean(alpha_vars) + np.var(alpha_means))
    summary = {
        'complete': True,
        'distribution': distribution,
        'distribution_spec': DISTRIBUTIONS[distribution],
        'stage': stage,
        'seed': 142,
        'epochs': recipe['epochs'],
        'apr_fraction': 0.5,
        'aux_weight': 0.5,
        'selected_epoch': selected['epoch'],
        'selected_model': selected['model_type'],
        'selected_validation': replay,
        'clean': metrics(val, labels[val], logits),
        'gaussian': gaussian_metrics,
        'epoch40_accuracy': history[-1]['validation']['accuracy'],
        'last10_mean_accuracy': float(np.mean([
            row['validation']['accuracy'] for row in history[-10:]
        ])),
        'alpha_empirical': {
            'mean_across_epochs': alpha_mean,
            'variance_across_training': alpha_variance,
            'epoch_mean_min': float(min(alpha_means)),
            'epoch_mean_max': float(max(alpha_means)),
            'epoch_min': float(min(row['train']['alpha']['min'] for row in history)),
            'epoch_max': float(max(row['train']['alpha']['max'] for row in history)),
        },
        'training_validation_seconds': float(sum(row['seconds'] for row in history)),
        'this_invocation_wall_seconds': time.perf_counter() - started,
        'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
        'total_sgd_steps': sum(row['train']['steps'] for row in history),
        'total_training_forwards': sum(row['train']['training_forwards'] for row in history),
        'initial_state_sha256': initial,
        'checkpoint_sha256': receipt['checkpoint_sha256'],
        'test_data_used': False,
    }
    write_json(output / 'summary.json', summary)
    print(json.dumps({
        'event': 'distribution_complete', 'distribution': distribution,
        'stage': stage, 'selected_epoch': selected['epoch'], 'time': now(),
    }), flush=True)
    return summary
