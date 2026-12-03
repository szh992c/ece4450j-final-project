"""Fixed two-view SURE ablations with independent, recoverable random streams."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .deep_ensemble import gpu_cifar_augmentation
from .sure_training import RECIPE, SAM, ranking_loss
from .sure_round22 import asymmetric_pair_loss
from .sure_round26 import alpha_pair_loss, alpha_ranking_loss


VARIANTS = {
    'sure': {'augmented_forward': False, 'augmented_ce': 0., 'pair': 'none', 'jsd': 0.},
    'bn': {'augmented_forward': True, 'augmented_ce': 0., 'pair': 'none', 'jsd': 0.},
    'ce': {'augmented_forward': True, 'augmented_ce': .5, 'pair': 'none', 'jsd': 0.},
    'pair': {'augmented_forward': True, 'augmented_ce': 0., 'pair': 'paired', 'jsd': 0.},
    'jsd': {'augmented_forward': True, 'augmented_ce': .5, 'pair': 'none', 'jsd': 12.},
    'fixed': {'augmented_forward': True, 'augmented_ce': .5, 'pair': 'fixed', 'jsd': 0.},
    'cross': {'augmented_forward': True, 'augmented_ce': .5, 'pair': 'cross', 'jsd': 0.},
    'combined': {'augmented_forward': True, 'augmented_ce': .5, 'pair': 'paired', 'jsd': 0.},
}
LABELS = {
    'sure': 'SURE', 'bn': 'SURE + 受扰 BN', 'ce': 'SURE + 受扰 CE',
    'pair': 'SURE + 配对排序', 'jsd': 'SURE + 受扰 CE + 两视图 JSD',
    'fixed': 'SURE + 受扰 CE + 固定方向排序',
    'cross': 'SURE + 受扰 CE + 跨图片排序',
    'combined': 'SURE + 受扰 CE + 正确性定向同图排序',
}
ROUND22_VARIANTS = {**VARIANTS, 'pair_asymmetric': {
    'augmented_forward': True, 'augmented_ce': 0., 'pair': 'asymmetric', 'jsd': 0.}}
ROUND26_VARIANTS = {
    **ROUND22_VARIANTS,
    'pair_alpha025': {
        'augmented_forward': True, 'augmented_ce': 0., 'pair': 'alpha', 'jsd': 0.,
        'pair_alpha': .25, 'pair_weight': .5},
    'pair_bidir_downweight': {
        'augmented_forward': True, 'augmented_ce': 0., 'pair': 'paired', 'jsd': 0.,
        'pair_weight': .3125},
    'crl_oneway': {
        'augmented_forward': False, 'augmented_ce': 0., 'pair': 'none', 'jsd': 0.,
        'ranking_alpha': 0., 'ranking_weight': .5},
    'crl_alpha025': {
        'augmented_forward': False, 'augmented_ce': 0., 'pair': 'none', 'jsd': 0.,
        'ranking_alpha': .25, 'ranking_weight': .5},
    'crl_bidir_downweight': {
        'augmented_forward': False, 'augmented_ce': 0., 'pair': 'none', 'jsd': 0.,
        'ranking_alpha': 1., 'ranking_weight': .3125},
}
PERTURBATIONS = {
    'kinds': ['gaussian_noise', 'gaussian_blur', 'brightness'],
    'choice': 'one uniformly drawn kind per image, resampled each epoch',
    'gaussian_noise_sigma': [.02, .06], 'gaussian_blur_sigma': [.4, .9],
    'gaussian_blur_kernel': 5, 'brightness_factor': [.7, 1.3],
    'input_range': [0., 1.], 'clip_range': [0., 1.],
    'shared_crop_and_flip': True,
}
STREAM_NAMES = ('order', 'weak', 'perturbation', 'cross', 'swa_order', 'swa_weak', 'mixup_permutation')


def phase_recipe(phase):
    recipe = {**RECIPE, 'pair_weight': .5, 'pair_margin': .05, 'auxiliary_warmup_epochs': 20}
    if phase == 'pilot':
        recipe.update(epochs=60, cosine_T_max=60, swa_start=36, swa_anneal_epochs=3,
                      auxiliary_warmup_epochs=6)
    elif phase == 'smoke':
        recipe.update(epochs=3, cosine_T_max=3, swa_start=1, swa_anneal_epochs=1,
                      auxiliary_warmup_epochs=1)
    elif phase == 'calibration':
        recipe.update(epochs=3, cosine_T_max=60, swa_start=1, swa_anneal_epochs=3,
                      auxiliary_warmup_epochs=1)
    elif phase != 'full':
        raise ValueError('Unknown round17 training phase.')
    return recipe


def stream_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f'round17-v1:{seed}:{name}'.encode()).digest()[:8], 'little') % (2**63 - 1)


class RandomStreams:
    """Separate sampling channels keep all ablations aligned despite extra losses."""

    def __init__(self, seed, device):
        self.torch = {
            name: torch.Generator(device='cpu' if name == 'mixup_permutation' else device)
            .manual_seed(stream_seed(seed, name)) for name in STREAM_NAMES
        }
        self.beta = np.random.default_rng(stream_seed(seed, 'mixup_beta'))

    def state_dict(self):
        return {'torch': {name: generator.get_state() for name, generator in self.torch.items()},
                'beta': self.beta.bit_generator.state}

    def load_state_dict(self, state):
        if set(state['torch']) != set(self.torch):
            raise ValueError('Resume random streams differ from the fixed round17 channels.')
        for name, generator in self.torch.items():
            generator.set_state(state['torch'][name].cpu())
        self.beta.bit_generator.state = state['beta']

    def digests(self):
        result = {name: hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
                  for name, generator in self.torch.items()}
        result['mixup_beta'] = hashlib.sha256(str(self.beta.bit_generator.state).encode()).hexdigest()
        return result


@torch.no_grad()
def perturb_views(weak, generator):
    """Blur uses the same per-image reflect padding and Gaussian kernel as torchvision."""
    pixels = (weak + 1.) / 2.
    n, channels, height, width = pixels.shape
    kinds = torch.randint(3, (n,), generator=generator, device=pixels.device)
    parameter = torch.rand(n, generator=generator, device=pixels.device)
    noise_sigma = .02 + .04 * parameter
    blur_sigma = .4 + .5 * parameter
    brightness = .7 + .6 * parameter
    noise = torch.randn(pixels.shape, generator=generator, device=pixels.device, dtype=pixels.dtype)
    noisy = pixels + noise * noise_sigma[:, None, None, None]
    coordinates = torch.arange(-2, 3, device=pixels.device, dtype=pixels.dtype)
    gaussian = torch.exp(-.5 * (coordinates[None] / blur_sigma[:, None]).square())
    gaussian = gaussian / gaussian.sum(1, keepdim=True)
    kernels = gaussian[:, :, None] * gaussian[:, None, :]
    kernels = kernels.repeat_interleave(channels, dim=0)[:, None]
    padded = F.pad(pixels, (2, 2, 2, 2), mode='reflect').reshape(1, n * channels, height + 4, width + 4)
    blurred = F.conv2d(padded, kernels, groups=n * channels).reshape(n, channels, height, width)
    brightened = pixels * brightness[:, None, None, None]
    augmented = torch.where((kinds == 0)[:, None, None, None], noisy,
                            torch.where((kinds == 1)[:, None, None, None], blurred, brightened))
    metadata = {'kind': kinds, 'noise_sigma': noise_sigma, 'blur_sigma': blur_sigma, 'brightness_factor': brightness}
    return augmented.clamp(0., 1.) * 2. - 1., metadata


def independent_mixup(images, targets, streams, beta):
    lam = float(streams.beta.beta(beta, beta))
    permutation = torch.randperm(len(images), generator=streams.torch['mixup_permutation']).to(images.device)
    return lam * images + (1 - lam) * images[permutation], targets[permutation], lam


def pair_context(weak_logits, augmented_logits, targets, shift, pair_type):
    correct_weak = weak_logits.detach().argmax(1) == targets
    correct_augmented = augmented_logits.detach().argmax(1) == targets
    endpoint = correct_augmented.roll(shift) if pair_type == 'cross' else correct_augmented
    direction = correct_weak.float() - endpoint.float()
    if pair_type == 'fixed':
        direction = direction.abs()
    if pair_type == 'cross' and len(targets) < 2:
        direction = torch.zeros_like(direction)
    return {'direction': direction.detach(), 'correct_weak': correct_weak,
            'correct_augmented': correct_augmented, 'shift': shift,
            'same_image_direction': (correct_weak.float() - correct_augmented.float()).detach()}


def pair_loss(weak_logits, augmented_logits, context, pair_type, margin):
    if pair_type == 'asymmetric':
        return asymmetric_pair_loss(weak_logits, augmented_logits, context, margin)
    if pair_type == 'alpha':
        return alpha_pair_loss(weak_logits, augmented_logits, context, margin)
    weak_confidence = weak_logits.softmax(1).amax(1)
    augmented_confidence = augmented_logits.softmax(1).amax(1)
    if pair_type == 'cross':
        augmented_confidence = augmented_confidence.roll(context['shift'])
    direction = context['direction']
    valid = direction.abs()
    losses = valid * F.relu(margin - direction * (weak_confidence - augmented_confidence))
    return losses.sum() / valid.sum().clamp_min(1.)


def two_view_jsd(weak_logits, augmented_logits):
    log_p = weak_logits.log_softmax(1)
    log_q = augmented_logits.log_softmax(1)
    log_mid = torch.logaddexp(log_p, log_q) - np.log(2.)
    return .5 * ((log_p.exp() * (log_p - log_mid)).sum(1)
                 + (log_q.exp() * (log_q - log_mid)).sum(1)).mean()


def loss_step(model, weak, augmented, targets, indices, history, streams, recipe, variant,
              auxiliary_active, shift, context=None):
    setting = ROUND22_VARIANTS[variant] if variant in ROUND22_VARIANTS else ROUND26_VARIANTS[variant]
    logits = model(weak)
    ce = F.cross_entropy(logits, targets)
    mixed, other_targets, lam = independent_mixup(weak, targets, streams, recipe['mixup_beta'])
    mixed_logits = model(mixed)
    mixup = lam * F.cross_entropy(mixed_logits, targets) + (1 - lam) * F.cross_entropy(mixed_logits, other_targets)
    if 'ranking_alpha' in setting:
        crl = alpha_ranking_loss(logits, indices, history, setting['ranking_alpha'])
    else:
        crl = ranking_loss(logits, indices, history)
    zero = logits.sum() * 0.
    augmented_ce, pair, jsd = zero, zero, zero
    augmented_logits = None
    if setting['augmented_forward']:
        with torch.set_grad_enabled(torch.is_grad_enabled() and variant != 'bn'):
            augmented_logits = model(augmented)
            augmented_ce = F.cross_entropy(augmented_logits, targets)
        if context is None:
            context = pair_context(logits, augmented_logits, targets, shift, setting['pair'])
        if auxiliary_active and setting['pair'] != 'none':
            pair = pair_loss(logits, augmented_logits, context, setting['pair'], recipe['pair_margin'])
        if auxiliary_active and setting['jsd']:
            jsd = two_view_jsd(logits, augmented_logits)
    pair_weight = setting.get('pair_weight', recipe['pair_weight'])
    ranking_weight = setting.get('ranking_weight', recipe['crl_weight'])
    loss = (ce + recipe['mixup_weight'] * mixup + ranking_weight * crl
            + setting['augmented_ce'] * augmented_ce + pair_weight * pair + setting['jsd'] * jsd)
    components = {'ce': ce, 'mixup': mixup, 'crl': crl, 'augmented_ce': augmented_ce, 'pair': pair, 'jsd': jsd}
    return loss, components, logits, augmented_logits, context


def train_epoch(model, pixels, targets, streams, optimizer, correctness, epoch, recipe, variant):
    model.train()
    setting = ROUND22_VARIANTS[variant] if variant in ROUND22_VARIANTS else ROUND26_VARIANTS[variant]
    batch_size = recipe['batch_size']
    rng_before = streams.digests()
    order = torch.randperm(len(pixels), generator=streams.torch['order'], device=pixels.device)
    auxiliary_active = epoch > recipe['auxiliary_warmup_epochs']
    component_names = ('loss', 'ce', 'mixup', 'crl', 'augmented_ce', 'pair', 'jsd', 'sam_gradient_norm', 'pair_logit_gradient_norm')
    totals = torch.zeros(len(component_names), dtype=torch.float64, device=pixels.device)
    counts = torch.zeros(8, dtype=torch.int64, device=pixels.device)
    diagnostic = torch.zeros(4, dtype=torch.float64, device=pixels.device)
    ranking_diagnostic = torch.zeros(4, dtype=torch.float64, device=pixels.device)
    sam = SAM(optimizer, recipe['sam_rho'])
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    bn_before = [int(m.num_batches_tracked) for m in bn_layers]
    first_batch_sha256 = None
    steps = 0
    for begin in range(0, len(order), batch_size):
        indices = order[begin:begin + batch_size]
        weak = gpu_cifar_augmentation(pixels[indices], streams.torch['weak'])
        augmented, metadata = perturb_views(weak, streams.torch['perturbation'])
        shift = int(torch.randint(1, len(indices), (), generator=streams.torch['cross'], device=pixels.device)) if len(indices) > 1 else 0
        labels = targets[indices]
        if begin == 0:
            first_batch_sha256 = {name: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                                  for name, value in {'indices': indices, 'weak': weak, 'augmented': augmented}.items()}
        optimizer.zero_grad(set_to_none=True)
        loss, components, logits, augmented_logits, context = loss_step(
            model, weak, augmented, labels, indices, correctness, streams, recipe, variant, auxiliary_active, shift)
        pair_gradient = loss.detach() * 0.
        if auxiliary_active and setting['pair'] != 'none':
            gradients = torch.autograd.grad(components['pair'], (logits, augmented_logits), retain_graph=True)
            pair_gradient = torch.stack([g.detach().norm(2) for g in gradients]).norm(2)
            if recipe.get('round22_diagnostics') and setting['pair'] in ('paired', 'asymmetric', 'alpha'):
                direction = context['direction']
                valid = direction != 0
                weak_gradient = gradients[0].detach().norm(dim=1)
                augmented_gradient = gradients[1].detach().norm(dim=1)
                right_grad = torch.where(direction > 0, weak_gradient, augmented_gradient)
                wrong_grad = torch.where(direction > 0, augmented_gradient, weak_gradient)
                weak_conf = logits.detach().softmax(1).amax(1)
                aug_conf = augmented_logits.detach().softmax(1).amax(1)
                violation = (recipe['pair_margin'] - direction * (weak_conf - aug_conf)) > 0
                diagnostic += torch.stack(((right_grad * valid).sum(), (wrong_grad * valid).sum(),
                                           (violation & valid).sum(), valid.sum())).double()
        if recipe.get('round22_diagnostics') and 'ranking_alpha' in setting:
            ranking_gradient = torch.autograd.grad(
                components['crl'], logits, retain_graph=True)[0].detach().norm(dim=1)
            target, dynamic_margin = correctness.target_margin(indices)
            confidence = logits.detach().softmax(dim=1).amax(dim=1)
            rolled = confidence.roll(-1)
            valid = target != 0
            high_grad = torch.where(target > 0, ranking_gradient, ranking_gradient.roll(-1))
            low_grad = torch.where(target > 0, ranking_gradient.roll(-1), ranking_gradient)
            adjusted_margin = dynamic_margin * target / (target + 1e-7)
            anchor = setting['ranking_alpha'] * torch.where(target > 0, confidence, rolled) \
                + (1. - setting['ranking_alpha']) * torch.where(target > 0, confidence, rolled).detach()
            incorrect = torch.where(target > 0, rolled, confidence)
            violation = (adjusted_margin - anchor + incorrect) > 0
            ranking_diagnostic += torch.stack(((high_grad * valid).sum(), (low_grad * valid).sum(),
                                               (violation & valid).sum(), valid.sum())).double()
        loss.backward()
        norm = sam.first_step()
        second, _, _, _, _ = loss_step(model, weak, augmented, labels, indices, correctness, streams,
                                       recipe, variant, auxiliary_active, shift, context)
        second.backward()
        sam.second_step()
        correct = logits.detach().argmax(1) == labels
        correctness.update(indices, correct)
        totals += torch.stack((loss.detach(), *[components[name].detach() for name in component_names[1:7]],
                               norm.detach(), pair_gradient)).double() * len(indices)
        counts[0] += correct.sum()
        counts[5:] += torch.bincount(metadata['kind'], minlength=3)
        if context is not None:
            counts[1] += context['correct_augmented'].sum()
            counts[2] += (context['same_image_direction'] != 0).sum()
            counts[3] += (context['same_image_direction'] == -1).sum()
            counts[4] += (context['direction'] != 0).sum()
        steps += 1
    correctness.finish_epoch(epoch)
    expected_bn = (6 if setting['augmented_forward'] else 4) * steps
    if any(int(m.num_batches_tracked) - old != expected_bn for m, old in zip(bn_layers, bn_before)) or sam.original:
        raise RuntimeError('Actual SAM forward count, BN updates or parameter restoration differs from the ablation.')
    values = (totals / len(pixels)).cpu().tolist()
    if not np.isfinite(values).all() or correctness.max_correctness != epoch:
        raise FloatingPointError('Round17 losses or correctness history are not finite and epoch aligned.')
    count_values = counts.cpu().tolist()
    result = {**dict(zip(component_names, values)), 'accuracy': count_values[0] / len(pixels),
            'correct_predictions': count_values[0],
            'augmented_accuracy': count_values[1] / len(pixels) if setting['augmented_forward'] else None,
            'discordant_pairs': count_values[2], 'reversed_pairs': count_values[3],
            'discordant_pair_fraction': count_values[2] / len(pixels) if setting['augmented_forward'] else None,
            'ranking_valid_pairs': count_values[4] if setting['pair'] != 'none' else 0,
            'ranking_active_pairs': count_values[4] if auxiliary_active and setting['pair'] != 'none' else 0,
            'perturbation_counts': dict(zip(PERTURBATIONS['kinds'], count_values[5:])),
            'samples': len(pixels), 'sam_steps': steps, 'bn_forward_updates': expected_bn,
            'max_correctness': correctness.max_correctness, 'auxiliary_active': auxiliary_active,
            'rng_before': rng_before, 'rng_after': streams.digests(), 'first_batch_sha256': first_batch_sha256}
    if recipe.get('round22_diagnostics'):
        correct_grad, wrong_grad, violations, valid = diagnostic.cpu().tolist()
        result['round22_diagnostics'] = {'valid_pairs': int(valid), 'violations': int(violations),
            'violation_fraction': violations / valid if valid else None,
            'correct_endpoint_gradient_mean': correct_grad / valid if valid else None,
            'wrong_endpoint_gradient_mean': wrong_grad / valid if valid else None}
        high_grad, low_grad, violations, valid = ranking_diagnostic.cpu().tolist()
        result['round26_ranking_diagnostics'] = {'valid_pairs': int(valid), 'violations': int(violations),
            'violation_fraction': violations / valid if valid else None,
            'high_endpoint_gradient_mean': high_grad / valid if valid else None,
            'low_endpoint_gradient_mean': low_grad / valid if valid else None,
            'alpha': setting.get('ranking_alpha')}
    return result


@torch.no_grad()
def update_swa_bn(swa, train_pixels, streams, batch_size):
    layers = [m for m in swa.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = {m: m.momentum for m in layers}
    was_training = swa.training
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    swa.train()
    order = torch.randperm(len(train_pixels), generator=streams.torch['swa_order'], device=train_pixels.device)
    try:
        for begin in range(0, len(order), batch_size):
            swa(gpu_cifar_augmentation(train_pixels[order[begin:begin + batch_size]], streams.torch['swa_weak']))
    finally:
        for layer in layers:
            layer.momentum = momenta[layer]
        swa.train(was_training)
    batches = (len(train_pixels) + batch_size - 1) // batch_size
    if any(int(layer.num_batches_tracked) != batches for layer in layers):
        raise RuntimeError('SWA BatchNorm recomputation did not visit all Train samples once.')
    return {'samples': len(train_pixels), 'batches': batches, 'source': 'Train weak crop/flip exclusively',
            'order_sha256': hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()}


def save_resume(path, model, optimizer, cosine, swa, swa_scheduler, streams, correctness,
                epoch, history, best, config):
    path = Path(path)
    pending = path.with_name('resume.pending.pt')
    torch.save({'model': model.state_dict(), 'sgd': optimizer.state_dict(), 'cosine': cosine.state_dict(),
                'swa': swa.state_dict(), 'swa_scheduler': swa_scheduler.state_dict(),
                'streams': streams.state_dict(), 'correctness': correctness.state_dict(),
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'epoch': epoch, 'history': history, 'best': best, 'config': config}, pending)
    pending.replace(path)


def restore_resume(path, model, optimizer, cosine, swa, swa_scheduler, streams, correctness, config):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['config'] != config:
        raise ValueError('Recovery requires the identical round17 configuration, data and bound sources.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['sgd'])
    cosine.load_state_dict(saved['cosine'])
    swa.load_state_dict(saved['swa'], strict=True)
    swa_scheduler.load_state_dict(saved['swa_scheduler'])
    correctness.load_state_dict(saved['correctness'])
    streams.load_state_dict(saved['streams'])
    torch.set_rng_state(saved['cpu_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    return saved['epoch'], saved['history'], saved['best']
