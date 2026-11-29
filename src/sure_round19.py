"""Fixed training objectives for the round19 SURE pilot."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .deep_ensemble import gpu_cifar_augmentation
from .sure_extensions import independent_mixup, stream_seed
from .sure_training import SAM, build_sure, ranking_loss


VARIANTS = ('sure', 'no_crl', 'coverage_rank', 'soft_aurc', 'selective')
SEEDS = (142, 242)
HIGH_THRESHOLDS = (.95, .99)
SETTINGS = {'weight': .5, 'target_coverage': .90, 'margin': .05, 'bins': 20,
            'smoothing': .1, 'cdf_quantile': .8, 'coverage_penalty': 32., 'epsilon': 1e-6}


def attach_selection(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stream_seed(seed, 'round19_selection'))
        model.selection = nn.Linear(model.fc.weight.shape[1], 1)


def build_variant(variant, seed):
    model = build_sure()
    if variant == 'selective':
        attach_selection(model, seed)
    return model


def selective_forward(model, images):
    features = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    features = model.layer4(model.layer3(model.layer2(model.layer1(features))))
    features = model.avgpool(features).flatten(1)
    return model.fc(features), model.selection(features).squeeze(-1)


def coverage_pairs(confidence, errors):
    """Masks ordered by decreasing confidence, breaking ties in batch order."""
    n = len(confidence)
    keep = (9 * n + 9) // 10
    accepted = torch.zeros_like(errors)
    accepted[torch.argsort(confidence.detach(), descending=True, stable=True)[:keep]] = True
    return accepted & errors, ~accepted & ~errors


def coverage_rank_loss(confidence, endpoints):
    wrong, right = endpoints
    valid = wrong[:, None] & right[None, :]
    hinge = F.relu(SETTINGS['margin'] + confidence[:, None] - confidence[None, :])
    return (hinge * valid).sum() / valid.sum().clamp_min(1)


def soft_aurc_weights(confidence):
    """Paper Eqs. 21–23 with frozen counts and cutoff per SAM forward."""
    s = confidence.detach()
    bins = SETTINGS['bins']
    centers = (torch.arange(bins, dtype=s.dtype, device=s.device) + .5) / bins
    bin_ids = (s * bins).long().clamp(max=bins - 1)
    frequencies = (bin_ids[:, None] == torch.arange(bins, device=s.device)).to(s.dtype).mean(0)
    cutoff = torch.quantile(s, SETTINGS['cdf_quantile'])

    def cdf(values):
        return (((values[..., None] - centers) / SETTINGS['smoothing']).sigmoid() * frequencies).sum(-1)

    cdf_cutoff = cdf(cutoff).clamp(SETTINGS['epsilon'], 1. - SETTINGS['epsilon'])
    below = cdf(confidence).clamp(SETTINGS['epsilon'], 1. - SETTINGS['epsilon'])
    cdf_values = torch.where(s >= cutoff, cdf_cutoff, below)
    return -torch.log1p(-cdf_values) / cdf_cutoff


def selection_loss(acceptance, ce):
    risk = (acceptance * ce).sum() / acceptance.sum().clamp_min(SETTINGS['epsilon'])
    penalty = SETTINGS['coverage_penalty'] * F.relu(SETTINGS['target_coverage'] - acceptance.mean()).square()
    return risk + penalty


def loss_step(model, weak, labels, ids, history, streams, recipe, variant, active, endpoints=None):
    if variant == 'selective' and active:
        logits, gate_logits = selective_forward(model, weak)
    else:
        logits, gate_logits = model(weak), None
    ce = F.cross_entropy(logits, labels)
    mixed, other, lam = independent_mixup(weak, labels, streams, recipe['mixup_beta'])
    mixed_logits = model(mixed)
    mix = lam * F.cross_entropy(mixed_logits, labels) + (1 - lam) * F.cross_entropy(mixed_logits, other)
    zero = logits.sum() * 0.
    crl = ranking_loss(logits, ids, history) if variant in ('sure', 'selective') else zero
    extension = zero
    if active and variant == 'coverage_rank':
        confidence = logits.softmax(1).amax(1)
        if endpoints is None:
            endpoints = coverage_pairs(confidence, logits.detach().argmax(1) != labels)
        extension = coverage_rank_loss(confidence, endpoints)
    elif active and variant == 'soft_aurc':
        per_image_ce = F.cross_entropy(logits, labels, reduction='none')
        extension = (soft_aurc_weights(logits.softmax(1).amax(1)) * per_image_ce).mean()
    elif gate_logits is not None:
        extension = selection_loss(gate_logits.sigmoid(), F.cross_entropy(logits, labels, reduction='none'))
    loss = ce + recipe['mixup_weight'] * mix + recipe['crl_weight'] * crl + SETTINGS['weight'] * extension
    return loss, (ce, mix, crl, extension), logits, endpoints, gate_logits


def train_epoch(model, pixels, targets, streams, optimizer, correctness, epoch, recipe, variant):
    model.train()
    batch_size = recipe['batch_size']
    active = epoch > recipe['auxiliary_warmup_epochs']
    before_rng = streams.digests()
    order = torch.randperm(len(pixels), generator=streams.torch['order'], device=pixels.device)
    totals = torch.zeros(6, dtype=torch.float64, device=pixels.device)
    counts = torch.zeros(3, dtype=torch.int64, device=pixels.device)
    gate_sum = torch.zeros((), dtype=torch.float64, device=pixels.device)
    sam = SAM(optimizer, recipe['sam_rho'])
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    before_bn = [int(m.num_batches_tracked) for m in bn_layers]
    for begin in range(0, len(order), batch_size):
        indices = order[begin:begin + batch_size]
        weak = gpu_cifar_augmentation(pixels[indices], streams.torch['weak'])
        if begin == 0:
            first_batch = {k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()
                           for k, v in {'indices': indices, 'weak': weak}.items()}
        labels = targets[indices]
        optimizer.zero_grad(set_to_none=True)
        loss, terms, logits, endpoints, gates = loss_step(
            model, weak, labels, indices, correctness, streams, recipe, variant, active)
        loss.backward()
        norm = sam.first_step()
        second, *_ = loss_step(model, weak, labels, indices, correctness, streams, recipe, variant, active, endpoints)
        second.backward()
        sam.second_step()
        with torch.no_grad():
            correct = logits.argmax(1) == labels
            correctness.update(indices, correct)
            counts[0] += correct.sum()
            if endpoints is not None:
                pairs = endpoints[0].sum() * endpoints[1].sum()
                counts[1] += pairs
                counts[2] += pairs > 0
            if gates is not None:
                gate_sum += gates.sigmoid().sum()
            totals += torch.stack((loss, *terms, norm)).double() * len(indices)
    correctness.finish_epoch(epoch)
    steps = (len(order) + batch_size - 1) // batch_size
    if (any(int(m.num_batches_tracked) - old != 4 * steps for m, old in zip(bn_layers, before_bn))
            or sam.original or correctness.max_correctness != epoch or not torch.isfinite(totals).all()):
        raise RuntimeError('Invalid SAM, BN, loss or correctness state.')
    return {
        **dict(zip(('loss', 'ce', 'mixup', 'crl', 'extension', 'sam_gradient_norm'), (totals / len(order)).tolist())),
        'accuracy': int(counts[0]) / len(order), 'valid_pairs': int(counts[1]),
        'effective_pair_batches': int(counts[2]), 'effective_pair_fraction': int(counts[2]) / steps,
        'mean_soft_coverage': float(gate_sum / len(order)) if variant == 'selective' and active else None,
        'sam_steps': steps, 'bn_forwards': 4 * steps, 'extension_active': active,
        'first_batch_sha256': first_batch, 'rng_before': before_rng, 'rng_after': streams.digests(),
    }
