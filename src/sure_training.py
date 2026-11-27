"""SURE components, independently implemented from the pinned author recipe."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .deep_ensemble import gpu_cifar_augmentation
from .models import build_classifier


AUTHOR_COMMIT = '5ce0193bc93e73b1c7f1f53aeda8854e997011e2'
RECIPE = {'epochs': 200, 'batch_size': 128, 'mixup_weight': .5, 'crl_weight': .5,
          'mixup_beta': 10., 'cosine_scale': 8., 'sam_rho': .05, 'sam_adaptive': False,
          'lr': .1, 'momentum': .9, 'weight_decay': .0005, 'cosine_T_max': 200,
          'swa_start': 120, 'swa_lr': .05, 'swa_anneal_epochs': 10, 'swa_anneal_strategy': 'cos'}


class CosineClassifier(nn.Module):
    def __init__(self, linear, scale=8.):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.register_buffer('scale', torch.tensor(float(scale)))

    def forward(self, features):
        return self.scale * F.linear(F.normalize(features, dim=1, eps=1e-12),
                                     F.normalize(self.weight, dim=1, eps=1e-12))


def build_sure():
    model = build_classifier()
    model.fc = CosineClassifier(model.fc, RECIPE['cosine_scale'])
    return model


class CorrectnessHistory:
    def __init__(self, size, device):
        self.counts = torch.zeros(size, dtype=torch.float64, device=device)
        self.max_correctness = 1

    def target_margin(self, indices):
        # Same author global minimum and epoch denominator. A constant history
        # has exactly zero differences, including the all-correct special case.
        denominator = self.max_correctness - self.counts.min()
        denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
        values = self.counts[indices]
        difference = (values - values.roll(-1)) / denominator
        return difference.sign().float(), difference.abs().float()

    @torch.no_grad()
    def update(self, indices, correct):
        self.counts[indices] += correct.double()

    def finish_epoch(self, epoch):
        if epoch > 1:
            self.max_correctness += 1

    def state_dict(self):
        return {'counts': self.counts, 'max_correctness': self.max_correctness}

    def load_state_dict(self, state):
        if state['counts'].shape != self.counts.shape:
            raise ValueError('Correctness history no longer aligns with the retained Train IDs.')
        self.counts.copy_(state['counts'])
        self.max_correctness = state['max_correctness']


def ranking_loss(logits, indices, history):
    confidence = logits.softmax(1).amax(1)
    target, margin = history.target_margin(indices)
    # Algebraic form of the author's MarginRankingLoss after its confidence
    # offset, including its 1e-7 factor and zero-direction pairs.
    adjusted_margin = margin * target / (target + 1e-7)
    return F.relu(adjusted_margin - target * (confidence - confidence.roll(-1))).mean()


def mixup_data(images, targets, beta=10.):
    lam = float(np.random.beta(beta, beta))
    permutation = torch.randperm(len(images)).to(images.device)
    return lam * images + (1 - lam) * images[permutation], targets[permutation], lam


def sure_loss(model, images, targets, indices, history):
    logits = model(images)
    ce = F.cross_entropy(logits, targets)
    mixed, other_targets, lam = mixup_data(images, targets, RECIPE['mixup_beta'])
    mixed_logits = model(mixed)
    mix = lam * F.cross_entropy(mixed_logits, targets) + (1 - lam) * F.cross_entropy(mixed_logits, other_targets)
    crl = ranking_loss(logits, indices, history)
    return ce + RECIPE['mixup_weight'] * mix + RECIPE['crl_weight'] * crl, (ce, mix, crl), logits


class SAM:
    """Two-step SAM over one ordinary SGD, whose momentum is saved directly."""
    def __init__(self, optimizer, rho=.05):
        self.optimizer, self.rho, self.original = optimizer, rho, {}

    @torch.no_grad()
    def first_step(self):
        if self.original:
            raise RuntimeError('A preceding SAM perturbation was not restored.')
        parameters = [p for group in self.optimizer.param_groups for p in group['params'] if p.grad is not None]
        norm = torch.stack([p.grad.norm(2) for p in parameters]).norm(2)
        for p in parameters:
            self.original[p] = p.detach().clone()
            p.add_(p.grad * (self.rho / (norm + 1e-12)))
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    @torch.no_grad()
    def second_step(self):
        if not self.original:
            raise RuntimeError('SAM second step requires a preceding first step.')
        for p, value in self.original.items():
            p.copy_(value)
        self.original.clear()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


def train_epoch(model, pixels, targets, generator, optimizer, correctness, epoch, batch_size=128):
    model.train()
    order = torch.randperm(len(pixels), generator=generator, device=pixels.device)
    totals = torch.zeros(5, dtype=torch.float64, device=pixels.device)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    sam = SAM(optimizer, RECIPE['sam_rho'])
    first_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    before_bn = int(first_bn.num_batches_tracked)
    steps = 0
    for begin in range(0, len(order), batch_size):
        indices = order[begin:begin + batch_size]
        images = gpu_cifar_augmentation(pixels[indices], generator)
        labels = targets[indices]
        optimizer.zero_grad(set_to_none=True)
        loss, components, logits = sure_loss(model, images, labels, indices, correctness)
        loss.backward()
        norm = sam.first_step()
        second, _, _ = sure_loss(model, images, labels, indices, correctness)
        second.backward()
        sam.second_step()
        accurate = logits.detach().argmax(1) == labels
        correctness.update(indices, accurate)
        totals += torch.stack((loss.detach(), *[x.detach() for x in components], norm)).double() * len(indices)
        correct += accurate.sum()
        steps += 1
    correctness.finish_epoch(epoch)
    if int(first_bn.num_batches_tracked) - before_bn != 4 * steps or sam.original:
        raise RuntimeError('Actual SAM/RegMixup four-forward BN update or parameter restoration failed.')
    values = (totals / len(pixels)).cpu().tolist()
    if not np.isfinite(values).all() or correctness.max_correctness != epoch:
        raise FloatingPointError('SURE loss/history is not finite or epoch-aligned.')
    return {**dict(zip(('loss', 'ce', 'mixup', 'crl', 'sam_gradient_norm'), values)),
            'accuracy': int(correct) / len(pixels), 'samples': len(pixels), 'sam_steps': steps,
            'bn_forward_updates': 4 * steps, 'max_correctness': correctness.max_correctness}


@torch.no_grad()
def update_swa_bn(swa, train_pixels, generator, batch_size=128):
    """PyTorch update_bn semantics, using augmented retained Train exclusively."""
    layers = [m for m in swa.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momentum = {m: m.momentum for m in layers}
    was_training = swa.training
    for m in layers:
        m.reset_running_stats()
        m.momentum = None
    swa.train()
    order = torch.randperm(len(train_pixels), generator=generator, device=train_pixels.device)
    try:
        for begin in range(0, len(order), batch_size):
            swa(gpu_cifar_augmentation(train_pixels[order[begin:begin + batch_size]], generator))
    finally:
        for m in layers:
            m.momentum = momentum[m]
        swa.train(was_training)
    batches = (len(train_pixels) + batch_size - 1) // batch_size
    if any(int(m.num_batches_tracked) != batches for m in layers):
        raise RuntimeError('SWA BN pass did not use every retained Train sample exactly once.')
    return {'samples': len(train_pixels), 'batches': batches, 'source': 'Train only; crop/flip, no Mixup'}


def save_resume(path, model, optimizer, cosine, swa, swa_scheduler, generator, correctness,
                epoch, history, best, config):
    pending = Path(path).with_name('resume.pending.pt')
    torch.save({'model': model.state_dict(), 'sgd': optimizer.state_dict(), 'cosine': cosine.state_dict(),
                'swa': swa.state_dict(), 'swa_scheduler': swa_scheduler.state_dict(),
                'generator': generator.get_state(), 'correctness': correctness.state_dict(),
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'epoch': epoch, 'history': history, 'best': best, 'config': config}, pending)
    pending.replace(path)


def restore_resume(path, model, optimizer, cosine, swa, swa_scheduler, generator, correctness, config):
    saved = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    if saved['config'] != config:
        raise ValueError('Resume configuration, source, split or SURE recipe changed.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['sgd'])
    cosine.load_state_dict(saved['cosine'])
    swa.load_state_dict(saved['swa'], strict=True)
    swa_scheduler.load_state_dict(saved['swa_scheduler'])
    correctness.load_state_dict(saved['correctness'])
    generator.set_state(saved['generator'].cpu())
    torch.set_rng_state(saved['cpu_rng'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    return saved['epoch'], saved['history'], saved['best']
