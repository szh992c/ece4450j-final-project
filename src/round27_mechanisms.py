"""Clean-training SURE improvement mechanisms for Round 27 (M1 Clean-APR, M2 SIRC, M3 F-SAM/LookSAM + ELogitNorm)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import build_classifier


# ---------------------------------------------------------------------------
# M1: Clean-Image Amplitude-Phase Recombination (APR, Chen et al., ICCV 2021)
# ---------------------------------------------------------------------------

def clean_apr_mix(images: torch.Tensor, generator: torch.Generator | None = None,
                  partner_images: torch.Tensor | None = None,
                  mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> torch.Tensor:
    """Recombine phase of each clean image with linearly mixed clean amplitude spectrum.

    Work in [0, 1] pixels, then restore the supplied channel normalization.
    Labels belong to the phase source. Defaults preserve the historical CIFAR path.
    """
    if images.ndim != 4 or images.shape[0] == 0:
        raise ValueError('clean_apr_mix requires a nonempty 4D NCHW tensor.')
    batch_size, _, height, width = images.shape
    channel_mean = images.new_tensor(mean).reshape(1, -1, 1, 1)
    channel_std = images.new_tensor(std).reshape(1, -1, 1, 1)
    if (channel_mean.shape[1] != images.shape[1] or channel_std.shape[1] != images.shape[1]
            or not torch.isfinite(channel_mean).all() or not torch.isfinite(channel_std).all()
            or (channel_std <= 0).any()):
        raise ValueError('APR requires finite channel mean and positive channel std.')
    src = (images * channel_std + channel_mean).clamp(0.0, 1.0)
    if partner_images is None:
        perm = torch.randperm(batch_size, generator=generator, device=images.device)
        ref = src[perm]
    else:
        if partner_images.shape != images.shape:
            raise ValueError('partner_images must have the same shape as images.')
        ref = (partner_images * channel_std + channel_mean).clamp(0.0, 1.0)

    # 2D real FFT operates on spatial dims (-2, -1)
    freq_src = torch.fft.rfft2(src, norm='ortho')
    freq_ref = torch.fft.rfft2(ref, norm='ortho')
    amp_src = torch.abs(freq_src)
    amp_ref = torch.abs(freq_ref)
    unit_phase = freq_src / (amp_src + 1e-8)

    alpha = torch.rand((batch_size, 1, 1, 1), generator=generator, device=images.device, dtype=src.dtype)
    amp_mix = (1.0 - alpha) * amp_src + alpha * amp_ref
    reconstructed = torch.fft.irfft2(amp_mix * unit_phase, s=(height, width), norm='ortho')
    return (reconstructed.clamp(0.0, 1.0) - channel_mean) / channel_std


def hybrid_mixup_apr_batch(images: torch.Tensor, targets: torch.Tensor,
                           generator: torch.Generator | None = None,
                           mixup_beta: float = 10.0,
                           mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                           beta_rng=None):
    """Build a single B-sized auxiliary batch: first half RegMixup, second half Clean-APR.

    Keeps the exact same forward-pass count and batch size as original SURE RegMixup.
    """
    batch_size = len(images)
    if batch_size == 0:
        raise ValueError('Empty batch.')
    split = batch_size // 2
    if split == 0:
        # Batch size 1 edge case: use Clean-APR with itself (identity)
        apr_imgs = clean_apr_mix(images, generator=generator, partner_images=images, mean=mean, std=std)
        return apr_imgs, {'split': 0, 'lam': 1.0, 'other_targets': targets}

    # First half: RegMixup paired against randomly permuted clean images from the full batch
    perm_mix = torch.randperm(batch_size, generator=generator, device=images.device)[:split]
    # Matches src/sure_training.py:mixup_data (numpy RNG is seeded and persisted in resume.pt)
    lam = float((np.random if beta_rng is None else beta_rng).beta(mixup_beta, mixup_beta))

    mix_imgs = lam * images[:split] + (1.0 - lam) * images[perm_mix]
    other_targets = targets[perm_mix]

    # Second half: Clean-APR paired against randomly permuted clean images from the full batch
    perm_apr = torch.randperm(batch_size, generator=generator, device=images.device)[:batch_size - split]
    apr_imgs = clean_apr_mix(images[split:], generator=generator, partner_images=images[perm_apr],
                             mean=mean, std=std)

    aux_images = torch.cat((mix_imgs, apr_imgs), dim=0)
    return aux_images, {'split': split, 'lam': lam, 'other_targets': other_targets}


# ---------------------------------------------------------------------------
# M2: SIRC Post-Hoc Double Scoring (Xia & Bouganis, ACCV 2022)
# ---------------------------------------------------------------------------

def fit_clean_centroids(features: np.ndarray, targets: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Compute per-class feature centroids strictly on clean training data."""
    feats = np.asarray(features, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.int64)
    if feats.ndim != 2 or len(feats) != len(labels) or len(feats) == 0:
        raise ValueError('features (N, D) and targets (N,) must be aligned and nonempty.')
    centroids = np.zeros((num_classes, feats.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        mask = labels == c
        if not np.any(mask):
            raise ValueError(f'Class {c} has zero samples in clean training features.')
        centroids[c] = feats[mask].mean(axis=0)
    return centroids


def sirc_shift_scores(features: np.ndarray, centroids: np.ndarray) -> dict[str, np.ndarray]:
    """Compute larger-is-more-in-distribution geometric shift scores from pre-head features."""
    feats = np.asarray(features, dtype=np.float64)
    cents = np.asarray(centroids, dtype=np.float64)
    norms = np.linalg.norm(feats, axis=1)
    # Negative L2 distance to nearest clean class centroid
    # ||h - mu||^2 = ||h||^2 + ||mu||^2 - 2 h @ mu^T
    sq_dists = (np.sum(feats * feats, axis=1, keepdims=True)
                + np.sum(cents * cents, axis=1)[None, :]
                - 2.0 * (feats @ cents.T))
    min_dist = np.sqrt(np.maximum(sq_dists.min(axis=1), 0.0))
    return {'sirc_norm': norms, 'sirc_centroid': -min_dist}


def calibrate_sirc_gate(val_shift: np.ndarray) -> dict[str, float]:
    """Freeze SIRC gate parameters (a, b) strictly from clean validation shift scores."""
    vals = np.asarray(val_shift, dtype=np.float64)
    if vals.ndim != 1 or len(vals) < 2 or not np.isfinite(vals).all():
        raise ValueError('Validation shift scores must be a finite 1D array with >= 2 elements.')
    mean = float(vals.mean())
    std = float(vals.std(ddof=0))
    if std <= 1e-12:
        raise ValueError('Degenerate zero-variance validation shift scores.')
    return {'mean': mean, 'std': std, 'a': 1.0 / std, 'b': mean - std}


def sirc_risk_scores(probabilities: np.ndarray, shift_scores: np.ndarray,
                     a: float, b: float) -> np.ndarray:
    """Compute SIRC risk score (higher = riskier) preserving predicted class and clean MSP ordering.

    R_SIRC(x) = max(1 - MSP(x), 1e-12) * (1 + exp(clip(-a * (s2(x) - b), -30, 30)))
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    s2 = np.asarray(shift_scores, dtype=np.float64)
    if probs.ndim != 2 or s2.shape != (len(probs),):
        raise ValueError('probabilities (N, C) and shift_scores (N,) must align.')
    if not (np.isfinite(probs).all() and np.isfinite(s2).all()):
        raise ValueError('Non-finite inputs to sirc_risk_scores.')
    msp = probs.max(axis=1)
    base_risk = np.maximum(1.0 - msp, 1e-12)
    exponent = np.clip(-float(a) * (s2 - float(b)), -30.0, 30.0)
    return base_risk * (1.0 + np.exp(exponent))


# ---------------------------------------------------------------------------
# M3: ELogitNorm (Ding et al., CVPR 2026) & Friendly-LookSAM
# ---------------------------------------------------------------------------

def elogitnorm_scale(logits: torch.Tensor, fc_weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute per-sample average distance to competing decision boundaries D(z) (Eq. 7, CVPR 2026)."""
    num_classes = logits.shape[1]
    if num_classes < 2 or fc_weight.shape[0] != num_classes:
        raise ValueError('fc_weight shape (C, D) must match logits (N, C) with C >= 2.')
    w_diff = fc_weight.unsqueeze(1) - fc_weight.unsqueeze(0)  # (C, C, D)
    denom = torch.linalg.norm(w_diff, dim=2).clamp_min(eps)
    eye = torch.eye(num_classes, device=fc_weight.device, dtype=torch.bool)
    denom = torch.where(eye, torch.ones_like(denom), denom)

    values, nn_idx = logits.max(dim=1)
    gaps = (values.unsqueeze(1) - logits).abs()
    # Entry at nn_idx has gap == 0, so sum / (C - 1) is exact average over i != f_max
    scale = (gaps / denom[nn_idx]).sum(dim=1, keepdim=True) / float(num_classes - 1)
    return scale.clamp_min(1e-6)


def elogitnorm_scaled_logits(logits: torch.Tensor, fc_weight: torch.Tensor) -> torch.Tensor:
    """Return boundary-distance-scaled logits f / D(z) (preserves argmax class)."""
    return logits / elogitnorm_scale(logits, fc_weight)


def elogitnorm_cross_entropy(logits: torch.Tensor, fc_weight: torch.Tensor,
                             targets: torch.Tensor, reduction: str = 'mean') -> torch.Tensor:
    """Hyperparameter-free ELogitNorm cross-entropy loss (Eq. 8, CVPR 2026)."""
    scaled = elogitnorm_scaled_logits(logits, fc_weight)
    return F.cross_entropy(scaled, targets, reduction=reduction)


def build_elogitnorm_model() -> nn.Module:
    """CIFAR-adapted ResNet-18 with standard linear classifier head for ELogitNorm."""
    return build_classifier()


class FriendlyLookSAM:
    """Friendly-SAM (CVPR 2024) accelerated by LookSAM periodic reuse (CVPR 2022).

    - On full SAM steps (`step % period == 0`):
        1. Perturb weights using Friendly-SAM direction d_t = g_t - sigma * m_{t-1},
           then update EMA m_t = beta * m_{t-1} + (1 - beta) * g_t.
        2. Evaluate gradient g_s at w + eps, restore w.
        3. Cache per-parameter orthogonal sharpness component g_v of g_s relative to g_t.
        4. Apply optimizer step with g_s.
    - On reuse steps (`step % period != 0`):
        1. Single forward/backward gives g_t; also update EMA m_t.
        2. Replace param.grad with g_t + alpha * (||g_t|| / (||g_v|| + eps)) * g_v.
        3. Apply optimizer step.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.05,
                 beta: float = 0.9, sigma: float = 1.0, period: int = 5, alpha: float = 0.1):
        if period < 1:
            raise ValueError('LookSAM period must be >= 1.')
        self.optimizer = optimizer
        self.rho = float(rho)
        self.beta = float(beta)
        self.sigma = float(sigma)
        self.period = int(period)
        self.alpha = float(alpha)
        self.step_count = 0
        self.original: dict[nn.Parameter, torch.Tensor] = {}
        self.first_grad: dict[nn.Parameter, torch.Tensor] = {}
        self.grad_ema: dict[nn.Parameter, torch.Tensor] = {}
        self.gv_cache: dict[nn.Parameter, torch.Tensor] = {}

    def _params_with_grad(self) -> list[nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group['params'] if p.grad is not None]

    def _ordered_params(self) -> list[nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group['params']]

    def is_full_sam_step(self) -> bool:
        return (self.step_count % self.period) == 0

    @torch.no_grad()
    def first_step(self) -> torch.Tensor:
        """Apply Friendly-SAM ascent perturbation on a full SAM step."""
        if self.original:
            raise RuntimeError('A preceding FriendlyLookSAM perturbation was not restored.')
        params = self._params_with_grad()
        if not params:
            raise RuntimeError('No gradients found in FriendlyLookSAM.first_step.')
        directions = []
        self.first_grad.clear()
        for p in params:
            g = p.grad.detach()
            self.first_grad[p] = g.clone()
            ema_prev = self.grad_ema.get(p)
            d = g if ema_prev is None else (g - self.sigma * ema_prev)
            directions.append(d)
            if ema_prev is None:
                self.grad_ema[p] = g.clone()
            else:
                ema_prev.mul_(self.beta).add_(g, alpha=1.0 - self.beta)

        norm = torch.stack([d.norm(2) for d in directions]).norm(2)
        scale = self.rho / (norm + 1e-12)
        for p, d in zip(params, directions):
            self.original[p] = p.detach().clone()
            p.add_(d * scale)
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    @torch.no_grad()
    def second_step(self) -> None:
        """Restore weights, update LookSAM orthogonal component g_v, and step optimizer."""
        if not self.original:
            raise RuntimeError('FriendlyLookSAM.second_step requires a preceding first_step.')
        for p, value in self.original.items():
            p.copy_(value)
        self.original.clear()

        for p, g0 in self.first_grad.items():
            if p.grad is None:
                continue
            gs = p.grad.detach()
            g0_norm_sq = torch.sum(g0 * g0)
            if g0_norm_sq > 1e-24:
                proj = torch.sum(gs * g0) / g0_norm_sq
                gv = gs - proj * g0
            else:
                gv = torch.zeros_like(gs)
            self.gv_cache[p] = gv.clone()
        self.first_grad.clear()

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step_count += 1

    @torch.no_grad()
    def look_step(self) -> torch.Tensor:
        """Single-forward LookSAM reuse step using cached orthogonal sharpness component."""
        if self.original:
            raise RuntimeError('Cannot run look_step while a perturbation is active.')
        params = self._params_with_grad()
        if not params:
            raise RuntimeError('No gradients found in FriendlyLookSAM.look_step.')
        grad_norm = torch.stack([p.grad.detach().norm(2) for p in params]).norm(2)
        for p in params:
            g = p.grad.detach()
            ema_prev = self.grad_ema.get(p)
            if ema_prev is None:
                self.grad_ema[p] = g.clone()
            else:
                ema_prev.mul_(self.beta).add_(g, alpha=1.0 - self.beta)

            gv = self.gv_cache.get(p)
            if gv is not None:
                g_n = g.norm(2)
                gv_n = gv.norm(2)
                ratio = torch.where(gv_n > 1e-12, self.alpha * (g_n / gv_n.clamp_min(1e-12)), torch.zeros_like(g_n))
                p.grad.add_(gv * ratio)

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step_count += 1
        return grad_norm

    def state_dict(self) -> dict:
        ordered = self._ordered_params()
        return {
            'step_count': self.step_count,
            'grad_ema': [self.grad_ema[p].detach().cpu().clone() if p in self.grad_ema else None for p in ordered],
            'gv_cache': [self.gv_cache[p].detach().cpu().clone() if p in self.gv_cache else None for p in ordered],
        }

    def load_state_dict(self, state: dict) -> None:
        ordered = self._ordered_params()
        if len(state['grad_ema']) != len(ordered) or len(state['gv_cache']) != len(ordered):
            raise ValueError('FriendlyLookSAM state_dict parameter count mismatch.')
        self.step_count = int(state['step_count'])
        self.original.clear()
        self.first_grad.clear()
        self.grad_ema.clear()
        self.gv_cache.clear()
        for p, ema, gv in zip(ordered, state['grad_ema'], state['gv_cache']):
            if ema is not None:
                self.grad_ema[p] = ema.to(device=p.device, dtype=p.dtype)
            if gv is not None:
                self.gv_cache[p] = gv.to(device=p.device, dtype=p.dtype)
