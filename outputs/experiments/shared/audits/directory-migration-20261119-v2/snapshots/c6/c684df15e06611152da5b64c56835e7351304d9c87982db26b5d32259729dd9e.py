"""Independent-member probability aggregation and distribution-matched CIFAR crops."""

import numpy as np
import torch
import torch.nn.functional as F


def mean_member_probabilities(logits):
    """Average softmax probabilities, never logits; shape [members, images, classes]."""
    values = np.asarray(logits, dtype=np.float64)
    if (values.ndim != 3 or min(values.shape[:2]) < 1 or values.shape[2] < 2
            or not np.isfinite(values).all()):
        raise ValueError('Expected finite nonempty member logits with at least two classes.')
    shifted = values - values.max(axis=2, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    return probabilities.mean(axis=0)


def gpu_cifar_augmentation(pixels, generator):
    """Zero-pad/crop/flip uint8 NCHW pixels before the fixed [-1,1] normalization."""
    if (pixels.ndim != 4 or pixels.shape[1:] != (3, 32, 32)
            or pixels.dtype != torch.uint8 or len(pixels) == 0):
        raise ValueError('Expected nonempty uint8 NCHW CIFAR pixels.')
    n = len(pixels)
    padded = F.pad(pixels, (4, 4, 4, 4), value=0)
    top = torch.randint(9, (n, 1, 1), generator=generator, device=pixels.device)
    left = torch.randint(9, (n, 1, 1), generator=generator, device=pixels.device)
    rows = top + torch.arange(32, device=pixels.device)[None, :, None]
    columns = left + torch.arange(32, device=pixels.device)[None, None, :]
    indices = (rows * 40 + columns).reshape(n, 1, 1024).expand(-1, 3, -1)
    cropped = padded.flatten(2).gather(2, indices).reshape(n, 3, 32, 32)
    flipped = torch.rand(n, 1, 1, 1, generator=generator, device=pixels.device) < .5
    cropped = torch.where(flipped, cropped.flip(-1), cropped)
    return (cropped.to(torch.float32) / 255 - .5) / .5


def normalize_cifar(pixels):
    return (pixels.to(torch.float32) / 255 - .5) / .5
