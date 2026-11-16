"""ConfidNet TCP head and a frozen-teacher ResNet adaptation.

Head topology/loss adapted from Valeo ConfidNet (Copyright 2019 Valeo,
Apache-2.0; see third_party/confidnet/upstream/LICENSE). Changes: explicit
teacher detach, architecture-independent BN freezing, and ResNet interface.
"""

import copy
import torch
from torch import nn
import torch.nn.functional as F


class ConfidNetHead(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.uncertainty1 = nn.Linear(input_dim, 400)
        self.uncertainty2 = nn.Linear(400, 400)
        self.uncertainty3 = nn.Linear(400, 400)
        self.uncertainty4 = nn.Linear(400, 400)
        self.uncertainty5 = nn.Linear(400, 1)

    def forward(self, features):
        x = F.relu(self.uncertainty1(features))
        x = F.relu(self.uncertainty2(x))
        x = F.relu(self.uncertainty3(x))
        x = F.relu(self.uncertainty4(x))
        return self.uncertainty5(x)


def tcp_loss(class_logits, confidence_logits, targets, weighting=1.):
    probabilities = F.softmax(class_logits.detach(), dim=1)
    tcp = probabilities.gather(1, targets[:, None]).squeeze(1)
    confidence = torch.sigmoid(confidence_logits).reshape(-1)
    weights = torch.ones_like(confidence)
    weights[probabilities.argmax(dim=1) != targets] *= weighting
    return (weights*(confidence-tcp).square()).mean()


def freeze_batchnorm(module):
    for layer in module.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
            layer.momentum = 0.


def confidence_train_mode(teacher, head, encoder=None):
    teacher.eval().requires_grad_(False)
    head.train()
    if encoder is not None:
        encoder.train()
        freeze_batchnorm(encoder)
        for layer in encoder.modules():
            if isinstance(layer, nn.modules.dropout._DropoutNd):
                layer.eval()


def frozen_teacher_forward(teacher, images):
    captured = []
    handle = teacher.fc.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    try:
        with torch.no_grad():
            logits = teacher(images)
        if len(captured) != 1:
            raise RuntimeError('Expected one final-layer feature tensor.')
        return logits.detach(), captured[0]
    finally:
        handle.remove()


def clone_encoder(teacher):
    encoder = copy.deepcopy(teacher)
    encoder.fc = nn.Identity()
    encoder.requires_grad_(True)
    freeze_batchnorm(encoder)
    return encoder


def geometric_augmentation(pixels, angles=None, flips=None):
    """Per-image flip then center rotation, matching nearest-neighbor torchvision."""
    if pixels.ndim != 4 or pixels.shape[1:] != (3, 32, 32) or pixels.dtype != torch.uint8:
        raise ValueError('Expected NCHW uint8 CIFAR images.')
    n, device = len(pixels), pixels.device
    if angles is None:
        angles = torch.rand(n, device=device)*30-15
    if flips is None:
        flips = torch.rand(n, device=device) < .5
    angles = torch.as_tensor(angles, dtype=torch.float32, device=device)
    flips = torch.as_tensor(flips, dtype=torch.bool, device=device)
    if angles.shape != (n,) or flips.shape != (n,) or not torch.isfinite(angles).all():
        raise ValueError('One finite angle and flip flag per image is required.')
    x = pixels.float()/255
    x = torch.where(flips[:, None, None, None], x.flip(-1), x)
    radians = angles*torch.pi/180
    theta = torch.zeros((n, 2, 3), dtype=torch.float32, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(radians)
    theta[:, 0, 1] = -torch.sin(radians)
    theta[:, 1, 0] = torch.sin(radians)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='nearest', padding_mode='zeros', align_corners=False)


def normalize_pixels(pixels):
    return pixels*2-1
