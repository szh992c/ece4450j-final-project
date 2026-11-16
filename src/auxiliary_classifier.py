"""Small independently initialized CIFAR ResNet-20 for auxiliary disagreement."""

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.shortcut = (nn.Identity() if incoming == outgoing and stride == 1 else
                         nn.Sequential(nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(outgoing)))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out))+self.shortcut(x))


class AuxiliaryResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        blocks = []
        incoming = 16
        for stage, outgoing in enumerate((16, 32, 64)):
            for block in range(3):
                stride = 2 if stage and block == 0 else 1
                blocks.append(ResidualBlock(incoming, outgoing, stride))
                incoming = outgoing
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean(dim=(2, 3)))


def build_auxiliary():
    return AuxiliaryResNet20()


def training_views(pixels):
    """GPU/CPU batched equivalents of zero-pad random crop and horizontal flip."""
    if pixels.ndim != 4 or pixels.shape[1:] != (3, 32, 32):
        raise ValueError('Expected NCHW CIFAR pixels.')
    n = len(pixels)
    padded = F.pad(pixels.float()/255, (4, 4, 4, 4))
    offsets = torch.randint(0, 9, (n, 2), device=pixels.device)
    position = torch.arange(32, device=pixels.device)
    index = ((offsets[:, 0, None, None]+position[None, :, None])*40
             + offsets[:, 1, None, None]+position[None, None, :]).reshape(n, 1, 1024)
    cropped = padded.flatten(2).gather(2, index.expand(n, 3, 1024)).reshape(n, 3, 32, 32)
    flip = torch.rand((n, 1, 1, 1), device=pixels.device) < .5
    return torch.where(flip, cropped.flip(-1), cropped)*2-1
