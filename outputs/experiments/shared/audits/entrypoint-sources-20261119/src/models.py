"""ResNet-18 with a stem suitable for 32 x 32 CIFAR images."""

from torch import nn
from torchvision.models import ResNet, resnet18


def build_classifier() -> ResNet:
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
