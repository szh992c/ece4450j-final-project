"""ResNet-18 with a stem suitable for 32 x 32 CIFAR images."""

from torch import nn
from torchvision.models import ResNet, resnet18, vgg19_bn


def build_classifier(backbone: str = 'cifar_resnet18') -> nn.Module:
    if backbone == 'author_vgg19_bn':
        # SURE model/vgg.py:vgg19bn at commit 5ce0193, random initialization.
        # Preserve torchvision's 7x7 adaptive pooling and author's p=0.2 head.
        model = vgg19_bn(weights=None)
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(p=0.2),
            nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(p=0.2),
            nn.Linear(4096, 10))
        return model
    if backbone != 'cifar_resnet18':
        raise ValueError(f'Unknown backbone: {backbone}')
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
