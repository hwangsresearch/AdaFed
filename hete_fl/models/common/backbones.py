"""
ResNet backbone builders with ImageNet pretrained weights.

Provides feature extractors (no FC head) for driving models.
All use torchvision's built-in weights — no external dependencies.
"""

import torch.nn as nn
from torchvision.models import (
    resnet18, resnet34, resnet50,
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
)


def build_resnet34(pretrained: bool = True) -> nn.Module:
    """
    ResNet-34 feature extractor.

    Output: [B, 512, H/32, W/32]
    For 256x256 input → [B, 512, 8, 8]
    """
    weights = ResNet34_Weights.DEFAULT if pretrained else None
    model = resnet34(weights=weights)
    # Remove avgpool and fc — we want spatial feature maps
    return nn.Sequential(
        model.conv1, model.bn1, model.relu, model.maxpool,
        model.layer1, model.layer2, model.layer3, model.layer4,
    )


def build_resnet50(pretrained: bool = True) -> nn.Module:
    """
    ResNet-50 feature extractor.

    Output: [B, 2048, H/32, W/32]
    For 256x256 input → [B, 2048, 8, 8]
    """
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    return nn.Sequential(
        model.conv1, model.bn1, model.relu, model.maxpool,
        model.layer1, model.layer2, model.layer3, model.layer4,
    )


def build_resnet34_multiscale(pretrained: bool = True):
    """
    ResNet-34 that returns features at 4 scales (for TransFuser fusion).

    Returns: (stem, layer1, layer2, layer3, layer4) as separate modules.
    Scale outputs:
      layer1: [64, H/4, W/4]
      layer2: [128, H/8, W/8]
      layer3: [256, H/16, W/16]
      layer4: [512, H/32, W/32]
    """
    weights = ResNet34_Weights.DEFAULT if pretrained else None
    model = resnet34(weights=weights)
    stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
    return stem, model.layer1, model.layer2, model.layer3, model.layer4


def build_resnet18_multiscale(pretrained: bool = True):
    """ResNet-18 multiscale (for LiDAR BEV in TransFuser)."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
    return stem, model.layer1, model.layer2, model.layer3, model.layer4
