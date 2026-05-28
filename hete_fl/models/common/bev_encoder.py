"""
LiDAR BEV encoder based on ResNet-18.

Accepts single-channel BEV height maps and extracts features.
Used by TransFuser, InterFuser, LAV, ReasonNet.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class BEVEncoder(nn.Module):
    """
    ResNet-18 based encoder for LiDAR BEV images.

    Input: [B, 1, 128, 128] height-encoded BEV
    Output: [B, 512, 4, 4] feature maps
    """

    def __init__(self, in_channels: int = 1, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)

        # Modify first conv to accept 1 channel instead of 3
        # Average the pretrained RGB weights → single channel
        old_conv = model.conv1
        new_conv = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        self.conv1 = new_conv

        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 1, 128, 128] LiDAR BEV
        Returns:
            [B, 512, 4, 4] features
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class BEVEncoderMultiscale(nn.Module):
    """
    ResNet-18 BEV encoder that returns features at 4 scales.
    For TransFuser multi-scale fusion.
    """

    def __init__(self, in_channels: int = 1, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)

        old_conv = model.conv1
        new_conv = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))

        self.stem = nn.Sequential(new_conv, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1  # [64, H/4, W/4]
        self.layer2 = model.layer2  # [128, H/8, W/8]
        self.layer3 = model.layer3  # [256, H/16, W/16]
        self.layer4 = model.layer4  # [512, H/32, W/32]

    def forward(self, x: torch.Tensor):
        """Returns (f1, f2, f3, f4) at 4 scales."""
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f1, f2, f3, f4
