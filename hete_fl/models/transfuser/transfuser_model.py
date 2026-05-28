"""
TransFuser — CVPR 2021 / PAMI 2023.

Multi-modal sensor fusion using Transformers.
ResNet-34 (image) + ResNet-18 (LiDAR BEV) with cross-attention
fusion at multiple scales.

Reference: https://github.com/autonomousvision/transfuser
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import (
    build_resnet34_multiscale, build_resnet18_multiscale,
)
from hete_fl.models.common.gru_decoder import GRUWaypointDecoder


class TransFuserFusionBlock(nn.Module):
    """Cross-attention fusion between image and LiDAR features at one scale."""

    def __init__(self, channels: int, nhead: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=nhead, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, img_feat: torch.Tensor,
                lid_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_feat: [B, C, H1, W1] image features
            lid_feat: [B, C, H2, W2] LiDAR features
        Returns:
            [B, C, H1, W1] fused image features
        """
        B, C, H, W = img_feat.shape

        # Flatten spatial dims to sequence
        img_tokens = img_feat.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
        lid_tokens = lid_feat.flatten(2).permute(0, 2, 1)  # [B, H2*W2, C]

        # Cross-attention: image queries attend to LiDAR keys/values
        attn_out, _ = self.attn(img_tokens, lid_tokens, lid_tokens)
        img_tokens = self.norm1(img_tokens + attn_out)
        img_tokens = self.norm2(img_tokens + self.ffn(img_tokens))

        return img_tokens.permute(0, 2, 1).view(B, C, H, W)


class TransFuserNet(nn.Module):
    """
    TransFuser network architecture.

    Input:
        image: [B, 3, 256, 256] front camera
        lidar_bev: [B, 1, 128, 128] height-encoded BEV
        speed: [B, 1] normalized speed
    Output:
        waypoints: [B, 5, 2]
    """

    def __init__(self, num_waypoints: int = 5, pretrained: bool = True):
        super().__init__()

        # Image backbone (ResNet-34, multiscale)
        img_stem, img_l1, img_l2, img_l3, img_l4 = \
            build_resnet34_multiscale(pretrained=pretrained)
        self.img_stem = img_stem
        self.img_layer1 = img_l1
        self.img_layer2 = img_l2
        self.img_layer3 = img_l3
        self.img_layer4 = img_l4

        # LiDAR backbone (ResNet-18, multiscale, 1-channel input)
        from hete_fl.models.common.bev_encoder import BEVEncoderMultiscale
        self.lidar_backbone = BEVEncoderMultiscale(
            in_channels=1, pretrained=pretrained
        )

        # Cross-attention fusion at each scale
        # Note: ResNet-34 and ResNet-18 have same channel dims at each layer
        self.fusion1 = TransFuserFusionBlock(64, nhead=4)
        self.fusion2 = TransFuserFusionBlock(128, nhead=4)
        self.fusion3 = TransFuserFusionBlock(256, nhead=4)
        self.fusion4 = TransFuserFusionBlock(512, nhead=4)

        # Pool final features
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Speed embedding
        self.speed_emb = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
        )

        # Waypoint decoder
        self.decoder = GRUWaypointDecoder(
            input_dim=512 + 64,
            hidden_dim=256,
            num_waypoints=num_waypoints,
        )

    def forward(self, image: torch.Tensor, lidar_bev: torch.Tensor,
                speed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: [B, 3, 256, 256]
            lidar_bev: [B, 1, 128, 128]
            speed: [B, 1]
        Returns:
            waypoints: [B, 5, 2]
        """
        # Image features at 4 scales
        x_img = self.img_stem(image)
        i1 = self.img_layer1(x_img)
        i2 = self.img_layer2(i1)
        i3 = self.img_layer3(i2)
        i4 = self.img_layer4(i3)

        # LiDAR features at 4 scales
        l1, l2, l3, l4 = self.lidar_backbone(lidar_bev)

        # Fuse at each scale (image queries attend to LiDAR)
        i1 = self.fusion1(i1, l1)
        i2 = self.fusion2(i2, l2)
        i3 = self.fusion3(i3, l3)
        i4 = self.fusion4(i4, l4)

        # Pool final fused features
        feat = self.pool(i4).flatten(1)  # [B, 512]

        # Speed
        spd = self.speed_emb(speed)
        fused = torch.cat([feat, spd], dim=1)  # [B, 576]

        return self.decoder(fused)
