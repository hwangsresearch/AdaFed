"""
LAV (Learning from All Vehicles) — CVPR 2022.

Camera + LiDAR with late fusion and MLP waypoint prediction.
Simpler architecture compared to Transformer-based models.

Reference: https://github.com/dotchen/LAV
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet34
from hete_fl.models.common.bev_encoder import BEVEncoder


class LAVNet(nn.Module):
    """
    LAV network architecture (simplified).

    Input:
        image: [B, 3, 256, 256] front camera
        lidar_bev: [B, 1, 128, 128] BEV height map
        speed: [B, 1]
    Output:
        waypoints: [B, 5, 2]
    """

    def __init__(self, num_waypoints: int = 5, pretrained: bool = True):
        super().__init__()

        # Image backbone
        self.img_backbone = build_resnet34(pretrained=pretrained)
        self.img_pool = nn.AdaptiveAvgPool2d(1)

        # LiDAR backbone
        self.lidar_backbone = BEVEncoder(in_channels=1, pretrained=pretrained)
        self.lidar_conv = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.lidar_pool = nn.AdaptiveAvgPool2d(1)

        # Speed embedding
        self.speed_emb = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
        )

        # Late fusion MLP
        # img: 512 + lidar: 128 + speed: 64 = 704
        self.fusion_mlp = nn.Sequential(
            nn.Linear(704, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
        )

        # Waypoint head: predict all waypoints at once
        self.wp_head = nn.Linear(256, num_waypoints * 2)
        self.num_waypoints = num_waypoints

        # Auxiliary: BEV occupancy prediction
        self.occ_head = nn.Sequential(
            nn.ConvTranspose2d(512, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor, lidar_bev: torch.Tensor,
                speed: torch.Tensor) -> torch.Tensor:
        # Image features
        img_feat = self.img_backbone(image)      # [B, 512, 8, 8]
        img_vec = self.img_pool(img_feat).flatten(1)  # [B, 512]

        # LiDAR features
        lid_feat = self.lidar_backbone(lidar_bev)  # [B, 512, 4, 4]
        lid_refined = self.lidar_conv(lid_feat)    # [B, 128, 4, 4]
        lid_vec = self.lidar_pool(lid_refined).flatten(1)  # [B, 128]

        # Speed
        spd = self.speed_emb(speed)  # [B, 64]

        # Late fusion
        fused = torch.cat([img_vec, lid_vec, spd], dim=1)  # [B, 704]
        h = self.fusion_mlp(fused)  # [B, 256]

        # Waypoints
        wp_flat = self.wp_head(h)  # [B, 10]
        waypoints = wp_flat.view(-1, self.num_waypoints, 2)

        return waypoints
