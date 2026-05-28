"""
VAD (Vectorized Scene Representation for Efficient Autonomous Driving) — ICCV 2023.

Single front camera → ResNet-50 → BEV lift → vectorized scene
→ planning trajectory.

Adapted from 6-camera surround to single front camera.
Uses simplified LSS-style BEV projection instead of BEVFormer.

Reference: https://github.com/hustvl/VAD
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet50
from hete_fl.models.common.bev_lift import SimpleBEVLift
from hete_fl.models.common.transformer import StandardTransformerDecoder


class VectorizedMapHead(nn.Module):
    """Predicts vectorized lane elements from BEV features (auxiliary)."""

    def __init__(self, bev_channels: int = 256, d_model: int = 256,
                 num_map_queries: int = 20, num_points: int = 10):
        super().__init__()
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_channels, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=2, dim_ff=512,
            num_queries=num_map_queries,
        )
        self.point_head = nn.Linear(d_model, num_points * 2)
        self.num_points = num_points

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev: [B, C, H, W] BEV features
        Returns:
            [B, num_queries, num_points, 2] polyline points
        """
        tokens = self.bev_proj(bev).flatten(2).permute(0, 2, 1)
        decoded = self.decoder(tokens)
        points = self.point_head(decoded)
        return points.view(-1, decoded.size(1), self.num_points, 2)


class MotionQueryDecoder(nn.Module):
    """Predicts agent future motions from BEV features (auxiliary)."""

    def __init__(self, bev_channels: int = 256, d_model: int = 256,
                 num_agents: int = 8, num_future: int = 5):
        super().__init__()
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_channels, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=2, dim_ff=512,
            num_queries=num_agents,
        )
        self.motion_head = nn.Linear(d_model, num_future * 2)
        self.num_future = num_future

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        tokens = self.bev_proj(bev).flatten(2).permute(0, 2, 1)
        decoded = self.decoder(tokens)
        motions = self.motion_head(decoded)
        return motions.view(-1, decoded.size(1), self.num_future, 2)


class VADNet(nn.Module):
    """
    VAD network architecture (single front camera adaptation).

    Input:
        image: [B, 3, 256, 256] front camera
        speed: [B, 1]
    Output:
        waypoints: [B, 5, 2]
    """

    def __init__(self, num_waypoints: int = 5, bev_size: int = 32,
                 pretrained: bool = True):
        super().__init__()

        # Image backbone
        self.backbone = build_resnet50(pretrained=pretrained)

        # BEV lift: image features → BEV features
        self.bev_lift = SimpleBEVLift(
            in_channels=2048, context_channels=128,
            depth_bins=32, bev_channels=256, bev_size=bev_size,
        )

        # Vectorized map head (auxiliary)
        self.map_head = VectorizedMapHead(
            bev_channels=256, d_model=256, num_map_queries=20,
        )

        # Motion prediction (auxiliary)
        self.motion_head = MotionQueryDecoder(
            bev_channels=256, d_model=256, num_agents=8,
        )

        # Planning decoder
        self.plan_bev_proj = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.plan_decoder = StandardTransformerDecoder(
            d_model=256, nhead=8, num_layers=2, dim_ff=1024,
            num_queries=num_waypoints,
        )

        # Speed embedding injected into planning queries
        self.speed_emb = nn.Sequential(
            nn.Linear(1, 256),
            nn.ReLU(inplace=True),
        )

        self.wp_head = nn.Linear(256, 2)

    def forward(self, image: torch.Tensor,
                speed: torch.Tensor) -> torch.Tensor:
        # Extract image features
        feat = self.backbone(image)  # [B, 2048, 8, 8]

        # Lift to BEV
        bev = self.bev_lift(feat)  # [B, 256, 32, 32]

        # Planning
        plan_tokens = self.plan_bev_proj(bev).flatten(2).permute(0, 2, 1)
        decoded = self.plan_decoder(plan_tokens)  # [B, 5, 256]

        # Add speed info
        spd = self.speed_emb(speed).unsqueeze(1)
        decoded = decoded + spd

        waypoints = self.wp_head(decoded)  # [B, 5, 2]
        return waypoints
