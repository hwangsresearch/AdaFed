"""
TCP (Trajectory-guided Control Prediction) — NeurIPS 2022.

Camera-only end-to-end driving model.
ResNet-34 backbone → GRU trajectory decoder + MLP control head.

Reference: https://github.com/OpenDriveLab/TCP
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet34
from hete_fl.models.common.gru_decoder import GRUWaypointDecoder


class TCPNet(nn.Module):
    """
    TCP network architecture.

    Input: front camera [B, 3, 256, 256] + speed [B, 1]
    Output:
        waypoints: [B, 5, 2] in vehicle-local coords
        control: [B, 3] (throttle, steer, brake)
    """

    def __init__(self, num_waypoints: int = 5, pretrained: bool = True):
        super().__init__()

        # Image backbone: ResNet-34 → [B, 512, 8, 8]
        self.backbone = build_resnet34(pretrained=pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Speed embedding
        self.speed_emb = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
        )

        # Trajectory branch: GRU decoder
        feature_dim = 512 + 64  # backbone + speed
        self.trajectory_decoder = GRUWaypointDecoder(
            input_dim=feature_dim,
            hidden_dim=256,
            num_waypoints=num_waypoints,
        )

        # Control branch: direct control prediction
        self.control_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 3),  # throttle, steer, brake
        )

    def forward(self, image: torch.Tensor,
                speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image: [B, 3, 256, 256] RGB
            speed: [B, 1] normalized speed (speed_kmh / 40.0)
        Returns:
            waypoints: [B, 5, 2]
            control: [B, 3] (throttle, steer, brake)
        """
        # Extract features
        feat = self.backbone(image)         # [B, 512, 8, 8]
        feat = self.pool(feat).flatten(1)   # [B, 512]

        # Speed embedding
        spd = self.speed_emb(speed)  # [B, 64]

        # Fuse
        fused = torch.cat([feat, spd], dim=1)  # [B, 576]

        # Trajectory prediction
        waypoints = self.trajectory_decoder(fused)  # [B, 5, 2]

        # Control prediction
        control = self.control_head(fused)  # [B, 3]
        control = torch.sigmoid(control)    # bound to [0, 1]

        return waypoints, control
