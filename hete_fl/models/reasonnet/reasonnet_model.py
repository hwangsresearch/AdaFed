"""
ReasonNet — CVPR 2023.

End-to-end driving with temporal and global reasoning.
Extends InterFuser-style architecture with:
- Temporal Memory Module (GRU across past K frames)
- Global Reasoning Module (self-attention for object interactions)

Reference: https://github.com/opendilab/DOS
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet50
from hete_fl.models.common.bev_encoder import BEVEncoder
from hete_fl.models.common.transformer import (
    StandardTransformerEncoder,
    StandardTransformerDecoder,
)


class TemporalMemoryModule(nn.Module):
    """
    Processes temporal information across multiple frames.

    Maintains a memory bank of past frame tokens and uses GRU
    to aggregate temporal context.
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.gru = nn.GRU(
            input_size=d_model, hidden_size=d_model,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, current_tokens: torch.Tensor,
                memory_tokens: torch.Tensor | None) -> torch.Tensor:
        """
        Args:
            current_tokens: [B, L, D] current frame tokens
            memory_tokens: [B, L, D] previous frame tokens (or None)
        Returns:
            [B, L, D] temporally enriched tokens
        """
        if memory_tokens is None:
            return current_tokens

        # Stack current and memory along time dimension
        # GRU processes each token position across time
        B, L, D = current_tokens.shape
        # [B*L, 2, D] — 2 time steps per token
        seq = torch.stack([memory_tokens, current_tokens], dim=2)
        seq = seq.view(B * L, 2, D)

        out, _ = self.gru(seq)
        # Take last time step output
        enriched = out[:, -1, :].view(B, L, D)
        return self.norm(enriched + current_tokens)


class GlobalReasoningModule(nn.Module):
    """
    Models interactions between all detected entities.
    Self-attention for occlusion detection and global context.
    """

    def __init__(self, d_model: int = 256, nhead: int = 8, num_layers: int = 3):
        super().__init__()
        self.encoder = StandardTransformerEncoder(
            d_model=d_model, nhead=nhead, num_layers=num_layers,
            dim_ff=1024,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


class ReasonNetNet(nn.Module):
    """
    ReasonNet network architecture.

    Input:
        front_camera: [B, 3, 256, 256]
        left_camera: [B, 3, 256, 256]
        right_camera: [B, 3, 256, 256]
        lidar_bev: [B, 1, 128, 128]
        speed: [B, 1]
        prev_tokens: [B, L, D] or None (from previous frame)
    Output:
        waypoints: [B, 5, 2]
        current_tokens: [B, L, D] (to store for next frame)
    """

    def __init__(self, num_waypoints: int = 5, d_model: int = 256,
                 pretrained: bool = True):
        super().__init__()
        self.d_model = d_model

        # Shared image backbone
        self.img_backbone = build_resnet50(pretrained=pretrained)
        self.img_pool = nn.AdaptiveAvgPool2d(4)
        self.img_proj = nn.Linear(2048, d_model)

        # LiDAR backbone
        self.lidar_backbone = BEVEncoder(in_channels=1, pretrained=pretrained)
        self.lidar_pool = nn.AdaptiveAvgPool2d(4)
        self.lidar_proj = nn.Linear(512, d_model)

        # Speed embedding
        self.speed_emb = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(inplace=True),
        )

        # Temporal memory
        self.temporal = TemporalMemoryModule(d_model=d_model)

        # Global reasoning
        self.global_reasoning = GlobalReasoningModule(
            d_model=d_model, nhead=8, num_layers=3,
        )

        # Waypoint decoder
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=2, dim_ff=1024,
            num_queries=num_waypoints,
        )
        self.wp_head = nn.Linear(d_model, 2)

    def _encode_view(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.img_backbone(image)
        feat = self.img_pool(feat)
        tokens = feat.flatten(2).permute(0, 2, 1)
        return self.img_proj(tokens)

    def forward(self, front: torch.Tensor, left: torch.Tensor,
                right: torch.Tensor, lidar_bev: torch.Tensor,
                speed: torch.Tensor,
                prev_tokens: torch.Tensor | None = None):
        # Encode views
        f_tokens = self._encode_view(front)
        l_tokens = self._encode_view(left)
        r_tokens = self._encode_view(right)

        # Encode LiDAR
        lid = self.lidar_backbone(lidar_bev)
        lid = self.lidar_pool(lid)
        lid_tokens = lid.flatten(2).permute(0, 2, 1)
        lid_tokens = self.lidar_proj(lid_tokens)

        # Concatenate
        all_tokens = torch.cat(
            [f_tokens, l_tokens, r_tokens, lid_tokens], dim=1
        )

        # Add speed
        spd = self.speed_emb(speed).unsqueeze(1)
        all_tokens = all_tokens + spd

        # Temporal reasoning (aggregate with previous frame)
        all_tokens = self.temporal(all_tokens, prev_tokens)

        # Global reasoning (self-attention)
        reasoned = self.global_reasoning(all_tokens)

        # Decode waypoints
        decoded = self.decoder(reasoned)
        waypoints = self.wp_head(decoded)

        return waypoints, all_tokens.detach()
