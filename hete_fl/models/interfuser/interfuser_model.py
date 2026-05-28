"""
InterFuser — CoRL 2022.

Safety-enhanced Transformer-based multi-modal sensor fusion.
ResNet-50 (shared across 3 camera views) + ResNet-18 (LiDAR BEV)
→ Transformer encoder-decoder → waypoint prediction.

Reference: https://github.com/opendilab/InterFuser
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet50
from hete_fl.models.common.bev_encoder import BEVEncoder
from hete_fl.models.common.transformer import (
    StandardTransformerEncoder,
    StandardTransformerDecoder,
)


class InterFuserNet(nn.Module):
    """
    InterFuser network architecture.

    Input:
        front_camera: [B, 3, 256, 256]
        left_camera: [B, 3, 256, 256]
        right_camera: [B, 3, 256, 256]
        lidar_bev: [B, 1, 128, 128]
        speed: [B, 1]
    Output:
        waypoints: [B, 5, 2]
    """

    def __init__(self, num_waypoints: int = 5, d_model: int = 256,
                 pretrained: bool = True):
        super().__init__()
        self.d_model = d_model

        # Shared image backbone (weight sharing across 3 views)
        self.img_backbone = build_resnet50(pretrained=pretrained)
        self.img_pool = nn.AdaptiveAvgPool2d(4)  # [2048, 4, 4] = 16 tokens per view
        self.img_proj = nn.Linear(2048, d_model)

        # LiDAR backbone
        self.lidar_backbone = BEVEncoder(in_channels=1, pretrained=pretrained)
        self.lidar_pool = nn.AdaptiveAvgPool2d(4)  # [512, 4, 4] = 16 tokens
        self.lidar_proj = nn.Linear(512, d_model)

        # Speed embedding (added to all tokens)
        self.speed_emb = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(inplace=True),
        )

        # Transformer encoder: processes all tokens together
        # 3 views × 16 tokens + 16 lidar tokens = 64 tokens
        self.encoder = StandardTransformerEncoder(
            d_model=d_model, nhead=8, num_layers=4, dim_ff=1024,
        )

        # Transformer decoder: 5 waypoint queries
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=4, dim_ff=1024,
            num_queries=num_waypoints,
        )

        # Waypoint output
        self.wp_head = nn.Linear(d_model, 2)

        # Safety head (auxiliary): hazard score
        self.safety_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def _encode_view(self, image: torch.Tensor) -> torch.Tensor:
        """Encode one camera view → tokens [B, 16, d_model]."""
        feat = self.img_backbone(image)        # [B, 2048, 8, 8]
        feat = self.img_pool(feat)             # [B, 2048, 4, 4]
        tokens = feat.flatten(2).permute(0, 2, 1)  # [B, 16, 2048]
        return self.img_proj(tokens)           # [B, 16, d_model]

    def forward(self, front: torch.Tensor, left: torch.Tensor,
                right: torch.Tensor, lidar_bev: torch.Tensor,
                speed: torch.Tensor) -> torch.Tensor:
        # Encode each camera view (shared backbone)
        front_tokens = self._encode_view(front)   # [B, 16, 256]
        left_tokens = self._encode_view(left)     # [B, 16, 256]
        right_tokens = self._encode_view(right)   # [B, 16, 256]

        # Encode LiDAR
        lid_feat = self.lidar_backbone(lidar_bev)  # [B, 512, 4, 4]
        lid_feat = self.lidar_pool(lid_feat)       # [B, 512, 4, 4]
        lid_tokens = lid_feat.flatten(2).permute(0, 2, 1)
        lid_tokens = self.lidar_proj(lid_tokens)   # [B, 16, 256]

        # Concatenate all tokens
        all_tokens = torch.cat(
            [front_tokens, left_tokens, right_tokens, lid_tokens], dim=1
        )  # [B, 64, 256]

        # Add speed embedding
        spd = self.speed_emb(speed).unsqueeze(1)  # [B, 1, 256]
        all_tokens = all_tokens + spd

        # Transformer encoder
        encoded = self.encoder(all_tokens)  # [B, 64, 256]

        # Transformer decoder with waypoint queries
        decoded = self.decoder(encoded)  # [B, 5, 256]

        # Waypoint prediction
        waypoints = self.wp_head(decoded)  # [B, 5, 2]

        return waypoints
