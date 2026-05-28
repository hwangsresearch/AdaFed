"""
UniAD (Planning-oriented Autonomous Driving) — CVPR 2023.

Full cascade: BEV → Detection → Tracking → Motion → Planning.
Adapted from 6-camera surround to single front camera with
simplified LSS-style BEV projection.

Reference: https://github.com/OpenDriveLab/UniAD
"""

import torch
import torch.nn as nn
from hete_fl.models.common.backbones import build_resnet50
from hete_fl.models.common.bev_lift import SimpleBEVLift
from hete_fl.models.common.transformer import (
    StandardTransformerEncoder,
    StandardTransformerDecoder,
)


class DetectionHead(nn.Module):
    """Simplified 3D object detection from BEV features."""

    def __init__(self, bev_channels: int = 256, d_model: int = 256,
                 num_queries: int = 64):
        super().__init__()
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_channels, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=2, dim_ff=512,
            num_queries=num_queries,
        )
        # cls + x,y,w,h,sin,cos = 7
        self.det_head = nn.Linear(d_model, 7)

    def forward(self, bev: torch.Tensor):
        tokens = self.bev_proj(bev).flatten(2).permute(0, 2, 1)
        obj_features = self.decoder(tokens)  # [B, 64, 256]
        detections = self.det_head(obj_features)  # [B, 64, 7]
        return obj_features, detections


class TrackingHead(nn.Module):
    """Simplified tracking via temporal self-attention on object queries."""

    def __init__(self, d_model: int = 256, nhead: int = 8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, obj_features: torch.Tensor,
                prev_features: torch.Tensor | None) -> torch.Tensor:
        if prev_features is not None:
            # Cross-attend current objects to previous objects
            attn_out, _ = self.self_attn(
                obj_features, prev_features, prev_features
            )
            obj_features = self.norm(obj_features + attn_out)
        obj_features = self.norm2(obj_features + self.ffn(obj_features))
        return obj_features


class MapHead(nn.Module):
    """Simplified map element prediction from BEV."""

    def __init__(self, bev_channels: int = 256, d_model: int = 256,
                 num_queries: int = 20):
        super().__init__()
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_channels, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.decoder = StandardTransformerDecoder(
            d_model=d_model, nhead=8, num_layers=2, dim_ff=512,
            num_queries=num_queries,
        )

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        tokens = self.bev_proj(bev).flatten(2).permute(0, 2, 1)
        map_features = self.decoder(tokens)
        return map_features  # [B, 20, 256]


class MotionHead(nn.Module):
    """Motion prediction: tracked objects attend to map context."""

    def __init__(self, d_model: int = 256, nhead: int = 8, num_future: int = 5):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.motion_head = nn.Linear(d_model, num_future * 2)
        self.num_future = num_future

    def forward(self, track_features: torch.Tensor,
                map_features: torch.Tensor) -> tuple:
        attn_out, _ = self.cross_attn(
            track_features, map_features, map_features
        )
        enriched = self.norm(track_features + attn_out)
        motions = self.motion_head(enriched)
        B, N, _ = motions.shape
        motions = motions.view(B, N, self.num_future, 2)
        return enriched, motions


class PlanningHead(nn.Module):
    """
    Ego planning: attends to all context (tracks + map + motion).
    Collision-aware trajectory refinement.
    """

    def __init__(self, d_model: int = 256, nhead: int = 8,
                 num_waypoints: int = 5):
        super().__init__()
        self.ego_queries = nn.Parameter(
            torch.randn(1, num_waypoints, d_model) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.wp_head = nn.Linear(d_model, 2)

    def forward(self, context: torch.Tensor,
                speed_emb: torch.Tensor) -> torch.Tensor:
        B = context.size(0)
        queries = self.ego_queries.expand(B, -1, -1) + speed_emb.unsqueeze(1)

        attn_out, _ = self.cross_attn(queries, context, context)
        queries = self.norm(queries + attn_out)
        queries = self.norm2(queries + self.ffn(queries))

        waypoints = self.wp_head(queries)
        return waypoints


class UniADNet(nn.Module):
    """
    UniAD network architecture (single front camera adaptation).

    Cascade: BEV → Detection → Tracking → Map → Motion → Planning

    Input:
        image: [B, 3, 256, 256] front camera
        speed: [B, 1]
        prev_track_features: [B, N, D] or None
    Output:
        waypoints: [B, 5, 2]
        track_features: [B, N, D] for temporal tracking
    """

    def __init__(self, num_waypoints: int = 5, bev_size: int = 32,
                 num_det_queries: int = 64, pretrained: bool = True):
        super().__init__()

        # Backbone
        self.backbone = build_resnet50(pretrained=pretrained)

        # BEV lift
        self.bev_lift = SimpleBEVLift(
            in_channels=2048, context_channels=128,
            depth_bins=32, bev_channels=256, bev_size=bev_size,
        )

        # Task cascade
        self.detection = DetectionHead(
            bev_channels=256, d_model=256, num_queries=num_det_queries,
        )
        self.tracking = TrackingHead(d_model=256)
        self.map_head = MapHead(bev_channels=256, d_model=256, num_queries=20)
        self.motion = MotionHead(d_model=256, num_future=num_waypoints)
        self.planning = PlanningHead(
            d_model=256, num_waypoints=num_waypoints,
        )

        # Speed embedding
        self.speed_emb = nn.Sequential(
            nn.Linear(1, 256),
            nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor, speed: torch.Tensor,
                prev_track_features: torch.Tensor | None = None):
        # Backbone + BEV
        feat = self.backbone(image)    # [B, 2048, 8, 8]
        bev = self.bev_lift(feat)      # [B, 256, 32, 32]

        # 1. Detection
        obj_features, detections = self.detection(bev)

        # 2. Tracking (temporal)
        track_features = self.tracking(obj_features, prev_track_features)

        # 3. Map
        map_features = self.map_head(bev)

        # 4. Motion (tracks attend to map)
        motion_features, agent_motions = self.motion(
            track_features, map_features
        )

        # 5. Planning (attend to all context)
        context = torch.cat(
            [motion_features, map_features], dim=1
        )
        spd = self.speed_emb(speed)
        waypoints = self.planning(context, spd)

        return waypoints, track_features.detach()
