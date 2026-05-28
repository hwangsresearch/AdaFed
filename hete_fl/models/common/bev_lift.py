"""
Simplified LSS-style single-view camera → BEV projection.

Predicts per-pixel depth distribution, creates a pseudo-voxel,
then splatted to a BEV grid. Used by VAD and UniAD.

Reference: Philion & Fidler, "Lift, Splat, Shoot" (ECCV 2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleBEVLift(nn.Module):
    """
    Single-view to BEV projection via learned depth.

    Input: image features [B, C_in, H, W] from ResNet backbone
    Output: BEV features [B, C_out, bev_h, bev_w]

    Steps:
    1. Predict depth distribution [B, D, H, W] per pixel
    2. Create outer product: context features × depth → voxel
    3. Collapse to BEV via sum-pooling across height dimension
    4. Conv refinement on BEV grid
    """

    def __init__(self, in_channels: int = 2048, context_channels: int = 128,
                 depth_bins: int = 32, bev_channels: int = 256,
                 bev_size: int = 32):
        super().__init__()
        self.depth_bins = depth_bins
        self.bev_size = bev_size

        # Reduce backbone channels → context features
        self.context_net = nn.Sequential(
            nn.Conv2d(in_channels, context_channels, 1),
            nn.BatchNorm2d(context_channels),
            nn.ReLU(inplace=True),
        )

        # Depth prediction head
        self.depth_net = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, depth_bins, 1),
        )

        # BEV refinement after splatting
        self.bev_refine = nn.Sequential(
            nn.Conv2d(context_channels, bev_channels, 3, padding=1),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(bev_channels, bev_channels, 3, padding=1),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, img_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_features: [B, C_in, H, W] from backbone
        Returns:
            [B, bev_channels, bev_size, bev_size]
        """
        B, _, H, W = img_features.shape

        # Context features and depth distribution
        context = self.context_net(img_features)   # [B, C_ctx, H, W]
        depth = self.depth_net(img_features)        # [B, D, H, W]
        depth = F.softmax(depth, dim=1)             # normalize depth bins

        # Outer product: [B, C_ctx, D, H, W]
        C_ctx = context.size(1)
        voxel = context.unsqueeze(2) * depth.unsqueeze(1)

        # Reshape to BEV by collapsing depth and spatial dims
        # Simple approach: adaptive pool to BEV grid size
        # Flatten D*H into one dim, keep W
        voxel = voxel.view(B, C_ctx, self.depth_bins * H, W)
        bev = F.adaptive_avg_pool2d(voxel, (self.bev_size, self.bev_size))

        # Refine BEV features
        bev = self.bev_refine(bev)
        return bev
