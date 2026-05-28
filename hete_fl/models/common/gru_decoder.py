"""
Autoregressive GRU waypoint decoder.

Used by TCP, TransFuser, and LAV to generate a sequence of
N waypoints from a fused feature vector.
"""

import torch
import torch.nn as nn


class GRUWaypointDecoder(nn.Module):
    """
    Generates N waypoints autoregressively using a GRU cell.

    Each step:
    1. GRU processes current hidden state
    2. Linear head predicts (x, y) waypoint
    3. Waypoint is fed back for next step

    Input: feature vector [B, input_dim]
    Output: waypoints [B, num_waypoints, 2]
    """

    def __init__(self, input_dim: int = 576, hidden_dim: int = 256,
                 num_waypoints: int = 5):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.hidden_dim = hidden_dim

        self.fc_init = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRUCell(input_size=2, hidden_size=hidden_dim)
        self.wp_head = nn.Linear(hidden_dim, 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, input_dim] fused feature vector
        Returns:
            [B, num_waypoints, 2] waypoints in vehicle-local coords
        """
        batch_size = features.size(0)
        h = self.fc_init(features)  # [B, hidden_dim]

        # Start token: origin (0, 0)
        wp_input = torch.zeros(batch_size, 2, device=features.device)

        waypoints = []
        for _ in range(self.num_waypoints):
            h = self.gru(wp_input, h)
            wp = self.wp_head(h)  # [B, 2]
            waypoints.append(wp)
            wp_input = wp.detach()  # feed back for next step

        return torch.stack(waypoints, dim=1)  # [B, N, 2]
