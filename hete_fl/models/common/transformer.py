"""
Standard Transformer encoder/decoder — pure PyTorch.

No deformable attention, no custom CUDA ops.
Used by InterFuser, ReasonNet, VAD, UniAD.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequences."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D]"""
        return x + self.pe[:, :x.size(1)]


class StandardTransformerEncoder(nn.Module):
    """
    Vanilla Transformer encoder.

    Input: tokens [B, L, d_model]
    Output: encoded tokens [B, L, d_model]
    """

    def __init__(self, d_model: int = 256, nhead: int = 8,
                 num_layers: int = 4, dim_ff: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.pos_enc(tokens)
        return self.encoder(tokens)


class StandardTransformerDecoder(nn.Module):
    """
    Transformer decoder with learned queries.

    Learned queries cross-attend to encoder memory to produce outputs.
    Used for waypoint prediction, detection, etc.

    Input: memory [B, L, d_model]
    Output: query outputs [B, num_queries, d_model]
    """

    def __init__(self, d_model: int = 256, nhead: int = 8,
                 num_layers: int = 2, dim_ff: int = 1024,
                 num_queries: int = 5, dropout: float = 0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory: [B, L, d_model] from encoder
        Returns:
            [B, num_queries, d_model] decoded query outputs
        """
        B = memory.size(0)
        queries = self.queries.expand(B, -1, -1)
        return self.decoder(queries, memory)
