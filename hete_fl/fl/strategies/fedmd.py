"""
FedMD — Model-Agnostic Knowledge Distillation.

Architecture-agnostic FL: no parameter sharing required.
Uses consensus predictions on public data as knowledge transfer mechanism.

1. Each model predicts waypoints on public data (episodes 10-11)
2. Consensus = average of all predictions
3. Each model trains with: L = L_task + λ * MSE(pred, consensus)

Reference: Li & Wang, "FedMD: Heterogeneous Federated Learning via
Model Distillation" (NeurIPS 2019 Workshop)
"""

import logging

import torch
from torch.utils.data import DataLoader

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy

log = logging.getLogger(__name__)


class FedMD(BaseStrategy):
    """FedMD: knowledge distillation via consensus predictions."""

    def __init__(
        self,
        clients: list[FLClient],
        public_loader: DataLoader | None = None,
        kd_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__(clients, **kwargs)
        self.public_loader = public_loader
        self.kd_weight = kd_weight
        self.consensus: torch.Tensor | None = None

    def get_strategy_name(self) -> str:
        return "fedmd"

    def pre_round(self, round_num: int) -> dict[str, dict]:
        """
        1. Each model predicts on public data
        2. Compute consensus (mean of all predictions)
        3. Pass consensus + kd params to each client
        """
        if self.public_loader is None:
            return {c.model_name: {} for c in self.clients}

        # Collect predictions from all clients
        all_preds = []
        for client in self.clients:
            preds = client.compute_predictions(self.public_loader)
            all_preds.append(preds)
            log.info("  [fedmd] %s predictions: shape %s",
                     client.model_name, preds.shape)

        # Consensus: simple average
        stacked = torch.stack(all_preds, dim=0)  # [7, N, 5, 2]
        self.consensus = stacked.mean(dim=0)      # [N, 5, 2]

        return {
            c.model_name: {
                "kd_targets": self.consensus,
                "kd_loader": self.public_loader,
                "kd_weight": self.kd_weight,
            }
            for c in self.clients
        }

    def aggregate(self, round_num: int) -> None:
        """FedMD: no weight aggregation (distillation only)."""
        log.info("  [fedmd] No weight aggregation (KD-only strategy)")
