"""
FedDF — Confidence-Weighted Ensemble Distillation.

Like FedMD but weights each model's predictions by inverse validation loss
(lower loss = higher weight = more trustworthy).

1. Validate each model → get per-model loss
2. Compute confidence weights: softmax(1/loss / temperature)
3. Weighted consensus predictions on public data
4. Distill into each model

Reference: Lin et al., "Ensemble Distillation for Robust Model Fusion
in Federated Learning" (NeurIPS 2020)
"""

import logging

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy

log = logging.getLogger(__name__)


class FedDF(BaseStrategy):
    """FedDF: confidence-weighted ensemble distillation."""

    def __init__(
        self,
        clients: list[FLClient],
        public_loader: DataLoader | None = None,
        kd_weight: float = 1.0,
        temperature: float = 1.0,
        **kwargs,
    ):
        super().__init__(clients, **kwargs)
        self.public_loader = public_loader
        self.kd_weight = kd_weight
        self.temperature = temperature
        self.consensus: torch.Tensor | None = None

    def get_strategy_name(self) -> str:
        return "feddf"

    def pre_round(self, round_num: int) -> dict[str, dict]:
        """
        1. Validate each model → get loss
        2. Compute confidence weights
        3. Weighted predictions on public data
        4. Pass weighted consensus to clients
        """
        if self.public_loader is None:
            return {c.model_name: {} for c in self.clients}

        # Step 1: Validate each model
        val_losses = []
        for client in self.clients:
            metrics = client.validate()
            val_losses.append(metrics["loss"])
            log.info("  [feddf] %s val_loss=%.4f",
                     client.model_name, metrics["loss"])

        # Step 2: Confidence weights (inverse loss, softmax)
        inv_losses = torch.tensor([1.0 / max(l, 1e-6) for l in val_losses])
        confidence = F.softmax(inv_losses / self.temperature, dim=0)
        log.info("  [feddf] Confidence weights: %s",
                 {c.model_name: f"{w:.3f}" for c, w in zip(self.clients, confidence)})

        # Step 3: Weighted predictions
        all_preds = []
        for client in self.clients:
            preds = client.compute_predictions(self.public_loader)
            all_preds.append(preds)

        stacked = torch.stack(all_preds, dim=0)  # [7, N, 5, 2]
        weights = confidence.view(-1, 1, 1, 1)    # [7, 1, 1, 1]
        self.consensus = (stacked * weights).sum(dim=0)  # [N, 5, 2]

        return {
            c.model_name: {
                "kd_targets": self.consensus,
                "kd_loader": self.public_loader,
                "kd_weight": self.kd_weight,
            }
            for c in self.clients
        }

    def aggregate(self, round_num: int) -> None:
        """FedDF: no weight aggregation (KD-only strategy)."""
        log.info("  [feddf] No weight aggregation (KD-only strategy)")
