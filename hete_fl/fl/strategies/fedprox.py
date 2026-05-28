"""
FedProx (Partial) — Proximal Regularization on shared layers.

Extends FedAvg with a proximal term that penalizes deviation
from the global average during local training:
    L = L_task + (mu / 2) * ||w_shared - w_global||^2

Reference: Li et al., "Federated Optimization in Heterogeneous Networks" (MLSys 2020)
"""

import logging
from collections import OrderedDict

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy
from hete_fl.fl.utils import TIER_CONFIG, average_weights

log = logging.getLogger(__name__)


class FedProxPartial(BaseStrategy):
    """FedProx: FedAvg + proximal regularization."""

    def __init__(self, clients: list[FLClient], mu: float = 0.01, **kwargs):
        super().__init__(clients, **kwargs)
        self.mu = mu
        # Store global weights per tier (initialized from current average)
        self.global_weights: dict[str, OrderedDict] = {}
        self._init_global_weights()

    def get_strategy_name(self) -> str:
        return "fedprox"

    def _init_global_weights(self):
        """Initialize global weights as average of current client weights."""
        for tier, members in TIER_CONFIG.items():
            tier_clients = [c for c in self.clients if c.model_name in members]
            if len(tier_clients) < 2:
                continue
            weight_dicts = []
            for client in tier_clients:
                shared = client.get_shared_weights()
                if tier in shared:
                    weight_dicts.append(shared[tier])
            if weight_dicts:
                self.global_weights[tier] = average_weights(weight_dicts)

    def pre_round(self, round_num: int) -> dict[str, dict]:
        # Pass global weights and mu to each client
        return {
            c.model_name: {
                "proximal_mu": self.mu,
                "global_weights": self.global_weights,
            }
            for c in self.clients
        }

    def aggregate(self, round_num: int) -> None:
        """Average shared weights and update global reference."""
        for tier, members in TIER_CONFIG.items():
            tier_clients = [c for c in self.clients if c.model_name in members]
            if len(tier_clients) < 2:
                continue

            weight_dicts = []
            for client in tier_clients:
                shared = client.get_shared_weights()
                if tier in shared:
                    weight_dicts.append(shared[tier])

            if not weight_dicts:
                continue

            avg = average_weights(weight_dicts)
            self.global_weights[tier] = avg

            for client in tier_clients:
                client.set_shared_weights({tier: avg})

            log.info("  [fedprox] Aggregated tier '%s' (mu=%.3f)", tier, self.mu)
