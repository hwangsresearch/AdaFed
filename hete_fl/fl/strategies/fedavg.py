"""
FedAvg (Partial) — Federated Averaging on shared backbone tiers.

Standard FedAvg applied only to the shared layers within each tier.
Non-shared prediction heads remain local (never aggregated).
"""

import logging
from collections import OrderedDict

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy
from hete_fl.fl.utils import TIER_CONFIG, average_weights

log = logging.getLogger(__name__)


class FedAvgPartial(BaseStrategy):
    """Partial FedAvg: average shared backbone weights per tier."""

    def __init__(self, clients: list[FLClient], **kwargs):
        super().__init__(clients, **kwargs)

    def get_strategy_name(self) -> str:
        return "fedavg"

    def pre_round(self, round_num: int) -> dict[str, dict]:
        # FedAvg: no special kwargs for local_train
        return {c.model_name: {} for c in self.clients}

    def aggregate(self, round_num: int) -> None:
        """Average shared weights within each tier."""
        for tier, members in TIER_CONFIG.items():
            # Collect weights from participating clients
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

            # Average
            avg = average_weights(weight_dicts)

            # Inject back
            for client in tier_clients:
                client.set_shared_weights({tier: avg})

            log.info("  [%s] Aggregated tier '%s' across %d clients",
                     self.get_strategy_name(), tier, len(tier_clients))
