"""
SCAFFOLD (Partial) — Stochastic Controlled Averaging with control variates.

Uses per-client control variates to correct gradient direction and reduce
client drift in heterogeneous settings.

Gradient correction: g_corrected = g_local + (c_server - c_client)
Control variate update: c_client_new = (w_global - w_local) / (K * lr)

Reference: Karimireddy et al., "SCAFFOLD: Stochastic Controlled Averaging
for Federated Learning" (ICML 2020)
"""

import logging
from collections import OrderedDict
from copy import deepcopy

import torch

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy
from hete_fl.fl.utils import TIER_CONFIG, average_weights

log = logging.getLogger(__name__)


class SCAFFOLDPartial(BaseStrategy):
    """SCAFFOLD with control variates on shared backbone tiers."""

    def __init__(self, clients: list[FLClient], **kwargs):
        super().__init__(clients, **kwargs)

        # Server control variate c (per tier)
        self.server_cv: dict[str, OrderedDict] = {}
        # Client control variates c_i (per model_name, per tier)
        self.client_cvs: dict[str, dict[str, OrderedDict]] = {}
        # Pre-round snapshot of global weights
        self.pre_round_weights: dict[str, OrderedDict] = {}

        self._init_control_variates()

    def get_strategy_name(self) -> str:
        return "scaffold"

    def _init_control_variates(self):
        """Initialize all control variates to zero."""
        for tier, members in TIER_CONFIG.items():
            tier_clients = [c for c in self.clients if c.model_name in members]
            if len(tier_clients) < 2:
                continue

            # Get shape from first client
            sample = tier_clients[0].get_shared_weights().get(tier)
            if sample is None:
                continue

            # Zero-init
            zero_cv = OrderedDict(
                {k: torch.zeros_like(v) for k, v in sample.items()}
            )
            self.server_cv[tier] = deepcopy(zero_cv)

            for client in tier_clients:
                if client.model_name not in self.client_cvs:
                    self.client_cvs[client.model_name] = {}
                self.client_cvs[client.model_name][tier] = deepcopy(zero_cv)

    def pre_round(self, round_num: int) -> dict[str, dict]:
        """
        Compute (c_server - c_client) correction per shared param
        and pass to each client for gradient correction.
        """
        # Snapshot global weights before local training
        self._snapshot_global_weights()

        client_kwargs = {}
        for client in self.clients:
            correction = self._compute_correction(client.model_name)
            client_kwargs[client.model_name] = {
                "control_variate_delta": correction,
            }
        return client_kwargs

    def aggregate(self, round_num: int) -> None:
        """
        1. Average shared weights (like FedAvg)
        2. Update control variates
        """
        for tier, members in TIER_CONFIG.items():
            tier_clients = [c for c in self.clients if c.model_name in members]
            if len(tier_clients) < 2:
                continue

            # Collect post-training weights
            weight_dicts = []
            for client in tier_clients:
                shared = client.get_shared_weights()
                if tier in shared:
                    weight_dicts.append(shared[tier])

            if not weight_dicts:
                continue

            # Average and inject
            avg = average_weights(weight_dicts)

            # Update control variates before injecting new weights
            self._update_control_variates(tier, tier_clients, avg)

            for client in tier_clients:
                client.set_shared_weights({tier: avg})

            log.info("  [scaffold] Aggregated tier '%s' + updated CVs", tier)

    def _snapshot_global_weights(self):
        """Take snapshot of global (pre-round) shared weights."""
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
                self.pre_round_weights[tier] = average_weights(weight_dicts)

    def _compute_correction(self, model_name: str) -> dict[str, torch.Tensor]:
        """
        Build model-param-name → (c_server - c_client) mapping
        for gradient correction during local training.
        """
        from hete_fl.fl.utils import (
            _canonical_to_transfuser_img_key,
            _BEV_MULTISCALE_FROM_CANONICAL,
        )

        correction = {}
        tiers = get_model_tiers_for_client(model_name, self.clients)

        for tier in tiers:
            if tier not in self.server_cv:
                continue
            if model_name not in self.client_cvs:
                continue
            if tier not in self.client_cvs[model_name]:
                continue

            c_s = self.server_cv[tier]
            c_i = self.client_cvs[model_name][tier]

            # Convert canonical correction to model-specific param names
            for ckey in c_s:
                delta = c_s[ckey] - c_i[ckey]
                model_key = _canonical_to_model_key(
                    ckey, model_name, tier
                )
                if model_key:
                    correction[model_key] = delta

        return correction

    def _update_control_variates(
        self,
        tier: str,
        tier_clients: list[FLClient],
        new_global: OrderedDict,
    ):
        """
        Update client and server control variates.
        c_i_new = c_i - c + (w_global_old - w_local_new) / (K * lr)
        c_new = mean(c_i_new)
        """
        if tier not in self.pre_round_weights:
            return

        w_global_old = self.pre_round_weights[tier]
        n_clients = len(tier_clients)

        new_client_cvs = []
        for client in tier_clients:
            if client.model_name not in self.client_cvs:
                continue
            if tier not in self.client_cvs[client.model_name]:
                continue

            c_i = self.client_cvs[client.model_name][tier]
            c_s = self.server_cv[tier]
            w_local = client.get_shared_weights().get(tier, {})

            # K = local epochs * batches_per_epoch ≈ just use lr scaling
            # Simplified: c_i_new = c_i - c + (w_global_old - w_local) / (K * lr)
            # We approximate K * lr ≈ small constant for stability
            K_lr = 2 * client.lr  # E=2 epochs, simplified

            new_ci = OrderedDict()
            for key in c_i:
                if key in w_global_old and key in w_local:
                    new_ci[key] = (
                        c_i[key] - c_s[key]
                        + (w_global_old[key] - w_local[key]) / max(K_lr, 1e-8)
                    )
                else:
                    new_ci[key] = c_i[key]

            self.client_cvs[client.model_name][tier] = new_ci
            new_client_cvs.append(new_ci)

        # Server CV = mean of all client CVs
        if new_client_cvs:
            self.server_cv[tier] = average_weights(new_client_cvs)


def get_model_tiers_for_client(
    model_name: str, clients: list[FLClient]
) -> list[str]:
    """Get tiers for a model name from client list."""
    for c in clients:
        if c.model_name == model_name:
            return c.tiers
    return []


def _canonical_to_model_key(
    canonical_key: str, model_name: str, tier: str
) -> str | None:
    """Convert a canonical key to a model-specific parameter name."""
    from hete_fl.fl.utils import (
        TIER_CONFIG,
        _canonical_to_transfuser_img_key,
        _BEV_MULTISCALE_FROM_CANONICAL,
    )

    if tier == "resnet34_backbone" and model_name == "TransFuser":
        return _canonical_to_transfuser_img_key(canonical_key)

    if tier == "bev_encoder" and model_name == "TransFuser":
        sub = canonical_key
        for cp, mp in _BEV_MULTISCALE_FROM_CANONICAL.items():
            if canonical_key.startswith(cp):
                sub = mp + canonical_key[len(cp):]
                break
        return "lidar_backbone." + sub

    attr_name = TIER_CONFIG[tier].get(model_name)
    if attr_name:
        return attr_name + "." + canonical_key
    return None
