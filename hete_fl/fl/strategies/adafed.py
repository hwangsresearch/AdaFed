"""
AdaFed (Adaptive Selective FL) — Tier-adaptive federated strategy.

Combines the best FL approach per sharing tier based on empirical results:
  - resnet34_backbone: SCAFFOLD (control variate correction)
  - resnet50_backbone: FedAvg (simple averaging)
  - bev_encoder:       FedAvg (simple averaging)
  - bev_lift:          FedProx (proximal regularization)

Additional mechanisms:
  - Soft Blending: w_new = alpha * w_avg + (1-alpha) * w_local
  - Validation-Based Rollback: restore pre-round weights if ADE worsens
  - Alpha Adaptation: increase alpha on accept, decrease on rollback
"""

import logging
from collections import OrderedDict
from copy import deepcopy

import torch

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy
from hete_fl.fl.strategies.scaffold import _canonical_to_model_key
from hete_fl.fl.utils import TIER_CONFIG, average_weights

log = logging.getLogger(__name__)


class AdaFedPartial(BaseStrategy):
    """Adaptive Selective Federated Learning with tier-specific strategies."""

    # Best FL strategy per tier (from empirical results)
    TIER_STRATEGY = {
        "resnet34_backbone": "scaffold",
        "resnet50_backbone": "fedavg",
        "bev_encoder": "fedavg",
        "bev_lift": "fedprox",
    }

    def __init__(
        self,
        clients: list[FLClient],
        mu: float = 0.01,
        alpha_init: float = 0.5,
        alpha_min: float = 0.1,
        alpha_max: float = 0.9,
        alpha_step_up: float = 0.1,
        alpha_step_down: float = 0.15,
        **kwargs,
    ):
        super().__init__(clients, **kwargs)
        self.mu = mu
        self.alpha_init = alpha_init
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.alpha_step_up = alpha_step_up
        self.alpha_step_down = alpha_step_down

        # Per-model, per-tier blending alpha
        self.alpha: dict[str, dict[str, float]] = {}
        for client in clients:
            self.alpha[client.model_name] = {
                tier: alpha_init for tier in client.tiers
            }

        # Current best ADE per model (for rollback comparison)
        self.current_ade: dict[str, float] = {}

        # Pre-round full model snapshots for rollback
        self.pre_round_snapshots: dict[str, dict] = {}

        # SCAFFOLD state (resnet34_backbone only)
        self.server_cv: dict[str, OrderedDict] = {}
        self.client_cvs: dict[str, dict[str, OrderedDict]] = {}
        self.pre_round_weights: dict[str, OrderedDict] = {}

        # FedProx global weights (bev_lift only)
        self.global_weights_bev_lift: dict[str, OrderedDict] = {}

        self._init_scaffold_cvs()
        self._init_fedprox_global()

    def get_strategy_name(self) -> str:
        return "adafed"

    # ── Initialization ───────────────────────────────────────

    def _init_scaffold_cvs(self):
        """Initialize SCAFFOLD control variates for resnet34_backbone."""
        tier = "resnet34_backbone"
        members = TIER_CONFIG.get(tier, {})
        tier_clients = [c for c in self.clients if c.model_name in members]
        if len(tier_clients) < 2:
            return

        sample = tier_clients[0].get_shared_weights().get(tier)
        if sample is None:
            return

        zero_cv = OrderedDict(
            {k: torch.zeros_like(v) for k, v in sample.items()}
        )
        self.server_cv[tier] = deepcopy(zero_cv)

        for client in tier_clients:
            if client.model_name not in self.client_cvs:
                self.client_cvs[client.model_name] = {}
            self.client_cvs[client.model_name][tier] = deepcopy(zero_cv)

    def _init_fedprox_global(self):
        """Initialize FedProx global weights for bev_lift tier."""
        tier = "bev_lift"
        members = TIER_CONFIG.get(tier, {})
        tier_clients = [c for c in self.clients if c.model_name in members]
        if len(tier_clients) < 2:
            return

        weight_dicts = []
        for client in tier_clients:
            shared = client.get_shared_weights()
            if tier in shared:
                weight_dicts.append(shared[tier])
        if weight_dicts:
            self.global_weights_bev_lift = {
                "bev_lift": average_weights(weight_dicts)
            }

    # ── Pre-round ────────────────────────────────────────────

    def pre_round(self, round_num: int) -> dict[str, dict]:
        """
        Prepare for training round:
        1. Validate all clients (first round only) to establish baseline ADE
        2. Snapshot full model state for potential rollback
        3. Compute SCAFFOLD corrections (resnet34 clients)
        4. Build FedProx kwargs (bev_lift clients)
        """
        # First round: establish baseline ADE
        if not self.current_ade:
            for client in self.clients:
                val = client.validate()
                self.current_ade[client.model_name] = val["ade"]
                log.info(
                    "  [adafed] Baseline ADE %s: %.4f",
                    client.model_name,
                    val["ade"],
                )

        # Snapshot full model state_dict for rollback
        self.pre_round_snapshots = {}
        for client in self.clients:
            self.pre_round_snapshots[client.model_name] = deepcopy(
                client.model.state_dict()
            )

        # SCAFFOLD: snapshot global weights
        self._snapshot_scaffold_weights()

        # Build per-client kwargs
        client_kwargs = {}
        for client in self.clients:
            kwargs = {}

            # SCAFFOLD correction for resnet34_backbone clients
            if "resnet34_backbone" in client.tiers:
                correction = self._compute_scaffold_correction(
                    client.model_name
                )
                if correction:
                    kwargs["control_variate_delta"] = correction

            # FedProx for bev_lift clients
            if "bev_lift" in client.tiers and self.global_weights_bev_lift:
                kwargs["proximal_mu"] = self.mu
                kwargs["global_weights"] = self.global_weights_bev_lift

            client_kwargs[client.model_name] = kwargs

        return client_kwargs

    # ── Aggregate ────────────────────────────────────────────

    def aggregate(self, round_num: int) -> None:
        """
        Tier-adaptive aggregation with soft blending and rollback.

        1. Compute per-tier weight averages
        2. Soft blend: w_new = alpha * w_avg + (1-alpha) * w_local
        3. Update SCAFFOLD CVs (resnet34) and FedProx global (bev_lift)
        4. Validate + rollback if ADE worsened
        """
        # Capture post-training local weights before aggregation
        local_weights: dict[str, dict[str, OrderedDict]] = {}
        for client in self.clients:
            local_weights[client.model_name] = client.get_shared_weights()

        # Per-tier aggregation with soft blending
        for tier, members in TIER_CONFIG.items():
            tier_clients = [
                c for c in self.clients if c.model_name in members
            ]
            if len(tier_clients) < 2:
                continue

            weight_dicts = []
            for client in tier_clients:
                if tier in local_weights[client.model_name]:
                    weight_dicts.append(local_weights[client.model_name][tier])

            if not weight_dicts:
                continue

            avg = average_weights(weight_dicts)

            # SCAFFOLD CV update (resnet34_backbone only)
            if (
                self.TIER_STRATEGY.get(tier) == "scaffold"
                and tier in self.server_cv
            ):
                self._update_scaffold_cvs(tier, tier_clients, avg)

            # Soft blending per client
            for client in tier_clients:
                if tier not in local_weights[client.model_name]:
                    continue
                w_local = local_weights[client.model_name][tier]
                alpha = self.alpha[client.model_name].get(
                    tier, self.alpha_init
                )

                blended = OrderedDict()
                for key in avg:
                    blended[key] = (
                        alpha * avg[key] + (1 - alpha) * w_local[key]
                    )

                client.set_shared_weights({tier: blended})

            # Update FedProx global for bev_lift
            if tier == "bev_lift":
                self.global_weights_bev_lift = {"bev_lift": avg}

            log.info(
                "  [adafed] Tier '%s' (%s): aggregated %d clients",
                tier,
                self.TIER_STRATEGY.get(tier, "?"),
                len(tier_clients),
            )

        # Validation-based rollback
        self._validate_and_rollback(round_num)

    def post_round(self, round_num: int) -> dict:
        """Log alpha values."""
        alpha_summary = {}
        for client in self.clients:
            for tier, a in self.alpha[client.model_name].items():
                alpha_summary[f"{client.model_name}_{tier}_alpha"] = a
        return alpha_summary

    # ── Rollback ─────────────────────────────────────────────

    def _validate_and_rollback(self, round_num: int):
        """Validate each client; rollback if ADE worsened, adapt alpha."""
        accepted = 0
        rolled_back = 0

        for client in self.clients:
            val = client.validate()
            new_ade = val["ade"]
            old_ade = self.current_ade.get(client.model_name, float("inf"))

            if new_ade <= old_ade:
                # Accept: update ADE, increase alpha
                self.current_ade[client.model_name] = new_ade
                for tier in client.tiers:
                    self.alpha[client.model_name][tier] = min(
                        self.alpha[client.model_name][tier]
                        + self.alpha_step_up,
                        self.alpha_max,
                    )
                accepted += 1
                alpha_str = ", ".join(
                    f"{t}={self.alpha[client.model_name][t]:.2f}"
                    for t in client.tiers
                )
                log.info(
                    "    %s ACCEPT: %.4f -> %.4f (alpha: %s)",
                    client.model_name,
                    old_ade,
                    new_ade,
                    alpha_str,
                )
            else:
                # Rollback: restore pre-round weights, decrease alpha
                snapshot = self.pre_round_snapshots[client.model_name]
                client.model.load_state_dict(snapshot)
                for tier in client.tiers:
                    self.alpha[client.model_name][tier] = max(
                        self.alpha[client.model_name][tier]
                        - self.alpha_step_down,
                        self.alpha_min,
                    )
                rolled_back += 1
                alpha_str = ", ".join(
                    f"{t}={self.alpha[client.model_name][t]:.2f}"
                    for t in client.tiers
                )
                log.info(
                    "    %s ROLLBACK: %.4f -> %.4f (alpha: %s)",
                    client.model_name,
                    old_ade,
                    new_ade,
                    alpha_str,
                )

        log.info(
            "  [adafed] Round %d: %d accepted, %d rolled back",
            round_num,
            accepted,
            rolled_back,
        )

    # ── SCAFFOLD helpers (resnet34_backbone only) ────────────

    def _snapshot_scaffold_weights(self):
        """Snapshot resnet34_backbone global weights before training."""
        tier = "resnet34_backbone"
        members = TIER_CONFIG.get(tier, {})
        tier_clients = [c for c in self.clients if c.model_name in members]
        if len(tier_clients) < 2:
            return

        weight_dicts = []
        for client in tier_clients:
            shared = client.get_shared_weights()
            if tier in shared:
                weight_dicts.append(shared[tier])
        if weight_dicts:
            self.pre_round_weights[tier] = average_weights(weight_dicts)

    def _compute_scaffold_correction(
        self, model_name: str
    ) -> dict[str, torch.Tensor]:
        """Compute SCAFFOLD (c_server - c_client) correction for resnet34."""
        tier = "resnet34_backbone"
        correction = {}

        if tier not in self.server_cv:
            return correction
        if model_name not in self.client_cvs:
            return correction
        if tier not in self.client_cvs[model_name]:
            return correction

        c_s = self.server_cv[tier]
        c_i = self.client_cvs[model_name][tier]

        for ckey in c_s:
            delta = c_s[ckey] - c_i[ckey]
            model_key = _canonical_to_model_key(ckey, model_name, tier)
            if model_key:
                correction[model_key] = delta

        return correction

    def _update_scaffold_cvs(
        self,
        tier: str,
        tier_clients: list[FLClient],
        new_global: OrderedDict,
    ):
        """Update SCAFFOLD control variates for resnet34_backbone."""
        if tier not in self.pre_round_weights:
            return

        w_global_old = self.pre_round_weights[tier]

        new_client_cvs = []
        for client in tier_clients:
            if client.model_name not in self.client_cvs:
                continue
            if tier not in self.client_cvs[client.model_name]:
                continue

            c_i = self.client_cvs[client.model_name][tier]
            c_s = self.server_cv[tier]
            w_local = client.get_shared_weights().get(tier, {})

            K_lr = 2 * client.lr  # E=2 epochs, simplified

            new_ci = OrderedDict()
            for key in c_i:
                if key in w_global_old and key in w_local:
                    new_ci[key] = (
                        c_i[key]
                        - c_s[key]
                        + (w_global_old[key] - w_local[key])
                        / max(K_lr, 1e-8)
                    )
                else:
                    new_ci[key] = c_i[key]

            self.client_cvs[client.model_name][tier] = new_ci
            new_client_cvs.append(new_ci)

        if new_client_cvs:
            self.server_cv[tier] = average_weights(new_client_cvs)
