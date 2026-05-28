"""
FL Client — wraps a single model for federated learning.

Handles local training with optional FedProx / SCAFFOLD / KD extensions,
weight extraction/injection, prediction generation, and GPU memory management.
"""

import logging
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from hete_fl.fl.utils import (
    extract_shared_weights,
    inject_shared_weights,
    get_model_tiers,
)

log = logging.getLogger(__name__)


class FLClient:
    """
    Federated Learning client for a single autonomous driving model.

    Supports:
      - Standard local training (FedAvg)
      - Proximal regularization (FedProx)
      - Control variate gradient correction (SCAFFOLD)
      - Knowledge distillation from consensus predictions (FedMD/FedDF)
    """

    def __init__(
        self,
        model_name: str,
        model: nn.Module,
        forward_fn: callable,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        lr: float = 5e-5,
        weight_decay: float = 1e-4,
        tiers: list[str] | None = None,
    ):
        self.model_name = model_name
        self.model = model
        self.forward_fn = forward_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.tiers = tiers or get_model_tiers(model_name)

        # Model starts on CPU
        self.model.cpu()

    # ── GPU memory management ──────────────────────────────────

    def to_device(self):
        self.model.to(self.device)

    def to_cpu(self):
        self.model.cpu()
        torch.cuda.empty_cache()

    # ── Weight access ──────────────────────────────────────────

    def get_shared_weights(self) -> dict[str, OrderedDict]:
        """Extract shared weights for all assigned tiers (on CPU)."""
        result = {}
        for tier in self.tiers:
            result[tier] = extract_shared_weights(self.model, self.model_name, tier)
        return result

    def set_shared_weights(self, tier_weights: dict[str, OrderedDict]):
        """Inject aggregated weights for assigned tiers."""
        for tier, weights in tier_weights.items():
            if tier in self.tiers:
                inject_shared_weights(self.model, self.model_name, tier, weights)

    def save_weights(self, path: str):
        """Save model state dict."""
        torch.save(self.model.state_dict(), path)

    # ── Local training ─────────────────────────────────────────

    def local_train(
        self,
        epochs: int = 2,
        proximal_mu: float = 0.0,
        global_weights: dict[str, OrderedDict] | None = None,
        control_variate_delta: dict[str, torch.Tensor] | None = None,
        kd_targets: torch.Tensor | None = None,
        kd_loader: DataLoader | None = None,
        kd_weight: float = 0.0,
    ) -> dict:
        """
        Run local training for E epochs.

        Args:
            epochs: number of local epochs
            proximal_mu: FedProx regularization strength (0 = disabled)
            global_weights: global tier weights for proximal term
            control_variate_delta: SCAFFOLD (c - c_i) per shared param
            kd_targets: consensus waypoints [N, 5, 2] for FedMD/FedDF
            kd_loader: DataLoader for public data (FedMD/FedDF)
            kd_weight: weight for KD loss

        Returns:
            dict with train_loss, wp_loss
        """
        self.to_device()
        self.model.train()

        optimizer = AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # Build param name → global weight tensor map for proximal term
        prox_global = {}
        if proximal_mu > 0 and global_weights:
            prox_global = self._build_proximal_map(global_weights)

        # Build SCAFFOLD correction map
        scaffold_correction = {}
        if control_variate_delta:
            scaffold_correction = control_variate_delta

        total_loss = 0.0
        total_wp_loss = 0.0
        n_batches = 0

        for epoch in range(epochs):
            # ── Private data training ──────────────────────────
            for batch in self.train_loader:
                optimizer.zero_grad()

                gt_waypoints = batch["waypoints"].to(self.device)
                pred_waypoints, extras = self.forward_fn(
                    self.model, batch, self.device
                )

                # Task loss
                wp_loss = nn.functional.l1_loss(pred_waypoints, gt_waypoints)
                loss = wp_loss

                # TCP control loss
                if "control" in extras:
                    gt_control = batch["control"].to(self.device)
                    ctrl_loss = nn.functional.l1_loss(extras["control"], gt_control)
                    loss = loss + 0.5 * ctrl_loss

                loss.backward()

                # FedProx: add proximal gradient
                if proximal_mu > 0 and prox_global:
                    self._add_proximal_gradient(proximal_mu, prox_global)

                # SCAFFOLD: add control variate correction
                if scaffold_correction:
                    self._add_scaffold_correction(scaffold_correction)

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                total_wp_loss += wp_loss.item()
                n_batches += 1

            # ── Public data KD training (FedMD/FedDF) ──────────
            if kd_weight > 0 and kd_targets is not None and kd_loader is not None:
                kd_idx = 0
                for batch in kd_loader:
                    optimizer.zero_grad()

                    bs = batch["waypoints"].size(0)
                    gt_waypoints = batch["waypoints"].to(self.device)
                    pred_waypoints, extras = self.forward_fn(
                        self.model, batch, self.device
                    )

                    # Task loss on public data
                    wp_loss = nn.functional.l1_loss(pred_waypoints, gt_waypoints)

                    # KD loss: match consensus predictions
                    consensus = kd_targets[kd_idx : kd_idx + bs].to(self.device)
                    kd_loss = nn.functional.mse_loss(pred_waypoints, consensus)
                    kd_idx += bs

                    loss = wp_loss + kd_weight * kd_loss

                    if "control" in extras:
                        gt_control = batch["control"].to(self.device)
                        ctrl_loss = nn.functional.l1_loss(extras["control"], gt_control)
                        loss = loss + 0.5 * ctrl_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
                    )
                    optimizer.step()

                    total_loss += loss.item()
                    total_wp_loss += wp_loss.item()
                    n_batches += 1

        self.to_cpu()

        return {
            "train_loss": total_loss / max(1, n_batches),
            "wp_loss": total_wp_loss / max(1, n_batches),
        }

    # ── Prediction generation (for FedMD/FedDF) ───────────────

    @torch.no_grad()
    def compute_predictions(self, data_loader: DataLoader) -> torch.Tensor:
        """
        Compute waypoint predictions on given data.
        Returns: [N, 5, 2] tensor on CPU.
        """
        self.to_device()
        self.model.eval()

        all_preds = []
        for batch in data_loader:
            pred_waypoints, _ = self.forward_fn(self.model, batch, self.device)
            all_preds.append(pred_waypoints.cpu())

        self.to_cpu()
        return torch.cat(all_preds, dim=0)

    # ── Validation ─────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> dict:
        """Validate on val set. Returns {loss, wp_loss, ade}."""
        self.to_device()
        self.model.eval()

        total_loss = 0.0
        total_wp_loss = 0.0
        total_ade = 0.0
        n_batches = 0

        for batch in self.val_loader:
            gt_waypoints = batch["waypoints"].to(self.device)
            pred_waypoints, extras = self.forward_fn(
                self.model, batch, self.device
            )

            wp_loss = nn.functional.l1_loss(pred_waypoints, gt_waypoints)
            loss = wp_loss

            if "control" in extras:
                gt_control = batch["control"].to(self.device)
                ctrl_loss = nn.functional.l1_loss(extras["control"], gt_control)
                loss = loss + 0.5 * ctrl_loss

            displacement = torch.norm(pred_waypoints - gt_waypoints, dim=-1)
            ade = displacement.mean()

            total_loss += loss.item()
            total_wp_loss += wp_loss.item()
            total_ade += ade.item()
            n_batches += 1

        self.to_cpu()

        return {
            "loss": total_loss / max(1, n_batches),
            "wp_loss": total_wp_loss / max(1, n_batches),
            "ade": total_ade / max(1, n_batches),
        }

    # ── Internal helpers ───────────────────────────────────────

    def _build_proximal_map(
        self, global_weights: dict[str, OrderedDict]
    ) -> dict[str, torch.Tensor]:
        """
        Build a mapping from model parameter names to their global values
        (for FedProx proximal gradient computation).
        """
        prox_map = {}
        sd = self.model.state_dict()

        for tier in self.tiers:
            if tier not in global_weights:
                continue
            canonical = global_weights[tier]

            # Re-create model-specific keys from canonical
            from hete_fl.fl.utils import TIER_CONFIG

            if tier == "resnet34_backbone" and self.model_name == "TransFuser":
                from hete_fl.fl.utils import _canonical_to_transfuser_img_key
                for ckey, val in canonical.items():
                    mkey = _canonical_to_transfuser_img_key(ckey)
                    if mkey and mkey in sd:
                        prox_map[mkey] = val.to(self.device)
            elif tier == "bev_encoder" and self.model_name == "TransFuser":
                from hete_fl.fl.utils import _BEV_MULTISCALE_FROM_CANONICAL
                prefix = "lidar_backbone."
                for ckey, val in canonical.items():
                    sub = ckey
                    for cp, mp in _BEV_MULTISCALE_FROM_CANONICAL.items():
                        if ckey.startswith(cp):
                            sub = mp + ckey[len(cp):]
                            break
                    mkey = prefix + sub
                    if mkey in sd:
                        prox_map[mkey] = val.to(self.device)
            else:
                attr_name = TIER_CONFIG[tier][self.model_name]
                prefix = attr_name + "."
                for ckey, val in canonical.items():
                    mkey = prefix + ckey
                    if mkey in sd:
                        prox_map[mkey] = val.to(self.device)

        return prox_map

    def _add_proximal_gradient(
        self, mu: float, global_map: dict[str, torch.Tensor]
    ):
        """Add FedProx proximal term gradient: mu * (w - w_global)."""
        for name, param in self.model.named_parameters():
            if name in global_map and param.grad is not None:
                param.grad.add_(mu * (param.data - global_map[name]))

    def _add_scaffold_correction(
        self, correction: dict[str, torch.Tensor]
    ):
        """Add SCAFFOLD correction to gradients: g += (c - c_i)."""
        for name, param in self.model.named_parameters():
            if name in correction and param.grad is not None:
                param.grad.add_(correction[name].to(param.device))
