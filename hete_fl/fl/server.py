"""
FL Server — orchestrates the federated learning training loop.

Main loop per round:
  1. strategy.pre_round() → prepare kwargs for each client
  2. client.local_train() → train each model sequentially (GPU memory)
  3. strategy.aggregate() → aggregate weights / update state
  4. client.validate() → evaluate all models
  5. Log metrics and save best weights
"""

import csv
import logging
import os
import time

import torch

from hete_fl.fl.client import FLClient
from hete_fl.fl.strategies.base import BaseStrategy

log = logging.getLogger(__name__)


class FLServer:
    """Federated Learning server that orchestrates training rounds."""

    def __init__(
        self,
        strategy: BaseStrategy,
        num_rounds: int = 20,
        local_epochs: int = 2,
        output_dir: str = "results",
        weight_dir: str = "weights",
    ):
        self.strategy = strategy
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.output_dir = output_dir
        self.weight_dir = weight_dir
        self.clients = strategy.clients

        # Per-round metrics: [{model_name: {round, loss, ade, ...}}]
        self.history: list[dict] = []

        # Track best per-model
        self.best_ade: dict[str, float] = {
            c.model_name: float("inf") for c in self.clients
        }
        self.best_round: dict[str, int] = {
            c.model_name: -1 for c in self.clients
        }

    def run(self) -> list[dict]:
        """
        Main FL training loop.

        Returns list of per-round dicts with all metrics.
        """
        strategy_name = self.strategy.get_strategy_name()
        log.info("=" * 60)
        log.info("FL Training — Strategy: %s", strategy_name)
        log.info("Rounds: %d, Local Epochs: %d", self.num_rounds, self.local_epochs)
        log.info("Clients: %s", [c.model_name for c in self.clients])
        log.info("=" * 60)

        t_start = time.time()

        for round_num in range(1, self.num_rounds + 1):
            t_round = time.time()
            log.info("-" * 50)
            log.info("Round %d / %d", round_num, self.num_rounds)
            log.info("-" * 50)

            # ── 1. Pre-round ──────────────────────────────────
            client_kwargs = self.strategy.pre_round(round_num)

            # ── 2. Local training (sequential for GPU memory) ─
            for client in self.clients:
                kwargs = client_kwargs.get(client.model_name, {})
                kwargs["epochs"] = self.local_epochs

                log.info("  Training %s ...", client.model_name)
                t_client = time.time()
                metrics = client.local_train(**kwargs)
                dt = time.time() - t_client
                log.info("    train_loss=%.4f, wp_loss=%.4f (%.1fs)",
                         metrics["train_loss"], metrics["wp_loss"], dt)

            # ── 3. Aggregate ──────────────────────────────────
            self.strategy.aggregate(round_num)

            # ── 4. Post-round ─────────────────────────────────
            extra = self.strategy.post_round(round_num)

            # ── 5. Validate all clients ───────────────────────
            round_metrics = {"round": round_num}
            for client in self.clients:
                val = client.validate()
                name = client.model_name
                round_metrics[f"{name}_loss"] = val["loss"]
                round_metrics[f"{name}_ade"] = val["ade"]

                log.info("  [Val] %s — loss: %.4f, ADE: %.2fm",
                         name, val["loss"], val["ade"])

                # Track best
                if val["ade"] < self.best_ade[name]:
                    self.best_ade[name] = val["ade"]
                    self.best_round[name] = round_num
                    # Save best weights
                    wdir = os.path.join(self.weight_dir, name.lower())
                    os.makedirs(wdir, exist_ok=True)
                    save_path = os.path.join(wdir, f"fl_{strategy_name}.pth")
                    client.save_weights(save_path)

            self.history.append(round_metrics)

            dt_round = time.time() - t_round
            log.info("  Round %d complete (%.1fmin)", round_num, dt_round / 60)

            # Save CSV incrementally after each round
            self._save_results(strategy_name)
            self._save_summary(strategy_name, (time.time() - t_start) / 60)

        # ── Final summary ─────────────────────────────────────
        total_time = (time.time() - t_start) / 60
        log.info("=" * 60)
        log.info("FL Training Complete — %s", strategy_name)
        log.info("Total time: %.1f min", total_time)
        log.info("=" * 60)
        log.info("%-12s  %8s  %6s  %6s", "Model", "Best ADE", "Round", "")
        log.info("-" * 40)
        for client in self.clients:
            name = client.model_name
            log.info("%-12s  %8.2fm  %6d", name,
                     self.best_ade[name], self.best_round[name])

        return self.history

    def _save_results(self, strategy_name: str):
        """Save per-round per-model metrics as CSV."""
        os.makedirs(self.output_dir, exist_ok=True)
        csv_path = os.path.join(self.output_dir, f"fl_{strategy_name}_training.csv")

        if not self.history:
            return

        fieldnames = list(self.history[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.history:
                writer.writerow(
                    {k: f"{v:.4f}" if isinstance(v, float) else v
                     for k, v in row.items()}
                )
        log.info("Training log: %s", csv_path)

    def _save_summary(self, strategy_name: str, total_time: float):
        """Save final summary CSV."""
        os.makedirs(self.output_dir, exist_ok=True)
        csv_path = os.path.join(self.output_dir, f"fl_{strategy_name}_summary.csv")

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "model", "best_ade_m", "best_round", "total_rounds",
                "strategy", "total_time_min",
            ])
            writer.writeheader()
            for client in self.clients:
                name = client.model_name
                writer.writerow({
                    "model": name,
                    "best_ade_m": f"{self.best_ade[name]:.2f}",
                    "best_round": self.best_round[name],
                    "total_rounds": self.num_rounds,
                    "strategy": strategy_name,
                    "total_time_min": f"{total_time:.1f}",
                })
        log.info("Summary: %s", csv_path)
