"""
Imitation Learning (Behavior Cloning) — Individual Model Training.

Trains each of the 7 autonomous driving models to imitate the expert
(CARLA BasicAgent) using collected driving data.

This produces the BASELINE weights (single-model IL).
Later, FL-trained weights will be compared against these.

Weight paths:
  - Baseline (this script): weights/{model_name}/il_baseline.pth
  - FL-trained (future):    weights/{model_name}/fl_trained.pth

Usage:
    python scripts/train_imitation.py                     # all 7 models
    python scripts/train_imitation.py --models TCP VAD    # specific models
    python scripts/train_imitation.py --epochs 30         # more epochs
"""

import argparse
import csv
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── Path setup ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

# CARLA PythonAPI (needed for BasicDrivingAgent import chain)
CARLA_PYTHON_API = os.path.join(PROJECT_ROOT, "CARLA_0.9.16", "PythonAPI", "carla")
sys.path.insert(0, CARLA_PYTHON_API)

from hete_fl.dataset.driving_dataset import create_dataloaders
from hete_fl.models import MODEL_REGISTRY

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Model forward pass wrappers ────────────────────────────────
# Each model has a different forward signature. These wrappers
# normalize them to: model_forward(model, batch, device) → waypoints

def forward_tcp(model, batch, device):
    """TCP: img, speed → (waypoints, control)."""
    img = batch["front_image"].to(device)
    speed = batch["speed"].to(device)
    waypoints, control_pred = model(img, speed)
    return waypoints, {"control": control_pred}

def forward_transfuser(model, batch, device):
    """TransFuser: img, bev, speed → waypoints."""
    img = batch["front_image"].to(device)
    bev = batch["lidar_bev"].to(device)
    speed = batch["speed"].to(device)
    waypoints = model(img, bev, speed)
    return waypoints, {}

def forward_interfuser(model, batch, device):
    """InterFuser: front, left, right, bev, speed → waypoints."""
    front = batch["front_image"].to(device)
    left = batch["left_image"].to(device)
    right = batch["right_image"].to(device)
    bev = batch["lidar_bev"].to(device)
    speed = batch["speed"].to(device)
    waypoints = model(front, left, right, bev, speed)
    return waypoints, {}

def forward_lav(model, batch, device):
    """LAV: img, bev, speed → waypoints."""
    img = batch["front_image"].to(device)
    bev = batch["lidar_bev"].to(device)
    speed = batch["speed"].to(device)
    waypoints = model(img, bev, speed)
    return waypoints, {}

def forward_reasonnet(model, batch, device):
    """ReasonNet: front, left, right, bev, speed, prev_tokens → (waypoints, tokens)."""
    front = batch["front_image"].to(device)
    left = batch["left_image"].to(device)
    right = batch["right_image"].to(device)
    bev = batch["lidar_bev"].to(device)
    speed = batch["speed"].to(device)
    # No temporal context during training (each sample is independent)
    waypoints, _ = model(front, left, right, bev, speed, None)
    return waypoints, {}

def forward_vad(model, batch, device):
    """VAD: img, speed → waypoints."""
    img = batch["front_image"].to(device)
    speed = batch["speed"].to(device)
    waypoints = model(img, speed)
    return waypoints, {}

def forward_uniad(model, batch, device):
    """UniAD: img, speed, prev_track → (waypoints, track_features)."""
    img = batch["front_image"].to(device)
    speed = batch["speed"].to(device)
    # No temporal tracking during training
    waypoints, _ = model(img, speed, None)
    return waypoints, {}

FORWARD_FNS = {
    "TCP": forward_tcp,
    "TransFuser": forward_transfuser,
    "InterFuser": forward_interfuser,
    "LAV": forward_lav,
    "ReasonNet": forward_reasonnet,
    "VAD": forward_vad,
    "UniAD": forward_uniad,
}


# ── Training & Validation ─────────────────────────────────────

def train_one_epoch(model, loader, optimizer, forward_fn, device,
                    control_weight=0.5):
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    total_wp_loss = 0.0
    total_ctrl_loss = 0.0
    n_batches = 0

    for batch in loader:
        optimizer.zero_grad()

        gt_waypoints = batch["waypoints"].to(device)
        gt_control = batch["control"].to(device)

        pred_waypoints, extras = forward_fn(model, batch, device)

        # Waypoint L1 loss
        wp_loss = nn.functional.l1_loss(pred_waypoints, gt_waypoints)

        # Control loss (if model predicts control, e.g. TCP)
        ctrl_loss = torch.tensor(0.0, device=device)
        if "control" in extras:
            ctrl_loss = nn.functional.l1_loss(extras["control"], gt_control)

        loss = wp_loss + control_weight * ctrl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_wp_loss += wp_loss.item()
        total_ctrl_loss += ctrl_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / max(1, n_batches),
        "wp_loss": total_wp_loss / max(1, n_batches),
        "ctrl_loss": total_ctrl_loss / max(1, n_batches),
    }


@torch.no_grad()
def validate(model, loader, forward_fn, device, control_weight=0.5):
    """Validate. Returns average loss and waypoint ADE."""
    model.eval()
    total_loss = 0.0
    total_wp_loss = 0.0
    total_ade = 0.0
    n_batches = 0

    for batch in loader:
        gt_waypoints = batch["waypoints"].to(device)
        gt_control = batch["control"].to(device)

        pred_waypoints, extras = forward_fn(model, batch, device)

        wp_loss = nn.functional.l1_loss(pred_waypoints, gt_waypoints)

        ctrl_loss = torch.tensor(0.0, device=device)
        if "control" in extras:
            ctrl_loss = nn.functional.l1_loss(extras["control"], gt_control)

        loss = wp_loss + control_weight * ctrl_loss

        # ADE: Average Displacement Error (Euclidean distance per waypoint)
        displacement = torch.norm(pred_waypoints - gt_waypoints, dim=-1)
        ade = displacement.mean()

        total_loss += loss.item()
        total_wp_loss += wp_loss.item()
        total_ade += ade.item()
        n_batches += 1

    return {
        "loss": total_loss / max(1, n_batches),
        "wp_loss": total_wp_loss / max(1, n_batches),
        "ade": total_ade / max(1, n_batches),
    }


# ── Main training loop per model ──────────────────────────────

def train_model(model_name: str, args):
    """Train a single model and save best weights."""
    log.info("=" * 60)
    log.info("Training: %s", model_name)
    log.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Build model ────────────────────────────────────────────
    module_path, class_name = MODEL_REGISTRY[model_name]
    import importlib
    module = importlib.import_module(module_path)
    agent_cls = getattr(module, class_name)
    agent = agent_cls(model_name=model_name, device=str(device))

    # Build and get the underlying nn.Module
    model = agent.build_model()
    model.to(device)
    model.train()

    param_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("  Params: %.1fM total, %.1fM trainable",
             param_count / 1e6, trainable / 1e6)

    # ── Data ───────────────────────────────────────────────────
    batch_size = args.batch_size
    # Reduce batch size for large multi-sensor models
    if model_name in ("InterFuser", "ReasonNet"):
        batch_size = min(batch_size, 12)

    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        model_name=model_name,
        batch_size=batch_size,
        num_workers=args.workers,
    )
    log.info("  Train: %d samples, Val: %d samples",
             len(train_loader.dataset), len(val_loader.dataset))

    # ── Optimizer & scheduler ──────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    forward_fn = FORWARD_FNS[model_name]

    # ── Output directory ───────────────────────────────────────
    weight_dir = os.path.join(PROJECT_ROOT, "weights", model_name.lower())
    os.makedirs(weight_dir, exist_ok=True)
    save_path = os.path.join(weight_dir, "il_baseline.pth")

    best_val_loss = float("inf")
    best_epoch = -1
    history = []

    # ── Training loop ──────────────────────────────────────────
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, forward_fn, device
        )
        val_metrics = validate(model, val_loader, forward_fn, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]

        log.info(
            "  [%s] Epoch %2d/%d — "
            "train_loss: %.4f (wp: %.4f) | "
            "val_loss: %.4f, ADE: %.2fm | lr: %.1e",
            model_name, epoch, args.epochs,
            train_metrics["loss"], train_metrics["wp_loss"],
            val_metrics["loss"], val_metrics["ade"], lr,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_wp_loss": train_metrics["wp_loss"],
            "train_ctrl_loss": train_metrics["ctrl_loss"],
            "val_loss": val_metrics["loss"],
            "val_wp_loss": val_metrics["wp_loss"],
            "val_ade": val_metrics["ade"],
            "lr": lr,
        })

        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)

        # Early stopping: no improvement for 10 epochs, but run at least 10
        if epoch >= 10 and epoch - best_epoch >= 10:
            log.info("  Early stopping at epoch %d (best: %d)", epoch, best_epoch)
            break

    elapsed = time.time() - t0

    # Save training history as CSV (for paper)
    csv_path = os.path.join(weight_dir, "il_baseline_history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "train_loss", "train_wp_loss", "train_ctrl_loss",
            "val_loss", "val_wp_loss", "val_ade", "lr",
        ])
        writer.writeheader()
        for h in history:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v
                             for k, v in h.items()})

    # Also keep JSON for backward compat
    history_path = os.path.join(weight_dir, "il_baseline_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    log.info(
        "  %s done — best val_loss: %.4f (epoch %d), "
        "ADE: %.2fm, time: %.1fmin",
        model_name, best_val_loss, best_epoch,
        history[best_epoch - 1]["val_ade"], elapsed / 60,
    )
    log.info("  Saved: %s", save_path)

    # Free GPU memory before next model
    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "params_M": param_count / 1e6,
        "best_val_loss": best_val_loss,
        "best_ade": history[best_epoch - 1]["val_ade"],
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "time_min": elapsed / 60,
        "save_path": save_path,
    }


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Train driving models via Imitation Learning (baseline)"
    )
    parser.add_argument("--data-dir", default="data/driving",
                        help="Path to collected driving data")
    parser.add_argument("--models", nargs="+",
                        default=["TCP", "TransFuser", "InterFuser",
                                 "LAV", "ReasonNet", "VAD", "UniAD"],
                        help="Models to train")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # Resolve data dir relative to project root
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(PROJECT_ROOT, args.data_dir)

    log.info("Imitation Learning — Individual Model Training (Baseline)")
    log.info("Data: %s", args.data_dir)
    log.info("Models: %s", args.models)
    log.info("Epochs: %d, Batch: %d, LR: %s", args.epochs, args.batch_size, args.lr)

    results = []
    for model_name in args.models:
        if model_name not in MODEL_REGISTRY:
            log.warning("Unknown model: %s — skipping", model_name)
            continue
        try:
            result = train_model(model_name, args)
            results.append(result)
        except Exception as e:
            log.error("Failed to train %s: %s", model_name, e, exc_info=True)
            results.append({"model": model_name, "error": str(e)})

    # ── Summary ────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("TRAINING SUMMARY — IL Baseline")
    log.info("=" * 60)
    log.info("%-12s  %10s  %8s  %6s  %6s", "Model", "Val Loss", "ADE(m)",
             "Epoch", "Time")
    log.info("-" * 50)
    for r in results:
        if "error" in r:
            log.info("%-12s  FAILED: %s", r["model"], r["error"])
        else:
            log.info("%-12s  %10.4f  %8.2f  %6d  %5.1fm",
                     r["model"], r["best_val_loss"], r["best_ade"],
                     r["best_epoch"], r["time_min"])

    # Save summary as CSV (for paper)
    summary_csv_path = os.path.join(PROJECT_ROOT, "results", "il_baseline_training_summary.csv")
    os.makedirs(os.path.dirname(summary_csv_path), exist_ok=True)
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "params_M", "best_val_loss", "best_ade_m",
            "best_epoch", "total_epochs", "time_min",
        ])
        writer.writeheader()
        for r in results:
            if "error" not in r:
                writer.writerow({
                    "model": r["model"],
                    "params_M": f"{r.get('params_M', 0):.1f}",
                    "best_val_loss": f"{r['best_val_loss']:.4f}",
                    "best_ade_m": f"{r['best_ade']:.2f}",
                    "best_epoch": r["best_epoch"],
                    "total_epochs": r.get("total_epochs", r["best_epoch"]),
                    "time_min": f"{r['time_min']:.1f}",
                })

    # Also save JSON
    summary_json_path = os.path.join(PROJECT_ROOT, "weights", "il_baseline_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("\nSummary saved:")
    log.info("  CSV:  %s", summary_csv_path)
    log.info("  JSON: %s", summary_json_path)


if __name__ == "__main__":
    main()
