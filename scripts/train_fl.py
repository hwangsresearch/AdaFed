"""
Federated Learning Training — 6 Heterogeneous FL Strategies.

Trains all 7 autonomous driving models using federated learning.
Starting from IL baseline weights, applies one of 6 FL strategies:
  - fedavg:   Partial FedAvg (shared backbone averaging)
  - fedprox:  FedProx (proximal regularization)
  - scaffold: SCAFFOLD (control variate variance reduction)
  - fedmd:    FedMD (model-agnostic knowledge distillation)
  - feddf:    FedDF (confidence-weighted ensemble distillation)
  - adafed:   AdaFed (tier-adaptive + soft blending + rollback)

Weight paths:
  - Starting from: weights/{model_name}/il_baseline.pth
  - Output:        weights/{model_name}/fl_{strategy}.pth

Usage:
    python scripts/train_fl.py --strategy fedavg --rounds 20
    python scripts/train_fl.py --strategy fedprox --mu 0.01
    python scripts/train_fl.py --strategy scaffold
    python scripts/train_fl.py --strategy fedmd --kd-weight 1.0
    python scripts/train_fl.py --strategy feddf --kd-weight 1.0
    python scripts/train_fl.py --strategy adafed --rounds 10
    python scripts/train_fl.py --strategy all   # run all 6 strategies
"""

import argparse
import importlib
import logging
import os
import sys
import time

import torch

# ── Path setup ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

CARLA_PYTHON_API = os.path.join(PROJECT_ROOT, "CARLA_0.9.16", "PythonAPI", "carla")
sys.path.insert(0, CARLA_PYTHON_API)

from hete_fl.dataset.driving_dataset import (
    DrivingDataset,
    MODEL_SENSORS,
    create_dataloaders,
)
from hete_fl.fl.client import FLClient
from hete_fl.fl.server import FLServer
from hete_fl.fl.strategies import STRATEGY_REGISTRY
from hete_fl.fl.utils import get_model_tiers
from hete_fl.models import MODEL_REGISTRY

# Reuse forward functions from IL training
from scripts.train_imitation import FORWARD_FNS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

ALL_MODELS = ["TCP", "TransFuser", "InterFuser", "LAV", "ReasonNet", "VAD", "UniAD"]


# ── Client building ───────────────────────────────────────────

def build_model(model_name: str, device: str = "cpu") -> torch.nn.Module:
    """Build model architecture and load IL baseline weights."""
    module_path, class_name = MODEL_REGISTRY[model_name]
    module = importlib.import_module(module_path)
    agent_cls = getattr(module, class_name)
    agent = agent_cls(model_name=model_name, device=device)
    model = agent.build_model()

    # Load IL baseline weights
    weight_path = os.path.join(PROJECT_ROOT, "weights", model_name.lower(), "il_baseline.pth")
    if os.path.exists(weight_path):
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        log.info("  Loaded IL baseline: %s", weight_path)
    else:
        log.warning("  IL baseline not found: %s — using random init", weight_path)

    return model


def build_clients(
    args,
    device: torch.device,
    use_private_split: bool = False,
) -> list[FLClient]:
    """
    Build FL clients for all 7 models.

    Args:
        use_private_split: If True, use episodes 0-9 as private train
                          (for FedMD/FedDF where 10-11 is public).
                          If False, use episodes 0-11 (standard).
    """
    clients = []
    train_eps = list(range(10)) if use_private_split else list(range(12))
    val_eps = [12, 13, 14]

    for model_name in ALL_MODELS:
        log.info("Building client: %s", model_name)

        model = build_model(model_name)

        # Adjust batch size for multi-sensor models
        bs = args.batch_size
        if model_name in ("InterFuser", "ReasonNet"):
            bs = min(bs, 12)

        train_loader, val_loader = create_dataloaders(
            data_dir=args.data_dir,
            model_name=model_name,
            batch_size=bs,
            num_workers=args.workers,
            train_episodes=train_eps,
            val_episodes=val_eps,
        )

        forward_fn = FORWARD_FNS[model_name]
        tiers = get_model_tiers(model_name)

        client = FLClient(
            model_name=model_name,
            model=model,
            forward_fn=forward_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr,
            tiers=tiers,
        )
        clients.append(client)

        param_count = sum(p.numel() for p in model.parameters())
        log.info("  %s: %.1fM params, tiers=%s, train=%d, val=%d",
                 model_name, param_count / 1e6, tiers,
                 len(train_loader.dataset), len(val_loader.dataset))

    return clients


def build_public_loader(args) -> torch.utils.data.DataLoader:
    """Build public data loader (episodes 10-11) with all sensor types."""
    from torch.utils.data import DataLoader

    public_episodes = [10, 11]
    all_sensors = {"front", "left", "right", "lidar"}

    ds = DrivingDataset(
        data_dir=args.data_dir,
        episodes=public_episodes,
        sensors=all_sensors,
        augment=False,
    )

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    log.info("Public data loader: %d samples (episodes %s)", len(ds), public_episodes)
    return loader


# ── Strategy execution ─────────────────────────────────────────

def run_strategy(strategy_name: str, args, device: torch.device) -> list[dict]:
    """Run a single FL strategy."""
    log.info("=" * 60)
    log.info("Starting FL strategy: %s", strategy_name)
    log.info("=" * 60)

    # KD strategies need private/public split
    is_kd_strategy = strategy_name in ("fedmd", "feddf")
    clients = build_clients(args, device, use_private_split=is_kd_strategy)

    # Build strategy
    strategy_cls = STRATEGY_REGISTRY[strategy_name]
    strategy_kwargs = {}

    if strategy_name in ("fedprox", "adafed"):
        strategy_kwargs["mu"] = args.mu
    if strategy_name == "adafed" and hasattr(args, "alpha_init"):
        strategy_kwargs["alpha_init"] = args.alpha_init
    if strategy_name in ("fedmd", "feddf"):
        public_loader = build_public_loader(args)
        strategy_kwargs["public_loader"] = public_loader
        strategy_kwargs["kd_weight"] = args.kd_weight
        if strategy_name == "feddf":
            strategy_kwargs["temperature"] = args.temperature

    strategy = strategy_cls(clients=clients, **strategy_kwargs)

    # Run server
    server = FLServer(
        strategy=strategy,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        output_dir=os.path.join(PROJECT_ROOT, "results"),
        weight_dir=os.path.join(PROJECT_ROOT, "weights"),
    )

    history = server.run()

    # Cleanup
    del clients, strategy, server
    torch.cuda.empty_cache()

    return history


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Federated Learning training with heterogeneous strategies"
    )
    parser.add_argument("--strategy", default="fedavg",
                        choices=list(STRATEGY_REGISTRY.keys()) + ["all"],
                        help="FL strategy to use (or 'all' for all 5)")
    parser.add_argument("--data-dir", default="data/driving",
                        help="Path to collected driving data")
    parser.add_argument("--rounds", type=int, default=20,
                        help="Number of FL rounds")
    parser.add_argument("--local-epochs", type=int, default=2,
                        help="Local training epochs per round")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Local learning rate")
    parser.add_argument("--workers", type=int, default=4)

    # Strategy-specific
    parser.add_argument("--mu", type=float, default=0.01,
                        help="FedProx proximal term weight")
    parser.add_argument("--kd-weight", type=float, default=1.0,
                        help="Knowledge distillation loss weight (FedMD/FedDF)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="FedDF confidence temperature")
    parser.add_argument("--alpha-init", type=float, default=0.5,
                        help="AdaFed initial blending alpha")

    args = parser.parse_args()

    # Resolve data dir
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(PROJECT_ROOT, args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    if args.strategy == "all":
        strategies = list(STRATEGY_REGISTRY.keys())
    else:
        strategies = [args.strategy]

    log.info("Strategies to run: %s", strategies)
    log.info("Rounds: %d, Local Epochs: %d, LR: %s",
             args.rounds, args.local_epochs, args.lr)

    t0 = time.time()
    all_results = {}

    for strategy_name in strategies:
        try:
            history = run_strategy(strategy_name, args, device)
            all_results[strategy_name] = history
        except Exception as e:
            log.error("Strategy %s failed: %s", strategy_name, e, exc_info=True)
            all_results[strategy_name] = None

    total_time = (time.time() - t0) / 60
    log.info("\n" + "=" * 60)
    log.info("ALL FL TRAINING COMPLETE")
    log.info("Total time: %.1f min", total_time)
    log.info("Strategies run: %s", list(all_results.keys()))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
