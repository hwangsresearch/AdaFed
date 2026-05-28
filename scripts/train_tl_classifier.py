"""
Traffic Light Classifier — Training Script.

Trains TrafficLightClassifier on data collected by collect_tl_data.py.

Usage:
    python scripts/train_tl_classifier.py
    python scripts/train_tl_classifier.py --data data/traffic_light --epochs 30 --bs 64

Input:  data/traffic_light/{red,green,yellow,none}/*.png
Output: weights/traffic_light/tl_classifier.pth
"""

import argparse
import logging
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from hete_fl.safety.traffic_handler import TrafficLightClassifier

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Class order must match TrafficLightDetector.STATE_MAP:
#   0=red, 1=green, 2=yellow, 3=none
CLASS_NAMES = ["red", "green", "yellow", "none"]


def build_dataloaders(data_dir: str, batch_size: int, val_split: float = 0.15):
    """
    Build train/val DataLoaders with class-balanced sampling.

    ImageFolder expects: data_dir/{red,green,yellow,none}/*.png
    """
    train_tf = transforms.Compose([
        transforms.Resize((144, 144)),
        transforms.RandomCrop(128),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                saturation=0.3, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    full_ds = datasets.ImageFolder(data_dir)

    # Remap class indices to match our ordering (red=0, green=1, yellow=2, none=3)
    folder_to_idx = full_ds.class_to_idx  # e.g. {'green':0, 'none':1, 'red':2, 'yellow':3}
    desired_order = {name: i for i, name in enumerate(CLASS_NAMES)}
    remap = {folder_to_idx[name]: desired_order[name]
             for name in CLASS_NAMES if name in folder_to_idx}

    # Apply remap to all targets
    full_ds.targets = [remap.get(t, t) for t in full_ds.targets]
    full_ds.samples = [(path, remap.get(t, t))
                       for path, t in full_ds.samples]

    # Split train/val
    n = len(full_ds)
    n_val = int(n * val_split)
    n_train = n - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    # Apply transforms via wrapper
    train_ds = _TransformSubset(train_ds, train_tf)
    val_ds = _TransformSubset(val_ds, val_tf)

    # Weighted sampler for class imbalance (none >> red/green/yellow)
    train_targets = [full_ds.targets[i] for i in train_ds.dataset.indices]
    class_counts = [0] * len(CLASS_NAMES)
    for t in train_targets:
        class_counts[t] += 1

    log.info("Class distribution (train): %s",
             {CLASS_NAMES[i]: c for i, c in enumerate(class_counts)})

    # Weight = 1 / count for each class
    weights = []
    for t in train_targets:
        w = 1.0 / max(class_counts[t], 1)
        weights.append(w)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                     replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                               sampler=sampler, num_workers=2,
                               pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                             shuffle=False, num_workers=2,
                             pin_memory=True)

    return train_loader, val_loader, class_counts


class _TransformSubset:
    """Apply transforms to a Subset."""

    def __init__(self, subset, transform):
        self.dataset = subset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, pred = logits.max(1)
        correct += pred.eq(labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0] * 4
    class_total = [0] * 4

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        _, pred = logits.max(1)
        correct += pred.eq(labels).sum().item()
        total += images.size(0)

        for c in range(4):
            mask = labels == c
            class_total[c] += mask.sum().item()
            class_correct[c] += pred[mask].eq(labels[mask]).sum().item()

    per_class_acc = {}
    for c in range(4):
        if class_total[c] > 0:
            per_class_acc[CLASS_NAMES[c]] = class_correct[c] / class_total[c]
        else:
            per_class_acc[CLASS_NAMES[c]] = 0.0

    return total_loss / total, correct / total, per_class_acc


def main():
    parser = argparse.ArgumentParser(description="Train TL classifier")
    parser.add_argument("--data", default="data/traffic_light",
                        help="Data directory (ImageFolder format)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="weights/traffic_light",
                        help="Output directory for weights")
    args = parser.parse_args()

    data_dir = os.path.join(PROJECT_ROOT, args.data)
    out_dir = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # Check data exists
    if not os.path.isdir(data_dir):
        log.error("Data directory not found: %s", data_dir)
        log.error("Run scripts/collect_tl_data.py first!")
        sys.exit(1)

    # Count images
    total_imgs = 0
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(data_dir, cls)
        if os.path.isdir(cls_dir):
            n = len([f for f in os.listdir(cls_dir)
                     if f.endswith((".png", ".jpg"))])
            total_imgs += n
            log.info("  %s: %d images", cls, n)

    if total_imgs < 100:
        log.error("Only %d images found — need at least 100. "
                  "Run collect_tl_data.py with more episodes!", total_imgs)
        sys.exit(1)

    log.info("Total: %d images", total_imgs)

    # Build data
    train_loader, val_loader, class_counts = build_dataloaders(
        data_dir, args.bs,
    )

    # Build model
    model = TrafficLightClassifier(num_classes=4).to(device)
    log.info("Model params: %d",
             sum(p.numel() for p in model.parameters()))

    # Class-weighted loss (in addition to balanced sampling)
    total_samples = sum(class_counts)
    class_weights = torch.tensor(
        [total_samples / max(c, 1) for c in class_counts],
        dtype=torch.float32,
    ).to(device)
    class_weights = class_weights / class_weights.sum() * len(CLASS_NAMES)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    best_val_acc = 0.0
    save_path = os.path.join(out_dir, "tl_classifier.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )
        val_loss, val_acc, per_class = evaluate(
            model, val_loader, criterion, device,
        )
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        log.info(
            "Epoch %2d/%d | "
            "Train loss=%.4f acc=%.1f%% | "
            "Val loss=%.4f acc=%.1f%% | "
            "lr=%.2e",
            epoch, args.epochs,
            train_loss, train_acc * 100,
            val_loss, val_acc * 100,
            lr,
        )
        log.info("  Per-class: %s",
                 {k: f"{v:.1%}" for k, v in per_class.items()})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            log.info("  -> Saved best model (val_acc=%.1f%%)", val_acc * 100)

    log.info("=== Training complete ===")
    log.info("Best val accuracy: %.1f%%", best_val_acc * 100)
    log.info("Weights saved to: %s", save_path)


if __name__ == "__main__":
    main()
