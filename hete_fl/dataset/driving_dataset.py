"""
Driving Behavior Dataset for Imitation Learning.

Loads collected CARLA driving data and provides samples for training
autonomous driving models via behavior cloning.

Waypoints are computed from actual future vehicle positions (not route plan)
to provide short-horizon trajectory targets (~10m ahead).
"""

import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ── Future position offsets for waypoint computation ──────────
# Each saved frame is 3 ticks apart at 20 FPS = 0.15s per frame.
# Offsets: look ahead [3, 7, 12, 18, 25] frames
#   → [0.45, 1.05, 1.80, 2.70, 3.75] seconds ahead
#   → at ~16 km/h avg (4.4 m/s): [2.0, 4.6, 7.9, 11.9, 16.5] meters
WP_FUTURE_OFFSETS = [3, 7, 12, 18, 25]
NUM_WAYPOINTS = len(WP_FUTURE_OFFSETS)


class DrivingDataset(Dataset):
    """
    PyTorch dataset for driving behavior cloning.

    Each sample provides:
      - front_image: [3, 256, 256] normalized
      - left_image:  [3, 256, 256] normalized  (optional)
      - right_image: [3, 256, 256] normalized  (optional)
      - lidar_bev:   [1, 128, 128] float       (optional)
      - speed:       [1] normalized (speed_kmh / 40)
      - waypoints:   [5, 2] vehicle-local future positions
      - control:     [3] (throttle, steer, brake)
      - is_junction:  int (0 or 1)

    Args:
        data_dir:    Root directory containing episode_XX folders.
        episodes:    List of episode indices to include.
        sensors:     Which sensors to load: subset of
                     {"front", "left", "right", "lidar"}.
        augment:     Apply data augmentation (train only).
    """

    def __init__(
        self,
        data_dir: str,
        episodes: list[int],
        sensors: set[str] | None = None,
        augment: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.sensors = sensors or {"front"}
        self.augment = augment

        # Image transforms
        self._img_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        self._img_augment = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

        # Load all episode metadata and build index
        self.samples = []  # (ep_dir, frame_idx, metadata_row)
        self._positions = {}  # ep_idx -> [(x, y, yaw), ...]
        self._load_episodes(episodes)

    def _load_episodes(self, episodes: list[int]):
        """Load metadata from each episode and build sample index."""
        for ep_idx in episodes:
            ep_dir = self.data_dir / f"episode_{ep_idx:02d}"
            csv_path = ep_dir / "metadata.csv"
            if not csv_path.exists():
                continue

            rows = []
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)

            # Store positions for waypoint computation
            positions = []
            for row in rows:
                positions.append((
                    float(row["pos_x"]),
                    float(row["pos_y"]),
                    float(row["yaw"]),
                ))
            self._positions[ep_idx] = positions

            # Only include frames that have enough future frames
            max_offset = max(WP_FUTURE_OFFSETS)
            valid_count = len(rows) - max_offset
            for i in range(valid_count):
                self.samples.append((ep_idx, ep_dir, i, rows[i]))

    def _compute_waypoints(self, ep_idx: int, frame_idx: int) -> np.ndarray:
        """
        Compute future waypoints from actual vehicle positions.

        Transforms future world positions to vehicle-local frame:
          local_x = forward, local_y = right
        """
        positions = self._positions[ep_idx]
        cur_x, cur_y, cur_yaw = positions[frame_idx]
        yaw_rad = np.radians(cur_yaw)
        cos_y, sin_y = np.cos(-yaw_rad), np.sin(-yaw_rad)

        waypoints = np.zeros((NUM_WAYPOINTS, 2), dtype=np.float32)
        for i, offset in enumerate(WP_FUTURE_OFFSETS):
            fut_idx = frame_idx + offset
            fut_x, fut_y, _ = positions[fut_idx]
            dx = fut_x - cur_x
            dy = fut_y - cur_y
            # World → vehicle-local
            waypoints[i, 0] = dx * cos_y - dy * sin_y  # forward
            waypoints[i, 1] = dx * sin_y + dy * cos_y  # right
        return waypoints

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ep_idx, ep_dir, frame_idx, row = self.samples[idx]

        transform = self._img_augment if self.augment else self._img_transform
        fname = f"{frame_idx:05d}"

        # ── Load images ────────────────────────────────────────
        sample = {}

        # Front camera (always loaded)
        front_path = ep_dir / "front" / f"{fname}.jpg"
        front_img = Image.open(front_path).convert("RGB")
        sample["front_image"] = transform(front_img)

        # Left camera
        if "left" in self.sensors:
            left_path = ep_dir / "left" / f"{fname}.jpg"
            if left_path.exists():
                left_img = Image.open(left_path).convert("RGB")
                sample["left_image"] = transform(left_img)
            else:
                sample["left_image"] = torch.zeros(3, 256, 256)

        # Right camera
        if "right" in self.sensors:
            right_path = ep_dir / "right" / f"{fname}.jpg"
            if right_path.exists():
                right_img = Image.open(right_path).convert("RGB")
                sample["right_image"] = transform(right_img)
            else:
                sample["right_image"] = torch.zeros(3, 256, 256)

        # LiDAR BEV
        if "lidar" in self.sensors:
            lidar_path = ep_dir / "lidar" / f"{fname}.npy"
            if lidar_path.exists():
                bev = np.load(lidar_path)
                sample["lidar_bev"] = torch.from_numpy(bev).float().unsqueeze(0)
            else:
                sample["lidar_bev"] = torch.zeros(1, 128, 128)

        # ── Scalar data ────────────────────────────────────────
        sample["speed"] = torch.tensor(
            [float(row["speed_kmh"]) / 40.0], dtype=torch.float32
        )

        # Waypoints from future positions
        sample["waypoints"] = torch.from_numpy(
            self._compute_waypoints(ep_idx, frame_idx)
        )

        # Expert control
        sample["control"] = torch.tensor([
            float(row["throttle"]),
            float(row["steer"]),
            float(row["brake"]),
        ], dtype=torch.float32)

        sample["is_junction"] = torch.tensor(
            [int(row["is_junction"])], dtype=torch.float32
        )

        return sample


# ── Sensor requirements per model ─────────────────────────────
MODEL_SENSORS = {
    "TCP":        {"front"},
    "TransFuser": {"front", "lidar"},
    "InterFuser": {"front", "left", "right", "lidar"},
    "LAV":        {"front", "lidar"},
    "ReasonNet":  {"front", "left", "right", "lidar"},
    "VAD":        {"front"},
    "UniAD":      {"front"},
}


def create_dataloaders(
    data_dir: str,
    model_name: str,
    batch_size: int = 16,
    num_workers: int = 4,
    train_episodes: list[int] | None = None,
    val_episodes: list[int] | None = None,
) -> tuple[DataLoader, DataLoader]:
    """
    Create train/val dataloaders for a specific model.

    Default split: episodes 0-11 = train, 12-14 = val.
    """
    if train_episodes is None:
        train_episodes = list(range(12))
    if val_episodes is None:
        val_episodes = [12, 13, 14]

    sensors = MODEL_SENSORS.get(model_name, {"front"})

    train_ds = DrivingDataset(
        data_dir, train_episodes, sensors=sensors, augment=True,
    )
    val_ds = DrivingDataset(
        data_dir, val_episodes, sensors=sensors, augment=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader
