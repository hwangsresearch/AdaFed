"""
UniAD agent — wraps UniADNet into BaseModelAgent interface.

Camera-only (single front view adapted from 6-camera surround).
Maintains temporal tracking features across frames.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from hete_fl.models.basic_driving_agent import BasicDrivingAgent
from hete_fl.models.base_agent import SensorData, SensorSpec
from hete_fl.models.uniad.uniad_model import UniADNet


class UniADAgent(BasicDrivingAgent):
    """UniAD agent — front camera → BEV → cascade → planning."""

    def __init__(self, model_name: str = "UniAD", device: str = "cuda"):
        super().__init__(model_name=model_name, device=device)
        self._preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        # Temporal tracking features
        self._prev_track_features: torch.Tensor | None = None

    def build_model(self) -> nn.Module:
        return UniADNet(num_waypoints=5, pretrained=True)

    def load_weights(self, weight_path: str) -> None:
        state_dict = torch.load(
            weight_path, map_location=self.device, weights_only=True
        )
        self._model.load_state_dict(state_dict, strict=False)

    def get_sensor_specs(self) -> list[SensorSpec]:
        return []  # front camera only (adapted from surround)

    @torch.no_grad()
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        if sensor_data.front_camera is None:
            return np.zeros((5, 2))

        img = self._preprocess(sensor_data.front_camera).unsqueeze(0)
        img = img.to(self.device)

        speed = torch.tensor(
            [[sensor_data.speed_kmh / 40.0]], device=self.device
        )

        waypoints, track_features = self._model(
            img, speed, self._prev_track_features
        )

        # Store for next frame
        self._prev_track_features = track_features

        return waypoints.cpu().numpy()[0]
