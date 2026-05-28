"""
VAD agent — wraps VADNet into BaseModelAgent interface.

Camera-only (single front view adapted from 6-camera surround).
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from hete_fl.models.basic_driving_agent import BasicDrivingAgent
from hete_fl.models.base_agent import SensorData, SensorSpec
from hete_fl.models.vad.vad_model import VADNet


class VADAgent(BasicDrivingAgent):
    """VAD agent — front camera → BEV → vectorized planning."""

    def __init__(self, model_name: str = "VAD", device: str = "cuda"):
        super().__init__(model_name=model_name, device=device)
        self._preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def build_model(self) -> nn.Module:
        return VADNet(num_waypoints=5, pretrained=True)

    def load_weights(self, weight_path: str) -> None:
        state_dict = torch.load(
            weight_path, map_location=self.device, weights_only=True
        )
        self._model.load_state_dict(state_dict, strict=False)

    def get_sensor_specs(self) -> list[SensorSpec]:
        return []  # front camera only (default)

    @torch.no_grad()
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        if sensor_data.front_camera is None:
            return np.zeros((5, 2))

        img = self._preprocess(sensor_data.front_camera).unsqueeze(0)
        img = img.to(self.device)

        speed = torch.tensor(
            [[sensor_data.speed_kmh / 40.0]], device=self.device
        )

        waypoints = self._model(img, speed)
        return waypoints.cpu().numpy()[0]
