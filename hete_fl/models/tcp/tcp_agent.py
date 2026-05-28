"""
TCP agent — wraps TCPNet into the BaseModelAgent interface.

Extends BasicDrivingAgent to reuse CARLA BasicAgent navigation,
stuck recovery, and route management.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from hete_fl.models.basic_driving_agent import BasicDrivingAgent
from hete_fl.models.base_agent import SensorData, SensorSpec
from hete_fl.models.tcp.tcp_model import TCPNet


class TCPAgent(BasicDrivingAgent):
    """TCP model agent — camera-only, ResNet-34 backbone."""

    def __init__(self, model_name: str = "TCP", device: str = "cuda"):
        super().__init__(model_name=model_name, device=device)
        self._preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def build_model(self) -> nn.Module:
        return TCPNet(num_waypoints=5, pretrained=True)

    def load_weights(self, weight_path: str) -> None:
        state_dict = torch.load(
            weight_path, map_location=self.device, weights_only=True
        )
        self._model.load_state_dict(state_dict, strict=False)

    def get_sensor_specs(self) -> list[SensorSpec]:
        return []  # TCP only needs front camera (default)

    @torch.no_grad()
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        if sensor_data.front_camera is None:
            return np.zeros((5, 2))

        img = self._preprocess(sensor_data.front_camera).unsqueeze(0)
        img = img.to(self.device)

        speed = torch.tensor(
            [[sensor_data.speed_kmh / 40.0]], device=self.device
        )

        waypoints, _ = self._model(img, speed)
        return waypoints.cpu().numpy()[0]  # [5, 2]
