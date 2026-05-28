"""
TransFuser agent — wraps TransFuserNet into BaseModelAgent interface.

Requires: front camera + LiDAR BEV sensor.
"""

import carla
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from hete_fl.models.basic_driving_agent import BasicDrivingAgent
from hete_fl.models.base_agent import SensorData, SensorSpec
from hete_fl.models.transfuser.transfuser_model import TransFuserNet


class TransFuserAgent(BasicDrivingAgent):
    """TransFuser model agent — camera + LiDAR, Transformer fusion."""

    def __init__(self, model_name: str = "TransFuser", device: str = "cuda"):
        super().__init__(model_name=model_name, device=device)
        self._img_preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def build_model(self) -> nn.Module:
        return TransFuserNet(num_waypoints=5, pretrained=True)

    def load_weights(self, weight_path: str) -> None:
        state_dict = torch.load(
            weight_path, map_location=self.device, weights_only=True
        )
        self._model.load_state_dict(state_dict, strict=False)

    def get_sensor_specs(self) -> list[SensorSpec]:
        """TransFuser needs LiDAR BEV in addition to default cameras."""
        return [
            SensorSpec(
                sensor_type="sensor.lidar.ray_cast",
                transform=carla.Transform(
                    carla.Location(x=0.0, y=0.0, z=2.4)
                ),
                attributes={
                    "range": "50",
                    "channels": "32",
                    "points_per_second": "56000",
                    "rotation_frequency": "20",
                    "upper_fov": "10",
                    "lower_fov": "-30",
                },
                tag="lidar",
            ),
        ]

    @torch.no_grad()
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        if sensor_data.front_camera is None:
            return np.zeros((5, 2))

        img = self._img_preprocess(sensor_data.front_camera).unsqueeze(0)
        img = img.to(self.device)

        # LiDAR BEV: [128, 128] → [1, 1, 128, 128]
        if sensor_data.lidar_bev is not None:
            bev = torch.from_numpy(sensor_data.lidar_bev).float()
            bev = bev.unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            bev = torch.zeros(1, 1, 128, 128, device=self.device)

        speed = torch.tensor(
            [[sensor_data.speed_kmh / 40.0]], device=self.device
        )

        waypoints = self._model(img, bev, speed)
        return waypoints.cpu().numpy()[0]
