"""
ReasonNet agent — wraps ReasonNetNet into BaseModelAgent interface.

Requires: front + left + right cameras + LiDAR BEV.
Maintains temporal memory across frames.
"""

import carla
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from hete_fl.models.basic_driving_agent import BasicDrivingAgent
from hete_fl.models.base_agent import SensorData, SensorSpec
from hete_fl.models.reasonnet.reasonnet_model import ReasonNetNet


class ReasonNetAgent(BasicDrivingAgent):
    """ReasonNet agent — 3 cameras + LiDAR + temporal reasoning."""

    def __init__(self, model_name: str = "ReasonNet", device: str = "cuda"):
        super().__init__(model_name=model_name, device=device)
        self._img_preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        # Temporal memory: stored tokens from previous frame
        self._prev_tokens: torch.Tensor | None = None

    def build_model(self) -> nn.Module:
        return ReasonNetNet(num_waypoints=5, pretrained=True)

    def load_weights(self, weight_path: str) -> None:
        state_dict = torch.load(
            weight_path, map_location=self.device, weights_only=True
        )
        self._model.load_state_dict(state_dict, strict=False)

    def get_sensor_specs(self) -> list[SensorSpec]:
        """Same sensors as InterFuser: left/right cameras + LiDAR."""
        return [
            SensorSpec(
                sensor_type="sensor.camera.rgb",
                transform=carla.Transform(
                    carla.Location(x=1.5, z=2.4),
                    carla.Rotation(yaw=-60),
                ),
                attributes={
                    "image_size_x": "400",
                    "image_size_y": "300",
                    "fov": "100",
                },
                tag="left_camera",
            ),
            SensorSpec(
                sensor_type="sensor.camera.rgb",
                transform=carla.Transform(
                    carla.Location(x=1.5, z=2.4),
                    carla.Rotation(yaw=60),
                ),
                attributes={
                    "image_size_x": "400",
                    "image_size_y": "300",
                    "fov": "100",
                },
                tag="right_camera",
            ),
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

    def _prep_image(self, img: np.ndarray | None) -> torch.Tensor:
        if img is not None:
            return self._img_preprocess(img).unsqueeze(0).to(self.device)
        return torch.zeros(1, 3, 256, 256, device=self.device)

    @torch.no_grad()
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        if sensor_data.front_camera is None:
            return np.zeros((5, 2))

        front = self._prep_image(sensor_data.front_camera)
        left = self._prep_image(sensor_data.left_camera)
        right = self._prep_image(sensor_data.right_camera)

        if sensor_data.lidar_bev is not None:
            bev = torch.from_numpy(sensor_data.lidar_bev).float()
            bev = bev.unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            bev = torch.zeros(1, 1, 128, 128, device=self.device)

        speed = torch.tensor(
            [[sensor_data.speed_kmh / 40.0]], device=self.device
        )

        waypoints, current_tokens = self._model(
            front, left, right, bev, speed, self._prev_tokens
        )

        # Store tokens for next frame
        self._prev_tokens = current_tokens

        return waypoints.cpu().numpy()[0]
