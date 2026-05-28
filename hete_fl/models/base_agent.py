"""
Base agent interface for all autonomous driving models.

All models must implement this interface to participate in the
Heterogeneous Federated Learning framework.

SAFETY RULES (편법 금지):
- NO use of vehicle.get_traffic_light() or any CARLA GT traffic light API
- NO use of vehicle.get_speed_limit() or GT speed limit API
- NO use of world.get_actors().filter('traffic.*') for GT state queries
- Traffic light detection MUST come from the model's own camera perception
- Junction detection via waypoint.is_junction IS allowed (HD Map = legitimate)
- Speed reading via vehicle.get_velocity() IS allowed (odometer = legitimate)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import carla
import numpy as np
import torch
import torch.nn as nn


class TrafficLightState(Enum):
    RED = "red"
    GREEN = "green"
    YELLOW = "yellow"
    NONE = "none"


@dataclass
class SensorSpec:
    """Specification for a sensor to attach to a vehicle."""
    sensor_type: str          # e.g. "sensor.camera.rgb"
    transform: carla.Transform
    attributes: dict = field(default_factory=dict)
    tag: str = ""             # identifier like "front_camera", "lidar"


@dataclass
class SensorData:
    """Container for one tick's worth of sensor data."""
    front_camera: Optional[np.ndarray] = None     # RGB [H, W, 3] uint8
    rear_camera: Optional[np.ndarray] = None      # RGB [H, W, 3] uint8
    lidar_bev: Optional[np.ndarray] = None        # BEV [H, W] float32
    left_camera: Optional[np.ndarray] = None
    right_camera: Optional[np.ndarray] = None
    speed_kmh: float = 0.0                        # current speed in km/h
    is_junction: bool = False                      # from HD Map (합법)
    target_waypoint: Optional[carla.Waypoint] = None
    route_waypoints: list = field(default_factory=list)


class BaseModelAgent(ABC):
    """
    Abstract base class for all autonomous driving model agents.

    Each model agent wraps a neural network and provides:
    1. Sensor requirements (what cameras/lidars it needs)
    2. Inference step (sensor data → vehicle control)
    3. Traffic light detection (from camera, NOT from CARLA GT)
    4. Access to the underlying nn.Module (for FL weight exchange)
    """

    MAX_SPEED = 40.0         # km/h - 직선 구간 최대 속도
    JUNCTION_SPEED = 25.0    # km/h - 교차로 감속 속도

    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.vehicle: Optional[carla.Vehicle] = None
        self._model: Optional[nn.Module] = None

    @abstractmethod
    def build_model(self) -> nn.Module:
        """Build and return the neural network model."""
        ...

    @abstractmethod
    def load_weights(self, weight_path: str) -> None:
        """Load pretrained weights from a .pth file."""
        ...

    @abstractmethod
    def get_sensor_specs(self) -> list[SensorSpec]:
        """
        Return the list of sensors this model requires.
        At minimum, every model needs a front RGB camera.
        """
        ...

    @abstractmethod
    def predict(self, sensor_data: SensorData) -> np.ndarray:
        """
        Run model inference on sensor data.

        Returns predicted waypoints as np.ndarray of shape [N, 2]
        where each row is (x, y) in vehicle-local coordinates.
        """
        ...

    @abstractmethod
    def detect_traffic_light(self, front_camera: np.ndarray) -> TrafficLightState:
        """
        Detect traffic light state from front camera image.

        This MUST use the model's own perception (camera-based).
        Using CARLA's get_traffic_light() API is FORBIDDEN.

        Args:
            front_camera: RGB image [H, W, 3] uint8 from front camera

        Returns:
            TrafficLightState indicating detected signal
        """
        ...

    def get_model(self) -> nn.Module:
        """Return the underlying PyTorch model for FL weight exchange."""
        if self._model is None:
            self._model = self.build_model()
            self._model.to(self.device)
        return self._model

    def get_target_speed(self, is_junction: bool,
                         traffic_light: TrafficLightState) -> float:
        """
        Determine target speed based on safety rules.

        Priority:
        1. Red light → full stop (0 km/h)
        2. Yellow light → slow down significantly (10 km/h)
        3. Junction → reduced speed (25 km/h)
        4. Otherwise → max speed (40 km/h)
        """
        if traffic_light == TrafficLightState.RED:
            return 0.0
        elif traffic_light == TrafficLightState.YELLOW:
            return 10.0
        elif is_junction:
            return self.JUNCTION_SPEED
        else:
            return self.MAX_SPEED

    def run_step(self, sensor_data: SensorData,
                 pid_controller) -> carla.VehicleControl:
        """
        Execute one complete step: perceive → decide → control.

        This is the main entry point called each simulation tick.
        """
        # 1. Detect traffic light from camera (편법 금지 - 자체 인지만!)
        tl_state = TrafficLightState.NONE
        if sensor_data.front_camera is not None:
            tl_state = self.detect_traffic_light(sensor_data.front_camera)

        # 2. Determine target speed based on safety rules
        target_speed = self.get_target_speed(
            sensor_data.is_junction, tl_state
        )

        # 3. If red light, emergency stop immediately
        if target_speed == 0.0:
            control = carla.VehicleControl()
            control.throttle = 0.0
            control.brake = 1.0
            control.steer = 0.0
            control.hand_brake = False
            control.manual_gear_shift = False
            return control

        # 4. Get model's predicted waypoints
        predicted_waypoints = self.predict(sensor_data)

        # 5. Use PID controller to follow waypoints at target speed
        if sensor_data.target_waypoint is not None:
            control = pid_controller.run_step(
                target_speed, sensor_data.target_waypoint
            )
        else:
            # Fallback: gentle forward
            control = carla.VehicleControl()
            control.throttle = 0.3
            control.brake = 0.0
            control.steer = 0.0

        control.hand_brake = False
        control.manual_gear_shift = False
        return control

    def setup(self, vehicle: carla.Vehicle, weight_path: str = "") -> None:
        """Initialize the agent with a CARLA vehicle."""
        self.vehicle = vehicle
        self._model = self.build_model()
        self._model.to(self.device)
        self._model.eval()
        if weight_path:
            self.load_weights(weight_path)

    def get_speed(self) -> float:
        """Get current vehicle speed in km/h (odometer reading = legitimate)."""
        if self.vehicle is None:
            return 0.0
        vel = self.vehicle.get_velocity()
        return 3.6 * (vel.x**2 + vel.y**2 + vel.z**2)**0.5

    def __repr__(self) -> str:
        return f"{self.model_name}Agent(device={self.device})"
