"""
Sensor management for CARLA vehicles.

Handles creation, attachment, and data collection from
cameras, LiDAR, and other sensors.
"""

import numpy as np
import carla

from hete_fl.models.base_agent import SensorSpec


class SensorManager:
    """Manages sensors attached to a single CARLA vehicle."""

    def __init__(self, world: carla.World, vehicle: carla.Vehicle):
        self.world = world
        self.vehicle = vehicle
        self.blueprint_library = world.get_blueprint_library()
        self.sensors: dict[str, carla.Sensor] = {}
        self.data: dict[str, any] = {}

    def attach_sensor(self, spec: SensorSpec) -> carla.Sensor:
        bp = self.blueprint_library.find(spec.sensor_type)
        for key, value in spec.attributes.items():
            bp.set_attribute(key, str(value))
        sensor = self.world.spawn_actor(bp, spec.transform, attach_to=self.vehicle)
        tag = spec.tag or spec.sensor_type
        self.sensors[tag] = sensor
        self.data[tag] = None
        return sensor

    def attach_from_specs(self, specs: list[SensorSpec]) -> list[carla.Sensor]:
        return [self.attach_sensor(spec) for spec in specs]

    def destroy_all(self):
        for sensor in self.sensors.values():
            if sensor.is_alive:
                if sensor.is_listening:
                    sensor.stop()
                sensor.destroy()
        self.sensors.clear()
        self.data.clear()


def create_default_sensor_specs(config: dict = None) -> list[SensorSpec]:
    """
    Every vehicle gets:
    - Front camera (400x300) for model inference + TL detection
    - Chase camera (960x540) behind/above for UI display
    """
    if config is None:
        config = {}

    front_cfg = config.get("front_camera", {})
    chase_cfg = config.get("chase_camera", {})

    specs = [
        # Front camera — model inference + traffic light detection
        SensorSpec(
            sensor_type="sensor.camera.rgb",
            transform=carla.Transform(
                carla.Location(x=1.5, y=0.0, z=2.4),
                carla.Rotation(pitch=0.0, yaw=0.0),
            ),
            attributes={
                "image_size_x": str(front_cfg.get("width", 400)),
                "image_size_y": str(front_cfg.get("height", 300)),
                "fov": str(front_cfg.get("fov", 100)),
            },
            tag="front_camera",
        ),
        # Chase camera — third-person view behind the car (like the CARLA example)
        SensorSpec(
            sensor_type="sensor.camera.rgb",
            transform=carla.Transform(
                carla.Location(
                    x=chase_cfg.get("x", -8.0),
                    y=chase_cfg.get("y", 0.0),
                    z=chase_cfg.get("z", 5.0),
                ),
                carla.Rotation(
                    pitch=chase_cfg.get("pitch", -15.0),
                    yaw=chase_cfg.get("yaw", 0.0),
                ),
            ),
            attributes={
                "image_size_x": str(chase_cfg.get("width", 960)),
                "image_size_y": str(chase_cfg.get("height", 540)),
                "fov": str(chase_cfg.get("fov", 90)),
            },
            tag="chase_camera",
        ),
    ]

    return specs
