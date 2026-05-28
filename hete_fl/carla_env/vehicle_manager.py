"""
Vehicle lifecycle management - spawn, configure, and destroy vehicles.
"""

import random

import carla

from hete_fl.carla_env.sensor_manager import SensorManager, create_default_sensor_specs
from hete_fl.models.base_agent import BaseModelAgent
from hete_fl.utils.pid_controller import VehiclePIDController


class ManagedVehicle:
    """A vehicle paired with its agent, sensors, and PID controller."""

    def __init__(self, vehicle: carla.Vehicle, agent: BaseModelAgent,
                 sensor_manager: SensorManager,
                 pid_controller: VehiclePIDController,
                 plate_number: str = ""):
        self.vehicle = vehicle
        self.agent = agent
        self.sensor_manager = sensor_manager
        self.pid_controller = pid_controller
        self.plate_number = plate_number

    def destroy(self):
        """Clean up vehicle and all its sensors."""
        self.sensor_manager.destroy_all()
        if self.vehicle.is_alive:
            self.vehicle.destroy()


class VehicleManager:
    """Manages spawning and lifecycle of all vehicles in the simulation."""

    def __init__(self, world: carla.World, map_inst: carla.Map):
        self.world = world
        self.map = map_inst
        self.blueprint_library = world.get_blueprint_library()
        self.managed_vehicles: list[ManagedVehicle] = []

    def spawn_vehicle_with_agent(
        self,
        agent: BaseModelAgent,
        spawn_point: carla.Transform,
        vehicle_filter: str = "vehicle.tesla.model3",
        sensor_config: dict = None,
        pid_config: dict = None,
    ) -> ManagedVehicle:
        """
        Spawn a vehicle and configure it with the given agent.

        Args:
            agent: The model agent to control this vehicle
            spawn_point: Where to spawn the vehicle
            vehicle_filter: Blueprint filter for vehicle type
            sensor_config: Sensor configuration dict
            pid_config: PID controller configuration dict

        Returns:
            ManagedVehicle with everything configured
        """
        # Find blueprint
        blueprints = self.blueprint_library.filter(vehicle_filter)
        if not blueprints:
            blueprints = self.blueprint_library.filter("vehicle.tesla.*")
        bp = random.choice(list(blueprints))

        # Generate a plate number based on model name
        plate_number = self._generate_plate(agent.model_name)

        # Spawn vehicle
        vehicle = self.world.spawn_actor(bp, spawn_point)

        # Setup agent
        agent.setup(vehicle)

        # Attach sensors
        sensor_mgr = SensorManager(self.world, vehicle)
        default_specs = create_default_sensor_specs(sensor_config)
        # Add any model-specific sensors
        model_specs = agent.get_sensor_specs()
        all_specs = default_specs + model_specs
        sensor_mgr.attach_from_specs(all_specs)

        # Create PID controller
        if pid_config is None:
            pid_config = {}
        pid = VehiclePIDController(
            vehicle,
            args_longitudinal=pid_config.get("longitudinal", {
                "K_P": 1.0, "K_I": 0.05, "K_D": 0.0
            }),
            args_lateral=pid_config.get("lateral", {
                "K_P": 1.25, "K_I": 0.3, "K_D": 0.0
            }),
            max_throttle=pid_config.get("max_throttle", 0.75),
            max_brake=pid_config.get("max_brake", 0.5),
            max_steering=pid_config.get("max_steering", 0.8),
            dt=pid_config.get("dt", 0.05),
        )

        managed = ManagedVehicle(
            vehicle=vehicle,
            agent=agent,
            sensor_manager=sensor_mgr,
            pid_controller=pid,
            plate_number=plate_number,
        )
        self.managed_vehicles.append(managed)
        return managed

    def destroy_all(self):
        """Destroy all managed vehicles and their sensors."""
        for mv in self.managed_vehicles:
            mv.destroy()
        self.managed_vehicles.clear()

    @staticmethod
    def _generate_plate(model_name: str) -> str:
        """Generate a license plate string from model name."""
        prefix = model_name[:3].upper()
        suffix = random.randint(1000, 9999)
        return f"{prefix}-{suffix}"
