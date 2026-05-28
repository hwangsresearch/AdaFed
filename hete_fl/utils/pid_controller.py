"""
PID Controllers for vehicle longitudinal and lateral control.

Adapted from CARLA's PythonAPI/carla/agents/navigation/controller.py
with modifications for our heterogeneous FL framework.
"""

from collections import deque
import math

import carla
import numpy as np


def get_speed(vehicle: carla.Vehicle) -> float:
    """Get vehicle speed in km/h from velocity vector (legitimate odometer reading)."""
    vel = vehicle.get_velocity()
    return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)


class VehiclePIDController:
    """Combined longitudinal + lateral PID controller."""

    def __init__(self, vehicle: carla.Vehicle,
                 args_longitudinal: dict = None,
                 args_lateral: dict = None,
                 max_throttle: float = 0.75,
                 max_brake: float = 0.5,
                 max_steering: float = 0.8,
                 dt: float = 0.05):
        if args_longitudinal is None:
            args_longitudinal = {"K_P": 1.0, "K_I": 0.05, "K_D": 0.0}
        if args_lateral is None:
            args_lateral = {"K_P": 1.25, "K_I": 0.3, "K_D": 0.0}

        self.max_brake = max_brake
        self.max_throt = max_throttle
        self.max_steer = max_steering
        self._vehicle = vehicle
        self.past_steering = self._vehicle.get_control().steer

        self._lon_controller = PIDLongitudinalController(
            vehicle, dt=dt, **args_longitudinal
        )
        self._lat_controller = PIDLateralController(
            vehicle, dt=dt, **args_lateral
        )

    def run_step(self, target_speed: float, waypoint: carla.Waypoint) -> carla.VehicleControl:
        """
        Compute vehicle control to reach target_speed toward waypoint.

        Args:
            target_speed: desired speed in km/h
            waypoint: target carla.Waypoint to steer toward
        """
        acceleration = self._lon_controller.run_step(target_speed)
        current_steering = self._lat_controller.run_step(waypoint)

        control = carla.VehicleControl()

        if acceleration >= 0.0:
            control.throttle = min(acceleration, self.max_throt)
            control.brake = 0.0
        else:
            control.throttle = 0.0
            control.brake = min(abs(acceleration), self.max_brake)

        # Smooth steering transitions (max 0.1 change per tick)
        if current_steering > self.past_steering + 0.1:
            current_steering = self.past_steering + 0.1
        elif current_steering < self.past_steering - 0.1:
            current_steering = self.past_steering - 0.1

        if current_steering >= 0:
            steering = min(self.max_steer, current_steering)
        else:
            steering = max(-self.max_steer, current_steering)

        control.steer = steering
        control.hand_brake = False
        control.manual_gear_shift = False
        self.past_steering = steering

        return control


class PIDLongitudinalController:
    """PID controller for speed (throttle/brake)."""

    def __init__(self, vehicle: carla.Vehicle,
                 K_P: float = 1.0, K_I: float = 0.05, K_D: float = 0.0,
                 dt: float = 0.05):
        self._vehicle = vehicle
        self._k_p = K_P
        self._k_i = K_I
        self._k_d = K_D
        self._dt = dt
        self._error_buffer = deque(maxlen=10)

    def run_step(self, target_speed: float) -> float:
        """Compute throttle/brake to reach target_speed (km/h)."""
        current_speed = get_speed(self._vehicle)
        return self._pid_control(target_speed, current_speed)

    def _pid_control(self, target_speed: float, current_speed: float) -> float:
        error = target_speed - current_speed
        self._error_buffer.append(error)

        if len(self._error_buffer) >= 2:
            _de = (self._error_buffer[-1] - self._error_buffer[-2]) / self._dt
            _ie = sum(self._error_buffer) * self._dt
        else:
            _de = 0.0
            _ie = 0.0

        return float(np.clip(
            (self._k_p * error) + (self._k_d * _de) + (self._k_i * _ie),
            -1.0, 1.0
        ))


class PIDLateralController:
    """PID controller for steering."""

    def __init__(self, vehicle: carla.Vehicle,
                 K_P: float = 1.25, K_I: float = 0.3, K_D: float = 0.0,
                 dt: float = 0.05, offset: float = 0.0):
        self._vehicle = vehicle
        self._k_p = K_P
        self._k_i = K_I
        self._k_d = K_D
        self._dt = dt
        self._offset = offset
        self._e_buffer = deque(maxlen=10)

    def run_step(self, waypoint: carla.Waypoint) -> float:
        """Compute steering value to head toward waypoint."""
        return self._pid_control(waypoint, self._vehicle.get_transform())

    def _pid_control(self, waypoint: carla.Waypoint,
                     vehicle_transform: carla.Transform) -> float:
        ego_loc = vehicle_transform.location
        v_vec = vehicle_transform.get_forward_vector()
        v_vec = np.array([v_vec.x, v_vec.y, 0.0])

        if self._offset != 0:
            w_tran = waypoint.transform
            r_vec = w_tran.get_right_vector()
            w_loc = w_tran.location + carla.Location(
                x=self._offset * r_vec.x, y=self._offset * r_vec.y
            )
        else:
            w_loc = waypoint.transform.location

        w_vec = np.array([
            w_loc.x - ego_loc.x,
            w_loc.y - ego_loc.y,
            0.0
        ])

        wv_linalg = np.linalg.norm(w_vec) * np.linalg.norm(v_vec)
        if wv_linalg == 0:
            _dot = 1.0
        else:
            _dot = math.acos(
                np.clip(np.dot(w_vec, v_vec) / wv_linalg, -1.0, 1.0)
            )
        _cross = np.cross(v_vec, w_vec)
        if _cross[2] < 0:
            _dot *= -1.0

        self._e_buffer.append(_dot)
        if len(self._e_buffer) >= 2:
            _de = (self._e_buffer[-1] - self._e_buffer[-2]) / self._dt
            _ie = sum(self._e_buffer) * self._dt
        else:
            _de = 0.0
            _ie = 0.0

        return float(np.clip(
            (self._k_p * _dot) + (self._k_d * _de) + (self._k_i * _ie),
            -1.0, 1.0
        ))
