"""
Basic driving agent using CARLA's built-in BasicAgent.

Wraps CARLA's BasicAgent for proper lane following, turn handling,
and obstacle avoidance. Adds camera-based traffic light detection
and speed limits on top.

SAFETY: Traffic light detection uses the camera-based
TrafficLightDetector — NO CARLA GT APIs.
"""

import random

import carla
import numpy as np
import torch
import torch.nn as nn

from agents.navigation.basic_agent import BasicAgent as CarlaBasicAgent

from hete_fl.models.base_agent import (
    BaseModelAgent, SensorData, SensorSpec, TrafficLightState,
)
from hete_fl.safety.traffic_handler import TrafficLightDetector


class PlaceholderNet(nn.Module):
    """Minimal network placeholder — will be replaced by actual model."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.backbone(x)


class BasicDrivingAgent(BaseModelAgent):
    """
    Placeholder agent using CARLA's built-in BasicAgent for navigation.

    CARLA's BasicAgent provides:
    - Proper lane following via LocalPlanner
    - Vehicle obstacle avoidance (polygon-based)
    - Smooth turns at junctions
    - Automatic route recalculation

    We add our own safety rules on top:
    - Camera-based traffic light detection (ignore_traffic_lights=True
      disables the GT API; we detect via our own CNN)
    - Speed limits: 40 km/h max, 25 km/h junction, 0 km/h red light
    - Stuck recovery: re-route after prolonged standstill
    """

    STUCK_SPEED = 0.5       # km/h threshold for "stuck"

    # Graduated stuck recovery thresholds (ticks @ 20 FPS)
    STUCK_L1 = 40           # 2 sec → re-route
    STUCK_L2 = 80           # 4 sec → reverse manoeuvre
    STUCK_L3 = 140          # 7 sec → teleport to road

    REVERSE_DURATION = 30   # 1.5 sec of reversing
    WARMUP_TICKS = 40       # 2 sec: ignore BasicAgent obstacle brake

    # Traffic light temporal smoothing
    TL_CONFIRM_FRAMES = 3   # need 3 consecutive RED frames to confirm
    TL_RED_TIMEOUT = 300     # 15 sec: override stale RED (light should change)

    def __init__(self, model_name: str, device: str = "cuda"):
        super().__init__(model_name, device)
        self._carla_agent: CarlaBasicAgent | None = None
        self._map = None
        self._tl_detector = TrafficLightDetector(device=device)
        self.last_tl_state = TrafficLightState.NONE
        self._stuck_counter: int = 0
        self._reverse_ticks: int = 0       # >0 means currently reversing
        self._reverse_steer: float = 0.0   # steer direction during reverse
        self._recovery_count: int = 0      # how many times we've recovered
        self._tick: int = 0                 # total ticks since setup

        # TL smoothing state
        self._red_streak: int = 0          # consecutive RED detections
        self._red_stop_ticks: int = 0      # how long stopped due to RED

    def build_model(self) -> nn.Module:
        return PlaceholderNet()

    def load_weights(self, weight_path: str) -> None:
        pass  # placeholder — no weights to load

    def get_sensor_specs(self) -> list[SensorSpec]:
        return []  # default front/rear cameras are attached by SensorManager

    def predict(self, sensor_data: SensorData) -> np.ndarray:
        return np.zeros((1, 2))  # placeholder

    def detect_traffic_light(self, front_camera: np.ndarray) -> TrafficLightState:
        """Camera-based traffic light detection (NO CARLA GT)."""
        state = self._tl_detector.detect(front_camera)
        self.last_tl_state = state
        return state

    # ── Route management ──────────────────────────────────────────

    def setup_route(self, world: carla.World):
        """Create CARLA's BasicAgent and set first destination."""
        self._map = world.get_map()
        self._carla_agent = CarlaBasicAgent(
            self.vehicle,
            target_speed=self.MAX_SPEED,
            opt_dict={
                'ignore_traffic_lights': True,   # We detect TL via camera
                'ignore_stop_signs': True,
                'sampling_resolution': 2.0,
                'base_vehicle_threshold': 5.0,
                'detection_speed_ratio': 1.0,
            },
            map_inst=self._map,
        )
        self._set_random_destination()

    def _set_random_destination(self):
        """Pick a random far-away destination."""
        if self._carla_agent is None or self._map is None:
            return
        spawn_points = self._map.get_spawn_points()
        start = self.vehicle.get_location()
        dest = random.choice(spawn_points)
        while start.distance(dest.location) < 50.0:
            dest = random.choice(spawn_points)
        self._carla_agent.set_destination(dest.location)

    def get_next_waypoint(self) -> tuple:
        """Read-only: get current target waypoint (no side effects)."""
        if self._carla_agent is None:
            return None, False
        lp = self._carla_agent.get_local_planner()
        wp = lp.target_waypoint
        if wp is None:
            return None, False
        return wp, wp.is_junction

    # ── Override run_step ─────────────────────────────────────────

    def run_step(self, sensor_data: SensorData,
                 pid_controller=None) -> carla.VehicleControl:
        """
        Use CARLA's BasicAgent for navigation + our safety rules.

        The pid_controller parameter is accepted but ignored — CARLA's
        BasicAgent uses its own internal LocalPlanner with PID.
        """
        # ── 0. If currently in reverse manoeuvre, keep reversing ──
        if self._reverse_ticks > 0:
            self._reverse_ticks -= 1
            ctrl = carla.VehicleControl()
            ctrl.throttle = 0.6
            ctrl.steer = self._reverse_steer
            ctrl.reverse = True
            ctrl.hand_brake = False
            ctrl.manual_gear_shift = False
            if self._reverse_ticks == 0:
                # Done reversing → re-route
                self._set_random_destination()
                self._stuck_counter = 0
            return ctrl

        self._tick += 1

        # ── 1. Camera-based TL detection with temporal smoothing ──
        tl_state = TrafficLightState.NONE
        if sensor_data.front_camera is not None:
            raw_tl = self.detect_traffic_light(sensor_data.front_camera)

            if raw_tl == TrafficLightState.RED:
                self._red_streak += 1
            else:
                self._red_streak = 0
                self._red_stop_ticks = 0

            # Require N consecutive RED frames to confirm (filter noise)
            if self._red_streak >= self.TL_CONFIRM_FRAMES:
                self._red_stop_ticks += 1
                # Override stale RED after timeout (light should have changed)
                if self._red_stop_ticks < self.TL_RED_TIMEOUT:
                    tl_state = TrafficLightState.RED
                else:
                    # Timeout: probably false positive, reset and drive
                    self._red_streak = 0
                    self._red_stop_ticks = 0
            elif raw_tl == TrafficLightState.YELLOW:
                tl_state = TrafficLightState.YELLOW

        # 2. Re-route if destination reached
        if self._carla_agent is not None and self._carla_agent.done():
            self._set_random_destination()

        # 3. Get control (RED = brake, otherwise BasicAgent navigation)
        if tl_state == TrafficLightState.RED:
            control = carla.VehicleControl(brake=1.0)
        elif self._carla_agent is not None:
            control = self._carla_agent.run_step()
        else:
            control = carla.VehicleControl(throttle=0.3)

        # 3b. Warm-start: during first 2 sec, override false emergency
        #     brakes from BasicAgent's obstacle detection (nearby spawn
        #     vehicles trigger 5m detection → immediate stop).
        speed = self.get_speed()
        if (tl_state != TrafficLightState.RED
                and self._tick <= self.WARMUP_TICKS
                and speed < 3.0
                and control.brake > 0.3
                and control.throttle < 0.1):
            control.brake = 0.0
            control.throttle = 0.4

        # 4. Apply our speed limits
        speed = self.get_speed()
        target = self.get_target_speed(sensor_data.is_junction, tl_state)

        if speed > target + 5.0:
            control.throttle = 0.0
            control.brake = min(0.6, (speed - target) / 30.0)
        elif speed > target:
            control.throttle = max(0.0, control.throttle * 0.3)

        # ── 5. Graduated stuck recovery (runs even during RED!) ──
        if speed < self.STUCK_SPEED:
            self._stuck_counter += 1
        else:
            self._stuck_counter = 0
            self._recovery_count = 0  # reset on normal driving

        if self._stuck_counter >= self.STUCK_L3:
            # Level 3: teleport to nearest driveable road point
            self._teleport_to_road()
            self._stuck_counter = 0
            self._recovery_count = 0
            # Also reset TL state (was probably false positive)
            self._red_streak = 0
            self._red_stop_ticks = 0

        elif self._stuck_counter >= self.STUCK_L2:
            # Level 2: reverse manoeuvre to physically get unstuck
            self._start_reverse()
            self._red_streak = 0
            self._red_stop_ticks = 0
            return carla.VehicleControl(
                throttle=0.6, steer=self._reverse_steer,
                reverse=True, hand_brake=False,
                manual_gear_shift=False,
            )

        elif self._stuck_counter >= self.STUCK_L1:
            # Level 1: just re-route (maybe blocked by finished route)
            if self._stuck_counter == self.STUCK_L1:  # once
                self._set_random_destination()
                self._recovery_count += 1

        control.hand_brake = False
        control.manual_gear_shift = False
        return control

    # ── Stuck recovery helpers ─────────────────────────────────

    def _start_reverse(self):
        """Begin a reverse manoeuvre with random steer."""
        self._reverse_ticks = self.REVERSE_DURATION
        self._reverse_steer = random.uniform(-0.8, 0.8)
        self._recovery_count += 1

    def _teleport_to_road(self):
        """Emergency: teleport vehicle onto the nearest driveable lane."""
        if self._map is None:
            return
        loc = self.vehicle.get_location()
        wp = self._map.get_waypoint(
            loc, project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if wp is None:
            return
        # Move a bit forward along the lane to clear any obstacle
        forward = wp.next(8.0)
        if forward:
            wp = forward[0]
        tf = wp.transform
        tf.location.z += 0.5  # slight lift to avoid ground clipping
        self.vehicle.set_transform(tf)
        self._set_random_destination()
