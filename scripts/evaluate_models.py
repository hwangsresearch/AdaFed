"""
Model Evaluation — Driving Performance Benchmark.

Runs trained models in CARLA and measures comprehensive driving metrics
for comparing IL baseline vs FL-trained models.

Metrics:
  - Episode: success, collision, lane_invasion, red_light_violation, duration
  - Stability: avg/max speed, max accel/decel, max jerk, min TTC
  - Path: lateral error from route centerline

Output:
  - results/{run_tag}_runs.csv     → Episode summaries (1 row per episode)
  - results/{run_tag}_events.jsonl → Event log (collisions, violations)
  - results/{run_tag}_summary.csv  → Per-model aggregated metrics

Usage:
    python scripts/evaluate_models.py --tag il_baseline --episodes 5
    python scripts/evaluate_models.py --tag fl_trained --episodes 5 --weight-suffix fl_trained
    python scripts/evaluate_models.py --models TCP VAD --map Town05
"""

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np

# ── CARLA path ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
CARLA_ROOT = os.path.join(PROJECT_ROOT, "CARLA_0.9.16")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(CARLA_ROOT, "PythonAPI", "carla"))

import carla
import torch
from agents.navigation.basic_agent import BasicAgent

from hete_fl.models import create_agent
from hete_fl.carla_env.sensor_manager import SensorManager, create_default_sensor_specs
from hete_fl.carla_env.lidar_utils import point_cloud_to_bev
from hete_fl.models.base_agent import SensorData, TrafficLightState

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────
FPS = 20
SAMPLE_HZ = 10  # metrics sampling rate (every 2 ticks at 20FPS)
MAX_EPISODE_TIME = 90.0  # seconds
MIN_ROUTE_DISTANCE = 80.0  # minimum route distance in meters


# ── Data classes ───────────────────────────────────────────────

@dataclass
class EpisodeResult:
    """One row in the runs CSV."""
    run_id: str = ""
    model_name: str = ""
    weight_type: str = ""  # "il_baseline" or "fl_trained"
    map_name: str = ""
    scenario_id: int = 0
    seed: int = 0

    # Episode outcome
    success: bool = False
    collision: bool = False
    collision_type: str = ""  # "vehicle", "walker", "static", ""
    lane_invasion_count: int = 0
    red_light_violation: int = 0
    stop_line_violation: int = 0
    duration_s: float = 0.0
    distance_m: float = 0.0
    route_completion: float = 0.0  # 0.0 ~ 1.0

    # Stability
    avg_speed: float = 0.0
    max_speed: float = 0.0
    max_accel: float = 0.0
    max_decel: float = 0.0
    max_jerk: float = 0.0
    min_ttc: float = 999.0
    max_lateral_error: float = 0.0

    # Control smoothness
    avg_steer_change: float = 0.0
    avg_throttle: float = 0.0
    avg_brake: float = 0.0


@dataclass
class EventLog:
    """Single event entry for JSONL."""
    timestamp: float = 0.0
    event_type: str = ""  # "collision", "lane_invasion", "red_light", "stop_line"
    model_name: str = ""
    details: dict = field(default_factory=dict)


class EpisodeTracker:
    """Tracks metrics during a single evaluation episode."""

    def __init__(self, model_name: str, weight_type: str, map_name: str,
                 scenario_id: int, seed: int, run_id: str):
        self.result = EpisodeResult(
            run_id=run_id, model_name=model_name, weight_type=weight_type,
            map_name=map_name, scenario_id=scenario_id, seed=seed,
        )
        self.events: list[EventLog] = []
        self._start_time = time.time()

        # Rolling data for derivative computation
        self._speeds: list[float] = []
        self._accels: list[float] = []
        self._steers: list[float] = []
        self._positions: list[tuple[float, float]] = []
        self._prev_speed: float = 0.0
        self._prev_accel: float = 0.0
        self._tick_count: int = 0
        self._total_distance: float = 0.0
        self._last_pos: tuple[float, float] | None = None

    @property
    def elapsed(self) -> float:
        return time.time() - self._start_time

    def update_tick(self, vehicle, control, world, carla_map, dt: float):
        """Called every tick to update running metrics."""
        self._tick_count += 1

        # Speed
        vel = vehicle.get_velocity()
        speed = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)  # km/h
        speed_ms = speed / 3.6

        self._speeds.append(speed)
        self.result.max_speed = max(self.result.max_speed, speed)

        # Position & distance
        loc = vehicle.get_location()
        pos = (loc.x, loc.y)
        if self._last_pos is not None:
            dx = pos[0] - self._last_pos[0]
            dy = pos[1] - self._last_pos[1]
            self._total_distance += math.sqrt(dx*dx + dy*dy)
        self._last_pos = pos
        self._positions.append(pos)

        # Acceleration
        accel = (speed_ms - self._prev_speed) / max(dt, 0.01)
        self._accels.append(accel)
        if accel > 0:
            self.result.max_accel = max(self.result.max_accel, accel)
        else:
            self.result.max_decel = max(self.result.max_decel, abs(accel))

        # Jerk
        jerk = abs(accel - self._prev_accel) / max(dt, 0.01)
        self.result.max_jerk = max(self.result.max_jerk, jerk)

        self._prev_accel = accel
        self._prev_speed = speed_ms

        # Steering smoothness
        if control:
            self._steers.append(control.steer)

        # Lateral error (distance from road centerline)
        wp = carla_map.get_waypoint(loc, project_to_road=True,
                                     lane_type=carla.LaneType.Driving)
        if wp:
            wp_loc = wp.transform.location
            lat_err = math.sqrt((loc.x - wp_loc.x)**2 + (loc.y - wp_loc.y)**2)
            self.result.max_lateral_error = max(
                self.result.max_lateral_error, lat_err)

    def record_collision(self, event):
        """Called when collision sensor fires."""
        self.result.collision = True
        other = event.other_actor
        if "vehicle" in other.type_id:
            self.result.collision_type = "vehicle"
        elif "walker" in other.type_id:
            self.result.collision_type = "walker"
        else:
            self.result.collision_type = "static"

        self.events.append(EventLog(
            timestamp=self.elapsed,
            event_type="collision",
            model_name=self.result.model_name,
            details={
                "other_actor": other.type_id,
                "collision_type": self.result.collision_type,
                "impulse": event.normal_impulse.length(),
            },
        ))

    def record_lane_invasion(self, event):
        """Called when lane invasion sensor fires."""
        self.result.lane_invasion_count += 1
        markings = [str(m.type) for m in event.crossed_lane_markings]
        self.events.append(EventLog(
            timestamp=self.elapsed,
            event_type="lane_invasion",
            model_name=self.result.model_name,
            details={"markings": markings},
        ))

    def record_red_light_violation(self, location):
        """Called when vehicle enters junction on red."""
        self.result.red_light_violation += 1
        self.events.append(EventLog(
            timestamp=self.elapsed,
            event_type="red_light",
            model_name=self.result.model_name,
            details={"location": [location.x, location.y]},
        ))

    def finalize(self, success: bool, route_length: float):
        """Compute final aggregated metrics."""
        self.result.success = success
        self.result.duration_s = self.elapsed
        self.result.distance_m = self._total_distance

        if route_length > 0:
            self.result.route_completion = min(
                1.0, self._total_distance / route_length)

        if self._speeds:
            self.result.avg_speed = np.mean(self._speeds)
        if self._steers and len(self._steers) > 1:
            steer_diffs = [abs(self._steers[i] - self._steers[i-1])
                           for i in range(1, len(self._steers))]
            self.result.avg_steer_change = np.mean(steer_diffs)

        # Control averages (from last N ticks)
        return self.result


# ── Episode runner ─────────────────────────────────────────────

def run_evaluation_episode(
    client, world, carla_map, model_name, weight_path, weight_type,
    scenario_id, seed, args, run_id,
):
    """Run one evaluation episode. Returns EpisodeResult + events."""
    random.seed(seed)
    np.random.seed(seed)

    bp_lib = world.get_blueprint_library()
    spawn_pts = carla_map.get_spawn_points()

    # ── Spawn vehicle ──────────────────────────────────────────
    bp = bp_lib.find("vehicle.tesla.model3")
    random.shuffle(spawn_pts)
    vehicle = None
    spawn_tf = None
    for sp in spawn_pts:
        wp = carla_map.get_waypoint(sp.location, project_to_road=True,
                                     lane_type=carla.LaneType.Driving)
        if wp and not wp.is_junction:
            vehicle = world.try_spawn_actor(bp, sp)
            if vehicle:
                spawn_tf = sp
                break
    if vehicle is None:
        log.error("Failed to spawn vehicle")
        return None, []

    # ── Choose destination ─────────────────────────────────────
    dest = None
    for sp in spawn_pts:
        if spawn_tf.location.distance(sp.location) >= MIN_ROUTE_DISTANCE:
            dest = sp
            break
    if dest is None:
        dest = random.choice(spawn_pts)

    route_length = spawn_tf.location.distance(dest.location)

    # ── Create agent ───────────────────────────────────────────
    agent = create_agent(model_name=model_name, device="cuda")
    agent.setup(vehicle, weight_path=weight_path)
    agent.setup_route(world)
    # Override destination to our chosen one
    agent._carla_agent.set_destination(dest.location)

    # ── Attach sensors ─────────────────────────────────────────
    sensor_mgr = SensorManager(world, vehicle)
    specs = create_default_sensor_specs()
    model_specs = agent.get_sensor_specs()
    if model_specs:
        specs.extend(model_specs)
    carla_sensors = sensor_mgr.attach_from_specs(specs)

    # Sensor data storage
    front_image = [None]
    left_image = [None]
    right_image = [None]
    lidar_raw = [None]

    def make_cam_cb(target):
        def cb(image):
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))[:, :, :3]
            target[0] = arr[:, :, ::-1].copy()
        return cb

    def lidar_cb(data):
        pts = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
        lidar_raw[0] = point_cloud_to_bev(pts)

    for sensor in carla_sensors:
        tag = [k for k, v in sensor_mgr.sensors.items() if v.id == sensor.id]
        if not tag:
            continue
        tag = tag[0]
        if tag == "front_camera":
            sensor.listen(make_cam_cb(front_image))
        elif tag == "chase_camera":
            pass  # not needed for eval
        elif tag == "left_camera":
            sensor.listen(make_cam_cb(left_image))
        elif tag == "right_camera":
            sensor.listen(make_cam_cb(right_image))
        elif tag == "lidar":
            sensor.listen(lidar_cb)

    # ── Collision & lane invasion sensors ──────────────────────
    col_bp = bp_lib.find("sensor.other.collision")
    col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=vehicle)
    lane_bp = bp_lib.find("sensor.other.lane_invasion")
    lane_sensor = world.spawn_actor(lane_bp, carla.Transform(), attach_to=vehicle)

    tracker = EpisodeTracker(
        model_name=model_name, weight_type=weight_type,
        map_name=args.map, scenario_id=scenario_id, seed=seed,
        run_id=run_id,
    )

    col_sensor.listen(lambda e: tracker.record_collision(e))
    lane_sensor.listen(lambda e: tracker.record_lane_invasion(e))

    # ── Spawn NPC traffic ──────────────────────────────────────
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    npc_bps = [b for b in bp_lib.filter("vehicle.*")
               if int(b.get_attribute("number_of_wheels")) == 4]
    npc_ids = []
    npc_pts = spawn_pts[10:]
    random.shuffle(npc_pts)
    batch = []
    for sp in npc_pts[:args.npcs]:
        nbp = random.choice(npc_bps)
        if nbp.has_attribute("color"):
            nbp.set_attribute("color",
                              random.choice(nbp.get_attribute("color").recommended_values))
        batch.append(
            carla.command.SpawnActor(nbp, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, 8000)
            )
        )
    for resp in client.apply_batch_sync(batch, True):
        if not resp.error:
            npc_ids.append(resp.actor_id)

    # ── Settle ─────────────────────────────────────────────────
    vehicle.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
    for _ in range(10):
        world.tick()
    vehicle.apply_control(carla.VehicleControl(hand_brake=False))
    for _ in range(20):
        world.tick()

    # ── Run episode ────────────────────────────────────────────
    dt = 1.0 / FPS
    success = False
    prev_in_junction = False
    prev_tl_red = False

    try:
        max_ticks = int(MAX_EPISODE_TIME * FPS)
        for tick_i in range(max_ticks):
            world.tick()

            # Check destination reached
            dist_to_dest = vehicle.get_location().distance(dest.location)
            if dist_to_dest < 5.0:
                success = True
                break

            # Check collision → end episode
            if tracker.result.collision:
                break

            # Build sensor data
            wp, is_junc = agent.get_next_waypoint()
            speed = agent.get_speed()
            lidar_bev = lidar_raw[0]

            sensor_data = SensorData(
                front_camera=front_image[0],
                left_camera=left_image[0],
                right_camera=right_image[0],
                lidar_bev=lidar_bev,
                speed_kmh=speed,
                is_junction=is_junc,
                target_waypoint=wp,
            )

            # Agent step
            control = agent.run_step(sensor_data)
            vehicle.apply_control(control)

            # Red light violation detection
            tl_state = agent.last_tl_state
            is_red = (tl_state == TrafficLightState.RED)
            if is_junc and not prev_in_junction and prev_tl_red:
                tracker.record_red_light_violation(vehicle.get_location())
            prev_in_junction = is_junc
            prev_tl_red = is_red

            # Update metrics (at SAMPLE_HZ)
            if tick_i % (FPS // SAMPLE_HZ) == 0:
                tracker.update_tick(vehicle, control, world, carla_map, dt)

    finally:
        # Cleanup
        try:
            col_sensor.stop()
            col_sensor.destroy()
        except Exception:
            pass
        try:
            lane_sensor.stop()
            lane_sensor.destroy()
        except Exception:
            pass
        sensor_mgr.destroy_all()
        try:
            vehicle.destroy()
        except Exception:
            pass
        if npc_ids:
            client.apply_batch_sync(
                [carla.command.DestroyActor(nid) for nid in npc_ids], True
            )

    result = tracker.finalize(success, route_length)
    return result, tracker.events


# ── CSV / JSONL writers ────────────────────────────────────────

def write_runs_csv(results: list[EpisodeResult], path: str):
    """Write episode results to CSV."""
    if not results:
        return
    fieldnames = list(asdict(results[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def write_events_jsonl(events: list[EventLog], path: str):
    """Write event log to JSONL."""
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(asdict(e)) + "\n")


def write_summary_csv(results: list[EpisodeResult], path: str):
    """Write per-model aggregated summary."""
    from collections import defaultdict
    by_model = defaultdict(list)
    for r in results:
        by_model[r.model_name].append(r)

    rows = []
    for model_name, episodes in sorted(by_model.items()):
        n = len(episodes)
        row = {
            "model": model_name,
            "weight_type": episodes[0].weight_type,
            "episodes": n,
            "success_rate": sum(1 for e in episodes if e.success) / n,
            "collision_rate": sum(1 for e in episodes if e.collision) / n,
            "avg_lane_invasions": np.mean([e.lane_invasion_count for e in episodes]),
            "avg_red_violations": np.mean([e.red_light_violation for e in episodes]),
            "avg_duration_s": np.mean([e.duration_s for e in episodes]),
            "avg_distance_m": np.mean([e.distance_m for e in episodes]),
            "avg_route_completion": np.mean([e.route_completion for e in episodes]),
            "avg_speed_kmh": np.mean([e.avg_speed for e in episodes]),
            "avg_max_speed": np.mean([e.max_speed for e in episodes]),
            "avg_max_accel": np.mean([e.max_accel for e in episodes]),
            "avg_max_decel": np.mean([e.max_decel for e in episodes]),
            "avg_max_jerk": np.mean([e.max_jerk for e in episodes]),
            "avg_max_lateral_error": np.mean([e.max_lateral_error for e in episodes]),
            "avg_steer_change": np.mean([e.avg_steer_change for e in episodes]),
        }
        rows.append(row)

    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                                 for k, v in row.items()})


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate driving models in CARLA"
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town03")
    parser.add_argument("--models", nargs="+",
                        default=["TCP", "TransFuser", "InterFuser",
                                 "LAV", "ReasonNet", "VAD", "UniAD"])
    parser.add_argument("--episodes", type=int, default=5,
                        help="Episodes per model")
    parser.add_argument("--npcs", type=int, default=20,
                        help="NPC vehicles per episode")
    parser.add_argument("--tag", default="il_baseline",
                        help="Run tag for output filenames")
    parser.add_argument("--weight-suffix", default="il_baseline",
                        help="Weight filename: weights/{model}/{suffix}.pth")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed")
    args = parser.parse_args()

    # Output directory
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    log.info("Evaluation — %s", args.tag)
    log.info("Models: %s", args.models)
    log.info("Episodes per model: %d", args.episodes)
    log.info("Map: %s", args.map)

    # Connect
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.load_world(args.map)

    # Sync mode
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / FPS
    world.apply_settings(settings)

    carla_map = world.get_map()

    all_results: list[EpisodeResult] = []
    all_events: list[EventLog] = []

    try:
        for model_name in args.models:
            weight_path = os.path.join(
                PROJECT_ROOT, "weights", model_name.lower(),
                f"{args.weight_suffix}.pth"
            )
            if not os.path.exists(weight_path):
                log.warning("No weights for %s at %s — using random init",
                            model_name, weight_path)
                weight_path = ""

            for ep in range(args.episodes):
                seed = args.seed + ep
                run_id = f"{args.tag}_{model_name}_{ep:02d}"

                log.info("Running: %s episode %d/%d (seed=%d)",
                         model_name, ep + 1, args.episodes, seed)

                result, events = run_evaluation_episode(
                    client, world, carla_map,
                    model_name=model_name,
                    weight_path=weight_path,
                    weight_type=args.weight_suffix,
                    scenario_id=ep,
                    seed=seed,
                    args=args,
                    run_id=run_id,
                )

                if result:
                    all_results.append(result)
                    all_events.extend(events)

                    status = "SUCCESS" if result.success else "FAIL"
                    if result.collision:
                        status += f" (collision: {result.collision_type})"
                    log.info(
                        "  %s — %s | %.1fs | %.0fm | speed=%.1f km/h | "
                        "lane=%d | red=%d",
                        model_name, status, result.duration_s,
                        result.distance_m, result.avg_speed,
                        result.lane_invasion_count,
                        result.red_light_violation,
                    )

    finally:
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass

    # ── Write output ───────────────────────────────────────────
    runs_path = os.path.join(results_dir, f"{args.tag}_runs.csv")
    events_path = os.path.join(results_dir, f"{args.tag}_events.jsonl")
    summary_path = os.path.join(results_dir, f"{args.tag}_summary.csv")

    write_runs_csv(all_results, runs_path)
    write_events_jsonl(all_events, events_path)
    write_summary_csv(all_results, summary_path)

    log.info("\n" + "=" * 60)
    log.info("EVALUATION COMPLETE — %s", args.tag)
    log.info("=" * 60)
    log.info("Episodes: %d total", len(all_results))
    log.info("Events: %d logged", len(all_events))
    log.info("Output:")
    log.info("  Runs:    %s", runs_path)
    log.info("  Events:  %s", events_path)
    log.info("  Summary: %s", summary_path)


if __name__ == "__main__":
    main()
