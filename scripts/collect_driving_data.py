"""
Driving Behavior Data Collection — Imitation Learning.

Drives a vehicle through CARLA using BasicAgent (expert) and records:
  - Front / Left / Right camera images (JPEG)
  - LiDAR BEV (numpy)
  - Expert control (throttle, steer, brake)
  - Future waypoints in vehicle-local frame
  - Speed, junction state, traffic light state (GT for label)

Each model will use the sensors it needs during training:
  - TCP, VAD, UniAD: front camera only
  - TransFuser, LAV: front + LiDAR
  - InterFuser, ReasonNet: front + left + right + LiDAR

Usage:
    python scripts/collect_driving_data.py --episodes 15 --ticks 6000
    python scripts/collect_driving_data.py --episodes 20 --ticks 6000 --map Town03

Output:  data/driving/episode_XX/{front,left,right,lidar}/ + metadata.csv + waypoints.npy
"""

import argparse
import csv
import logging
import os
import random
import sys
import time

import numpy as np
from PIL import Image

# ── CARLA path ─────────────────────────────────────────────────
CARLA_ROOT = os.path.join(os.path.dirname(__file__), "..", "CARLA_0.9.16")
sys.path.insert(0, os.path.join(CARLA_ROOT, "PythonAPI", "carla"))
sys.path.insert(0, os.path.join(CARLA_ROOT, "PythonAPI", "carla", "agents"))

import carla
from agents.navigation.basic_agent import BasicAgent

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── GT traffic light label ────────────────────────────────────
CARLA_TL_MAP = {
    carla.TrafficLightState.Red: "red",
    carla.TrafficLightState.Green: "green",
    carla.TrafficLightState.Yellow: "yellow",
}


def get_tl_state_for_vehicle(vehicle, world) -> str:
    """Get GT traffic light state for labelling (NOT for runtime)."""
    if vehicle.is_at_traffic_light():
        tl = vehicle.get_traffic_light()
        if tl is not None:
            return CARLA_TL_MAP.get(tl.get_state(), "none")

    vehicle_loc = vehicle.get_location()
    fwd = vehicle.get_transform().get_forward_vector()

    for tl in world.get_actors().filter("traffic.traffic_light*"):
        tl_loc = tl.get_location()
        dist = vehicle_loc.distance(tl_loc)
        if dist > 40.0:
            continue
        dot = fwd.x * (tl_loc.x - vehicle_loc.x) + fwd.y * (tl_loc.y - vehicle_loc.y)
        if dot < 0:
            continue
        if dist < 25.0:
            return CARLA_TL_MAP.get(tl.get_state(), "none")
    return "none"


def get_future_waypoints(agent: BasicAgent, vehicle, n: int = 5) -> np.ndarray:
    """
    Extract next N waypoints from BasicAgent's plan, in vehicle-local frame.

    Vehicle-local: x = forward, y = right (CARLA convention).
    Returns: [n, 2] float32 array.
    """
    lp = agent.get_local_planner()
    plan = list(lp.get_plan())  # [(waypoint, RoadOption), ...]

    vt = vehicle.get_transform()
    v_loc = vt.location
    v_yaw = np.radians(vt.rotation.yaw)
    cos_y, sin_y = np.cos(-v_yaw), np.sin(-v_yaw)

    local_wps = []
    for wp, _ in plan:
        w_loc = wp.transform.location
        dx = w_loc.x - v_loc.x
        dy = w_loc.y - v_loc.y
        # Rotate world delta to vehicle-local frame
        local_x = dx * cos_y - dy * sin_y
        local_y = dx * sin_y + dy * cos_y
        local_wps.append([local_x, local_y])

    # Sample N waypoints at roughly equal spacing from the plan
    if len(local_wps) == 0:
        return np.zeros((n, 2), dtype=np.float32)

    local_wps = np.array(local_wps, dtype=np.float32)

    if len(local_wps) >= n:
        # Pick every k-th to get n evenly spaced
        indices = np.linspace(0, len(local_wps) - 1, n, dtype=int)
        return local_wps[indices]
    else:
        # Pad with last waypoint
        padded = np.zeros((n, 2), dtype=np.float32)
        padded[:len(local_wps)] = local_wps
        padded[len(local_wps):] = local_wps[-1]
        return padded


def lidar_to_bev(points_raw, bev_size=128):
    """Convert raw LiDAR bytes to BEV height map [bev_size, bev_size]."""
    if points_raw is None:
        return np.zeros((bev_size, bev_size), dtype=np.float32)

    points = np.frombuffer(points_raw, dtype=np.float32).reshape(-1, 4)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    x_range, y_range, z_range = (-25, 25), (-25, 25), (-2, 4)
    mask = ((x >= x_range[0]) & (x < x_range[1]) &
            (y >= y_range[0]) & (y < y_range[1]) &
            (z >= z_range[0]) & (z < z_range[1]))
    x, y, z = x[mask], y[mask], z[mask]

    if len(x) == 0:
        return np.zeros((bev_size, bev_size), dtype=np.float32)

    res = (x_range[1] - x_range[0]) / bev_size
    xi = np.clip(((x - x_range[0]) / res).astype(int), 0, bev_size - 1)
    yi = np.clip(((y - y_range[0]) / res).astype(int), 0, bev_size - 1)

    bev = np.full((bev_size, bev_size), z_range[0], dtype=np.float32)
    np.maximum.at(bev, (xi, yi), z)
    bev = np.clip((bev - z_range[0]) / (z_range[1] - z_range[0]), 0, 1)
    return bev


# ══════════════════════════════════════════════════════════════
#  Episode runner
# ══════════════════════════════════════════════════════════════

def run_episode(client, world, args, ep_idx, base_dir):
    """Run one data collection episode. Returns number of saved frames."""
    bp_lib = world.get_blueprint_library()
    carla_map = world.get_map()
    spawn_pts = carla_map.get_spawn_points()

    # ── Spawn ego vehicle ──────────────────────────────────────
    bp = bp_lib.find("vehicle.tesla.model3")
    random.shuffle(spawn_pts)
    vehicle = None
    for sp in spawn_pts:
        vehicle = world.try_spawn_actor(bp, sp)
        if vehicle is not None:
            break
    if vehicle is None:
        log.error("Failed to spawn vehicle")
        return 0

    vehicle.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
    for _ in range(10):
        world.tick()
    vehicle.apply_control(carla.VehicleControl(hand_brake=False))

    # ── BasicAgent (expert driver) ─────────────────────────────
    agent = BasicAgent(vehicle, target_speed=35,
                       opt_dict={"ignore_traffic_lights": False,
                                 "ignore_stop_signs": False,
                                 "sampling_resolution": 2.0})
    dest = random.choice(spawn_pts)
    while vehicle.get_location().distance(dest.location) < 50:
        dest = random.choice(spawn_pts)
    agent.set_destination(dest.location)

    # ── Attach sensors ─────────────────────────────────────────
    sensors = []

    # Front camera
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", "400")
    cam_bp.set_attribute("image_size_y", "300")
    cam_bp.set_attribute("fov", "100")
    front_cam = world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(pitch=-5)),
        attach_to=vehicle,
    )
    sensors.append(front_cam)

    # Left camera (yaw=-60)
    left_cam = world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(yaw=-60)),
        attach_to=vehicle,
    )
    sensors.append(left_cam)

    # Right camera (yaw=+60)
    right_cam = world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(yaw=60)),
        attach_to=vehicle,
    )
    sensors.append(right_cam)

    # LiDAR
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", "50")
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("points_per_second", "56000")
    lidar_bp.set_attribute("rotation_frequency", "20")
    lidar_bp.set_attribute("upper_fov", "10")
    lidar_bp.set_attribute("lower_fov", "-30")
    lidar_sensor = world.spawn_actor(
        lidar_bp,
        carla.Transform(carla.Location(x=0.0, z=2.4)),
        attach_to=vehicle,
    )
    sensors.append(lidar_sensor)

    # ── Sensor callbacks (thread-safe via list wrapping) ───────
    latest = {
        "front": [None], "left": [None],
        "right": [None], "lidar": [None],
    }

    def make_cam_cb(key):
        def cb(image):
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))[:, :, :3]
            latest[key][0] = arr[:, :, ::-1].copy()  # BGRA→RGB
        return cb

    def lidar_cb(data):
        latest["lidar"][0] = bytes(data.raw_data)

    front_cam.listen(make_cam_cb("front"))
    left_cam.listen(make_cam_cb("left"))
    right_cam.listen(make_cam_cb("right"))
    lidar_sensor.listen(lidar_cb)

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

    # ── Create episode output directories ──────────────────────
    ep_dir = os.path.join(base_dir, f"episode_{ep_idx:02d}")
    for sub in ["front", "left", "right", "lidar"]:
        os.makedirs(os.path.join(ep_dir, sub), exist_ok=True)

    csv_path = os.path.join(ep_dir, "metadata.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "frame", "speed_kmh", "throttle", "steer", "brake",
        "is_junction", "tl_state",
        "pos_x", "pos_y", "yaw",
    ])

    all_waypoints = []  # will be saved as .npy at the end

    log.info("Episode %d/%d — collecting %d ticks (save every %d = ~%d frames)...",
             ep_idx + 1, args.episodes, args.ticks, args.save_every,
             args.ticks // args.save_every)

    saved = 0
    warmup = 30  # skip first 30 ticks for sensor warmup
    reroute_count = 0

    try:
        for tick_i in range(args.ticks):
            world.tick()

            # Re-route if destination reached
            if agent.done():
                dest = random.choice(spawn_pts)
                while vehicle.get_location().distance(dest.location) < 50:
                    dest = random.choice(spawn_pts)
                agent.set_destination(dest.location)
                reroute_count += 1

            # Expert drives
            control = agent.run_step()
            vehicle.apply_control(control)

            # Skip warmup frames
            if tick_i < warmup:
                continue

            # Save at interval
            if tick_i % args.save_every != 0:
                continue

            # Check if sensors are ready
            if latest["front"][0] is None:
                continue

            # ── Gather data for this frame ─────────────────────
            vel = vehicle.get_velocity()
            speed = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2)**0.5

            vt = vehicle.get_transform()
            wp = world.get_map().get_waypoint(
                vt.location, project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            is_junction = wp.is_junction if wp else False

            tl_state = get_tl_state_for_vehicle(vehicle, world)

            # Future waypoints from expert plan
            wps = get_future_waypoints(agent, vehicle, n=5)
            all_waypoints.append(wps)

            # ── Save images ────────────────────────────────────
            fname = f"{saved:05d}"

            # Front camera (always available at this point)
            img = Image.fromarray(latest["front"][0])
            img.save(os.path.join(ep_dir, "front", f"{fname}.jpg"), quality=90)

            # Left camera
            if latest["left"][0] is not None:
                img = Image.fromarray(latest["left"][0])
                img.save(os.path.join(ep_dir, "left", f"{fname}.jpg"), quality=90)

            # Right camera
            if latest["right"][0] is not None:
                img = Image.fromarray(latest["right"][0])
                img.save(os.path.join(ep_dir, "right", f"{fname}.jpg"), quality=90)

            # LiDAR BEV
            bev = lidar_to_bev(latest["lidar"][0])
            np.save(os.path.join(ep_dir, "lidar", f"{fname}.npy"), bev)

            # ── Save metadata row ──────────────────────────────
            writer.writerow([
                saved,
                f"{speed:.2f}",
                f"{control.throttle:.4f}",
                f"{control.steer:.4f}",
                f"{control.brake:.4f}",
                int(is_junction),
                tl_state,
                f"{vt.location.x:.2f}",
                f"{vt.location.y:.2f}",
                f"{vt.rotation.yaw:.2f}",
            ])

            saved += 1

            # Progress log
            if saved % 500 == 0:
                log.info("  Episode %d: %d frames saved (tick %d/%d)",
                         ep_idx + 1, saved, tick_i, args.ticks)

    finally:
        csv_file.close()

        # Save waypoints as single numpy array
        if all_waypoints:
            wp_array = np.stack(all_waypoints, axis=0)  # [N, 5, 2]
            np.save(os.path.join(ep_dir, "waypoints.npy"), wp_array)

        # Cleanup sensors
        for s in sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass

        # Cleanup vehicle + NPCs
        try:
            vehicle.destroy()
        except Exception:
            pass
        if npc_ids:
            client.apply_batch_sync(
                [carla.command.DestroyActor(nid) for nid in npc_ids], True
            )

    log.info("Episode %d done — %d frames saved, %d re-routes.",
             ep_idx + 1, saved, reroute_count)
    return saved


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Collect driving behavior data for imitation learning"
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town03")
    parser.add_argument("--episodes", type=int, default=15,
                        help="Number of collection episodes")
    parser.add_argument("--ticks", type=int, default=6000,
                        help="Ticks per episode (6000 @ 20FPS = 5 min)")
    parser.add_argument("--save-every", type=int, default=3,
                        help="Save a frame every N ticks")
    parser.add_argument("--npcs", type=int, default=30,
                        help="NPC vehicles per episode")
    parser.add_argument("--out", default="data/driving",
                        help="Output directory")
    args = parser.parse_args()

    # Output directory
    base_dir = os.path.join(os.path.dirname(__file__), "..", args.out)
    base_dir = os.path.abspath(base_dir)
    os.makedirs(base_dir, exist_ok=True)
    log.info("Output: %s", base_dir)
    log.info("Plan: %d episodes × %d ticks, save every %d → ~%d frames/ep → ~%d total",
             args.episodes, args.ticks, args.save_every,
             args.ticks // args.save_every,
             args.episodes * args.ticks // args.save_every)

    # Connect to CARLA
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)

    log.info("Loading map: %s", args.map)
    world = client.load_world(args.map)

    # Synchronous mode
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 FPS
    world.apply_settings(settings)

    total_saved = 0
    t0 = time.time()

    try:
        for ep in range(args.episodes):
            saved = run_episode(client, world, args, ep, base_dir)
            total_saved += saved
            elapsed = time.time() - t0
            fps_real = total_saved / max(1, elapsed)
            log.info("Progress: %d/%d episodes, %d total frames (%.1f frames/sec real)",
                     ep + 1, args.episodes, total_saved, fps_real)
    finally:
        # Restore settings
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass

    elapsed = time.time() - t0
    log.info("=" * 60)
    log.info("Collection complete!")
    log.info("Total frames: %d", total_saved)
    log.info("Time: %.1f minutes", elapsed / 60)
    log.info("Saved to: %s", base_dir)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
