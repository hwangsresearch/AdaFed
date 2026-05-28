"""
Traffic Light Detection — Data Collection Script.

Drives a vehicle through CARLA (autopilot) and captures:
  - Front camera upper-region crops (where traffic lights appear)
  - Ground-truth traffic light state labels from CARLA API

GT API is used ONLY for labelling training data.
At inference time, the trained CNN runs on camera images alone (편법 아님).

Usage:
    python scripts/collect_tl_data.py --episodes 5 --ticks 2000
    python scripts/collect_tl_data.py --episodes 10 --ticks 3000 --map Town03

Output:  data/traffic_light/{red,green,yellow,none}/*.png
"""

import argparse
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

# ── Label mapping ──────────────────────────────────────────────
CARLA_TL_MAP = {
    carla.TrafficLightState.Red: "red",
    carla.TrafficLightState.Green: "green",
    carla.TrafficLightState.Yellow: "yellow",
}


def get_tl_state_for_vehicle(vehicle, world) -> str:
    """
    Get the traffic light state affecting this vehicle.

    Uses CARLA GT API — this is ONLY for training data labelling.
    Returns: "red", "green", "yellow", or "none"
    """
    # Check if vehicle is at a traffic light
    if vehicle.is_at_traffic_light():
        tl = vehicle.get_traffic_light()
        if tl is not None:
            state = tl.get_state()
            return CARLA_TL_MAP.get(state, "none")

    # Also check nearby traffic lights even if not directly "at" one
    # by scanning visible traffic lights within range
    vehicle_loc = vehicle.get_location()
    vehicle_tf = vehicle.get_transform()
    fwd = vehicle_tf.get_forward_vector()

    for tl in world.get_actors().filter("traffic.traffic_light*"):
        tl_loc = tl.get_location()
        dist = vehicle_loc.distance(tl_loc)
        if dist > 40.0:
            continue

        # Check if TL is roughly in front of vehicle
        to_tl = carla.Vector3D(
            tl_loc.x - vehicle_loc.x,
            tl_loc.y - vehicle_loc.y,
            0,
        )
        dot = fwd.x * to_tl.x + fwd.y * to_tl.y
        if dot < 0:  # behind vehicle
            continue

        # Within 40m and in front
        if dist < 25.0:
            state = tl.get_state()
            return CARLA_TL_MAP.get(state, "none")

    return "none"


def crop_tl_region(image: np.ndarray) -> np.ndarray:
    """
    Crop the upper-center portion of the front camera where
    traffic lights typically appear.

    Same crop region used by TrafficLightDetector at inference time.
    Tighter crop: top 35% height, center 50% width → focuses on TL area.
    """
    h, w = image.shape[:2]
    top = 0
    bottom = int(h * 0.35)
    left = int(w * 0.25)
    right = int(w * 0.75)
    return image[top:bottom, left:right]


def run_episode(client, world, args, episode_idx, save_dir, counters):
    """Run one data collection episode."""
    bp_lib = world.get_blueprint_library()
    spawn_pts = world.get_map().get_spawn_points()

    # Spawn ego vehicle
    bp = bp_lib.find("vehicle.tesla.model3")
    random.shuffle(spawn_pts)
    vehicle = None
    for sp in spawn_pts:
        vehicle = world.try_spawn_actor(bp, sp)
        if vehicle is not None:
            break
    if vehicle is None:
        log.error("Failed to spawn vehicle")
        return

    # Let physics settle
    for _ in range(10):
        world.tick()

    # Setup BasicAgent
    agent = BasicAgent(vehicle, target_speed=30,
                       opt_dict={"ignore_traffic_lights": False,
                                 "ignore_stop_signs": False})

    # Set random destination
    dest = random.choice(spawn_pts)
    while vehicle.get_location().distance(dest.location) < 50:
        dest = random.choice(spawn_pts)
    agent.set_destination(dest.location)

    # Attach front camera
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", "400")
    cam_bp.set_attribute("image_size_y", "300")
    cam_bp.set_attribute("fov", "100")
    cam_tf = carla.Transform(
        carla.Location(x=1.5, z=2.4),
        carla.Rotation(pitch=-5),
    )
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)

    # Camera callback
    latest_image = [None]

    def on_image(data):
        array = np.frombuffer(data.raw_data, dtype=np.uint8)
        array = array.reshape((data.height, data.width, 4))[:, :, :3]  # BGRA→BGR
        latest_image[0] = array[:, :, ::-1].copy()  # BGR→RGB

    camera.listen(on_image)

    log.info("Episode %d/%d — collecting %d ticks...",
             episode_idx + 1, args.episodes, args.ticks)

    # Spawn some NPC traffic for realism
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    npc_bps = [bp for bp in bp_lib.filter("vehicle.*")
               if int(bp.get_attribute("number_of_wheels")) == 4]
    npc_ids = []
    npc_pts = spawn_pts[10:]  # avoid ego spawn area
    random.shuffle(npc_pts)
    batch = []
    for sp in npc_pts[:30]:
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

    save_interval = max(1, args.save_every)
    saved_this_ep = 0

    try:
        for tick_i in range(args.ticks):
            world.tick()

            # Re-route if done
            if agent.done():
                dest = random.choice(spawn_pts)
                agent.set_destination(dest.location)

            control = agent.run_step()
            vehicle.apply_control(control)

            # Skip first frames (camera not ready)
            if tick_i < 20 or latest_image[0] is None:
                continue

            # Save at intervals
            if tick_i % save_interval != 0:
                continue

            # Get GT label
            label = get_tl_state_for_vehicle(vehicle, world)

            # Crop TL region
            crop = crop_tl_region(latest_image[0])

            # Save
            class_dir = os.path.join(save_dir, label)
            idx = counters[label]
            fname = f"ep{episode_idx:02d}_{idx:05d}.png"
            Image.fromarray(crop).save(os.path.join(class_dir, fname))
            counters[label] += 1
            saved_this_ep += 1

    finally:
        camera.stop()
        camera.destroy()
        vehicle.destroy()
        if npc_ids:
            client.apply_batch_sync(
                [carla.command.DestroyActor(nid) for nid in npc_ids], True
            )

    log.info("Episode %d done — saved %d crops. Totals: %s",
             episode_idx + 1, saved_this_ep,
             {k: v for k, v in counters.items()})


def main():
    parser = argparse.ArgumentParser(description="Collect TL training data")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town03")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of collection episodes")
    parser.add_argument("--ticks", type=int, default=2000,
                        help="Ticks per episode")
    parser.add_argument("--save-every", type=int, default=5,
                        help="Save a crop every N ticks")
    parser.add_argument("--out", default="data/traffic_light",
                        help="Output directory")
    args = parser.parse_args()

    # Create output dirs
    save_dir = os.path.join(
        os.path.dirname(__file__), "..", args.out
    )
    save_dir = os.path.abspath(save_dir)
    for label in ["red", "green", "yellow", "none"]:
        os.makedirs(os.path.join(save_dir, label), exist_ok=True)
    log.info("Saving to: %s", save_dir)

    # Connect to CARLA
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.load_world(args.map)

    # Synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 FPS
    world.apply_settings(settings)

    counters = {"red": 0, "green": 0, "yellow": 0, "none": 0}

    try:
        for ep in range(args.episodes):
            run_episode(client, world, args, ep, save_dir, counters)
    finally:
        # Restore async mode
        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

    log.info("=== Collection complete ===")
    log.info("Total samples: %s", counters)
    log.info("Saved to: %s", save_dir)


if __name__ == "__main__":
    main()
