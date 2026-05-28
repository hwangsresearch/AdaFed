"""
Heterogeneous Autonomous Vehicle FL — Main Simulation

Spawns 7 autonomous driving model agents (TCP, TransFuser, InterFuser,
LAV, ReasonNet, VAD, UniAD) plus NPC traffic in CARLA 0.9.16.

UI: fullscreen chase camera behind the selected vehicle with HUD overlay.
Press Tab to switch between models, ESC to quit.

Usage:
    1. Start CARLA server:  scripts/run_carla_server.bat
    2. Run simulation:      conda activate hete_fl && python main.py
"""

import logging
import random
import sys

import carla
import numpy as np

# ── Ensure CARLA PythonAPI agents are importable ──────────────────
CARLA_PYTHON_API = "CARLA_0.9.16/PythonAPI/carla"
sys.path.insert(0, CARLA_PYTHON_API)

from hete_fl.carla_env.world_manager import WorldManager
from hete_fl.carla_env.sensor_manager import SensorManager, create_default_sensor_specs
from hete_fl.carla_env.lidar_utils import point_cloud_to_bev
from hete_fl.models import create_agent
from hete_fl.models.base_agent import SensorData, TrafficLightState
from hete_fl.ui.display import SimulationDisplay

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("main")

# ── Configuration ─────────────────────────────────────────────────
CARLA_HOST = "localhost"
CARLA_PORT = 2000
MAP_NAME   = "Town03"
FPS        = 20
NUM_NPC_VEHICLES = 30
NUM_WALKERS      = 20

MODEL_NAMES = [
    "TCP",
    "TransFuser",
    "InterFuser",
    "LAV",
    "ReasonNet",
    "VAD",
    "UniAD",
]

VEHICLE_BLUEPRINTS = [
    "vehicle.tesla.model3",
    "vehicle.audi.a2",
    "vehicle.bmw.grandtourer",
    "vehicle.citroen.c3",
    "vehicle.dodge.charger_2020",
    "vehicle.lincoln.mkz_2020",
    "vehicle.mini.cooper_s_2021",
]


# ── Helper ────────────────────────────────────────────────────────
class AgentSlot:
    """One model-agent with its vehicle, sensors, and camera data."""

    def __init__(self, agent, vehicle, sensor_mgr, plate, sensors, bp_name):
        self.agent = agent
        self.vehicle: carla.Vehicle = vehicle
        self.sensor_mgr: SensorManager = sensor_mgr
        self.plate: str = plate
        self.sensors: list[carla.Sensor] = sensors
        self.bp_name: str = bp_name

        # Sensor frames (filled by callbacks)
        self.front_image: np.ndarray | None = None
        self.chase_image: np.ndarray | None = None
        self.left_image: np.ndarray | None = None
        self.right_image: np.ndarray | None = None
        self.lidar_bev: np.ndarray | None = None

        # Status (updated each tick)
        self.speed: float = 0.0
        self.tl_state: TrafficLightState = TrafficLightState.NONE
        self.is_junction: bool = False
        self.last_control: carla.VehicleControl | None = None


def _make_sensor_cb(slot: AgentSlot, tag: str):
    """Return a callback that stores sensor data on the slot."""
    def _camera_cb(image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        rgb = array[:, :, :3][:, :, ::-1].copy()  # BGRA → RGB
        if tag == "front_camera":
            slot.front_image = rgb
        elif tag == "chase_camera":
            slot.chase_image = rgb
        elif tag == "left_camera":
            slot.left_image = rgb
        elif tag == "right_camera":
            slot.right_image = rgb

    def _lidar_cb(data):
        points = np.frombuffer(data.raw_data, dtype=np.float32)
        points = points.reshape(-1, 4)  # x, y, z, intensity
        slot.lidar_bev = point_cloud_to_bev(points)

    if tag == "lidar":
        return _lidar_cb
    return _camera_cb


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    wm: WorldManager | None = None
    display: SimulationDisplay | None = None
    slots: list[AgentSlot] = []
    npc_ids: list[int] = []
    walker_ids: list[int] = []
    ctrl_ids: list[int] = []
    original_settings = None

    try:
        # ── 1. Connect to CARLA ───────────────────────────────────
        log.info("Connecting to CARLA %s:%d ...", CARLA_HOST, CARLA_PORT)
        wm = WorldManager(host=CARLA_HOST, port=CARLA_PORT,
                          timeout=30.0, map_name=MAP_NAME)
        world = wm.world
        carla_map = wm.map
        bp_lib = wm.blueprint_library

        original_settings = world.get_settings()

        # ── 2. Synchronous mode ───────────────────────────────────
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(settings)

        tm = wm.client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)

        wm.set_weather("ClearNoon")
        log.info("World ready: %s (sync @ %d FPS)", MAP_NAME, FPS)

        # ── 3. Phase 1: Spawn all vehicles first ─────────────────
        spawn_pts = list(carla_map.get_spawn_points())
        random.shuffle(spawn_pts)

        # Filter spawn points:
        #  - NOT at junctions (cars get stuck immediately)
        #  - At least 3 forward waypoints exist (no dead-ends / walls)
        #  - Far enough apart from each other
        MIN_SPAWN_DIST = 15.0  # metres between agent vehicles
        safe_pts: list[carla.Transform] = []
        for sp in spawn_pts:
            wp = carla_map.get_waypoint(sp.location,
                                        project_to_road=True,
                                        lane_type=carla.LaneType.Driving)
            if wp is None:
                continue
            # Skip junction spawn points
            if wp.is_junction:
                continue
            # Ensure road ahead exists (not a dead-end facing a wall)
            fwd = wp.next(5.0)
            if not fwd:
                continue
            fwd2 = fwd[0].next(5.0)
            if not fwd2:
                continue
            # Keep distance from already-chosen points
            too_close = any(sp.location.distance(u.location) < MIN_SPAWN_DIST
                            for u in safe_pts)
            if not too_close:
                safe_pts.append(sp)

        log.info("Safe spawn points: %d / %d total",
                 len(safe_pts), len(spawn_pts))

        vehicles_info = []  # (name, vehicle, bp_name)
        used_spawn_locs = []  # track successful spawns for NPC exclusion
        for i, name in enumerate(MODEL_NAMES):
            bp_filter = VEHICLE_BLUEPRINTS[i % len(VEHICLE_BLUEPRINTS)]
            bps = list(bp_lib.filter(bp_filter))
            if not bps:
                bps = list(bp_lib.filter("vehicle.tesla.model3"))
            bp = bps[0]

            # Try multiple spawn points until one succeeds
            vehicle = None
            for sp in safe_pts:
                # Skip if too close to already-spawned vehicles
                if any(sp.location.distance(u) < MIN_SPAWN_DIST
                       for u in used_spawn_locs):
                    continue
                try:
                    vehicle = world.try_spawn_actor(bp, sp)
                    if vehicle is not None:
                        used_spawn_locs.append(sp.location)
                        break
                except Exception:
                    continue

            if vehicle is None:
                log.warning("Could not spawn %s — skipping", name)
                continue

            bp_name = bp.id.replace("vehicle.", "").replace(".", " ").title()
            vehicles_info.append((name, vehicle, bp_name))
            log.info("Spawned %s → %s", name, bp.id)

        # Apply handbrake during settling so cars don't roll away
        for _, vehicle, _ in vehicles_info:
            vehicle.apply_control(
                carla.VehicleControl(hand_brake=True, brake=1.0)
            )

        # Tick world to let physics settle BEFORE setting up routes
        log.info("Settling physics...")
        for _ in range(10):
            world.tick()

        # Release handbrake
        for _, vehicle, _ in vehicles_info:
            vehicle.apply_control(
                carla.VehicleControl(hand_brake=False, brake=0.0)
            )

        # ── 4. Phase 2: Create agents and routes ─────────────────
        for name, vehicle, bp_name in vehicles_info:
            agent = create_agent(model_name=name, device="cuda")
            agent.setup(vehicle)
            agent.setup_route(world)

            sensor_mgr = SensorManager(world, vehicle)
            specs = create_default_sensor_specs()
            # Add model-specific sensors (LiDAR, side cameras, etc.)
            model_specs = agent.get_sensor_specs()
            if model_specs:
                specs.extend(model_specs)
            carla_sensors = sensor_mgr.attach_from_specs(specs)

            plate = f"{name[:3].upper()}-{random.randint(1000,9999)}"
            slot = AgentSlot(agent, vehicle, sensor_mgr, plate,
                             carla_sensors, bp_name)

            # Register camera callbacks
            for sensor in carla_sensors:
                tag = [k for k, v in sensor_mgr.sensors.items()
                       if v.id == sensor.id]
                if tag:
                    sensor.listen(_make_sensor_cb(slot, tag[0]))

            slots.append(slot)

        log.info("All %d model agents ready.", len(slots))

        # ── 5. Spawn NPC traffic ─────────────────────────────────
        # Pass actual agent locations so NPCs don't spawn on top of them
        agent_locs = [s.vehicle.get_location() for s in slots]
        npc_ids = wm.spawn_npc_vehicles(
            count=NUM_NPC_VEHICLES, tm_port=8000,
            exclude_locations=agent_locs,
        )
        walker_ids, ctrl_ids = wm.spawn_walkers(count=NUM_WALKERS)
        log.info("NPC traffic: %d vehicles, %d walkers",
                 len(npc_ids), len(walker_ids))

        # ── 6. Pygame UI ─────────────────────────────────────────
        display = SimulationDisplay(width=1280, height=720)
        log.info("Pygame display ready.")

        # More settle ticks (cameras need a few frames to warm up)
        for _ in range(20):
            world.tick()

        # ── 7. Main loop ─────────────────────────────────────────
        log.info("Starting simulation loop — Tab to switch, ESC to quit")

        while True:
            world.tick()

            # Process each agent
            for slot in slots:
                wp, is_junc = slot.agent.get_next_waypoint()
                speed = slot.agent.get_speed()

                sensor_data = SensorData(
                    front_camera=slot.front_image,
                    left_camera=slot.left_image,
                    right_camera=slot.right_image,
                    lidar_bev=slot.lidar_bev,
                    speed_kmh=speed,
                    is_junction=is_junc,
                    target_waypoint=wp,
                )

                control = slot.agent.run_step(sensor_data)
                slot.vehicle.apply_control(control)

                # Update slot status
                slot.speed = speed
                slot.tl_state = slot.agent.last_tl_state
                slot.is_junction = is_junc
                slot.last_control = control

            # Build UI data
            agent_infos = []
            for slot in slots:
                v = slot.vehicle
                t = v.get_transform()
                agent_infos.append({
                    "name": slot.agent.model_name,
                    "speed": slot.speed,
                    "tl_state": slot.tl_state,
                    "is_junction": slot.is_junction,
                    "plate": slot.plate,
                    "vehicle_bp": slot.bp_name,
                    "front_image": slot.front_image,
                    "chase_image": slot.chase_image,
                    "location": (t.location.x, t.location.y),
                    "heading": t.rotation.yaw,
                    "control": {
                        "throttle": slot.last_control.throttle if slot.last_control else 0,
                        "steer": slot.last_control.steer if slot.last_control else 0,
                        "brake": slot.last_control.brake if slot.last_control else 0,
                    },
                })

            counts = wm.get_actor_counts()
            server_info = {
                "num_vehicles": counts["num_vehicles"],
                "num_walkers": counts["num_walkers"],
                "fps": display.clock.get_fps(),
            }

            display.render(agent_infos, server_info)

            if not display.tick(fps=FPS):
                log.info("User requested quit.")
                break

    except KeyboardInterrupt:
        log.info("Interrupted by user.")

    except Exception as e:
        log.error("Error: %s", e, exc_info=True)

    finally:
        log.info("Cleaning up...")

        if ctrl_ids and wm:
            actors = wm.world.get_actors(ctrl_ids)
            for a in actors:
                try:
                    a.stop()
                except Exception:
                    pass

        for slot in slots:
            try:
                slot.sensor_mgr.destroy_all()
            except Exception:
                pass
            try:
                if slot.vehicle.is_alive:
                    slot.vehicle.destroy()
            except Exception:
                pass

        if wm:
            wm.destroy_actors(ctrl_ids)
            wm.destroy_actors(walker_ids)
            wm.destroy_actors(npc_ids)

        if wm and original_settings:
            try:
                wm.world.apply_settings(original_settings)
            except Exception:
                pass

        if display:
            display.quit()

        log.info("Done.")


if __name__ == "__main__":
    main()
