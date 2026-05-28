"""
CARLA world management - connection, map loading, weather, traffic, and NPC spawning.
"""

import logging
import random
import time

import carla
import yaml

log = logging.getLogger(__name__)


class WorldManager:
    """Manages the CARLA world connection and configuration."""

    def __init__(self, config_path: str = None, host: str = "localhost",
                 port: int = 2000, timeout: float = 30.0,
                 map_name: str = "Town03"):
        if config_path:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
            carla_cfg = cfg.get("carla", {})
            host = carla_cfg.get("host", host)
            port = carla_cfg.get("port", port)
            timeout = carla_cfg.get("timeout", timeout)
            map_name = carla_cfg.get("map", map_name)

        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.load_world(map_name)
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.map.get_spawn_points()

    def get_spawn_points(self, count: int = None) -> list:
        """Get spawn points, optionally limited to `count`."""
        points = list(self.spawn_points)
        if count is not None:
            random.shuffle(points)
            return points[:count]
        return points

    def get_vehicle_blueprints(self, filter_pattern: str = "vehicle.*") -> list:
        """Get available vehicle blueprints."""
        blueprints = self.blueprint_library.filter(filter_pattern)
        # Filter to 4-wheeled vehicles only
        return [bp for bp in blueprints
                if int(bp.get_attribute("number_of_wheels")) == 4]

    def set_weather(self, preset: str = "ClearNoon"):
        """Set weather preset."""
        weather_presets = {
            "ClearNoon": carla.WeatherParameters.ClearNoon,
            "CloudyNoon": carla.WeatherParameters.CloudyNoon,
            "WetNoon": carla.WeatherParameters.WetNoon,
            "ClearSunset": carla.WeatherParameters.ClearSunset,
        }
        if preset in weather_presets:
            self.world.set_weather(weather_presets[preset])

    # ── NPC spawning ────────────────────────────────────────────

    def spawn_npc_vehicles(self, count: int = 30,
                           tm_port: int = 8000,
                           exclude_locations: list | None = None,
                           min_dist: float = 10.0) -> list[int]:
        """
        Spawn NPC vehicles with TrafficManager autopilot.

        Args:
            exclude_locations: carla.Location list (agent vehicles) to keep
                               distance from.
            min_dist: minimum metres from any exclude_location.
        Returns list of spawned actor IDs.
        """
        tm = self.client.get_trafficmanager(tm_port)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)

        blueprints = self.get_vehicle_blueprints()
        all_pts = list(self.spawn_points)

        # Filter out spawn points too close to agent vehicles
        if exclude_locations:
            spawn_pts = [
                p for p in all_pts
                if all(p.location.distance(loc) >= min_dist
                       for loc in exclude_locations)
            ]
        else:
            spawn_pts = all_pts
        random.shuffle(spawn_pts)

        batch = []
        for i, transform in enumerate(spawn_pts[:count]):
            bp = random.choice(blueprints)
            if bp.has_attribute("color"):
                bp.set_attribute(
                    "color",
                    random.choice(bp.get_attribute("color").recommended_values),
                )
            batch.append(
                carla.command.SpawnActor(bp, transform).then(
                    carla.command.SetAutopilot(
                        carla.command.FutureActor, True, tm_port
                    )
                )
            )

        ids = []
        results = self.client.apply_batch_sync(batch, True)
        for resp in results:
            if not resp.error:
                ids.append(resp.actor_id)
        log.info("Spawned %d / %d NPC vehicles", len(ids), count)
        return ids

    def spawn_walkers(self, count: int = 20) -> tuple[list[int], list[int]]:
        """
        Spawn pedestrian walkers with AI controllers.

        Returns (walker_ids, controller_ids).
        """
        walker_bps = self.blueprint_library.filter("walker.pedestrian.*")

        # 1. Collect valid spawn locations
        spawn_points = []
        for _ in range(count * 2):  # try extra in case some fail
            loc = self.world.get_random_location_from_navigation()
            if loc is not None:
                sp = carla.Transform(location=loc)
                spawn_points.append(sp)
            if len(spawn_points) >= count:
                break

        # 2. Batch-spawn walkers
        batch = []
        speeds = []
        for sp in spawn_points:
            bp = random.choice(list(walker_bps))
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            speed = 0.0
            if bp.has_attribute("speed"):
                speed = float(
                    bp.get_attribute("speed").recommended_values[1]
                )  # walking speed
            speeds.append(speed)
            batch.append(carla.command.SpawnActor(bp, sp))

        walker_ids = []
        results = self.client.apply_batch_sync(batch, True)
        for resp in results:
            if not resp.error:
                walker_ids.append(resp.actor_id)

        # 3. Spawn AI controllers for each walker
        ctrl_bp = self.blueprint_library.find("controller.ai.walker")
        ctrl_batch = []
        for wid in walker_ids:
            ctrl_batch.append(
                carla.command.SpawnActor(ctrl_bp, carla.Transform(), wid)
            )

        ctrl_ids = []
        results = self.client.apply_batch_sync(ctrl_batch, True)
        for resp in results:
            if not resp.error:
                ctrl_ids.append(resp.actor_id)

        # 4. Start walkers (must tick the world first)
        self.world.tick()
        all_actors = self.world.get_actors(ctrl_ids)
        for i, actor in enumerate(all_actors):
            actor.start()
            dest = self.world.get_random_location_from_navigation()
            if dest is not None:
                actor.go_to_location(dest)
            spd = speeds[i] if i < len(speeds) else 1.4
            actor.set_max_speed(spd)

        log.info("Spawned %d / %d walkers", len(walker_ids), count)
        return walker_ids, ctrl_ids

    def get_actor_counts(self) -> dict:
        """Count vehicles and walkers currently in the world."""
        actors = self.world.get_actors()
        vehicles = len(actors.filter("vehicle.*"))
        walkers = len(actors.filter("walker.pedestrian.*"))
        return {"num_vehicles": vehicles, "num_walkers": walkers}

    # ── cleanup ───────────────────────────────────────────────────

    def destroy_actors(self, actor_ids: list[int]):
        """Batch-destroy actors by ID."""
        if not actor_ids:
            return
        batch = [carla.command.DestroyActor(aid) for aid in actor_ids]
        self.client.apply_batch_sync(batch, True)

    def cleanup(self):
        """Reset world settings."""
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        self.world.apply_settings(settings)
