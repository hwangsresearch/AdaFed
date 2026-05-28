"""
Synchronous mode context manager for CARLA simulation.

Ensures all sensors deliver data at each tick, preventing
desynchronization between perception and control.

Adapted from CARLA PythonAPI/examples/synchronous_mode.py.
"""

import queue

import carla


class CarlaSyncMode:
    """
    Context manager for synchronous CARLA simulation.

    Usage:
        with CarlaSyncMode(world, sensor_list, fps=20) as sync:
            while True:
                snapshot, *sensor_data = sync.tick(timeout=5.0)
                # process sensor_data
    """

    def __init__(self, world: carla.World, sensors: list, fps: float = 20):
        self.world = world
        self.sensors = sensors
        self.fps = fps
        self.delta_seconds = 1.0 / fps
        self._queues = []
        self._settings = None

    def __enter__(self):
        self._settings = self.world.get_settings()

        # Enable synchronous mode
        settings = carla.WorldSettings(
            synchronous_mode=True,
            fixed_delta_seconds=self.delta_seconds,
            no_rendering_mode=False,
        )
        self.world.apply_settings(settings)

        # Create a queue for each sensor + one for world tick
        def make_queue(register_event):
            q = queue.Queue()
            register_event(q.put)
            self._queues.append(q)

        make_queue(self.world.on_tick)
        for sensor in self.sensors:
            make_queue(sensor.listen)

        return self

    def tick(self, timeout: float = 5.0):
        """
        Advance the simulation by one tick and collect all sensor data.

        Returns:
            Tuple of (world_snapshot, sensor_data_1, sensor_data_2, ...)
        """
        self.world.tick()
        data = []
        for q in self._queues:
            data.append(q.get(timeout=timeout))
        return data

    def __exit__(self, *args, **kwargs):
        # Restore original settings
        if self._settings is not None:
            self.world.apply_settings(self._settings)

        # Stop all sensor listeners
        for sensor in self.sensors:
            if sensor.is_listening:
                sensor.stop()
