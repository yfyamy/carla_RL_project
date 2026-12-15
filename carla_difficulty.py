"""Apply per-run CARLA world settings and own the pedestrians for each trip."""

from contextlib import ExitStack

import carla
import numpy as np


WEATHER_PRESETS = {
    "clear": "ClearNoon", "overcast": "CloudyNoon", "rain": "MidRainyNoon",
    "heavy_rain": "HardRainNoon", "sunset": "ClearSunset",
}


class DrivingDifficulty:
    def __init__(self, client, world, settings, *, minimum_pedestrian_spawn_attempts=0):
        self.client = client
        self.world = world
        self.settings = settings
        self.minimum_pedestrian_spawn_attempts = minimum_pedestrian_spawn_attempts
        self.restore = ExitStack()
        self.pedestrians = []
        self.controllers = []
        self.fixed_lights = []

    def apply(self, lights):
        weather = self.settings["weather"]
        if weather != "map":
            original = self.world.get_weather()
            self.restore.callback(self.world.set_weather, original)
            target = (carla.WeatherParameters(sun_altitude_angle=-35.) if weather == "night"
                      else getattr(carla.WeatherParameters, WEATHER_PRESETS[weather]))
            self.world.set_weather(target)
        mode = self.settings["traffic_lights"]
        if mode != "cycle" and lights:
            self.restore.callback(self.world.freeze_all_traffic_lights, any(light.is_frozen() for light in lights))
            self.fixed_lights = lights
            for light in lights:
                self.restore.callback(light.set_state, light.get_state())
            self.enforce_signals()

    def enforce_signals(self):
        if self.fixed_lights:
            self.world.freeze_all_traffic_lights(True)
            target = (carla.TrafficLightState.Green if self.settings["traffic_lights"] == "green"
                      else carla.TrafficLightState.Off)
            for light in self.fixed_lights:
                light.set_state(target)

    def spawn_pedestrians(self, rng, route, cancel):
        count = self.settings["pedestrians"]
        if not count:
            return
        library = self.world.get_blueprint_library()
        blueprints = sorted(library.filter("walker.pedestrian.*"), key=lambda blueprint: blueprint.id)
        controller_bp = library.find("controller.ai.walker")
        if not blueprints:
            return
        self.world.set_pedestrians_seed(int(rng.integers(2**31)))
        self.world.set_pedestrians_cross_factor(self.settings["pedestrian_crossing"] / 100.)
        destinations = []
        attempts = max(self.minimum_pedestrian_spawn_attempts, min(240, count * 24))
        for _ in range(attempts):
            if cancel():
                raise InterruptedError("Pedestrian setup stopped")
            if len(self.controllers) >= count:
                break
            location = self.world.get_random_location_from_navigation()
            if location is None or np.min(np.sum((route - (location.x, location.y)) ** 2, axis=1)) > 55. ** 2:
                continue
            destination = self.world.get_random_location_from_navigation()
            if destination is None:
                continue
            blueprint = blueprints[int(rng.integers(len(blueprints)))]
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")
            walker = self.world.try_spawn_actor(blueprint, carla.Transform(location))
            if walker is None:
                continue
            self.pedestrians.append(walker)
            controller = self.world.try_spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
            if controller is None:
                if walker.destroy():
                    self.pedestrians.pop()
                continue
            self.controllers.append(controller)
            destinations.append(destination)
        if self.controllers:
            self.world.tick(12)
        for controller, destination in zip(self.controllers, destinations):
            controller.start()
            controller.go_to_location(destination)
            controller.set_max_speed(float(rng.uniform(.9, 1.6)))

    def remove_pedestrians(self):
        if not self.pedestrians and not self.controllers:
            return
        with ExitStack() as cleanup:
            actors = self.controllers + self.pedestrians
            cleanup.callback(self.client.apply_batch_sync, [carla.command.DestroyActor(actor.id) for actor in actors], False)
            for controller in self.controllers:
                if controller.is_alive:
                    cleanup.callback(controller.stop)
            self.controllers.clear()
            self.pedestrians.clear()

    def close(self):
        self.restore.close()
