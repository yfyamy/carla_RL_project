"""Common navigation and perception observations for CNN and CARLA training."""

from pathlib import Path
import sys
from threading import Lock

import carla
import numpy as np
from gymnasium.spaces import Box

from carla_env import CarlaEnv


NATIVE = Path(__file__).resolve().parents[1] / "perception_pilot" / "native_perception"
sys.path.insert(0, str(NATIVE / "run_54_native_acceleration"))
from moving_validation import Perception, Samples, drive, front, run, sides, static_signal_inventory
from carla_ground_truth import CarlaGroundTruth


CAR_STATES = ("clear", "uncertain", "blocked")
PEDESTRIAN_STATES = ("outside", "uncertain", "in_path")
SIGNAL_STATES = (None, "unknown", "red", "yellow", "green")
SIGNAL_RANGE_M = 45.
OBSERVATIONS = Box(-1., 1., (29,), dtype=np.float32)


def encode_observation(navigation, result, signal_distance):
    pedestrians = result["pedestrian_states"]
    pedestrian = next((state for state in reversed(PEDESTRIAN_STATES) if state in pedestrians), "outside")
    observation = np.asarray([*navigation, *(result["car_hazard"] == state for state in CAR_STATES),
                              *(pedestrian == state for state in PEDESTRIAN_STATES),
                              *(result["signal_state"] == state for state in SIGNAL_STATES),
                              signal_distance / SIGNAL_RANGE_M], dtype=np.float32)
    if observation.shape != OBSERVATIONS.shape or not np.isfinite(observation).all():
        raise ValueError("Invalid perception observation")
    return np.clip(observation, -1., 1.)


class Run54Inference:
    def __init__(self):
        import footprint_inputs
        import torch
        from stereo import match_depth

        footprint_inputs.match_depth = match_depth
        self.engine = Perception(cpu_for_other_crop_shapes=True)
        self.footprint = run.FootprintModel(run.RUN34 / "footprint_best.pt")
        self.calibrations = run.configured_rig(drive.VIEWS).fixed_calibrations
        self.lock = Lock()
        self.warmed = False
        torch.set_num_threads(4)

    def update(self, tracker, timestamp, speed, angles, images, signal):
        with self.lock:
            if not self.warmed:
                self.engine.warmup(images["rgb"])
                self.warmed = True
            return self.engine.update(tracker, timestamp, speed, angles, images, self.calibrations, 3., signal_inputs=signal)

    def close(self):
        self.engine.model.close()
        self.engine.crop.close()


class PerceptionEnv(CarlaEnv):
    observation_space = OBSERVATIONS
    control_delta = .20

    def __init__(self, *args, source, traffic=0, traffic_port=8000, inference=None, **kwargs):
        self.inference = inference
        self.owns_inference = False
        self.oracle = self.samples = self.tracker = None
        self.npcs = []
        self.source = source
        super().__init__(*args, render_sensors=source == "dio54", decision_delta=.05, **kwargs)
        try:
            self.lights = [(actor, actor.get_light_boxes())
                           for actor in self.world.get_actors().filter("traffic.traffic_light*")]
            inventory = static_signal_inventory(self.lights)
            self.stops = {}
            for (actor, _), signal in zip(self.lights, inventory):
                for stop in signal["stops"]:
                    self.stops.setdefault((stop["road_id"], stop["lane_id"]), []).append((stop["s_m"], actor))
            if source == "dio54":
                if self.inference is None:
                    self.inference = Run54Inference()
                    self.owns_inference = True
                self.signal_map = run.SignalMap({"signals": inventory}) if any(s["heads"] for s in inventory) else None
            self.traffic = traffic
            self.traffic_port = traffic_port
            self.traffic_manager = None
        except BaseException:
            self.close()
            raise

    def _prepare_episode(self):
        self.route_signals = {}
        for index, (left, right) in enumerate(zip(self.route_waypoints, self.route_waypoints[1:])):
            key = left.road_id, left.lane_id
            if key != (right.road_id, right.lane_id):
                continue
            low, high = sorted((left.s, right.s))
            for station, light in self.stops.get(key, ()):
                if low <= station <= high:
                    fraction = (station - left.s) / (right.s - left.s) if right.s != left.s else 0.
                    distance = self.route.stations[index] + fraction * self.route.lengths[index]
                    self.route_signals[light.id] = (distance, key, station, light)
        self.route_signals = sorted(self.route_signals.values(), key=lambda signal: signal[0])
        self.perception = {}
        if self.inference is not None:
            self.samples = Samples(self.world, front(self.world, self.vehicle, self.sensors),
                                   sides(self.world, self.vehicle, self.sensors))
        self._spawn_traffic()

    def _spawn_traffic(self):
        if not self.traffic:
            return
        if self.traffic_manager is None:
            self.traffic_manager = self.client.get_trafficmanager(self.traffic_port)
            self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_random_device_seed(int(self.np_random.integers(2**31)))
        candidates = [bp for bp in self.world.get_blueprint_library().filter("vehicle.*")
                      if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4]
        spawns = self.map.get_spawn_points()
        positions = list(self.np_random.permutation(len(spawns)))
        for index in positions:
            blueprint = candidates[int(self.np_random.integers(len(candidates)))]
            actor = self.world.try_spawn_actor(blueprint, spawns[index])
            if actor is not None:
                self.npcs.append(actor)
                actor.set_autopilot(True, self.traffic_port)
            if len(self.npcs) >= self.traffic:
                break

    def _warmup(self):
        if self.inference is not None:
            self.samples.next_bundle()
        else:
            super()._warmup()
        geometry = drive.ego_geometry(self.vehicle)
        dimensions = run.geometry(geometry)
        # Run 54's path projection is calibrated through 60 degrees of wheel angle.
        self.steering_limit = min(1., 55. / max(geometry["max_front_steer_deg"]))
        if self.inference is not None:
            self.tracker = run.StereoFootprint(dimensions, self.inference.footprint)
        else:
            self.oracle = CarlaGroundTruth(self.world, self.vehicle, dimensions, lights=self.lights)
        self._advance()

    def step(self, action):
        steering, acceleration = action
        return super().step((np.clip(steering, -self.steering_limit, self.steering_limit), acceleration))

    def _advance(self):
        if self.samples is not None:
            self.snapshot, self.images = self.samples.next_bundle()
        else:
            for _ in range(4):
                frame = self.world.tick(12)
            self.snapshot = self.world.get_snapshot()
            if self.snapshot.frame != frame:
                raise RuntimeError("CARLA advanced outside its training worker")

    def _observe(self):
        navigation = self._route_observation()
        self.rays = []
        upcoming = next((entry for entry in self.route_signals if entry[0] >= self.progress - 1.), None)
        distance = SIGNAL_RANGE_M if upcoming is None else max(0., upcoming[0] - self.progress)
        active = upcoming is not None and distance <= SIGNAL_RANGE_M
        angles = tuple(self.vehicle.get_wheel_steer_angle(wheel) for wheel in (
            carla.VehicleWheelLocation.FL_Wheel, carla.VehicleWheelLocation.FR_Wheel))
        speed = abs(self.speed)
        if self.inference is None:
            self.oracle.route_light = upcoming[3] if active else None
            result = self.oracle.observe(self.snapshot, speed, angles)
        else:
            signal = None
            if active and self.signal_map is not None:
                _, (road, lane), station, _ = upcoming
                signal = (self.signal_map, {"road_id": road, "lane_id": lane, "stop_s_m": station},
                          self.images["rgb"].transform.get_matrix())
            result = self.inference.update(self.tracker, self.snapshot.timestamp.elapsed_seconds, speed, angles,
                                           self.images, signal)
            if active and result["signal_state"] is None:
                result["signal_state"] = "unknown"
        self.perception = {"hazard": result["car_hazard"], "signal": result["signal_state"],
                           "perception_ms": result["perception_ms"],
                           "pedestrian": "in_path" if "in_path" in result["pedestrian_states"] else
                           "uncertain" if "uncertain" in result["pedestrian_states"] else "outside"}
        return encode_observation(navigation, result, distance)

    def telemetry(self):
        return dict(super().telemetry(), **self.perception)

    def _remove_actors(self):
        if self.npcs:
            self.client.apply_batch([carla.command.DestroyActor(actor.id) for actor in self.npcs])
            self.npcs.clear()
        self.samples = None
        super()._remove_actors()

    def close(self):
        try:
            traffic = getattr(self, "traffic_manager", None)
            if traffic is not None:
                traffic.set_synchronous_mode(False)
        finally:
            try:
                super().close()
            finally:
                if self.owns_inference:
                    self.inference.close()
