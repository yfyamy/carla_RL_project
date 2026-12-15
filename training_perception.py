"""Common navigation and perception observations for CNN and CARLA training."""

import os
from pathlib import Path
import sys
from threading import Lock

import carla
import numpy as np
from gymnasium.spaces import Box

from carla_difficulty import DrivingDifficulty
from carla_env import CarlaEnv
from dio_traffic_guard import DioTrafficGuard
from driving_contract import CAR_STATES, PEDESTRIAN_STATES, PERCEPTION_SIZE, SIGNAL_RANGE_M, SIGNAL_STATES
from training_options import difficulty_settings


PROJECT = Path(__file__).resolve().parent
DEFAULT_RUNTIME_ROOT = PROJECT if (PROJECT / "perception_pilot").is_dir() else PROJECT.parent
WORKSPACE = Path(os.environ.get("CARLA_RUNTIME_ROOT", DEFAULT_RUNTIME_ROOT)).resolve()
NATIVE = WORKSPACE / "perception_pilot" / "native_perception"
if not (NATIVE / "run_54_native_acceleration" / "moving_validation.py").is_file():
    raise RuntimeError(f"Run 54 training runtime missing under {WORKSPACE}. Extract the team runtime next to the clone or see TEAM_TRAINING.md.")
sys.path.insert(0, str(NATIVE / "run_54_native_acceleration"))
from moving_validation import Perception, Samples, drive, front, run, sides, static_signal_inventory
from carla_ground_truth import CarlaGroundTruth
from shared_runtime import SharedPerception


OBSERVATIONS = Box(-1., 1., (PERCEPTION_SIZE,), dtype=np.float32)
UNSTABLE_TRAFFIC_BLUEPRINTS = {"vehicle.mini.cooper_s_2021"}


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
    def __init__(self, *, force_cpu=False):
        import footprint_inputs
        import torch
        from stereo import match_depth

        footprint_inputs.match_depth = match_depth
        self.backend = "cpu"
        self.fallback_reason = None
        if not force_cpu:
            try:
                self.engine = Perception(cpu_for_other_crop_shapes=True)
                self.backend = "directml"
            except (OSError, RuntimeError, AttributeError) as error:
                self.fallback_reason = str(error)
        if self.backend == "cpu":
            self.engine = SharedPerception(signals=True)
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
        if self.backend == "directml":
            self.engine.model.close()
            self.engine.crop.close()


class PerceptionEnv(CarlaEnv):
    observation_space = OBSERVATIONS
    control_delta = .20

    def __init__(self, *args, source, traffic=0, traffic_port=8000, inference=None, difficulty=None,
                 fast_oracle=False, dio_traffic_guard=False, traffic_blueprint_ids=None,
                 minimum_pedestrian_spawn_attempts=0, **kwargs):
        settings = difficulty_settings(difficulty if difficulty is not None else {})
        self.inference = inference
        self.owns_inference = False
        self.oracle = self.samples = self.tracker = None
        self.npcs = []
        self.traffic_blueprint_ids = traffic_blueprint_ids
        self.source = source
        if dio_traffic_guard and source != "dio54":
            raise ValueError("The DIO traffic guard requires DIO-54 observations.")
        self.dio_traffic_guard = dio_traffic_guard
        self.traffic_guard = None
        self.traffic_manager = None
        self.red_light_violations = 0
        self.camera_resyncs = 0
        self.ticks_per_action = 2 if fast_oracle else 4
        super().__init__(*args, render_sensors=source == "dio54", decision_delta=self.control_delta / self.ticks_per_action,
                         **kwargs)
        self.difficulty = DrivingDifficulty(
            self.client, self.world, settings, minimum_pedestrian_spawn_attempts=minimum_pedestrian_spawn_attempts
        )
        try:
            lights = list(self.world.get_actors().filter("traffic.traffic_light*"))
            self.difficulty.apply(lights)
            self.lights = ([(actor, actor.get_light_boxes()) for actor in lights]
                           if settings["traffic_lights"] != "off" else [])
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
        except BaseException:
            self.close()
            raise

    def signals_on_route(self, waypoints, route):
        signals = {}
        for index, (left, right) in enumerate(zip(waypoints, waypoints[1:])):
            key = left.road_id, left.lane_id
            if key != (right.road_id, right.lane_id):
                continue
            low, high = sorted((left.s, right.s))
            for station, light in self.stops.get(key, ()):
                if low <= station <= high:
                    fraction = (station - left.s) / (right.s - left.s) if right.s != left.s else 0.
                    distance = route.stations[index] + fraction * route.lengths[index]
                    signals[light.id] = (distance, key, station, light)
        return sorted(signals.values(), key=lambda signal: signal[0])

    def reset(self, *, seed=None, options=None):
        if (options or {}).get("independent_traffic"):
            self._remove_traffic()
            self.traffic_manager = None
            self.world.reset_all_traffic_lights()
        return super().reset(seed=seed, options=options)

    def _prepare_episode(self):
        self.red_light_violations = 0
        self.crossed_signals = set()
        if self.dio_traffic_guard:
            self.traffic_guard = DioTrafficGuard()
            self.junction_stations = [distance for distance, waypoint in zip(self.route.stations, self.route_waypoints)
                                      if waypoint.is_junction]
        self.route_signals = self.signals_on_route(self.route_waypoints, self.route)
        self.perception = {}
        self._spawn_traffic()
        self.difficulty.spawn_pedestrians(self.np_random, self.route.points, self.cancel)
        if self.inference is not None:
            self.samples = Samples(self.world, front(self.world, self.vehicle, self.sensors),
                                   sides(self.world, self.vehicle, self.sensors))

    def _spawn_traffic(self):
        if not self.traffic:
            return
        self.npcs = [actor for actor in self.npcs if actor.is_alive]
        if len(self.npcs) >= self.traffic:
            return
        if self.traffic_manager is None:
            self.traffic_manager = self.client.get_trafficmanager(self.traffic_port)
            self.traffic_manager.set_synchronous_mode(True)
            # CARLA resets the world's traffic lights when reseeding this manager.
            self.traffic_manager.set_random_device_seed(int(self.np_random.integers(2**31)))
            self.difficulty.enforce_signals()
        candidates = [bp for bp in self.world.get_blueprint_library().filter("vehicle.*")
                      if bp.id not in UNSTABLE_TRAFFIC_BLUEPRINTS and bp.has_attribute("number_of_wheels")
                      and (self.traffic_blueprint_ids is None or bp.id in self.traffic_blueprint_ids)
                      and int(bp.get_attribute("number_of_wheels")) == 4]
        if not candidates:
            raise RuntimeError("The selected CARLA build has no supported four-wheel traffic blueprints.")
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
            self._next_camera_bundle()
        else:
            super()._warmup()
        geometry = drive.ego_geometry(self.vehicle)
        dimensions = run.geometry(geometry)
        # Run 54's path projection is calibrated through 60 degrees of wheel angle.
        self.steering_limit = min(1., 55. / max(geometry["max_front_steer_deg"]))
        if self.inference is not None:
            self.tracker = run.StereoFootprint(dimensions, self.inference.footprint)
        else:
            if self.oracle is None or not hasattr(self.oracle, "set_ego"):
                self.oracle = CarlaGroundTruth(self.world, self.vehicle, dimensions, lights=self.lights)
            else:
                self.oracle.set_ego(self.vehicle, dimensions)
        self._advance()

    def _waiting_at_red(self):
        guard = self.traffic_guard
        perceived_red = self.perception.get("signal") == "red"
        if guard is not None and guard.signal_id == self.perception.get("signal_id"):
            perceived_red = perceived_red or guard.pending_red
        if abs(self.speed) > .30 or not perceived_red:
            return False
        bounds = self.vehicle.bounding_box
        front = self.progress + bounds.location.x + bounds.extent.x
        return any(0. < distance - front <= 12. and light.get_state() == carla.TrafficLightState.Red
                   for distance, _, _, light in self.route_signals)

    def step(self, action):
        steering, acceleration = action
        if self.traffic_guard is not None:
            near_junction = any(-3. <= distance - self.progress <= 15. for distance in self.junction_stations)
            acceleration = self.traffic_guard.limit_acceleration(
                float(acceleration), float(steering), abs(self.speed), self.perception, near_junction,
                self.perception.get("signal_gap_m")
            )
        self.last_applied_acceleration = float(acceleration)
        previous = self.progress
        observation, reward, terminated, truncated, info = super().step(
            (np.clip(steering, -self.steering_limit, self.steering_limit), acceleration))
        penalty = self.difficulty.settings["red_light_penalty"]
        if penalty:
            for distance, _, _, light in self.route_signals:
                if previous < distance <= self.progress and light.id not in self.crossed_signals:
                    self.crossed_signals.add(light.id)
                    if light.get_state() == carla.TrafficLightState.Red:
                        self.red_light_violations += 1
                        reward -= penalty
                        self.total_reward -= penalty
            info["return"] = self.total_reward
            info["red_light_violations"] = self.red_light_violations
        return observation, reward, terminated, truncated, info

    def _next_camera_bundle(self):
        try:
            return self.samples.next_bundle()
        except RuntimeError as error:
            message = str(error)
            if ("did not deliver scheduled camera frame" not in message
                    and "skipped expected camera frame" not in message):
                raise
            # A delayed capture invalidates the whole bundle. Brake before advancing
            # the world again and wait for a new set of aligned images.
            self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            self.samples.drain()
            self.samples = Samples(self.world, self.samples.queues, {})
            bundle = self.samples.next_bundle()
            self.camera_resyncs += 1
            return bundle

    def _advance(self):
        if self.samples is not None:
            self.snapshot, self.images = self._next_camera_bundle()
        else:
            for _ in range(self.ticks_per_action):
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
        if self.traffic_guard is not None and active:
            bounds = self.vehicle.bounding_box
            self.perception["signal_id"] = upcoming[3].id
            self.perception["signal_gap_m"] = upcoming[0] - self.progress - bounds.location.x - bounds.extent.x
        return encode_observation(navigation, result, distance)

    def telemetry(self):
        return dict(super().telemetry(), **self.perception, vehicles=len(self.npcs),
                    pedestrians=len(self.difficulty.controllers), red_light_violations=self.red_light_violations)

    def _remove_actors(self):
        try:
            self.difficulty.remove_pedestrians()
        finally:
            self.samples = None
            super()._remove_actors()

    def _remove_traffic(self):
        actors = [actor for actor in self.npcs if actor.is_alive]
        if actors:
            for actor in actors:
                actor.set_autopilot(False, self.traffic_port)
            self.client.apply_batch_sync([carla.command.DestroyActor(actor.id) for actor in actors], False)
        self.npcs.clear()

    def close(self):
        try:
            traffic = getattr(self, "traffic_manager", None)
            if traffic is not None:
                traffic.set_synchronous_mode(False)
        finally:
            try:
                self._remove_traffic()
            finally:
                try:
                    super().close()
                finally:
                    try:
                        self.difficulty.close()
                    finally:
                        if self.owns_inference:
                            self.inference.close()
