"""One synchronous camera, simulator-only reward state, and direct controls."""

from dataclasses import dataclass
import math
from queue import Empty, Queue
from time import perf_counter
from typing import Optional

import carla
from carla_env import CarlaEnv, action_to_control, xy
import numpy as np

from .policy import HEIGHT, WIDTH, navigation, observation_space

FIXED_DELTA = .05
TICKS = 4
CONTROL_DELTA = FIXED_DELTA * TICKS
RECOVERY_DISCOUNT = .99


def recovery_potential(lane, width, heading):
    """Score how close the vehicle is to centered and aligned."""
    return -(2.0 * min(abs(lane) / (.5 * width), 1.) ** 2
             + 1.0 * min(abs(heading) / math.radians(12), 1.) ** 2)


class InvalidCapture(RuntimeError):
    """An infrastructure error that makes a transition unsafe to learn from."""


class CameraFrames:
    def __init__(self):
        self.queue = Queue(maxsize=32)

    def read(self, expected, timeout=1.5):
        deadline = perf_counter() + timeout
        while True:
            try:
                image = self.queue.get(timeout=max(0., deadline - perf_counter()))
            except Empty as error:
                raise InvalidCapture(f"Missing RGB frame {expected}") from error
            if image.frame >= expected:
                if image.frame != expected:
                    raise InvalidCapture(f"Missing RGB frame {expected}, received {image.frame}")
                return image


def rgb_from_image(image):
    if (image.width, image.height) != (WIDTH, HEIGHT):
        raise InvalidCapture(f"Unexpected camera dimensions {image.width} × {image.height}")
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
    return np.ascontiguousarray(bgra[:, :, 2::-1].transpose(2, 0, 1))


@dataclass(frozen=True)
class Start:
    route: object
    offset: float
    yaw: float
    training_goal_m: Optional[float] = None


def outcome_and_reward(*, progress, previous, furthest, lane, width, heading,
                       route_length, collision, off_road, stalled, timeout, weights, speed,
                       speed_penalty=0.):
    lateral = abs(lane) / width
    gained = max(0., progress - furthest)
    edge = np.clip((lateral - .25) * 4, 0., 1.)
    heading_fraction = min(1., abs(heading) / (math.pi / 2))
    terms = {
        "progress": weights["progress_gain"] * (min(gained / 3.3, .5) + np.clip((progress - previous) / 3.3, -.25, 0.)),
        "lane": -weights["lane_penalty"] * min(lateral, 2.) ** 2,
        "edge": -weights["edge_penalty"] * edge ** 2,
        "heading": -weights["heading_penalty"] * heading_fraction ** 2,
        "step": -weights["step_penalty"],
        "speed": -speed_penalty * max(0., abs(speed) - 7.) ** 2,
        "outcome": 0.,
    }
    if collision:
        reason, terms["outcome"] = "collision", -weights["crash_penalty"]
    elif off_road:
        reason, terms["outcome"] = "off_road", -weights["off_road_penalty"]
    elif lateral >= .5:
        reason, terms["outcome"] = "lane_departure", -weights["off_road_penalty"]
    elif route_length - progress < 2.5:
        reason, terms["outcome"] = "goal", weights["goal_reward"]
    elif stalled or timeout:
        reason, terms["outcome"] = ("stalled" if stalled else "timeout"), -weights["timeout_penalty"]
    else:
        reason = "driving"
    return reason, float(sum(terms.values())), {name: float(value) for name, value in terms.items()}


class CameraDrivingEnv(CarlaEnv):
    def __init__(self, client, catalog, args):
        self.rgb_enabled = not args.numeric_only
        super().__init__(client, town=args.town, max_steps=args.max_episode_steps,
                         render_sensors=self.rgb_enabled, decision_delta=FIXED_DELTA)
        self.catalog = catalog
        self.stage = args.stage
        self.training_goal_m = args.train_goal_m
        self.training_centering_scale = args.train_centering_scale
        self.recovery_training = getattr(args, "recovery_training", False)
        self.recovery_steps = 0
        self.observation_space = observation_space(self.rgb_enabled)
        self.speed_penalty = args.speed_penalty
        self.camera_period = args.camera_period
        self.fixed_rgb = None
        self.tick_count = 0
        self.decision_count = 0
        self.timing = dict(tick_seconds=0., camera_seconds=0., state_seconds=0.)
        self.world.set_weather(getattr(carla.WeatherParameters, args.weather))

    def _find_trip(self, fixed_trip=None):
        is_training = fixed_trip is None
        if fixed_trip is None:
            geometry = "straight"
            if self.stage == "curves":
                geometry = self.np_random.choice(["straight", "left", "right"], p=[.2, .4, .4])
            choices = self.catalog["train"][geometry]
            route = choices[int(self.np_random.integers(len(choices)))]
            goal, lateral_range, yaw_range = self.training_goal_m, .70, 7.
            if self.recovery_training:
                # Mix lengths throughout, reducing the short launch task as training advances.
                probabilities = (.25, .5, .25) if self.recovery_steps < 8192 else (.05, .25, .70)
                goal = float(self.np_random.choice((8., 20., 44.), p=probabilities))
                lateral_range, yaw_range = .85, 9.
            fixed_trip = Start(route, float(self.np_random.uniform(-lateral_range, lateral_range)),
                               float(self.np_random.uniform(-yaw_range, yaw_range)), goal)
        self.start = fixed_trip
        waypoints = fixed_trip.route.waypoints
        original = waypoints[0].transform
        right = original.get_right_vector()
        point = carla.Location(x=original.location.x + right.x * fixed_trip.offset,
                               y=original.location.y + right.y * fixed_trip.offset,
                               z=original.location.z + .35)
        rotation = carla.Rotation(pitch=original.rotation.pitch, yaw=original.rotation.yaw + fixed_trip.yaw,
                                  roll=original.rotation.roll)
        vehicle, route = super()._find_trip((carla.Transform(point, rotation), waypoints))
        self.target_distance = min(route.length, self.start.training_goal_m or route.length)
        self.episode_rewards = self.rewards.copy()
        self.recovery_episode = is_training and self.recovery_training
        if is_training:
            for term in ("lane_penalty", "edge_penalty", "heading_penalty"):
                self.episode_rewards[term] *= self.training_centering_scale
        return vehicle, route

    def reset(self, *, seed=None, options=None):
        self.offset_sum = self.max_offset = self.steering_saturated = self.speed_sum = 0.
        self.last_action = (0., 0.)
        self.terms = {}
        return super().reset(seed=seed, options=options)

    def _prepare_episode(self):
        angles = [wheel.max_steer_angle for wheel in self.vehicle.get_physics_control().wheels]
        self.wheel_steer_degrees = max(angles)
        self.steer_limit = min(1., 55. / self.wheel_steer_degrees)
        if not self.rgb_enabled:
            return
        self.frames = CameraFrames()
        camera = self.world.get_blueprint_library().find("sensor.camera.rgb")
        for attr, value in {"image_size_x": WIDTH, "image_size_y": HEIGHT, "fov": 90,
                            "sensor_tick": self.camera_period, "enable_postprocess_effects": "true"}.items():
            camera.set_attribute(attr, str(value))
        mount = carla.Transform(carla.Location(x=.8, z=1.45), carla.Rotation(pitch=-4.))
        sensor = self.world.spawn_actor(camera, mount, attach_to=self.vehicle,
                                       attachment_type=carla.AttachmentType.Rigid)
        self.sensors.append(sensor)
        sensor.listen(self.frames.queue.put_nowait)

    def _tick(self):
        time = perf_counter()
        frame = self.world.tick(12)
        self.tick_count += 1
        self.timing["tick_seconds"] += perf_counter() - time
        return frame

    def _capture(self, frame):
        time = perf_counter()
        self.snapshot = self.world.get_snapshot()
        if self.snapshot.frame != frame:
            raise InvalidCapture(f"World snapshot {self.snapshot.frame} disagrees with tick {frame}")
        if not self.rgb_enabled:
            return
        image = self.frames.read(frame)
        if abs(image.timestamp - self.snapshot.timestamp.elapsed_seconds) > 1e-4:
            raise InvalidCapture(f"RGB frame {image.frame} and snapshot {self.snapshot.frame} disagree")
        self.rgb = rgb_from_image(image)
        self.timing["camera_seconds"] += perf_counter() - time

    def _warmup(self):
        if not self.rgb_enabled or self.camera_period == 0.:
            for _ in range(12):
                frame = self._tick()
            self._capture(frame)
            if self.collision.is_set():
                raise InvalidCapture("Collision during camera warm-up")
            return
        period = []
        for _ in range(23):
            frame = self._tick()
            while True:
                try:
                    period.append(self.frames.queue.get_nowait().frame)
                except Empty:
                    break
            if len(period) >= 3 and period[-1] - period[-2] == period[-2] - period[-3] == TICKS:
                # Take the next capture after phase discovery, after the car settles.
                for _ in range((period[-1] - frame) % TICKS or TICKS):
                    frame = self._tick()
                self._capture(frame)
                if self.collision.is_set():
                    raise InvalidCapture("Collision during camera warm-up")
                return
        raise InvalidCapture(f"Could not determine 5 Hz camera phase from frames {period}")

    def _advance(self):
        previous = self.snapshot.frame
        for _ in range(TICKS):
            frame = self._tick()
        if frame != previous + TICKS:
            raise InvalidCapture(f"World advanced from {previous} to {frame} outside this worker")
        self._capture(frame)

    def _observe(self):
        started = perf_counter()
        vehicle = self.snapshot.find(self.vehicle.id)
        if vehicle is None:
            raise InvalidCapture(f"Missing ego actor in snapshot {self.snapshot.frame}")
        self.transform = vehicle.get_transform()
        location = self.transform.location
        self.position = xy(location)
        forward = xy(self.transform.get_forward_vector())
        forward /= np.linalg.norm(forward)
        self.progress, self.lane_offset, direction, self.lane_width = self.route.project(
            self.position, location.z, self.progress)
        self.heading_error = math.atan2(forward[1] * direction[0] - forward[0] * direction[1], forward @ direction)
        self.speed = float(xy(vehicle.get_velocity()) @ forward)
        # The manifest conveys intent for future intersections. Road following uses a constant command.
        command = getattr(self.start.route, "command", "follow")
        observation = {"navigation": navigation(self.speed, command)}
        if self.rgb_enabled:
            observation["rgb"] = self.rgb if self.fixed_rgb is None else self.fixed_rgb
        self.timing["state_seconds"] += perf_counter() - started
        return observation

    def step(self, action):
        if not np.isfinite(action).all():
            raise ValueError(f"Nonfinite policy action {action}")
        started = perf_counter()
        steer, acceleration = action
        control = action_to_control((np.clip(steer, -self.steer_limit, self.steer_limit), acceleration))
        self.vehicle.apply_control(control)
        self.last_action = control.steer, control.throttle - control.brake
        self._advance()
        previous = self.progress
        old_potential = (recovery_potential(self.lane_offset, self.lane_width, self.heading_error)
                         if self.recovery_episode else 0.)
        observation = self._observe()
        off_road = self.map.get_waypoint(self.transform.location, project_to_road=False,
                                        lane_type=carla.LaneType.Driving) is None
        self.steps += 1
        self.decision_count += 1
        self.idle_steps += 1
        if self.progress >= self.idle_anchor + .2:
            self.idle_anchor = self.progress
            self.idle_steps = 0
        self.reason, reward, self.terms = outcome_and_reward(
            progress=self.progress, previous=previous, furthest=self.furthest,
            lane=self.lane_offset, width=self.lane_width, heading=self.heading_error,
            route_length=self.target_distance, collision=self.collision.is_set(), off_road=off_road,
            stalled=self.idle_steps >= round(10 / CONTROL_DELTA), timeout=self.steps >= self.max_steps,
            weights=self.episode_rewards, speed=self.speed, speed_penalty=self.speed_penalty)
        if self.recovery_episode:
            potential = recovery_potential(self.lane_offset, self.lane_width, self.heading_error)
            delta = self.progress - previous
            # Stationary steering has little value. Reward correction during movement and
            # penalize worsening drift even when progress is slow.
            correction = RECOVERY_DISCOUNT * potential - old_potential
            self.terms["recovery"] = (correction * np.clip(delta / .25, 0., 1.)
                                      if correction > 0. else float(correction))
            self.terms["recovery_speed"] = -.06 * max(0., self.speed - 6.) ** 2
            reward = float(sum(self.terms.values()))
        self.total_reward += reward
        self.furthest = max(self.progress, self.furthest)
        self.offset_sum += abs(self.lane_offset)
        self.speed_sum += abs(self.speed)
        self.max_offset = max(self.max_offset, abs(self.lane_offset))
        self.steering_saturated += abs(control.steer) >= self.steer_limit - .001
        info = self.telemetry()
        info["requested_action"] = [float(steer), float(acceleration)]
        info["step_seconds"] = perf_counter() - started
        truncated = self.reason == "timeout"
        terminated = self.reason not in {"driving", "timeout"}
        return observation, reward, terminated, truncated, info

    def telemetry(self):
        divisor = max(1, self.steps)
        return {
            "is_success": self.reason == "goal", "outcome": self.reason, "return": self.total_reward,
            "route": self.start.route.id, "geometry": self.start.route.geometry,
            "offset_m": self.start.offset, "yaw_deg": self.start.yaw,
            "route_m": float(self.target_distance), "progress_m": self.furthest, "lateral_m": self.lane_offset,
            "mean_abs_lateral_m": self.offset_sum / divisor, "max_abs_lateral_m": self.max_offset,
            "speed_mps": self.speed, "mean_speed_mps": self.speed_sum / divisor,
            "steering_saturation": self.steering_saturated / divisor, "steps": self.steps,
            "frame": self.snapshot.frame, "camera_frame": self.snapshot.frame if self.rgb_enabled else None,
            "applied_action": self.last_action, "reward_terms": self.terms,
            "collision": self.collision.is_set(), "traffic_violations": None,
        }

    def _remove_actors(self):
        active = bool(self.sensors or self.vehicle)
        super()._remove_actors()
        self.tick_count += int(active)
