"""CARLA implementation of the Godot policy's 31-value driving interface."""

import math
import threading
from collections import deque

import carla
import gymnasium as gym
import numpy as np

from driving_contract import BASE_SPEED, GOAL_SCALE, LOOKAHEAD
from policy import ACTIONS, OBSERVATIONS


RAY_ANGLES = tuple(range(-60, 61, 15))
RAY_RANGE = 10.0
FIXED_DELTA = 4.0 / 60.0
REWARDS = {
    "progress_gain": 1.0, "max_speed_reward": 0.0, "lane_penalty": 0.12,
    "edge_penalty": 0.6, "heading_penalty": 0.08, "step_penalty": 0.01,
    "crash_penalty": 35.0, "off_road_penalty": 35.0,
    "goal_reward": 40.0, "timeout_penalty": 20.0,
}


def action_to_control(action):
    steering, acceleration = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
    return carla.VehicleControl(
        steer=float(steering), throttle=max(0.0, float(acceleration)),
        brake=max(0.0, -float(acceleration)),
    )


def xy(location):
    return np.array([location.x, location.y], dtype=np.float64)


def road_width(waypoint):
    width = waypoint.lane_width
    seen = {waypoint.id}
    for direction in ("left", "right"):
        adjacent = getattr(waypoint, f"get_{direction}_lane")()
        while adjacent is not None and adjacent.id not in seen and adjacent.lane_type == carla.LaneType.Driving:
            width += adjacent.lane_width
            seen.add(adjacent.id)
            adjacent = getattr(adjacent, f"get_{direction}_lane")()
    return width


class Route:
    def __init__(self, waypoints):
        self.points = np.array([xy(w.transform.location) for w in waypoints])
        self.widths = np.array([max(w.lane_width, 1.0) for w in waypoints])
        self.road_widths = np.array([road_width(w) for w in waypoints])
        self.heights = np.array([w.transform.location.z for w in waypoints])
        self.vectors = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.stations = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = self.stations[-1]

    def project(self, point, height, previous):
        # Limit the search to nearby route distance, including on loops and overpasses.
        first = max(0, np.searchsorted(self.stations, previous - 12) - 1)
        end = min(len(self.lengths), np.searchsorted(self.stations, previous + 18))
        vectors = self.vectors[first:end]
        origins = self.points[first:end]
        lengths = self.lengths[first:end]
        fractions = np.clip(
            np.sum((point - origins) * vectors, axis=1) / np.maximum(lengths ** 2, 1e-9),
            0.0, 1.0,
        )
        offsets = point - (origins + fractions[:, None] * vectors)
        heights = self.heights[first:end] + fractions * np.diff(self.heights)[first:end]
        selected = int(np.argmin(np.sum(offsets ** 2, axis=1) + (height - heights) ** 2))
        index = first + selected
        forward = self.vectors[index] / max(self.lengths[index], 1e-9)
        right = np.array([-forward[1], forward[0]])
        progress = self.stations[index] + fractions[selected] * self.lengths[index]
        return progress, float(offsets[selected] @ right), forward, self.widths[index]

    def preview(self, progress):
        distance = np.minimum(progress + LOOKAHEAD, self.length)
        points = np.column_stack([
            np.interp(distance, self.stations, self.points[:, axis]) for axis in range(2)
        ])
        return points, np.interp(distance, self.stations, self.road_widths)


class CarlaEnv(gym.Env):
    observation_space = OBSERVATIONS
    action_space = ACTIONS

    def __init__(self, client, town="", goal_distance=90, max_steps=900, camera=False,
                 rewards=None, cancel=None, *, render_sensors=False, decision_delta=FIXED_DELTA,
                 preview_size=(800, 450)):
        self.client = client
        self.world = client.get_world()
        requested = town.rsplit("/", 1)[-1]
        if requested and self.world.get_map().name.rsplit("/", 1)[-1] != requested:
            client.load_world(requested)
            self.world = client.get_world()
            if self.world.get_map().name.rsplit("/", 1)[-1] != requested:
                raise RuntimeError(f"CARLA did not load {requested}. Active map: {self.world.get_map().name}")
        self.map = self.world.get_map()
        self.original_settings = self.world.get_settings()
        self.goal_distance = goal_distance
        self.max_steps = max_steps
        self.camera_enabled = camera
        self.preview_size = preview_size
        self.decision_delta = decision_delta
        self.rewards = {**REWARDS, **(rewards or {})}
        self.cancel = cancel or (lambda: False)
        self.vehicle = None
        self.sensors = []
        self.frame = None
        self.camera_lock = threading.Lock()
        self.sensor_generation = 0
        self.collision = threading.Event()
        self.collision_frame = None
        self.episode = 0
        self.route = None
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = decision_delta
        if decision_delta == .10:
            settings.substepping = True
            settings.max_substep_delta_time = .01
            settings.max_substeps = 10
        settings.no_rendering_mode = not (camera or render_sensors)
        self.world.apply_settings(settings)

    def trip_candidates(self, rng):
        spawns = self.map.get_spawn_points()
        for index in rng.permutation(len(spawns))[:80]:
            if self.cancel():
                raise InterruptedError("Trip setup stopped")
            spawn = spawns[index]
            start = self.map.get_waypoint(spawn.location)
            if start is None or start.is_junction:
                continue
            waypoints = [start]
            distance = 0.0
            while distance < self.goal_distance:
                previous = waypoints[-1]
                choices = sorted(previous.next(2.0), key=lambda waypoint: waypoint.id)
                if not choices:
                    break
                following = choices[int(rng.integers(len(choices)))]
                increment = np.linalg.norm(xy(following.transform.location) - xy(previous.transform.location))
                if increment < 0.1:
                    break
                distance += increment
                waypoints.append(following)
            if distance >= self.goal_distance:
                yield spawn, waypoints

    def _find_trip(self, fixed_trip=None):
        blueprint = self.world.get_blueprint_library().find("vehicle.tesla.model3")
        blueprint.set_attribute("role_name", "carla_rl_studio")
        candidates = (fixed_trip,) if fixed_trip is not None else self.trip_candidates(self.np_random)
        for spawn, waypoints in candidates:
            vehicle = self.world.try_spawn_actor(blueprint, spawn)
            if vehicle is not None:
                self.route_waypoints = waypoints
                return vehicle, Route(waypoints)
        if fixed_trip is not None:
            raise RuntimeError("The fixed departure was occupied.")
        raise RuntimeError("No clear route found for this map and goal distance.")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._remove_actors()
        self.episode += 1
        generation = self.sensor_generation
        fixed_trip = (options or {}).get("fixed_trip")
        self.vehicle, self.route = self._find_trip() if fixed_trip is None else self._find_trip(fixed_trip)
        self.progress = self.furthest = self.idle_anchor = self.total_reward = 0.0
        self.steps = self.idle_steps = 0
        self.reason = "Driving"
        self.trail = deque(maxlen=300)
        self.camera = None
        library = self.world.get_blueprint_library()
        contact = self.world.spawn_actor(
            library.find("sensor.other.collision"), carla.Transform(), attach_to=self.vehicle
        )
        self.sensors.append(contact)
        contact.listen(lambda event: self._collision_event(event, generation))
        if self.camera_enabled:
            camera = library.find("sensor.camera.rgb")
            for name, value in (("image_size_x", str(self.preview_size[0])), ("image_size_y", str(self.preview_size[1])),
                                ("sensor_tick", "0.10")):
                camera.set_attribute(name, value)
            self.camera = self.world.spawn_actor(camera, self._camera_mount("Chase"), attach_to=self.vehicle)
            self.sensors.append(self.camera)
            self.camera.listen(lambda image: self._camera_frame(image, generation))
        self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
        self._prepare_episode()
        self._warmup()
        observation = self._observe()
        return observation, self.telemetry()

    def _prepare_episode(self):
        pass

    def _warmup(self):
        for _ in range(3):
            self.world.tick(12)

    def _advance(self):
        self.world.tick(12)

    def _camera_frame(self, image, generation):
        with self.camera_lock:
            if generation == self.sensor_generation and (self.frame is None or image.frame > self.frame[0]):
                self.frame = image.frame, image.width, image.height, bytes(image.raw_data)

    def _collision_event(self, event, generation):
        if event.normal_impulse.length() > 20:
            with self.camera_lock:
                if generation == self.sensor_generation:
                    if self.collision_frame is None or event.frame < self.collision_frame:
                        self.collision_frame = event.frame
                    self.collision.set()

    @staticmethod
    def _camera_mount(view):
        if view == "Overhead":
            return carla.Transform(carla.Location(z=32), carla.Rotation(pitch=-90))
        if view == "Hood":
            return carla.Transform(carla.Location(x=1.45, z=1.55))
        return carla.Transform(carla.Location(x=-6.5, z=3.3), carla.Rotation(pitch=-12))

    def set_camera_view(self, view):
        if self.camera is not None:
            mount = self._camera_mount(view)
            vehicle_transform = self.vehicle.get_transform()
            center = mount.location
            vehicle_transform.transform(center)
            rotation = mount.rotation
            rotation.yaw += vehicle_transform.rotation.yaw
            self.camera.set_transform(carla.Transform(center, rotation))

    def _ray_distances(self, transform):
        yaw = math.radians(transform.rotation.yaw)
        center = transform.location
        body = self.vehicle.bounding_box.extent
        distances = []
        for angle in RAY_ANGLES:
            radians = yaw + math.radians(angle)
            dx, dy = math.cos(radians), math.sin(radians)
            end = carla.Location(center.x + dx * RAY_RANGE, center.y + dy * RAY_RANGE, center.z + 0.35)
            # Start beyond the vehicle footprint so the ray cannot hit its own chassis.
            offset = min(body.x / max(abs(math.cos(math.radians(angle))), 1e-6),
                         body.y / max(abs(math.sin(math.radians(angle))), 1e-6)) + 0.2
            limit = RAY_RANGE
            for distance in range(1, int(RAY_RANGE) + 1):
                point = carla.Location(center.x + dx * distance, center.y + dy * distance, center.z)
                if not self.map.get_waypoint(point, project_to_road=False, lane_type=carla.LaneType.Driving):
                    limit = float(distance)
                    break
            if offset < limit:
                start = carla.Location(center.x + dx * offset, center.y + dy * offset, end.z)
                for contact in self.world.cast_ray(start, end):
                    if contact.label not in (carla.CityObjectLabel.Roads, carla.CityObjectLabel.RoadLines,
                                             carla.CityObjectLabel.Ground):
                        limit = min(limit, center.distance(contact.location))
            distances.append(limit / RAY_RANGE)
        return distances

    def _route_observation(self):
        self.transform = self.vehicle.get_transform()
        location = self.transform.location
        self.position = xy(location)
        yaw = math.radians(self.transform.rotation.yaw)
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([-forward[1], forward[0]])
        self.progress, self.lane_offset, route_forward, self.lane_width = self.route.project(
            self.position, location.z, self.progress
        )
        self.heading_error = math.atan2(float(forward @ np.array([-route_forward[1], route_forward[0]])),
                                        float(forward @ route_forward))
        velocity = self.vehicle.get_velocity()
        self.speed = float(xy(velocity) @ forward)
        points, widths = self.route.preview(self.progress)
        relative = points - self.position
        preview = np.column_stack((relative @ right, relative @ forward)) / LOOKAHEAD[-1]
        return [self.speed / BASE_SPEED, self.vehicle.get_control().steer,
                self.heading_error / math.pi, self.lane_offset / self.lane_width,
                (self.route.length - self.progress) / GOAL_SCALE, *preview.ravel(), *(widths / 21.0)]

    def _observe(self):
        route = self._route_observation()
        self.rays = self._ray_distances(self.transform)
        observation = np.array([*self.rays, *route, 0, 0, 0, 0, 1], dtype=np.float32)
        return np.clip(observation, -1.0, 1.0)

    def _waiting_at_red(self):
        return False

    def step(self, action):
        self.vehicle.apply_control(action_to_control(action))
        self._advance()
        self.steps += 1
        previous = self.progress
        observation = self._observe()
        self.trail.append(self.position.tolist())
        gained = max(0.0, self.progress - self.furthest)
        self.furthest = max(self.progress, self.furthest)
        self.idle_steps += 1
        if self.furthest >= self.idle_anchor + 0.2:
            self.idle_anchor = self.furthest
            self.idle_steps = 0
        elif self._waiting_at_red():
            self.idle_steps = 0
        lateral = abs(self.lane_offset) / self.lane_width
        edge = max(0.0, min(1.0, (lateral - 0.25) * 4.0))
        heading = min(1.0, abs(self.heading_error) / (math.pi / 2))
        w = self.rewards
        reward = float(w["progress_gain"] * (min(gained / 3.3, 0.5) + max(-0.25, min(0, (self.progress - previous) / 3.3))))
        reward -= w["lane_penalty"] * min(lateral, 2.0) ** 2
        reward -= w["edge_penalty"] * edge ** 2 + w["heading_penalty"] * heading ** 2 + w["step_penalty"]
        success = self.route.length - self.progress < 2.5 and lateral < 0.55
        off_road = self.map.get_waypoint(
            self.transform.location, project_to_road=False, lane_type=carla.LaneType.Driving
        ) is None
        terminated, truncated = True, False
        if self.collision.is_set():
            reward -= w["crash_penalty"]
            self.reason = "Collision"
        elif off_road:
            reward -= w["off_road_penalty"]
            self.reason = "Off road"
        elif success:
            reward += w["goal_reward"]
            self.reason = "Goal reached"
        elif self.steps >= self.max_steps or self.idle_steps >= round(10 / self.control_delta):
            reward -= w["timeout_penalty"]
            self.reason = "Time limit" if self.steps >= self.max_steps else "Stalled"
            terminated, truncated = False, True
        else:
            terminated = False
            if self.speed >= BASE_SPEED * 0.98:
                reward += w["max_speed_reward"]
        self.total_reward += reward
        return observation, reward, terminated, truncated, self.telemetry()

    @property
    def control_delta(self):
        return self.decision_delta

    def telemetry(self):
        return {
            "map": self.map.name.rsplit("/", 1)[-1], "position": self.position.tolist(),
            "yaw": self.transform.rotation.yaw, "speed": self.speed * 3.6,
            "remaining": max(0.0, self.route.length - self.progress), "progress": self.progress,
            "length": self.route.length, "lane": self.lane_offset,
            "route": self.route.points.tolist() if self.camera_enabled else [],
            "trail": list(self.trail) if self.camera_enabled else [],
            "rays": self.rays, "reason": self.reason, "trip": self.episode,
            "is_success": self.reason == "Goal reached", "return": self.total_reward,
            "steer": self.vehicle.get_control().steer,
        }

    def _remove_actors(self):
        with self.camera_lock:
            self.sensor_generation += 1
            self.frame = None
            self.collision_frame = None
            self.collision.clear()
        for sensor in self.sensors:
            if sensor.is_alive:
                sensor.stop()
        actors = self.sensors + ([self.vehicle] if self.vehicle is not None else [])
        self.sensors = []
        self.vehicle = None
        if actors:
            self.client.apply_batch([carla.command.DestroyActor(actor.id) for actor in actors])
            self.world.tick(12)

    def close(self):
        try:
            self._remove_actors()
        finally:
            self.world.apply_settings(self.original_settings)
