"""Model D camera and controls with synchronized ego instrumentation."""

from dataclasses import dataclass
from math import isfinite, radians
from time import monotonic

import carla
import numpy as np

from model_a.environment import InvalidCapture
from model_d.continuation import CurriculumEnv

from .policy import urban_navigation, urban_observation_space
from .signal_rules import SignalAudit, SignalSample



@dataclass(frozen=True)
class EgoMeasurements:
    frame: int
    speed_mps: float
    front_left_deg: float
    front_right_deg: float
    yaw_rate_deg_s: float

    def navigation(self, command):
        return urban_navigation(self.speed_mps, self.front_left_deg, self.front_right_deg,
                                radians(self.yaw_rate_deg_s), command)


@dataclass(frozen=True)
class StopLine:
    opendrive_id: str
    station_m: float


class UrbanEnv(CurriculumEnv):
    """The actor receives measured ego state and route intent alongside the RGB stack."""

    def __init__(self, client, training_routes, args, output):
        super().__init__(client, training_routes, args, output)
        self.observation_space = urban_observation_space()
        self.ego = None
        self.signals = []

    def _prepare_episode(self):
        super()._prepare_episode()
        stop_lines = getattr(self.start.route, "urban_stop_lines", ())
        self.signals = []
        self.waiting_at_red = False
        self.signal_start = None
        if stop_lines:
            lights = {str(light.get_opendrive_id()): light for light in
                      self.world.get_actors().filter("traffic.traffic_light*")}
            if any(str(line.opendrive_id) not in lights for line in stop_lines):
                raise InvalidCapture("The reserved controlling signal is absent")
            self.signals = [(line, lights[str(line.opendrive_id)], SignalAudit()) for line in stop_lines]
        self.bumper_m = float(self.vehicle.bounding_box.location.x + self.vehicle.bounding_box.extent.x)

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self._measure_signals()
        return observation, info

    def _observe(self):
        preview = self.preview
        self.preview = None
        try:
            observation = super()._observe()
        finally:
            self.preview = preview
        frame = self.snapshot.frame
        left = float(self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel))
        right = float(self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel))
        # Actor angular velocity is documented in degrees/s, measured at the latest world tick.
        angular = float(self.vehicle.get_angular_velocity().z)
        if self.world.get_snapshot().frame != frame or self.stack[-1][0][0] != frame:
            raise InvalidCapture(f"Ego telemetry advanced away from RGB frame {frame}")
        if not all(isfinite(value) for value in (self.speed, left, right, angular)):
            raise InvalidCapture(f"Nonfinite ego telemetry at RGB frame {frame}")
        self.ego = EgoMeasurements(frame, self.speed, left, right, angular)
        # Only categorical route intent crosses this boundary. The route remains in the environment.
        intent = getattr(self.start.route, "urban_command", "follow")
        self.intent = intent(self.progress) if callable(intent) else intent
        observation["navigation"] = self.ego.navigation(self.intent)
        now = monotonic()
        if self.preview is not None and now >= self.next_preview:
            self.next_preview = now + .5
            pending = self.preview.with_suffix(".pending.npz")
            np.savez(pending, **observation, speed_mps=self.speed, action=self.last_action,
                     lane_offset_m=self.lane_offset, heading_rad=self.heading_error, progress_m=self.progress,
                     route_m=self.target_distance, frame=frame, front_left_deg=left, front_right_deg=right,
                     yaw_rate_deg_s=angular, command=self.intent)
            try:
                pending.replace(self.preview)
            except PermissionError:
                pass
        return observation

    def step(self, action):
        if self.waiting_at_red:
            self.idle_steps = 0
        observation, reward, ended, truncated, info = super().step(action)
        info.update(ego_frame=self.ego.frame, front_left_deg=self.ego.front_left_deg,
                    front_right_deg=self.ego.front_right_deg, yaw_rate_deg_s=self.ego.yaw_rate_deg_s,
                    body_yaw_deg=float(self.transform.rotation.yaw),
                    snapshot_yaw_rate_raw=float(self.snapshot.find(self.vehicle.id).get_angular_velocity().z),
                    navigation_command=self.intent)
        audits = self._measure_signals()
        if audits:
            violations = sum(stats["red_light_violation"] for stats in audits)
            info.update(traffic_violations=violations, signal_audits=audits, legitimate_red_wait=self.waiting_at_red)
            if violations and info["outcome"] in ("driving", "stalled", "timeout", "goal"):
                # Score the violation after the actor action has already run unmodified.
                self.reason = "red_light_violation"
                info.update(outcome=self.reason, is_success=False)
                penalty = abs(float(self.episode_rewards["off_road_penalty"]))
                delta = -penalty - info["reward_terms"].get("outcome", 0.)
                info["reward_terms"]["outcome"] = -penalty
                self.total_reward += delta
                reward = min(0., reward + (delta / 10. if self.training_reward else delta))
                info["return"] = self.total_reward
                ended, truncated = True, False
        return observation, reward, ended, truncated, info

    def _measure_signals(self):
        self.waiting_at_red = False
        if not self.signals:
            return []
        timestamp = self.snapshot.timestamp.elapsed_seconds
        if self.signal_start is None:
            self.signal_start = timestamp
        audits = []
        for line, light, audit in self.signals:
            distance = line.station_m - self.progress - self.bumper_m
            phase = str(light.get_state()).lower()
            try:
                waiting = audit.observe(SignalSample(timestamp - self.signal_start, phase, distance, self.speed))
            except ValueError as error:
                raise InvalidCapture(str(error)) from error
            self.waiting_at_red |= waiting
            audits.append({"signal": str(line.opendrive_id), **audit.metrics()})
        return audits
