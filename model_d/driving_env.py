"""Camera-only actor observations and matched five-station CARLA scoring."""

from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import carla
import numpy as np
from gymnasium import spaces

from model_a.__main__ import TrainingWorkers
from model_a.environment import CameraDrivingEnv, CameraFrames, InvalidCapture, TICKS
from model_a.routes import build_catalog
from model_a.runtime import server


def observation_space():
    return spaces.Dict({"rgb": spaces.Box(0, 255, (9, 192, 320), dtype=np.uint8),
                        "navigation": spaces.Box(-1., 1., (4,), dtype=np.float32)})


class DrivingEnv(CameraDrivingEnv):
    def __init__(self, client, catalog, args, output, monitor=False):
        super().__init__(client, catalog, args)
        self.observation_space = observation_space()
        self.preview = output / "live.npz" if monitor else None
        self.next_preview = 0.
        self.checkpoints = 0
        self.training_reward = False

    def reset(self, **kwargs):
        self.checkpoints = 0
        self.training_reward = not (kwargs.get("options") or {}).get("fixed_trip")
        return super().reset(**kwargs)

    def _prepare_episode(self):
        self.wheel_steer_degrees = max(w.max_steer_angle for w in self.vehicle.get_physics_control().wheels)
        self.steer_limit = min(1., 55. / self.wheel_steer_degrees)
        self.frames = CameraFrames()
        self.stack = deque(maxlen=3)
        camera = self.world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in {"image_size_x": 320, "image_size_y": 192, "fov": 90,
                           "sensor_tick": 0., "enable_postprocess_effects": "true"}.items():
            camera.set_attribute(key, str(value))
        mount = carla.Transform(carla.Location(x=.8, z=1.45), carla.Rotation(pitch=-4.))
        actor = self.world.spawn_actor(camera, mount, attach_to=self.vehicle,
                                       attachment_type=carla.AttachmentType.Rigid)
        self.sensors.append(actor)
        actor.listen(self.frames.queue.put_nowait)

    def _capture(self, frame):
        self.snapshot = self.world.get_snapshot()
        if self.snapshot.frame != frame:
            raise InvalidCapture("RGB decision frame disagrees with simulator snapshot")
        pair = (frame, self.snapshot.timestamp.elapsed_seconds)
        if self.stack and (frame - self.stack[-1][0][0] != 4
                           or abs(pair[1] - self.stack[-1][0][1] - .2) > 1e-4):
            raise InvalidCapture("Nonconsecutive frame in the temporal observation")
        image = self.frames.read(frame, timeout=3.)
        if abs(image.timestamp - pair[1]) > 1e-4 or (image.width, image.height) != (320, 192):
            raise InvalidCapture("RGB camera timestamp or dimensions disagree with the decision")
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((192, 320, 4))
        self.stack.append((pair, np.ascontiguousarray(bgra[:, :, 2::-1].transpose(2, 0, 1))))
        self.rgb = np.concatenate([value for _, value in self.stack], axis=0)

    def _warmup(self):
        for _ in range(3):
            for _ in range(TICKS):
                frame = self._tick()
            self._capture(frame)
        if self.collision.is_set():
            raise InvalidCapture("Collision during camera warm-up")

    @property
    def fixed_rgb(self):
        return self._fixed_rgb

    @fixed_rgb.setter
    def fixed_rgb(self, value):
        self._fixed_rgb = None if value is None else np.tile(value[-3:], (3, 1, 1))

    def _observe(self):
        obs = super()._observe()
        obs["navigation"] = np.asarray([np.clip(self.speed / 12., -1., 1.), 1., 0., 0.], dtype=np.float32)
        now = monotonic()
        if self.preview is not None and now >= self.next_preview:
            self.next_preview = now + .5
            pending = self.preview.with_suffix(".pending.npz")
            np.savez(pending, **obs, speed_mps=self.speed, action=self.last_action,
                     lane_offset_m=self.lane_offset, heading_rad=self.heading_error,
                     progress_m=self.progress, frame=self.snapshot.frame)
            try:
                pending.replace(self.preview)
            except PermissionError:
                pass
        return obs

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        previous = self.checkpoints
        if info["outcome"] in ("driving", "goal", "timeout", "stalled"):
            self.checkpoints = reached(info["progress_m"], info["route_m"], info["outcome"])
        info["checkpoints"] = self.checkpoints
        info["stack_frame_ids"] = [item[0][0] for item in self.stack]
        if self.training_reward:
            # Keep returns in a manageable range, credit progress milestones
            # while preserving the original safety term ordering.
            bonus = .30 * max(0, self.checkpoints - previous)
            info["raw_reward"] = reward
            reward = reward / 10. + bonus
            info["checkpoint_reward"] = bonus
        return observation, reward, terminated, truncated, info


def reached(progress, length, outcome):
    if outcome == "goal":
        return 5
    return int(np.clip(np.floor(5. * progress / max(length, 1e-6)), 0., 4.))


@contextmanager
def driving_session(output, port=28330, town="Town03_Opt", monitor=False, goal=44.):
    output = Path(output)
    with server(port, town, "dx12", "Low", output) as (client, _):
        catalog = build_catalog(client.get_world().get_map(), goal_distance_m=goal)
        args = SimpleNamespace(town=town, stage="straights", max_episode_steps=150,
                               train_goal_m=None, train_centering_scale=1., speed_penalty=0.,
                               camera_period=0., weather="ClearNoon", numeric_only=False)
        env = DrivingEnv(client, catalog, args, output, monitor)
        vector = TrainingWorkers([env])
        try:
            yield env, vector
        finally:
            vector.close()
