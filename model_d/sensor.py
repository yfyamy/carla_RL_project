"""Synchronized 5 Hz RGB and semantic capture for Model D.

The world runs synchronously with 0.05-second physics steps. The collector
samples one camera pair every four ticks and builds a stack from three
consecutive decisions in the same episode.
"""
from __future__ import annotations

from collections import deque
import math
import queue
import time

import numpy as np


WIDTH, HEIGHT = 320, 192
DECISION_HZ = 5.0
DECISION_DT = 1.0 / DECISION_HZ
PHYSICS_DT = 0.05
TICKS_PER_DECISION = int(round(DECISION_DT / PHYSICS_DT))
STACK = 3
CAMERA_FOV = 90.0
CAMERA_MOUNT = (0.8, 0.0, 1.45, -4.0, 0.0, 0.0)
SEMANTIC_TAG_IDS = {"Road": 1, "RoadLine": 24, "Sidewalk": 2}


def _read_exact(q, expected_frame, timeout_s):
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("sensor timed out waiting for CARLA frame %s" % expected_frame)
        try:
            packet = q.get(timeout=remaining)
        except queue.Empty:
            raise TimeoutError("sensor timed out waiting for CARLA frame %s" % expected_frame)
        if packet.frame < expected_frame:
            continue
        if packet.frame != expected_frame:
            raise RuntimeError("sensor frame %s skipped expected world frame %s" %
                               (packet.frame, expected_frame))
        return packet


def rgb_from_carla(image):
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    return bgra[:, :, 2::-1].copy()  # BGRA -> RGB


def semantic_from_carla(image):
    """Return the raw CARLA semantic tag ID for every pixel (red byte)."""
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    return bgra[:, :, 2].copy()


def semantic_targets(tag_ids):
    """Binary channels in order: drivable road, road marking, sidewalk.

    This CARLA 0.9.15 build exposes Roads=1, RoadLine=24, Sidewalk=2.
    Painted markings are part of the drivable surface.
    """
    tags = np.asarray(tag_ids, dtype=np.uint8)
    lines = tags == SEMANTIC_TAG_IDS["RoadLine"]
    return np.stack(((tags == SEMANTIC_TAG_IDS["Road"]) | lines, lines,
                     tags == SEMANTIC_TAG_IDS["Sidewalk"]), axis=-3).astype(np.uint8)


class SynchronizedRGBStack:
    """Owns attached RGB/semantic cameras and validates tick synchronization."""

    def __init__(self, world, vehicle, *, width=WIDTH, height=HEIGHT, fps=DECISION_HZ,
                 stack=STACK, fov=CAMERA_FOV, mount=CAMERA_MOUNT, timeout_s=10.0):
        if width != WIDTH or height != HEIGHT or abs(float(fps) - DECISION_HZ) > 1e-9:
            raise ValueError("Model D capture contract is fixed at 320x192 and 5 Hz")
        if stack != STACK:
            raise ValueError("Model D uses exactly three consecutive decisions")
        import carla
        self.world, self.vehicle = world, vehicle
        self.width, self.height, self.timeout_s = int(width), int(height), float(timeout_s)
        self._rgb_q, self._sem_q = queue.Queue(), queue.Queue()
        self._rgb_hist, self._sem_hist = deque(maxlen=STACK), deque(maxlen=STACK)
        self._last_frame = None
        self._last_time = None
        self._decision_index = -1
        self._episode_id = None
        self._closed = False
        library = world.get_blueprint_library()
        self.rgb_sensor = self._camera(library.find("sensor.camera.rgb"), width, height, fov)
        self.semantic_sensor = self._camera(library.find("sensor.camera.semantic_segmentation"), width, height, fov)
        x, y, z, pitch, yaw, roll = mount
        transform = carla.Transform(carla.Location(x=x, y=y, z=z),
                                    carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        self.rgb_actor = world.spawn_actor(self.rgb_sensor, transform, attach_to=vehicle)
        try:
            self.semantic_actor = world.spawn_actor(self.semantic_sensor, transform, attach_to=vehicle)
        except Exception:
            self.rgb_actor.destroy()
            raise
        self.rgb_actor.listen(self._rgb_q.put)
        self.semantic_actor.listen(self._sem_q.put)

    @staticmethod
    def _camera(bp, width, height, fov):
        bp.set_attribute("image_size_x", str(int(width)))
        bp.set_attribute("image_size_y", str(int(height)))
        bp.set_attribute("fov", str(float(fov)))
        bp.set_attribute("sensor_tick", "0.0")
        return bp

    def reset_episode(self, episode_id):
        """Clear temporal state before an episode; stacks never cross episodes."""
        self._rgb_hist.clear()
        self._sem_hist.clear()
        self._last_frame = self._last_time = None
        self._decision_index = -1
        self._episode_id = str(episode_id)
        for q in (self._rgb_q, self._sem_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def capture(self, expected_frame, snapshot, *, episode_id=None):
        """Consume the sensor samples for one decision tick.

        Returns ``None`` for the first two episode frames, then a dict with
        ``rgb[3,H,W,3]``, ``semantic[3,H,W]`` and aligned frame/time vectors.
        """
        if self._closed:
            raise RuntimeError("camera rig is closed")
        if self._episode_id is None:
            raise RuntimeError("reset_episode must be called before capture")
        if episode_id is not None and str(episode_id) != self._episode_id:
            raise RuntimeError("call reset_episode before capturing a new episode")
        expected_frame = int(expected_frame)
        if int(snapshot.frame) != expected_frame:
            raise RuntimeError("world snapshot frame does not match requested decision frame")
        rgb_image = _read_exact(self._rgb_q, expected_frame, self.timeout_s)
        sem_image = _read_exact(self._sem_q, expected_frame, self.timeout_s)
        stamp = float(snapshot.timestamp.elapsed_seconds)
        if abs(float(rgb_image.timestamp) - stamp) > 1e-5 or abs(float(sem_image.timestamp) - stamp) > 1e-5:
            raise RuntimeError("camera timestamps do not match the world snapshot")
        if abs(float(rgb_image.timestamp) - float(sem_image.timestamp)) > 1e-5:
            raise RuntimeError("RGB and semantic cameras are not synchronized")
        if self._last_frame is not None:
            if expected_frame != self._last_frame + TICKS_PER_DECISION:
                raise RuntimeError("decision ticks are not exactly four 20 Hz physics ticks apart")
            delta = stamp - self._last_time
            if abs(delta - DECISION_DT) > 1e-4:
                raise RuntimeError("decision interval %.8fs is not exact 5 Hz" % delta)
        if rgb_image.width != self.width or rgb_image.height != self.height:
            raise RuntimeError("RGB camera returned unexpected dimensions")
        if sem_image.width != self.width or sem_image.height != self.height:
            raise RuntimeError("semantic camera returned unexpected dimensions")
        self._last_frame, self._last_time = expected_frame, stamp
        self._decision_index += 1
        self._rgb_hist.append(rgb_from_carla(rgb_image))
        self._sem_hist.append(semantic_from_carla(sem_image))
        if len(self._rgb_hist) < STACK:
            return None
        return {
            "rgb": np.stack(self._rgb_hist, axis=0),
            "semantic": np.stack(self._sem_hist, axis=0),
            "frame_ids": np.asarray([expected_frame - 2 * TICKS_PER_DECISION,
                                      expected_frame - TICKS_PER_DECISION, expected_frame], dtype=np.int64),
            "decision_ids": np.asarray([self._decision_index - 2,
                                         self._decision_index - 1, self._decision_index], dtype=np.int64),
            "timestamps": np.asarray([stamp - 2 * DECISION_DT, stamp - DECISION_DT, stamp], dtype=np.float64),
            "frame_id": expected_frame,
            "timestamp": stamp,
            "episode_id": self._episode_id,
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        for actor in (self.rgb_actor, self.semantic_actor):
            try:
                actor.stop()
            except Exception:
                pass
            try:
                actor.destroy()
            except Exception:
                pass
