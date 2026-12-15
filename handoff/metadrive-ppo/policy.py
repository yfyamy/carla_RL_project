"""Portable inference for the CARLA-trained 65,536-step steering policy."""

import json
from pathlib import Path

import numpy as np
import torch

from lane_model import LaneGeometryCNN


ROOT = Path(__file__).resolve().parent
RECIPE = json.loads((ROOT / "recipe.json").read_text(encoding="utf-8"))
FEATURES = tuple(RECIPE["observation_contract"]["features"])
SCALES = np.array([RECIPE["observation_contract"]["scales"][key] for key in FEATURES], dtype=np.float64)
STEERING_LIMIT = RECIPE["steering_limit"]


def encode_observation(raw_features):
    """Encode a mapping of native-unit values in the checkpoint's training order."""
    values = np.array([raw_features[name] for name in FEATURES], dtype=np.float64)
    if values.shape != SCALES.shape or not np.isfinite(values).all():
        raise ValueError("Each of the ten features must be a finite scalar")
    return np.clip(values / SCALES, -1.0, 1.0).astype(np.float32)


def load_actor():
    return torch.jit.load(str(ROOT / "models" / "steering_actor.pt"), map_location="cpu").eval()


def load_lane_cnn():
    checkpoint = torch.load(ROOT / "models" / "epoch18_lane_cnn.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 18:
        raise ValueError("Expected the frozen epoch-18 lane model")
    model = LaneGeometryCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


@torch.inference_mode()
def lane_features(model, frames):
    """Predict the first five policy features from consecutive uint8 RGB frames."""
    frames = tuple(frames)
    if len(frames) != 3 or any(frame.shape != (96, 160, 3) or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("Expected three uint8 RGB frames of shape (96, 160, 3), oldest first")
    pixels = np.ascontiguousarray(np.concatenate(frames, axis=2).transpose(2, 0, 1), dtype=np.float32) / 255.0
    values = model(torch.from_numpy(pixels[None]))[0].numpy()
    if not np.isfinite(values).all():
        raise ValueError("Lane CNN returned a nonfinite estimate")
    return {name: float(value) for name, value in zip(FEATURES[:5], values)}


@torch.inference_mode()
def predict_steering(actor, raw_features):
    """Return the deterministic PPO action on the checkpoint's [-1, 1] scale."""
    observation = encode_observation(raw_features)
    return float(actor(torch.from_numpy(observation[None])).item())


def speed_control(speed_mps):
    """Return the original CARLA throttle and brake fractions."""
    if not np.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("Speed must be a finite nonnegative value in m/s")
    target = 3.0
    if speed_mps > target + 0.18:
        return 0.0, min(0.55, max(0.0, 0.45 * (speed_mps - target - 0.12)))
    return min(0.60, max(0.0, 0.18 + 0.20 * (target - speed_mps))), 0.0


def metadrive_action(policy_action, speed_mps, *, steering_sign, steering_gain=1.0):
    """Map the legacy steering action into a calibrated MetaDrive action."""
    if steering_sign not in (-1, 1) or not np.isfinite(steering_gain) or steering_gain <= 0:
        raise ValueError("Supply a calibrated steering sign and a positive gain")
    if not np.isfinite(policy_action):
        raise ValueError("Steering action must be finite")
    throttle, brake = speed_control(speed_mps)
    steer = steering_sign * steering_gain * STEERING_LIMIT * np.clip(policy_action, -1.0, 1.0)
    return np.array([np.clip(steer, -1.0, 1.0), throttle - brake], dtype=np.float32)
