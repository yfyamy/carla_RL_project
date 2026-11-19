"""Read compatible SB3 PPO checkpoints without unpickling SB3 metadata."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.policies import ActorCriticPolicy


OBSERVATIONS = Box(-1.0, 1.0, (31,), dtype=np.float32)
ACTIONS = Box(-1.0, 1.0, (2,), dtype=np.float32)


def read_checkpoint(path):
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("data"))
        for key, space in (("observation_space", OBSERVATIONS), ("action_space", ACTIONS)):
            spec = metadata.get(key, {})
            if tuple(spec.get("_shape", ())) != space.shape:
                raise ValueError("Checkpoint has an incompatible " + key)
        if metadata.get("policy_kwargs") or metadata.get("use_sde"):
            raise ValueError("This viewer supports the standard SB3 PPO MLP policy.")
        policy = metadata.get("policy_class", {})
        if policy.get("__module__") not in (None, "stable_baselines3.common.policies"):
            raise ValueError("Checkpoint uses a custom policy class.")
        weights = torch.load(
            io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True
        )
    return weights, int(metadata.get("num_timesteps", 0))


def load_policy(path):
    weights, source_steps = read_checkpoint(path)
    policy = ActorCriticPolicy(OBSERVATIONS, ACTIONS, lambda _: 0.0)
    policy.load_state_dict(weights, strict=True)
    policy.set_training_mode(False)
    return policy, source_steps


def save_checkpoint(model, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(".part")
    with temporary.open("wb") as stream:
        model.save(stream)
    temporary.replace(destination)
