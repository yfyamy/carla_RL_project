"""Read compatible SB3 PPO checkpoints without unpickling SB3 metadata."""

import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from architecture import ACTION_SIZE, OBSERVATION_SIZE, checkpoint_metadata, validate_layers


OBSERVATIONS = Box(-1.0, 1.0, (OBSERVATION_SIZE,), dtype=np.float32)
ACTIONS = Box(-1.0, 1.0, (ACTION_SIZE,), dtype=np.float32)


class LayeredExtractor(nn.Module):
    def __init__(self, features, layers):
        super().__init__()

        def network():
            modules = []
            width = features
            for layer in layers:
                units = layer["units"]
                modules.extend((nn.Linear(width, units), getattr(nn, layer["activation"])()))
                width = units
            return nn.Sequential(*modules)

        self.latent_dim_pi = self.latent_dim_vf = layers[-1]["units"] if layers else features
        self.policy_net = network()
        self.value_net = network()

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features):
        return self.policy_net(features)

    def forward_critic(self, features):
        return self.value_net(features)


class LayeredPolicy(ActorCriticPolicy):
    def __init__(self, *args, layers, **kwargs):
        self.layers = validate_layers(layers)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = LayeredExtractor(self.features_dim, self.layers).to(self.device)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "layers": self.layers}


def read_checkpoint(path, observation_size=OBSERVATION_SIZE):
    with zipfile.ZipFile(path) as archive:
        layers, source_steps = checkpoint_metadata(archive, observation_size)
        try:
            weights = torch.load(
                io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True
            )
        except (EOFError, IndexError, pickle.UnpicklingError) as error:
            raise ValueError("Checkpoint policy weights could not be decoded.") from error
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint policy weights are not a state dictionary.")
    return weights, source_steps, layers


def load_policy(path):
    weights, source_steps, layers = read_checkpoint(path)
    policy = LayeredPolicy(OBSERVATIONS, ACTIONS, lambda _: 0.0, layers=layers)
    policy.load_state_dict(weights, strict=True)
    policy.set_training_mode(False)
    return policy, source_steps


def save_checkpoint(model, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(".part")
    with temporary.open("wb") as stream:
        model.save(stream)
    temporary.replace(destination)
