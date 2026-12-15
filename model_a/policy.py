"""Trainable RGB and route-command features for the Model A actor and critic."""

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


WIDTH, HEIGHT = 160, 96
COMMANDS = ("follow", "straight", "left", "right")
SPEED_SCALE = 12.0


def observation_space(rgb=True):
    spaces = {"navigation": gym.spaces.Box(-1, 1, (5,), dtype=np.float32)}
    if rgb:
        spaces["rgb"] = gym.spaces.Box(0, 255, (3, HEIGHT, WIDTH), dtype=np.uint8)
    return gym.spaces.Dict(spaces)


def navigation(speed, command):
    values = np.zeros(5, dtype=np.float32)
    values[0] = np.clip(speed / SPEED_SCALE, -1, 1)
    values[1 + COMMANDS.index(command)] = 1
    return values


class DrivingFeatures(BaseFeaturesExtractor):
    def __init__(self, space):
        super().__init__(space, features_dim=144 if "rgb" in space.spaces else 16)
        self.navigation = nn.Sequential(nn.Linear(5, 16), nn.ReLU())
        self.vision = None
        if "rgb" in space.spaces:
            self.vision = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(), nn.Linear(960, 128), nn.ReLU(),
            )

    def forward(self, observations):
        state = self.navigation(observations["navigation"])
        if self.vision is None:
            return state
        return torch.cat((self.vision(observations["rgb"]), state), dim=1)


def create_ppo(env, args):
    return PPO(
        "MultiInputPolicy", env=env, device=args.device, seed=args.seed,
        n_steps=1024 // args.workers, batch_size=128, n_epochs=4,
        learning_rate=args.learning_rate, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=args.entropy, target_kl=0.03,
        policy_kwargs={"features_extractor_class": DrivingFeatures,
                       "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                       "activation_fn": nn.Tanh, "log_std_init": args.log_std},
    )


def counts(policy):
    extractor = policy.features_extractor
    return {
        "vision": sum(p.numel() for p in extractor.vision.parameters()) if extractor.vision else 0,
        "navigation": sum(p.numel() for p in extractor.navigation.parameters()),
        "total": sum(p.numel() for p in policy.parameters() if p.requires_grad),
    }


def actor_gradient_check(policy):
    """Check actor-only log-probability gradients without consuming training RNG."""
    vision = policy.features_extractor.vision
    if vision is None:
        return {}
    rgb = np.random.default_rng(96).integers(0, 256, (3, HEIGHT, WIDTH), dtype=np.uint8)
    sample, _ = policy.obs_to_tensor({"rgb": rgb, "navigation": navigation(2.0, "follow")})
    distribution = policy.get_distribution(sample)
    action = torch.tensor([[0.4, -0.2]], device=policy.device)
    params = list(vision.named_parameters())
    gradients = torch.autograd.grad(-distribution.log_prob(action).mean(), [p for _, p in params])
    norms = {name: g.norm().item() for (name, _), g in zip(params, gradients)}
    if not all(np.isfinite(value) and value > 0 for value in norms.values()):
        raise RuntimeError(f"Missing or invalid actor-only vision gradient: {norms}")
    return norms
