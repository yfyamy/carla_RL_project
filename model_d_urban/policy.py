"""Model D Urban feature extraction and checkpoint migration utilities.

The urban actor receives normalized navigation values in this order:
normalized speed, front-left tire angle, front-right tire angle, yaw rate,
follow, left, right, straight. Wheel angles are measured in degrees, with
CARLA's signed steering convention, normalized by the 55-degree control scale.
Yaw rate is measured in radians per second and divided by
one radian per second. Values are clipped to [-1, 1].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from model_d.network import (HEIGHT, RGB_CHANNELS, SPEED_SCALE, VisualEncoder,
                             trainable_parameter_count)


URBAN_COMMANDS = ("follow", "left", "right", "straight")
URBAN_NAV_DIM = 8
WHEEL_ANGLE_SCALE_DEGREES = 55.0
YAW_RATE_SCALE_RAD_S = 1.0
OLD_TO_URBAN_INDEX = {0: 0, 1: 4, 2: 5, 3: 6}
DEFAULT_CHECKPOINT = Path("model_d/preserved/baseline_73728/runs/driving/best.zip")
DEFAULT_OUTPUT = Path("results/model_d_urban/migration/model_d_urban_initialized")
DEFAULT_REPORT = Path("results/model_d_urban/migration/migration.json")


def urban_observation_space() -> gym.spaces.Dict:
    """Return the expanded actor observation space, retaining Model D RGB."""
    return gym.spaces.Dict({
        "rgb": gym.spaces.Box(0, 255, (RGB_CHANNELS, HEIGHT, 320), dtype=np.uint8),
        "navigation": gym.spaces.Box(-1.0, 1.0, (URBAN_NAV_DIM,), dtype=np.float32),
    })


def urban_navigation(speed_mps: float, front_left_wheel_degrees: float,
                     front_right_wheel_degrees: float, yaw_rate_rad_s: float,
                     command: str, *, max_front_wheel_angle_degrees: float = WHEEL_ANGLE_SCALE_DEGREES
                     ) -> np.ndarray:
    """Pack synchronized measured telemetry and a coarse route command.

    Positive and negative wheel angles retain CARLA's measured sign. The caller
    supplies the measured road-wheel angle in degrees and vehicle yaw rate in
    radians/second from the same simulator snapshot as the RGB observation.
    """
    if command not in URBAN_COMMANDS:
        raise ValueError(f"command must be one of {URBAN_COMMANDS}, got {command!r}")
    if not np.isfinite(max_front_wheel_angle_degrees) or max_front_wheel_angle_degrees <= 0:
        raise ValueError("max_front_wheel_angle_degrees must be finite and positive")
    measurements = np.asarray([speed_mps, front_left_wheel_degrees,
                               front_right_wheel_degrees, yaw_rate_rad_s], dtype=np.float64)
    if not np.isfinite(measurements).all():
        raise ValueError("All urban telemetry must be finite")
    values = np.zeros(URBAN_NAV_DIM, dtype=np.float32)
    values[0] = np.clip(speed_mps / SPEED_SCALE, -1.0, 1.0)
    values[1] = np.clip(front_left_wheel_degrees / max_front_wheel_angle_degrees, -1.0, 1.0)
    values[2] = np.clip(front_right_wheel_degrees / max_front_wheel_angle_degrees, -1.0, 1.0)
    values[3] = np.clip(yaw_rate_rad_s / YAW_RATE_SCALE_RAD_S, -1.0, 1.0)
    values[4 + URBAN_COMMANDS.index(command)] = 1.0
    return values


class UrbanFeatures(BaseFeaturesExtractor):
    """Preserve Model D's 512 visual and 32 numerical feature dimensions."""

    def __init__(self, observation_space: gym.spaces.Dict, feature_dim: int = 512,
                 navigation_dim: int = 32):
        if not isinstance(observation_space, gym.spaces.Dict):
            raise ValueError("UrbanFeatures requires a Dict observation space")
        if set(observation_space.spaces) != {"rgb", "navigation"}:
            raise ValueError("UrbanFeatures accepts only rgb and navigation")
        if tuple(observation_space.spaces["rgb"].shape) != (RGB_CHANNELS, HEIGHT, 320):
            raise ValueError("rgb observation must have shape [9,192,320]")
        if tuple(observation_space.spaces["navigation"].shape) != (URBAN_NAV_DIM,):
            raise ValueError("navigation observation must have shape [8]")
        super().__init__(observation_space, features_dim=feature_dim + navigation_dim)
        self.vision = VisualEncoder(feature_dim=feature_dim)
        self.navigation = nn.Sequential(nn.Linear(URBAN_NAV_DIM, navigation_dim), nn.ReLU(inplace=True))

    def forward(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rgb = observations["rgb"]
        rgb = rgb.float().div(255.0) if not torch.is_floating_point(rgb) else rgb.float()
        visual = self.vision(rgb)
        numeric = self.navigation(observations["navigation"].float())
        return torch.cat((visual, numeric), dim=1)


def _migrate_input_linear(old_layer: nn.Linear, new_layer: nn.Linear) -> None:
    """Copy old navigation weights and duplicate follow for straight-through."""
    if old_layer.in_features != 4 or new_layer.in_features != URBAN_NAV_DIM:
        raise ValueError(f"Expected navigation input widths 4 and {URBAN_NAV_DIM}")
    if old_layer.out_features != new_layer.out_features or old_layer.bias is None:
        raise ValueError("Model D navigation layer shape or bias is unsupported")
    with torch.no_grad():
        new_layer.weight.zero_()
        for old_index, new_index in OLD_TO_URBAN_INDEX.items():
            new_layer.weight[:, new_index].copy_(old_layer.weight[:, old_index])
        new_layer.weight[:, 7].copy_(old_layer.weight[:, 1])
        new_layer.bias.copy_(old_layer.bias)


def _state_migration_audit(old_state: Mapping[str, torch.Tensor],
                           new_state: Mapping[str, torch.Tensor]) -> dict:
    keys = [name for name in old_state if name.endswith("features_extractor.navigation.0.weight")]
    if not keys or set(old_state) - set(keys) != set(new_state) - set(keys):
        raise RuntimeError("The migration changed policy tensor names")
    changed = []
    for name, old_value in old_state.items():
        if name in keys:
            continue
        if not torch.equal(old_value.detach().cpu(), new_state[name].detach().cpu()):
            changed.append(name)
    if changed:
        raise RuntimeError(f"Unexpected policy tensors changed during migration: {changed}")
    for name in keys:
        old_weight = old_state[name].detach().cpu()
        new_weight = new_state[name].detach().cpu()
        if tuple(old_weight.shape) != (32, 4) or tuple(new_weight.shape) != (32, 8):
            raise RuntimeError("Expanded navigation weight has unexpected dimensions")
        for old_index, new_index in OLD_TO_URBAN_INDEX.items():
            if not torch.equal(old_weight[:, old_index], new_weight[:, new_index]):
                raise RuntimeError("A legacy navigation connection changed")
        if not torch.equal(old_weight[:, 1], new_weight[:, 7]):
            raise RuntimeError("Straight-through initialization differs from follow")
        if torch.count_nonzero(new_weight[:, 1:4]):
            raise RuntimeError("New telemetry connections must initialize at zero")
    return {"expanded_navigation_weight_aliases": keys,
            "unchanged_policy_tensor_count_excluding_expanded_input": len(old_state) - len(keys),
            "new_telemetry_weights_zero": True,
            "straight_columns_copy_follow": True}


def _expand_optimizer_state(state: dict, old_weight: nn.Parameter,
                            new_weight: nn.Parameter) -> dict:
    expanded = {}
    for key, value in state.items():
        if torch.is_tensor(value) and tuple(value.shape) == tuple(old_weight.shape):
            target = torch.zeros_like(new_weight, memory_format=torch.preserve_format)
            for old_index, new_index in OLD_TO_URBAN_INDEX.items():
                target[:, new_index].copy_(value[:, old_index])
            target[:, 7].copy_(value[:, 1])
            expanded[key] = target
        else:
            expanded[key] = value.clone() if torch.is_tensor(value) else value
    return expanded


def migrate_policy(model: PPO) -> dict:
    """Expand a loaded Model D PPO policy while preserving old behavior.

    Only the navigation input weight changes shape. The original speed and
    command columns are remapped. The straight column copies follow, making
    straight-through equivalent to the prior follow-lane command. All new
    telemetry columns start at zero. CNN and actor/critic tensors are retained.
    """
    policy = model.policy
    old_extractor = policy.features_extractor
    old_layer = old_extractor.navigation[0]
    if old_extractor.features_dim != 544:
        raise ValueError(f"Expected Model D's 544 fused features, got {old_extractor.features_dim}")
    urban_space = urban_observation_space()
    new_extractor = UrbanFeatures(urban_space, feature_dim=512, navigation_dim=32).to(policy.device)
    new_extractor.vision.load_state_dict(old_extractor.vision.state_dict(), strict=True)
    _migrate_input_linear(old_layer, new_extractor.navigation[0])

    # The extractor is shared by Model D's actor and critic.
    old_weight, old_bias = old_layer.weight, old_layer.bias
    new_weight, new_bias = new_extractor.navigation[0].weight, new_extractor.navigation[0].bias
    optimizer = policy.optimizer
    replaced = {id(old_weight): new_weight, id(old_bias): new_bias}
    for group in optimizer.param_groups:
        group["params"] = [replaced.get(id(parameter), parameter) for parameter in group["params"]]
    old_state = optimizer.state.pop(old_weight, {})
    optimizer.state[new_weight] = _expand_optimizer_state(old_state, old_weight, new_weight)
    bias_state = optimizer.state.pop(old_bias, {})
    optimizer.state[new_bias] = {key: value.clone() if torch.is_tensor(value) else value
                                 for key, value in bias_state.items()}

    policy.features_extractor = new_extractor
    policy.pi_features_extractor = new_extractor
    policy.vf_features_extractor = new_extractor
    policy.features_extractor_class = UrbanFeatures
    policy.observation_space = urban_space
    model.observation_space = urban_space
    model.policy_kwargs = {**model.policy_kwargs, "features_extractor_class": UrbanFeatures}
    model._last_obs = None
    return {"old_navigation_weight_shape": [old_layer.out_features, old_layer.in_features],
            "new_navigation_weight_shape": list(new_weight.shape),
            "optimizer_state_migrated": bool(old_state),
            "optimizer_updates": int(old_state["step"].item()) if "step" in old_state else None}


def _legacy_navigation(urban_values: np.ndarray, command: str) -> np.ndarray:
    """Build the corresponding four-value Model D observation."""
    old = np.zeros(4, dtype=np.float32)
    old[0] = urban_values[0]
    old_command = "follow" if command == "straight" else command
    old[1 + ("follow", "left", "right").index(old_command)] = 1.0
    return old


def verify_migration(model: PPO, checkpoint: Path, *, examples: int = 4) -> dict:
    """Check deterministic action equivalence on saved Model D observations."""
    data_path = checkpoint.parent / "initialization_data.npz"
    with np.load(data_path, allow_pickle=False) as facts:
        count = len(facts["actions"])
        rows = np.linspace(0, count - 1, min(examples, count), dtype=np.int64)
        rgb = np.asarray(facts["rgb"][rows], dtype=np.uint8)
        nav = np.asarray(facts["nav"][rows], dtype=np.float32)
    old_model = PPO.load(str(checkpoint), device="cpu")
    old_model.policy.set_training_mode(False)
    model.policy.set_training_mode(False)
    old_actions, new_actions = [], []
    command_names = ("follow", "left", "right", "straight")
    for index in range(len(rows)):
        for command in command_names:
            urban_nav = np.zeros(URBAN_NAV_DIM, dtype=np.float32)
            urban_nav[0] = nav[index, 0]
            urban_nav[1:4] = (0.2, -0.3, 0.4)
            urban_nav[4 + URBAN_COMMANDS.index(command)] = 1.
            old_nav = _legacy_navigation(urban_nav, command)
            observation = {"rgb": rgb[index], "navigation": old_nav}
            urban_observation = {"rgb": rgb[index], "navigation": urban_nav}
            old_action, _ = old_model.predict(observation, deterministic=True)
            new_action, _ = model.predict(urban_observation, deterministic=True)
            old_actions.append(np.asarray(old_action, dtype=np.float64))
            new_actions.append(np.asarray(new_action, dtype=np.float64))
    differences = np.abs(np.stack(old_actions) - np.stack(new_actions))
    return {"examples": len(rows), "commands_per_example": len(command_names),
            "observations_compared": len(rows) * len(command_names),
            "maximum_absolute_action_difference": float(differences.max(initial=0.)),
            "mean_absolute_action_difference": float(differences.mean()),
            "actions_equivalent_atol_1e-6": bool(np.allclose(old_actions, new_actions, rtol=0., atol=1e-6)),
            "rgb_shape": list(rgb.shape[1:]), "old_navigation_shape": [4],
            "urban_navigation_shape": [URBAN_NAV_DIM],
            "commands": list(command_names)}


def migrate_checkpoint(checkpoint: Path = DEFAULT_CHECKPOINT, output: Path = DEFAULT_OUTPUT,
                       report_path: Path = DEFAULT_REPORT, *, device: str = "cpu") -> dict:
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    report_path = Path(report_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model = PPO.load(str(checkpoint), device=device)
    source_parameters = trainable_parameter_count(model.policy)
    source_state = {key: value.detach().clone() for key, value in model.policy.state_dict().items()}
    migration = migrate_policy(model)
    migration["tensor_preservation"] = _state_migration_audit(source_state, model.policy.state_dict())
    equivalence = verify_migration(model, checkpoint)
    if not equivalence["actions_equivalent_atol_1e-6"]:
        raise RuntimeError(f"Migrated policy actions differ: {equivalence}")
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    migrated_path = output.with_suffix(".zip")
    reloaded = PPO.load(str(migrated_path), device=device)
    round_trip = verify_migration(reloaded, checkpoint)
    if not round_trip["actions_equivalent_atol_1e-6"]:
        raise RuntimeError(f"Reloaded urban checkpoint actions differ: {round_trip}")
    report = {"source_checkpoint": str(checkpoint), "migrated_checkpoint": str(output.with_suffix(".zip")),
              "source_checkpoint_sha256": _sha256(checkpoint), "migration": migration,
              "action_equivalence": equivalence, "visual_features": 512, "navigation_features": 32,
              "source_trainable_parameters": source_parameters,
              "migrated_trainable_parameters": trainable_parameter_count(reloaded.policy),
              "added_trainable_parameters": trainable_parameter_count(reloaded.policy) - source_parameters,
              "saved_checkpoint_round_trip_action_equivalence": round_trip,
              "navigation_order": ["speed", "front_left_wheel_angle", "front_right_wheel_angle",
                                   "yaw_rate", "follow", "left", "right", "straight"],
              "telemetry_units_and_scales": {"speed": "m/s divided by 12, clipped to [-1,1]",
                  "wheel_angles": "CARLA signed road-wheel degrees divided by 55, clipped to [-1,1]",
                  "yaw_rate": "rad/s divided by 1 rad/s, clipped to [-1,1]"},
              "new_telemetry_weights_zero": True,
              "straight_command_initializes_from_follow": True,
              "cnn_capacity_changed": False,
              "weights_modified_during_equivalence_check": False}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = migrate_checkpoint(args.checkpoint, args.output, args.report, device=args.device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

