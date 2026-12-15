"""Audit Urban inference and the PPO actor gradient on recorded Urban inputs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from model_d.phase2_curriculum import sha256, write_atomic
from .scurve import DEFAULT_DATA
from .protected_ppo import ProtectedPPO


def audit(checkpoint, directory):
    digest = sha256(checkpoint)
    model = ProtectedPPO.load(checkpoint, device="cpu")
    policy = model.policy
    policy.set_training_mode(False)
    data = sorted(directory.glob("*_train_*.npz"))
    if len(data) < 4:
        raise ValueError("The audit requires at least four recorded Urban road episodes")
    sample = {key: [] for key in ("rgb", "navigation", "actions")}
    chosen = np.linspace(0, len(data) - 1, 4, dtype=int)
    for index in chosen:
        with np.load(data[index], allow_pickle=False) as trajectory:
            rows = np.linspace(0, len(trajectory["actions"]) - 1, 4, dtype=int)
            for name in sample:
                sample[name].append(trajectory[name][rows])
    tensors = {name: torch.from_numpy(np.concatenate(value)) for name, value in sample.items()}
    actions = tensors.pop("actions")
    vision = policy.features_extractor.vision
    with torch.no_grad(), patch.object(vision, "perception", side_effect=AssertionError("Auxiliary inference invoked")):
        old = policy.get_distribution(tensors).log_prob(actions)
        feature_shape = list(policy.extract_features(tensors).shape)
    log_prob = policy.get_distribution(tensors).log_prob(actions)
    # Gradient-path diagnostic. Use a signed probe advantage, without pretending
    # to reconstruct the historical PPO rollout/optimizer step.
    advantage = torch.linspace(-1., 1., len(actions))
    ratio = (log_prob - old).exp()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(.9, 1.1) * advantage).mean()
    named = list(vision.named_parameters())
    gradients = torch.autograd.grad(loss, [value for _, value in named], allow_unused=True)
    by_tensor = {name: None if grad is None else {"finite": bool(torch.isfinite(grad).all()),
                 "norm": float(grad.norm())} for (name, _), grad in zip(named, gradients)}
    positive = sum(row is not None and row["finite"] and row["norm"] > 0 for row in by_tensor.values())
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": digest, "checkpoint_unchanged": sha256(checkpoint) == digest,
            "input_keys": sorted(tensors), "navigation_shape": list(tensors["navigation"].shape),
            "fused_feature_shape": feature_shape, "samples": len(actions),
            "finite_nonzero_visual_tensor_gradients": positive, "gradient_by_tensor": by_tensor,
            "actor_inference_succeeded_with_auxiliary_disabled": True,
            "advantage": "deterministic signed probe on recorded observations; no training update"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/model_d_urban/actor_audit.json"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.checkpoint, args.data)
    write_atomic(args.output, result)
    print(result["finite_nonzero_visual_tensor_gradients"], "visual tensors with finite nonzero actor gradients")
