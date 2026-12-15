"""Read-only actor-gradient audit for the preserved Model D PPO checkpoint.

No model or optimizer state is written. Only the requested JSON report is saved.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "model_d/preserved/baseline_73728/runs/driving/best.zip"
INITIALIZED = ROOT / "model_d/preserved/baseline_73728/runs/driving/initialized.zip"
DATA = ROOT / "model_d/preserved/baseline_73728/runs/driving/initialization_data.npz"


def loaded(path: Path):
    return PPO.load(str(path), device="cpu")


def tensor_stats(t):
    return {"shape": list(t.shape), "finite": bool(torch.isfinite(t).all().item()),
            "l2": float(t.detach().norm().item()),
            "max_abs": float(t.detach().abs().max().item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / "results/model_d/frozen_ladder/actor_audit.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.batch_size < 2:
        ap.error("--batch-size must be at least two")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(0)

    model = loaded(CHECKPOINT)
    initial = loaded(INITIALIZED)
    policy = model.policy
    policy.set_training_mode(False)  # retains the frozen BatchNorm running statistics
    initial_state = dict(initial.policy.named_parameters())
    state = dict(policy.named_parameters())
    changed = []
    for name, value in state.items():
        if name in initial_state and value.is_floating_point():
            delta = (value.detach().cpu() - initial_state[name].detach().cpu()).abs()
            if delta.max().item() > 0:
                changed.append({"name": name, "max_abs_delta": float(delta.max()),
                                "l2_delta": float(delta.norm())})

    with np.load(DATA, allow_pickle=False) as facts:
        n = len(facts["actions"])
        # Deterministic, spread-out rows avoid a giant resident copy of the 480 MB archive.
        rows = np.linspace(0, n - 1, min(args.batch_size, n), dtype=np.int64)
        rgb = torch.from_numpy(facts["rgb"][rows]).to(torch.uint8)
        nav = torch.from_numpy(facts["nav"][rows]).float()
        actions = torch.from_numpy(facts["actions"][rows]).float()
        returns = torch.from_numpy(facts["returns"][rows]).float()

    observations = {"rgb": rgb, "navigation": nav}
    visual = policy.features_extractor.vision
    with torch.no_grad():
        old_log_prob = policy.get_distribution(observations).log_prob(actions)
        values = policy.predict_values(observations).flatten()
        with patch.object(visual, "perception", side_effect=AssertionError("Auxiliary inference invoked")):
            actor_features = policy.extract_features(observations)
            policy.get_distribution(observations)
        # Center returns by current value estimates to obtain actor advantages.
        advantages = returns - values
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    # Recompute graph for current log-probs; only actor loss is differentiated.
    distribution = policy.get_distribution(observations)
    log_prob = distribution.log_prob(actions)
    if log_prob.shape != advantages.shape:
        raise RuntimeError("Expected one actor log probability per observation")
    ratio = torch.exp(log_prob - old_log_prob)
    clip = 0.10
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    actor_loss = -torch.minimum(unclipped, clipped).mean()

    visual_params = [(name, p) for name, p in visual.named_parameters() if p.requires_grad]
    params = [p for _, p in visual_params]
    changed_names = {row["name"] for row in changed}
    historical_steps = {}
    for name, parameter in visual_params:
        step = policy.optimizer.state.get(parameter, {}).get("step")
        if step is not None:
            historical_steps[name] = int(step)
    grads = torch.autograd.grad(actor_loss, params, allow_unused=True, retain_graph=True)
    grad_rows = []
    for (name, p), grad in zip(visual_params, grads):
        grad_rows.append({"name": name, "parameter_numel": p.numel(),
                          "gradient": None if grad is None else tensor_stats(grad)})

    # Apply one actor-only Adam step in memory, then measure the change; no checkpoint save.
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.Adam(params, lr=3e-5)
    optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    optimizer.step()
    deltas = [float((p.detach() - old).norm().item()) for p, old in zip(params, before)]

    report = {
        "audit": "reconstructed clipped PPO actor-surrogate gradient on saved initialization batch",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "initialized_checkpoint": str(INITIALIZED.relative_to(ROOT)),
        "data": str(DATA.relative_to(ROOT)),
        "checkpoint_num_timesteps": int(model.num_timesteps),
        "observation_keys": sorted(observations),
        "actor_feature_batch_shape": list(actor_features.shape),
        "actor_inference_succeeded_with_perception_disabled": True,
        "historical_ppo_optimizer_steps_by_visual_tensor": historical_steps,
        "historical_visual_trunk_changed_vs_initialized_count": sum(
            "features_extractor.vision." + name in changed_names for name in historical_steps),
        "saved_samples": n,
        "batch_rows": rows.tolist(),
        "advantage_source": "saved discounted returns minus checkpoint critic value; batch-normalized",
        "old_log_probability_source": "checkpoint policy on saved actions (ratio initialized at 1)",
        "clip_range": clip,
        "actor_loss": float(actor_loss.detach()),
        "ratio_min": float(ratio.detach().min()),
        "ratio_max": float(ratio.detach().max()),
        "ratio_mean": float(ratio.detach().mean()),
        "visual_parameter_tensor_count": len(visual_params),
        "visual_tensor_gradients": grad_rows,
        "visual_tensors_with_finite_nonzero_gradient": sum(
            g is not None and g["finite"] and g["l2"] > 0 for g in (r["gradient"] for r in grad_rows)),
        "visual_tensors_without_gradient": [r["name"] for r in grad_rows if r["gradient"] is None],
        "in_memory_adam_lr": 3e-5,
        "in_memory_step_visual_tensor_delta_l2": {name: delta for (name, _), delta in zip(visual_params, deltas)},
        "in_memory_step_changed_visual_tensor_count": sum(d > 0 for d in deltas),
        "best_vs_initialized_changed_parameter_tensors": len(changed),
        "best_vs_initialized_changed_parameters": changed,
        "auxiliary_heads_in_actor_path": False,
        "auxiliary_heads_excluded": [name for name, _ in visual.named_parameters()
                                      if name.startswith(("geometry_head.", "seg_", "segmentation_logits."))],
        "all_reported_gradients_finite": all(r["gradient"] is None or r["gradient"]["finite"] for r in grad_rows),
        "weights_saved": False,
        "limitations": [
            "Initialization archive contains no PPO rollout old_log_probabilities or GAE advantages; exact historical PPO minibatch gradients cannot be reproduced.",
            "The audit reconstructs an actor-only clipped surrogate on saved initialization examples, with the current checkpoint policy as old policy.",
            "The serialized Adam step counters establish historical optimizer participation. They do not separate historical actor and critic contributions."
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("checkpoint_num_timesteps", "saved_samples",
          "visual_parameter_tensor_count", "visual_tensors_with_finite_nonzero_gradient",
          "visual_tensors_without_gradient", "in_memory_step_changed_visual_tensor_count",
          "best_vs_initialized_changed_parameter_tensors", "all_reported_gradients_finite", "weights_saved")}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
