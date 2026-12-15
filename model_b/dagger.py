"""DAgger collection and balanced, multi-action supervised updates for Model B.

Collection is deliberately tied to the Model A ``CameraDrivingEnv`` contract:
observations contain CHW uint8 ``rgb`` and five-value ``navigation`` arrays,
and actions are ``(steering, acceleration)`` floats.  This module never starts
CARLA; the caller owns the environment lifecycle.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from model_a.environment import InvalidCapture, Start
from model_b.teacher import teacher_action


CONDITIONS = ("left_recovery", "centered", "right_recovery")
STATE_BINS = ("left_recovery", "centered", "right_recovery")
POSES = {
    "left_recovery": (-0.55, 4.0),
    "centered": (0.0, 0.0),
    "right_recovery": (0.55, -4.0),
}


def route_selection_diagnostic(routes):
    """Describe available training routes; this must not filter sampling by score."""
    rows = list(routes)
    return {"count": len(rows), "route_ids": [str(r.id) for r in rows],
            "geometries": dict((g, sum(getattr(r, "geometry", None) == g for r in rows))
                               for g in ("straight", "left", "right"))}


def mirror_recovery_batch(rgb, actions, navigation, rng):
    """Mirror half a follow-command minibatch and negate steering only."""
    mirrored_rgb = np.array(rgb, copy=True)
    mirrored_actions = np.array(actions, dtype=np.float32, copy=True)
    follow_rows = np.flatnonzero(np.asarray(navigation)[:, 1] > .5)
    if not len(follow_rows):
        return mirrored_rgb, mirrored_actions, np.empty(0, dtype=np.int64)
    mirror_count = min(max(1, len(rgb) // 2), len(follow_rows))
    selected = np.asarray(rng.choice(follow_rows, mirror_count, replace=False), dtype=np.int64)
    mirrored_rgb[selected] = mirrored_rgb[selected, :, :, ::-1]
    mirrored_actions[selected, 0] *= -1.0
    return mirrored_rgb, mirrored_actions, selected


def _predict(model, observation):
    result = model.predict(observation, deterministic=True)
    action = result[0] if isinstance(result, tuple) else result
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.size != 2 or not np.isfinite(action).all():
        raise ValueError(f"Student must return two finite continuous actions, got {action!r}")
    return np.clip(action, -1., 1.)


def _recoverable(env):
    """Avoid labeling images once pose is outside useful teacher-recovery range."""
    width = max(float(getattr(env, "lane_width", 3.5)), 1.)
    return (abs(float(env.lane_offset)) < .48 * width
            and abs(float(env.heading_error)) < math.radians(75)
            and not bool(env.collision.is_set()))


def collect_dagger(env, model, output_dir, iteration, seed, routes_per_condition=24,
                   max_attempts=None, on_progress=None):
    """Run student closed-loop on fixed 44 m train starts and save one immutable shard.

    Attempts are retained in JSON even when samples are discarded. Recoverable
    prefixes survive early terminal outcomes; only infrastructure-invalid
    episodes lose pending samples. Labels are teacher actions while the recorded
    commands are student predictions. No simulator is started here.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    routes = list(env.catalog["train"]["straight"])
    if not routes:
        raise ValueError("No straight training routes available for DAgger")
    route_diag = route_selection_diagnostic(routes)
    # Stratify by route index, cycling only when the route catalog is smaller.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(iteration)]))
    selected = rng.permutation(len(routes))
    if len(selected) < routes_per_condition:
        selected = rng.choice(len(routes), routes_per_condition, replace=True)
    else:
        selected = selected[:routes_per_condition]

    rows = defaultdict(list)
    attempts, outcome_counts = [], defaultdict(int)
    attempt_id = 0
    started_all = perf_counter()
    for condition in CONDITIONS:
        offset, yaw = POSES[condition]
        for route_ordinal, route_idx in enumerate(selected):
            if max_attempts is not None and attempt_id >= max_attempts:
                break
            route = routes[int(route_idx)]
            # Mix clearly inward/outward recovery starts; include true zero-yaw
            # centered examples to anchor straight driving.
            yaw_sign = -1. if route_ordinal % 2 else 1.
            if condition == "left_recovery":
                yaw = 8.0 * yaw_sign
            elif condition == "right_recovery":
                yaw = -8.0 * yaw_sign
            else:
                yaw = 0.0 if route_ordinal % 3 == 0 else 8.0 * yaw_sign
            pending = []
            episode_start = perf_counter()
            timing_before = dict(getattr(env, "timing", {}))
            reason = "unknown"
            accepted = False
            steps = 0
            try:
                obs, _ = env.reset(options={"fixed_trip": Start(route, offset, yaw, 44.0)})
                while True:
                    # Take labels on every observation but execute only the student action.
                    if not _recoverable(env):
                        reason = "unrecoverable_pose"
                        break
                    teacher = np.asarray(teacher_action(env), dtype=np.float32).reshape(2)
                    # None is the teacher-only bootstrap; DAgger rounds execute the
                    # student's full continuous action with no teacher mixing.
                    student = teacher.copy() if model is None else _predict(model, obs)
                    measured = float(env.lane_offset) / max(float(env.lane_width), 1.)
                    state_bin = ("left_recovery" if measured < -.12 else
                                 "right_recovery" if measured > .12 else "centered")
                    pending.append((obs["rgb"], obs["navigation"], student, teacher,
                                    int(route_idx), state_bin, attempt_id, steps))
                    obs, _, terminated, truncated, info = env.step(student)
                    steps += 1
                    if terminated or truncated:
                        reason = str(info.get("outcome", "unknown"))
                        break
                accepted = reason != "invalid_capture"
            except InvalidCapture as error:
                reason = "invalid_capture"
                capture_error = str(error)
            except Exception as error:
                # Do not hide programming errors: only record simulator capture
                # failures as invalid episodes.
                raise
            elapsed = perf_counter() - episode_start
            if accepted:
                for image, nav, student, teacher, group, label, episode, step in pending:
                    rows["rgb"].append(image)
                    rows["navigation"].append(nav)
                    rows["student_action"].append(student)
                    rows["teacher_action"].append(teacher)
                    rows["route_group"].append(group)
                    rows["condition"].append(label)
                    rows["episode_id"].append(episode)
                    rows["step"].append(step)
            attempt = {"episode_id": attempt_id, "route": str(route.id),
                       "route_index": int(route_idx), "condition": condition,
                       "offset_m": offset, "yaw_deg": yaw, "goal_m": 44.0,
                       "outcome": reason, "accepted": accepted,
                       "collection_policy": "teacher_bootstrap" if model is None else "student_closed_loop",
                       "candidate_samples": len(pending),
                       "retained_samples": len(pending) if accepted else 0,
                       "steps": steps, "elapsed_seconds": elapsed,
                       "timing": {key: float(value) - float(timing_before.get(key, 0.))
                                  for key, value in getattr(env, "timing", {}).items()}}
            if reason == "invalid_capture":
                attempt["capture_error"] = capture_error
            attempts.append(attempt)
            outcome_counts[reason] += 1
            attempt_id += 1
            if on_progress is not None and attempt_id % 5 == 0:
                elapsed_all = perf_counter() - started_all
                completed_steps = sum(int(row["steps"]) for row in attempts)
                goals = int(outcome_counts.get("goal", 0))
                on_progress({"iteration": int(iteration), "attempts": int(attempt_id),
                             "steps": completed_steps, "seconds": float(elapsed_all),
                             "decision_fps": float(completed_steps / max(elapsed_all, 1e-9)),
                             "outcomes": dict(outcome_counts), "goals": goals,
                             "completion_rate": float(goals / attempt_id),
                             "retained_samples": int(len(rows["navigation"]))})
        if max_attempts is not None and attempt_id >= max_attempts:
            break

    shard = output / f"dagger_iter_{int(iteration):03d}.npz"
    arrays = {
        "rgb": np.asarray(rows["rgb"], dtype=np.uint8),
        "navigation": np.asarray(rows["navigation"], dtype=np.float32).reshape(-1, 5),
        "student_action": np.asarray(rows["student_action"], dtype=np.float32).reshape(-1, 2),
        "teacher_action": np.asarray(rows["teacher_action"], dtype=np.float32).reshape(-1, 2),
        "route_group": np.asarray(rows["route_group"], dtype=np.int32),
        "condition": np.asarray(rows["condition"], dtype="U20"),
        "episode_id": np.asarray(rows["episode_id"], dtype=np.int32),
        "step": np.asarray(rows["step"], dtype=np.int32),
    }
    temp_shard = shard.with_name(shard.stem + ".tmp.npz")
    np.savez_compressed(temp_shard, **arrays)
    temp_shard.replace(shard)
    manifest = {"iteration": int(iteration), "seed": int(seed), "dataset": shard.name,
                "samples": len(arrays["navigation"]), "attempts": attempts,
                "outcomes": dict(outcome_counts), "route_selection": route_diag,
                "total_seconds": perf_counter() - started_all,
                "condition_counts": {name: int(np.sum(arrays["condition"] == name))
                                     for name in STATE_BINS}}
    manifest_path = output / f"dagger_iter_{int(iteration):03d}.json"
    temp_manifest = manifest_path.with_suffix(".tmp.json")
    temp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp_manifest.replace(manifest_path)
    return manifest


class BalancedDataset:
    """Retain and combine all shards; draw equal numbers from each available condition."""
    def __init__(self, shards, seed=0):
        paths = sorted(Path(p) for p in shards)
        if not paths:
            raise ValueError("At least one DAgger NPZ shard is required")
        fields = defaultdict(list)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                for key in ("rgb", "navigation", "teacher_action", "route_group", "condition"):
                    if key not in data:
                        raise ValueError(f"{path} lacks required field {key}")
                    fields[key].append(data[key])
        self.rgb = np.concatenate(fields["rgb"])
        self.navigation = np.concatenate(fields["navigation"])
        self.action = np.concatenate(fields["teacher_action"])
        self.route_group = np.concatenate(fields["route_group"])
        self.condition = np.concatenate(fields["condition"]).astype("U20")
        self.rng = np.random.default_rng(seed)
        self.shards = [str(p) for p in paths]
        if not (len(self.rgb) == len(self.navigation) == len(self.action) == len(self.condition)):
            raise ValueError("DAgger shard arrays have inconsistent lengths")
        self.buckets = {name: np.flatnonzero(self.condition == name) for name in CONDITIONS}
        self.available = [name for name, rows in self.buckets.items() if len(rows)]
        if not self.available:
            raise ValueError("No balanced condition samples in DAgger shards")

    def sample(self, batch_size):
        return self.sample_from(np.arange(len(self.condition)), batch_size)

    def sample_from(self, eligible, batch_size):
        eligible = np.asarray(eligible, dtype=np.int64)
        per, extra = divmod(int(batch_size), len(self.available))
        pieces = []
        for i, name in enumerate(self.available):
            count = per + (i < extra)
            bucket = np.intersect1d(self.buckets[name], eligible, assume_unique=True)
            if len(bucket):
                pieces.extend(self.rng.choice(bucket, count, replace=len(bucket) < count))
        if not pieces:
            raise ValueError("No eligible rows for balanced sampling")
        rows = self.rng.permutation(np.asarray(pieces, dtype=np.int64))
        return rows


class SupervisedTrainer:
    """MSE supervision for both continuous action dimensions on an SB3 policy."""
    def __init__(self, model, dataset, seed=0, learning_rate=8e-5, mirror_recovery=False):
        self.model = model
        self.policy = model.policy
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self.mirror_recovery = bool(mirror_recovery)
        self.mirrored_samples = 0
        groups = np.unique(dataset.route_group)
        if len(groups) < 2:
            raise ValueError("Supervised validation requires two or more route groups")
        # Keep route holdout stable across DAgger rounds, so scores are comparable.
        groups = sorted(groups.tolist(), key=lambda group: hashlib.sha256(
            f"{int(seed)}:{group}".encode("utf-8")).hexdigest())
        validation_groups = groups[:max(1, len(groups) // 5)]
        self.training = np.flatnonzero(~np.isin(dataset.route_group, validation_groups))
        self.validation = np.flatnonzero(np.isin(dataset.route_group, validation_groups))
        if not len(self.training) or not len(self.validation):
            raise ValueError("Unable to split route groups into training and validation")
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)

    def _predict(self, rows, rgb=None):
        obs = {"rgb": torch.as_tensor(self.dataset.rgb[rows] if rgb is None else rgb,
                                       device=self.policy.device),
               "navigation": torch.as_tensor(self.dataset.navigation[rows], device=self.policy.device)}
        return self.policy.get_distribution(obs).distribution.mean

    def _loss(self, rows, training=False):
        target_rows = np.array(self.dataset.action[rows], copy=True)
        rgb_rows = None
        if training and self.mirror_recovery:
            nav_rows = self.dataset.navigation[rows]
            rgb_rows, target_rows, mirrored = mirror_recovery_batch(
                self.dataset.rgb[rows], target_rows, nav_rows, self.rng)
            self.mirrored_samples += int(len(mirrored))
        target = torch.as_tensor(target_rows, device=self.policy.device)
        prediction = self._predict(rows, rgb=rgb_rows)
        # Steering labels have a much smaller numeric range than acceleration.
        # Scale each channel to comparable practical units, then weight steering
        # twice so recovery corrections remain visible to the shared trunk.
        steering = F.mse_loss(prediction[:, 0] / .10, target[:, 0] / .10)
        acceleration = F.mse_loss(prediction[:, 1] / .25, target[:, 1] / .25)
        return (2. * steering + acceleration) / 3.

    def _metrics(self, rows):
        with torch.no_grad():
            prediction = torch.cat([self._predict(rows[i:i + 128])
                                    for i in range(0, len(rows), 128)])[:, :2]
            target = torch.as_tensor(self.dataset.action[rows], device=self.policy.device)
            steering_mse = F.mse_loss(prediction[:, 0], target[:, 0]).item()
            acceleration_mse = F.mse_loss(prediction[:, 1], target[:, 1]).item()
            return {"weighted_action_loss": (2 * steering_mse / .10 ** 2 + acceleration_mse / .25 ** 2) / 3,
                    "steering_mse": steering_mse, "acceleration_mse": acceleration_mse,
                    "active_steering_sign_accuracy": self._sign_accuracy(prediction[:, 0], target[:, 0])}

    @staticmethod
    def _sign_accuracy(prediction, target):
        active = target.abs() >= .015
        if not bool(active.any()):
            return None
        return float((prediction[active].sign() == target[active].sign()).float().mean().item())

    def fit(self, epochs=10, batch_size=128):
        before = self._metrics(self.validation)
        best_loss, best_state = before["weighted_action_loss"], deepcopy(self.policy.state_dict())
        history = []
        for _ in range(int(epochs)):
            for _ in range(max(1, math.ceil(len(self.training) / batch_size))):
                batch = self.dataset.sample_from(self.training, batch_size)
                loss = self._loss(batch, training=True)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.optimizer.step()
            score = self._metrics(self.validation)
            val = score["weighted_action_loss"]
            history.append(score)
            if val < best_loss:
                best_loss, best_state = val, deepcopy(self.policy.state_dict())
        self.policy.load_state_dict(best_state)
        after = self._metrics(self.validation)
        return {"validation_before": before, "validation_after": after,
                "training_samples": len(self.training), "validation_samples": len(self.validation),
                "history": history, "action_dimensions": ["steering", "acceleration"],
                "shards": self.dataset.shards, "mirror_recovery": self.mirror_recovery,
                "mirrored_training_samples": int(self.mirrored_samples)}


def fit_supervised(model, shards, seed, mirror_recovery=False):
    """Load retained DAgger shards, fit both actions, and return finite JSON data."""
    started = perf_counter()
    dataset = BalancedDataset(shards, seed=seed)
    result = SupervisedTrainer(model, dataset, seed=seed,
                               mirror_recovery=mirror_recovery).fit()
    result.update({"samples": int(len(dataset.condition)),
                   "mirror_recovery": bool(mirror_recovery),
                   "condition_counts": {name: int(len(dataset.buckets[name]))
                                        for name in CONDITIONS},
                   "elapsed_seconds": float(perf_counter() - started)})
    # Catch accidental tensors, NumPy scalars, NaN, or infinity before callers
    # write a study manifest.
    clean = json.loads(json.dumps(result, allow_nan=False))
    return clean
