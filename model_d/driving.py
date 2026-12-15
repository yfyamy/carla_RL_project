"""Gated perception transfer, conservative PPO, and five-station scoring."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from model_a.__main__ import RolloutLog, checkpoint, digest, record, save_json
from model_a.environment import InvalidCapture
from model_a.evaluation import evaluate, fixed_starts
from model_b.teacher import recovery_starts, teacher_action
from .benchmark import FINAL_TOWN, RESERVATION, start_manifest
from .driving_env import driving_session
from .network import DrivingFeatures, trainable_parameter_count


ROLLOUT = 512
EVAL_INTERVAL = 8192


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(output, event, **data):
    row = {"event": event, **data}
    record(output / "events.jsonl", row)
    print(json.dumps(row, allow_nan=False), flush=True)


class StableVisualPolicy(MultiInputActorCriticPolicy):
    def set_training_mode(self, mode):
        super().set_training_mode(mode)
        # Preserve the calibrated running statistics while updating every visual weight.
        for module in self.features_extractor.vision.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


class ScorePolicy:
    def __init__(self, policy, fixed):
        self.policy = policy
        self.fixed = fixed

    def predict(self, obs, deterministic=True):
        if self.fixed:
            obs = {**obs, "rgb": np.tile(obs["rgb"][-3:], (3, 1, 1))}
        return self.policy.predict(obs, deterministic=deterministic)


def score(env, model, output, name, *, split="dev", fixed=False):
    path = output / f"{name}.json"
    if path.exists():
        return read(path)
    trace = output / f"{name}.trace.jsonl"
    if trace.exists():
        trace.replace(trace.with_suffix(".interrupted"))
    starts = fixed_starts(env.catalog, split, "straights")
    report = evaluate(env, ScorePolicy(model, fixed), starts, trace, fixed_image=fixed)
    rows = report["rows"]
    outcomes = Counter(row["outcome"] for row in rows)
    by_side = {key: dict(Counter(row["outcome"] for row in rows if test(row["offset_m"])))
               for key, test in (("centered", lambda x: x == 0), ("left", lambda x: x < 0),
                                 ("right", lambda x: x > 0))}
    row = report["summary"]["straight"]
    checkpoints = sum(row.get("checkpoints", 0) for row in rows) / len(rows)
    report.update(checkpoints_mean=checkpoints, strata=by_side, town=env.map.name, split=split,
                  fractions=[.2, .4, .6, .8, 1.])
    save_json(path, report)
    emit(output, "evaluation", phase=name, seconds=report["seconds"], checkpoint_score=checkpoints,
         completion=row["completion"], progress=row["mean_progress_fraction"], outcomes=dict(outcomes))
    return report


def qualify(args):
    validation = read(args.validation)
    if validation.get("qualified") is not True or validation.get("checkpoint_sha256") != digest(args.perception):
        raise RuntimeError("PPO requires a passing perception validation for the exact input checkpoint")
    return validation


def collect_initialization(env):
    images, nav, actions, returns, groups = [], [], [], [], []
    begins = perf_counter()
    starts = list(recovery_starts(env.catalog, "train"))
    for group, start in enumerate(starts):
        obs, _ = env.reset(options={"fixed_trip": start})
        env.training_reward = True
        rewards = []
        while True:
            action = teacher_action(env)
            images.append(obs["rgb"])
            nav.append(obs["navigation"])
            actions.append(action)
            groups.append(group)
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
        discounted = 0.
        values = []
        for reward in reversed(rewards):
            discounted = reward + .99 * discounted
            values.append(discounted)
        returns.extend(reversed(values))
    return (np.asarray(images), np.asarray(nav), np.asarray(actions), np.asarray(returns, dtype=np.float32),
            np.asarray(groups), perf_counter() - begins)


def variance(actual, predicted):
    spread = float(np.var(actual))
    return float(1. - np.var(actual - predicted) / spread) if spread > 1e-12 else None


def initialize_policy(env, model, output, seed):
    dataset = output / "initialization_data.npz"
    if not dataset.exists():
        rgb, nav, actions, returns, groups, collection_seconds = collect_initialization(env)
        pending = dataset.with_suffix(".pending.npz")
        np.savez_compressed(pending, rgb=rgb, nav=nav, actions=actions, returns=returns, groups=groups,
                            collection_seconds=collection_seconds)
        pending.replace(dataset)
    with np.load(dataset, allow_pickle=False) as facts:
        rgb, nav, actions, returns, groups = (facts[k] for k in ("rgb", "nav", "actions", "returns", "groups"))
        collection_seconds = float(facts["collection_seconds"])
    policy = model.policy
    policy.set_training_mode(False)
    begins = perf_counter()
    with torch.no_grad():
        vision = torch.cat([policy.features_extractor.vision(
            torch.as_tensor(rgb[i:i + 24], device=policy.device).float() / 255.)
            for i in range(0, len(rgb), 24)])
    telemetry = torch.as_tensor(nav, device=policy.device)
    targets = torch.as_tensor(actions, device=policy.device)
    values = torch.as_tensor(returns, device=policy.device)
    holdout = groups % 4 == 0
    train = np.flatnonzero(~holdout)
    validation = np.flatnonzero(holdout)
    optimizer = torch.optim.Adam(list(policy.features_extractor.navigation.parameters())
                                 + list(policy.mlp_extractor.parameters())
                                 + list(policy.action_net.parameters()) + list(policy.value_net.parameters()),
                                 lr=4e-4)

    def predict(rows):
        features = torch.cat((vision[rows], policy.features_extractor.navigation(telemetry[rows])), dim=1)
        pi, vf = policy.mlp_extractor(features)
        return policy.action_net(pi), policy.value_net(vf).flatten()

    with torch.no_grad():
        before_action, before_value = predict(validation)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        for rows in np.array_split(rng.permutation(train), max(1, len(train) // 64)):
            action, value = predict(rows)
            error = action - targets[rows]
            loss = 16. * error[:, 0].square().mean() + error[:, 1].square().mean()
            loss += .15 * F.smooth_l1_loss(value, values[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        after_action, after_value = predict(validation)
    save_json(output / "initialization.json", {
        "samples": len(rgb), "teacher_collection_seconds": collection_seconds,
        "fit_seconds": perf_counter() - begins,
        "validation_action_mse_before": float(F.mse_loss(before_action, targets[validation])),
        "validation_action_mse_after": float(F.mse_loss(after_action, targets[validation])),
        "critic_explained_variance_before": variance(returns[validation], before_value.cpu().numpy()),
        "critic_explained_variance_after": variance(returns[validation], after_value.cpu().numpy()),
    })


def ranking(report):
    row = report["summary"]["straight"]
    safety = sum(row["outcomes"].get(reason, 0) for reason in ("collision", "off_road", "lane_departure"))
    return (report["checkpoints_mean"], row["goals"], -safety, row["mean_progress_fraction"] or 0.)


def paired(live, fixed):
    identity = lambda row: (row["route"], row["offset_m"], row["yaw_deg"])
    keys = [identity(row) for row in live["rows"]]
    if keys != [identity(row) for row in fixed["rows"]]:
        raise ValueError("Live and fixed evaluations scored different starts")
    valid = [(a, b) for a, b in zip(live["rows"], fixed["rows"])
             if "invalid" not in (a["outcome"], b["outcome"])]
    return {"valid_pairs": len(valid), "live_mean_checkpoints": live["checkpoints_mean"],
            "fixed_mean_checkpoints": fixed["checkpoints_mean"],
            "live_only_goal": sum(a["outcome"] == "goal" and b["outcome"] != "goal" for a, b in valid),
            "fixed_only_goal": sum(b["outcome"] == "goal" and a["outcome"] != "goal" for a, b in valid)}


def train(args):
    qualify(args)
    output = args.output
    status_path = output / "status.json"
    source = digest(args.perception)
    dataset_hash = digest(args.dataset / "manifest.json")
    state = read(status_path) if status_path.exists() else {"steps": 0, "best_rank": None, "stale": 0}
    if state.get("perception_sha256", source) != source:
        raise ValueError("Perception checkpoint differs from the original training run")
    if state.get("seed", args.seed) != args.seed:
        raise ValueError("Use the original seed when resuming a driving study")
    if state.get("dataset_manifest_sha256", dataset_hash) != dataset_hash:
        raise ValueError("Corpus manifest differs from the original driving study")
    if state.get("status") == "plateau":
        return
    state.update(perception_sha256=source, dataset_manifest_sha256=dataset_hash, seed=args.seed, status="running")
    save_json(status_path, state)
    with driving_session(output, args.port, monitor=args.monitor) as (env, vector):
        if state["steps"] or (output / "initialized.zip").exists():
            source_path = output / (f"step_{state['steps']:09d}.zip" if state["steps"] else "initialized.zip")
            model = PPO.load(source_path, env=vector, device=args.device)
        else:
            model = PPO(StableVisualPolicy, vector, seed=args.seed, device=args.device, n_steps=ROLLOUT, batch_size=32,
                        n_epochs=3, learning_rate=3e-5, clip_range=.10, target_kl=.012, gamma=.99,
                        max_grad_norm=.35, ent_coef=.0001, vf_coef=.5,
                        policy_kwargs={"features_extractor_class": DrivingFeatures, "normalize_images": True,
                                       "net_arch": {"pi": [256, 128], "vf": [256, 128]},
                                       "ortho_init": False, "log_std_init": -3.2})
            payload = torch.load(args.perception, map_location=args.device, weights_only=True)
            model.policy.features_extractor.vision.load_state_dict(payload["model"], strict=True)
            initialize_policy(env, model, output, args.seed)
            checkpoint(model, output / "initialized.zip")
        state["policy_parameters"] = trainable_parameter_count(model.policy)
        if state["best_rank"] is None:
            initial = score(env, model, output, "initial_live")
            initial_fixed = score(env, model, output, "initial_fixed", fixed=True)
            save_json(output / "initial_pair.json", paired(initial, initial_fixed))
            if initial["summary"]["straight"]["valid"] == 24:
                state["best_rank"] = list(ranking(initial))
                state["plateau_reference"] = initial["checkpoints_mean"]
                checkpoint(model, output / "best.zip")
            save_json(status_path, state)
        aux = road_anchor(args.dataset, model, args.seed)
        while state["steps"] < args.steps:
            if (output / "STOP").exists():
                state["status"] = "paused"
                break
            started = perf_counter()
            for attempt in range(3):
                callback = RolloutLog()
                try:
                    model.learn(ROLLOUT, callback=callback, reset_num_timesteps=False)
                except InvalidCapture as error:
                    model.num_timesteps = state["steps"]
                    model._last_obs = None
                    emit(output, "discarded_rollout", phase="ppo", steps=state["steps"], error=str(error))
                    if attempt == 2:
                        raise
                else:
                    break
            aux_loss = next(aux)
            steps = state["steps"] + ROLLOUT
            seconds = perf_counter() - started
            log = model.logger.name_to_value
            metrics = {name: float(log[f"train/{name}"]) for name in ("value_loss", "explained_variance", "approx_kl")
                       if np.isfinite(log.get(f"train/{name}", np.nan))}
            emit(output, "rollout", phase="ppo", steps=steps, seconds=seconds, fps=ROLLOUT / seconds,
                 reward=float(np.mean(callback.rewards)), outcomes=dict(callback.outcomes), aux_loss=aux_loss, **metrics)
            if steps % EVAL_INTERVAL == 0:
                live = score(env, model, output, f"dev_{steps:09d}_live")
                fixed = score(env, model, output, f"dev_{steps:09d}_fixed", fixed=True)
                save_json(output / f"pair_{steps:09d}.json", paired(live, fixed))
                model._last_obs = None
                if live["summary"]["straight"]["valid"] == 24:
                    rank = ranking(live)
                    if state["best_rank"] is None or rank > tuple(state["best_rank"]):
                        state.update(best_rank=list(rank), best_step=steps)
                        checkpoint(model, output / "best.zip")
                    if rank[0] >= state.get("plateau_reference", -1.) + .10:
                        state.update(stale=0, plateau_reference=rank[0])
                    else:
                        state["stale"] += 1
                if state["stale"] >= 6 and steps >= 65536:
                    state["status"] = "plateau"
                    state["stop_reason"] = "no_meaningful_checkpoint_gain"
                elif (steps >= 3 * EVAL_INTERVAL and state["stale"] >= 3
                      and state["best_rank"] is not None and state["best_rank"][3] < .05):
                    state.update(status="plateau", stop_reason="no_meaningful_movement")
            new_path = output / f"step_{steps:09d}.zip"
            checkpoint(model, new_path)
            checkpoint(model, output / "current.zip")
            state["steps"] = steps
            save_json(status_path, state)
            # Only the committed resume file and the periodic milestone files are required.
            previous = output / f"step_{steps - ROLLOUT:09d}.zip"
            if (steps - ROLLOUT) % EVAL_INTERVAL and previous.exists():
                previous.unlink()
            if state["status"] == "plateau":
                break
        if state["status"] == "running":
            state["status"] = "budget"
        save_json(status_path, state)


def road_anchor(dataset, model, seed, *, resume=None, save_state=None, balance_recovery=False):
    """Maintain road perception on a bounded replay sample across all train shards."""
    from .perception import GEOMETRY_SCALE, mirror_recovery, recovery_geometry_loss

    rng = np.random.default_rng(seed)
    policy = model.policy
    encoder = policy.features_extractor.vision
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-5)
    scales = torch.as_tensor(GEOMETRY_SCALE, dtype=torch.float32, device=policy.device)
    images, geometry_labels, mask_labels = [], [], []
    train_shards = []
    for path in sorted(dataset.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            eligible = [i for i, item in enumerate(shard["records_json"])
                        if json.loads(str(item))["split"] == "train"]
            if eligible:
                train_shards.append((path, eligible))
    if train_shards:
        choice = np.linspace(0, len(train_shards)-1, min(48, len(train_shards)), dtype=int)
        for i in choice:
            path, eligible = train_shards[i]
            rows = rng.choice(eligible, min(16, len(eligible)), replace=False)
            with np.load(path, allow_pickle=False) as shard:
                images.append(shard["rgb"][rows])
                geometry_labels.append(shard["geometry"][rows])
                mask_labels.append(shard["segmentation"][rows, -1])
    if not images:
        raise ValueError("No training shards for the auxiliary road objective")
    images, geometry_labels, mask_labels = map(np.concatenate, (images, geometry_labels, mask_labels))
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["rng"]
    while True:
        rows = rng.choice(len(images), min(12, len(images)), replace=False)
        rgb = torch.as_tensor(images[rows], device=policy.device).permute(0, 1, 4, 2, 3) / 255.
        actual = torch.as_tensor(geometry_labels[rows], device=policy.device)
        masks = torch.as_tensor(mask_labels[rows], device=policy.device, dtype=torch.float32)
        if balance_recovery:
            mirror = rng.choice(len(rows), len(rows)//2, replace=False)
            mirror_recovery(rgb, actual, masks, mirror)
        policy.set_training_mode(True)
        geometry, logits = encoder.perception(rgb)
        error = (geometry - actual) / scales
        loss = (recovery_geometry_loss(error, actual) if balance_recovery
                else F.smooth_l1_loss(error, torch.zeros_like(error)))
        loss += .25 * F.binary_cross_entropy_with_logits(logits, masks)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), .35)
        optimizer.step()
        if save_state is not None:
            save_state.update(optimizer=optimizer.state_dict(), rng=rng.bit_generator.state)
        yield float(loss.detach().cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--perception", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=131072, help="Extend this allocation when development still improves")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=28330)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--fixed-image", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        if not all((args.perception, args.validation, args.dataset)) or args.steps <= 0 or args.steps % ROLLOUT:
            parser.error("Training requires perception, validation, dataset and a budget divisible by 512")
        train(args)
    else:
        if not args.checkpoint:
            parser.error("Evaluation requires a checkpoint")
        with driving_session(args.output, args.port, FINAL_TOWN if args.final else "Town03_Opt",
                             monitor=args.monitor) as (env, vector):
            if args.final:
                planned = read(RESERVATION)
                if start_manifest(env.catalog) != planned["starts"]:
                    raise RuntimeError("Live map differs from the frozen fresh-road reservation")
                save_json(args.output / "reservation_check.json",
                          {"matched": True, "reservation_sha256": digest(RESERVATION)})
            model = PPO.load(args.checkpoint, env=vector, device=args.device)
            score(env, model, args.output, "evaluation", split="test" if args.final else "dev",
                  fixed=args.fixed_image)


if __name__ == "__main__":
    main()
