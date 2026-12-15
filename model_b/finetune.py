"""Conservative PPO behind the verified supervised gate."""

from collections import Counter
import shutil
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.nn import functional as F

from model_a.__main__ import RolloutLog, checkpoint, digest, record, save_json
from model_a.environment import InvalidCapture
from model_a.evaluation import checkpoint_rank
from model_a.policy import actor_gradient_check

from .dagger import BalancedDataset
from .sim import open_sim
from .protocol import rgb_dependence_gate
from .study import event, passes, read, score
from .teacher import recovery_starts


def value_prediction(policy, rgb, nav):
    return policy.predict_values({"rgb": torch.as_tensor(rgb, device=policy.device),
                                  "navigation": torch.as_tensor(nav, device=policy.device)}).flatten()


def explained(actual, predicted):
    variance = np.var(actual)
    return float(1. - np.var(actual - predicted) / variance) if variance > 1e-9 else None


def calibrate_critic(env, model):
    """Compare a fresh value head with Monte Carlo returns on student trajectories."""
    policy = model.policy
    starts = list(recovery_starts(env.catalog, "train"))
    episodes = []
    begin = perf_counter()
    for start in starts[::2]:
        rgb, nav, rewards = [], [], []
        obs, _ = env.reset(options={"fixed_trip": start})
        while True:
            rgb.append(obs["rgb"])
            nav.append(obs["navigation"])
            action = model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
        returns = np.empty(len(rewards), dtype=np.float32)
        value = 0.
        for i in reversed(range(len(rewards))):
            value = rewards[i] + model.gamma * value
            returns[i] = value
        episodes.append((np.asarray(rgb), np.asarray(nav), returns))
    held_out = episodes[::4]
    train = [episode for index, episode in enumerate(episodes) if index % 4]
    check_rgb, check_nav, actual = [np.concatenate(values) for values in zip(*held_out)]
    rgb, nav, target = [np.concatenate(values) for values in zip(*train)]
    with torch.no_grad():
        before = value_prediction(policy, check_rgb, check_nav).cpu().numpy()
    parameters = list(policy.value_net.parameters()) + list(policy.mlp_extractor.value_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    rng = np.random.default_rng(model.seed)
    for _ in range(20):
        for rows in np.array_split(rng.permutation(len(target)), max(1, len(target) // 64)):
            prediction = value_prediction(policy, rgb[rows], nav[rows])
            loss = F.mse_loss(prediction, torch.as_tensor(target[rows], device=policy.device))
            policy.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        after = value_prediction(policy, check_rgb, check_nav).cpu().numpy()
    return {"episodes": len(episodes), "decisions": len(target) + len(actual),
            "explained_variance_before": explained(actual, before),
            "explained_variance_after": explained(actual, after),
            "mse_before": float(np.mean((actual - before) ** 2)),
            "mse_after": float(np.mean((actual - after) ** 2)), "seconds": perf_counter() - begin}


def preserve(model, teacher, data):
    """Anchor both actor means on the aggregated states with the PPO optimizer."""
    policy = model.policy
    values = []
    for _ in range(4):
        rows = data.sample(128)
        obs = {"rgb": torch.as_tensor(data.rgb[rows], device=policy.device),
               "navigation": torch.as_tensor(data.navigation[rows], device=policy.device)}
        with torch.no_grad():
            reference = teacher.policy.get_distribution(obs).distribution.mean
        means = policy.get_distribution(obs).distribution.mean
        error = means - reference
        loss = 64. * error[:, 0].square().mean() + error[:, 1].square().mean()
        policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), .3)
        policy.optimizer.step()
        values.append(loss.item())
    return float(np.mean(values))


def fine_tune(args, state, output):
    supervised = output / "supervised_best.zip"
    if digest(supervised) != state["qualification"]["sha256"]:
        raise RuntimeError("Supervised checkpoint has changed since qualification")
    if "ppo" in state and state["ppo"].get("stop_reason"):
        return
    data = BalancedDataset(output.glob("dagger_iter_*.npz"), args.seed)
    state["ppo"] = state.get("ppo", {"steps": 0, "stale": 0, "regressions": 0,
                                    "best_rank": state["best"]["rank"]})
    progress = state["ppo"]
    with open_sim(output, port=args.port, monitor=args.monitor) as (env, vector):
        reference = PPO.load(supervised, device=args.device)
        committed = output / f"ppo_step_{progress['steps']:08d}.zip"
        if committed.exists():
            model = PPO.load(committed, env=vector, device=args.device)
        else:
            model = PPO.load(supervised, env=vector, device=args.device, learning_rate=5e-5,
                             n_epochs=2, target_kl=.012, clip_range=.10)
            model.policy.optimizer.state.clear()
            model.policy.log_std.data.copy_(model.policy.log_std.new_tensor([-3.7, -3.1]))
            diagnostic = calibrate_critic(env, model)
            save_json(output / "critic_calibration.json", diagnostic)
            checkpoint(model, committed)
            event(output, "critic_calibration", phase="ppo", **diagnostic)
        while progress["steps"] < 32768:
            if (output / "STOP").exists():
                state["status"] = "paused"
                save_json(output / "status.json", state)
                return
            start = perf_counter()
            callback = RolloutLog()
            try:
                model.learn(1024, callback=callback, reset_num_timesteps=False)
            except InvalidCapture:
                model._last_obs = None
                model.num_timesteps = progress["steps"]
                callback = RolloutLog()
                model.learn(1024, callback=callback, reset_num_timesteps=False)
            anchor = preserve(model, reference, data)
            elapsed = perf_counter() - start
            steps = progress["steps"] + 1024
            log = model.logger.name_to_value
            metrics = {key: float(log["train/" + key]) for key in ("value_loss", "explained_variance", "approx_kl")
                       if np.isfinite(log.get("train/" + key, np.nan))}
            completion = callback.outcomes["goal"] / sum(callback.outcomes.values()) if callback.outcomes else None
            event(output, "rollout", phase="ppo", steps=steps, seconds=elapsed, fps=1024 / elapsed,
                  reward=float(np.mean(callback.rewards)), completion=completion,
                  outcomes=dict(callback.outcomes), anchor_loss=anchor,
                  value_loss=metrics.get("value_loss"), explained_variance=metrics.get("explained_variance"),
                  kl=metrics.get("approx_kl"))
            # A checkpoint is committed only after its scheduled evaluation is complete.
            if steps % 4096 == 0:
                dev = score(env, model, output, f"ppo_{steps:08d}_dev")
                fixed = score(env, model, output, f"ppo_{steps:08d}_fixed", fixed=True)
                model._last_obs = None
                rank = checkpoint_rank(dev["summary"], "straights")
                vision = rgb_dependence_gate(dev["rows"], fixed["rows"], min_action_delta=.02,
                                             min_responsive_fraction=.50)
                gradients = actor_gradient_check(model.policy)
                record(output / "ppo_diagnostics.jsonl", {"steps": steps, "cnn_actor_gradients": gradients,
                                                           "rank": rank, "visual_dependence": vision, **metrics})
                if passes(dev) and vision["passed"]:
                    progress["regressions"] = 0
                    previous_rank = tuple(progress["best_rank"])
                    if rank >= tuple(progress["best_rank"]):
                        checkpoint(model, output / "ppo_best.zip")
                        progress["best_rank"] = list(rank)
                        progress["best_step"] = steps
                    improved = (rank[:4] > previous_rank[:4]
                                or (rank[:4] == previous_rank[:4] and rank[4] >= previous_rank[4] + .05))
                    progress["stale"] = 0 if improved else progress["stale"] + 1
                else:
                    progress["regressions"] += 1
                if progress["regressions"] >= 2:
                    progress["stop_reason"] = "supervised_gate_regression"
                elif progress["stale"] >= 4:
                    progress["stop_reason"] = "development_plateau"
            progress["steps"] = steps
            committed = output / f"ppo_step_{steps:08d}.zip"
            checkpoint(model, committed)
            checkpoint(model, output / "current.zip")
            save_json(output / "status.json", state)
            if progress.get("stop_reason"):
                break
        progress.setdefault("stop_reason", "budget")
    selected = output / "ppo_best.zip"
    if not selected.exists():
        selected = supervised
    shutil.copyfile(selected, output / "current.zip")
    progress["selected"] = selected.name
    state["status"] = "completed"
    save_json(output / "status.json", state)
