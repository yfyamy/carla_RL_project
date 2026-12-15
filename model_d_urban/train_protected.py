"""Protected PPO continuation for Model D Urban's reserved S-curve stage.

This runner is gated on an explicit failed supervised-stage report. It writes
only to its continuation directory and never uses held-out final-test routes
to choose a checkpoint.
"""
from __future__ import annotations

import argparse
from itertools import chain, zip_longest
import json
import math
from pathlib import Path
from types import SimpleNamespace

import carla
import numpy as np
import torch
from torch.nn import functional as F

from model_a.environment import Start
from model_a.evaluation import evaluate as evaluate_starts
from model_a.__main__ import TrainingWorkers
from model_a.routes import build_catalog
from model_a.runtime import server
from model_d.continuation import MAPS
from model_d.perception import GEOMETRY_SCALE
from model_d.phase2_curriculum import canonical_paths, read, sha256, write_atomic

from .environment import UrbanEnv
from .policy import DEFAULT_OUTPUT as MIGRATED_CHECKPOINT
from .protected_ppo import ProtectedPPO, pretrain_critic
from .routes import training_starts
from .scurve import Demonstrations, POSES, spread_routes


DEFAULT_PLAN = Path("results/model_d_urban/scurve/town02_qualified_plan.json")
DEFAULT_DEMOS = Path("results/model_d_urban/scurve/demonstrations")
DEFAULT_OUTPUT = Path("results/model_d_urban/continuations/scurve_protected")
DEFAULT_TOWN = "Town02_Opt"
GAMMA = .99
ROLLOUT_STEPS = 512
EVAL_ROLLOUTS = 16
GEOMETRY_SCALE_T = torch.as_tensor(GEOMETRY_SCALE, dtype=torch.float32)


def discounted_student_returns(rewards, terminated, truncated, bootstrap, gamma=GAMMA):
    """Return per-step targets; only nonterminal truncations bootstrap."""
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    if not len(rewards) or not np.isfinite(rewards).all() or not 0 < gamma <= 1:
        raise ValueError("Rewards must be nonempty and finite; gamma must be in (0,1]")
    if terminated and truncated:
        raise ValueError("An episode cannot be terminal and truncated simultaneously")
    tail = 0.0 if terminated else float(bootstrap) if truncated else 0.0
    if not math.isfinite(tail):
        raise ValueError("Bootstrap must be finite")
    returns = np.empty_like(rewards)
    for index in range(len(rewards) - 1, -1, -1):
        tail = rewards[index] + gamma * tail
        returns[index] = tail
    return returns.astype(np.float32)


def _stack_observations(rows):
    if not rows:
        raise ValueError("Need at least one observation")
    return {key: np.stack([np.asarray(row[key]) for row in rows]) for key in rows[0]}


def _value(policy, observation):
    batch = {key: np.asarray(value)[None, ...] for key, value in observation.items()}
    tensor_obs, _ = policy.obs_to_tensor(batch)
    with torch.no_grad():
        return float(policy.predict_values(tensor_obs).reshape(-1)[0].item())


def student_rollouts(env, model, starts, *, limit=12):
    """Collect real policy rewards and bootstrap only truncated route attempts."""
    selected = list(starts[:limit])
    observations, targets, episodes = [], [], []
    for start in selected:
        obs, _ = env.reset(options={"fixed_trip": start})
        env.training_reward = True
        episode_obs, rewards = [], []
        terminated = truncated = False
        while not (terminated or truncated):
            episode_obs.append({key: np.array(value, copy=True) for key, value in obs.items()})
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
        bootstrap = _value(model.policy, obs) if truncated and not terminated else 0.0
        returns = discounted_student_returns(rewards, terminated, truncated, bootstrap)
        observations.extend(episode_obs)
        targets.extend(returns.tolist())
        episodes.append({"route": start.route.id, "outcome": info.get("outcome"),
                         "terminated": bool(terminated), "truncated": bool(truncated),
                         "bootstrap_value": bootstrap, "transitions": len(rewards),
                         "actual_reward_sum": float(sum(rewards))})
    return _stack_observations(observations), np.asarray(targets, dtype=np.float32), episodes


def _batches(observations, targets, batch_size=32):
    if len(targets) != len(next(iter(observations.values()))):
        raise ValueError("Observation/target count mismatch")
    return [(
        {key: torch.as_tensor(value[start:start + batch_size]) for key, value in observations.items()},
        torch.as_tensor(targets[start:start + batch_size]))
        for start in range(0, len(targets), batch_size)]


def critic_pretrain_with_restore(policy, train_batch, validation_batch, *, epochs=5):
    """Pretrain critic on student returns; revert critic if held dev MSE worsens."""
    critic = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()
              if any(parameter is candidate for candidate in critic)}
    report = pretrain_critic(policy, train_batch, validation_batch, epochs=epochs)
    if not report["validation_improved"]:
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                if name in before:
                    parameter.copy_(before[name])
        report["critic_restored"] = True
    else:
        report["critic_restored"] = False
    return report


def _geometry_aux_step(model, demonstrations, optimizer, rng, batch_size=32):
    """Apply one guarded geometry-head/CNN step using training demonstrations."""
    data = demonstrations.by_split["train"]
    rows = rng.choice(len(data["actions"]), size=min(batch_size, len(data["actions"])), replace=False)
    policy = model.policy
    device = policy.device
    rgb = torch.as_tensor(data["rgb"][rows], device=device).float() / 255.
    target = torch.as_tensor(data["geometry"][rows], device=device).float()
    nav = torch.as_tensor(data["navigation"][rows], device=device).float()
    observations = {"rgb": rgb, "navigation": nav}
    was_training = policy.training
    policy.set_training_mode(False)
    visual = policy.features_extractor.vision
    _, latent = visual._backbone(rgb)
    prediction = visual.geometry_head(latent)
    loss = F.smooth_l1_loss(prediction / GEOMETRY_SCALE_T.to(device),
                            target / GEOMETRY_SCALE_T.to(device))
    on_policy = next(model.rollout_buffer.get(batch_size)).observations
    report = model.guarded_auxiliary_step(loss, optimizer, observations, on_policy=on_policy)
    policy.set_training_mode(was_training)
    value = float(loss.detach())
    divergence = report.get("reference_kl")
    if divergence is not None and not math.isfinite(divergence):
        report["reference_kl"] = None
    return {**report, "loss": value if math.isfinite(value) else None, "samples": int(len(rows))}


def _make_starts(groups, *, route_count=4):
    return {side: [Start(route, offset, yaw)
                   for route in spread_routes(routes, route_count) for offset, yaw in POSES]
            for side, routes in groups.items()}


def _assert_failed_supervised(path):
    result = read(path)
    if not isinstance(result, dict):
        raise ValueError("Supervised result must be a JSON object")
    passed = result.get("passed")
    if passed is None:
        passed = result.get("qualified")
    if passed is None:
        raise ValueError("Supervised result must explicitly contain passed or qualified")
    if passed is not False:
        raise RuntimeError("Supervised S-curve stage passed; protected PPO continuation is blocked")
    rows = result.get("categories", {})
    if set(rows) != {"left", "right"} or any(
        side["live"]["valid"] < 24 or side["live"]["valid"] != side["live"]["attempts"]
        for side in rows.values()
    ):
        raise ValueError("Protected PPO requires a completed supervised development evaluation")
    return result


def _train_catalog(road_map, validation_routes):
    catalog = build_catalog(road_map, goal_distance_m=44.)
    dev_roads = {int(road) for routes in validation_routes.values() for route in routes
                 for road in route.road_ids}
    train = [route for route in catalog["train"]["straight"]
             if not dev_roads.intersection(map(int, route.road_ids))]
    if not train:
        raise ValueError("No training straight routes remain after excluding exact S-curve dev roads")
    if any(dev_roads.intersection(map(int, route.road_ids)) for route in train):
        raise AssertionError("S-curve validation road leakage into training straight catalog")
    return train, sorted(dev_roads)


def _evaluation_starts(validation_groups):
    return _make_starts(validation_groups, route_count=8)


def _evaluate_dev(env, model, starts, output, step):
    rows = {}
    for direction, variants in starts.items():
        raw_path = output / f"dev_{direction}_{step:010d}.json"
        trace = output / f"dev_{direction}_{step:010d}.trace.jsonl"
        if not raw_path.exists() and trace.exists():
            trace.replace(trace.with_suffix(".interrupted"))
        report = read(raw_path) or evaluate_starts(env, model, variants, trace)
        write_atomic(raw_path, report)
        valid = sum(row["outcome"] != "invalid" for row in report["rows"])
        goals = sum(row["outcome"] == "goal" for row in report["rows"])
        rows[direction] = {"goals": goals, "valid": valid, "attempts": len(variants),
                           "completion": goals / valid if valid else 0.,
                           "collisions": sum(row["outcome"] == "collision" for row in report["rows"]),
                           "checkpoints": sum(row.get("checkpoints", 0) for row in report["rows"]) / len(variants),
                           "progress": sum(min(1., row["progress_m"] / row["route_m"]) for row in report["rows"]
                                           if row["outcome"] != "invalid") / valid if valid else 0.}
    valid = all(row["valid"] >= 24 and row["valid"] == row["attempts"] for row in rows.values())
    rate = min(row["completion"] for row in rows.values())
    rank = [rate if valid else -1., sum(row["goals"] for row in rows.values()),
            -sum(row["collisions"] for row in rows.values()),
            round(float(np.mean([row["checkpoints"] for row in rows.values()])), 1),
            round(float(np.mean([row["progress"] for row in rows.values()])), 2)]
    return {"directions": rows, "minimum_direction_completion": rate,
            "selection_score": rank[0], "rank": rank, "passed": valid and rate >= .75}


def run(args):
    supervised = _assert_failed_supervised(args.supervised_result)
    if args.town not in read(args.plan).get("towns", {}):
        raise ValueError(f"Town {args.town} is absent from the frozen S-curve plan")
    plan = read(args.plan)
    town_plan = plan["towns"][args.town]
    xodr = MAPS / f"{args.town}.xodr"
    if sha256(xodr) != town_plan["xodr_sha256"]:
        raise ValueError("S-curve road map hash differs from reserved plan")
    visibility = town_plan.get("visibility")
    if not visibility or sha256(Path(visibility["source"])) != visibility["sha256"]:
        raise ValueError("The protected stage requires the reserved visibility qualification")
    supervised_plan = supervised["plan"]
    if (supervised_plan["stage"] != "s_curve" or supervised_plan["town"] != args.town or
        supervised_plan.get("selection_role") != "development" or not supervised.get("checkpoint_unchanged")):
        raise ValueError("The supervised result does not belong to this frozen candidate and development town")
    reference = read(args.reference_result) if args.reference_result else supervised
    reference_plan = reference["plan"]
    if (reference_plan["checkpoint_sha256"] != sha256(args.checkpoint) or
        reference_plan.get("starts") != supervised_plan["starts"] or
        reference_plan.get("selection_role") != "development" or not reference.get("checkpoint_unchanged") or
        any(row["live"]["valid"] != row["live"]["attempts"] for row in reference["categories"].values())):
        raise ValueError("The reference checkpoint requires a matched, complete development evaluation")
    if reference.get("passed"):
        raise ValueError("The selected reference passed the development gate and does not require protected PPO")
    pilot = None
    if args.pilot:
        previous_run = read(args.pilot / "run.json")
        previous_critic = read(args.pilot / "critic_pretrain.json")
        previous_history = read(args.pilot / "history.json")
        if (previous_run["parent_sha256"] != sha256(args.checkpoint) or
            previous_run["plan_sha256"] != sha256(args.plan) or
            not previous_critic.get("critic_restored") or not previous_critic.get("actor_outputs_unchanged")):
            raise ValueError("The pilot did not preserve the identical parent critic and development protocol")
        pilot = (previous_critic, previous_history[0]["dev"])
    demonstrations = Demonstrations(args.demonstrations)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "run.json").exists() and not args.resume:
        raise FileExistsError("Continuation exists; pass --resume or choose a separate output directory")
    protocol = {"town": args.town, "plan_sha256": sha256(args.plan),
                "parent_sha256": sha256(args.checkpoint), "supervised_passed": False,
                "supervised_result": str(args.supervised_result.resolve()),
                "reference_result": str((args.reference_result or args.supervised_result).resolve()),
                "pilot": str(args.pilot.resolve()) if args.pilot else None,
                "optimizer": {"visual_lr": args.visual_lr, "actor_lr": args.actor_lr, "critic_lr": args.critic_lr,
                              "reference_target_kl": args.kl_target, "reference_max_kl": args.max_kl,
                              "auxiliary_guard": "demonstrations and on-policy rollout"},
                "demonstration_counts": {"/".join(k): n for k, n in demonstrations.counts.items()},
                "route_plan_protocol": plan.get("protocol"), "selection_split": "validation",
                "final_test_used_for_selection": False}
    run_file = args.output / "run.json"
    previous = read(run_file) if run_file.is_file() else None
    if previous and canonical_paths(previous, "supervised_result", "reference_result", "pilot") != protocol:
        raise RuntimeError("Saved continuation does not match its checkpoint, reservation or demonstrations")
    if not previous:
        write_atomic(run_file, protocol)

    from model_d_urban.routes import training_starts as build_urban_starts
    config = SimpleNamespace(town=args.town, stage="s_curve", max_episode_steps=210,
                             train_goal_m=None, train_centering_scale=1., speed_penalty=0.,
                             camera_period=0., weather="ClearNoon", numeric_only=False,
                             monitor=args.monitor)
    model = None
    with server(args.port, args.town, "dx12", "Low", args.output) as (client, _):
        world = client.get_world()
        for light in world.get_actors().filter("traffic.traffic_light*"):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        world_map = world.get_map()
        groups = build_urban_starts(world_map, town_plan)
        validation_starts = _evaluation_starts(groups["validation"])
        train_straights, dev_road_ids = _train_catalog(world_map, groups["validation"])
        train_routes = {"straight": train_straights,
                        "left": groups["train"]["left"], "right": groups["train"]["right"]}
        env = UrbanEnv(client, train_routes, config, args.output)
        workers = TrainingWorkers([env])
        try:
            if args.resume:
                model = ProtectedPPO.load(str(args.output / "resume.zip"), env=workers, device=args.device)
                model.attach_reference(ProtectedPPO.load(str(args.output / "reference.zip"),
                                                         device=args.device).policy)
            else:
                model = ProtectedPPO.load(str(args.checkpoint), env=workers, device=args.device,
                                          visual_lr=args.visual_lr, actor_lr=args.actor_lr,
                                          critic_lr=args.critic_lr, reference_kl_target=args.kl_target,
                                          max_reference_kl=args.max_kl, n_steps=ROLLOUT_STEPS,
                                          batch_size=32, n_epochs=3, gamma=GAMMA, seed=args.seed,
                                          target_kl=.01)
                reference_tmp = args.output / "reference.pending.zip"
                model.save(str(reference_tmp))
                reference_tmp.replace(args.output / "reference.zip")
                model.attach_reference()
                if pilot:
                    critic_report = {**pilot[0], "reused_from": str(args.pilot.resolve())}
                else:
                    def interleave(groups):
                        return [start for start in chain.from_iterable(zip_longest(*groups)) if start is not None]
                    before_dev, dev_targets, dev_episodes = student_rollouts(
                        env, model, interleave(validation_starts.values()), limit=args.critic_dev_episodes)
                    train_candidates = interleave([[Start(route, 0., 0.)
                                                   for route in train_routes[key][:args.critic_train_episodes]]
                                                   for key in ("straight", "left", "right")])
                    train_obs, train_targets, train_episodes = student_rollouts(
                        env, model, train_candidates, limit=args.critic_train_episodes)
                    critic_report = critic_pretrain_with_restore(
                        model.policy, _batches(train_obs, train_targets), _batches(before_dev, dev_targets),
                        epochs=args.critic_epochs)
                    critic_report.update(train_episodes=train_episodes, validation_episodes=dev_episodes,
                                         training_reward_sum=sum(row["actual_reward_sum"] for row in train_episodes),
                                         validation_reward_sum=sum(row["actual_reward_sum"] for row in dev_episodes),
                                         validation_road_ids_excluded_from_straight_training=dev_road_ids)
                write_atomic(args.output / "critic_pretrain.json", critic_report)
                print(json.dumps({"event": "critic_pretrain", **critic_report}), flush=True)
            # Geometry auxiliary has its own optimizer, and is accepted only if
            # reference KL remains under ProtectedPPO's stage cap.
            visual_params = list(model.policy.features_extractor.vision.parameters())
            aux_optimizer = torch.optim.AdamW(visual_params, lr=args.visual_lr, weight_decay=0.)
            rng = np.random.default_rng(args.seed)
            history = read(args.output / "history.json") if args.resume and (args.output / "history.json").is_file() else []
            aux_state_path = args.output / "resume_aux.pt"
            if args.resume:
                if not aux_state_path.is_file():
                    raise FileNotFoundError("Resume requires the saved auxiliary optimizer/RNG state")
                aux_state = torch.load(aux_state_path, map_location="cpu", weights_only=False)
                aux_optimizer.load_state_dict(aux_state["optimizer"])
                rng.bit_generator.state = aux_state["rng"]
            else:
                dev = pilot[1] if pilot else _evaluate_dev(env, model, validation_starts, args.output, model.num_timesteps)
                history.append({"round": 0, "timestep": model.num_timesteps, "dev": dev})
                model.save(str(args.output / "best.zip"))
                model.save(str(args.output / "resume.zip"))
                torch.save({"optimizer": aux_optimizer.state_dict(), "rng": rng.bit_generator.state}, aux_state_path)
                write_atomic(args.output / "history.json", history)
                write_atomic(args.output / "best.json", {"timestep": model.num_timesteps, "dev": dev,
                                                           "sha256": sha256(args.output / "best.zip")})
                print(json.dumps({"event": "initial_development", **dev}), flush=True)
            best = max((row["dev"]["rank"] for row in history if row.get("dev")), default=[-1.])
            stale = 0
            for row in reversed(history):
                if not row.get("dev"):
                    continue
                if row["dev"]["rank"] >= best:
                    break
                stale += 1
            start_round = history[-1]["round"] if history else 0
            for round_number in range(start_round + 1, args.rounds + 1):
                if (args.output / "STOP").exists():
                    break
                model.learn(total_timesteps=ROLLOUT_STEPS, reset_num_timesteps=False, progress_bar=False)
                aux = _geometry_aux_step(model, demonstrations, aux_optimizer, rng)
                checkpoint_tmp = args.output / "resume.pending.zip"
                model.save(str(checkpoint_tmp))
                checkpoint_tmp.replace(args.output / "resume.zip")
                dev = None
                if round_number % EVAL_ROLLOUTS == 0 or round_number == args.rounds:
                    dev = _evaluate_dev(env, model, validation_starts, args.output, model.num_timesteps)
                    model._last_obs = workers.reset()
                diagnostics = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                               for key, value in vars(model.last_protected_diagnostics).items()}
                row = {"round": round_number, "timestep": int(model.num_timesteps), "dev": dev,
                       "auxiliary": aux, "protected": diagnostics}
                history.append(row)
                print(json.dumps({"event": "protected_rollout", "steps": round_number * ROLLOUT_STEPS, **row},
                                 allow_nan=False), flush=True)
                write_atomic(args.output / "history.json", history)
                aux_pending = aux_state_path.with_suffix(".pending.pt")
                torch.save({"optimizer": aux_optimizer.state_dict(), "rng": rng.bit_generator.state},
                           aux_pending)
                aux_pending.replace(aux_state_path)
                if dev is not None and dev["selection_score"] >= 0. and dev["rank"] > best:
                    best, stale = dev["rank"], 0
                    best_tmp = args.output / "best.pending.zip"
                    model.save(str(best_tmp))
                    best_tmp.replace(args.output / "best.zip")
                    write_atomic(args.output / "best.json", {"timestep": model.num_timesteps,
                                                               "dev": dev, "sha256": sha256(args.output / "best.zip")})
                elif dev is not None and dev["selection_score"] >= 0.:
                    stale += 1
                if (args.output / "STOP").exists() or stale >= args.patience or (dev and dev["passed"]):
                    break
        finally:
            if model is not None and model.get_env() is not None:
                model.get_env().close()
            else:
                workers.close()
    write_atomic(args.output / "completion.json", {"rounds": history[-1]["round"] if history else 0,
                  "best_dev_score": best[0], "best_dev_rank": best,
                  "patience": args.patience, "stopped_by": "STOP" if (args.output / "STOP").exists()
                  else "development_gate" if best[0] >= .75 else "development_plateau" if stale >= args.patience else "round_budget",
                  "final_test_used_for_selection": False})
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised-result", type=Path, required=True,
                        help="Supervised fit report; must explicitly say passed=false")
    parser.add_argument("--reference-result", type=Path, help="Matched development result for the selected reference")
    parser.add_argument("--pilot", type=Path, help="Reuse unchanged initialization evidence from the protected pilot")
    parser.add_argument("--checkpoint", type=Path, default=MIGRATED_CHECKPOINT.with_suffix(".zip"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--demonstrations", type=Path, default=DEFAULT_DEMOS)
    parser.add_argument("--town", default=DEFAULT_TOWN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--port", type=int, default=28480)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--critic-epochs", type=int, default=5)
    parser.add_argument("--critic-train-episodes", type=int, default=8)
    parser.add_argument("--critic-dev-episodes", type=int, default=8)
    parser.add_argument("--visual-lr", type=float, default=1e-5)
    parser.add_argument("--actor-lr", type=float, default=3e-5)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--kl-target", type=float, default=.01)
    parser.add_argument("--max-kl", type=float, default=.10)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.patience < 1:
        parser.error("--rounds and --patience must be positive")
    torch.set_num_threads(4)
    result = run(args)
    print(json.dumps({"rounds": len(result), "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
