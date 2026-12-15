"""Collect expert curvature-reversal demonstrations and fit a retained Model D policy."""

import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import carla
import torch
from stable_baselines3 import PPO
from torch.nn import functional as F

from model_a.environment import InvalidCapture, Start
from model_a.recovery import teacher_action
from model_a.runtime import server
from model_d.continuation import MAPS
from model_d.data import label_geometry
from model_d.perception import GEOMETRY_SCALE
from model_d.phase2_curriculum import read, sha256, write_atomic

from .environment import UrbanEnv
from .policy import DEFAULT_OUTPUT


REPLAY = Path("model_d/preserved/baseline_73728/runs/driving/initialization_data.npz")
DEFAULT_DATA = Path("results/model_d_urban/scurve/demonstrations")
DEFAULT_FIT = Path("results/model_d_urban/scurve/supervised")
POSES = ((0., 0.), (-.65, -6.), (.65, 6.))


def spread_routes(routes, count):
    groups = {}
    for route in sorted(routes, key=lambda row: (row.length_m, row.id)):
        groups.setdefault(tuple(route.road_ids), []).append(route)
    picked = []
    for index in range(max(map(len, groups.values()), default=0)):
        for options in groups.values():
            if index < len(options):
                picked.append(options[(len(options) // 2 + index) % len(options)])
                if len(picked) == count:
                    return picked
    return picked


def expert_action(env, target_speed, widened_steering):
    action = teacher_action(env)
    if widened_steering:
        # The archived expert saturated at 0.28 on the tighter Town02 connectors.
        station = min(env.route.length, env.progress + 4.5 + .45 * max(0., env.speed))
        target = np.array([np.interp(station, env.route.stations, env.route.points[:, i]) for i in range(2)])
        delta = target - env.position
        right = env.transform.get_right_vector()
        curve = 2. * (right.x * delta[0] + right.y * delta[1]) / max(1., delta @ delta)
        angle = math.degrees(math.atan(2.875 * curve))
        limit = min(.60, env.steer_limit)
        action[0] = np.clip(angle / env.wheel_steer_degrees, -limit, limit)
        if abs(action[0]) > .30:
            target_speed = min(target_speed, 2.7)
    action[1] = np.clip(.20 + .11 * (target_speed - env.speed), -.4, .58)
    return action


def episode(env, route, pose, target_speed, widened_steering=False):
    obs, _ = env.reset(options={"fixed_trip": Start(route, *pose)})
    points = np.asarray([(p.transform.location.x, p.transform.location.y,
                          math.radians(p.transform.rotation.yaw)) for p in route.waypoints])
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    batch = {key: [] for key in ("rgb", "navigation", "actions", "geometry")}
    previous = None
    while True:
        action = expert_action(env, target_speed, widened_steering)
        labels, _ = label_geometry(points, stations, *env.position,
                                   math.radians(env.transform.rotation.yaw),
                                   lane_width_m=env.lane_width, station_hint=env.progress, previous=previous)
        previous = (float(labels[1]), float(labels[0]))
        for name, value in (("rgb", obs["rgb"]), ("navigation", obs["navigation"]),
                            ("actions", action), ("geometry", labels)):
            batch[name].append(value)
        obs, _, ended, truncated, info = env.step(action)
        if ended or truncated:
            return {name: np.asarray(rows) for name, rows in batch.items()}, info


def collect(town, plan, output, port, monitor=False, train_routes=4, validation_routes=2, retry_failed=False):
    # Routes reconstructed by exact waypoint identities from an offline training reservation.
    from .routes import training_starts

    spans = plan["towns"][town]
    visibility = spans.get("visibility")
    if not visibility or sha256(Path(visibility["source"])) != visibility["sha256"]:
        raise ValueError("A frozen signal-visibility qualification is required for the training town")
    target_speed = min(3.4, float(visibility["screened_speed_mps"]))
    xodr = MAPS / f"{town}.xodr"
    if sha256(xodr) != spans["xodr_sha256"]:
        raise ValueError("Training road map has changed since reservation")
    output.mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(town=town, stage="s_curve", max_episode_steps=210, train_goal_m=None,
                             train_centering_scale=1., speed_penalty=0., camera_period=0., weather="ClearNoon",
                             numeric_only=False, monitor=monitor)
    with server(port, town, "dx12", "Low", output) as (client, _):
        world = client.get_world()
        candidates = training_starts(world.get_map(), spans)
        starts = {split: {side: spread_routes(routes, train_routes if split == "train" else validation_routes)
                          for side, routes in groups.items()} for split, groups in candidates.items()}
        if any(not routes for groups in starts.values() for routes in groups.values()):
            raise ValueError("Need separate train and validation roads for left and right curvature reversals")
        plan_path = output / f"{town}_collection_plan.json"
        selection = {"town": town, "xodr_sha256": spans["xodr_sha256"], "poses": [list(p) for p in POSES],
                     "teacher_target_speed_mps": target_speed, "visibility": visibility,
                     "routes": {split: {side: [route.id for route in routes] for side, routes in groups.items()}
                                for split, groups in starts.items()}}
        if plan_path.exists() and read(plan_path) != selection:
            raise ValueError("The saved demonstration collection protocol differs from this invocation")
        write_atomic(plan_path, selection)
        # Isolate tracking on the cross-road routes. Signal compliance is a separate stage.
        for light in world.get_actors().filter("traffic.traffic_light*"):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        env = UrbanEnv(client, {}, config, output)
        try:
            for split, categories in starts.items():
                for direction, routes in categories.items():
                    for number, route in enumerate(routes):
                        for pose_index, pose in enumerate(POSES):
                            if (output / "STOP").exists():
                                return
                            stem = output / f"{town}_{split}_{direction}_{number:02d}_{pose_index}"
                            log = stem.with_suffix(".json")
                            first = None
                            if log.exists():
                                first = read(log)
                                if not retry_failed or first["outcome"] == "goal" or first.get("widened_steering"):
                                    continue
                            try:
                                arrays, final = episode(env, route, pose, target_speed, retry_failed)
                                outcome = final["outcome"]
                            except InvalidCapture as err:
                                final, outcome = {"capture_error": str(err)}, "invalid"
                            if outcome == "goal":
                                temporary = stem.with_suffix(".pending.npz")
                                np.savez_compressed(temporary, **arrays)
                                temporary.replace(stem.with_suffix(".npz"))
                            write_atomic(log, {"town": town, "split": split, "direction": direction,
                                               "route": route.id, "pose": pose, "outcome": outcome,
                                               "samples": len(arrays["actions"]) if outcome == "goal" else 0,
                                               "widened_steering": retry_failed, "earlier_attempt": first, "final": final})
                            print(stem.name, outcome, flush=True)
        finally:
            env.close()


class Demonstrations:
    def __init__(self, folder):
        reports = [read(path) for path in sorted(folder.glob("*.json"))]
        self.by_split = {}
        self.counts = Counter()
        for split in ("train", "validation"):
            batches = []
            for path in sorted(folder.glob(f"*_{split}_*.npz")):
                report = read(path.with_suffix(".json"))
                if not report or report["outcome"] != "goal":
                    continue
                with np.load(path, allow_pickle=False) as data:
                    batches.append({key: data[key] for key in ("rgb", "navigation", "actions", "geometry")})
                self.counts[(split, report["direction"])] += report["samples"]
            if not batches or any(self.counts[split, side] == 0 for side in ("left", "right")):
                raise ValueError(f"Need successful demonstrations from both directions for {split}")
            self.by_split[split] = {key: np.concatenate([row[key] for row in batches]) for key in batches[0]}
        self.outcomes = Counter(report["outcome"] for report in reports if report and "outcome" in report)


def tensor(rows, values, device):
    return torch.as_tensor(values[rows], device=device)


def features(policy, data, rows):
    device = policy.device
    rgb = tensor(rows, data["rgb"], device).float() / 255.
    nav = tensor(rows, data["navigation"], device)
    visual = policy.features_extractor.vision
    _, visual_features = visual._backbone(rgb)
    joined = torch.cat((visual_features, policy.features_extractor.navigation(nav)), dim=-1)
    actions = policy.action_net(policy.mlp_extractor.forward_actor(joined))
    return actions, visual.geometry_head(visual_features)


def metrics(policy, data, scale):
    errors, geometries = [], []
    with torch.no_grad():
        for rows in np.array_split(np.arange(len(data["actions"])), math.ceil(len(data["actions"]) / 16)):
            actions, geometry = features(policy, data, rows)
            errors.append((actions - tensor(rows, data["actions"], policy.device)).square().cpu().numpy())
            geometries.append(((geometry - tensor(rows, data["geometry"], policy.device)).abs()).cpu().numpy())
    rmse = np.sqrt(np.concatenate(errors).mean(axis=0))
    mae = np.concatenate(geometries).mean(axis=0)
    return {"steering_rmse": float(rmse[0]), "acceleration_rmse": float(rmse[1]),
            "signed_curvature_mae_5_10_20_m": mae[2:5].tolist(),
            "selection_loss": float(32. * rmse[0] ** 2 + rmse[1] ** 2 + .03 * (mae / scale).mean())}


def fit(checkpoint, folder, output, device, epochs, resume=False):
    if epochs < 1:
        raise ValueError("The fitting budget must contain at least one epoch")
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any((output / name).exists() for name in ("fit.json", "resume.pt", "best.zip")):
        raise FileExistsError(f"Use --resume or a separate output directory: {output}")
    started = perf_counter()
    dataset = Demonstrations(folder)
    rng = np.random.default_rng(42)
    model = PPO.load(checkpoint, device=device)
    policy = model.policy
    policy.set_training_mode(False)
    cnn = policy.features_extractor.vision
    optimizer = torch.optim.AdamW([{"params": cnn.parameters(), "lr": 1e-5},
                                  {"params": list(policy.features_extractor.navigation.parameters()) +
                                   list(policy.mlp_extractor.policy_net.parameters()) +
                                   list(policy.action_net.parameters()), "lr": 3e-5}], weight_decay=0.)
    with np.load(REPLAY, allow_pickle=False) as archive:
        keep = rng.choice(len(archive["nav"]), size=192, replace=False)
        old_nav = archive["nav"][keep]
        nav = np.zeros((len(keep), 8), dtype=np.float32)
        nav[:, [0, 4, 5, 6]] = old_nav
        replay = {"rgb": archive["rgb"][keep], "navigation": nav}
    with torch.no_grad():
        old = torch.cat([features(policy, replay, rows)[0] for rows in np.array_split(np.arange(len(keep)), 12)])
    data, validation = (dataset.by_split[k] for k in ("train", "validation"))
    scale = torch.as_tensor(GEOMETRY_SCALE, device=device)
    prior = metrics(policy, validation, GEOMETRY_SCALE)
    record = {"parent_sha256": sha256(checkpoint), "samples": {"/".join(k): n for k, n in dataset.counts.items()},
              "teacher_outcomes": dataset.outcomes, "before": prior, "epochs": [], "best_epoch": 0}
    best = prior["selection_loss"]
    state_path = output / "resume.pt"
    if resume:
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["record"]["parent_sha256"] != record["parent_sha256"] or state["record"]["samples"] != record["samples"]:
            raise ValueError("The source checkpoint or demonstration counts changed since the saved run")
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        record, best = state["record"], state["best"]
    elapsed_before = record.get("seconds", 0.)
    while len(record["epochs"]) < epochs and not (output / "STOP").exists():
        for rows in np.array_split(rng.permutation(len(data["actions"])), math.ceil(len(data["actions"]) / 16)):
            actions, estimate = features(policy, data, rows)
            controls = tensor(rows, data["actions"], device)
            geometry = tensor(rows, data["geometry"], device)
            replay_rows = rng.choice(len(keep), 8, replace=False)
            retained, _ = features(policy, replay, replay_rows)
            errors = (actions - controls).square().mean(dim=0)
            aux = F.smooth_l1_loss(estimate / scale, geometry / scale, reduction="none").mean(dim=0)
            loss = 32. * errors[0] + errors[1] + .05 * aux.mean() + .08 * aux[2:5].mean()
            loss += 8. * F.mse_loss(retained[:, 0], old[replay_rows, 0]) + F.mse_loss(retained[:, 1], old[replay_rows, 1])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite supervised curvature loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), .35)
            optimizer.step()
        score = metrics(policy, validation, GEOMETRY_SCALE)
        record["epochs"].append(score)
        if score["selection_loss"] < best:
            best = score["selection_loss"]
            record["best_epoch"] = len(record["epochs"])
            model.save(output / "best.pending.zip")
            (output / "best.pending.zip").replace(output / "best.zip")
        record["seconds"] = elapsed_before + perf_counter() - started
        pending = output / "resume.pending.pt"
        torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": rng.bit_generator.state, "record": record, "best": best}, pending)
        pending.replace(state_path)
        write_atomic(output / "fit.json", record)
        print(record["epochs"][-1], flush=True)
        if len(record["epochs"]) - record["best_epoch"] >= 2:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    collect_args = sub.add_parser("collect")
    collect_args.add_argument("plan", type=Path)
    collect_args.add_argument("town")
    collect_args.add_argument("--output", type=Path, default=DEFAULT_DATA)
    collect_args.add_argument("--port", type=int, default=28480)
    collect_args.add_argument("--monitor", action="store_true")
    collect_args.add_argument("--train-routes", type=int, default=4)
    collect_args.add_argument("--validation-routes", type=int, default=2)
    collect_args.add_argument("--retry-failed", action="store_true")
    fit_args = sub.add_parser("fit")
    fit_args.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT.with_suffix(".zip"))
    fit_args.add_argument("--data", type=Path, default=DEFAULT_DATA)
    fit_args.add_argument("--output", type=Path, default=DEFAULT_FIT)
    fit_args.add_argument("--epochs", type=int, default=5)
    fit_args.add_argument("--device", default="cuda")
    fit_args.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.operation == "collect":
        if args.train_routes < 1 or args.validation_routes < 1:
            parser.error("Both route counts must be positive")
        collect(args.town, read(args.plan), args.output, args.port, args.monitor,
                args.train_routes, args.validation_routes, args.retry_failed)
    else:
        fit(args.checkpoint, args.data, args.output, args.device, args.epochs, args.resume)


if __name__ == "__main__":
    main()
