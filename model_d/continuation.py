"""Separate Model D recovery and bend curricula with frozen route protocols."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3 import PPO

from model_a.__main__ import RolloutLog, TrainingWorkers, checkpoint, digest, save_json
from model_a.environment import InvalidCapture, Start
from model_a.evaluation import evaluate as evaluate_starts
from model_a.routes import build_catalog, load_opendrive_map
from model_a.runtime import server
from .driving import ROLLOUT, ScorePolicy, emit, paired, read, road_anchor
from .driving_env import DrivingEnv
from .phase2_curriculum import canonical_paths


STAGES = ("straight", "gentle", "moderate", "sharp", "s_curve", "mixed")
BASELINE = Path("model_d/preserved/baseline_73728")
DEFAULT_PARENT = BASELINE / "runs/driving/best.zip"
DATASET = BASELINE / "runs/corpus/data"
MAPS = Path("WindowsNoEditor/CarlaUE4/Content/Carla/Maps/OpenDrive")
SAFETY = ("collision", "off_road", "lane_departure")
EVAL_INTERVAL = 8192
PATIENCE = 4


def heading_changes(route):
    yaw = np.deg2rad([wp.transform.rotation.yaw for wp in route.waypoints])
    return np.rad2deg(np.diff(np.unwrap(yaw)))


def classify(route, stage):
    changes = heading_changes(route)
    positive = float(changes.clip(0).sum())
    negative = float((-changes).clip(0).sum())
    total = positive + negative
    net = positive - negative
    if stage == "mixed":
        # At least 20 consecutive metres near-straight and a separate turn.
        width = max(4, round(20. / route.sample_resolution_m))
        local = np.convolve(np.abs(changes), np.ones(width), mode="valid")
        if len(local) and min(local) <= 3. and abs(net) >= 22.:
            return "left" if net < 0. else "right"
        return None
    if stage == "s_curve":
        if min(positive, negative) >= 8. and total >= 20.:
            first = np.cumsum(changes)
            signs = first[np.abs(first) >= 4.]
            return "left" if len(signs) and signs[0] < 0. else "right"
        return None
    bounds = {"gentle": (8., 25.), "moderate": (25., 55.), "sharp": (55., math.inf)}
    if stage not in bounds:
        return None
    lo, hi = bounds[stage]
    if lo <= abs(net) < hi and abs(net) / max(total, 1e-9) >= .70:
        return "left" if net < 0. else "right"
    return None


def route_options(road_map, stage):
    lengths = ((44, 52, 64, 76) if stage == "s_curve" else
               (44, 72) if stage in ("mixed", "sharp") else (44,))
    bins = defaultdict(list)
    for length in lengths:
        catalog = build_catalog(road_map, goal_distance_m=length, station_spacing_m=8.,
                                minimum_bend_heading_deg=.001, minimum_heading_coherence=0.)
        for split, sections in catalog.items():
            for routes in sections.values():
                for route in routes:
                    if length == 44 and route.cumulative_abs_heading_deg <= 8.:
                        bins["straight"].append(route)
                    if stage != "straight" and (stage != "mixed" or length != 44):
                        category = classify(route, stage)
                        if category:
                            bins[category].append(route)
    return bins


def round_robin(routes, limit=8):
    groups = defaultdict(list)
    for route in sorted(routes, key=lambda r: r.station_key):
        groups[route.road_ids[0]].append(route)
    rotated = [rows[len(rows)//2:] + rows[:len(rows)//2] for rows in groups.values()]
    return [rows[i] for i in range(max(map(len, rotated), default=0)) for rows in rotated
            if i < len(rows)][:limit]


def road_assignment(bins):
    """Choose disjoint roads with the same rule for every category in a stage."""
    roads = sorted({r.road_ids[0] for routes in bins.values() for r in routes})
    positions = {road: i for i, road in enumerate(roads)}
    categories = sorted(bins)
    coverage = np.asarray([[sum(r.road_ids[0] == road for r in bins[k]) for road in roads] for k in categories])
    rng = np.random.default_rng(24017)
    draws = rng.choice(3, size=(4096, len(roads)), p=(.58, .21, .21))
    samples = np.stack([(draws == i) @ coverage.T for i in range(3)], axis=1)
    sites = np.stack([(draws == i) @ (coverage > 0).T for i in range(3)], axis=1)
    score = (1000 * (samples == 0).sum(axis=(1, 2)) + 20 * np.maximum(8-samples, 0).sum(axis=(1, 2))
             + 7 * np.maximum(2-sites, 0).sum(axis=(1, 2))
             + .02*np.abs(samples[:, 0, :] - .58*coverage.sum(axis=1)).sum(axis=1))
    chosen = draws[int(np.argmin(score))]
    if (samples[int(np.argmin(score))] == 0).any():
        raise ValueError(f"Insufficient physical roads for disjoint development and test coverage: {categories}")
    return {road: ("train", "dev", "test")[int(chosen[positions[road]])] for road in roads}


def course(road_map, stage, expected=None):
    bins = route_options(road_map, stage)
    categories = ("straight",) if stage == "straight" else ("straight", "left", "right")
    if any(not bins[key] for key in categories):
        raise ValueError(f"Map lacks some {stage} groups: {[(k,len(bins[k])) for k in categories]}")
    s_course = stage == "s_curve" and road_map.name.rsplit("/", 1)[-1] == "Town07_Opt"
    if expected:
        assignment = {int(k): v for k, v in expected["road_assignment"].items()}
    elif s_course:
        # Town07 exposes two qualifying road IDs. Keep one exclusively for
        # training and partition the other by route station for dev/test.
        assignment = road_assignment({"straight": bins["straight"]})
        assignment.update({20: "train", 21: "heldout"})
    else:
        # One partition covers all Town05 stages, so straight-road training
        # cannot consume roads reserved for the later curve evaluations.
        complete = bins
        if road_map.name.rsplit("/", 1)[-1] == "Town05_Opt":
            complete = {"straight": bins["straight"]}
            for kind in ("gentle", "moderate", "sharp", "mixed"):
                candidates = bins if stage == kind else route_options(road_map, kind)
                complete.update({f"{kind}_{direction}": candidates[direction]
                                 for direction in ("left", "right")})
        assignment = road_assignment(complete)
    groups = {split: {k: [r for r in bins[k] if assignment[r.road_ids[0]] == split]
                      for k in categories} for split in ("train", "dev", "test")}
    if s_course:
        for direction in ("left", "right"):
            held = sorted((r for r in bins[direction] if assignment[r.road_ids[0]] == "heldout"),
                          key=lambda r: r.station_key + (r.length_m,))
            by_station = list({r.station_key:r for r in held}.values())
            groups["dev"][direction], groups["test"][direction] = by_station[::2], by_station[1::2]
    if any(not routes for section in groups.values() for routes in section.values()):
        raise ValueError(f"At least one {stage} split/category has no usable route")
    starts = {}
    result = {"town": road_map.name.rsplit("/", 1)[-1], "stage": stage,
              "road_assignment": {str(k): v for k, v in assignment.items()},
              "train": {k: [r.metadata() for r in rs] for k, rs in groups["train"].items()}}
    if s_course:
        result["holdout_design"] = ("Road 20 for S-curve training, road 21 held out. Dev/test use different "
                                    "start stations on road 21 with potentially overlapping route windows.")
    for split in ("dev", "test"):
        starts[split] = {}
        result[split] = {}
        for category, routes in groups[split].items():
            variants = []
            for i, route in enumerate(round_robin(routes)):
                sign = 1 if i % 2 == 0 else -1
                variants.extend(Start(route, displacement, yaw)
                                for displacement, yaw in ((0.,0.), (-.65,sign*6.), (.65,-sign*6.)))
            starts[split][category] = variants
            result[split][category] = [dict(route.route.metadata(), offset=route.offset, yaw=route.yaw)
                                       for route in variants]
    return groups["train"], starts, result


class CurriculumEnv(DrivingEnv):
    def __init__(self, client, train_routes, args, output):
        super().__init__(client, {}, args, output, args.monitor)
        self.train_routes = train_routes
        self.training_geometry = None

    def _find_trip(self, fixed_trip=None):
        if fixed_trip is not None:
            self.training_geometry = None
            return super()._find_trip(fixed_trip)
        choices = tuple(self.train_routes)
        category = self.np_random.choice(choices, p=None if len(choices)==1 else (.30, .35, .35))
        route = self.train_routes[category][int(self.np_random.integers(len(self.train_routes[category])))]
        side = self.np_random.choice((-1., 1.))
        pose = self.np_random.choice(("centered", "yaw_only", "inward", "outward"), p=(.18,.12,.29,.41))
        displaced = pose in ("inward", "outward")
        offset = side * self.np_random.uniform(.40, .78) if displaced else 0.
        yaw = side * self.np_random.uniform(3., 8.) if pose != "centered" else 0.
        if pose == "inward":
            yaw = -yaw
        vehicle, reference = super()._find_trip(Start(route, offset, yaw))
        self.training_geometry = str(category)
        self.recovery_episode = True
        for term in ("lane_penalty", "edge_penalty", "heading_penalty"):
            self.episode_rewards[term] *= 1.5
        return vehicle, reference

    def step(self, action):
        observation, reward, ended, truncated, info = super().step(action)
        info["heading_error_deg"] = math.degrees(self.heading_error)
        info["training_geometry"] = self.training_geometry
        return observation, reward, ended, truncated, info


class CurriculumRolloutLog(RolloutLog):
    def __init__(self):
        super().__init__()
        self.geometry_outcomes = defaultdict(Counter)

    def _on_step(self):
        for ended, info in zip(self.locals["dones"], self.locals["infos"]):
            category = info.get("training_geometry")
            if ended and category:
                self.geometry_outcomes[category][info["outcome"]] += 1
        return super()._on_step()


@contextmanager
def session(args):
    path = MAPS / f"{args.town}.xodr"
    protocol_path = args.output / "protocol.json"
    road_map = load_opendrive_map(path, args.town)
    previous = read(protocol_path) if protocol_path.is_file() else None
    train_routes, starts, protocol = course(road_map, args.stage, previous)
    protocol["xodr_sha256"] = digest(path)
    if previous and previous != protocol:
        raise RuntimeError("Saved route protocol differs from this map or configuration")
    save_json(protocol_path, protocol)
    del train_routes, starts, road_map
    with server(args.port, args.town, "dx12", "Low", args.output) as (client, _):
        train_routes, starts, live = course(client.get_world().get_map(), args.stage, protocol)
        # Pose changes and waypoint IDs invalidate the reservation. Float metadata can
        # differ slightly between loaded and constructed OpenDRIVE map objects.
        def identity(plan):
            return {split: {k: [(x["id"], x["waypoint_ids"], x["offset"], x["yaw"])
                                for x in rows] for k, rows in plan[split].items()} for split in ("dev", "test")}
        if identity(live) != identity(protocol):
            raise RuntimeError("The live CARLA catalog disagrees with its frozen starts")
        config = SimpleNamespace(town=args.town, stage=args.stage, max_episode_steps=200 if args.stage in
                                 ("mixed", "sharp", "s_curve") else 150, train_goal_m=None, train_centering_scale=1.,
                                 speed_penalty=0., camera_period=0., weather="ClearNoon",
                                 numeric_only=False, monitor=args.monitor)
        env = CurriculumEnv(client, train_routes, config, args.output)
        vec = TrainingWorkers([env])
        try:
            yield env, vec, starts
        finally:
            vec.close()


def score(env, model, starts, output, label, *, fixed=False, steps=0):
    reports = {}
    geometry = {}
    for key, variants in starts.items():
        stem = output / f"{label}_{key}"
        path = stem.with_suffix(".json")
        trace = output / f"{label}_{key}.trace.jsonl"
        if path.is_file():
            report = read(path)
        else:
            if trace.is_file():
                trace.replace(trace.with_suffix(".interrupted"))
            report = evaluate_starts(env, ScorePolicy(model, fixed), variants, trace, fixed_image=fixed)
            report["checkpoints_mean"] = sum(r.get("checkpoints", 0) for r in report["rows"])/len(variants)
            save_json(path, report)
        rows = report["rows"]
        valid = [r for r in rows if r["outcome"] != "invalid"]
        outcomes = Counter(r["outcome"] for r in rows)
        with trace.open(encoding="utf-8") as stream:
            heading = [abs(json.loads(line)["heading_error_deg"]) for line in stream]
        geometry[key] = dict(goals=outcomes["goal"], attempts=len(rows), valid=len(valid),
                             completion=outcomes["goal"]/len(rows), outcomes=dict(outcomes),
                             checkpoint_score=report["checkpoints_mean"],
                             progress=float(np.mean([min(1.,r["progress_m"]/r["route_m"]) for r in valid])) if valid else 0.,
                             mean_abs_heading_deg=float(np.mean(heading)) if heading else None,
                             mean_abs_lateral_m=float(np.mean([r["mean_abs_lateral_m"] for r in valid])) if valid else None,
                             mean_speed_mps=float(np.mean([r["mean_speed_mps"] for r in valid])) if valid else None)
        reports[key] = report
    emit(output, "evaluation", phase=label, steps=steps, geometry=geometry)
    return geometry, reports


def qualifies(geometry):
    focus = ("straight",) if len(geometry) == 1 else ("left", "right")
    threshold = .95 if len(geometry) == 1 else .80
    return (all(row["valid"] == row["attempts"] for row in geometry.values())
            and all(geometry[key]["completion"] >= threshold for key in focus))


def rank(geometry):
    if any(r["valid"] != r["attempts"] for r in geometry.values()):
        return None
    focus = ("straight",) if len(geometry) == 1 else ("left", "right")
    normalized = [geometry[key]["completion"] for key in focus]
    failures = sum(r["outcomes"].get(k,0) for r in geometry.values() for k in SAFETY)
    return (int(qualifies(geometry)), min(normalized), sum(r["goals"] for r in geometry.values()),
            -failures, sum(r["checkpoint_score"] for r in geometry.values()))


def substantial_gain(current, reference):
    if current[:2] != tuple(reference[:2]):
        return current[:2] > tuple(reference[:2])
    return current[2] > reference[2] or (
        current[2] == reference[2] and current[3] >= reference[3] and current[4] >= reference[4]+.10
    )


def configure(args):
    args.parent = args.parent.resolve()
    args.town = args.town or ("Town07_Opt" if args.stage == "s_curve" else "Town05_Opt")
    if args.town.startswith(("Town01", "Town06")):
        raise ValueError("Town01 and Town06 are reserved evaluation towns")
    output = args.output.resolve()
    if BASELINE.resolve() == output or BASELINE.resolve() in output.parents:
        raise ValueError("Use a new continuation output directory")
    if Path("model_d/runs").resolve() == output or Path("model_d/runs").resolve() in output.parents:
        raise ValueError("Baseline outputs are archived separately from continuations")
    args.output.mkdir(parents=True, exist_ok=True)


@contextmanager
def utilization(output):
    executable = shutil.which("nvidia-smi")
    if not executable:
        yield
        return
    with (output/"hardware.csv").open("ab") as log:
        query = "timestamp,name,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu"
        process = subprocess.Popen([executable,f"--query-gpu={query}","--format=csv,nounits","-l","2"],
                                   stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def development(env, model, dev_starts, output, status, state):
    current = state["pending_evaluation"]
    dev, _ = score(env, model, dev_starts, output, f"dev_{current:09d}", steps=current)
    model._last_obs = None
    state["latest_evaluation"] = dev
    current_rank = rank(dev)
    if current_rank is not None:
        if current_rank > tuple(state["best_rank"]):
            state.update(best_rank=list(current_rank), best_step=current)
            checkpoint(model, output/"best.zip")
        if substantial_gain(current_rank, state.get("plateau_reference", state["best_rank"])):
            state.update(plateau_reference=list(current_rank), stale=0)
        else:
            state["stale"] += 1
        state["passes"] = state.get("passes", 0)+1 if qualifies(dev) else 0
        if state["passes"] >= 2:
            state.update(status="qualified", stop_reason="two_gate_passes")
        elif state["stale"] >= PATIENCE and current >= 32768:
            state.update(status="plateau", stop_reason="development_plateau")
    del state["pending_evaluation"]
    save_json(status, state)


def train(args):
    configure(args)
    status = args.output / "status.json"
    state = read(status) if status.is_file() else {}
    identity = dict(stage=args.stage, seed=args.seed, parent=str(args.parent), parent_sha256=digest(args.parent),
                    auxiliary_balance_recovery=True,
                    town=args.town, dataset_manifest_sha256=digest(DATASET/"manifest.json"))
    saved_identity = canonical_paths(state, "parent")
    if state and any(saved_identity.get(k) != v for k,v in identity.items()):
        raise ValueError("Resume requires the original parent, stage, seed and route configuration")
    if state.get("status") in ("plateau", "qualified"):
        print(f"Run already stopped with status {state['status']}")
        return
    state.update(identity, pid=os.getpid(), status="running", budget=args.steps,
                 best_path=str(args.output/"best.zip"), steps=state.get("steps",0), stale=state.get("stale",0))
    save_json(status, state)
    started = perf_counter()
    prior_seconds = state.get("wall_seconds", 0.)
    try:
        with utilization(args.output), session(args) as (env, vec, starts):
            source = args.output / f"step_{state['steps']:09d}.zip" if state["steps"] else args.parent
            model = PPO.load(source, env=vec, device=args.device)
            model.set_random_seed(args.seed)
            state["policy"] = {"parameters": int(sum(p.numel() for p in model.policy.parameters())),
                               "device": str(model.device), "learning_rate": float(model.lr_schedule(1.)),
                               "clip_range": float(model.clip_range(1.)), "batch_size": model.batch_size,
                               "optimization_epochs": model.n_epochs, "target_kl": model.target_kl}
            auxiliary = {}
            replay_path = source.with_suffix(".anchor.pt")
            resume = (torch.load(replay_path, map_location="cpu", weights_only=True)
                      if state["steps"] else None)
            anchor = road_anchor(DATASET, model, args.seed, resume=resume, save_state=auxiliary,
                                 balance_recovery=True)
            if "initial_development" not in state:
                baseline, _ = score(env, model, starts["dev"], args.output, "initial")
                rank_zero = rank(baseline)
                if rank_zero is None:
                    raise RuntimeError("Initial assessment contained invalid captures")
                state.update(initial_development=baseline, latest_evaluation=baseline, best_rank=list(rank_zero),
                             plateau_reference=list(rank_zero), best_step=0, parent_decisions=model.num_timesteps)
                checkpoint(model, args.output/"best.zip")
                save_json(status,state)
            if "pending_evaluation" in state and not (args.output/"STOP").exists():
                development(env, model, starts["dev"], args.output, status, state)
            while state["status"] == "running" and state["steps"] < args.steps:
                if (args.output/"STOP").exists():
                    state["status"] = "paused"
                    break
                step_started = perf_counter()
                begin_ticks = env.tick_count
                for attempt in range(3):
                    callback = CurriculumRolloutLog()
                    try:
                        model.learn(ROLLOUT,callback=callback,reset_num_timesteps=False)
                    except InvalidCapture as error:
                        model._last_obs = None
                        model.num_timesteps = state["parent_decisions"]+state["steps"]
                        emit(args.output,"discarded_rollout",steps=state["steps"],error=str(error))
                        if attempt==2:
                            raise
                    else:
                        break
                aux_loss = next(anchor)
                stopped = (args.output/"STOP").exists()
                current = state["steps"]+ROLLOUT
                seconds = perf_counter()-step_started
                metrics = {k: float(model.logger.name_to_value[f"train/{k}"])
                           for k in ("value_loss","explained_variance","approx_kl")
                           if np.isfinite(model.logger.name_to_value.get(f"train/{k}", np.nan))}
                physics = env.tick_count-begin_ticks
                emit(args.output,"rollout",steps=current,seconds=seconds,fps=ROLLOUT/seconds,
                     physics_ticks=physics,reward=float(np.mean(callback.rewards)),outcomes=dict(callback.outcomes),
                     training_geometry={k:dict(v) for k,v in callback.geometry_outcomes.items()},
                     aux_loss=aux_loss, **metrics)
                committed = args.output/f"step_{current:09d}.zip"
                checkpoint(model,committed)
                pending = committed.with_suffix(".anchor.pending")
                torch.save(auxiliary,pending)
                pending.replace(committed.with_suffix(".anchor.pt"))
                old = args.output/f"step_{state['steps']:09d}.zip"
                state.update(steps=current,training_physics_ticks=state.get("training_physics_ticks",0)+physics,
                             wall_seconds=prior_seconds+perf_counter()-started)
                if current % EVAL_INTERVAL == 0:
                    state["pending_evaluation"] = current
                if stopped:
                    state["status"] = "paused"
                save_json(status,state)
                if old.is_file() and (current-ROLLOUT)%EVAL_INTERVAL:
                    old.unlink()
                    old.with_suffix(".anchor.pt").unlink(missing_ok=True)
                if "pending_evaluation" in state and not stopped:
                    development(env, model, starts["dev"], args.output, status, state)
            if state["status"] == "running":
                state["status"] = "budget"
    except Exception as error:
        state.update(status="failed",error=repr(error))
        raise
    finally:
        state.update(pid=None,wall_seconds=prior_seconds+perf_counter()-started)
        save_json(status,state)


def evaluate(args):
    configure(args)
    plan = dict(checkpoint=str(args.parent),sha256=digest(args.parent),stage=args.stage,town=args.town,split=args.split)
    marker = args.output/"evaluation_plan.json"
    if marker.is_file() and canonical_paths(read(marker), "checkpoint") != plan:
        raise ValueError("Choose a fresh output to evaluate a different checkpoint or split")
    save_json(marker,plan)
    with session(args) as (env,vec,starts):
        model = PPO.load(args.parent,env=vec,device=args.device)
        live, a = score(env,model,starts[args.split],args.output,"live")
        env.preview = None
        fixed, b = score(env,model,starts[args.split],args.output,"fixed",fixed=True)
    save_json(args.output/"paired.json",dict(plan=plan,live=live,fixed=fixed,
              pairs={key:paired(a[key],b[key]) for key in a}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation",required=True)
    for name in ("train","evaluate"):
        p = sub.add_parser(name)
        p.add_argument("output",type=Path)
        p.add_argument("--stage",choices=STAGES,required=True)
        p.add_argument("--parent",type=Path,default=DEFAULT_PARENT)
        p.add_argument("--port",type=int,default=28450)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--town")
        p.add_argument("--monitor",action="store_true")
    sub.choices["train"].add_argument("--steps",type=int,default=65536)
    sub.choices["evaluate"].add_argument("--split",choices=("dev","test"),default="dev")
    args = parser.parse_args()
    if args.operation=="train" and (args.steps < ROLLOUT or args.steps % ROLLOUT):
        parser.error(f"--steps must be a positive multiple of {ROLLOUT}")
    torch.set_num_threads(4)
    (train if args.operation=="train" else evaluate)(args)


if __name__=="__main__":
    main()
