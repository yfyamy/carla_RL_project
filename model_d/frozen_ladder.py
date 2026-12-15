"""Evaluate the original development-selected Model D without training."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

from model_a.environment import Start
from model_a.routes import load_opendrive_map
from model_a.runtime import server

from .continuation import DEFAULT_PARENT, MAPS, CurriculumEnv, round_robin, route_options, score
from .phase2_curriculum import read, sha256, write_atomic


OUTPUT = Path("results/model_d/frozen_ladder")
TOWN01 = Path("results/model_d/town01_phase2/summary.json")
GENTLE = Path("model_d/continuations/phase2_campaign/test_comparison/gentle/comparison.json")
CHECKPOINT_SHA = "ecab2eb6450630ac355e9977574e76ab4403faf2cce12c3b4a47030c84a22066"
THRESHOLD = .75
STAGES = (
    ("straight", "Town01_Opt", ("centered",)),
    ("recovery", "Town01_Opt", ("perturbed",)),
    ("gentle", "Town05_Opt", ("left", "right")),
    ("moderate", "Town10HD_Opt", ("left", "right")),
    ("sharp", "Town10HD_Opt", ("left", "right")),
    ("s_curve", "Town07_Opt", ("left", "right")),
    ("mixed", "Town10HD_Opt", ("left", "right")),
    ("intersection", "Town10HD_Opt", ("straight", "left", "right")),
    ("traffic", "Town10HD_Opt", ("straight", "left", "right")),
)


def road_starts(road_map, stage, directions):
    bins = route_options(road_map, stage)
    starts = {}
    for side in directions:
        stations = {}
        for route in bins[side]:
            if stage != "sharp" or route.goal_distance_m == 44:
                stations.setdefault(route.station_key, route)
        routes = round_robin(stations.values())
        starts[side] = []
        for number, route in enumerate(routes):
            yaw = 6. if number % 2 == 0 else -6.
            starts[side].extend(Start(route, offset, heading) for offset, heading in
                                ((0., 0.), (-.65, yaw), (.65, -yaw)))
    return starts


def route_identity(starts):
    return {side: [{**s.route.metadata(), "offset": s.offset, "yaw": s.yaw} for s in variants]
            for side, variants in starts.items()}


def key(plan):
    return {side: [(row["id"], row["waypoint_ids"], row["offset"], row["yaw"]) for row in rows]
            for side, rows in plan.items()}


def reserve(output):
    marker = output / "reservation.json"
    if marker.exists():
        prior = read(marker)
        if "gentle_source_sha256" in prior:
            return prior
        if (output / "summary.json").exists():
            raise RuntimeError("Cannot revise the protocol after scoring begins")
    stages = {}
    maps = {}
    for stage, town, directions in STAGES[3:7]:
        xodr = MAPS / f"{town}.xodr"
        if town not in maps:
            maps[town] = load_opendrive_map(xodr, town)
        starts = road_starts(maps[town], stage, directions)
        stages[stage] = {"town": town, "xodr_sha256": sha256(xodr), "starts": route_identity(starts)}
    plan = {"checkpoint": str(DEFAULT_PARENT.resolve()), "checkpoint_sha256": CHECKPOINT_SHA,
            "checkpoint_selection": "Original seed 42 selected at 73,728 decisions by Town03 development ranking.",
            "threshold": THRESHOLD, "vehicle": "vehicle.tesla.model3", "weather": "ClearNoon",
            "camera": "Deterministic live RGB and matched fixed-image negative control",
            "town01_source": str(TOWN01.resolve()), "town01_source_sha256": sha256(TOWN01),
            "gentle_source": str(GENTLE.resolve()), "gentle_source_sha256": sha256(GENTLE),
            "stages": stages}
    write_atomic(marker, plan)
    return plan


def previous_town01(report, source_name):
    result = {}
    prefix = "paper_centered" if source_name == "paper_comparable_centered" else "recovery"
    for camera, old_camera in (("live", "live_rgb"), ("fixed", "fixed_image")):
        row = report["results"][source_name][old_camera]
        metrics = {"goals": row["outcomes"].get("goal", 0), "valid": row["valid_starts"],
                   "attempts": len(report["protocol"]["conditions"][source_name]),
                   "outcomes": row["outcomes"], "checkpoint_score": row["mean_checkpoints"],
                   "mean_abs_lateral_m": row["mean_abs_lateral_m"],
                   "mean_abs_heading_deg": row["mean_abs_heading_error_deg"],
                   "mean_speed_mps": row["mean_speed_mps"], "mean_progress_m": row["mean_progress_m"]}
        stem = TOWN01.parent / f"{prefix}_{old_camera}"
        result[camera] = enrich(metrics, read(stem.with_suffix(".json")), stem.with_suffix(".trace.jsonl"))
    return result


def enrich(metrics, report, trace):
    rows = report["rows"]
    by_pose = {}
    for row in rows:
        pose = f"{row['offset_m']:+.2f} m / {row['yaw_deg']:+.0f} deg"
        by_pose.setdefault(pose, Counter())[row["outcome"]] += 1
    action_rows = 0
    action_changes = 0
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            action_rows += 1
            action_changes += row["applied_action"] != row["requested_action"]
    return {**metrics, "by_pose": by_pose, "action_rows": action_rows, "action_changes": action_changes,
            "evaluation_seconds": report["seconds"], "physics_ticks": report["physics_ticks"],
            "transitions": report["transitions"],
            "failures": [{k: row[k] for k in ("attempt", "route", "outcome", "offset_m", "yaw_deg",
                                             "progress_m", "lateral_m", "heading_error_deg") if k in row}
                         for row in rows if row["outcome"] != "goal"]}


def archived_metrics(directory, side, modes):
    return {camera: enrich(metrics, read(directory / f"{camera}_{side}.json"),
                           directory / f"{camera}_{side}.trace.jsonl")
            for camera, metrics in modes.items()}


def score_stage(output, stage, directions, plan, model, port):
    town = plan["town"]
    if sha256(MAPS / f"{town}.xodr") != plan["xodr_sha256"]:
        raise RuntimeError("The archived evaluation map differs from the route reservation")
    if any(len(plan["starts"][side]) < 24 for side in directions):
        return None
    output.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(town=town, stage=stage, max_episode_steps=250 if stage == "mixed" else
                           200 if stage in ("sharp", "s_curve") else 150, train_goal_m=None,
                           train_centering_scale=1., speed_penalty=0., camera_period=0., weather="ClearNoon",
                           numeric_only=False, monitor=False)
    with server(port, town, "dx12", "Low", output) as (client, _):
        starts = road_starts(client.get_world().get_map(), stage, directions)
        if key(route_identity(starts)) != key(plan["starts"]):
            raise RuntimeError("Live route identities differ from the frozen reservation")
        env = CurriculumEnv(client, {}, args, output)
        try:
            modes = {}
            for camera in ("live", "fixed"):
                metrics, reports = score(env, model, starts, output, camera, fixed=camera == "fixed")
                modes[camera] = {side: enrich(metrics[side], reports[side],
                                             output / f"{camera}_{side}.trace.jsonl") for side in directions}
        finally:
            env.close()
    return {side: {camera: modes[camera][side] for camera in modes} for side in directions}


def passed(metrics):
    return metrics["valid"] == metrics["attempts"] and metrics["valid"] >= 24 and (
        metrics["goals"] / metrics["valid"] >= THRESHOLD)


def run(output, plan, port, device, one_stage):
    if plan["checkpoint_sha256"] != CHECKPOINT_SHA or sha256(DEFAULT_PARENT) != CHECKPOINT_SHA:
        raise RuntimeError("The original development-selected checkpoint hash does not match")
    if sha256(TOWN01) != plan["town01_source_sha256"]:
        raise RuntimeError("The reused Town01 source changed since reservation")
    town01 = read(TOWN01)
    if town01["protocol"]["checkpoint_sha256"] != CHECKPOINT_SHA or not town01["complete"]:
        raise RuntimeError("Need complete Town01 results from the same frozen checkpoint")
    gentle = read(GENTLE)
    if sha256(GENTLE) != plan["gentle_source_sha256"] or gentle["baseline_checkpoint_sha256"] != CHECKPOINT_SHA:
        raise RuntimeError("Need the archived gentle-bend comparison from the same frozen checkpoint")
    marker = output / "summary.json"
    summary = {"status": "running", "checkpoint_sha256": CHECKPOINT_SHA, "threshold": THRESHOLD,
               "highest_stage": None, "categories": [dict(stage=stage, category=side, town=town,
               status="unrun") for stage, town, sides in STAGES for side in sides]}
    prior = read(marker, {})
    if prior.get("checkpoint_sha256") == CHECKPOINT_SHA:
        prior_rows = {(row["stage"], row["category"]): row for row in prior["categories"]
                      if row["status"] == "complete"}
        for row in summary["categories"]:
            row.update(prior_rows.get((row["stage"], row["category"]), {}))
    model = None
    for stage, town, directions in STAGES:
        cohorts = [row for row in summary["categories"] if row["stage"] == stage]
        cached = all(row["status"] == "complete" for row in cohorts)
        if cached and stage in plan["stages"]:
            results = {row["category"]: archived_metrics(output / stage, row["category"],
                       {camera: row[camera] for camera in ("live", "fixed")}) for row in cohorts}
        elif stage in ("straight", "recovery"):
            source = "paper_comparable_centered" if stage == "straight" else "robust_recovery"
            results = {directions[0]: previous_town01(town01, source)}
        elif stage == "gentle":
            results = {side: archived_metrics(GENTLE.parent / "baseline", side,
                       {camera: gentle["baseline"][camera][side] for camera in ("live", "fixed")})
                       for side in directions}
        elif stage in plan["stages"]:
            if model is None:
                model = PPO.load(DEFAULT_PARENT, device=device)
            results = score_stage(output / stage, stage, directions, plan["stages"][stage], model, port)
        else:
            results = None
        if results is None:
            summary.update(status="protocol_required", next_stage=stage)
            write_atomic(marker, summary)
            return
        for row in cohorts:
            row.update(results[row["category"]], status="complete")
            if not cached and stage in plan["stages"]:
                row["inference_device"] = device
            row["threshold_met"] = passed(row["live"])
        if not all(row["threshold_met"] for row in cohorts):
            status = ("insufficient_valid_attempts" if any(row["live"]["valid"] != row["live"]["attempts"]
                       for row in cohorts) else "stopped_at_threshold")
            summary.update(status=status, stopped_stage=stage)
            write_atomic(marker, summary)
            return
        summary["highest_stage"] = stage
        if one_stage and not cached and stage in plan["stages"]:
            summary["status"] = "stage_complete"
            write_atomic(marker, summary)
            return
        write_atomic(marker, summary)
    summary["status"] = "complete"
    write_atomic(marker, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--port", type=int, default=28470)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--one-stage", action="store_true", help="Launch at most one new CARLA stage per process")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = reserve(args.output)
    for stage, config in plan["stages"].items():
        print(stage, config["town"], {side: len(rows) for side, rows in config["starts"].items()}, flush=True)
    if not args.plan_only:
        run(args.output, plan, args.port, args.device, args.one_stage)


if __name__ == "__main__":
    main()
