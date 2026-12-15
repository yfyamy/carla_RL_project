"""Frozen-checkpoint Town01 Phase 2 comparison and paired recovery benchmark.

The reservation must be created before scoring. Evaluation-only code: no training.
Run from the repository root with the CARLA/PyTorch environment:

  python -m model_d.phase2_town01 reserve
  python -m model_d.phase2_town01 evaluate --device cuda --port 28350
"""

import argparse
from collections import Counter, defaultdict
import math
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from model_a.__main__ import digest, save_json
from model_a.environment import InvalidCapture, Start
from model_a.routes import build_catalog, load_opendrive_map
from model_a.evaluation import evaluate
from model_d.driving import ScorePolicy
from model_d.driving_env import driving_session


ROOT = Path(__file__).resolve().parents[1]
TOWN = "Town01_Opt"
GOAL_M = 44.0
MAX_STEPS = 150
PORT = 28350
CHECKPOINT = ROOT / "model_d/preserved/baseline_73728/runs/driving/best.zip"
XODR = ROOT / "WindowsNoEditor/CarlaUE4/Content/Carla/Maps/OpenDrive" / f"{TOWN}.xodr"
OUTPUT = ROOT / "results/model_d/town01_phase2"
RESERVATION = OUTPUT / "reservation.json"
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]


def _starts(catalog):
    routes = catalog["test"]["straight"]
    # Reserve extra starts so infrastructure-invalid captures do not reduce the
    # required valid denominator below 24.
    if len(routes) < 32:
        raise RuntimeError(f"Town01 has only {len(routes)} held-out straight stations; need 32")
    indices = np.linspace(0, len(routes) - 1, 32, dtype=int)
    selected = [routes[int(i)] for i in indices]
    if len({r.id for r in selected}) != 32:
        raise RuntimeError("Could not reserve 32 distinct Town01 test routes")
    centered, recovery = [], []
    for i, route in enumerate(selected):
        centered.append(Start(route, 0.0, 0.0, GOAL_M))
        sign = 1 if i % 2 == 0 else -1
        # Balance both sides and both initial heading errors across the same roads.
        offset = -0.65 if i % 2 == 0 else 0.65
        yaw = sign * 6.0
        recovery.append(Start(route, offset, yaw, GOAL_M))
    return centered, recovery


def _start_record(start):
    route = start.route
    return {"route": route.id, "road_ids": list(route.road_ids), "lane_ids": list(route.lane_ids),
            "station_m": round(float(route.start_s), 3), "offset_m": start.offset,
            "yaw_deg": start.yaw, "goal_distance_m": GOAL_M}


def reserve():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if RESERVATION.exists():
        raise FileExistsError(f"Refusing to overwrite frozen Town01 reservation: {RESERVATION}")
    catalog = build_catalog(load_opendrive_map(XODR, TOWN), goal_distance_m=GOAL_M)
    centered, recovery = _starts(catalog)
    save_json(RESERVATION, {
        "protocol": "Town01 paper-comparable straight + separate paired recovery",
        "status": "frozen_before_scoring", "town": TOWN, "xodr_sha256": digest(XODR),
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": digest(CHECKPOINT),
        "vehicle": "vehicle.tesla.model3", "traffic": "none",
        "weather": "ClearNoon (paper weather details not fully specified)",
        "goal_distance_m": GOAL_M, "max_episode_steps": MAX_STEPS,
        "checkpoint_fractions": FRACTIONS, "routes_are_test_split_only": True,
        "straight_gate_definition": "proportional form of Model D fixed-start gate: >=22/24 goals and zero collision/off_road/lane_departure; threshold rounded up for the valid denominator",
        "paper_reference": "Morgado et al. (2025), DOI 10.1007/s43684-025-00102-3",
        "paper_unknowns": ["paper does not publish its exact evaluation start coordinates/count",
                           "exact road segment length and episode time limit are not specified",
                           "weather and exact perturbation distribution are not fully specified"],
        "conditions": {"paper_comparable_centered": [_start_record(x) for x in centered],
                       "robust_recovery": [_start_record(x) for x in recovery]},
        "paired_camera_conditions": ["live_rgb", "fixed_image"],
        "minimum_valid_per_camera_and_condition": 24,
    })
    print(f"Reserved Town01 starts before scoring: {len(centered)} centered + {len(recovery)} recovery")


def _heading_metrics(trace_path, rows):
    by_attempt = defaultdict(list)
    with trace_path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if "heading_error_rad" in event:
                by_attempt[event["attempt"]].append(float(event["heading_error_rad"]))
    for row in rows:
        values = by_attempt.get(row["attempt"], [])
        row["mean_abs_heading_error_deg"] = (float(np.degrees(np.mean(np.abs(values)))) if values else None)
        row["max_abs_heading_error_deg"] = (float(np.degrees(np.max(np.abs(values)))) if values else None)
    return by_attempt


def _eval_condition(env, model, starts, name, fixed):
    trace = OUTPUT / f"{name}.trace.jsonl"
    if trace.exists():
        raise FileExistsError(f"Refusing to overwrite partial or completed trace: {trace}")
    # Inject simulator-side telemetry into trace rows solely for measurement; it is not
    # part of the policy observation or control path.
    original_step = env.step

    def measured_step(action):
        observation, reward, terminated, truncated, info = original_step(action)
        info["heading_error_rad"] = float(env.heading_error)
        info["lane_width_m"] = float(env.lane_width)
        info["progress_m"] = float(env.furthest)
        return observation, reward, terminated, truncated, info

    env.step = measured_step
    began = perf_counter()
    try:
        report = evaluate(env, ScorePolicy(model, False), starts, trace, fixed_image=fixed)
    finally:
        env.step = original_step
    _heading_metrics(trace, report["rows"])
    valid = [r for r in report["rows"] if r["outcome"] != "invalid"]
    outcomes = Counter(r["outcome"] for r in report["rows"])
    checkpoints = [float(r.get("checkpoints", 0)) for r in valid]
    report.update(condition=name, fixed_image=fixed, attempts=len(starts), valid=len(valid),
                  outcomes=dict(outcomes), completion_rate=(outcomes["goal"] / len(starts)),
                  mean_checkpoints=(statistics.mean(checkpoints) if checkpoints else None),
                  mean_speed_mps=(statistics.mean(r["mean_speed_mps"] for r in valid) if valid else None),
                  mean_abs_lateral_m=(statistics.mean(r["mean_abs_lateral_m"] for r in valid) if valid else None),
                  mean_abs_heading_error_deg=(statistics.mean(r["mean_abs_heading_error_deg"] for r in valid
                                                               if r["mean_abs_heading_error_deg"] is not None)
                                              if valid else None),
                  mean_progress_m=(statistics.mean(r["progress_m"] for r in valid) if valid else None),
                  measured_seconds=perf_counter() - began)
    gate_goal_min = math.ceil((22.0 / 24.0) * len(valid))
    safety_failures = sum(outcomes.get(reason, 0) for reason in ("collision", "off_road", "lane_departure"))
    report["straight_gate"] = {"applicable": name.startswith("paper_centered_"),
                               "goal_minimum_for_valid_n": gate_goal_min,
                               "goals": outcomes["goal"], "safety_failures": safety_failures,
                               "passed": (len(valid) >= 24 and outcomes["goal"] >= gate_goal_min
                                          and safety_failures == 0)}
    save_json(OUTPUT / f"{name}.json", report)
    return report


def run(device, port):
    if not RESERVATION.is_file():
        raise RuntimeError("Create and inspect the frozen reservation before evaluating")
    reservation = json.loads(RESERVATION.read_text(encoding="utf-8"))
    if reservation.get("status") != "frozen_before_scoring" or reservation.get("xodr_sha256") != digest(XODR):
        raise RuntimeError("Town01 reservation is missing, not frozen, or its OpenDRIVE source changed")
    if digest(CHECKPOINT) != reservation["checkpoint_sha256"]:
        raise RuntimeError("Frozen best checkpoint hash differs from reserved checkpoint")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    done = OUTPUT / "summary.json"
    if done.exists():
        raise FileExistsError(f"Completed benchmark exists: {done}")
    started = perf_counter()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    all_results = {}
    with driving_session(OUTPUT, port=port, town=TOWN, goal=GOAL_M) as (env, vector):
        # Confirm that live map sampling reproduces the reserved roads/stations exactly.
        live_by_id = {r.id: r for r in env.catalog["test"]["straight"]}
        centered = [Start(live_by_id[s["route"]], s["offset_m"], s["yaw_deg"], GOAL_M)
                    for s in reservation["conditions"]["paper_comparable_centered"]]
        recovery = [Start(live_by_id[s["route"]], s["offset_m"], s["yaw_deg"], GOAL_M)
                    for s in reservation["conditions"]["robust_recovery"]]
        if len(centered) != 32 or len(recovery) != 32:
            raise RuntimeError("The live Town01 route set does not match all 64 reserved starts")
        model = PPO.load(str(CHECKPOINT), env=vector, device=device)
        traffic = [a.type_id for a in env.world.get_actors().filter("vehicle.*")]
        if traffic:
            raise RuntimeError(f"Expected empty-road evaluation, found other vehicles: {traffic}")
        all_results["paper_comparable_centered"] = {}
        for fixed in (False, True):
            label = "fixed_image" if fixed else "live_rgb"
            all_results["paper_comparable_centered"][label] = _eval_condition(
                env, model, centered, f"paper_centered_{label}", fixed)
        all_results["robust_recovery"] = {}
        for fixed in (False, True):
            label = "fixed_image" if fixed else "live_rgb"
            all_results["robust_recovery"][label] = _eval_condition(
                env, model, recovery, f"recovery_{label}", fixed)
    # A validity count below 24 invalidates that primary camera-condition result.
    qualifications = {}
    for condition, camera_rows in all_results.items():
        qualifications[condition] = {camera: {
            "valid_starts": value["valid"],
            "minimum_met": value["valid"] >= 24,
            "mean_checkpoints": value["mean_checkpoints"],
            "completion_rate": value["completion_rate"],
            "outcomes": value["outcomes"],
            "straight_gate": value["straight_gate"],
            "mean_speed_mps": value["mean_speed_mps"],
            "mean_abs_lateral_m": value["mean_abs_lateral_m"],
            "mean_abs_heading_error_deg": value["mean_abs_heading_error_deg"],
            "mean_progress_m": value["mean_progress_m"],
        } for camera, value in camera_rows.items()}
    summary = {"protocol": reservation, "results": qualifications,
               "live_beats_fixed_by_checkpoints": {
                   condition: (camera_rows["live_rgb"]["mean_checkpoints"] > camera_rows["fixed_image"]["mean_checkpoints"])
                   for condition, camera_rows in qualifications.items()},
               "runtime_seconds": perf_counter() - started, "device": device,
               "cuda_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
               "port": port, "complete": True}
    save_json(done, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reserve")
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluate_parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.command == "reserve":
        reserve()
    else:
        run(args.device, args.port)


if __name__ == "__main__":
    main()
