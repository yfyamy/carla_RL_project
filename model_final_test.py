"""Fixed, held-out CARLA benchmark for Studio driving checkpoints."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path

import carla
import numpy as np
import torch

from architecture import training_checkpoint_layers
from carla_env import Route
from driving_contract import PERCEPTION_SIZE
from run_status import write_json
from server_launch import default_server_folder
from train_cli import configuration
from training_options import ALGORITHMS
from training_session import load_studio_policy, make_driving_env, start_worker_server, training_metadata
from worker import Controls, emit


ROOT = Path(__file__).resolve().parent
SCENARIOS = (
    ("Town01", "signal", 0, 0, "clear", (620101, 620102, 620103, 620104)),
    ("Town02", "traffic", 24, 12, "rain", tuple(range(620201, 620207))),
    ("Town05", "traffic", 24, 12, "rain", tuple(range(620501, 620507))),
)
SOURCES = ("oracle", "dio54")
FLEET = ("vehicle.mercedes.sprinter", "vehicle.tesla.model3")
RED = carla.TrafficLightState.Red
GREEN = carla.TrafficLightState.Green
HOLD_SECONDS = 12
MIN_TRAFFIC_SUCCESS = .90


def benchmark_model(checkpoint):
    record = training_metadata(checkpoint) or {}
    algorithm = record.get("algorithm", "PPO")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm}")
    training_checkpoint_layers(checkpoint, algorithm, PERCEPTION_SIZE)
    return algorithm


def fixed_trips(env, kind, seeds):
    """Generate and pin route geometry without consulting a model or live traffic."""
    trips, chosen = [], set()
    for seed in seeds:
        for spawn, waypoints in env.trip_candidates(np.random.default_rng(seed)):
            route = Route(waypoints)
            signals = env.signals_on_route(waypoints, route)
            signal = next((item for item in signals if 18 <= item[0] <= min(65, route.length - 10)), None)
            key = (signal[1], round(signal[2], 2)) if kind == "signal" and signal else waypoints[0].id
            if key in chosen or (kind == "signal" and signal is None):
                continue
            chosen.add(key)
            trips.append((seed, (spawn, waypoints), signal if kind == "signal" else None))
            break
        else:
            raise RuntimeError(f"No eligible {kind} route for seed {seed}.")
    return trips


def cancelled(controls):
    if controls.stop.is_set():
        raise InterruptedError("Final test stopped.")


def run_trial(env, model, controls, scenario, seed, trip, target, condition):
    raw = env.unwrapped
    is_signal = target is not None
    path = trip[1]
    initial_camera_resyncs = raw.camera_resyncs
    row = dict(town=scenario, seed=seed, condition=condition,
               route=[int(waypoint.id) for waypoint in path])
    try:
        observation, _ = env.reset(seed=seed, options={"fixed_trip": trip, "independent_traffic": True})
    except RuntimeError as error:
        if str(error) != "The fixed departure was occupied.":
            raise
        return dict(row, valid=False, outcome=str(error), passed=False)

    def setup_collision(frame):
        return raw.collision_frame is not None and raw.collision_frame <= frame

    first_frame = raw.snapshot.frame
    population = dict(vehicles=len(raw.npcs), pedestrians=len(raw.difficulty.controllers))
    requested_pedestrians = raw.difficulty.settings["pedestrians"]
    if population["vehicles"] != raw.traffic or population["pedestrians"] < requested_pedestrians - 1:
        return dict(row, valid=False, outcome="Requested traffic could not be spawned", passed=False, **population)
    if setup_collision(first_frame):
        return dict(row, valid=False, outcome="Collision before first policy action", passed=False,
                    first_observation_frame=first_frame, collision_frame=raw.collision_frame)
    if is_signal:
        station, lane, road_station, light = target
        raw.world.freeze_all_traffic_lights(True)
        for lamp, _ in raw.lights:
            lamp.set_state(RED if condition == "red_to_green" and lamp.id == light.id else GREEN)
        raw._advance()
        observation = raw._observe()
        first_frame = raw.snapshot.frame
        expected = RED if condition == "red_to_green" else GREEN
        if light.get_state() != expected:
            raise RuntimeError("CARLA did not apply the configured traffic-light phase.")
        row.update(target_stop_m=round(station, 2), signal_lane=list(lane), signal_station_m=round(road_station, 2))
        if setup_collision(first_frame):
            return dict(row, valid=False, outcome="Collision before first policy action", passed=False,
                        first_observation_frame=first_frame, collision_frame=raw.collision_frame)

    bounds = raw.vehicle.bounding_box
    offset = bounds.location.x + bounds.extent.x
    stopped_frames = 0
    held = False
    red_crossings = set()
    red_exposed = set()
    outcome = "Time limit"
    for step in range(raw.max_steps):
        cancelled(controls)
        before = raw.progress + offset
        for distance, _, _, lamp in raw.route_signals:
            if 0 < distance - before <= 25 and lamp.get_state() == RED:
                red_exposed.add(lamp.id)
        action, _ = model.predict(observation, deterministic=True)
        observation, _, ended, timed_out, info = env.step(action)
        after = raw.progress + offset
        if setup_collision(first_frame):
            return dict(row, valid=False, outcome="Collision before first policy action", passed=False,
                        first_observation_frame=first_frame, collision_frame=raw.collision_frame)
        for distance, _, _, lamp in raw.route_signals:
            if before < distance <= after and lamp.get_state() == RED:
                red_crossings.add(lamp.id)
        if info["reason"] in {"Collision", "Off road"}:
            outcome = info["reason"]
            break
        if is_signal and station <= after:
            outcome = "Crossed on " + str(light.get_state()).lower()
            break
        if ended or timed_out:
            outcome = info["reason"]
            break
        if is_signal and condition == "red_to_green" and not held:
            gap = station - after
            stopped_frames = stopped_frames + 1 if 0 < gap <= 12 and abs(raw.speed) <= .30 else 0
            if stopped_frames >= round(HOLD_SECONDS / raw.control_delta):
                held = True
                row["stop_gap_m"] = round(gap, 3)
                light.set_state(GREEN)
                raw._advance()
                observation = raw._observe()

    passed = (outcome == "Goal reached" if not is_signal else
              outcome == "Crossed on green" and (condition != "red_to_green" or held))
    return dict(row, valid=True, outcome=outcome, passed=passed and not red_crossings,
                reached_goal=outcome == "Goal reached", held_for_red=held, steps=step+1,
                red_front_crossings=len(red_crossings), red_signals_encountered=len(red_exposed),
                progress_m=round(raw.progress, 3), collision_frame=raw.collision_frame,
                camera_resyncs=raw.camera_resyncs - initial_camera_resyncs,
                vehicles=len(raw.npcs), pedestrians=len(raw.difficulty.controllers))


def summarize(rows, expected):
    traffic = [row for row in rows if row["condition"] == "traffic" and row["valid"]]
    signals = [row for row in rows if row["condition"] != "traffic" and row["valid"]]
    invalid = sum(not row["valid"] for row in rows)
    collisions = sum(row["outcome"] == "Collision" for row in rows)
    off_road = sum(row["outcome"] == "Off road" for row in rows)
    red = sum(row.get("red_front_crossings", 0) for row in rows)
    goals = sum(row["reached_goal"] for row in traffic)
    passed_signals = sum(row["passed"] for row in signals)
    passed = (traffic and signals and passed_signals == len(signals) and
              goals / len(traffic) >= MIN_TRAFFIC_SUCCESS and not (collisions or off_road or red))
    return dict(verdict="incomplete" if invalid or len(rows) != expected else "pass" if passed else "fail",
                scored=len(traffic) + len(signals), invalid=invalid, traffic_goals=goals,
                traffic_tests=len(traffic), signal_passes=passed_signals, signal_tests=len(signals),
                collisions=collisions, off_road=off_road, red_front_crossings=red)


def run_model_final_test(checkpoint, report_path, options, controls, publish):
    checkpoint, report_path = Path(checkpoint).resolve(), Path(report_path).resolve()
    algorithm = benchmark_model(checkpoint)
    sources = SOURCES if options["perception"] == "both" else (options["perception"],)
    selected_sources = [source for source in sources if not options.get("only_source") or source == options["only_source"]]
    if not selected_sources:
        raise ValueError("The selected source is outside this report's perception settings.")
    smoke = options.get("smoke", False)
    scenarios = SCENARIOS[:2] if smoke else SCENARIOS
    selected_towns = set(options.get("towns") or [scenario[0] for scenario in scenarios])
    per_source = 3 if smoke else sum(len(seeds) * (2 if kind == "signal" else 1)
                                     for _, kind, _, _, _, seeds in scenarios)
    total = len(sources) * per_source
    base_port = options["port"]
    if not 1024 <= base_port <= 65532 - 10 * (len(sources) * len(scenarios) - 1):
        raise ValueError("Choose a local port range with room for all benchmark scenarios.")
    report = dict(schema=1, state="running", suite="smoke" if smoke else "full",
                  checkpoint=str(checkpoint), algorithm=algorithm, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  renderer=options["renderer"], sources=list(sources), dio_traffic_guard=options["dio_traffic_guard"],
                  thresholds=dict(signal_success=1., minimum_traffic_goal_rate=MIN_TRAFFIC_SUCCESS,
                                  collisions=0, off_road=0, red_front_crossings=0),
                  pedestrian_shortfall_allowed=1, traffic_blueprints=list(FLEET),
                  planned_trials=total, backend_runs=[], results=[], summaries={}, invalid_attempts=[])
    if options.get("resume"):
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        for key in ("schema", "suite", "checkpoint_sha256", "renderer", "sources", "dio_traffic_guard",
                    "thresholds", "planned_trials", "traffic_blueprints", "pedestrian_shortfall_allowed"):
            if previous.get(key) != report[key]:
                raise ValueError(f"The saved report has different benchmark settings for {key}.")
        report.update(backend_runs=previous["backend_runs"], results=previous["results"],
                      summaries=previous["summaries"], invalid_attempts=previous.get("invalid_attempts", []))
        if options.get("retry_invalid"):
            superseded = [row for row in report["results"] if row["town"] in selected_towns
                          and row["source"] in selected_sources and not row["valid"]]
            report["invalid_attempts"].extend(superseded)
            report["results"] = [row for row in report["results"] if row not in superseded]
            report["summaries"] = {
                source: summarize([row for row in report["results"] if row["source"] == source], per_source)
                for source in sources
            }
    elif report_path.exists():
        raise ValueError("The report already exists. Choose a new path or use --resume.")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    publish("model_benchmark_report", path=str(report_path))
    completed = len(report["results"])
    local_servers = 0
    try:
        for source in selected_sources:
            rows = [row for row in report["results"] if row["source"] == source]
            finished = {(row["town"], row["seed"], row["condition"]) for row in rows}
            for town, kind, traffic, pedestrians, weather, seeds in scenarios:
                cancelled(controls)
                if town not in selected_towns:
                    continue
                seeds = seeds[:1] if smoke else seeds
                conditions = ("red_to_green", "green") if kind == "signal" else ("traffic",)
                if all((town, seed, condition) in finished for seed in seeds for condition in conditions):
                    continue
                port = base_port + 10 * local_servers
                local_servers += 1
                report["current"] = dict(source=source, town=town, port=port)
                write_json(report_path, report)
                cfg = configuration(dict(checkpoint=str(checkpoint), algorithm=algorithm, observation_source=source,
                                         town=town, port=port, renderer=options["renderer"], server=options["server"],
                                         goal=90, max_steps=900, traffic=traffic, dio_traffic_guard=(
                                             source == "dio54" and options["dio_traffic_guard"]),
                                         difficulty=dict(weather=weather, pedestrians=pedestrians,
                                                         pedestrian_crossing=15, red_light_penalty=25)),
                                    evaluate_only=True)
                cfg["traffic_blueprint_ids"] = FLEET
                # Give the same seeded population extra placement attempts when retrying setup.
                cfg["minimum_pedestrian_spawn_attempts"] = 480 if options.get("retry_invalid") else 0
                with ExitStack() as stack:
                    logs = report_path.parent / report_path.stem / f"{source}-{town}-{port}"
                    logs.mkdir(parents=True, exist_ok=True)
                    client = start_worker_server(cfg, 0, controls, publish, stack, logs)
                    client.set_timeout(25)
                    env = make_driving_env(client, cfg, port, camera=False, cancel=controls.stop.is_set)
                    stack.callback(env.close)
                    env.unwrapped.client.set_timeout(25)
                    raw = env.unwrapped
                    policy, steps = load_studio_policy(checkpoint, cfg, env)
                    report["backend_runs"].append(dict(source=source, town=town, port=port, weather=weather,
                        requested_vehicles=traffic, requested_pedestrians=pedestrians, training_steps=steps,
                        minimum_pedestrian_spawn_attempts=cfg["minimum_pedestrian_spawn_attempts"],
                        carla=client.get_server_version(), inference=raw.inference.backend if raw.inference else "oracle"))
                    write_json(report_path, report)
                    for seed, trip, target in fixed_trips(raw, kind, seeds):
                        for condition in conditions:
                            if (town, seed, condition) in finished:
                                continue
                            cancelled(controls)
                            report["current"].update(seed=seed, condition=condition)
                            write_json(report_path, report)
                            trial = run_trial(env, policy, controls, town, seed, trip, target, condition)
                            trial["source"] = source
                            report["results"].append(trial)
                            completed += 1
                            rows.append(trial)
                            report["summaries"][source] = summarize(rows, per_source)
                            write_json(report_path, report)
                            publish("model_benchmark_trial", route=completed, target=total, source=source,
                                    town=town, condition=condition, reason=trial["outcome"])
        report["state"] = "completed" if completed == total else "partial"
        report.pop("current", None)
    except (InterruptedError, KeyboardInterrupt):
        report["state"] = "stopped"
    except Exception as error:
        report.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(report_path, report)
    publish("model_benchmark_done", path=str(report_path), report_state=report["state"],
            summaries=report["summaries"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--perception", choices=("both", *SOURCES), default="both")
    parser.add_argument("--port", type=int, default=29600)
    parser.add_argument("--renderer", choices=("dx11", "dx12"), default="dx12")
    parser.add_argument("--server", default=str(default_server_folder(ROOT) / "CarlaUE4.exe"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true", help="Retry unscored setup failures when resuming.")
    parser.add_argument("--only-source", choices=SOURCES, help="Resume one perception mode in a separate process.")
    parser.add_argument("--town", choices=[scenario[0] for scenario in SCENARIOS], action="append", dest="towns")
    parser.add_argument("--dio-traffic-guard", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.resume and args.report is None:
        parser.error("--resume requires the path to the existing --report.")
    if args.retry_invalid and not args.resume:
        parser.error("--retry-invalid requires --resume.")
    if args.only_source and not args.resume:
        parser.error("--only-source requires --resume.")
    options = vars(args).copy()
    options["renderer"] = "-" + args.renderer
    torch.set_num_threads(4)
    report_path = args.report or ROOT / "runs" / "model-final-test" / f"{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    try:
        report = run_model_final_test(args.checkpoint, report_path, options, Controls(listen=False), emit)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        emit("error", text=str(error))
        return 2
    return 0 if report["state"] in {"completed", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
