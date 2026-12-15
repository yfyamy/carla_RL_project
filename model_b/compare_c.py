"""Matched 44 m Model C evaluation using the RL Studio DIO-54 observation path.

Importing this module is side-effect free. CARLA starts only when the CLI is
invoked, and then only through the localhost worker launcher.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
RL_ROOT = ROOT if (ROOT / "studio.py").is_file() else ROOT / "RL_project"
DEFAULT_CHECKPOINT = RL_ROOT / "runs" / "ppo_red_stop" / "ppo_red_stop.zip"
DEFAULT_RESERVATION = ROOT / "model_b" / "results" / "final_reservation.json"
MATCHED_MAX_STEPS = 125
MATCHED_STALL_STEPS = 50
MATCHED_STALL_PROGRESS_M = .2


OUTCOME_MAP = {
    "goal reached": "goal",
    "goal": "goal",
    "collision": "collision",
    "off road": "off_road",
    "off_road": "off_road",
    "lane departure": "lane_departure",
    "lane_departure": "lane_departure",
    "stalled": "stalled",
    "time limit": "timeout",
    "timeout": "timeout",
    "invalid": "invalid_capture",
    "invalid capture": "invalid_capture",
    "invalid_capture": "invalid_capture",
}


def normalize_outcome(outcome, *, invalid_reason=None):
    """Normalize RL Studio outcomes for paired comparison with Model A."""
    if invalid_reason:
        return "invalid_capture"
    value = str(outcome or "unknown").strip().lower()
    if value in OUTCOME_MAP:
        return OUTCOME_MAP[value]
    if "collision" in value:
        return "collision"
    if "off road" in value or "off-road" in value:
        return "off_road"
    if "goal" in value or "success" in value:
        return "goal"
    if "stall" in value:
        return "stalled"
    if "time" in value or "timeout" in value:
        return "timeout"
    if "invalid" in value or "capture" in value or "camera" in value:
        return "invalid_capture"
    return "other:" + value.replace(" ", "_")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _trip(start):
    from model_a.routes import materialize_fixed_trip

    # Keep the same route window and pose, rather than letting RL_Project draw a
    # new trip. The route catalog was built at 44 m, and its full window is the
    # Model A evaluation target for that station.
    transform, waypoints = materialize_fixed_trip(start.route, lateral_offset_m=start.offset,
                                                    yaw_offset_deg=start.yaw)
    # Match CameraDrivingEnv's spawn height before the vehicle settles.
    location = transform.location
    location.z = waypoints[0].transform.location.z + .35
    transform.location = location
    return transform, waypoints


def _starts(catalog, protocol, reservation_path):
    if protocol == "legacy-dev":
        from model_a.evaluation import fixed_starts
        starts = list(fixed_starts(catalog, "dev", "straights"))
        if len(starts) != 24:
            raise ValueError(f"Legacy straight evaluation expected 24 starts, got {len(starts)}")
        return starts, {"name": "model_a_legacy_dev_straights", "count": len(starts)}
    from model_b.protocol import final_straight_starts, verify_final_reservation

    reservation_path = Path(reservation_path)
    if not reservation_path.is_file():
        raise FileNotFoundError(f"Final-start reservation is missing: {reservation_path}")
    reservation = json.loads(reservation_path.read_text(encoding="utf-8"))
    verified = verify_final_reservation(catalog, reservation)
    if not verified["passed"]:
        raise ValueError("Runtime map does not reproduce the reserved final starts: "
                         + json.dumps(verified, allow_nan=False))
    starts = final_straight_starts(
        catalog, prior_road_ids=reservation.get("prior_town11_road_ids_checked", ()))
    return starts, {"name": "model_b_reserved_final_straights", "count": len(starts),
                    "reservation": str(reservation_path), "verification": verified}


def _capture_error(error):
    message = str(error)
    known = ("did not deliver scheduled camera frame", "skipped expected camera frame",
             "fixed departure was occupied", "camera", "sensor bundle")
    return message if any(key in message.lower() for key in known) else None


def _reference_tesla_geometry(world, drive, run):
    """Measure static Model 3 geometry on the same server before a large-map load."""
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    for pose in world.get_map().get_spawn_points()[:8]:
        car = world.try_spawn_actor(blueprint, pose)
        if car is None:
            continue
        try:
            settings = world.get_settings()
            if settings.synchronous_mode:
                world.tick(10.)
            else:
                world.wait_for_tick(10.)
            geometry = drive.ego_geometry(car)
            run.geometry(geometry)
            return geometry
        except ValueError:
            continue
        finally:
            car.destroy()
    raise RuntimeError("Could not calibrate the same-server Tesla Model 3 before loading Town11")


def _matched_perception_class(base, drive, run, reference):
    class MatchedPerception(base):
        geometry_fallback_count = 0
        invalid_geometry_example = None
        pending_start = None

        def _find_trip(self, fixed_trip=None):
            if self.pending_start is not None and self.map.name.rsplit("/", 1)[-1] in {"Town11", "Town11_Opt"}:
                from model_b.sim import stream_start
                # reset() has already destroyed the previous car and its
                # cameras; do not unload their tiles with live actors attached.
                stream_start(self.world, self.pending_start)
            return super()._find_trip(fixed_trip)

        def _warmup(self):
            self._next_camera_bundle()
            geometry = drive.ego_geometry(self.vehicle)
            try:
                dimensions = run.geometry(geometry)
            except ValueError:
                # Large-map origin rebasing can make wheel world coordinates
                # incompatible with the actor's global position. Verify the
                # rigid body identity before reusing its measured dimensions.
                static_fields = ("rear_x_m", "nose_x_m", "half_width_m", "mass_kg")
                if (reference is None or self.vehicle.type_id != "vehicle.tesla.model3"
                        or not all(math.isclose(geometry[key], reference[key], abs_tol=.002)
                                   for key in static_fields)
                        or geometry["max_front_steer_deg"] != reference["max_front_steer_deg"]):
                    raise
                self.geometry_fallback_count += 1
                self.invalid_geometry_example = geometry
                dimensions = run.geometry(reference)
            self.steering_limit = min(1., 55. / max(geometry["max_front_steer_deg"]))
            self.tracker = run.StereoFootprint(dimensions, self.inference.footprint)
            self._advance()
    return MatchedPerception


def _trial(env, policy, start, index, seed):
    raw = env.unwrapped
    row = {"trial": int(index), "route_id": str(start.route.id),
           "road_ids": [int(value) for value in start.route.road_ids],
           "lane_ids": [int(value) for value in start.route.lane_ids],
           "station_m": float(start.route.station_m),
           "offset_m": float(start.offset), "yaw_deg": float(start.yaw),
           "condition": ("centered" if start.offset == 0. and start.yaw == 0.
                         else "left_perturbed" if start.offset < 0. else "right_perturbed"),
           "seed": int(seed), "valid": False}
    begins = perf_counter()
    initial_resyncs = int(raw.camera_resyncs)
    frame_before = None
    step_count = 0
    perception_ms = []
    lateral_samples = []
    requested_actions = []
    info = {}
    outcome = "invalid_capture"
    error_text = None
    invalid_reason = None
    base_outcome = None
    stall_steps = 0
    stall_anchor = None
    try:
        raw.pending_start = start
        observation, info = env.reset(seed=seed, options={"fixed_trip": _trip(start)})
        frame_before = int(raw.snapshot.frame)
        stall_anchor = float(info.get("progress", 0.))
        if int(raw.camera_resyncs) != initial_resyncs:
            error_text = "Camera resynchronization during reset invalidated the attempt"
            invalid_reason = "camera_resync_invalid"
        elif raw.collision_frame is not None and raw.collision_frame <= frame_before:
            error_text = "Collision before first policy action"
            invalid_reason = "setup_collision"
            outcome = "invalid_capture"
        else:
            outcome = "timeout"
            for _ in range(MATCHED_MAX_STEPS):
                action, _ = policy.predict(observation, deterministic=True)
                action = [float(action[0]), float(action[1])]
                requested_actions.append(action)
                previous_frame = int(raw.snapshot.frame)
                result = env.step(action)
                observation, _, terminated, truncated, info = result
                step_count += 1
                current_frame = int(raw.snapshot.frame)
                if int(raw.camera_resyncs) != initial_resyncs:
                    outcome = "invalid_capture"
                    error_text = "Camera resynchronization invalidated the attempt"
                    invalid_reason = "camera_resync_invalid"
                    break
                if current_frame - previous_frame != int(raw.ticks_per_action):
                    outcome = "invalid_capture"
                    error_text = (f"World advanced {current_frame - previous_frame} frames for one action; "
                                  f"expected {raw.ticks_per_action}")
                    invalid_reason = "frame_delta_invalid"
                    break
                if info.get("perception_ms") is not None:
                    perception_ms.append(float(info["perception_ms"]))
                if info.get("lane") is not None:
                    lateral_samples.append(abs(float(info["lane"])))
                base_reason = info.get("reason", getattr(raw, "reason", "unknown"))
                base_outcome = normalize_outcome(base_reason)
                # Align Model A's explicit half-lane-width departure terminal.
                # The reported lane and route width are both metres. Apply outcome
                # priority in the same order across the two simulators.
                width = max(float(getattr(raw, "lane_width", 3.5)), 1.)
                progress = float(info.get("progress", getattr(raw, "progress", 0.)))
                if progress >= stall_anchor + MATCHED_STALL_PROGRESS_M:
                    stall_anchor = progress
                    stall_steps = 0
                else:
                    stall_steps += 1
                if base_outcome == "collision":
                    outcome = "collision"
                elif base_outcome == "off_road":
                    outcome = "off_road"
                elif abs(float(info.get("lane", 0.))) >= .5 * width:
                    outcome = "lane_departure"
                elif float(info.get("length", getattr(raw.route, "length", 0.))) - progress < 2.5:
                    outcome = "goal"
                elif stall_steps >= MATCHED_STALL_STEPS:
                    outcome = "stalled"
                elif step_count >= MATCHED_MAX_STEPS:
                    outcome = "timeout"
                else:
                    outcome = "driving"
                if outcome != "driving" or terminated or truncated:
                    break
            row["valid"] = outcome != "invalid_capture"
    except (RuntimeError, TimeoutError) as error:
        capture_error = _capture_error(error)
        if capture_error is None:
            raise
        error_text = capture_error
        invalid_reason = ("occupied_spawn" if "fixed departure was occupied" in capture_error.lower()
                          else "camera_resync_invalid")
        outcome = "invalid_capture"

    row.update({
        "outcome": outcome,
        "native_outcome": normalize_outcome(base_outcome) if base_outcome is not None else None,
        "error": error_text,
        "invalid_reason": invalid_reason,
        "steps": int(step_count),
        "route_m": float(getattr(getattr(raw, "route", None), "length", start.route.length_m)),
        "progress_m": float(info.get("progress", getattr(raw, "progress", 0.))),
        "mean_abs_lateral_m": (sum(lateral_samples) / len(lateral_samples)
                                if lateral_samples else abs(float(info.get("lane", 0.)))),
        "speed_kmh": float(info.get("speed", 0.)),
        "return": float(info.get("return", getattr(raw, "total_reward", 0.))),
        "camera_resyncs": int(raw.camera_resyncs) - initial_resyncs,
        "first_frame": frame_before,
        "last_frame": int(raw.snapshot.frame) if getattr(raw, "snapshot", None) is not None else None,
        "elapsed_seconds": float(perf_counter() - begins),
        "simulated_seconds": (float(raw.snapshot.frame - frame_before) * .05
                              if frame_before is not None and getattr(raw, "snapshot", None) is not None else 0.),
        "decision_seconds": float(getattr(raw, "control_delta", .2)),
        "tick_seconds": .05,
        "ticks_per_action": int(round(float(getattr(raw, "control_delta", .2)) / .05)),
        "mean_perception_ms": float(sum(perception_ms) / len(perception_ms)) if perception_ms else None,
        "action_first": requested_actions[0] if requested_actions else None,
        "action_last": requested_actions[-1] if requested_actions else None,
    })
    return row


def run_comparison(output, checkpoint=DEFAULT_CHECKPOINT, port=29720, town=None,
                   protocol="legacy-dev", reservation=DEFAULT_RESERVATION, quality="Low"):
    """Launch one local DIO-54 worker and score matched starts; caller controls lifecycle."""
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model C checkpoint not found: {checkpoint}")
    if not 1024 <= int(port) <= 65532:
        raise ValueError("Choose a localhost port in 1024..65532")
    if quality not in {"Low", "Epic"}:
        raise ValueError("Quality must be Low or Epic")
    town = town or ("Town11" if protocol == "reserved-final" else "Town03_Opt")
    if protocol == "reserved-final" and town.rsplit("/", 1)[-1] not in {"Town11", "Town11_Opt"}:
        raise ValueError("The reserved final-start protocol requires Town11 or Town11_Opt")
    if town.rsplit("/", 1)[-1] == "Town11_Opt":
        town = "Town11"

    sys.path.insert(0, str(RL_ROOT))
    from architecture import training_checkpoint_layers
    from driving_contract import PERCEPTION_SIZE
    from model_a.routes import build_catalog
    from model_a.runtime import server
    from training_options import REWARD_DEFAULTS
    from training_perception import PerceptionEnv, drive, run
    from training_session import load_studio_policy, training_metadata

    metadata = training_metadata(checkpoint)
    if not metadata:
        raise ValueError("Checkpoint needs its schema 2 run.json metadata")
    algorithm = metadata.get("algorithm", "PPO")
    if algorithm != "PPO":
        raise ValueError("The matched Model C adapter currently supports continuous PPO checkpoints only")
    layers = training_checkpoint_layers(checkpoint, algorithm, PERCEPTION_SIZE)
    # This baseline checkpoint was trained with the 29-float oracle contract;
    # evaluate it through the requested DIO-54 input path and report the source gap.
    if metadata.get("observation_source") not in {"oracle", "dio54"}:
        raise ValueError("Checkpoint metadata does not use the supported 29-value observation contract")

    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "model_c_compare.json"
    report = {"schema": 1, "state": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": protocol, "town": town, "checkpoint": str(checkpoint),
              "checkpoint_sha256": _sha256(checkpoint), "algorithm": algorithm,
              "checkpoint_observation_source": metadata.get("observation_source"),
              "evaluation_observation_source": "dio54", "checkpoint_layers": layers,
              "renderer": "dx12", "renderer_quality": quality,
              "renderer_quality_matches_primary": quality == "Low",
              "max_steps": MATCHED_MAX_STEPS, "stall_steps": MATCHED_STALL_STEPS,
              "stall_progress_threshold_m": MATCHED_STALL_PROGRESS_M,
              "traffic_guard": False, "traffic": 0, "pedestrians": 0,
              "results": [], "setup_retries": [], "summary": {}, "backend": None}
    _write_report(report_path, report)
    started = perf_counter()
    try:
        boot_town = "Town03_Opt" if town in {"Town11", "Town11_Opt"} else town
        with ExitStack() as stack:
            client, _pid = stack.enter_context(server(int(port), boot_town, "dx12", quality, output))
            reference = None
            if town in {"Town11", "Town11_Opt"}:
                from model_b.sim import configure_streaming
                reference = _reference_tesla_geometry(client.get_world(), drive, run)
                report["same_server_geometry_reference"] = reference
                client.set_timeout(180.)
                world = client.load_world("/Game/Carla/Maps/Town11/Town11")
                configure_streaming(world)
                client.set_timeout(25.)
            client.set_timeout(25.)
            difficulty = {"weather": "clear", "traffic_lights": "off", "pedestrians": 0,
                          "pedestrian_crossing": 0, "red_light_penalty": 0.}
            env_class = _matched_perception_class(PerceptionEnv, drive, run, reference)
            env = env_class(client, source="dio54", traffic=0, traffic_port=port + 3,
                                difficulty=difficulty, dio_traffic_guard=False, town=town,
                                goal_distance=44, max_steps=MATCHED_MAX_STEPS, camera=False,
                                rewards=REWARD_DEFAULTS)
            stack.callback(env.close)
            catalog = build_catalog(env.map, goal_distance_m=44.)
            starts, plan = _starts(catalog, protocol, reservation)
            report.update(start_plan=plan, route_catalog_counts={
                split: {geometry: len(catalog[split][geometry]) for geometry in catalog[split]}
                for split in ("train", "dev", "test")})
            policy, steps = load_studio_policy(checkpoint, metadata, env)
            raw = env.unwrapped
            report.update(checkpoint_steps=int(steps), map=env.map.name,
                          backend=raw.inference.backend,
                          inference_fallback_reason=raw.inference.fallback_reason,
                          control_delta_seconds=float(raw.control_delta),
                          fixed_delta_seconds=.05, ticks_per_action=raw.ticks_per_action)
            _write_report(report_path, report)
            for index, start in enumerate(starts):
                row = _trial(env, policy, start, index, 910000 + index)
                if not row["valid"] and not row["steps"] and row["invalid_reason"] == "camera_resync_invalid":
                    # A setup-only camera failure produced no scored decisions.
                    # Retain its record and repeat the identical plan once.
                    report["setup_retries"].append(row)
                    _write_report(report_path, report)
                    row = _trial(env, policy, start, index, 910000 + index)
                row["backend"] = raw.inference.backend
                report["results"].append(row)
                report["geometry_fallback_count"] = raw.geometry_fallback_count
                report["last_invalid_geometry_example"] = raw.invalid_geometry_example
                counts = Counter(r["outcome"] for r in report["results"])
                report["summary"] = {"attempts": len(report["results"]), "outcomes": dict(counts),
                                      "goals": counts.get("goal", 0),
                                      "valid": sum(bool(r["valid"]) for r in report["results"]),
                                      "invalid": sum(not bool(r["valid"]) for r in report["results"]),
                                      "mean_progress_fraction": _mean(
                                          float(r["progress_m"]) / max(float(r["route_m"]), 1e-9)
                                          for r in report["results"] if r["valid"])}
                _write_report(report_path, report)
            report["state"] = "completed"
    except BaseException as error:
        report["state"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["elapsed_seconds"] = float(perf_counter() - started)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_report(report_path, report)
    return report


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for report and CARLA logs")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=29720)
    parser.add_argument("--town", help="CARLA map; defaults by protocol")
    parser.add_argument("--protocol", choices=("legacy-dev", "reserved-final"), default="legacy-dev")
    parser.add_argument("--reservation", type=Path, default=DEFAULT_RESERVATION)
    parser.add_argument("--quality", choices=("Low", "Epic"), default="Low")
    args = parser.parse_args(argv)
    run_comparison(args.output, args.checkpoint, args.port, args.town, args.protocol,
                   args.reservation, args.quality)


if __name__ == "__main__":
    main()
