"""Resumable offline-orchestration CLI for Model D Phase 2 stages.

This file is only the orchestrator; it delegates every simulator operation to
``model_d.continuation``. It never constructs CARLA or loads a PPO model itself.
See ``python -m model_d.phase2_curriculum --help`` for the safe launch command.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("model_d/preserved/baseline_73728/runs/driving/best.zip")
STAGES = ("straight", "gentle", "moderate", "sharp", "s_curve", "mixed")
CURVES = ("left", "right")
SAFETY = ("collision", "off_road", "lane_departure")
ROLLOUT = 512
EVAL_INTERVAL = 8192


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return default


def canonical_paths(record, *keys):
    """Compare recorded file locations through workspace compatibility junctions."""
    result = dict(record or {})
    for key in keys:
        if result.get(key):
            result[key] = str(Path(result[key]).resolve())
    return result


def write_atomic(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def event(path: Path, kind: str, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value):
    return float(value) if isinstance(value, (int, float)) else None


def rank(geometry):
    """Mirror continuation.rank() so development selection is auditable."""
    focus = ("straight",) if set(geometry) == {"straight"} else CURVES
    if any(not isinstance(geometry.get(key), dict) or
           geometry[key].get("valid") != geometry[key].get("attempts") for key in geometry):
        return None
    failures = sum(int(row.get("outcomes", {}).get(reason, 0) or 0)
                   for row in geometry.values() for reason in SAFETY)
    normalized = [number(geometry[key].get("completion")) or 0. for key in focus]
    checkpoints = sum(number(row.get("checkpoint_score")) or 0. for row in geometry.values())
    goals = sum(int(row.get("goals", 0) or 0) for row in geometry.values())
    qualified = all(value >= (.95 if focus == ("straight",) else .80) for value in normalized)
    return (int(qualified), min(normalized), goals, -failures, checkpoints)


def curve_gate(geometry):
    return (all(isinstance(geometry.get(name), dict) for name in CURVES)
            and all(geometry[name].get("valid") == geometry[name].get("attempts")
                    and number(geometry[name].get("completion")) is not None
                    and number(geometry[name].get("completion")) >= .80 for name in CURVES))


def straight_delta(state):
    before, after = state.get("initial_development", {}), state.get("latest_evaluation", {})
    old, new = before.get("straight", {}), after.get("straight", {})
    old_completion, new_completion = number(old.get("completion")), number(new.get("completion"))
    old_score, new_score = number(old.get("checkpoint_score")), number(new.get("checkpoint_score"))
    if None in (old_completion, new_completion, old_score, new_score):
        return {"measurable": False, "major_regression": None}
    completion_delta, score_delta = new_completion - old_completion, new_score - old_score
    # Report-only guardrail: more than 10 pp completion loss or 0.5/5 checkpoints.
    return {"measurable": True, "completion_delta": completion_delta,
            "checkpoint_delta": score_delta,
            "major_regression": completion_delta < -.10 or score_delta < -.50,
            "criterion": "completion drop > 0.10 or checkpoint-score drop > 0.50/5"}


def recent_gain(run_dir: Path, state):
    """Allow a finite budget extension only for an observable recent gain."""
    events = []
    try:
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8-sig").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event", row.get("kind")) == "evaluation" and isinstance(row.get("geometry"), dict):
                values = [number(row["geometry"].get(k, {}).get("checkpoint_score"))
                          for k in CURVES if isinstance(row["geometry"].get(k), dict)]
                values = [value for value in values if value is not None]
                if values:
                    events.append({"steps": int(row.get("steps", 0) or 0), "curve_mean": sum(values) / len(values)})
    except OSError:
        pass
    recent_delta = (events[-1]["curve_mean"] - events[-2]["curve_mean"] if len(events) >= 2 else None)
    latest_step = events[-1]["steps"] if events else None
    last_best = (int(state.get("best_step", -1) or 0) > 0
                 and latest_step is not None and latest_step - int(state.get("best_step", 0)) <= EVAL_INTERVAL)
    return {"meaningful": bool((recent_delta is not None and recent_delta >= .10) or last_best),
            "recent_curve_checkpoint_delta": recent_delta, "recent_best_within_one_eval": last_best,
            "events_seen": len(events)}


def active_pid(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(0x1000, 0, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION only
        if not handle:
            # ERROR_INVALID_PARAMETER means the process no longer exists.
            # Other errors remain unknown, so fail closed against double-launch.
            return ctypes.get_last_error() != 87
        try:
            code = ctypes.c_uint32()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError):
        return True


def run_worker(command, cwd: Path, log_path: Path, *, stop_dir: Path | None = None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write("\n$ " + subprocess.list2cmdline([str(x) for x in command]) + "\n")
        log.flush()
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", bufsize=1)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
        except KeyboardInterrupt:
            if stop_dir is None:
                # The evaluation command has no rollout-boundary STOP hook.
                # Let it finish rather than leave a cached partial test report.
                print("Evaluation has no safe-stop marker; waiting for this paired test to finish.", flush=True)
            else:
                marker = stop_dir / "STOP"
                marker.write_text("safe pause requested by phase2_curriculum\n", encoding="utf-8")
                print(f"Wrote safe STOP marker: {marker}; waiting for a rollout/checkpoint boundary.", flush=True)
            try:
                process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                print("Worker has not reached its safe stop boundary after 5 minutes; leaving it alive.", flush=True)
                return None
            return 130
        return process.wait()


def continuation_command(operation, output, stage, parent, seed, *, town, steps=None,
                         device="cuda", port=28450, split="test"):
    command = [sys.executable, "-B", "-u", "-m", "model_d.continuation", operation,
               str(output), "--stage", stage, "--parent", str(parent), "--town", town,
               "--seed", str(seed), "--port", str(port), "--device", device]
    if operation == "train":
        command.extend(("--steps", str(steps), "--monitor"))
    else:
        command.extend(("--split", split))
    return command


def town_for(stage):
    return "Town07_Opt" if stage == "s_curve" else "Town05_Opt"


def protocol_signature(path: Path, split="test"):
    protocol = read(path)
    if not isinstance(protocol, dict):
        return None
    rows = protocol.get(split, {})
    if not isinstance(rows, dict):
        return None
    return {category: sorted((str(item.get("id", item.get("route", ""))),
                              round(float(item.get("offset", 0.)), 6),
                              round(float(item.get("yaw", 0.)), 6))
                             for item in variants)
            for category, variants in rows.items() if isinstance(variants, list)}


def require_valid_pairs(path: Path):
    paired = read(path / "paired.json")
    if not isinstance(paired, dict):
        raise RuntimeError(f"Missing completed paired evaluation artifact: {path / 'paired.json'}")
    for camera in ("live", "fixed"):
        mapping = paired.get(camera)
        if not isinstance(mapping, dict) or not mapping:
            raise RuntimeError(f"{path} lacks {camera} evaluation results")
        for category, metrics in mapping.items():
            if not isinstance(metrics, dict):
                raise RuntimeError(f"Malformed {camera}/{category} evaluation results in {path}")
            if metrics.get("valid") != metrics.get("attempts"):
                raise RuntimeError(f"Invalid {camera}/{category} evaluation captures in {path}")
    return paired


def evaluate_pair(args, campaign, stage, selected):
    town = town_for(stage)
    evaluation_root = args.output_root / "test_comparison" / stage
    baseline_dir = evaluation_root / "baseline"
    selected_dir = evaluation_root / "selected"
    for directory, checkpoint in ((baseline_dir, args.baseline), (selected_dir, selected)):
        marker = directory / "evaluation_plan.json"
        prior = read(marker)
        expected_parent = str(checkpoint.resolve())
        if prior and (canonical_paths(prior, "checkpoint").get("checkpoint") != expected_parent or prior.get("stage") != stage
                      or prior.get("town") != town or prior.get("split") != "test"):
            raise RuntimeError(f"Refusing to reuse mismatched evaluation directory: {directory}")
        command = continuation_command("evaluate", directory, stage, checkpoint.resolve(), args.seed,
                                       town=town, device=args.device, port=args.port, split="test")
        event(args.output_root / "runner_events.jsonl", "evaluation_start", stage=stage,
              role="baseline" if directory == baseline_dir else "selected", checkpoint=str(checkpoint))
        rc = run_worker(command, ROOT, args.output_root / "runner.log")
        if rc != 0:
            raise RuntimeError(f"{stage} {directory.name} evaluation command failed (exit {rc})")
        require_valid_pairs(directory)
    first = protocol_signature(baseline_dir / "protocol.json")
    second = protocol_signature(selected_dir / "protocol.json")
    if first is None or second is None or first != second:
        raise RuntimeError(f"Baseline/selected Town test starts differ for stage {stage}")
    result = {"stage": stage, "town": town,
              "test_protocol_signature": first,
              "baseline": require_valid_pairs(baseline_dir),
              "selected": require_valid_pairs(selected_dir),
              "baseline_checkpoint_sha256": sha256(args.baseline),
              "selected_checkpoint_sha256": sha256(selected)}
    write_atomic(evaluation_root / "comparison.json", result)
    event(args.output_root / "runner_events.jsonl", "evaluation_complete", stage=stage,
          town=town, protocol_equal=True, baseline=str(baseline_dir), selected=str(selected_dir))
    return result


def run_stage(args, stage, parent, total_budget, campaign):
    run_dir = args.output_root / f"{stage}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    state = read(status_path, {})
    if state and state.get("stage") != stage:
        raise RuntimeError(f"Existing run directory {run_dir} contains another stage")
    if state and state.get("seed") is not None and int(state["seed"]) != args.seed:
        raise RuntimeError(f"Existing run directory {run_dir} uses a different seed")
    if state and state.get("parent_sha256") and state["parent_sha256"] != sha256(parent):
        raise RuntimeError(f"Existing run directory {run_dir} has a different parent checkpoint")
    if state.get("status") == "running" and active_pid(state.get("pid")):
        raise RuntimeError(f"Stage {stage} already has a live worker pid={state.get('pid')}: {run_dir}")
    stop = run_dir / "STOP"
    if stop.exists():
        stop.unlink()
    while True:
        state = read(status_path, {})
        status = state.get("status")
        if status in {"plateau", "qualified", "failed"}:
            break
        if status == "paused" and not state:
            raise RuntimeError(f"Invalid paused stage state in {run_dir}")
        if status not in {None, "budget", "paused", "running"}:
            raise RuntimeError(f"Unexpected stage {stage} status {status!r}")
        if status == "running" and active_pid(state.get("pid")):
            raise RuntimeError(f"Stage {stage} worker still active; refusing duplicate launch")
        if status == "paused" or stop.exists():
            if stop.exists():
                stop.unlink()
        if status == "budget":
            gain = recent_gain(run_dir, state)
            used = int(campaign.setdefault("extensions", {}).get(stage, 0))
            if not gain["meaningful"] or used >= args.max_extensions:
                campaign["stopped_reason"] = (f"{stage} exhausted budget without a recent meaningful gain"
                                                if not gain["meaningful"] else f"{stage} reached extension limit")
                event(args.output_root / "runner_events.jsonl", "stage_stopped", stage=stage,
                      reason=campaign["stopped_reason"], recent_gain=gain)
                write_atomic(args.output_root / "campaign.json", campaign)
                selected = run_dir / "best.zip"
                result = {"status": "budget_exhausted", "run_dir": str(run_dir), "gain": gain,
                          "steps": state.get("steps"), "best_step": state.get("best_step"),
                          "latest_development": state.get("latest_evaluation", {}),
                          "curve_gate": curve_gate(state.get("latest_evaluation", {})),
                          "straight_delta": straight_delta(state),
                          "best_path": str(selected.resolve()) if selected.is_file() else None}
                write_atomic(run_dir / "runner_result.json", result)
                campaign.setdefault("completed_stages", {})[stage] = result
                campaign["active_stage"] = None
                campaign["active_run_dir"] = None
                write_atomic(args.output_root / "campaign.json", campaign)
                return result
            total_budget = int(state.get("budget", total_budget)) + args.extension_steps
            campaign["extensions"][stage] = used + 1
            campaign.setdefault("stage_budgets", {})[stage] = total_budget
            event(args.output_root / "runner_events.jsonl", "stage_extended", stage=stage,
                  new_total_budget=total_budget, recent_gain=gain)
        elif state:
            total_budget = max(total_budget, int(state.get("budget", total_budget)))
        command = continuation_command("train", run_dir, stage, parent, args.seed,
                                       town=town_for(stage), steps=total_budget,
                                       device=args.device, port=args.port)
        campaign["active_stage"] = stage
        campaign["active_run_dir"] = str(run_dir)
        campaign["stage_budgets"][stage] = total_budget
        write_atomic(args.output_root / "campaign.json", campaign)
        event(args.output_root / "runner_events.jsonl", "stage_start", stage=stage,
              parent=str(parent), total_budget=total_budget, run_dir=str(run_dir))
        rc = run_worker(command, ROOT, args.output_root / "runner.log", stop_dir=run_dir)
        state = read(status_path, {})
        if rc == 130:
            campaign["status"] = "paused"
            campaign["active_stage"] = stage
            write_atomic(args.output_root / "campaign.json", campaign)
            event(args.output_root / "runner_events.jsonl", "campaign_paused", stage=stage)
            return {"status": "paused", "run_dir": str(run_dir)}
        if rc is None:
            campaign["status"] = "worker_still_stopping"
            write_atomic(args.output_root / "campaign.json", campaign)
            return {"status": "worker_still_stopping", "run_dir": str(run_dir)}
        if rc != 0 or state.get("status") == "failed":
            campaign.update(status="failed", failed_stage=stage,
                            error=state.get("error", f"continuation worker exited {rc}"))
            write_atomic(args.output_root / "campaign.json", campaign)
            event(args.output_root / "runner_events.jsonl", "stage_failed", stage=stage,
                  exit_code=rc, error=campaign["error"])
            raise RuntimeError(f"Continuation failed at {stage}: {campaign['error']}")
        # Budget completion may have changed status back to budget. Loop to decide
        # whether a logged recent gain merits a bounded extension.
    state = read(status_path, {})
    if state.get("status") == "failed":
        raise RuntimeError(f"Continuation stage {stage} failed: {state.get('error')}")
    if state.get("status") not in {"plateau", "qualified"}:
        return {"status": state.get("status", "unknown"), "run_dir": str(run_dir)}
    latest = state.get("latest_evaluation", {})
    result = {"status": state["status"], "run_dir": str(run_dir), "steps": state.get("steps"),
              "best_step": state.get("best_step"), "latest_development": latest,
              "curve_gate": curve_gate(latest), "straight_delta": straight_delta(state),
              "best_path": str((run_dir / "best.zip").resolve())}
    if not Path(result["best_path"]).is_file():
        raise RuntimeError(f"Stage {stage} ended without its selected best.zip")
    write_atomic(run_dir / "runner_result.json", result)
    campaign.setdefault("completed_stages", {})[stage] = result
    campaign["active_stage"] = None
    campaign["active_run_dir"] = None
    write_atomic(args.output_root / "campaign.json", campaign)
    event(args.output_root / "runner_events.jsonl", "stage_complete", stage=stage,
          status=result["status"], steps=result["steps"], curve_gate=result["curve_gate"],
          straight_delta=result["straight_delta"])
    return result


def make_campaign(args):
    return {"status": "running", "straight_run": str(args.straight_run),
            "baseline_checkpoint": str(args.baseline), "baseline_sha256": sha256(args.baseline),
            "seed": args.seed, "device": args.device, "port": args.port,
            "initial_budget": args.steps, "extension_steps": args.extension_steps,
            "max_extensions_per_stage": args.max_extensions, "stage_order": list(STAGES),
            "completed_stages": {}, "extensions": {}, "stage_budgets": {},
            "active_stage": None, "active_run_dir": None}


def run_campaign(args):
    args.straight_run = args.straight_run.resolve()
    args.baseline = args.baseline.resolve()
    args.output_root = args.output_root.resolve()
    archive = (ROOT / "model_d/preserved/baseline_73728").resolve()
    legacy_runs = (ROOT / "model_d/runs").resolve()
    if archive == args.output_root or archive in args.output_root.parents:
        raise ValueError("Campaign output must be outside the preserved baseline snapshot")
    if legacy_runs == args.output_root or legacy_runs in args.output_root.parents:
        raise ValueError("Campaign output must remain separate from original Model D run artifacts")
    if args.straight_run == args.output_root or args.straight_run in args.output_root.parents:
        raise ValueError("Campaign output cannot overwrite the input straight run")
    if not args.baseline.is_file():
        raise FileNotFoundError(f"Frozen baseline checkpoint is missing: {args.baseline}")
    straight_status_path = args.straight_run / "status.json"
    state = read(straight_status_path)
    if not isinstance(state, dict):
        raise RuntimeError(f"Missing straight stage status file: {straight_status_path}")
    if state.get("stage") != "straight":
        raise RuntimeError("--straight-run must point to a terminal straight continuation")
    if state.get("status") == "failed":
        raise RuntimeError(f"Straight stage failed: {state.get('error')}")
    if state.get("status") not in {"plateau", "qualified", "budget"}:
        raise RuntimeError(f"Straight stage must be terminal before runner starts; state is {state.get('status')!r}")
    if state.get("parent_sha256") and state["parent_sha256"] != sha256(args.baseline):
        raise RuntimeError("Straight stage parent hash is not the configured frozen baseline")

    args.output_root.mkdir(parents=True, exist_ok=True)
    campaign_path = args.output_root / "campaign.json"
    campaign = read(campaign_path)
    if campaign is None:
        campaign = make_campaign(args)
        write_atomic(campaign_path, campaign)
    else:
        immutable = ("straight_run", "baseline_sha256", "seed", "stage_order", "extension_steps",
                     "max_extensions_per_stage")
        expected = make_campaign(args)
        saved = canonical_paths(campaign, "straight_run")
        for key in immutable:
            if saved.get(key) != expected.get(key):
                raise RuntimeError(f"Cannot resume campaign with changed {key}; use original settings")
        if campaign.get("status") == "failed":
            raise RuntimeError(f"Campaign is marked failed: {campaign.get('error')}")
    event_path = args.output_root / "runner_events.jsonl"

    initial = state.get("initial_development")
    best = state.get("best_rank")
    initial_rank = rank(initial) if isinstance(initial, dict) else None
    improved = initial_rank is not None and isinstance(best, (list, tuple)) and tuple(best) > tuple(initial_rank)
    recovery_checkpoint = args.straight_run / "best.zip"
    if not recovery_checkpoint.is_file():
        raise RuntimeError(f"Straight stage best checkpoint missing: {recovery_checkpoint}")
    selected = recovery_checkpoint.resolve() if improved else args.baseline
    campaign["straight_recovery"] = {"dev_improved": improved,
                                     "initial_development_rank": initial_rank,
                                     "best_development_rank": best,
                                     "parent_for_gentle": str(selected),
                                     "selection_reason": "best recovery improved development rank" if improved
                                     else "no development-rank improvement; use frozen parent"}
    write_atomic(campaign_path, campaign)
    event(event_path, "straight_decision", dev_improved=improved, parent_for_gentle=str(selected),
          best_development_rank=best, initial_development_rank=initial_rank)

    # Compare the frozen policy to the selected recovery on exactly the same
    # test-only routes, with each evaluation written under a separate directory.
    if "straight" not in campaign.setdefault("tested_stages", {}):
        pair = evaluate_pair(args, campaign, "straight", selected)
        campaign["tested_stages"]["straight"] = {"selected": str(selected), "town": "Town05_Opt",
                                                  "protocol_equal": True}
        write_atomic(campaign_path, campaign)

    if campaign.get("status") == "complete":
        print(f"Campaign already complete: {campaign_path}")
        return

    parent = selected
    first_unfinished = True
    for stage in STAGES[1:]:
        if stage in campaign.get("completed_stages", {}):
            parent = Path(campaign["completed_stages"][stage]["best_path"])
            if campaign.get("tested_stages", {}).get(stage) is None:
                evaluate_pair(args, campaign, stage, parent)
                campaign["tested_stages"][stage] = {"selected": str(parent), "town": town_for(stage),
                                                    "protocol_equal": True}
                write_atomic(campaign_path, campaign)
            previous = campaign["completed_stages"][stage]
            if previous.get("status") != "qualified" or not previous.get("curve_gate"):
                campaign.update(status="stopped", stopped_after=stage,
                                stopped_reason="stage qualification or development curve gate failed")
                write_atomic(campaign_path, campaign)
                break
            continue
        if not first_unfinished and campaign.get("active_stage") not in (None, stage):
            raise RuntimeError("Campaign resume points at a different active stage")
        first_unfinished = False
        result = run_stage(args, stage, parent, args.steps, campaign)
        if result.get("status") == "paused":
            print(f"Campaign safely paused during {stage}; rerun the same command to resume.")
            return
        if result.get("status") == "budget_exhausted":
            if result.get("best_path"):
                evaluate_pair(args, campaign, stage, Path(result["best_path"]))
                campaign.setdefault("tested_stages", {})[stage] = {"selected": result["best_path"],
                                                                    "town": town_for(stage),
                                                                    "protocol_equal": True,
                                                                    "selection": "best saved model; report only"}
            campaign.update(status="stopped", stopped_after=stage,
                            stopped_reason="exhausted budget without a recent meaningful development gain",
                            report_only_straight_regression=result.get("straight_delta"))
            write_atomic(campaign_path, campaign)
            break
        if result.get("status") == "worker_still_stopping":
            campaign.update(status="stopped", stopped_after=stage, stopped_reason=result["status"])
            write_atomic(campaign_path, campaign)
            break
        if result.get("status") not in {"plateau", "qualified"}:
            campaign.update(status="stopped", stopped_after=stage,
                            stopped_reason=f"terminal stage status {result.get('status')}")
            write_atomic(campaign_path, campaign)
            break
        pair = evaluate_pair(args, campaign, stage, Path(result["best_path"]))
        campaign.setdefault("tested_stages", {})[stage] = {"selected": result["best_path"],
                                                            "town": town_for(stage), "protocol_equal": True}
        write_atomic(campaign_path, campaign)
        if result["status"] != "qualified" or not result["curve_gate"]:
            campaign.update(status="stopped", stopped_after=stage,
                            stopped_reason="stage qualification or development curve gate failed",
                            report_only_straight_regression=result["straight_delta"])
            write_atomic(campaign_path, campaign)
            print(f"Stopped after {stage}: qualification or left/right development gate failed.")
            break
        # A pass advances the selected checkpoint. The next stage still needs
        # its own development gate before the following, harder stage can run.
        parent = Path(result["best_path"])
    else:
        campaign.update(status="complete", stopped_reason="all planned stages qualified")
        write_atomic(campaign_path, campaign)
    print(f"Campaign {campaign.get('status')}: {campaign_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="resume from a terminal straight_s42 run, compare test checkpoints, then continue")
    run.add_argument("--straight-run", type=Path, default=Path("model_d/continuations/straight_s42"),
                     help="existing straight continuation; it must be terminal")
    run.add_argument("--baseline", type=Path, default=BASELINE,
                     help="immutable 73,728-decision checkpoint used for baseline comparisons")
    run.add_argument("--output-root", type=Path, default=Path("model_d/continuations/phase2_campaign"))
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--steps", type=int, default=65536, help="initial total continuation decisions per stage")
    run.add_argument("--extension-steps", type=int, default=16384)
    run.add_argument("--max-extensions", type=int, default=2,
                     help="bounded extensions per stage, only after a recent measured development gain")
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--port", type=int, default=28450)
    args = parser.parse_args()
    if args.command == "run":
        if args.steps < ROLLOUT or args.steps % ROLLOUT:
            parser.error(f"--steps must be at least {ROLLOUT} and a multiple of {ROLLOUT}")
        if args.extension_steps < ROLLOUT or args.extension_steps % ROLLOUT:
            parser.error(f"--extension-steps must be at least {ROLLOUT} and a multiple of {ROLLOUT}")
        if args.max_extensions < 0:
            parser.error("--max-extensions cannot be negative")
        try:
            run_campaign(args)
        except KeyboardInterrupt:
            print("Interrupted. If a training worker was active, it received a safe STOP marker.", file=sys.stderr)
            raise SystemExit(130)
        except Exception as error:
            output_root = args.output_root.resolve()
            campaign_path = output_root / "campaign.json"
            campaign = read(campaign_path)
            if isinstance(campaign, dict) and campaign.get("status") not in {"complete", "stopped"}:
                campaign.update(status="failed", error=repr(error))
                write_atomic(campaign_path, campaign)
                event(output_root / "runner_events.jsonl", "campaign_failed", error=repr(error))
            print(f"Phase 2 runner stopped safely: {error}", file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
