"""Build an offline Phase 2 status report from Model D artifacts.

Run at the repository root with the project's Python environment:

    python -m model_d.phase2_report

The command never launches CARLA or a model. Missing outputs are represented as
unrun/awaiting data rather than filled with estimates.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any


STAGES = ("straight", "gentle", "moderate", "sharp", "s_curve", "mixed")
GEOMETRIES = ("straight", "left", "right")
SAFETY = ("collision", "off_road", "lane_departure")
GEOMETRY_FIELDS = (
    "lateral_offset_m", "heading_error_rad", "lookahead_lateral_10m_m",
    "left_boundary_distance_m", "right_boundary_distance_m",
)


def load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def jsonl(path: Path):
    if not path.is_file():
        return
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    yield value
    except OSError:
        return


def as_number(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def outcomes_of(item):
    outcomes = item.get("outcomes", {}) if isinstance(item, dict) else {}
    return outcomes if isinstance(outcomes, dict) else {}


def compact_row(item: dict | None) -> dict:
    if not isinstance(item, dict):
        return {"goals": None, "attempts": None, "valid": None, "completion": None,
                "checkpoint_score": None, "progress": None, "safety_failures": None}
    outcomes = outcomes_of(item)
    failures = sum(int(outcomes.get(reason, 0) or 0) for reason in SAFETY)
    return {
        "goals": item.get("goals", outcomes.get("goal")),
        "attempts": item.get("attempts"), "valid": item.get("valid", item.get("valid_starts")),
        "completion": as_number(item.get("completion", item.get("completion_rate"))),
        "checkpoint_score": as_number(item.get("checkpoint_score", item.get("checkpoints_mean", item.get("mean_checkpoints")))),
        "progress": as_number(item.get("progress", item.get("mean_progress_fraction"))),
        "safety_failures": failures,
    }


def discover_runs(root: Path):
    found = []
    if not root.is_dir():
        return found
    for status_path in sorted(root.rglob("status.json")):
        status = load_json(status_path)
        if not isinstance(status, dict) or status.get("stage") not in STAGES:
            continue
        run_dir = status_path.parent
        events = list(jsonl(run_dir / "events.jsonl") or [])
        evaluations = [event for event in events
                       if event.get("event", event.get("kind")) == "evaluation"
                       and isinstance(event.get("geometry"), dict)]
        # Prefer the explicit committed status snapshot, then the last event.
        latest = status.get("latest_evaluation")
        if not isinstance(latest, dict) or not latest:
            latest = evaluations[-1].get("geometry", {}) if evaluations else {}
        steps = int(status.get("steps", 0) or 0)
        run_status = str(status.get("status", "unknown"))
        if run_status == "running":
            displayed_status = "running"
        elif run_status in {"budget", "plateau", "qualified", "paused", "failed"}:
            displayed_status = run_status
        elif not evaluations and not latest:
            displayed_status = "awaiting evaluation"
        else:
            displayed_status = run_status
        found.append({"path": run_dir, "status": status, "events": events,
                      "evaluations": evaluations, "latest": latest,
                      "steps": steps, "display_status": displayed_status,
                      "paired": load_json(run_dir / "paired.json")})
    seen = {run["path"] for run in found}
    # The evaluate command writes a frozen plan + paired.json but no training status.
    if root.is_dir():
        for plan_path in sorted(root.rglob("evaluation_plan.json")):
            run_dir = plan_path.parent
            if run_dir in seen:
                continue
            plan = load_json(plan_path)
            paired = load_json(run_dir / "paired.json")
            if not isinstance(plan, dict) or not isinstance(paired, dict):
                continue
            stage = plan.get("stage")
            if stage not in STAGES:
                continue
            status = {"stage": stage, "seed": "—", "status": "evaluated", "steps": None,
                      "best_step": None, "town": plan.get("town")}
            comparison = load_json(run_dir.parent / "comparison.json")
            policy = run_dir.name if isinstance(comparison, dict) and run_dir.name in comparison else None
            found.append({"path": run_dir, "status": status, "events": [], "evaluations": [],
                          "latest": {}, "steps": None, "display_status": "evaluated", "paired": paired,
                          "policy": policy, "checkpoint": plan.get("checkpoint"), "split": plan.get("split")})
    return found


def geometry_rows(runs):
    rows = []
    for run in runs:
        status = run["status"]
        latest = run["latest"]
        paired = run.get("paired") or {}
        pair_live, pair_fixed = paired.get("live", {}), paired.get("fixed", {})
        camera_results = (("live_dev", latest),)
        if pair_live or pair_fixed:
            camera_results = (("live", pair_live), ("fixed", pair_fixed))
        for camera, camera_metrics in camera_results:
            for category in GEOMETRIES:
                metrics = compact_row(camera_metrics.get(category) if isinstance(camera_metrics, dict) else None)
                if not any(value is not None for value in metrics.values()):
                    continue
                rows.append({"stage": status.get("stage"), "seed": status.get("seed"),
                             "status": run["display_status"], "steps": run["steps"],
                             "best_step": status.get("best_step"), "geometry": category,
                             "camera": camera, "policy": run.get("policy"), "split": run.get("split", "dev"),
                             "checkpoint": run.get("checkpoint"), **metrics, "run_dir": str(run["path"])})
    present = {row["stage"] for row in rows}
    for stage in STAGES:
        if stage not in present:
            rows.append({"stage": stage, "seed": "—", "status": "unrun", "steps": None,
                         "best_step": None, "geometry": "—", "goals": None, "attempts": None,
                         "valid": None, "completion": None, "checkpoint_score": None,
                         "progress": None, "safety_failures": None, "run_dir": "—"})
    return rows


def baseline_rows(baseline: Path):
    """Use the preserved SHA manifest and its original final Town06 artifacts."""
    manifest = load_json(baseline / "SHA256_MANIFEST.json")
    rows = []
    verification = manifest.get("status", "missing manifest") if isinstance(manifest, dict) else "missing manifest"
    selected_step = manifest.get("selected_step") if isinstance(manifest, dict) else None
    for camera in ("live", "fixed"):
        evaluation = load_json(baseline / f"runs/final_{camera}/evaluation.json")
        summary = evaluation.get("summary", {}).get("straight") if isinstance(evaluation, dict) else None
        metrics = compact_row(summary)
        detailed = evaluation.get("rows", []) if isinstance(evaluation, dict) else []
        checkpoint_values = [as_number(item.get("checkpoints")) for item in detailed
                             if isinstance(item, dict) and as_number(item.get("checkpoints")) is not None]
        if checkpoint_values:
            metrics["checkpoint_score"] = sum(checkpoint_values) / len(checkpoint_values)
        rows.append({"stage": "baseline_town06", "seed": 42, "status": verification,
                     "steps": selected_step, "best_step": selected_step,
                     "geometry": f"straight/{camera}", **metrics,
                     "run_dir": str(baseline)})
    return rows


def town01_rows(path: Path):
    summary = load_json(path)
    if not isinstance(summary, dict) or summary.get("complete") is not True:
        reason = "reserved; scoring not complete" if path.with_name("reservation.json").is_file() else "not run"
        return [], reason
    results = summary.get("results", {})
    rows = []
    for condition, cameras in results.items():
        if not isinstance(cameras, dict):
            continue
        for camera, item in cameras.items():
            if not isinstance(item, dict):
                continue
            rows.append({
                "condition": condition, "camera": camera,
                "valid": item.get("valid_starts"),
                "goals": outcomes_of(item).get("goal", (item.get("straight_gate") or {}).get("goals", item.get("goals"))),
                "completion": as_number(item.get("completion_rate")),
                "checkpoint_score": as_number(item.get("mean_checkpoints")),
                "mean_progress_m": as_number(item.get("mean_progress_m")),
                "mean_abs_lateral_m": as_number(item.get("mean_abs_lateral_m")),
                "mean_abs_heading_error_deg": as_number(item.get("mean_abs_heading_error_deg")),
                "safety_failures": sum(int(outcomes_of(item).get(k, 0) or 0) for k in SAFETY),
                "straight_gate": (item.get("straight_gate") or {}).get("passed"),
            })
    return rows, None if rows else "summary exists but has no camera-condition results"


def metric_payload(path: Path):
    data = load_json(path)
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("metrics"), dict):
        data = data["metrics"]
    if isinstance(data.get("validation"), dict):
        data = data["validation"]
    return data


def perception_rows(audit_path: Path, baseline: Path):
    audit = load_json(audit_path)
    phases = audit.get("phases", {}) if isinstance(audit, dict) else {}
    phases = phases if isinstance(phases, dict) else {}
    pre = (phases.get("pre_ppo") or {}).get("metrics")
    post = (phases.get("selected_post_ppo") or {}).get("metrics")
    if not isinstance(pre, dict):
        pre = metric_payload(baseline / "runs/perception/validation.json")
    rows = []
    for field in GEOMETRY_FIELDS:
        for label, metrics in (("pre_ppo", pre), ("selected_post_ppo", post)):
            geometry = metrics.get("geometry_mae_by_field", {}) if isinstance(metrics, dict) else {}
            value = as_number(geometry.get(field)) if isinstance(geometry, dict) else None
            rows.append({"field": field, "phase": label,
                         "value": value, "unit": "rad" if field == "heading_error_rad" else "m"})
    for class_name in ("drivable_road", "lane_marking", "sidewalk"):
        for label, metrics in (("pre_ppo", pre), ("selected_post_ppo", post)):
            masks = metrics.get("mask_iou", {}) if isinstance(metrics, dict) else {}
            value = as_number(masks.get(class_name)) if isinstance(masks, dict) else None
            rows.append({"field": f"IoU/{class_name}", "phase": label, "value": value, "unit": "IoU"})
    by_field = {}
    for row in rows:
        by_field.setdefault(row["field"], {})[row["phase"]] = row["value"]
    for row in rows:
        before = by_field[row["field"]].get("pre_ppo")
        after = by_field[row["field"]].get("selected_post_ppo")
        row["change_post_minus_pre"] = after - before if before is not None and after is not None else None
    pre_exists = isinstance(pre, dict)
    post_exists = isinstance(post, dict)
    status = ("pre/post available" if pre_exists and post_exists else
              "pre available; post-PPO audit not run" if pre_exists else "perception audit not run")
    return rows, status


def collect_curves(runs):
    curves = []
    for run in runs:
        status = run["status"]
        label = f"{status.get('stage','?')} / seed {status.get('seed','?')}"
        seen = set()
        for event in run["evaluations"]:
            step = int(event.get("steps", 0) or 0)
            geometry = event.get("geometry", {})
            for category in GEOMETRIES:
                item = geometry.get(category)
                score = as_number(item.get("checkpoint_score")) if isinstance(item, dict) else None
                if score is None:
                    continue
                key = (category, step)
                if key in seen:
                    continue
                seen.add(key)
                curves.append({"series": label, "stage": status.get("stage"),
                               "seed": status.get("seed"), "geometry": category,
                               "steps": step, "checkpoint_score": score})
        if not run["evaluations"] and isinstance(run["latest"], dict) and run["latest"]:
            for category in GEOMETRIES:
                item = run["latest"].get(category)
                score = as_number(item.get("checkpoint_score")) if isinstance(item, dict) else None
                if score is not None:
                    curves.append({"series": label, "stage": status.get("stage"),
                                   "seed": status.get("seed"), "geometry": category,
                                   "steps": run["steps"], "checkpoint_score": score})
    # Respect resume logs and sort before drawing.
    curves.sort(key=lambda x: (x["geometry"], x["series"], x["steps"]))
    return curves


def rollout_summaries(runs):
    summaries = []
    for run in runs:
        events = [row for row in run["events"]
                  if row.get("event", row.get("kind")) == "rollout"]
        steps = [int(row["steps"]) for row in events if isinstance(row.get("steps"), (int, float))]
        seconds = [as_number(row.get("seconds")) for row in events]
        seconds = [value for value in seconds if value is not None and value >= 0]
        ticks = [int(row["physics_ticks"]) for row in events
                 if isinstance(row.get("physics_ticks"), (int, float))]
        decisions = max(steps) if steps else None
        elapsed = sum(seconds) if seconds else None
        summaries.append({
            "stage": run["status"].get("stage"), "seed": run["status"].get("seed"),
            "status": run["display_status"], "rollouts_logged": len(events),
            "continuation_decisions_at_last_rollout": decisions,
            "logged_rollout_seconds": elapsed,
            "logged_physics_ticks": sum(ticks) if ticks else None,
            "rollouts_with_physics_tick_measurement": len(ticks),
            "mean_rollout_seconds": sum(seconds) / len(seconds) if seconds else None,
            "decisions_per_logged_second": decisions / elapsed if decisions is not None and elapsed else None,
            "run_dir": str(run["path"]),
        })
    return summaries


def _parse_float(value):
    try:
        return float(str(value).strip().replace(",", ""))
    except (ValueError, TypeError):
        return None


def hardware_summaries(root: Path):
    summaries = []
    if not root.is_dir():
        return summaries
    for path in sorted(root.rglob("hardware.csv")):
        rows = []
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    normalized = {str(key).strip(): value for key, value in row.items() if key is not None}
                    gpu = _parse_float(normalized.get("utilization.gpu [%]"))
                    memory = _parse_float(normalized.get("memory.used [MiB]"))
                    stamp = str(normalized.get("timestamp", "")).strip()
                    if gpu is not None or memory is not None:
                        rows.append({"gpu": gpu, "memory": memory, "timestamp": stamp,
                                     "device": str(normalized.get("name") or "").strip()})
        except (OSError, csv.Error, UnicodeError):
            continue
        if not rows:
            continue
        first, last = rows[0]["timestamp"], rows[-1]["timestamp"]
        interval = None
        try:
            start = datetime.strptime(first, "%Y/%m/%d %H:%M:%S.%f")
            end = datetime.strptime(last, "%Y/%m/%d %H:%M:%S.%f")
            interval = (end - start).total_seconds()
        except (ValueError, TypeError):
            pass
        gpu_values = [row["gpu"] for row in rows if row["gpu"] is not None]
        memory_values = [row["memory"] for row in rows if row["memory"] is not None]
        summaries.append({"source": str(path), "device": next((r["device"] for r in rows if r["device"]), None),
                          "sample_count": len(rows), "first_sample": first or None,
                          "last_sample": last or None, "sampled_seconds": interval,
                          "peak_device_gpu_utilization_pct": max(gpu_values) if gpu_values else None,
                          "peak_device_memory_used_mib": max(memory_values) if memory_values else None,
                          "scope_note": "whole-device sampling; not attributed to an individual process"})
    return summaries


def replication_summary(root: Path):
    status = load_json(root / "status.json")
    status = status if isinstance(status, dict) else {}
    identity = status.get("identity", {}) if isinstance(status.get("identity"), dict) else {}
    seeds = identity.get("seeds", [43, 44])
    phase_by_seed = {}
    for phase in status.get("phases", []) if isinstance(status.get("phases"), list) else []:
        if isinstance(phase, dict) and phase.get("seed") is not None:
            phase_by_seed.setdefault(str(phase["seed"]), []).append(phase)
    rows, compute, curves, rollouts = [], [], [], []
    for seed in seeds:
        seed_text = str(seed)
        seed_root = root / f"seed{seed}"
        phases = phase_by_seed.get(seed_text, [])
        seed_state = status.get("seed_status", {}).get(seed_text, {})
        if not isinstance(seed_state, dict):
            seed_state = {}
        train = load_json(seed_root / "perception/training.json")
        validation = load_json(seed_root / "perception/validation.json")
        target_epochs = identity.get("perception_epochs")
        if isinstance(train, dict):
            epochs = train.get("epoch")
            best_epoch = train.get("best_epoch")
            perception_status = (f"{epochs}/{target_epochs} epochs" if target_epochs is not None
                                 else f"{epochs} epochs")
            if any(p.get("status") == "running" and "perception" in str(p.get("phase", ""))
                   for p in phases):
                perception_status += " (training)"
        else:
            epochs = best_epoch = None
            perception_status = "unrun"
        if isinstance(validation, dict):
            qualification = "qualified" if validation.get("qualified") is True else "not qualified"
        elif isinstance(train, dict):
            qualification = "awaiting validation"
        else:
            qualification = "unrun"

        driving = load_json(seed_root / "driving/status.json")
        if isinstance(driving, dict):
            driving_status = str(driving.get("status", "unknown"))
            driving_steps = driving.get("steps")
            driving_best = driving.get("best_step", 0 if driving.get("best_rank") is not None else None)
        elif seed_state.get("driving_status"):
            driving_status = str(seed_state["driving_status"])
            driving_steps, driving_best = seed_state.get("driving_steps"), None
        elif seed_state.get("driving"):
            driving_state = seed_state["driving"]
            driving_status = str(driving_state.get("status", "unknown"))
            driving_steps, driving_best = driving_state.get("steps"), driving_state.get("best_step")
        else:
            driving_status, driving_steps, driving_best = "unrun", None, None
        driving_dir = seed_root / "driving"
        if isinstance(driving, dict):
            rollouts.extend(rollout_summaries([{"path": driving_dir, "display_status": driving_status,
                                               "status": {"stage": "replication", "seed": seed},
                                               "events": list(jsonl(driving_dir / "events.jsonl"))}]))
        evaluations = [driving_dir / "initial_live.json", *sorted(driving_dir.glob("dev_*_live.json"))]
        for evaluation in evaluations:
            report = load_json(evaluation)
            score = as_number(report.get("checkpoints_mean")) if isinstance(report, dict) else None
            step = "0" if evaluation.name == "initial_live.json" else evaluation.stem.split("_")[1]
            if score is not None and step.isdecimal():
                curves.append({"series": f"replication / seed {seed}", "stage": "replication",
                               "seed": seed, "geometry": "straight", "steps": int(step),
                               "checkpoint_score": score})

        final_pair = load_json(seed_root / "final_pair.json")
        if isinstance(final_pair, dict):
            final_status = "complete"
        elif status.get("active_seed") == seed and status.get("active_phase") == "paired_town06_finalization":
            final_status = "running"
        elif seed_state.get("town06_pair", {}).get("status") == "complete":
            final_status = "complete"
        else:
            final_status = "unrun"
        final_live = load_json(seed_root / "final_live/evaluation.json")
        final_fixed = load_json(seed_root / "final_fixed/evaluation.json")
        live_summary = (final_live.get("summary", {}).get("straight")
                        if isinstance(final_live, dict) else None)
        fixed_summary = (final_fixed.get("summary", {}).get("straight")
                         if isinstance(final_fixed, dict) else None)
        live_metrics = compact_row(live_summary)
        fixed_metrics = compact_row(fixed_summary)
        replication_status = seed_state.get("status", "in progress" if seed_text in phase_by_seed else "unrun")
        if status.get("status") == "running" and status.get("active_seed") == seed:
            replication_status = "running"
        initialization = load_json(seed_root / "driving/initialization.json") or {}
        measured = [(str(phase.get("phase", "")), phase["seconds"]) for phase in phases
                    if as_number(phase.get("seconds")) is not None]
        compute_row = {"seed": seed, "teacher_samples": initialization.get("samples"),
                       "teacher_collection_seconds": initialization.get("teacher_collection_seconds"),
                       "teacher_fit_seconds": initialization.get("fit_seconds")}
        for label, prefix in (("perception_fit_seconds", "perception_epochs_"),
                              ("perception_validation_seconds", "perception_validation_"),
                              ("driving_worker_seconds", "driving_ppo_budget_"),
                              ("town06_worker_seconds", "paired_town06_finalization")):
            samples = [seconds for phase, seconds in measured if phase.startswith(prefix)]
            compute_row[label] = sum(samples) if samples else None
        compute.append(compute_row)
        rows.append({"seed": seed, "replication_status": replication_status,
                     "perception_epochs": epochs, "perception_target_epochs": target_epochs,
                     "perception_status": perception_status, "best_epoch": best_epoch,
                     "perception_qualification": qualification,
                     "driving_status": driving_status, "driving_steps": driving_steps,
                     "driving_best_step": driving_best, "final_status": final_status,
                     "final_live_goals": live_summary.get("goals") if isinstance(live_summary, dict) else None,
                     "final_live_attempts": live_summary.get("attempts") if isinstance(live_summary, dict) else None,
                     "final_live_completion": as_number(live_summary.get("completion")) if isinstance(live_summary, dict) else None,
                     "final_live_progress": as_number(live_summary.get("mean_progress_fraction")) if isinstance(live_summary, dict) else None,
                     "final_live_checkpoints": final_live.get("checkpoints_mean") if isinstance(final_live, dict) else None,
                     "final_live_safety_failures": live_metrics["safety_failures"],
                     "final_fixed_goals": fixed_summary.get("goals") if isinstance(fixed_summary, dict) else None,
                     "final_fixed_attempts": fixed_summary.get("attempts") if isinstance(fixed_summary, dict) else None,
                     "final_fixed_completion": as_number(fixed_summary.get("completion")) if isinstance(fixed_summary, dict) else None,
                     "final_fixed_progress": as_number(fixed_summary.get("mean_progress_fraction")) if isinstance(fixed_summary, dict) else None,
                     "final_fixed_checkpoints": final_fixed.get("checkpoints_mean") if isinstance(final_fixed, dict) else None,
                     "final_fixed_safety_failures": fixed_metrics["safety_failures"],
                     "seed_dir": str(seed_root)})
    return {"job_status": status.get("status", "unrun"), "active_seed": status.get("active_seed"),
            "active_phase": status.get("active_phase"), "rows": rows, "compute": compute,
            "curves": curves, "rollouts": rollouts}


def md_table(headers, rows):
    def cell(value):
        if value is None or value == "":
            return "—"
        if isinstance(value, float):
            if not math.isfinite(value):
                return "—"
            return f"{value:.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    if not rows:
        return "_No records available._\n"
    return ("| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" +
            "".join("| " + " | ".join(cell(row.get(header)) for header in headers) + " |\n"
                    for row in rows))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_plot(path: Path, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for ax, category in zip(axes, GEOMETRIES):
        category_rows = [row for row in curves if row["geometry"] == category]
        series = sorted({row["series"] for row in category_rows})
        for i, name in enumerate(series):
            rows = sorted((row for row in category_rows if row["series"] == name), key=lambda r: r["steps"])
            ax.plot([r["steps"] for r in rows], [r["checkpoint_score"] for r in rows],
                    marker="o", linewidth=1.8, markersize=4, color=colors(i % 10), label=name)
        ax.set_title(category.replace("_", " ").title())
        ax.set_xlabel("Continuation PPO decisions")
        ax.set_ylim(0, 5)
        ax.set_yticks(range(6))
        ax.grid(True, alpha=.25)
        if not category_rows:
            ax.text(.5, .5, "No evaluation recorded", transform=ax.transAxes,
                    ha="center", va="center", color="#666666")
    axes[0].set_ylabel("Mean checkpoints (out of 5)")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(labels)), frameon=False)
        fig.set_constrained_layout_pads(h_pad=.02, hspace=.02, w_pad=.03, wspace=.04)
    fig.suptitle("Model D Phase 2 development learning curves", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_report(root: Path, output: Path, continuations: Path,
                 town01_path: Path, audit_path: Path, baseline: Path):
    output.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(continuations)
    stage_rows = geometry_rows(runs)
    frozen_rows = baseline_rows(baseline)
    town_rows, town_status = town01_rows(town01_path)
    perception, perception_status = perception_rows(audit_path, baseline)
    curves = collect_curves(runs)
    rollouts = rollout_summaries(runs)
    hardware = hardware_summaries(continuations)
    replication = replication_summary(continuations / "replications")
    curves.extend(replication["curves"])
    rollouts.extend(replication["rollouts"])
    active_jobs = [f"{run['status'].get('stage')} seed {run['status'].get('seed')}"
                   for run in runs if run["display_status"] == "running"]
    if replication.get("job_status") == "running":
        active_jobs.append(f"replication seed {replication.get('active_seed')} phase {replication.get('active_phase')}")
    hardware_warning = (
        "GPU sampling is whole-device and cannot be attributed to an individual run. "
        + ("Concurrent jobs recorded at report time: " + "; ".join(active_jobs) + ". "
           if len(active_jobs) > 1 else "Parallel jobs may overlap the sampled window. ")
        + "Peak utilization and memory values below are device-wide, not per-process measurements."
    )

    write_csv(output / "stage_seed_comparison.csv", stage_rows)
    write_csv(output / "town01_comparison.csv", town_rows)
    write_csv(output / "perception_comparison.csv", perception)
    write_csv(output / "learning_curve_data.csv", curves)
    write_csv(output / "continuation_rollouts.csv", rollouts)
    write_csv(output / "hardware_device_summary.csv", hardware)
    write_csv(output / "replication_progress.csv", replication["rows"])
    write_csv(output / "replication_compute.csv", replication["compute"])
    write_plot(output / "learning_curve.png", curves)

    stage_headers = ["stage", "seed", "status", "steps", "best_step", "policy", "split", "geometry", "camera", "goals",
                     "attempts", "valid", "completion", "checkpoint_score", "progress", "safety_failures"]
    town_headers = ["condition", "camera", "valid", "goals", "completion", "checkpoint_score",
                    "mean_progress_m", "mean_abs_lateral_m", "mean_abs_heading_error_deg", "safety_failures", "straight_gate"]
    perception_headers = ["field", "phase", "value", "unit", "change_post_minus_pre"]
    rollout_headers = ["stage", "seed", "status", "rollouts_logged",
                       "continuation_decisions_at_last_rollout", "logged_rollout_seconds",
                       "logged_physics_ticks", "rollouts_with_physics_tick_measurement",
                       "mean_rollout_seconds", "decisions_per_logged_second"]
    hardware_headers = ["device", "sample_count", "first_sample", "last_sample", "sampled_seconds",
                        "peak_device_gpu_utilization_pct", "peak_device_memory_used_mib", "source"]
    replication_headers = ["seed", "replication_status", "perception_epochs", "perception_target_epochs",
                           "perception_status", "best_epoch", "perception_qualification", "driving_status",
                           "driving_steps", "driving_best_step", "final_status", "final_live_goals",
                           "final_live_attempts", "final_live_checkpoints", "final_live_safety_failures",
                           "final_fixed_goals", "final_fixed_attempts", "final_fixed_checkpoints",
                           "final_fixed_safety_failures"]
    replication_compute_headers = ["seed", "perception_fit_seconds", "perception_validation_seconds",
                                   "driving_worker_seconds", "teacher_samples", "teacher_collection_seconds",
                                   "teacher_fit_seconds", "town06_worker_seconds"]
    frozen_headers = ["stage", "seed", "status", "steps", "geometry", "goals", "attempts", "valid",
                      "completion", "checkpoint_score", "progress", "safety_failures"]
    document = [
        "# Model D Phase 2 offline report", "",
        "Generated from saved artifacts only. This command does not launch CARLA, train a model, or run GPU inference.", "",
        f"Continuation runs discovered: **{len(runs)}**. Continuation evaluation points: **{len(curves)}**.", "",
        "## Original frozen baseline", "",
        "The 73,728-decision checkpoint is referenced from the preserved snapshot manifest. Town06 camera results are on their original protocol and should not be compared as if they shared a route set with Town01 or continuation development sets.", "",
        md_table(frozen_headers, frozen_rows),
        "## Continuation stage / seed comparison", "",
        "Latest saved development result per geometry for each discovered run. Completed paired evaluation artifacts appear as separate live/fixed rows. An em dash means the corresponding evaluation has not been recorded.", "",
        md_table(stage_headers, stage_rows) if stage_rows else "_No continuation status files found; stages/seeds are unrun._\n",
        "## Town01 Phase 2 comparison", "",
        f"Status: **{town_status or 'complete'}**. A reservation without a complete `summary.json` is reported as reserved but unscored.", "",
        md_table(town_headers, town_rows),
        "## Perception validation before and after PPO", "",
        f"Status: **{perception_status}**. Changes are selected post-PPO minus pre-PPO; a negative change means lower error, while a positive IoU change means higher overlap.", "",
        md_table(perception_headers, perception),
        "## Continuation rollout time and physics", "",
        "These are sums of per-rollout `seconds` and `physics_ticks` from continuation and replication logs. The timers cover rollout collection and PPO and auxiliary updates. Missing physics measurements stay blank.", "",
        md_table(rollout_headers, rollouts),
        "[Continuation rollout data](continuation_rollouts.csv).", "",
        "## GPU whole-device samples", "",
        hardware_warning, "",
        "Only sample count and peak device GPU utilization / memory are reported. The CSV is a system-wide sampler and may include parallel jobs; it does not measure the utilization of a specific PPO or perception process.", "",
        md_table(hardware_headers, hardware),
        "[Whole-device sample summary](hardware_device_summary.csv).", "",
        "## Replication seed progress", "",
        f"Replication job status: **{replication['job_status']}**; active seed/phase: **{replication.get('active_seed') or '—'} / {replication.get('active_phase') or '—'}**. Unrun driving/final phases are shown as `unrun` and have no numeric score.", "",
        md_table(replication_headers, replication["rows"]),
        "[Per-seed status data](replication_progress.csv).", "",
        "## Replication compute", "",
        "Worker durations sum completed launcher invocations, including any measured pause boundaries and retries. Driving worker time includes teacher initialization, PPO, development evaluations, and checkpoint writes. Reported teacher times also appear separately for inspection. Active worker time is recorded on exit.", "",
        md_table(replication_compute_headers, replication["compute"]),
        "[Replication compute data](replication_compute.csv).", "",
        "## Learning curve", "",
        "The panels plot saved development mean checkpoints by geometry (straight, left, right), grouped by stage and seed. Points are emitted only when an evaluation event recorded a numeric score.", "",
        "![Model D Phase 2 learning curves](learning_curve.png)", "",
        "Source data: [learning_curve_data.csv](learning_curve_data.csv).", "",
        "## Outputs", "",
        "- `stage_seed_comparison.csv` — latest continuation evaluation per stage, seed, and geometry.",
        "- `town01_comparison.csv` — centered and recovery camera comparison when the benchmark completes.",
        "- `perception_comparison.csv` — matched pre/post PPO validation values when available.",
        "- `learning_curve_data.csv` and `learning_curve.png` — underlying points and visualization.",
        "- `continuation_rollouts.csv` and `hardware_device_summary.csv` — saved rollout telemetry and whole-device samples.",
        "- `replication_progress.csv` — epoch, qualification, driving, and final-test progress by seed.",
        "- `replication_compute.csv` — measured replication worker and teacher initialization times.",
        "- `phase2_report.json` — machine-readable collection counts and current unrun states.",
    ]
    (output / "phase2_report.md").write_text("\n".join(document) + "\n", encoding="utf-8")
    machine = {
        "root": str(root), "runs_discovered": len(runs), "learning_curve_points": len(curves),
        "stages_seen": sorted({run["status"].get("stage") for run in runs}),
        "stage_rows": stage_rows, "baseline_rows": frozen_rows,
        "town01_status": town_status or "complete", "town01_rows": town_rows,
        "perception_status": perception_status, "perception_rows": perception,
        "rollouts": rollouts, "hardware_device_samples": hardware,
        "hardware_warning": hardware_warning, "replication": replication,
    }
    (output / "phase2_report.json").write_text(json.dumps(machine, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return machine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo_default = Path(__file__).resolve().parents[1]
    parser.add_argument("--repo-root", type=Path, default=repo_default)
    parser.add_argument("--output-dir", type=Path, default=Path("model_d/results/phase2_report"))
    parser.add_argument("--continuations", type=Path, default=Path("model_d/continuations"))
    parser.add_argument("--town01-summary", type=Path, default=Path("results/model_d/town01_phase2/summary.json"))
    parser.add_argument("--perception-audit", type=Path, default=Path("model_d/continuations/perception_audit/comparison.json"))
    parser.add_argument("--baseline", type=Path, default=Path("model_d/preserved/baseline_73728"))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    def resolved(path):
        return path.resolve() if path.is_absolute() else (root / path).resolve()
    output = resolved(args.output_dir)
    machine = build_report(root, output, resolved(args.continuations), resolved(args.town01_summary),
                           resolved(args.perception_audit), resolved(args.baseline))
    print(f"Wrote {output / 'phase2_report.md'}")
    print(f"Continuation runs: {machine['runs_discovered']}; learning curve points: {machine['learning_curve_points']}")
    print(f"Town01: {machine['town01_status']}; perception: {machine['perception_status']}")


if __name__ == "__main__":
    main()
