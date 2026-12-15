"""Build a self-contained, status-aware Model B research report.

Usage from the workspace root::

    .venv\\Scripts\\python.exe -B -m model_b.report

The default report is written to ``model_b/results/REPORT.md``. Use
``--output`` to preview a partial or resumable study elsewhere.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def pct(goals, attempts):
    return f"{100.0 * goals / attempts:.1f}%" if attempts else "—"


def markdown_table(headers, rows):
    if not rows:
        return "_No recorded data._\n"
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |"
            for row in rows]
    return "\n".join([line, sep] + body) + "\n"


def summary_from(report):
    if not isinstance(report, dict):
        return {}
    summary = report.get("summary", report)
    if isinstance(summary, dict) and "straight" in summary:
        return summary["straight"]
    if isinstance(summary, dict) and ("attempts" in summary or "goals" in summary):
        return summary
    return {}


def outcome_counts(report):
    if not isinstance(report, dict):
        return {}
    if isinstance(report.get("outcomes"), dict):
        return report["outcomes"]
    rows = report.get("rows", [])
    return dict(Counter(row.get("outcome", "unknown") for row in rows))


def row_counts(report):
    outcomes = outcome_counts(report)
    attempts = int(report.get("attempts", sum(outcomes.values()))) if isinstance(report, dict) else sum(outcomes.values())
    goals = int(outcomes.get("goal", summary_from(report).get("goals", 0)))
    safety = sum(int(outcomes.get(key, 0)) for key in ("collision", "lane_departure", "off_road"))
    invalid = int(outcomes.get("invalid", 0))
    return attempts, goals, safety, invalid, outcomes


def stratum_counts(report):
    strata = report.get("strata", {}) if isinstance(report, dict) else {}
    rows = report.get("rows", []) if isinstance(report, dict) else []
    if not strata and rows:
        strata = {"centered": {}, "left": {}, "right": {}}
        for row in rows:
            offset = float(row.get("offset_m", 0.0))
            key = "centered" if abs(offset) < 1e-8 else "left" if offset < 0 else "right"
            outcome = row.get("outcome", "unknown")
            strata[key][outcome] = strata[key].get(outcome, 0) + 1
    labels = (("centered", "centered"), ("left", "left perturbed"), ("right", "right perturbed"))
    return {label: strata.get(key, {}) for key, label in labels}


def render(args):
    root = Path(args.root).resolve()
    b_run = root / args.run
    teacher_path = root / args.teacher
    status_path = b_run / "status.json"
    status = read_json(status_path) or {}
    teacher = read_json(teacher_path) or {}
    final_dir = root / args.final_dir
    c_final_dir = root / args.c_final_dir
    reservation = read_json(root / "model_b/results/final_reservation.json") or {}
    final_summary = read_json(final_dir / "summary.json") or {}
    c_final_summary = (read_json(c_final_dir / "model_c_compare.json")
                       or read_json(c_final_dir / "summary.json") or {})
    model_a_holdout = read_json(root / "model_a/results/paired_holdout.json") or {}
    model_a_recovery = read_json(root / "model_a/results/recovery_study.json") or {}
    model_a_study = read_json(root / "model_a/results/study.json") or {}
    studio_root = root if (root / "studio.py").is_file() else root / "RL_project"
    model_c = read_json(studio_root / "runs/model-stress-test/final_evaluation_20261206.json") or {}

    status_label = str(status.get("status", "not started"))
    stop_requested = (b_run / "STOP").exists()
    qualification = status.get("qualification")
    if status_label == "running" and stop_requested:
        progress_label = "running; STOP marker present, awaiting a safe checkpoint"
    elif status_label == "paused":
        progress_label = "paused and resumable"
    elif status_label == "supervised_unqualified":
        progress_label = "supervised stage stopped without qualification; PPO gate remains closed"
    elif status_label == "completed" and qualification:
        progress_label = "completed with a qualified supervised checkpoint"
    elif status_label == "completed":
        progress_label = "completed without supervised qualification; PPO unavailable"
    else:
        progress_label = status_label

    md = [
        "# Model B Research Report",
        "",
        f"**Study state:** {progress_label}. **Seed:** {fmt((status.get('config') or {}).get('seed'), 0)}.",
        "",
        "This report is rebuilt from the run artifacts available at invocation time. A running, paused, "
        "or unqualified run is described as such; absent final evaluations are not inferred.",
        "",
        "## Study protocol and qualification",
        "",
        "Model B uses teacher-labelled camera control followed by DAgger and supervised fitting. PPO is "
        "allowed only after two consecutive development passes and the preregistered live-image check. "
        "The supervised checkpoint remains separately identified from any later PPO checkpoint.",
        "",
    ]

    if teacher:
        dev = teacher.get("legacy_development", {})
        dev_m = summary_from(dev)
        stress = teacher.get("stress_training_roads", {})
        stress_counts = outcome_counts(stress)
        stress_rows = stress.get("rows", [])
        stress_attempts = len(stress_rows) if stress_rows else sum(teacher.get("stress_by_side", {}).get(side, {}).get("goal", 0) for side in ("-1", "1"))
        stress_goals = int(stress_counts.get("goal", sum(teacher.get("stress_by_side", {}).get(side, {}).get("goal", 0) for side in ("-1", "1"))))
        md.append("### Teacher qualification")
        md.append("")
        md.append(markdown_table(
            ["Check", "Goals", "Attempts", "Safety failures", "Status"],
            [["Legacy 24-start development", f"{dev_m.get('goals', 0)}", f"{dev_m.get('attempts', 0)}",
              str(sum(int(dev_m.get("outcomes", {}).get(k, 0)) for k in ("collision", "lane_departure", "off_road"))),
              "qualified" if teacher.get("qualified") and dev_m.get("goals") == 24 else "not qualified"],
             ["Training-road recovery stress", str(stress_goals), str(stress_attempts),
              str(sum(int(stress_counts.get(k, 0)) for k in ("collision", "lane_departure", "off_road"))),
              "qualified" if teacher.get("qualified") else "not qualified"]]))
        md.append("Teacher qualification is a prerequisite result, not a Model B student result. "
                  "The stress starts were collected on training roads.")
        md.append("")
    else:
        md.extend(["Teacher qualification artifact is missing; student eligibility cannot be established.", ""])

    iterations = sorted(b_run.glob("dagger_iter_*.json"))
    md.extend(["## DAgger data collection", ""])
    dagger_rows = []
    for path in iterations:
        data = read_json(path) or {}
        attempts = data.get("attempts", [])
        actual_counts = Counter(row.get("outcome", "unknown") for row in attempts)
        condition_counts = data.get("condition_counts", {})
        cond = ", ".join(f"{name}: {count}" for name, count in sorted(condition_counts.items())) or "—"
        policy = ", ".join(sorted({str(row.get("collection_policy", "unknown")) for row in attempts})) or "—"
        dagger_rows.append([str(data.get("iteration", path.stem[-3:])), policy,
                            str(data.get("samples", "—")), str(len(attempts)),
                            "; ".join(f"{key} {value}" for key, value in sorted(actual_counts.items())) or "—",
                            cond, fmt(data.get("mirror_recovery")), fmt(data.get("total_seconds"), 1)])
    md.append(markdown_table(["Iteration", "Collection policy", "Retained samples", "Episodes",
                              "Episode outcomes", "Retained sample strata", "Mirror recovery",
                              "Collection seconds"], dagger_rows))
    if dagger_rows:
        md.append("Iteration 0 is teacher bootstrap. Later rows use student closed-loop collection with teacher labels. "
                  "Strata counts are retained samples, not episode counts. `unrecoverable_pose` is a coverage and "
                  "geometry exclusion heuristic applied beyond the teacher-labeling range, not proof that the "
                  "vehicle is physically unrecoverable; it and other safety outcomes remain in episode totals.")
    else:
        md.append("No DAgger manifests are present yet.")
    event_log = _read_events(b_run / "events.jsonl")
    in_progress = _in_progress_collection(event_log, iterations)
    if in_progress:
        md.append("")
        md.append(in_progress)
    md.append("")

    fit_rows = []
    for path in sorted(b_run.glob("supervised_iter_*.fit.json")):
        data = read_json(path) or {}
        before = data.get("validation_before", {})
        after = data.get("validation_after", {})
        fit_rows.append([path.name.replace(".fit.json", ""), str(data.get("training_samples", "—")),
                         str(data.get("validation_samples", "—")), fmt(before.get("weighted_action_loss")),
                         fmt(after.get("weighted_action_loss")), fmt(data.get("seconds"), 1),
                         fmt(data.get("mirror_recovery")),
                         fmt(after.get("active_steering_sign_accuracy"))])
    md.extend(["## Supervised fitting and closed-loop scores", ""])
    md.append(markdown_table(["Fit", "Training samples", "Validation samples", "Loss before", "Loss after",
                              "Fit seconds", "Mirror recovery", "Offline active-steer sign accuracy"], fit_rows))
    if fit_rows:
        md.append("Mirror recovery, when recorded, is a targeted correction selected after iteration 1 exposed "
                  "outward steering bias on perturbed starts. It is a development-selected augmentation, not an "
                  "independent test condition. Active-steering sign accuracy is an offline train-road diagnostic, "
                  "not a closed-loop generalization score.")
    eval_rows = []
    for path in sorted(b_run.glob("supervised_iter_*_dev.json")):
        name = path.name[:-len("_dev.json")]
        dev_report = read_json(path) or {}
        fixed_report = read_json(b_run / f"{name}_fixed.json") or {}
        confirm_report = read_json(b_run / f"{name}_confirmation.json")
        dev_m = summary_from(dev_report)
        fixed_m = summary_from(fixed_report)
        outcomes = dev_m.get("outcomes", outcome_counts(dev_report))
        strata = stratum_counts(dev_report)
        stratum_text = "; ".join(f"{label}: {counts.get('goal', 0)}/8 goals" for label, counts in strata.items())
        first_right_steer = _mean_first_steer(
            path, b_run / f"{name}_dev.trace.jsonl", side="right")
        fixed_out = fixed_m.get("outcomes", outcome_counts(fixed_report))
        fixed_failures = "; ".join(f"{k} {v}" for k, v in sorted(fixed_out.items()) if k != "goal") or "none"
        visual = None
        state_iteration = next((item for item in status.get("iterations", [])
                                if int(item.get("iteration", -1)) == _iteration_number(name)), {})
        visual = state_iteration.get("visual_dependence")
        eval_rows.append([name, f"{dev_m.get('goals', 0)}/{dev_m.get('attempts', 0)}",
                          f"{fixed_m.get('goals', 0)}/{fixed_m.get('attempts', 0)}",
                          stratum_text,
                          fmt(first_right_steer, 5),
                          "; ".join(f"{k} {v}" for k, v in sorted(outcomes.items()) if k != "goal") or "none",
                          fixed_failures,
                          fmt((visual or {}).get("net_goal_advantage_fraction")),
                          fmt((visual or {}).get("responsive_action_fraction")),
                          "recorded" if confirm_report else "not run"])
    md.append(markdown_table(["Checkpoint", "Live RGB goals", "Fixed image goals", "Live RGB by start stratum",
                              "Mean first steer on right starts",
                              "Live RGB failures", "Fixed image failures", "Net paired goal advantage",
                              "Responsive first actions", "Confirmation"], eval_rows))
    if eval_rows:
        md.append("Each development set retains the legacy 24-start schedule: eight centered, eight left-perturbed, "
                  "and eight right-perturbed starts. Failure counts include lane departures, off-road events, "
                  "collisions, and any invalid attempts recorded in the artifacts. The separate fixed-image column "
                  "uses the paired starts and one frozen initial RGB frame.")
    else:
        md.append("No supervised closed-loop evaluation is recorded.")
    md.append("")

    best = status.get("best", {})
    visual = best.get("visual_dependence", {}) if isinstance(best, dict) else {}
    md.extend(["### Gate decision", ""])
    if qualification:
        md.append(f"The supervised checkpoint qualified at iteration {qualification.get('iteration', 'unknown')} "
                  f"(SHA-256 `{qualification.get('sha256', 'not recorded')}`).")
    elif best:
        md.append(f"The current best recorded supervised checkpoint is iteration {best.get('iteration', 'unknown')}; "
                  f"its qualification flag is `{bool(best.get('qualified'))}`. The recorded image-dependence result is "
                  f"**{visual.get('status', 'not recorded')}**: {visual.get('live_only_goals', '—')} live-only goals, "
                  f"{visual.get('control_only_goals', '—')} fixed-only goals, net advantage "
                  f"{fmt(visual.get('net_goal_advantage_fraction'))}, and responsive first actions "
                  f"{fmt(visual.get('responsive_action_fraction'))}. A single passing evaluation is insufficient: "
                  "two consecutive development passes and the paired image gate are required before PPO.")
    else:
        md.append("No selected supervised checkpoint is recorded.")
    md.append("")

    ppo = status.get("ppo")
    event_rows = []
    events_path = b_run / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "rollout" and event.get("phase") == "ppo":
                event_rows.append(event)
    md.extend(["## PPO fine-tuning and measured costs", ""])
    cost_rows = []
    if teacher:
        tsec = sum(float(teacher.get(key, {}).get("seconds", 0) or 0)
                   for key in ("legacy_development", "stress_training_roads"))
        cost_rows.append(["Teacher qualification scoring", "recorded evaluation time", fmt(tsec, 1)])
    collection_seconds = sum(float((read_json(path) or {}).get("total_seconds", 0) or 0) for path in iterations)
    fit_seconds = sum(float((read_json(path) or {}).get("seconds", 0) or 0)
                      for path in b_run.glob("supervised_iter_*.fit.json"))
    if iterations:
        cost_rows.append(["DAgger state collection", "sum of manifest collection times", fmt(collection_seconds, 1)])
    if fit_rows:
        cost_rows.append(["Supervised fitting", "sum of offline fit times", fmt(fit_seconds, 1)])
    supervised_eval_seconds = 0.0
    supervised_eval_files = list(b_run.glob("supervised_iter_*.json"))
    for path in supervised_eval_files:
        if path.name.endswith(("_dev.json", "_fixed.json", "_confirmation.json")):
            supervised_eval_seconds += float((read_json(path) or {}).get("seconds", 0) or 0)
    if supervised_eval_files:
        cost_rows.append(["Supervised closed-loop evaluation", "dev, fixed-image, and confirmation reports",
                          fmt(supervised_eval_seconds, 1)])
    if isinstance(ppo, dict) or event_rows:
        ppo_steps = int(ppo.get("steps", 0) or 0) if isinstance(ppo, dict) else 0
        ppo_steps = max(ppo_steps, max((int(event.get("steps", 0)) for event in event_rows), default=0))
        ppo_seconds = sum(float(event.get("seconds", 0) or 0) for event in event_rows)
        cost_rows.append(["PPO rollout updates", f"{ppo_steps} transitions; {len(event_rows)} recorded rollouts",
                          fmt(ppo_seconds, 1)])
    ppo_eval_seconds = sum(float((read_json(path) or {}).get("seconds", 0) or 0)
                           for path in b_run.glob("ppo_*_dev.json"))
    ppo_eval_seconds += sum(float((read_json(path) or {}).get("seconds", 0) or 0)
                            for path in b_run.glob("ppo_*_fixed.json"))
    if ppo_eval_seconds:
        cost_rows.append(["PPO development evaluation", "scheduled dev and fixed-image runs",
                          fmt(ppo_eval_seconds, 1)])
    critic = read_json(b_run / "critic_calibration.json")
    if critic:
        cost_rows.append(["PPO critic calibration", f"{critic.get('decisions', '—')} decisions",
                          fmt(critic.get("seconds"), 1)])
    md.append(markdown_table(["Stage", "Coverage", "Seconds"], cost_rows))
    md.append("Collection, supervised fitting, evaluation, and PPO are reported separately. Evaluation seconds "
              "are not folded into learning cost. Missing PPO timing means PPO has not started or has not yet "
              "written a timing record; it is not zero-cost training.")
    if ppo:
        md.append("")
        md.append(f"PPO progress: {ppo.get('steps', 0)} / 32,768 planned transitions; status `{status_label}`. "
                  f"Best PPO checkpoint: `{status.get('ppo_best', 'not recorded')}`.")
    else:
        md.append("PPO is not recorded as started in this run. A missing PPO checkpoint is unavailable, not a zero-score result.")
    md.append("")

    md.extend(["## Reserved final set and final scoring", ""])
    if reservation:
        md.append(f"The frozen Town11 reservation contains {reservation.get('planned_trials', len(reservation.get('starts', [])))} "
                  f"straight trials across {reservation.get('stations', '—')} road stations, on physical road IDs "
                  f"{', '.join(map(str, reservation.get('road_ids', [])))}. It is marked "
                  f"`{reservation.get('status', 'status missing')}`. This reservation is an offline plan and is "
                  "not itself a scored result.")
    else:
        md.append("No final reservation artifact was found.")
    if final_summary:
        md.append("")
        md.append("Final Town11 result artifacts are present:")
        for name, result in sorted(final_summary.get("results", {}).items()):
            live = summary_from(result.get("live", {}))
            fixed = summary_from(result.get("fixed", {}))
            paired = result.get("paired", {})
            md.append(f"- **{name}:** live RGB {live.get('goals', '—')}/{live.get('attempts', '—')}, "
                      f"fixed image {fixed.get('goals', '—')}/{fixed.get('attempts', '—')}, "
                      f"paired gate {paired.get('status', 'not recorded')}.")
        final_eval_seconds = sum(float((read_json(path) or {}).get("seconds", 0) or 0)
                                 for path in final_dir.glob("*_live.json"))
        final_eval_seconds += sum(float((read_json(path) or {}).get("seconds", 0) or 0)
                                  for path in final_dir.glob("*_fixed.json"))
        if final_eval_seconds:
            md.append(f"Recorded Town11 paired scoring time: {fmt(final_eval_seconds, 1)} seconds across live and fixed-image runs.")
    else:
        md.append("No Town11 final scoring summary is present. Final-set conclusions are unavailable.")
    md.append("")
    md.append("### Same-reservation Town11 comparison")
    final_match = _same_reservation_comparison(final_dir, final_summary, c_final_dir,
                                                c_final_summary, reservation,
                                                root / "model_b/results/final_reservation.json")
    if final_match["matched"]:
        md.append("Model A/B and Model C both verified the same frozen reservation, and every reported live and "
                  "fixed-image condition has 24 valid attempts. The results below are matched on this Town11 set:")
        md.append("")
        md.append(markdown_table(["System", "Live RGB goals", "Fixed image goals", "Paired RGB gate"],
                                 final_match["rows"]))
    else:
        md.append("No matched Town11 A/B/C claim is made. Matching requires both reservation checks to pass, the "
                  "same frozen reservation, and 24 valid attempts in each required condition (live and fixed for "
                  "A/B; live for C). "
                  f"Current check: {final_match['reason']}")
        if c_final_summary:
            c_summary = c_final_summary.get("summary", {})
            md.append(f"The separate Model C report records state `{c_final_summary.get('state', 'unknown')}` and "
                      f"{c_summary.get('goals', '—')}/{c_summary.get('attempts', '—')} goals/attempts "
                      f"({c_summary.get('valid', '—')} valid).")
        if final_match.get("valid_subset"):
            md.append("Descriptive results on the reserved starts scored valid by all three systems. "
                      "This subset excludes capture failures and does not replace the planned denominator.")
            md.append(markdown_table(["System", "Live goals", "Fixed image goals"], final_match["valid_subset"]))
    if c_final_summary:
        md.append(f"Model C evaluated through DIO-54 ({c_final_summary.get('backend') or 'backend unavailable'}) "
                  "with its guard disabled. Its checkpoint was trained with oracle observations. "
                  "The comparison matches the simulator trial plan and scoring, with each system using its own observations.")
        if c_final_summary.get("geometry_fallback_count"):
            md.append(f"On {c_final_summary['geometry_fallback_count']} resets, Town11 returned wheel coordinates "
                      "that DIO rejected. The adapter reused the same-server Tesla Model 3 calibration after checking "
                      "vehicle identity, body dimensions, mass, and steering limits.")
        invalid = Counter(row.get("invalid_reason") for row in c_final_summary.get("results", []) if not row.get("valid"))
        if invalid:
            md.append("Model C invalid attempts by cause: " + ", ".join(
                f"{reason or 'unreported'} {count}" for reason, count in invalid.items()) + ".")
    md.append("")

    md.extend(["## Prior model comparisons", "", "### Model A pure PPO", ""])
    continuation = read_json(root / "model_a/results/plateau_comparison.json") or {}
    if continuation.get("seeds"):
        live_goals = sum(row["rgb"]["after"]["goals"] for row in continuation["seeds"])
        fixed_goals = sum(row["fixed"]["after"]["goals"] for row in continuation["seeds"])
        attempts = sum(row["rgb"]["after"]["attempts"] for row in continuation["seeds"])
        md.append(f"After continuing to plateau, the three original Model A policies completed {live_goals}/{attempts} "
                  f"with live RGB and {fixed_goals}/{attempts} with the fixed image on the previous Town03 test set. "
                  "That set is now a regression benchmark.")
    legacy_c = read_json(root / "model_b/runs/compare_c_legacy_dev/model_c_compare.json") or {}
    if legacy_c.get("state") == "completed":
        legacy_summary = legacy_c["summary"]
        md.append("On the separate Town03 development regression set, Model C with its guard disabled "
                  f"completed {legacy_summary['goals']}/{legacy_summary['attempts']} planned starts "
                  f"({legacy_summary['valid']} valid). "
                  f"The selected Model B checkpoint completed {summary_from((best or {}).get('rgb', {})).get('goals', '—')}"
                  "/24 on the same development schedule. Model C retains its native modular observation inputs.")
    if model_a_holdout:
        seeds = model_a_holdout.get("scored_seeds", [])
        attempts = model_a_holdout.get("scored_attempts_per_condition", 24 * len(seeds))
        md.append(f"Model A's independently trained pure-PPO seeds {', '.join(map(str, seeds))} scored "
                  f"{model_a_holdout.get('scored_rgb_goals', '—')} live-RGB goals and "
                  f"{model_a_holdout.get('scored_fixed_goals', '—')} fixed-image goals across "
                  f"{attempts} attempts per condition "
                  "on the Town03 held-out protocol. This is historical context, not a matched Model B comparison.")
        md.append("")
        md.append(markdown_table(["Seed", "Live RGB goals", "Fixed image goals", "Live-only", "Fixed-only", "Both"],
                                 [[f"{p.get('seed')} (dev ref.)" if p.get("seed") == 42 else p.get("seed"), p.get("rgb", {}).get("goals", "—"),
                                   p.get("fixed", {}).get("goals", "—"),
                                   p.get("pair_outcomes", {}).get("rgb_only_goal", 0),
                                   p.get("pair_outcomes", {}).get("fixed_only_goal", 0),
                                   p.get("pair_outcomes", {}).get("both_goal", 0)]
                                  for p in model_a_holdout.get("pairs", [])]))
    else:
        md.append("Model A paired held-out report is missing.")
    md.append("")

    md.extend(["### Model A recovery study", ""])
    recovery_seeds = model_a_recovery.get("seeds", [])
    if recovery_seeds:
        rows = []
        for item in recovery_seeds:
            live = item.get("live", {}).get("summary", {})
            fixed = item.get("fixed", {}).get("summary", {})
            live_out = live.get("outcomes", {})
            fixed_out = fixed.get("outcomes", {})
            rows.append([item.get("seed"), item.get("steps", "—"), item.get("stop_reason", "—"),
                         f"{live.get('goals', '—')}/{live.get('attempts', '—')}",
                         f"{fixed.get('goals', '—')}/{fixed.get('attempts', '—')}",
                         "; ".join(f"{k} {v}" for k, v in sorted(live_out.items()) if k != "goal") or "none",
                         fmt(item.get("warm_start", {}).get("before", {}).get("rmse")),
                         fmt(item.get("warm_start", {}).get("after", {}).get("rmse"))])
        md.append(markdown_table(["Seed", "New PPO steps", "Stop", "Live goals", "Fixed goals", "Live failures", "Warm-start RMSE before", "After"], rows))
        md.append("This is a distinct recovery method with teacher demonstrations and steering warm-start before PPO. "
                  "Its results must not be merged into Model A's pure-PPO totals or described as pure PPO.")
    else:
        md.append("No Model A recovery-study results are available.")
    md.append("")

    md.extend(["### Model C historical stress reference", ""])
    c_ppo = (model_c.get("summaries") or {}).get("PPO", {})
    if c_ppo:
        md.append(f"The historical guarded Model C PPO stress suite recorded {c_ppo.get('goals', '—')} goals, "
                  f"{c_ppo.get('safe', '—')} safe finishes, {c_ppo.get('collisions', '—')} collisions, "
                  f"and {c_ppo.get('scored', '—')} scored trials. It used mixed traffic, signals, and a DIO guard; "
                  "these cases differ from empty-road Town03/Town11 evaluation and are not a matched baseline.")
    else:
        md.append("Model C stress result is missing.")
    md.append("")

    md.extend(["## Interpretation and limitations", "",
               "- Development and fixed-image runs are paired, but repeated attempts share physical roads and are not independent route samples.",
               "- Training-road teacher stress results measure recovery on seen route IDs. Held-out development and the reserved Town11 set have different roles.",
               "- A passing RGB criterion would establish evidence under the predeclared operational threshold, not causal proof of visual understanding.",
               "- Model A pure PPO, Model A recovery, Model B teacher-supervised/DAgger, and Model C guarded stress results differ in training signals, budgets, routes, observations, and task conditions.",
               "- Completion and safety counts retain their planned-attempt denominators; invalid captures are infrastructure failures and are shown separately when present.",
               "- The report only includes artifacts found at its input paths. Missing runs and unfinished stages are left unavailable rather than treated as failures or zeros.",
               "",
               "## Artifact sources", "",
               f"Model B status: `{_rel(status_path, root)}`; teacher: `{_rel(teacher_path, root)}`; "
               f"final reservation: `model_b/results/final_reservation.json`; final scoring directories: "
               f"`{_rel(final_dir, root)}` and `{_rel(c_final_dir, root)}`.",
               f"Model A prior reports: `model_a/results/paired_holdout.json`, `model_a/results/recovery_study.json`, "
               f"and study protocol `model_a/results/study.json`; Model C stress: "
               f"`RL_project/runs/model-stress-test/final_evaluation_20261206.json`.", ""])
    return "\n".join(md)


def _iteration_number(name):
    try:
        return int(name.rsplit("_", 1)[-1])
    except ValueError:
        return -1


def _read_events(path):
    if not Path(path).is_file():
        return []
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def _mean_first_steer(report_path, trace_path, *, side):
    report = read_json(report_path) or {}
    offsets = {}
    for row in report.get("rows", ()):
        offset = float(row.get("offset_m", 0.0))
        if (side == "right" and offset > 0.0) or (side == "left" and offset < 0.0):
            offsets[int(row.get("attempt", -1))] = offset
    first = {}
    path = Path(trace_path)
    if not offsets or not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            attempt = int(record.get("attempt", -1))
            action = record.get("applied_action", record.get("requested_action"))
            if attempt in offsets and attempt not in first and action:
                first[attempt] = float(action[0])
        except (ValueError, TypeError, IndexError):
            continue
    return sum(first.values()) / len(first) if first else None


def _in_progress_collection(events, manifests):
    completed = {int((read_json(path) or {}).get("iteration", -1)) for path in manifests}
    active = [event for event in events if event.get("event") == "collection"
              and event.get("phase") == "dagger_collection"
              and int(event.get("iteration", -1)) not in completed]
    if not active:
        return ""
    latest = active[-1]
    outcomes = "; ".join(f"{key} {value}" for key, value in sorted(latest.get("outcomes", {}).items()))
    suffix = f" Latest progress event: {latest.get('steps', '—')} decisions, {outcomes}." if outcomes else "."
    return (f"A DAgger collection for iteration {latest.get('iteration', 'unknown')} has event-log progress "
            "but no completed manifest; its counts are provisional and are excluded from completed-iteration "
            f"totals{suffix}")


def _reservation_hash(folder, summary):
    plan = read_json(Path(folder) / "frozen_plan.json") or summary.get("plan", {})
    if not plan:
        plan = read_json(Path(folder) / "comparison_plan.json") or {}
    return plan.get("reservation_sha256")


def _reservation_verified(folder):
    check = read_json(Path(folder) / "reservation_check.json") or {}
    return check.get("passed") is True


def _c_reservation_verified(data, reservation_path):
    plan = data.get("start_plan", {})
    verification = plan.get("verification", {})
    source = str(plan.get("reservation", "")).replace("\\", "/").lower()
    expected = str(reservation_path).replace("\\", "/").lower()
    return (plan.get("name") == "model_b_reserved_final_straights"
            and int(plan.get("count", 0) or 0) == 24
            and verification.get("passed") is True
            and source.endswith("model_b/results/final_reservation.json")
            and expected.endswith("model_b/results/final_reservation.json"))


def _result_metrics(value):
    if not isinstance(value, dict):
        return None, None, {}
    live = summary_from(value.get("live", {}))
    fixed = summary_from(value.get("fixed", {}))
    return live, fixed, value.get("paired", {})


def _all_24_valid(summary):
    return (int(summary.get("attempts", 0) or 0) == 24
            and int(summary.get("valid", 0) or 0) == 24)


def _reservation_start_key(row):
    return (tuple(sorted(map(int, row.get("road_ids", ())))),
            tuple(sorted(map(int, row.get("lane_ids", ())))),
            # Route IDs use the catalog's stable two-decimal station suffix.
            round(float(row.get("start_s", 0.0)), 2),
            round(float(row.get("offset_m", 0.0)), 3),
            round(float(row.get("yaw_deg", 0.0)), 3))


def _c_start_key(row):
    match = re.search(r"_straight_r(-?\d+)_l(-?\d+)_s(-?\d+(?:\.\d+)?)$", str(row.get("route_id", "")))
    if not match:
        return None
    road, lane, station = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return ((road,), (lane,), round(station, 2), round(float(row.get("offset_m", 0.0)), 3),
            round(float(row.get("yaw_deg", 0.0)), 3))


def _same_reservation_comparison(a_dir, a_data, c_dir, c_data, reservation, reservation_path):
    if not a_data or not c_data:
        return {"matched": False, "rows": [], "reason": "A/B or C Town11 summary is missing"}
    if not _reservation_verified(a_dir):
        return {"matched": False, "rows": [], "reason": "A/B reservation_check.json is missing or did not pass"}
    if not _c_reservation_verified(c_data, reservation_path):
        return {"matched": False, "rows": [], "reason": "C did not record a passing verification of this reserved 24-start plan"}
    a_hash = _reservation_hash(a_dir, a_data)
    current_hash = hashlib.sha256(Path(reservation_path).read_bytes()).hexdigest() if Path(reservation_path).is_file() else None
    if not a_hash or not current_hash or a_hash != current_hash:
        return {"matched": False, "rows": [], "reason": "A/B frozen reservation hash differs from the current reserved plan"}
    a_results = a_data.get("results", {})
    c_rows = c_data.get("results", [])
    c_summary = c_data.get("summary", {})
    if not a_results or not c_rows:
        return {"matched": False, "rows": [], "reason": "A/B or C per-system trial results are missing"}
    if int(c_summary.get("attempts", 0) or 0) != 24 or len(c_rows) != 24:
        return {"matched": False, "rows": [], "reason": "C did not attempt all 24 reserved trials"}
    expected_starts = {_reservation_start_key(row) for row in reservation.get("starts", ())}
    actual_starts = {_c_start_key(row) for row in c_rows}
    if not expected_starts or actual_starts != expected_starts:
        return {"matched": False, "rows": [],
                "reason": "C trial road IDs or poses do not reproduce all 24 reserved starts"}
    valid_c = {_c_start_key(row) for row in c_rows if row.get("valid")}
    if 0 < len(valid_c) < 24:
        subset = []
        for name in a_results:
            scores = []
            for mode in ("live", "fixed"):
                trial_file = read_json(Path(a_dir) / f"{name}_{mode}.json") or {}
                rows = trial_file.get("rows", [])
                keys = {_c_start_key({**row, "route_id": row.get("route")})
                        for row in rows if row["outcome"] != "invalid"}
                if keys != expected_starts:
                    return {"matched": False, "rows": [], "reason": "C has invalid trials"}
                goals = sum(row["outcome"] == "goal"
                            and _c_start_key({**row, "route_id": row.get("route")}) in valid_c for row in rows)
                scores.append(f"{goals}/{len(valid_c)}")
            subset.append([name, *scores])
        subset.append(["Model C", f"{c_summary.get('goals', 0)}/{len(valid_c)}", "not scored"])
        return {"matched": False, "rows": [], "reason": "C has invalid captures",
                "valid_subset": subset}
    if len(valid_c) != 24:
        return {"matched": False, "rows": [], "reason": "C has no valid reserved trials"}
    selected = []
    for name, result in a_results.items():
        live, fixed, paired = _result_metrics(result)
        if not _all_24_valid(live) or not _all_24_valid(fixed):
            return {"matched": False, "rows": [],
                    "reason": f"{name} lacks 24/24 valid live and fixed-image trials"}
        selected.append([name, f"{live.get('goals', 0)}/24", f"{fixed.get('goals', 0)}/24",
                         paired.get("status", "not recorded")])
    selected.append(["Model C", f"{c_summary.get('goals', 0)}/24", "not scored",
                     "not scored"])
    return {"matched": True, "rows": selected, "reason": "same reservation and valid denominators"}


def _rel(path, root):
    try:
        return str(Path(path).resolve().relative_to(root))
    except ValueError:
        return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="workspace root")
    parser.add_argument("--run", default="model_b/runs/seed_42", help="Model B run folder")
    parser.add_argument("--teacher", default="model_b/runs/teacher_qualification/qualification.json")
    parser.add_argument("--final-dir", default="model_b/runs/final_town11")
    parser.add_argument("--c-final-dir", default="model_b/runs/compare_c_town11_final")
    parser.add_argument("--output", type=Path, help="Markdown output path; defaults to model_b/results/REPORT.md")
    args = parser.parse_args(argv)
    output = args.output or (Path(args.root) / "model_b/results/REPORT.md")
    output = output if output.is_absolute() else Path(args.root) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(args), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
