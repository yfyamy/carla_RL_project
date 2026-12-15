"""Read-only diagnosis of frozen Model D S-curve traces."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

from model_a.routes import load_opendrive_map
from model_d.continuation import heading_changes, route_options


ROOT = Path(__file__).resolve().parents[1]
LADDER = ROOT / "results/model_d/frozen_ladder"
MAP_PATH = ROOT / "WindowsNoEditor/CarlaUE4/Content/Carla/Maps/OpenDrive/Town07_Opt.xodr"
OUTPUT = ROOT / "results/model_d_urban/diagnostics"


def median(values):
    return statistics.median(values) if values else None


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def first_reversal(route):
    """Find opposing net-heading changes, requiring eight degrees each way."""
    changes = heading_changes(route)
    distance = 0.0
    positions = [0.0]
    for first, second in zip(route.waypoints, route.waypoints[1:]):
        a, b = first.transform.location, second.transform.location
        distance += math.hypot(float(b.x-a.x), float(b.y-a.y))
        positions.append(distance)
    initial_direction = 0
    initial_degrees = 0.0
    reversal_progress = None
    reversal_confirmed = False
    opposing_degrees = 0.0
    for index, change in enumerate(changes):
        if initial_direction == 0:
            initial_degrees += change
            if abs(initial_degrees) >= 8.0:
                initial_direction = 1 if initial_degrees > 0 else -1
        elif not reversal_confirmed:
            if change * initial_direction < 0:
                opposing_degrees += change
                if abs(opposing_degrees) >= 8.0:
                    reversal_progress = positions[index+1]
                    reversal_confirmed = True
            elif change * initial_direction > 0:
                opposing_degrees = 0.0
    return {"initial_heading_change_deg": initial_degrees,
            "initial_direction": initial_direction,
            "reversal_progress_m": reversal_progress,
            "total_length_m": distance,
            "net_heading_deg": float(sum(changes)),
            "total_absolute_heading_deg": float(sum(abs(x) for x in changes)),
            "reversal_available": reversal_confirmed}


def trace_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def episode_metrics(rows, reversal):
    terminal = rows[-1]
    progress = float(terminal["progress_m"])
    rev = reversal["reversal_progress_m"]
    actions = [float(row["requested_action"][0]) for row in rows]
    initial_direction = reversal["initial_direction"]

    def steering(low, high):
        selected = [float(row["requested_action"][0]) for row in rows
                    if low <= float(row["progress_m"]) < high]
        return mean(selected)

    return {
        "attempt": int(terminal["attempt"]),
        "route": terminal["route"],
        "offset_m": float(terminal["offset_m"]),
        "yaw_deg": float(terminal["yaw_deg"]),
        "outcome": terminal["outcome"],
        "progress_m": progress,
        "route_m": float(terminal["route_m"]),
        "progress_fraction": progress / float(terminal["route_m"]),
        "terminal_lateral_m": float(terminal["lateral_m"]),
        "mean_speed_mps": float(terminal["mean_speed_mps"]),
        "mean_speed_before_reversal_mps": mean(
            float(row["speed_mps"]) for row in rows if rev is not None and float(row["progress_m"]) < rev),
        "reversal_progress_m": rev,
        "ended_before_reversal": rev is not None and progress < rev,
        "mean_steering_first_5m": steering(0., 5.),
        "steering_aligned_with_first_bend_first_5m":
            (steering(0., 5.) * initial_direction if initial_direction else None),
        "mean_steering_3m_before_reversal": steering(max(0., (rev or 0.)-3.), rev or 0.)
            if rev is not None else None,
        "mean_steering_5m_after_reversal": steering(rev or 0., (rev or 0.)+5.)
            if rev is not None else None,
        "steering_aligned_with_second_bend_first_5m":
            (steering(rev, rev+5.) * -initial_direction
             if rev is not None and initial_direction and steering(rev, rev+5.) is not None else None),
        "mean_steering_final_5m": steering(max(0., progress-5.), progress),
        "mean_absolute_steering": mean(abs(value) for value in actions),
        "mean_steering_change_per_decision": mean(abs(b-a) for a,b in zip(actions, actions[1:])),
        "requested_applied_mismatch_count": sum(
            row["requested_action"] != row["applied_action"] for row in rows),
        "row_count": len(rows),
    }


def inspect_direction(side, routes):
    path = LADDER / "s_curve" / f"live_{side}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for row in trace_rows(path.with_name(f"live_{side}.trace.jsonl")):
        grouped[int(row["attempt"])].append(row)
    episodes = []
    for summary_row in report["rows"]:
        route = routes.get(summary_row["route"])
        if route is None:
            raise ValueError(f"Unable to find route in Town07 OpenDrive: {summary_row['route']}")
        geometry = first_reversal(route)
        samples = grouped.get(int(summary_row["attempt"]), [])
        episode = episode_metrics(samples, geometry) if samples else {
            "attempt": int(summary_row["attempt"]), "route": summary_row["route"],
            "outcome": summary_row["outcome"], "trace_missing": True}
        episode["route_geometry"] = geometry
        episodes.append(episode)

    failures = [episode for episode in episodes if episode["outcome"] != "goal"]
    reversal_episodes = [episode for episode in episodes if episode["route_geometry"]["reversal_available"]]
    reversal_failures = [episode for episode in reversal_episodes if episode["outcome"] != "goal"]
    return {
        "category": side,
        "attempts": len(episodes),
        "safe_goals": sum(episode["outcome"] == "goal" for episode in episodes),
        "outcomes": dict(Counter(episode["outcome"] for episode in episodes)),
        "reversal_route_count": len({e["route"] for e in episodes
                                      if e["route_geometry"]["reversal_available"]}),
        "attempts_on_reversal_routes": len(reversal_episodes),
        "failures_on_reversal_routes": len(reversal_failures),
        "failures_ending_before_reversal": sum(e["ended_before_reversal"] for e in reversal_failures),
        "failures_ending_after_reversal": sum(not e["ended_before_reversal"] for e in reversal_failures),
        "failures_on_routes_without_reversal": len(failures) - len(reversal_failures),
        "failed_attempt_lateral_sign": dict(Counter(
            "positive" if e.get("terminal_lateral_m", 0.) > 0 else "negative" for e in failures)),
        "failed_median_progress_m": median([e["progress_m"] for e in failures]),
        "failed_median_progress_fraction": median([e["progress_fraction"] for e in failures]),
        "failed_median_speed_mps": median([e["mean_speed_mps"] for e in failures]),
        "success_median_speed_mps": median([e["mean_speed_mps"] for e in episodes
                                            if e["outcome"] == "goal"]),
        "failed_steering_mean_first_5m": mean([e["mean_steering_first_5m"] for e in failures]),
        "failed_steering_aligned_first_bend": mean([
            e["steering_aligned_with_first_bend_first_5m"] for e in failures
            if e["steering_aligned_with_first_bend_first_5m"] is not None]),
        "failed_steering_mean_after_reversal": mean([
            e["mean_steering_5m_after_reversal"] for e in failures
            if e["mean_steering_5m_after_reversal"] is not None]),
        "failed_steering_aligned_second_bend": mean([
            e["steering_aligned_with_second_bend_first_5m"] for e in failures
            if e["steering_aligned_with_second_bend_first_5m"] is not None]),
        "failed_steering_mean_final_5m": mean([e["mean_steering_final_5m"] for e in failures]),
        "failed_steering_change_per_decision": mean([
            e["mean_steering_change_per_decision"] for e in failures
            if e["mean_steering_change_per_decision"] is not None]),
        "episodes": episodes,
    }


def render(report):
    lines = ["# Frozen S-curve failure diagnosis", "",
             f"Checkpoint SHA-256 `{report['checkpoint_sha256']}`. Read-only trace analysis, "
             "no simulation or model updates.", "",
             "| First bend | Attempts | Safe goals | Outcome counts | Failures before/after reversal | "
             "Failed lateral sign | Failed median progress | Failed median speed |", "|---|---:|---:|---|---:|---:|---|---:|---:|"]
    for side in report["directions"]:
        lines.append(f"| {side['category']} | {side['attempts']} | {side['safe_goals']}/24 | "
                     f"{side['outcomes']} | "
                     f"{side['failures_ending_before_reversal']}/{side['failures_ending_after_reversal']} "
                     f"of {side['failures_on_reversal_routes']} failures on reversal routes; "
                     f"{side['failures_on_routes_without_reversal']} on routes without a confirmed reversal | "
                     f"{side['failed_attempt_lateral_sign']} | "
                     f"{side['failed_median_progress_m']:.1f} m "
                     f"({side['failed_median_progress_fraction']:.0%}) | "
                     f"{side['failed_median_speed_mps']:.2f} m/s |")
    lines += ["", "## Steering and route evidence", ""]
    for side in report["directions"]:
        post_steer = side["failed_steering_aligned_second_bend"]
        post_text = (f" {post_steer:+.3f} aligned with the second bend on the "
                     f"{side['failures_ending_after_reversal']} failures that passed it."
                     if post_steer is not None else " No failed attempt had enough post-reversal trace to compare steering.")
        lines.append(f"- {side['category']} first. Failed attempts' mean requested steering in the first "
                     f"5 m was {side['failed_steering_mean_first_5m']:+.3f} raw and "
                     f"{side['failed_steering_aligned_first_bend']:+.3f} after multiplying by first-bend "
                     f"direction. The corresponding last-5-m raw mean was "
                     f"{side['failed_steering_mean_final_5m']:+.3f}; mean per-decision steering change "
                     f"was {side['failed_steering_change_per_decision']:.3f}.{post_text}")
    lines += ["", "The Town07 route catalog confirms that both evaluation groups include opposing heading "
              "changes. Most failures on qualifying left-first and right-first reversal courses terminate "
              "before the opposing curvature accumulates eight degrees: the first curve itself is already "
              "a common failure point. A minority of attempts completes the first curve and then fails. "
              "Failure offsets point toward "
              "the positive boundary on left-first starts and toward the negative boundary on right-first "
              "starts. That is consistent with tracking loss on the direction of the first curve.", "",
              "The measured mean speeds of failed and successful attempts overlap. The episode-level mean "
              "speed does not support excess speed as the sole cause. Actions generally become strongly "
              "opposed to the original bend after curvature changes, but traces do not record vehicle "
              "yaw rate, steering wheel angle, road-image interpretation, nor desired path curvature. "
              "They cannot establish whether policy steering reversal is delayed or whether it follows "
              "an inaccurate visual estimate.", "",
              "## Map confound", "",
              "The failed evaluation used Town07_Opt, which supplied perception validation examples but "
              "was held out from PPO driving. Matched sharp bends were measured in Town10HD_Opt. The "
              "comparison therefore changes map appearance, route curvature and road geometry together. "
              "No matched Town07 single-bend driving control exists in the saved evaluation cohort. "
              "The S-curve result diagnoses a Town07 S-curve failure and cannot isolate curvature reversal "
              "from town transfer.", "",
              "Start poses on a route station share the same physical road section and are not independent "
              "road samples. The trace analysis preserves all 24 attempts and uses routes with repeated "
              "poses. See the per-attempt JSON for route station, reversal position, steering windows and "
              "terminal outcome.", "",
              "## Artifact sources", "",
              "- [Machine-readable diagnosis](s_curve_diagnosis.json)",
              "- [Live left-first traces](../../model_d/frozen_ladder/s_curve/live_left.trace.jsonl)",
              "- [Live right-first traces](../../model_d/frozen_ladder/s_curve/live_right.trace.jsonl)",
              "- [Original frozen ladder results](../../model_d/frozen_ladder/summary.json)",
              "- [Diagnostic script](../../../model_d_urban/diagnose.py)", ""]
    return "\n".join(lines)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((LADDER / "summary.json").read_text(encoding="utf-8"))
    routes_by_direction = {}
    town = load_opendrive_map(MAP_PATH, "Town07_Opt")
    for direction in ("left", "right"):
        routes_by_direction[direction] = {route.id: route
                                          for route in route_options(town, "s_curve")[direction]}
    report = {
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "analysis": "episode traces joined to offline Town07 OpenDRIVE route curvature",
        "reversal_definition": "At least 8 degrees cumulative signed opposing heading after the initial 8 degree bend",
        "directions": [inspect_direction(direction, routes_by_direction[direction])
                       for direction in ("left", "right")],
    }
    path = OUTPUT / "s_curve_diagnosis.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(render(report), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
