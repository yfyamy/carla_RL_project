"""Model B evaluation protocol helpers.

The legacy development schedule deliberately reuses Model A's frozen starts
byte for byte. New Model B transfer and RGB-dependence checks are kept here so
they cannot silently change Model A's evaluation code.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
import json

import numpy as np

from model_a.evaluation import fixed_starts as _legacy_fixed_starts
from model_a.routes import build_catalog, load_opendrive_map


FRESH_TOWN = "Town11"
FRESH_MAP_NAME = "Town11"
FINAL_TRIALS_PER_GEOMETRY = 24
RGB_MIN_PAIRS = 24
RGB_MIN_LIVE_ONLY_ADVANTAGE = 0.20
RGB_MIN_ACTION_DELTA = 0.05
RGB_MIN_RESPONSIVE_FRACTION = 0.75
MATCHED_BASELINE_CAVEATS = (
    "Model A's primary study used Town03_Opt empty-road follow routes and 44 m goals; its held-out "
    "runs used 24 paired test starts per policy.",
    "Model A live-RGB and fixed-image conditions share checkpoint/start protocol, but its numeric "
    "speed-command control was independently trained, used a smaller policy, and disabled rendering.",
    "Model C historical guarded stress results (35 goals, 26 safe finishes, 13 collisions in 48) "
    "use different stress cases and do not form a matched architecture baseline.",
    "Cross-model comparisons remain descriptive unless training data, budgets, selection rules, "
    "runtime conditions, reward, and evaluation starts are matched.",
)


def legacy_development_starts(catalog, stage="straights"):
    """Return the exact legacy Model A dev route/offset/yaw sequence."""
    return list(_legacy_fixed_starts(catalog, "dev", stage))


def perturbed_starts(catalog, split="test", geometries=("straight",), stations=8,
                     lateral_m=0.65, yaw_deg=6.0):
    """Build deterministic centered and signed left/right recovery starts."""
    if stations < 1 or lateral_m < 0 or yaw_deg < 0:
        raise ValueError("stations must be positive and perturbations nonnegative")
    starts = []
    for geometry in geometries:
        routes = catalog[split][geometry]
        if len(routes) < stations:
            raise ValueError(f"{split} needs {stations} {geometry} routes, found {len(routes)}")
        indices = np.linspace(0, len(routes) - 1, stations, dtype=int)
        for index, route_index in enumerate(indices):
            route = routes[int(route_index)]
            sign = 1 if index % 2 == 0 else -1
            for label, offset, yaw in (("centered", 0.0, 0.0),
                                       ("left_perturbed", -lateral_m, sign * yaw_deg),
                                       ("right_perturbed", lateral_m, -sign * yaw_deg)):
                start = _materialize(route, offset, yaw)
                # Start is immutable in Model A; metadata lives on wrapper-free
                # identity derived by callers from route.id, offset and yaw.
                starts.append(start)
    return starts


def summarize_recovery(rows):
    """Summarize centered and perturbed rows with attempts as denominator."""
    groups = {}
    for row in rows:
        label = row.get("condition") or row.get("start_condition")
        if label is None:
            offset = float(row.get("offset_m", 0.0))
            label = "centered" if abs(offset) < 1e-9 else (
                "left_perturbed" if offset < 0 else "right_perturbed")
        groups.setdefault(label, []).append(row)
    result = {}
    for label, group in sorted(groups.items()):
        outcomes = Counter(row.get("outcome", "invalid") for row in group)
        valid = [row for row in group if row.get("outcome") not in (None, "invalid")]
        result[label] = {
            "attempts": len(group), "valid": len(valid),
            "goals": outcomes.get("goal", 0),
            "completion": outcomes.get("goal", 0) / len(group) if group else None,
            "outcomes": dict(outcomes),
            "mean_progress_fraction": _mean(
                min(1.0, float(r.get("progress_m", 0.0)) / max(float(r.get("route_m", 1.0)), 1e-9))
                for r in valid),
            "mean_abs_lateral_m": _mean(float(r["mean_abs_lateral_m"]) for r in valid
                                         if r.get("mean_abs_lateral_m") is not None),
        }
    return result


def evaluate_pair(live_rows, control_rows, *, pair_key="pair_id"):
    """Compare paired live-RGB and fixed-image rows; missing/invalid pairs stay visible."""
    live = {_pair_id(row, pair_key): row for row in live_rows}
    control = {_pair_id(row, pair_key): row for row in control_rows}
    common = sorted(live.keys() & control.keys(), key=str)
    pairs = []
    for key in common:
        a, b = live[key], control[key]
        delta = a.get("first_action_abs_delta_fixed_rgb")
        if delta is None:
            delta = _delta(a.get("first_action"), b.get("first_action"))
        pairs.append({"pair_id": key, "live_outcome": a.get("outcome"),
                      "control_outcome": b.get("outcome"),
                      "live_goal": a.get("outcome") == "goal",
                      "control_goal": b.get("outcome") == "goal",
                      "live_action": _action(a), "control_action": _action(b),
                      "action_delta": delta})
    return {"matched_pairs": len(pairs), "unmatched_live": sorted(live.keys() - control.keys(), key=str),
            "unmatched_control": sorted(control.keys() - live.keys(), key=str), "pairs": pairs}


def rgb_dependence_gate(live_rows, control_rows=None, *, min_pairs=RGB_MIN_PAIRS,
                        min_live_only_advantage=RGB_MIN_LIVE_ONLY_ADVANTAGE,
                        min_action_delta=RGB_MIN_ACTION_DELTA,
                        min_responsive_fraction=RGB_MIN_RESPONSIVE_FRACTION):
    """Apply a predeclared paired gate for useful dependence on live RGB.

    Requires at least 24 matched valid trials, at least a 20 point net
    live-only goal advantage (and five net discordant outcomes), plus actions
    changing by >=0.05 on >=75% of matched first observations. This is a
    conservative operational criterion, not a causal proof.
    """
    if control_rows is None:
        # Accept already paired records when a caller has materialized them.
        pairs = list(live_rows)
    else:
        pairs = evaluate_pair(live_rows, control_rows)["pairs"]
    usable = [p for p in pairs if p.get("live_outcome") not in (None, "invalid")
              and p.get("control_outcome") not in (None, "invalid")]
    live_only = sum(p["live_goal"] and not p["control_goal"] for p in usable)
    control_only = sum(p["control_goal"] and not p["live_goal"] for p in usable)
    deltas = [float(p["action_delta"]) if np.isscalar(p.get("action_delta")) else
              float(np.mean(np.asarray(p["action_delta"], dtype=float)))
              for p in usable if p.get("action_delta") is not None]
    responsive = sum(delta >= min_action_delta for delta in deltas)
    n = len(usable)
    net_advantage = (live_only - control_only) / n if n else 0.0
    responsive_fraction = responsive / len(deltas) if deltas else 0.0
    passed = (n >= min_pairs and live_only - control_only >= max(5, math.ceil(min_live_only_advantage * n))
              and net_advantage >= min_live_only_advantage
              and len(deltas) >= min_pairs and responsive_fraction >= min_responsive_fraction)
    return {"status": "PASS" if passed else "NOT_ESTABLISHED", "passed": passed,
            "predeclared_criteria": {"minimum_valid_pairs": min_pairs,
                                     "minimum_net_goal_advantage_fraction": min_live_only_advantage,
                                     "minimum_net_discordant_goals": 5,
                                     "minimum_first_action_abs_delta": min_action_delta,
                                     "minimum_responsive_fraction": min_responsive_fraction},
            "valid_pairs": n, "live_only_goals": live_only, "control_only_goals": control_only,
            "net_goal_advantage_fraction": net_advantage,
            "action_pairs": len(deltas), "responsive_action_pairs": responsive,
            "responsive_action_fraction": responsive_fraction,
            "matched_baseline_caveats": list(MATCHED_BASELINE_CAVEATS),
            "interpretation": "paired evidence under this protocol; not a causal proof"}


def fresh_straight_catalog(xodr_path=None, *, map_name=FRESH_MAP_NAME, goal_distance_m=44.0):
    """Build a fresh map catalog from local XODR only; does not start CARLA."""
    if xodr_path is None:
        xodr_path = _fresh_xodr_path()
    road_map = load_opendrive_map(xodr_path, map_name=map_name)
    return build_catalog(road_map, goal_distance_m=goal_distance_m)


def final_straight_starts(catalog, prior_road_ids=(), *, split="test", stations=8):
    """Reserve the fixed 24-trial straight set and reject previously seen roads."""
    report = verify_split_disjoint(catalog, prior_road_ids=prior_road_ids)
    if not report["passed"]:
        raise ValueError("fresh final split is not disjoint: " + str(report["issues"]))
    routes = catalog[split]["straight"]
    if len(routes) < stations:
        raise ValueError(f"final split has {len(routes)} straight windows; {stations} required")
    return perturbed_starts(catalog, split=split, geometries=("straight",), stations=stations)


def write_final_reservation(path=None, *, prior_road_ids=()):
    """Persist the immutable offline 24-start holdout plan with road IDs."""
    prior_road_ids = tuple(map(int, prior_road_ids))
    catalog = fresh_straight_catalog()
    starts = final_straight_starts(catalog, prior_road_ids=prior_road_ids)
    records = []
    for index, start in enumerate(starts):
        route = start.route
        offset, yaw = float(start.offset), float(start.yaw)
        condition = "centered" if offset == 0.0 and yaw == 0.0 else (
            "left_perturbed" if offset < 0 else "right_perturbed")
        records.append({"trial": index, "route_id": route.id, "geometry": route.geometry,
                        "map": route.map_name, "road_ids": sorted(map(int, route.road_ids)),
                        "lane_ids": sorted(map(int, route.lane_ids)),
                        "start_s": round(float(route.start_s), 3), "offset_m": offset,
                        "yaw_deg": yaw, "condition": condition})
    reservation = {"protocol": "model_b_final_straight_v1",
                   "status": "reserved_offline_not_evaluated", "map": catalog.map_name,
                   "map_aliases": ["Town11", "Town11_Opt"],
                   "xodr": str(_fresh_xodr_path().relative_to(Path(__file__).resolve().parents[1])),
                   "goal_distance_m": 44.0, "planned_trials": len(records), "stations": 8,
                   "conditions_per_station": ["centered", "left_perturbed", "right_perturbed"],
                   "prior_town11_road_ids_checked": sorted(map(int, prior_road_ids)),
                   "road_ids": sorted({road for row in records for road in row["road_ids"]}),
                   "starts": records,
                   "provenance": "Generated from local Town11 OpenDRIVE only; no live CARLA run."}
    if len(records) != FINAL_TRIALS_PER_GEOMETRY:
        raise ValueError(f"reservation expected {FINAL_TRIALS_PER_GEOMETRY} trials, got {len(records)}")
    destination = Path(path) if path is not None else Path(__file__).resolve().parent / "results" / "final_reservation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(reservation, indent=2) + "\n", encoding="utf-8")
    return reservation


def verify_final_reservation(catalog, reservation):
    """Compare a regenerated plan to reservation; map aliases are tolerated."""
    expected = sorted(_reservation_key(row) for row in reservation.get("starts", ()))
    starts = final_straight_starts(catalog, prior_road_ids=reservation.get("prior_town11_road_ids_checked", ()))
    actual = sorted(_start_key(start) for start in starts)
    map_ok = _map_alias(getattr(catalog, "map_name", "")) in {
        _map_alias(value) for value in reservation.get("map_aliases", ())}
    return {"passed": expected == actual and map_ok, "map_alias_match": map_ok,
            "expected_trials": len(expected), "actual_trials": len(actual),
            "missing": [list(x) for x in sorted(set(expected) - set(actual))],
            "unexpected": [list(x) for x in sorted(set(actual) - set(expected))]}


def verify_split_disjoint(catalog, prior_road_ids=()):
    """Verify map split road IDs are disjoint and no selected map IDs are prior."""
    split_roads = {split: {int(road) for geometry in catalog[split].values()
                           for route in geometry for road in route.road_ids}
                   for split in ("train", "dev", "test")}
    overlaps = {}
    names = list(split_roads)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = sorted(split_roads[left] & split_roads[right])
            if shared:
                overlaps[f"{left}:{right}"] = shared
    prior = {int(value) for value in prior_road_ids}
    final = split_roads["test"]
    prior_overlap = sorted(final & prior)
    issues = []
    if overlaps:
        issues.append("road IDs overlap across generated train/dev/test splits")
    if prior_overlap:
        issues.append("final test road IDs overlap supplied prior-study road IDs")
    return {"passed": not issues, "map": getattr(catalog, "map_name", None),
            "physical_road_ids_by_split": {key: sorted(value) for key, value in split_roads.items()},
            "split_overlaps": overlaps, "prior_final_road_overlap": prior_overlap, "issues": issues}


def _materialize(route, offset, yaw):
    from model_a.routes import materialize_route
    return materialize_route(route, lateral_offset_m=offset, yaw_offset_deg=yaw)


def _pair_id(row, field):
    if field in row:
        return row[field]
    return (row.get("route", row.get("route_id")), row.get("offset_m", 0.0), row.get("yaw_deg", 0.0))


def _action(row):
    if row.get("action") is not None:
        return row["action"]
    if row.get("first_action") is not None:
        return row["first_action"]
    if row.get("first_action_abs_delta_fixed_rgb") is not None:
        return row["first_action_abs_delta_fixed_rgb"]
    return None


def _delta(a, b):
    if a is None or b is None:
        return None
    aa, bb = np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)
    return float(np.mean(np.abs(aa - bb))) if aa.shape == bb.shape and aa.size else None


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _fresh_xodr_path():
    root = Path(__file__).resolve().parents[1] / "WindowsNoEditor" / "CarlaUE4" / "Content" / "Carla" / "Maps"
    return root / FRESH_TOWN / "OpenDrive" / f"{FRESH_TOWN}.xodr"


def _start_key(start):
    return (tuple(sorted(map(int, start.route.road_ids))), tuple(sorted(map(int, start.route.lane_ids))),
            round(float(start.route.start_s), 3), round(float(start.offset), 3), round(float(start.yaw), 3))


def _reservation_key(record):
    return (tuple(sorted(map(int, record["road_ids"]))), tuple(sorted(map(int, record["lane_ids"]))),
            round(float(record["start_s"]), 3), round(float(record["offset_m"]), 3),
            round(float(record["yaw_deg"]), 3))


def _map_alias(value):
    value = str(value)
    return value[:-4] if value.endswith("_Opt") else value


__all__ = ["FRESH_TOWN", "FRESH_MAP_NAME", "FINAL_TRIALS_PER_GEOMETRY", "MATCHED_BASELINE_CAVEATS",
           "legacy_development_starts", "perturbed_starts", "summarize_recovery",
           "evaluate_pair", "rgb_dependence_gate", "fresh_straight_catalog",
           "final_straight_starts", "write_final_reservation", "verify_final_reservation",
           "verify_split_disjoint"]
