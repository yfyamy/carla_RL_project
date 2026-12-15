"""Offline, deterministic CARLA route catalog for Model A.

Routes are built from ``carla.Map.get_topology()`` and waypoint traversal. No
simulator connection is used. Every route stays on one physical OpenDRIVE road
ID, uses driving lanes only, and excludes junction waypoints. Positive lateral
offset/yaw follows CARLA's local right-vector convention.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import carla

SPLITS = ("train", "dev", "test")
GEOMETRIES = ("straight", "left", "right")
DEFAULT_GOAL_DISTANCE_M = 90.0
DEFAULT_SAMPLE_RESOLUTION_M = 2.0
DEFAULT_STATION_SPACING_M = 12.0
DEFAULT_JUNCTION_CLEARANCE_M = 12.0
DEFAULT_MIN_DEV_STRAIGHT_STATIONS = 8

# Eight straight stations x these three paired conditions provide 24 trials.
# Positive offset/yaw points right; a left-side start is aimed back toward center.
DEV_TRIAL_VARIANTS = (
    {"name": "left_recovery", "lateral_offset_m": -0.55, "yaw_offset_deg": 4.0},
    {"name": "centered", "lateral_offset_m": 0.0, "yaw_offset_deg": 0.0},
    {"name": "right_recovery", "lateral_offset_m": 0.55, "yaw_offset_deg": -4.0},
)


@dataclass(frozen=True)
class RouteSpec:
    """A fixed route window sampled from one non-junction road and lane."""
    id: str
    split: str
    geometry: str
    map_name: str
    waypoints: Tuple[object, ...]
    road_ids: Tuple[int, ...]
    lane_ids: Tuple[int, ...]
    start_s: float
    end_s: float
    station_m: float
    length_m: float
    heading_delta_deg: float
    cumulative_abs_heading_deg: float
    heading_coherence: float
    lane_width_m: float
    sample_resolution_m: float
    station_spacing_m: float
    junction_clearance_m: float
    goal_distance_m: float

    @property
    def station_key(self) -> Tuple[str, int, int, float]:
        return (self.map_name, self.road_ids[0], self.lane_ids[0], round(self.start_s, 2))

    def metadata(self) -> dict:
        """Return JSON-safe geometry plus the road/lane station to reproduce it."""
        first, last = self.waypoints[0], self.waypoints[-1]
        a, b = first.transform.location, last.transform.location
        return {
            "id": self.id, "route_id": self.id, "split": self.split,
            "geometry": self.geometry, "map": self.map_name,
            "road_ids": list(self.road_ids), "lane_ids": list(self.lane_ids),
            "primary_road_id": self.road_ids[0], "lane_id": self.lane_ids[0],
            "start_s": round(self.start_s, 3), "end_s": round(self.end_s, 3),
            "station_m": round(self.station_m, 3), "length_m": round(self.length_m, 3),
            "heading_delta_deg": round(self.heading_delta_deg, 4),
            "cumulative_abs_heading_deg": round(self.cumulative_abs_heading_deg, 4),
            "heading_coherence": round(self.heading_coherence, 6),
            "lane_width_m": round(self.lane_width_m, 3), "non_junction": True,
            "waypoint_count": len(self.waypoints),
            "waypoint_ids": [int(w.id) for w in self.waypoints],
            "start_pose": {"x": round(float(a.x), 3), "y": round(float(a.y), 3),
                           "z": round(float(a.z), 3), "yaw_deg": round(float(first.transform.rotation.yaw), 4)},
            "end_pose": {"x": round(float(b.x), 3), "y": round(float(b.y), 3),
                         "z": round(float(b.z), 3), "yaw_deg": round(float(last.transform.rotation.yaw), 4)},
            "reproducible_spec": {
                "map": self.map_name, "road_id": self.road_ids[0], "lane_id": self.lane_ids[0],
                "start_s": round(self.start_s, 3), "goal_distance_m": self.goal_distance_m,
                "sample_resolution_m": self.sample_resolution_m,
                "station_spacing_m": self.station_spacing_m,
                "junction_clearance_m": self.junction_clearance_m,
                "positive_turn_heading": "right",
            },
        }


class RouteCatalog(dict):
    """Nested split/geometry mapping with map-level split metadata."""
    def __init__(self, mapping, *, map_name, road_id_to_split, all_waypoint_road_ids,
                 candidate_road_ids, build_config):
        super().__init__({
            split: {geometry: list(mapping[split][geometry]) for geometry in GEOMETRIES}
            for split in SPLITS
        })
        self.map_name = map_name
        self.road_id_to_split = dict(road_id_to_split)
        self.all_waypoint_road_ids = tuple(sorted(set(int(x) for x in all_waypoint_road_ids)))
        self.candidate_road_ids = tuple(sorted(set(int(x) for x in candidate_road_ids)))
        self.build_config = dict(build_config)

    def metadata(self) -> dict:
        return {
            "map": self.map_name, "split_names": list(SPLITS), "geometries": list(GEOMETRIES),
            "all_waypoint_road_ids": list(self.all_waypoint_road_ids),
            "candidate_road_ids": list(self.candidate_road_ids),
            "road_id_to_split": {str(r): s for r, s in sorted(self.road_id_to_split.items())},
            "build_config": dict(self.build_config),
            "counts": {s: {g: len(self[s][g]) for g in GEOMETRIES} for s in SPLITS},
        }


class RouteAvailabilityError(ValueError):
    """Raised when route coverage cannot meet a requested minimum."""


def _map_name(road_map) -> str:
    return str(getattr(road_map, "name", "") or "unnamed_map").rsplit("/", 1)[-1]


def _wrap_degrees(delta: float) -> float:
    return (float(delta) + 180.0) % 360.0 - 180.0


def _xy_distance(first, second) -> float:
    a, b = first.transform.location, second.transform.location
    return math.hypot(float(b.x) - float(a.x), float(b.y) - float(a.y))


def _waypoint_order(waypoint) -> tuple:
    loc = waypoint.transform.location
    return (int(waypoint.road_id), int(waypoint.lane_id), int(waypoint.section_id),
            round(float(waypoint.s), 4), round(float(loc.x), 4), round(float(loc.y), 4),
            round(float(waypoint.transform.rotation.yaw), 4))


def _trace_same_road(start, road_id: int, lane_id: int, resolution_m: float, max_length_m: float):
    """Follow an unambiguous, non-junction continuation on one road/lane."""
    points, stations = [start], [0.0]
    visited = {(int(start.id), round(float(start.s), 3))}
    while stations[-1] < max_length_m:
        current = points[-1]
        following = [w for w in current.next(resolution_m)
                     if int(w.road_id) == road_id and int(w.lane_id) == lane_id
                     and w.lane_type == carla.LaneType.Driving and not bool(w.is_junction)
                     and float(w.lane_width) >= 3.2]
        unique = {(int(w.id), round(float(w.s), 3)): w for w in following}
        following = sorted(unique.values(), key=_waypoint_order)
        # Stop at an ambiguous fork instead of selecting a path through it.
        if len(following) != 1:
            break
        waypoint = following[0]
        key = (int(waypoint.id), round(float(waypoint.s), 3))
        if key in visited:
            break
        distance = _xy_distance(current, waypoint)
        if not math.isfinite(distance) or distance < 0.1:
            break
        points.append(waypoint)
        stations.append(stations[-1] + distance)
        visited.add(key)
    return points, stations


def _classify_window(waypoints, *, straight_max_net_deg, straight_max_total_deg,
                     minimum_bend_deg, minimum_coherence):
    changes = [_wrap_degrees(b.transform.rotation.yaw - a.transform.rotation.yaw)
               for a, b in zip(waypoints, waypoints[1:])]
    net, absolute = float(sum(changes)), float(sum(abs(x) for x in changes))
    coherence = abs(net) / max(absolute, 1e-9)
    if abs(net) <= straight_max_net_deg and absolute <= straight_max_total_deg:
        return "straight", net, absolute, coherence
    if abs(net) >= minimum_bend_deg and coherence >= minimum_coherence:
        # CARLA's positive local right-vector direction corresponds to increasing yaw.
        return ("right" if net > 0.0 else "left"), net, absolute, coherence
    return None

def _candidate_windows(road_map, *, map_name, goal_distance_m, sample_resolution_m,
                      station_spacing_m, junction_clearance_m, max_trace_length_m,
                      straight_max_net_deg, straight_max_total_deg, minimum_bend_deg,
                      minimum_coherence):
    topology = list(road_map.get_topology())
    starts = {}
    for first, last in topology:
        for waypoint in (first, last):
            if (waypoint.lane_type == carla.LaneType.Driving
                    and not bool(waypoint.is_junction) and float(waypoint.lane_width) >= 3.2):
                starts[_waypoint_order(waypoint)] = waypoint

    best_chains = {}
    for start in sorted(starts.values(), key=_waypoint_order):
        road_id, lane_id = int(start.road_id), int(start.lane_id)
        points, stations = _trace_same_road(
            start, road_id, lane_id, sample_resolution_m, max_trace_length_m
        )
        key = (road_id, lane_id)
        prior = best_chains.get(key)
        if prior is None or stations[-1] > prior[1][-1] + 1e-6 or (
                abs(stations[-1] - prior[1][-1]) <= 1e-6
                and _waypoint_order(points[0]) < _waypoint_order(prior[0][0])):
            best_chains[key] = (points, stations)

    candidates = []
    for (road_id, lane_id), (chain, stations) in sorted(best_chains.items()):
        if stations[-1] < 2.0 * junction_clearance_m + goal_distance_m:
            continue
        station = junction_clearance_m
        while station + goal_distance_m <= stations[-1] - junction_clearance_m + 1e-6:
            start_index = next((i for i, value in enumerate(stations) if value + 1e-6 >= station), None)
            if start_index is None:
                break
            target_end = stations[start_index] + goal_distance_m
            if target_end > stations[-1] - junction_clearance_m + 1e-6:
                break
            end_index = next((i for i, value in enumerate(stations) if value + 1e-6 >= target_end), None)
            if end_index is not None and end_index > start_index:
                segment = tuple(chain[start_index:end_index + 1])
                valid = all(
                    int(w.road_id) == road_id and int(w.lane_id) == lane_id
                    and w.lane_type == carla.LaneType.Driving and not bool(w.is_junction)
                    and float(w.lane_width) >= 3.2 for w in segment
                )
                if valid:
                    result = _classify_window(
                        segment, straight_max_net_deg=straight_max_net_deg,
                        straight_max_total_deg=straight_max_total_deg,
                        minimum_bend_deg=minimum_bend_deg,
                        minimum_coherence=minimum_coherence,
                    )
                    if result is not None:
                        geometry, heading, absolute, coherence = result
                        candidates.append({
                            "map_name": map_name, "geometry": geometry, "waypoints": segment,
                            "road_ids": (road_id,), "lane_ids": (lane_id,),
                            "start_s": float(segment[0].s), "end_s": float(segment[-1].s),
                            "station_m": float(stations[start_index]),
                            "length_m": float(stations[end_index] - stations[start_index]),
                            "heading_delta_deg": heading,
                            "cumulative_abs_heading_deg": absolute,
                            "heading_coherence": coherence,
                            "lane_width_m": float(min(w.lane_width for w in segment)),
                            "sample_resolution_m": sample_resolution_m,
                            "station_spacing_m": station_spacing_m,
                            "junction_clearance_m": junction_clearance_m,
                            "goal_distance_m": goal_distance_m,
                        })
            station += station_spacing_m
    candidates.sort(key=lambda item: (item["road_ids"], item["lane_ids"],
                                      round(item["start_s"], 3), item["geometry"]))
    return candidates


def _split_objective(assignment, feature_counts, roads_by_geometry, minimum_dev_straights,
                     minimum_stations_per_split):
    counts = {split: {geometry: 0 for geometry in GEOMETRIES} for split in SPLITS}
    road_counts = {split: 0 for split in SPLITS}
    for road_id, split in assignment.items():
        road_counts[split] += 1
        for geometry in GEOMETRIES:
            counts[split][geometry] += feature_counts.get(road_id, {}).get(geometry, 0)
    score = 0.0
    for geometry in GEOMETRIES:
        total = sum(counts[split][geometry] for split in SPLITS)
        target = total / float(len(SPLITS))
        for split in SPLITS:
            value = counts[split][geometry]
            score += ((value - target) ** 2) / max(target, 1.0)
            if len(roads_by_geometry[geometry]) >= len(SPLITS) and value == 0:
                score += 100000.0
            if (len(roads_by_geometry[geometry]) >= len(SPLITS)
                    and total >= len(SPLITS) * minimum_stations_per_split):
                score += 100000.0 * max(0, minimum_stations_per_split - value)
    if sum(counts[split]["straight"] for split in SPLITS) >= minimum_dev_straights:
        shortage = max(0, minimum_dev_straights - counts["dev"]["straight"])
        score += 100000.0 * shortage
    road_target = sum(road_counts.values()) / float(len(SPLITS))
    score += 0.01 * sum((value - road_target) ** 2 for value in road_counts.values())
    return score


def _stable_bucket(map_name: str, road_id: int, seed: int = 0) -> str:
    payload = "{}|{}|{}".format(map_name, seed, road_id).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % len(SPLITS)
    return SPLITS[value]


def _assign_road_splits(map_name, all_road_ids, candidates, minimum_dev_straights,
                        minimum_stations_per_split):
    features = {road: {geometry: 0 for geometry in GEOMETRIES} for road in all_road_ids}
    roads_by_geometry = {geometry: set() for geometry in GEOMETRIES}
    for candidate in candidates:
        road, geometry = int(candidate["road_ids"][0]), str(candidate["geometry"])
        features.setdefault(road, {g: 0 for g in GEOMETRIES})[geometry] += 1
        roads_by_geometry[geometry].add(road)
    candidate_roads = sorted(road for road in all_road_ids
                             if sum(features.get(road, {}).values()))
    if not candidate_roads:
        return {road: _stable_bucket(map_name, road) for road in all_road_ids}

    best, best_score = None, float("inf")
    for seed in range(24):
        assignment = {road: _stable_bucket(map_name, road, seed) for road in candidate_roads}
        for _ in range(max(8, 3 * len(candidate_roads))):
            current = _split_objective(assignment, features, roads_by_geometry, minimum_dev_straights, minimum_stations_per_split)
            move, move_score = None, current
            for road in candidate_roads:
                original = assignment[road]
                for split in SPLITS:
                    if split == original:
                        continue
                    assignment[road] = split
                    value = _split_objective(assignment, features, roads_by_geometry, minimum_dev_straights, minimum_stations_per_split)
                    if value < move_score - 1e-9:
                        move, move_score = (road, split), value
                assignment[road] = original
            if move is None:
                break
            assignment[move[0]] = move[1]
        score = _split_objective(assignment, features, roads_by_geometry, minimum_dev_straights, minimum_stations_per_split)
        signature = tuple(assignment[road] for road in candidate_roads)
        best_signature = tuple(best[road] for road in candidate_roads) if best is not None else None
        if score < best_score - 1e-9 or (abs(score - best_score) <= 1e-9
                                         and (best_signature is None or signature < best_signature)):
            best, best_score = dict(assignment), score

    assignment = dict(best or {})
    # Assign even roads that cannot provide a long usable route. They still have
    # exactly one split, so future catalog changes cannot leak their road IDs.
    road_counts = {split: sum(value == split for value in assignment.values()) for split in SPLITS}
    for road in sorted(set(all_road_ids) - set(assignment)):
        minimum = min(road_counts.values())
        choices = [split for split in SPLITS if road_counts[split] == minimum]
        split = min(choices, key=lambda item: (SPLITS.index(item) + road) % len(SPLITS))
        assignment[road] = split
        road_counts[split] += 1
    return assignment

def build_catalog(road_map, *, goal_distance_m=DEFAULT_GOAL_DISTANCE_M,
                  min_stations_per_split=8,
                  sample_resolution_m=DEFAULT_SAMPLE_RESOLUTION_M,
                  station_spacing_m=DEFAULT_STATION_SPACING_M,
                  junction_clearance_m=DEFAULT_JUNCTION_CLEARANCE_M,
                  minimum_bend_heading_deg=10.0, minimum_heading_coherence=0.70,
                  straight_max_net_heading_deg=7.0,
                  straight_max_total_heading_deg=12.0,
                  min_dev_straight_stations=DEFAULT_MIN_DEV_STRAIGHT_STATIONS):
    """Build ``split -> geometry -> [RouteSpec]`` from a CARLA map, offline.

    Each route remains on one road ID and one driving lane. The default 90 m
    goal distance matches ``CarlaEnv``; route endpoints are kept 12 m from the
    road-segment boundary. Road IDs are assigned map-wide exactly once.
    """
    for name, value in (("goal_distance_m", goal_distance_m),
                        ("sample_resolution_m", sample_resolution_m),
                        ("station_spacing_m", station_spacing_m)):
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError("{} must be finite and positive".format(name))
    if junction_clearance_m < 0 or minimum_bend_heading_deg <= 0:
        raise ValueError("junction clearance must be nonnegative and bend threshold positive")
    if min_dev_straight_stations < 0 or min_stations_per_split < 0:
        raise ValueError("station minimums cannot be negative")

    name = _map_name(road_map)
    topology = list(road_map.get_topology())
    all_road_ids = sorted({int(w.road_id) for edge in topology for w in edge})
    max_trace = max(240.0, float(goal_distance_m) + 2.0 * float(junction_clearance_m)
                    + 10.0 * float(station_spacing_m))
    candidates = _candidate_windows(
        road_map, map_name=name, goal_distance_m=float(goal_distance_m),
        sample_resolution_m=float(sample_resolution_m), station_spacing_m=float(station_spacing_m),
        junction_clearance_m=float(junction_clearance_m), max_trace_length_m=max_trace,
        straight_max_net_deg=float(straight_max_net_heading_deg),
        straight_max_total_deg=float(straight_max_total_heading_deg),
        minimum_bend_deg=float(minimum_bend_heading_deg),
        minimum_coherence=float(minimum_heading_coherence),
    )
    road_split = _assign_road_splits(name, all_road_ids, candidates, int(min_dev_straight_stations), int(min_stations_per_split))
    mapping = {split: {geometry: [] for geometry in GEOMETRIES} for split in SPLITS}
    safe_map = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "map"
    for item in candidates:
        road, lane = int(item["road_ids"][0]), int(item["lane_ids"][0])
        split, geometry, start_s = road_split[road], str(item["geometry"]), float(item["start_s"])
        route_id = "{}_{}_{}_r{}_l{}_s{:07.2f}".format(safe_map, split, geometry, road, lane, start_s)
        mapping[split][geometry].append(RouteSpec(
            id=route_id, split=split, geometry=geometry, map_name=name,
            waypoints=tuple(item["waypoints"]), road_ids=tuple(item["road_ids"]),
            lane_ids=tuple(item["lane_ids"]), start_s=start_s, end_s=float(item["end_s"]),
            station_m=float(item["station_m"]), length_m=float(item["length_m"]),
            heading_delta_deg=float(item["heading_delta_deg"]),
            cumulative_abs_heading_deg=float(item["cumulative_abs_heading_deg"]),
            heading_coherence=float(item["heading_coherence"]),
            lane_width_m=float(item["lane_width_m"]),
            sample_resolution_m=float(item["sample_resolution_m"]),
            station_spacing_m=float(item["station_spacing_m"]),
            junction_clearance_m=float(item["junction_clearance_m"]),
            goal_distance_m=float(item["goal_distance_m"]),
        ))
    for split in SPLITS:
        for geometry in GEOMETRIES:
            mapping[split][geometry].sort(key=lambda route: (
                route.road_ids, route.lane_ids, route.start_s, route.id))
    return RouteCatalog(
        mapping, map_name=name, road_id_to_split=road_split,
        all_waypoint_road_ids=all_road_ids,
        candidate_road_ids=(int(item["road_ids"][0]) for item in candidates),
        build_config={
            "goal_distance_m": float(goal_distance_m),
            "sample_resolution_m": float(sample_resolution_m),
            "station_spacing_m": float(station_spacing_m),
            "junction_clearance_m": float(junction_clearance_m),
            "minimum_bend_heading_deg": float(minimum_bend_heading_deg),
            "minimum_heading_coherence": float(minimum_heading_coherence),
            "straight_max_net_heading_deg": float(straight_max_net_heading_deg),
            "straight_max_total_heading_deg": float(straight_max_total_heading_deg),
            "min_dev_straight_stations": int(min_dev_straight_stations),
            "min_stations_per_split": int(min_stations_per_split),
        },
    )


def check_availability(catalog, *, min_dev_straight_stations=DEFAULT_MIN_DEV_STRAIGHT_STATIONS,
                       min_stations_per_split=8, min_bend_balance_ratio=0.5):
    """Report route coverage for fixed eight-station evaluation splits."""
    if min_stations_per_split < 0 or min_dev_straight_stations < 0:
        raise ValueError("station minimums cannot be negative")
    counts = {s: {g: len(catalog.get(s, {}).get(g, ())) for g in GEOMETRIES} for s in SPLITS}
    station_counts = {s: {g: len({r.station_key for r in catalog.get(s, {}).get(g, ())})
                           for g in GEOMETRIES} for s in SPLITS}
    roads = {s: {int(road) for g in GEOMETRIES for route in catalog.get(s, {}).get(g, ())
                 for road in route.road_ids} for s in SPLITS}
    overlaps = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            shared = sorted(roads[left] & roads[right])
            if shared:
                overlaps["{}:{}".format(left, right)] = shared
    issues = []
    for split in SPLITS:
        missing = [g for g in GEOMETRIES if counts[split][g] == 0]
        if missing:
            issues.append("{} has no {} route(s)".format(split, ", ".join(missing)))
        short = {g: station_counts[split][g] for g in GEOMETRIES
                 if station_counts[split][g] < min_stations_per_split}
        if short:
            issues.append("{} has fewer than {} distinct stations: {}".format(
                split, min_stations_per_split, short))
        left, right = counts[split]["left"], counts[split]["right"]
        if left and right:
            ratio = min(left, right) / float(max(left, right))
            if ratio < min_bend_balance_ratio:
                issues.append("{} left/right route ratio {:.3f} is below {:.3f}".format(
                    split, ratio, min_bend_balance_ratio))
    dev_stations = station_counts["dev"]["straight"]
    if dev_stations < min_dev_straight_stations:
        issues.append("dev has {} distinct straight stations; {} required".format(
            dev_stations, min_dev_straight_stations))
    if overlaps:
        issues.append("physical road IDs overlap across splits")
    all_ids = set(getattr(catalog, "all_waypoint_road_ids", ()))
    assignments = getattr(catalog, "road_id_to_split", {})
    assigned_once = not all_ids or set(assignments) == all_ids
    if not assigned_once:
        issues.append("not every topology road ID has one split assignment")
    ids = [route.id for s in SPLITS for g in GEOMETRIES for route in catalog.get(s, {}).get(g, ())]
    unique_ids = len(ids) == len(set(ids))
    if not unique_ids:
        issues.append("route IDs are not unique")
    return {
        "status": "PASS" if not issues else "LIMITED", "available": not issues,
        "map": getattr(catalog, "map_name", None), "route_counts": counts,
        "distinct_station_counts": station_counts,
        "dev_straight_trial_count": dev_stations * len(DEV_TRIAL_VARIANTS),
        "required_dev_straight_stations": int(min_dev_straight_stations),
        "minimum_stations_per_split": int(min_stations_per_split),
        "physical_road_ids_by_split": {s: sorted(roads[s]) for s in SPLITS},
        "physical_road_overlaps": overlaps,
        "all_topology_road_ids_assigned_once": assigned_once,
        "unique_route_ids": unique_ids,
        "bend_balance_ratio_minimum": float(min_bend_balance_ratio), "issues": issues,
    }


def require_available(catalog, **requirements):
    """Return availability evidence or raise when a requested coverage fails."""
    report = check_availability(catalog, **requirements)
    if not report["available"]:
        raise RouteAvailabilityError("Route catalog is limited: " + "; ".join(report["issues"]))
    return report

def _validate_spawn_offsets(route, lateral_offset_m, yaw_offset_deg, vehicle_half_width_m, max_yaw_offset_deg):
    lateral_offset_m, yaw_offset_deg = float(lateral_offset_m), float(yaw_offset_deg)
    if not math.isfinite(lateral_offset_m) or not math.isfinite(yaw_offset_deg):
        raise ValueError("spawn offsets must be finite")
    if not math.isfinite(float(max_yaw_offset_deg)) or abs(yaw_offset_deg) > float(max_yaw_offset_deg):
        raise ValueError("yaw offset exceeds the configured safe limit")
    if not route.waypoints:
        raise ValueError("route has no waypoints")
    lateral_limit = max(0.0, float(route.lane_width_m) / 2.0 - float(vehicle_half_width_m))
    if abs(lateral_offset_m) > lateral_limit + 1e-6:
        raise ValueError("lateral offset {:.3f} m exceeds lane-safe limit {:.3f} m".format(
            lateral_offset_m, lateral_limit))
    return lateral_offset_m, yaw_offset_deg


def materialize_route(route: RouteSpec, *, lateral_offset_m=0.0, yaw_offset_deg=0.0,
                      vehicle_half_width_m=0.95, max_yaw_offset_deg=8.0):
    """Return Model A's ``Start(route, offset, yaw)`` evaluation/training object."""
    lateral_offset_m, yaw_offset_deg = _validate_spawn_offsets(
        route, lateral_offset_m, yaw_offset_deg, vehicle_half_width_m, max_yaw_offset_deg)
    from .environment import Start
    return Start(route, lateral_offset_m, yaw_offset_deg)


def materialize_fixed_trip(route: RouteSpec, *, lateral_offset_m=0.0, yaw_offset_deg=0.0,
                           goal_distance_m=None, vehicle_half_width_m=0.95,
                           max_yaw_offset_deg=8.0):
    """Return ``(spawn_transform, waypoints)`` accepted by ``RL_project.carla_env``.

    Positive lateral offsets use the first waypoint's CARLA right vector. A
    shorter requested goal is clipped at the first waypoint after that distance.
    """
    lateral_offset_m, yaw_offset_deg = _validate_spawn_offsets(
        route, lateral_offset_m, yaw_offset_deg, vehicle_half_width_m, max_yaw_offset_deg)
    waypoints = list(route.waypoints)
    if goal_distance_m is not None:
        goal_distance_m = float(goal_distance_m)
        if not math.isfinite(goal_distance_m) or goal_distance_m <= 0.0:
            raise ValueError("goal_distance_m must be finite and positive")
        if goal_distance_m > route.length_m + 1e-6:
            raise ValueError("requested goal distance exceeds the route length")
        if goal_distance_m < route.length_m - 1e-6:
            travelled, end_index = 0.0, 0
            for index, (first, second) in enumerate(zip(waypoints, waypoints[1:]), start=1):
                travelled += _xy_distance(first, second)
                end_index = index
                if travelled + 1e-6 >= goal_distance_m:
                    break
            waypoints = waypoints[:end_index + 1]
    transform = waypoints[0].transform
    base_location, base_rotation = transform.location, transform.rotation
    right = transform.get_right_vector()
    location = carla.Location(
        x=float(base_location.x) + float(right.x) * lateral_offset_m,
        y=float(base_location.y) + float(right.y) * lateral_offset_m,
        z=float(base_location.z) + float(right.z) * lateral_offset_m,
    )
    rotation = carla.Rotation(
        pitch=float(base_rotation.pitch),
        yaw=_wrap_degrees(float(base_rotation.yaw) + yaw_offset_deg),
        roll=float(base_rotation.roll),
    )
    return carla.Transform(location, rotation), waypoints


def load_opendrive_map(path, map_name=None):
    """Parse a local ``.xodr`` into ``carla.Map`` without a server process."""
    from pathlib import Path
    source = Path(path)
    content = source.read_text(encoding="utf-8-sig")
    return carla.Map(str(map_name or source.stem), content)


__all__ = [
    "DEV_TRIAL_VARIANTS", "GEOMETRIES", "RouteAvailabilityError", "RouteCatalog",
    "RouteSpec", "SPLITS", "build_catalog", "check_availability",
    "load_opendrive_map", "materialize_fixed_trip", "materialize_route", "require_available",
]


