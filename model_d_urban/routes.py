"""Deterministic S-curve route discovery and reconstruction for Model D Urban."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
from random import Random

import carla

from model_a.environment import Start
from model_a.routes import RouteSpec, load_opendrive_map
from model_d.continuation import MAPS
from model_d.phase2_curriculum import read, sha256, write_atomic


TOWNS = ("Town03_Opt", "Town06_Opt")
AUDIT_TOWNS = tuple(sorted(path.stem for path in MAPS.glob("*_Opt.xodr")))
MIN_LOBE_DEG = 8.0
MIN_TOTAL_DEG = 20.0
MIN_ROUTE_M = 48.0
MAX_ROUTE_M = 120.0
TRACE_STEP_M = 2.0
MAX_EXPANSIONS_PER_ROOT = 110


@dataclass(frozen=True)
class UrbanRouteSpec(RouteSpec):
    includes_junction: bool

    def metadata(self):
        value = super().metadata()
        value["non_junction"] = not self.includes_junction
        value["includes_junction"] = self.includes_junction
        value["urban_corridor_split"] = self.split
        value["waypoint_xyz_yaw"] = [[float(w.transform.location.x), float(w.transform.location.y),
                                      float(w.transform.location.z), float(w.transform.rotation.yaw)]
                                     for w in self.waypoints]
        return value


def _loc_key(waypoint):
    location = waypoint.transform.location
    return (round(float(location.x), 2), round(float(location.y), 2), round(float(location.z), 2),
            int(waypoint.road_id), int(waypoint.lane_id))


def _yaw_change(first, second):
    return (float(second.transform.rotation.yaw) - float(first.transform.rotation.yaw) + 180.0) % 360.0 - 180.0


def _distance(first, second):
    a, b = first.transform.location, second.transform.location
    return math.hypot(float(b.x - a.x), float(b.y - a.y))


def _profile(waypoints):
    changes = [_yaw_change(a, b) for a, b in zip(waypoints, waypoints[1:])]
    positive = sum(max(change, 0.0) for change in changes)
    negative = sum(max(-change, 0.0) for change in changes)
    total = positive + negative
    direction = 0
    cumulative = 0.0
    reversal = 0.0
    reversed_at = None
    reversal_distance = None
    distance = 0.0
    for index, change in enumerate(changes):
        distance += _distance(waypoints[index], waypoints[index+1])
        if direction == 0:
            cumulative += change
            if abs(cumulative) >= MIN_LOBE_DEG:
                direction = 1 if cumulative > 0.0 else -1
        elif change * direction < 0.0:
            reversal += -direction * change
            if reversal >= MIN_LOBE_DEG and reversed_at is None:
                reversed_at = index + 1
                reversal_distance = distance
    length = sum(_distance(a, b) for a, b in zip(waypoints, waypoints[1:]))
    if positive < MIN_LOBE_DEG or negative < MIN_LOBE_DEG or total < MIN_TOTAL_DEG:
        return None
    if not direction or reversed_at is None or not MIN_ROUTE_M <= length <= MAX_ROUTE_M:
        return None
    return {"direction": "right" if direction > 0 else "left", "positive_deg": positive,
            "negative_deg": negative, "total_abs_deg": total, "length_m": length,
            "reversal_waypoint_index": reversed_at, "reversal_progress_m": reversal_distance}


def _roots(road_map):
    result = {}
    for first, last in road_map.get_topology():
        for waypoint in (first, last):
            if (waypoint.lane_type == carla.LaneType.Driving and float(waypoint.lane_width) >= 3.0
                    and not waypoint.is_junction):
                result[_loc_key(waypoint)] = waypoint
    return [result[key] for key in sorted(result)]


def _enumerate(road_map):
    """Bounded deterministic graph walks; no CARLA server or ego vehicle is used."""
    candidates = {}
    for start in _roots(road_map):
        stack = [(start, (start,))]
        expanded = 0
        while stack and expanded < MAX_EXPANSIONS_PER_ROOT:
            current, route = stack.pop()
            expanded += 1
            profile = _profile(route) if len(route) > 2 else None
            if profile is not None:
                roads = tuple(sorted({int(w.road_id) for w in route}))
                signature = tuple(_loc_key(w) for w in route[::4]) + (_loc_key(route[-1]),)
                key = (roads, profile["direction"], signature)
                value = (profile, route)
                prior = candidates.get(key)
                if prior is None or profile["length_m"] > prior[0]["length_m"]:
                    candidates[key] = value
            distance = sum(_distance(a, b) for a, b in zip(route, route[1:]))
            if distance >= MAX_ROUTE_M:
                continue
            following = []
            for waypoint in current.next(TRACE_STEP_M):
                if (waypoint.lane_type != carla.LaneType.Driving or float(waypoint.lane_width) < 3.0):
                    continue
                key = _loc_key(waypoint)
                if len(route) > 1 and key == _loc_key(route[-2]):
                    continue
                if key not in {_loc_key(row) for row in route}:
                    following.append(waypoint)
            following.sort(key=lambda w: (int(w.road_id), int(w.lane_id), round(float(w.s), 2), _loc_key(w)))
            for waypoint in reversed(following[:3]):
                stack.append((waypoint, route + (waypoint,)))
    return candidates


def _window_candidates(candidates):
    by_corridor = defaultdict(dict)
    for (roads, direction, _), (profile, route) in candidates.items():
        # Each graph walk yields route starts every 12 m. Retain one candidate
        # at each physical start and prefer a reversal with useful distance after it.
        for start_index in range(0, len(route)-2, 6):
            remaining = route[start_index:]
            length = 0.0
            end_index = 0
            for end_index, (a, b) in enumerate(zip(remaining, remaining[1:]), 1):
                length += _distance(a, b)
                if length >= MAX_ROUTE_M:
                    break
            if length < 52.0:
                continue
            window = remaining[:end_index+1]
            window_profile = _profile(window)
            if window_profile is None:
                continue
            window_roads = tuple(sorted({int(w.road_id) for w in window}))
            if window_roads != roads:
                continue
            station = _loc_key(window[0])
            key = (window_profile["direction"], station)
            # Pick the most balanced S curve with enough second-bend runway.
            balance = min(window_profile["positive_deg"], window_profile["negative_deg"])
            score = (min(balance, 28.0), min(window_profile["length_m"]-
                     window_profile["reversal_progress_m"] if "reversal_progress_m" in window_profile
                     else window_profile["length_m"]*.25, 32.0))
            prior = by_corridor[roads].get(key)
            if prior is None or score > prior[0]:
                by_corridor[roads][key] = (score, window, window_profile)
    return by_corridor


def _make_route(town, split, roads, window, profile, ordinal, resolution=2.0):
    points = tuple(window)
    changes = [_yaw_change(a, b) for a, b in zip(points, points[1:])]
    length = sum(_distance(a, b) for a, b in zip(points, points[1:]))
    first, last = points[0], points[-1]
    key = hashlib.sha256(json.dumps([town, roads, _loc_key(first), _loc_key(last)],
                                    separators=(",", ":")).encode()).hexdigest()[:12]
    return UrbanRouteSpec(
        id=f"{town}_{split}_scurve_{profile['direction']}_{key}", split=split,
        geometry=profile["direction"], map_name=town, waypoints=points,
        road_ids=tuple(sorted({int(w.road_id) for w in points})),
        lane_ids=tuple(sorted({int(w.lane_id) for w in points})),
        start_s=float(first.s), end_s=float(last.s), station_m=float(first.s), length_m=length,
        heading_delta_deg=float(sum(changes)), cumulative_abs_heading_deg=float(sum(abs(x) for x in changes)),
        heading_coherence=abs(sum(changes))/max(1e-9,sum(abs(x) for x in changes)),
        lane_width_m=float(min(w.lane_width for w in points)), sample_resolution_m=resolution,
        station_spacing_m=12.0, junction_clearance_m=0.0, goal_distance_m=length,
        includes_junction=any(bool(w.is_junction) for w in points))


def _route_metadata(route):
    value = route.metadata()
    value["urban_corridor_split"] = route.split
    value["waypoint_xyz_yaw"] = [[float(w.transform.location.x), float(w.transform.location.y),
                                  float(w.transform.location.z), float(w.transform.rotation.yaw)]
                                 for w in route.waypoints]
    value["waypoint_road_lane_s"] = [[int(w.road_id), int(w.lane_id), float(w.s)]
                                     for w in route.waypoints]
    return value


def disjoint_subset(corridors, candidates):
    """Discard bridging routes and reserve complete roads for each retained split."""
    groups = [(frozenset(roads), {side: sum(k[0] == side for k in candidates[roads])
                                for side in ("left", "right")}) for roads in corridors]
    if not groups:
        return None
    rng = Random(42)
    pairs = combinations(groups, 2) if len(groups) < 70 else ((rng.choice(groups), rng.choice(groups)) for _ in range(2400))
    best = None
    for first, second in pairs:
        validation_roads = first[0] | second[0]
        train_pool = [row for row in groups if row[0].isdisjoint(validation_roads)]
        valid_pool = [row for row in groups if row[0] <= validation_roads]
        counts = [{side: sum(row[1][side] for row in pool) for side in ("left", "right")}
                  for pool in (train_pool, valid_pool)]
        if min(counts[0].values()) < 4 or min(counts[1].values()) < 8:
            continue
        score = (min(counts[1].values()), min(counts[0].values()), -len(validation_roads))
        if best is None or score > best[0]:
            best = score, validation_roads, counts
    return best


def plan_town(road_map, *, validation_fraction=0.25):
    town = road_map.name.rsplit("/", 1)[-1]
    candidates = _window_candidates(_enumerate(road_map))
    corridors = sorted(candidates)
    # Reserve full connected-road sets for validation. If two candidate sets
    # intersect, merge their split membership so they cannot cross the boundary.
    parent = list(range(len(corridors)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, roads in enumerate(corridors):
        for j in range(i):
            if set(roads).intersection(corridors[j]):
                a, b = find(i), find(j)
                parent[a] = b
    components = defaultdict(list)
    for index, roads in enumerate(corridors):
        components[find(index)].append(roads)
    # Whole overlapping corridors share one split. A stable hash prevents
    # dependence on Python's randomized hash seed.
    component_totals = {}
    for root, road_groups in components.items():
        totals = {side: sum(len([1 for (direction, _), _value in candidates[group].items()
                                 if direction == side]) for group in road_groups)
                  for side in ("left", "right")}
        component_totals[root] = totals
    roots = sorted(components)
    validation_roots = set()
    train_counts = validation_counts = {"left": 0, "right": 0}
    if len(roots) <= 16:
        best = None
        total_counts = {side: sum(component_totals[root][side] for root in roots)
                        for side in ("left", "right")}
        for size in range(1, len(roots)):
            for proposed in combinations(roots, size):
                proposed = set(proposed)
                validation_counts = {side: sum(component_totals[root][side] for root in proposed)
                                     for side in ("left", "right")}
                train_counts = {side: total_counts[side] - validation_counts[side]
                                for side in ("left", "right")}
                if any(validation_counts[side] < 8 or train_counts[side] < 8 for side in ("left", "right")):
                    continue
                target_error = sum(abs(validation_counts[side] - validation_fraction*total_counts[side]) /
                                   max(1, total_counts[side]) for side in ("left", "right"))
                key = (target_error, len(proposed), tuple(sorted(proposed)))
                if best is None or key < best[0]:
                    best = (key, proposed, validation_counts, train_counts)
        if best is not None:
            _, validation_roots, validation_counts, train_counts = best
        else:
            validation_counts = train_counts = {"left": 0, "right": 0}
    subset = disjoint_subset(corridors, candidates) if not validation_roots else None
    if subset is not None:
        _, reserved_roads, (train_counts, validation_counts) = subset
    selected = {"train": {"left": [], "right": []}, "validation": {"left": [], "right": []}}
    counts = {"corridor_components": len(components), "train_corridor_sets": 0,
              "validation_corridor_sets": 0, "raw_candidates": {"left": 0, "right": 0},
              "train_stations": dict(train_counts), "validation_stations": dict(validation_counts),
              "discarded_bridging_corridor_sets": 0,
              "usable_for_train_and_validation": all(train_counts[s] >= 4 and validation_counts[s] >= 8
                                                      for s in ("left", "right"))}
    for index, roads in enumerate(corridors):
        split = "validation" if find(index) in validation_roots else "train"
        if subset is not None:
            if set(roads) <= reserved_roads:
                split = "validation"
            elif not set(roads).isdisjoint(reserved_roads):
                counts["discarded_bridging_corridor_sets"] += 1
                continue
        counts[f"{split}_corridor_sets"] += 1
        for direction in ("left", "right"):
            options = list(candidates[roads].items())
            options = [(key, row) for key, row in options if key[0] == direction]
            counts["raw_candidates"][direction] += len(options)
            for ordinal, (_, (_, window, profile)) in enumerate(sorted(options, key=lambda row: row[0][1])):
                selected[split][direction].append(_make_route(town, split, roads, window, profile, ordinal))
    return selected, counts


def visibility_qualification(path, target_speed):
    data = read(path)
    required = 2. + .5 * target_speed + target_speed ** 2 / 6.
    evidence = defaultdict(set)
    for row in data["captures"]:
        station = row["station_m_before_stop"]
        if station + .001 < required:
            continue
        state = row["simulator_state_label"]
        for head in row["heads"]:
            if head["color_pixels"].get(state, 0) >= 2:
                site = (row["signal_id"], row["road_id"], row["lane_id"], round(station), head["head_index"])
                evidence[site].add(state)
    matches = [list(site) for site, states in sorted(evidence.items()) if states >= {"red", "yellow", "green"}]
    if not matches or data.get("checkpoint_input_size_px") != [320, 192]:
        raise RuntimeError(f"No signal approach met the predeclared visibility screen at {target_speed:g} m/s")
    return {"source": str(Path(path).resolve()), "sha256": sha256(path), "town": data["town"],
            "screened_speed_mps": target_speed, "stopping_distance_m": required, "site_triplets": matches}


def freeze_plan(output, towns=TOWNS, *, qualification=None):
    """Create immutable OpenDRIVE hashes and disjoint corridor route metadata."""
    plan_path = Path(output)
    if plan_path.exists():
        raise FileExistsError(plan_path)
    plan = {"protocol": "S-curve cross-road Urban routes v1", "towns": {}, "excluded_maps": {
        "Town05_Opt": {"reason": "Excluded by the completed traffic-light visibility suitability screen."}}}
    for town in towns:
        path = MAPS / f"{town}.xodr"
        road_map = load_opendrive_map(path, town)
        routes, counts = plan_town(road_map)
        if qualification is None or qualification["town"] != town:
            plan["excluded_maps"][town] = {"xodr_sha256": sha256(path), "counts": counts,
                                           "reason": "No qualifying visibility evidence was supplied for this town."}
            continue
        if not counts["usable_for_train_and_validation"]:
            plan["excluded_maps"][town] = {"xodr_sha256": sha256(path), "counts": counts,
                                           "reason": "insufficient disjoint train and validation corridors in both directions"}
            continue
        plan["towns"][town] = {"xodr_sha256": sha256(path), "counts": counts, "visibility": qualification,
                               "spans": {split: {direction: [_route_metadata(route) for route in values]
                                                 for direction, values in groups.items()}
                                         for split, groups in routes.items()}}
    if not plan["towns"]:
        raise ValueError("No map has enough disjoint train and validation S-curve routes")
    write_atomic(plan_path, plan)
    return plan


def training_starts(road_map, spans):
    """Rebuild frozen train/validation RouteSpecs by exact recorded waypoint poses."""
    town = road_map.name.rsplit("/", 1)[-1]
    groups = {"train": {"left": [], "right": []}, "validation": {"left": [], "right": []}}
    for split in groups:
        for direction in ("left", "right"):
            for metadata in spans["spans"][split][direction]:
                waypoints = []
                for road_id, lane_id, station in metadata["waypoint_road_lane_s"]:
                    waypoint = road_map.get_waypoint_xodr(int(road_id), int(lane_id), float(station))
                    if waypoint is None:
                        raise ValueError(f"Reserved waypoint is missing for {metadata['id']}")
                    waypoints.append(waypoint)
                # CARLA's .next() and get_waypoint_xodr() can hash identical positions
                # to different waypoint IDs at millimetre bin boundaries. Verify the
                # recorded road/lane/station and the actual reconstructed transform.
                for waypoint, expected, pose in zip(waypoints, metadata["waypoint_road_lane_s"],
                                                    metadata["waypoint_xyz_yaw"]):
                    transform = waypoint.transform
                    position = (transform.location.x, transform.location.y, transform.location.z)
                    angle_error = (transform.rotation.yaw - pose[3] + 180.) % 360. - 180.
                    if ((waypoint.road_id, waypoint.lane_id) != tuple(expected[:2]) or
                        abs(waypoint.s - expected[2]) > .001 or math.dist(position, pose[:3]) > .001 or
                        abs(angle_error) > .01):
                        raise ValueError(f"Waypoint transform differs from frozen route {metadata['id']}")
                spec = metadata["reproducible_spec"]
                route_cls = UrbanRouteSpec
                route = route_cls(
                    id=metadata["id"], split=split, geometry=direction, map_name=town,
                    waypoints=tuple(waypoints), road_ids=tuple(metadata["road_ids"]),
                    lane_ids=tuple(metadata["lane_ids"]), start_s=float(metadata["start_s"]),
                    end_s=float(metadata["end_s"]), station_m=float(metadata["station_m"]),
                    length_m=float(metadata["length_m"]), heading_delta_deg=float(metadata["heading_delta_deg"]),
                    cumulative_abs_heading_deg=float(metadata["cumulative_abs_heading_deg"]),
                    heading_coherence=float(metadata["heading_coherence"]), lane_width_m=float(metadata["lane_width_m"]),
                    sample_resolution_m=float(spec["sample_resolution_m"]),
                    station_spacing_m=float(spec["station_spacing_m"]),
                    junction_clearance_m=float(spec["junction_clearance_m"]),
                    goal_distance_m=float(spec["goal_distance_m"]),
                    includes_junction=bool(metadata.get("includes_junction", False)))
                groups[split][direction].append(route)
    return groups


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/model_d_urban/scurve/route_plan.json"))
    parser.add_argument("--town", choices=AUDIT_TOWNS, required=True)
    parser.add_argument("--visibility", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=6.)
    args = parser.parse_args()
    if args.speed <= 0.:
        parser.error("Visibility screening requires a positive approach speed")
    qualification = visibility_qualification(args.visibility, args.speed)
    plan = freeze_plan(args.output, (args.town,), qualification=qualification)
    print(json.dumps({town: value["counts"] for town, value in plan["towns"].items()}, indent=2))


if __name__ == "__main__":
    main()
