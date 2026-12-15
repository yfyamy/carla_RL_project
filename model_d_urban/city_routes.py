"""Offline signalized-junction route discovery for Model D Urban.

This module only reads CARLA OpenDRIVE with CARLA's offline map API and the
saved visibility manifests. Route intent is a coarse categorical interval;
the serialized paths are for environment route following and never policy
geometry inputs.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path

import carla

from model_a.routes import RouteSpec, load_opendrive_map
from model_d.continuation import MAPS
from model_d.phase2_curriculum import sha256, write_atomic

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "results" / "model_d_urban" / "visibility"
TOWNS = ("Town02_Opt", "Town10HD_Opt")
STEP_M = 2.0
MAX_PATH_M = 110.0
MIN_AFTER_JUNCTION_M = 12.0
START_DISTANCES_M = (30.0, 40.0, 50.0)


@dataclass(frozen=True)
class CommandInterval:
    start_m: float
    end_m: float
    command: str


@dataclass(frozen=True)
class CityStopLine:
    opendrive_id: str
    station_m: float


@dataclass(frozen=True)
class CityRouteSpec(RouteSpec):
    urban_stop_lines: tuple = ()
    command_intervals: tuple = ()
    junction_id: int = -1
    movement_delta_deg: float = 0.0
    signal_id: str = ""
    approach_road_id: int = -1
    approach_lane_id: int = 0
    stop_s_m: float = 0.0

    def urban_command(self, progress_m):
        for item in self.command_intervals:
            if item.start_m <= progress_m <= item.end_m:
                return item.command
        return "follow"

    def metadata(self):
        value = super().metadata()
        value.update({
            "route_family": "signalized_junction", "includes_junction": True,
            "junction_id": self.junction_id, "movement_delta_deg": round(self.movement_delta_deg, 3),
            "signal_id": self.signal_id, "approach_road_id": self.approach_road_id,
            "approach_lane_id": self.approach_lane_id, "stop_s_m": round(self.stop_s_m, 3),
            "sample_resolution_m": float(self.sample_resolution_m),
            "station_spacing_m": float(self.station_spacing_m),
            "junction_clearance_m": float(self.junction_clearance_m),
            "goal_distance_m": float(self.goal_distance_m),
            "urban_stop_lines": [{"opendrive_id": str(x.opendrive_id), "station_m": round(float(x.station_m), 3)}
                                 for x in self.urban_stop_lines],
            "command_intervals": [{"start_m": round(x.start_m, 3), "end_m": round(x.end_m, 3),
                                   "command": x.command} for x in self.command_intervals],
            "waypoint_ids": [int(w.id) for w in self.waypoints],
            "waypoint_road_lane_s": [[int(w.road_id), int(w.lane_id), round(float(w.s), 4)]
                                      for w in self.waypoints],
            "waypoint_xyz_yaw": [[round(float(w.transform.location.x), 3),
                                  round(float(w.transform.location.y), 3),
                                  round(float(w.transform.location.z), 3),
                                  round(float(w.transform.rotation.yaw), 3)] for w in self.waypoints],
        })
        return value


def _yaw_delta(a, b):
    return (float(b.transform.rotation.yaw) - float(a.transform.rotation.yaw) + 180.) % 360. - 180.


def _dist(a, b):
    x, y = a.transform.location, b.transform.location
    return math.hypot(float(x.x-y.x), float(x.y-y.y))


def _qualified_sites(manifest):
    """Require same projected head index to show >=2 expected hue pixels for R/Y/G."""
    triplets = defaultdict(lambda: {"red": set(), "yellow": set(), "green": set()})
    for frame in manifest.get("captures", []):
        if frame.get("station_m_before_stop", 0.) < 11.0:
            continue
        state = str(frame.get("simulator_state_label", "")).lower()
        if state not in ("red", "yellow", "green"):
            continue
        site = (str(frame.get("signal_id")), int(frame.get("road_id", -1)),
                int(frame.get("lane_id", 0)), round(float(frame.get("station_m_before_stop", 0.))))
        for head in frame.get("heads", []):
            if int(head.get("color_pixels", {}).get(state, 0)) >= 2:
                triplets[site][state].add(int(head.get("head_index", -1)))
    qualified = set()
    for site, states in triplets.items():
        common = states["red"] & states["yellow"] & states["green"]
        if common:
            qualified.add(site)
    # The route catalog gives exact sampled approach stations; match rounded
    # stations because frames preserve float measurement noise.
    routes = []
    for row in manifest.get("routes", []):
        sid, road, lane = str(row["signal_id"]), int(row["road_id"]), int(row["lane_id"])
        stations = sorted({site[3] for site in qualified if site[:3] == (sid, road, lane)})
        if stations:
            routes.append({"signal_id": sid, "road_id": road, "lane_id": lane,
                           "stop_s_m": float(row["stop_s_m"]),
                           "qualified_station_m": stations})
    return routes


def _route_from_site(road_map, town, site, station_before_stop, start_distance):
    road, lane = int(site["road_id"]), int(site["lane_id"])
    stop_s = float(site["stop_s_m"])
    # OpenDRIVE s follows the reference-line direction: negative lanes travel
    # with increasing s, positive lanes travel with decreasing s.
    start_s = stop_s - float(start_distance) if lane < 0 else stop_s + float(start_distance)
    if start_s < 0:
        return []
    start = road_map.get_waypoint_xodr(road, lane, start_s)
    if start is None or start.is_junction or start.lane_type != carla.LaneType.Driving:
        return []
    # Search every actual CARLA waypoint connector through the junction.
    queue = deque([(start, (start,), 0.0, False, None, -1.0)])
    candidates, seen = [], set()
    while queue:
        current, path, length, seen_junction, junction_id, after_exit_m = queue.popleft()
        key = (int(current.id), round(float(current.s), 2), seen_junction, after_exit_m >= 0.0,
               int(path[-2].id) if len(path) > 1 else -1)
        if key in seen:
            continue
        seen.add(key)
        if length >= MAX_PATH_M:
            continue
        following = [w for w in current.next(STEP_M)
                     if w.lane_type == carla.LaneType.Driving and float(w.lane_width) >= 2.8]
        following.sort(key=lambda w: (int(w.road_id), int(w.lane_id), round(float(w.s), 3), int(w.id)))
        for nxt in following:
            if len(path) > 1 and int(nxt.id) == int(path[-2].id):
                continue
            d = _dist(current, nxt)
            new_length = length + d
            in_junction = bool(nxt.is_junction)
            entered = seen_junction or in_junction
            jid = int(nxt.junction_id) if in_junction else junction_id
            new_path = path + (nxt,)
            if after_exit_m >= 0.0:
                new_after_exit = after_exit_m + d
            elif seen_junction and not in_junction:
                new_after_exit = d
            else:
                new_after_exit = -1.0
            # Finish after leaving an actual junction and collect enough road
            # beyond it to make route completion measurable.
            if new_after_exit >= MIN_AFTER_JUNCTION_M:
                entry_index = next((i for i, w in enumerate(path) if w.is_junction), 1)
                before = path[max(0, entry_index-1)]
                delta = _yaw_delta(before, nxt)
                if delta >= 30.:
                    command = "right"
                elif delta <= -30.:
                    command = "left"
                else:
                    command = "straight"
                candidates.append((command, delta, new_path, jid, new_length))
                continue
            queue.append((nxt, new_path, new_length, entered, jid, new_after_exit))
    # Keep one deterministic connector path per movement, preferring the
    # shortest route with adequate post-junction runway.
    chosen = {}
    for row in candidates:
        cmd, delta, path, jid, length = row
        prior = chosen.get(cmd)
        key = (length, tuple(int(w.id) for w in path))
        if prior is None or key < prior[0]:
            chosen[cmd] = (key, row)
    out = []
    for command, (_, (_, delta, path, jid, length)) in sorted(chosen.items()):
        # Command begins 15m before the mapped stop line (or at route start),
        # and ends 10m after junction exit. It is intent only, not a path target.
        stop_progress = float(start_distance)
        junction_exit_index = max((i for i, w in enumerate(path) if w.is_junction), default=0)
        exit_progress = sum(_dist(a, b) for a, b in zip(path[:junction_exit_index+1], path[1:junction_exit_index+2]))
        intervals = (CommandInterval(max(0., stop_progress-15.), min(length, exit_progress+10.), command),)
        key = hashlib.sha256(json.dumps([town, site["signal_id"], road, lane,
                                        round(start_s, 2), command, [int(w.id) for w in path]],
                                        separators=(',', ':')).encode()).hexdigest()[:12]
        route = CityRouteSpec(
            id=f"{town}_city_{command}_{key}", split="holdout", geometry=command,
            map_name=town, waypoints=tuple(path), road_ids=tuple(sorted({int(w.road_id) for w in path})),
            lane_ids=tuple(sorted({int(w.lane_id) for w in path})), start_s=float(start_s), end_s=float(path[-1].s),
            station_m=float(start_s), length_m=float(length), heading_delta_deg=float(delta),
            cumulative_abs_heading_deg=abs(float(delta)), heading_coherence=1.0,
            lane_width_m=min(float(w.lane_width) for w in path), sample_resolution_m=STEP_M,
            station_spacing_m=12., junction_clearance_m=0., goal_distance_m=float(length),
            urban_stop_lines=(CityStopLine(site["signal_id"], stop_progress),), command_intervals=intervals,
            junction_id=jid, movement_delta_deg=delta, signal_id=site["signal_id"],
            approach_road_id=road, approach_lane_id=lane, stop_s_m=stop_s)
        out.append(route)
    return out


def _split_route_groups(routes):
    """Split by actual shared junction/path samples, not whole-road labels."""
    parent = list(range(len(routes)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, left in enumerate(routes):
        for j in range(i):
            right = routes[j]
            shared_junction = left.junction_id == right.junction_id
            shared_waypoints = bool({int(w.id) for w in left.waypoints} &
                                    {int(w.id) for w in right.waypoints})
            if shared_junction or shared_waypoints:
                parent[find(i)] = find(j)
    roots = sorted({find(i) for i in range(len(routes))})
    if len(roots) < 2:
        return {id(route): "train" for route in routes}, {"components": len(roots), "disjoint_dev_possible": False}
    groups = {root: [route for i, route in enumerate(routes) if find(i) == root] for root in roots}
    total = {c: sum(route.geometry == c for route in routes) for c in ("left", "right", "straight")}
    best = None
    if len(roots) <= 16:
        for n in range(1, len(roots)):
            for subset in combinations(roots, n):
                subset = set(subset)
                dev_counts = {c: sum(route.geometry == c for root in subset for route in groups[root])
                              for c in total}
                train_counts = {c: total[c]-dev_counts[c] for c in total}
                # Keep both splits useful for every available command.
                present = [c for c in total if total[c] > 0]
                if any(dev_counts[c] == 0 or train_counts[c] == 0 for c in present):
                    continue
                error = sum(abs(dev_counts[c] - .25*total[c])/max(1,total[c]) for c in present)
                key = (error, len(subset), tuple(sorted(subset)))
                if best is None or key < best[0]:
                    best = (key, subset, dev_counts, train_counts)
    if best is None:
        return {id(route): "train" for route in routes}, {
            "components": len(roots), "disjoint_dev_possible": False,
            "reason": "no physical-junction-disjoint partition preserves every available command in both splits"}
    _, dev_roots, dev_counts, train_counts = best
    splits = {id(route): ("dev" if find(i) in dev_roots else "train")
              for i, route in enumerate(routes)}
    train_rows = [route for route in routes if splits[id(route)] == "train"]
    dev_rows = [route for route in routes if splits[id(route)] == "dev"]
    train_roads = set().union(*(set(route.road_ids) for route in train_rows)) if train_rows else set()
    dev_roads = set().union(*(set(route.road_ids) for route in dev_rows)) if dev_rows else set()
    train_waypoints = set().union(*({int(w.id) for w in route.waypoints} for route in train_rows)) if train_rows else set()
    dev_waypoints = set().union(*({int(w.id) for w in route.waypoints} for route in dev_rows)) if dev_rows else set()
    return splits, {"components": len(roots), "disjoint_dev_possible": True,
                    "split_counts": {"train": train_counts, "dev": dev_counts},
                    "split_criterion": "junction-id and exact waypoint-overlap groups; command coverage in both splits",
                    "train_dev_shared_road_ids": sorted(train_roads & dev_roads),
                    "train_dev_shared_waypoint_count": len(train_waypoints & dev_waypoints),
                    "strict_road_id_disjoint": not bool(train_roads & dev_roads)}


def generate_town(town, manifest_path=None, *, holdout=False):
    manifest_path = Path(manifest_path or VIS / town / "visibility.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sites = _qualified_sites(manifest)
    road_map = load_opendrive_map(MAPS / f"{town}.xodr", town)
    routes = []
    for site in sites:
        # Entry starts are shifted along the same approach but do not count as
        # independent road samples or a substitute for held-out roads.
        for distance in START_DISTANCES_M:
            if distance < max(site["qualified_station_m"]):
                continue
            routes.extend(_route_from_site(road_map, town, site,
                                           max(site["qualified_station_m"]), distance))
    splits, split_info = _split_route_groups(routes)
    if holdout:
        routes = [replace(route, split="holdout") for route in routes]
    else:
        routes = [replace(route, split=splits[id(route)]) for route in routes]
    groups = defaultdict(list)
    for route in routes:
        groups[(route.split, route.geometry)].append(route.metadata())
    command_counts = {cmd: sum(r.geometry == cmd for r in routes) for cmd in ("left", "right", "straight")}
    # Count route starts as attempts only when separately initialized; they are
    # correlated, so retain a separate independent-route count.
    distinct_paths = {cmd: len({tuple(r.road_ids) + tuple(int(w.id) for w in r.waypoints)
                                 for r in routes if r.geometry == cmd})
                      for cmd in command_counts}
    return {"town": town, "role": "holdout" if holdout else "train_dev",
            "xodr_sha256": sha256(MAPS / f"{town}.xodr"),
            "visibility_manifest": str(manifest_path.relative_to(ROOT)),
            "visibility_sites_qualified": len(sites), "qualified_sites": sites,
            "route_counts_by_command": command_counts, "distinct_path_counts_by_command": distinct_paths,
            "physical_route_split": split_info,
            "routes": {split: {cmd: rows for (s, cmd), rows in groups.items() if s == split}
                       for split in (("holdout",) if holdout else ("train", "dev"))}}


def training_starts(road_map, spans):
    """Rebuild frozen route specs from one town's serialized ``routes`` block."""
    town = str(road_map.name).rsplit("/", 1)[-1]
    groups = {split: {command: [] for command in ("left", "right", "straight")}
              for split in ("train", "dev", "holdout")}
    for split, commands in groups.items():
        for command in commands:
            for metadata in spans.get("routes", {}).get(split, {}).get(command, []):
                waypoints = []
                for road_id, lane_id, station in metadata["waypoint_road_lane_s"]:
                    waypoint = road_map.get_waypoint_xodr(int(road_id), int(lane_id), float(station))
                    if waypoint is None:
                        raise ValueError(f"Reserved route waypoint missing: {metadata['id']}")
                    waypoints.append(waypoint)
                if [int(w.id) for w in waypoints] != metadata["waypoint_ids"]:
                    raise ValueError(f"Waypoint identity changed for frozen city route {metadata['id']}")
                intervals = tuple(CommandInterval(float(row["start_m"]), float(row["end_m"]),
                                                 str(row["command"]))
                                  for row in metadata["command_intervals"])
                stop_lines = tuple(CityStopLine(str(row["opendrive_id"]), float(row["station_m"]))
                                   for row in metadata["urban_stop_lines"])
                groups[split][command].append(CityRouteSpec(
                    id=metadata["id"], split=split, geometry=command, map_name=town,
                    waypoints=tuple(waypoints), road_ids=tuple(metadata["road_ids"]),
                    lane_ids=tuple(metadata["lane_ids"]), start_s=float(metadata["start_s"]),
                    end_s=float(metadata["end_s"]), station_m=float(metadata["station_m"]),
                    length_m=float(metadata["length_m"]), heading_delta_deg=float(metadata["heading_delta_deg"]),
                    cumulative_abs_heading_deg=float(metadata["cumulative_abs_heading_deg"]),
                    heading_coherence=float(metadata["heading_coherence"]), lane_width_m=float(metadata["lane_width_m"]),
                    sample_resolution_m=float(metadata["sample_resolution_m"]),
                    station_spacing_m=float(metadata["station_spacing_m"]),
                    junction_clearance_m=float(metadata["junction_clearance_m"]),
                    goal_distance_m=float(metadata["goal_distance_m"]), urban_stop_lines=stop_lines,
                    command_intervals=intervals, junction_id=int(metadata["junction_id"]),
                    movement_delta_deg=float(metadata["movement_delta_deg"]),
                    signal_id=str(metadata["signal_id"]), approach_road_id=int(metadata["approach_road_id"]),
                    approach_lane_id=int(metadata["approach_lane_id"]), stop_s_m=float(metadata["stop_s_m"])))
    return groups


def generate(output):
    result = {"protocol": "offline CARLA junction connector routes v1",
              "policy_input_note": "categorical turn intent only; no route geometry, signal actor state, or map labels are policy inputs",
            "towns": {town: generate_town(town, holdout=(town == "Town10HD_Opt")) for town in TOWNS}}
    write_atomic(Path(output), result)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/model_d_urban/city_routes/city_route_plan.json"))
    args = parser.parse_args()
    result = generate(args.output)
    print(json.dumps({town: {"qualified_sites": row["visibility_sites_qualified"],
                             "routes": row["route_counts_by_command"],
                             "distinct_paths": row["distinct_path_counts_by_command"],
                             "split": row["physical_route_split"]}
                      for town, row in result["towns"].items()}, indent=2))


if __name__ == "__main__":
    main()
