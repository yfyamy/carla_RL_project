"""Compact, resumable Model D corpus shards and ground-truth labels.

Shard arrays are documented by :class:`ShardReader`. Road/town split
assignments are enforced at the writer, so a physical road cannot leak across
train, validation, and test. Writes use a pending file and atomic replacement.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import os

import numpy as np

from .sensor import HEIGHT, SEMANTIC_TAG_IDS, STACK, TICKS_PER_DECISION, WIDTH, semantic_targets


GEOMETRY_FIELDS = (
    "lateral_offset_m", "heading_error_rad", "curvature_5m_inv",
    "curvature_10m_inv", "curvature_20m_inv", "lookahead_lateral_5m_m",
    "lookahead_lateral_10m_m", "lookahead_lateral_15m_m",
    "left_boundary_distance_m", "right_boundary_distance_m", "lane_width_m",
    "delta_heading_rad", "delta_lateral_m",
)
SCHEMA_VERSION = 1
DEFAULT_CORPUS_TARGET = 20000

DEFAULT_WEATHER_PROFILES = (
    "ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon",
    "SoftRainNoon", "HardRainNoon", "ClearSunset", "WetSunset",
)
DEFAULT_PERTURBATIONS = (
    {"name": "centered", "start_offset_m": 0.0, "start_yaw_deg": 0.0, "target_offset_m": 0.0},
    {"name": "left_offset_heading_in", "start_offset_m": -0.65, "start_yaw_deg": 5.0, "target_offset_m": 0.0},
    {"name": "right_offset_heading_in", "start_offset_m": 0.65, "start_yaw_deg": -5.0, "target_offset_m": 0.0},
    {"name": "left_offset_heading_out", "start_offset_m": -0.45, "start_yaw_deg": -4.0, "target_offset_m": 0.0},
    {"name": "right_offset_heading_out", "start_offset_m": 0.45, "start_yaw_deg": 4.0, "target_offset_m": 0.0},
)


def _wrap(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _sample_route(points, stations, station):
    station = max(0.0, min(float(station), float(stations[-1])))
    i = int(np.searchsorted(stations, station, side="right") - 1)
    i = max(0, min(i, len(points) - 2))
    span = stations[i + 1] - stations[i]
    f = 0.0 if span <= 1e-9 else (station - stations[i]) / span
    a, b = points[i], points[i + 1]
    yaw = _wrap(a[2] + f * _wrap(b[2] - a[2]))
    return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), yaw


def project_pose(points, stations, x, y, station_hint=None, search_ahead_m=15.0):
    """Project onto the supplied fixed indexed lane route, never a nearby lane."""
    lo = 0.0 if station_hint is None else max(0.0, float(station_hint) - 2.0)
    hi = float(stations[-1]) if station_hint is None else min(float(stations[-1]), float(station_hint) + search_ahead_m)
    best = None
    for i, (a, b) in enumerate(zip(points, points[1:])):
        s0, s1 = float(stations[i]), float(stations[i + 1])
        if s1 < lo or s0 > hi:
            continue
        dx, dy = b[0] - a[0], b[1] - a[1]
        denom = dx * dx + dy * dy
        t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, ((x-a[0])*dx + (y-a[1])*dy) / denom))
        s = s0 + t * (s1-s0)
        if not lo <= s <= hi:
            continue
        d2 = (x-a[0]-t*dx)**2 + (y-a[1]-t*dy)**2
        if best is None or d2 < best[0]:
            best = d2, s
    if best is None:
        raise ValueError("fixed route has no segment in projection interval")
    return best[1], math.sqrt(best[0])


def label_geometry(points, stations, x, y, ego_yaw_rad, *, lane_width_m,
                   station_hint=None, previous=None):
    """Create signed geometric labels against one indexed route centerline.

    ``points`` contains ``(x,y,yaw_rad)`` samples and ``stations`` their
    cumulative arclengths. Positive lateral offset/heading mean right.
    ``previous`` is the preceding decision's ``(heading_error_rad,
    lateral_offset_m)`` pair, used for per-frame signed changes.
    """
    s, _ = project_pose(points, stations, float(x), float(y), station_hint)
    cx, cy, route_yaw = _sample_route(points, stations, s)
    offset = (x-cx) * -math.sin(route_yaw) + (y-cy) * math.cos(route_yaw)
    heading = _wrap(ego_yaw_rad-route_yaw)
    look = []
    for ahead in (5.0, 10.0, 15.0):
        tx, ty, _ = _sample_route(points, stations, s+ahead)
        look.append((tx-x) * -math.sin(ego_yaw_rad) + (ty-y) * math.cos(ego_yaw_rad))
    curvatures = []
    for ahead in (5.0, 10.0, 20.0):
        _, _, future_yaw = _sample_route(points, stations, s+ahead)
        curvatures.append(_wrap(future_yaw-route_yaw) / ahead)
    width = float(lane_width_m)
    delta_heading = _wrap(heading-previous[0]) if previous is not None else 0.0
    delta_lateral = offset-previous[1] if previous is not None else 0.0
    values = [offset, heading, *curvatures, *look,
              max(0.0, width/2.0+offset), max(0.0, width/2.0-offset), width,
              delta_heading, delta_lateral]
    return np.asarray(values, dtype=np.float32), s


def build_episode_plan(routes, *, weather_profiles=DEFAULT_WEATHER_PROFILES,
                       perturbations=DEFAULT_PERTURBATIONS, episodes_per_route=40,
                       junction_clearance_m=15.0, seed=0):
    """Build a reproducible, road-stratified teacher collection schedule.

    Each route item is a mapping with ``route_id``, ``town``, ``road_id``,
    ``lane_id``, ``split``, ``route_class`` and ``length_m``. Starts are
    distributed uniformly over the junction-cleared route interval; weather
    and signed offset/heading perturbations are cycled so every road/curve
    contributes across conditions. A caller can execute the returned rows
    sequentially and resume by skipping already completed ``episode_id``s.
    """
    if episodes_per_route < 1 or not weather_profiles or not perturbations:
        raise ValueError("episodes_per_route, weather_profiles and perturbations must be nonempty")
    rng = np.random.default_rng(seed)
    plan = []
    seen_roads = {}
    for route in sorted(routes, key=lambda r: (r["town"], int(r["road_id"]), int(r["lane_id"]))):
        split = str(route["split"])
        if split not in ("train", "validation", "test"):
            raise ValueError("route split must be train, validation or test")
        road = "%s:%s" % (route["town"], route["road_id"])
        if road in seen_roads and seen_roads[road] != split:
            raise ValueError("physical road %s appears in multiple splits" % road)
        seen_roads[road] = split
        length = float(route["length_m"])
        clearance = max(float(junction_clearance_m), float(route.get("junction_clearance_m", 0.0)))
        usable_start, usable_end = clearance, length - clearance
        if usable_end <= usable_start:
            continue
        stations = np.linspace(usable_start, usable_end, episodes_per_route + 2)[1:-1]
        condition_order = [(str(weather), dict(perturb))
                           for weather in weather_profiles for perturb in perturbations]
        rng.shuffle(condition_order)
        for index, station in enumerate(stations):
            weather, perturb = condition_order[index % len(condition_order)]
            route_class = str(route["route_class"])
            # Interleave geometries, offsets and weather when plans are merged.
            cell = {
                "episode_id": "%s-%s-r%s-l%s-%04d" %
                              (route["town"], route["route_id"], route["road_id"], route["lane_id"], index),
                "route_id": str(route["route_id"]), "town": str(route["town"]),
                "road_id": int(route["road_id"]), "lane_id": int(route["lane_id"]),
                "split": split, "route_class": route_class,
                "start_station_m": float(station), "weather": str(weather),
                "perturbation": perturb,
                "stratum": "%s/%s/%s" % (split, route_class, perturb["name"]),
            }
            plan.append(cell)
    # Shuffle within a deterministic seed while keeping per-road start stations fixed.
    rng.shuffle(plan)
    return plan


def _json_default(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError("cannot encode %s" % type(v).__name__)


class ShardWriter:
    """Write independent compressed shards and resume from committed shards.

    Append one record per eligible 5 Hz decision. Required record keys are
    ``rgb``, ``semantic``, ``geometry`` and ``metadata``. Metadata must include
    ``episode_id``, ``frame_id``, ``frame_ids``, ``timestamps``, ``town``,
    ``road_id``, and ``split``. A shard defaults to 64 decisions.
    """
    def __init__(self, root, *, shard_size=64, run_metadata=None, preview_every=256):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        if self.shard_size < 1:
            raise ValueError("shard_size must be positive")
        self.preview_every = max(0, int(preview_every))
        self.manifest_path = self.root / "manifest.json"
        self.run_metadata = dict(run_metadata or {})
        self._rows = []
        self._road_splits = {}
        self._last_episode = None
        self._last_frame = None
        self._last_timestamp = None
        self._shard_index = 0
        self._total = 0
        self._counts = defaultdict(int)
        self._counts_by = defaultdict(lambda: defaultdict(int))
        self._load_existing()

    def _load_existing(self):
        manifest = {}
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("unsupported Model D manifest schema")
            if not self.run_metadata:
                self.run_metadata = dict(manifest.get("run_metadata", {}))
        paths = sorted(self.root.glob("shard_*.npz"))
        for path in paths:
            match = re.fullmatch(r"shard_(\d{6})\.npz", path.name)
            if match:
                self._shard_index = max(self._shard_index, int(match.group(1)) + 1)
            # Committed shards are authoritative if a crash happened after
            # atomic shard rename but before the manifest update.
            with np.load(path, allow_pickle=False) as shard:
                rows = [json.loads(str(item)) for item in shard["records_json"]]
            for row in rows:
                split = str(row["split"])
                road_key = "%s:%s" % (row["town"], row["road_id"])
                old = self._road_splits.get(road_key)
                if old is not None and old != split:
                    raise ValueError("committed shards split physical road %s across datasets" % road_key)
                self._road_splits[road_key] = split
                self._counts[split] += 1
                self._total += 1
                for dimension, value in (("town", row.get("town", "unknown")),
                                         ("route_class", row.get("route_class", "unknown")),
                                         ("weather", row.get("weather", "unknown")),
                                         ("perturbation", row.get("perturbation", "unknown"))):
                    self._counts_by[dimension][str(value)] += 1
            if rows:
                last = rows[-1]
                self._last_episode = str(last["episode_id"])
                self._last_frame = int(last["frame_id"])
                self._last_timestamp = float(last["timestamp"])
        if paths and not manifest:
            raise ValueError("shards exist without a manifest; refusing unsafe resume")
        (self.root / "previews").mkdir(exist_ok=True)

    def append(self, *, rgb, semantic, geometry, metadata):
        rgb = np.asarray(rgb)
        semantic = np.asarray(semantic)
        geometry = np.asarray(geometry, dtype=np.float32)
        metadata = dict(metadata)
        if rgb.shape != (STACK, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("rgb must be uint8[3,192,320,3]")
        if semantic.shape != (STACK, HEIGHT, WIDTH) or semantic.dtype != np.uint8:
            raise ValueError("semantic must be uint8[3,192,320]")
        if geometry.shape != (len(GEOMETRY_FIELDS),) or not np.isfinite(geometry).all():
            raise ValueError("geometry must be a finite vector of length %d" % len(GEOMETRY_FIELDS))
        if not np.isfinite(float(metadata.get("lane_width_m", 0.0))) or float(metadata.get("lane_width_m", 0.0)) <= 0:
            raise ValueError("metadata lane_width_m must be positive and finite")
        required = ("episode_id", "frame_id", "frame_ids", "decision_ids", "timestamps",
                    "town", "road_id", "split")
        missing = [key for key in required if key not in metadata]
        if missing:
            raise ValueError("metadata missing required keys: %s" % missing)
        split = str(metadata["split"])
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        frames = np.asarray(metadata["frame_ids"], dtype=np.int64)
        times = np.asarray(metadata["timestamps"], dtype=np.float64)
        decisions = np.asarray(metadata["decision_ids"], dtype=np.int64)
        if frames.shape != (STACK,) or np.any(np.diff(frames) != TICKS_PER_DECISION):
            raise ValueError("stack frame_ids must be three consecutive 5Hz decisions (four physics frames apart)")
        if decisions.shape != (STACK,) or np.any(np.diff(decisions) != 1):
            raise ValueError("stack decision_ids must be three consecutive decisions")
        if times.shape != (STACK,) or not np.isfinite(times).all() or np.any(np.abs(np.diff(times) - .2) > 1e-4):
            raise ValueError("stack timestamps must be consecutive exact 5 Hz decisions")
        if int(metadata["frame_id"]) != int(frames[-1]):
            raise ValueError("frame_id must identify newest stack frame")
        if abs(float(metadata.get("timestamp", times[-1])) - times[-1]) > 1e-5:
            raise ValueError("sample timestamp must match newest stack timestamp")
        if self._last_episode == str(metadata["episode_id"]):
            if int(metadata["frame_id"]) != self._last_frame + TICKS_PER_DECISION:
                raise ValueError("records within an episode must be consecutive")
            if abs(times[-1] - self._last_timestamp - .2) > 1e-4:
                raise ValueError("records within an episode must remain at 5 Hz")
        self._last_episode = str(metadata["episode_id"])
        self._last_frame = int(metadata["frame_id"])
        self._last_timestamp = float(times[-1])
        road_key = "%s:%s" % (metadata["town"], metadata["road_id"])
        old = self._road_splits.get(road_key)
        if old is not None and old != split:
            raise ValueError("physical road %s is already assigned to split %s" % (road_key, old))
        self._road_splits[road_key] = split
        metadata["geometry_fields"] = list(GEOMETRY_FIELDS)
        self._rows.append({"rgb": rgb.copy(), "semantic": semantic.copy(),
                           "geometry": geometry.copy(), "metadata": metadata})
        if len(self._rows) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self._rows:
            return None
        name = "shard_%06d.npz" % self._shard_index
        final_path, pending_path = self.root / name, self.root / (name + ".pending")
        if final_path.exists():
            raise FileExistsError("refusing to overwrite committed shard %s" % final_path)
        batch = {
            "rgb": np.stack([r["rgb"] for r in self._rows]),
            "semantic": np.stack([r["semantic"] for r in self._rows]),
            "segmentation": np.stack([semantic_targets(r["semantic"]) for r in self._rows]),
            "geometry": np.stack([r["geometry"] for r in self._rows]),
            "records_json": np.asarray([json.dumps(r["metadata"], separators=(",", ":"), default=_json_default)
                                         for r in self._rows]),
        }
        with pending_path.open("wb") as f:
            np.savez_compressed(f, **batch)
            f.flush()
            os.fsync(f.fileno())
        pending_path.replace(final_path)
        n = len(self._rows)
        for r in self._rows:
            self._counts[r["metadata"]["split"]] += 1
            for dimension, value in (("town", r["metadata"].get("town", "unknown")),
                                     ("route_class", r["metadata"].get("route_class", "unknown")),
                                     ("weather", r["metadata"].get("weather", "unknown")),
                                     ("perturbation", r["metadata"].get("perturbation", "unknown"))):
                self._counts_by[dimension][str(value)] += 1
        self._total += n
        self._write_manifest()
        if self.preview_every:
            for i, row in enumerate(self._rows):
                if (self._total - n + i) % self.preview_every == 0:
                    self._write_preview(row, self._total - n + i)
        self._rows.clear()
        self._shard_index += 1
        return final_path

    def _write_manifest(self):
        data = {
            "schema_version": SCHEMA_VERSION,
            "format": "Model D compressed NPZ shards",
            "resolution": [WIDTH, HEIGHT], "rgb_order": "RGB",
            "stack": STACK, "decision_hz": 5, "physics_delta_s": .05,
            "ticks_per_decision": TICKS_PER_DECISION,
            "semantic_tag_ids": SEMANTIC_TAG_IDS,
            "segmentation_channels": ["drivable_road", "lane_marking", "sidewalk"],
            "geometry_fields": list(GEOMETRY_FIELDS),
            "record_count": self._total,
            "counts_by_split": dict(self._counts),
            "counts_by": {key: dict(values) for key, values in self._counts_by.items()},
            "physical_road_split_assignments": "town:road_id -> split",
            "road_splits": dict(sorted(self._road_splits.items())),
            "shard_count": self._shard_index + (1 if self._rows else 0),
            "run_metadata": self.run_metadata,
        }
        pending = self.manifest_path.with_suffix(".json.pending")
        pending.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
        pending.replace(self.manifest_path)

    def _write_preview(self, row, number):
        try:
            from PIL import Image
            rgb = row["rgb"][-1]
            mask = semantic_targets(row["semantic"][-1])
            overlay = rgb.astype(np.float32).copy()
            colors = ((0, 190, 40), (255, 230, 0), (30, 110, 255))
            for c, color in enumerate(colors):
                active = mask[c].astype(bool)
                overlay[active] = .45 * overlay[active] + .55 * np.asarray(color)
            preview = np.concatenate((rgb, np.clip(overlay, 0, 255).astype(np.uint8)), axis=1)
            Image.fromarray(preview).save(self.root / "previews" / ("sample_%09d.jpg" % number), quality=88)
        except ImportError:
            return

    def close(self):
        self.flush()
        self._write_manifest()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()


class ShardReader:
    """Read committed shards in streaming batches or as individual records."""
    def __init__(self, root, *, splits=None):
        self.root = Path(root)
        self.splits = None if splits is None else set(splits)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported Model D manifest schema")

    def iter_shards(self):
        for path in sorted(self.root.glob("shard_*.npz")):
            with np.load(path, allow_pickle=False) as stored:
                batch = {key: stored[key] for key in stored.files}
            metadata = [json.loads(str(item)) for item in batch["records_json"]]
            keep = np.asarray([self.splits is None or row["split"] in self.splits for row in metadata])
            if not keep.any():
                continue
            filtered = {key: (value[keep] if len(value) == len(keep) else value)
                        for key, value in batch.items() if key != "records_json"}
            filtered["records"] = [row for row, include in zip(metadata, keep) if include]
            yield {"path": str(path), "schema_version": SCHEMA_VERSION}, filtered

    def iter_records(self):
        for shard_meta, batch in self.iter_shards():
            for i, row_meta in enumerate(batch["records"]):
                yield {"shard": shard_meta["path"], "rgb": batch["rgb"][i],
                       "semantic": batch["semantic"][i], "segmentation": batch["segmentation"][i],
                       "geometry": batch["geometry"][i], "metadata": row_meta}


def committed_episode_ids(root):
    """Return episode IDs present in committed shards without loading images."""
    complete = set()
    for path in sorted(Path(root).glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            complete.update(json.loads(str(row))["episode_id"] for row in shard["records_json"])
    return complete


def _route_geometry(route):
    points = []
    stations = [0.0]
    for wp in route.waypoints:
        tr, loc = wp.transform, wp.transform.location
        points.append((float(loc.x), float(loc.y), math.radians(float(tr.rotation.yaw))))
        if len(points) > 1:
            a, b = points[-2], points[-1]
            stations.append(stations[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return points, np.asarray(stations, dtype=np.float64)


def _catalog_routes(catalog, *, split_map):
    entries, seen = [], set()
    for catalog_split in ("train", "dev", "test"):
        for geometry in ("straight", "left", "right"):
            for route in catalog[catalog_split][geometry]:
                if route.split not in split_map:
                    continue
                if route.id in seen or route.length_m < 45.0 or not route.waypoints:
                    continue
                seen.add(route.id)
                entries.append({
                    "route_id": route.id, "town": route.map_name.rsplit("/", 1)[-1],
                    "road_id": int(route.road_ids[0]), "lane_id": int(route.lane_ids[0]),
                    "split": split_map[route.split],
                    "route_class": route.geometry, "length_m": float(route.length_m),
                    "junction_clearance_m": float(route.junction_clearance_m),
                    "route": route,
                })
    return entries


def _controller(vehicle, points, stations, progress, target_offset, target_speed):
    import carla
    transform = vehicle.get_transform()
    loc, rot = transform.location, transform.rotation
    yaw = math.radians(float(rot.yaw))
    speed = vehicle.get_velocity()
    speed_mps = math.sqrt(speed.x * speed.x + speed.y * speed.y + speed.z * speed.z)
    tx, ty, lane_yaw = _sample_route(points, stations, min(stations[-1], progress + 6.0))
    tx += -math.sin(lane_yaw) * target_offset
    ty += math.cos(lane_yaw) * target_offset
    bearing = math.atan2(ty - float(loc.y), tx - float(loc.x))
    heading_to_target = _wrap(bearing - yaw)
    steer = float(np.clip(1.35 * heading_to_target, -0.55, 0.55))
    speed_error = target_speed - speed_mps
    acceleration = float(np.clip(.22 + .16 * speed_error, -.45, .45))
    control = carla.VehicleControl(steer=steer, throttle=max(0.0, acceleration),
                                   brake=max(0.0, -acceleration))
    vehicle.apply_control(control)
    return control, speed_mps, float(acceleration)


def _spawn_episode(world, route, start_station_m, perturbation):
    import carla
    points, stations = _route_geometry(route)
    if len(points) < 3 or stations[-1] <= 0:
        return None
    station = min(float(start_station_m), float(stations[-1]) - 12.0)
    x, y, yaw = _sample_route(points, stations, station)
    wp = route.waypoints[int(np.argmin(np.abs(stations - station)))]
    width = float(wp.lane_width)
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    blueprint.set_attribute("role_name", "model_d_teacher")
    requested_offset = float(perturbation["start_offset_m"])
    requested_yaw = float(perturbation["start_yaw_deg"])
    right_x, right_y = -math.sin(yaw), math.cos(yaw)
    for scale in (1.0, .75, .5, .25, 0.0):
        offset, yaw_offset = requested_offset * scale, requested_yaw * scale
        spawn = carla.Transform(
            carla.Location(x=x + right_x * offset, y=y + right_y * offset,
                           z=float(wp.transform.location.z) + .35),
            carla.Rotation(yaw=math.degrees(yaw) + yaw_offset),
        )
        vehicle = world.try_spawn_actor(blueprint, spawn)
        if vehicle is not None:
            return vehicle, points, stations, {
                "requested_start_offset_m": requested_offset,
                "requested_start_yaw_deg": requested_yaw,
                "start_offset_m": offset, "start_yaw_deg": yaw_offset,
                "spawn_scale": scale, "lane_width_m": width,
            }
    return None


def _run_episode(world, entry, plan, writer, *, target_speed, max_steps, pause_requested, debug=False):
    import carla
    from .sensor import SynchronizedRGBStack
    target_speed = float(plan.get("target_speed_mps", target_speed))
    if debug:
        print("first-episode setup: %s route=%s station=%.2f speed=%.1f" %
              (plan["episode_id"], entry["route_id"], plan["start_station_m"], target_speed), flush=True)
    spawned = _spawn_episode(world, entry["route"], plan["start_station_m"], plan["perturbation"])
    if spawned is None:
        print("skip occupied departure: %s" % plan["episode_id"], flush=True)
        return 0
    vehicle, points, stations, actual_start = spawned
    if debug:
        print("first-episode vehicle spawned: actor=%s" % vehicle.id, flush=True)
    rig = None
    wrote = 0
    episode_id = plan["episode_id"]
    try:
        rig = SynchronizedRGBStack(world, vehicle)
        rig.reset_episode(episode_id)
        if debug:
            print("first-episode RGB and semantic cameras attached", flush=True)
        progress = float(plan["start_station_m"])
        previous_label = None
        for _decision in range(int(max_steps)):
            control, speed_mps, signed_accel = _controller(
                vehicle, points, stations, progress,
                float(plan["perturbation"].get("target_offset_m", 0.0)), target_speed)
            frame = None
            for _ in range(4):
                frame = world.tick()
            snapshot = world.get_snapshot()
            captured = rig.capture(frame, snapshot, episode_id=episode_id)
            if captured is None:
                loc = vehicle.get_transform().location
                progress, _ = project_pose(points, stations, float(loc.x), float(loc.y), progress)
                continue
            transform = vehicle.get_transform()
            loc, rot = transform.location, transform.rotation
            waypoint_index = int(np.argmin(np.abs(stations - progress)))
            lane_width = float(entry["route"].waypoints[waypoint_index].lane_width)
            label, progress = label_geometry(
                points, stations, float(loc.x), float(loc.y), math.radians(float(rot.yaw)),
                lane_width_m=lane_width, station_hint=progress,
                previous=previous_label)
            previous_label = (float(label[1]), float(label[0]))
            velocity = vehicle.get_velocity()
            speed_mps = math.sqrt(velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)
            metadata = {
                "episode_id": episode_id,
                "frame_id": int(captured["frame_id"]),
                "frame_ids": captured["frame_ids"].tolist(),
                "decision_ids": captured["decision_ids"].tolist(),
                "timestamps": captured["timestamps"].tolist(),
                "timestamp": float(captured["timestamp"]),
                "town": entry["town"], "road_id": int(entry["road_id"]),
                "lane_id": int(entry["lane_id"]), "split": entry["split"],
                "route_id": entry["route_id"], "route_class": entry["route_class"],
                "weather": plan["weather"], "perturbation": plan["perturbation"]["name"],
                "start_station_m": float(plan["start_station_m"]),
                "speed_mps": float(speed_mps),
                "target_speed_mps": target_speed,
                "teacher_steer": float(control.steer), "applied_steer": float(control.steer),
                "signed_acceleration": float(signed_accel),
                "throttle": float(control.throttle), "brake": float(control.brake),
                **actual_start,
                "lane_width_m": lane_width,
            }
            writer.append(rgb=captured["rgb"], semantic=captured["semantic"],
                          geometry=label, metadata=metadata)
            wrote += 1
            if wrote % 64 == 0:
                print("records=%d town=%s split=%s episode=%s progress=%.1fm speed=%.2f" %
                      (writer._total + len(writer._rows), entry["town"], entry["split"],
                       episode_id, progress, speed_mps), flush=True)
            if progress >= stations[-1] - 20.0:
                break
            if world.get_map().get_waypoint(loc, project_to_road=False,
                                            lane_type=carla.LaneType.Driving) is None:
                break
            if pause_requested():
                return wrote
        return wrote
    finally:
        if rig is not None:
            rig.close()
        try:
            vehicle.destroy()
        except Exception:
            pass


def collect_live(output, *, port=28600, target_records=20000, shard_size=64,
                 episodes_per_route=40, max_steps=240, target_speed=5.0,
                 seed=20261212, renderer="dx12", quality="Low", pause_requested=lambda: False):
    """Collect teacher-driven Town03/04 train and Town07 transfer validation.

    Town11/Town06 are deliberately left untouched for a later final test.
    The target is split 45% Town03 train, 45% Town04 train and 10% Town07
    validation. A pause or process interruption leaves committed independent
    shards readable; rerunning skips episodes that already have records.
    """
    from model_a.runtime import server
    from model_a.routes import build_catalog

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    free_gb = __import__("shutil").disk_usage(root).free / (1024.0 ** 3)
    estimated_gb = target_records * (WIDTH * HEIGHT * 3 * STACK) / (1024.0 ** 3)
    print("disk free %.1f GiB; raw RGB stack upper estimate %.1f GiB (semantic and previews excluded)" %
          (free_gb, estimated_gb), flush=True)
    if free_gb < estimated_gb * 1.25 + 2.0:
        raise OSError("insufficient free disk space for requested corpus target")
    town_targets = (
        ("Town03_Opt", {"train": .42, "validation": .04},
         {"train": "train", "dev": "validation"}),
        ("Town04_Opt", {"train": .42, "validation": .04},
         {"train": "train", "dev": "validation"}),
        ("Town07_Opt", {"validation": .08},
         {"train": "validation", "dev": "validation", "test": "validation"}),
    )
    run_meta = {
        "purpose": "Model D closed-loop teacher road perception corpus",
        "target_records": int(target_records), "default_target": DEFAULT_CORPUS_TARGET,
        "town_roles": {"Town03_Opt": "train", "Town04_Opt": "train",
                       "Town07_Opt": "validation_transfer", "Town11": "reserved_test",
                       "Town06": "reserved_test"},
        "fixed_physics_delta_s": .05, "ticks_per_decision": 4,
        "decision_hz": 5, "seed": int(seed), "teacher_speed_mps": float(target_speed),
        "default_weather_profiles": list(DEFAULT_WEATHER_PROFILES),
        "default_perturbations": list(DEFAULT_PERTURBATIONS),
        "target_split_ratios": {"Town03_train": .42, "Town03_dev_validation": .04,
                                 "Town04_train": .42, "Town04_dev_validation": .04,
                                 "Town07_transfer_validation": .08},
        "teacher": "route centerline pure pursuit with fixed-route projection",
    }
    writer = ShardWriter(data_root, shard_size=shard_size, run_metadata=run_meta, preview_every=512)
    already = committed_episode_ids(data_root)
    town_split_counts = defaultdict(int)
    for path in sorted(data_root.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            for record in shard["records_json"]:
                row = json.loads(str(record))
                town_split_counts[(row["town"], row["split"])] += 1
    try:
        for index, (town, split_ratios, catalog_split_map) in enumerate(town_targets):
            if pause_requested():
                break
            with server(port + index * 10, town, renderer, quality, root) as (client, _pid):
                client.set_timeout(30.0)
                world = client.get_world()
                original = world.get_settings()
                settings = world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = .05
                settings.substepping = True
                settings.max_substep_delta_time = .01
                settings.max_substeps = 5
                settings.no_rendering_mode = False
                world.apply_settings(settings)
                try:
                    catalog = build_catalog(world.get_map(), goal_distance_m=90.0,
                                            min_stations_per_split=0, min_dev_straight_stations=0)
                    entries = _catalog_routes(catalog, split_map=catalog_split_map)
                    if not entries:
                        print("no eligible routes in %s" % town, flush=True)
                        continue
                    by_route = {row["route_id"]: row for row in entries}
                    for split_index, (split, ratio) in enumerate(split_ratios.items()):
                        town_goal = int(round(int(target_records) * ratio))
                        eligible = [row for row in entries if row["split"] == split]
                        plan_routes = [{key: value for key, value in row.items() if key != "route"}
                                       for row in eligible]
                        plan = build_episode_plan(plan_routes, episodes_per_route=episodes_per_route,
                                                  junction_clearance_m=25.0,
                                                  seed=seed + index * 13 + split_index)
                        speed_strata = (3.5, 5.0, 6.5)
                        for episode_index, episode in enumerate(plan):
                            episode["target_speed_mps"] = speed_strata[(episode_index + seed + index) % len(speed_strata)]
                        plan = [row for row in plan if row["episode_id"] not in already]
                        plan_file = root / "plans" / (town + "_" + split + ".json")
                        plan_file.parent.mkdir(parents=True, exist_ok=True)
                        plan_tmp = plan_file.with_suffix(".json.pending")
                        plan_tmp.write_text(json.dumps({
                            "town": town, "split": split, "target_records": town_goal,
                            "route_metadata": [row["route"].metadata() for row in eligible],
                            "episodes": plan,
                        }, indent=2, default=_json_default), encoding="utf-8")
                        plan_tmp.replace(plan_file)
                        print("%s %s: %d routes, %d planned episodes, target %d records" %
                              (town, split, len(eligible), len(plan), town_goal), flush=True)
                        if not eligible:
                            continue
                        world.set_weather(getattr(__import__("carla").WeatherParameters, "ClearNoon"))
                        consecutive_errors = 0
                        debug_first_episode = True
                        for episode in plan:
                            cohort = (town, split)
                            if pause_requested() or town_split_counts[cohort] >= town_goal:
                                break
                            entry = by_route[episode["route_id"]]
                            world.set_weather(getattr(__import__("carla").WeatherParameters, episode["weather"]))
                            before_count = writer._total + len(writer._rows)
                            try:
                                wrote = _run_episode(world, entry, episode, writer,
                                                     target_speed=target_speed, max_steps=max_steps,
                                                     pause_requested=pause_requested,
                                                     debug=debug_first_episode)
                                debug_first_episode = False
                                consecutive_errors = 0
                            except Exception as error:
                                consecutive_errors += 1
                                already.add(episode["episode_id"])
                                error_row = {"episode_id": episode["episode_id"], "town": town,
                                             "split": split, "exception": repr(error),
                                             "consecutive_failures": consecutive_errors}
                                error_path = root / "episode_errors.jsonl"
                                with error_path.open("a", encoding="utf-8") as log:
                                    log.write(json.dumps(error_row, separators=(",", ":")) + "\n")
                                    log.flush()
                                    os.fsync(log.fileno())
                                print("episode %s failed (%d consecutive): %r" %
                                      (episode["episode_id"], consecutive_errors, error), flush=True)
                                town_split_counts[cohort] += writer._total + len(writer._rows) - before_count
                                if writer._rows:
                                    writer.flush()
                                if consecutive_errors >= 3:
                                    raise RuntimeError("three consecutive episode infrastructure failures; resume from committed shards") from error
                                continue
                            already.add(episode["episode_id"])
                            town_split_counts[cohort] += wrote
                            if writer._rows:
                                writer.flush()
                            if pause_requested():
                                break
                        if pause_requested():
                            break
                finally:
                    world.apply_settings(original)
            if pause_requested():
                break
    finally:
        writer.close()
    print("collection stopped with %d committed records; split totals %s; town/split totals %s" %
          (writer._total, dict(writer._counts), dict(town_split_counts)), flush=True)
    return {"records": writer._total, "counts_by_split": dict(writer._counts),
            "counts_by_town_split": dict(town_split_counts), "root": str(data_root)}


def _main():
    import argparse
    import faulthandler
    import signal

    faulthandler.enable()

    parser = argparse.ArgumentParser(description="Collect Model D RGB/semantic/geometry shards from CARLA 0.9.15")
    parser.add_argument("output", help="corpus output directory")
    parser.add_argument("--port", type=int, default=28600)
    parser.add_argument("--target-records", type=int, default=DEFAULT_CORPUS_TARGET)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--episodes-per-route", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--target-speed", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--renderer", choices=("dx11", "dx12"), default="dx12")
    parser.add_argument("--quality", choices=("Low", "Epic"), default="Low")
    parser.add_argument("--stop-file", default=None,
                        help="request a clean pause by creating this file; default OUTPUT/STOP")
    args = parser.parse_args()
    requested = {"stop": False}
    def request_stop(_sig, _frame):
        requested["stop"] = True
        print("pause requested; finishing current decision and committing current shard", flush=True)
    signal.signal(signal.SIGINT, request_stop)
    stop_path = Path(args.stop_file) if args.stop_file else Path(args.output) / "STOP"
    collect_live(args.output, port=args.port, target_records=args.target_records,
                 shard_size=args.shard_size, episodes_per_route=args.episodes_per_route,
                 max_steps=args.max_steps, target_speed=args.target_speed, seed=args.seed,
                 renderer=args.renderer, quality=args.quality,
                 pause_requested=lambda: requested["stop"] or stop_path.exists())


if __name__ == "__main__":
    _main()
