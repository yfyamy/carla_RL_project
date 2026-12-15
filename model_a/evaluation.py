"""Fixed route trials and paired vision ablations."""

from collections import Counter
import hashlib
import json
from time import perf_counter

import numpy as np

from .environment import InvalidCapture, Start


def fixed_starts(catalog, split, stage):
    kinds = ("straight",) if stage == "straights" else ("straight", "left", "right")
    for geometry in kinds:
        routes = catalog[split][geometry]
        if len(routes) < 8:
            raise ValueError(f"{split} needs eight {geometry} routes, found {len(routes)}")
        for i, index in enumerate(np.linspace(0, len(routes) - 1, 8, dtype=int)):
            route = routes[index]
            yaw_sign = 1 if i % 2 == 0 else -1
            for offset, yaw in ((0., 0.), (-.65, yaw_sign * 6.), (.65, -yaw_sign * 6.)):
                yield Start(route, offset, yaw)


def summarize(rows):
    result = {}
    for geometry in sorted({row["geometry"] for row in rows}):
        group = [row for row in rows if row["geometry"] == geometry]
        valid = [row for row in group if row["outcome"] != "invalid"]
        outcomes = Counter(row["outcome"] for row in group)
        metric = {key: float(np.mean([row[key] for row in valid])) if valid else None
                  for key in ("mean_abs_lateral_m", "steering_saturation", "mean_speed_mps", "return")}
        metric["mean_progress_fraction"] = float(np.mean([min(1., row["progress_m"] / row["route_m"])
                                                         for row in valid])) if valid else None
        result[geometry] = {**metric, "goals": outcomes["goal"], "safe_goals": outcomes["goal"],
                            "attempts": len(group), "valid": len(valid), "outcomes": dict(outcomes),
                            "completion": outcomes["goal"] / len(group)}
    return result


def checkpoint_rank(summary, stage):
    rows = list(summary.values())
    safety_failures = sum(sum(row["outcomes"].get(reason, 0)
                              for reason in ("collision", "lane_departure", "off_road")) for row in rows)
    worst_bend = min(summary[key]["goals"] for key in ("left", "right")) if stage == "curves" else 0
    progress = sum(row["mean_progress_fraction"] or 0. for row in rows) / len(rows)
    return int(gate(summary, stage)), worst_bend, sum(row["goals"] for row in rows), -safety_failures, progress, -sum(
        row["steering_saturation"] or 0. for row in rows), -sum(row["mean_abs_lateral_m"] or 0. for row in rows)


def gate(summary, stage):
    straight = summary["straight"]
    if straight["valid"] != 24 or straight["goals"] < 22:
        return False
    if any(straight["outcomes"].get(key, 0) for key in ("collision", "lane_departure", "off_road")):
        return False
    return stage == "straights" or all(summary[key]["valid"] == 24 and summary[key]["goals"] >= 20
                                       for key in ("left", "right"))


def evaluate(env, model, starts, trace_path, fixed_image=False):
    """An invalid capture ends the affected attempt and is retained in the denominator."""
    start_time = perf_counter()
    begin_tick, begin_decision = env.tick_count, env.decision_count
    rows = []
    canonical = None
    canonical_source = None
    with trace_path.open("a", encoding="utf-8") as trace:
        for index, start in enumerate(starts):
            env.fixed_rgb = None
            before = env.tick_count
            attempt_time = perf_counter()
            try:
                obs, _ = env.reset(options={"fixed_trip": start})
                first_action_delta = None
                if "rgb" in obs:
                    if canonical is None:
                        canonical = obs["rgb"].copy()
                        canonical_source = {"route": start.route.id, "frame": env.snapshot.frame,
                                            "sha256_raw_rgb": hashlib.sha256(canonical.tobytes()).hexdigest()}
                        np.save(trace_path.with_suffix(".fixed_rgb.npy"), canonical, allow_pickle=False)
                    live_first = model.predict(obs, deterministic=True)[0]
                    fixed_first = model.predict({**obs, "rgb": canonical}, deterministic=True)[0]
                    first_action_delta = [float(x) for x in np.abs(live_first - fixed_first)]
                if fixed_image:
                    env.fixed_rgb = canonical
                    obs["rgb"] = canonical
                done = False
                while not done:
                    expected = env.snapshot.frame
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    entry = {"attempt": index, "input_frame": expected, "reward": reward, **info}
                    trace.write(json.dumps(entry, allow_nan=False) + "\n")
                    done = terminated or truncated
                rows.append({**info, "attempt": index, "first_action_abs_delta_fixed_rgb": first_action_delta})
            except InvalidCapture as error:
                rows.append({"attempt": index, "geometry": start.route.geometry, "route": start.route.id,
                             "offset_m": start.offset, "yaw_deg": start.yaw, "outcome": "invalid",
                             "error": str(error)})
            rows[-1].update(ticks=env.tick_count - before, seconds=perf_counter() - attempt_time)
            trace.flush()
    env.fixed_rgb = None
    return {"summary": summarize(rows), "rows": rows, "seconds": perf_counter() - start_time,
            "physics_ticks": env.tick_count - begin_tick, "transitions": env.decision_count - begin_decision,
            "fixed_image": fixed_image, "fixed_image_source": canonical_source}
