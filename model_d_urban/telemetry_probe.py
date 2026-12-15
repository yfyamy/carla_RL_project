"""Verify steering-angle and yaw-rate signs in an isolated scripted CARLA probe."""

import argparse
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from model_a.environment import Start
from model_a.routes import build_catalog
from model_a.runtime import server
from model_d.phase2_curriculum import write_atomic

from .environment import UrbanEnv


def probe(output, town, port):
    path = output / "telemetry_probe.json"
    if path.exists():
        raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(town=town, stage="straight", max_episode_steps=120, train_goal_m=None,
                           train_centering_scale=1., speed_penalty=0., camera_period=0., weather="ClearNoon",
                           numeric_only=False, monitor=False)
    with server(port, town, "dx12", "Low", output) as (client, _):
        catalog = build_catalog(client.get_world().get_map(), goal_distance_m=44.)
        start = Start(catalog["dev"]["straight"][0], 0., 0.)
        env = UrbanEnv(client, {}, args, output)
        measurements = []
        try:
            for steering in (-.19, .19):
                obs, _ = env.reset(options={"fixed_trip": start})
                prior_yaw = env.transform.rotation.yaw
                for i in range(14):
                    action = np.asarray((0. if i < 8 else steering, .38), dtype=np.float32)
                    obs, _, ended, truncated, info = env.step(action)
                    yaw = info["body_yaw_deg"]
                    info["observed_mean_yaw_deg_s"] = ((yaw - prior_yaw + 180.) % 360. - 180.) / .2
                    info["navigation"] = obs["navigation"].tolist()
                    info["steering_probe"] = steering
                    measurements.append(info)
                    prior_yaw = yaw
                    if ended or truncated:
                        break
        finally:
            env.close()
    moving = [r for r in measurements if r["steps"] > 9 and r["speed_mps"] > .5]
    by_direction = {}
    for name, sign in (("left", -1), ("right", 1)):
        rows = [r for r in moving if r["steering_probe"] * sign > 0]
        by_direction[name] = {"samples": len(rows), **{k: median(r[k] for r in rows) if rows else None
                              for k in ("front_left_deg", "front_right_deg", "yaw_rate_deg_s",
                                        "snapshot_yaw_rate_raw", "observed_mean_yaw_deg_s")}}
    aligned = all(r["ego_frame"] == r["camera_frame"] == r["stack_frame_ids"][-1] for r in measurements)
    signs = all(by_direction[name]["samples"] >= 2 and all(by_direction[name][key] * sign > 0 for key in
                ("front_left_deg", "front_right_deg", "yaw_rate_deg_s", "observed_mean_yaw_deg_s"))
                for name, sign in (("left", -1), ("right", 1)))
    ratio = median(abs(r["yaw_rate_deg_s"] / r["observed_mean_yaw_deg_s"]) for r in moving
                   if abs(r["observed_mean_yaw_deg_s"]) > 1.) if signs else None
    units = ratio is not None and .5 <= ratio <= 2.
    result = {"passed": aligned and signs and units, "aligned": aligned, "signs_verified": signs,
              "degree_rate_verified": units, "instantaneous_vs_measured_yaw_ratio": ratio,
              "town": town, "route": start.route.metadata(), "by_direction": by_direction,
              "measurements": measurements}
    write_atomic(path, result)
    print({k: result[k] for k in ("passed", "instantaneous_vs_measured_yaw_ratio", "by_direction")}, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/model_d_urban/calibration"))
    parser.add_argument("--town", default="Town05_Opt")
    parser.add_argument("--port", type=int, default=28480)
    options = parser.parse_args()
    raise SystemExit(probe(options.output, options.town, options.port))
