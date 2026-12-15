"""Frozen, paired straight and curvature-reversal checks for Model D Urban."""

import argparse
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import carla
import torch

from model_a.routes import build_catalog, load_opendrive_map
from model_a.environment import Start
from model_a.runtime import server
from model_d.continuation import MAPS, score
from model_d.frozen_ladder import archived_metrics, key, road_starts, route_identity
from model_d.phase2_curriculum import canonical_paths, read, sha256, write_atomic
from model_d.phase2_town01 import _starts

from .environment import UrbanEnv
from .protected_ppo import ProtectedPPO


BASE = Path("results/model_d_urban/evaluation")
TOWNS = {"straight": "Town01_Opt", "s_curve": "Town07_Opt"}


def starts(map_, stage):
    if stage == "s_curve":
        return road_starts(map_, stage, ("left", "right"))
    centered, perturbed = _starts(build_catalog(map_, goal_distance_m=44.))
    return {"centered": centered, "perturbed": perturbed}


def evaluate(checkpoint, stage, output, port, device, monitor=False, development_plan=None, town=None,
             held_green=False):
    town = town or TOWNS[stage]
    xodr = MAPS / f"{town}.xodr"
    def cohorts(map_):
        if development_plan is None:
            return starts(map_, stage)
        from .routes import training_starts
        from .scurve import POSES, spread_routes
        bank = training_starts(map_, development_plan["towns"][town])["validation"]
        return {side: [Start(route, offset, yaw) for route in spread_routes(routes, 8)
                       for offset, yaw in POSES] for side, routes in bank.items()}

    output.mkdir(parents=True, exist_ok=True)
    marker = output / "reservation.json"
    digest = sha256(checkpoint)
    plan = {"town": town, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": digest,
            "stage": stage, "inference_device": device, "xodr_sha256": sha256(xodr),
            "selection_role": "development" if development_plan is not None else "legacy_regression",
            "starts": route_identity(cohorts(load_opendrive_map(xodr, town)))}
    if held_green:
        plan["signal_condition"] = "all lights held green to isolate junction tracking"
    if marker.exists():
        prior = canonical_paths(read(marker), "checkpoint")
        if prior != plan and prior != {k: v for k, v in plan.items() if k != "selection_role"}:
            raise RuntimeError("The output is bound to a different manifest, checkpoint or inference device")
    else:
        write_atomic(marker, plan)
    summary = output / "summary.json"
    if summary.exists():
        return read(summary)
    snapshot = output / "evaluated_checkpoint.zip"
    if not snapshot.exists():
        pending = snapshot.with_suffix(".pending.zip")
        copyfile(checkpoint, pending)
        if sha256(pending) != digest:
            raise RuntimeError("Checkpoint changed while making the evaluation snapshot")
        pending.replace(snapshot)
    if sha256(snapshot) != digest:
        raise RuntimeError("The held evaluation snapshot differs from the reservation")
    config = SimpleNamespace(town=town, stage=stage, max_episode_steps=150 if stage == "straight" else 200,
                             train_goal_m=None, train_centering_scale=1., speed_penalty=0., camera_period=0.,
                             weather="ClearNoon", numeric_only=False, monitor=monitor)
    model = ProtectedPPO.load(snapshot, device=device)
    with server(port, town, "dx12", "Low", output) as (client, _):
        world = client.get_world()
        if held_green:
            for light in world.get_actors().filter("traffic.traffic_light*"):
                light.set_state(carla.TrafficLightState.Green)
                light.freeze(True)
        live_starts = cohorts(world.get_map())
        if key(route_identity(live_starts)) != key(plan["starts"]):
            raise RuntimeError("CARLA starts did not match the offline reservation")
        env = UrbanEnv(client, {}, config, output)
        if model.observation_space != env.observation_space:
            env.close()
            raise ValueError("Checkpoint does not use the Urban observation contract")
        try:
            modes = {camera: score(env, model, live_starts, output, camera, fixed=camera == "fixed")[0]
                     for camera in ("live", "fixed")}
        finally:
            env.close()
    categories = {side: archived_metrics(output, side, {camera: metrics[side] for camera, metrics in modes.items()})
                  for side in live_starts}
    gates = {side: (row["live"]["valid"] >= 24 and row["live"]["valid"] == row["live"]["attempts"]
                   and row["live"]["completion"] >= .75) for side, row in categories.items()}
    result = {"plan": plan, "categories": categories, "progression": gates,
              "passed": all(gates.values()), "checkpoint_unchanged": sha256(snapshot) == digest,
              "source_archive_unchanged": sha256(checkpoint) == digest, "checkpoint_snapshot": snapshot.name}
    write_atomic(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=TOWNS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--port", type=int, default=28480)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--development-plan", type=Path)
    parser.add_argument("--town")
    parser.add_argument("--held-green", action="store_true", help="Use the protected S-curve development signal setup")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.development_plan and (args.stage != "s_curve" or not args.town):
        parser.error("An S-curve development plan requires an explicit --town")
    if args.town and not args.development_plan:
        parser.error("A town override requires a frozen development plan")
    if args.held_green and not args.development_plan:
        parser.error("The all-green fixture is only defined for the protected development protocol")
    development = read(args.development_plan) if args.development_plan else None
    result = evaluate(args.checkpoint, args.stage, args.output / args.stage, args.port, args.device,
                      args.monitor, development, args.town, args.held_green)
    print({side: {camera: f"{row['goals']}/{row['valid']}" for camera, row in modes.items()}
           for side, modes in result["categories"].items()}, flush=True)


if __name__ == "__main__":
    main()
