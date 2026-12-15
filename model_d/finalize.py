"""Freeze the chosen Model D policy and score paired live/fixed Town06 starts."""

import argparse
from pathlib import Path
from time import perf_counter

from stable_baselines3 import PPO
import torch

from model_a.__main__ import digest, save_json
from .benchmark import FINAL_TOWN, RESERVATION, start_manifest
from .driving import paired, read, score
from .driving_env import driving_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("model_d/runs"))
    parser.add_argument("--port", type=int, default=28330)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    driver = args.runs / "driving"
    state = read(driver / "status.json")
    if state["status"] not in ("plateau", "budget"):
        raise RuntimeError("Final scoring requires a finished driving allocation")
    source = driver / "best.zip"
    plan = {"checkpoint_sha256": digest(source), "reservation_sha256": digest(RESERVATION),
            "development_rank": state["best_rank"], "development_step": state.get("best_step", 0),
            "source": str(source)}
    marker = args.runs / "final_plan.json"
    if marker.is_file() and read(marker) != plan:
        raise RuntimeError("Final evaluation already froze a different checkpoint or reservation")
    save_json(marker, plan)
    live_dir, fixed_dir = args.runs / "final_live", args.runs / "final_fixed"
    for folder in (live_dir, fixed_dir):
        folder.mkdir(exist_ok=True)
    started = perf_counter()
    with driving_session(live_dir, port=args.port, town=FINAL_TOWN, monitor=True) as (env, vector):
        if start_manifest(env.catalog) != read(RESERVATION)["starts"]:
            raise RuntimeError("Live CARLA map disagrees with the preregistered routes")
        model = PPO.load(source, env=vector, device=args.device)
        live = score(env, model, live_dir, "evaluation", split="test")
        env.preview = None
        fixed = score(env, model, fixed_dir, "evaluation", split="test", fixed=True)
    save_json(args.runs / "final_pair.json", {**plan, **paired(live, fixed),
                                           "evaluation_invocation_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
