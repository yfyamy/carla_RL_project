"""Score preselected A and B checkpoints on the reserved Town11 routes."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
import torch

from model_a.__main__ import digest, save_json
from .protocol import FRESH_TOWN, final_straight_starts, rgb_dependence_gate, verify_final_reservation
from .sim import open_sim
from .study import read, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("model_b/runs/seed_42"))
    parser.add_argument("--output", type=Path, default=Path("model_b/runs/final_town11"))
    parser.add_argument("--port", type=int, default=28370)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = read(args.study / "status.json")
    if state["status"] not in ("completed", "supervised_unqualified"):
        raise RuntimeError("The Model B study has not frozen its checkpoint")
    model_a_runs = [Path(f"model_a/runs/plateau_resume_s{seed}{'_retry' if seed == 45 else ''}")
                    for seed in (43, 44, 45)]
    model_a = max(model_a_runs, key=lambda run: tuple(read(run / "best.json")["rank"])) / "best.zip"
    checkpoints = {"a_pure_ppo": model_a, "b_supervised": args.study / "supervised_best.zip"}
    if (args.study / "ppo_best.zip").exists():
        checkpoints["b_ppo"] = args.study / "ppo_best.zip"
    args.output.mkdir(parents=True, exist_ok=True)
    reservation_path = Path("model_b/results/final_reservation.json")
    plan = {"reservation_sha256": digest(reservation_path), "qualified_model_b": bool(state.get("qualification")),
            "checkpoints": {name: {"path": str(path), "sha256": digest(path)} for name, path in checkpoints.items()}}
    plan_path = args.output / "frozen_plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise RuntimeError("Final evaluation plan differs from its frozen record")
    save_json(plan_path, plan)
    with open_sim(args.output, port=args.port, town=FRESH_TOWN) as (env, vector):
        verification = verify_final_reservation(env.catalog, read(reservation_path))
        save_json(args.output / "reservation_check.json", verification)
        if not verification["passed"]:
            raise RuntimeError(f"Live map disagrees with the reserved trials: {verification}")
        starts = final_straight_starts(env.catalog)
        result = {}
        for name, path in checkpoints.items():
            policy = PPO.load(path, env=vector, device="cpu")
            live = score(env, policy, args.output, f"{name}_live", split="test", starts=starts)
            fixed = score(env, policy, args.output, f"{name}_fixed", split="test", fixed=True, starts=starts)
            result[name] = {"live": live["summary"], "fixed": fixed["summary"],
                            "paired": rgb_dependence_gate(live["rows"], fixed["rows"],
                                                          min_action_delta=.02, min_responsive_fraction=.50)}
            save_json(args.output / "summary.json", {"plan": plan, "results": result})


if __name__ == "__main__":
    main()
