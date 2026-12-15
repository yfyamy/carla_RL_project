"""Run Model B's gated, resumable CARLA study."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

from model_a.__main__ import checkpoint, digest, record, save_json
from model_a.evaluation import checkpoint_rank, evaluate, fixed_starts, gate
from model_a.policy import create_ppo

from .sim import open_sim


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def event(folder, name, **fields):
    record(folder / "events.jsonl", {"event": name, **fields})
    print(json.dumps({"event": name, **fields}, allow_nan=False), flush=True)


def score(env, model, folder, name, *, split="dev", fixed=False, stage="straights", starts=None):
    path = folder / f"{name}.json"
    if path.exists():
        return read(path)
    trace = folder / f"{name}.trace.jsonl"
    if trace.exists():
        trace.rename(trace.with_suffix(".interrupted"))
    starts = fixed_starts(env.catalog, split, stage) if starts is None else starts
    report = evaluate(env, model, starts, trace, fixed)
    counts = {label: dict(Counter(row["outcome"] for row in report["rows"] if applies(row["offset_m"])))
              for label, applies in (("centered", lambda x: x == 0), ("left", lambda x: x < 0),
                                     ("right", lambda x: x > 0))}
    report.update({"town": env.world.get_map().name, "split": split, "strata": counts})
    save_json(path, report)
    outcomes = Counter(row["outcome"] for row in report["rows"])
    event(folder, "evaluation", phase=name, seconds=report["seconds"],
          completion=outcomes["goal"] / len(report["rows"]), outcomes=dict(outcomes), strata=counts)
    return report


def passes(report):
    strata = report["strata"]
    return (gate(report["summary"], "straights") and strata["left"].get("goal", 0) >= 7
            and strata["right"].get("goal", 0) >= 7)


def new_model(env, seed, device):
    return create_ppo(env, SimpleNamespace(seed=seed, device=device, workers=1,
                                          learning_rate=5e-5, entropy=.0001, log_std=-2.8))


def supervise(args, state, output):
    from .dagger import collect_dagger, fit_supervised
    from .protocol import rgb_dependence_gate

    if state.get("qualification"):
        return
    if state.get("status") == "supervised_unqualified":
        return
    with open_sim(output, port=args.port, monitor=args.monitor) as (env, vector):
        for iteration in range(args.iterations + 1):
            if (output / "STOP").exists():
                state["status"] = "paused"
                save_json(output / "status.json", state)
                return
            previous = output / f"supervised_iter_{iteration - 1:03d}.zip"
            name = f"supervised_iter_{iteration:03d}"
            candidate = output / f"{name}.zip"
            if iteration < len(state["iterations"]):
                continue
            model = PPO.load(previous, env=vector, device=args.device) if iteration else new_model(vector, args.seed, args.device)
            shard = output / f"dagger_iter_{iteration:03d}.npz"
            if not shard.exists():
                phase = "teacher_bootstrap" if iteration == 0 else "dagger_collection"
                event(output, "phase", phase=phase, iteration=iteration)
                def collection_event(info):
                    event(output, "collection", phase=phase, steps=info["steps"], seconds=info["seconds"],
                          fps=info["decision_fps"], completion=info["completion_rate"],
                          outcomes=info["outcomes"], iteration=iteration)
                collect_dagger(env, model if iteration else None, output, iteration, args.seed,
                               routes_per_condition=24 if iteration == 0 else 20, on_progress=collection_event)
            if not candidate.exists():
                event(output, "phase", phase="supervised_fit", iteration=iteration)
                begin = perf_counter()
                # The first DAgger iteration steered outward on right-offset
                # development starts. Reflect training pairs in subsequent fits.
                fit = fit_supervised(model, sorted(output.glob("dagger_iter_*.npz")), args.seed,
                                     mirror_recovery=iteration >= 2)
                fit["seconds"] = perf_counter() - begin
                save_json(output / f"{name}.fit.json", fit)
                checkpoint(model, candidate)
            else:
                model = PPO.load(candidate, env=vector, device=args.device)
            first = score(env, model, output, f"{name}_dev")
            fixed = score(env, model, output, f"{name}_fixed", fixed=True)
            ablation = rgb_dependence_gate(first["rows"], fixed["rows"], min_action_delta=.02,
                                           min_responsive_fraction=.50)
            qualify = False
            if passes(first) and ablation["passed"]:
                second = score(env, model, output, f"{name}_confirmation")
                qualify = passes(second)
            rank = checkpoint_rank(first["summary"], "straights")
            result = {"iteration": iteration, "rank": list(rank), "checkpoint": candidate.name,
                      "rgb": first["summary"]["straight"], "fixed": fixed["summary"]["straight"],
                      "strata": first["strata"], "visual_dependence": ablation, "qualified": qualify}
            state["iterations"].append(result)
            if qualify or state.get("best") is None or rank > tuple(state["best"]["rank"]):
                state["best"] = result
                shutil.copyfile(candidate, output / "supervised_best.zip")
            shutil.copyfile(candidate, output / "current.zip")
            if qualify:
                state["qualification"] = {"iteration": iteration,
                                          "sha256": digest(output / "supervised_best.zip")}
            save_json(output / "status.json", state)
            if qualify:
                return
            peak = state["best"]["iteration"]
            if iteration >= 3 and iteration - peak >= 2:
                break
    state["status"] = "supervised_unqualified"
    save_json(output / "status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--teacher", type=Path, default=Path("model_b/runs/teacher_qualification/qualification.json"))
    parser.add_argument("--iterations", type=int, default=5, choices=range(1, 7))
    parser.add_argument("--port", type=int, default=28330)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--fixed-image", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = args.output or Path(f"model_b/runs/seed_{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        from .protocol import FRESH_TOWN, final_straight_starts, verify_final_reservation
        town = FRESH_TOWN if args.final else "Town03_Opt"
        with open_sim(output, port=args.port, town=town, monitor=args.monitor) as (env, vector):
            starts = None
            if args.final:
                reservation = read(Path("model_b/results/final_reservation.json"))
                verification = verify_final_reservation(env.catalog, reservation)
                if not verification["passed"]:
                    raise RuntimeError(f"Live map disagrees with the reserved final trials: {verification}")
                starts = final_straight_starts(env.catalog)
                save_json(output / "reservation_check.json", verification)
            model = PPO.load(args.evaluate, env=vector, device=args.device)
            score(env, model, output, "evaluation", split="test" if args.final else "dev",
                  fixed=args.fixed_image, starts=starts)
        return
    if not read(args.teacher).get("qualified"):
        raise RuntimeError("Teacher has not passed closed-loop qualification")
    path = output / "status.json"
    config = {"seed": args.seed, "iterations": args.iterations, "device": args.device,
              "teacher_sha256": digest(args.teacher)}
    state = read(path) if path.exists() else {"config": config, "iterations": []}
    if state["config"] != config:
        raise ValueError("Use the same study settings when resuming this output directory")
    if state.get("status") == "completed":
        return
    state.pop("error", None)
    state["pid"] = os.getpid()
    if state.get("status") != "supervised_unqualified":
        state["status"] = "running"
        save_json(path, state)
    try:
        supervise(args, state, output)
        if state["status"] == "paused":
            return
        if state.get("qualification"):
            from .finetune import fine_tune
            fine_tune(args, state, output)
            if state["status"] == "paused":
                return
        event(output, "study_end", phase=state["status"])
    except Exception as error:
        state["error"] = str(error)
        save_json(path, state)
        raise
    finally:
        state["pid"] = None
        save_json(path, state)


if __name__ == "__main__":
    sys.exit(main())
