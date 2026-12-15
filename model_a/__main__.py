"""Train and score the standalone Model A PPO policy."""

import argparse
from collections import Counter
from concurrent.futures import wait
from contextlib import ExitStack
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter, process_time

import gymnasium
import numpy as np
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch
from training_session import ParallelCarlaEnv

from .environment import CameraDrivingEnv, InvalidCapture
from .evaluation import checkpoint_rank, evaluate, fixed_starts, gate
from .policy import actor_gradient_check, counts, create_ppo
from .recovery import SteeringWarmStart, collect
from .routes import build_catalog
from .runtime import server


def save_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def record(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def checkpoint(model, destination):
    temporary = destination.with_name(destination.stem + ".pending.zip")
    model.save(temporary)
    temporary.replace(destination)


def load_checkpoint(path, env, args):
    return PPO.load(path, env=env, device=args.device, n_steps=1024 // args.workers)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resource_metrics(device):
    # nvidia-smi reports the whole device, including CARLA and other desktop processes.
    metrics = {"learner_cpu_seconds_total": process_time()}
    if os.name == "nt":
        # PROCESS_MEMORY_COUNTERS uses two DWORDs followed by eight SIZE_T fields.
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                        *((name, ctypes.c_size_t) for name in ("peak", "working_set", "peak_paged",
                           "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile"))]
        values = Counters(size=ctypes.sizeof(Counters))
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = ctypes.c_void_p
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(process()), ctypes.byref(values), values.size):
            metrics.update(learner_working_set_bytes=values.working_set, learner_peak_working_set_bytes=values.peak)
    if device == "cuda":
        metrics["learner_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3.,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        gpu, used, available = (int(value.strip()) for value in result.stdout.splitlines()[0].split(","))
        metrics.update(gpu_util_pct_at_sample=gpu, gpu_used_mib_at_sample=used, gpu_total_mib=available)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return metrics


class RolloutLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.outcomes = Counter()
        self.rewards = []
        self.episodes = []
        self.rollout_started = self.rollout_ended = None

    def _on_rollout_start(self):
        self.rollout_started = perf_counter()

    def _on_rollout_end(self):
        self.rollout_ended = perf_counter()

    def _on_step(self):
        rewards = self.locals["rewards"]
        self.rewards.extend(map(float, rewards))
        for index, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"])):
            if done:
                self.outcomes[info["outcome"]] += 1
                row = {key: value for key, value in info.items() if key != "terminal_observation"}
                self.episodes.append({**row, "timestep": self.num_timesteps, "worker": index})
        return True


class TrainingWorkers(ParallelCarlaEnv):
    def _map_workers(self, function):
        indices = range(self.num_envs)
        if self.pool is None:
            return map(function, indices)
        futures = [self.pool.submit(function, index) for index in indices]
        wait(futures)
        # Drain all workers before a capture failure can trigger a reset and retry.
        return (future.result() for future in futures)


def vectors(model):
    vision = model.policy.features_extractor.vision
    return {name: parameter.detach().cpu().clone() for name, parameter in vision.named_parameters()} if vision else {}


def evaluation_run(raw, model, args, path, timestep, split="dev", fixed_image=False):
    report = evaluate(raw, model, fixed_starts(raw.catalog, split, args.stage),
                      path / f"trace_{split}_{timestep:08d}.jsonl", fixed_image)
    report.update(split=split, timestep=timestep, stage=args.stage, town=args.town, weather=args.weather)
    save_json(path / f"evaluation_{split}_{timestep:08d}.json", report)
    print(json.dumps({"evaluation": split, "step": timestep, "summary": report["summary"]}), flush=True)
    return report


def train(env, workers, args, output):
    model = load_checkpoint(args.resume, env, args) if args.resume else create_ppo(env, args)
    original = model.num_timesteps
    recovery = SteeringWarmStart(model, args.steering_demonstrations, args.seed) if args.recovery_training else None
    if recovery:
        report = recovery.fit()
        report["dataset_sha256"] = digest(args.steering_demonstrations)
        save_json(output / "steering_warm_start.json", report)
        checkpoint(model, output / "warm_start.zip")
        print(json.dumps({"steering_warm_start": report["after"], "before": report["before"]}), flush=True)
    vision_before = vectors(model)
    gradients = actor_gradient_check(model.policy)
    manifest = {"parameters": counts(model.policy), "actor_vision_gradient_norms": gradients,
                "source_timestep": original, "resume_sha256": digest(args.resume) if args.resume else None}
    save_json(output / "model.json", manifest)
    print(json.dumps(manifest), flush=True)
    start_time = perf_counter()
    train_seconds, training_ticks, committed = 0., 0, 0
    discarded_decisions, discarded_ticks, discarded_seconds = 0, 0, 0.
    rank, plateau_reference, gate_streak, max_gate_streak, stale = None, None, 0, 0, 0
    reason = "budget"

    # When a run resumes from its recorded best checkpoint, carry that exact
    # development result into checkpoint selection and plateau detection.
    # This keeps the source policy eligible as best if continued updates regress.
    if recovery:
        report = evaluation_run(workers[0], model, args, output, original)
        summary = report["summary"]
        if all(row["valid"] == row["attempts"] for row in summary.values()):
            rank = plateau_reference = checkpoint_rank(summary, args.stage)
            checkpoint(model, output / "best.zip")
            save_json(output / "best.json", {"timestep": original, "sha256": digest(output / "best.zip"),
                                             "rank": rank, "summary": summary})
    elif args.resume:
        source_best_path = Path(args.resume).with_name("best.json")
        source_config_path = source_best_path.with_name("config.json")
        if source_best_path.is_file() and source_config_path.is_file():
            source_best = json.loads(source_best_path.read_text(encoding="utf-8"))
            source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
            source_summary = source_best.get("summary", {})
            evaluation_keys = ("town", "weather", "stage", "goal_m", "max_episode_steps",
                               "renderer", "quality", "camera_period", "numeric_only")
            if (source_best.get("sha256") == digest(args.resume)
                    and source_best.get("timestep") == original
                    and all(source_config.get(key) == getattr(args, key) for key in evaluation_keys)
                    and source_summary
                    and all(row["valid"] == row["attempts"] for row in source_summary.values())):
                rank = checkpoint_rank(source_summary, args.stage)
                plateau_reference = rank
                gate_streak = int(gate(source_summary, args.stage))
                shutil.copyfile(args.resume, output / "best.zip")
                save_json(output / "best.json", {**source_best, "rank": rank,
                                                  "source_checkpoint": str(args.resume)})
                print(json.dumps({"development_baseline": source_summary,
                                  "source_checkpoint": str(args.resume),
                                  "source_sha256": digest(args.resume)}), flush=True)

    for run_steps in range(1024, args.steps + 1, 1024):
        if recovery:
            for worker in workers:
                worker.recovery_steps = run_steps - 1024
        for attempt in range(args.capture_retries + 1):
            before = sum(worker.tick_count for worker in workers)
            decisions_before = sum(worker.decision_count for worker in workers)
            time = perf_counter()
            callback = RolloutLog()
            try:
                model.learn(1024, callback=callback, reset_num_timesteps=False)
            except InvalidCapture as error:
                # No policy or optimizer step occurs until a complete rollout has been collected.
                used_steps = sum(worker.decision_count for worker in workers) - decisions_before
                used_ticks = sum(worker.tick_count for worker in workers) - before
                used_seconds = perf_counter() - time
                discarded_decisions += used_steps
                discarded_ticks += used_ticks
                discarded_seconds += used_seconds
                record(output / "discarded_rollouts.jsonl", {"after_timestep": original + committed,
                       "seconds": used_seconds, "physics_ticks": used_ticks, "valid_decisions_discarded": used_steps,
                       "error": str(error), "attempt": attempt + 1})
                print(f"Discarded rollout after {original + committed} because {error}", flush=True)
                if attempt == args.capture_retries:
                    raise
                model.num_timesteps = original + committed
                model._last_obs = None
            else:
                break
        anchor = recovery.anchor(run_steps) if recovery else None
        finished = perf_counter()
        duration = finished - time
        train_seconds += duration
        ticks = sum(worker.tick_count for worker in workers) - before
        training_ticks += ticks
        if model.num_timesteps != original + run_steps:
            raise RuntimeError(f"Expected timestep {original + run_steps}, got {model.num_timesteps}")
        committed = run_steps
        for episode in callback.episodes:
            record(output / "training_episodes.jsonl", episode)
        train_metrics = {key: float(value) for key, value in model.logger.name_to_value.items()
                         if key.startswith("train/") and isinstance(value, (float, int, np.number))
                         and np.isfinite(value)}
        metrics = {"timestep": model.num_timesteps, "run_steps": run_steps, "seconds": duration,
                   "transitions_per_second": 1024 / duration, "physics_ticks": ticks,
                   "rollout_seconds": callback.rollout_ended - callback.rollout_started,
                   "after_rollout_seconds": finished - callback.rollout_ended,
                   "total_training_ticks": training_ticks, "mean_step_reward": float(np.mean(callback.rewards)),
                   "outcomes": dict(callback.outcomes), "elapsed_seconds": perf_counter() - start_time,
                   "ppo": train_metrics}
        if anchor is not None:
            metrics["steering_anchor"] = anchor
        if run_steps == 1024 or run_steps % 8192 == 0 or run_steps == args.steps:
            metrics["resources"] = resource_metrics(args.device)
        record(output / "training_metrics.jsonl", metrics)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if run_steps == 1024:
            delta = {name: torch.linalg.vector_norm(value - vision_before[name]).item()
                     for name, value in vectors(model).items()}
            if not all(np.isfinite(value) and value > 0. for value in delta.values()):
                raise RuntimeError(f"Vision parameters failed to update: {delta}")
            save_json(output / "optimizer_verification.json", {"timestep": model.num_timesteps,
                                                               "per_tensor_vision_delta_l2": delta})
        is_evaluation = args.eval_every and (run_steps % args.eval_every == 0 or run_steps == args.steps)
        if run_steps == 1024 or run_steps % 8192 == 0 or run_steps == args.steps or is_evaluation:
            checkpoint(model, output / "last.zip")
            if run_steps % 8192 == 0:
                shutil.copyfile(output / "last.zip", output / f"step_{model.num_timesteps:08d}.zip")
        if is_evaluation:
            report = evaluation_run(workers[0], model, args, output, model.num_timesteps)
            # The simulator stepped through an independent evaluation. Begin a new training episode.
            model._last_obs = None
            summary = report["summary"]
            complete = all(row["valid"] == row["attempts"] for row in summary.values())
            score = checkpoint_rank(summary, args.stage)
            if complete and (rank is None or score > rank):
                checkpoint(model, output / "best.zip")
                save_json(output / "best.json", {"timestep": model.num_timesteps,
                                                 "sha256": digest(output / "best.zip"), "rank": score,
                                                 "summary": summary})
                rank = score
            if complete:
                if (plateau_reference is None or score[:4] > plateau_reference[:4]
                    or (score[:4] == plateau_reference[:4] and score[4] >= plateau_reference[4] + .05)):
                    plateau_reference, stale = score, 0
                else:
                    stale += 1
            gate_streak = gate_streak + 1 if gate(summary, args.stage) else 0
            max_gate_streak = max(max_gate_streak, gate_streak)
            record(output / "stopping_checks.jsonl", {"timestep": model.num_timesteps,
                   "rank": score, "complete": complete, "plateau_stale": stale,
                   "gate_streak": gate_streak})
            if not recovery and run_steps >= args.min_steps and gate_streak >= 2:
                reason = "development_gate_met_twice"
                break
            if run_steps >= args.min_steps and args.patience and stale >= args.patience:
                reason = "development_plateau"
                break
        if (output / "STOP").exists():
            checkpoint(model, output / "last.zip")
            reason = "stop_requested"
            break

    last = output / "last.zip"
    restored = load_checkpoint(last, env, args)
    # Compare deterministic predictions over frames captured in the actual training environment.
    sample = workers[0]._observe()
    if restored.num_timesteps != model.num_timesteps or not np.array_equal(
            restored.predict(sample, deterministic=True)[0], model.predict(sample, deterministic=True)[0]):
        raise RuntimeError("Reloaded checkpoint failed timestep or deterministic action parity")
    report = {"state": "completed", "reason": reason, "steps": committed, "timestep": model.num_timesteps,
              "training_seconds": train_seconds, "total_seconds": perf_counter() - start_time,
              "training_physics_ticks": training_ticks, "steps_per_second": committed / train_seconds,
              "discarded_valid_decisions": discarded_decisions, "discarded_physics_ticks": discarded_ticks,
              "discarded_seconds": discarded_seconds, "effective_steps_per_second": committed / (train_seconds + discarded_seconds),
              "gate_streak": gate_streak, "max_gate_streak": max_gate_streak,
              "gate_passed_twice": max_gate_streak >= 2,
              "last_sha256": digest(last), "checkpoint_reload_parity": True,
              "worker_timings_all_phases": [worker.timing for worker in workers]}
    save_json(output / "summary.json", report)
    print(json.dumps(report), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate", "collect-recovery"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--town", default="Town03_Opt")
    parser.add_argument("--goal-m", default=44., type=float)
    parser.add_argument("--train-goal-m", type=float, help="Shorter completion distance for training episodes only")
    parser.add_argument("--train-centering-scale", type=float, default=1.,
                        help="Multiply lane, edge, and heading penalties in training only")
    parser.add_argument("--steering-demonstrations", type=Path,
                        help="Enable the recovery curriculum and warm start from this training-only dataset")
    parser.add_argument("--stage", choices=("straights", "curves"), default="straights")
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--port", type=int, default=28200)
    parser.add_argument("--renderer", default="dx12", choices=("dx11", "dx12"))
    parser.add_argument("--quality", default="Epic", choices=("Epic", "Low"))
    parser.add_argument("--camera-period", default=0., type=float, choices=(0., .2))
    parser.add_argument("--capture-retries", default=2, type=int, choices=(0, 1, 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--min-steps", type=int, default=32768)
    parser.add_argument("--eval-every", type=int, default=8192)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-episode-steps", type=int, default=125)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--log-std", type=float, default=-1.2)
    parser.add_argument("--speed-penalty", type=float, default=0.)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--fixed-image", action="store_true")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    args.recovery_training = args.steering_demonstrations is not None
    if args.recovery_training and (args.mode != "train" or args.numeric_only or args.stage != "straights"
                                   or args.train_goal_m is not None or args.goal_m != 44.):
        parser.error("Recovery supervision requires 44 m RGB straight training with mixed training goals")
    if args.recovery_training and not args.steering_demonstrations.is_file():
        parser.error("Steering demonstration dataset is missing")
    if args.mode == "collect-recovery" and (args.numeric_only or args.workers != 1
                                            or args.stage != "straights" or args.goal_m != 44.):
        parser.error("Recovery demonstrations require one RGB worker on 44 m straights")
    if args.steps <= 0 or args.steps % 1024 or args.eval_every < 0 or args.eval_every % 1024:
        parser.error("Training and evaluation intervals must be multiples of 1,024 transitions")
    if args.train_goal_m is not None and (args.mode != "train" or args.stage != "straights"
                                        or not 3. < args.train_goal_m < args.goal_m):
        parser.error("--train-goal-m must be above 3 m and below the evaluation goal for straight-road training")
    if not np.isfinite(args.train_centering_scale) or args.train_centering_scale <= 0:
        parser.error("--train-centering-scale must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("This PyTorch runtime has no usable CUDA device")
    if args.mode == "evaluate" and (not args.resume or args.workers != 1):
        parser.error("Evaluation requires --resume and one worker")
    if args.fixed_image and (args.numeric_only or args.mode != "evaluate"):
        parser.error("Fixed images can only be used to evaluate the RGB policy")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "config.json", {**{key: str(value) if isinstance(value, Path) else value
                                        for key, value in vars(args).items()}, "python": platform.python_version(),
                                      "torch": str(torch.__version__), "sb3": stable_baselines3.__version__,
                                      "gymnasium": gymnasium.__version__, "launcher_pid": os.getpid(),
                                      "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                                        ("__main__.py", "environment.py", "evaluation.py",
                                                         "routes.py", "runtime.py", "policy.py", "recovery.py")}})
    workers = []
    try:
        with ExitStack() as stack:
            servers = [stack.enter_context(server(args.port + 10 * index, args.town, args.renderer, args.quality, folder))
                       for index in range(args.workers)]
            road_map = servers[0][0].get_world().get_map()
            catalog = build_catalog(road_map, goal_distance_m=args.goal_m)
            save_json(folder / "routes.json", {split: {kind: [route.metadata() for route in routes]
                                                      for kind, routes in categories.items()}
                                               for split, categories in catalog.items()})
            for client, _ in servers:
                worker = CameraDrivingEnv(client, catalog, args)
                workers.append(worker)
                stack.callback(worker.close)
            env = TrainingWorkers(workers)
            stack.callback(env.close)
            if args.mode == "train":
                train(env, workers, args, folder)
            elif args.mode == "collect-recovery":
                result = collect(workers[0], folder, args.seed)
                save_json(folder / "summary.json", {"state": "completed", **result})
            else:
                model = load_checkpoint(args.resume, env, args)
                result = evaluation_run(workers[0], model, args, folder, model.num_timesteps,
                                        args.split, args.fixed_image)
                save_json(folder / "summary.json", {**result, "state": "completed",
                                                   "checkpoint_sha256": digest(args.resume),
                                                   "parameters": counts(model.policy)})
    except BaseException as error:
        save_json(folder / "failure.json", {"type": type(error).__name__, "error": str(error),
                                            "physics_ticks_all_phases": sum(w.tick_count for w in workers),
                                            "decisions_all_phases": sum(w.decision_count for w in workers)})
        raise


if __name__ == "__main__":
    main()
