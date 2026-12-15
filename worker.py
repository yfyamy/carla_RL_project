"""Run the simulator client and PPO outside the GUI process."""

import argparse
import base64
import io
import json
import math
import os
import queue
import socket
import sys
import threading
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path


def emit(kind, **data):
    print(json.dumps({"kind": kind, **data}, allow_nan=False), flush=True)


class Controls:
    def __init__(self, stop_file=None, listen=True, report=emit):
        self.commands = queue.Queue()
        self.stop = threading.Event()
        self.paused = False
        self.report = report
        if listen:
            threading.Thread(target=self._listen, daemon=True).start()
        if stop_file is not None:
            threading.Thread(target=self._watch_stop, args=(stop_file,), daemon=True).start()

    def _watch_stop(self, path):
        while not self.stop.wait(.25):
            if path.exists():
                self.stop.set()
                return

    def _listen(self):
        for line in sys.stdin:
            try:
                command = json.loads(line)
            except ValueError:
                continue
            if not isinstance(command, dict) or not isinstance(command.get("kind"), str):
                continue
            if command["kind"] == "stop":
                self.stop.set()
                return
            self.commands.put(command)
        self.stop.set()

    def pending(self):
        while True:
            try:
                yield self.commands.get_nowait()
            except queue.Empty:
                return

    def wait_if_paused(self, resume_status="Training"):
        while True:
            for command in self.pending():
                if command["kind"] == "pause":
                    self.paused = True
                    self.report("status", text="Paused")
                if command["kind"] == "resume":
                    self.paused = False
                    self.report("status", text=resume_status)
            if not self.paused or self.stop.wait(0.1):
                return


def connect(config, controls, report=emit):
    import carla

    deadline = time.monotonic() + 90
    report("status", text="Connecting to CARLA")
    while not controls.stop.is_set() and time.monotonic() < deadline:
        try:
            with socket.create_connection((config["host"], config["port"]), timeout=0.4):
                pass
            client = carla.Client(config["host"], config["port"], 2)
            client.set_timeout(2)
            version = client.get_server_version()
            if not version.startswith("0.9.15"):
                raise ValueError(f"Expected CARLA 0.9.15, connected to {version}")
            client.set_timeout(30)
            report("maps", maps=sorted(client.get_available_maps()))
            return client
        except (OSError, RuntimeError):
            controls.stop.wait(0.5)
    if controls.stop.is_set():
        raise InterruptedError("Connection cancelled")
    raise RuntimeError("CARLA did not respond on the configured host and port.")


def monitored_training(config, managed):
    from run_status import RunStatus

    run = Path(config["run_dir"])
    if not managed:
        run.mkdir(parents=True, exist_ok=False)
    report = RunStatus(run, emit)
    controls = None
    try:
        report("status", text="Loading Python policy runtime")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import torch
        from training_session import evaluate_checkpoint, start_worker_server, train_session

        torch.set_num_threads(2 if config.get("backend") == "lightweight" else min(4, os.cpu_count() or 1))
        controls = Controls(run / "stop.request", listen=not managed, report=report)
        with ExitStack() as stack:
            if config.get("backend") == "lightweight":
                client = None
            elif config.get("launch_local"):
                client = start_worker_server(config, 0, controls, report, stack, run)
            else:
                client = connect(config, controls, report)
            operation = evaluate_checkpoint if config.get("evaluate_only") else train_session
            outcome = operation(config, controls, report, client)
        report("finished", state=outcome)
    except InterruptedError:
        report("finished", state="stopped")
    except Exception as error:
        report("error", text=f"{type(error).__name__}: {error}")
        report("finished", state="failed")
        raise
    finally:
        if controls is not None:
            controls.stop.set()


def live(env, config, controls):
    from PIL import Image
    from policy import load_policy
    from training_session import DISCRETE_ACTIONS, load_studio_policy, training_metadata

    mode = "Manual"
    policy = None
    policy_steps = 0
    keys = set()
    seed = config["seed"]
    goal = config["goal"]
    paused = False
    episode_done = False
    last_camera = -1
    last_publish = 0.0
    obs, info = env.reset(seed=seed)
    view = config.get("view", "Chase")
    if view != "Chase":
        env.unwrapped.set_camera_view(view)
    emit("status", text="Manual driving ready")

    def restart_trip():
        nonlocal obs, info, episode_done, paused, last_camera
        obs, info = env.reset(seed=seed)
        if view != "Chase":
            env.unwrapped.set_camera_view(view)
        episode_done = False
        paused = False
        last_camera = -1

    def enable_policy(path):
        nonlocal mode, checkpoint, policy, policy_steps
        if mode == "Policy" and path == checkpoint:
            return
        selected = training_metadata(path)
        current = config.get("training_policy")
        if selected is None and current is None:
            policy, policy_steps = load_policy(path)
        elif (selected is not None and current is not None
              and selected["algorithm"] == current["algorithm"]
              and selected["observation_source"] == current["observation_source"]):
            policy, policy_steps = load_studio_policy(path, selected, env)
        else:
            raise ValueError("Start Watch checkpoint from the selected checkpoint's run folder to use its observation source.")
        checkpoint = path
        mode = "Policy"

    checkpoint = config["checkpoint"]
    if config.get("auto_policy"):
        enable_policy(checkpoint)
    while not controls.stop.is_set():
        start = time.monotonic()
        for command in controls.pending():
            kind = command["kind"]
            if kind == "keys":
                keys = set(command["keys"])
            elif kind == "pause":
                paused = not paused
            elif kind == "camera":
                view = command["view"]
                env.unwrapped.set_camera_view(view)
            elif kind == "manual":
                mode = "Manual"
            elif kind == "policy":
                try:
                    enable_policy(command.get("checkpoint", checkpoint))
                except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as error:
                    emit("status", text=f"Checkpoint could not load: {error}")
                else:
                    if mode == "Policy" and episode_done:
                        restart_trip()
            elif kind == "reset":
                env.unwrapped.goal_distance = command.get("goal", goal)
                env.unwrapped.max_steps = command.get("max_steps", env.unwrapped.max_steps)
                seed = command.get("seed", seed)
                view = command.get("view", view)
                restart_trip()
        if not paused and not episode_done:
            if mode == "Policy":
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action = [int("right" in keys) - int("left" in keys),
                          int("up" in keys) - int("down" in keys)]
                if getattr(env.action_space, "n", None) is not None:
                    action = min(range(len(DISCRETE_ACTIONS)), key=lambda index:
                                 sum((a - b) ** 2 for a, b in zip(DISCRETE_ACTIONS[index], action)))
            obs, _, terminated, truncated, info = env.step(action)
            episode_done = terminated or truncated
        if start - last_publish >= 0.08:
            data = dict(info, mode=mode, paused=paused, policy_steps=policy_steps,
                        model=Path(checkpoint).name if mode == "Policy" else "")
            with env.unwrapped.camera_lock:
                frame = env.unwrapped.frame
            if frame is not None and frame[0] != last_camera:
                last_camera, width, height, pixels = frame
                image = Image.frombytes("RGB", (width, height), pixels, "raw", "BGRX")
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=72)
                data["image"] = base64.b64encode(buffer.getvalue()).decode("ascii")
            emit("telemetry", **data)
            last_publish = start
        controls.stop.wait(max(0.0, env.unwrapped.control_delta - (time.monotonic() - start)))


def evaluate(model, env, seed, episodes, controls):
    training_rng = env.np_random
    scores, successes = [], []
    try:
        for index in range(episodes):
            controls.wait_if_paused()
            if controls.stop.is_set():
                break
            observation, info = env.reset(seed=seed + index)
            done = False
            while not done and not controls.stop.is_set():
                controls.wait_if_paused()
                if controls.stop.is_set():
                    break
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            if done:
                scores.append(info["return"])
                successes.append(info["is_success"])
    finally:
        env.np_random = training_rng
    return scores, successes


def train(env, config, controls):
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from architecture import DEFAULT_LAYERS, validate_layers
    from policy import LayeredPolicy, read_checkpoint, save_checkpoint

    layers = validate_layers(config.get("layers", DEFAULT_LAYERS))
    resume_full_state = bool(config.get("resume_full_state", False))
    source_steps = 0
    if config["checkpoint"]:
        weights, source_steps, source_layers = read_checkpoint(config["checkpoint"])
        if layers != source_layers:
            raise ValueError("The PPO architecture must match the initialization checkpoint.")
    elif resume_full_state:
        raise ValueError("Full-state resume requires a checkpoint.")

    run = Path(config["run_dir"])
    run.mkdir(parents=True, exist_ok=resume_full_state)
    n_steps = config["rollout"]
    own_steps = math.ceil(config["steps"] / n_steps) * n_steps
    run_config = {**config, "layers": layers, "effective_steps": own_steps, "environment": "CARLA", "schema": 1}
    if resume_full_state:
        with (run / "resume_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "checkpoint": config["checkpoint"], "checkpoint_steps": source_steps,
                "target_steps": own_steps, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }) + "\n")
    else:
        (run / "run.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    monitor = Monitor(env, filename=str(run / "episodes"), info_keywords=("is_success",))
    if resume_full_state:
        model = PPO.load(config["checkpoint"], env=monitor, device="cpu")
        if model.n_steps != n_steps or model.batch_size != config["batch"]:
            raise ValueError("The resume checkpoint has different PPO rollout or batch settings.")
        if model.num_timesteps != source_steps:
            raise ValueError("The resume checkpoint timestep metadata is inconsistent.")
        emit("status", text=f"Resumed full PPO state at {source_steps:,} steps, including optimizer state")
    else:
        model = PPO(
            LayeredPolicy, monitor, learning_rate=config["learning_rate"], policy_kwargs={"layers": layers},
            n_steps=n_steps, batch_size=config["batch"], n_epochs=config["epochs"],
            gamma=config["gamma"], gae_lambda=config["gae_lambda"], ent_coef=config["entropy"],
            clip_range=config["clip"], seed=config["seed"], device="cpu",
        )
        if config["checkpoint"]:
            model.policy.load_state_dict(weights, strict=True)
            emit("status", text=f"Fine-tuning weights from {source_steps:,} source steps")

    class Progress(BaseCallback):
        def _on_step(self):
            controls.wait_if_paused()
            for entry in self.locals["infos"]:
                if "episode" in entry:
                    episode = entry["episode"]
                    emit("episode", steps=model.num_timesteps, reward=episode["r"],
                         length=episode["l"], success=entry["is_success"], reason=entry["reason"])
            if model.num_timesteps % 10 == 0:
                emit("progress", steps=model.num_timesteps, target=own_steps)
            return not controls.stop.is_set()

    callback = Progress()
    best = (-1, -float("inf"))
    if resume_full_state:
        history = run / "evaluation.jsonl"
        if history.is_file():
            for line in history.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                    best = max(best, (float(entry["success"]), float(entry["mean_reward"])))
                except (ValueError, KeyError, TypeError):
                    continue
    next_checkpoint = (model.num_timesteps // config["checkpoint_every"] + 1) * config["checkpoint_every"]
    next_eval = (model.num_timesteps // config["eval_every"] + 1) * config["eval_every"]
    emit("status", text="Training")
    emit("progress", steps=model.num_timesteps, target=own_steps)
    try:
        while model.num_timesteps < own_steps and not controls.stop.is_set():
            current = model.num_timesteps
            boundary = min(own_steps, next_checkpoint, next_eval)
            chunk = max(n_steps, math.ceil((boundary - current) / n_steps) * n_steps)
            model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
            if controls.stop.is_set():
                break
            if model.num_timesteps >= next_checkpoint:
                save_checkpoint(model, run / f"ppo_{model.num_timesteps:08d}.zip")
                next_checkpoint += ((model.num_timesteps - next_checkpoint) // config["checkpoint_every"] + 1) * config["checkpoint_every"]
            if model.num_timesteps >= next_eval or model.num_timesteps >= own_steps:
                emit("status", text="Evaluating on separate route seeds")
                scores, successes = evaluate(
                    model, env, config["seed"] + 100000, config["eval_episodes"], controls
                )
                if len(scores) == config["eval_episodes"]:
                    result = (float(np.mean(successes)), float(np.mean(scores)))
                    emit("evaluation", steps=model.num_timesteps, success=result[0], reward=result[1])
                    with (run / "evaluation.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"steps": model.num_timesteps, "success": result[0],
                                                 "mean_reward": result[1]}) + "\n")
                    if result > best:
                        best = result
                        save_checkpoint(model, run / "best.zip")
                model.set_env(model.get_env(), force_reset=True)
                next_eval = max(next_eval, model.num_timesteps + config["eval_every"])
                emit("status", text="Training")
    except InterruptedError:
        if not controls.stop.is_set():
            raise
    finally:
        save_checkpoint(model, run / "last.zip")
        emit("progress", steps=model.num_timesteps, target=own_steps)
        emit("saved", path=str(run / "last.zip"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("live", "train", "benchmark"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode == "train" and "algorithm" in config:
        monitored_training(config, args.managed)
        return
    env = None
    try:
        emit("status", text="Loading Python policy runtime")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import torch
        from carla_env import CarlaEnv

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        controls = Controls()
        if args.mode == "benchmark" and config.get("benchmark_suite") == "stress":
            from model_stress_test import run_stress_test

            run_stress_test(config, controls, emit)
            return
        if args.mode == "benchmark" and config.get("benchmark_suite") == "driving":
            from model_final_test import run_model_final_test

            run_model_final_test(config["checkpoint"], config["report"], config, controls, emit)
            return
        client = connect(config, controls)
        emit("status", text="Preparing CARLA world")
        if args.mode == "benchmark":
            from final_test import run_final_test

            run_final_test(client, config["checkpoint"], config["report"], controls.stop.is_set, emit)
            return
        if args.mode == "live" and config.get("checkpoint"):
            from training_session import make_driving_env, training_metadata

            metadata = training_metadata(config["checkpoint"])
            if metadata is not None:
                live_config = {**metadata, **config, "town": config["town"] or metadata["town"]}
                env = make_driving_env(client, live_config, config["port"], camera=True, cancel=controls.stop.is_set)
                live(env, dict(config, training_policy=metadata), controls)
                return
        env = CarlaEnv(
            client, town=config["town"], goal_distance=config["goal"],
            max_steps=config["max_steps"], camera=args.mode == "live",
            rewards=config.get("rewards"), cancel=controls.stop.is_set,
        )
        emit("status", text="Preparing route" if args.mode == "live" else "Preparing training run")
        if args.mode == "live":
            live(env, config, controls)
        else:
            train(env, config, controls)
    except InterruptedError:
        emit("status", text="Stopped")
    except Exception as error:
        emit("error", text=f"{type(error).__name__}: {error}")
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except RuntimeError as error:
                emit("status", text=f"CARLA cleanup timed out: {error}")


if __name__ == "__main__":
    main()
