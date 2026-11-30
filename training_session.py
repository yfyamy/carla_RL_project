"""Vectorized training, isolated CARLA workers and structured run telemetry."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from copy import deepcopy
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import pickle
import socket
import subprocess
import time
import zipfile

import gymnasium as gym
import numpy as np
from PIL import Image
from stable_baselines3 import DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch import nn

from architecture import validate_layers
from carla_env import CarlaEnv
from policy import LayeredPolicy, read_checkpoint, save_checkpoint


DISCRETE_ACTIONS = tuple(product((-.65, -.30, 0., .30, .65), (-.75, 0., .55)))
MODELS = {"PPO": PPO, "TD3": TD3, "SAC": SAC, "DQN": DQN}


class ScheduledDQN(DQN):
    """Keep exploration on the full-run schedule across checkpoint and evaluation chunks."""

    def __init__(self, *args, schedule_steps=0, **kwargs):
        self.schedule_steps = schedule_steps
        super().__init__(*args, **kwargs)

    def _update_current_progress_remaining(self, num_timesteps, total_timesteps):
        super()._update_current_progress_remaining(num_timesteps, self.schedule_steps or total_timesteps)


class DiscreteDriving(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(len(DISCRETE_ACTIONS))

    def action(self, action):
        return np.asarray(DISCRETE_ACTIONS[int(action)], dtype=np.float32)


class ParallelCarlaEnv(DummyVecEnv):
    """Advance independent CARLA clients concurrently, preserving SB3's result order."""

    def __init__(self, envs):
        super().__init__([lambda env=env: env for env in envs])
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs, thread_name_prefix="carla")

    def step_wait(self):
        def step(index):
            obs, reward, terminated, truncated, info = self.envs[index].step(self.actions[index])
            done = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                info["terminal_observation"] = obs
                obs, self.reset_infos[index] = self.envs[index].reset()
            return obs, reward, done, info

        for index, (obs, reward, done, info) in enumerate(self.pool.map(step, range(self.num_envs))):
            self.buf_rews[index], self.buf_dones[index], self.buf_infos[index] = reward, done, info
            self._save_obs(index, obs)
        return self._obs_from_buf(), self.buf_rews.copy(), self.buf_dones.copy(), deepcopy(self.buf_infos)

    def reset(self):
        def reset(index):
            options = {"options": self._options[index]} if self._options[index] else {}
            return self.envs[index].reset(seed=self._seeds[index], **options)

        for index, (obs, info) in enumerate(self.pool.map(reset, range(self.num_envs))):
            self.reset_infos[index] = info
            self._save_obs(index, obs)
        self._reset_seeds()
        self._reset_options()
        return self._obs_from_buf()

    def close(self):
        self.pool.shutdown(wait=True)


class TrainingView(gym.Wrapper):
    def __init__(self, env, worker):
        super().__init__(env)
        self.worker = worker
        self.last_image = None
        self.current = {}
        self.phase = "Training"

    def set_training_phase(self, phase):
        self.phase = phase

    def _sample(self, info):
        keys = ("map", "trip", "reason", "speed", "remaining", "progress", "length", "return", "is_success",
                "lane", "steer", "hazard", "pedestrian", "signal", "perception_ms")
        self.current = {key: info[key] for key in keys if key in info}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_image = None
        self._sample(info)
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self._sample(result[-1])
        result[-1]["phase"] = self.phase
        return result

    def training_view(self):
        row = dict(self.current, worker=self.worker)
        sensor = self.unwrapped
        with sensor.camera_lock:
            frame = sensor.frame
        if frame is not None and self.last_image != frame[0]:
            self.last_image, width, height, bgra = frame
            image = Image.frombytes("RGB", (width, height), bgra, "raw", "BGRX")
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=65)
            row["image"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        return row


def connect_worker(host, port):
    import carla

    return carla.Client(host, port, 2)


def make_env(config, index, run, inference=None, cancel=None, client=None):
    port = config["port"] + index * 10
    client = client or connect_worker(config["host"], port)
    client.set_timeout(90)
    env = make_driving_env(client, config, port, camera=config["visual"], preview_size=(424, 240),
                           inference=inference, cancel=cancel)
    try:
        client.set_timeout(25)
        wrapped = TrainingView(env, index + 1)
        return Monitor(wrapped, filename=str(run / f"worker_{index + 1:02d}"), info_keywords=("is_success", "phase"))
    except BaseException:
        with suppress(Exception):
            env.close()
        raise


def make_driving_env(client, config, port, *, camera, preview_size=(800, 450), cancel=None, inference=None):
    parameters = dict(town=config["town"], goal_distance=config["goal"], max_steps=config["max_steps"],
                      camera=camera, rewards=config["rewards"], preview_size=preview_size, cancel=cancel)
    if config["observation_source"] == "legacy":
        env = CarlaEnv(client, **parameters)
    else:
        from training_perception import PerceptionEnv

        env = PerceptionEnv(client, source=config["observation_source"], traffic=config["traffic"],
                            traffic_port=port + 3, inference=inference, **parameters)
    if config["algorithm"] == "DQN":
        env = DiscreteDriving(env)
    return env


def training_metadata(path):
    metadata = Path(path).parent / "run.json"
    if not metadata.is_file():
        return None
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("Checkpoint run.json must contain a JSON object.")
    return record if record.get("schema") == 2 else None


def load_studio_policy(path, metadata, env):
    # Rebuild the policy from the run's JSON and load tensor weights only.
    with zipfile.ZipFile(path) as archive:
        try:
            state = torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
        except (EOFError, IndexError, KeyError, pickle.UnpicklingError) as error:
            raise ValueError("Checkpoint policy weights could not be decoded.") from error
        if not isinstance(state, dict):
            raise ValueError("Checkpoint policy weights are not a state dictionary.")
        data = json.loads(archive.read("data"))
        steps = data.get("num_timesteps") if isinstance(data, dict) else None
        if type(steps) is not int or steps < 0:
            raise ValueError("Checkpoint timestep count must be a nonnegative integer.")
    config = dict(metadata, checkpoint="", buffer=max(metadata["batch"], 1),
                  rollout=max(metadata["rollout"], metadata["batch"], 2))
    model = create_model(config, env)
    model.policy.load_state_dict(state, strict=True)
    model.policy.set_training_mode(False)
    return model.policy, steps


def stop_server(server):
    if server.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(server.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=12)
    else:
        server.terminate()
    with suppress(subprocess.TimeoutExpired):
        server.wait(timeout=5)


def start_worker_server(config, index, controls, emit, stack, run):
    if controls.stop.is_set():
        raise InterruptedError("Training startup stopped")
    binary = Path(config["server"])
    shipping = binary.parent / "CarlaUE4" / "Binaries" / "Win64" / "CarlaUE4-Win64-Shipping.exe"
    if shipping.is_file():
        binary = shipping
    port = config["port"] + index * 10
    for candidate in range(port, port + 4):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", candidate))
    render = config["visual"] or config["observation_source"] == "dio54"
    arguments = [str(binary), f"/Game/Carla/Maps/{config['town']}", config["renderer"],
                 "-RenderOffScreen" if render else "-nullrhi",
                 "-quality-level=Low", "-nosound", f"-carla-port={port}",
                 f"-abslog={run / f'carla_worker_{index + 1:02d}.log'}"]
    server = subprocess.Popen(arguments, cwd=Path(config["server"]).parent, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stack.callback(stop_server, server)
    deadline = time.monotonic() + 120
    emit("status", text=f"Connecting to CARLA worker {index + 1} of {config['workers']}")
    while not controls.stop.is_set() and time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"CARLA worker {index + 1} exited with status {server.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.3):
                pass
            client = connect_worker("127.0.0.1", port)
            client.set_timeout(4)
            if client.get_world().get_snapshot().frame > 0:
                return client
        except (OSError, RuntimeError):
            pass
        controls.stop.wait(.2)
    if controls.stop.is_set():
        raise InterruptedError("Training startup stopped")
    raise TimeoutError(f"CARLA worker {index + 1} did not produce a world snapshot on port {port}")


def create_model(config, env):
    algorithm = config["algorithm"]
    layers = validate_layers(config["layers"])
    common = dict(env=env, learning_rate=config["learning_rate"], batch_size=config["batch"],
                  gamma=config["gamma"], seed=config["seed"], device="cpu")
    if algorithm == "PPO":
        model = PPO(LayeredPolicy, **common, policy_kwargs={"layers": layers}, n_steps=config["rollout"],
                    n_epochs=config["epochs"], gae_lambda=config["gae_lambda"], ent_coef=config["entropy"],
                    clip_range=config["clip"])
        if config["checkpoint"]:
            weights, _, source_layers = read_checkpoint(config["checkpoint"])
            if source_layers != layers:
                raise ValueError("Initialization checkpoint layers differ from the selected PPO architecture")
            model.policy.load_state_dict(weights, strict=True)
        return model

    width = [layer["units"] for layer in layers]
    activation = getattr(nn, layers[0]["activation"]) if layers else nn.ReLU
    options = dict(policy_kwargs={"net_arch": width, "activation_fn": activation},
                   buffer_size=config["buffer"], learning_starts=config["warmup_steps"],
                   train_freq=(4, "step"), gradient_steps=1)
    if algorithm == "TD3":
        options["action_noise"] = NormalActionNoise(np.zeros(2), .15 * np.ones(2))
    if algorithm == "DQN":
        return ScheduledDQN("MlpPolicy", **common, **options, schedule_steps=config.get("effective_steps", 0))
    return MODELS[algorithm]("MlpPolicy", **common, **options)


def evaluate(model, env, config, controls, publish):
    if controls.stop.is_set():
        return []
    env.env_method("set_training_phase", "Evaluation")
    env.seed(config["seed"] + 100000)
    observation = env.reset()
    # Use the same seed set for every evaluation, independent of completion order.
    target = config["eval_episodes"]
    # For more episodes than workers, evaluate in explicitly seeded batches below.
    results = []
    for offset in range(0, target, env.num_envs):
        active = set(range(min(env.num_envs, target - offset)))
        if offset:
            env.seed(config["seed"] + 100000 + offset)
            observation = env.reset()
        while active and not controls.stop.is_set():
            controls.wait_if_paused()
            if controls.stop.is_set():
                break
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, infos = env.step(action)
            for index in sorted(active):
                if not done[index]:
                    continue
                info = infos[index]
                results.append({"seed": config["seed"] + 100000 + offset + index,
                                "worker": index + 1, "reward": float(info["return"]), "length": info["episode"]["l"],
                                "success": info["is_success"], "reason": info["reason"], "progress": info["progress"],
                                "speed": info["speed"], "lane": info["lane"]})
                active.remove(index)
            publish("Evaluation")
        if controls.stop.is_set():
            break
    return results


def train_session(config, controls, emit, primary_client):
    run = Path(config["run_dir"])
    run.mkdir(parents=True, exist_ok=False)
    config = dict(config)
    if not config["town"]:
        config["town"] = primary_client.get_world().get_map().name.rsplit("/", 1)[-1]
    workers = config["workers"]
    quantum = workers * (config["rollout"] if config["algorithm"] == "PPO" else 4)
    target = math.ceil(config["steps"] / quantum) * quantum
    metadata = dict(config, environment="CARLA", schema=2, effective_steps=target,
                    action_layout=DISCRETE_ACTIONS if config["algorithm"] == "DQN" else ["steering", "acceleration"])
    (run / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with ExitStack() as stack:
        emit("status", text=f"Preparing {workers} training worker{'s' if workers != 1 else ''}")
        inference = None
        if config["observation_source"] == "dio54":
            from training_perception import Run54Inference

            inference = Run54Inference()
            stack.callback(inference.close)
        environments = []
        for index in range(workers):
            client = start_worker_server(config, index, controls, emit, stack, run) if index else primary_client
            if controls.stop.is_set():
                raise InterruptedError("Training startup stopped")
            emit("status", text=f"Preparing training worker {index + 1} of {workers}")
            try:
                worker_env = make_env(config, index, run, inference, controls.stop.is_set, client)
            except RuntimeError as error:
                port = config["port"] + index * 10
                raise RuntimeError(f"CARLA worker {index + 1} on port {port} failed to initialize: {error}") from error
            environments.append(worker_env)
            stack.callback(worker_env.close)
        env = ParallelCarlaEnv(environments)
        stack.callback(env.close)
        model = create_model(metadata, env)
        history = stack.enter_context((run / "training_metrics.jsonl").open("w", encoding="utf-8", buffering=1))
        evaluations = stack.enter_context((run / "evaluation.jsonl").open("w", encoding="utf-8", buffering=1))
        last_publish = 0.
        elapsed_start = time.monotonic()
        best = (-1., -math.inf)
        next_save, next_eval = config["checkpoint_every"], config["eval_every"]

        def record(kind, **fields):
            history.write(json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n")
            emit(kind, **fields)

        def publish(phase):
            nonlocal last_publish
            now = time.monotonic()
            if now - last_publish < (.125 if config["visual"] else .75):
                return
            last_publish = now
            rows = env.env_method("training_view")
            history.write(json.dumps({"kind": "workers", "phase": phase, "steps": model.num_timesteps,
                                      "rows": [{key: val for key, val in row.items() if key != "image"}
                                               for row in rows]}, allow_nan=False) + "\n")
            emit("workers", phase=phase, rows=rows)
            emit("progress", steps=model.num_timesteps, target=target)

        class Progress(BaseCallback):
            def _on_step(self):
                controls.wait_if_paused()
                for index, info in enumerate(self.locals["infos"], 1):
                    if "episode" in info:
                        episode = info["episode"]
                        record("episode", steps=model.num_timesteps, worker=index, reward=episode["r"],
                               length=episode["l"], success=info["is_success"], reason=info["reason"],
                               progress=info["progress"], speed=info["speed"], lane=info["lane"])
                publish("Training")
                return not controls.stop.is_set()

        callback = Progress()
        emit("status", text="Training")
        emit("progress", steps=0, target=target)
        try:
            while model.num_timesteps < target and not controls.stop.is_set():
                boundary = min(target, next_save, next_eval)
                # Keep the monitor updated even with a long checkpoint interval.
                chunk = min(quantum * 4, max(quantum, math.ceil((boundary - model.num_timesteps) / quantum) * quantum))
                model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
                if controls.stop.is_set():
                    break
                metrics = {key[6:]: float(value)
                           for key, value in model.logger.name_to_value.items()
                           if key.startswith("train/") and isinstance(value, (int, float, np.number)) and np.isfinite(value)}
                metrics["steps_per_second"] = model.num_timesteps / max(.001, time.monotonic() - elapsed_start)
                if hasattr(model, "replay_buffer"):
                    metrics["replay_size"] = model.replay_buffer.size() * workers
                if hasattr(model, "exploration_rate"):
                    metrics["exploration_rate"] = model.exploration_rate
                record("training_metrics", steps=model.num_timesteps, metrics=metrics)
                if model.num_timesteps >= next_save:
                    save_checkpoint(model, run / f"{config['algorithm'].lower()}_{model.num_timesteps:08d}.zip")
                    next_save = (model.num_timesteps // config["checkpoint_every"] + 1) * config["checkpoint_every"]
                if model.num_timesteps >= min(target, next_eval):
                    emit("status", text="Evaluating on fixed route seeds")
                    episodes = evaluate(model, env, config, controls, publish)
                    if len(episodes) == config["eval_episodes"]:
                        score = (float(np.mean([episode["success"] for episode in episodes])),
                                 float(np.mean([episode["reward"] for episode in episodes])))
                        detail = dict(steps=model.num_timesteps, success=score[0], reward=score[1], episodes=episodes)
                        evaluations.write(json.dumps(detail, allow_nan=False) + "\n")
                        record("evaluation", **detail)
                        if score > best:
                            best = score
                            save_checkpoint(model, run / "best.zip")
                    if controls.stop.is_set():
                        break
                    # An evaluation reset changes every active trip and observation.
                    env.env_method("set_training_phase", "Training")
                    model.set_env(env, force_reset=True)
                    env.seed(config["seed"] + model.num_timesteps)
                    next_eval = model.num_timesteps + config["eval_every"]
                    emit("status", text="Training")
        finally:
            save_checkpoint(model, run / "last.zip")
            emit("progress", steps=model.num_timesteps, target=target)
            emit("saved", path=str(run / "last.zip"))
