"""Vectorized training, isolated CARLA workers and structured run telemetry."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from copy import deepcopy
import io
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

from architecture import training_checkpoint_layers, validate_layers
from driving_contract import DISCRETE_ACTIONS
from policy import LayeredPolicy, read_checkpoint, save_checkpoint
from run_status import write_json
from server_launch import launch_server, server_executable, server_exit_message
from training_options import EARLY_STOP_ALGORITHMS, Plateau, difficulty_settings, difficulty_summary, stop_settings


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
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs, thread_name_prefix="carla") if self.num_envs > 1 else None

    def _map_workers(self, function):
        indices = range(self.num_envs)
        return self.pool.map(function, indices) if self.pool is not None else map(function, indices)

    def step_wait(self):
        def step(index):
            obs, reward, terminated, truncated, info = self.envs[index].step(self.actions[index])
            done = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                info["terminal_observation"] = obs
                obs, self.reset_infos[index] = self.envs[index].reset()
            return obs, reward, done, info

        for index, (obs, reward, done, info) in enumerate(self._map_workers(step)):
            self.buf_rews[index], self.buf_dones[index], self.buf_infos[index] = reward, done, info
            self._save_obs(index, obs)
        return self._obs_from_buf(), self.buf_rews.copy(), self.buf_dones.copy(), deepcopy(self.buf_infos)

    def reset(self):
        def reset(index):
            options = {"options": self._options[index]} if self._options[index] else {}
            return self.envs[index].reset(seed=self._seeds[index], **options)

        for index, (obs, info) in enumerate(self._map_workers(reset)):
            self.reset_infos[index] = info
            self._save_obs(index, obs)
        self._reset_seeds()
        self._reset_options()
        return self._obs_from_buf()

    def close(self):
        if self.pool is not None:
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
                "lane", "steer", "hazard", "pedestrian", "signal", "perception_ms",
                "vehicles", "pedestrians", "red_light_violations")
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


def reconnect_after_map_load(world, host, port):
    client = connect_worker(host, port)
    client.set_timeout(5)
    try:
        client.get_world()
    except RuntimeError as error:
        if "timeout" not in str(error).lower().replace("-", ""):
            raise
        # A fresh CARLA 0.9.15 client waits for a stream frame in asynchronous mode.
        # Prime the new stream with an explicit tick if the map reload left it silent.
        original = world.get_settings()
        bootstrap = world.get_settings()
        bootstrap.synchronous_mode = True
        bootstrap.fixed_delta_seconds = .05
        world.apply_settings(bootstrap)
        try:
            client = connect_worker(host, port)
            client.set_timeout(10)
            client.get_world().tick(10)
        finally:
            world.apply_settings(original)
    client.set_timeout(90)
    return client


def make_env(config, index, run, inference=None, cancel=None, client=None):
    port = config["port"] + index * 10
    client = client or connect_worker(config["host"], port)
    client.set_timeout(90)
    env = make_driving_env(client, config, port, camera=config["visual"], preview_size=(424, 240),
                           inference=inference, cancel=cancel)
    try:
        env.unwrapped.client.set_timeout(25)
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
        from carla_env import CarlaEnv

        env = CarlaEnv(client, **parameters)
    else:
        from training_perception import PerceptionEnv

        difficulty = config.get("difficulty") or {}
        if config["town"] and (config["traffic"] or difficulty.get("pedestrians")):
            town = config["town"].rsplit("/", 1)[-1]
            if client.get_world().get_map().name.rsplit("/", 1)[-1] != town:
                world = client.load_world(town)
                # A preconnected client can retain the previous map's navigation mesh.
                client = reconnect_after_map_load(world, config["host"], port)
        env = PerceptionEnv(client, source=config["observation_source"], traffic=config["traffic"],
                            traffic_port=port + 3, inference=inference, difficulty=config.get("difficulty"),
                            fast_oracle=config.get("fast_oracle", False) and not camera,
                            traffic_blueprint_ids=config.get("traffic_blueprint_ids"),
                            minimum_pedestrian_spawn_attempts=config.get("minimum_pedestrian_spawn_attempts", 0),
                            dio_traffic_guard=config.get("dio_traffic_guard", False), **parameters)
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


def read_studio_policy_state(path):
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
    return state, steps


def load_studio_policy(path, metadata, env):
    # Rebuild the policy from the run's JSON and load tensor weights only.
    state, steps = read_studio_policy_state(path)
    config = dict(metadata, checkpoint="", sac_actor_anchor=0., td3_actor_anchor=0., buffer=max(metadata["batch"], 1),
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


def start_worker_server(config, index, controls, emit, stack, run, *, render_quality=None):
    if controls.stop.is_set():
        raise InterruptedError("Training startup stopped")
    folder = Path(config["server"]).parent
    binary = server_executable(folder)
    port = config["port"] + index * 10
    for candidate in range(port, port + 4):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", candidate))
    quality = render_quality or ("Epic" if config["observation_source"] == "dio54" else "Low")
    arguments = [str(binary), f"/Game/Carla/Maps/{config['town']}", config["renderer"],
                 f"-quality-level={quality}", f"-carla-port={port}",
                 f"-abslog={run / f'carla_worker_{index + 1:02d}.log'}"]
    server = launch_server(arguments, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stack.callback(stop_server, server)
    deadline = time.monotonic() + 120
    emit("status", text=f"Connecting to CARLA worker {index + 1} of {config['workers']}")
    while not controls.stop.is_set() and time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(server_exit_message(f"CARLA worker {index + 1}", server.returncode))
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
            weights, _, source_layers = read_checkpoint(config["checkpoint"], env.observation_space.shape[0])
            if source_layers != layers:
                raise ValueError("Initialization checkpoint layers differ from the selected PPO architecture")
            model.policy.load_state_dict(weights, strict=True)
        return model

    width = [layer["units"] for layer in layers]
    activation = getattr(nn, layers[0]["activation"]) if layers else nn.ReLU
    options = dict(policy_kwargs={"net_arch": width, "activation_fn": activation},
                   buffer_size=config["buffer"], learning_starts=config["warmup_steps"],
                   train_freq=(4, "step"), gradient_steps=1)
    anchor = config.get(f"{algorithm.lower()}_actor_anchor", 0.) if algorithm in {"SAC", "TD3"} else 0.
    if algorithm == "TD3":
        noise = np.array([.055, .09]) if anchor else .15 * np.ones(2)
        options["action_noise"] = NormalActionNoise(np.zeros(2), noise)
    elif algorithm == "SAC" and config.get("backend") == "lightweight":
        options["ent_coef"] = "auto_0.1"
    if algorithm == "DQN":
        schedule_steps = config.get("effective_steps") or 0
        if config.get("stop_mode") == "plateau":
            # SB3 uses the first 10% of this horizon to anneal exploration.
            # An unbounded run still needs a stable horizon across learn() calls.
            schedule_steps = 10 * max(config["eval_every"], config["warmup_steps"])
        if config.get("stop_mode", "budget") != "budget" and config["checkpoint"]:
            options["exploration_initial_eps"] = .12
        model = ScheduledDQN("MlpPolicy", **common, **options, schedule_steps=schedule_steps)
    elif anchor:
        from sac_warm_start import AnchoredSAC, AnchoredTD3

        if algorithm == "SAC":
            options["ent_coef"] = "auto_0.05"
        model_class = AnchoredSAC if algorithm == "SAC" else AnchoredTD3
        model = model_class("MlpPolicy", **common, **options, actor_anchor=anchor)
    else:
        model = MODELS[algorithm]("MlpPolicy", **common, **options)
    if config["checkpoint"]:
        source_layers = training_checkpoint_layers(config["checkpoint"], algorithm, env.observation_space.shape[0])
        if source_layers != layers:
            raise ValueError("Initialization checkpoint layers differ from the selected architecture")
        weights, _ = read_studio_policy_state(config["checkpoint"])
        model.policy.load_state_dict(weights, strict=True)
        if anchor:
            model.anchor_loaded_actor()
    return model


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
            controls.wait_if_paused("Evaluating on fixed route seeds")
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
                if "red_light_violations" in info:
                    results[-1].update(red_light_violations=info["red_light_violations"],
                                       vehicles=info["vehicles"], pedestrians=info["pedestrians"])
                active.remove(index)
            publish("Evaluation")
        if controls.stop.is_set():
            break
    return results


def carla_training_env(config, controls, emit, primary_client, run, stack, metadata):
    workers = config["workers"]
    emit("status", text=f"Preparing {workers} training worker{'s' if workers != 1 else ''}")
    inference = None
    if config["observation_source"] == "dio54":
        from training_perception import Run54Inference

        inference = Run54Inference()
        stack.callback(inference.close)
        metadata["perception_backend"] = inference.backend
        write_json(run / "run.json", metadata)
        if inference.fallback_reason:
            emit("status", text=f"Using CPU for DIO-54 inference because DirectML could not start. {inference.fallback_reason}")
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
    return env


def evaluation_result(episodes, steps):
    outcomes = {}
    for episode in episodes:
        reason = episode["reason"]
        outcomes[reason] = outcomes.get(reason, 0) + 1
    return dict(steps=steps, success=float(np.mean([episode["success"] for episode in episodes])),
                reward=float(np.mean([episode["reward"] for episode in episodes])),
                outcomes=outcomes, episodes=episodes)


def evaluate_checkpoint(config, controls, emit, client):
    run = Path(config["run_dir"])
    config = dict(config)
    if not config["town"]:
        config["town"] = client.get_world().get_map().name.rsplit("/", 1)[-1]
    difficulty = difficulty_settings(config.get("difficulty", {}))
    metadata = {**config, "environment": "CARLA", "operation": "evaluation", "difficulty": difficulty,
                "difficulty_preset": difficulty_summary(config["traffic"], difficulty)}
    write_json(run / "run.json", metadata)
    with ExitStack() as stack:
        env = carla_training_env(config, controls, emit, client, run, stack, metadata)
        if config["algorithm"] == "PPO":
            weights, steps, layers = read_checkpoint(config["checkpoint"], env.observation_space.shape[0])
            policy = LayeredPolicy(env.observation_space, env.action_space, lambda _: 0., layers=layers)
            policy.load_state_dict(weights, strict=True)
        else:
            policy, steps = load_studio_policy(config["checkpoint"], config, env)
        emit("status", text="Evaluating on fixed route seeds")
        emit("progress", steps=steps, target=None)
        last_progress = 0.

        def progress(_):
            nonlocal last_progress
            now = time.monotonic()
            if now - last_progress >= .75:
                emit("progress", steps=steps, target=None)
                last_progress = now

        episodes = evaluate(policy, env, config, controls, progress)
        if controls.stop.is_set():
            return "stopped"
        report = dict(environment="CARLA", checkpoint=config["checkpoint"], town=config["town"],
                      traffic=config["traffic"], difficulty=difficulty,
                      **evaluation_result(episodes, steps))
        write_json(run / "evaluation_report.json", report)
        emit("evaluation", **report)
        return "completed"


def train_session(config, controls, emit, primary_client):
    run = Path(config["run_dir"])
    config = dict(config)
    lightweight = config.get("backend") == "lightweight"
    if not lightweight and not config["town"]:
        config["town"] = primary_client.get_world().get_map().name.rsplit("/", 1)[-1]
    workers = config["vector_envs"] if lightweight else config["workers"]
    quantum = workers * (config["rollout"] if config["algorithm"] == "PPO" else 4)
    mode = config.get("stop_mode", "budget")
    if mode != "budget" and config["algorithm"] not in EARLY_STOP_ALGORITHMS:
        raise ValueError("This algorithm does not support evaluation-based stopping.")
    settings = stop_settings(mode, config.get("early_stop", {}))
    plateau = Plateau(settings) if settings else None
    target = None if mode == "plateau" else math.ceil(config["steps"] / quantum) * quantum
    metadata = dict(config, environment="Lightweight" if lightweight else "CARLA", schema=2, effective_steps=target,
                    stop_mode=mode, early_stop=settings,
                    evaluation_seed_base=config["seed"] + 100000,
                    action_layout=DISCRETE_ACTIONS if config["algorithm"] == "DQN" else ["steering", "acceleration"])
    if not lightweight:
        metadata["difficulty"] = difficulty_settings(config.get("difficulty", {}))
        metadata["difficulty_preset"] = difficulty_summary(config.get("traffic", 0), metadata["difficulty"])
    if lightweight and not config["checkpoint"]:
        metadata["actor_initialization"] = "lane_controller"
    write_json(run / "run.json", metadata)
    emit("configured", algorithm=config["algorithm"], workers=config["workers"], stop_mode=mode,
         vector_envs=workers if lightweight else None, environment=metadata["environment"],
         eval_every=config["eval_every"], eval_episodes=config["eval_episodes"],
         config_path=str(run / "run.json"))
    emit("progress", steps=0, target=target)

    with ExitStack() as stack:
        if lightweight:
            from lightweight_env import LightweightDriving

            env = LightweightDriving(workers, config)
            eval_env = LightweightDriving(min(config["eval_episodes"], 32), config)
        else:
            env = eval_env = carla_training_env(config, controls, emit, primary_client, run, stack, metadata)
        model = create_model(metadata, env)
        if lightweight and not config["checkpoint"]:
            from lightweight_env import initialize_actor

            emit("status", text="Initializing lane-following exploration")
            initialize_actor(model, config)
        history = stack.enter_context((run / "training_metrics.jsonl").open("w", encoding="utf-8", buffering=1))
        evaluations = stack.enter_context((run / "evaluation.jsonl").open("w", encoding="utf-8", buffering=1))
        last_publish = 0.
        elapsed_start = time.monotonic()
        best = (-1., -math.inf)
        next_save, next_eval = config["checkpoint_every"], config["eval_every"]
        completed_episodes = 0
        completed_successes = 0
        reported_episodes = 0
        interval_reward = 0.

        def record(kind, **fields):
            history.write(json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n")
            emit(kind, **fields)

        def report_episode_summary():
            nonlocal reported_episodes, interval_reward
            count = completed_episodes - reported_episodes
            if count:
                record("training_summary", steps=model.num_timesteps, episodes=completed_episodes,
                       successes=completed_successes, mean_reward=interval_reward / count)
                interval_reward = 0.
                reported_episodes = completed_episodes

        def publish(phase):
            nonlocal last_publish
            now = time.monotonic()
            if now - last_publish < (.125 if config["visual"] else .75):
                return
            last_publish = now
            rows = (eval_env if phase == "Evaluation" else env).env_method("training_view")
            history.write(json.dumps({"kind": "workers", "phase": phase, "steps": model.num_timesteps,
                                      "rows": [{key: val for key, val in row.items() if key != "image"}
                                               for row in rows]}, allow_nan=False) + "\n")
            emit("workers", phase=phase, rows=rows)
            emit("progress", steps=model.num_timesteps, target=target)

        class Progress(BaseCallback):
            def _on_step(self):
                nonlocal completed_episodes, completed_successes, interval_reward
                controls.wait_if_paused()
                for index, info in enumerate(self.locals["infos"], 1):
                    if "episode" in info:
                        episode = info["episode"]
                        completed_episodes += 1
                        completed_successes += int(info["is_success"])
                        interval_reward += float(episode["r"])
                        if lightweight and completed_episodes % 128 != 1:
                            continue
                        record("episode", steps=model.num_timesteps, worker=index, reward=episode["r"],
                               length=episode["l"], success=info["is_success"], reason=info["reason"],
                               progress=info["progress"], speed=info["speed"], lane=info["lane"])
                publish("Training")
                return not controls.stop.is_set()

        callback = Progress()
        outcome = "completed"
        if plateau:
            emit("early_stop", **plateau.progress(0))

        def evaluate_and_checkpoint():
            nonlocal best
            emit("status", text="Evaluating on fixed route seeds")
            episodes = evaluate(model, eval_env, config, controls, publish)
            if len(episodes) != config["eval_episodes"]:
                return False
            detail = evaluation_result(episodes, model.num_timesteps)
            score = (detail["success"], detail["reward"])
            evaluations.write(json.dumps(detail, allow_nan=False) + "\n")
            record("evaluation", **detail)
            if score > best:
                save_checkpoint(model, run / "best.zip")
                best = score
                emit("best", steps=model.num_timesteps, success=score[0], reward=score[1],
                     path=str(run / "best.zip"))
            if not plateau or model.num_timesteps == 0:
                return False
            state = plateau.observe(model.num_timesteps, score)
            emit("early_stop", **state)
            return state["triggered"]

        def resume_training_phase():
            if not lightweight:
                # CARLA evaluation replaces every active trip and observation.
                env.env_method("set_training_phase", "Training")
                model.set_env(env, force_reset=True)
                env.seed(config["seed"] + model.num_timesteps)
            emit("status", text="Training")

        try:
            baseline = (config.get("sac_actor_anchor") or config.get("td3_actor_anchor")
                        or (config["algorithm"] == "DQN" and plateau and config["checkpoint"]))
            if baseline:
                if not lightweight and config["traffic"]:
                    # Initialize the persistent traffic fleet on the training seed.
                    env.seed(config["seed"])
                    env.reset()
                evaluate_and_checkpoint()
                if not controls.stop.is_set():
                    resume_training_phase()
            else:
                emit("status", text="Training")
            while (target is None or model.num_timesteps < target) and not controls.stop.is_set():
                boundary = min(next_save, next_eval)
                if target is not None:
                    boundary = min(target, boundary)
                # Keep the monitor updated even with a long checkpoint interval.
                chunk = min(quantum * 4, max(quantum, math.ceil((boundary - model.num_timesteps) / quantum) * quantum))
                model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
                if controls.stop.is_set():
                    break
                report_episode_summary()
                metrics = {key[6:]: float(value)
                           for key, value in model.logger.name_to_value.items()
                           if key.startswith("train/") and isinstance(value, (int, float, np.number)) and np.isfinite(value)}
                metrics["steps_per_second"] = model.num_timesteps / max(.001, time.monotonic() - elapsed_start)
                if lightweight:
                    metrics["completed_episodes"] = completed_episodes
                    metrics["completed_successes"] = completed_successes
                if hasattr(model, "replay_buffer"):
                    metrics["replay_size"] = model.replay_buffer.size() * workers
                if hasattr(model, "exploration_rate"):
                    metrics["exploration_rate"] = model.exploration_rate
                record("training_metrics", steps=model.num_timesteps, metrics=metrics)
                if model.num_timesteps >= next_save:
                    save_checkpoint(model, run / f"{config['algorithm'].lower()}_{model.num_timesteps:08d}.zip")
                    next_save = (model.num_timesteps // config["checkpoint_every"] + 1) * config["checkpoint_every"]
                if model.num_timesteps >= next_eval or model.num_timesteps == target:
                    if evaluate_and_checkpoint():
                        outcome = "early_stopped"
                        break
                    if controls.stop.is_set():
                        break
                    next_eval = model.num_timesteps + config["eval_every"]
                    resume_training_phase()
        finally:
            save_checkpoint(model, run / "last.zip")
            report_episode_summary()
            emit("progress", steps=model.num_timesteps, target=target)
            emit("saved", path=str(run / "last.zip"))
        return "stopped" if controls.stop.is_set() else outcome
