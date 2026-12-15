"""Start, evaluate and monitor Studio training runs from a terminal."""

import argparse
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zipfile import BadZipFile

from architecture import DEFAULT_LAYERS, OBSERVATION_SIZE, training_checkpoint_layers, validate_layers
from driving_contract import PERCEPTION_SIZE
from run_status import write_json
from server_launch import default_server_folder, server_executable
from training_options import (ALGORITHMS, DEFAULT_DIFFICULTY, EARLY_STOP_ALGORITHMS, MAX_WORKERS, REWARD_DEFAULTS, SOURCES,
                              TRAINING_FIELDS, difficulty_settings, stop_settings, validate_fast_oracle)


ROOT = Path(__file__).resolve().parent
TERMINAL = {"completed", "early_stopped", "stopped", "failed"}


def configuration(overrides, *, evaluate_only=False):
    if not isinstance(overrides, dict):
        raise ValueError("Training configuration must be a JSON object.")
    defaults = {
        **{key: float(value) if "." in value else int(value)
           for _, key, value in TRAINING_FIELDS if key != "name"},
        "name": "carla_ppo", "algorithm": "PPO", "host": "127.0.0.1", "port": 2000, "launch_local": True,
        "server": str(default_server_folder(ROOT) / "CarlaUE4.exe"), "renderer": "-dx12",
        "town": "Town01", "observation_source": "oracle", "workers": 1, "visual": False, "traffic": 0,
        "seed": 42, "goal": 90, "max_steps": 900, "layers": DEFAULT_LAYERS, "rewards": REWARD_DEFAULTS,
        "checkpoint": "", "stop_mode": "budget", "early_stop": {},
        "backend": "carla", "vector_envs": 256, "difficulty": {}, "fast_oracle": False, "dio_traffic_guard": False,
        "sac_actor_anchor": 0., "td3_actor_anchor": 0.,
    }
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    if evaluate_only:
        training_fields = {key for _, key, _ in TRAINING_FIELDS} - {"name", "eval_episodes"}
        training_fields.update({"backend", "vector_envs", "stop_mode", "early_stop", "layers",
                                "sac_actor_anchor", "td3_actor_anchor"})
        overrides = {key: value for key, value in overrides.items() if key not in training_fields}
    config = {**defaults, **overrides}

    def integer(key, lower, upper=2_147_483_647):
        if type(config[key]) is not int or not lower <= config[key] <= upper:
            raise ValueError(f"{key} must be an integer between {lower} and {upper}.")

    if not isinstance(config["name"], str) or not re.fullmatch(r"[\w-]+", config["name"]):
        raise ValueError("Use letters, numbers, hyphens or underscores for the run name.")
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError("Choose PPO, SAC, TD3 or DQN for algorithm.")
    if config["backend"] not in ("carla", "lightweight"):
        raise ValueError("Choose carla or lightweight for backend.")
    lightweight = config["backend"] == "lightweight"
    if config["observation_source"] not in SOURCES.values():
        raise ValueError("Choose oracle, dio54 or legacy for observation_source.")
    config["difficulty"] = difficulty_settings(config["difficulty"])
    if (lightweight or config["observation_source"] == "legacy") and config["difficulty"] != DEFAULT_DIFFICULTY:
        raise ValueError("Custom driving difficulty requires CARLA Oracle or DIO-54 observations.")
    if config["renderer"] not in ("-dx11", "-dx12"):
        raise ValueError("Choose -dx11 or -dx12 for renderer.")
    for key in ("visual", "launch_local", "dio_traffic_guard"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be true or false.")
    if config["dio_traffic_guard"] and (not evaluate_only or config["observation_source"] != "dio54"):
        raise ValueError("The DIO traffic guard is available for DIO-54 checkpoint evaluation.")
    integer("workers", 1, MAX_WORKERS)
    integer("vector_envs", 1, 512)
    integer("port", 1, 65532 - (config["workers"] - 1) * 10)
    integer("seed", 0, 2**32 - 200001)
    integer("max_steps", 10, 5000)
    integer("traffic", 0, 80)
    validate_fast_oracle(config["fast_oracle"], config["backend"], config["observation_source"],
                         config["visual"], config["traffic"], config["difficulty"])
    for key in ("rollout", "epochs", "eval_episodes", "eval_every", "checkpoint_every"):
        integer(key, 1)
    integer("batch", 2)
    lanes = config["vector_envs"] if lightweight else config["workers"]
    if not evaluate_only:
        if config["algorithm"] == "PPO":
            if config["rollout"] * lanes % config["batch"]:
                raise ValueError("Batch size must divide rollout steps × number of environments.")
        else:
            integer("buffer", max(lanes, config["batch"]))
            integer("warmup_steps", 0)
            if config["stop_mode"] != "budget" and config["algorithm"] not in EARLY_STOP_ALGORITHMS:
                raise ValueError("This algorithm does not support evaluation-based stopping.")
    if lightweight:
        if config["workers"] != 1 or config["traffic"] or config["visual"] or config["observation_source"] != "oracle":
            raise ValueError("Lightweight pretraining requires Oracle observations, one process, and no traffic or camera.")
        config["launch_local"] = False
    for key, lower, upper in (("gamma", 0, 1), ("gae_lambda", 0, 1), ("entropy", 0, 10),
                              ("clip", 0, math.inf), ("learning_rate", 0, math.inf), ("goal", 15, 350)):
        value = config[key]
        if (type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper
                or (value == 0 and key != "entropy")):
            raise ValueError(f"Invalid {key}.")
    if not isinstance(config["early_stop"], dict):
        raise ValueError("early_stop must be an object.")
    config["early_stop"] = stop_settings(config["stop_mode"], config["early_stop"])
    for actor_algorithm in ("SAC", "TD3"):
        anchor = config[f"{actor_algorithm.lower()}_actor_anchor"]
        if type(anchor) not in (int, float) or not math.isfinite(anchor) or anchor < 0:
            raise ValueError(f"{actor_algorithm} actor anchor weight must be finite and nonnegative.")
        if anchor and (config["algorithm"] != actor_algorithm or not config["checkpoint"]):
            raise ValueError(f"{actor_algorithm} actor anchoring requires a {actor_algorithm} initialization checkpoint.")
    if config["stop_mode"] == "plateau":
        config["steps"] = None
    else:
        integer("steps", 1)
    for key in ("host", "town", "server", "checkpoint"):
        if not isinstance(config[key], str):
            raise ValueError(f"{key} must be a string.")
    if not config["host"].strip() or (config["town"] and not re.fullmatch(r"Town\w+", config["town"])):
        raise ValueError("Enter a CARLA host and a town name, such as Town01.")
    if not lightweight and (config["launch_local"] or config["workers"] > 1):
        allowed = {"localhost", "127.0.0.1"} if config["workers"] > 1 else {"localhost", "127.0.0.1", "::1"}
        if config["host"] not in allowed:
            raise ValueError("Local simulator workers require a loopback host.")
        if not server_executable(Path(config["server"]).resolve().parent).is_file() or not config["town"]:
            raise ValueError("Local simulator workers require a CARLA executable and an explicit town.")
    config["layers"] = validate_layers(config["layers"])
    if config["checkpoint"] or evaluate_only:
        checkpoint = Path(config["checkpoint"]).resolve()
        if not checkpoint.is_file():
            raise ValueError("Choose an existing training checkpoint.")
        size = OBSERVATION_SIZE if config["observation_source"] == "legacy" else PERCEPTION_SIZE
        layers = training_checkpoint_layers(checkpoint, config["algorithm"], size)
        if evaluate_only:
            config["layers"] = layers
        elif config["layers"] != layers:
            raise ValueError("Checkpoint layers differ from the configured architecture.")
        config["checkpoint"] = str(checkpoint)
    rewards = config["rewards"]
    if (not isinstance(rewards, dict) or rewards.keys() - REWARD_DEFAULTS.keys()
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in rewards.values())):
        raise ValueError("Reward overrides must be finite nonnegative values for recognized reward weights.")
    config["rewards"] = {**REWARD_DEFAULTS, **rewards}
    config["server"] = str(Path(config["server"]).resolve())
    if config["observation_source"] == "legacy":
        config["traffic"] = 0
    if evaluate_only:
        config["evaluate_only"] = True
    return config


def launch(config, runs, foreground=False):
    run = runs.resolve() / f"{config['name']}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run.mkdir(parents=True)
    path = run / "launch_config.json"
    write_json(path, {**config, "run_dir": str(run)})
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        if not foreground:
            flags |= subprocess.DETACHED_PROCESS
        options = {"creationflags": flags}
    else:
        options = {"start_new_session": True}
    try:
        with (run / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-u", str(ROOT / "worker.py"), "train", str(path), "--managed"],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **options)
    except OSError as error:
        write_json(run / "status.json", dict(run_id=run.name, run_dir=str(run), state="failed", error=str(error)))
        raise
    started = dict(run_id=run.name, run_dir=str(run), state="starting", pid=process.pid)
    write_json(run / "launch.json", started)
    output(started)
    if foreground:
        try:
            process.wait()
        except KeyboardInterrupt:
            (run / "stop.request").touch()
            process.wait()
        state = read_status(run)
        output(dict(kind="summary", **state))
        return int(state["state"] == "failed")
    return 0


def process_active(pid):
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        handle = kernel.OpenProcess(0x100000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_status(run):
    path = run / "status.json"
    state = json.loads((path if path.exists() else run / "launch.json").read_text(encoding="utf-8"))
    if state["state"] not in TERMINAL and not process_active(state["pid"]):
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
        if state["state"] not in TERMINAL:
            state.update(state="failed", error="Training process exited before reporting an outcome.")
    if (run / "stop.request").exists():
        state["stop_requested"] = True
    return state


def output(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def watch(run):
    offset = 0
    path = run / "events.jsonl"
    while True:
        state = read_status(run)
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    output(json.loads(line))
                    offset += len(line)
        if state["state"] in TERMINAL:
            output(dict(kind="summary", **state))
            return int(state["state"] == "failed")
        time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Start a background training run")
    evaluation = commands.add_parser("evaluate", help="Evaluate a trained checkpoint in CARLA")
    evaluation.add_argument("checkpoint", type=Path)
    for operation in (start, evaluation):
        operation.add_argument("config", type=Path)
        operation.add_argument("--runs", type=Path, default=ROOT / "runs")
        operation.add_argument("--foreground", action="store_true", help="Keep the command alive until the run finishes")
    for name in ("status", "watch", "stop"):
        commands.add_parser(name).add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        if args.command in {"start", "evaluate"}:
            overrides = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if args.command == "evaluate":
                if not isinstance(overrides, dict):
                    raise ValueError("Evaluation configuration must be a JSON object.")
                metadata = args.checkpoint.with_name("run.json")
                if "algorithm" not in overrides and metadata.is_file():
                    record = json.loads(metadata.read_text(encoding="utf-8"))
                    if isinstance(record, dict) and record.get("schema") == 2 and record.get("algorithm") in ALGORITHMS:
                        overrides["algorithm"] = record["algorithm"]
                overrides["checkpoint"] = str(args.checkpoint)
            config = configuration(overrides, evaluate_only=args.command == "evaluate")
            return launch(config, args.runs, args.foreground)
        elif args.command == "watch":
            return watch(args.run_dir)
        else:
            state = read_status(args.run_dir)
            if args.command == "stop" and state["state"] not in TERMINAL:
                (args.run_dir / "stop.request").touch()
                state["stop_requested"] = True
            output(state)
        return 0
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
        output(dict(state="failed", error=str(error)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
