"""Replay the exact Town06 benchmark and collect camera/geometry diagnostics."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from model_a.__main__ import digest, record, save_json
from .benchmark import FINAL_TOWN, start_manifest
from .continuation import BASELINE
from .driving import paired, read, score
from .driving_env import driving_session


def approach_key(row):
    return row["route"], row["offset_m"], row["yaw_deg"]


def instrument(env, model, failed, output):
    step = env.step
    vision = model.policy.features_extractor.vision
    snapshots = {}
    output.mkdir(parents=True, exist_ok=True)

    def observe(action):
        result = step(action)
        obs, _, ended, timeout, row = result
        key = approach_key(row)
        if key not in failed:
            return result
        sequence = snapshots.setdefault(str(failed[key]), [])
        rgb = obs["rgb"]
        with torch.inference_mode():
            image = torch.as_tensor(rgb[None], device=model.policy.device).float()/255.
            predicted = vision.geometry_head(vision(image)).cpu().numpy()[0]
        diagnostic = {**row, "heading_error_rad": env.heading_error,
                      "predicted_lateral_offset_m": float(predicted[0]),
                      "predicted_heading_error_rad": float(predicted[1])}
        record(output / f"attempt_{failed[key]:02d}.jsonl", diagnostic)
        if row["steps"] % 3 == 1 or ended or timeout:
            sequence.append((row["frame"], rgb.copy()))
        if ended or timeout:
            np.savez_compressed(output/f"attempt_{failed[key]:02d}.npz",
                                frames=[x[0] for x in sequence], rgb=np.stack([x[1] for x in sequence]))
        return result

    env.step = observe
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("model_d/continuations/town06_replay"))
    parser.add_argument("--port", type=int, default=28350)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    live_dir,fixed_dir = output/"live",output/"fixed"
    for folder in (live_dir,fixed_dir):
        folder.mkdir(exist_ok=True)
    original = BASELINE/"runs"
    best = original/"driving/best.zip"
    reservation = BASELINE/"results/final_reservation.json"
    expected = read(original/"final_pair.json")
    if digest(best) != expected["checkpoint_sha256"] or digest(reservation) != expected["reservation_sha256"]:
        raise ValueError("Preserved checkpoint or reservation failed its published hash")
    rows = read(original/"final_live/evaluation.json")["rows"]
    failed = {approach_key(r):i for i,r in enumerate(rows) if r["outcome"] != "goal"}
    started = perf_counter()
    with driving_session(live_dir, port=args.port, town=FINAL_TOWN) as (env,vector):
        if start_manifest(env.catalog) != read(reservation)["starts"]:
            raise ValueError("CARLA catalog disagrees with the frozen Town06 reserve")
        model = PPO.load(best, env=vector, device=args.device)
        if (output/"failures").exists() and not (live_dir/"evaluation.json").exists():
            raise RuntimeError("Use a new output directory after an interrupted diagnostic capture")
        step = instrument(env,model,failed,output/"failures")
        live = score(env,model,live_dir,"evaluation",split="test")
        env.step = step
        fixed = score(env,model,fixed_dir,"evaluation",split="test",fixed=True)
    agreement = {}
    for name,fresh in (("live",live),("fixed",fixed)):
        archive = read(original/f"final_{name}/evaluation.json")
        if [approach_key(x) for x in fresh["rows"]] != [approach_key(x) for x in archive["rows"]]:
            raise ValueError("Replay attempt identity changed")
        agreement[name] = {"expected_goals":archive["summary"]["straight"]["goals"],
                           "replay_goals":fresh["summary"]["straight"]["goals"],
                           "expected_checkpoints":archive["checkpoints_mean"],
                           "replay_checkpoints":fresh["checkpoints_mean"],
                           "same_outcome":sum(a["outcome"]==b["outcome"]
                                              for a,b in zip(archive["rows"],fresh["rows"])),
                           "attempts":len(fresh["rows"])}
    output_data = {**paired(live,fixed), "checkpoint_sha256":digest(best),
                   "reservation_sha256":digest(reservation), "reproducibility":agreement,
                   "seconds":perf_counter()-started}
    save_json(output/"replay.json",output_data)


if __name__=="__main__":
    main()
