"""Verify a completed Model A run from saved counters, controls, and frame traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def audit(folder):
    summary = read_json(folder / "summary.json")
    config = read_json(folder / "config.json")
    trace_count = 0
    spans = {}
    for file in sorted(folder.glob("trace_*.jsonl")):
        attempt_frames = {}
        count = 0
        for row in read_rows(file):
            original = row["input_frame"]
            result = row["frame"]
            expected_camera = None if config.get("numeric_only") else result
            if result != original + 4 or row["camera_frame"] != expected_camera:
                raise ValueError(f"{file.name} has unsynchronized frame {original} → {result}")
            if row["attempt"] in attempt_frames and attempt_frames[row["attempt"]] != original:
                raise ValueError(f"{file.name} has a missing decision in attempt {row['attempt']}")
            attempt_frames[row["attempt"]] = result
            if not np.isclose(row["reward"], sum(row["reward_terms"].values()), rtol=0, atol=1e-8):
                raise ValueError(f"Reward components differ from return at {result}")
            steering, acceleration = row["requested_action"]
            applied_steering, applied_acceleration = row["applied_action"]
            if (not np.isclose(applied_acceleration, np.clip(acceleration, -1, 1), atol=1e-6)
                    or abs(applied_steering) > abs(steering) + 1e-6
                    or applied_steering * steering < -1e-6):
                raise ValueError(f"Applied action differs from fixed actuator clipping at {result}")
            count += 1
        spans[file.name] = count
        trace_count += count
    report = {"verified_eval_decisions": trace_count, "trace_counts": spans}
    if config["mode"] == "train":
        metrics = list(read_rows(folder / "training_metrics.jsonl"))
        expected_steps = list(range(1024, int(summary["steps"]) + 1, 1024))
        if [row["run_steps"] for row in metrics] != expected_steps:
            raise ValueError("Completed PPO rollout counts disagree with the training summary")
        if sum(row["physics_ticks"] for row in metrics) != summary["training_physics_ticks"]:
            raise ValueError("Training physics tick sum differs from the training summary")
        if hashlib.sha256((folder / "last.zip").read_bytes()).hexdigest() != summary["last_sha256"]:
            raise ValueError("The final checkpoint hash disagrees with its training summary")
        if not summary["checkpoint_reload_parity"]:
            raise ValueError("Checkpoint did not pass live observation replay parity")
        report.update(training_transitions=summary["steps"], physics_ticks=summary["training_physics_ticks"],
                      checkpoint_reload_parity=True, checkpoint_sha256=summary["last_sha256"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    (args.run / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
