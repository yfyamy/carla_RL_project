"""Collect training-road demonstrations and run the three-seed recovery study."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from .__main__ import save_json
from .audit import audit
from .evaluation import gate


RUNS = Path("model_a/runs")
RESULT = Path("model_a/results/recovery_study.json")
COMMON = ["--quality", "Low", "--camera-period", "0", "--goal-m", "44"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(mode, name, options):
    folder = RUNS / name
    if (folder / "summary.json").exists():
        return folder
    if folder.exists():
        raise FileExistsError(f"Unfinished run already exists at {folder}")
    print(f"Starting {name}", flush=True)
    subprocess.run([sys.executable, "-B", "-u", "-m", "model_a", mode, str(folder),
                    *COMMON, *options], check=True)
    print(f"Finished {name}", flush=True)
    return folder


def paired(rgb, fixed):
    def identity(row):
        return row["route"], row["offset_m"], row["yaw_deg"]
    live_rows, fixed_rows = rgb["rows"], fixed["rows"]
    if [identity(row) for row in live_rows] != [identity(row) for row in fixed_rows]:
        raise ValueError("Live and fixed evaluations did not score the same starts")
    counts = Counter((a["outcome"] == "goal", b["outcome"] == "goal")
                     for a, b in zip(live_rows, fixed_rows)
                     if a["outcome"] != "invalid" and b["outcome"] != "invalid")
    return {"live_only": counts[True, False], "fixed_only": counts[False, True],
            "both_goal": counts[True, True], "neither_goal": counts[False, False],
            "valid_pairs": sum(counts.values())}


def main():
    result = {"status": "running", "seeds": []}
    save_json(RESULT, result)
    try:
        teacher = run("collect-recovery", "recovery_teacher", ["--seed", "2026", "--port", "28300"])
        result["teacher"] = str(teacher)
        save_json(RESULT, result)
        for seed, port in ((43, 28330), (44, 28350), (45, 28220)):
            original = RUNS / f"frozen_rgb_s{seed}/best.zip"
            training = run("train", f"recovery_s{seed}", [
                "--resume", str(original), "--seed", str(seed), "--port", str(port),
                "--steps", "253952", "--min-steps", "32768", "--eval-every", "8192",
                "--patience", "4", "--workers", "2", "--device", "cpu",
                "--steering-demonstrations", str(teacher / "demonstrations.npz"),
            ])
            train_summary = read(training / "summary.json")
            winner = read(training / "best.json")
            row = {"seed": seed, "train": str(training), "stop_reason": train_summary["reason"],
                   "steps": train_summary["steps"], "best": winner,
                   "gate_passed_twice": train_summary["gate_passed_twice"],
                   "warm_start": read(training / "steering_warm_start.json"),
                   "train_audit": audit(training)}
            result["seeds"].append(row)
            save_json(RESULT, result)
            matches = {}
            for mode in ("live", "fixed"):
                options = ["--resume", str(training / "best.zip"), "--seed", str(seed),
                           "--split", "test", "--port", "28300"]
                if mode == "fixed":
                    options.append("--fixed-image")
                scored = run("evaluate", f"recovery_{mode}_s{seed}", options)
                summary = read(scored / "summary.json")
                previous = read(RUNS / f"heldout_{'rgb' if mode == 'live' else 'fixed'}_s{seed}/summary.json")
                if (summary["checkpoint_sha256"] != winner["sha256"]
                        or summary["fixed_image"] != (mode == "fixed")):
                    raise ValueError("Held-out scoring checkpoint or camera setting disagrees with the study")
                paired(previous, summary)
                matches[mode] = summary
                row[mode] = {"folder": str(scored), "summary": summary["summary"]["straight"],
                             "meets_gate_once": gate(summary["summary"], "straights"), "audit": audit(scored)}
            row["paired"] = paired(matches["live"], matches["fixed"])
            save_json(RESULT, result)
        result["status"] = "completed"
    except Exception as error:
        result.update(status="failed", error=str(error))
        raise
    finally:
        save_json(RESULT, result)


if __name__ == "__main__":
    main()
