"""Screen centering reward and replicate the frozen early curriculum."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .__main__ import save_json
from .audit import audit
from .evaluation import checkpoint_rank, gate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("model_a/runs"))
    parser.add_argument("--state", type=Path, default=Path("model_a/results/study.json"))
    args = parser.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    state = {"status": "running", "runs": []}
    ports = (28300, 28330, 28350, 28220, 28250, 28260, 28200)
    common = ["--quality", "Low", "--camera-period", "0"]

    def run(name, mode, extra):
        folder = args.runs / name
        launcher = [sys.executable, "-B", "-u", "-m", "model_a", mode, str(folder),
                    *common, "--port", str(ports[len(state["runs"]) % len(ports)]), *extra]
        record = {"run": name, "command": launcher, "status": "running"}
        state["runs"].append(record)
        save_json(args.state, state)
        print(f"Starting {name}", flush=True)
        if not (folder / "summary.json").exists():
            if folder.exists():
                record.update(status="previous_failure", error="Run directory already exists without a summary")
            else:
                with folder.with_suffix(".console.log").open("wb") as output:
                    result = subprocess.run(launcher, stdout=output, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                record["exit_code"] = result.returncode
        if (folder / "summary.json").exists():
            try:
                verification = audit(folder)
            except (OSError, ValueError) as error:
                record.update(status="audit_failure", error=str(error))
            else:
                save_json(folder / "audit.json", verification)
                record["status"] = "completed"
        elif record["status"] == "running":
            record["status"] = "failed"
            if (folder / "failure.json").exists():
                record["error"] = read(folder / "failure.json")["error"]
        save_json(args.state, state)
        print(f"{name} {record['status']}", flush=True)
        return folder if record["status"] == "completed" else None

    def train(name, seed, scale, numeric=False):
        options = ["--seed", str(seed), "--workers", "2", "--steps", "8192", "--eval-every", "8192",
                   "--train-goal-m", "8", "--train-centering-scale", str(scale)]
        if numeric:
            options.append("--numeric-only")
        return run(name, "train", options)

    def score(name, checkpoint, seed, extra=()):
        return run(name, "evaluate", ["--resume", str(checkpoint), "--seed", str(seed), "--split", "test", *extra])

    baseline = args.runs / "curriculum_s42_boot08"
    alternative = train("centering_s42_boot08", 42, 4.)
    screened = [(baseline, 1.)]
    if alternative is not None and (alternative / "best.json").exists():
        screened.append((alternative, 4.))
    selected, scale = max(screened, key=lambda pair: checkpoint_rank(read(pair[0] / "best.json")["summary"], "straights"))
    selected_meta = read(selected / "best.json")
    state["frozen_protocol"] = {"development_checkpoint": str(selected / "best.zip"),
                                "sha256": selected_meta["sha256"], "training_goal_m": 8,
                                "evaluation_goal_m": 44, "new_transitions": 8192,
                                "centering_scale": scale, "scored_seeds": [43, 44, 45]}
    if gate(selected_meta["summary"], "straights"):
        state["status"] = "development_gate_candidate"
        save_json(args.state, state)
        return
    save_json(args.state, state)

    models = []
    for seed in (43, 44, 45):
        trained = train(f"frozen_rgb_s{seed}", seed, scale)
        if trained is not None:
            models.append((seed, trained / "last.zip"))
    control = train("frozen_speed_command_s42", 42, scale, numeric=True)
    for seed, checkpoint in [(42, selected / "best.zip"), *models]:
        score(f"heldout_rgb_s{seed}", checkpoint, seed)
        score(f"heldout_fixed_s{seed}", checkpoint, seed, ["--fixed-image"])
    if control is not None:
        score("heldout_speed_command_s42", control / "last.zip", 42, ["--numeric-only"])
    score("heldout_wet_town03_s42", selected / "best.zip", 42, ["--weather", "WetNoon"])
    score("heldout_town04_s42", selected / "best.zip", 42, ["--town", "Town04_Opt"])

    state["status"] = "completed" if all(r["status"] == "completed" for r in state["runs"]) else "completed_with_failures"
    save_json(args.state, state)


if __name__ == "__main__":
    main()
