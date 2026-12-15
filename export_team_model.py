"""Prepare one Studio checkpoint for review on the team's GitHub repository."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
REVIEW_LIMIT = 20 * 1024 * 1024
REPLAY_FIELDS = ("algorithm", "observation_source", "layers", "learning_rate", "batch", "gamma", "seed",
                 "rollout", "epochs", "gae_lambda", "entropy", "clip", "warmup_steps", "town", "traffic", "rewards")
RUN_FIELDS = ("goal", "max_steps", "workers", "steps", "effective_steps", "eval_episodes", "evaluation_seed_base",
              "checkpoint_every", "eval_every", "stop_mode", "early_stop", "action_layout", "perception_backend",
              "environment", "backend", "vector_envs", "actor_initialization", "difficulty", "difficulty_preset",
              "fast_oracle", "git_commit", "git_dirty")


def export_model(run, owner, checkpoint, model_root=ROOT / "models" / "team"):
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", owner) or "--" in owner:
        raise ValueError("Use your GitHub username for --owner.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run.name):
        raise ValueError("Use a Studio run folder with a valid run name.")
    if checkpoint not in {"best", "last"}:
        raise ValueError("Choose best or last.")
    source = run / f"{checkpoint}.zip"
    with source.open("rb") as stream:
        checkpoint_bytes = stream.read(REVIEW_LIMIT + 1)
    size = len(checkpoint_bytes)
    if size > REVIEW_LIMIT:
        raise ValueError("This checkpoint exceeds the team's 20 MiB limit for Git. Share it as a release asset instead.")
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("schema") != 2:
        raise ValueError("Choose a run from the current Studio training setup.")
    with ZipFile(io.BytesIO(checkpoint_bytes)) as archive:
        data = json.loads(archive.read("data"))
        archive.getinfo("policy.pth")
    steps = data.get("num_timesteps") if isinstance(data, dict) else None
    if type(steps) is not int or steps <= 0:
        raise ValueError("The checkpoint must contain a trained policy with a positive timestep count.")
    replay = {key: metadata[key] for key in REPLAY_FIELDS}
    replay.update({key: metadata[key] for key in RUN_FIELDS if key in metadata}, schema=2)

    # A checkpoint's evaluation is comparable only when it was measured at the same step.
    evaluation = run / "evaluation.jsonl"
    matched = None
    if evaluation.is_file():
        for line in evaluation.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["steps"] == steps:
                    matched = {key: row[key] for key in ("steps", "success", "reward", "episodes") if key in row}

    parent = model_root / owner.lower()
    destination = parent / run.name
    if destination.exists():
        raise FileExistsError(f"Model already exported to {destination}")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".export-") as scratch:
        output = Path(scratch) / "model"
        output.mkdir()
        (output / "model.zip").write_bytes(checkpoint_bytes)
        digest = hashlib.sha256(checkpoint_bytes).hexdigest()
        summary = {"owner": owner, "run": run.name, "checkpoint": checkpoint, "timesteps": steps,
                   "sha256": digest, "size_bytes": size, "evaluation": matched}
        for name, record in (("run.json", replay), ("result.json", summary)):
            (output / name).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Path to the Studio run directory under runs")
    parser.add_argument("--owner", required=True, help="Your GitHub username")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    args = parser.parse_args()
    try:
        output = export_model(args.run.resolve(), args.owner, args.checkpoint)
    except (BadZipFile, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
