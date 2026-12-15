"""Resumable entry point for collect, perceive, qualify, drive, and evaluate."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from model_a.__main__ import digest, record, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("model_d/runs"))
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--balance-recovery", action="store_true")
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--port", type=int, default=28250, help="Base local collection port")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    state = {"pid": os.getpid(), "status": "running", "phases": [],
             "config": {**vars(args), "output": str(root)}}
    previous_path = root / "study_status.json"
    if previous_path.exists():
        import json
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        state["previous_invocations"] = previous.get("previous_invocations", []) + [
            {"status": previous.get("status"), "phases": previous.get("phases", [])}
        ]

    def update():
        save_json(root / "study_status.json", state)

    def run(phase, module, *arguments):
        if (root / "STOP").exists():
            raise InterruptedError("pause requested at a phase boundary")
        interpreter = str(Path(".venv/Scripts/python.exe").resolve()) if phase == "collection" else sys.executable
        command = [interpreter, "-X", "faulthandler", "-B", "-u", "-m", module, *map(str, arguments)]
        row = {"phase": phase, "command": command, "status": "running"}
        state["phases"].append(row)
        update()
        started = perf_counter()
        print(f"Starting {phase}: {command}", flush=True)
        with (root / f"{phase}.log").open("ab") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        row.update(status="complete" if proc.returncode == 0 else "failed",
                   returncode=proc.returncode, seconds=perf_counter() - started)
        record(root / "phase_history.jsonl", row)
        update()
        proc.check_returncode()

    from .driving import read
    corpus, perception, driver = (root / name for name in ("corpus", "perception", "driving"))
    validation = perception / "validation.json"
    try:
        if (root / "STOP").exists():
            state["status"] = "paused"
            return
        manifest_path = corpus / "data" / "manifest.json"
        manifest = read(manifest_path) if manifest_path.exists() else {}
        if manifest.get("record_count", 0) < args.records:
            run("collection", "model_d.data", corpus, "--port", args.port, "--target-records", args.records)
            manifest = read(manifest_path)
        if (corpus / "STOP").exists() or manifest["record_count"] < args.records:
            state["status"] = "collection_incomplete"
            return
        audit_path = corpus / "audit.json"
        audit = read(audit_path) if audit_path.exists() else {}
        audit_is_current = (audit.get("passed") and audit.get("records") == manifest["record_count"]
                            and all(path.stat().st_mtime_ns <= audit_path.stat().st_mtime_ns
                                    for path in (corpus / "data").glob("shard_*.npz")))
        if not audit_is_current:
            run("corpus_audit", "model_d.audit_data", corpus / "data", "--output", audit_path)
        if (perception / "STOP").exists():
            state["status"] = "paused"
            return
        training_path = perception / "training.json"
        checkpoint = perception / "best.pt"
        driver_status = driver / "status.json"
        previous_driving = read(driver_status) if driver_status.is_file() else {}
        prior_validation = read(validation) if validation.is_file() else {}
        resuming_qualified_driving = (
            previous_driving.get("seed") == args.seed
            and previous_driving.get("dataset_manifest_sha256") == digest(manifest_path)
            and training_path.is_file() and read(training_path)["epoch"] >= args.epochs
            and checkpoint.is_file()
            and prior_validation.get("qualified") is True
            and prior_validation.get("split_manifest") == manifest
            and previous_driving.get("perception_sha256")
            == prior_validation.get("checkpoint_sha256") == digest(checkpoint)
        )
        if not resuming_qualified_driving:
            balance = ["--balance-recovery"] if args.balance_recovery else []
            run("supervised", "model_d.perception", "train", "--data", corpus / "data",
                "--output", perception, "--epochs", args.epochs, "--batch-size", args.batch_size,
                "--device", args.device, "--seed", args.seed, *balance)
            if (perception / "STOP").exists():
                state["status"] = "paused"
                return
            run("perception_validation", "model_d.perception", "evaluate", "--data", corpus / "data",
                "--checkpoint", checkpoint, "--output", perception,
                "--split", "validation", "--device", args.device)
        if not read(validation).get("qualified"):
            state["status"] = "perception_unqualified"
            return
        run("driving", "model_d.driving", "train", driver, "--perception", perception / "best.pt",
            "--validation", validation, "--dataset", corpus / "data", "--steps", args.steps, "--seed", args.seed,
            "--device", args.device, "--monitor")
        state["status"] = read(driver / "status.json")["status"]
    except InterruptedError:
        state["status"] = "paused"
    except Exception as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        state["pid"] = None
        update()


if __name__ == "__main__":
    main()
