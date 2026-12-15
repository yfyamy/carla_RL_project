"""Resumable, two-seed Model D reproduction launcher.

The launcher shares the immutable preserved corpus and writes every seed's
perception, teacher-initialized PPO, logs and paired Town06 result below
``model_d/continuations/replications``. It does not edit the baseline runs or
their route reservation. Use ``--plan-only`` to inspect the commands without
starting training or CARLA.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from .phase2_curriculum import canonical_paths

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "model_d" / "continuations" / "replications"
DEFAULT_CORPUS = ROOT / "model_d" / "preserved" / "baseline_73728" / "runs" / "corpus" / "data"
RESERVATION = ROOT / "model_d" / "results" / "final_reservation.json"
ROLLOUT = 512
EVAL_INTERVAL = 8192


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, default=None):
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def emit(event: str, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def active_pid(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError):
        return False


def validate_inputs(args):
    output = args.output.resolve()
    allowed = DEFAULT_ROOT.resolve()
    if output != allowed and allowed not in output.parents:
        raise ValueError(f"Output must stay under {allowed}")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Perception epoch and batch-size settings must be positive")
    if args.steps < ROLLOUT or args.steps % ROLLOUT:
        raise ValueError(f"Driving step budget must be a positive multiple of {ROLLOUT}")
    if args.extension_steps < 0 or args.extension_steps % ROLLOUT:
        raise ValueError(f"Extension steps must be zero or a multiple of {ROLLOUT}")
    if args.max_extensions < 0 or args.late_gain_window < 0:
        raise ValueError("Extension settings cannot be negative")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide one or more distinct seeds")
    if any(seed not in (43, 44) for seed in args.seeds):
        raise ValueError("This replication launcher is reserved for independent seeds 43 and 44")
    corpus = args.corpus.resolve()
    manifest_path = corpus / "manifest.json"
    audit_path = corpus.parent / "audit.json"
    if not manifest_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError(f"Shared corpus manifest/audit missing under {corpus}")
    manifest = read_json(manifest_path)
    audit = read_json(audit_path)
    if not audit.get("passed") or audit.get("records") != manifest.get("record_count"):
        raise RuntimeError("The preserved corpus audit is missing, stale or failed")
    if int(manifest.get("record_count", 0)) < 20000:
        raise RuntimeError("The shared corpus is smaller than the recorded Model D training corpus")
    if not RESERVATION.is_file():
        raise FileNotFoundError(f"The frozen Town06 evaluation reservation is missing: {RESERVATION}")
    return output, corpus, manifest_path, sha256(manifest_path), manifest


def command_plan(args, output, corpus):
    rows = []
    for seed in args.seeds:
        seed_root = output / f"seed{seed}"
        perception = seed_root / "perception"
        driver = seed_root / "driving"
        rows.extend([
            ["-m", "model_d.perception", "train", "--data", str(corpus), "--output", str(perception),
             "--epochs", str(min(2, args.epochs)), "--batch-size", str(args.batch_size),
             "--device", args.device, "--seed", str(seed)],
        ])
        if args.epochs > 2:
            rows.append(["-m", "model_d.perception", "train", "--data", str(corpus), "--output", str(perception),
                         "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                         "--device", args.device, "--seed", str(seed), "--balance-recovery"])
        rows.extend([
            ["-m", "model_d.perception", "evaluate", "--data", str(corpus), "--checkpoint", str(perception / "best.pt"),
             "--output", str(perception), "--split", "validation", "--device", args.device],
        ])
        if args.through == "perception":
            continue
        rows.append(["-m", "model_d.driving", "train", str(driver), "--perception", str(perception / "best.pt"),
             "--validation", str(perception / "validation.json"), "--dataset", str(corpus),
             "--steps", str(args.steps), "--seed", str(seed), "--device", args.device, "--port", str(args.port), "--monitor"])
        if args.through == "final" and not args.skip_finalize:
            rows.append(["-m", "model_d.finalize", "--runs", str(seed_root), "--port", str(args.final_port),
                         "--device", args.device])
    return rows


class ReplicationJob:
    def __init__(self, args, output, corpus, manifest_sha, manifest):
        self.args, self.output, self.corpus = args, output, corpus
        self.manifest_sha, self.manifest = manifest_sha, manifest
        self.status_path = output / "status.json"
        self.state = read_json(self.status_path)
        self.identity = {
            "seeds": args.seeds,
            "corpus": str(corpus),
            "corpus_manifest_sha256": manifest_sha,
            "perception_epochs": args.epochs,
            "perception_batch_size": args.batch_size,
            "driving_initial_steps": args.steps,
            "extension_steps": args.extension_steps,
            "max_extensions": args.max_extensions,
            "late_gain_window": args.late_gain_window,
            "device": args.device,
            "driving_port": args.port,
            "final_port": args.final_port,
            "finalize": not args.skip_finalize,
        }
        self.active_stage_dir: Path | None = None
        self.state.setdefault("phases", [])
        self.state.setdefault("seed_status", {})

    def prepare(self):
        self.output.mkdir(parents=True, exist_ok=True)
        if self.status_path.is_file():
            if not self.args.resume:
                raise FileExistsError(f"Existing replication job; resume it with --resume: {self.output}")
            prior = self.state
            if canonical_paths(prior.get("identity"), "corpus") != self.identity:
                raise ValueError("Resume options differ from the saved replication job")
            if active_pid(prior.get("pid")):
                raise RuntimeError(f"Replication launcher PID {prior['pid']} is still active")
            stop = self.output / "STOP"
            if stop.exists():
                stop.unlink()
        elif any(self.output.iterdir()) and not self.args.resume:
            raise FileExistsError(f"Output contains existing artifacts; choose a new path or pass --resume: {self.output}")
        elif self.args.resume and any(self.output.iterdir()):
            raise RuntimeError("Cannot resume because this output has no status.json")
        self.state.update(identity=self.identity, pid=os.getpid(), status="running", started_utc=self.state.get("started_utc", self._now()))
        self._save()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _save(self):
        self.state["updated_utc"] = self._now()
        write_json(self.status_path, self.state)

    def _interruption_requested(self, stage_dir: Path | None):
        global_stop = self.output / "STOP"
        if not global_stop.is_file():
            return False
        if stage_dir is not None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            marker = stage_dir / "STOP"
            if not marker.exists():
                marker.write_text("safe pause requested by phase2_replication launcher\n", encoding="utf-8")
        return True

    def run_command(self, seed: int, phase: str, command: list[str], *, stage_dir: Path | None,
                    interruptible: bool = True, log_path: Path | None = None):
        if self._interruption_requested(None):
            raise InterruptedError("Pause requested at a phase boundary")
        if stage_dir is not None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            marker = stage_dir / "STOP"
            if marker.exists():
                marker.unlink()
        log_path = log_path or (self.output / f"seed{seed}_{phase}.log")
        row = {"seed": seed, "phase": phase, "command": [sys.executable, *command],
               "status": "running", "started_utc": self._now(), "log": str(log_path)}
        self.state["phases"].append(row)
        self.state.update(active_seed=seed, active_phase=phase)
        self._save()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        emit("stage_started", seed=seed, phase=phase, command=row["command"], log=str(log_path))
        started = time.perf_counter()
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen([sys.executable, *command], cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace", bufsize=1,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.state["worker_pid"] = process.pid
            self._save()
            lines: queue.Queue[str | None] = queue.Queue()

            def read_output():
                try:
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            reader = threading.Thread(target=read_output, daemon=True)
            reader.start()
            stream_finished = False
            keyboard_stop = False
            while process.poll() is None or not stream_finished or not lines.empty():
                if interruptible:
                    self._interruption_requested(stage_dir)
                try:
                    line = lines.get(timeout=.2)
                except queue.Empty:
                    line = ""
                if line is None:
                    stream_finished = True
                elif line:
                    log.write(line); log.flush()
                    print(line, end="", flush=True)
                try:
                    time.sleep(0.05)
                except KeyboardInterrupt:
                    keyboard_stop = True
                    self._interruption_requested(stage_dir)
            reader.join(timeout=2)
            returncode = process.wait()
        row.update(status="complete" if returncode == 0 else "failed", returncode=returncode,
                   seconds=time.perf_counter() - started, finished_utc=self._now())
        self.state.pop("worker_pid", None)
        self._save()
        emit("stage_finished", seed=seed, phase=phase, returncode=returncode, seconds=row["seconds"])
        if keyboard_stop or self._interruption_requested(None):
            raise InterruptedError("Pause requested after the worker reached its safe stop boundary")
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, row["command"])
        return row

    def _stage_done(self, seed, key, detail=None):
        self.state["seed_status"].setdefault(str(seed), {})[key] = {
            "status": "complete", "finished_utc": self._now(), **(detail or {})
        }
        self._save()

    def _record_skip(self, seed, phase, detail=None):
        self.state["phases"].append({"seed": seed, "phase": phase, "status": "reused",
                                     "finished_utc": self._now(), **(detail or {})})
        self._save()

    def _train_perception(self, seed, seed_root):
        perception = seed_root / "perception"
        train_state = read_json(perception / "training.json")
        epoch = int(train_state.get("epoch", 0))
        first_target = min(2, self.args.epochs)
        if epoch < first_target:
            command = ["-B", "-u", "-m", "model_d.perception", "train", "--data", str(self.corpus),
                       "--output", str(perception), "--epochs", str(first_target), "--batch-size", str(self.args.batch_size),
                       "--device", self.args.device, "--seed", str(seed)]
            self.run_command(seed, "perception_epochs_1_2_no_reflection", command,
                             stage_dir=perception, log_path=seed_root / "perception_initial.log")
        else:
            self._record_skip(seed, "perception_epochs_1_2_no_reflection", {"epoch": epoch})
        train_state = read_json(perception / "training.json")
        epoch = int(train_state.get("epoch", 0))
        if self.args.epochs > 2 and epoch < self.args.epochs:
            command = ["-B", "-u", "-m", "model_d.perception", "train", "--data", str(self.corpus),
                       "--output", str(perception), "--epochs", str(self.args.epochs), "--batch-size", str(self.args.batch_size),
                       "--device", self.args.device, "--seed", str(seed), "--balance-recovery"]
            self.run_command(seed, "perception_epochs_3_plus_balanced", command,
                             stage_dir=perception, log_path=seed_root / "perception_balanced.log")
        else:
            self._record_skip(seed, "perception_epochs_3_plus_balanced", {"epoch": epoch, "target": self.args.epochs})
        checkpoint = perception / "best.pt"
        if not checkpoint.is_file():
            raise RuntimeError(f"Perception training did not produce {checkpoint}")
        validation = read_json(perception / "validation.json")
        # Re-evaluate if missing or if the saved gate does not belong to best.pt.
        if validation.get("checkpoint_sha256") != sha256(checkpoint):
            command = ["-B", "-u", "-m", "model_d.perception", "evaluate", "--data", str(self.corpus),
                       "--checkpoint", str(checkpoint), "--output", str(perception), "--split", "validation",
                       "--device", self.args.device]
            self.run_command(seed, "perception_validation_gate", command, stage_dir=None,
                             interruptible=False, log_path=seed_root / "perception_validation.log")
            validation = read_json(perception / "validation.json")
        if validation.get("checkpoint_sha256") != sha256(checkpoint):
            raise RuntimeError("Perception validation does not match the seed's best checkpoint")
        self._stage_done(seed, "perception", {"epochs": int(read_json(perception / "training.json").get("epoch", 0)),
                                              "best_epoch": read_json(perception / "training.json").get("best_epoch"),
                                              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                                              "qualified": validation.get("qualified") is True})
        return validation

    def _train_driving(self, seed, seed_root):
        perception = seed_root / "perception"
        driver = seed_root / "driving"
        status_path = driver / "status.json"
        state = read_json(status_path)
        budget = int(state.get("replication_budget", self.args.steps))
        if state:
            state["replication_budget"] = budget
            write_json(status_path, state)
        if state.get("status") == "plateau":
            self._record_skip(seed, "ppo_training", {"status": "plateau", "steps": state.get("steps")})
            return state
        extensions_used = int(state.get("replication_extensions", 0))
        while True:
            state = read_json(status_path)
            if state.get("status") == "budget" and int(state.get("steps", 0)) >= budget:
                steps = int(state.get("steps", 0))
            else:
                command = ["-B", "-u", "-m", "model_d.driving", "train", str(driver),
                           "--perception", str(perception / "best.pt"), "--validation", str(perception / "validation.json"),
                           "--dataset", str(self.corpus), "--steps", str(budget), "--seed", str(seed),
                           "--device", self.args.device, "--port", str(self.args.port), "--monitor"]
                self.run_command(seed, f"driving_ppo_budget_{budget}", command, stage_dir=driver,
                                 log_path=seed_root / f"driving_{budget}.log")
                state = read_json(status_path)
                steps = int(state.get("steps", 0))
            if state:
                state["replication_budget"] = budget
                write_json(status_path, state)
            if state.get("status") == "plateau":
                break
            if state.get("status") == "paused":
                raise InterruptedError("PPO was safely paused; resume with --resume")
            if state.get("status") not in ("budget", "running"):
                raise RuntimeError(f"Unexpected driving status for seed {seed}: {state.get('status')}")
            best_step = int(state.get("best_step", 0))
            late_gain = best_step >= max(0, steps - self.args.late_gain_window)
            if (state.get("status") == "budget" and late_gain and self.args.extension_steps
                    and extensions_used < self.args.max_extensions and not self._interruption_requested(None)):
                old_budget = budget
                budget = max(budget, steps) + self.args.extension_steps
                extensions_used += 1
                state["replication_extensions"] = extensions_used
                state["replication_budget"] = budget
                state.setdefault("extension_history", []).append({"from_budget": old_budget, "to_budget": budget,
                                                                   "best_step": best_step, "trigger": "late_best_checkpoint"})
                write_json(status_path, state)
                emit("late_gain_extension", seed=seed, previous_budget=old_budget, next_budget=budget,
                     best_step=best_step, extension=extensions_used)
                continue
            break
        if state.get("status") not in ("plateau", "budget"):
            raise RuntimeError(f"Driving did not reach a finalizable state: {state.get('status')}")
        self._stage_done(seed, "driving", {"status": state.get("status"), "steps": state.get("steps"),
                                            "best_step": state.get("best_step"), "best_path": str(driver / "best.zip"),
                                            "extensions": extensions_used})
        return state

    def _finalize(self, seed, seed_root):
        final_pair = seed_root / "final_pair.json"
        best = seed_root / "driving" / "best.zip"
        final_plan = read_json(seed_root / "final_plan.json")
        reservation_sha = sha256(RESERVATION)
        best_sha = sha256(best)
        if (final_pair.is_file() and final_plan.get("checkpoint_sha256") == best_sha
                and final_plan.get("reservation_sha256") == reservation_sha):
            self._record_skip(seed, "paired_town06_finalization", {"final_pair": str(final_pair)})
        else:
            if self._interruption_requested(None):
                raise InterruptedError("Pause requested before final paired evaluation")
            command = ["-B", "-u", "-m", "model_d.finalize", "--runs", str(seed_root),
                       "--port", str(self.args.final_port), "--device", self.args.device]
            self.run_command(seed, "paired_town06_finalization", command, stage_dir=None,
                             interruptible=False, log_path=seed_root / "finalize.log")
        result = read_json(final_pair)
        if result.get("checkpoint_sha256") != best_sha or result.get("reservation_sha256") != reservation_sha:
            raise RuntimeError("Town06 pair does not match the frozen checkpoint and reservation")
        comparisons = {key:result[key] for key in ("valid_pairs", "live_only_goal", "fixed_only_goal")}
        for mode in ("live", "fixed"):
            scored = read_json(seed_root / f"final_{mode}" / "evaluation.json")["summary"]["straight"]
            comparisons[mode] = {**scored, "checkpoint_score": result[f"{mode}_mean_checkpoints"]}
        self._stage_done(seed, "town06_pair", {"final_pair": str(final_pair),
                                              "checkpoint_sha256": best_sha,
                                              "reservation_sha256": reservation_sha, **comparisons})

    def run(self):
        self.prepare()
        try:
            for seed in self.args.seeds:
                seed_root = self.output / f"seed{seed}"
                seed_root.mkdir(parents=True, exist_ok=True)
                seed_state = self.state["seed_status"].setdefault(str(seed), {})
                if seed_state.get("status") == "complete":
                    self._record_skip(seed, "seed", {"reason": "already complete"})
                    continue
                self.state.update(active_seed=seed, active_phase="starting")
                self._save()
                validation = self._train_perception(seed, seed_root)
                if not validation.get("qualified"):
                    seed_state.update(status="perception_unqualified", finished_utc=self._now())
                    self._save()
                    emit("seed_blocked", seed=seed, reason="perception validation gate did not pass")
                    continue
                if self.args.through == "perception":
                    seed_state.update(status="perception_ready", finished_utc=self._now(),
                                      validation_checkpoint_sha256=validation.get("checkpoint_sha256"))
                    self._save()
                    emit("seed_stage_ready", seed=seed, stage="perception", qualified=True)
                    continue
                driving = self._train_driving(seed, seed_root)
                if self.args.through == "driving":
                    seed_state.update(status="driving_ready", finished_utc=self._now(),
                                      driving_status=driving.get("status"), driving_steps=driving.get("steps"))
                    self._save()
                    emit("seed_stage_ready", seed=seed, stage="driving", qualified=True)
                    continue
                if self.args.skip_finalize:
                    seed_state.update(status="driving_ready", finished_utc=self._now(),
                                      driving_status=driving.get("status"), driving_steps=driving.get("steps"),
                                      final_evaluation="skipped_by_option")
                    self._save()
                    continue
                self._finalize(seed, seed_root)
                seed_state.update(status="complete", finished_utc=self._now(),
                                  driving_status=driving.get("status"), driving_steps=driving.get("steps"))
                self._save()
            blocked = [seed for seed in self.args.seeds
                       if self.state["seed_status"].get(str(seed), {}).get("status") == "perception_unqualified"]
            pending = [seed for seed in self.args.seeds
                       if self.state["seed_status"].get(str(seed), {}).get("status") not in ("complete", "perception_unqualified")]
            status = "perception_unqualified" if blocked else ("stage_complete" if pending else "complete")
            self.state.update(status=status, blocked_seeds=blocked, pending_seeds=pending,
                              stage_complete_through=self.args.through)
            self.state.pop("active_seed", None); self.state.pop("active_phase", None)
            emit("job_finished", status=self.state["status"], blocked_seeds=blocked)
        except InterruptedError as error:
            self.state.update(status="paused", pause_reason=str(error))
            emit("job_paused", reason=str(error))
        except Exception as error:
            self.state.update(status="failed", error=repr(error))
            emit("job_failed", error=repr(error))
            raise
        finally:
            self.state["pid"] = None
            self.state.pop("worker_pid", None)
            self._save()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                        help="Read-only preserved Model D corpus shared by both seeds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--epochs", type=int, default=10, help="Total perception epochs; epochs 1–2 are unbalanced")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=131072, help="Initial PPO decision budget per seed")
    parser.add_argument("--extension-steps", type=int, default=32768)
    parser.add_argument("--max-extensions", type=int, default=1)
    parser.add_argument("--late-gain-window", type=int, default=24576,
                        help="Extend if best_step is within this many decisions of the completed budget")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--port", type=int, default=28350, help="Driving CARLA port; seeds run sequentially")
    parser.add_argument("--final-port", type=int, default=28330, help="Town06 paired final-evaluation port")
    parser.add_argument("--resume", action="store_true", help="Resume this exact saved multi-seed job")
    parser.add_argument("--skip-finalize", action="store_true", help="Skip paired reserved Town06 scoring")
    parser.add_argument("--through", choices=("perception", "driving", "final"), default="final",
                        help="Stop after the selected stage; stage_complete is resumable and is not full completion")
    parser.add_argument("--plan-only", action="store_true", help="Print exact stages without starting training or CARLA")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output, corpus, manifest_path, manifest_sha, manifest = validate_inputs(args)
    if args.plan_only:
        plan = {"output": str(output), "corpus": str(corpus), "corpus_manifest_sha256": manifest_sha,
                "record_count": manifest["record_count"], "seeds": args.seeds,
                "through": args.through,
                "perception_schedule": ([{"epochs": [1, min(2, args.epochs)], "recovery_reflection": False}]
                                        + ([{"epochs": [3, args.epochs], "recovery_reflection": True}]
                                           if args.epochs > 2 else [])),
                "steps": args.steps, "extension_steps": args.extension_steps,
                "town06_reservation_sha256": sha256(RESERVATION), "commands": command_plan(args, output, corpus)}
        print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
        return
    ReplicationJob(args, output, corpus, manifest_sha, manifest).run()


if __name__ == "__main__":
    main()
