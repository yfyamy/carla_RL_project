"""Controls for the existing Model D Urban workers and their saved runs."""

import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
from datetime import datetime

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    tk = None

import numpy as np

from model_d.monitor import CUDA_PYTHON, ROOT, Monitor, _inspection
from model_d.phase2_curriculum import active_pid, read, sha256, write_atomic


URBAN = ROOT / "results" / "model_d_urban"
STAGES = {"Town01 straight evaluation": "straight", "Town02 S-curve evaluation": "development",
          "Town07 legacy S-curve evaluation": "legacy", "Collect S-curve demonstrations": "collect",
          "Fit supervised policy": "fit", "Protected PPO": "protected"}
EVALUATIONS = {"straight", "development", "legacy"}
CHECKPOINTS = {
    "Selected protected policy": URBAN / "continuations/scurve_protected_guarded/best.zip",
    "Supervised policy": URBAN / "scurve/supervised/best.zip",
    "Migrated policy": URBAN / "migration/model_d_urban_initialized.zip",
}
ROUTE_PLAN = URBAN / "scurve/town02_qualified_plan.json"
SUPERVISED_RESULT = URBAN / "scurve/supervised_evaluation/s_curve/summary.json"
DEMONSTRATIONS = URBAN / "scurve/demonstrations"


def worker_args(job, resume=False):
    """Build the command from saved form values so resume keeps the original inputs."""
    stage, output = job["stage"], job["output"]
    common = ["--output", output, "--port", str(job["port"]), "--monitor"]
    checkpoint = ["--checkpoint", job["checkpoint"]]
    device = ["--device", job["device"]]
    if stage in EVALUATIONS:
        geometry = "straight" if stage == "straight" else "s_curve"
        cmd = ["model_d_urban.evaluate", geometry, job["checkpoint"], *common, *device]
        if stage == "development":
            cmd += ["--development-plan", job["plan"], "--town", job["town"]]
            if job.get("held_green"):
                cmd.append("--held-green")
        return cmd
    if stage == "collect":
        return ["model_d_urban.scurve", "collect", job["plan"], job["town"], *common]
    if stage == "fit":
        cmd = ["model_d_urban.scurve", "fit", *checkpoint, "--data", job["data"],
               "--output", output, "--epochs", str(job["budget"]), *device]
    elif stage == "protected":
        cmd = ["model_d_urban.train_protected", *checkpoint, "--supervised-result", job["supervised"],
               "--plan", job["plan"], "--town", job["town"], "--demonstrations", job["data"],
               "--rounds", str(job["budget"]), *common, *device]
        # Match the guarded retry that produced the selected Urban checkpoint.
        cmd += ["--visual-lr", "0.000003", "--actor-lr", "0.00001", "--critic-lr", "0.0001"]
    else:
        raise ValueError("Choose a supported Urban stage")
    return cmd + (["--resume"] if resume else [])


def run_directory(job):
    path = Path(job["output"])
    if job["stage"] in EVALUATIONS:
        return path / ("straight" if job["stage"] == "straight" else "s_curve")
    return path


class UrbanMonitor(Monitor):
    def __init__(self, root, *, embedded=False):
        self.stage = tk.StringVar(value=next(iter(STAGES)))
        self.town = tk.StringVar(value="Town02_Opt")
        self.port = tk.StringVar(value="28480")
        self.preset = tk.StringVar(value=next(iter(CHECKPOINTS)))
        self.held_green = tk.BooleanVar(value=False)
        self.job = None
        self.worker_pid = None
        self.log_offset = 0
        self.detached_finished = False
        super().__init__(root, embedded=embedded)
        self.root.title("Model D Urban monitor")
        self.checkpoint.set(str(CHECKPOINTS[self.preset.get()]))
        self.validation.set(str(ROUTE_PLAN))
        self.perception.set(str(SUPERVISED_RESULT))
        self.dataset.set(str(DEMONSTRATIONS))
        self.device.set("cpu")
        self._stage_changed()

    def _attach_default(self):
        result = URBAN / "evaluation/protected_best/straight"
        if (result / "summary.json").is_file():
            self._set_run(result)

    def _build(self):
        super()._build()
        outer = self.root.winfo_children()[0]
        header, config, controls, pipeline = outer.winfo_children()[:4]
        header.winfo_children()[0].configure(text="Model D Urban")
        for widget in config.winfo_children():
            widget.destroy()
        for widget in (*controls.winfo_children(), *pipeline.winfo_children()):
            widget.pack_forget()
        row = ttk.Frame(config)
        row.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        ttk.Label(row, text="Stage").pack(side="left")
        stage = ttk.Combobox(row, textvariable=self.stage, values=tuple(STAGES), state="readonly", width=33)
        stage.pack(side="left", padx=6)
        stage.bind("<<ComboboxSelected>>", self._stage_changed)
        ttk.Label(row, text="Device").pack(side="left", padx=(14, 3))
        ttk.Combobox(row, textvariable=self.device, values=("cpu", "cuda"), width=6,
                     state="readonly").pack(side="left")
        self.town_controls = ttk.Frame(row)
        ttk.Label(self.town_controls, text="Town").pack(side="left", padx=(14, 3))
        ttk.Entry(self.town_controls, textvariable=self.town, width=15).pack(side="left")
        self.port_controls = ttk.Frame(row)
        ttk.Label(self.port_controls, text="CARLA port").pack(side="left", padx=(14, 3))
        ttk.Entry(self.port_controls, textvariable=self.port, width=7).pack(side="left")
        self.budget_controls = ttk.Frame(row)
        self.budget_label = ttk.Label(self.budget_controls)
        self.budget_label.pack(side="left", padx=(14, 3))
        ttk.Entry(self.budget_controls, textvariable=self.steps_budget, width=7).pack(side="left")

        self._path_row(config, "Output root", self.output, self._pick_output, row=1)
        self._path_row(config, "Checkpoint", self.checkpoint, self._pick_checkpoint, row=2)
        preset = ttk.Combobox(config, textvariable=self.preset, values=tuple(CHECKPOINTS), state="readonly", width=24)
        preset.grid(row=3, column=1, sticky="w", padx=4, pady=2)
        preset.bind("<<ComboboxSelected>>", lambda _: self.checkpoint.set(str(CHECKPOINTS[self.preset.get()])))
        self._path_row(config, "Route plan", self.validation, lambda: self._pick_file(self.validation, "Urban route plan"), row=4)
        self._path_row(config, "Expert data", self.dataset, lambda: self._pick_dir(self.dataset, "Urban demonstrations"), row=5)
        self._path_row(config, "Gate result", self.perception, lambda: self._pick_file(self.perception, "Supervised development result"), row=6)
        ttk.Checkbutton(config, text="Hold signals green for tracking evaluation", variable=self.held_green).grid(
            row=7, column=1, sticky="w", padx=4, pady=2)
        self.form_rows = {index: config.grid_slaves(row=index) for index in range(2, 8)}
        self.start_button.configure(text="Run evaluation")
        self.start_button.pack(side="left")
        self.pause_button.configure(text="Pause safely")
        self.pause_button.pack(side="left", padx=5)
        self.resume_button.configure(text="Resume saved run")
        self.resume_button.pack(side="left")
        self.open_button = ttk.Button(controls, text="Open run…", command=self._open_run)
        self.open_button.pack(side="left", padx=5)
        self.new_output = ttk.Button(controls, text="New output", command=self._new_output)
        self.new_output.pack(side="left", padx=(0, 5))
        ttk.Button(controls, text="Inspect live frame", command=self.inspect_live).pack(side="left")
        ttk.Label(pipeline, textvariable=self.pipeline_status).pack(side="left")

    def _stage_changed(self, _=None):
        stage = STAGES[self.stage.get()]
        visible = {2, 3} if stage != "collect" else set()
        if stage in {"development", "collect", "protected"}:
            visible.add(4)
        if stage in {"fit", "protected"}:
            visible.add(5)
        if stage == "protected":
            visible.add(6)
        if stage == "development":
            visible.add(7)
        for index, widgets in self.form_rows.items():
            for widget in widgets:
                widget.grid() if index in visible else widget.grid_remove()
        for controls in (self.town_controls, self.port_controls, self.budget_controls):
            controls.pack_forget()
        if stage in {"development", "collect", "protected"}:
            self.town_controls.pack(side="left")
        if stage != "fit":
            self.port_controls.pack(side="left")
        if stage in {"fit", "protected"}:
            self.budget_label.configure(text="Epochs" if stage == "fit" else "512-step rollouts")
            self.steps_budget.set("5" if stage == "fit" else "128")
            self.budget_controls.pack(side="left")
            default = "Migrated policy" if stage == "fit" else "Supervised policy"
            if self.checkpoint.get() in {str(path) for path in CHECKPOINTS.values()}:
                self.preset.set(default)
                self.checkpoint.set(str(CHECKPOINTS[default]))
        self.start_button.configure(text="Run evaluation" if stage in EVALUATIONS else "Start stage")
        self._new_output()

    def _new_output(self):
        stage = STAGES[self.stage.get()]
        self.output.set(str(URBAN / "monitor_runs" / f"{stage}_{datetime.now():%Y%m%d_%H%M%S_%f}"))

    def _form_job(self):
        stage = STAGES[self.stage.get()]
        path = Path(self.output.get()).expanduser().resolve()
        if URBAN not in path.parents:
            raise ValueError(f"Choose an output folder inside {URBAN}")
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Choose an empty output folder or open an existing run")
        port = int(self.port.get()) if stage != "fit" else 28480
        budget = int(self.steps_budget.get()) if stage in {"fit", "protected"} else None
        if not 1024 <= port <= 65532 or (budget is not None and budget < 1):
            raise ValueError("Use a CARLA port from 1024 to 65532 and a positive training budget")
        job = dict(stage=stage, output=str(path), port=port, budget=budget, device=self.device.get(),
                   town=self.town.get().strip(), held_green=self.held_green.get())
        fields = {"checkpoint": self.checkpoint, "plan": self.validation,
                  "data": self.dataset, "supervised": self.perception}
        for key, variable in fields.items():
            value = variable.get().strip()
            job[key] = str(Path(value).expanduser().resolve()) if value else ""
        required = set() if stage == "collect" else {"checkpoint"}
        if stage in {"development", "collect", "protected"}:
            required.add("plan")
        if stage == "protected":
            required.add("supervised")
        for key in required:
            if not Path(job[key]).is_file():
                raise ValueError(f"Choose the {key} file")
        if stage in {"fit", "protected"} and (not job["data"] or not Path(job["data"]).is_dir()):
            raise ValueError("Choose the expert demonstration folder")
        if stage == "protected":
            result = read(Path(job["supervised"]), {})
            if result.get("passed") is not False or not result.get("checkpoint_unchanged"):
                raise ValueError("Protected PPO requires a completed, failed supervised development evaluation")
            if result.get("plan", {}).get("checkpoint_sha256") != sha256(Path(job["checkpoint"])):
                raise ValueError("Choose the supervised checkpoint recorded in the gate result")
        return job

    def _active(self):
        if self.process is not None:
            return self.process.poll() is None
        return bool(self.worker_pid and active_pid(self.worker_pid))

    def start(self):
        if self._active():
            return
        try:
            self._start_job(self._form_job())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not start Urban worker", str(exc))

    def _start_job(self, job, resume=False, load_state=False):
        run = run_directory(job)
        run.mkdir(parents=True, exist_ok=True)
        marker = run / "STOP"
        if resume:
            marker.unlink()
        executable = str(CUDA_PYTHON)
        command = [executable, "-B", "-u", "-m", *worker_args(job, load_state)]
        try:
            with (run / "worker.log").open("ab") as log:
                self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                                stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            if resume:
                marker.touch()
            raise
        self._attach_run(run, job, self.process.pid)
        write_atomic(run / "monitor_run.json", {"job": job, "worker_pid": self.process.pid})
        self.status.set("Worker running")

    def _attach_run(self, run, job=None, pid=None):
        self.job, self.worker_pid = job, pid
        self.log_offset = 0
        self.detached_finished = False
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.pipeline_status.set("Waiting for saved results")
        self.supervised_status.set("")
        self._set_run(run)
        if job and job.get("checkpoint"):
            self.checkpoint.set(job["checkpoint"])

    def _open_run(self):
        if self._active():
            return
        directory = filedialog.askdirectory(initialdir=URBAN, title="Open an Urban run folder")
        if not directory:
            return
        run = Path(directory).resolve()
        if URBAN not in run.parents:
            messagebox.showwarning("Select an Urban run folder", str(URBAN))
            return
        metadata = run / "monitor_run.json"
        has_metadata = metadata.is_file()
        saved = read(metadata) if has_metadata else {}
        if has_metadata:
            if not isinstance(saved, dict):
                messagebox.showerror("Invalid Urban run", f"Could not read the monitor metadata in {run}.")
                return
            job = saved.get("job")
            if (not isinstance(job, dict) or job.get("stage") not in STAGES.values()
                    or not isinstance(job.get("output"), str) or not job["output"].strip()):
                messagebox.showerror("Invalid Urban run", "The monitor metadata needs a valid stage and output path.")
                return
            try:
                saved_run = run_directory(job).resolve()
            except (OSError, ValueError, RuntimeError) as error:
                messagebox.showerror("Invalid Urban run", str(error))
                return
            if saved_run != run:
                messagebox.showerror("Run moved", "The saved run path differs from this folder")
                return
        self.process = None
        self._attach_run(run, saved.get("job"), saved.get("worker_pid"))
        self.status.set("Viewing saved results")

    def pause(self):
        if self._active() and self.job and self.job["stage"] not in EVALUATIONS:
            super().pause()
            boundary = {"collect": "episode", "fit": "epoch", "protected": "rollout"}[self.job["stage"]]
            self.status.set(f"Pause requested after the current {boundary}")

    def resume(self):
        if self._active() or not self.job or self.job["stage"] in EVALUATIONS:
            return
        marker = self.run_dir / "STOP"
        if not marker.is_file():
            return
        checkpoint = {"fit": "resume.pt", "protected": "resume.zip"}.get(self.job["stage"])
        committed = bool(checkpoint and (self.run_dir / checkpoint).exists())
        if self.job["stage"] == "protected" and not committed:
            messagebox.showinfo("No protected checkpoint", "Start a new protected run if it paused before initialization finished.")
            return
        try:
            # Collection continues from its episode files. Fitting before epoch one can restart safely.
            self._start_job(self.job, resume=True, load_state=committed)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not resume Urban worker", str(exc))

    def _inspect_worker(self, checkpoint, snapshot, sample_index=0):
        command = [str(CUDA_PYTHON), "-B", "-m", "model_d_urban.monitor", "inspect",
                   "--checkpoint", checkpoint, "--snapshot", str(snapshot)]
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=180)
            self.events.put(json.loads(result.stdout.splitlines()[-1]) if result.returncode == 0 else
                            {"event": "inspection_error", "text": result.stderr[-3000:]})
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            self.events.put({"event": "inspection_error", "text": str(exc)})

    def _poll_live(self):
        super()._poll_live()
        if self.run_dir is None:
            return
        try:
            with np.load(self.run_dir / "live.npz", allow_pickle=False) as data:
                self.live_detail.set(f"Speed {float(data['speed_mps']):.1f} m/s  ·  Wheels "
                                     f"{float(data['front_left_deg']):+.1f}° / {float(data['front_right_deg']):+.1f}°  ·  "
                                     f"Yaw {float(data['yaw_rate_deg_s']):+.1f}°/s  ·  {data['command'].item()}  ·  "
                                     f"{float(data['progress_m']):.1f}/{float(data['route_m']):.1f} m")
        except (OSError, KeyError, ValueError):
            pass

    def _poll_status(self):
        if self.run_dir is None:
            return
        summary = read(self.run_dir / "summary.json", {})
        fit = read(self.run_dir / "fit.json", {})
        history = read(self.run_dir / "history.json", [])
        if summary:
            self.pipeline_status.set("  ·  ".join(f"{side}: {row['live']['goals']}/{row['live']['valid']} live, "
                                                   f"{row['fixed']['goals']}/{row['fixed']['valid']} fixed"
                                                   for side, row in summary["categories"].items()))
        elif history:
            self.steps.set(f"{history[-1]['round'] * 512:,}")
            best = read(self.run_dir / "best.json", {}).get("dev", {}).get("directions", {})
            self.pipeline_status.set("Best development  ·  " + "  ·  ".join(
                f"{side}: {row['goals']}/{row['valid']}" for side, row in best.items()))
            terminal = read(self.run_dir / "completion.json", {}).get("stopped_by")
            self.supervised_status.set(f"Protected PPO  ·  {terminal.replace('_', ' ') if terminal else 'development checks in progress'}")
        elif fit:
            self.supervised_status.set(f"Epoch {len(fit['epochs'])}  ·  Selected epoch {fit['best_epoch']}")

    def _poll(self):
        while True:
            try:
                self._track_event(self.events.get_nowait())
            except queue.Empty:
                break
        if self.run_dir and (self.run_dir / "worker.log").is_file():
            with (self.run_dir / "worker.log").open("rb") as log:
                log.seek(self.log_offset)
                for line in iter(log.readline, b""):
                    if not line.endswith(b"\n"):
                        break
                    self.log_offset = log.tell()
                    message = line.decode("utf-8", errors="replace").rstrip()
                    try:
                        event = json.loads(message)
                    except ValueError:
                        event = None
                    if isinstance(event, dict):
                        self._track_event(event)
                    elif message:
                        self._append(message)
        self._poll_live()
        self._poll_status()
        active = self._active()
        training = self.job and self.job["stage"] not in EVALUATIONS
        stopped = bool(self.run_dir and (self.run_dir / "STOP").is_file())
        self.start_button.configure(state="disabled" if active else "normal")
        self.open_button.configure(state="disabled" if active else "normal")
        self.new_output.configure(state="disabled" if active else "normal")
        self.pause_button.configure(state="normal" if active and training and not stopped else "disabled")
        self.resume_button.configure(state="normal" if training and stopped and not active else "disabled")
        if self.worker_pid and not active and not self.detached_finished:
            message = "Paused at a saved boundary" if stopped else "Worker exited"
            if self.process is not None and self.process.returncode:
                message = f"Worker exited with code {self.process.returncode}"
            self.status.set(message)
            self.detached_finished = True
        self.root.after(500, self._poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        from .protected_ppo import ProtectedPPO
        print(json.dumps(_inspection(args.checkpoint, args.snapshot, model_loader=ProtectedPPO.load), allow_nan=False))
        return
    if tk is None:
        parser.error("Launch the Urban monitor with .venv\\Scripts\\python.exe to use Tk")
    root = tk.Tk()
    UrbanMonitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
