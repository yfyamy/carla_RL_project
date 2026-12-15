"""Continuation monitor for Model D straight/curved-road PPO stages.

Run with ``python -m model_d.phase2_monitor``. Training remains in a separate
worker process; the STOP marker is consumed at a safe rollout/checkpoint edge.
"""
from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import monitor as base

ROOT = base.ROOT
CONTINUATIONS = ROOT / "model_d" / "continuations"
STAGES = ("straight", "gentle", "moderate", "sharp", "s_curve", "mixed")


class Phase2Monitor(base.Monitor):
    """Reuse Model D's existing camera, activation, saliency and event views."""

    def __init__(self, root: tk.Tk, *, embedded=False):
        self.stage = tk.StringVar(value="straight")
        self.seed = tk.StringVar(value="42")
        self.parent_checkpoint = tk.StringVar(value=str(
            ROOT / "model_d" / "preserved" / "baseline_73728" / "runs" / "driving" / "best.zip"
        ))
        self.split = tk.StringVar(value="dev")
        self.geometry_progress = tk.StringVar(value="Geometry results: awaiting evaluation")
        self.early_stop = tk.StringVar(value="Early stopping: waiting for run")
        self.training_run_dir: Path | None = None
        self.evaluation_run_dir: Path | None = None
        self.streamed_geometry = None
        super().__init__(root, embedded=embedded)
        self.training_run_dir = self.run_dir
        self.series["checkpoint_progress"] = []
        self.root.title("Model D · Phase 2 continuation")
        self.root.geometry("1320x900")
        self._install_phase2_controls()
        self.root.after(300, self._poll_phase2_status)

    def _attach_default(self):
        """Attach the latest phase-2 run, never the archived baseline run."""
        if not CONTINUATIONS.is_dir():
            return
        candidates = [path for path in CONTINUATIONS.iterdir() if path.is_dir() and (path / "status.json").is_file()]
        if candidates:
            path = max(candidates, key=lambda item: item.stat().st_mtime)
            self._set_run(path)
            self.training_run_dir = path
            self.external_events = path / "events.jsonl"

    def _install_phase2_controls(self):
        children = self.root.winfo_children()
        outer = children[0]
        frames = [widget for widget in outer.winfo_children() if isinstance(widget, ttk.LabelFrame)]
        run_frame = frames[0]
        parent_row = ttk.Frame(run_frame)
        parent_row.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ttk.Label(parent_row, text="Parent checkpoint", width=16).pack(side="left")
        ttk.Entry(parent_row, textvariable=self.parent_checkpoint).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(parent_row, text="Browse…", command=self._pick_parent).pack(side="left")

        controls = ttk.LabelFrame(outer, text="Phase 2 continuation", padding=7)
        # Insert above the legacy training controls; their camera/inspection
        # area remains available below.
        controls.pack(fill="x", before=outer.winfo_children()[2], pady=(0, 7))
        ttk.Label(controls, text="Stage").pack(side="left")
        ttk.Combobox(controls, textvariable=self.stage, values=STAGES, state="readonly", width=11).pack(side="left", padx=(4, 10))
        ttk.Label(controls, text="Seed").pack(side="left")
        ttk.Entry(controls, textvariable=self.seed, width=7).pack(side="left", padx=(4, 10))
        ttk.Label(controls, text="New transitions").pack(side="left")
        ttk.Entry(controls, textvariable=self.steps_budget, width=10).pack(side="left", padx=(4, 10))
        ttk.Label(controls, text="Evaluation split").pack(side="left")
        ttk.Combobox(controls, textvariable=self.split, values=("dev", "test"), state="readonly", width=7).pack(side="left", padx=4)
        self.start_button.configure(text="Start / resume stage", command=self.start_phase2)
        self.pause_button.configure(text="Pause / stop safely", command=self.pause_phase2)
        self.resume_button.configure(text="Resume", command=self.resume_phase2)
        ttk.Button(controls, text="Evaluate (dev)", command=self.evaluate_phase2).pack(side="left", padx=4)
        # Disable legacy one-click full-study/evaluation controls so every
        # launch in this window has explicit phase-2 stage and parent settings.
        for widget in outer.winfo_children():
            if not isinstance(widget, ttk.Frame):
                continue
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button) and child.cget("text") in {
                    "Start / resume full study", "Pause full study", "Evaluate checkpoint"
                }:
                    child.configure(state="disabled")
        progress = ttk.Label(outer, textvariable=self.early_stop, wraplength=1200)
        progress.pack(fill="x", before=outer.winfo_children()[3], pady=(0, 3))
        geometry = ttk.Label(outer, textvariable=self.geometry_progress, wraplength=1200)
        geometry.pack(fill="x", before=outer.winfo_children()[3], pady=(0, 6))

    def _pick_parent(self):
        path = filedialog.askopenfilename(title="Select parent Model D checkpoint", initialdir=ROOT,
                                          filetypes=(("PPO checkpoints", "*.zip"), ("All files", "*.*")))
        if path:
            self.parent_checkpoint.set(path)
            self.checkpoint.set(path)

    def _validate_phase2(self):
        parent = Path(self.parent_checkpoint.get()).expanduser()
        try:
            seed = int(self.seed.get())
            steps = int(self.steps_budget.get())
        except ValueError:
            messagebox.showwarning("Invalid configuration", "Seed and transition budget must be integers.")
            return None
        if not parent.is_file():
            messagebox.showwarning("Choose parent", "Select an existing Model D PPO checkpoint.")
            return None
        if steps <= 0:
            messagebox.showwarning("Invalid budget", "New transitions must be a positive integer.")
            return None
        return parent, seed, steps

    def _phase2_command(self, subcommand, run_dir, parent, seed, steps, evaluation=False):
        command = [self._worker_python(), "-B", "-u", "-m", "model_d.continuation", subcommand,
                   str(run_dir), "--stage", self.stage.get(), "--parent", str(parent)]
        if evaluation:
            command.extend(("--port", "28450", "--monitor", "--split", self.split.get()))
        else:
            command.extend(("--seed", str(seed), "--steps", str(steps), "--port", "28450", "--monitor"))
        return command

    def _phase2_launch(self, command):
        self._launch(command)
        if self.process is not None and self.process.poll() is None:
            self.external_events = self.run_dir / "events.jsonl"
            self.external_offset = 0

    def start_phase2(self):
        if self.process is not None and self.process.poll() is None:
            self.status.set("Wait for the active continuation worker before starting another")
            return
        values = self._validate_phase2()
        if values is None:
            return
        parent, seed, steps = values
        run_dir = Path(self.output.get()).expanduser()
        if run_dir == CONTINUATIONS or CONTINUATIONS not in run_dir.parents:
            run_dir = CONTINUATIONS / f"{self.stage.get()}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            self.output.set(str(run_dir))
        self._set_run(run_dir)
        self.training_run_dir = run_dir
        # Continuation CLI verifies the committed parent and existing stage.
        # A pause marker is removed only after its worker has exited.
        if self.process is not None and self.process.poll() is None:
            return
        stop = run_dir / "STOP"
        if stop.exists():
            stop.unlink()
        command = self._phase2_command("train", run_dir, parent, seed, steps)
        self.checkpoint.set(str(parent))
        self._phase2_launch(command)

    def pause_phase2(self):
        if not self.run_dir:
            return
        if self.process is None or self.process.poll() is not None:
            self.status.set("No active worker; the saved run is already safe")
            return
        (self.run_dir / "STOP").write_text("safe pause/stop requested from Phase 2 monitor\n", encoding="utf-8")
        self.status.set("Pause/stop requested · waiting for rollout/checkpoint boundary; resume remains available")
        self.pause_button.configure(state="disabled")

    def resume_phase2(self):
        if self.process is not None and self.process.poll() is None:
            self.status.set("Waiting for the worker to reach its safe stop boundary")
            return
        values = self._validate_phase2()
        if values is None:
            return
        parent, seed, steps = values
        run_dir = self.run_dir or Path(self.output.get()).expanduser()
        marker = run_dir / "STOP"
        if not marker.is_file():
            self.status.set("No paused continuation found; use Start / resume stage")
            return
        marker.unlink()
        self._set_run(run_dir)
        self.training_run_dir = run_dir
        self.checkpoint.set(str(parent))
        self._phase2_launch(self._phase2_command("train", run_dir, parent, seed, steps))

    def evaluate_phase2(self):
        if self.process is not None and self.process.poll() is None:
            self.status.set("Wait for the active worker to finish or pause before evaluation")
            return
        values = self._validate_phase2()
        if values is None:
            return
        parent, seed, steps = values
        run_dir = self.training_run_dir or self.run_dir or Path(self.output.get()).expanduser()
        if not run_dir.exists():
            messagebox.showwarning("Choose run", "Select an existing continuation run folder to evaluate.")
            return
        selected_checkpoint = Path(self.checkpoint.get()).expanduser()
        if not selected_checkpoint.is_file():
            selected_checkpoint = parent
        evaluation_dir = run_dir / "evaluations" / f"{self.split.get()}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.evaluation_run_dir = evaluation_dir
        self.run_dir = evaluation_dir
        self.run_text.set(f"Training: {run_dir} · Evaluation: {evaluation_dir}")
        self._phase2_launch(self._phase2_command("evaluate", evaluation_dir, selected_checkpoint, seed, steps, evaluation=True))

    def _poll_phase2_status(self):
        status_dir = self.training_run_dir or self.run_dir
        if status_dir:
            try:
                state = json.loads((status_dir / "status.json").read_text(encoding="utf-8"))
                best = state.get("best_path")
                if best:
                    best_path = Path(best)
                    if not best_path.is_absolute():
                        best_path = self.run_dir / best_path
                    if best_path.is_file():
                        self.checkpoint.set(str(best_path))
                stale = state.get("stale")
                reason = state.get("stop_reason") or "—"
                wall_seconds = max(0, int(state.get("wall_seconds", 0)))
                elapsed = f"{wall_seconds // 3600:02d}:{(wall_seconds % 3600) // 60:02d}:{wall_seconds % 60:02d}"
                self.early_stop.set(
                    f"Stage {state.get('stage', self.stage.get())} · {state.get('status', 'unknown')} · "
                    f"step {state.get('steps', 0):,}/{state.get('budget', 0):,} · best step {state.get('best_step', '—')} · "
                    f"stale evaluations {stale if stale is not None else '—'} · elapsed {elapsed} · stop reason {reason}"
                )
                if state.get("status") in {"paused", "stopped", "early_stopped", "completed"}:
                    self.status.set(str(state.get("stop_reason") or state.get("status")))
            except (OSError, ValueError, TypeError):
                pass
        self._geometry_from_eval(status_dir)
        if (self.evaluation_run_dir is not None and self.process is not None
                and self.process.poll() is not None):
            self.run_dir = self.training_run_dir
            self.evaluation_run_dir = None
            if self.run_dir:
                self.run_text.set(str(self.run_dir))
                self.external_events = self.run_dir / "events.jsonl"
                self.external_offset = (self.external_events.stat().st_size
                                        if self.external_events.exists() else 0)
        self.root.after(1000, self._poll_phase2_status)

    def _track_event(self, event):
        if event.get("event", event.get("kind")) == "evaluation":
            geometry = event.get("geometry", {})
            rows = [geometry[key] for key in ("straight", "left", "right")
                    if isinstance(geometry.get(key), dict)]
            if rows:
                event = dict(event)
                event["completion"] = sum(float(row.get("completion", 0.)) for row in rows) / len(rows)
                event["progress"] = sum(float(row.get("progress", 0.)) for row in rows) / len(rows)
                event["checkpoint_progress"] = sum(float(row.get("checkpoint_score", 0.)) for row in rows) / (5. * len(rows))
                self.streamed_geometry = geometry
                self._display_geometry(geometry)
        super()._track_event(event)

    def _draw_chart(self):
        canvas = self.chart
        canvas.delete("all")
        width = canvas.winfo_width()
        colors = {"reward": "#e7b66a", "completion": "#86c69a", "progress": "#83b6ed",
                  "checkpoint_progress": "#d38be8"}
        for index, (key, values) in enumerate(self.series.items()):
            color = colors.get(key, "#ddddda")
            y = 8 + 35 * index
            canvas.create_text(8, y, text=key.replace("_", " ").title(), fill=color, anchor="w")
            if len(values) < 2 or width < 120:
                continue
            low, high = (min(values), max(values)) if key == "reward" else (0., 1.)
            scale = max(high - low, 1e-6)
            points = [coordinate for j, value in enumerate(values)
                      for coordinate in (8 + j * (width - 16) / (len(values) - 1),
                                         y + 27 - 18 * (value - low) / scale)]
            canvas.create_line(*points, fill=color, width=2)

    def _geometry_from_eval(self, status_dir):
        if self.streamed_geometry:
            self._display_geometry(self.streamed_geometry)
            return
        try:
            state = json.loads((status_dir / "status.json").read_text(encoding="utf-8"))
            result = state.get("latest_evaluation") or {}
            # Continuation status stores the category mapping directly, while
            # streamed evaluation events wrap it under ``geometry``.
            geometries = result.get("geometry", result.get("geometries", result))
            if not geometries:
                return
            self._display_geometry(geometries)
        except (OSError, ValueError, TypeError):
            pass

    def _display_geometry(self, geometries):
        rows = []
        for name in ("straight", "left", "right"):
            item = geometries.get(name)
            if not isinstance(item, dict):
                continue
            goals = item.get("goals", "—")
            attempts = item.get("attempts", "—")
            completion = item.get("completion")
            completion = f"{float(completion):.1%}" if isinstance(completion, (int, float)) else str(completion or "—")
            progress = item.get("progress", "—")
            checkpoints = item.get("checkpoint_score", "—")
            rows.append(f"{name}: {completion} completion · {goals} goals · {attempts} attempts · route progress {progress} · checkpoints {checkpoints}/5")
        if rows:
            self.geometry_progress.set("Per geometry · " + " | ".join(rows))


def main():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Phase 2 monitor needs a graphical desktop: {exc}")
        return
    Phase2Monitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
