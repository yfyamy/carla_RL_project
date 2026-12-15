"""Small Tk monitor for Model B's independent study process.

Run from the repository root with ``python -m model_b.ui.monitor``.  The
trainer remains a separate process so closing the window cannot interrupt a
checkpoint write.  Worker status is consumed from JSON-lines stdout and the
results directory is also tailed for resumed sessions.
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from PIL import Image, ImageTk
except ImportError:  # camera preview is optional
    Image = ImageTk = None

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "model_b" / "results"
RUNS = ROOT / "model_b" / "runs"
TEACHER = RUNS / "teacher_qualification" / "qualification.json"


class Monitor:
    def __init__(self, root: tk.Tk, *, embedded=False):
        self.root = root
        self.embedded = embedded
        root.title("Model B · Training monitor")
        root.geometry("1240x850")
        root.minsize(1030, 730)
        self.process = None
        self.reader = None
        self.events: queue.Queue = queue.Queue()
        self.paused = False
        self.attached = False
        self.run_dir: Path | None = None
        self.event_offset = 0
        self.event_partial = b""
        self.seed = tk.StringVar(value="42")
        self.iterations = tk.StringVar(value="5")
        self.port = tk.StringVar(value="28330")
        self.device = tk.StringVar(value="cpu")
        self.cuda_available = False
        self.device_choices = ["cpu"]
        try:
            import torch
            self.cuda_available = bool(torch.cuda.is_available())
            if self.cuda_available:
                self.device_choices.append("cuda")
        except Exception:
            pass
        self.live_detail = tk.StringVar(value="Navigation: —   Action: —   Speed: —")
        self.checkpoint = tk.StringVar()
        self.status = tk.StringVar(value="Ready")
        self.progress = tk.StringVar(value="—")
        self.reward = tk.StringVar(value="—")
        self.completions = tk.StringVar(value="—")
        self.errors = tk.StringVar(value="—")
        self.value = tk.StringVar(value="Value / saliency: waiting for inspector")
        self.run_label = tk.StringVar(value="No run attached")
        self.teacher_status = tk.StringVar(value="Teacher qualification: checking…")
        self.criteria = tk.StringVar(value=(
            "Study criteria (read only): teacher record must be qualified; each straight evaluation needs 24 valid trials, "
            "at least 22 goals, and no collision/lane departure/off-road; left and right strata each need 7 goals. "
            "RGB gate: at least 24 matched pairs, net goal advantage ≥20% and ≥5 net live-only goals, with action delta ≥0.05 "
            "on at least 75% of pairs."))
        self.final_eval = tk.BooleanVar(value=False)
        self.fixed_image = tk.BooleanVar(value=False)
        self._build()
        self._refresh_teacher_status()
        self._attach_existing_default()
        root.after(150, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _attach_existing_default(self):
        """Pick up an already-running default seed run instead of starting a duplicate."""
        folder = RUNS / "seed_42"
        try:
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        state = str(status.get("status", status.get("state", ""))).lower()
        if state not in {"running", "starting", "evaluating", "paused"}:
            return
        self.run_dir = folder
        self.attached = True
        self.run_label.set(str(folder))
        self._poll_status()
        self._append(f"Attached to existing study: {folder}")

    def _build(self):
        if not self.embedded:
            style = ttk.Style(self.root)
            style.theme_use("clam")
            style.configure("TFrame", background="#17191b")
            style.configure("TLabel", background="#17191b", foreground="#eeeeea", font=("Segoe UI", 10))
            style.configure("TButton", padding=7)
            style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
            style.configure("Value.TLabel", font=("Segoe UI", 15, "bold"), foreground="#e7b66a")
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="Model B training", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status).pack(side="right")

        actions = ttk.Frame(outer, padding=(0, 14))
        actions.pack(fill="x")
        self.start_button = ttk.Button(actions, text="Start training", command=self.start)
        self.start_button.pack(side="left")
        self.pause_button = ttk.Button(actions, text="Pause safely", command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=6)
        self.resume_button = ttk.Button(actions, text="Resume", command=self.resume, state="disabled")
        self.resume_button.pack(side="left")
        ttk.Button(actions, text="Evaluate checkpoint", command=self.evaluate).pack(side="left", padx=6)
        ttk.Button(actions, text="Inspect live frame", command=self.inspect_live).pack(side="left", padx=6)
        ttk.Button(actions, text="Choose checkpoint…", command=self.choose_checkpoint).pack(side="left")
        ttk.Label(actions, textvariable=self.checkpoint).pack(side="left", padx=10, fill="x", expand=True)
        eval_options = ttk.Frame(outer)
        eval_options.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(eval_options, text="Final held out town", variable=self.final_eval).pack(side="left")
        ttk.Checkbutton(eval_options, text="Fixed image ablation", variable=self.fixed_image).pack(side="left", padx=12)
        run_options = ttk.Frame(outer)
        run_options.pack(fill="x", pady=(0, 9))
        ttk.Label(run_options, text="Seed").pack(side="left")
        ttk.Entry(run_options, textvariable=self.seed, width=8).pack(side="left", padx=(5, 12))
        ttk.Label(run_options, text="DAgger iterations").pack(side="left")
        ttk.Combobox(run_options, textvariable=self.iterations, values=tuple(str(i) for i in range(1, 7)),
                     width=4, state="readonly").pack(side="left", padx=(5, 12))
        ttk.Label(run_options, text="Device").pack(side="left")
        ttk.Combobox(run_options, textvariable=self.device, values=self.device_choices,
                     width=7, state="readonly").pack(side="left", padx=(5, 12))
        ttk.Label(run_options, text="Local port").pack(side="left")
        ttk.Entry(run_options, textvariable=self.port, width=7).pack(side="left", padx=(5, 12))
        ttk.Button(run_options, text="Attach to study / select run…", command=self.choose_run).pack(side="left")
        ttk.Label(run_options, textvariable=self.run_label, foreground="#a8aaab").pack(side="left", padx=10)
        gates = ttk.LabelFrame(outer, text="Read-only requirements", padding=(8, 5))
        gates.pack(fill="x", pady=(0, 8))
        ttk.Label(gates, textvariable=self.teacher_status, wraplength=1180).pack(anchor="w")
        ttk.Label(gates, textvariable=self.criteria, wraplength=1180).pack(anchor="w", pady=(3, 0))

        cards = ttk.Frame(outer)
        cards.pack(fill="x", pady=(0, 12))
        for title, var in (("Steps", self.progress), ("Mean reward", self.reward),
                           ("Completions", self.completions), ("Errors", self.errors)):
            card = ttk.LabelFrame(cards, text=title, padding=10)
            card.pack(side="left", fill="x", expand=True, padx=(0, 8))
            ttk.Label(card, textvariable=var, style="Value.TLabel").pack(anchor="w")

        panes = ttk.Panedwindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left = ttk.Frame(panes, padding=8)
        right = ttk.Frame(panes, padding=8)
        panes.add(left, weight=3)
        panes.add(right, weight=2)
        ttk.Label(left, text="Live camera · training controls").pack(anchor="w", pady=(0, 6))
        self.camera = tk.Label(left, text="Camera frames appear when the worker publishes them.",
                               bg="#090a0b", fg="#aaa", height=18)
        self.camera.pack(fill="both", expand=True)
        self.maps_label = tk.Label(left, text="Inspect a checkpoint against a live frame to view CNN and saliency maps.",
                                   bg="#17191b", fg="#aaa", anchor="w")
        self.maps_label.pack(fill="x", pady=(6, 0))
        control_row = ttk.Frame(left, padding=(0, 8))
        control_row.pack(fill="x")
        ttk.Label(control_row, text="Pause and resume at checkpoint boundaries using the controls above.").pack(side="left")
        ttk.Label(control_row, textvariable=self.live_detail).pack(side="right")
        ttk.Label(right, text="Training events").pack(anchor="w", pady=(0, 6))
        self.log = tk.Text(right, bg="#0d0f10", fg="#ddddda", insertbackground="white",
                           relief="flat", wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        ttk.Label(right, textvariable=self.value, wraplength=360).pack(anchor="w", pady=(8, 0))

    def _command(self, mode="train", checkpoint=None):
        if self.run_dir is None:
            stamp = time.strftime("run_%Y%m%d_%H%M%S")
            self.run_dir = RUNS / stamp
        cmd = [sys.executable, "-m", "model_b.study", "--seed", self.seed.get(),
               "--output", str(self.run_dir), "--iterations", self.iterations.get(),
               "--device", self.device.get(), "--port", self.port.get(),
               "--teacher", str(TEACHER), "--monitor"]
        if mode == "evaluate":
            cmd += ["--evaluate", str(checkpoint)]
            if self.final_eval.get():
                cmd.append("--final")
            if self.fixed_image.get():
                cmd.append("--fixed-image")
        return cmd

    def _launch(self, mode="train", checkpoint=None):
        if self.process and self.process.poll() is None:
            messagebox.showinfo("Already running", "A Model B worker is already active.")
            return
        self.run_dir = self.run_dir or RUNS / time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if mode == "train" and not self._restore_run_config():
            return
        self.event_offset = 0
        stop_file = self.run_dir / "STOP"
        if mode == "train" and self._worker_active():
            messagebox.showinfo("Study still active", "The selected study process has not exited yet. Wait for it to stop before resuming or starting another worker.")
            return
        if mode == "train" and stop_file.exists():
            stop_file.unlink()
        self.status.set("Starting worker…")
        try:
            self.process = subprocess.Popen(self._command(mode, checkpoint), cwd=ROOT,
                                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                            errors="replace", bufsize=1)
        except OSError as exc:
            self.status.set(f"Could not start: {exc}")
            return
        self.reader = threading.Thread(target=self._read_output, args=(self.process,), daemon=True)
        self.reader.start()
        self.attached = False
        self.start_button.configure(state="disabled")
        self.pause_button.configure(state="normal" if mode == "train" else "disabled")
        self.resume_button.configure(state="disabled")
        self._append(f"Launched: {' '.join(self._command(mode, checkpoint))}")

    def _read_output(self, process):
        for line in process.stdout:
            try:
                item = json.loads(line)
            except (ValueError, TypeError):
                item = {"kind": "log", "text": line.rstrip()}
            if "kind" not in item and "event" in item:
                item["kind"] = item["event"]
            self.events.put(item)

    def start(self):
        if not self._refresh_teacher_status():
            messagebox.showwarning("Teacher qualification required",
                                    f"Model B training requires a qualified teacher record at:\n{TEACHER}\n\n"
                                    "Run the teacher qualification workflow separately, then start this study.")
            return
        self.paused = False
        self._launch()

    def pause(self):
        if not self._worker_active():
            self.status.set("No active worker to pause")
            return
        if self.run_dir is None:
            return
        (self.run_dir / "STOP").write_text("pause requested by Model B monitor\n", encoding="utf-8")
        self.paused = True
        self.status.set("Pause requested · waiting for safe checkpoint")
        self.pause_button.configure(state="disabled")

    def resume(self):
        if self.run_dir is None:
            return
        if self._worker_active():
            self.status.set("Pause requested · waiting for study process to exit")
            return
        if not (self.run_dir / "STOP").exists():
            self.status.set("No STOP request found for this run")
            return
        if not self._refresh_teacher_status():
            messagebox.showwarning("Teacher qualification required", f"Qualified record missing or invalid:\n{TEACHER}")
            return
        self.paused = False
        self._launch()

    def _refresh_teacher_status(self):
        try:
            record = json.loads(TEACHER.read_text(encoding="utf-8"))
            qualified = bool(record.get("qualified"))
        except (OSError, ValueError, AttributeError):
            qualified = False
        if qualified:
            self.teacher_status.set(f"Teacher qualification: QUALIFIED · {TEACHER}")
        elif TEACHER.exists():
            self.teacher_status.set(f"Teacher qualification: record is not qualified · {TEACHER}")
        else:
            self.teacher_status.set(f"Teacher qualification: MISSING · {TEACHER}")
        return qualified

    def _restore_run_config(self):
        """Restore immutable settings when a selected output already has a study config."""
        if not self.run_dir:
            return True
        try:
            status = json.loads((self.run_dir / "status.json").read_text(encoding="utf-8"))
            config = status.get("config", {})
        except (OSError, ValueError):
            return True
        if not config:
            return True
        self.seed.set(str(config.get("seed", self.seed.get())))
        self.iterations.set(str(config.get("iterations", self.iterations.get())))
        saved_device = str(config.get("device", self.device.get()))
        if saved_device == "cuda" and not self.cuda_available:
            self.status.set("Saved run requires CUDA, which is unavailable to this interpreter")
            messagebox.showerror("Cannot resume on this device",
                                 "This run was configured for CUDA, but the selected Python interpreter has no available CUDA device.")
            return False
        if saved_device in self.device_choices:
            self.device.set(saved_device)
        self.run_label.set(f"{self.run_dir} · seed {self.seed.get()} · {self.iterations.get()} iterations · {self.device.get()}")
        return True

    def choose_run(self):
        folder = filedialog.askdirectory(title="Select a Model B run folder",
                                         initialdir=RUNS if RUNS.exists() else ROOT)
        if folder:
            self.run_dir = Path(folder)
            self.attached = True
            self.event_offset = 0
            self.event_partial = b""
            self.run_label.set(str(self.run_dir))
            self.process = None
            self.exit_reported = False
            self._poll_status()
            self._restore_run_config()
            self._append(f"Selected run folder: {self.run_dir}")

    def choose_checkpoint(self):
        path = filedialog.askopenfilename(title="Select Model B checkpoint",
                                          initialdir=RUNS if RUNS.exists() else ROOT,
                                          filetypes=(("Model checkpoints", "*.zip *.pt *.pth *.ckpt"),
                                                     ("All files", "*.*")))
        if path:
            self.checkpoint.set(path)

    def evaluate(self):
        selected = self.checkpoint.get().strip()
        if not selected:
            self.choose_checkpoint()
            selected = self.checkpoint.get().strip()
        if selected:
            self.run_dir = RUNS / time.strftime("evaluation_%Y%m%d_%H%M%S")
            self._launch("evaluate", selected)

    def inspect_live(self):
        selected = self.checkpoint.get().strip()
        snapshot = self.run_dir / "live.npz" if self.run_dir else None
        if not selected:
            messagebox.showinfo("Choose checkpoint", "Select a Model B compatible PPO checkpoint first.")
            return
        if snapshot is None or not snapshot.exists():
            messagebox.showinfo("No camera snapshot", "Start or select a monitored run with a live.npz snapshot first.")
            return
        command = [sys.executable, "-m", "model_b.ui.inspect", "--checkpoint", selected,
                   "--snapshot", str(snapshot)]
        self.value.set("CNN activations and pixel saliency: inspecting in separate worker…")
        threading.Thread(target=self._run_inspector, args=(command,), daemon=True).start()

    def _run_inspector(self, command):
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=180)
            if result.returncode:
                self.events.put({"kind": "inspection_error", "text": result.stderr[-3000:] or result.stdout[-3000:]})
                return
            self.events.put(json.loads(result.stdout.strip().splitlines()[-1]))
        except Exception as exc:
            self.events.put({"kind": "inspection_error", "text": str(exc)})

    def _append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _event(self, event):
        kind = event.get("kind", "log")
        if kind == "status":
            self.status.set(event.get("text", "Worker status"))
        elif kind in {"progress", "metrics", "training_metrics"}:
            step = event.get("step", event.get("steps", event.get("global_step", "—")))
            total = event.get("total_steps", event.get("target"))
            self.progress.set(f"{step:,}" + (f" / {total:,}" if isinstance(total, int) and total else "")
                              if isinstance(step, int) else str(step))
            reward = event.get("mean_reward", event.get("reward", event.get("episode_reward")))
            if reward is not None:
                self.reward.set(f"{reward:.3f}" if isinstance(reward, (int, float)) else str(reward))
        elif kind in {"episode", "completion", "evaluation"}:
            if "success" in event:
                self.completions.set(str(event["success"]))
            elif "completion" in event:
                self.completions.set(f"{float(event['completion']):.1%}")
            self._append(json.dumps(event, ensure_ascii=False))
        elif kind == "phase":
            self.status.set(str(event.get("phase", "Working")))
            self._append("Phase: " + str(event.get("phase", "unknown")))
        elif kind == "study_end":
            self.status.set(str(event.get("phase", "Finished")))
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled")
            self._append("Study finished: " + str(event.get("phase", "unknown")))
        elif kind in {"error", "exception"}:
            self.errors.set(str(event.get("text", event.get("error", "error"))))
            self._append("ERROR: " + self.errors.get())
        elif kind in {"camera", "telemetry"} and event.get("image"):
            self._show_camera(event["image"])
        elif kind in {"activation", "saliency", "value"}:
            self.value.set(f"{kind.title()}: {event.get('summary', event.get('value', 'updated'))}")
        elif kind == "inspection":
            layers = event.get("activations", {})
            layer_summary = ", ".join(f"{name}: {data['shape']} / |μ|={data['mean_abs']:.3g}"
                                       for name, data in layers.items()) or "no convolution layers found"
            steer = event.get("steering_saliency", {})
            value = event.get("value_saliency", {})
            self.value.set(f"CNN: {layer_summary}\nValue={event.get('value', float('nan')):.3f} · "
                           f"steer peak={steer.get('top_pixel')} · accel peak={event.get('acceleration_saliency', {}).get('top_pixel')} · "
                           f"critic peak={value.get('top_pixel')}")
            try:
                image_data = base64.b64decode(event["maps_png"])
                from io import BytesIO
                image = Image.open(BytesIO(image_data))
                self.maps_photo = ImageTk.PhotoImage(image)
                self.maps_label.configure(image=self.maps_photo, text="")
            except (KeyError, ValueError, OSError, AttributeError):
                self.maps_label.configure(text="Interpretability maps unavailable.", image="")
            self._append(f"Inspection: action={event.get('action_mean')} value={event.get('value')}")
        elif kind == "inspection_error":
            self.value.set("Inspection failed; see log.")
            self._append("Inspection error: " + event.get("text", "unknown error"))
        else:
            text = event.get("text") or json.dumps(event, ensure_ascii=False)
            if text:
                self._append(str(text))
        if kind in {"finished", "done"}:
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled")
            self.resume_button.configure(state="normal" if self.paused else "disabled")

    def _show_camera(self, encoded):
        if Image is None:
            return
        try:
            from io import BytesIO
            image = Image.open(BytesIO(base64.b64decode(encoded)))
            image.thumbnail((720, 480))
            self.photo = ImageTk.PhotoImage(image)
            self.camera.configure(image=self.photo, text="")
        except Exception as exc:
            self._append(f"Camera frame could not be decoded: {exc}")

    def _poll_live(self):
        """Read a complete atomic live.npz snapshot without touching the trainer."""
        if self.run_dir is None:
            return
        snapshot = self.run_dir / "live.npz"
        if not snapshot.exists():
            return
        try:
            import numpy as np
            with np.load(snapshot, allow_pickle=False) as data:
                rgb = data["rgb"]
                if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4):
                    rgb = np.transpose(rgb[:3], (1, 2, 0))
                if rgb.ndim == 3 and rgb.shape[-1] >= 3 and Image is not None:
                    image = Image.fromarray(np.asarray(rgb[..., :3], dtype=np.uint8))
                    image.thumbnail((720, 480))
                    self.photo = ImageTk.PhotoImage(image)
                    self.camera.configure(image=self.photo, text="")
                navigation = data["navigation"].reshape(-1).tolist() if "navigation" in data else []
                action = data["action"].reshape(-1).tolist() if "action" in data else []
                speed = float(data["speed_mps"].item()) if "speed_mps" in data else float("nan")
            nav = ", ".join(f"{float(v):.2f}" for v in navigation[:4]) or "—"
            if len(action) >= 2:
                steering = float(action[0])
                acceleration = float(action[1])
                pedal = f"brake {abs(acceleration):.2f}" if acceleration < 0 else f"throttle {acceleration:.2f}"
                act = f"steer {steering:.2f}, {pedal}"
            else:
                act = "—"
            self.live_detail.set(f"Navigation: {nav}   Action: {act}   Speed: {speed:.1f} m/s")
        except (OSError, ValueError, KeyError, ImportError):
            # The writer may be replacing the snapshot; try again next UI tick.
            pass

    def _poll_status(self):
        if self.run_dir is None:
            return
        status_path = self.run_dir / "status.json"
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            phase = status.get("phase") or status.get("status")
            if phase:
                self.status.set(str(phase))
            if "steps" in status:
                self.progress.set(f"{status['steps']:,}" if isinstance(status["steps"], int)
                                  else str(status["steps"]))
            for key, var in (("reward", self.reward), ("completion", self.completions),
                              ("error", self.errors)):
                if key in status:
                    var.set(str(status[key]))
        except (OSError, ValueError):
            pass

    def _worker_pid(self):
        status_path = self.run_dir / "status.json" if self.run_dir else None
        try:
            if status_path and status_path.exists():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                pid = status.get("pid")
                if pid:
                    return int(pid)
        except (OSError, ValueError, TypeError):
            pass
        # Older study launches did not include pid in status.json.
        fallback = ROOT / "model_b" / "results" / "study.pid"
        try:
            return int(fallback.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _worker_active(self):
        if self.process is not None:
            return self.process.poll() is None
        if not self.run_dir:
            return False
        try:
            data = json.loads((self.run_dir / "status.json").read_text(encoding="utf-8"))
            state = str(data.get("status", data.get("state", ""))).lower()
        except (OSError, ValueError):
            return False
        if state not in {"running", "starting", "evaluating", "paused"}:
            return False
        pid = self._worker_pid()
        if pid is None:
            return True  # Unknown liveness is treated as active for safety.
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel.OpenProcess
            open_process.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
            open_process.restype = ctypes.c_void_p
            get_exit_code = kernel.GetExitCodeProcess
            get_exit_code.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
            get_exit_code.restype = ctypes.c_int
            close_handle = kernel.CloseHandle
            close_handle.argtypes = (ctypes.c_void_p,)
            close_handle.restype = ctypes.c_int
            handle = open_process(0x1000, 0, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() == 5  # Access denied: assume still active.
            try:
                code = ctypes.c_ulong()
                if not get_exit_code(handle, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                close_handle(handle)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _poll_events_file(self):
        if not self.attached or self.run_dir is None:
            return
        path = self.run_dir / "events.jsonl"
        try:
            with path.open("rb") as stream:
                stream.seek(self.event_offset)
                chunk = stream.read()
                self.event_offset = stream.tell()
            data = self.event_partial + chunk
            lines = data.split(b"\n")
            self.event_partial = lines.pop() if lines else b""
            for line in lines:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line.decode("utf-8"))
                    event.setdefault("kind", event.get("event", "log"))
                    self.events.put(event)
                except (UnicodeDecodeError, ValueError):
                    continue
        except OSError:
            pass

    def _poll(self):
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self._event(event)
        self._poll_live()
        self._poll_status()
        self._poll_events_file()
        if self.attached and self.run_dir:
            active = self._worker_active()
            status_path = self.run_dir / "status.json"
            try:
                current = json.loads(status_path.read_text(encoding="utf-8"))
                state = str(current.get("status", current.get("state", ""))).lower()
            except (OSError, ValueError):
                state = ""
            self.start_button.configure(state="disabled" if active or state in {"paused", "completed", "failed"} else "normal")
            self.pause_button.configure(state="normal" if active and not (self.run_dir / "STOP").exists() else "disabled")
            resumable = state == "paused" and not active and (self.run_dir / "STOP").exists()
            self.resume_button.configure(state="normal" if resumable else "disabled")
            if (self.run_dir / "STOP").exists() and active:
                self.status.set("Pause requested · waiting for study process to exit")
        if self.process and self.process.poll() is not None:
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled")
            if self.paused:
                self.resume_button.configure(state="normal")
            if not getattr(self, "exit_reported", False):
                self._append(f"Worker exited with code {self.process.returncode}")
                self.exit_reported = True
        self.root.after(150, self._poll)

    def _close(self):
        # Leave a running worker alone; the user can safely close the monitor.
        self.root.destroy()


def main():
    root = tk.Tk()
    Monitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
