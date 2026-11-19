"""Windows desktop UI for watching and training the CARLA PPO policy."""

import base64
import io
import json
import math
import os
import queue
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
BG, PANEL, INSET = "#101722", "#182331", "#0d1520"
FG, MUTED, ACCENT, GREEN = "#eef4fa", "#9aadc3", "#55c7ff", "#61e1af"
TOWNS = ["Current map", *(f"Town{i:02}" for i in range(1, 8)),
         "Town10HD", "Town10HD_Opt", "Town11", "Town12", "Town13", "Town15"]
REWARD_DEFAULTS = {
    "progress_gain": 1.0, "max_speed_reward": 0.0, "lane_penalty": 0.12,
    "edge_penalty": 0.6, "heading_penalty": 0.08, "step_penalty": 0.01,
    "crash_penalty": 35.0, "off_road_penalty": 35.0, "goal_reward": 40.0,
    "timeout_penalty": 20.0,
}
TRAINING_FIELDS = [
    ("Run name", "name", "carla_ppo"), ("Training steps", "steps", "10000"),
    ("Rollout steps", "rollout", "128"), ("Batch size", "batch", "64"),
    ("Learning rate", "learning_rate", "0.0003"), ("Epochs", "epochs", "10"),
    ("Discount factor", "gamma", "0.999"), ("GAE lambda", "gae_lambda", "0.95"),
    ("Entropy coefficient", "entropy", "0.01"), ("Clip range", "clip", "0.2"),
    ("Save every (steps)", "checkpoint_every", "1024"),
    ("Evaluate every (steps)", "eval_every", "2048"),
    ("Evaluation episodes", "eval_episodes", "3"),
]
DRIVING_KEYS = {"w": "up", "up": "up", "s": "down", "down": "down",
                "a": "left", "left": "left", "d": "right", "right": "right"}


class Studio:
    def __init__(self, root):
        self.root = root
        root.title("CARLA RL Studio")
        root.configure(bg=BG)
        root.geometry("1320x850")
        root.minsize(1050, 740)
        self._style()
        local_model = ROOT / "nono2_best.zip"
        if not local_model.exists():
            local_model = ROOT.parent / local_model.name
        self.checkpoint = tk.StringVar(value=str(local_model) if local_model.exists() else "")
        self.host = tk.StringVar(value="127.0.0.1")
        self.port = tk.StringVar(value="2000")
        server = Path(os.environ.get("CARLA_SERVER", ROOT.parent / "WindowsNoEditor"))
        self.server = tk.StringVar(value=str(server))
        self.renderer = tk.StringVar(value="DirectX 12")
        self.town = tk.StringVar(value="Current map")
        self.seed = tk.StringVar(value="42")
        self.goal = tk.StringVar(value="90")
        self.max_steps = tk.StringVar(value="900")
        self.camera_view = tk.StringVar(value="Chase")
        self.status = tk.StringVar(value="Ready")
        self.rewards = dict(REWARD_DEFAULTS)
        self.incoming = queue.Queue()
        self.worker = self.server_process = self.config_path = None
        self.server_port = None
        self.mode = None
        self.closing = self.training_paused = self.stopping = False
        self.keys = set()
        self.accent_image = None
        self.video_source = None
        self.route_state = None
        self.log_lines = []
        self.history = []
        self.latest_run = None
        self.progress_start = None
        self.failure = None
        self._build()
        root.bind("<KeyPress>", self._pressed)
        root.bind("<KeyRelease>", self._released)
        root.bind("<FocusOut>", self._release_focus)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(65, self._poll)

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10), bordercolor=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Panel.TLabel", background=PANEL)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Section.TLabel", background=PANEL, font=("Segoe UI", 13, "bold"))
        style.configure("Value.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI", 19, "bold"))
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 8), background=PANEL)
        style.map("TNotebook.Tab", background=[("selected", "#254157")],
                  foreground=[("selected", FG), ("!selected", MUTED)])
        style.configure("TButton", padding=(10, 6), background="#26374b", borderwidth=0)
        style.map("TButton", background=[("active", "#324b62")],
                  foreground=[("disabled", "#708196")])
        style.configure("Accent.TButton", background="#0e6292")
        style.map("Accent.TButton", background=[("active", "#177baf")])
        style.configure("TEntry", fieldbackground=INSET, foreground=FG,
                        bordercolor="#314457", insertcolor=FG, padding=4)
        style.configure("TCombobox", fieldbackground=INSET, foreground=FG, arrowcolor=FG)
        style.map("TCombobox", fieldbackground=[("readonly", INSET)], foreground=[("readonly", FG)])
        style.configure("TProgressbar", troughcolor=INSET, background=GREEN, borderwidth=0)
        self.root.option_add("*TCombobox*Listbox.background", INSET)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

    @staticmethod
    def _panel(parent, title):
        box = ttk.Frame(parent, style="Panel.TFrame", padding=13)
        ttk.Label(box, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 9))
        return box

    def _build(self):
        header = ttk.Frame(self.root, padding=(18, 13))
        header.pack(fill="x")
        ttk.Label(header, text="CARLA RL Studio", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="CARLA 0.9.15  /  PPO", style="Muted.TLabel").pack(side="left", padx=17)
        ttk.Button(header, text="Connection settings", command=self._connection).pack(side="right")
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=18)
        self.main_tab, self.training_tab = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        self.tabs.add(self.main_tab, text="Main")
        self.tabs.add(self.training_tab, text="AI Training")
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: self._clear_keys())
        self._build_live()
        self._build_training()
        footer = ttk.Frame(self.root, padding=(18, 8))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Session log", command=self._log).pack(side="right")

    def _build_live(self):
        top = ttk.Frame(self.main_tab, padding=(0, 10))
        top.pack(fill="x")
        ttk.Label(top, text="Town").pack(side="left", padx=(0, 6))
        self.town_select = ttk.Combobox(top, textvariable=self.town, values=TOWNS, width=17, state="readonly")
        self.town_select.pack(side="left")
        for label, variable, width in (("Seed", self.seed, 8), ("Goal (m)", self.goal, 6)):
            ttk.Label(top, text=label).pack(side="left", padx=(13, 6))
            ttk.Entry(top, textvariable=variable, width=width).pack(side="left")
        self.start_live = ttk.Button(top, text="Start drive", style="Accent.TButton", command=lambda: self._start("live"))
        self.start_live.pack(side="left", padx=(14, 6))
        self.end_live = ttk.Button(top, text="End drive", command=self._stop, state="disabled")
        self.end_live.pack(side="left")

        body = ttk.Frame(self.main_tab)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=292)
        body.rowconfigure(0, weight=1)
        viewport = ttk.Frame(body, style="Panel.TFrame", padding=10)
        viewport.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        view_header = ttk.Frame(viewport, style="Panel.TFrame")
        view_header.pack(fill="x", pady=(0, 7))
        self.drive_title = tk.StringVar(value="Live drive")
        ttk.Label(view_header, textvariable=self.drive_title, style="Section.TLabel").pack(side="left")
        view = ttk.Combobox(view_header, values=("Chase", "Hood", "Overhead"), width=12,
                            state="readonly", textvariable=self.camera_view)
        view.pack(side="right")
        view.bind("<<ComboboxSelected>>", lambda _: self._set_camera())
        self.video = tk.Canvas(viewport, bg=INSET, highlightthickness=0, height=350)
        self.video.pack(fill="both", expand=True)
        self.video.bind("<Configure>", lambda _: self._paint_video())
        self.video.bind("<Button-1>", lambda _: self.video.focus_set())
        ttk.Label(viewport, text="WASD or arrows to drive    I toggles PPO    R resets the trip    F changes seed    C changes camera",
                  style="Panel.TLabel").pack(anchor="w", pady=(8, 0))

        sidebar = ttk.Frame(body)
        sidebar.grid(row=0, column=1, sticky="nsew")
        telemetry = self._panel(sidebar, "Trip telemetry")
        telemetry.pack(fill="x", pady=(0, 9))
        self.speed = tk.StringVar(value="— km/h")
        self.distance = tk.StringVar(value="— m to goal")
        self.episode = tk.StringVar(value="Start a drive to see telemetry.")
        self.active_policy = tk.StringVar(value="")
        ttk.Label(telemetry, textvariable=self.speed, style="Value.TLabel").pack(anchor="w")
        ttk.Label(telemetry, textvariable=self.distance, style="Panel.TLabel").pack(anchor="w")
        ttk.Label(telemetry, textvariable=self.episode, style="Panel.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(telemetry, textvariable=self.active_policy, style="Panel.TLabel", wraplength=253).pack(anchor="w")
        map_panel = self._panel(sidebar, "Route map")
        map_panel.pack(fill="both", expand=True, pady=(0, 9))
        self.minimap = tk.Canvas(map_panel, bg=INSET, highlightthickness=0, height=140, width=252)
        self.minimap.pack(fill="both", expand=True)
        self.minimap.bind("<Configure>", lambda _: self._paint_map())
        controls = self._panel(sidebar, "Driving controls")
        controls.pack(fill="x")
        bar = ttk.Frame(controls, style="Panel.TFrame")
        bar.pack(fill="x")
        self.toggle = ttk.Button(bar, text="Enable PPO  [I]", command=self._toggle_policy, state="disabled")
        self.toggle.pack(side="left", fill="x", expand=True)
        ttk.Button(bar, text="Reset  [R]", command=self._reset_trip).pack(side="left", padx=(5, 0))
        self.pause_live = ttk.Button(controls, text="Pause drive", command=lambda: self._send("pause"))
        self.pause_live.pack(fill="x", pady=(5, 0))
        self.model_label = tk.StringVar(value=self._checkpoint_title())
        ttk.Button(controls, textvariable=self.model_label, command=self._browse_live).pack(fill="x", pady=(5, 0))

    def _build_training(self):
        content = ttk.Frame(self.training_tab, padding=(0, 10, 0, 0))
        content.pack(fill="both", expand=True)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)
        setup = self._panel(content, "Run setup")
        setup.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        form = ttk.Frame(setup, style="Panel.TFrame")
        form.pack(fill="x")
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        self.inputs = {}
        for index, (label, key, value) in enumerate(TRAINING_FIELDS):
            row, column = divmod(index, 2)
            variable = tk.StringVar(value=value)
            self.inputs[key] = variable
            cell = ttk.Frame(form, style="Panel.TFrame", padding=(0, 0, 9, 5))
            cell.grid(row=row, column=column, sticky="ew")
            ttk.Label(cell, text=label, style="Panel.TLabel").pack(anchor="w")
            ttk.Entry(cell, textvariable=variable, width=14).pack(fill="x")
        self.warm_start = tk.BooleanVar(value=True)
        self.training_model = tk.StringVar(value=self.checkpoint.get())
        ttk.Checkbutton(setup, text="Initialize PPO from checkpoint", variable=self.warm_start).pack(anchor="w", pady=(4, 1))
        ttk.Entry(setup, textvariable=self.training_model, width=31).pack(fill="x")
        ttk.Button(setup, text="Browse checkpoint", command=lambda: self._browse(self.training_model)).pack(fill="x", pady=(4, 0))
        ttk.Button(setup, text="Reward weights", command=self._reward_settings).pack(fill="x", pady=(5, 0))
        self.start_training = ttk.Button(setup, text="Start training", style="Accent.TButton", command=lambda: self._start("train"))
        self.start_training.pack(fill="x", pady=(9, 0))
        self.train_config_note = ttk.Label(setup, text="Uses the town, seed and goal set in Main.", style="Panel.TLabel")
        self.train_config_note.pack(anchor="w", pady=(6, 0))

        dash = self._panel(content, "Training dashboard")
        dash.grid(row=0, column=1, sticky="nsew")
        self.run_title = tk.StringVar(value="No active run")
        ttk.Label(dash, textvariable=self.run_title, style="Panel.TLabel").pack(anchor="w")
        self.progress = ttk.Progressbar(dash)
        self.progress.pack(fill="x", pady=(8, 10))
        tiles = ttk.Frame(dash, style="Panel.TFrame")
        tiles.pack(fill="x")
        self.metrics = {}
        for index, (key, label) in enumerate((
            ("steps", "Steps"), ("reward", "Mean reward"), ("success", "Success"), ("eval", "Evaluation"),
        )):
            tiles.columnconfigure(index, weight=1)
            box = ttk.Frame(tiles, style="Panel.TFrame")
            box.grid(row=0, column=index, sticky="w", padx=(0, 10))
            ttk.Label(box, text=label, style="Panel.TLabel").pack(anchor="w")
            variable = self.metrics[key] = tk.StringVar(value="—")
            ttk.Label(box, textvariable=variable, style="Value.TLabel").pack(anchor="w")
        self.chart = tk.Canvas(dash, bg=INSET, highlightthickness=0, height=175)
        self.chart.pack(fill="both", expand=True, pady=(10, 8))
        self.chart.bind("<Configure>", lambda _: self._paint_chart())
        self.train_log = tk.Text(dash, bg=INSET, fg=MUTED, font=("Consolas", 10),
                                 height=5, relief="flat", padx=7, pady=5, state="disabled")
        self.train_log.pack(fill="x")
        bar = ttk.Frame(dash, style="Panel.TFrame")
        bar.pack(fill="x", pady=(8, 0))
        self.pause_train = ttk.Button(bar, text="Pause", command=self._pause_train, state="disabled")
        self.pause_train.pack(side="left")
        self.stop_train = ttk.Button(bar, text="End and save", command=self._stop, state="disabled")
        self.stop_train.pack(side="left", padx=5)
        ttk.Button(bar, text="Open runs", command=self._open_runs).pack(side="right")
        self.watch_button = ttk.Button(bar, text="Watch checkpoint", command=self._watch_checkpoint)
        self.watch_button.pack(side="right", padx=5)

    def _checkpoint_title(self):
        name = Path(self.checkpoint.get()).name if self.checkpoint.get() else "Select checkpoint"
        return (name[:31] + "…") if len(name) > 32 else name

    def _browse(self, variable, initial=None):
        name = filedialog.askopenfilename(
            parent=self.root, title="Choose a PPO checkpoint", initialdir=initial or ROOT,
            filetypes=[("Stable-Baselines3 checkpoint", "*.zip")],
        )
        if name:
            variable.set(name)
        return name

    def _browse_live(self):
        if self._browse(self.checkpoint):
            self.model_label.set(self._checkpoint_title())

    def _watch_checkpoint(self):
        initial = self.latest_run if self.latest_run and self.latest_run.exists() else ROOT
        if self._browse(self.checkpoint, initial):
            self.model_label.set(self._checkpoint_title())
            self.tabs.select(self.main_tab)
            if self.worker is None:
                self._start("live", auto_policy=True)

    def _connection(self):
        dialog = tk.Toplevel(self.root, bg=BG, padx=15, pady=13)
        dialog.title("CARLA connection")
        dialog.transient(self.root)
        for index, (label, variable) in enumerate((
            ("Server folder", self.server), ("Host", self.host), ("RPC port", self.port),
            ("Episode step limit", self.max_steps),
        )):
            ttk.Label(dialog, text=label).grid(row=index, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(dialog, textvariable=variable, width=43).grid(row=index, column=1, sticky="ew")
        def choose_server():
            folder = filedialog.askdirectory(parent=dialog, initialdir=self.server.get())
            if folder:
                self.server.set(folder)
        ttk.Button(dialog, text="Browse", command=choose_server).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(dialog, text="Local renderer").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Combobox(dialog, textvariable=self.renderer, values=("DirectX 11", "DirectX 12"),
                     state="readonly").grid(row=4, column=1, sticky="ew")
        ttk.Label(dialog, text="An existing CARLA server is reused. The local server runs offscreen.").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=8
        )
        ttk.Button(dialog, text="Done", command=dialog.destroy).grid(row=6, column=2, sticky="e")

    def _reward_settings(self):
        dialog = tk.Toplevel(self.root, bg=BG, padx=16, pady=12)
        dialog.title("Reward weights")
        dialog.transient(self.root)
        values = {}
        for index, (key, value) in enumerate(self.rewards.items()):
            variable = values[key] = tk.StringVar(value=str(value))
            ttk.Label(dialog, text=key.replace("_", " ").title()).grid(row=index, column=0, sticky="w", pady=2)
            ttk.Entry(dialog, textvariable=variable, width=12).grid(row=index, column=1, padx=(12, 0))
        def save():
            try:
                weights = {key: float(value.get()) for key, value in values.items()}
                for key, value in weights.items():
                    minimum = -1000 if key == "max_speed_reward" else 0
                    if not minimum <= value <= 1000:
                        raise ValueError("Enter a finite weight within the supported range.")
            except ValueError as error:
                messagebox.showerror("Reward weights", str(error), parent=dialog)
                return
            self.rewards = weights
            dialog.destroy()
        ttk.Button(dialog, text="Apply", command=save).grid(row=len(values), column=1, pady=(7, 0))

    def _trip(self):
        seed, goal, max_steps = int(self.seed.get()), float(self.goal.get()), int(self.max_steps.get())
        if not 0 <= seed < 2**32 - 200000 or not 15 <= goal <= 350 or not 10 <= max_steps <= 5000:
            raise ValueError("Use a nonnegative seed, a goal of 15–350 m and a step limit of 10–5,000.")
        return {"seed": seed, "goal": goal, "max_steps": max_steps}

    def _config(self, mode, auto_policy):
        host, port = self.host.get().strip(), int(self.port.get())
        if not host or not 1 <= port <= 65533:
            raise ValueError("Enter a valid CARLA host and RPC port.")
        town = self.town.get()
        config = dict(host=host, port=port, town="" if town == "Current map" else town,
                      **self._trip())
        if mode == "live":
            return dict(config, checkpoint=self.checkpoint.get(), auto_policy=auto_policy,
                        view=self.camera_view.get())
        text = {key: value.get().strip() for key, value in self.inputs.items()}
        name = text.pop("name")
        if not name or any(not (char.isalnum() or char in "_-") for char in name):
            raise ValueError("Use letters, numbers, hyphens or underscores for the run name.")
        decimal_keys = {"learning_rate", "gamma", "gae_lambda", "entropy", "clip"}
        numeric = {key: (float(value) if key in decimal_keys else int(value)) for key, value in text.items()}
        if any(not math.isfinite(number) or number <= 0 for key, number in numeric.items() if key != "entropy"):
            raise ValueError("Training parameters must be finite and positive.")
        if not 0 <= numeric["entropy"] <= 10 or not 0 < numeric["gamma"] <= 1 or not 0 < numeric["gae_lambda"] <= 1:
            raise ValueError("Check the entropy coefficient, discount factor and GAE lambda.")
        if numeric["batch"] < 2 or numeric["rollout"] < 2 or numeric["rollout"] % numeric["batch"]:
            raise ValueError("Batch size must be at least 2 and divide evenly into rollout steps.")
        checkpoint = self.training_model.get().strip() if self.warm_start.get() else ""
        if self.warm_start.get() and not Path(checkpoint).is_file():
            raise ValueError("Select a checkpoint file or disable checkpoint initialization.")
        folder = ROOT / "runs" / (name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        return dict(config, **numeric, checkpoint=checkpoint, rewards=self.rewards, run_dir=str(folder))

    def _ensure_server(self, host, port):
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return
        except OSError:
            pass
        if host not in {"localhost", "127.0.0.1", "::1"}:
            return
        executable = Path(self.server.get()) / "CarlaUE4.exe"
        if not executable.is_file():
            raise ValueError("Choose the folder that contains CarlaUE4.exe in Connection settings.")
        if self.server_process and self.server_process.poll() is None:
            if self.server_port == port:
                return
            self._stop_owned_server()
        renderer = "-dx12" if self.renderer.get() == "DirectX 12" else "-dx11"
        self.server_process = subprocess.Popen(
            [str(executable), renderer, "-RenderOffScreen", "-quality-level=Low", f"-carla-port={port}"],
            cwd=executable.parent,
        )
        self.server_port = port

    def _stop_owned_server(self):
        process = self.server_process
        if process and process.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise OSError(f"Could not stop the Studio server on port {self.server_port}.") from error
        self.server_process = self.server_port = None

    def _start(self, mode, auto_policy=False):
        if self.worker is not None:
            return
        try:
            config = self._config(mode, auto_policy)
            self._ensure_server(config["host"], config["port"])
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".json") as stream:
                json.dump(config, stream)
                self.config_path = Path(stream.name)
            self.worker = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "worker.py"), mode, str(self.config_path)],
                cwd=ROOT, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, ValueError) as error:
            self._remove_config()
            messagebox.showerror("CARLA RL Studio", str(error), parent=self.root)
            return
        self.mode = mode
        self.failure = None
        self.progress_start = time.monotonic()
        self.training_paused = self.stopping = False
        self._append_log(f"Starting {mode} session.")
        self.status.set("Starting session…")
        self.start_live.state(["disabled"])
        self.start_training.state(["disabled"])
        self.watch_button.state(["disabled"])
        active = self.end_live if mode == "live" else self.stop_train
        active.state(["!disabled"])
        if mode == "train":
            self.latest_run = Path(config["run_dir"])
            self.history = []
            self.train_log.configure(state="normal")
            self.train_log.delete("1.0", "end")
            self.train_log.configure(state="disabled")
            for metric in self.metrics.values():
                metric.set("—")
            self.run_title.set(self.latest_run.name)
            self.progress.configure(value=0)
            self._paint_chart()
        else:
            self.video_source = self.route_state = None
            self._paint_video()
            self._paint_map()
            self.video.focus_set()
        threading.Thread(target=self._read_worker, args=(self.worker,), daemon=True).start()

    def _read_worker(self, worker):
        for line in worker.stdout:
            try:
                self.incoming.put(json.loads(line))
            except ValueError:
                self.incoming.put({"kind": "log", "text": line.strip()})
        self.incoming.put({"kind": "exit", "code": worker.wait()})

    def _send(self, kind, **data):
        if self.worker is None or self.stopping:
            return
        try:
            self.worker.stdin.write(json.dumps({"kind": kind, **data}) + "\n")
            self.worker.stdin.flush()
        except OSError:
            pass

    def _stop(self):
        self._send("stop")
        self.stopping = True
        self.end_live.state(["disabled"])
        self.stop_train.state(["disabled"])
        self.status.set("Ending and saving…" if self.mode == "train" else "Ending drive…")

    def _pause_train(self):
        self.training_paused = not self.training_paused
        self._send("pause" if self.training_paused else "resume")
        self.pause_train.configure(text="Resume" if self.training_paused else "Pause")

    def _toggle_policy(self):
        if self.mode != "live":
            return
        if self.route_state and self.route_state["mode"] == "PPO":
            self._send("manual")
            return
        if not Path(self.checkpoint.get()).is_file():
            if not self._browse(self.checkpoint):
                return
            self.model_label.set(self._checkpoint_title())
        self._send("policy", checkpoint=self.checkpoint.get())

    def _reset_trip(self, random_seed=False):
        if random_seed:
            self.seed.set(str(random.randrange(2**31)))
        if self.mode != "live":
            return
        try:
            self._send("reset", view=self.camera_view.get(), **self._trip())
            self.video.focus_set()
        except ValueError as error:
            self.status.set(str(error))

    def _set_camera(self):
        if self.mode == "live":
            self._send("camera", view=self.camera_view.get())
            self.video.focus_set()

    def _pressed(self, event):
        if self.tabs.select() != str(self.main_tab) or isinstance(event.widget, (ttk.Entry, ttk.Combobox, tk.Entry)):
            return
        if self.mode != "live":
            return
        key = event.keysym.lower()
        if key in self.keys:
            return
        self.keys.add(key)
        if key in DRIVING_KEYS:
            self._send_keys()
        elif key == "i":
            self._toggle_policy()
        elif key in ("r", "f"):
            self._reset_trip(random_seed=key == "f")
        elif key == "c":
            choices = ("Chase", "Hood", "Overhead")
            self.camera_view.set(choices[(choices.index(self.camera_view.get()) + 1) % len(choices)])
            self._set_camera()

    def _released(self, event):
        key = event.keysym.lower()
        if key in self.keys:
            self.keys.discard(key)
            if key in DRIVING_KEYS:
                self._send_keys()

    def _send_keys(self):
        if self.mode == "live":
            self._send("keys", keys=sorted({DRIVING_KEYS[key] for key in self.keys if key in DRIVING_KEYS}))

    def _clear_keys(self):
        if self.keys:
            self.keys.clear()
            self._send_keys()

    def _release_focus(self, _):
        if self.root.focus_displayof() is None:
            self._clear_keys()

    def _poll(self):
        live = None
        for _ in range(60):
            try:
                item = self.incoming.get_nowait()
            except queue.Empty:
                break
            if item["kind"] == "telemetry":
                if live and "image" not in item and "image" in live:
                    item["image"] = live["image"]
                live = item
            else:
                self._handle(item)
        if live is not None and self.mode == "live":
            self._telemetry(live)
        self.root.after(65, self._poll)

    def _handle(self, item):
        kind = item["kind"]
        if kind in ("status", "error", "log"):
            text = item["text"]
            if not text:
                return
            self._append_log(text)
            if kind != "log":
                self.status.set(text)
            if kind == "error":
                self.failure = text
            if text == "Training":
                self.pause_train.state(["!disabled"])
        elif kind == "maps":
            towns = [name.rsplit("/", 1)[-1] for name in item["maps"]]
            self.town_select.configure(values=["Current map", *towns])
        elif kind == "progress":
            steps, target = item["steps"], item["target"]
            self.progress.configure(value=steps, maximum=target)
            self.metrics["steps"].set(f"{steps:,} / {target:,}")
            elapsed = time.monotonic() - self.progress_start
            if steps > 0 and not self.training_paused:
                self.run_title.set(f"{self.latest_run.name}   ·   {steps / max(elapsed, 1):.1f} steps/s")
        elif kind == "episode":
            self.history.append((item["steps"], item["reward"], item["success"]))
            recent = self.history[-20:]
            self.metrics["reward"].set(f"{sum(row[1] for row in recent) / len(recent):.1f}")
            self.metrics["success"].set(f"{sum(row[2] for row in recent) / len(recent):.0%}")
            self._append_log(f"{item['steps']:,} steps  |  {item['reason']}  |  reward {item['reward']:.2f}")
            self._paint_chart()
        elif kind == "evaluation":
            self.metrics["eval"].set(f"{item['success']:.0%}")
            self._append_log(f"Evaluation at {item['steps']:,} steps: {item['success']:.0%} success, {item['reward']:.2f} mean reward")
        elif kind == "saved":
            self._append_log(f"Saved {item['path']}")
            self.status.set(f"Saved checkpoint  ·  {item['path']}")
        elif kind == "exit":
            self._remove_config()
            mode = self.mode
            self.worker = self.mode = None
            self.start_live.state(["!disabled"])
            self.start_training.state(["!disabled"])
            self.watch_button.state(["!disabled"])
            for button in (self.end_live, self.toggle, self.pause_train, self.stop_train):
                button.state(["disabled"])
            self.pause_train.configure(text="Pause")
            if item["code"] or self.failure:
                self.status.set(self.failure or "Session exited with an error. See Session log.")
            elif mode == "live":
                self.status.set("Drive ended")
            if self.closing:
                self._finish_close()

    def _telemetry(self, data):
        self.route_state = data
        self.drive_title.set(f"{data['map']}   /   {data['mode']}")
        self.speed.set(f"{data['speed']:.0f} km/h")
        self.distance.set(f"{data['remaining']:.0f} m to goal")
        self.episode.set(f"Trip {data['trip']}   ·   {data['reason']}   ·   {data['return']:.1f} reward")
        self.active_policy.set(f"{data['model']}  ·  {data['policy_steps']:,} steps" if data["model"] else "")
        self.toggle.configure(text="Manual mode  [I]" if data["mode"] == "PPO" else "Enable PPO  [I]")
        self.toggle.state(["!disabled"])
        self.pause_live.configure(text="Resume drive" if data["paused"] else "Pause drive")
        if "image" in data:
            self.video_source = Image.open(io.BytesIO(base64.b64decode(data["image"]))).copy()
            self._paint_video()
        self._paint_map()

    def _paint_video(self):
        canvas = self.video
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 3 or height < 3:
            return
        canvas.delete("all")
        if self.video_source is None:
            canvas.create_text(width / 2, height / 2, text="CARLA camera feed", fill=MUTED, font=("Segoe UI", 13))
        else:
            image = self.video_source.copy()
            image.thumbnail((width, height), Image.Resampling.BILINEAR)
            self.accent_image = ImageTk.PhotoImage(image)
            canvas.create_image(width / 2, height / 2, image=self.accent_image)

    def _paint_map(self):
        canvas = self.minimap
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        for x in range(0, width, 22):
            canvas.create_line(x, 0, x, height, fill="#172535")
        for y in range(0, height, 22):
            canvas.create_line(0, y, width, y, fill="#172535")
        if not self.route_state or min(width, height) < 50:
            return
        data = self.route_state
        route = data["route"]
        position = data["position"]
        points = route + [position]
        xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
        ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
        scale = min((width - 36) / max(xmax - xmin, 10), (height - 36) / max(ymax - ymin, 10))
        def project(point):
            return (width / 2 + (point[0] - (xmin + xmax) / 2) * scale,
                    height / 2 + (point[1] - (ymin + ymax) / 2) * scale)
        canvas.create_line(*[value for point in route for value in project(point)], fill="#27455e", width=13, capstyle="round")
        canvas.create_line(*[value for point in route for value in project(point)], fill=ACCENT, width=2)
        if len(data["trail"]) > 1:
            canvas.create_line(*[value for point in data["trail"] for value in project(point)], fill=GREEN, width=2)
        gx, gy = project(route[-1])
        canvas.create_oval(gx - 5, gy - 5, gx + 5, gy + 5, outline=GREEN, width=2)
        x, y = project(position)
        yaw = math.radians(data["yaw"])
        for angle, distance in zip(range(-60, 61, 15), data["rays"]):
            heading = yaw + math.radians(angle)
            ray_x = x + math.cos(heading) * distance * 10 * scale
            ray_y = y + math.sin(heading) * distance * 10 * scale
            canvas.create_line(x, y, ray_x, ray_y, fill="#526d78" if distance > 0.4 else "#eaa564")
        vertices = [(x + math.cos(yaw + angle) * radius, y + math.sin(yaw + angle) * radius)
                    for angle, radius in ((0, 9), (2.5, 6), (-2.5, 6))]
        canvas.create_polygon(*[value for point in vertices for value in point], fill=FG, outline=BG)

    def _paint_chart(self):
        canvas = self.chart
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 100 or height < 50:
            return
        canvas.delete("all")
        canvas.create_text(12, 11, anchor="nw", text="Episode reward", fill=FG, font=("Segoe UI", 10, "bold"))
        series = self.history[-100:]
        low = min((row[1] for row in series), default=0)
        high = max((row[1] for row in series), default=1)
        end_y, start_y = height - 24, 36
        for i in range(4):
            y = start_y + (end_y - start_y) * i / 3
            canvas.create_line(48, y, width - 13, y, fill="#243448")
            canvas.create_text(41, y, text=f"{high - (high - low) * i / 3:.1f}", anchor="e", fill=MUTED)
        coords = [(48 + index * (width - 64) / max(len(series) - 1, 1),
                   end_y - (row[1] - low) / max(high - low, 0.01) * (end_y - start_y))
                  for index, row in enumerate(series)]
        if len(coords) > 1:
            canvas.create_line(*[value for point in coords for value in point], fill=GREEN, width=2)
        for x, y in coords:
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=GREEN, outline="")
        if not coords:
            canvas.create_text(width / 2, height / 2, text="Waiting for completed episodes", fill=MUTED)

    def _append_log(self, text):
        self.log_lines.append(text)
        self.log_lines = self.log_lines[-600:]
        if self.mode == "train":
            self.train_log.configure(state="normal")
            self.train_log.insert("end", text + "\n")
            self.train_log.see("end")
            self.train_log.configure(state="disabled")

    def _log(self):
        dialog = tk.Toplevel(self.root, bg=BG)
        dialog.title("Session log")
        box = tk.Text(dialog, bg=INSET, fg=FG, padx=10, pady=7, font=("Consolas", 10), width=100, height=24)
        box.pack(fill="both", expand=True)
        box.insert("end", "\n".join(self.log_lines))
        box.see("end")

    def _open_runs(self):
        folder = ROOT / "runs"
        folder.mkdir(exist_ok=True)
        os.startfile(folder)

    def _remove_config(self):
        if self.config_path:
            self.config_path.unlink(missing_ok=True)
            self.config_path = None

    def _close(self):
        if self.worker and not messagebox.askyesno(
            "Exit CARLA RL Studio", "End the active session and exit?", parent=self.root
        ):
            return
        self.closing = True
        if self.worker:
            self._stop()
            self.root.after(35000, self._finish_close)
        else:
            self._finish_close()

    def _finish_close(self):
        if self.worker:
            self.worker.terminate()
        try:
            self._stop_owned_server()
        except OSError as error:
            print(error, file=sys.stderr)
        self._remove_config()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
