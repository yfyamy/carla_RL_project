"""Windows desktop UI for viewing and training CARLA driving policies."""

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
import zipfile
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from architecture import (
    ACTIVATIONS, DEFAULT_LAYERS, MAX_LAYERS, MAX_UNITS, checkpoint_layers, validate_layers,
)
from training_options import ALGORITHMS, MAX_WORKERS, SOURCES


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
    ("Replay capacity", "buffer", "100000"), ("Replay warm-up steps", "warmup_steps", "1000"),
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
        self.algorithm = tk.StringVar(value="PPO")
        self.observation_source = tk.StringVar(value="CARLA Oracle")
        self.worker_count = tk.StringVar(value="1")
        self.visual_training = tk.BooleanVar(value=False)
        self.traffic_count = tk.StringVar(value="0")
        self.incoming = queue.Queue()
        self.worker = self.server_process = self.config_path = None
        self.server_port = None
        self.server_launch = None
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
        self.run_configuration = None
        self.worker_tiles = {}
        self.worker_rows = {}
        self.worker_images = {}
        self.episode_count = self.success_count = 0
        self.outcomes = {}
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
        style.configure("MonitorLabel.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", -13))
        style.configure("MonitorValue.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI", -19, "bold"))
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
        style.configure("Treeview", fieldbackground=INSET, background=INSET, foreground=FG, rowheight=25)
        style.configure("Treeview.Heading", background="#26374b", foreground=FG)
        style.map("Treeview", background=[("selected", "#254157")])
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
        ttk.Label(header, text="CARLA 0.9.15", style="Muted.TLabel").pack(side="left", padx=17)
        ttk.Button(header, text="Connection settings", command=self._connection).pack(side="right")
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=18)
        self.main_tab, self.architecture_tab, self.training_tab, self.monitor_tab, self.final_tab = (
            ttk.Frame(self.tabs) for _ in range(5)
        )
        for tab, label in ((self.main_tab, "Main"), (self.architecture_tab, "Network"),
                           (self.training_tab, "Training Setup"), (self.monitor_tab, "Training Monitor"),
                           (self.final_tab, "Final Test")):
            self.tabs.add(tab, text=label)
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)
        self._build_live()
        self._build_architecture()
        self._build_training_setup()
        self._build_training_monitor()
        self._build_final_test()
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
        self.video = tk.Canvas(viewport, bg=INSET, highlightthickness=0, height=1)
        self.video.bind("<Configure>", lambda _: self._paint_video())
        self.video.bind("<Button-1>", lambda _: self.video.focus_set())
        ttk.Label(viewport, text="WASD or arrows to drive    I toggles PPO    R resets the trip    F changes seed    C changes camera",
                  style="Panel.TLabel").pack(side="bottom", anchor="w", pady=(8, 0))
        self.video.pack(fill="both", expand=True)

        sidebar = ttk.Frame(body)
        sidebar.grid(row=0, column=1, sticky="nsew")
        telemetry = self._panel(sidebar, "Trip telemetry")
        self.speed = tk.StringVar(value="— km/h")
        self.distance = tk.StringVar(value="— m to goal")
        self.episode = tk.StringVar(value="Start a drive to see telemetry.")
        self.active_policy = tk.StringVar(value="")
        readouts = ttk.Frame(telemetry, style="Panel.TFrame")
        readouts.pack(fill="x")
        ttk.Label(readouts, textvariable=self.speed, style="Value.TLabel").pack(side="left")
        ttk.Label(readouts, textvariable=self.distance, style="Panel.TLabel").pack(side="left", padx=(10, 0))
        ttk.Label(telemetry, textvariable=self.episode, style="Panel.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(telemetry, textvariable=self.active_policy, style="Panel.TLabel", wraplength=253).pack(anchor="w")
        map_panel = self._panel(sidebar, "Route map")
        self.minimap = tk.Canvas(map_panel, bg=INSET, highlightthickness=0, height=140, width=252)
        self.minimap.pack(fill="both", expand=True)
        self.minimap.bind("<Configure>", lambda _: self._paint_map())
        controls = self._panel(sidebar, "Driving controls")
        controls.pack(side="bottom", fill="x")
        bar = ttk.Frame(controls, style="Panel.TFrame")
        bar.pack(fill="x")
        self.toggle = ttk.Button(bar, text="Enable policy  [I]", command=self._toggle_policy, state="disabled")
        self.toggle.pack(side="left", fill="x", expand=True)
        ttk.Button(bar, text="Reset  [R]", command=self._reset_trip).pack(side="left", padx=(5, 0))
        self.pause_live = ttk.Button(controls, text="Pause drive", command=lambda: self._send("pause"))
        self.pause_live.pack(fill="x", pady=(5, 0))
        self.model_label = tk.StringVar(value=self._checkpoint_title())
        ttk.Button(controls, textvariable=self.model_label, command=self._browse_live).pack(fill="x", pady=(5, 0))
        telemetry.pack(fill="x", pady=(0, 9))
        map_panel.pack(fill="both", expand=True, pady=(0, 9))

    def _build_architecture(self):
        content = ttk.Frame(self.architecture_tab, padding=(0, 10, 0, 0))
        content.pack(fill="both", expand=True)
        editor = self._panel(content, "Hidden layers")
        editor.pack(side="left", fill="both", expand=True, padx=(0, 10))
        columns = ttk.Frame(editor, style="Panel.TFrame")
        columns.pack(fill="x", pady=(0, 4))
        for label, width in (("Layer", 10), ("Neurons", 13), ("Activation", 21)):
            ttk.Label(columns, text=label, width=width, style="Panel.TLabel").pack(side="left")
        self.layer_rows = []
        buttons = ttk.Frame(editor, style="Panel.TFrame")
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        self.add_layer = ttk.Button(buttons, text="Add layer", style="Accent.TButton", command=self._append_layer)
        self.add_layer.pack(side="left")
        ttk.Button(buttons, text="Restore defaults", command=lambda: self._replace_layers(DEFAULT_LAYERS)).pack(
            side="left", padx=6
        )
        layers = ttk.Frame(editor, style="Panel.TFrame")
        layers.pack(fill="both", expand=True)
        self.layer_canvas = tk.Canvas(layers, bg=PANEL, highlightthickness=0, height=1)
        scroll = ttk.Scrollbar(layers, orient="vertical", command=self.layer_canvas.yview)
        scroll.pack(side="right", fill="y")
        self.layer_canvas.configure(yscrollcommand=scroll.set)
        self.layer_canvas.pack(side="left", fill="both", expand=True)
        self.layer_grid = ttk.Frame(self.layer_canvas, style="Panel.TFrame")
        layer_window = self.layer_canvas.create_window(0, 0, window=self.layer_grid, anchor="nw")
        self.layer_grid.bind("<Configure>", lambda _: self.layer_canvas.configure(
            scrollregion=self.layer_canvas.bbox("all")
        ))
        self.layer_canvas.bind("<Configure>", lambda event: self.layer_canvas.itemconfigure(
            layer_window, width=event.width
        ))

        overview = self._panel(content, "Network overview")
        overview.pack(side="left", fill="both")
        self.architecture_summary = tk.StringVar()
        ttk.Label(overview, textvariable=self.architecture_summary, style="Panel.TLabel",
                  wraplength=290, justify="left").pack(anchor="w")
        ttk.Label(overview, text="PPO supports an activation per layer. TD3, SAC, and DQN use the first layer’s activation throughout.",
                  style="Panel.TLabel", wraplength=290).pack(anchor="w", pady=10)
        ttk.Button(overview, text="Save preset…", command=self._save_architecture).pack(fill="x")
        ttk.Button(overview, text="Load preset…", command=self._load_architecture).pack(fill="x", pady=5)
        ttk.Button(overview, text="Go to training setup", command=lambda: self.tabs.select(self.training_tab)).pack(
            fill="x", pady=(8, 0)
        )
        self._replace_layers(DEFAULT_LAYERS)

    def _add_layer(self, units=64, activation="Tanh"):
        if len(self.layer_rows) >= MAX_LAYERS:
            return
        row = ttk.Frame(self.layer_grid, style="Panel.TFrame")
        row.pack(fill="x", pady=1)
        label = ttk.Label(row, width=10, style="Panel.TLabel")
        label.pack(side="left")
        width = tk.StringVar(value=str(units))
        function = tk.StringVar(value=activation)
        ttk.Spinbox(row, from_=1, to=MAX_UNITS, textvariable=width, width=10).pack(side="left", padx=(0, 8))
        ttk.Combobox(row, values=ACTIVATIONS, textvariable=function, state="readonly", width=17).pack(side="left")
        ttk.Button(row, text="Remove", command=lambda: self._remove_layer(row)).pack(side="left", padx=8)
        self.layer_rows.append((row, label, width, function))
        width.trace_add("write", lambda *_: self._summarize_architecture())
        function.trace_add("write", lambda *_: self._summarize_architecture())
        self._refresh_layer_rows()

    def _append_layer(self):
        self._add_layer()
        self.layer_grid.update_idletasks()
        self.layer_canvas.yview_moveto(1)

    def _remove_layer(self, widget):
        self.layer_rows = [row for row in self.layer_rows if row[0] is not widget]
        widget.destroy()
        self._refresh_layer_rows()

    def _replace_layers(self, layers):
        for row, *_ in self.layer_rows:
            row.destroy()
        self.layer_rows.clear()
        for layer in layers:
            self._add_layer(layer["units"], layer["activation"])
        self._refresh_layer_rows()
        self.layer_canvas.yview_moveto(0)

    def _refresh_layer_rows(self):
        for index, (_, label, _, _) in enumerate(self.layer_rows, 1):
            label.configure(text=str(index))
        self.add_layer.state(["disabled" if len(self.layer_rows) >= MAX_LAYERS else "!disabled"])
        self._summarize_architecture()

    def _architecture(self):
        layers = []
        for index, (_, _, units, activation) in enumerate(self.layer_rows, 1):
            try:
                width = int(units.get())
            except ValueError as error:
                raise ValueError(f"Enter a whole number of neurons for layer {index}.") from error
            layers.append({"units": width, "activation": activation.get()})
        return validate_layers(layers)

    def _summarize_architecture(self):
        try:
            layers = self._architecture()
        except ValueError as error:
            self.architecture_summary.set(str(error))
            return
        description = "  →  ".join(f"{layer['units']} {layer['activation']}" for layer in layers)
        self.architecture_summary.set(description or "No hidden layers. The actor and critic use linear outputs.")

    def _save_architecture(self):
        try:
            layers = self._architecture()
            path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                                filetypes=[("PPO architecture", "*.json")])
            if path:
                Path(path).write_text(json.dumps({"algorithm": "PPO", "layers": layers}, indent=2) + "\n",
                                      encoding="utf-8")
                self.status.set(f"Saved PPO architecture to {Path(path).name}")
        except (OSError, ValueError) as error:
            messagebox.showerror("PPO architecture", str(error), parent=self.root)

    def _load_architecture(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PPO architecture", "*.json")])
        if not path:
            return
        try:
            preset = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(preset, dict) or preset.get("algorithm") != "PPO":
                raise ValueError("Choose a PPO architecture preset.")
            self._replace_layers(validate_layers(preset.get("layers")))
            self.status.set(f"Loaded PPO architecture from {Path(path).name}")
        except (OSError, ValueError) as error:
            messagebox.showerror("PPO architecture", str(error), parent=self.root)

    def _use_checkpoint_architecture(self):
        try:
            self._replace_layers(checkpoint_layers(self.training_model.get().strip()))
            self.status.set("Loaded the checkpoint’s PPO architecture.")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            messagebox.showerror("Checkpoint architecture", str(error), parent=self.root)

    def _build_training_setup(self):
        content = ttk.Frame(self.training_tab, padding=(0, 10, 0, 0))
        content.pack(fill="both", expand=True)
        content.columnconfigure((0, 1), weight=1)
        content.rowconfigure(0, weight=1)
        setup = self._scrollable_settings(content, "Optimization and evaluation", 0)
        form = ttk.Frame(setup, style="Panel.TFrame")
        form.pack(fill="x")
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        self.inputs = {}
        self.training_entries = {}
        for index, (label, key, value) in enumerate(TRAINING_FIELDS):
            row, column = divmod(index, 2)
            variable = tk.StringVar(value=value)
            self.inputs[key] = variable
            cell = ttk.Frame(form, style="Panel.TFrame", padding=(0, 0, 9, 5))
            cell.grid(row=row, column=column, sticky="ew")
            ttk.Label(cell, text=label, style="Panel.TLabel").pack(anchor="w")
            entry = ttk.Entry(cell, textvariable=variable, width=14)
            entry.pack(fill="x")
            self.training_entries[key] = entry
        settings = self._scrollable_settings(content, "Experiment setup", 1)
        experiment = ttk.Frame(settings, style="Panel.TFrame")
        experiment.pack(fill="x", pady=(0, 8))
        experiment.columnconfigure((0, 1), weight=1)
        for index, (label, variable, choices) in enumerate((
            ("Algorithm", self.algorithm, ALGORITHMS), ("Observation source", self.observation_source, tuple(SOURCES)),
        )):
            ttk.Label(experiment, text=label, style="Panel.TLabel").grid(row=0, column=index, sticky="w", padx=(0, 8))
            field = ttk.Combobox(experiment, textvariable=variable, values=choices, state="readonly", width=18)
            field.grid(row=1, column=index, sticky="ew", padx=(0, 8))
            field.bind("<<ComboboxSelected>>", lambda _: self._training_options_changed())
        workers = ttk.Frame(settings, style="Panel.TFrame")
        workers.pack(fill="x", pady=(0, 8))
        ttk.Label(workers, text="Workers", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(workers, text="Traffic vehicles per worker", style="Panel.TLabel").grid(row=0, column=1, sticky="w", padx=8)
        ttk.Spinbox(workers, from_=1, to=MAX_WORKERS, width=7, textvariable=self.worker_count).grid(row=1, column=0, sticky="w")
        self.traffic_entry = ttk.Spinbox(workers, from_=0, to=80, width=8, textvariable=self.traffic_count)
        self.traffic_entry.grid(row=1, column=1, sticky="w", padx=8)
        ttk.Checkbutton(workers, text="Visual training", variable=self.visual_training).grid(row=1, column=2, sticky="w")
        trip = ttk.Frame(settings, style="Panel.TFrame")
        trip.pack(fill="x", pady=(0, 7))
        ttk.Label(trip, text="Town", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        self.training_town_select = ttk.Combobox(trip, textvariable=self.town, values=TOWNS,
                                                 width=18, state="readonly")
        self.training_town_select.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        for column, (label, variable) in enumerate((("Seed", self.seed), ("Goal (m)", self.goal)), 1):
            ttk.Label(trip, text=label, style="Panel.TLabel").grid(row=0, column=column, sticky="w")
            ttk.Entry(trip, textvariable=variable, width=9).grid(row=1, column=column, padx=(0, 8))
        actions = ttk.Frame(settings, style="Panel.TFrame")
        actions.pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Edit network", command=lambda: self.tabs.select(self.architecture_tab)).pack(side="left")
        ttk.Button(actions, text="Reward weights", command=self._reward_settings).pack(side="left", padx=6)
        self.warm_start = tk.BooleanVar(value=False)
        self.training_model = tk.StringVar(value=self.checkpoint.get())
        self.warm_model = ttk.Frame(settings, style="Panel.TFrame")
        ttk.Checkbutton(self.warm_model, text="Initialize PPO from checkpoint", variable=self.warm_start).pack(anchor="w")
        ttk.Entry(self.warm_model, textvariable=self.training_model, width=31).pack(fill="x")
        model_actions = ttk.Frame(self.warm_model, style="Panel.TFrame")
        model_actions.pack(fill="x", pady=(4, 6))
        ttk.Button(model_actions, text="Browse checkpoint", command=lambda: self._browse(self.training_model)).pack(side="left")
        ttk.Button(model_actions, text="Use checkpoint architecture", command=self._use_checkpoint_architecture).pack(
            side="left", padx=(6, 0)
        )
        self.experiment_hint = tk.StringVar()
        footer = ttk.Frame(content, padding=(0, 9, 0, 0))
        footer.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.start_training = ttk.Button(footer, text="Start training", style="Accent.TButton", command=lambda: self._start("train"))
        self.start_training.pack(side="right")
        ttk.Label(footer, textvariable=self.experiment_hint, style="Muted.TLabel").pack(side="left", padx=(2, 8))
        self._training_options_changed()

    @staticmethod
    def _scrollable_settings(parent, title, column):
        panel = Studio._panel(parent, title)
        panel.grid(row=0, column=column, sticky="nsew", padx=(0, 8 if column == 0 else 0))
        canvas = tk.Canvas(panel, highlightthickness=0, background=PANEL, width=1, height=1)
        bar = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview)
        bar.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        settings = ttk.Frame(canvas, style="Panel.TFrame")
        item = canvas.create_window(0, 0, window=settings, anchor="nw")
        settings.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"))
        return settings

    def _training_options_changed(self):
        algorithm = self.algorithm.get()
        ppo = algorithm == "PPO"
        legacy = SOURCES[self.observation_source.get()] == "legacy"
        for key in ("rollout", "epochs", "gae_lambda", "entropy", "clip"):
            self.training_entries[key].configure(state="normal" if ppo else "disabled")
        for key in ("buffer", "warmup_steps"):
            self.training_entries[key].configure(state="disabled" if ppo else "normal")
        self.traffic_entry.configure(state="disabled" if legacy else "normal")
        if ppo and legacy:
            self.warm_model.pack(fill="x", pady=(0, 6))
        else:
            self.warm_model.pack_forget()
            self.warm_start.set(False)
        cadence = "15 Hz legacy observations" if legacy else "5 Hz observations with route context"
        actions = "15 discrete actions" if algorithm == "DQN" else "Continuous steering and acceleration"
        self.experiment_hint.set(f"{actions}  ·  {cadence}")

    def _build_training_monitor(self):
        dash = ttk.Frame(self.monitor_tab, style="Panel.TFrame", padding=13)
        dash.pack(fill="both", expand=True, pady=(10, 0))
        self.monitor_summary = ttk.Frame(dash, style="Panel.TFrame")
        self.monitor_summary.pack(fill="x")
        self.run_title = tk.StringVar(value="No active run")
        ttk.Label(self.monitor_summary, textvariable=self.run_title, style="Panel.TLabel").pack(anchor="w")
        self.run_architecture = tk.StringVar(value="")
        ttk.Label(self.monitor_summary, textvariable=self.run_architecture, style="Panel.TLabel", wraplength=850).pack(anchor="w")
        self.progress = ttk.Progressbar(self.monitor_summary)
        self.progress.pack(fill="x", pady=(8, 10))
        tiles = ttk.Frame(self.monitor_summary, style="Panel.TFrame")
        tiles.pack(fill="x")
        self.metrics = {}
        for index, (key, label) in enumerate((
            ("steps", "Steps"), ("reward", "Reward · last 20"), ("success", "Training success"),
            ("eval", "Evaluation"), ("rate", "Steps/sec"), ("episodes", "Episodes"),
        )):
            tiles.columnconfigure(index, weight=1)
            box = ttk.Frame(tiles, style="Panel.TFrame")
            box.grid(row=0, column=index, sticky="w", padx=(0, 10))
            ttk.Label(box, text=label, style="MonitorLabel.TLabel").pack(anchor="w")
            variable = self.metrics[key] = tk.StringVar(value="—")
            ttk.Label(box, textvariable=variable, style="MonitorValue.TLabel").pack(anchor="w")
        self.training_details = ttk.Notebook(dash)
        self.training_overview, self.training_workers, self.training_episodes = (
            ttk.Frame(self.training_details) for _ in range(3)
        )
        for tab, label in ((self.training_overview, "Overview"), (self.training_workers, "Workers"),
                           (self.training_episodes, "Episodes and evaluation")):
            self.training_details.add(tab, text=label)
        self.training_details.bind("<<NotebookTabChanged>>", self._monitor_tab_changed)
        overview = self.training_overview
        overview.columnconfigure(0, weight=3)
        overview.columnconfigure(1, weight=2)
        overview.rowconfigure(0, weight=1)
        self.chart = tk.Canvas(overview, bg=INSET, highlightthickness=0, height=1)
        self.chart.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        self.chart.bind("<Configure>", lambda _: self._paint_chart())
        self.optimizer_data = self._training_table(overview, (("metric", "Metric", 155), ("value", "Value", 86)), height=4)
        self.optimizer_data.master.grid(row=0, column=1, sticky="nsew")
        self.worker_wall = ttk.Frame(self.training_workers)
        self.worker_wall.pack(fill="both", expand=True)
        ttk.Label(self.worker_wall, text="Workers appear here when training starts.").pack(padx=15, pady=15)
        self.episode_table = self._training_table(self.training_episodes, (
            ("kind", "Phase", 88), ("steps", "Training step", 88), ("worker", "Worker", 58),
            ("reward", "Reward", 78), ("length", "Length", 68), ("progress", "Distance", 74),
            ("speed", "Final speed", 87), ("lane", "Lane offset", 85), ("reason", "Outcome", 125), ("seed", "Eval seed", 80),
        ))
        self.episode_table.master.pack(fill="both", expand=True)
        self.train_log = tk.Text(dash, bg=INSET, fg=MUTED, font=("Consolas", 10),
                                 height=1, relief="flat", padx=7, pady=5, state="disabled")
        bar = ttk.Frame(dash, style="Panel.TFrame")
        bar.pack(side="bottom", fill="x", pady=(8, 0))
        self.pause_train = ttk.Button(bar, text="Pause", command=self._pause_train, state="disabled")
        self.pause_train.pack(side="left")
        self.stop_train = ttk.Button(bar, text="End and save", command=self._stop, state="disabled")
        self.stop_train.pack(side="left", padx=5)
        ttk.Button(bar, text="Open runs", command=self._open_runs).pack(side="right")
        self.watch_button = ttk.Button(bar, text="Watch checkpoint", command=self._watch_checkpoint)
        self.watch_button.pack(side="right", padx=5)
        self.train_log.pack(side="bottom", fill="x")
        self.training_details.pack(fill="both", expand=True, pady=(8, 6))

    def _monitor_tab_changed(self, _):
        if self.training_details.select() == str(self.training_workers):
            self.monitor_summary.pack_forget()
            self.train_log.pack_forget()
            self._paint_workers()
        elif not self.monitor_summary.winfo_manager():
            self.monitor_summary.pack(fill="x", before=self.training_details)
            self.train_log.pack(side="bottom", fill="x", before=self.training_details)

    @staticmethod
    def _training_table(parent, columns, height=8):
        frame = ttk.Frame(parent)
        table = ttk.Treeview(frame, columns=[key for key, _, _ in columns], show="headings", height=height)
        for key, name, width in columns:
            table.heading(key, text=name)
            table.column(key, width=width, minwidth=45, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        return table

    def _setup_workers(self, count):
        for child in self.worker_wall.winfo_children():
            child.destroy()
        self.worker_tiles.clear()
        self.worker_rows.clear()
        self.worker_images.clear()
        columns = 1 if count == 1 else 2 if count <= 4 else 4
        for column in range(4):
            self.worker_wall.columnconfigure(column, weight=int(column < columns), uniform="training_worker")
        for line in range(2):
            self.worker_wall.rowconfigure(line, weight=int(line * columns < count), uniform="training_worker")
        for index in range(count):
            worker = index + 1
            tile = ttk.Frame(self.worker_wall, style="Panel.TFrame", padding=5)
            line, column = divmod(index, columns)
            tile.grid(row=line, column=column, sticky="nsew", padx=3, pady=3)
            ttk.Label(tile, text=f"Worker {worker}", style="MonitorValue.TLabel").pack(anchor="w")
            caption = tk.StringVar(value="Starting CARLA…")
            ttk.Label(tile, textvariable=caption, style="MonitorLabel.TLabel", justify="left").pack(side="bottom", anchor="w")
            canvas = tk.Canvas(tile, bg=INSET, highlightthickness=0, width=1, height=1)
            canvas.pack(fill="both", expand=True, pady=3)
            self.worker_tiles[worker] = canvas, caption
            canvas.bind("<Configure>", lambda _, key=worker: self._paint_worker(key))
        if self.run_configuration["visual"]:
            self.training_details.select(self.training_workers)
        else:
            self.training_details.select(self.training_overview)

    def _paint_workers(self):
        if (self.tabs.select() == str(self.monitor_tab)
                and self.training_details.select() == str(self.training_workers)):
            for worker in self.worker_tiles:
                self._paint_worker(worker)

    def _tab_changed(self, event):
        if event.widget == self.tabs:
            self._clear_keys()
            self._paint_workers()

    def _paint_worker(self, worker):
        tile = self.worker_tiles.get(worker)
        if tile is None:
            return
        canvas, caption = tile
        row = self.worker_rows.get(worker)
        if row:
            signal = row.get("signal") or "—"
            timing = f" · {row['perception_ms']:.0f} ms" if "perception_ms" in row else ""
            caption.set(f"{row['phase']} · Trip {row.get('trip', 0)} · {row.get('speed', 0):.0f} km/h\n"
                        f"{row.get('progress', 0):.0f} m · {row.get('return', 0):.1f} reward\n"
                        f"{row.get('hazard', '—')} · Signal {signal}{timing}")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) < 4:
            return
        canvas.delete("all")
        if row and "image" in row:
            with Image.open(io.BytesIO(base64.b64decode(row["image"]))) as image:
                ratio = min(width / image.width, height / image.height)
                fitted = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                                      Image.Resampling.BILINEAR)
            self.worker_images[worker] = ImageTk.PhotoImage(fitted)
            canvas.create_image(width / 2, height / 2, image=self.worker_images[worker])
        else:
            label = "Waiting for video" if self.run_configuration["visual"] else "Visual training disabled"
            canvas.create_text(width / 2, height / 2, text=label, fill=MUTED)

    def _training_episode_row(self, phase, steps, row):
        progress = f"{row['progress']:.1f} m" if "progress" in row else ""
        speed = f"{row['speed']:.1f} km/h" if "speed" in row else ""
        offset = f"{row['lane']:+.2f} m" if "lane" in row else ""
        self.episode_table.insert("", 0, values=(phase, f"{steps:,}", row.get("worker", ""),
                                  f"{row['reward']:.2f}", row.get("length", ""), progress,
                                  speed, offset, row["reason"], row.get("seed", "")))
        children = self.episode_table.get_children()
        if len(children) > 400:
            self.episode_table.delete(children[-1])

    def _checkpoint_title(self):
        name = Path(self.checkpoint.get()).name if self.checkpoint.get() else "Select checkpoint"
        return (name[:31] + "…") if len(name) > 32 else name

    def _build_final_test(self):
        panel = self._panel(self.final_tab, "Town01 benchmark")
        panel.pack(fill="both", expand=True, pady=(10, 0))
        ttk.Label(panel, text="Morgado et al. (2025) · Phase 2 reference",
                  style="Panel.TLabel").pack(anchor="w")
        ttk.Label(panel, text="10 fixed straight routes · 30 seconds per route · 5 intermediate checkpoints",
                  style="Panel.TLabel", wraplength=680).pack(anchor="w", pady=(2, 10))
        self.final_model = tk.StringVar(value=self.checkpoint.get())
        select = ttk.Frame(panel, style="Panel.TFrame")
        select.pack(fill="x")
        ttk.Entry(select, textvariable=self.final_model).pack(side="left", fill="x", expand=True)
        ttk.Button(select, text="Browse checkpoint", command=lambda: self._browse(
            self.final_model, self.latest_run if self.latest_run and self.latest_run.exists() else ROOT
        )).pack(side="left", padx=(6, 0))
        controls = ttk.Frame(panel, style="Panel.TFrame")
        controls.pack(side="bottom", fill="x", pady=(8, 0))
        self.final_start = ttk.Button(controls, text="Run final test", style="Accent.TButton",
                                      command=lambda: self._start("benchmark"))
        self.final_start.pack(side="left")
        self.final_stop = ttk.Button(controls, text="Stop test", command=self._stop, state="disabled")
        self.final_stop.pack(side="left", padx=6)
        self.final_report_path = None
        self.final_open = ttk.Button(controls, text="Open report",
                                     command=lambda: os.startfile(self.final_report_path), state="disabled")
        self.final_open.pack(side="right")
        self.final_progress = ttk.Progressbar(panel, maximum=10)
        self.final_progress.pack(fill="x", pady=8)
        self.final_result = tk.StringVar(value="Select a PPO checkpoint to evaluate.")
        ttk.Label(panel, textvariable=self.final_result, style="Panel.TLabel", wraplength=700).pack(anchor="w")
        result = ttk.Frame(panel, style="Panel.TFrame")
        result.pack(fill="both", expand=True, pady=(8, 0))
        self.final_log = tk.Text(result, bg=INSET, fg=FG, font=("Consolas", 10), wrap="none",
                                 height=1, relief="flat", padx=7, pady=5, state="disabled")
        scroll = ttk.Scrollbar(result, orient="vertical", command=self.final_log.yview)
        horizontal = ttk.Scrollbar(result, orient="horizontal", command=self.final_log.xview)
        self.final_log.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        scroll.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        self.final_log.pack(side="left", fill="both", expand=True)

    def _write_final_log(self, text, replace=False):
        self.final_log.configure(state="normal")
        if replace:
            self.final_log.delete("1.0", "end")
        self.final_log.insert("end", text)
        self.final_log.see("1.0" if replace else "end")
        self.final_log.configure(state="disabled")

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
        if mode == "benchmark":
            checkpoint = Path(self.final_model.get().strip())
            if not checkpoint.is_file():
                raise ValueError("Select a PPO checkpoint for the final test.")
            try:
                checkpoint_layers(checkpoint)
            except (ValueError, KeyError, zipfile.BadZipFile) as error:
                raise ValueError(f"Could not read the checkpoint. {error}") from error
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            report = ROOT / "runs" / "final-test" / f"{checkpoint.stem}_{timestamp}.txt"
            return dict(host=host, port=port, checkpoint=str(checkpoint), report=str(report))
        town = self.town.get()
        config = dict(host=host, port=port, town="" if town == "Current map" else town,
                      **self._trip())
        if mode == "live":
            return dict(config, checkpoint=self.checkpoint.get(), auto_policy=auto_policy,
                        view=self.camera_view.get())
        text = {key: value.get().strip() for key, value in self.inputs.items()}
        name = text.pop("name")
        algorithm = self.algorithm.get()
        source = SOURCES[self.observation_source.get()]
        workers = int(self.worker_count.get())
        traffic = 0 if source == "legacy" else int(self.traffic_count.get())
        if not 1 <= workers <= MAX_WORKERS or not 0 <= traffic <= 80:
            raise ValueError(f"Choose 1–{MAX_WORKERS} workers and 0–80 traffic vehicles per worker.")
        if port + (workers - 1) * 10 + 3 > 65535:
            raise ValueError("The RPC port is too high for the selected workers.")
        if workers > 1 and host not in {"127.0.0.1", "localhost"}:
            raise ValueError("Multiple training workers require a local CARLA server address.")
        if workers > 1 and not (Path(self.server.get()) / "CarlaUE4.exe").is_file():
            raise ValueError("Select the local CARLA server folder before using multiple workers.")
        inactive = ({"buffer", "warmup_steps"} if algorithm == "PPO" else
                    {"rollout", "epochs", "gae_lambda", "entropy", "clip"})
        for _, key, default in TRAINING_FIELDS:
            if key in inactive:
                text[key] = default
        if not name or any(not (char.isalnum() or char in "_-") for char in name):
            raise ValueError("Use letters, numbers, hyphens or underscores for the run name.")
        decimal_keys = {"learning_rate", "gamma", "gae_lambda", "entropy", "clip"}
        numeric = {key: (float(value) if key in decimal_keys else int(value)) for key, value in text.items()}
        for key, number in numeric.items():
            if key in decimal_keys:
                if not math.isfinite(number) or (key != "entropy" and number <= 0):
                    raise ValueError("PPO coefficients must be finite, with positive values except entropy.")
            elif not (0 if key == "warmup_steps" else 1) <= number <= 2_147_483_647:
                raise ValueError(f"{key.replace('_', ' ').capitalize()} must be between 1 and 2,147,483,647.")
        if not 0 <= numeric["entropy"] <= 10 or not 0 < numeric["gamma"] <= 1 or not 0 < numeric["gae_lambda"] <= 1:
            raise ValueError("Check the entropy coefficient, discount factor and GAE lambda.")
        if algorithm == "PPO" and (numeric["batch"] < 2 or numeric["rollout"] * workers < 2
                                    or (numeric["rollout"] * workers) % numeric["batch"]):
            raise ValueError("PPO batch size must be at least 2 and divide rollout steps × workers.")
        if algorithm != "PPO" and numeric["batch"] > numeric["buffer"]:
            raise ValueError("The replay capacity must be at least as large as the batch size.")
        warm_start = self.warm_start.get() and algorithm == "PPO" and source == "legacy"
        checkpoint = self.training_model.get().strip() if warm_start else ""
        if warm_start and not Path(checkpoint).is_file():
            raise ValueError("Select a checkpoint file or disable checkpoint initialization.")
        layers = self._architecture()
        if checkpoint:
            try:
                expected_layers = checkpoint_layers(checkpoint)
            except (ValueError, KeyError, zipfile.BadZipFile) as error:
                raise ValueError(f"Could not read the checkpoint architecture. {error}") from error
            if layers != expected_layers:
                raise ValueError("The architecture differs from the checkpoint. Select Use checkpoint architecture "
                                 "or clear Initialize PPO from checkpoint to train from scratch.")
        folder = ROOT / "runs" / (name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        return dict(config, **numeric, layers=layers, checkpoint=checkpoint,
                    rewards=self.rewards, run_dir=str(folder), algorithm=algorithm, observation_source=source,
                    workers=workers, visual=self.visual_training.get(), traffic=traffic,
                    server=str(Path(self.server.get()).resolve() / "CarlaUE4.exe"),
                    renderer="-dx12" if self.renderer.get() == "DirectX 12" else "-dx11")

    def _ensure_server(self, host, port):
        is_local = host in {"localhost", "127.0.0.1", "::1"}
        executable = Path(self.server.get()) / "CarlaUE4.exe"
        renderer = "-dx12" if self.renderer.get() == "DirectX 12" else "-dx11"
        launch_settings = (executable, renderer)
        owns_requested_port = (self.server_process and self.server_process.poll() is None
                               and self.server_port == port)
        if is_local and owns_requested_port and self.server_launch != launch_settings:
            if not executable.is_file():
                raise ValueError("Choose the folder that contains CarlaUE4.exe in Connection settings.")
            self._stop_owned_server()
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return
        except OSError:
            pass
        if not is_local:
            return
        if not executable.is_file():
            raise ValueError("Choose the folder that contains CarlaUE4.exe in Connection settings.")
        if self.server_process and self.server_process.poll() is None:
            if self.server_port == port:
                return
            self._stop_owned_server()
        self.server_process = subprocess.Popen(
            [str(executable), renderer, "-RenderOffScreen", "-quality-level=Low", f"-carla-port={port}"],
            cwd=executable.parent,
        )
        self.server_port = port
        self.server_launch = launch_settings

    def _stop_owned_server(self):
        process = self.server_process
        if process and process.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise OSError(f"Could not stop the Studio server on port {self.server_port}.") from error
        self.server_process = self.server_port = self.server_launch = None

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
        self.final_start.state(["disabled"])
        active = {"live": self.end_live, "train": self.stop_train, "benchmark": self.final_stop}[mode]
        active.state(["!disabled"])
        if mode == "train":
            self.run_configuration = config
            self.latest_run = Path(config["run_dir"])
            source = next(label for label, key in SOURCES.items() if key == config["observation_source"])
            self.run_architecture.set(f"{config['algorithm']}   ·   {source}   ·   {config['workers']} worker(s)   ·   "
                                      f"{config['traffic']} traffic vehicles per worker")
            self.tabs.select(self.monitor_tab)
            self.history = []
            self.episode_count = self.success_count = 0
            self.outcomes = {}
            self.episode_table.delete(*self.episode_table.get_children())
            self.optimizer_data.delete(*self.optimizer_data.get_children())
            self._setup_workers(config["workers"])
            self.train_log.configure(state="normal")
            self.train_log.delete("1.0", "end")
            self.train_log.configure(state="disabled")
            for metric in self.metrics.values():
                metric.set("—")
            self.run_title.set(self.latest_run.name)
            self.progress.configure(value=0)
            self._paint_chart()
        elif mode == "benchmark":
            self.tabs.select(self.final_tab)
            self.final_progress.configure(value=0)
            self.final_result.set(f"Preparing {Path(config['checkpoint']).name}")
            self.final_open.state(["disabled"])
            self.final_report_path = None
            self._write_final_log("", replace=True)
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
        self.final_stop.state(["disabled"])
        self.status.set({"train": "Ending and saving…", "benchmark": "Stopping final test…"}.get(
            self.mode, "Ending drive…"
        ))

    def _pause_train(self):
        self.training_paused = not self.training_paused
        self._send("pause" if self.training_paused else "resume")
        self.pause_train.configure(text="Resume" if self.training_paused else "Pause")

    def _toggle_policy(self):
        if self.mode != "live":
            return
        if self.route_state and self.route_state["mode"] == "Policy":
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
        workers_changed = False
        for _ in range(60):
            try:
                item = self.incoming.get_nowait()
            except queue.Empty:
                break
            if item["kind"] == "telemetry":
                if live and "image" not in item and "image" in live:
                    item["image"] = live["image"]
                live = item
            elif item["kind"] == "workers":
                for row in item["rows"]:
                    previous = self.worker_rows.get(row["worker"], {})
                    if row.get("trip") == previous.get("trip") and "image" in previous and "image" not in row:
                        row["image"] = previous["image"]
                    self.worker_rows[row["worker"]] = dict(row, phase=item["phase"])
                workers_changed = True
            else:
                self._handle(item)
        if live is not None and self.mode == "live":
            self._telemetry(live)
        if workers_changed:
            self._paint_workers()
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
            self.training_town_select.configure(values=["Current map", *towns])
        elif kind == "progress":
            steps, target = item["steps"], item["target"]
            self.progress.configure(value=steps, maximum=target)
            self.metrics["steps"].set(f"{steps:,} / {target:,}")
            elapsed = time.monotonic() - self.progress_start
            if steps > 0 and not self.training_paused:
                self.metrics["rate"].set(f"{steps / max(elapsed, 1):,.1f}")
        elif kind == "episode":
            self.history.append((item["steps"], item["reward"], item["success"]))
            recent = self.history[-20:]
            self.metrics["reward"].set(f"{sum(row[1] for row in recent) / len(recent):.1f}")
            self.episode_count += 1
            self.success_count += int(item["success"])
            self.outcomes[item["reason"]] = self.outcomes.get(item["reason"], 0) + 1
            self.metrics["episodes"].set(f"{self.episode_count:,}")
            self.metrics["success"].set(f"{self.success_count / self.episode_count:.0%}")
            self._training_episode_row("Training", item["steps"], item)
            self._append_log(f"{item['steps']:,} steps  |  {item['reason']}  |  reward {item['reward']:.2f}")
            self._paint_chart()
        elif kind == "evaluation":
            self.metrics["eval"].set(f"{item['success']:.0%} / {item['reward']:.1f}")
            for episode in item.get("episodes", []):
                self._training_episode_row("Evaluation", item["steps"], episode)
            self._append_log(f"Evaluation at {item['steps']:,} steps: {item['success']:.0%} success, {item['reward']:.2f} mean reward")
        elif kind == "training_metrics":
            self.optimizer_data.delete(*self.optimizer_data.get_children())
            for name, count in sorted(self.outcomes.items(), key=lambda item: -item[1]):
                self.optimizer_data.insert("", "end", values=(name, f"{count:,}"))
            for name, value in sorted(item["metrics"].items()):
                self.optimizer_data.insert("", "end", values=(name.replace("_", " ").capitalize(), f"{value:,.4g}"))
        elif kind == "saved":
            self._append_log(f"Saved {item['path']}")
            self.status.set(f"Saved checkpoint  ·  {item['path']}")
        elif kind == "benchmark_trip":
            self.final_progress.configure(value=item["route"], maximum=item["target"])
            self.final_result.set(f"Completed {item['route']} of {item['target']} trips")
            self._write_final_log(f"Route {item['route']:>2}  |  {item['reason']}  |  "
                                  f"{item['checkpoints']}/5 checkpoints\n")
        elif kind == "benchmark_done":
            self.final_report_path = Path(item["path"])
            self.final_result.set(f"{item['completions']}/{item['trials']} goals reached   ·   "
                                  f"{item['checkpoints']:.2f}/5 mean checkpoints")
            self.final_open.state(["!disabled"])
            self.status.set(f"Saved final test report  ·  {self.final_report_path}")
            try:
                self._write_final_log(self.final_report_path.read_text(encoding="utf-8"), replace=True)
            except OSError as error:
                self._append_log(f"Could not display final test report: {error}")
        elif kind == "exit":
            self._remove_config()
            mode = self.mode
            self.worker = self.mode = None
            self.start_live.state(["!disabled"])
            self.start_training.state(["!disabled"])
            self.watch_button.state(["!disabled"])
            self.final_start.state(["!disabled"])
            for button in (self.end_live, self.toggle, self.pause_train, self.stop_train, self.final_stop):
                button.state(["disabled"])
            self.pause_train.configure(text="Pause")
            if item["code"] or self.failure:
                self.status.set(self.failure or "Session exited with an error. See Session log.")
                if mode == "benchmark":
                    self.final_result.set(self.status.get())
            elif mode == "live":
                self.status.set("Drive ended")
            elif mode == "benchmark" and self.final_report_path is None:
                self.final_result.set("Final test stopped.")
            if self.closing:
                self._finish_close()

    def _telemetry(self, data):
        self.route_state = data
        self.drive_title.set(f"{data['map']}   /   {data['mode']}")
        self.speed.set(f"{data['speed']:.0f} km/h")
        self.distance.set(f"{data['remaining']:.0f} m to goal")
        self.episode.set(f"Trip {data['trip']}   ·   {data['reason']}   ·   {data['return']:.1f} reward")
        self.active_policy.set(f"{data['model']}  ·  {data['policy_steps']:,} steps" if data["model"] else "")
        self.toggle.configure(text="Manual mode  [I]" if data["mode"] == "Policy" else "Enable policy  [I]")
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
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.worker.pid)], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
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
