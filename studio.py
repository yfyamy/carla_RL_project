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
    ACTIVATIONS, DEFAULT_LAYERS, MAX_LAYERS, MAX_UNITS, OBSERVATION_SIZE, checkpoint_layers, training_checkpoint_layers,
    validate_layers,
)
from driving_contract import PERCEPTION_SIZE
from server_launch import default_server_folder, launch_server, server_executable, server_exit_message
from training_options import (
    ALGORITHMS, DEFAULT_DIFFICULTY, DIFFICULTY_PRESETS, EARLY_STOP_ALGORITHMS, EARLY_STOP_DEFAULTS,
    LIGHTWEIGHT_REPLAY_PRESET, MAX_PEDESTRIANS, MAX_WORKERS,
    REWARD_DEFAULTS, SIGNAL_CHOICES, SOURCES, STOP_MODES, TRAINING_FIELDS, WEATHER_CHOICES,
    difficulty_settings, difficulty_summary, stop_settings, validate_fast_oracle,
)


ROOT = Path(__file__).resolve().parent
STRESS_ALGORITHMS = ("PPO", "TD3", "SAC")
STRESS_SUITES = ("DIO-54 stress test", "DIO-54 stress pilot")
BG, PANEL, INSET, RAISED = "#151617", "#1c1e1f", "#131516", "#272a2b"
FG, MUTED, HAIRLINE = "#efeeeb", "#a8aaab", "#383b3b"
ACCENT, GREEN = "#e9b66c", "#61c49b"
TOWNS = ["Current map", *(f"Town{i:02}" for i in range(1, 8)),
         "Town10HD", "Town10HD_Opt", "Town11", "Town12", "Town13", "Town15"]
DRIVING_KEYS = {"w": "up", "up": "up", "s": "down", "down": "down",
                "a": "left", "left": "left", "d": "right", "right": "right"}


class Studio:
    def __init__(self, root, *, embedded=False, on_close=None):
        self.root = root
        self.on_close = on_close if on_close is not None else root.destroy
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
        server = Path(os.environ.get("CARLA_SERVER", default_server_folder(ROOT)))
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
        self.fast_oracle = tk.BooleanVar(value=False)
        self.traffic_count = tk.StringVar(value="0")
        self.training_difficulty = dict(DEFAULT_DIFFICULTY)
        self.incoming = queue.Queue()
        self.worker = self.server_process = self.config_path = None
        self.session_server = None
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
        self.reward_history = []
        self.training_success_history = []
        self.evaluation_success_history = []
        self.training_plot_steps = 0
        self.chart_update = None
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
        if not embedded:
            root.bind("<KeyPress>", self._pressed)
            root.bind("<KeyRelease>", self._released)
            root.bind("<FocusOut>", self._release_focus)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.poll_job = root.after(65, self._poll)
        self.close_job = None

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10),
                        bordercolor=HAIRLINE, lightcolor=HAIRLINE, darkcolor=HAIRLINE)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Panel.TLabel", background=PANEL)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Section.TLabel", background=PANEL, font=("Segoe UI", 13, "bold"))
        style.configure("Value.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI", 19, "bold"))
        style.configure("Page.TLabel", font=("Segoe UI", -27))
        style.configure("Group.TLabel", background=PANEL, font=("Segoe UI", 10, "bold"))
        style.configure("PanelHint.TLabel", background=PANEL, foreground=MUTED)
        style.configure("MonitorLabel.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", -12))
        style.configure("MonitorValue.TLabel", background=PANEL, font=("Consolas", -17))
        style.configure("RunTitle.TLabel", background=PANEL, font=("Segoe UI", -22))
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 8), background=BG)
        style.map("TNotebook.Tab", background=[("selected", RAISED), ("active", PANEL)],
                  foreground=[("selected", FG), ("!selected", MUTED)])
        style.configure("TButton", padding=(12, 6), background=RAISED, borderwidth=1)
        style.map("TButton", background=[("active", "#343738")],
                  foreground=[("disabled", "#818584")], bordercolor=[("focus", ACCENT)])
        style.configure("Accent.TButton", background=ACCENT, foreground=INSET, padding=(16, 8))
        style.map("Accent.TButton", background=[("disabled", RAISED), ("active", "#f4c782")],
                  foreground=[("disabled", "#818584"), ("!disabled", INSET)])
        for control in ("TEntry", "TCombobox", "TSpinbox"):
            style.configure(control, fieldbackground=INSET, foreground=FG, arrowcolor=MUTED,
                            insertcolor=FG, padding=(6, 4))
            style.map(control, fieldbackground=[("disabled", PANEL), ("readonly", INSET)],
                      foreground=[("disabled", "#858988")], bordercolor=[("focus", ACCENT)])
        for control in ("TCheckbutton", "TRadiobutton"):
            style.configure(control, background=PANEL, indicatorbackground=INSET)
            style.map(control, background=[("active", PANEL)], indicatorbackground=[("selected", ACCENT)],
                      foreground=[("disabled", "#858988")])
        style.configure("Backend.TRadiobutton", padding=(8, 8), background=RAISED)
        style.map("Backend.TRadiobutton", background=[("selected", RAISED), ("active", RAISED), ("!selected", INSET)],
                  foreground=[("selected", FG), ("!selected", MUTED)])
        style.configure("Vertical.TScrollbar", background=RAISED, troughcolor=PANEL, arrowcolor=MUTED, width=10)
        style.configure("TSeparator", background=HAIRLINE)
        style.configure("TProgressbar", troughcolor=INSET, background=ACCENT, borderwidth=0, thickness=8)
        style.configure("Treeview", fieldbackground=PANEL, background=PANEL, foreground=FG, rowheight=26)
        style.configure("Treeview.Heading", background=RAISED, foreground=FG)
        style.map("Treeview", background=[("selected", RAISED)],
                  foreground=[("selected", FG), ("!disabled", FG)])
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
                           (self.final_tab, "Final Evaluation")):
            self.tabs.add(tab, text=label)
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)
        self._build_live()
        self._build_architecture()
        self._build_training_setup()
        self._build_training_monitor()
        self._build_final_evaluation()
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
            self._replace_layers(self._training_checkpoint_layers(self.training_model.get().strip()))
            self.status.set("Loaded the checkpoint architecture.")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            messagebox.showerror("Checkpoint architecture", str(error), parent=self.root)

    def _build_training_setup(self):
        heading = ttk.Frame(self.training_tab, padding=(16, 12, 16, 8))
        heading.pack(fill="x")
        ttk.Label(heading, text="Configure training", style="Page.TLabel").pack(side="left")
        content = ttk.Frame(self.training_tab, padding=(16, 0, 16, 0))
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=5, uniform="setup")
        content.columnconfigure(1, weight=6, uniform="setup")
        content.rowconfigure(0, weight=1)
        settings = self._scrollable_settings(content, "Run configuration", 0)
        setup = self._scrollable_settings(content, "Training controls", 1)
        form = ttk.Frame(setup, style="Panel.TFrame")
        form.pack(fill="x", pady=(12, 0))
        ttk.Label(form, text="Optimization", style="Group.TLabel").pack(anchor="w", pady=(0, 8))
        optimizer = ttk.Frame(form, style="Panel.TFrame")
        optimizer.pack(fill="x")
        optimizer.columnconfigure((0, 1, 2), weight=1, uniform="optimizer")
        stopping = ttk.Frame(setup, style="Panel.TFrame")
        stopping.pack(fill="x", before=form)
        ttk.Label(stopping, text="Stopping and evaluation", style="Group.TLabel").pack(anchor="w", pady=(0, 8))
        limits = ttk.Frame(stopping, style="Panel.TFrame")
        limits.columnconfigure((0, 1, 2), weight=1, uniform="limits")
        identity = ttk.Frame(settings, style="Panel.TFrame")
        identity.columnconfigure((0, 1), weight=1, uniform="run")
        self.inputs = {}
        self.training_entries = {}
        self.training_cells = {}
        placement = {
            "name": (identity, 0, 0), "checkpoint_every": (identity, 0, 1),
            "steps": (limits, 0, 0), "eval_every": (limits, 0, 1), "eval_episodes": (limits, 0, 2),
            "rollout": (optimizer, 0, 0), "batch": (optimizer, 0, 1), "epochs": (optimizer, 0, 2),
            "learning_rate": (optimizer, 1, 0), "gamma": (optimizer, 1, 1), "gae_lambda": (optimizer, 1, 2),
            "entropy": (optimizer, 2, 0), "clip": (optimizer, 2, 1),
            "buffer": (optimizer, 0, 0), "warmup_steps": (optimizer, 0, 2),
        }
        for label, key, value in TRAINING_FIELDS:
            parent, row, column = placement[key]
            label = {"eval_every": "Eval every (steps)", "eval_episodes": "Eval episodes"}.get(key, label)
            variable = tk.StringVar(value=value)
            self.inputs[key] = variable
            cell = ttk.Frame(parent, style="Panel.TFrame", padding=(0, 0, 8, 8))
            cell.grid(row=row, column=column, sticky="ew")
            ttk.Label(cell, text=label, style="PanelHint.TLabel").pack(anchor="w", pady=(0, 4))
            entry = ttk.Entry(cell, textvariable=variable, width=8)
            entry.pack(fill="x")
            self.training_entries[key] = entry
            self.training_cells[key] = cell
        ttk.Label(stopping, text="Stopping mode", style="PanelHint.TLabel").pack(anchor="w", pady=(0, 4))
        self.stopping_mode = tk.StringVar(value="Step budget")
        self.stopping_select = ttk.Combobox(stopping, textvariable=self.stopping_mode, values=tuple(STOP_MODES))
        self.stopping_select.pack(fill="x", padx=(0, 8))
        self.stopping_select.bind("<<ComboboxSelected>>", lambda _: self._training_options_changed())
        self.stopping_hint = tk.StringVar()
        hint = ttk.Label(stopping, textvariable=self.stopping_hint, style="PanelHint.TLabel", justify="left")
        hint.pack(fill="x", pady=(4, 12))
        hint.bind("<Configure>", lambda event: hint.configure(wraplength=max(180, event.width - 8)))
        limits.pack(fill="x")
        self.early_stop_form = ttk.Frame(stopping, style="Panel.TFrame")
        self.early_stop_form.columnconfigure((0, 1, 2), weight=1, uniform="stop")
        self.early_stop_inputs = {}
        for column, (label, key) in enumerate((("Minimum steps", "min_steps"), ("Patience", "patience"),
                                               ("Reward gain", "min_improvement"))):
            ttk.Label(self.early_stop_form, text=label, style="PanelHint.TLabel").grid(
                row=0, column=column, sticky="w", pady=(0, 4))
            value = self.early_stop_inputs[key] = tk.StringVar(value=str(EARLY_STOP_DEFAULTS[key]))
            ttk.Entry(self.early_stop_form, textvariable=value, width=8).grid(
                row=1, column=column, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Separator(setup).pack(fill="x", before=form, pady=(8, 0))
        backend = ttk.Frame(settings, style="Panel.TFrame")
        backend.pack(fill="x", pady=(0, 12))
        ttk.Label(backend, text="Training environment", style="Group.TLabel").pack(anchor="w", pady=(0, 8))
        self.training_backend = tk.StringVar(value="CARLA")
        self._active_training_backend = "CARLA"
        self._training_forms = {}
        environments = ttk.Frame(backend, style="Panel.TFrame")
        environments.pack(fill="x")
        environments.columnconfigure((0, 1), weight=1, uniform="environment")
        choices = (("CARLA", "CARLA", "Simulator physics and sensors"),
                   ("Lightweight pretraining", "Lightweight", "Batched lane-following simulation"))
        for column, (value, label, caption) in enumerate(choices):
            ttk.Radiobutton(environments, text=label, value=value, variable=self.training_backend,
                            style="Backend.TRadiobutton", command=self._training_options_changed).grid(
                row=0, column=column, sticky="ew", padx=(0, 8))
            description = ttk.Label(environments, text=caption, style="PanelHint.TLabel", wraplength=176)
            description.grid(row=1, column=column, sticky="ew", padx=(0, 8), pady=(4, 0))
            description.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(90, event.width)))
        self.lightweight_options = ttk.Frame(backend, style="Panel.TFrame")
        ttk.Label(self.lightweight_options, text="Parallel environments", style="Panel.TLabel").pack(side="left")
        self.vector_envs = tk.StringVar(value="512")
        ttk.Spinbox(self.lightweight_options, from_=1, to=512, width=6,
                    textvariable=self.vector_envs).pack(side="left", padx=8)
        ttk.Button(self.lightweight_options, text="Use pretraining preset",
                   command=self._use_pretraining_preset).pack(side="left")
        experiment = ttk.Frame(settings, style="Panel.TFrame")
        experiment.pack(fill="x", pady=(0, 8))
        self.carla_experiment_controls = experiment
        experiment.columnconfigure((0, 1), weight=1)
        self.experiment_selects = []
        for index, (label, variable, choices) in enumerate((
            ("Algorithm", self.algorithm, ALGORITHMS), ("Observation source", self.observation_source, tuple(SOURCES)),
        )):
            caption = ttk.Label(experiment, text=label, style="Panel.TLabel")
            caption.grid(row=0, column=index, sticky="w", padx=(0, 8))
            if index == 1:
                self.training_source_label = caption
            field = ttk.Combobox(experiment, textvariable=variable, values=choices, state="readonly", width=18)
            field.grid(row=1, column=index, sticky="ew", padx=(0, 8))
            field.bind("<<ComboboxSelected>>", lambda _: self._training_options_changed())
            self.experiment_selects.append(field)
        workers = ttk.Frame(settings, style="Panel.TFrame")
        workers.pack(fill="x", pady=(0, 8))
        self.carla_worker_controls = workers
        ttk.Label(workers, text="Workers", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(workers, text="Traffic vehicles per worker", style="Panel.TLabel").grid(row=0, column=1, sticky="w", padx=8)
        self.worker_entry = ttk.Spinbox(workers, from_=1, to=MAX_WORKERS, width=7, textvariable=self.worker_count)
        self.worker_entry.grid(row=1, column=0, sticky="w")
        self.traffic_entry = ttk.Spinbox(workers, from_=0, to=80, width=8, textvariable=self.traffic_count)
        self.traffic_entry.grid(row=1, column=1, sticky="w", padx=8)
        self.visual_entry = ttk.Checkbutton(workers, text="Visual training", variable=self.visual_training)
        self.visual_entry.grid(row=1, column=2, sticky="w")
        self.fast_oracle_entry = ttk.Checkbutton(workers, text="Fast Oracle ticks", variable=self.fast_oracle)
        self.fast_oracle_entry.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        trip = ttk.Frame(settings, style="Panel.TFrame")
        trip.pack(fill="x", pady=(0, 7))
        self.training_town_label = ttk.Label(trip, text="Town", style="Panel.TLabel")
        self.training_town_label.grid(row=0, column=0, sticky="w")
        self.training_town_select = ttk.Combobox(trip, textvariable=self.town, values=TOWNS,
                                                 width=18, state="readonly")
        self.training_town_select.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        for column, (label, variable) in enumerate((("Seed", self.seed), ("Goal (m)", self.goal)), 1):
            ttk.Label(trip, text=label, style="Panel.TLabel").grid(row=0, column=column, sticky="w")
            ttk.Entry(trip, textvariable=variable, width=9).grid(row=1, column=column, padx=(0, 8))
        difficulty = ttk.Frame(settings, style="Panel.TFrame")
        difficulty.pack(fill="x", pady=(4, 8))
        self.difficulty_button = ttk.Button(difficulty, text="Training difficulty…", command=self._difficulty_settings)
        self.difficulty_button.pack(side="left")
        self.difficulty_caption = tk.StringVar()
        ttk.Label(difficulty, textvariable=self.difficulty_caption, style="PanelHint.TLabel",
                  wraplength=220, justify="left").pack(side="left", padx=(8, 0))
        self.traffic_count.trace_add("write", lambda *_: self._update_difficulty_caption())
        self.visual_training.trace_add("write", lambda *_: self._update_difficulty_caption())
        ttk.Separator(settings).pack(fill="x", pady=(8, 12))
        ttk.Label(settings, text="Run files and policy", style="Group.TLabel").pack(anchor="w", pady=(0, 8))
        identity.pack(fill="x")
        actions = ttk.Frame(settings, style="Panel.TFrame")
        actions.pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Edit network", command=lambda: self.tabs.select(self.architecture_tab)).pack(side="left")
        ttk.Button(actions, text="Reward weights", command=self._reward_settings).pack(side="left", padx=6)
        self.warm_start = tk.BooleanVar(value=False)
        self.training_model = tk.StringVar(value=self.checkpoint.get())
        self.warm_model = ttk.Frame(settings, style="Panel.TFrame")
        ttk.Checkbutton(self.warm_model, text="Initialize from checkpoint", variable=self.warm_start,
                        command=self._show_checkpoint_controls).pack(anchor="w")
        self.checkpoint_controls = ttk.Frame(self.warm_model, style="Panel.TFrame")
        ttk.Entry(self.checkpoint_controls, textvariable=self.training_model, width=31).pack(fill="x")
        model_actions = ttk.Frame(self.checkpoint_controls, style="Panel.TFrame")
        model_actions.pack(fill="x", pady=(4, 6))
        ttk.Button(model_actions, text="Browse checkpoint", command=lambda: self._browse(self.training_model)).pack(side="left")
        ttk.Button(model_actions, text="Use checkpoint architecture", command=self._use_checkpoint_architecture).pack(
            side="left", padx=(6, 0)
        )
        self.experiment_hint = tk.StringVar()
        footer = ttk.Frame(content, padding=(0, 12))
        footer.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.start_training = ttk.Button(footer, text="Start training", style="Accent.TButton", command=lambda: self._start("train"))
        self.start_training.pack(side="right")
        ttk.Label(footer, textvariable=self.experiment_hint, style="Muted.TLabel").pack(side="left", padx=(2, 8))
        for panel in (settings, setup):
            self._bind_setup_scroll(panel)
        self._training_options_changed()

    @staticmethod
    def _scrollable_settings(parent, title, column):
        panel = ttk.Frame(parent, style="Panel.TFrame", padding=16)
        panel.grid(row=0, column=column, sticky="nsew", padx=(0, 12 if column == 0 else 0))
        ttk.Label(panel, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 16))
        canvas = tk.Canvas(panel, highlightthickness=0, background=PANEL, width=1, height=1)
        bar = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview)
        canvas.pack(side="left", fill="both", expand=True)

        def update_scrollbar(first, last):
            bar.set(first, last)
            needs_scroll = float(first) > 0 or float(last) < 1
            if needs_scroll and not bar.winfo_manager():
                bar.pack(side="right", fill="y", before=canvas)
            elif not needs_scroll:
                bar.pack_forget()

        canvas.configure(yscrollcommand=update_scrollbar)
        settings = ttk.Frame(canvas, style="Panel.TFrame")
        item = canvas.create_window(0, 0, window=settings, anchor="nw")
        settings.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
        return settings

    @staticmethod
    def _bind_setup_scroll(settings):
        canvas = settings.master

        def scroll(event):
            canvas.yview_scroll(-int(event.delta / 120), "units")
            return "break"

        def reveal(event):
            top = event.widget.winfo_rooty() - canvas.winfo_rooty()
            bottom = top + event.widget.winfo_height()
            if top >= 0 and bottom <= canvas.winfo_height():
                return
            delta = top if top < 0 else bottom - canvas.winfo_height()
            _, origin, _, end = canvas.bbox("all")
            canvas.yview_moveto((canvas.canvasy(0) + delta - origin) / max(1, end - origin))

        canvas.bind("<MouseWheel>", scroll)
        pending = [settings]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            widget.bind("<MouseWheel>", scroll, add="+")
            if isinstance(widget, (ttk.Entry, ttk.Button, ttk.Radiobutton, ttk.Checkbutton)):
                widget.bind("<FocusIn>", reveal, add="+")

    def _use_pretraining_preset(self):
        self._restore_training_form()
        if self.algorithm.get() == "PPO":
            config = json.loads((ROOT / "ppo_lightweight.json").read_text(encoding="utf-8"))
        else:
            config = {**LIGHTWEIGHT_REPLAY_PRESET, "name": f"{self.algorithm.get().lower()}_lightweight"}
        for key, value in self.inputs.items():
            if key in config:
                value.set(str(config[key]))
        for key, value in {**EARLY_STOP_DEFAULTS, **config["early_stop"]}.items():
            self.early_stop_inputs[key].set(str(value))
        self.vector_envs.set(str(config["vector_envs"]))
        self.warm_start.set(False)
        self.stopping_mode.set(next(label for label, mode in STOP_MODES.items() if mode == config["stop_mode"]))
        self._training_options_changed()

    def _training_checkpoint_layers(self, path):
        size = OBSERVATION_SIZE if SOURCES[self.observation_source.get()] == "legacy" else PERCEPTION_SIZE
        return training_checkpoint_layers(path, self.algorithm.get(), size)

    def _show_checkpoint_controls(self):
        if self.warm_start.get():
            self.checkpoint_controls.pack(fill="x", pady=(4, 0))
        else:
            self.checkpoint_controls.pack_forget()

    def _restore_training_form(self):
        backend = self.training_backend.get()
        if backend == self._active_training_backend:
            return
        fields = [*self.inputs.values(), *self.early_stop_inputs.values(),
                  self.algorithm, self.observation_source, self.stopping_mode,
                  self.training_model, self.warm_start]
        self._training_forms[self._active_training_backend] = [field.get() for field in fields]
        self._active_training_backend = backend
        if backend in self._training_forms:
            for field, value in zip(fields, self._training_forms[backend]):
                field.set(value)
        else:
            self.warm_start.set(False)

    def _training_options_changed(self):
        self._restore_training_form()
        lightweight = self.training_backend.get() == "Lightweight pretraining"
        self.carla_experiment_controls.pack(fill="x", pady=(0, 8), before=self.training_town_select.master)
        algorithm_select, source_select = self.experiment_selects
        if lightweight:
            self.observation_source.set("CARLA Oracle")
            self.lightweight_options.pack(fill="x", pady=(4, 0))
            self.training_source_label.grid_remove()
            source_select.grid_remove()
            self.carla_worker_controls.pack_forget()
            self.training_town_label.grid_remove()
            self.training_town_select.grid_remove()
        else:
            self.lightweight_options.pack_forget()
            self.training_source_label.grid()
            source_select.grid()
            self.carla_worker_controls.pack(fill="x", pady=(0, 8), before=self.training_town_select.master)
            self.training_town_label.grid()
            self.training_town_select.grid()
        algorithm_select.configure(state="readonly")
        for select in (source_select, self.training_town_select):
            select.configure(state="disabled" if lightweight else "readonly")
        for entry in (self.worker_entry, self.visual_entry):
            entry.configure(state="disabled" if lightweight else "normal")
        algorithm = self.algorithm.get()
        ppo = algorithm == "PPO"
        legacy = SOURCES[self.observation_source.get()] == "legacy"
        can_stop_early = algorithm in EARLY_STOP_ALGORITHMS
        self.stopping_select.configure(state="readonly" if can_stop_early else "disabled")
        mode = STOP_MODES[self.stopping_mode.get()] if can_stop_early else "budget"
        self.training_entries["steps"].configure(state="disabled" if mode == "plateau" else "normal")
        if mode == "budget":
            self.early_stop_form.pack_forget()
            self.stopping_hint.set("Training ends at the step budget.")
        else:
            self.early_stop_form.pack(fill="x")
            self.stopping_hint.set("Patience counts evaluations after the minimum steps. A higher success rate "
                                   "or enough reward gain at the same success rate resets it.")
        for key in ("rollout", "epochs", "gae_lambda", "entropy", "clip"):
            self.training_entries[key].configure(state="normal" if ppo else "disabled")
            if ppo:
                self.training_cells[key].grid()
            else:
                self.training_cells[key].grid_remove()
        for key in ("buffer", "warmup_steps"):
            self.training_entries[key].configure(state="disabled" if ppo else "normal")
            if ppo:
                self.training_cells[key].grid_remove()
            else:
                self.training_cells[key].grid()
        self.traffic_entry.configure(state="disabled" if legacy or lightweight else "normal")
        self._update_difficulty_caption()
        if legacy or lightweight or self.observation_source.get() == "CARLA Oracle":
            self.warm_model.pack(fill="x", pady=(0, 6))
        else:
            self.warm_model.pack_forget()
            self.warm_start.set(False)
        self._show_checkpoint_controls()
        cadence = "15 Hz legacy observations" if legacy else "5 Hz observations with route context"
        actions = "15 discrete actions" if algorithm == "DQN" else "Continuous steering and acceleration"
        self.experiment_hint.set("Procedural roads with Oracle-compatible inputs" if lightweight else f"{actions}  ·  {cadence}")

    def _build_training_monitor(self):
        dash = ttk.Frame(self.monitor_tab, padding=(16, 12, 16, 8))
        dash.pack(fill="both", expand=True)
        self.monitor_summary = ttk.Frame(dash, style="Panel.TFrame", padding=(16, 12))
        self.monitor_summary.pack(fill="x")
        self.run_title = tk.StringVar(value="No active run")
        ttk.Label(self.monitor_summary, textvariable=self.run_title, style="RunTitle.TLabel").pack(anchor="w")
        self.run_architecture = tk.StringVar(value="")
        ttk.Label(self.monitor_summary, textvariable=self.run_architecture, style="PanelHint.TLabel", wraplength=850).pack(anchor="w")
        self.progress = ttk.Progressbar(self.monitor_summary)
        self.stopping_progress = tk.StringVar()
        self.stopping_label = ttk.Label(self.monitor_summary, textvariable=self.stopping_progress, style="PanelHint.TLabel")
        self.stopping_label.pack(anchor="w", pady=(0, 4))
        ttk.Separator(self.monitor_summary).pack(fill="x", pady=(0, 12))
        tiles = ttk.Frame(self.monitor_summary, style="Panel.TFrame")
        tiles.pack(fill="x")
        self.metrics = {}
        for index, (key, label) in enumerate((
            ("steps", "Training steps"), ("rate", "Steps per second"), ("eval", "Eval success / reward"),
            ("reward", "Mean reward (last 20)"), ("success", "Training success"), ("episodes", "Episodes"),
        )):
            tiles.columnconfigure(index, weight=1)
            box = ttk.Frame(tiles, style="Panel.TFrame")
            box.grid(row=0, column=index, sticky="w", padx=(0, 12))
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
        overview.columnconfigure(0, weight=1)
        overview.rowconfigure(0, weight=1)
        self.training_scroll = tk.Canvas(overview, bg=BG, highlightthickness=0, width=1, height=1, takefocus=True)
        scrollbar = ttk.Scrollbar(overview, orient="vertical", command=self.training_scroll.yview)
        self.training_scroll.configure(yscrollcommand=scrollbar.set)
        self.training_scroll.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        plots = ttk.Frame(self.training_scroll)
        plots.columnconfigure(0, weight=1)
        layout = self.training_scroll.create_window(0, 0, window=plots, anchor="nw")
        plots.bind("<Configure>", lambda _: self.training_scroll.configure(scrollregion=self.training_scroll.bbox("all")))
        self.training_scroll.bind("<Configure>",
                                  lambda event: self.training_scroll.itemconfigure(layout, width=event.width))
        self.chart = tk.Canvas(plots, bg=INSET, highlightthickness=0, height=272)
        self.chart.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.reward_chart = tk.Canvas(plots, bg=INSET, highlightthickness=0, height=244)
        self.reward_chart.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.success_chart = tk.Canvas(plots, bg=INSET, highlightthickness=0, height=244)
        self.success_chart.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        for chart in (self.chart, self.reward_chart, self.success_chart):
            chart.bind("<Configure>", lambda _: self._queue_training_charts())
        for widget in (self.training_scroll, plots, self.chart, self.reward_chart, self.success_chart):
            widget.bind("<MouseWheel>", self._scroll_training_charts)
        self.training_scroll.bind("<Prior>", lambda _: self.training_scroll.yview_scroll(-1, "pages"))
        self.training_scroll.bind("<Next>", lambda _: self.training_scroll.yview_scroll(1, "pages"))
        diagnostics = ttk.Frame(plots, style="Panel.TFrame", padding=(12, 12, 8, 0))
        diagnostics.grid(row=0, column=1, sticky="nsew")
        ttk.Label(diagnostics, text="Run diagnostics", style="Group.TLabel").pack(anchor="w", pady=(0, 8))
        self.optimizer_data = self._training_table(diagnostics, (("metric", "Metric", 145), ("value", "Value", 72)), height=4)
        self.optimizer_data.master.pack(fill="both", expand=True)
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
        bar = ttk.Frame(dash)
        bar.pack(side="bottom", fill="x", pady=(8, 0))
        self.pause_train = ttk.Button(bar, text="Pause", command=self._pause_train, state="disabled")
        self.pause_train.pack(side="left")
        self.stop_train = ttk.Button(bar, text="End and save", command=self._stop, state="disabled")
        self.stop_train.pack(side="left", padx=8)
        ttk.Button(bar, text="Open runs", command=self._open_runs).pack(side="right")
        self.watch_button = ttk.Button(bar, text="Watch checkpoint", command=self._watch_checkpoint)
        self.watch_button.pack(side="right", padx=8)
        self.train_log.pack(side="bottom", fill="x")
        self.training_details.pack(fill="both", expand=True, pady=(12, 8))

    def _scroll_training_charts(self, event):
        self.training_scroll.yview_scroll(-int(event.delta / 120), "units")
        return "break"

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
            lightweight = self.run_configuration.get("backend") == "lightweight"
            label = "Environment" if lightweight else "Worker"
            ttk.Label(tile, text=f"{label} {worker}", style="MonitorValue.TLabel").pack(anchor="w")
            caption = tk.StringVar(value="Starting environment" if lightweight else "Starting CARLA…")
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

    def _build_final_evaluation(self):
        panel = self._panel(self.final_tab, "Model evaluation")
        panel.pack(fill="both", expand=True, pady=(10, 0))
        settings = ttk.Frame(panel, style="Panel.TFrame")
        settings.pack(fill="x", pady=(0, 8))
        self.final_suite = tk.StringVar(value=STRESS_SUITES[0])
        self.final_source = tk.StringVar(value="Oracle + DIO-54")
        self.final_guard = tk.BooleanVar(value=False)
        ttk.Combobox(settings, textvariable=self.final_suite, state="readonly", width=29,
                     values=(*STRESS_SUITES, "Driving suite", "Published Town01 benchmark")).pack(side="left", padx=(0, 6))
        self.final_source_picker = ttk.Combobox(settings, textvariable=self.final_source, state="readonly", width=16,
                                               values=("Oracle + DIO-54", "Oracle", "DIO-54"))
        self.final_source_picker.pack(side="left", padx=(0, 6))
        self.final_guard_button = ttk.Checkbutton(settings, text="DIO traffic guard", variable=self.final_guard)
        self.final_guard_button.pack(side="left")
        self.final_scope = tk.StringVar()
        ttk.Label(panel, textvariable=self.final_scope, style="Panel.TLabel", wraplength=680).pack(anchor="w", pady=(0, 8))
        self.final_model = tk.StringVar(value=self.checkpoint.get())
        checkpoints = ttk.Frame(panel, style="Panel.TFrame")
        checkpoints.pack(fill="x")
        checkpoints.columnconfigure(0, weight=1)
        self.final_single_row = ttk.Frame(checkpoints, style="Panel.TFrame")
        self.final_single_row.grid(row=0, column=0, sticky="ew")
        self._evaluation_checkpoint_row(self.final_single_row, self.final_model, "Model")
        self.final_stress_rows = ttk.Frame(checkpoints, style="Panel.TFrame")
        self.final_stress_rows.grid(row=0, column=0, sticky="ew")
        self.final_stress_models = {algorithm: tk.StringVar() for algorithm in STRESS_ALGORITHMS}
        for algorithm, variable in self.final_stress_models.items():
            self._evaluation_checkpoint_row(self.final_stress_rows, variable, algorithm)
        controls = ttk.Frame(panel, style="Panel.TFrame")
        controls.pack(side="bottom", fill="x", pady=(8, 0))
        self.final_start = ttk.Button(controls, text="Run evaluation", style="Accent.TButton",
                                      command=lambda: self._start("benchmark"))
        self.final_start.pack(side="left")
        self.final_stop = ttk.Button(controls, text="Stop evaluation", command=self._stop, state="disabled")
        self.final_stop.pack(side="left", padx=6)
        self.final_report_path = None
        self.final_open = ttk.Button(controls, text="Open report",
                                     command=lambda: os.startfile(self.final_report_path), state="disabled")
        self.final_open.pack(side="right")
        self.final_progress = ttk.Progressbar(panel, maximum=40)
        self.final_progress.pack(fill="x", pady=8)
        self.final_result = tk.StringVar(value="Select the checkpoints to evaluate.")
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
        self.final_suite.trace_add("write", self._update_final_scope)
        self.final_source.trace_add("write", self._update_final_scope)
        self._update_final_scope()

    def _evaluation_checkpoint_row(self, parent, variable, label):
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=(0, 4))
        ttk.Label(row, text=label, style="Panel.TLabel", width=7).pack(side="left")
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse checkpoint", command=lambda: self._browse(
            variable, self.latest_run if self.latest_run and self.latest_run.exists() else ROOT / "runs"
        )).pack(side="left", padx=(6, 0))

    def _update_final_scope(self, *_):
        suite = self.final_suite.get()
        driving = suite == "Driving suite"
        stress = suite in STRESS_SUITES
        source = self.final_source.get()
        for control in (self.final_source_picker, self.final_guard_button):
            if driving:
                control.pack(side="left", padx=(0, 6))
            else:
                control.pack_forget()
        self.final_guard_button.state(["!disabled"] if source != "Oracle" else ["disabled"])
        if stress:
            self.final_single_row.grid_remove()
            self.final_stress_rows.grid()
            count = 6 if suite == STRESS_SUITES[1] else 48
            self.final_scope.set(f"DIO-54 with traffic guard · {count} cases per model · {count * 3} model trials")
        else:
            self.final_stress_rows.grid_remove()
            self.final_single_row.grid()
        if driving:
            trials = 40 if source == "Oracle + DIO-54" else 20
            self.final_scope.set(f"{trials} trials · Town01 signals · Town02 and Town05 rainy traffic")
        elif not stress:
            self.final_scope.set("10 straight Town01 routes · Published Phase 2 PPO comparison")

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
        dialog.transient(self.root.winfo_toplevel())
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
        dialog.transient(self.root.winfo_toplevel())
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

    def _update_difficulty_caption(self):
        supported = (self.training_backend.get() == "CARLA"
                     and SOURCES[self.observation_source.get()] != "legacy")
        self.difficulty_button.configure(state="normal" if supported else "disabled")
        if supported:
            value = self.traffic_count.get()
            name = difficulty_summary(int(value), self.training_difficulty) if value.isdecimal() else "Custom"
            self.difficulty_caption.set(name)
        else:
            self.difficulty_caption.set("Available with CARLA Oracle or DIO-54")
        eligible = (supported and self.observation_source.get() == "CARLA Oracle"
                    and not self.visual_training.get() and self.traffic_count.get().strip() == "0"
                    and not self.training_difficulty["pedestrians"])
        self.fast_oracle_entry.configure(state="normal" if eligible else "disabled")
        if not eligible:
            self.fast_oracle.set(False)

    def _difficulty_settings(self):
        dialog = tk.Toplevel(self.root, bg=BG, padx=20, pady=16)
        dialog.title("Training difficulty")
        dialog.transient(self.root.winfo_toplevel())
        dialog.columnconfigure(1, weight=1)
        values = {
            key: tk.StringVar(value=str(value)) for key, value in self.training_difficulty.items()
            if key not in {"weather", "traffic_lights"}
        }
        values["traffic"] = tk.StringVar(value=self.traffic_count.get())
        values["weather"] = tk.StringVar(value=next(label for label, key in WEATHER_CHOICES.items()
                                                   if key == self.training_difficulty["weather"]))
        values["traffic_lights"] = tk.StringVar(value=next(label for label, key in SIGNAL_CHOICES.items()
                                                          if key == self.training_difficulty["traffic_lights"]))
        preset = tk.StringVar(value=self.difficulty_caption.get())
        fields = (("Preset", preset, (*DIFFICULTY_PRESETS, "Custom")),
                  ("Weather", values["weather"], tuple(WEATHER_CHOICES)),
                  ("Traffic lights", values["traffic_lights"], tuple(SIGNAL_CHOICES)),
                  ("Vehicles per worker", values["traffic"], 80),
                  ("Pedestrians per worker", values["pedestrians"], MAX_PEDESTRIANS),
                  ("Pedestrians allowed to cross (%)", values["pedestrian_crossing"], 100),
                  ("Red-light penalty", values["red_light_penalty"], None))
        controls = {}
        for row, (label, variable, choices) in enumerate(fields):
            ttk.Label(dialog, text=label).grid(row=row, column=0, sticky="w", padx=(0, 16), pady=4)
            if isinstance(choices, tuple):
                field = ttk.Combobox(dialog, textvariable=variable, values=choices, state="readonly", width=24)
            elif choices is None:
                field = ttk.Entry(dialog, textvariable=variable, width=12)
            else:
                field = ttk.Spinbox(dialog, textvariable=variable, from_=0, to=choices, width=12)
            field.grid(row=row, column=1, sticky="ew", pady=4)
            controls[label] = field
        ttk.Label(dialog, style="Muted.TLabel", justify="left", wraplength=430,
                  text="Weather controls camera visibility and lighting. "
                       "Signals use the lights already on the map.").grid(
            row=len(fields), column=0, columnspan=2, sticky="w", pady=(8, 12))

        updating = False

        def read_form():
            return difficulty_settings({
                "weather": WEATHER_CHOICES[values["weather"].get()],
                "traffic_lights": SIGNAL_CHOICES[values["traffic_lights"].get()],
                "pedestrians": int(values["pedestrians"].get()),
                "pedestrian_crossing": int(values["pedestrian_crossing"].get()),
                "red_light_penalty": float(values["red_light_penalty"].get()),
            })

        def update_fields(*_):
            crossing = values["pedestrians"].get().strip()
            controls["Pedestrians allowed to cross (%)"].configure(
                state="normal" if crossing.isdecimal() and int(crossing) else "disabled")
            controls["Red-light penalty"].configure(
                state="normal" if values["traffic_lights"].get() == "Map cycles" else "disabled")
            if not updating:
                try:
                    preset.set(difficulty_summary(int(values["traffic"].get()), read_form()))
                except ValueError:
                    preset.set("Custom")

        def use_preset(_):
            nonlocal updating
            if preset.get() == "Custom":
                return
            traffic, options = DIFFICULTY_PRESETS[preset.get()]
            settings = difficulty_settings(options)
            updating = True
            values["traffic"].set(str(traffic))
            for key in ("pedestrians", "pedestrian_crossing", "red_light_penalty"):
                values[key].set(str(settings[key]))
            for key, choices in (("weather", WEATHER_CHOICES), ("traffic_lights", SIGNAL_CHOICES)):
                values[key].set(next(label for label, value in choices.items() if value == settings[key]))
            updating = False
            update_fields()

        def apply():
            try:
                traffic = int(values["traffic"].get())
                if not 0 <= traffic <= 80:
                    raise ValueError("Choose 0–80 vehicles per worker.")
                self.training_difficulty = read_form()
            except ValueError as error:
                messagebox.showerror("Training difficulty", str(error), parent=dialog)
                return
            self.traffic_count.set(str(traffic))
            dialog.destroy()

        for value in values.values():
            value.trace_add("write", update_fields)
        update_fields()
        controls["Preset"].bind("<<ComboboxSelected>>", use_preset)
        actions = ttk.Frame(dialog)
        actions.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="e")
        ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Apply", style="Accent.TButton", command=apply).pack(side="left")
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.grab_set()
        controls["Preset"].focus_set()

    def _trip(self):
        seed, goal, max_steps = int(self.seed.get()), float(self.goal.get()), int(self.max_steps.get())
        if not 0 <= seed < 2**32 - 200000 or not 15 <= goal <= 350 or not 10 <= max_steps <= 5000:
            raise ValueError("Use a nonnegative seed, a goal of 15–350 m and a step limit of 10–5,000.")
        return {"seed": seed, "goal": goal, "max_steps": max_steps}

    def _config(self, mode, auto_policy):
        if mode == "benchmark":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if (suite := self.final_suite.get()) in STRESS_SUITES:
                checkpoints = {}
                for algorithm, variable in self.final_stress_models.items():
                    path = Path(variable.get().strip())
                    if not path.is_file():
                        raise ValueError(f"Select a {algorithm} checkpoint for the stress evaluation.")
                    checkpoints[algorithm] = str(path.resolve())
                return dict(benchmark_suite="stress", checkpoints=checkpoints, pilot=suite == STRESS_SUITES[1],
                            report=str(ROOT / "runs" / "model-stress-test" / f"{timestamp}.json"),
                            server=str(Path(self.server.get()).resolve() / "CarlaUE4.exe"),
                            renderer="-dx12", port=31760)
            checkpoint = Path(self.final_model.get().strip())
            if not checkpoint.is_file():
                raise ValueError("Select a checkpoint for the final test.")
            if self.final_suite.get() == "Driving suite":
                source = {"Oracle + DIO-54": "both", "Oracle": "oracle", "DIO-54": "dio54"}[self.final_source.get()]
                report = ROOT / "runs" / "model-final-test" / f"{checkpoint.stem}_{timestamp}.json"
                return dict(benchmark_suite="driving", checkpoint=str(checkpoint.resolve()), report=str(report),
                            perception=source, dio_traffic_guard=self.final_guard.get(),
                            server=str(Path(self.server.get()).resolve() / "CarlaUE4.exe"),
                            renderer="-dx12" if self.renderer.get() == "DirectX 12" else "-dx11", port=29600)
        lightweight = mode == "train" and self.training_backend.get() == "Lightweight pretraining"
        if lightweight:
            host, port = "127.0.0.1", 2000
        else:
            host, port = self.host.get().strip(), int(self.port.get())
            if not host or not 1 <= port <= 65533:
                raise ValueError("Enter a valid CARLA host and RPC port.")
        if mode == "benchmark":
            try:
                checkpoint_layers(checkpoint)
            except (ValueError, KeyError, zipfile.BadZipFile) as error:
                raise ValueError(f"Could not read the checkpoint. {error}") from error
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
        stop_mode = STOP_MODES[self.stopping_mode.get()] if algorithm in EARLY_STOP_ALGORITHMS else "budget"
        source = SOURCES[self.observation_source.get()]
        workers = 1 if lightweight else int(self.worker_count.get())
        lanes = int(self.vector_envs.get()) if lightweight else workers
        traffic = 0 if lightweight or source == "legacy" else int(self.traffic_count.get())
        difficulty = difficulty_settings({} if lightweight or source == "legacy" else self.training_difficulty)
        backend = "lightweight" if lightweight else "carla"
        fast_oracle = validate_fast_oracle(self.fast_oracle.get() and not lightweight, backend, source,
                                           self.visual_training.get(), traffic, difficulty)
        if lightweight and not 1 <= lanes <= 512:
            raise ValueError("Choose 1–512 parallel environments for lightweight training.")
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
            if key in inactive or (key == "steps" and stop_mode == "plateau"):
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
        if algorithm == "PPO" and (numeric["batch"] < 2 or (numeric["rollout"] * lanes) % numeric["batch"]):
            raise ValueError("PPO batch size must be at least 2 and divide rollout steps × number of environments.")
        if algorithm != "PPO" and max(numeric["batch"], lanes) > numeric["buffer"]:
            raise ValueError("Replay capacity must cover the batch size and parallel environment count.")
        warm_start = self.warm_start.get() and source in {"legacy", "oracle"}
        checkpoint = self.training_model.get().strip() if warm_start else ""
        if warm_start and not Path(checkpoint).is_file():
            raise ValueError("Select a checkpoint file or disable checkpoint initialization.")
        layers = self._architecture()
        if checkpoint:
            try:
                expected_layers = self._training_checkpoint_layers(checkpoint)
            except (ValueError, KeyError, zipfile.BadZipFile) as error:
                raise ValueError(f"Could not read the checkpoint architecture. {error}") from error
            if layers != expected_layers:
                raise ValueError("The architecture differs from the checkpoint. Select Use checkpoint architecture "
                                 "or clear Initialize from checkpoint to train from scratch.")
        folder = ROOT / "runs" / (name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        options = {}
        if stop_mode != "budget":
            for key, value in self.early_stop_inputs.items():
                number = float if key == "min_improvement" else int
                options[key] = number(value.get())
        if stop_mode == "plateau":
            numeric["steps"] = None
        return dict(config, **numeric, layers=layers, checkpoint=checkpoint,
                    rewards=self.rewards, run_dir=str(folder), algorithm=algorithm, observation_source=source,
                    stop_mode=stop_mode, early_stop=stop_settings(stop_mode, options),
                    backend=backend, vector_envs=lanes, fast_oracle=fast_oracle,
                    workers=workers, visual=self.visual_training.get() and not lightweight, traffic=traffic,
                    difficulty=difficulty,
                    server=str(Path(self.server.get()).resolve() / "CarlaUE4.exe"),
                    renderer="-dx12" if self.renderer.get() == "DirectX 12" else "-dx11")

    def _ensure_server(self, host, port, *, quality="Low"):
        is_local = host in {"localhost", "127.0.0.1", "::1"}
        folder = Path(self.server.get())
        executable = server_executable(folder)
        renderer = "-dx12" if self.renderer.get() == "DirectX 12" else "-dx11"
        launch_settings = (executable, renderer, quality)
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
        self.server_process = launch_server(
            [str(executable), renderer, f"-quality-level={quality}", f"-carla-port={port}"],
            cwd=folder, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.server_port = port
        self.server_launch = launch_settings

    def _stop_owned_server(self):
        process = self.server_process
        if process and process.poll() is None:
            try:
                if os.name == "nt":
                    try:
                        result = subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                                                capture_output=True, timeout=5,
                                                creationflags=subprocess.CREATE_NO_WINDOW)
                        tree_stopped = result.returncode == 0
                    except (OSError, subprocess.TimeoutExpired):
                        tree_stopped = False
                else:
                    tree_stopped = False
                if not tree_stopped and process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise OSError(f"Could not stop the Studio server on port {self.server_port}.") from error
        self.server_process = self.server_port = self.server_launch = None

    def _start(self, mode, auto_policy=False):
        if self.worker is not None:
            return
        try:
            config = self._config(mode, auto_policy)
            quality = "Epic" if config.get("observation_source") == "dio54" else "Low"
            uses_connection_server = (config.get("backend") != "lightweight"
                                      and config.get("benchmark_suite") not in {"driving", "stress"})
            if uses_connection_server:
                self._ensure_server(config["host"], config["port"], quality=quality)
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
        self.session_server = (self.server_process if uses_connection_server
                               and config["host"] in {"localhost", "127.0.0.1", "::1"}
                               and config["port"] == self.server_port else None)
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
            lightweight = config["backend"] == "lightweight"
            if lightweight:
                self.run_architecture.set(f"{config['algorithm']}   ·   Lightweight training   ·   {config['vector_envs']} parallel environments")
            else:
                self.run_architecture.set(f"{config['algorithm']}   ·   {source}   ·   {config['workers']} worker(s)   ·   "
                                          f"{difficulty_summary(config['traffic'], config['difficulty'])}   ·   "
                                          f"{config['traffic']} vehicles / {config['difficulty']['pedestrians']} pedestrians per worker")
            self.tabs.select(self.monitor_tab)
            self.history = []
            self.reward_history.clear()
            self.training_success_history.clear()
            self.evaluation_success_history.clear()
            self.training_plot_steps = 0
            self.training_scroll.yview_moveto(0)
            self.episode_count = self.success_count = 0
            self.outcomes = {}
            self.episode_table.delete(*self.episode_table.get_children())
            self.optimizer_data.delete(*self.optimizer_data.get_children())
            self._setup_workers(min(4, config["vector_envs"]) if lightweight else config["workers"])
            self.train_log.configure(state="normal")
            self.train_log.delete("1.0", "end")
            self.train_log.configure(state="disabled")
            for metric in self.metrics.values():
                metric.set("—")
            self.run_title.set(self.latest_run.name)
            self.progress.configure(value=0)
            self.stopping_progress.set("")
            if config["stop_mode"] == "plateau":
                self.progress.pack_forget()
            else:
                self.progress.pack(fill="x", pady=(8, 10), before=self.stopping_label)
            self._paint_chart()
        elif mode == "benchmark":
            self.tabs.select(self.final_tab)
            trials = 10
            preparing = f"Preparing {Path(config.get('checkpoint', '')).name}"
            if config.get("benchmark_suite") == "driving":
                trials = 40 if config["perception"] == "both" else 20
            elif config.get("benchmark_suite") == "stress":
                trials = 18 if config["pilot"] else 144
                preparing = "Preparing guarded DIO-54 evaluation"
            self.final_progress.configure(value=0, maximum=trials)
            self.final_result.set(preparing)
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
        self.status.set({"train": "Ending and saving…", "benchmark": "Stopping evaluation…"}.get(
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
        focus = self.root.focus_displayof()
        if focus is None or focus.winfo_toplevel() != self.root.winfo_toplevel():
            self._clear_keys()

    def _poll(self):
        self._check_owned_server()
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
                if item["kind"] == "exit" and self.closing:
                    return
        if live is not None and self.mode == "live":
            self._telemetry(live)
        if workers_changed:
            self._paint_workers()
        self.poll_job = self.root.after(65, self._poll)

    def _check_owned_server(self):
        if self.worker is None or self.session_server is None or self.stopping:
            return
        code = self.session_server.poll()
        if code is not None:
            port = self.server_port
            worker = self.worker
            self._stop()
            self._stop_owned_server()
            self._handle({"kind": "error", "text": server_exit_message(f"CARLA on port {port}", code)})
            self.root.after(12000, lambda: self._terminate_worker(worker) if self.worker is worker else None)

    def _handle(self, item):
        kind = item["kind"]
        if kind in ("status", "error", "log"):
            text = item["text"]
            if not text:
                return
            self._append_log(text)
            if kind != "log" and not self.failure:
                self.status.set(text)
            if kind == "error" and not self.failure:
                self.failure = text
            if text == "Training":
                self.pause_train.state(["!disabled"])
        elif kind == "maps":
            towns = [name.rsplit("/", 1)[-1] for name in item["maps"]]
            self.town_select.configure(values=["Current map", *towns])
            self.training_town_select.configure(values=["Current map", *towns])
        elif kind == "progress":
            steps, target = item["steps"], item["target"]
            if steps > self.training_plot_steps:
                self.training_plot_steps = steps
                self._queue_training_charts()
            if target is not None:
                self.progress.configure(value=steps, maximum=target)
            self.metrics["steps"].set(f"{steps:,}" if target is None else f"{steps:,} / {target:,}")
            if steps > 0 and self.progress_start is not None and not self.training_paused:
                elapsed = time.monotonic() - self.progress_start
                self.metrics["rate"].set(f"{steps / max(elapsed, 1):,.1f}")
        elif kind == "early_stop":
            if item["eligible"]:
                self.stopping_progress.set(f"Evaluations without improvement  {item['stale']} / {item['patience']}")
            else:
                self.stopping_progress.set(f"Plateau checks begin at {item['min_steps']:,} steps")
        elif kind == "finished":
            messages = {"early_stopped": "Training ended after an evaluation plateau",
                        "completed": "Training completed its step budget", "stopped": "Training stopped"}
            if item["state"] in messages and not self.failure:
                self.status.set(messages[item["state"]])
                self._append_log(self.status.get())
        elif kind == "episode":
            self.history.append((item["steps"], item["reward"], item["success"]))
            del self.history[:-100]
            recent = self.history[-20:]
            self.metrics["reward"].set(f"{sum(row[1] for row in recent) / len(recent):.1f}")
            self.episode_count += 1
            self.success_count += int(item["success"])
            self.outcomes[item["reason"]] = self.outcomes.get(item["reason"], 0) + 1
            if (self.run_configuration or {}).get("backend") != "lightweight":
                self.metrics["episodes"].set(f"{self.episode_count:,}")
                self.metrics["success"].set(f"{self.success_count / self.episode_count:.0%}")
            self._training_episode_row("Training", item["steps"], item)
            self._append_log(f"{item['steps']:,} steps  |  {item['reason']}  |  reward {item['reward']:.2f}")
            self._queue_training_charts()
        elif kind == "training_summary":
            self.reward_history.append((item["steps"], item["mean_reward"]))
            success = item["successes"] / item["episodes"]
            self.training_success_history.append((item["steps"], success))
            self.metrics["episodes"].set(f"{item['episodes']:,}")
            self.metrics["success"].set(f"{success:.0%}")
            self._queue_training_charts()
        elif kind == "evaluation":
            self.evaluation_success_history.append((item["steps"], item["success"]))
            self._queue_training_charts()
            self.metrics["eval"].set(f"{item['success']:.0%} / {item['reward']:.1f}")
            for episode in item.get("episodes", []):
                self._training_episode_row("Evaluation", item["steps"], episode)
            self._append_log(f"Evaluation at {item['steps']:,} steps: {item['success']:.0%} success, {item['reward']:.2f} mean reward")
        elif kind == "training_metrics":
            metrics = item["metrics"]
            episodes = metrics.get("completed_episodes", 0)
            if episodes:
                self.metrics["episodes"].set(f"{episodes:,}")
                self.metrics["success"].set(f"{metrics['completed_successes'] / episodes:.0%}")
            self.optimizer_data.delete(*self.optimizer_data.get_children())
            if not episodes:
                for name, count in sorted(self.outcomes.items(), key=lambda item: -item[1]):
                    self.optimizer_data.insert("", "end", values=(name, f"{count:,}"))
            for name, value in sorted(metrics.items()):
                if name not in {"steps_per_second", "completed_episodes", "completed_successes"}:
                    label = "Approx. KL" if name == "approx_kl" else name.replace("_", " ").capitalize()
                    self.optimizer_data.insert("", "end", values=(label, f"{value:,.4g}"))
        elif kind == "saved":
            self._append_log(f"Saved {item['path']}")
            self.status.set(f"Saved checkpoint  ·  {item['path']}")
        elif kind == "benchmark_trip":
            self.final_progress.configure(value=item["route"], maximum=item["target"])
            self.final_result.set(f"Completed {item['route']} of {item['target']} trips")
            self._write_final_log(f"Route {item['route']:>2}  |  {item['reason']}  |  "
                                  f"{item['checkpoints']}/5 checkpoints\n")
        elif kind == "model_benchmark_report":
            self.final_report_path = Path(item["path"])
            self.final_open.state(["!disabled"])
        elif kind == "model_benchmark_trial":
            self.final_progress.configure(value=item["route"], maximum=item["target"])
            self.final_result.set(f"Completed {item['route']} of {item['target']} trials")
            self._write_final_log(f"{item['town']}  |  {item['source']}  |  {item['condition']}  |  {item['reason']}\n")
        elif kind == "stress_trial":
            self.final_progress.configure(value=item["route"], maximum=item["target"])
            self.final_result.set(f"Recorded {item['route']} of {item['target']} model trials")
            self._write_final_log(f"{item['algorithm']}  |  {item['family']}  |  "
                                  f"{item['town']} / {item['seed']}  |  {item['reason']}\n")
        elif kind == "stress_done":
            lines = [f"Stress evaluation {item['report_state']}."]
            for algorithm, row in item["summaries"].items():
                lines.append(f"{algorithm} · {row['safe']}/{row['scored']} safe · "
                             f"{row['goals']}/{row['scored']} goals · {row['collisions']} collisions · "
                             f"{row['red_crossings']} red crossings · {row['invalid']} unscored")
            self.final_result.set("\n".join(lines))
            self.status.set("Stress evaluation report saved")
        elif kind == "model_benchmark_done":
            summaries = item["summaries"]
            if item["report_state"] == "completed":
                labels = {"oracle": "Oracle", "dio54": "DIO-54"}
                result = "\n".join(
                    f"{labels[source]} · {row['verdict'].capitalize()} · "
                    f"{row['traffic_goals']}/{row['traffic_tests']} goals · "
                    f"{row['signal_passes']}/{row['signal_tests']} signals · "
                    f"Collisions {row['collisions']} · Red crossings {row['red_front_crossings']}"
                    for source, row in summaries.items())
            else:
                result = f"Test {item['report_state']}. Partial results saved."
            self.final_result.set(result)
            self.status.set("Evaluation report saved")
        elif kind == "benchmark_done":
            self.final_report_path = Path(item["path"])
            self.final_result.set(f"{item['completions']}/{item['trials']} goals reached   ·   "
                                  f"{item['checkpoints']:.2f}/5 mean checkpoints")
            self.final_open.state(["!disabled"])
            self.status.set(f"Saved evaluation report  ·  {self.final_report_path}")
            try:
                self._write_final_log(self.final_report_path.read_text(encoding="utf-8"), replace=True)
            except OSError as error:
                self._append_log(f"Could not display final test report: {error}")
        elif kind == "exit":
            self._remove_config()
            mode = self.mode
            self.worker = self.mode = self.session_server = None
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
                self.final_result.set("Evaluation stopped.")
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

    def _queue_training_charts(self):
        if self.chart_update is None:
            self.chart_update = self.root.after(160, self._refresh_training_charts)

    def _refresh_training_charts(self):
        self.chart_update = None
        self._paint_chart()

    def _paint_chart(self):
        recent = [(steps, reward) for steps, reward, _ in self.history]
        lightweight = (self.run_configuration or {}).get("backend") == "lightweight"
        recent_title = "Recent episode reward (sampled)" if lightweight else "Recent episode reward"
        self._draw_training_plot(self.chart, recent_title, (("", recent, ACCENT),))
        self._draw_training_plot(self.reward_chart, "Training reward from start",
                                 (("", self.reward_history, ACCENT),), from_start=True,
                                 caption="Mean reward per reporting interval")
        self._draw_training_plot(self.success_chart, "Training and evaluation success",
                                 (("Training (cumulative)", self.training_success_history, ACCENT),
                                  ("Evaluation (per test)", self.evaluation_success_history, GREEN)),
                                 from_start=True, percent=True)

    def _draw_training_plot(self, canvas, title, series, *, from_start=False, caption="", percent=False):
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 160 or height < 84:
            return
        canvas.delete("all")
        canvas.create_text(16, 12, anchor="nw", text=title, fill=FG, font=("Segoe UI", -17))
        axis_font = ("Consolas", -11)
        if caption:
            canvas.create_text(16, 36, anchor="nw", text=caption, fill=MUTED, font=("Segoe UI", -12))
        if percent:
            left = 20
            for label, points, color in series:
                dash = (5, 4) if color == GREEN else ()
                reading = f"{label}  {points[-1][1]:.0%}" if points else label
                canvas.create_line(left, 43, left + 16, 43, fill=color, width=2, dash=dash)
                key = canvas.create_text(left + 22, 43, text=reading, anchor="w", fill=MUTED, font=("Segoe UI", -12))
                left = canvas.bbox(key)[2] + 16
        data = [points for _, points, _ in series if points]
        if not data:
            message = ("Waiting for training results or the first evaluation" if percent else
                       "Reward appears after the first completed episodes")
            canvas.create_text(width / 2, height / 2, text=message, fill=MUTED)
            return
        if percent:
            low, high = 0., 1.
        else:
            low = min(min(value for _, value in points) for points in data)
            high = max(max(value for _, value in points) for points in data)
            margin = max((high - low) * .08, .2)
            low, high = low - margin, high + margin
        end_y, start_y = height - 36, 64 if percent or caption else 44
        start_x, end_x = 64, width - 20
        first_step = 0 if from_start else min(points[0][0] for points in data)
        last_step = max(points[-1][0] for points in data)
        if from_start:
            last_step = max(last_step, self.training_plot_steps)
        tick_intervals = 4 if percent else 3
        for i in range(tick_intervals + 1):
            y = start_y + (end_y - start_y) * i / tick_intervals
            value = high - (high - low) * i / tick_intervals
            canvas.create_line(start_x, y, end_x, y, fill=HAIRLINE)
            canvas.create_text(start_x - 8, y, text=f"{value:.0%}" if percent else f"{value:.1f}",
                               anchor="e", fill=MUTED, font=axis_font)
        if low < 0 < high:
            zero_y = end_y + low / (high - low) * (end_y - start_y)
            canvas.create_line(start_x, zero_y, end_x, zero_y, fill="#60615b", dash=(3, 4))
        for _, points, color in series:
            if not points:
                continue
            stride = max(1, math.ceil(len(points) / 600))
            visible = [*points[:-1:stride], points[-1]]
            coords = [(start_x + (step - first_step) * (end_x - start_x) / max(last_step - first_step, 1),
                       end_y - (value - low) / (high - low) * (end_y - start_y))
                      for step, value in visible]
            if len(coords) > 1:
                dash = (5, 4) if percent and color == GREEN else ()
                canvas.create_line(*[value for point in coords for value in point], fill=color, width=2, dash=dash)
            markers = coords if percent and color == GREEN and len(coords) < 32 else coords[-1:]
            for x, y in markers:
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=INSET)
        if not from_start:
            canvas.create_text(end_x, 16, anchor="ne", text=f"{data[0][-1][1]:+.1f} last episode",
                               fill=ACCENT, font=axis_font)
        canvas.create_text(start_x, end_y + 10, anchor="nw", text=f"{first_step:,}", fill=MUTED, font=axis_font)
        if first_step != last_step:
            canvas.create_text(end_x, end_y + 10, anchor="ne", text=f"{last_step:,}", fill=MUTED, font=axis_font)
        canvas.create_text((start_x + end_x) / 2, end_y + 10, anchor="n", text="Training steps", fill=MUTED, font=axis_font)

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
        if self.closing:
            return
        if self.worker and not messagebox.askyesno(
            "Exit CARLA RL Studio", "End the active session and exit?", parent=self.root
        ):
            return
        self.closing = True
        if self.worker:
            self._stop()
            self.close_job = self.root.after(35000, self._finish_close)
        else:
            self._finish_close()

    @staticmethod
    def _terminate_worker(worker):
        if worker.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(worker.pid)], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                worker.terminate()

    def _finish_close(self):
        for job in (self.poll_job, self.close_job):
            if job is not None:
                self.root.after_cancel(job)
        if self.worker:
            self._terminate_worker(self.worker)
        try:
            self._stop_owned_server()
        except OSError as error:
            print(error, file=sys.stderr)
        self._remove_config()
        self.on_close()


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
