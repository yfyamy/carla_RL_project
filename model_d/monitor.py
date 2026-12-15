"""Tk monitor for Model D's resumable PPO training and live perception views.

The GUI owns only the worker process and small live snapshots. The simulator
and trainer run in a separate Python process, so closing this window leaves a
checkpoint-safe worker alone.
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    tk = None

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "model_d" / "runs"
CUDA_PYTHON = ROOT / "model_a" / ".cuda_runtime" / "python.exe"
try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = ImageDraw = None
if tk is not None and Image is not None:
    from PIL import ImageTk
else:
    ImageTk = None


def _heat_overlay(base, heat, alpha=.56):
    import numpy as np
    heat = np.asarray(heat, dtype=np.float32)
    scale = float(np.percentile(heat, 99.5)) if heat.size else 0.0
    heat = np.clip(heat / max(scale, 1e-12), 0.0, 1.0)
    color = np.stack((np.clip(1.8 * heat, 0, 1),
                      np.clip(1.8 - np.abs(heat - .55) * 3.2, 0, 1),
                      np.clip(1.2 - 1.8 * heat, 0, 1)), axis=-1) * 255
    mixed = np.asarray(base, dtype=np.float32) * (1 - heat[..., None] * alpha) + color * (heat[..., None] * alpha)
    return Image.fromarray(np.clip(mixed, 0, 255).astype("uint8"))


def _inspect_perception(checkpoint: Path, snapshot: Path, sample_index: int = 0) -> dict:
    """Inspect a perception checkpoint on live.npz or a corpus shard sample."""
    import numpy as np
    import torch
    from model_d.data import GEOMETRY_FIELDS
    from model_d.perception import MASK_NAMES
    from model_d.network import VisualEncoder

    with np.load(snapshot, allow_pickle=False) as data:
        if "rgb" not in data:
            raise ValueError("snapshot has no rgb array")
        raw_rgb = np.asarray(data["rgb"])
        true_geometry = None
        true_masks = None
        lane = float(data["lane_offset_m"].item()) if "lane_offset_m" in data else None
        heading = float(data["heading_rad"].item()) if "heading_rad" in data else None
        if "geometry" in data and raw_rgb.ndim == 5:
            if not 0 <= sample_index < len(raw_rgb):
                raise IndexError(f"sample_index {sample_index} outside shard of {len(raw_rgb)} rows")
            raw_rgb = raw_rgb[sample_index]
            true_geometry = np.asarray(data["geometry"][sample_index], dtype=np.float32)
            if "segmentation" in data:
                true_masks = np.asarray(data["segmentation"][sample_index], dtype=np.float32)
                if true_masks.ndim == 4:
                    true_masks = true_masks[-1]
        elif "geometry" in data:
            true_geometry = np.asarray(data["geometry"], dtype=np.float32).reshape(-1)
        if raw_rgb.ndim == 4 and raw_rgb.shape[0] == 3 and raw_rgb.shape[-1] == 3:
            stacked = np.transpose(raw_rgb, (0, 3, 1, 2)).reshape(9, 192, 320)
        elif raw_rgb.ndim == 4 and raw_rgb.shape[:2] == (3, 3):
            stacked = raw_rgb.reshape(9, 192, 320)
        elif raw_rgb.ndim == 3 and raw_rgb.shape == (9, 192, 320):
            stacked = raw_rgb
        else:
            raise ValueError(f"RGB must be live [9,H,W] or corpus [3,H,W,3], got {raw_rgb.shape}")

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    torch.set_num_threads(2)
    encoder = VisualEncoder().eval()
    encoder.load_state_dict(state, strict=True)
    captured = {}
    hooks = [getattr(encoder, name).register_forward_hook(
        lambda _m, _i, out, key=name: captured.__setitem__(key, out.detach()))
        for name in ("stage1", "stage2", "stage3", "stage4")]
    image = torch.from_numpy(np.ascontiguousarray(stacked[None])).float().div_(255).requires_grad_(True)
    try:
        geometry, logits = encoder.perception(image)
        lateral_grad = torch.autograd.grad(geometry[0, 0], image, retain_graph=True)[0]
        heading_grad = torch.autograd.grad(geometry[0, 1], image, retain_graph=True)[0]
        representative = captured["stage2"][0].relu().mean(dim=0).cpu().numpy()
        predicted = geometry[0].detach().cpu().numpy()
        comparison = {}
        for i, name in enumerate(GEOMETRY_FIELDS):
            target = float(true_geometry[i]) if true_geometry is not None else None
            if target is None and i == 0:
                target = lane
            elif target is None and i == 1:
                target = heading
            comparison[name] = {"predicted": float(predicted[i]), "true": target,
                                "error": None if target is None else float(predicted[i] - target)}
        result = {"event": "inspection", "inspection_type": "perception",
                  "geometry": comparison,
                  "activations": {name: {"shape": list(value.shape[1:]),
                                          "mean_abs": float(value.abs().mean()),
                                          "max_abs": float(value.abs().max())}
                                  for name, value in captured.items()},
                  "lateral_offset_saliency": {"max": float(lateral_grad.abs().max())},
                  "heading_error_saliency": {"max": float(heading_grad.abs().max())}}
        probabilities = logits[0].sigmoid().detach().cpu().numpy()
        if true_masks is not None:
            predicted_masks = probabilities >= .5
            target_masks = true_masks > .5
            ious = {}
            for index, name in enumerate(MASK_NAMES):
                union = np.logical_or(predicted_masks[index], target_masks[index]).sum()
                ious[name] = float(np.logical_and(predicted_masks[index], target_masks[index]).sum() / max(union, 1))
            result["segmentation_iou"] = ious
        if Image is not None:
            base = Image.fromarray(np.transpose(stacked[6:9], (1, 2, 0)), mode="RGB")
            def saliency_map(gradient):
                values = gradient.detach().abs().reshape(3, 3, 192, 320).mean(dim=(0, 1)).cpu().numpy()
                return values / max(float(np.percentile(values, 99.5)), 1e-12)
            panels = [_heat_overlay(base, np.asarray(Image.fromarray(
                np.uint8(np.clip(representative / max(float(np.percentile(representative, 99.5)), 1e-12), 0, 1)*255))
                .resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255),
                _heat_overlay(base, np.clip(saliency_map(lateral_grad), 0, 1)),
                _heat_overlay(base, np.clip(saliency_map(heading_grad), 0, 1))]
            # Render thresholded road/marking/sidewalk channels as a fourth
            # panel, with CARLA's three target classes in distinct colors.
            mask = np.stack((probabilities[0] >= .5, probabilities[1] >= .5,
                             probabilities[2] >= .5), axis=-1).astype(np.uint8)
            seg_color = mask * np.asarray([70, 190, 245], dtype=np.uint8)
            seg_image = Image.fromarray(seg_color, mode="RGB")
            if true_masks is not None:
                truth = np.stack((true_masks[0] > .5, true_masks[1] > .5,
                                  true_masks[2] > .5), axis=-1).astype(np.uint8)
                seg_image = Image.fromarray(np.where(truth, [40, 190, 70], seg_color).astype(np.uint8), mode="RGB")
            mask_panel = Image.blend(base, seg_image, .58)
            labels = ("Encoder activation", "Lateral offset saliency", "Heading error saliency", "Segmentation" )
            canvas = Image.new("RGB", (base.width * 4, base.height + 24), "#17191b")
            draw = ImageDraw.Draw(canvas)
            for index, (panel, label) in enumerate(zip((*panels, mask_panel), labels)):
                draw.text((index * base.width + 3, 4), label, fill="#eeeeea")
                canvas.paste(panel, (index * base.width, 24))
            buffer = BytesIO(); canvas.save(buffer, format="PNG")
            result["maps_png"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        return result
    finally:
        for hook in hooks:
            hook.remove()


def _inspection(checkpoint: Path, snapshot: Path, sample_index: int = 0, *, model_loader=None) -> dict:
    """Compute encoder activations, geometry comparison and separate action maps."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO

    if checkpoint.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        return _inspect_perception(checkpoint, snapshot, sample_index)

    with np.load(snapshot, allow_pickle=False) as data:
        rgb = np.asarray(data["rgb"], dtype=np.uint8)
        nav = np.asarray(data.get("navigation", np.array([0., 1., 0., 0.])), dtype=np.float32)
        measured_lane = float(data["lane_offset_m"].item()) if "lane_offset_m" in data else None
        measured_heading = float(data["heading_rad"].item()) if "heading_rad" in data else None
        if "geometry" in data and rgb.ndim == 5:
            if not 0 <= sample_index < len(rgb):
                raise IndexError(f"sample_index {sample_index} outside shard of {len(rgb)} rows")
            geometry_true = np.asarray(data["geometry"][sample_index], dtype=np.float32)
            measured_lane, measured_heading = float(geometry_true[0]), float(geometry_true[1])
            rgb = rgb[sample_index]
    if rgb.ndim == 4 and rgb.shape[0] == 3:  # [T,H,W,C] or [T,C,H,W]
        if rgb.shape[-1] == 3:
            rgb = np.transpose(rgb, (0, 3, 1, 2)).reshape(9, rgb.shape[1], rgb.shape[2])
        elif rgb.shape[1] == 3:
            rgb = rgb.reshape(9, rgb.shape[-2], rgb.shape[-1])
    if rgb.ndim == 3 and rgb.shape[0] == 9:
        stacked = rgb
    elif rgb.ndim == 3 and rgb.shape[-1] == 9:
        stacked = np.transpose(rgb, (2, 0, 1))
    else:
        raise ValueError(f"live RGB must contain three RGB frames, got {rgb.shape}")
    if nav.ndim > 1:
        nav = nav.reshape(-1, nav.shape[-1])[0]

    torch.set_num_threads(2)
    model = (model_loader or PPO.load)(str(checkpoint), device="cpu")
    policy = model.policy.eval()
    encoder = policy.features_extractor.vision
    captured = {}
    hooks = []
    for key in ("stem", "stage1", "stage2", "stage3", "stage4"):
        layer = getattr(encoder, key)
        hooks.append(layer.register_forward_hook(
            lambda _m, _i, out, name=key: captured.__setitem__(name, out.detach())))
    image = torch.from_numpy(stacked[None].copy()).float().div_(255).requires_grad_(True)
    navigation = torch.from_numpy(nav[None].copy()).float()
    obs = {"rgb": image, "navigation": navigation}
    try:
        features = policy.features_extractor(obs)
        latent_pi, latent_vf = policy.mlp_extractor(features)
        action_mean = policy.action_net(latent_pi)
        gradients = []
        for dim in range(action_mean.shape[1]):
            grad = torch.autograd.grad(action_mean[0, dim], image,
                                       retain_graph=dim + 1 < action_mean.shape[1])[0]
            # Collapse all three temporal RGB frames into one spatial saliency.
            gradients.append(grad.detach().abs().reshape(1, 3, 3, 192, 320).mean(dim=(1, 2))[0].cpu().numpy())
        representative = captured.get("stage2", captured.get("stage1"))
        activation = representative[0].relu().mean(dim=0).cpu().numpy()
        geometry = encoder.geometry_head(encoder(image.detach()))[0].detach().cpu().numpy()
        layers = {name: {"shape": list(value.shape[1:]),
                         "mean_abs": float(value.abs().mean()),
                         "max_abs": float(value.abs().max())}
                  for name, value in captured.items()}
        result = {
            "event": "inspection", "action_mean": [float(v) for v in action_mean.detach().flatten()],
            "value": float(policy.value_net(latent_vf)[0, 0].detach()),
            "activations": layers,
            "geometry": {"predicted_lateral_offset_m": float(geometry[0]),
                         "measured_lateral_offset_m": measured_lane,
                         "lateral_error_m": None if measured_lane is None else float(geometry[0] - measured_lane),
                         "predicted_heading_rad": float(geometry[1]),
                         "measured_heading_rad": measured_heading,
                         "heading_error_rad": None if measured_heading is None else float(geometry[1] - measured_heading)},
            "steering_saliency": {"max": float(gradients[0].max())},
            "acceleration_saliency": {"max": float(gradients[1].max()) if len(gradients) > 1 else None},
        }
        if Image is not None:
            base = Image.fromarray(np.transpose(stacked[6:9], (1, 2, 0)), mode="RGB")
            # Resize all three maps to the 320x192 camera coordinates.
            def map_image(values):
                norm = values / max(float(np.percentile(values, 99.5)), 1e-12)
                norm = np.clip(norm, 0, 1)
                return Image.fromarray((norm * 255).astype("uint8")).resize(base.size, Image.Resampling.BILINEAR)
            panels = [_heat_overlay(base, np.asarray(map_image(activation), dtype=np.float32) / 255.0),
                      _heat_overlay(base, np.asarray(map_image(gradients[0]), dtype=np.float32) / 255.0),
                      _heat_overlay(base, np.asarray(map_image(gradients[1]), dtype=np.float32) / 255.0)]
            labels = ("Encoder activation", "Steering saliency", "Acceleration saliency")
            canvas = Image.new("RGB", (base.width * 3, base.height + 24), "#17191b")
            draw = ImageDraw.Draw(canvas)
            for index, (panel, label) in enumerate(zip(panels, labels)):
                draw.text((index * base.width + 3, 4), label, fill="#eeeeea")
                canvas.paste(panel, (index * base.width, 24))
            buffer = BytesIO()
            canvas.save(buffer, format="PNG")
            result["maps_png"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        return result
    finally:
        for hook in hooks:
            hook.remove()


class Monitor:
    def __init__(self, root: tk.Tk, *, embedded=False):
        self.root = root
        self.embedded = embedded
        self.root.title("Model D · Driving monitor")
        self.root.geometry("1240x840")
        self.root.minsize(980, 700)
        self.process = None
        self.run_dir: Path | None = None
        self.events: queue.Queue = queue.Queue()
        self.live_detail = tk.StringVar(value="Waiting for live.npz")
        self.status = tk.StringVar(value="Ready")
        self.steps = tk.StringVar(value="—")
        self.fps = tk.StringVar(value="—")
        self.seconds = tk.StringVar(value="—")
        self.reward = tk.StringVar(value="—")
        self.checkpoints = tk.StringVar(value="—")
        self.completion = tk.StringVar(value="—")
        self.value_loss = tk.StringVar(value="—")
        self.explained = tk.StringVar(value="—")
        self.aux_loss = tk.StringVar(value="—")
        self.run_text = tk.StringVar(value="No run folder selected")
        self.output = tk.StringVar(value=str(RUNS / time.strftime("run_%Y%m%d_%H%M%S")))
        self.perception = tk.StringVar(value=str(RUNS / "perception" / "best.pt"))
        self.validation = tk.StringVar(value=str(RUNS / "perception" / "validation.json"))
        self.dataset = tk.StringVar(value=str(RUNS / "corpus" / "data"))
        self.checkpoint = tk.StringVar()
        self.sample_index = tk.StringVar(value="0")
        self.pipeline_status = tk.StringVar(value="Pipeline status: waiting")
        self.supervised_status = tk.StringVar(value="Perception history: waiting")
        self.device = tk.StringVar(value="cuda")
        self.steps_budget = tk.StringVar(value="131072")
        self.final_eval = tk.BooleanVar(value=False)
        self.fixed_image = tk.BooleanVar(value=False)
        self.maps_photo = None
        self.photo = None
        self.series = {"reward": [], "completion": [], "progress": []}
        self.external_offset = 0
        self.external_events = None
        self._build()
        self._attach_default()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(200, self._poll)

    def _build(self):
        if not self.embedded:
            style = ttk.Style(self.root)
            style.theme_use("clam")
            style.configure("TFrame", background="#17191b")
            style.configure("TLabel", background="#17191b", foreground="#eeeeea", font=("Segoe UI", 10))
            style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
            style.configure("Value.TLabel", font=("Segoe UI", 14, "bold"), foreground="#e7b66a")
        outer = ttk.Frame(self.root, padding=14); outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer); header.pack(fill="x")
        ttk.Label(header, text="Model D driving", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status).pack(side="right")

        config = ttk.LabelFrame(outer, text="Run", padding=8); config.pack(fill="x", pady=(10, 8))
        self._path_row(config, "Output", self.output, self._pick_output, row=0)
        self._path_row(config, "Perception", self.perception, lambda: self._pick_file(self.perception, "Perception checkpoint"), row=1)
        self._path_row(config, "Validation", self.validation, lambda: self._pick_file(self.validation, "Validation report"), row=2)
        self._path_row(config, "Corpus", self.dataset, lambda: self._pick_dir(self.dataset, "Perception corpus"), row=3)
        opts = ttk.Frame(config); opts.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(opts, text="Device").pack(side="left")
        ttk.Combobox(opts, textvariable=self.device, values=("cuda", "cpu"), width=7, state="readonly").pack(side="left", padx=(4, 12))
        ttk.Label(opts, text="Step budget").pack(side="left")
        ttk.Entry(opts, textvariable=self.steps_budget, width=10).pack(side="left", padx=4)
        ttk.Button(opts, text="Choose checkpoint…", command=self._pick_checkpoint).pack(side="left", padx=(12, 4))
        ttk.Label(opts, textvariable=self.checkpoint).pack(side="left", fill="x", expand=True)

        controls = ttk.Frame(outer); controls.pack(fill="x", pady=(0, 8))
        self.start_button = ttk.Button(controls, text="Start training", command=self.start)
        self.start_button.pack(side="left")
        self.pause_button = ttk.Button(controls, text="Pause safely (STOP)", command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=5)
        self.resume_button = ttk.Button(controls, text="Resume same folder", command=self.resume, state="disabled")
        self.resume_button.pack(side="left")
        ttk.Button(controls, text="Evaluate checkpoint", command=self.evaluate).pack(side="left", padx=5)
        ttk.Button(controls, text="Inspect live frame", command=self.inspect_live).pack(side="left")
        ttk.Button(controls, text="Inspect corpus sample…", command=self.inspect_corpus).pack(side="left", padx=(5, 0))
        ttk.Label(controls, text="row").pack(side="left", padx=(7, 2))
        ttk.Entry(controls, textvariable=self.sample_index, width=5).pack(side="left")
        ttk.Checkbutton(controls, text="Final held out town", variable=self.final_eval).pack(side="left", padx=(12, 4))
        ttk.Checkbutton(controls, text="Fixed image", variable=self.fixed_image).pack(side="left")
        pipeline = ttk.Frame(outer); pipeline.pack(fill="x", pady=(0, 2))
        ttk.Label(pipeline, textvariable=self.pipeline_status).pack(side="left")
        ttk.Button(pipeline, text="Start / resume full study", command=self.resume_study).pack(side="right")
        ttk.Button(pipeline, text="Pause full study", command=self.pause_study).pack(side="right", padx=5)
        ttk.Label(outer, textvariable=self.supervised_status).pack(anchor="w", pady=(0, 6))

        cards = ttk.Frame(outer); cards.pack(fill="x", pady=(0, 8))
        for title, var in (("Steps", self.steps), ("Seconds", self.seconds), ("FPS", self.fps), ("Reward", self.reward),
                           ("Checkpoint score", self.checkpoints), ("Completion", self.completion),
                           ("Value loss", self.value_loss), ("Explained variance", self.explained),
                           ("Aux loss", self.aux_loss)):
            card = ttk.LabelFrame(cards, text=title, padding=7); card.pack(side="left", fill="x", expand=True, padx=2)
            ttk.Label(card, textvariable=var, style="Value.TLabel").pack(anchor="w")

        panes = ttk.Panedwindow(outer, orient="horizontal"); panes.pack(fill="both", expand=True)
        left = ttk.Frame(panes, padding=6); right = ttk.Frame(panes, padding=6)
        panes.add(left, weight=3); panes.add(right, weight=2)
        ttk.Label(left, text="Latest camera frame · geometry comparison · encoder and action maps").pack(anchor="w")
        self.camera = tk.Label(left, text="Camera preview appears when the driver writes live.npz.",
                               bg="#090a0b", fg="#aaa", height=13)
        self.camera.pack(fill="both", expand=True, pady=(5, 4))
        self.geometry_text = tk.StringVar(value="Geometry comparison: waiting for inspection")
        ttk.Label(left, textvariable=self.geometry_text, wraplength=720).pack(anchor="w")
        self.maps = tk.Label(left, text="CNN activation · steering saliency · acceleration saliency",
                             bg="#17191b", fg="#aaa")
        self.maps.pack(fill="x", pady=(6, 3))
        ttk.Label(left, textvariable=self.live_detail).pack(anchor="w")
        ttk.Label(right, text="Training events").pack(anchor="w")
        self.chart = tk.Canvas(right, height=156, bg="#0d0f10", highlightthickness=0)
        self.chart.pack(fill="x", pady=(5, 0))
        self.chart.bind("<Configure>", lambda _event: self._draw_chart())
        self.log = tk.Text(right, bg="#0d0f10", fg="#ddddda", insertbackground="white",
                           relief="flat", wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(5, 0))

    def _path_row(self, parent, label, variable, callback, row):
        ttk.Label(parent, text=label, width=12).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        ttk.Button(parent, text="Browse…", command=callback).grid(row=row, column=2, pady=2)
        parent.columnconfigure(1, weight=1)

    def _pick_output(self): self._pick_dir(self.output, "Select output/run folder")
    def _pick_dir(self, variable, title):
        path = filedialog.askdirectory(title=title, initialdir=Path(variable.get()).parent if variable.get() else RUNS)
        if path: variable.set(path)
    def _pick_file(self, variable, title):
        path = filedialog.askopenfilename(title=title, initialdir=ROOT,
                                          filetypes=(("Checkpoint/report", "*.pt *.json *.zip"), ("All files", "*.*")))
        if path: variable.set(path)
    def _pick_checkpoint(self): self._pick_file(self.checkpoint, "Select PPO checkpoint")

    def _attach_default(self):
        path = RUNS / "driving"
        if (path / "status.json").exists():
            self._set_run(path)
            self.external_events = path / "events.jsonl"

    def _set_run(self, path: Path):
        self.run_dir = path
        self.output.set(str(path))
        self.run_text.set(str(path))
        self._poll_status()

    def _train_command(self):
        return [self._worker_python(), "-m", "model_d.driving", "train", str(self.run_dir),
                "--perception", self.perception.get(), "--validation", self.validation.get(),
                "--dataset", self.dataset.get(), "--device", self.device.get(),
                "--steps", self.steps_budget.get(), "--monitor"]

    def _eval_command(self):
        command = [self._worker_python(), "-m", "model_d.driving", "evaluate", str(self.run_dir),
                   "--checkpoint", self.checkpoint.get(), "--device", self.device.get(), "--monitor"]
        if self.final_eval.get(): command.append("--final")
        if self.fixed_image.get(): command.append("--fixed-image")
        return command

    def _worker_python(self):
        return str(CUDA_PYTHON) if self.device.get() == "cuda" and CUDA_PYTHON.is_file() else sys.executable

    def _launch(self, command):
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("Worker active", "The selected Model D worker is still running.")
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.exit_reported = False
        self.external_events = None
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding="utf-8", errors="replace", bufsize=1,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self.status.set(f"Could not start: {exc}"); return
        self.status.set("Starting worker…")
        self.start_button.configure(state="disabled")
        self.pause_button.configure(state="normal" if "train" in command else "disabled")
        self.resume_button.configure(state="disabled")
        threading.Thread(target=self._read_worker, args=(self.process,), daemon=True).start()
        self._append("Launched: " + subprocess.list2cmdline(command))

    def _read_worker(self, process):
        for line in process.stdout:
            try: event = json.loads(line)
            except ValueError: event = {"event": "log", "text": line.rstrip()}
            self.events.put(event)

    def start(self):
        if self._study_active() or (self.process is not None and self.process.poll() is None):
            self.status.set("Wait for the active worker before starting another")
            return
        if not self.perception.get().strip() or not self.validation.get().strip():
            messagebox.showwarning("Choose inputs", "Select the perception checkpoint and validation report first.")
            return
        self._set_run(Path(self.output.get()).expanduser())
        stop = self.run_dir / "STOP"
        if stop.exists(): stop.unlink()
        self._launch(self._train_command())

    def pause(self):
        if not self.run_dir: return
        (self.run_dir / "STOP").write_text("pause requested from Model D monitor\n", encoding="utf-8")
        self.status.set("Pause requested · waiting for rollout/checkpoint boundary")
        self.pause_button.configure(state="disabled")

    def resume(self):
        if not self.run_dir: return
        if self.process is not None and self.process.poll() is None:
            self.status.set("Waiting for current worker to stop")
            return
        stop = self.run_dir / "STOP"
        if not stop.exists():
            self.status.set("No STOP marker found; select Start to extend this run")
            return
        stop.unlink()
        # Continue from this exact output directory. The trainer restores
        # status.json and the committed PPO checkpoint automatically.
        self._launch(self._train_command())

    def evaluate(self):
        if not self.checkpoint.get().strip():
            self._pick_checkpoint()
        if not self.checkpoint.get().strip(): return
        if (self.process is not None and self.process.poll() is None) or self._study_active():
            self.status.set("Wait for the active study to finish or pause before evaluating")
            return
        self._set_run(RUNS / time.strftime("evaluation_%Y%m%d_%H%M%S"))
        self._launch(self._eval_command())

    def inspect_live(self):
        checkpoint = self.checkpoint.get().strip()
        snapshot = self.run_dir / "live.npz" if self.run_dir else None
        if not checkpoint or not Path(checkpoint).exists():
            messagebox.showinfo("Choose checkpoint", "Select a Model D PPO checkpoint first."); return
        if snapshot is None or not snapshot.exists():
            messagebox.showinfo("No live frame", "Start or select a monitored run with live.npz."); return
        self.status.set("Inspecting encoder and separate action saliencies…")
        threading.Thread(target=self._inspect_worker, args=(checkpoint, snapshot, 0), daemon=True).start()

    def inspect_corpus(self):
        checkpoint = self.checkpoint.get().strip()
        if not checkpoint:
            self._pick_checkpoint()
            checkpoint = self.checkpoint.get().strip()
        if not checkpoint: return
        shard = filedialog.askopenfilename(title="Select a Model D corpus shard",
                                           initialdir=self.dataset.get(),
                                           filetypes=(("Corpus shards", "*.npz"), ("All files", "*.*")))
        if not shard: return
        try: row = int(self.sample_index.get())
        except ValueError:
            messagebox.showerror("Invalid sample row", "Sample row must be an integer."); return
        self.status.set("Inspecting corpus geometry and segmentation…")
        threading.Thread(target=self._inspect_worker, args=(checkpoint, Path(shard), row), daemon=True).start()

    def _inspect_worker(self, checkpoint, snapshot, sample_index=0):
        runtime = str(CUDA_PYTHON) if CUDA_PYTHON.is_file() else sys.executable
        command = [runtime, "-m", "model_d.monitor", "inspect",
                   "--checkpoint", checkpoint, "--snapshot", str(snapshot),
                   "--sample-index", str(sample_index)]
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=180)
            if result.returncode:
                self.events.put({"event": "inspection_error", "text": result.stderr[-3000:] or result.stdout[-3000:]})
            else:
                self.events.put(json.loads(result.stdout.strip().splitlines()[-1]))
        except Exception as exc:
            self.events.put({"event": "inspection_error", "text": str(exc)})

    def _append(self, text):
        self.log.configure(state="normal"); self.log.insert("end", text + "\n")
        self.log.see("end"); self.log.configure(state="disabled")

    def _event(self, event):
        kind = event.get("event", event.get("kind", "log"))
        if kind == "rollout" or "steps" in event:
            if "steps" in event: self.steps.set(f"{int(event['steps']):,}")
            for key, var, fmt in (("seconds", self.seconds, ".1f"), ("fps", self.fps, ".1f"), ("reward", self.reward, ".3f"),
                                  ("checkpoint_score", self.checkpoints, ".2f"),
                                  ("completion", self.completion, ".1%"),
                                  ("value_loss", self.value_loss, ".4f"),
                                  ("explained_variance", self.explained, ".3f"),
                                  ("aux_loss", self.aux_loss, ".4f")):
                value = event.get(key)
                if value is not None: var.set(format(float(value), fmt))
            if event.get("phase"): self.status.set(str(event["phase"]))
            self._append(json.dumps(event, ensure_ascii=False))
        elif kind == "evaluation":
            if event.get("checkpoint_score") is not None: self.checkpoints.set(f"{float(event['checkpoint_score']):.2f}")
            if event.get("completion") is not None: self.completion.set(f"{float(event['completion']):.1%}")
            self.status.set(str(event.get("phase", "evaluation")))
            self._append(json.dumps(event, ensure_ascii=False))
        elif kind == "inspection":
            geometry = event.get("geometry", {})
            if event.get("inspection_type") == "perception":
                def compare(name, suffix):
                    row = geometry.get(name, {})
                    true = row.get("true")
                    return f"{suffix}: pred {row.get('predicted', float('nan')):.3f}, " + (
                        "truth unavailable" if true is None else f"truth {true:.3f}, Δ {row.get('error', float('nan')):+.3f}")
                iou = event.get("segmentation_iou", {})
                iou_text = " · mask IoU " + ", ".join(f"{key} {value:.2f}" for key, value in iou.items()) if iou else ""
                self.geometry_text.set("Perception · " + compare("lateral_offset_m", "lateral m") +
                                       " · " + compare("heading_error_rad", "heading rad") + iou_text)
                self._append("Geometry prediction vs truth (all fields): " + json.dumps(geometry, ensure_ascii=False))
            else:
                fmt = lambda value: "—" if value is None else f"{float(value):.3f}"
                self.geometry_text.set(
                    f"Driving geometry · lane predicted {fmt(geometry.get('predicted_lateral_offset_m'))} m / "
                    f"measured {fmt(geometry.get('measured_lateral_offset_m'))} m / Δ {fmt(geometry.get('lateral_error_m'))}; "
                    f"heading predicted {fmt(geometry.get('predicted_heading_rad'))} rad / "
                    f"measured {fmt(geometry.get('measured_heading_rad'))} rad / Δ {fmt(geometry.get('heading_error_rad'))}")
            layers = event.get("activations", {})
            self.status.set("Inspection ready · " + ", ".join(f"{k} {v['shape']}" for k, v in layers.items()))
            if Image is not None and event.get("maps_png"):
                image = Image.open(BytesIO(base64.b64decode(event["maps_png"])))
                image.thumbnail((900, 400)); self.maps_photo = ImageTk.PhotoImage(image)
                self.maps.configure(image=self.maps_photo, text="")
            self._append("Inspection: action=" + str(event.get("action_mean")) + " geometry=" + str(geometry))
        elif kind == "inspection_error":
            self.status.set("Inspection failed"); self._append("Inspection error: " + event.get("text", "unknown"))
        elif kind in {"evaluation", "study_end", "finished", "done"}:
            self.status.set(str(event.get("phase", kind))); self._append(json.dumps(event, ensure_ascii=False))
        elif kind in {"error", "exception"}:
            self.status.set("Worker error"); self._append("ERROR: " + str(event.get("text", event.get("error", event))))
        else:
            self._append(str(event.get("text") or json.dumps(event, ensure_ascii=False)))

    def _poll_live(self):
        if not self.run_dir: return
        path = self.run_dir / "live.npz"
        if not path.exists(): return
        try:
            import numpy as np
            with np.load(path, allow_pickle=False) as data:
                rgb = np.asarray(data["rgb"], dtype=np.uint8)
                nav = np.asarray(data.get("navigation", np.zeros(4)), dtype=np.float32).reshape(-1)
                action = np.asarray(data.get("action", np.zeros(2)), dtype=np.float32).reshape(-1)
                speed = float(data["speed_mps"].item()) if "speed_mps" in data else float("nan")
                lane = float(data["lane_offset_m"].item()) if "lane_offset_m" in data else float("nan")
                heading = float(data["heading_rad"].item()) if "heading_rad" in data else float("nan")
            if rgb.shape == (9, 192, 320): rgb = rgb[6:9].transpose(1, 2, 0)
            elif rgb.shape == (3, 192, 320): rgb = rgb.transpose(1, 2, 0)
            elif rgb.ndim == 4 and rgb.shape[0] == 3: rgb = rgb[-1]
            if Image is not None and rgb.ndim == 3 and rgb.shape[-1] == 3:
                preview = Image.fromarray(rgb); preview.thumbnail((780, 400))
                self.photo = ImageTk.PhotoImage(preview); self.camera.configure(image=self.photo, text="")
            self.live_detail.set(f"Navigation {np.array2string(nav, precision=2)} · action {np.array2string(action, precision=2)} · "
                                 f"speed {speed:.1f} m/s · lane {lane:.2f} m · heading {heading:.3f} rad")
        except (OSError, ValueError, KeyError):
            pass

    def _poll_status(self):
        if self.run_dir:
            try:
                state = json.loads((self.run_dir / "status.json").read_text(encoding="utf-8"))
                self.status.set(str(state.get("status", state.get("phase", "Ready"))))
                if "steps" in state: self.steps.set(f"{int(state['steps']):,}")
            except (OSError, ValueError, TypeError): pass
        try:
            study = json.loads((RUNS / "study_status.json").read_text(encoding="utf-8"))
            phases = study.get("phases", [])
            latest = phases[-1] if phases else {}
            self.pipeline_status.set(f"Pipeline: {study.get('status', 'unknown')} · "
                                     f"{latest.get('phase', 'no active phase')} ({latest.get('status', 'pending')})")
        except (OSError, ValueError, TypeError):
            self.pipeline_status.set("Pipeline: no study_status.json")
        for history_path in (RUNS / "perception" / "history.json", RUNS / "perception" / "training.json"):
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
                rows = history.get("history", [])
                last = rows[-1] if rows else {}
                self.supervised_status.set(f"Perception history · epoch {history.get('epoch', last.get('epoch', '—'))} · "
                                           f"best {history.get('best_epoch', '—')} · {history_path.name}")
                break
            except (OSError, ValueError, TypeError):
                self.supervised_status.set("Perception history: waiting for perception/history.json")

    def _poll(self):
        while True:
            try: event = self.events.get_nowait()
            except queue.Empty: break
            self._track_event(event)
        if self.external_events and self.external_events.exists():
            with self.external_events.open("rb") as stream:
                stream.seek(self.external_offset)
                for line in iter(stream.readline, b""):
                    if not line.endswith(b"\n"):
                        break
                    self.external_offset = stream.tell()
                    try:
                        self._track_event(json.loads(line))
                    except ValueError:
                        continue
        self._poll_live()
        self._poll_status()
        active = self.process is not None and self.process.poll() is None
        self.start_button.configure(state="disabled" if active or self._study_active() else "normal")
        stop = self.run_dir / "STOP" if self.run_dir else None
        paused = bool(stop and stop.exists()) and not active
        self.pause_button.configure(state="normal" if active and not (stop and stop.exists()) else "disabled")
        self.resume_button.configure(state="normal" if paused else "disabled")
        if self.process is not None and not active and not getattr(self, "exit_reported", False):
            self._append(f"Worker exited with code {self.process.returncode}")
            self.exit_reported = True
        self.root.after(250, self._poll)

    def _study_active(self):
        try:
            status = json.loads((RUNS / "study_status.json").read_text(encoding="utf-8"))
            pid = status.get("pid")
            if not pid:
                return False
            if sys.platform == "win32":
                import ctypes
                from ctypes import wintypes
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
                kernel.OpenProcess.restype = wintypes.HANDLE
                kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
                kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
                handle = kernel.OpenProcess(0x1000, False, int(pid))
                if not handle:
                    return ctypes.get_last_error() == 5
                try:
                    code = wintypes.DWORD()
                    return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
                finally:
                    kernel.CloseHandle(handle)
            return status.get("status") == "running"
        except (OSError, ValueError):
            return False

    def resume_study(self):
        if self._study_active() or (self.process is not None and self.process.poll() is None):
            self.status.set("Wait for the active worker to finish its checkpoint")
            return
        path = RUNS / "study_status.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        config = state.get("config", {})
        for stage in ("", "corpus", "perception", "driving"):
            marker = RUNS / stage / "STOP"
            if marker.exists():
                marker.unlink()
        self._set_run(RUNS)
        command = [self._worker_python(), "-B", "-u", "-m", "model_d.study"]
        options = {"records": 20000, "epochs": 10, "batch_size": 16, "steps": 65536,
                   "seed": 42, "port": 28350, "device": self.device.get()}
        for key, default in options.items():
            command.extend(("--" + key.replace("_", "-"), str(config.get(key, default))))
        if config.get("balance_recovery"):
            command.append("--balance-recovery")
        self._launch(command)

    def pause_study(self):
        path = RUNS / "study_status.json"
        if not path.is_file() or not self._study_active():
            self.status.set("No full study worker is active")
            return
        state = json.loads(path.read_text(encoding="utf-8"))
        phases = state.get("phases", [])
        phase = phases[-1]["phase"] if phases else ""
        stage = {"collection": "corpus", "supervised": "perception", "driving": "driving"}.get(phase)
        target = RUNS / stage if stage else RUNS
        target.mkdir(exist_ok=True)
        (target / "STOP").write_text("Pause requested from Model D monitor\n", encoding="utf-8")
        self.status.set("Pause requested at the current phase boundary")

    def _track_event(self, event):
        changed = False
        for key in self.series:
            value = event.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value):
                self.series[key] = [*self.series[key][-179:], float(value)]
                changed = True
        if changed:
            self._draw_chart()
        self._event(event)

    def _draw_chart(self):
        c = self.chart
        c.delete("all")
        width = c.winfo_width()
        for index, (key, color) in enumerate(zip(self.series, ("#e7b66a", "#86c69a", "#83b6ed"))):
            y = 12 + 51 * index
            values = self.series[key]
            c.create_text(8, y, text=key.replace("_", " ").title(), fill=color, anchor="w")
            if len(values) < 2 or width < 120:
                continue
            low, high = (min(values), max(values)) if key == "reward" else (0., 1.)
            scale = max(high - low, 1e-6)
            points = [coordinate for j, value in enumerate(values)
                      for coordinate in (8 + j * (width - 16) / (len(values) - 1),
                                         y + 37 - 24 * (value - low) / scale)]
            c.create_line(*points, fill=color, width=2)

    def _close(self):
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    inspect = sub.add_parser("inspect", help="compute live CNN/action saliency maps")
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--snapshot", type=Path, required=True)
    inspect.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(_inspection(args.checkpoint, args.snapshot, args.sample_index), allow_nan=False), flush=True)
        return
    if tk is None:
        parser.error("Model D monitor needs a Python runtime with Tk")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Model D monitor needs a graphical desktop: {exc}", file=sys.stderr)
        return
    Monitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
