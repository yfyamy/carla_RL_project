
"""Streaming supervised training and validation for Model D perception.

Run with ``python -m model_d.perception train --data ...``. No simulator is
started by this module. Training reads one committed shard at a time and keeps
only minibatches on the accelerator.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import GEOMETRY_FIELDS
from .network import VisualEncoder


# Approximate practical unit scales; standardized MSE makes unlike labels
# (meters, radians, and inverse meters) contribute comparably.
# Errors are normalized in physical units at the scale of meaningful
# disturbances; a 6-degree recovery heading must not be washed out by metres.
GEOMETRY_SCALE = np.asarray([1., .16, .03, .025, .02, .8, 1.3, 2., 1.5, 1.5, 1.5, .04, .12],
                            dtype=np.float32)
MASK_NAMES = ("drivable_road", "lane_marking", "sidewalk")
SEG_POS_WEIGHT = (1.0, 8.0, 1.5)


def mirror_recovery(rgb, geometry, masks, rows):
    rgb[rows] = rgb[rows].flip(-1)
    masks[rows] = masks[rows].flip(-1)
    geometry[rows] *= geometry.new_tensor([-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, -1, -1])
    geometry[rows, 8:10] = geometry[rows, 8:10].flip(-1)


def recovery_geometry_loss(error, geometry):
    loss_map = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    weight = torch.ones_like(loss_map)
    displaced = geometry[:, 0].abs() >= .30
    angled = geometry[:, 1].abs() >= .06
    weight[:, 0] += 2. * displaced
    weight[:, 1] += 1.5 * angled
    weight[:, 5:10] += .5 * (displaced | angled).unsqueeze(1)
    return (loss_map * weight).sum() / weight.sum()


def _atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _as_input(rgb, device):
    # Stored [B,T,H,W,RGB], network accepts [B,9,H,W] oldest to newest.
    x = torch.as_tensor(np.asarray(rgb), device=device)
    if x.ndim != 5 or tuple(x.shape[1:]) != (3, 192, 320, 3):
        raise ValueError("rgb must be uint8[B,3,192,320,3]")
    return x.permute(0, 1, 4, 2, 3).reshape(-1, 9, 192, 320).float().div_(255.)


class PerceptionTrainer:
    def __init__(self, data_root, output, *, device=None, seed=0, learning_rate=2e-4,
                 batch_size=8, resume=True):
        self.data_root, self.output = Path(data_root), Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed, self.batch_size = int(seed), int(batch_size)
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            memory_fraction = os.environ.get("MODEL_D_PERCEPTION_CUDA_FRACTION")
            if memory_fraction:
                device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
                torch.cuda.set_per_process_memory_fraction(float(memory_fraction), device_index)
            torch.backends.cudnn.benchmark = True
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.model = VisualEncoder(in_channels=9, feature_dim=512, geometry_dim=len(GEOMETRY_FIELDS)).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
        self.epoch = 0
        self.best_score = float("inf")
        self.best_epoch = None
        self.history = []
        self._cf_bank = None
        self.resume = bool(resume)
        self._restore()

    def _restore(self):
        path = self.output / "resume.pt"
        if not self.resume or not path.exists():
            return
        # Keep RNG ByteTensors on CPU; torch.set_rng_state rejects CUDA tensors.
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epoch = int(state["epoch"])
        self.best_score = float(state["best_score"])
        self.best_epoch = state.get("best_epoch")
        self.history = state.get("history", [])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if self.device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    @staticmethod
    def _input_targets(batch, rows, device):
        x = _as_input(batch["rgb"][rows], device)
        # The newest observed frame is the supervised segmentation target.
        geometry = torch.as_tensor(batch["geometry"][rows], device=device, dtype=torch.float32)
        segmentation = torch.as_tensor(batch["segmentation"][rows, -1], device=device, dtype=torch.float32)
        return x, geometry, segmentation

    def _forward_loss(self, x, geometry, segmentation, *, balance_recovery=False):
        with self._autocast():
            pred_g, pred_s = self.model.perception(x)
        pred_g, pred_s = pred_g.float(), pred_s.float()
        scale = torch.as_tensor(GEOMETRY_SCALE, device=self.device)
        error = (pred_g - geometry) / scale
        geometry_loss = (recovery_geometry_loss(error, geometry) if balance_recovery
                         else F.smooth_l1_loss(error, torch.zeros_like(error)))
        pos_weight = torch.as_tensor(SEG_POS_WEIGHT, device=self.device).view(1, 3, 1, 1)
        seg_loss = F.binary_cross_entropy_with_logits(pred_s, segmentation, pos_weight=pos_weight)
        return geometry_loss + seg_loss, geometry_loss, seg_loss

    def _perception(self, x):
        with self._autocast():
            pred_g, pred_s = self.model.perception(x)
        return pred_g.float(), pred_s.float()

    def _autocast(self):
        return (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self.use_bf16 else nullcontext())

    def _counterfactual_bank(self, split):
        if self._cf_bank is not None:
            return self._cf_bank
        bank, roads = [], set()
        for path in sorted(self.data_root.glob("shard_*.npz")):
            with np.load(path, allow_pickle=False) as stored:
                records = [json.loads(str(item)) for item in stored["records_json"]]
                for i, meta in enumerate(records):
                    if meta.get("split") != split:
                        continue
                    road = (str(meta.get("town")), str(meta.get("road_id")))
                    if road in roads:
                        continue
                    roads.add(road)
                    bank.append({"rgb": stored["rgb"][i].copy(),
                                 "geometry": stored["geometry"][i].copy(),
                                 "road": road, "metadata": meta})
                    if len(bank) >= 256:
                        break
            if len(bank) >= 256:
                break
        self._cf_bank = bank
        return bank

    def _wrong_image_batch(self, x, geometry, records, split):
        bank = self._counterfactual_bank(split)
        if not bank:
            return x, 0
        current = geometry.detach().cpu().numpy()
        out_rgb = []
        valid = 0
        for i, meta in enumerate(records):
            road = (str(meta.get("town")), str(meta.get("road_id")))
            candidates = [item for item in bank if item["road"] != road and
                          (abs(float(item["geometry"][0]) - float(current[i, 0])) >= .35 or
                           abs(float(item["geometry"][1]) - float(current[i, 1])) >= .12)]
            if candidates:
                key = hashlib.sha256((str(meta.get("episode_id")) + ":" +
                                      str(meta.get("frame_id"))).encode("utf-8")).digest()
                source = candidates[int.from_bytes(key[:4], "little") % len(candidates)]
                out_rgb.append(source["rgb"])
                valid += 1
            else:
                out_rgb.append(np.zeros((3, 192, 320, 3), dtype=np.uint8))
        replacement = _as_input(np.stack(out_rgb), self.device)
        return replacement, valid

    def _batches(self, split, *, shuffle):
        shards = list(self.data_root.glob("shard_*.npz"))
        if shuffle:
            random.Random(self.seed + self.epoch).shuffle(shards)
        # Load and filter one shard at a time; shuffling is bounded to rows in
        # that shard, and the full corpus is never concatenated in memory.
        for path in shards:
            import json as _json
            with np.load(path, allow_pickle=False) as stored:
                records = [_json.loads(str(item)) for item in stored["records_json"]]
                keep = np.asarray([r.get("split") == split for r in records])
                if not keep.any():
                    continue
                batch = {key: stored[key][keep] for key in ("rgb", "geometry", "segmentation")}
            records = [r for r, include in zip(records, keep) if include]
            n = len(records)
            order = np.random.permutation(n) if shuffle else np.arange(n)
            for start in range(0, n, self.batch_size):
                rows = order[start:start + self.batch_size]
                yield self._input_targets(batch, rows, self.device), [records[int(i)] for i in rows]

    @torch.no_grad()
    def evaluate(self, split="validation", *, perturbation=None, max_samples=None, save_previews=False):
        self.model.eval()
        sums = {"count": 0, "geometry_abs": np.zeros(len(GEOMETRY_FIELDS)), "geometry_sq": np.zeros(len(GEOMETRY_FIELDS)),
                "geometry_signed": np.zeros(len(GEOMETRY_FIELDS)), "mask_intersection": np.zeros(3),
                "mask_union": np.zeros(3), "loss_g": 0., "loss_s": 0., "wrong_image_count": 0}
        groups = {}
        towns = {}
        displaced = {"left": {"count": 0, "correct": 0, "signed_error": 0.},
                     "right": {"count": 0, "correct": 0, "signed_error": 0.}}
        preview_dir = self.output / "validation_previews"
        for (x, g, y), records in self._batches(split, shuffle=False):
            if max_samples is not None and sums["count"] >= max_samples:
                break
            if perturbation == "no_image":
                x = torch.zeros_like(x)
            elif perturbation == "temporal_fixed":
                x = x.reshape(-1, 3, 3, 192, 320)[:, -1:].expand(-1, 3, -1, -1, -1).reshape(-1, 9, 192, 320)
            elif perturbation == "repeated_frame":
                x = x.reshape(-1, 3, 3, 192, 320)[:, -1:].expand(-1, 3, -1, -1, -1).reshape(-1, 9, 192, 320)
            elif perturbation == "wrong_image":
                x, valid_wrong = self._wrong_image_batch(x, g, records, split)
                sums["wrong_image_count"] += valid_wrong
            elif perturbation == "color_bias":
                x = (x + .15).clamp(0., 1.)
            elif perturbation == "sign_patch":
                # Synthetic sign-like patch tests sensitivity to a salient color cue.
                x = x.clone()
                x[:, 6:9, 8:48, 136:184] = torch.tensor([1., .05, .05], device=x.device).view(1, 3, 1, 1)
            pg, ps = self._perception(x)
            scale = torch.as_tensor(GEOMETRY_SCALE, device=self.device)
            lg = F.smooth_l1_loss((pg - g) / scale, torch.zeros_like(g))
            pos_weight = torch.as_tensor(SEG_POS_WEIGHT, device=self.device).view(1, 3, 1, 1)
            ls = F.binary_cross_entropy_with_logits(ps, y, pos_weight=pos_weight)
            pg = pg.cpu().numpy(); g_np = g.cpu().numpy()
            pred = (ps.sigmoid() > .5).cpu().numpy(); truth = y.cpu().numpy() > .5
            take = len(records) if max_samples is None else min(len(records), max_samples - sums["count"])
            for i in range(take):
                sums["geometry_abs"] += np.abs(pg[i] - g_np[i]); sums["geometry_sq"] += np.square(pg[i] - g_np[i])
                sums["geometry_signed"] += pg[i] - g_np[i]
                sums["mask_intersection"] += np.logical_and(pred[i], truth[i]).sum(axis=(1, 2))
                sums["mask_union"] += np.logical_or(pred[i], truth[i]).sum(axis=(1, 2))
                sums["count"] += 1
                offset = float(g_np[i, 0]); offset_pred = float(pg[i, 0])
                if offset <= -.35:
                    displaced["left"]["count"] += 1
                    displaced["left"]["correct"] += int(offset_pred < 0.)
                    displaced["left"]["signed_error"] += offset_pred - offset
                elif offset >= .35:
                    displaced["right"]["count"] += 1
                    displaced["right"]["correct"] += int(offset_pred > 0.)
                    displaced["right"]["signed_error"] += offset_pred - offset
                meta = records[i]
                key = "%s/%s" % (meta.get("town", "?"), meta.get("road_id", "?"))
                row = groups.setdefault(key, {"town": meta.get("town"), "road_id": meta.get("road_id"), "count": 0,
                                               "abs": np.zeros(len(GEOMETRY_FIELDS)), "sq": np.zeros(len(GEOMETRY_FIELDS))})
                row["count"] += 1; row["abs"] += np.abs(pg[i]-g_np[i]); row["sq"] += np.square(pg[i]-g_np[i])
                town = str(meta.get("town", "?"))
                tr = towns.setdefault(town, {"count": 0, "abs": np.zeros(len(GEOMETRY_FIELDS)), "sq": np.zeros(len(GEOMETRY_FIELDS)),
                                              "mask_intersection": np.zeros(3), "mask_union": np.zeros(3)})
                tr["count"] += 1; tr["abs"] += np.abs(pg[i]-g_np[i]); tr["sq"] += np.square(pg[i]-g_np[i])
                tr["mask_intersection"] += np.logical_and(pred[i], truth[i]).sum(axis=(1, 2))
                tr["mask_union"] += np.logical_or(pred[i], truth[i]).sum(axis=(1, 2))
                if save_previews and sums["count"] <= 12:
                    self._save_preview(x[i], ps[i], y[i], preview_dir / ("sample_%03d.png" % sums["count"]))
            sums["loss_g"] += float(lg) * take; sums["loss_s"] += float(ls) * take
        n = sums["count"]
        if not n:
            raise ValueError("No records available for split %r" % split)
        report = {"split": split, "count": n, "geometry_mae": (sums["geometry_abs"] / n).tolist(),
                  "geometry_rmse": np.sqrt(sums["geometry_sq"] / n).tolist(),
                  "geometry_mae_by_field": dict(zip(GEOMETRY_FIELDS, (sums["geometry_abs"] / n).tolist())),
                  "geometry_signed_bias_by_field": dict(zip(GEOMETRY_FIELDS, (sums["geometry_signed"] / n).tolist())),
                  "displaced_offset_sign_accuracy": {side: {"count": v["count"],
                     "accuracy": (v["correct"] / v["count"] if v["count"] else None),
                     "signed_bias_m": (v["signed_error"] / v["count"] if v["count"] else None)}
                     for side, v in displaced.items()},
                  "mask_iou": dict(zip(MASK_NAMES, (sums["mask_intersection"] / np.maximum(sums["mask_union"], 1)).tolist())),
                  "wrong_image_valid_count": sums["wrong_image_count"],
                  "geometry_loss": sums["loss_g"] / n, "segmentation_loss": sums["loss_s"] / n,
                  "towns": {k: {"count": v["count"], "geometry_mae": (v["abs"] / v["count"]).tolist(),
                                "geometry_rmse": np.sqrt(v["sq"] / v["count"]).tolist(),
                                "mask_iou": dict(zip(MASK_NAMES, (v["mask_intersection"] / np.maximum(v["mask_union"], 1)).tolist()))}
                            for k,v in towns.items()},
                  "roads": {k: {"town": v["town"], "road_id": v["road_id"], "count": v["count"],
                                 "geometry_mae": (v["abs"] / v["count"]).tolist(),
                                 "geometry_rmse": np.sqrt(v["sq"] / v["count"]).tolist()} for k,v in groups.items()}}
        # Gate requires usable physical accuracy, not only a falling composite loss.
        mae = report["geometry_mae_by_field"]
        report["useful_physical_accuracy"] = bool(mae["lateral_offset_m"] <= .50 and mae["heading_error_rad"] <= .15
                                                  and mae["lookahead_lateral_10m_m"] <= .75
                                                  and report["mask_iou"]["drivable_road"] >= .70)
        return report

    @staticmethod
    def _save_preview(x, logits, target, path):
        try:
            from PIL import Image
            path.parent.mkdir(parents=True, exist_ok=True)
            rgb = (x.reshape(3, 3, 192, 320)[-1].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            overlay = rgb.copy(); truth_overlay = rgb.copy()
            mask = logits.sigmoid().cpu().numpy() > .5
            truth = target.cpu().numpy() > .5
            colors = np.asarray([[0,255,0],[255,255,0],[0,128,255]], dtype=np.uint8)
            for c in range(3):
                overlay[mask[c]] = (overlay[mask[c]].astype(np.uint16) + colors[c]) // 2
                truth_overlay[truth[c]] = (truth_overlay[truth[c]].astype(np.uint16) + colors[c]) // 2
            Image.fromarray(np.concatenate((rgb, overlay, truth_overlay), axis=1)).save(path)
        except Exception:
            return

    def fit(self, epochs=10, *, balance_recovery=False):
        previous = next((row["validation"] for row in self.history if row["epoch"] == self.best_epoch), None)
        def selection(report):
            sides = report["displaced_offset_sign_accuracy"]
            minimum_sign = min(side["accuracy"] or 0. for side in sides.values())
            useful = report["useful_physical_accuracy"] and minimum_sign >= .65
            score = report["geometry_loss"] + report["segmentation_loss"]
            return int(useful), minimum_sign if not useful else 0., -score
        best_rank = selection(previous) if previous else (-1, 0., -float("inf"))
        for _ in range(self.epoch, int(epochs)):
            self.model.train(); started = time.time(); seen = 0; total = 0.
            for (x, g, y), _records in self._batches("train", shuffle=True):
                if balance_recovery and len(x) > 1:
                    rows = np.random.permutation(len(x))[:len(x) // 2]
                    mirror_recovery(x, g, y, rows)
                loss, _, _ = self._forward_loss(x, g, y, balance_recovery=balance_recovery)
                self.optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); self.optimizer.step()
                seen += len(x); total += float(loss.detach()) * len(x)
            self.epoch += 1
            validation = self.evaluate("validation")
            score = validation["geometry_loss"] + validation["segmentation_loss"]
            row = {"epoch": self.epoch, "train_loss": total / max(seen,1), "validation": validation,
                   "seconds": time.time()-started, "balance_recovery": balance_recovery}
            self.history.append(row)
            if selection(validation) > best_rank:
                best_rank = selection(validation)
                self.best_score, self.best_epoch = score, self.epoch
                _atomic_torch_save({"model": self.model.state_dict(), "epoch": self.epoch,
                                    "validation": validation, "score": score,
                                    "geometry_fields": GEOMETRY_FIELDS, "mask_names": MASK_NAMES}, self.output / "best.pt")
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "epoch": self.epoch,
                     "best_score": self.best_score, "best_epoch": self.best_epoch, "history": self.history,
                     "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None}
            _atomic_torch_save(state, self.output / "resume.pt")
            _atomic_json({"epoch": self.epoch, "best_epoch": self.best_epoch, "history": self.history}, self.output / "training.json")
            print(json.dumps({"epoch": self.epoch, "train_loss": row["train_loss"],
                              "validation_geometry_loss": validation["geometry_loss"],
                              "validation_segmentation_loss": validation["segmentation_loss"],
                              "validation_physical_gate": validation["useful_physical_accuracy"],
                              "displaced_offset_sign_accuracy": validation["displaced_offset_sign_accuracy"],
                              "seconds": row["seconds"]}), flush=True)
            if (self.output / "STOP").exists():
                return {"epoch": self.epoch, "best_epoch": self.best_epoch,
                        "best_score": self.best_score, "stopped_at_epoch_boundary": True}
        return {"epoch": self.epoch, "best_epoch": self.best_epoch, "best_score": self.best_score}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train"); train.add_argument("--data", required=True); train.add_argument("--output", required=True)
    train.add_argument("--epochs", type=int, default=10); train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--device"); train.add_argument("--seed", type=int, default=0); train.add_argument("--no-resume", action="store_true")
    train.add_argument("--balance-recovery", action="store_true")
    evaluate = sub.add_parser("evaluate"); evaluate.add_argument("--data", required=True); evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--output", required=True); evaluate.add_argument("--split", default="test", choices=("validation","test")); evaluate.add_argument("--device")
    args = parser.parse_args(argv)
    runner = PerceptionTrainer(args.data, args.output, device=args.device, batch_size=getattr(args,"batch_size",8),
                               seed=getattr(args,"seed",0),
                               resume=(not getattr(args,"no_resume",False)) if args.command=="train" else False)
    if args.command == "train":
        print(json.dumps(runner.fit(args.epochs, balance_recovery=args.balance_recovery), indent=2))
    else:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        runner.model.load_state_dict(state["model"])
        results = {args.split: runner.evaluate(args.split, save_previews=True)}
        results["validation"] = runner.evaluate("validation") if args.split != "validation" else results[args.split]
        results["train_roads"] = runner.evaluate("train")
        for name in ("temporal_fixed", "wrong_image", "no_image", "color_bias", "sign_patch"):
            results[name] = runner.evaluate(args.split, perturbation=name)
        results["repeated_frame"] = results["temporal_fixed"]
        base_offset_mae = results[args.split]["geometry_mae_by_field"]["lateral_offset_m"]
        results["counterfactual_offset_error_increase"] = {}
        for name in ("wrong_image", "no_image"):
            probe = results[name]
            probe_mae = probe["geometry_mae_by_field"]["lateral_offset_m"]
            matched = (probe["wrong_image_valid_count"] if name == "wrong_image" else probe["count"])
            results["counterfactual_offset_error_increase"][name] = {
                "matched_prefixes": int(matched), "offset_mae_m": probe_mae,
                "relative_increase": float(probe_mae / max(base_offset_mae, 1e-8) - 1.)}
        results["gate_pass"] = bool(results[args.split]["useful_physical_accuracy"])
        results["town07_transfer_present"] = any("Town07" in str(town) for town in results[args.split]["towns"])
        results["train_domain_heldout_roads_present"] = any(
            "Town07" not in str(town) for town in results[args.split]["towns"])
        offset_i, heading_i, look_i = (GEOMETRY_FIELDS.index(k) for k in
                                       ("lateral_offset_m", "heading_error_rad", "lookahead_lateral_10m_m"))
        town07_rows = [row for town, row in results[args.split]["towns"].items() if "Town07" in str(town)]
        results["town07_road_iou"] = {town: row["mask_iou"]["drivable_road"]
                                       for town, row in results[args.split]["towns"].items()
                                       if "Town07" in str(town)}
        results["town07_physical_accuracy"] = bool(town07_rows and all(
            row["geometry_mae"][offset_i] <= .50 and row["geometry_mae"][heading_i] <= .15
            and row["geometry_mae"][look_i] <= .75 for row in town07_rows))
        side_accuracy = results[args.split]["displaced_offset_sign_accuracy"]
        displaced_gate = all(side_accuracy[side]["count"] >= 30 and side_accuracy[side]["accuracy"] is not None
                             and side_accuracy[side]["accuracy"] >= .65 for side in ("left", "right"))
        probe_gate = any(results["counterfactual_offset_error_increase"][name]["matched_prefixes"] >=
                         results[args.split]["count"] and
                         results["counterfactual_offset_error_increase"][name]["relative_increase"] >= .15
                         for name in ("wrong_image", "no_image"))
        results["displaced_offset_gate"] = displaced_gate
        results["counterfactual_gate"] = probe_gate
        results["gate_pass"] = bool(results["gate_pass"] and displaced_gate and probe_gate
                                    and results["town07_transfer_present"]
                                    and results["town07_physical_accuracy"]
                                    and all(iou >= .70 for iou in results["town07_road_iou"].values())
                                    and results["train_domain_heldout_roads_present"])
        results["qualified"] = results["gate_pass"]
        try:
            results["split_manifest"] = json.loads((Path(args.data) / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            results["split_manifest"] = None
        results["checkpoint"] = str(args.checkpoint)
        digest = hashlib.sha256()
        with open(args.checkpoint, "rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        results["checkpoint_sha256"] = digest.hexdigest()
        _atomic_json(results, Path(args.output) / "perception_report.json")
        if args.split == "validation":
            _atomic_json(results, Path(args.output) / "validation.json")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
