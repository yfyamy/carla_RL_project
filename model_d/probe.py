"""Audit frozen latent geometry and road-boundary contours on held-out images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model_a.__main__ import digest, save_json
from .data import GEOMETRY_FIELDS
from .network import VisualEncoder


def contour_counts(prediction, target):
    def edge(mask):
        return (mask + F.max_pool2d(1. - mask, 3, stride=1, padding=1) > 1.5).float()
    predicted, actual = edge(prediction.float()), edge(target.float())
    dilate = lambda x: F.max_pool2d(x, 7, stride=1, padding=3)
    return np.asarray([(predicted * dilate(actual)).sum().item(), predicted.sum().item(),
                       (actual * dilate(predicted)).sum().item(), actual.sum().item()])


@torch.inference_mode()
def probes(corpus, encoder, device, rows_per_shard):
    rng = np.random.default_rng(20261212)
    result = {"train": [], "validation": []}
    boundaries = np.zeros(4)
    for path in sorted(corpus.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            rows = [json.loads(str(row)) for row in data["records_json"]]
            for split in result:
                eligible = [i for i, item in enumerate(rows) if item["split"] == split]
                if not eligible:
                    continue
                idx = rng.choice(eligible, min(rows_per_shard, len(eligible)), replace=False)
                x = torch.as_tensor(data["rgb"][idx], device=device).permute(0, 1, 4, 2, 3).float() / 255.
                latent = encoder(x).cpu().numpy()
                target = data["geometry"][idx]
                result[split].append((latent, target, [rows[i]["town"] for i in idx]))
                if split == "validation":
                    _, logits = encoder.perception(x)
                    mask = torch.as_tensor(data["segmentation"][idx, -1, :1], device=device)
                    boundaries += contour_counts(logits[:, :1] >= 0, mask > 0)
    return result, boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows-per-shard", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.rows_per_shard < 1:
        parser.error("--rows-per-shard must be positive")
    torch.set_num_threads(args.threads)
    model = VisualEncoder().to(args.device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    sets, counts = probes(args.data, model, args.device, args.rows_per_shard)
    train, validation = [tuple(np.concatenate(columns) for columns in zip(*sets[split]))
                         for split in ("train", "validation")]
    x, y, _ = train
    test, target, towns = validation
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(.01)
    x, test = (x - mean) / scale, (test - mean) / scale
    target_mean = y.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (y - target_mean))
    error = np.abs(test @ weights + target_mean - target)
    baseline = np.abs(target_mean - target)
    precision = counts[0] / max(1, counts[1])
    recall = counts[2] / max(1, counts[3])
    result = {"checkpoint_sha256": digest(args.checkpoint), "fit_samples": len(x),
              "validation_samples": len(test),
              "linear_probe_mae": dict(zip(GEOMETRY_FIELDS, error.mean(axis=0).tolist())),
              "train_mean_baseline_mae": dict(zip(GEOMETRY_FIELDS, baseline.mean(axis=0).tolist())),
              "by_town": {town: dict(zip(GEOMETRY_FIELDS, error[towns == town].mean(axis=0).tolist()))
                          for town in sorted(set(towns))},
              "boundary_precision_3px": float(precision), "boundary_recall_3px": float(recall),
              "boundary_f1_3px": float(2 * precision * recall / max(1e-8, precision + recall))}
    save_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
