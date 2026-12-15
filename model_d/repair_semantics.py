"""Rebuild derived masks from unchanged raw 0.9.15 semantic tags in a paused corpus."""

import argparse
import json
from pathlib import Path

import numpy as np

from model_a.__main__ import save_json
from .data import ShardWriter
from .sensor import semantic_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Corpus data directory")
    args = parser.parse_args()
    root = args.root
    if not (root.parent / "STOP").exists():
        raise RuntimeError("Pause the collector before rebuilding semantic masks")
    changed = records = 0
    preview_writer = ShardWriter(root)
    for path in sorted(root.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            data = {name: saved[name] for name in saved.files}
        masks = semantic_targets(data["semantic"])
        if np.array_equal(masks, data["segmentation"]):
            continue
        data["segmentation"] = masks
        changed += 1
        records += len(masks)
        pending = path.with_suffix(".pending.npz")
        np.savez_compressed(pending, **data)
        pending.replace(path)
    index = 0
    for path in sorted(root.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            rows = len(saved["records_json"])
            for cursor in range((-index) % 512, rows, 512):
                preview_writer._write_preview({"rgb": saved["rgb"][cursor],
                                              "semantic": saved["semantic"][cursor]}, index + cursor)
        index += rows
    result = {"shards_changed": changed, "records_rederived_from_raw": records,
              "classes": {"road": [1, 24], "marking": [24], "sidewalk": [2]}}
    save_json(root.parent / "semantic_repair.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
