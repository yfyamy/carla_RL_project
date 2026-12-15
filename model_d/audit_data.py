"""Audit the committed corpus without opening an evaluation town."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from model_a.__main__ import save_json
from .data import GEOMETRY_FIELDS
from .sensor import semantic_targets


def audit(root):
    counts, weather, strata, failures = Counter(), Counter(), Counter(), Counter()
    roads, episodes = defaultdict(set), defaultdict(list)
    geometry_min = np.full(len(GEOMETRY_FIELDS), np.inf)
    geometry_max = -geometry_min.copy()
    masks = np.zeros(3, dtype=np.int64)
    total_pixels = 0
    for path in sorted(root.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            records = [json.loads(str(row)) for row in shard["records_json"]]
            for i, row in enumerate(records):
                counts[row["town"], row["split"], row["route_class"]] += 1
                weather[row["weather"]] += 1
                strata[row["perturbation"]] += 1
                roads[row["town"], row["road_id"]].add(row["split"])
                frames, timestamps = row["frame_ids"], row["timestamps"]
                if list(np.diff(frames)) != [4, 4] or not np.allclose(np.diff(timestamps), .2, atol=1e-4, rtol=0.):
                    failures["nonconsecutive_decisions"] += 1
                episodes[row["episode_id"]].append(int(frames[-1]))
            image, geometry, seg = shard["rgb"], shard["geometry"], shard["segmentation"]
            if image.shape != (len(records), 3, 192, 320, 3) or image.dtype != np.uint8:
                failures["bad_rgb_contract"] += 1
            if geometry.shape != (len(records), len(GEOMETRY_FIELDS)) or not np.isfinite(geometry).all():
                failures["bad_geometry"] += 1
            geometry_min = np.minimum(geometry_min, geometry.min(axis=0))
            geometry_max = np.maximum(geometry_max, geometry.max(axis=0))
            if seg.shape != (len(records), 3, 3, 192, 320) or not np.isin(seg, (0, 1)).all():
                failures["bad_mask_contract"] += 1
            if not np.array_equal(seg, semantic_targets(shard["semantic"])):
                failures["mask_class_mapping"] += 1
            masks += seg[:, -1].sum(axis=(0, 2, 3), dtype=np.int64)
            total_pixels += len(records) * 192 * 320
    if not counts:
        raise RuntimeError("There are no committed shards to audit")
    for frames in episodes.values():
        if len(frames) != len(set(frames)) or frames != sorted(frames):
            failures["episode_frame_order"] += 1
    overlaps = [f"{town}:{road}" for (town, road), splits in roads.items() if len(splits) > 1]
    if overlaps:
        failures["physical_road_leakage"] = len(overlaps)
    if masks[0] / max(1, total_pixels) < .05:
        failures["road_mask_coverage_below_5_percent"] += 1
    return {"passed": not failures, "records": sum(counts.values()), "episodes": len(episodes),
            "composition": [{"town": town, "split": split, "geometry": geometry, "samples": count}
                            for (town, split, geometry), count in sorted(counts.items())],
            "weather": dict(weather), "start_strata": dict(strata),
            "physical_road_leakage": overlaps, "failure_counts": dict(failures),
            "road_marking_sidewalk_pixel_fractions": (masks / max(1, total_pixels)).tolist(),
            "geometry_min": dict(zip(GEOMETRY_FIELDS, geometry_min.tolist())),
            "geometry_max": dict(zip(GEOMETRY_FIELDS, geometry_max.tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    save_json(args.output, result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
