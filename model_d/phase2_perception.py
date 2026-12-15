"""Measure preserved pre- and post-PPO perception on the identical held-out corpus."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from stable_baselines3 import PPO

from model_a.__main__ import digest, save_json
from .perception import PerceptionTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("model_d/preserved/baseline_73728"))
    parser.add_argument("--output", type=Path, default=Path("model_d/continuations/perception_audit"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    runs = args.baseline / "runs"
    data = runs / "corpus/data"
    outcome = {"dataset_manifest_sha256": digest(data / "manifest.json"), "split": "validation",
               "device": args.device, "phases": {}}
    trainer = PerceptionTrainer(data, args.output, device=args.device, batch_size=16, resume=False)
    perception = runs / "perception/best.pt"
    policy_zip = runs / "driving/best.zip"
    for label, path in (("pre_ppo", perception), ("selected_post_ppo", policy_zip)):
        started = perf_counter()
        if label == "pre_ppo":
            weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        else:
            policy = PPO.load(path, device="cpu").policy
            weights = policy.features_extractor.vision.state_dict()
        trainer.model.load_state_dict(weights, strict=True)
        metrics = trainer.evaluate("validation", save_previews=label == "selected_post_ppo")
        outcome["phases"][label] = {"sha256": digest(path), "seconds": perf_counter()-started,
                                    "metrics": metrics}
        save_json(args.output / "comparison.json", outcome)
        print(label, metrics["count"], metrics["geometry_mae_by_field"], metrics["mask_iou"], flush=True)


if __name__ == "__main__":
    main()
