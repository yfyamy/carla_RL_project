"""Compare continuation winners with the original checkpoints on matched routes."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model_a.audit import audit


RUNS = ROOT / "model_a/runs"


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match_trials(before, after):
    keys = ("route", "offset_m", "yaw_deg", "attempt")
    starts = lambda report: [tuple(row[k] for k in keys) for row in report["rows"]]
    if starts(before) != starts(after):
        raise ValueError("Held-out start poses changed")
    return {
        "gained": sum(x["outcome"] != "goal" and y["outcome"] == "goal"
                      for x, y in zip(before["rows"], after["rows"])),
        "lost": sum(x["outcome"] == "goal" and y["outcome"] != "goal"
                    for x, y in zip(before["rows"], after["rows"])),
    }


def comparison(seed):
    source = RUNS / f"frozen_rgb_s{seed}"
    training = RUNS / ("plateau_resume_s45_retry" if seed == 45 else f"plateau_resume_s{seed}")
    with ZipFile(source / "best.zip") as best, ZipFile(source / "last.zip") as last:
        for name in ("policy.pth", "policy.optimizer.pth"):
            if best.read(name) != last.read(name):
                raise ValueError(f"Seed {seed} baseline policy differs from held-out source")
    original_best = read(source, "best.json")
    best = read(training, "best.json")
    if (read(training, "model.json")["resume_sha256"] != original_best["sha256"]
            or sha256(source / "best.zip") != original_best["sha256"]
            or sha256(training / "best.zip") != best["sha256"]):
        raise ValueError(f"Seed {seed} checkpoint lineage differs from records")
    summary = read(training, "summary.json")
    result = {
        "seed": seed,
        "stop_reason": summary["reason"],
        "new_transitions": summary["steps"],
        "stop_timestep": summary["timestep"],
        "best_timestep": best["timestep"],
        "dev_before": original_best["summary"]["straight"],
        "dev_best": best["summary"]["straight"],
        "dev_final": read(training, f"evaluation_dev_{summary['timestep']:08d}.json")["summary"]["straight"],
        "training_audit": audit(training),
    }
    for mode in ("rgb", "fixed"):
        baseline = RUNS / f"heldout_{mode}_s{seed}"
        followup = RUNS / f"plateau_{mode}_s{seed}"
        before = read(baseline, "summary.json")
        after = read(followup, "summary.json")
        if (before["checkpoint_sha256"] != sha256(source / "last.zip")
                or after["checkpoint_sha256"] != best["sha256"]):
            raise ValueError(f"Seed {seed} {mode} held-out checkpoint differs from selection")
        settings = ("town", "weather", "stage", "goal_m", "max_episode_steps",
                    "renderer", "quality", "camera_period", "numeric_only", "fixed_image", "split")
        configs = read(baseline, "config.json"), read(followup, "config.json")
        if any(configs[0][key] != configs[1][key] for key in settings):
            raise ValueError(f"Seed {seed} {mode} held-out evaluation settings changed")
        result[mode] = {"before": before["summary"]["straight"],
                        "after": after["summary"]["straight"],
                        **match_trials(before, after), "audit": audit(followup)}
    return result


if __name__ == "__main__":
    report = {"seeds": [comparison(seed) for seed in (43, 44, 45)]}
    data = json.dumps(report, indent=2) + "\n"
    (ROOT / "model_a/results/plateau_comparison.json").write_text(data, encoding="utf-8")
    for seed in report["seeds"]:
        print(seed["seed"], seed["stop_reason"], seed["new_transitions"],
              "development", seed["dev_before"]["goals"], seed["dev_best"]["goals"],
              "RGB", seed["rgb"]["before"]["goals"], seed["rgb"]["after"]["goals"],
              "fixed", seed["fixed"]["before"]["goals"], seed["fixed"]["after"]["goals"])
