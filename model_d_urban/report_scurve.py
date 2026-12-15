"""Render the saved Urban S-curve development results without launching CARLA."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("results/model_d_urban")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run(root=ROOT):
    fit = read(root / "scurve/supervised/fit.json")
    checks = [("Migrated", read(root / "scurve/reference_evaluation/s_curve/summary.json")),
              ("Supervised", read(root / "scurve/supervised_evaluation/s_curve/summary.json"))]
    evaluations = []
    for folder, label in (("scurve_protected", "Pilot"), ("scurve_protected_guarded", "Guarded")):
        history = read(root / "continuations" / folder / "history.json") or []
        evaluations.extend((f"{label} {row['round'] * 512:,}", row["dev"])
                           for row in history if row.get("dev") and row["round"])
    fig, panels = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    left, right, progress = panels
    if fit:
        metrics = [fit["before"], *fit["epochs"]]
        for key, title in (("steering_rmse", "Steering"), ("acceleration_rmse", "Acceleration")):
            left.plot(range(len(metrics)), [row[key] for row in metrics], marker="o", label=title)
        left.legend()
    left.set(title="Supervised demonstration validation", xlabel="Epoch", ylabel="Action RMSE")
    labels = [name for name, check in checks if check] + [name for name, _ in evaluations]
    for side, name in (("left", "Left-first"), ("right", "Right-first")):
        values = [check["categories"][side]["live"]["completion"] for _, check in checks if check]
        values += [row["directions"][side]["completion"] for _, row in evaluations]
        right.plot(labels, [100 * value for value in values], marker="o", label=name)
        mean_progress = [check["categories"][side]["live"]["progress"] for _, check in checks if check]
        mean_progress += [row["directions"][side]["progress"] for _, row in evaluations]
        progress.plot(labels, [100 * value for value in mean_progress], marker="o", label=name)
    right.axhline(75, color="#555555", linestyle="--", label="Progression gate")
    right.set(title="Live-RGB safe completion on Town02", xlabel="Checkpoint or new PPO decisions",
              ylabel="Safe completion (%)", ylim=(-4, 104))
    right.tick_params(axis="x", labelrotation=25)
    right.legend(loc="best")
    progress.set(title="Live-RGB route progress", xlabel="Checkpoint or new PPO decisions", ylabel="Mean progress (%)")
    progress.tick_params(axis="x", labelrotation=25)
    progress.legend(loc="best")
    for axis in panels:
        axis.grid(axis="y", alpha=.24)
    output = root / "scurve/development.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(run())
