"""Build read-only CSV and plots from Model A runs.

Usage: python -m model_a.report [runs_dir] [--output results_dir]
"""

import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_jsonl(path):
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    rows.append({"_invalid_json_line": line_no})
    except OSError:
        pass
    return rows


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def condition_name(config, report=None):
    report = report or {}
    if report.get("fixed_image", config.get("fixed_image")):
        return "fixed_image_rgb"
    if config.get("numeric_only") is True:
        return "speed_command_only"
    if config.get("numeric_only") is False:
        return "rgb"
    return "unspecified"


def collect(runs_dir):
    runs, evaluations, outcomes, invalids, series = [], [], [], [], []
    for folder in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        config, summary, failure = (read_json(folder / name) for name in
                                    ("config.json", "summary.json", "failure.json"))
        state = summary.get("state") or ("failed" if failure else "incomplete")
        run_id = folder.name
        attrs = {"stage": config.get("stage", ""), "town": config.get("town", ""),
                 "weather": config.get("weather", ""), "seed": config.get("seed", ""),
                 "quality": config.get("quality", ""), "device": config.get("device", ""),
                 "condition": condition_name(config)}
        runs.append({"run": run_id, "state": state, "reason": summary.get("reason", ""),
                     "steps": summary.get("steps", ""), "timestep": summary.get("timestep", ""),
                     **attrs, "split": config.get("split", ""), "failure_type": failure.get("type", ""),
                     "failure": failure.get("error", "")})
        for metric in read_jsonl(folder / "training_metrics.jsonl"):
            series.append({"run": run_id, "timestep": metric.get("timestep"),
                           "mean_step_reward": metric.get("mean_step_reward"),
                           "transitions_per_second": metric.get("transitions_per_second"),
                           "seconds": metric.get("seconds")})

        reports = [(path.name, read_json(path)) for path in sorted(folder.glob("evaluation_*.json"))]
        if not reports and isinstance(summary.get("summary"), dict):
            reports = [("summary.json", summary)]
        for name, report in reports:
            split = report.get("split", summary.get("split", config.get("split", "")))
            condition = condition_name(config, report)
            for geometry, data in report.get("summary", {}).items():
                row = {"run": run_id, "evaluation": name, "split": split,
                       "timestep": report.get("timestep", ""), "stage": report.get("stage", attrs["stage"]),
                       "condition": condition, "geometry": geometry,
                       "attempts": data.get("attempts", ""), "valid": data.get("valid", ""),
                       "goals": data.get("goals", ""), "safe_goals": data.get("safe_goals", data.get("goals", "")),
                       "completion": data.get("completion", ""),
                       "mean_abs_lateral_m": data.get("mean_abs_lateral_m", ""),
                       "steering_saturation": data.get("steering_saturation", ""),
                       "town": report.get("town", attrs["town"]),
                       "weather": report.get("weather", attrs["weather"]), "seed": config.get("seed", ""),
                       "quality": config.get("quality", ""), "device": config.get("device", "")}
                evaluations.append(row)
                for outcome, count in data.get("outcomes", {}).items():
                    outcomes.append({**row, "outcome": outcome, "count": count})
            for item in report.get("rows", []):
                if item.get("outcome") == "invalid":
                    invalids.append({"run": run_id, "evaluation": name, "split": split,
                                     "timestep": report.get("timestep", ""), "attempt": item.get("attempt", ""),
                                     "geometry": item.get("geometry", ""), "route": item.get("route", ""),
                                     "error": item.get("error", "")})
    return runs, evaluations, outcomes, invalids, series


def plot_reports(output, evaluations, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    # Training reward and throughput remain separated by run and checkpoint.
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for run in sorted({r["run"] for r in series}):
        rows = sorted((r for r in series if r["run"] == run and r["timestep"] is not None),
                      key=lambda r: r["timestep"])
        for ax, key, label in ((axes[0], "mean_step_reward", "Mean step reward"),
                               (axes[1], "transitions_per_second", "Transitions / second")):
            points = [(r["timestep"], r[key]) for r in rows if r.get(key) is not None]
            if points:
                ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=run)
            ax.set_ylabel(label)
            ax.grid(True, alpha=.3)
            if ax.lines:
                ax.legend(fontsize="small")
    axes[1].set_xlabel("Transitions")
    fig.savefig(output / "training.png", dpi=150)
    plt.close(fig)

    # Dev learning curves: each checkpoint is a point, never pooled across runs.
    dev = [r for r in evaluations if r["split"] == "dev" and r["completion"] != ""]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for key in sorted({(r["run"], r["geometry"]) for r in dev}):
        rows = sorted((r for r in dev if (r["run"], r["geometry"]) == key),
                      key=lambda r: int(r["timestep"] or 0))
        ax.plot([r["timestep"] for r in rows], [r["completion"] for r in rows], marker="o",
                label=f"{key[0]} / {key[1]}")
    ax.set_xlabel("Checkpoint transitions")
    ax.set_ylabel("Dev completion rate")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=.3)
    if ax.lines:
        ax.legend(fontsize="small")
    fig.savefig(output / "dev_learning.png", dpi=150)
    plt.close(fig)

    # Held-out summary: separate split and geometry facets; repeated checkpoints and
    # conditions each have their own bar and denominator annotation.
    test = [r for r in evaluations if r["split"] == "test" and r["completion"] != ""]
    facets = sorted({(r["split"], r["geometry"]) for r in test})
    rows_n = max(1, len(facets))
    fig, axes = plt.subplots(rows_n, 1, figsize=(9, max(3.5, 1.2 * rows_n + .36 * len(test))),
                             squeeze=False, constrained_layout=True)
    names = {"rgb": "Live RGB", "fixed_image_rgb": "Fixed RGB", "speed_command_only": "Speed + command"}
    colors = {"rgb": "#27688b", "fixed_image_rgb": "#b36924", "speed_command_only": "#527657"}
    for index, facet in enumerate(facets):
        ax = axes[index][0]
        items = sorted((r for r in test if (r["split"], r["geometry"]) == facet),
                       key=lambda r: (r["town"], r["weather"], str(r["seed"]), r["condition"], r["run"]))
        labels = []
        for row in items:
            condition = names.get(row["condition"], row["condition"])
            context = f"Seed {row['seed']} · {row['town'].replace('_Opt', '')} · {row['weather']}"
            labels.append(f"{condition} · {context}" if row["seed"] != "" else row["run"])
        if len(set(labels)) != len(labels):
            labels = [f"{label} · {row['run']} @ {row['timestep']}" for label, row in zip(labels, items)]
        vals = [float(r["completion"]) for r in items]
        ax.barh(range(len(items)), vals, color=[colors.get(r["condition"], "#596878") for r in items])
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f"Held-out {facet[1]} completion")
        for i, (value, item) in enumerate(zip(vals, items)):
            ax.annotate(f"{item['goals']}/{item['attempts']}", (value, i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.grid(axis="x", alpha=.3)
    if not facets:
        axes[0][0].text(.5, .5, "No held-out evaluation data", ha="center", va="center")
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path, default=Path(__file__).parent / "runs")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    runs, evaluations, outcomes, invalids, series = collect(args.runs)
    write_csv(args.output / "runs.csv", runs, ["run", "state", "reason", "steps", "timestep", "stage", "town", "weather", "seed", "quality", "device", "split", "condition", "failure_type", "failure"])
    write_csv(args.output / "evaluations.csv", evaluations, ["run", "evaluation", "split", "timestep", "stage", "condition", "geometry", "attempts", "valid", "goals", "safe_goals", "completion", "mean_abs_lateral_m", "steering_saturation", "town", "weather", "seed", "quality", "device"])
    write_csv(args.output / "outcomes.csv", outcomes, ["run", "evaluation", "split", "timestep", "stage", "condition", "geometry", "outcome", "count"])
    write_csv(args.output / "invalids.csv", invalids, ["run", "evaluation", "split", "timestep", "attempt", "geometry", "route", "error"])
    write_csv(args.output / "training_metrics.csv", series, ["run", "timestep", "mean_step_reward", "transitions_per_second", "seconds"])
    plot_reports(args.output, evaluations, series)
    print(f"Reported {len(runs)} runs, {len(evaluations)} evaluation groups, {len(invalids)} invalid attempts to {args.output}")


if __name__ == "__main__":
    main()
