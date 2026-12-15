"""Render a compact report for frozen-ladder paired evaluations.

This module only reads the frozen-ladder summary and writes a chart/report. It
does not import the simulator or training code.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _num(value: Any) -> float | None:
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 2) -> str:
    n = _num(value)
    return "—" if n is None else f"{n:.{digits}f}"


def _slug(value: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value or "category")).strip("._") or "category"


def _safe_relative(root: Path, candidate: Any) -> str | None:
    if not candidate:
        return None
    path = (root / str(candidate)).resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _category_links(root: Path, row: dict[str, Any]) -> list[str]:
    links: list[str] = []
    for key in ("summary_path", "summary", "branch", "path", "directory", "raw_trace", "raw_traces", "trace"):
        value = row.get(key)
        values: Iterable[Any] = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, dict):
                item = item.get("path") or item.get("file")
            rel = _safe_relative(root, item)
            if rel and rel not in links:
                links.append(rel)
    # Common convention: each category is a root branch named for its category.
    name = _slug(row.get("category"))
    stage = _slug(row.get("stage"))
    for mode in ("live", "fixed"):
        for suffix in (".json", ".trace.jsonl"):
            artifact = root / stage / f"{mode}_{name}{suffix}"
            if artifact.is_file():
                links.append(artifact.relative_to(root).as_posix())
    for branch in (root / name, root / "branches" / name):
        if branch.is_dir():
            rel = branch.relative_to(root).as_posix()
            if rel not in links:
                links.append(rel)
    return links


def _rate(metrics: Any) -> float | None:
    if not isinstance(metrics, dict):
        return None
    goals, valid = _num(metrics.get("goals")), _num(metrics.get("valid"))
    if goals is None or valid is None or valid <= 0:
        return None
    return max(0.0, min(1.0, goals / valid))


def _plot(categories: list[dict[str, Any]], output: Path) -> None:
    labels = [f"{str(row.get('stage', '?')).replace('s_curve', 'S-curve').replace('_', ' ')} · "
              f"{row.get('category', 'unknown')}" for row in categories]
    x = np.arange(len(categories), dtype=float)
    width = 0.36
    live = [_rate(row.get("live")) for row in categories]
    fixed = [_rate(row.get("fixed")) for row in categories]
    fig_width = max(8.5, min(16.0, 1.2 * len(categories) + 3.0))
    fig, ax = plt.subplots(figsize=(fig_width, 5.2), dpi=160)
    for offset, vals, label, color in [(-width / 2, live, "Live", "#2878B5"),
                                       (width / 2, fixed, "Fixed", "#E07A35")]:
        positions = x + offset
        present_x = [p for p, val in zip(positions, vals) if val is not None]
        present_y = [val * 100 for val in vals if val is not None]
        ax.bar(present_x, present_y, width=width, color=color, label=label, zorder=3)
    for p, live_value, fixed_value in zip(x, live, fixed):
        if live_value is None and fixed_value is None:
            ax.text(p, 3, "unrun", ha="center", va="bottom", rotation=90,
                    color="#777777", fontsize=7)
    ax.axhline(75, color="#444444", linestyle="--", linewidth=1.3, label="75% threshold", zorder=2)
    ax.set_ylim(0, 105)
    if categories:
        ax.set_xlim(-.65, len(categories) - .35)
    ax.set_ylabel("Safe route completions (%)")
    ax.set_title("Frozen ladder progression by category")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01))
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _outcomes(metrics: Any) -> str:
    if not isinstance(metrics, dict):
        return "—"
    outcomes = metrics.get("outcomes")
    if not isinstance(outcomes, dict) or not outcomes:
        return "—"
    return ", ".join(f"{k}: {v}" for k, v in sorted(outcomes.items()))


def _markdown(data: dict[str, Any], categories: list[dict[str, Any]], root: Path,
              chart_name: str) -> str:
    lines = ["# Model D frozen evaluation ladder", "", f"![Live and fixed completion by category]({chart_name})", "",
             "Safe completion is the share of valid starts that reached the goal without a safety termination. "
             "The dashed line marks the 75% live-RGB progression threshold.", "",
             "[Frozen route and checkpoint reservation](reservation.json) · [Machine-readable results](summary.json)", ""]
    highest = data.get("highest_stage")
    lines += [f"**Highest completed stage** {highest if highest is not None else 'pending'}  ",
              f"**Checkpoint SHA-256** `{data.get('checkpoint_sha256') or 'pending'}`", ""]
    if not categories:
        lines += ["No categories are listed in the summary.", ""]
        return "\n".join(lines)
    lines += ["## Progression", "",
              "| Stage | Category | Town | Status | Live completion | Fixed completion | Threshold |", "|---|---|---|---|---:|---:|---|"]
    for row in categories:
        live, fixed = row.get("live"), row.get("fixed")
        lr, fr = _rate(live), _rate(fixed)
        links = _category_links(root, row)
        cat = str(row.get("category", "unknown")).replace("|", "\\|")
        if links:
            cat = f"[{cat}]({links[0]})"
        lines.append("| {stage} | {cat} | {town} | {status} | {live} | {fixed} | {threshold} |".format(
            stage=row.get("stage", "—"), cat=cat, town=row.get("town", "—"),
            status=row.get("status", "pending"), live="—" if lr is None else f"{lr:.1%}",
            fixed="—" if fr is None else f"{fr:.1%}",
            threshold="—" if row.get("threshold_met") is None else str(row["threshold_met"])))
    lines += ["", "## Category details", ""]
    for row in categories:
        title = f"Stage {row.get('stage', '—')} · {row.get('category', 'unknown')}"
        lines += [f"### {title}", "", f"{row.get('town', '—')} · {row.get('status', 'pending')}", ""]
        for key in ("live", "fixed"):
            metrics = row.get(key)
            if not isinstance(metrics, dict):
                lines += [f"**{key.title()}** Unrun", ""]
                continue
            rate = _rate(metrics)
            progress = (_fmt(metrics["mean_progress_m"]) + " m" if "mean_progress_m" in metrics else
                        _fmt(100 * metrics["progress"], 1) + "%" if metrics.get("progress") is not None else "—")
            lines += [f"**{key.title()}** {'—' if rate is None else f'{rate:.1%}'} safe completion "
                      f"({_fmt(metrics.get('goals'), 0)} goals from {_fmt(metrics.get('valid'), 0)} valid starts "
                      f"and {_fmt(metrics.get('attempts'), 0)} attempts). "
                      f"Mean checkpoints {_fmt(metrics.get('checkpoint_score'))}/5, progress {progress}, "
                      f"absolute lateral error {_fmt(metrics.get('mean_abs_lateral_m'))} m and "
                      f"absolute heading error {_fmt(metrics.get('mean_abs_heading_deg'))}°.", "",
                      f"Outcomes include {_outcomes(metrics)}.", ""]
        links = _category_links(root, row)
        if links:
            lines.append(" · ".join(f"[{p}]({p})" for p in links))
            lines.append("")
    lines += ["## Safe completions by starting pose", "",
              "| Stage | Category | Lateral offset and yaw | Live goal/valid | Fixed goal/valid |",
              "|---|---|---|---:|---:|"]
    for row in categories:
        modes = [row.get(camera, {}).get("by_pose", {}) for camera in ("live", "fixed")]
        for pose in sorted(set(modes[0]) | set(modes[1])):
            rates = []
            for group in modes:
                outcomes = group.get(pose, {})
                valid = sum(outcomes.values()) - outcomes.get("invalid", 0)
                rates.append(f"{outcomes.get('goal', 0)}/{valid}" if valid else "—")
            lines.append(f"| {row['stage']} | {row['category']} | {pose} | {rates[0]} | {rates[1]} |")
    lines.append("")
    return "\n".join(lines)


def generate_report(root: Path | str = Path("results/model_d/frozen_ladder")) -> tuple[Path, Path]:
    root = Path(root).expanduser().resolve()
    summary_path = root / "summary.json"
    with summary_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {summary_path}")
    raw_categories = data.get("categories")
    categories = [row for row in raw_categories if isinstance(row, dict)] if isinstance(raw_categories, list) else []
    # Stable stage order, preserving input order for categories sharing a stage.
    categories = [item[1] for item in sorted(enumerate(categories),
                  key=lambda pair: (_num(pair[1].get("stage")) is None,
                                    _num(pair[1].get("stage")) or 0, pair[0]))]
    chart = root / "progression.png"
    report = root / "REPORT.md"
    _plot(categories, chart)
    report.write_text(_markdown(data, categories, root, chart.name), encoding="utf-8")
    return chart, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="results/model_d/frozen_ladder",
                        help="results root containing summary.json")
    args = parser.parse_args()
    chart, report = generate_report(args.root)
    print(f"Wrote {chart}")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
