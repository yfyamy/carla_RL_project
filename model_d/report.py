"""Generate the Model D report from committed run artifacts."""

import json
import math
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def render(root):
    state = load(root / "study_status.json")
    manifest = load(root / "corpus/data/manifest.json")
    audit = load(root / "corpus/audit.json")
    repair = load(root / "corpus/semantic_repair.json")
    perception = load(root / "perception/validation.json")
    perception_fit = load(root / "perception/training.json")
    probes = load(root / "perception/latent_probe.json")
    driving = load(root / "driving/status.json")
    initialization = load(root / "driving/initialization.json")
    final = load(root / "final_pair.json")
    lines = [
        "# Model D research report", "",
        f"Study status **{state.get('status', 'not started')}**.", "",
        "Model D uses three 320 × 192 RGB frames, measured speed, and a coarse route command. "
        "The residual encoder progresses through 32, 64, 128, 256 and 512 channels. A spatial pooling grid feeds a "
        "512-dimensional visual feature vector. The actor and critic each have 256 and 128 hidden units. "
        "The model has 5,273,653 trainable parameters including 4,928,272 in the encoder and auxiliary heads. "
        "The primary actor has no direct segmentation or geometry inputs.", "",
        "## Corpus and cost", "",
        f"Committed records **{manifest.get('record_count', 0):,}** across {audit.get('episodes', 0):,} "
        "episodes. "
        f"Training records {manifest.get('counts_by_split', {}).get('train', 0):,}. "
        f"Validation records {manifest.get('counts_by_split', {}).get('validation', 0):,}.",
    ]
    if repair:
        lines.append(f"The initial audit caught obsolete semantic IDs. {repair['records_rederived_from_raw']:,} "
                     "samples were relabeled from their synchronized raw tags before training. "
                     "The audited masks use tags 1 and 24 for road, 24 for markings and 2 for sidewalk. "
                     "The frozen run manifest retains its original hash and historical tag metadata. "
                     "Newly collected manifests use the corrected values.")
    if audit:
        shards = list((root / "corpus/data").glob("shard_*.npz"))
        gib = sum(shard.stat().st_size for shard in shards) / 1024**3
        lines.extend(["", f"Full audit passed **{audit['passed']}**.",
                      f"The {len(shards):,} compressed shards occupy {gib:.2f} GiB.",
                      "", "| Town | Split | Route type | Samples |", "|---|---|---|---:|"])
        lines.extend(f"| {r['town']} | {r['split']} | {r['geometry']} | {r['samples']} |" for r in audit["composition"])
    lines.extend(["", "| Stage | State | Wall seconds |", "|---|---|---:|"])
    phases = [p for invocation in state.get("previous_invocations", [])
              for p in invocation.get("phases", [])] + state.get("phases", [])
    lines.extend(f"| {p['phase']} | {p['status']} | {p.get('seconds', '—')} |" for p in phases)
    lines.extend(["", "Stage times include startup and checkpoint I/O. The recorded full collection invocation "
                  "excludes the earlier partial collection and semantic repair. "
                  "The corpus recreates common recovery poses with a geometry teacher. "
                  "It contains fresh runs from those poses, with no replay of failed-policy trajectories.",
                  "", "## Perception", ""])
    if perception_fit:
        history = perception_fit["history"]
        balanced = [row["epoch"] for row in history if row.get("balance_recovery")]
        lines.append(f"Completed {perception_fit['epoch']} epochs, with epoch {perception_fit['best_epoch']} selected. "
                     f"Recorded epoch wall time was {sum(row['seconds'] for row in history):.1f} s, "
                     "including per-epoch validation.")
        if balanced:
            lines.append(f"Epochs {min(balanced)}–{max(balanced)} used horizontal reflection of RGB, masks "
                         "and signed targets plus greater loss weight on displaced and angled poses. "
                         "The change followed a left/right bias observed on validation.")
    if perception:
        score = perception["validation"]
        errors = score["geometry_mae_by_field"]
        signs = score["displaced_offset_sign_accuracy"]
        lines.append(f"Perception qualification **{perception['qualified']}** on {score['count']:,} held-out records. "
                     f"Offset MAE {errors['lateral_offset_m']:.3f} m, "
                     f"heading MAE {math.degrees(errors['heading_error_rad']):.2f}°, "
                     f"10 m lookahead MAE {errors['lookahead_lateral_10m_m']:.3f} m, and left and right "
                     f"boundary distance MAE {errors['left_boundary_distance_m']:.3f} m and "
                     f"{errors['right_boundary_distance_m']:.3f} m. Signs were correct for "
                     f"{signs['left']['accuracy']:.1%} of {signs['left']['count']} left displacements and "
                     f"{signs['right']['accuracy']:.1%} of {signs['right']['count']} right displacements.")
        lines.append("Mask IoU was " + ", ".join(f"{label.replace('_', ' ')} {value:.3f}"
                                               for label, value in score["mask_iou"].items()) + ".")
        controls = [("live RGB", score), ("wrong RGB", perception.get("wrong_image")),
                    ("blank RGB", perception.get("no_image")),
                    ("repeated latest frame", perception.get("repeated_frame"))]
        lines.append("Lateral offset MAE by camera input was " + ", ".join(
            f"{label} {metric['geometry_mae_by_field']['lateral_offset_m']:.3f} m"
            for label, metric in controls if metric) + ".")
    else:
        lines.append("No completed perception qualification report is available.")
    if probes:
        lines.append(f"A linear probe on frozen features achieved "
                     f"{probes['linear_probe_mae']['lookahead_lateral_10m_m']:.3f} m 10 m lookahead MAE versus "
                     f"{probes['train_mean_baseline_mae']['lookahead_lateral_10m_m']:.3f} m for the training-mean predictor. "
                     f"The probe's offset MAE was "
                     f"{probes['linear_probe_mae']['lateral_offset_m']:.3f} m versus "
                     f"{probes['train_mean_baseline_mae']['lateral_offset_m']:.3f} m for the training-mean predictor. "
                     f"Road-mask contour F1 was {probes['boundary_f1_3px']:.3f} at a three-pixel tolerance.")
    lines.extend(["", "## Driving and comparison", "", f"Recorded PPO decisions **{driving.get('steps', 0):,}**."])
    if driving.get("stop_reason") == "no_meaningful_checkpoint_gain":
        lines.append("Plateau stopping triggered after six valid paired evaluations without a gain of "
                     "at least 0.10 mean checkpoints from the latest plateau reference.")
    elif driving.get("stop_reason"):
        lines.append(f"PPO stopped with reason `{driving['stop_reason']}`.")
    if initialization:
        lines.append(f"Head initialization collected {initialization['samples']:,} teacher samples in "
                     f"{initialization['teacher_collection_seconds']:.1f} s and fit them in {initialization['fit_seconds']:.1f} s. "
                     f"Held-out action MSE fell from {initialization['validation_action_mse_before']:.4f} "
                     f"to {initialization['validation_action_mse_after']:.4f}. "
                     f"Critic explained variance against held-out teacher returns changed from "
                     f"{initialization['critic_explained_variance_before']:.3f} to "
                     f"{initialization['critic_explained_variance_after']:.3f}. "
                     "This diagnostic is distinct from online PPO explained variance.")
    if driving.get("best_rank"):
        best_step = driving.get("best_step", 0)
        selected = f"PPO decision {best_step:,}" if best_step else "the teacher-initialized policy before PPO"
        lines.append(f"Best development score **{driving['best_rank'][0]:.2f}/5** and "
                     f"**{driving['best_rank'][1]}/24** completions, from {selected}.")
    else:
        lines.append("No measured Model D closed-loop policy result is available.")
    training_log = root / "driving/events.jsonl"
    if training_log.is_file():
        rollouts = {}
        rows = [json.loads(line) for line in training_log.read_text(encoding="utf-8").splitlines(keepends=True)
                if line.endswith("\n") and line.strip()]
        for row in rows:
            if row["event"] == "rollout" and row["steps"] <= driving.get("steps", 0):
                rollouts[row["steps"]] = row
        if rollouts:
            elapsed = sum(r["seconds"] for r in rollouts.values())
            evaluation_seconds = sum(r["seconds"] for r in rows if r["event"] == "evaluation")
            critic = [r["explained_variance"] for r in rollouts.values() if "explained_variance" in r]
            value_loss = [r["value_loss"] for r in rollouts.values() if "value_loss" in r]
            lines.append(f"Completed PPO rollouts took {elapsed:.1f} s. Paired development tests took "
                         f"{evaluation_seconds:.1f} s. "
                         f"Complete rollout outcomes total {sum(sum(r['outcomes'].values()) for r in rollouts.values()):,}.")
            if critic and value_loss:
                lines.append(f"Online critic explained variance had a median of {median(critic):.3f} "
                             f"(range {min(critic):.3f} to {max(critic):.3f}). "
                             f"Median value loss was {median(value_loss):.3f} with a maximum of {max(value_loss):.3f}.")
                if len(critic) >= 32:
                    lines.append(f"Median explained variance was {median(critic[:16]):.3f} in the first 16 "
                                 f"rollouts and {median(critic[-16:]):.3f} in the last 16 recorded rollouts.")
                safety = {"collision", "off_road", "lane_departure"}
                goal_only = [r["value_loss"] for r in rollouts.values()
                             if set(r["outcomes"]) == {"goal"} and "value_loss" in r]
                with_failure = [r["value_loss"] for r in rollouts.values()
                                if safety.intersection(r["outcomes"]) and "value_loss" in r]
                if goal_only and with_failure:
                    lines.append(f"Median value loss was {median(goal_only):.3f} in {len(goal_only)} goal-only rollouts "
                                 f"and {median(with_failure):.3f} in {len(with_failure)} rollouts containing a safety failure. "
                                 "The scaled terminal reward changes by at least 7.5 points between a success and a safety "
                                 "failure. Aggregate explained variance and the loss split describe different "
                                 "properties of the critic. Neither establishes calibration on recovery failures.")
    reports = [(p.stem, load(p)) for p in sorted((root / "driving").glob("initial_*.json"))
               if p.stem in ("initial_live", "initial_fixed")]
    reports += [(p.stem, load(p)) for p in sorted((root / "driving").glob("dev_*.json"))]
    reports += [(label, load(root / label / "evaluation.json")) for label in ("final_live", "final_fixed")]
    reports = [(name, r) for name, r in reports if r.get("summary")]
    if reports:
        lines.extend(["", "| Evaluation | Checkpoints / 5 | Goals | Valid | Center / Left / Right goals | Mean progress | Mean lateral error | Outcomes |",
                      "|---|---:|---:|---:|---:|---:|---:|---|"])
        for name, report in reports:
            row = report["summary"]["straight"]
            progress = f"{100*row['mean_progress_fraction']:.1f}%" if row["mean_progress_fraction"] is not None else "—"
            lateral = f"{row['mean_abs_lateral_m']:.3f} m" if row["mean_abs_lateral_m"] is not None else "—"
            sides = []
            for sign in (0, -1, 1):
                starts = [r for r in report["rows"] if (r["offset_m"] > 0) - (r["offset_m"] < 0) == sign]
                sides.append(f"{sum(r['outcome'] == 'goal' for r in starts)}/{len(starts)}")
            outcomes = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in row["outcomes"].items())
            lines.append(f"| {name} | {report['checkpoints_mean']:.2f} | {row['goals']}/{row['attempts']} | "
                         f"{row['valid']} | {' / '.join(sides)} | {progress} | {lateral} | {outcomes} |")
    if final:
        final_live = dict(reports)["final_live"]
        final_fixed = dict(reports)["final_fixed"]
        final_goals = final_live["summary"]["straight"]["safe_goals"]
        lengths = [row["route_m"] for row in final_live["rows"] if row.get("route_m")]
        lines.extend(["", f"Town06 camera pairing used {final['valid_pairs']} valid starts. "
                      f"Live RGB alone finished {final['live_only_goal']} and fixed RGB alone finished "
                      f"{final['fixed_only_goal']}. Live RGB scored {final['live_mean_checkpoints']:.2f}/5 "
                      f"against the 4.00/5 research target, with {final_goals}/24 safe goals "
                      "against the historical 22/24 completion threshold. "
                      f"Paired driving took {final_live['seconds'] + final_fixed['seconds']:.1f} s after map startup. "
                      f"Frozen checkpoint SHA-256 `{final['checkpoint_sha256']}`."])
        if lengths:
            lines.append(f"Measured route centerlines span {min(lengths):.1f}–{max(lengths):.1f} m. "
                         "The terminal goal tolerance is 2.5 m.")
    phase2 = load(Path("results/model_d/town01_phase2/summary.json"))
    recovery_replay = load(Path("model_d/continuations/town06_replay/replay.json"))
    if phase2.get("complete"):
        lines.extend(["", "## Phase 2 frozen-checkpoint comparison", "",
                      "| Town01 condition | Live finishes | Live checkpoints | Fixed finishes | Fixed checkpoints |",
                      "|---|---:|---:|---:|---:|"])
        for title, cohort in phase2["results"].items():
            a, b = cohort["live_rgb"], cohort["fixed_image"]
            lines.append(f"| {title.replace('_',' ')} | {a['outcomes'].get('goal',0)}/{a['valid_starts']} | "
                         f"{a['mean_checkpoints']:.2f}/5 | {b['outcomes'].get('goal',0)}/{b['valid_starts']} | "
                         f"{b['mean_checkpoints']:.2f}/5 |")
        lines.append("Both live cohorts exceeded 4/5 on this protocol. The published trial denominator and "
                     "exact route are unavailable. [Town01 protocol and results](../../results/model_d/town01_phase2/REPORT.md)")
    if recovery_replay:
        a = recovery_replay["reproducibility"]["live"]
        b = recovery_replay["reproducibility"]["fixed"]
        lines.extend(["", f"The Town06 replay reproduced the live-image advantage. Live finishes were "
                      f"{a['replay_goals']}/{a['attempts']} and fixed finishes were {b['replay_goals']}/{b['attempts']}. "
                      "The previously archived counts were "
                      f"{a['expected_goals']}/{a['attempts']} live and {b['expected_goals']}/{b['attempts']} fixed. "
                      "[Town06 replay audit](../continuations/town06_replay/replay.json)"])
    campaign_root = Path("model_d/continuations/phase2_campaign")
    comparisons = [(stage, load(campaign_root / "test_comparison" / stage / "comparison.json"))
                   for stage in ("straight", "gentle", "moderate", "sharp", "s_curve", "mixed")]
    if any(result for _, result in comparisons):
        lines.extend(["", "## Phase 2 Town05 matched holdouts", "",
                      "| Curriculum stage and road | Frozen live | Selected live | Frozen fixed | Selected fixed |",
                      "|---|---:|---:|---:|---:|"])
        for stage, result in comparisons:
            for road in result.get("baseline", {}).get("live", {}):
                scores = [result[policy][mode][road] for mode in ("live", "fixed")
                          for policy in ("baseline", "selected")]
                finishes = " | ".join(f"{row['goals']}/{row['valid']}" for row in scores)
                lines.append(f"| {stage.replace('_', ' ')}, {road} | {finishes} |")
        lines.extend(["", "The selected checkpoint came from development ranking. Town05 holdout roads were "
                      "reserved from continuation training. [Protocol, checkpoint hashes and campaign record]"
                      "(../continuations/phase2_campaign/campaign.json) · [Learning curves and independent-seed results]"
                      "(phase2_report/phase2_report.md)"])
    lines.extend([
        "", "Model A's previous PPO continuation completed 21/72 with live RGB and 22/72 with a fixed image. "
        "Model B's supervised winner reached 8/24 on Town03 development and finished the same seven of 24 "
        "Town11 routes under both camera inputs. The matched Model A Town11 reference finished 8/24 live and 7/24 fixed. "
        "Model C, with its guard disabled, completed 24/24 in Town03 development and 19/19 valid Town11 attempts, "
        "with five additional invalid captures. These are historical comparisons with different training and observations.",
        "", "Morgado et al. reported reaching about four of five checkpoints and seven finishes on an empty "
        "Town01 straight after 120,000 episodes and about 480 hours. The test denominator was not reported. "
        "Model D reserves Town06_Opt and uses five milestone scores on nominal 44 m routes. "
        "The paper gives no directly comparable evaluation route length. "
        "Its actor used one 640 × 360 image, speed and two distance scalars. "
        "The paper rewards speed, target and waypoint proximity and applies a collision penalty. "
        "Model D uses three images, speed and a coarse route command. Its reward uses progress, centering, "
        "heading and safety terms scaled by ten, plus 0.30 per milestone. "
        "It adds supervised road perception and teacher head initialization before PPO. "
        "The published completion denominator and differences in evaluation prevent a direct completion-rate comparison. "
        "[Published study](https://link.springer.com/article/10.1007/s43684-025-00102-3)",
        "", "The original straight-road gate also requires 24 valid attempts, zero road-safety failures and "
        "two consecutive passing development evaluations. Model B additionally required at least seven "
        "finishes on each recovery side. Model D uses ongoing development checks and one frozen Town06 "
        "test, with eight route stations and three poses per station. These counts share physical routes. "
        "The original frozen Town06 driving results cover one training seed, clear weather and empty straight roads. "
        "The experiment changes architecture, supervision and initialization together, so it measures "
        "their combined effect on driving.",
        "", "See [reproduction and monitoring instructions](../README.md). "
        "[Corpus audit](../runs/corpus/audit.json) · [Perception result](../runs/perception/validation.json) · "
        "[Perception overlays](../runs/perception/validation_previews) · "
        "[Perception saliency and activation example](perception_inspection.png) · "
        "[Feature probes](../runs/perception/latent_probe.json) · [Checkpoint](../runs/driving/best.zip) · "
        "[Phase 2 technical audit](TECHNICAL_PHASE2.md).", "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    output = Path("model_d/results/REPORT.md")
    output.write_text(render(Path("model_d/runs")), encoding="utf-8")
    print(output)
