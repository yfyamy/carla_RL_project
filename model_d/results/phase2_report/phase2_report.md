# Model D Phase 2 offline report

Generated from saved artifacts only. This command does not launch CARLA, train a model, or run GPU inference.

Continuation runs discovered: **6**. Continuation evaluation points: **41**.

## Original frozen baseline

The 73,728-decision checkpoint is referenced from the preserved snapshot manifest. Town06 camera results are on their original protocol and should not be compared as if they shared a route set with Town01 or continuation development sets.

| stage | seed | status | steps | geometry | goals | attempts | valid | completion | checkpoint_score | progress | safety_failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_town06 | 42 | verified_independent_snapshot | 73728 | straight/live | 19 | 24 | 24 | 0.792 | 4.250 | 0.833 | 5 |
| baseline_town06 | 42 | verified_independent_snapshot | 73728 | straight/fixed | 4 | 24 | 24 | 0.167 | 2.292 | 0.543 | 20 |

## Continuation stage / seed comparison

Latest saved development result per geometry for each discovered run. Completed paired evaluation artifacts appear as separate live/fixed rows. An em dash means the corresponding evaluation has not been recorded.

| stage | seed | status | steps | best_step | policy | split | geometry | camera | goals | attempts | valid | completion | checkpoint_score | progress | safety_failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gentle | 42 | plateau | 32768 | 0 | — | dev | straight | live_dev | 16 | 24 | 24 | 0.667 | 4.083 | 0.820 | 6 |
| gentle | 42 | plateau | 32768 | 0 | — | dev | left | live_dev | 16 | 24 | 24 | 0.667 | 4.333 | 0.857 | 7 |
| gentle | 42 | plateau | 32768 | 0 | — | dev | right | live_dev | 13 | 24 | 24 | 0.542 | 3.750 | 0.766 | 8 |
| straight | 42 | plateau | 49152 | 16384 | — | dev | straight | live_dev | 23 | 24 | 24 | 0.958 | 4.833 | 0.927 | 1 |
| gentle | — | evaluated | — | — | baseline | test | straight | live | 24 | 24 | 24 | 1.000 | 5.000 | 0.953 | 0 |
| gentle | — | evaluated | — | — | baseline | test | left | live | 24 | 24 | 24 | 1.000 | 5.000 | 0.951 | 0 |
| gentle | — | evaluated | — | — | baseline | test | right | live | 21 | 24 | 24 | 0.875 | 4.458 | 0.866 | 3 |
| gentle | — | evaluated | — | — | baseline | test | straight | fixed | 2 | 24 | 24 | 0.083 | 2.333 | 0.556 | 22 |
| gentle | — | evaluated | — | — | baseline | test | left | fixed | 0 | 24 | 24 | 0.000 | 0.292 | 0.198 | 24 |
| gentle | — | evaluated | — | — | baseline | test | right | fixed | 6 | 24 | 24 | 0.250 | 2.458 | 0.585 | 18 |
| gentle | — | evaluated | — | — | selected | test | straight | live | 24 | 24 | 24 | 1.000 | 5.000 | 0.951 | 0 |
| gentle | — | evaluated | — | — | selected | test | left | live | 22 | 24 | 24 | 0.917 | 4.917 | 0.950 | 0 |
| gentle | — | evaluated | — | — | selected | test | right | live | 21 | 24 | 24 | 0.875 | 4.542 | 0.872 | 3 |
| gentle | — | evaluated | — | — | selected | test | straight | fixed | 7 | 24 | 24 | 0.292 | 2.500 | 0.584 | 17 |
| gentle | — | evaluated | — | — | selected | test | left | fixed | 0 | 24 | 24 | 0.000 | 0.375 | 0.212 | 24 |
| gentle | — | evaluated | — | — | selected | test | right | fixed | 8 | 24 | 24 | 0.333 | 2.583 | 0.570 | 16 |
| straight | — | evaluated | — | — | baseline | test | straight | live | 24 | 24 | 24 | 1.000 | 5.000 | 0.950 | 0 |
| straight | — | evaluated | — | — | baseline | test | straight | fixed | 7 | 24 | 24 | 0.292 | 2.583 | 0.571 | 17 |
| straight | — | evaluated | — | — | selected | test | straight | live | 24 | 24 | 24 | 1.000 | 5.000 | 0.951 | 0 |
| straight | — | evaluated | — | — | selected | test | straight | fixed | 6 | 24 | 24 | 0.250 | 2.333 | 0.569 | 18 |
| moderate | — | unrun | — | — | — | — | — | — | — | — | — | — | — | — | — |
| sharp | — | unrun | — | — | — | — | — | — | — | — | — | — | — | — | — |
| s_curve | — | unrun | — | — | — | — | — | — | — | — | — | — | — | — | — |
| mixed | — | unrun | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Town01 Phase 2 comparison

Status: **complete**. A reservation without a complete `summary.json` is reported as reserved but unscored.

| condition | camera | valid | goals | completion | checkpoint_score | mean_progress_m | mean_abs_lateral_m | mean_abs_heading_error_deg | safety_failures | straight_gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paper_comparable_centered | live_rgb | 32 | 30 | 0.938 | 4.844 | 41.068 | 0.772 | 1.705 | 2 | False |
| paper_comparable_centered | fixed_image | 32 | 0 | 0.000 | 1.000 | 10.574 | 0.637 | 7.176 | 32 | False |
| robust_recovery | live_rgb | 32 | 31 | 0.969 | 4.906 | 41.266 | 0.857 | 2.407 | 1 | False |
| robust_recovery | fixed_image | 32 | 0 | 0.000 | 0.594 | 10.499 | 0.853 | 9.315 | 32 | False |

## Perception validation before and after PPO

Status: **pre/post available**. Changes are selected post-PPO minus pre-PPO; a negative change means lower error, while a positive IoU change means higher overlap.

| field | phase | value | unit | change_post_minus_pre |
| --- | --- | --- | --- | --- |
| lateral_offset_m | pre_ppo | 0.142 | m | 0.036 |
| lateral_offset_m | selected_post_ppo | 0.178 | m | 0.036 |
| heading_error_rad | pre_ppo | 0.033 | rad | 0.000 |
| heading_error_rad | selected_post_ppo | 0.033 | rad | 0.000 |
| lookahead_lateral_10m_m | pre_ppo | 0.214 | m | 0.006 |
| lookahead_lateral_10m_m | selected_post_ppo | 0.220 | m | 0.006 |
| left_boundary_distance_m | pre_ppo | 0.160 | m | -0.020 |
| left_boundary_distance_m | selected_post_ppo | 0.139 | m | -0.020 |
| right_boundary_distance_m | pre_ppo | 0.168 | m | 0.063 |
| right_boundary_distance_m | selected_post_ppo | 0.231 | m | 0.063 |
| IoU/drivable_road | pre_ppo | 0.936 | IoU | 0.006 |
| IoU/drivable_road | selected_post_ppo | 0.942 | IoU | 0.006 |
| IoU/lane_marking | pre_ppo | 0.427 | IoU | 0.019 |
| IoU/lane_marking | selected_post_ppo | 0.446 | IoU | 0.019 |
| IoU/sidewalk | pre_ppo | 0.152 | IoU | 0.149 |
| IoU/sidewalk | selected_post_ppo | 0.301 | IoU | 0.149 |

## Continuation rollout time and physics

These are sums of per-rollout `seconds` and `physics_ticks` from continuation and replication logs. The timers cover rollout collection and PPO and auxiliary updates. Missing physics measurements stay blank.

| stage | seed | status | rollouts_logged | continuation_decisions_at_last_rollout | logged_rollout_seconds | logged_physics_ticks | rollouts_with_physics_tick_measurement | mean_rollout_seconds | decisions_per_logged_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gentle | 42 | plateau | 64 | 32768 | 947.801 | 137676 | 64 | 14.809 | 34.573 |
| straight | 42 | plateau | 96 | 49152 | 1478.466 | 205148 | 96 | 15.401 | 33.245 |
| gentle | — | evaluated | 0 | — | — | — | 0 | — | — |
| gentle | — | evaluated | 0 | — | — | — | 0 | — | — |
| straight | — | evaluated | 0 | — | — | — | 0 | — | — |
| straight | — | evaluated | 0 | — | — | — | 0 | — | — |
| replication | 43 | plateau | 144 | 73728 | 2962.875 | — | 0 | 20.576 | 24.884 |
| replication | 44 | plateau | 128 | 65536 | 2585.984 | — | 0 | 20.203 | 25.343 |

[Continuation rollout data](continuation_rollouts.csv).

## GPU whole-device samples

GPU sampling is whole-device and cannot be attributed to an individual run. Parallel jobs may overlap the sampled window. Peak utilization and memory values below are device-wide, not per-process measurements.

Only sample count and peak device GPU utilization / memory are reported. The CSV is a system-wide sampler and may include parallel jobs; it does not measure the utilization of a specific PPO or perception process.

| device | sample_count | first_sample | last_sample | sampled_seconds | peak_device_gpu_utilization_pct | peak_device_memory_used_mib | source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 5060 Laptop GPU | 860 | 2026/12/14 12:20:50.816 | 2026/12/14 12:49:36.687 | 1725.871 | 96.000 | 7680.000 | D:\windows\carla\model_d\continuations\phase2_campaign\gentle_seed42\hardware.csv |
| NVIDIA GeForce RTX 5060 Laptop GPU | 48 | 2026/12/14 13:22:11.630 | 2026/12/14 14:04:30.492 | 2538.862 | 47.000 | 5293.000 | D:\windows\carla\model_d\continuations\replications\seed43\hardware.csv |
| NVIDIA GeForce RTX 5060 Laptop GPU | 61 | 2026/12/14 14:05:24.404 | 2026/12/14 14:59:20.570 | 3236.166 | 92.000 | 5261.000 | D:\windows\carla\model_d\continuations\replications\seed44\hardware.csv |
| NVIDIA GeForce RTX 5060 Laptop GPU | 943 | 2026/12/12 23:14:03.032 | 2026/12/14 12:16:54.721 | 133371.689 | 97.000 | 7755.000 | D:\windows\carla\model_d\continuations\straight_s42\hardware.csv |

[Whole-device sample summary](hardware_device_summary.csv).

## Replication seed progress

Replication job status: **complete**; active seed/phase: **— / —**. Unrun driving/final phases are shown as `unrun` and have no numeric score.

| seed | replication_status | perception_epochs | perception_target_epochs | perception_status | best_epoch | perception_qualification | driving_status | driving_steps | driving_best_step | final_status | final_live_goals | final_live_attempts | final_live_checkpoints | final_live_safety_failures | final_fixed_goals | final_fixed_attempts | final_fixed_checkpoints | final_fixed_safety_failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | complete | 10 | 10 | 10/10 epochs | 6 | qualified | plateau | 73728 | 24576 | complete | 6 | 24 | 2.167 | 18 | 0 | 24 | 0.917 | 24 |
| 44 | complete | 10 | 10 | 10/10 epochs | 5 | qualified | plateau | 65536 | 0 | complete | 22 | 24 | 4.625 | 2 | 0 | 24 | 0.833 | 24 |

[Per-seed status data](replication_progress.csv).

## Replication compute

Worker durations sum completed launcher invocations, including any measured pause boundaries and retries. Driving worker time includes teacher initialization, PPO, development evaluations, and checkpoint writes. Reported teacher times also appear separately for inspection. Active worker time is recorded on exit.

| seed | perception_fit_seconds | perception_validation_seconds | driving_worker_seconds | teacher_samples | teacher_collection_seconds | teacher_fit_seconds | town06_worker_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 1679.250 | 560.242 | 3782.097 | 1648 | 57.105 | 4.289 | 79.852 |
| 44 | 1615.545 | 558.047 | 3215.845 | 1648 | 57.737 | 4.340 | 83.487 |

[Replication compute data](replication_compute.csv).

## Learning curve

The panels plot saved development mean checkpoints by geometry (straight, left, right), grouped by stage and seed. Points are emitted only when an evaluation event recorded a numeric score.

![Model D Phase 2 learning curves](learning_curve.png)

Source data: [learning_curve_data.csv](learning_curve_data.csv).

## Outputs

- `stage_seed_comparison.csv` — latest continuation evaluation per stage, seed, and geometry.
- `town01_comparison.csv` — centered and recovery camera comparison when the benchmark completes.
- `perception_comparison.csv` — matched pre/post PPO validation values when available.
- `learning_curve_data.csv` and `learning_curve.png` — underlying points and visualization.
- `continuation_rollouts.csv` and `hardware_device_summary.csv` — saved rollout telemetry and whole-device samples.
- `replication_progress.csv` — epoch, qualification, driving, and final-test progress by seed.
- `replication_compute.csv` — measured replication worker and teacher initialization times.
- `phase2_report.json` — machine-readable collection counts and current unrun states.
