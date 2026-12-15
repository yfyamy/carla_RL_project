# Model B Research Report

**Study state:** supervised stage stopped without qualification; PPO gate remains closed. **Seed:** 42.

This report is rebuilt from the run artifacts available at invocation time. A running, paused, or unqualified run is described as such; absent final evaluations are not inferred.

## Study protocol and qualification

Model B uses teacher-labelled camera control followed by DAgger and supervised fitting. PPO is allowed only after two consecutive development passes and the preregistered live-image check. The supervised checkpoint remains separately identified from any later PPO checkpoint.

### Teacher qualification

| Check | Goals | Attempts | Safety failures | Status |
| --- | --- | --- | --- | --- |
| Legacy 24-start development | 24 | 24 | 0 | qualified |
| Training-road recovery stress | 32 | 32 | 0 | qualified |

Teacher qualification is a prerequisite result, not a Model B student result. The stress starts were collected on training roads.

## DAgger data collection

| Iteration | Collection policy | Retained samples | Episodes | Episode outcomes | Retained sample strata | Mirror recovery | Collection seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | teacher_bootstrap | 3672 | 72 | goal 72 | centered: 3264, left_recovery: 204, right_recovery: 204 | — | 152.4 |
| 1 | student_closed_loop | 1717 | 60 | collision 4; goal 7; lane_departure 13; off_road 12; unrecoverable_pose 24 | centered: 646, left_recovery: 511, right_recovery: 560 | — | 72.4 |
| 2 | student_closed_loop | 2195 | 60 | goal 25; lane_departure 8; off_road 7; unrecoverable_pose 20 | centered: 669, left_recovery: 821, right_recovery: 705 | — | 97.6 |
| 3 | student_closed_loop | 2535 | 60 | goal 30; lane_departure 6; off_road 3; unrecoverable_pose 21 | centered: 1394, left_recovery: 504, right_recovery: 637 | — | 106.8 |

Iteration 0 is teacher bootstrap. Later rows use student closed-loop collection with teacher labels. Strata counts are retained samples, not episode counts. `unrecoverable_pose` is a coverage and geometry exclusion heuristic applied beyond the teacher-labeling range, not proof that the vehicle is physically unrecoverable; it and other safety outcomes remain in episode totals.

## Supervised fitting and closed-loop scores

| Fit | Training samples | Validation samples | Loss before | Loss after | Fit seconds | Mirror recovery | Offline active-steer sign accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| supervised_iter_000 | 3060 | 612 | 0.704 | 0.255 | 28.1 | — | — |
| supervised_iter_001 | 4521 | 868 | 1.068 | 0.606 | 41.1 | — | — |
| supervised_iter_002 | 6312 | 1272 | 0.936 | 0.749 | 58.4 | yes | 0.881 |
| supervised_iter_003 | 8344 | 1775 | 0.744 | 0.601 | 72.5 | yes | 0.800 |

Mirror recovery, when recorded, is a targeted correction selected after iteration 1 exposed outward steering bias on perturbed starts. It is a development-selected augmentation, not an independent test condition. Active-steering sign accuracy is an offline train-road diagnostic, not a closed-loop generalization score.
| Checkpoint | Live RGB goals | Fixed image goals | Live RGB by start stratum | Mean first steer on right starts | Live RGB failures | Fixed image failures | Net paired goal advantage | Responsive first actions | Confirmation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| supervised_iter_000 | 8/24 | 6/24 | centered: 8/8 goals; left perturbed: 0/8 goals; right perturbed: 0/8 goals | -0.00075 | lane_departure 8; off_road 8 | lane_departure 9; off_road 9 | 0.083 | 0.000 | not run |
| supervised_iter_001 | 0/24 | 8/24 | centered: 0/8 goals; left perturbed: 0/8 goals; right perturbed: 0/8 goals | 0.03150 | lane_departure 10; off_road 14 | lane_departure 8; off_road 8 | -0.333 | 0.542 | not run |
| supervised_iter_002 | 0/24 | 0/24 | centered: 0/8 goals; left perturbed: 0/8 goals; right perturbed: 0/8 goals | 0.01790 | lane_departure 8; off_road 16 | lane_departure 17; off_road 7 | 0.000 | 0.792 | not run |
| supervised_iter_003 | 1/24 | 0/24 | centered: 0/8 goals; left perturbed: 1/8 goals; right perturbed: 0/8 goals | -0.01316 | lane_departure 14; off_road 9 | lane_departure 18; off_road 6 | 0.042 | 0.875 | not run |

Each development set retains the legacy 24-start schedule: eight centered, eight left-perturbed, and eight right-perturbed starts. Failure counts include lane departures, off-road events, collisions, and any invalid attempts recorded in the artifacts. The separate fixed-image column uses the paired starts and one frozen initial RGB frame.

### Gate decision

The current best recorded supervised checkpoint is iteration 0; its qualification flag is `False`. The recorded image-dependence result is **NOT_ESTABLISHED**: 2 live-only goals, 0 fixed-only goals, net advantage 0.083, and responsive first actions 0.000. A single passing evaluation is insufficient: two consecutive development passes and the paired image gate are required before PPO.

## PPO fine-tuning and measured costs

| Stage | Coverage | Seconds |
| --- | --- | --- |
| Teacher qualification scoring | recorded evaluation time | 111.8 |
| DAgger state collection | sum of manifest collection times | 429.2 |
| Supervised fitting | sum of offline fit times | 200.1 |
| Supervised closed-loop evaluation | dev, fixed-image, and confirmation reports | 253.5 |

Collection, supervised fitting, evaluation, and PPO are reported separately. Evaluation seconds are not folded into learning cost. Missing PPO timing means PPO has not started or has not yet written a timing record; it is not zero-cost training.
PPO is not recorded as started in this run. A missing PPO checkpoint is unavailable, not a zero-score result.

## Reserved final set and final scoring

The frozen Town11 reservation contains 24 straight trials across 8 road stations, on physical road IDs 0, 59, 135, 201, 273, 327, 419, 477. It is marked `reserved_offline_not_evaluated`. This reservation is an offline plan and is not itself a scored result.

Final Town11 result artifacts are present:
- **a_pure_ppo:** live RGB 8/24, fixed image 7/24, paired gate NOT_ESTABLISHED.
- **b_supervised:** live RGB 7/24, fixed image 7/24, paired gate NOT_ESTABLISHED.
Recorded Town11 paired scoring time: 48.7 seconds across live and fixed-image runs.

### Same-reservation Town11 comparison
No matched Town11 A/B/C claim is made. Matching requires both reservation checks to pass, the same frozen reservation, and 24 valid attempts in each required condition (live and fixed for A/B; live for C). Current check: C has invalid captures
The separate Model C report records state `completed` and 19/24 goals/attempts (19 valid).
Descriptive results on the reserved starts scored valid by all three systems. This subset excludes capture failures and does not replace the planned denominator.
| System | Live goals | Fixed image goals |
| --- | --- | --- |
| a_pure_ppo | 4/19 | 3/19 |
| b_supervised | 5/19 | 5/19 |
| Model C | 19/19 | not scored |

Model C evaluated through DIO-54 (directml) with its guard disabled. Its checkpoint was trained with oracle observations. The comparison matches the simulator trial plan and scoring, with each system using its own observations.
On 24 resets, Town11 returned wheel coordinates that DIO rejected. The adapter reused the same-server Tesla Model 3 calibration after checking vehicle identity, body dimensions, mass, and steering limits.
Model C invalid attempts by cause: camera_resync_invalid 5.

## Prior model comparisons

### Model A pure PPO

After continuing to plateau, the three original Model A policies completed 21/72 with live RGB and 22/72 with the fixed image on the previous Town03 test set. That set is now a regression benchmark.
On the separate Town03 development regression set, Model C with its guard disabled completed 24/24 planned starts (24 valid). The selected Model B checkpoint completed 8/24 on the same development schedule. Model C retains its native modular observation inputs.
Model A's independently trained pure-PPO seeds 43, 44, 45 scored 6 live-RGB goals and 6 fixed-image goals across 72 attempts per condition on the Town03 held-out protocol. This is historical context, not a matched Model B comparison.

| Seed | Live RGB goals | Fixed image goals | Live-only | Fixed-only | Both |
| --- | --- | --- | --- | --- | --- |
| 42 (dev ref.) | 6 | 5 | 1 | 0 | 5 |
| 43 | 6 | 6 | 1 | 1 | 5 |
| 44 | 0 | 0 | 0 | 0 | 0 |
| 45 | 0 | 0 | 0 | 0 | 0 |


### Model A recovery study

| Seed | New PPO steps | Stop | Live goals | Fixed goals | Live failures | Warm-start RMSE before | After |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 32768 | development_plateau | 1/24 | 0/24 | lane_departure 12; off_road 11 | 0.077 | 0.069 |
| 44 | 32768 | development_plateau | 7/24 | 0/24 | lane_departure 6; off_road 11 | 0.095 | 0.056 |
| 45 | 65536 | development_plateau | 0/24 | 0/24 | lane_departure 11; off_road 13 | 0.087 | 0.069 |

This is a distinct recovery method with teacher demonstrations and steering warm-start before PPO. Its results must not be merged into Model A's pure-PPO totals or described as pure PPO.

### Model C historical stress reference

The historical guarded Model C PPO stress suite recorded 35 goals, 26 safe finishes, 13 collisions, and 48 scored trials. It used mixed traffic, signals, and a DIO guard; these cases differ from empty-road Town03/Town11 evaluation and are not a matched baseline.

## Interpretation and limitations

- Development and fixed-image runs are paired, but repeated attempts share physical roads and are not independent route samples.
- Training-road teacher stress results measure recovery on seen route IDs. Held-out development and the reserved Town11 set have different roles.
- A passing RGB criterion would establish evidence under the predeclared operational threshold, not causal proof of visual understanding.
- Model A pure PPO, Model A recovery, Model B teacher-supervised/DAgger, and Model C guarded stress results differ in training signals, budgets, routes, observations, and task conditions.
- Completion and safety counts retain their planned-attempt denominators; invalid captures are infrastructure failures and are shown separately when present.
- The report only includes artifacts found at its input paths. Missing runs and unfinished stages are left unavailable rather than treated as failures or zeros.

## Artifact sources

Model B status: `model_b\runs\seed_42\status.json`; teacher: `model_b\runs\teacher_qualification\qualification.json`; final reservation: `model_b/results/final_reservation.json`; final scoring directories: `model_b\runs\final_town11` and `model_b\runs\compare_c_town11_final`.
Model A prior reports: `model_a/results/paired_holdout.json`, `model_a/results/recovery_study.json`, and study protocol `model_a/results/study.json`; Model C stress: `RL_project/runs/model-stress-test/final_evaluation_20261206.json`.
