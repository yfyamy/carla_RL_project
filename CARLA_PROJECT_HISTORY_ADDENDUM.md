# CARLA project history addendum

**Coverage through 15 December 2026, Cairo time.** This supplements [CARLA_PROJECT_HISTORY.md](CARLA_PROJECT_HISTORY.md) with details missing from its summaries. It follows the saved artifacts from the showcase clips through the frozen Model D and Model D Urban studies. Headline results appear only where they explain a decision, a failure, or the provenance of a checkpoint.

## Showcase clips

Two separate exports were saved for the requested driving demonstrations. The [end-to-end clip](showcase/CARLA%20-%20End-to-End%20Model%20D.mp4) shows Model D. The [modular clip](showcase/CARLA%20-%20Modular%20DIO-54.mp4) shows DIO-54. These are showcase artifacts. Use the scored evaluation manifests for completion and safety claims.

## Details from the frozen Model D ladder

The frozen ladder used Town10HD for moderate and sharp curves, then Town07 for S-curves. It paired the same starts for live and fixed imagery. Fresh Town10HD moderate fixed-image finishes were 3/24 left and 2/24 right. Sharp fixed-image finishes were 0/24 left and 5/24 right. The moderate fixed-left condition recorded one collision. The matching live moderate and sharp cohorts recorded zero collisions. [Full per-category results and learning curves](results/model_d/frozen_ladder/REPORT.md)

On Town07, 18 of 19 failed left-first attempts ended on the positive signed lateral side. The seven collisions clustered at three stations, at offsets between roughly +1.47 and +1.64 m. Eighteen of 19 failed right-first attempts ended on the negative side. Their median terminal progress was 11.1 m, or about 17% of the route. Centered and perturbed starts both failed. The transition from Town10HD to Town07 also changed road appearance and route length, so the ladder did not isolate steering reversal from town transfer. [Frozen-ladder study and traces](results/model_d/frozen_ladder/STUDY.md)

The first sharp-bend run had a native CUDA runtime abort. The sharp-bend retry used CPU inference. A second abort while the reused process entered Town07 led to running each remaining simulator stage in a separate process. Partial traces were saved outside the scored cohorts. The new curve tests recorded 288 scored attempts, 13,952 decisions, 59,549 physics ticks, and 651.58 seconds spent on evaluation, excluding startup and retries. [Machine-readable ladder record](results/model_d/frozen_ladder/summary.json)

## Urban migration, calibration and evaluation provenance

The eight numerical inputs are speed, front-left wheel angle, front-right wheel angle, yaw rate, follow, left, right, and straight-through. Migration mapped the original speed and command weights into their corresponding columns and copied follow into the new straight-through column. The three new telemetry columns started at zero, and the optimizer state was migrated. Speed is normalized by 12 m/s, wheel angles by 55°, and yaw rate by 1 rad/s. The CNN still consumes three 320 × 192 frames and produces 512 visual features alongside 32 numerical features. [Migration audit](results/model_d_urban/migration/migration.json) · [Policy code](model_d_urban/policy.py)

The live CARLA probe measured median front-wheel angles of −12.53° and −11.19° when steering left, and +11.19° and +12.53° when steering right. Median yaw rates were about −13.07°/s and +13.07°/s. The ratio of instantaneous yaw rate to measured yaw change per decision was 1.024, and the newest RGB frame and ego telemetry shared a simulator tick. [Calibration data](results/model_d_urban/calibration/telemetry_probe.json)

During the first migrated Town01 retest, migration verification reserialized the Urban ZIP. The checkpoint hash observed at the end therefore differed from the archive reserved at the start. The run remains preliminary, and the original Model D archive retained its hash. The evaluation runner subsequently copied a hash-verified checkpoint into each new run directory and loaded that copy. This protected the later S-curve and protected-policy Town01 evaluations. [Urban technical record](results/model_d_urban/README.md) · [Snapshot and reservation checks](model_d_urban/evaluate.py)

## Visibility and route decisions

The stationary survey used Model D’s native camera and native CARLA signals. The screen required at least two pixels of the expected hue in the same projected head box for each of red, yellow, and green. At 6 m/s, the modeled stopping distance was 11 m with 0.5 s latency, 3 m/s² deceleration, and a 2 m stand-off. Those inputs were planning assumptions. The survey measured image evidence at selected sites without validating a classifier or stopping policy. [Visibility survey and reproduction](results/model_d_urban/visibility/README.md)

| Town and screen | Saved images | Passing approaches | Extra detail |
|---|---:|---:|---|
| Town02 at 6 m/s | 95 | 7/8 | Five also passed at around 20 m. The eighth was unassessed after signal 470 changed before the yellow capture. |
| Town10HD at 6 m/s | 114 | 4/8 | Two passes were borderline. Signal 945 on road 6 had the strongest near-stop evidence. |
| Town03 at 6 m/s | 111 | 0/8 | A separate 3 m/s resurvey added 72 images at 5, 8, and 12 m and also returned 0/8. |
| Town05 at 6 m/s | 90 | 0/8 | Color in neighboring heads did not establish visibility of the controlling head. |
| Town06 at 6 m/s | 120 | 0/8 | No sampled approach met the same-head criterion. |

Town10HD's available reversal windows overlapped too heavily for a balanced training and development split. Town02 yielded 11 left-first and 12 right-first training stations and eight in each direction on development roads. Seven bridging corridor sets were discarded because they crossed the split. The first collection attempt also exposed a reconstruction issue. CARLA's waypoint traversal and OpenDRIVE lookup could assign different waypoint IDs to the same physical positions. The loader now checks road, lane, station, position, and yaw against the reservation. [Town10HD route audit](results/model_d_urban/scurve/Town10HD_availability.md) · [Town02 frozen plan](results/model_d_urban/scurve/town02_qualified_plan.json) · [Reconstruction code](model_d_urban/routes.py)

## Why the Urban continuation stopped

The five-epoch supervised fit took 99.1 seconds. Held-out acceleration RMSE dropped from 0.077 to 0.032. Yet the matched Town02 closed-loop tests showed only partial progress. Mean live progress for the migrated policy was 36.6% left-first and 26.9% right-first. The supervised policy reached 39.2% and 32.3%, with fixed-image progress of 21.2% and 17.3%. Both policies reached zero safe goals in either direction. [Supervised fit](results/model_d_urban/scurve/supervised/fit.json) · [Migrated development baseline](results/model_d_urban/scurve/reference_evaluation/s_curve/summary.json) · [Supervised development check](results/model_d_urban/scurve/supervised_evaluation/s_curve/summary.json)

All 48 supervised live failures came before the first opposing bend. Forty-six exited toward the outside of the first bend. Every failure ended within 6 m along the route of a junction waypoint, with median distances of 0.58 m left-first and 0.51 m right-first. The teacher finished all 12 matching route-and-pose trials and generally drove slightly faster. The observed weak turn-in therefore deserves more weight than excess speed as an explanation. Town02 supplied no matching single-road gentle, moderate, or sharp bends under the existing classifier. The cross-road test supplied the follow-lane command throughout, leaving junction intent and reversal performance unresolved. [Town02 technical analysis](results/model_d_urban/README.md)

Critic pretraining worsened development return MSE from 31.11 to 37.74. The runner restored the incoming critic and verified identical actor outputs. The first protected PPO pilot checked the auxiliary update on demonstrations alone. The retry added a separate check on fresh rollout inputs and used learning rates of `3e-6` for the visual encoder, `1e-5` for the actor, and `1e-4` for the critic. It retained a reference-KL target of `0.01` and a cap of `0.1`. The retry rejected four of 112 rollout updates and two auxiliary updates. Its recorded elapsed time was about 45.8 minutes. The pilot and retry collected 67,072 decisions in total, including rollouts whose updates were rolled back. [Critic report](results/model_d_urban/continuations/scurve_protected/critic_pretrain.json) · [Guarded configuration](results/model_d_urban/continuations/scurve_protected_guarded/run.json) · [Development curves](results/model_d_urban/scurve/development.png)

## What the selected Urban checkpoint demonstrated

Compared with the original Model D’s 4.84375/5 centered Town01 mean, Urban’s 4.875/5 is a gain of 0.03125 checkpoints on the documented protocol. The selected Urban policy’s mean absolute lateral error was 0.192 m centered and 0.288 m perturbed. Each live group had one lane departure and zero off-road events. Fixed imagery averaged 1.00/5 centered and 1.50/5 perturbed. The two camera conditions used the same starts. The selected checkpoint also produced a 544-value fused feature vector in the actor audit and ran with auxiliary perception disabled. The gradient probe verified connectivity on recorded observations. It did not reconstruct a historical PPO optimizer step. [Paired Town01 data](results/model_d_urban/evaluation/protected_best/straight/summary.json) · [Actor audit](results/model_d_urban/continuations/scurve_protected_guarded/actor_audit.json) · [Selected checkpoint](results/model_d_urban/continuations/scurve_protected_guarded/best.zip)

## Urban infrastructure that remained offline

The offline city route plan found 10 left, seven right, and 11 straight candidate paths in Town02, and zero left, six right, and seven straight paths in Town10HD. Its Town02 development grouping held only one left-turn path, so this inventory alone cannot establish robust command coverage. The selection groups paths by junction identity and exact waypoint overlap. No closed-loop intersection or signal result came from these routes. The project also saved a signal auxiliary head, signal scoring code that leaves actor commands intact, a guarded PPO worker, and an adapted monitor that passed its Tk startup check. [Offline city route plan](results/model_d_urban/city_routes/city_route_plan.json) · [Signal auxiliary head](model_d_urban/signal_auxiliary.py) · [Signal scoring rules](model_d_urban/signal_rules.py) · [Urban monitor](model_d_urban/monitor.py)

## Workspace reorganization and unified launcher

The December 15 reorganization consolidated the active experiments, reports, showcase clips, and handoff files under `RL_project` and moved six legacy experiment folders into a dated archive. Compatibility links preserve older paths and let the project reuse the installed simulator and Python environments. [Relocation record](workspace_relocation_20261215.json) · [Workspace guide](README.md)

The launcher combines Studio/DIO, Model B, Model D Study, Model D Continuation, and Model D Urban in one Tk window. The standalone monitors remain available. Embedded research panels inherit the workspace theme, and Studio settings dialogs are owned by the main window. Studio and the driving evaluation CLI check for CARLA in the project before falling back to the parent directory. All 84 offline regression tests passed, and a Tk smoke test opened all five tabs and the connection, reward, and difficulty dialogs. No simulator session or training run was started for the reorganization. [Launcher](launch.cmd) · [Workspace source](workspace_ui.py)
