# CARLA Model A technical research report

## Experimental design

Model A is a randomly initialized SB3 PPO policy for empty-road driving in CARLA 0.9.15. Both the actor and critic consume the RGB encoder and navigation encoder outputs. The policy inputs are one front view at 160 × 96, signed ego speed, and a four-way coarse route command. The empty-road scenarios keep the command at `follow` and assess road following and recovery from start perturbations. The actor controls both steering and signed acceleration at 5 Hz, with a 20 Hz physics clock. The environment provides simulator-derived reward and scoring. Model A drives with the guard disabled. [Exact configuration and architecture](README.md) · [Policy](policy.py) · [Environment](environment.py)

The 44 m Town03_Opt route catalog assigns each road ID to precisely one split. The splits contain 35/32/32 straight, 16/18/13 left-bend, and 15/14/21 right-bend windows for training, development, and test respectively. The training set uses three physical straight roads and one physical road per bend direction. Town04_Opt has a wider catalog of bend training roads and is useful as a separate map domain. In Town03, each evaluation geometry uses eight stations with three lateral and yaw configurations. Evaluation starts, scoring denominator, and the checkpoint selection rule are fixed within each recorded protocol. [Route construction](routes.py) · [Development route manifest](runs/development_straights_s42/routes.json)

## Integration and throughput checks

The 2,048-transition CPU integration run used 8,591 physics ticks and took 52.24 seconds for training. All eight convolutional and visual projection tensors received nonzero actor-only gradients and changed in the first PPO update. A saved policy reproduced the deterministic action on a live captured image after reload. The trace audit verified 1,200 evaluation decisions, matching input and output frame progression, reward components, and applied actions. All 24 attempts were valid and stalled. The smoke checkpoint establishes integration and joint learning. [Smoke summary](runs/smoke_cpu/summary.json) · [Encoder update](runs/smoke_cpu/optimizer_verification.json) · [Trace audit](runs/smoke_cpu/audit.json) · [Development attempts](runs/smoke_cpu/evaluation_dev_00002048.json)

| Probe | PPO transitions | Valid transitions/s | Outcome |
|---|---:|---:|---|
| CPU, one Epic worker, scheduled 5 Hz RGB | 2,048 | 39.20 | Integration smoke completed |
| CPU, two Epic workers, scheduled 5 Hz RGB | 1,024 committed | 44.36 before failure | An expected RGB frame was missing during the second rollout |
| CPU, one Low worker, scheduled 5 Hz RGB | 0 committed |  | An expected RGB frame was missing during the first rollout |
| CPU, one Low worker, per-tick RGB rendering | 2,048 | 22.85 | Completed with zero discarded transitions |
| CPU, two Low workers, per-tick RGB rendering | 2,048 | 34.06 aggregate | Completed with zero discarded transitions |
| CPU, two Low workers, Python 3.10 and CUDA-enabled PyTorch build | 2,048 | 34.27 aggregate | Completed with zero discarded transitions |
| CUDA learner, two Low workers, same Python 3.10 build | 2,048 | 36.15 aggregate | Completed with zero discarded transitions |
| CUDA learner, one Low worker, same Python 3.10 build | 2,048 | 22.63 | Completed with zero discarded transitions |

Per-tick rendering preserves the observation clock at one image per four physics ticks. Each observation must match the exact decision frame. The two-worker Low benchmark sampled 5,384 MiB of whole-device GPU memory and about 908 MiB peak learner working set. Sampled utilization occurs at rollout boundaries and misses most CARLA rendering peaks. Throughput includes rollout collection and PPO updates. Separate evaluation, startup, and checkpoint writing are accounted for outside the rollout throughput number. [Two-worker exact-frame benchmark](runs/bench_rgb_tick_low2/summary.json) · [Scheduled Epic failure](runs/bench_cpu2_epic/failure.json) · [Scheduled Low failure](runs/bench_cpu1_low/failure.json)

The paired Python 3.10 comparison found a 5.5% CUDA throughput gain over CPU with two workers in these short probes. Two CUDA workers were about 60% faster than one. The two-worker CUDA run sampled 5,776 MiB of whole-device memory and about 185 MiB of peak allocated learner tensors. The corrective learning experiment keeps the original two-worker CPU runtime to isolate the training curriculum change. [Two-worker CUDA](runs/bench_cu128_gpu2/summary.json) · [Matched CPU](runs/bench_cu128_cpu2/summary.json) · [One-worker CUDA](runs/bench_cu128_gpu1/summary.json)

The sandboxed launch failed on the localhost CARLA port with Windows socket error 10013. The host runtime verified RGB delivery and exact-frame synchronization on the same simulator build. Following intermittent capture failures, the development run uses two workers and per-tick camera rendering. A capture failure discards the incomplete PPO rollout before optimization and records the discarded decisions and ticks. Evaluation scores an infrastructure-invalid attempt separately and keeps it in the planned denominator. [Runtime](runtime.py) · [Capture logic](environment.py) · [Trainer](__main__.py)

The first corrective launch failed its port bind before startup. The retry uses the verified 28300 and 28310 pair. The failed launch produced zero transitions and is retained separately. [Port failure](runs/curriculum_s42_08m/failure.json)

## Straight-road development

The full-length seed-42 development budget completed 32,768 PPO transitions and 135,191 training physics ticks. Rollout collection and optimization took 917.30 seconds at 35.72 transitions/s. The run took 1,143.06 seconds including scoring and checkpoint writes. No rollouts were discarded. All four evaluations completed 0/24 valid starts, and all 96 attempts stalled. The trace audit verified 4,800 evaluation decisions. [Run summary](runs/development_straights_s42/summary.json) · [Final development evaluation](runs/development_straights_s42/evaluation_dev_00032768.json) · [Trace audit](runs/development_straights_s42/audit.json)

At 8,192 transitions, mean applied throttle was 0.0255 and mean episode speed was about 0.000033 m/s. At 16,384, the policy instead applied a mean signed acceleration of −0.0266, corresponding to braking. The first 8,192 training transitions yielded 74 ended episodes, with a median 3.53 m and a maximum 16.36 m of progress. Ten reached at least 7.5 m. Luna independently verified the acceleration, progress, action-application, and frame-alignment traces. The corrective variant uses shorter goals during training to expose the randomly initialized agent to more successful progress and retains direct actuator control and 44 m development and test routes. [8,192-transition evaluation](runs/development_straights_s42/evaluation_dev_00008192.json) · [16,384-transition evaluation](runs/development_straights_s42/evaluation_dev_00016384.json) · [Training episodes](runs/development_straights_s42/training_episodes.jsonl)

With an 8 m training target, the scratch policy reached 157 training goals in 8,192 transitions. It then completed 6/24 of the unchanged 44 m development starts. Mean episode speed was 3.42 m/s. All six completions started with negative yaw, and all 14 off-road exits were to the right. The mean absolute first-action change from replacing the real image with the canonical first frame was 0.00015 in normalized steering. The phase resolved the launch failure and exposed a systematic rightward drift. [8 m phase evaluation and first-action image diagnostic](runs/curriculum_s42_boot08/evaluation_dev_00008192.json)

| Training phase | New transitions | Training goals at that phase's distance | 44 m development goals | Development failures |
|---|---:|---:|---:|---|
| 8 m | 8,192 | 157 | 6/24 | 14 off-road, 4 lane departures |
| 20 m | 8,192 | 75 | 0/24 | 6 off-road, 18 lane departures |
| 44 m | 16,384 | 1 | 0/24 at 24,576 and 32,768 cumulative transitions | 24 stalls at each evaluation |

The curriculum regression led to freezing the 8 m protocol for independent diagnostic replication. It falls short of the progression gate of two evaluations with at least 22/24 goals and zero safety failures. These experiments therefore make claims about initial straight-road learning. [20 m evaluation](runs/curriculum_s42_mid20/evaluation_dev_00016384.json) · [44 m evaluation](runs/curriculum_s42_full44/evaluation_dev_00032768.json) · [Frozen study protocol](results/study.json)

Luna matched all 24 starts between the first two curriculum phases. Lane and off-road failures flipped from rightward in the 8 m phase to leftward in the 20 m phase. Replaying the two checkpoints at zero speed with the same saved RGB bytes independently confirmed the steering command changed from +0.0148 to −0.0218. Later updates changed the steady control bias while every encoder layer remained trainable. [Identical-input action comparison](results/identical_input_actions.json)

## Held-out evaluation and controls

The scoring protocol fixed the 8 m training target, two simulator workers, starting distributions, optimizer settings, and 8,192-transition checkpoint before opening the test split. Seeds 43–45 each started independently. The 24 paired test starts used the same withheld Town03 road stations, position offsets, and yaw offsets. The development-selected seed 42 is shown separately. [Study commands and frozen protocol](results/study.json) · [Paired outcomes](results/paired_holdout.json)

| Seed | 44 m development goals | Held-out live RGB | Held-out fixed RGB | Held-out speed and command only |
|---|---:|---:|---:|---:|
| 42, development reference | 6/24 | 6/24 | 5/24 | 5/24 |
| 43 | 4/24 | 6/24 | 6/24 | |
| 44 | 0/24 | 0/24 | 0/24 | |
| 45 | 0/24 | 0/24 | 0/24 | |
| **Independent seeds 43–45** | **4/72** | **6/72** | **6/72** | |

Every attempt in the table was valid. All goals met the experiment's safe-goal definition. Among the 72 paired scores across independent seeds, five starts finished under both image conditions. One finished with live RGB only and one with fixed RGB only. The short curriculum therefore increased the chance of moving and occasionally finishing. The fixed-image ablation and speed-only control did not establish a functional visual advantage. The three policies encountered the same test starts, so the aggregate counts are descriptive and share route-level dependence. [Paired outcomes with lane and speed diagnostics](results/paired_holdout.json)

The independent RGB training runs used 24,576 transitions and 103,654 physics ticks in 701.10 training seconds. Individually they sustained 34.80–35.48 transitions/s. The speed-and-command model used 8,192 transitions and 35,041 ticks in 28.87 seconds. That control also used a smaller policy and disabled the renderer, so its 283.79 transitions/s describe the control's full workload. [Run and throughput tables](results/runs.csv) · [Per-rollout metrics](results/training_metrics.csv)

In the exploratory seed-42 transfer checks, the selected live-RGB checkpoint completed 7/24 starts in Town03 at `WetNoon` and 6/24 in Town04 at `ClearNoon`. The wet fixture changes appearance. The Town04 trial changes the road geometry and appearance together. All attempts were valid, and low completion persisted across these conditions. [Wet Town03 evaluation](runs/heldout_wet_town03_s42/summary.json) · [Town04 evaluation](runs/heldout_town04_s42/summary.json) · [Comparison plot](results/evaluation.png)

## Validation and scope

The exploratory centering variant repeated seed 42's 8,192-transition, 8 m training phase from scratch and multiplied the training lane, edge, and heading penalties by four. It reached 124 training goals and 5/24 development goals, compared with 157 and 6/24 for the original reward. Evaluation retained its original 44 m target and scoring weights. The retry resolved an initial Windows App Control startup rejection and verified 1,055 evaluation decisions with zero discarded training rollouts. The variant ran after the study froze and does not enter the independent test table. [First centering launch](runs/centering_s42_boot08/failure.json) · [Centering retry](runs/centering_s42_boot08_retry/evaluation_dev_00008192.json) · [Retry trace audit](runs/centering_s42_boot08_retry/audit.json)

The final test pass covered 12 Model A tests and all 72 existing Studio and modular regression tests. Model A's tests cover image conversion, frame rejection, the observation boundary, signed controls, reward and terminal precedence, checkpoint ranking, CNN optimization, checkpoint reload, and route split integrity. The Model C checkpoint SHA-256 still matches both original modular evaluation reports. [Model A checks](test_core.py) · [Route checks](test_routes.py) · [Original modular evaluation identity](../RL_project/runs/model-final-test/20261205_142946_665256.json)

The straight-road progression criterion was unmet. Bend, intersection, dynamic-agent, traffic-signal, and higher-level command-following performance remain unmeasured for Model A. The measured straight-road trials all use `follow`. Pretrained Model B and paired Model C runs were secondary to these experiments.

## Comparison with prior work

Morgado et al. use one 640 × 360 image with speed and two distance scalars. Their article describes about 430 timesteps in a typical 30-second episode, which corresponds to roughly 14.3 timesteps per simulated second under that approximation. Model A uses a measured 5 decisions per simulated second, a lower-resolution image, speed and planned command, a different route suite, and a different reward. The paper reports an Intel Core i7 and RTX 3060 for its evaluation hardware. This workspace uses an Intel Core Ultra 7 356H and RTX 5060 Laptop GPU, with the renderer on the GPU and CPU learning for the verified development configuration. [Morgado et al. 2025](https://link.springer.com/article/10.1007/s43684-025-00102-3)

The paper reports zero successful tests after Phase 1 and seven successful scenarios after 120,000 Phase 2 episodes and approximately 480 hours. It does not give the evaluation denominator or exact step totals. The approximately 58 million step estimate scales a typical episode by the combined episode counts. Cross-study conclusions about completion rates, sample efficiency, and time-to-skill require a common evaluation and measured budgets. [Morgado et al. 2025](https://link.springer.com/article/10.1007/s43684-025-00102-3)

Model C retains its Oracle-trained PPO, separately trained DIO-54 perception, and optional guard. Its historical guarded stress results were 35 goals and 26 safe finishes in 48 attempts, with 13 collisions. These stress cases differ from the empty-road Model A protocol. A paired guard-off evaluation would compare complete deployed systems. An architecture-only comparison also requires matching their training data, curricula, optimization budgets, and selection rules. [Historical stress results](../RL_project/runs/model-stress-test/final_evaluation_20261206.json) · [Modular training metadata](../RL_project/runs/ppo_red_stop/run.json)

## Luna contributions

The existing Luna setup chat wrote the deterministic route catalog and offline tests, diagnosed the stationary policy, and traced the later steering sign reversal. I ran the tests with the workspace interpreter, rebuilt the Town03, Town04 and Town05 catalogs from installed OpenDRIVE files, verified the split and counts against the live manifests, audited the actions, and replayed the identical image through the checkpoints. A Luna code review found a timeout path in simulator cleanup. The launcher now kills and waits for its owned child if termination times out. Luna also wrote the reporting CLI. I verified it on the full run set and adjusted the held-out chart layout. [Route tests](test_routes.py) · [Launcher](runtime.py) · [Reporting CLI](report.py)
