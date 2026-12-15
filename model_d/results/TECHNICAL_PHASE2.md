# Model D Phase 2 technical record and Town06 failure analysis

**Status:** baseline checkpoint preserved; final held-out Town06 evaluation complete; post-PPO perception validation and Town01 comparison are still pending. This document describes the immutable 73,728-decision policy unless explicitly stated otherwise.

## Scope and evidence

This record was assembled from the checked-in Model D source, run status/events, corpus and validation reports, PPO archive, and final paired evaluation artifacts. Primary files:

- Architecture and input contract: [`network.py`](../network.py), especially lines 14–36, 88–193, and 200–228.
- PPO, initialization, and joint auxiliary objective: [`driving.py`](../driving.py), lines 39–46, 90–178, 200–300, and 304–348.
- Camera collection and tick alignment: [`driving_env.py`](../driving_env.py), lines 19–85 and 100–115; base action application/ticking is [`model_a/environment.py`](../../model_a/environment.py), lines 16–17, 247–254.
- Results: [`REPORT.md`](REPORT.md), [`study_status.json`](../runs/study_status.json), [`phase_history.jsonl`](../runs/phase_history.jsonl), [`driving.log`](../runs/driving.log), [`perception/validation.json`](../runs/perception/validation.json), [`final_live/evaluation.json`](../runs/final_live/evaluation.json), [`final_fixed/evaluation.json`](../runs/final_fixed/evaluation.json), and the two `evaluation.trace.jsonl` files.
- Preserved reference: [`baseline_73728/SHA256_MANIFEST.json`](../preserved/baseline_73728/SHA256_MANIFEST.json). Best policy SHA-256: `ecab2eb6450630ac355e9977574e76ab4403faf2cce12c3b4a47030c84a22066`.

Counts below are parameter counts read from the selected SB3 policy modules. Trace statements are limited to values actually recorded; legacy step traces do not include a heading series or the raw RGB tensor.

## Model and parameter accounting

### Inputs and architecture

At each 5 Hz policy decision, the observation is a dictionary with a three-frame RGB stack shaped `[9,192,320]` (oldest to newest) and four navigation values: normalized measured speed plus a one-hot `follow/left/right` command. The stack is made from timestamp-synchronized 320×192 camera captures. Each decision advances the synchronous simulator by four 20 Hz physics ticks (0.20 seconds).

The visual encoder is a residual CNN. For a 192×320 input, its principal feature map progression is:

| Component | Construction | Output shape (C×H×W) |
|---|---|---|
| Stem | 7×7 conv, stride 2, 32 channels; BN/ReLU; 3×3 max pool, stride 2 | 32×48×80 |
| Stage 1 | 2 basic residual blocks, 32→64, stride 1 | 64×48×80 |
| Stage 2 | 2 basic residual blocks, 64→128, first stride 2 | 128×24×40 |
| Stage 3 | 2 basic residual blocks, 128→256, first stride 2 | 256×12×20 |
| Stage 4 | 2 bottleneck residual blocks, 256→512, first stride 2 | 512×6×10 |
| Visual projection | adaptive average pool to 2×2; flatten 2048; linear to 512; layer norm/ReLU | 512 features |
| Navigation branch | linear 4→32, ReLU | 32 features |
| Policy feature vector | concatenate visual and navigation features | 544 features |

The shared SB3 actor-critic policy has separate 256→128 MLP branches for policy and value. The continuous actor emits steering and signed acceleration, with a learned two-value log standard deviation. The critic emits a scalar value.

The encoder also has auxiliary heads that are not policy inputs: a 13-value geometry regression head (512→256→13) and a three-channel full-resolution segmentation decoder with top-down skip fusion from stages 4, 3, 2, and 1. The segmentation channels represent road, lane marking, and sidewalk. PPO's forward path returns the 512 visual latent, not the geometry-head outputs or segmentation logits. The navigation component is speed and route command only.

### Exact trainable parameter counts

| Component | Trainable parameters |
|---|---:|
| Visual trunk through 512-D projection | 4,480,736 |
| Geometry auxiliary head | 134,669 |
| Segmentation auxiliary decoder | 312,867 |
| Complete visual encoder including both auxiliary heads | 4,928,272 |
| Navigation embedding (4→32) | 160 |
| Actor MLP (544→256→128) | 172,416 |
| Actor action layer (128→2) and learned log standard deviation | 260 |
| **Actor total** | **172,676** |
| Critic MLP (544→256→128) | 172,416 |
| Critic value layer (128→1) | 129 |
| **Critic total** | **172,545** |
| **Complete trainable policy** | **5,273,653** |

The visual trunk and two heads are all trainable. The auxiliary heads are trained with labelled road geometry and masks; the PPO actor sees only the CNN latent and navigation embedding. During PPO the actor-critic loss updates the shared visual trunk, and a separate road-anchor optimizer applies a bounded auxiliary loss to the visual encoder. Batch-normalization running statistics are held in eval mode while trainable visual weights continue to update.

## Data and optimization record

### Supervised perception

The audited corpus has 20,047 records from 620 episodes: 16,815 training and 3,232 validation records, in 627 compressed shards occupying 5.12 GiB. Training data covers Town03_Opt and Town04_Opt on disjoint roads; Town07_Opt is transfer validation. The corpus contains left, right, and straight route examples (Town07 validation records are left/right). It includes eight weather profiles and three speed strata, with recovery poses generated and relabeled using the geometry teacher. The audit caught obsolete semantic class IDs; 1,073 records were corrected using the preserved raw semantic tags before supervised fitting. See `runs/corpus/audit.json` and `repair_semantics.py` for the repair record.

The final balanced supervised run completed 10 epochs, selected epoch 5, batch size 16, seed 42. Its per-epoch history sums to 1,208.39 seconds including validation. The phase ledger lists 961.28 seconds for that invocation; the discrepancy reflects different timing scopes in the run artifacts, so the values are both retained rather than silently reconciled. A prior non-balanced fitting invocation recorded 255.61 seconds and is historical work, not the selected run duration. Standalone validation took 207.47 seconds.

Selected perception validation on 3,232 records:

- Lateral offset MAE 0.1424 m; heading error MAE 0.0330 rad (1.89°).
- Lookahead lateral MAE: 5 m 0.0926 m, 10 m 0.2140 m, 15 m 0.5116 m.
- Left/right boundary distance MAE 0.1603/0.1682 m; lane-width MAE 0.1477 m.
- Drivable-road/lane-marking/sidewalk IoU 0.9363/0.4269/0.1527.
- Displaced-offset sign accuracy: left 95.53% (246 cases); right 93.36% (286 cases).

These are pre-PPO held-out perception metrics. Post-PPO held-out metrics have not yet been produced in the available record and are intentionally not inferred.

### Teacher initialization and PPO

Teacher initialization recorded 1,648 action samples collected in 63.50 seconds and fitting in 7.66 seconds. Its held-out action MSE changed from 0.04864 to 0.00844; the teacher-return critic diagnostic explained variance changed from 0.0179 to 0.1022. The teacher supplied initialization data during training only; it is not a policy input or controller at evaluation.

PPO configuration in `driving.py`: seed 42, 512 decisions per rollout, batch size 32, three optimization epochs, learning rate 3e-5, clip range 0.10, target KL 0.012, gamma 0.99, max gradient norm 0.35, entropy coefficient 0.0001, value coefficient 0.5. Each rollout is followed by a small road-anchor update (AdamW at 1e-5; batch of 12 sampled from a bounded set of training shards). There are paired live/fixed development evaluations every 8,192 PPO decisions.

- The selected checkpoint is at decision 73,728 (144 rollouts). Logged rollout compute through that selection is 2,951.54 seconds, with mean per-rollout throughput 25.17 decisions/s and aggregate throughput 24.98 decisions/s.
- Training continued to 98,304 decisions (192 rollouts), then plateau stopping triggered after six non-improving paired evaluations. All rollout intervals sum to 3,901.54 seconds. Mean per-rollout throughput was 25.46 decisions/s and aggregate throughput was 25.20 decisions/s.
- The complete training experiment accumulated 393,216 physics ticks from those 98,304 PPO decisions (4 ticks/decision). This excludes reset/warm-up physics because the logs do not provide a complete count for those ticks.
- Best development result was 23/24 goals and 4.83/5 checkpoints at 73,728 decisions. The final frozen Town06 evaluation below uses this selected checkpoint, not the later 98,304-step `current.zip`.

### Recorded wall time and unrecorded compute cost

| Recorded phase/invocation | Wall seconds |
|---|---:|
| Corpus collection invocation | 1,345.83 |
| Corpus audit | 143.45 |
| Initial, unbalanced supervised invocation | 255.61 |
| Final balanced supervised invocation | 961.28 |
| Standalone perception validation | 207.47 |
| First PPO invocation | 3,601.55 |
| PPO continuation invocation | 890.94 |
| PPO plateau continuation | 835.52 |
| Final Town06 paired evaluation invocation | 121.68 |
| **Sum of listed recorded invocations** | **8,363.33 s (2.323 h)** |

This sum is a bookkeeping total of the available invocation timers, not a full power/cost estimate. Collection timing explicitly excludes an earlier partial collection and semantic repair; other manual inspection or startup time may also be absent. It includes the historical initial perception attempt and later balanced redo, as well as the full PPO run and final test. The best-checkpoint budget is 73,728 decisions / 2,951.54 logged rollout seconds; the full PPO budget is 98,304 decisions / 3,901.54 logged rollout seconds. The RTX 5060 Laptop GPU (8 GB) and CUDA runtime are recorded in study config. Per-process utilization, energy consumption, electricity cost, and monetary cloud/compute cost were not logged; no numeric values are available.

## Frozen Town06 evaluation

The final live and fixed-image tests used the same 24 held-out route starts and the same frozen checkpoint. Route-center lengths were approximately 44–46 m, terminal tolerance 2.5 m; each route station had centered and two perturbed starts. Fixed-image mode tiles the most recent RGB frame across the three stack channels at every decision. It is a camera-input ablation, not an alternate model.

| Metric | Live RGB | Fixed image |
|---|---:|---:|
| Valid attempts | 24/24 | 24/24 |
| Safe goals | 19/24 (79.2%) | 4/24 (16.7%) |
| Mean checkpoints | 4.25/5 | 2.2917/5 |
| Mean progress | 83.33% | 54.29% |
| Mean absolute lateral error | 0.5717 m | 0.7225 m |
| Collision / lane departure / off-road | 0 / 2 / 3 | 0 / 5 / 15 |

Paired outcomes: live-only completed 15 attempts; fixed-only completed zero. Live RGB beats fixed imagery strongly under the matched test. It exceeds the four-of-five mean checkpoint threshold but does **not** satisfy the stricter straight-road gate requiring at least 22/24 completions and zero road-safety failures (it had 19/24 and five road-safety failures). Therefore Model D has demonstrated useful camera-dependent driving, but it has not passed the safe-completion gate.

All scored trace rows preserve equal requested and applied actions. This supports that the primary evaluation did not alter decisions with a downstream guard/controller. There were no collisions in either final set.

## Town06 failure diagnosis from per-step traces

The machine-readable per-attempt record is [`town06_failure_analysis.json`](town06_failure_analysis.json). It summarizes the five live-RGB safety failures from `runs/final_live/evaluation.trace.jsonl`:

| Attempt | Outcome | Start offset / yaw | Steps | Progress | Terminal signed lateral | Mean speed | Checkpoints |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | lane departure | +0.65 m / −6° | 42 | 21.18 m | −1.818 m | 2.56 m/s | 2 |
| 12 | off road | 0 / 0° | 30 | 13.29 m | −1.818 m | 2.28 m/s | 1 |
| 14 | lane departure | +0.65 m / −6° | 53 | 27.33 m | −1.843 m | 2.61 m/s | 2 |
| 16 | off road | −0.65 m / −6° | 29 | 13.62 m | −1.787 m | 2.39 m/s | 1 |
| 22 | off road | −0.65 m / −6° | 25 | 11.27 m | −1.765 m | 2.33 m/s | 1 |

Common trace facts:

1. Every failure ended at the negative signed lateral boundary, between −1.765 and −1.843 m. Four began at −6° yaw; the fifth was centered at 0°.
2. Failures span all three lateral start offsets (−0.65, 0, +0.65 m), so a single initial recovery side does not explain them.
3. Two failures occurred at the same route station, one from a centered pose and one from the +0.65 m / −6° pose. That indicates station sensitivity can coexist with the shared drift direction.
4. They terminated after 25–53 decisions, while still 11.27–27.33 m into routes. Terminal speeds were 2.63–2.91 m/s; average speed ranged 2.28–2.61 m/s.
5. The first five steering outputs are nearly steady within each episode (absolute range about 0.001–0.030); signed actions differ across the cases. They do not show an obviously large early corrective sequence, but without trace heading and vehicle-coordinate steering response this is not enough to diagnose a sign error or say which direction the vehicle needed to steer.

The safe diagnosis is **common lateral recovery/control failure with route sensitivity**. The evidence does not isolate camera perception, CNN representation, PPO, road geometry, or vehicle dynamics as the cause. The final trace records camera/simulator frame IDs, actions, speed, progress, signed lane offset, reward terms, and initial pose; it does not store per-step heading, raw RGB tensors, predicted geometry, or features. Thus these traces cannot establish whether the camera misread the road or whether heading correction lagged. The fixed-image ablation shows temporal camera input matters to overall success, but does not explain each failure.

## Evidence still needed / next diagnostic

The [preserved baseline manifest](../preserved/baseline_73728/SHA256_MANIFEST.json) verifies 863 independent files totaling 7,030,711,433 bytes. The [Town06 replay](../continuations/town06_replay/replay.json) used the same archived checkpoint and matched all route identities. It reproduced the direction and size of the camera advantage with 20/24 live and 5/24 fixed finishes. Exact outcomes matched on 23/24 live and 22/24 fixed trials. The [replay captures](../continuations/town06_replay/failures/) retain heading, predicted geometry and frame-linked RGB for the five original failure starts.

The pre/post comparison used the same 3,232 validation records, code path, and CPU precision for both policies. The original qualifying run used CUDA BF16. Its numbers can differ slightly by precision.

| Held-out perception measure | Supervised encoder | Selected 73,728 PPO encoder |
|---|---:|---:|
| Lateral offset MAE | 0.1423 m | 0.1785 m |
| Heading MAE | 1.890° | 1.909° |
| 10 m lookahead MAE | 0.2143 m | 0.2205 m |
| Left boundary MAE | 0.1598 m | 0.1394 m |
| Right boundary MAE | 0.1680 m | 0.2312 m |
| Displaced sign accuracy, left | 95.53% | 97.97% |
| Displaced sign accuracy, right | 93.01% | 80.07% |
| Drivable-area IoU | 0.9363 | 0.9423 |
| Marking IoU | 0.4272 | 0.4463 |
| Sidewalk IoU | 0.1516 | 0.3007 |

PPO retained strong road segmentation. Lane offset and right-side geometry degraded on the held-out corpus. This supports balancing reflected recovery examples in continuation's auxiliary updates. The comparison alone cannot establish which perception errors caused the driving failures. [Complete pre/post metrics](../continuations/perception_audit/comparison.json)

The original perception CLI accepted a seed argument and omitted it when constructing the trainer. The original perception fit therefore used its default seed 0 and the PPO driving seed was 42. Phase 2 forwards the seed to the perception trainer for independent replications. The archived perceptual and driving weights retain their original identities. Baseline artifacts include the PPO optimizer and supervised pretraining optimizer. The old auxiliary replay optimizer had no standalone saved state. New continuation checkpoints save both the PPO and auxiliary optimizer states.

Run the monitoring UI with `.\.venv\Scripts\python.exe -m model_d.phase2_monitor`. The Tk 8.6.9 desktop window initialized successfully, and the UI launches training via the separate CUDA interpreter.

## Town05 continuation and curve progression

The straight continuation plateaued at 49,152 new decisions. The checkpoint selected at 16,384 scored 23/24 development finishes and 4.9583/5 checkpoints. Its incoming policy scored 21/24 and 4.7917/5. The matched Town05 holdout used separate road stations reserved from training. Both checkpoints completed every live straight attempt without safety failures. The development recovery gain did not translate to a higher holdout finish count.

| Town05 holdout | Frozen baseline live | Selected live | Frozen baseline fixed | Selected fixed |
|---|---:|---:|---:|---:|
| Straight-only protocol | 24/24 | 24/24 | 7/24 | 6/24 |
| Gentle protocol, straight | 24/24 | 24/24 | 2/24 | 7/24 |
| Gentle protocol, left | 24/24 | 22/24 | 0/24 | 0/24 |
| Gentle protocol, right | 21/24 | 21/24 | 6/24 | 8/24 |

The gentle curriculum completed 178 left, 187 right and 139 straight training episodes. Its final development evaluation at 32,768 decisions finished 16/24 straight, 16/24 left and 13/24 right. Four successive checks ranked below the incoming straight-recovery policy, so selection retained that incoming policy. The chosen live policy's left holdout had two timeouts. Its right holdout had two off-road events and one lane departure. The development reviews missed the progression criteria, leaving moderate, sharp, S-curve and mixed stages unrun. [Straight paired results](../continuations/phase2_campaign/test_comparison/straight/comparison.json) · [Gentle paired results](../continuations/phase2_campaign/test_comparison/gentle/comparison.json) · [Campaign record](../continuations/phase2_campaign/campaign.json)

The development traces show a shared steering regression across geometry categories. The incoming policy had seven boundary failures, three on the negative lateral side and four on the positive side. The first two PPO checkpoints had 62 combined boundary failures, all on the positive side. At 32,768 decisions all 21 boundary failures were again on the positive side. The requested steering averaged over the first five actions per attempt shifted toward positive values in every geometry category. For the incoming versus final policy, the means were −0.115 versus −0.073 on straights, −0.127 versus −0.081 on left bends, and −0.015 versus +0.017 on right bends. This directional change is observable in the actor's actions. The traces alone cannot isolate whether PPO updates, auxiliary updates or changes in the rollout distribution produced the shift. [Development evaluations and traces](../continuations/phase2_campaign/gentle_seed42/)

Across the straight and gentle stages, the runner logged 81,920 new PPO decisions, 342,824 rollout physics ticks, and 2,426.27 seconds of rollout collection and PPO and auxiliary updates. Total runtime also includes initialization, evaluation, and checkpoint I/O. The rollout tick counts cover measured training transitions. [Rollout accounting](phase2_report/continuation_rollouts.csv)

## Independent-seed Town06 replication

Both independent seeds passed perception validation on 3,232 examples. The reserved Town06 finalizer used the same 24 starts for both camera conditions and both seeds. Checkpoint and reservation hashes matched the saved plans. Across 3,250 scored action rows, the requested and applied actions matched in every row. All four Town06 cohorts recorded zero collisions.

| Driving seed | Total PPO decisions | Selected PPO decisions | Selected Town03 live finishes | Town06 live finishes | Town06 fixed finishes | Town06 live checkpoints | Town06 fixed checkpoints | Town06 live off-road / lane departure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original frozen 42 | 98,304 | 73,728 | 23/24 | 19/24 | 4/24 | 4.250 | 2.292 | 3 / 2 |
| 43 | 73,728 | 24,576 | 20/24 | 6/24 | 0/24 | 2.167 | 0.917 | 8 / 10 |
| 44 | 65,536 | 0 | 23/24 | 22/24 | 0/24 | 4.625 | 0.833 | 2 / 0 |

Live RGB outperformed fixed images in both replications. Town06 live performance varied from 6/24 to 22/24. Both seeds stopped at plateau. Seed 43 selected a jointly optimized CNN–PPO checkpoint. Seed 44 selected the teacher-initialized policy, whose `policy.pth` bytes matched the initialized archive. Its stronger holdout transfer therefore provides evidence for the initialized policy, while its PPO continuation produced no higher-ranked development checkpoint. Both live replications missed the original zero-safety-failure requirement. [Seed 43 paired result](../continuations/replications/seed43/final_pair.json) · [Seed 44 paired result](../continuations/replications/seed44/final_pair.json)

The replication launcher recorded 11,574.37 worker seconds across perception fitting, validation, teacher initialization, driving and Town06 scoring. The driving workers took 3,782.10 and 3,215.85 seconds. Logged rollout and update throughput was 24.88 and 25.34 decisions per second. The replications add 139,264 PPO decisions, making 221,184 new PPO decisions across the two continuations and both independent seeds. Replication logs lack physics tick totals. Whole-device samples taken during the replication cover only part of each job. The optional no-pretraining ablation remains unrun. [Measured worker time](phase2_report/replication_compute.csv) · [Throughput and GPU sampling](phase2_report/phase2_report.md)

## Offline Phase 2 report generator

Use [`phase2_report.py`](../phase2_report.py) to regenerate a saved-artifact dashboard as Town01, perception-audit, and continuation data arrive. It reads the Town01 `summary.json`, `status.json` and evaluation `events.jsonl` under each continuation run, the pre/post perception comparison, and the preserved baseline manifest and Town06 results. It writes [the generated report](phase2_report/phase2_report.md), CSV comparison tables, machine-readable JSON, and a three-panel learning curve for straight/left/right. Missing stages and incomplete outputs are marked unrun/awaiting; no values are synthesized. It runs offline on CPU and does not start CARLA or inference.

From repository root:

```powershell
model_a\.cuda_runtime\python.exe -m model_d.phase2_report
```

Optional path overrides are available through `--repo-root`, `--output-dir`, `--continuations`, `--town01-summary`, `--perception-audit`, and `--baseline`. Re-run after a stage completes to refresh the generated tables and plot; the source summaries and traces remain unchanged.
