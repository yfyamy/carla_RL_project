# Model D research report

Study status **plateau**.

Model D uses three 320 × 192 RGB frames, measured speed, and a coarse route command. The residual encoder progresses through 32, 64, 128, 256 and 512 channels. A spatial pooling grid feeds a 512-dimensional visual feature vector. The actor and critic each have 256 and 128 hidden units. The model has 5,273,653 trainable parameters including 4,928,272 in the encoder and auxiliary heads. The primary actor has no direct segmentation or geometry inputs.

## Corpus and cost

Committed records **20,047** across 620 episodes. Training records 16,815. Validation records 3,232.
The initial audit caught obsolete semantic IDs. 1,073 samples were relabeled from their synchronized raw tags before training. The audited masks use tags 1 and 24 for road, 24 for markings and 2 for sidewalk. The frozen run manifest retains its original hash and historical tag metadata. Newly collected manifests use the corrected values.

Full audit passed **True**.
The 627 compressed shards occupy 5.12 GiB.

| Town | Split | Route type | Samples |
|---|---|---|---:|
| Town03_Opt | train | left | 2480 |
| Town03_Opt | train | right | 4194 |
| Town03_Opt | train | straight | 1729 |
| Town03_Opt | validation | left | 403 |
| Town03_Opt | validation | right | 350 |
| Town03_Opt | validation | straight | 49 |
| Town04_Opt | train | left | 2093 |
| Town04_Opt | train | right | 2487 |
| Town04_Opt | train | straight | 3832 |
| Town04_Opt | validation | left | 341 |
| Town04_Opt | validation | right | 244 |
| Town04_Opt | validation | straight | 241 |
| Town07_Opt | validation | left | 966 |
| Town07_Opt | validation | right | 638 |

| Stage | State | Wall seconds |
|---|---|---:|
| collection | complete | 1345.825986900003 |
| corpus_audit | complete | 143.45466639999358 |
| supervised | complete | 255.6108200000017 |
| supervised | complete | 961.2801668999891 |
| perception_validation | complete | 207.47037830000045 |
| driving | complete | 3601.546647899988 |
| driving | complete | 890.9442731000017 |
| driving | complete | 835.5160530999999 |

Stage times include startup and checkpoint I/O. The recorded full collection invocation excludes the earlier partial collection and semantic repair. The corpus recreates common recovery poses with a geometry teacher. It contains fresh runs from those poses, with no replay of failed-policy trajectories.

## Perception

Completed 10 epochs, with epoch 5 selected. Recorded epoch wall time was 1208.4 s, including per-epoch validation.
Epochs 3–10 used horizontal reflection of RGB, masks and signed targets plus greater loss weight on displaced and angled poses. The change followed a left/right bias observed on validation.
Perception qualification **True** on 3,232 held-out records. Offset MAE 0.142 m, heading MAE 1.89°, 10 m lookahead MAE 0.214 m, and left and right boundary distance MAE 0.160 m and 0.168 m. Signs were correct for 95.5% of 246 left displacements and 93.4% of 286 right displacements.
Mask IoU was drivable road 0.936, lane marking 0.427, sidewalk 0.153.
Lateral offset MAE by camera input was live RGB 0.142 m, wrong RGB 0.540 m, blank RGB 0.167 m, repeated latest frame 0.145 m.
A linear probe on frozen features achieved 0.226 m 10 m lookahead MAE versus 0.453 m for the training-mean predictor. The probe's offset MAE was 0.213 m versus 0.187 m for the training-mean predictor. Road-mask contour F1 was 0.855 at a three-pixel tolerance.

## Driving and comparison

Recorded PPO decisions **98,304**.
Plateau stopping triggered after six valid paired evaluations without a gain of at least 0.10 mean checkpoints from the latest plateau reference.
Head initialization collected 1,648 teacher samples in 63.5 s and fit them in 7.7 s. Held-out action MSE fell from 0.0486 to 0.0084. Critic explained variance against held-out teacher returns changed from 0.018 to 0.102. This diagnostic is distinct from online PPO explained variance.
Best development score **4.83/5** and **23/24** completions, from PPO decision 73,728.
Completed PPO rollouts took 3901.5 s. Paired development tests took 1164.2 s. Complete rollout outcomes total 1,577.
Online critic explained variance had a median of 0.050 (range -0.382 to 0.714). Median value loss was 0.275 with a maximum of 8.304.
Median explained variance was 0.008 in the first 16 rollouts and 0.203 in the last 16 recorded rollouts.
Median value loss was 0.048 in 94 goal-only rollouts and 1.326 in 98 rollouts containing a safety failure. The scaled terminal reward changes by at least 7.5 points between a success and a safety failure. Aggregate explained variance and the loss split describe different properties of the critic. Neither establishes calibration on recovery failures.

| Evaluation | Checkpoints / 5 | Goals | Valid | Center / Left / Right goals | Mean progress | Mean lateral error | Outcomes |
|---|---:|---:|---:|---:|---:|---:|---|
| initial_fixed | 1.33 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 35.7% | 0.782 m | lane departure 18, off road 6 |
| initial_live | 4.42 | 21/24 | 24 | 8/8 / 5/8 / 8/8 | 86.0% | 0.336 m | goal 21, off road 1, lane departure 2 |
| dev_000008192_fixed | 1.00 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 30.2% | 0.753 m | lane departure 17, off road 7 |
| dev_000008192_live | 4.38 | 21/24 | 24 | 8/8 / 5/8 / 8/8 | 85.0% | 0.319 m | goal 21, off road 1, lane departure 2 |
| dev_000016384_fixed | 1.29 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 35.6% | 0.763 m | lane departure 18, off road 6 |
| dev_000016384_live | 4.67 | 22/24 | 24 | 8/8 / 6/8 / 8/8 | 89.4% | 0.368 m | goal 22, lane departure 2 |
| dev_000024576_fixed | 0.29 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 19.8% | 0.756 m | lane departure 18, off road 6 |
| dev_000024576_live | 4.00 | 19/24 | 24 | 8/8 / 4/8 / 7/8 | 78.9% | 0.562 m | goal 19, off road 1, lane departure 4 |
| dev_000032768_fixed | 1.08 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 30.9% | 0.741 m | lane departure 18, off road 6 |
| dev_000032768_live | 4.42 | 21/24 | 24 | 8/8 / 5/8 / 8/8 | 85.5% | 0.302 m | goal 21, off road 1, lane departure 2 |
| dev_000040960_fixed | 1.00 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 30.8% | 0.743 m | lane departure 18, off road 6 |
| dev_000040960_live | 4.58 | 22/24 | 24 | 8/8 / 6/8 / 8/8 | 88.7% | 0.344 m | goal 22, lane departure 2 |
| dev_000049152_fixed | 1.50 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 42.8% | 0.745 m | lane departure 18, off road 6 |
| dev_000049152_live | 4.83 | 23/24 | 24 | 8/8 / 8/8 / 7/8 | 92.5% | 0.545 m | goal 23, off road 1 |
| dev_000057344_fixed | 1.00 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 30.7% | 0.735 m | lane departure 18, off road 6 |
| dev_000057344_live | 4.46 | 20/24 | 24 | 8/8 / 8/8 / 4/8 | 87.2% | 0.617 m | goal 20, lane departure 2, off road 2 |
| dev_000065536_fixed | 0.67 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 23.4% | 0.728 m | lane departure 18, off road 6 |
| dev_000065536_live | 4.75 | 22/24 | 24 | 8/8 / 7/8 / 7/8 | 91.1% | 0.693 m | goal 22, lane departure 1, off road 1 |
| dev_000073728_fixed | 0.54 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 22.2% | 0.720 m | lane departure 18, off road 6 |
| dev_000073728_live | 4.83 | 23/24 | 24 | 8/8 / 8/8 / 7/8 | 92.8% | 0.576 m | goal 23, off road 1 |
| dev_000081920_fixed | 0.83 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 25.4% | 0.730 m | lane departure 18, off road 6 |
| dev_000081920_live | 4.42 | 20/24 | 24 | 8/8 / 8/8 / 4/8 | 85.7% | 0.659 m | goal 20, lane departure 2, off road 2 |
| dev_000090112_fixed | 1.04 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 31.6% | 0.733 m | lane departure 17, off road 7 |
| dev_000090112_live | 3.96 | 18/24 | 24 | 8/8 / 8/8 / 2/8 | 78.5% | 0.689 m | goal 18, lane departure 2, off road 4 |
| dev_000098304_fixed | 0.96 | 0/24 | 24 | 0/8 / 0/8 / 0/8 | 28.9% | 0.734 m | lane departure 17, off road 7 |
| dev_000098304_live | 3.92 | 18/24 | 24 | 8/8 / 8/8 / 2/8 | 77.7% | 0.772 m | goal 18, lane departure 2, off road 4 |
| final_live | 4.25 | 19/24 | 24 | 7/8 / 6/8 / 6/8 | 83.3% | 0.572 m | goal 19, lane departure 2, off road 3 |
| final_fixed | 2.29 | 4/24 | 24 | 0/8 / 0/8 / 4/8 | 54.3% | 0.722 m | off road 15, goal 4, lane departure 5 |

Town06 camera pairing used 24 valid starts. Live RGB alone finished 15 and fixed RGB alone finished 0. Live RGB scored 4.25/5 against the 4.00/5 research target, with 19/24 safe goals against the historical 22/24 completion threshold. Paired driving took 103.6 s after map startup. Frozen checkpoint SHA-256 `ecab2eb6450630ac355e9977574e76ab4403faf2cce12c3b4a47030c84a22066`.
Measured route centerlines span 44.0–46.0 m. The terminal goal tolerance is 2.5 m.

## Phase 2 frozen-checkpoint comparison

| Town01 condition | Live finishes | Live checkpoints | Fixed finishes | Fixed checkpoints |
|---|---:|---:|---:|---:|
| paper comparable centered | 30/32 | 4.84/5 | 0/32 | 1.00/5 |
| robust recovery | 31/32 | 4.91/5 | 0/32 | 0.59/5 |
Both live cohorts exceeded 4/5 on this protocol. The published trial denominator and exact route are unavailable. [Town01 protocol and results](../../results/model_d/town01_phase2/REPORT.md)

The Town06 replay reproduced the live-image advantage. Live finishes were 20/24 and fixed finishes were 5/24. The previously archived counts were 19/24 live and 4/24 fixed. [Town06 replay audit](../continuations/town06_replay/replay.json)

## Phase 2 Town05 matched holdouts

| Curriculum stage and road | Frozen live | Selected live | Frozen fixed | Selected fixed |
|---|---:|---:|---:|---:|
| straight, straight | 24/24 | 24/24 | 7/24 | 6/24 |
| gentle, straight | 24/24 | 24/24 | 2/24 | 7/24 |
| gentle, left | 24/24 | 22/24 | 0/24 | 0/24 |
| gentle, right | 21/24 | 21/24 | 6/24 | 8/24 |

The selected checkpoint came from development ranking. Town05 holdout roads were reserved from continuation training. [Protocol, checkpoint hashes and campaign record](../continuations/phase2_campaign/campaign.json) · [Learning curves and independent-seed results](phase2_report/phase2_report.md)

Model A's previous PPO continuation completed 21/72 with live RGB and 22/72 with a fixed image. Model B's supervised winner reached 8/24 on Town03 development and finished the same seven of 24 Town11 routes under both camera inputs. The matched Model A Town11 reference finished 8/24 live and 7/24 fixed. Model C, with its guard disabled, completed 24/24 in Town03 development and 19/19 valid Town11 attempts, with five additional invalid captures. These are historical comparisons with different training and observations.

Morgado et al. reported reaching about four of five checkpoints and seven finishes on an empty Town01 straight after 120,000 episodes and about 480 hours. The test denominator was not reported. Model D reserves Town06_Opt and uses five milestone scores on nominal 44 m routes. The paper gives no directly comparable evaluation route length. Its actor used one 640 × 360 image, speed and two distance scalars. The paper rewards speed, target and waypoint proximity and applies a collision penalty. Model D uses three images, speed and a coarse route command. Its reward uses progress, centering, heading and safety terms scaled by ten, plus 0.30 per milestone. It adds supervised road perception and teacher head initialization before PPO. The published completion denominator and differences in evaluation prevent a direct completion-rate comparison. [Published study](https://link.springer.com/article/10.1007/s43684-025-00102-3)

The original straight-road gate also requires 24 valid attempts, zero road-safety failures and two consecutive passing development evaluations. Model B additionally required at least seven finishes on each recovery side. Model D uses ongoing development checks and one frozen Town06 test, with eight route stations and three poses per station. These counts share physical routes. The original frozen Town06 driving results cover one training seed, clear weather and empty straight roads. The experiment changes architecture, supervision and initialization together, so it measures their combined effect on driving.

See [reproduction and monitoring instructions](../README.md). [Corpus audit](../runs/corpus/audit.json) · [Perception result](../runs/perception/validation.json) · [Perception overlays](../runs/perception/validation_previews) · [Perception saliency and activation example](perception_inspection.png) · [Feature probes](../runs/perception/latent_probe.json) · [Checkpoint](../runs/driving/best.zip) · [Phase 2 technical audit](TECHNICAL_PHASE2.md).
