# Model D — pretrained road perception and end-to-end driving

Model D consumes three ordered 320 × 192 RGB frames at 5 Hz, normalized speed, and one of three coarse commands. In the straight-road study the command is always `follow`. The residual encoder uses channels 32, 64, 128, 256, and a 512-channel bottleneck, then pools a spatial grid into a 512-feature representation. The actor and critic each use 256 and 128 hidden units. The full shared policy has **5,273,653 trainable parameters**, including the auxiliary heads. The visual encoder with its two heads has **4,928,272 parameters**.

During inference the actor uses the CNN representation directly. Segmentation and geometry predictions are training targets and diagnostic outputs. Controls are continuous steering and signed acceleration. Positive acceleration is throttle and negative acceleration is brake.

| Encoder stage | Output channels | Image stride | Layers |
|---|---:|---:|---|
| Stem | 32 | 4 | 7 × 7 convolution, normalization, ReLU, 3 × 3 max pool |
| Residual stage 1 | 64 | 4 | Two 3 × 3 residual blocks |
| Residual stage 2 | 128 | 8 | Two 3 × 3 residual blocks |
| Residual stage 3 | 256 | 16 | Two 3 × 3 residual blocks |
| Residual stage 4 | 512 | 32 | Two bottleneck blocks, each with 128 internal channels |
| Projection | 512 | — | 2 × 2 spatial average pool, linear layer, layer normalization, ReLU |

The four navigation inputs map to 32 features and are concatenated with the visual features. The visual trunk and projection account for **4,480,736** parameters. The auxiliary heads add **447,536** parameters. The geometry head maps 512 → 256 → 13. The three-channel segmentation decoder uses residual-stage skip features and bilinear upsampling.

## Run or resume

Use the existing CUDA-enabled workspace interpreter for neural training:

```powershell
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.study --records 20000 --epochs 10 --batch-size 16 --balance-recovery --port 28350
```

The study starts CARLA collection through the workspace’s verified CARLA 0.9.15 interpreter. Training and evaluation use the CUDA build when requested. Collection commits compressed shards and resumes from existing episode records. The initial 65,536-step driving tranche can be extended with `--steps` if development results support it.

Individual commands from the workspace root:

```powershell
.\.venv\Scripts\python.exe -B -u -m model_d.data model_d/runs/corpus --port 28300 --target-records 20000
.\.venv\Scripts\python.exe -B -m model_d.audit_data model_d/runs/corpus/data --output model_d/runs/corpus/audit.json
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.perception train --data model_d/runs/corpus/data --output model_d/runs/perception --batch-size 16 --epochs 10 --device cuda
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.perception evaluate --data model_d/runs/corpus/data --checkpoint model_d/runs/perception/best.pt --output model_d/runs/perception --split validation --device cuda
.\.venv\Scripts\python.exe -B -m model_d.probe --data model_d/runs/corpus/data --checkpoint model_d/runs/perception/best.pt --output model_d/runs/perception/latent_probe.json --device cpu
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.driving train model_d/runs/driving --perception model_d/runs/perception/best.pt --validation model_d/runs/perception/validation.json --dataset model_d/runs/corpus/data --steps 65536 --monitor
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.driving evaluate model_d/runs/driving_eval --checkpoint model_d/runs/driving/best.zip --monitor
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.finalize --port 28350
.\.venv\Scripts\python.exe -B -m model_d.report
```

The training command checks that the exact input perception checkpoint passed validation before it opens CARLA. A `STOP` file in the active corpus, perception, or driving directory requests a pause at that stage’s checkpoint boundary. Wait for the process to exit before removing the flag and resuming. The monitor starts and evaluates driving runs and performs inspections in a separate process:

```powershell
.\.venv\Scripts\python.exe -m model_d.monitor
```

PPO scores paired live and fixed-image development starts every 8,192 decisions. The highest live mean checkpoint count selects the policy, with total finishes, fewer safety failures, and route progress as successive tie-breakers. Plateau stopping requires six valid checks without at least a 0.10-point gain in mean checkpoints after the minimum 65,536 decisions. Extending `--steps` preserves the recorded comparisons and resumes from the latest committed policy.

## Data and qualification

The monitor uses the Tk-enabled workspace interpreter and starts CUDA workers through the separate CUDA runtime.

The dataset contains synchronized RGB and CARLA semantic tags at 20 Hz physics and 5 Hz decisions. Each record has three decision frames from one episode and 13 geometry targets. The newest segmentation target contains drivable road, lane markings, and sidewalk. The numerical targets contain lane displacement and heading, road curvature and lookahead geometry, boundary distances, lane width, and temporal change. Physical road IDs separate training from validation inside Town03 and Town04. Town07 supplies a separate transfer validation domain.

Validation checks physical errors, segmentation IoU, left and right recovery sign accuracy, and degradation under wrong or missing images. It reports repeated-frame sensitivity separately and saves side-by-side mask overlays. The dataset audit verifies shape, frame cadence and split disjointness before training. The actor initialization fits control and critic heads using the pretrained representation, and PPO keeps the encoder trainable with an auxiliary road perception update.

## Five-checkpoint driving benchmark

The empty-road route length is 44 m. Four evenly spaced route stations and the successful terminal finish count as the five checkpoints. Safety failures cannot advance the score on their terminal transition. There are eight centered, eight left-offset, and eight right-offset starts. Invalid captures stay in the planned denominator. Fixed-image evaluation repeats one stationary RGB frame across both the temporal stack and every decision.

Town06_Opt was reserved for driving transfer before checkpoint selection. After driving reaches its plateau or budget, `model_d.finalize` freezes the SHA-256 of the development-selected checkpoint and verifies that the live catalog matches `results/final_reservation.json`. It scores live and fixed images into separate directories and records a paired comparison.

Morgado et al. report an empty straight-road Phase 2 with about four of five checkpoints reached, 120,000 training episodes, about 480 hours, and seven successes with no reported test denominator. Their simulator task used Town01, a single 640 × 360 image, speed, and distances to the next checkpoint and destination. Model D’s five stations are a comparable internal progress scale under a different route, timebase, reward and training protocol. [Paper](https://link.springer.com/article/10.1007/s43684-025-00102-3)

## Phase 2 continuation

The verified archive contains independent copies and hashes for the selected checkpoint, optimizer-bearing ZIPs, perception checkpoint and optimizer state, datasets, code, logs and original protocol. Keep continuation runs in separate directories. The Town01 benchmark and Town06 replay use the preserved checkpoint and precede new training.

```powershell
.\.venv\Scripts\python.exe -B -m model_d.phase2_monitor
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.continuation train model_d/continuations/straight_s42 --stage straight --parent model_d/preserved/baseline_73728/runs/driving/best.zip --steps 65536 --port 28450 --monitor
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.continuation evaluate model_d/continuations/straight_test --stage straight --parent model_d/continuations/straight_s42/best.zip --split test --port 28450
```

Stages are `straight`, `gentle`, `moderate`, `sharp`, `s_curve` and `mixed`. Town05 road assignments stay fixed across stages. The Town07 S-curve option reserves a training road and uses different development and test start stations on the other qualifying road. Stage progress is set by separate left and right completion rates, with straight-road retention scored throughout. Run status, both optimizer checkpoints, telemetry and whole-GPU samples are saved alongside each checkpoint.

[Frozen archive](preserved/baseline_73728/SHA256_MANIFEST.json) · [Town01 benchmark](../results/model_d/town01_phase2/REPORT.md) · [Phase 2 technical audit](results/TECHNICAL_PHASE2.md)
