# Model A CARLA CNN PPO

Model A learns route-conditioned vehicle control from a single front RGB image, signed ego speed, and a coarse planned command. A 147,360-parameter visual encoder and a 96-parameter navigation encoder feed the PPO actor and critic. The complete RGB policy has 174,533 jointly trainable parameters. The actor issues steering and signed acceleration through fixed vehicle bounds. The traffic guard is disabled for every Model A run.

## Runtime

Run these commands in the CARLA workspace root. The existing `.venv` supports CPU learning with CARLA 0.9.15 and SB3 2.4.1. CARLA must have access to local TCP ports and the hardware renderer. Each command starts and shuts down its own offscreen server. Two workers use ports ten numbers apart. The renderer, map, weather, seed, run budget, software versions, and source hashes are in each run's configuration.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m unittest model_a.test_core model_a.test_routes -v
& $python -B -m model_a train model_a/runs/smoke_example --steps 2048 --eval-every 2048 --camera-period 0.2 --port 28200
& $python -B -m model_a train model_a/runs/straight_example --seed 42 --steps 32768 --eval-every 8192 --workers 2 --quality Low --port 28200
```

Use a fresh output directory for each invocation. The isolated `model_a/.cuda_runtime/python.exe` contains Python 3.10.11, PyTorch 2.7.1 with CUDA 12.8, CARLA 0.9.15, and SB3 2.4.1. It supports `--device cuda` and `--device cpu` for paired learner benchmarks. `--workers 2` keeps the aggregate rollout size at 1,024 transitions. `--quality` selects the rendered visual domain and should be held fixed when comparing policies in the same domain.

`--train-goal-m` is an optional straight-road curriculum setting. It shortens the training completion distance while leaving the development and test distance at `--goal-m`. Traces report the effective goal distance for each episode. `--train-centering-scale` changes the strength of the lane, edge, and heading penalties during training. Evaluation always uses the baseline reward weights.

## Route protocol

The default Town03_Opt catalog uses non-junction windows of at least 44 m on one physical road and lane per window. Training, development, and final test road IDs are disjoint. Each evaluation geometry uses eight deterministic route stations with three combinations of position and heading. The centered condition has zero offset and yaw. The other two use ±0.65 m and ±6° with direction alternated across stations. Training samples yaw and lateral displacement independently. The curves stage samples 20% straights and 40% of each bend direction to test retention. These empty-road tasks use the `follow` command.

Physics runs at 20 Hz with one action and one 160 × 96 RGB observation every four ticks. By default the sensor renders each physics tick and the environment consumes the exact decision frame and timestamp. The optional `--camera-period 0.2` reproduces the scheduled-camera probes. A missed frame discards the affected PPO rollout before any optimizer update. The evaluator records that attempt as invalid and keeps the 24 planned attempts per geometry as the completion-rate denominator.

Simulator-only state provides progress, centering, edge and heading penalties, and terminal outcomes. The evaluator treats the ego center crossing the target lane boundary as a lane departure, ten simulated seconds without new progress as a stall, and impacts above the inherited 20 impulse threshold as collisions. Completion requires reaching the final 2.5 m without the earlier terminal outcomes. The progress tally distinguishes a stalled or partially completed attempt from a goal.

## Checkpoints and evaluation

`last.zip` stores the latest committed checkpoint, including optimizer state. A numbered ZIP is retained every 8,192 new transitions. `best.zip` is selected on complete development evaluations using directional completion, total goals, safety outcomes, progress, saturation, and lateral error. Resuming starts fresh simulator episodes and carries forward the checkpoint timestep. The new directory records the ancestor hash and the number of new transitions.

```powershell
& $python -B -m model_a train model_a/runs/straight_continue --resume model_a/runs/straight_example/last.zip --steps 98304 --eval-every 8192 --workers 2 --quality Low --port 28200
& $python -B -m model_a train model_a/runs/curves_example --stage curves --resume model_a/runs/straight_continue/best.zip --steps 131072 --eval-every 8192 --workers 2 --quality Low --port 28200
& $python -B -m model_a evaluate model_a/runs/rgb_test --resume model_a/runs/straight_example/best.zip --split test --quality Low --port 28200
& $python -B -m model_a evaluate model_a/runs/fixed_image_test --resume model_a/runs/straight_example/best.zip --split test --fixed-image --quality Low --port 28200
& $python -B -m model_a train model_a/runs/speed_command_control --numeric-only --steps 32768 --eval-every 8192 --workers 2 --quality Low --port 28200
& $python -B -m model_a.report --output model_a/results
& $python -B -m model_a.audit model_a/runs/straight_example
```

Progression to curves requires two scheduled evaluations with at least 22 of 24 straight goals, all 24 attempts valid, and zero collisions, off-road events, or lane departures. The curves stage additionally requires at least 20 of 24 goals in each bend direction. Apply the same options for town, weather, renderer, quality, goal distance, and episode length to matched conditions. In fixed-image evaluation, every scored input uses one RGB image captured at the first start. The speed-and-command control is trained independently with the same physics cadence, reward, and two-dimensional action space. Its renderer and camera are disabled.

Create a `STOP` file in an active training run directory to stop at the next completed PPO update after any evaluation in progress. The run keeps its logs and optimizer checkpoint.

## Artifacts

- `routes.json` records every route in the split manifest. `evaluation_*.json` contains attempt-level results and `trace_*.jsonl` records evaluation steps and applied controls.
- `training_metrics.jsonl` records optimizer and rollout throughput, step rewards, outcomes, and timing. `training_episodes.jsonl` records completed training episodes. The throughput timer includes resets, collection, and optimization. Evaluation and checkpoint I/O have separate timing.
- `model.json` and `optimizer_verification.json` report parameter counts, actor-only CNN gradients, and per-tensor changes after PPO. `summary.json` records measured training ticks and checkpoint reload parity. `failure.json` preserves run failures and counters.

Run `python -B -m model_a.study` with the project interpreter to screen the early centering variant and execute the frozen 8 m training protocol on scoring seeds 43–45. It uses the completed seed-42 development run as its reference, records the chosen configuration before held-out scoring, and saves each command in `results/study.json`.

## Recovery study

Run `.\.venv\Scripts\python.exe -B -u -m model_a.run_recovery_study` from the workspace root. This study uses the existing `frozen_rgb_s43` through `frozen_rgb_s45` best checkpoints. It collects pure-pursuit steering demonstrations from training roads and fits the RGB actor before PPO, with the original acceleration predictions as targets during the fit.

PPO mixes 8 m, 20 m, and 44 m training goals. After 8,192 new transitions the 44 m task rises from 25% to 70% of new training episodes. The training reward credits correction of lateral and heading error during forward progress, and the demonstration loss fades over the first 32,768 PPO transitions. Development and held-out scoring keep the original 44 m routes, start poses, observation space, action space, and rewards. Only development scores select checkpoints. Training records two consecutive gate passes if they occur and continues until plateau or the seed budget cap.

`results/recovery_study.json` records the stopping reason, best development checkpoint, both held-out scores, matched route outcomes, and trace audits. The per-run `steering_warm_start.json` reports steering error on training route windows reserved for supervised validation.
