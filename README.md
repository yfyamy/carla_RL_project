# CARLA RL Studio

Run [launch.cmd](launch.cmd) from File Explorer, or run it from this folder in PowerShell:

```powershell
.\launch.cmd
```

The launcher checks `.venv` in the project and then in its parent folder. For a fresh setup, create a 64-bit Python 3.8 environment with Tk support, then install `requirements.txt`. Studio checks for CARLA 0.9.15 in `WindowsNoEditor` in the project and then in its parent folder. You can also select the installation in **Connection settings**.

## Workspace tabs and files

| Tab | Purpose |
| --- | --- |
| Studio / DIO | Manual driving, checkpoint replay, Oracle and DIO-54 training, and simulator settings |
| Model D Urban | Paired evaluation, demonstration collection, supervised fitting, protected PPO, and vehicle telemetry |
| Model D Continuation | Stage-based recovery and curve training, evaluation, and live inspection |
| Model D Study | Original perception and joint PPO study controls |
| Model B | Teacher qualification, imitation study, results, and live inspection |

Active experiment packages, local results, showcase videos, documentation, and handoff bundles are in this project. See the [project history](CARLA_PROJECT_HISTORY.md), [history addendum](CARLA_PROJECT_HISTORY_ADDENDUM.md), [Urban results](results/model_d_urban/README.md), and [DIO-54 architecture](docs/run54-perception.md). The relocation journal records the [moved folders](workspace_relocation_20261215.json). The simulator and Python installations remain shared workspace dependencies. Compatibility junctions keep older absolute artifact paths usable.

See [Team training](TEAM_TRAINING.md) for the Windows ZIP installation, shared Run 54 runtime, and checkpoint submission workflow.

## Main

Choose a town, seed and goal distance, then select **Start drive**. The studio reuses a listening CARLA server or starts the local simulator offscreen with DirectX 12. DirectX 11 is available in **Connection settings**. Dedicate that server to the studio while a session is active because the studio controls the map and synchronous simulation clock.

- Drive with WASD or the arrow keys. Press **I** to hand control to the PPO checkpoint and again to return to manual driving.
- Press **R** to repeat the route with the current seed, or **F** for a new seed. The route map shows your position, nine proximity rays and the goal.
- Press **C** to cycle through chase, hood and overhead cameras. Use **Pause drive** to inspect the current frame.
- The supplied `nono2_best.zip` is picked up from this folder or its parent. Use the checkpoint button to select another local SB3 PPO ZIP.

## Network

Add or remove hidden layers, set their widths, and save or load JSON presets. PPO supports a different activation per layer. TD3, SAC, and DQN apply the first layer's activation across their networks. The default two 64-neuron Tanh layers match the legacy `nono2_best.zip` PPO checkpoint.

## Training Setup

Choose an **Observation source** and an **Algorithm**. **DIO-54 CNN** uses the Run 54 front and side camera stack, including the DIO-54 detectors. **CARLA Oracle** uses simulator hitboxes, actor poses, and route signal states. Both use the same 29-value observation layout, 5 Hz decision cadence, navigation context, and reward. **Legacy CARLA rays** retains the 31-value interface and can initialize PPO from the legacy checkpoint.

PPO, TD3 and SAC use continuous steering and acceleration. DQN uses 15 paired steering and acceleration actions. The action grid is saved with the run. Both perception sources cap steering to stay within Run 54's calibrated wheel-angle range. For a direct CNN versus oracle comparison, keep the algorithm, map, seed, traffic, reward, and worker count fixed.

Choose **Workers** from 1 to 8. Multiple workers require a local CARLA installation and start one simulator per worker. The first uses the configured port and each additional worker uses the next port ten numbers higher. Start with one or two workers and measure throughput before increasing the count. **Traffic vehicles per worker** sets the number of attempted background vehicle spawns. **Visual training** adds a chase camera per worker. The CNN uses its observation cameras during both visual and headless training. DIO-54 and Oracle use the shared Run 54 assets. [Team runtime setup](TEAM_TRAINING.md)

**CARLA Oracle** with **Visual training** off disables camera rendering in a locally launched simulator. DIO-54 training uses camera rendering.

Enable **Fast Oracle ticks** for headless Oracle training without background vehicles or pedestrians. It uses two 100 ms simulator ticks per action, with physics substepping and the same five policy decisions per simulated second. Keep standard ticks for camera-based or traffic scenarios. For CLI runs, use `"fast_oracle": true`.

### Training difficulty

With **CARLA Oracle** or **DIO-54 CNN** selected, open **Training difficulty**. Choose a preset or adjust the vehicle and pedestrian counts per worker, pedestrian crossing percentage, traffic light behavior, weather, and the optional reward penalty for crossing a red light. Traffic lights are the ones already placed on the selected town. Weather changes camera visibility and lighting. The vehicle physics keep their normal grip.

Click **Apply**, give the experiment a run name, and start training. Each run records the exact difficulty in `run.json` and uses those settings for training and evaluation. Vehicle and pedestrian counts are spawn targets. The simulator may place fewer actors when valid spawn points are unavailable. CLI configurations use `traffic` for the vehicle count and a `difficulty` object with `weather`, `traffic_lights`, `pedestrians`, `pedestrian_crossing`, and `red_light_penalty`.

### Training stopping modes

- **Step budget** ends when the run reaches its configured number of transitions.
- **Step budget or plateau** ends at the first of the step budget or an evaluation plateau.
- **Early stop only** keeps training until an evaluation plateau or a manual stop. The Training steps field is disabled.

The first complete evaluation at or after **Minimum training steps** establishes the plateau reference. A higher completion rate resets patience. At the same completion rate, a positive mean reward gain of at least **Minimum mean reward gain** also resets patience. Every other complete evaluation uses one unit of **Patience**. For checkpoint selection, Studio still saves any higher completion rate or improvement in mean reward at the same completion rate as `best.zip`. A graceful stop saves `last.zip`.

SAC and TD3 fine-tuning can set `sac_actor_anchor` or `td3_actor_anchor` to a positive weight in the CLI config and provide a compatible checkpoint of the same algorithm. Anchored training evaluates the initial actor at step zero, starts exploration around the checkpoint's actions, and regularizes the actor toward that reference during updates.

DQN plateau runs initialized from a checkpoint score the starting policy before training and begin with 12% random actions. In early-stop-only mode, exploration decays over the longer of the warmup and evaluation intervals, independent of the number of training chunks.

## Training Monitor

Selecting **Start training** opens Training Monitor.

**Overview** shows progress, throughput, reward, training success, episode outcomes and available optimizer metrics. **Workers** shows every worker's chase camera during visual training, alongside trip progress, speed, hazard, signal and inference time. **Episodes and evaluation** shows individual rewards, lengths, distances, outcomes and evaluation seeds.

**Pause** and **Resume** control the run. **End and save** writes `last.zip`. Evaluation uses a fixed set of separate route seeds. Studio ranks `best.zip` by evaluation success rate, then mean reward. **Watch checkpoint** replays Studio runs in Main using the run's observation source and algorithm. Keep the run's `run.json` beside its checkpoints. `training_metrics.jsonl`, `evaluation.jsonl`, and per-worker episode CSVs are stored under `runs\<run_name>_<timestamp>`. Total steps count transitions across all workers and round up to a complete learner update.

### Command-line training and monitoring

Use the same Python environment as Studio. [ppo_plateau.json](ppo_plateau.json) is a starting configuration for one worker, Oracle observations, and no preset step limit.

```powershell
$python = "..\.venv\Scripts\python.exe"
& $python train_cli.py start ppo_plateau.json
& $python train_cli.py status "<run_dir>"
& $python train_cli.py watch "<run_dir>"
& $python train_cli.py stop "<run_dir>"
```

The start command returns a JSON object with `run_id` and `run_dir`. Use `start --foreground` from a runner that cleans up child processes when its command exits. To use a CARLA server already running, set `launch_local` to `false` and set its host and port in the JSON config. A local launch starts CARLA on the configured port, which must be available.

Both Studio and CLI write `status.json` and `events.jsonl`. Read `updated_at` as Unix time, and `target: null` as an unbounded run. The status includes the latest evaluation, its outcome counts, how many stale evaluations remain, and checkpoint paths as they become available. `watch` streams JSON lines and ends with a summary whose state is `early_stopped`, `completed`, `stopped`, or `failed`. Watch or poll from a separate command while the run is active. `stop` requests a graceful shutdown and returns before checkpoint writing finishes.

### Lightweight training

In Training Setup choose **Lightweight** under **Training environment**, choose **PPO**, **SAC**, **TD3**, or **DQN**, then select **Use pretraining preset**. PPO uses 512 parallel roads in one CPU process. SAC, TD3 and DQN use eight environments and a fixed step budget. For CLI runs, set `"backend": "lightweight"`, choose the algorithm, and set `vector_envs` to 8 for SAC, TD3, or DQN. [PPO CLI preset](ppo_lightweight.json)

The backend uses randomized road curvature, lane geometry, and bicycle dynamics. Each algorithm starts from a policy initialized with a lane-following controller. PPO, SAC and TD3 use continuous steering and acceleration. DQN uses the same 15 paired actions as CARLA DQN. All four use Studio's 29-value Oracle observation layout. Procedural validation measures lane following. Use CARLA for training on camera observations, traffic, or signal behavior.

```powershell
$python = "..\.venv\Scripts\python.exe"
& $python train_cli.py start ppo_lightweight.json --foreground
& $python train_cli.py evaluate "<pretraining_run_dir>\best.zip" ppo_plateau.json --foreground
```

The evaluation command starts CARLA and writes `evaluation_report.json` in a separate run directory, including the fixed route seeds and each route's outcome. To fine-tune in CARLA, choose **CARLA** and **CARLA Oracle** in Studio, select the original algorithm, then initialize from the pretraining checkpoint. For CLI fine-tuning, set `algorithm` and `checkpoint` in a CARLA config and use `start`. Keep `run.json` beside every Studio checkpoint.

## Final Evaluation

### DIO-54 stress evaluation

Open **Final Evaluation**, choose **DIO-54 stress pilot** or **DIO-54 stress test**, and select one checkpoint each for PPO, TD3, and SAC. Keep each checkpoint's `run.json` beside it. The pilot uses six separate cases to check the setup. The full evaluation schedules 48 cases per model across Town01, Town02, and Town05. All model trials use DIO-54 with the traffic guard enabled.

The suite covers signals, lead vehicles, cross traffic, pedestrians, low visibility, and combined hazards. A scripted reference driver first checks that each case can be completed safely. The model trials then use the same selected route, scripted actor trajectories, weather, and ego-relative event trigger. Cases that fail reference or simulator setup checks are recorded as unscored.

Studio shows live progress and opens the JSON report under `runs/model-stress-test/`. The report separates route completion from collision, red crossing, off-road, and close-gap counts. It lists the checkpoint hashes, selected route waypoint IDs, and the outcome by case and model. The accompanying folder contains action and guard traces and short front-camera GIFs for failed trials.

### Driving suite

Choose **Driving suite** in **Final Evaluation**, select a PPO, SAC, TD3 or DQN checkpoint, then choose **Oracle**, **DIO-54**, or both. Keep the training run's `run.json` beside the checkpoint. Select **DIO traffic guard** to evaluate the camera policy with the additional braking and speed limits. Use the same perception and guard settings when comparing algorithms.

Each observation mode runs 20 trials on fixed, held-out routes. Town01 has four matched red-to-green and green approaches. Town02 and Town05 each have six rainy traffic routes with a target of 24 vehicles from a two-model fleet and 12 pedestrians. The suite pins route geometry and reseeds traffic for each trial. At most one missing pedestrian is permitted, and a contact before the first policy action invalidates the trial. Traffic still evolves in response to the driver's actions.

A perception mode passes when all signal trials pass, at least 90% of traffic routes reach the goal, and there are zero collisions, off-road departures, and red stop-line crossings. Incomplete trials produce an incomplete verdict. The JSON report under `runs/model-final-test/` records the checkpoint hash, route waypoint IDs, each outcome, CARLA version, actual inference backend, guard setting, and separate scores for Oracle and DIO-54. The suite launches isolated local CARLA sessions. Studio starts at port 29600, and the CLI permits a different port.

```powershell
& ..\.venv\Scripts\python.exe model_final_test.py "<run_dir>\best.zip" --perception both
```

Use `--dio-traffic-guard` to enable the DIO guard and `--smoke` to run three trials per selected mode to check the setup. Smoke results apply to that shorter run. Training uses separate evaluation routes to select `best.zip`.

To resume an interrupted test, run the same command with `--resume --report "<existing_report.json>"`. Resume checks the checkpoint hash and benchmark settings, then skips trials already recorded. Add `--retry-invalid` to retry unscored setup failures while retaining the prior attempts in the report. Use a different `--port` if a previous local simulator still owns its ports.

Choose **Published Town01 benchmark** for the original legacy-rays PPO comparison. It runs ten empty, straight Town01 routes against the Phase 2 reference from Morgado et al. (2025) and saves a text report under `runs/final-test/`. Use an empty CARLA server. [Published reference](https://doi.org/10.1007/s43684-025-00102-3)

## Godot checkpoint transfer

The legacy viewer and trainer share a 31-value `float32` observation and two-action interface. An episode uses a seeded CARLA waypoint route. The observation contains, in order:

| Indices | CARLA input |
| --- | --- |
| 0–8 | Nine rays from −60° to +60°, normalized to 10 m. Uses drivable lane boundaries and physical ray hits. |
| 9–13 | Signed speed, steering, route heading error, lane offset and remaining goal distance. |
| 14–21 | Four route preview points in ego-local right/forward coordinates. |
| 22–25 | Four preview road widths normalized to a six-lane, 21 m road. |
| 26–30 | The reserved signal values `[0, 0, 0, 0, 1]`. |

The adapter uses 30 Godot units per metre as its starting spatial scale. It also matches the timing of one decision per four 60 Hz Godot physics ticks. Action 0 is steering. Action 1 is signed acceleration, split into throttle and brake. The original network weights load into the standard SB3 PPO MLP, and the viewer uses deterministic actions.

CARLA routes, ray hits, vehicle dynamics and rewards are approximations of the Godot setup. Evaluate the source policy on CARLA before using its completion rate as a baseline. Only load checkpoints you trust.
