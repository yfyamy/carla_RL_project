# CARLA RL Studio

Run [launch.cmd](launch.cmd) from File Explorer, or run it from this folder in PowerShell:

```powershell
.\launch.cmd
```

The launcher uses `.venv` in this project or the CARLA environment in the parent folder. For a fresh setup, create a 64-bit Python 3.8 environment with Tk support, then install `requirements.txt`. Keep CARLA 0.9.15 in the sibling `WindowsNoEditor` folder or select its folder in **Connection settings**.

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

Choose **Workers** from 1 to 8. Multiple workers require a local CARLA installation and start one simulator per worker. The first uses the configured port and each additional worker uses the next port ten numbers higher. Start with one or two workers and measure throughput before increasing the count. **Traffic vehicles per worker** sets the number of attempted background vehicle spawns. **Visual training** adds a chase camera per worker. The CNN uses its observation cameras during both visual and headless training. The CNN source uses the Windows DirectML runtime and local Run 54 assets. [Run 54 guide](../perception_pilot/native_perception/run_54_native_acceleration/README.md)

On the workspace PC, two visual workers completed the smoke test with **DirectX 11**. Select it in **Connection settings** for that setup.

## Training Monitor

Selecting **Start training** opens Training Monitor.

**Overview** shows progress, throughput, reward, training success, episode outcomes and available optimizer metrics. **Workers** shows every worker's chase camera during visual training, alongside trip progress, speed, hazard, signal and inference time. **Episodes and evaluation** shows individual rewards, lengths, distances, outcomes and evaluation seeds.

**Pause** and **Resume** control the run. **End and save** writes `last.zip`. Evaluation uses a fixed set of separate route seeds. Studio ranks `best.zip` by evaluation success rate, then mean reward. **Watch checkpoint** replays Studio runs in Main using the run's observation source and algorithm. Keep the run's `run.json` beside its checkpoints. `training_metrics.jsonl`, `evaluation.jsonl`, and per-worker episode CSVs are stored under `runs\<run_name>_<timestamp>`. Total steps count transitions across all workers and round up to a complete learner update.

## Final Test

Select a PPO checkpoint using the legacy CARLA rays interface and click **Run final test** to compare it with the published Phase 2 reference from Morgado et al. (2025). Studio evaluates ten fixed, traffic-free, straight Town01 routes with five intermediate checkpoints and a 30-second simulation cap. Use an empty CARLA server for this test. [Published reference](https://doi.org/10.1007/s43684-025-00102-3)

The report shows goal completions and mean intermediate checkpoints alongside the paper's Table 4 results. The paper gives a completion count without the total test count. Its exact routes and reward scale differ from this implementation, so the published figures provide context. Evaluate different Studio checkpoints on the same fixed suite for a direct comparison.

Run this after choosing a checkpoint. Training still uses its own evaluation routes to select `best.zip`. Final test reports are saved under `runs/final-test/`.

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
