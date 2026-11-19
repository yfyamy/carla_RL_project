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

## AI Training

Set the run length, PPO parameters, save and evaluation intervals, and reward weights. **Initialize PPO from checkpoint** starts a new CARLA training run from the selected policy and value weights. The optimizer, timestep count and curriculum start fresh for CARLA.

The dashboard shows rollout progress, recent episode rewards and success, and evaluation results. **Pause** and **Resume** control the run. **End and save** writes `last.zip`, including when the run is stopped early. Evaluation runs on a fixed set of separate route seeds. The studio writes `best.zip` when evaluation improves, ranking by success rate and then mean reward. Checkpoints and logs are under `runs\<run_name>_<timestamp>`. Use **Watch checkpoint** to open a trained policy in Main.

Training uses one CARLA world and CPU PyTorch. The camera is disabled during training. Total training steps round up to a full PPO rollout.

## Godot checkpoint transfer

The viewer and trainer share a 31-value `float32` observation and two-action interface. An episode uses a seeded CARLA waypoint route. The observation contains, in order:

| Indices | CARLA input |
| --- | --- |
| 0–8 | Nine rays from −60° to +60°, normalized to 10 m. Uses drivable lane boundaries and physical ray hits. |
| 9–13 | Signed speed, steering, route heading error, lane offset and remaining goal distance. |
| 14–21 | Four route preview points in ego-local right/forward coordinates. |
| 22–25 | Four preview road widths normalized to a six-lane, 21 m road. |
| 26–30 | The reserved signal values `[0, 0, 0, 0, 1]`. |

The adapter uses 30 Godot units per metre as its starting spatial scale. It also matches the timing of one decision per four 60 Hz Godot physics ticks. Action 0 is steering. Action 1 is signed acceleration, split into throttle and brake. The original network weights load into the standard SB3 PPO MLP, and the viewer uses deterministic actions.

CARLA routes, ray hits, vehicle dynamics and rewards are approximations of the Godot setup. Evaluate the source policy on CARLA before using its completion rate as a baseline. Only load checkpoints you trust.
