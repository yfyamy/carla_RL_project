# Model D Phase 2 seed replications

`phase2_replication.py` runs the unchanged Model D training recipe for seeds 43 and 44. Each seed receives its own perception, validation, PPO, teacher-initialization, log, checkpoint, and final-evaluation directories under `model_d/continuations/replications/seed43` and `seed44`. Both seeds read the archived corpus at `model_d/preserved/baseline_73728/runs/corpus/data`; the launcher checks its audit and manifest hash and does not write into the corpus or the baseline run.

The default perception schedule matches the observed seed-42 schedule: epochs 1–2 train without recovery reflection; epochs 3–10 enable balanced left/right recovery reflection. The seed is passed to both training calls. Validation then runs with the existing Model D evaluator and qualification gate. A passing checkpoint is supplied to the existing PPO trainer, which performs its original teacher initialization and continues joint CNN–PPO training with the original policy, rollout, optimizer and evaluation settings. Its default 131,072-decision allocation keeps the existing plateau stop. If that allocation ends at budget and the best checkpoint is within the final 24,576 decisions, the launcher extends once by 32,768 decisions. Both values can be adjusted in the CLI.

After a seed reaches the existing `plateau` or `budget` state, the launcher calls `model_d.finalize` using that seed's run directory. This scores the paired live and fixed-image conditions against the already-reserved Town06 starts in `model_d/results/final_reservation.json`. It does not alter the reservation. The current finalizer does not support Town01, so these replications use the frozen Town06 benchmark already defined for Model D.

## Run both seeds

From the repository root in PowerShell:

```powershell
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.phase2_replication
```

The seeds run sequentially and the process streams worker output to the console and saves it in per-stage log files. The job writes `model_d/continuations/replications/status.json` and one status file per PPO run. PPO decision budgets must be multiples of 512.

## Prepare seed 43 perception while another driving job runs

Perception-only execution does not start CARLA. For example:

```powershell
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.phase2_replication --seeds 43 --through perception
```

After this reports `stage_complete` and `seed43` reports `perception_ready`, resume that same output through PPO and final evaluation when resources and the CARLA port are free:

```powershell
.\model_a\.cuda_runtime\python.exe -B -u -m model_d.phase2_replication --seeds 43 --through final --resume
```

`stage_complete` means the requested stage finished; it does not mean the replication completed. The later `--resume` reuses the saved job identity, completed perception epochs, validation checkpoint, and its seed-specific PPO folder. `--through driving` can similarly stop after PPO and before Town06 scoring. `--through final` is the default.

## Inspect and smoke options

`--plan-only` validates the archived corpus and prints the commands without training, opening CARLA, or writing the job status. A small perception-only execution can use fewer epochs, for example `--epochs 2 --through perception --seeds 43`; use `--device cpu` only when a slower CPU check is acceptable. The full PPO and final scoring can be skipped with `--through perception` or `--through driving`.

Other supported options:

- `--output PATH`: alternate output, still constrained to the replications directory.
- `--corpus PATH`: select a shared corpus with a passing audit and manifest.
- `--steps N`: initial PPO decision allocation per seed (default `131072`).
- `--extension-steps N`, `--max-extensions N`, `--late-gain-window N`: late-improvement continuation policy.
- `--batch-size N`, `--epochs N`, `--device {cuda,cpu}`: perception and worker runtime.
- `--port N`, `--final-port N`: sequential driving and finalizer CARLA ports.
- `--skip-finalize`: use a job identity that omits paired scoring. Use `--through driving` for a staged job that will later resume through paired scoring.

## Pause and resume

Create `model_d/continuations/replications/STOP` to request a pause. During perception or PPO, the launcher forwards that request to the active stage's existing `STOP` marker and waits for the trainer's safe epoch, rollout, or checkpoint boundary. During validation or final paired scoring, it finishes the current subprocess, then pauses between stages. Once the launcher exits with `status: paused`, resume with the same arguments and add `--resume`; the launcher removes the global marker only after checking that the previous launcher PID is no longer active. It also removes a stale stage marker immediately before restarting that completed subprocess.

Each seed's `status.json`, `training.json`, `validation.json`, driving `status.json`, initialization report, and `final_pair.json` retain the measurements. The finalizer caches its individual live/fixed reports so a resumed invocation can continue from the existing frozen protocol.

Regenerate the [results and compute report](results/phase2_report/phase2_report.md) from saved checkpoints and logs with `model_a\.cuda_runtime\python.exe -B -m model_d.phase2_report`. The report includes development curves, per-seed held-out camera results, and measured worker durations.
