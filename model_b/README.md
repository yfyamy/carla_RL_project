# Model B — corrective camera driving

The policy maps the same 160 × 96 front RGB image, speed, and coarse command as Model A to normalized continuous steering and signed acceleration. CARLA lane geometry supplies the teacher’s labels and the evaluator’s outcome checks. The student acts directly during evaluation and DAgger collection.

## Operate locally

From the CARLA workspace root, launch the training monitor:

```powershell
.\.venv\Scripts\python.exe -m model_b.ui.monitor
```

For command line operation:

```powershell
.\.venv\Scripts\python.exe -B -u -m model_b.teacher model_b/runs/teacher_qualification --port 28300
.\.venv\Scripts\python.exe -B -u -m model_b.study --seed 42 --monitor
.\.venv\Scripts\python.exe -B -u -m model_b.study --evaluate model_b/runs/seed_42/supervised_best.zip --output model_b/runs/evaluation_example --monitor
```

Run teacher qualification only when generating a new qualification record. A previously completed study already has that record. Choose fresh output paths for independent evaluations.

Create a `STOP` file inside the study output to pause after the current supervised iteration or PPO rollout checkpoint. Wait for the process to close. Resume with the same study command and output after removing `STOP`. The monitor handles these steps. Existing demonstration shards, checkpoints, and completed evaluations are reused. A partially collected shard is collected again from its deterministic starts.

## Protocol

The teacher must complete the legacy 24-start development check safely and complete all 32 stress starts on training roads. Bootstrap uses teacher actions. Later iterations run the student with its own actions and add the teacher’s two-dimensional labels on recoverable states with valid synchronized RGB. Balanced sampling emphasizes left and right recovery while retaining centered driving. Offline route-group validation is diagnostic. Closed-loop development selects the checkpoint.

PPO opens only after two consecutive 22/24 development passes with zero safety failures and at least seven goals on each side, plus the paired live-image criterion. The image criterion requires at least five additional live goals over fixed-image goals and a mean absolute action change of at least 0.02 on at least half the initial paired observations. PPO uses a calibrated value head, conservative updates, and a supervised policy anchor. The qualified supervised checkpoint is retained separately. The trainer rolls back to the best eligible checkpoint if repeated development checks regress.

Town11’s 24 straight starts are frozen in `results/final_reservation.json`. Final scoring checks the live CARLA catalog against that reservation. Run `.\.venv\Scripts\python.exe -B -u -m model_b.final_eval` only after checkpoint selection has finished. The report labels the supervised and PPO checkpoints separately when the latter exists.

Run the modular reference and rebuild the research report with:

```powershell
.\.venv\Scripts\python.exe -B -u -m model_b.compare_c --output model_b/runs/compare_c_town11_final --protocol reserved-final --port 28370
.\.venv\Scripts\python.exe -B -m model_b.report
```

Choose a free CARLA port, and use a new comparator output directory to preserve prior attempts. Pass that directory to the report command with `--c-final-dir`. Model C retains its native 29-value input and DIO-54 perception, with the traffic guard disabled for this comparison. Camera capture failures remain in the planned denominator.

## Artifacts

- `status.json` records iteration history, qualification state, and selected checkpoints.
- `dagger_iter_*.json` records collection time, attempts, outcomes, and retained samples. The associated NPZ shards store the synchronized training examples and labels.
- `supervised_iter_*.fit.json` records fitting time and offline validation measurements. The development and fixed-image JSON reports contain attempt outcomes and paired start poses.
- `events.jsonl` feeds the monitor. `live.npz` is a low-rate snapshot for its camera and separate activation/saliency process.
- `supervised_best.zip` and `ppo_best.zip` have distinct provenance. A missing PPO checkpoint means a qualified PPO result is unavailable.
