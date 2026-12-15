# Team training on Windows

## Set up from the ZIP files

1. Create a workspace such as `C:\CARLA-Team`. Extract the Windows **CARLA 0.9.15** ZIP. Find the directory that directly contains `CarlaUE4.exe`. Keep that installation under the workspace as `WindowsNoEditor`, or select its location later in Studio's **Connection settings**.
2. Extract the contents of **AdditionalMaps 0.9.15** into the folder containing `CarlaUE4.exe`. Merge the archive's supplied subfolders with the simulator's. Keep one copy of each folder level. Town06, Town07 and Town10 are part of the additional maps. [CARLA 0.9.15 Windows installation guide](https://carla.readthedocs.io/en/0.9.15/start_quickstart/#import-additional-assets)
3. Extract the shared `run54-team-runtime.zip` into `C:\CARLA-Team`. This supplies the exact DIO-54 and CARLA Oracle runtime used by Studio. The separate CARLA Gymnasium source ZIP can stay archived. Studio installs the `gymnasium` Python package and provides its own CARLA environment.
4. Install Git and 64-bit Python 3.8.10 with the Python launcher and Tk. This runtime bundle includes Python 3.8 native dependencies. [Git for Windows](https://git-scm.com/install/windows) · [Python 3.8.10 Windows installer](https://www.python.org/downloads/release/python-3810/)

After accepting the GitHub invitation, open PowerShell in `C:\CARLA-Team` and run:

```powershell
git clone https://github.com/yfyamy/carla_RL_project.git RL_project
Set-Location .\RL_project
py -3.8 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-training-runtime.txt
.\.venv\Scripts\python.exe -c "import carla, gymnasium, training_perception; print('CARLA training runtime imports OK')"
.\launch.cmd
```

The three main directories should sit next to each other.

```text
C:\CARLA-Team\
  WindowsNoEditor\CarlaUE4.exe
  RL_project\launch.cmd
  perception_pilot\native_perception\run_54_native_acceleration\
```

Leave the other folders from the runtime ZIP in place. With a different layout, set `CARLA_RUNTIME_ROOT` in PowerShell to the directory where you extracted the runtime ZIP, then start Studio from the same window. DIO-54 uses DirectML when available and falls back to CPU at initialization when the DirectML runtime cannot start. The run metadata records the backend.

## Verify the setup

In Studio, check the server folder under **Connection settings** and use **DirectX 12**. Start a short **PPO / CARLA Oracle** run with **1 worker**, **Visual training** off and the **Current map** selected. Once it reaches training, confirm it writes a checkpoint. Repeat with **DIO-54 CNN** to verify camera rendering and model inference on that PC. Start the team's assigned run only after its observation source passes the smoke test.

For a matched CNN and Oracle experiment, use the same map, training budget, algorithm, rewards, traffic, workers and seed for both runs. For independent repeats, assign each coworker a different seed or scenario and record it in the pull request. Use the same Studio revision and runtime ZIP for a comparison.

## Submit a trained model

Keep local logs and intermediate checkpoints in `runs\`. Use **End and save** before exporting a run. Studio creates `best.zip` after a completed evaluation. If only `last.zip` is available, pass `--checkpoint last` and report whether that checkpoint had a scored evaluation.

From the repository in PowerShell, replace the two sample values and run:

```powershell
$Owner = 'your-github-username'.ToLowerInvariant()
$Run = 'your-run-folder'
$Branch = "training/$Owner/$Run"
$Model = "models/team/$Owner/$Run"

git switch main
git pull --ff-only
git switch -c $Branch
.\.venv\Scripts\python.exe .\export_team_model.py ".\runs\$Run" --owner $Owner
git add -- $Model
git commit -m "Add training run $Run"
git push -u origin $Branch
```

Open a pull request to `main`. Include the training assignment, map, algorithm, observation source, seed, and any changes from the agreed settings. The export contains `model.zip`, its Studio `run.json`, and a `result.json` with the checkpoint hash and evaluation at that exact timestep when available. To inspect a teammate's model, use **Watch checkpoint** and select `model.zip` in its submission folder.

The exporter accepts one checkpoint up to 20 MiB per run. For larger checkpoints, agree on a GitHub Release asset or Git LFS with the owner. [GitHub repository limits](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits)

## Repository access for the owner

Open the repository's **Settings → Collaborators → Add people** and invite each coworker's GitHub username. They can push a branch after they accept. [Add collaborators](https://github.com/yfyamy/carla_RL_project/settings/access) · [GitHub collaborator instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)
