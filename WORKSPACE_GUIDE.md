# CARLA driving workspace

## Current entry points

| Area | Start here |
| --- | --- |
| Current RL training | [CARLA RL Studio](README.md) and [archived Studio runs](history/RL_project/runs/) |
| Current perception baseline | [Run 54 benchmarks and moving validation](perception_pilot/native_perception/run_54_native_acceleration/README.md) |
| Perception architecture | [Editable diagram and component notes](docs/run54-perception.md) and [PNG](docs/run54-perception.png) |
| Perception dependencies | [Run 52 camera scheduler](perception_pilot/native_perception/run_52_scheduled_cameras/README.md), [Run 50 inference benchmarks](perception_pilot/native_perception/run_50_speed_tests/README.md), and [Run 47 crop detector](perception_pilot/native_perception/run_47_crop_training/README.md) |
| Historical sensor-rich PPO | [Trainer](history/workspace_reorganization_20261215/sensor_rich_ppo/run_sensor_ppo.py) and [archived 65,536-step run](history/sensor_rich_ppo/run_65536_reference_20261204/) |
| MetaDrive handoff | [ZIP bundle](handoff/metadrive-ppo-65536.zip) and [handoff guide](handoff/metadrive-ppo/README.md) |
| DIO-54 CNN handoff | [Detector ZIP](handoff/dio-54-cnn.zip) and [input and output guide](handoff/dio-54-cnn/README.md) |
| Earlier camera PPO | [Pilot report](history/workspace_reorganization_20261215/camera_ppo_pilot/report.md) and [final checkpoint](history/workspace_reorganization_20261215/camera_ppo_pilot/checkpoints/ppo_camera_lane_final.zip) |

The current perception pipeline loads the [R3 detector](perception_pilot/native_perception/run_18_sequential/detector_finetune/objects.pt), [targeted crop detector](perception_pilot/native_perception/run_47_crop_training/fit_targeted/crop_light.pt), and [vehicle footprint model](perception_pilot/native_perception/run_34_vehicle_footprint/footprint_best.pt). Earlier numbered runs supply code, weights, and evaluation fixtures. The simulator lives in `WindowsNoEditor` and the Python environment lives in `.venv`. The saved PPO uses the [epoch-18 lane CNN](history/workspace_reorganization_20261215/lane_perception_first_run/artifacts/best.pt).

See the [archive guide](history/README.md) for superseded experiments, failed captures, and older outputs. This workspace root has no Git repository. [RL_project](README.md) is a separate repository.
