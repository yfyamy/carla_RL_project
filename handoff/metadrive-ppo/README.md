# CARLA PPO handoff for the MetaDrive team

This bundle contains the 65,536-step sensor-rich steering PPO trained on CARLA Town10HD_Opt. It takes ten scalar inputs and outputs one steering command. A fixed speed loop supplies throttle and brake. The policy was trained with the frozen epoch-18 lane CNN included here. Run 54 is the newer perception pipeline. It has a different interface, and using it with PPO requires a new observation adapter and training.

## Verify the handoff

Use Python 3.8–3.11 for the pinned reference dependencies. The simulator-free check also works from an existing environment with the listed versions.

```sh
python -m pip install -r requirements.txt
python smoke.py
```

For Stable-Baselines3 loading and further training:

```sh
python -m pip install -r requirements-training.txt
python smoke.py --sb3
```

| File | Purpose |
| --- | --- |
| `models/ppo_65536.zip` | SB3 policy and optimizer state. Local logging path and host description were removed. |
| `models/steering_actor.pt` | Deterministic TorchScript actor that runs without SB3 |
| `models/epoch18_lane_cnn.pt` and `lane_model.py` | Frozen lane CNN weights and architecture |
| `policy.py` | Feature normalization, inference, fixed speed loop, and two-channel action conversion |
| `recipe.json` | Ordered fields, units through feature names, scales, reward and training settings, evaluation summary, and original model hashes |
| `fixtures.json` and `SHA256SUMS` | Deterministic test cases and payload hashes |

## Connect it to MetaDrive

1. Supply ten raw inputs from one aligned decision sample. For the CNN, use three consecutive 160 × 96 **RGB** frames at 10 Hz, oldest first, with the specified camera mount and field of view. `lane_features` returns the five native-unit vision features. Supply the other five from vehicle telemetry.
2. Verify coordinate signs on straight-road probes. Positive lane offset means the vehicle is right of the lane center. Positive lookahead lateral means the lane center is to the vehicle's right. Heading error is ego yaw minus lane yaw in the training convention. Match the right-positive CARLA steering and yaw-rate signs, forward-positive and right-positive accelerations, and the mean measured front-wheel angle in degrees. Keep measured wheel angle separate from the action command.
3. Call `predict_steering` with the combined raw dictionary. `metadrive_action` outputs `[steering, signed_longitudinal]`. A positive longitudinal value accelerates and a negative one brakes. Choose `steering_sign` and calibrate the gain on the team's vehicle before running rollouts. The legacy CARLA steering limit is 0.45 of full scale. The original speed loop targets 3 m/s. [MetaDrive actions](https://metadrive-simulator.readthedocs.io/en/latest/action.html)
4. For an SB3 environment, expose a `Box(-1, 1, (10,), float32)` observation and a `Box(-1, 1, (1,), float32)` steering action to the learner. The environment converts the steering action to MetaDrive's two-channel action. Build the observation from the new sensor sample after each step, then reset the frame stack between episodes. [MetaDrive custom observations](https://metadrive-simulator.readthedocs.io/en/latest/obs.html)

```python
from policy import lane_features, load_actor, load_lane_cnn, metadrive_action, predict_steering

actor = load_actor()
lane_cnn = load_lane_cnn()
# rgb_frames, telemetry, and steering_sign come from the team's calibrated adapter.
raw_features = {**lane_features(lane_cnn, rgb_frames), **telemetry}
steering = predict_steering(actor, raw_features)
action = metadrive_action(steering, raw_features["measured_speed_mps"],
                         steering_sign=steering_sign)
obs, reward, terminated, truncated, info = env.step(action)
```

For a comparable training run, use the setup in `recipe.json` and keep held-out routes separate from training routes. Reward increases with new furthest progress and subtracts lateral error integrated over the step and steering changes. Collision, lane departure, goal, stall, and timeout apply the listed terminal terms. Use simulator lane geometry for scoring and episode termination. Keep geometry truth out of the policy input for the camera-based comparison. Preserve a 0.1 s decision step or report the changed cadence.

The original CARLA evaluation completed **11 of 24** attempts with the saved PPO, with 12 lane departures and one collision. The fixed lane-CNN controller completed **19 of 24**. This bundle is a reproducible starting point for simulator experiments. The smoke test verifies the saved models and feature wiring. MetaDrive behavior still needs evaluation on the team's setup.
