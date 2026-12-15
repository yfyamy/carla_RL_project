"""Run deterministic PPO and lane CNN checks without a simulator."""

import argparse
import hashlib
import json

import numpy as np
import torch

from policy import ROOT, encode_observation, lane_features, load_actor, load_lane_cnn, metadrive_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sb3", action="store_true", help="Also verify the training checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")

    fixtures = json.loads((ROOT / "fixtures.json").read_text(encoding="utf-8"))
    actor = load_actor()
    model = load_lane_cnn()
    if args.sb3:
        from stable_baselines3 import PPO
        sb3 = PPO.load(str(ROOT / "models" / "ppo_65536.zip"), device="cpu")
        assert sb3.num_timesteps == 65536 and sb3.observation_space.shape == (10,) and sb3.action_space.shape == (1,)
    ramp = np.arange(96 * 160 * 3, dtype=np.uint32).reshape(96, 160, 3)
    frames = tuple(((ramp + n * 37) % 256).astype(np.uint8) for n in range(3))
    estimates = lane_features(model, frames)
    np.testing.assert_allclose(list(estimates.values()), fixtures["lane_estimates"], atol=1e-5, rtol=0)
    for fixture in fixtures["policy"]:
        observation = encode_observation(fixture["raw"])
        np.testing.assert_allclose(observation, fixture["observation"], atol=1e-7, rtol=0)
        with torch.inference_mode():
            action = float(actor(torch.from_numpy(observation[None])).item())
        np.testing.assert_allclose(action, fixture["action"], atol=1e-5, rtol=0)
        if args.sb3:
            reference, _ = sb3.predict(observation, deterministic=True)
            np.testing.assert_allclose(action, reference.item(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(metadrive_action(1.0, 2.0, steering_sign=-1), [-0.45, 0.38], atol=1e-7)
    np.testing.assert_allclose(metadrive_action(0.0, 4.0, steering_sign=1), [0.0, -0.396], atol=1e-7)
    print(f"Verified lane CNN, {len(fixtures['policy'])} deterministic policy fixtures, and action conversion")


if __name__ == "__main__":
    main()
