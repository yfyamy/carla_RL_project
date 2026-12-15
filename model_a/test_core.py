"""Offline environment and PPO regressions. Live checks run through the CLI."""

import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

from carla_env import REWARDS, action_to_control
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from .environment import CameraFrames, InvalidCapture, outcome_and_reward, rgb_from_image
from .evaluation import checkpoint_rank, gate, summarize
from .policy import HEIGHT, WIDTH, actor_gradient_check, counts, create_ppo, navigation, observation_space


class TinyCameraEnv(gym.Env):
    observation_space = observation_space()
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observe(), {}

    def observe(self):
        return {"rgb": self.np_random.integers(0, 256, (3, HEIGHT, WIDTH), dtype=np.uint8),
                "navigation": navigation(self.steps * .1, "follow")}

    def step(self, action):
        self.steps += 1
        return self.observe(), float(action[0]), self.steps == 5, False, {}


class CoreTests(unittest.TestCase):
    def test_frame_queue_accepts_exact_and_rejects_future(self):
        camera = CameraFrames()
        for number in (5, 9, 17):
            camera.queue.put_nowait(SimpleNamespace(frame=number))
        self.assertEqual(camera.read(9).frame, 9)
        with self.assertRaisesRegex(InvalidCapture, "expected.*13|13.*17"):
            camera.read(13)
        with self.assertRaisesRegex(InvalidCapture, "Missing RGB frame 21"):
            camera.read(21, timeout=.001)

    def test_rgb_conversion_and_observation_contract(self):
        pixel = bytes([1, 20, 200, 255])
        image = SimpleNamespace(width=WIDTH, height=HEIGHT, raw_data=pixel * WIDTH * HEIGHT)
        rgb = rgb_from_image(image)
        self.assertEqual(rgb.shape, (3, HEIGHT, WIDTH))
        self.assertTrue(rgb.flags.c_contiguous)
        self.assertEqual(rgb[:, 13, 18].tolist(), [200, 20, 1])
        obs = {"rgb": rgb, "navigation": navigation(6., "left")}
        self.assertEqual(obs["navigation"].tolist(), [.5, 0., 0., 1., 0.])
        self.assertTrue(observation_space().contains(obs))
        self.assertEqual(set(observation_space().spaces), {"rgb", "navigation"})
        self.assertEqual(set(observation_space(False).spaces), {"navigation"})

    def test_actions_clip_and_split(self):
        forward = action_to_control((2, .5))
        self.assertEqual((forward.steer, forward.throttle, forward.brake), (1., .5, 0.))
        brake = action_to_control((-.5, -2))
        self.assertEqual((brake.steer, brake.throttle, brake.brake), (-.5, 0., 1.))

    def test_goal_collision_lane_and_stall_precedence(self):
        params = dict(progress=24., previous=22., furthest=22., lane=0., width=4., heading=0.,
                      route_length=25., collision=False, off_road=False, stalled=False, timeout=False,
                      weights=REWARDS, speed=7.)
        reason, reward, terms = outcome_and_reward(**params)
        self.assertEqual(reason, "goal")
        self.assertAlmostEqual(reward, 40.49)
        self.assertEqual(terms["progress"], .5)
        for change, expected in (({"collision": True}, "collision"), ({"off_road": True}, "off_road"),
                                 ({"lane": 2.}, "lane_departure"),
                                 ({"progress": 21., "stalled": True}, "stalled")):
            self.assertEqual(outcome_and_reward(**{**params, **change})[0], expected)

    def test_failed_capture_preserves_denominator_and_blocks_gate(self):
        rows = [{"geometry": "straight", "outcome": "goal", "mean_abs_lateral_m": .08,
                 "steering_saturation": .01, "mean_speed_mps": 3., "return": 59.,
                 "route_m": 44., "progress_m": 43.} for _ in range(23)]
        rows.append({"geometry": "straight", "outcome": "invalid"})
        summary = summarize(rows)
        self.assertEqual(summary["straight"]["completion"], 23 / 24)
        self.assertFalse(gate(summary, "straights"))
        json.dumps(summary, allow_nan=False)

    def test_gate_eligible_checkpoint_beats_extra_goal_with_collision(self):
        sample = {"geometry": "straight", "outcome": "goal", "mean_abs_lateral_m": .08,
                  "steering_saturation": .01, "mean_speed_mps": 3., "return": 59.,
                  "route_m": 44., "progress_m": 43.}
        passed = summarize([sample] * 22 + [{**sample, "outcome": "stalled"}] * 2)
        failed = summarize([sample] * 23 + [{**sample, "outcome": "collision"}])
        self.assertTrue(gate(passed, "straights"))
        self.assertFalse(gate(failed, "straights"))
        self.assertGreater(checkpoint_rank(passed, "straights"), checkpoint_rank(failed, "straights"))

    def test_ppo_actor_gradient_optimizer_and_reload(self):
        torch.set_num_threads(2)
        env = TinyCameraEnv()
        params = SimpleNamespace(device="cpu", seed=42, workers=1, learning_rate=.0003, entropy=.001, log_std=-1.2)
        model = create_ppo(env, params)
        self.assertEqual(counts(model.policy), dict(vision=147360, navigation=96, total=174533))
        self.assertEqual(len(actor_gradient_check(model.policy)), 8)
        before = [p.detach().clone() for p in model.policy.features_extractor.vision.parameters()]
        # Keep the regression short. This uses the real SB3 rollout and PPO update path.
        model.n_steps = 16
        model.rollout_buffer.buffer_size = 16
        model.n_epochs = 1
        model.batch_size = 8
        model.learn(16)
        self.assertTrue(all(not torch.equal(old, new) for old, new in zip(
            before, model.policy.features_extractor.vision.parameters())))
        obs, _ = env.reset(seed=7)
        prediction = model.predict(obs, deterministic=True)[0]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.zip"
            model.save(path)
            loaded = PPO.load(path, device="cpu")
            self.assertEqual(loaded.num_timesteps, 16)
            np.testing.assert_array_equal(prediction, loaded.predict(obs, deterministic=True)[0])


if __name__ == "__main__":
    unittest.main()
