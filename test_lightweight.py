"""Procedural driving, simulator-free PPO, and checkpoint transfer regressions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from driving_contract import PERCEPTION_SIZE
from lightweight_env import LightweightDriving
from policy import read_checkpoint, save_checkpoint
from run_status import write_json
from train_cli import configuration, main
from training_session import create_model, evaluate_checkpoint, load_studio_policy, train_session


class LightweightTests(unittest.TestCase):
    def config(self, **settings):
        return configuration({"backend": "lightweight", "vector_envs": 16, "rollout": 8, "batch": 64,
                              "steps": 128, "epochs": 1, "eval_every": 128, "eval_episodes": 2, **settings})

    def test_dqn_plateau_uses_a_stable_exploration_horizon(self):
        config = self.config(algorithm="DQN", stop_mode="plateau", warmup_steps=64)
        env = LightweightDriving(2, config)
        model = create_model({**config, "effective_steps": None}, env)
        model._update_current_progress_remaining(64, 80)
        self.assertAlmostEqual(model.exploration_schedule(model._current_progress_remaining), .525)
        model._update_current_progress_remaining(128, 144)
        self.assertAlmostEqual(model.exploration_schedule(model._current_progress_remaining), .05)

    def test_observations_match_carla_slots_and_signed_geometry(self):
        env = LightweightDriving(2, self.config())
        env.seed(42)
        reference = env.reset()
        env.seed(42)
        np.testing.assert_array_equal(env.reset(), reference)
        single = LightweightDriving(1, self.config())
        single.seed(43)
        np.testing.assert_array_equal(single.reset()[0], reference[1])
        env.curvature[:] = 0
        env.heading[:] = 0
        env.offset[:] = [-.5, .5]
        observation = env._observation()
        self.assertEqual(observation.dtype, np.float32)
        self.assertEqual(observation.shape, (2, PERCEPTION_SIZE))
        self.assertGreater(observation[0, 5], 0)
        self.assertLess(observation[1, 5], 0)
        np.testing.assert_array_equal(observation[:, 17:],
                                      np.tile([1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1], (2, 1)))

    def test_controller_completes_procedural_routes_and_exposes_terminal_observation(self):
        env = LightweightDriving(16, self.config(goal=50))
        env.seed(100042)
        env.reset()
        results = {}
        for _ in range(160):
            _, _, done, infos = env.step(env.controller_actions())
            for lane in np.flatnonzero(done):
                result = infos[lane]
                self.assertEqual(result["terminal_observation"].shape, (PERCEPTION_SIZE,))
                results.setdefault(lane, result["is_success"])
            if len(results) == env.num_envs:
                break
        self.assertEqual(list(results.values()), [True] * 16)

    def test_timeout_resets_lane_with_sb3_truncation(self):
        env = LightweightDriving(2, self.config(max_steps=10))
        env.reset()
        for _ in range(10):
            observation, _, done, infos = env.step(np.zeros((2, 2), np.float32))
        self.assertTrue(done.all())
        self.assertTrue(all(info["TimeLimit.truncated"] for info in infos))
        self.assertTrue(all(info["episode"]["l"] == 10 for info in infos))
        self.assertTrue((env.steps == 0).all())
        self.assertTrue(env.observation_space.contains(observation[0]))

    def test_simulator_free_ppo_saves_carla_compatible_weights(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        with TemporaryDirectory() as directory, patch("training_session.carla_training_env") as carla:
            config = self.config()
            run = Path(directory)
            stop = Mock(stop=threading.Event())
            result = train_session({**config, "run_dir": directory}, stop, Mock(), None)
            carla.assert_not_called()
            self.assertEqual(result, "completed")
            self.assertEqual(json.loads((run / "run.json").read_text())["environment"], "Lightweight")
            self.assertEqual(json.loads((run / "evaluation.jsonl").read_text())["success"], 1.)
            weights, steps, layers = read_checkpoint(run / "best.zip", PERCEPTION_SIZE)
            self.assertEqual(steps, 128)
            self.assertEqual(layers, config["layers"])
            self.assertEqual(weights["mlp_extractor.policy_net.0.weight"].shape[1], PERCEPTION_SIZE)

    def test_rejects_incompatible_camera_config(self):
        with self.assertRaisesRegex(ValueError, "Oracle"):
            self.config(observation_source="dio54")
        with self.assertRaisesRegex(ValueError, "must divide"):
            self.config(vector_envs=15)

    def test_sac_td3_and_dqn_update_and_transfer_their_checkpoints(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for algorithm in ("SAC", "TD3", "DQN"):
            with self.subTest(algorithm=algorithm), TemporaryDirectory() as directory:
                config = self.config(algorithm=algorithm, vector_envs=4, batch=8, buffer=128, warmup_steps=0)
                run = Path(directory)
                emit = Mock()
                outcome = train_session({**config, "run_dir": directory}, Mock(stop=threading.Event()), emit, None)
                self.assertEqual(outcome, "completed")
                metrics = [entry.kwargs["metrics"] for entry in emit.call_args_list
                           if entry.args == ("training_metrics",)]
                self.assertGreater(metrics[-1]["n_updates"], 0)
                self.assertTrue((run / "evaluation.jsonl").is_file())
                checkpoint = run / "best.zip"
                target = configuration({**config, "backend": "carla", "launch_local": False,
                                        "checkpoint": str(checkpoint)})
                env = LightweightDriving(1, config)
                inference, steps = load_studio_policy(checkpoint, target, env)
                action, _ = inference.predict(env.reset(), deterministic=True)
                self.assertTrue(env.action_space.contains(action[0]))
                self.assertEqual(steps, 128)
                transferred = create_model(target, env)
                for name, value in inference.state_dict().items():
                    torch.testing.assert_close(value, transferred.policy.state_dict()[name])

    def test_actor_anchor_preserves_reference_and_saves_normal_policy_weights(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for algorithm in ("SAC", "TD3"):
            base = self.config(algorithm=algorithm, vector_envs=1, batch=8, buffer=128, warmup_steps=4)
            env = LightweightDriving(1, base)
            with self.subTest(algorithm=algorithm), TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "best.zip"
                write_json(checkpoint.with_name("run.json"), dict(base, schema=2))
                save_checkpoint(create_model(base, env), checkpoint)
                anchor = {f"{algorithm.lower()}_actor_anchor": 32.}
                config = configuration(dict(base, checkpoint=str(checkpoint), **anchor))
                initialized = create_model(config, env)
                before = {key: value.clone() for key, value in initialized.reference_actor.state_dict().items()}
                initialized.learn(total_timesteps=24)
                self.assertGreater(initialized._n_updates, 0)
                self.assertIn("train/actor_anchor_loss", initialized.logger.name_to_value)
                for name, value in before.items():
                    torch.testing.assert_close(value, initialized.reference_actor.state_dict()[name])
                save_checkpoint(initialized, checkpoint)
                _, steps = load_studio_policy(checkpoint, config, env)
                self.assertEqual(steps, 24)

    def test_cli_evaluates_nondefault_checkpoint_without_ppo_training_settings(self):
        layers = [{"units": 16, "activation": "Tanh"}]
        config = self.config(layers=layers, batch=8)
        env = LightweightDriving(1, config)
        with TemporaryDirectory() as directory:
            run = Path(directory)
            checkpoint = run / "custom.zip"
            save_checkpoint(create_model(config, env), checkpoint)
            path = run / "evaluation.json"
            write_json(path, {"backend": "lightweight", "rollout": 64, "batch": 2048, "eval_episodes": 3,
                              "launch_local": False})
            with patch("sys.argv", ["train_cli.py", "evaluate", str(checkpoint), str(path)]), \
                    patch("train_cli.launch", return_value=0) as launch:
                self.assertEqual(main(), 0)
            submitted = launch.call_args.args[0]
            self.assertEqual((submitted["backend"], submitted["layers"]), ("carla", layers))
            self.assertEqual(submitted["eval_episodes"], 3)

    def test_checkpoint_evaluation_keeps_environment_metadata_after_backend_initialization(self):
        config = self.config(batch=8)
        env = LightweightDriving(1, config)
        with TemporaryDirectory() as directory:
            run = Path(directory)
            checkpoint = run / "policy.zip"
            save_checkpoint(create_model(config, env), checkpoint)
            config.update(run_dir=directory, checkpoint=str(checkpoint))

            def initialize_backend(_config, _controls, _emit, _client, folder, _stack, metadata):
                metadata["perception_backend"] = "cpu"
                write_json(folder / "run.json", metadata)
                return env

            with patch("training_session.carla_training_env", side_effect=initialize_backend):
                outcome = evaluate_checkpoint(config, Mock(stop=threading.Event()), Mock(), None)
            self.assertEqual(outcome, "completed")
            metadata = json.loads((run / "run.json").read_text())
            self.assertEqual((metadata["environment"], metadata["operation"], metadata["perception_backend"]),
                             ("CARLA", "evaluation", "cpu"))


if __name__ == "__main__":
    unittest.main()
