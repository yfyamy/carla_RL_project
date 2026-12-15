"""Regression coverage for PPO stopping and machine-readable run controls."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from run_status import RunStatus
from train_cli import configuration, read_status, watch
from training_options import Plateau, stop_settings
from training_session import train_session
from worker import Controls, monitored_training


class StoppingTests(unittest.TestCase):
    def test_patience_waits_for_warmup_and_detects_exact_reward_gain(self):
        plateau = Plateau(stop_settings("plateau", {"min_steps": 100, "patience": 2, "min_improvement": .5}))
        self.assertFalse(plateau.observe(90, (1., 20.))["eligible"])
        self.assertEqual(plateau.observe(100, (.5, 2.))["stale"], 0)
        self.assertEqual(plateau.observe(110, (.5, 2.25))["stale"], 1)
        self.assertEqual(plateau.observe(120, (.5, 2.5))["stale"], 0)
        self.assertEqual(plateau.observe(130, (.75, -10.))["stale"], 0)
        self.assertFalse(plateau.observe(140, (.5, 100.))["triggered"])
        self.assertTrue(plateau.observe(150, (.75, -10.))["triggered"])

    def run_training(self, mode, steps, cancel=False, algorithm="PPO"):
        controls = Mock(stop=threading.Event())
        model = Mock(num_timesteps=0)
        del model.replay_buffer
        del model.exploration_rate
        model.logger.name_to_value = {}

        def learn(total_timesteps, **_):
            model.num_timesteps += total_timesteps

        def evaluation(*_):
            if cancel:
                controls.stop.set()
                return []
            return [dict(success=True, reward=5., reason="Goal reached")]

        model.learn.side_effect = learn
        config = configuration(dict(launch_local=False, observation_source="legacy", steps=steps, algorithm=algorithm,
                                    stop_mode=mode, early_stop={"min_steps": 0, "patience": 2},
                                    rollout=4, batch=4, eval_every=4, eval_episodes=1))
        with TemporaryDirectory() as folder, patch("training_session.make_env"), \
                patch("training_session.ParallelCarlaEnv"), patch("training_session.create_model", return_value=model), \
                patch("training_session.evaluate", side_effect=evaluation), patch("training_session.save_checkpoint") as save:
            run = Path(folder)
            report = RunStatus(run, Mock())
            outcome = train_session({**config, "run_dir": folder}, controls, report, Mock())
            report("finished", state=outcome)
            status = read_status(run)
            checkpoints = [call.args[1].name for call in save.call_args_list]
            return status, checkpoints

    def test_unbounded_run_exceeds_supplied_steps_until_patience_fires(self):
        status, checkpoints = self.run_training("plateau", 4)
        self.assertEqual((status["state"], status["steps"], status["target"]), ("early_stopped", 12, None))
        self.assertEqual(status["early_stop"]["remaining"], 0)
        self.assertEqual(status["best"]["steps"], 4)
        self.assertEqual(checkpoints, ["best.zip", "last.zip"])

    def test_replay_algorithms_run_until_their_evaluation_plateau(self):
        for algorithm in ("SAC", "TD3", "DQN"):
            with self.subTest(algorithm=algorithm):
                status, checkpoints = self.run_training("plateau", None, algorithm=algorithm)
                self.assertEqual((status["state"], status["steps"], status["target"]), ("early_stopped", 12, None))
                self.assertTrue(status["early_stop"]["triggered"])
                self.assertEqual(checkpoints, ["best.zip", "last.zip"])

    def test_bounded_run_and_cancellation_preserve_last_checkpoint(self):
        status, checkpoints = self.run_training("budget_or_plateau", 5)
        self.assertEqual((status["state"], status["steps"], status["target"]), ("completed", 8, 8))
        self.assertEqual(checkpoints, ["best.zip", "last.zip"])
        status, checkpoints = self.run_training("plateau", None, cancel=True)
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["early_stop"]["stale"], 0)
        self.assertNotIn("evaluation", status)
        self.assertEqual(checkpoints, ["last.zip"])

    def test_training_summaries_include_unsampled_episodes_and_flush_on_stop(self):
        controls = Mock(stop=threading.Event())
        model = Mock(num_timesteps=0, spec=["num_timesteps", "logger", "learn"])
        model.logger.name_to_value = {}
        intervals = [[(2., True), (10., False)], [(-3., True)]]

        def learn(total_timesteps, callback, **_):
            model.num_timesteps += total_timesteps
            entries = intervals.pop(0)
            callback.locals = {"infos": [{"episode": {"r": reward, "l": 5}, "is_success": success,
                                         "reason": "Goal reached" if success else "Off road",
                                         "progress": 0., "speed": 0., "lane": 0.}
                                        for reward, success in entries]}
            if not intervals:
                controls.stop.set()
            callback._on_step()

        model.learn.side_effect = learn
        config = configuration({"backend": "lightweight", "vector_envs": 2, "rollout": 4, "batch": 4,
                                "steps": 24, "eval_every": 8, "eval_episodes": 1})
        with TemporaryDirectory() as folder, patch("training_session.create_model", return_value=model), \
                patch("lightweight_env.initialize_actor"), patch("training_session.evaluate", return_value=[]), \
                patch("training_session.save_checkpoint"):
            self.assertEqual(train_session({**config, "run_dir": folder}, controls, Mock(), None), "stopped")
            events = [json.loads(line) for line in (Path(folder) / "training_metrics.jsonl").read_text().splitlines()]
            summaries = [(item["episodes"], item["successes"], item["mean_reward"])
                         for item in events if item["kind"] == "training_summary"]
            self.assertEqual(summaries, [(2, 1, 6.), (3, 2, -3.)])
            self.assertEqual(sum(item["kind"] == "episode" for item in events), 1)


class CommandLineTests(unittest.TestCase):
    def test_configuration_rejects_invalid_batch_and_patience(self):
        with self.assertRaisesRegex(ValueError, "must divide"):
            configuration({"launch_local": False, "rollout": 128, "workers": 2, "batch": 80})
        with self.assertRaisesRegex(ValueError, "patience"):
            configuration({"launch_local": False, "stop_mode": "plateau", "early_stop": {"patience": 0}})

    def test_dead_worker_becomes_a_terminal_failure_for_watchers(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "launch.json").write_text(json.dumps({"state": "starting", "pid": 42}), encoding="utf-8")
            with patch("train_cli.process_active", return_value=False), patch("sys.stdout", new_callable=io.StringIO) as out:
                self.assertEqual(watch(run), 1)
            self.assertEqual(json.loads(out.getvalue())["state"], "failed")

    def test_startup_failure_is_readable_in_status_and_event_stream(self):
        with TemporaryDirectory() as folder, patch("worker.emit"), \
                patch("worker.connect", side_effect=RuntimeError("CARLA unavailable")):
            run = Path(folder)
            with self.assertRaisesRegex(RuntimeError, "CARLA unavailable"):
                monitored_training({"run_dir": folder}, managed=True)
            self.assertEqual(read_status(run)["state"], "failed")
            with patch("sys.stdout", new_callable=io.StringIO) as out:
                self.assertEqual(watch(run), 1)
            events = [json.loads(line) for line in out.getvalue().splitlines()]
            self.assertEqual(events[-2]["kind"], "finished")
            self.assertIn("CARLA unavailable", events[-1]["error"])

    def test_studio_loads_policy_runtime_before_opening_the_stdin_listener(self):
        order = []
        with TemporaryDirectory() as folder, patch("worker.emit"), \
                patch("torch.set_num_threads", side_effect=lambda _: order.append("runtime")), \
                patch("worker.Controls", side_effect=lambda *_, **__: order.append("controls") or Mock()), \
                patch("worker.connect", side_effect=InterruptedError):
            monitored_training({"run_dir": str(Path(folder) / "run")}, managed=False)
        self.assertEqual(order, ["runtime", "controls"])

    def test_stop_file_interrupts_worker_even_without_stdin(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "stop.request"
            controls = Controls(path, listen=False)
            path.touch()
            self.assertTrue(controls.stop.wait(2))

    def test_invalid_control_does_not_interrupt_valid_drive_and_stop_commands(self):
        controls = Controls(listen=False)
        with patch("sys.stdin", io.StringIO('null\n{}\n{"kind":"policy"}\n{"kind":"stop"}\n')):
            controls._listen()
        self.assertEqual(list(controls.pending()), [{"kind": "policy"}])
        self.assertTrue(controls.stop.is_set())

    def test_worker_telemetry_keeps_camera_frames_out_of_machine_logs(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            gui = Mock()
            report = RunStatus(run, gui)
            rows = [{"worker": 1, "speed": 4., "image": "camera frame"}]
            report("workers", phase="Training", rows=rows)
            report("progress", steps=4, target=None)
            self.assertEqual(read_status(run)["workers"]["rows"], [{"worker": 1, "speed": 4.}])
            self.assertNotIn("camera frame", (run / "events.jsonl").read_text(encoding="utf-8"))
            gui.assert_any_call("workers", phase="Training", rows=rows)


if __name__ == "__main__":
    unittest.main()
