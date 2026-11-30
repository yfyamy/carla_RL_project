"""Regression tests for checkpoint validation and the Windows Studio UI."""

import io
import json
import tempfile
import threading
import tkinter as tk
import unittest
import zipfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from architecture import MAX_LAYERS, checkpoint_metadata
from carla_env import CarlaEnv
from studio import Studio
from training_session import evaluate, load_studio_policy, make_env, start_worker_server, training_metadata


def space(size):
    return {"_shape": [size], "dtype": "float32",
            "low": "[" + " ".join(["-1."] * size) + "]",
            "high": "[" + " ".join(["1."] * size) + "]"}


class CheckpointTests(unittest.TestCase):
    def test_invalid_metadata_and_missing_weights(self):
        standard = {"observation_space": space(31), "action_space": space(2), "num_timesteps": 64}
        cases = (("timestep count", {"num_timesteps": None}, True),
                 ("action_space", {"action_space": {**space(2), "high": "[2. 2.]"}}, True),
                 ("observation_space", {"observation_space": {**space(31), "dtype": "float64"}}, True),
                 ("missing policy weights", {}, False))
        for message, metadata, has_weights in cases:
            with self.subTest(message=message):
                data = {**standard, **metadata}
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w") as archive:
                    archive.writestr("data", json.dumps(data))
                    if has_weights:
                        archive.writestr("policy.pth", b"placeholder")
                with zipfile.ZipFile(buffer) as archive:
                    with self.assertRaisesRegex(ValueError, message):
                        checkpoint_metadata(archive)

    def test_corrupt_policy_bytes_report_a_checkpoint_error(self):
        from policy import load_policy

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "damaged.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps({"observation_space": space(31), "action_space": space(2)}))
                archive.writestr("policy.pth", b"bad")
            with self.assertRaisesRegex(ValueError, "weights could not be decoded"):
                load_policy(path)

    def test_final_report_preserves_fractional_checkpoints_and_unknown_paper_denominator(self):
        from final_test import format_report

        route = {"route": 1, "x": 0, "y": 0, "yaw": 0, "length": 90, "progress": 89,
                 "goal": True, "reason": "Goal reached", "checkpoints": 5, "reward": 16, "seconds": 15}
        second = {**route, "route": 2, "goal": False, "reason": "Collision", "checkpoints": 2}
        report = format_report("checkpoint.zip", "hash", 16, "0.9.15", [route, second])
        self.assertRegex(report, r"7 reported\s+1/2 \(50\.0%\)")
        self.assertRegex(report, r"4 of 5\s+3\.50 of 5")
        self.assertIn("without the number of test episodes", report)


class FinalTestLifecycleTests(unittest.TestCase):
    def setUp(self):
        import final_test

        self.benchmark = final_test
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = Path(directory.name) / "checkpoint.zip"
        self.checkpoint.write_bytes(b"checkpoint")
        self.report = Path(directory.name) / "report.txt"
        self.client = Mock()
        self.client.get_server_version.return_value = "0.9.15"
        self.client.get_world.return_value.get_actors.return_value.filter.return_value = []
        self.model = Mock()
        self.model.predict.return_value = ([0, 0], None)
        self.events = Mock()

    def test_cancelled_before_start_does_not_load_checkpoint_or_map(self):
        with patch("final_test.load_policy", return_value=(self.model, 64)) as load, \
             patch("final_test.FinalTestEnv") as create:
            with self.assertRaises(InterruptedError):
                self.benchmark.run_final_test(self.client, self.checkpoint, self.report,
                                              lambda: True, self.events)
        load.assert_not_called()
        create.assert_not_called()
        self.client.get_world.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_occupied_world_is_rejected_before_loading_another_map(self):
        self.client.get_world.return_value.get_actors.return_value.filter.return_value = [object()]
        with patch("final_test.load_policy", return_value=(self.model, 64)), \
             patch("final_test.FinalTestEnv", side_effect=AssertionError("attempted map change")) as create:
            with self.assertRaisesRegex(RuntimeError, "without vehicles or pedestrians"):
                self.benchmark.run_final_test(self.client, self.checkpoint, self.report,
                                              lambda: False, self.events)
        create.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_completed_report_survives_cleanup_errors(self):
        env = Mock()
        env.world.get_actors.return_value.filter.return_value = []
        env.world.set_weather.side_effect = [None, RuntimeError("weather RPC lost")]
        env.close.side_effect = RuntimeError("actor RPC lost")
        env.route.length, env.furthest, env.lane_width, env.steps = 90.0, 89.0, 3.5, 120
        env.reset.return_value = (None, {"progress": 0.0})
        env.step.return_value = (None, 0, True, False, {
            "progress": 89.0, "reason": "Goal reached", "lane": 0.0, "is_success": True, "return": 27.0,
        })
        spawn = SimpleNamespace(location=SimpleNamespace(x=1, y=2), rotation=SimpleNamespace(yaw=0))
        with patch("final_test.load_policy", return_value=(self.model, 64)), \
             patch("final_test.FinalTestEnv", return_value=env), \
             patch("final_test.TRIPS", 1), patch("final_test.straight_routes", return_value=[(spawn, [])]):
            self.benchmark.run_final_test(self.client, self.checkpoint, self.report, lambda: False, self.events)
        self.assertIn("1/1 (100.0%)", self.report.read_text(encoding="utf-8"))
        env.close.assert_called_once()
        notifications = [(call.args[0], call.kwargs) for call in self.events.call_args_list]
        self.assertTrue(any(kind == "benchmark_done" for kind, _ in notifications))
        warnings = " ".join(str(event) for _, event in notifications)
        self.assertIn("weather RPC lost", warnings)
        self.assertIn("actor RPC lost", warnings)


class TrainingLifecycleTests(unittest.TestCase):
    def test_worker_readiness_requires_a_carla_snapshot(self):
        config = {"server": "CarlaUE4.exe", "town": "Town01", "port": 2000, "workers": 2,
                  "renderer": "-dx11", "observation_source": "oracle", "visual": True}
        controls = SimpleNamespace(stop=Mock())
        controls.stop.is_set.return_value = False
        process = Mock()
        process.poll.return_value = None
        client = Mock()
        world = Mock()
        world.get_snapshot.side_effect = [SimpleNamespace(frame=0), SimpleNamespace(frame=100)]
        client.get_world.side_effect = [RuntimeError("stream not ready"), world, world]
        with ExitStack() as stack, patch("training_session.socket.socket"), \
                patch("training_session.socket.create_connection"), \
                patch("training_session.subprocess.Popen", return_value=process), \
                patch("training_session.stop_server"), \
                patch("training_session.connect_worker", return_value=client):
            ready = start_worker_server(config, 1, controls, Mock(), stack, Path("."))
        self.assertIs(ready, client)
        self.assertEqual(client.get_world.call_count, 3)
        self.assertEqual(world.get_snapshot.call_count, 2)
        self.assertEqual(controls.stop.wait.call_count, 2)

    def test_monitor_creation_failure_releases_world(self):
        config = {"host": "127.0.0.1", "port": 2000, "visual": True}
        env = Mock()
        with patch("training_session.make_driving_env", return_value=env), \
                patch("training_session.TrainingView"), \
                patch("training_session.Monitor", side_effect=PermissionError("episode log is locked")):
            with self.assertRaisesRegex(PermissionError, "episode log is locked"):
                make_env(config, 0, Path("."), client=Mock())
        env.close.assert_called_once()

    def test_worker_opens_rpc_client_only_after_tcp_is_reachable(self):
        config = {"server": "CarlaUE4.exe", "town": "Town01", "port": 2000, "workers": 2,
                  "renderer": "-dx11", "observation_source": "oracle", "visual": True}
        controls = SimpleNamespace(stop=Mock())
        controls.stop.is_set.return_value = False
        process = Mock()
        process.poll.return_value = None
        client = Mock()
        client.get_world.return_value.get_snapshot.return_value.frame = 100
        with ExitStack() as stack, patch("training_session.socket.socket"), \
                patch("training_session.socket.create_connection", side_effect=[OSError("starting"), nullcontext()]) as tcp, \
                patch("training_session.subprocess.Popen", return_value=process), \
                patch("training_session.stop_server"), patch("training_session.connect_worker") as rpc:
            def create_client(*_):
                self.assertEqual(tcp.call_count, 2)
                return client

            rpc.side_effect = create_client
            self.assertIs(start_worker_server(config, 1, controls, Mock(), stack, Path(".")), client)

    def test_cancelled_evaluation_leaves_current_trips_in_place(self):
        env = Mock(num_envs=1)
        stop = threading.Event()
        stop.set()
        self.assertEqual(evaluate(Mock(), env, {"seed": 42, "eval_episodes": 3},
                                  SimpleNamespace(stop=stop), Mock()), [])
        env.reset.assert_not_called()
        env.env_method.assert_not_called()

    def test_late_sensor_callbacks_cannot_cross_trip_boundaries(self):
        env = CarlaEnv(Mock(), camera=True)
        env._find_trip = Mock(side_effect=((Mock(id=4), Mock()), (Mock(id=5), Mock())))
        env._warmup = Mock()
        env._observe = Mock()
        env.telemetry = Mock(return_value={})
        contact_1, camera_1, contact_2, camera_2 = [Mock(id=index, is_alive=True) for index in range(4)]
        env.world.spawn_actor.side_effect = (contact_1, camera_1, contact_2, camera_2)
        image = SimpleNamespace(frame=10, width=1, height=1, raw_data=b"first")
        impact = SimpleNamespace(normal_impulse=Mock(**{"length.return_value": 25}))
        env.reset()
        first_frame = camera_1.listen.call_args.args[0]
        first_impact = contact_1.listen.call_args.args[0]
        first_frame(image)
        self.assertEqual(env.frame[0], 10)
        env.reset()
        first_frame(image)
        first_impact(impact)
        self.assertIsNone(env.frame)
        self.assertFalse(env.collision.is_set())
        second_frame = camera_2.listen.call_args.args[0]
        second_frame(SimpleNamespace(frame=22, width=1, height=1, raw_data=b"current"))
        second_frame(SimpleNamespace(frame=21, width=1, height=1, raw_data=b"late"))
        self.assertEqual(env.frame, (22, 1, 1, b"current"))
        contact_2.listen.call_args.args[0](impact)
        self.assertTrue(env.collision.is_set())


class TrainingCheckpointTests(unittest.TestCase):
    def test_invalid_run_metadata_is_reported_as_a_checkpoint_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "run.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run.json.*object"):
                training_metadata(path / "best.zip")

    def test_corrupt_training_checkpoint_weights_report_a_readable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("policy.pth", b"")
                archive.writestr("data", '{"num_timesteps": 12}')
            with patch("training_session.create_model"):
                with self.assertRaisesRegex(ValueError, "Checkpoint policy weights"):
                    load_studio_policy(path, {"batch": 2, "rollout": 4}, Mock())

    def test_invalid_training_checkpoint_timestep_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("policy.pth", b"mocked weights")
                archive.writestr("data", '{"num_timesteps": null}')
            with patch("training_session.create_model"), patch("training_session.torch.load", return_value={}):
                with self.assertRaisesRegex(ValueError, "timestep count"):
                    load_studio_policy(path, {"batch": 2, "rollout": 4}, Mock())


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.tk.call("tk", "scaling", 2.75)
        cls.ui = Studio(cls.root)
        cls.root.geometry("1050x740")

    @classmethod
    def tearDownClass(cls):
        cls.ui._finish_close()

    def test_reach_last_layer_at_high_display_scaling(self):
        ui = self.ui
        ui.tabs.select(ui.architecture_tab)
        ui._replace_layers([{"units": 64, "activation": "Tanh"}] * MAX_LAYERS)
        self.root.update()
        canvas = ui.layer_canvas
        self.assertTrue(ui.add_layer.winfo_viewable())
        self.assertLess(canvas.yview()[1], 1.0)
        canvas.yview_moveto(1.0)
        self.root.update_idletasks()
        layer = ui.layer_rows[-1][0]
        self.assertTrue(layer.winfo_viewable())
        self.assertGreaterEqual(layer.winfo_rooty(), canvas.winfo_rooty())
        self.assertLessEqual(layer.winfo_rooty() + layer.winfo_height(),
                             canvas.winfo_rooty() + canvas.winfo_height())

    def test_session_controls_remain_visible_at_high_display_scaling(self):
        ui = self.ui
        for tab, buttons in ((ui.main_tab, (ui.toggle, ui.pause_live)),
                             (ui.monitor_tab, (ui.pause_train, ui.stop_train, ui.watch_button))):
            ui.tabs.select(tab)
            self.root.update()
            for button in buttons:
                self.assertTrue(button.winfo_viewable(), button.cget("text"))
                self.assertGreaterEqual(button.winfo_height(), button.winfo_reqheight())
        self.assertGreaterEqual(ui.chart.winfo_height(), 50)

    def test_renderer_change_restarts_only_the_owned_server(self):
        ui = self.ui
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "CarlaUE4.exe"
            executable.touch()
            fake_server = Mock()
            fake_server.pid = 1234
            fake_server.poll.return_value = None
            ui.server_process, ui.server_port, ui.server_launch = fake_server, 2000, (executable, "-dx12")
            ui.server.set(folder)
            ui.renderer.set("DirectX 11")
            try:
                with patch("studio.socket.create_connection", side_effect=OSError), \
                     patch("studio.subprocess.run") as kill, patch("studio.subprocess.Popen") as start:
                    ui._ensure_server("127.0.0.1", 2000)
                    kill.assert_called_once()
                    self.assertIn("1234", kill.call_args.args[0])
                    self.assertIn("-dx11", start.call_args.args[0])
                    owned = ui.server_process
                with patch("studio.socket.create_connection") as reachable, \
                     patch("studio.subprocess.run") as kill, patch("studio.subprocess.Popen") as start:
                    ui._ensure_server("127.0.0.1", 2004)
                    reachable.assert_called_once()
                    kill.assert_not_called()
                    start.assert_not_called()
                    self.assertIs(ui.server_process, owned)
            finally:
                ui.server_process = ui.server_port = ui.server_launch = None

    def test_reject_oversized_run_length(self):
        self.ui.inputs["steps"].set("9" * 400)
        try:
            with self.assertRaisesRegex(ValueError, "Steps must be between"):
                self.ui._config("train", False)
        finally:
            self.ui.inputs["steps"].set("10000")

    def test_training_sources_and_algorithms_reach_worker_configuration(self):
        ui = self.ui
        ui.tabs.select(ui.training_tab)
        previous_server = ui.server.get()
        ui.server.set(str(Path(__file__).resolve().parents[1] / "WindowsNoEditor"))
        ui.worker_count.set("2")
        ui.visual_training.set(True)
        try:
            for name, source in (("DIO-54 CNN", "dio54"), ("CARLA Oracle", "oracle")):
                ui.observation_source.set(name)
                for algorithm in ("PPO", "TD3", "SAC", "DQN"):
                    ui.algorithm.set(algorithm)
                    ui._training_options_changed()
                    settings = ui._config("train", False)
                    self.assertEqual((settings["observation_source"], settings["algorithm"],
                                      settings["workers"], settings["visual"]), (source, algorithm, 2, True))
            self.root.update_idletasks()
            self.assertGreaterEqual(ui.start_training.winfo_height(), ui.start_training.winfo_reqheight())
        finally:
            ui.algorithm.set("PPO")
            ui.observation_source.set("CARLA Oracle")
            ui.worker_count.set("1")
            ui.visual_training.set(False)
            ui.server.set(previous_server)
            ui._training_options_changed()


if __name__ == "__main__":
    unittest.main()
