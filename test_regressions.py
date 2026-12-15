"""Regression tests for checkpoint validation and the Windows Studio UI."""

import io
import json
import subprocess
import tempfile
import threading
import tkinter as tk
import unittest
import zipfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import Mock, patch

from architecture import MAX_LAYERS, checkpoint_metadata
from carla_env import CarlaEnv
from export_team_model import REPLAY_FIELDS, export_model
from server_launch import launch_server
from studio import Studio
from training_session import evaluate, load_studio_policy, make_env, start_worker_server, training_metadata
from workspace_ui import Workspace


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


class TeamExportTests(unittest.TestCase):
    def test_export_keeps_replay_fields_and_the_exact_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "experiment_001"
            run.mkdir()
            metadata = {key: None for key in REPLAY_FIELDS}
            metadata.update(schema=2, algorithm="PPO", observation_source="dio54", seed=42,
                            server="private-host-path", run_dir="private-run-path", checkpoint="private-checkpoint")
            (run / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
            with zipfile.ZipFile(run / "best.zip", "w") as archive:
                archive.writestr("data", '{"num_timesteps": 16}')
                archive.writestr("policy.pth", b"mocked weights")
            (run / "evaluation.jsonl").write_text('{"steps":16,"success":1,"reward":6}\n'
                                                  '{"steps":32,"success":0,"reward":1}\n', encoding="utf-8")
            output = export_model(run, "Teammate", "best", root / "models")
            self.assertEqual(output, root / "models" / "teammate" / run.name)
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["evaluation"]["steps"], 16)
            replay = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(replay["seed"], 42)
            self.assertTrue({"server", "run_dir", "checkpoint"}.isdisjoint(replay))
            self.assertEqual((output / "model.zip").read_bytes(), (run / "best.zip").read_bytes())
            with self.assertRaises(FileExistsError):
                export_model(run, "Teammate", "best", root / "models")


class TrainingLifecycleTests(unittest.TestCase):
    def test_server_uses_unattended_offscreen_startup(self):
        with patch("server_launch.subprocess.Popen") as start:
            launch_server(["CarlaUE4.exe"])
        arguments = start.call_args.args[0]
        self.assertIn("-unattended", arguments)
        self.assertIn("-RenderOffScreen", arguments)
        self.assertNotIn("-nullrhi", arguments)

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
        impact = SimpleNamespace(frame=23, normal_impulse=Mock(**{"length.return_value": 25}))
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
        self.assertIsNone(env.collision_frame)
        second_frame = camera_2.listen.call_args.args[0]
        second_frame(SimpleNamespace(frame=22, width=1, height=1, raw_data=b"current"))
        second_frame(SimpleNamespace(frame=21, width=1, height=1, raw_data=b"late"))
        self.assertEqual(env.frame, (22, 1, 1, b"current"))
        contact_2.listen.call_args.args[0](impact)
        self.assertTrue(env.collision.is_set())
        self.assertEqual(env.collision_frame, 23)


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
        cls.root.update_idletasks()
        cls.ui._finish_close()

    def test_opening_another_window_releases_manual_driving_keys(self):
        ui = self.ui
        dialog = tk.Toplevel(self.root)
        entry = ttk.Entry(dialog)
        entry.pack()
        try:
            with patch.object(ui, "mode", "live"), patch.object(ui, "keys", {"w", "left"}), \
                 patch.object(ui.root, "focus_displayof", return_value=entry), patch.object(ui, "_send") as send:
                ui._release_focus(None)
                self.assertEqual(ui.keys, set())
                send.assert_called_once_with("keys", keys=[])
        finally:
            dialog.destroy()

    def test_moving_focus_within_studio_keeps_manual_driving_keys(self):
        ui = self.ui
        with patch.object(ui, "mode", "live"), patch.object(ui, "keys", {"w"}), \
             patch.object(ui.root, "focus_displayof", return_value=ui.video), patch.object(ui, "_send") as send:
            ui._release_focus(None)
            self.assertEqual(ui.keys, {"w"})
            send.assert_not_called()

    def test_worker_exit_while_closing_does_not_schedule_another_poll(self):
        ui = self.ui
        with patch.object(ui, "closing", True), patch.object(ui, "mode", "live"), \
             patch.object(ui, "_finish_close") as finish_close, patch.object(ui.root, "after") as after:
            ui.incoming.put({"kind": "exit", "code": 0})
            ui._poll()
            finish_close.assert_called_once()
            after.assert_not_called()

    def test_failed_taskkill_falls_back_to_the_owned_server_handle(self):
        ui = self.ui
        server = Mock(pid=1234)
        server.poll.return_value = None

        def wait_for_termination(timeout):
            server.terminate.assert_called_once_with()
            return 0

        server.wait.side_effect = wait_for_termination
        with patch.object(ui, "server_process", server), patch.object(ui, "server_port", 29060), \
             patch("studio.subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
            ui._stop_owned_server()
            self.assertIsNone(ui.server_process)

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
                             (ui.training_tab, (ui.start_training,)),
                             (ui.monitor_tab, (ui.pause_train, ui.stop_train, ui.watch_button))):
            ui.tabs.select(tab)
            self.root.update()
            for button in buttons:
                self.assertTrue(button.winfo_viewable(), button.cget("text"))
                self.assertGreaterEqual(button.winfo_height(), button.winfo_reqheight())
        self.assertGreaterEqual(ui.chart.winfo_height(), 50)

    def test_training_overview_scrolls_to_full_run_reward_and_both_success_series(self):
        ui = self.ui
        ui.tabs.select(ui.monitor_tab)
        ui.training_details.select(ui.training_overview)
        try:
            ui._handle({"kind": "training_summary", "steps": 128, "episodes": 4, "successes": 3, "mean_reward": 10.})
            ui._handle({"kind": "evaluation", "steps": 256, "success": .5, "reward": 5.})
            self.root.update()
            ui._paint_chart()
            self.assertEqual(ui.reward_history[-1], (128, 10.))
            self.assertEqual(ui.training_success_history[-1], (128, .75))
            self.assertEqual(ui.evaluation_success_history[-1], (256, .5))
            viewport = ui.training_scroll
            self.assertLess(viewport.yview()[1], 1.)
            viewport.yview_moveto(1)
            self.root.update()
            self.assertLess(ui.reward_chart.winfo_rooty(), ui.success_chart.winfo_rooty())
            self.assertLessEqual(ui.success_chart.winfo_rooty() + ui.success_chart.winfo_height(),
                                 viewport.winfo_rooty() + viewport.winfo_height())
        finally:
            ui.reward_history.clear()
            ui.training_success_history.clear()
            ui.evaluation_success_history.clear()
            ui.training_scroll.yview_moveto(0)

    def test_focusing_lower_training_field_scrolls_it_into_view(self):
        ui = self.ui
        ui.tabs.select(ui.training_tab)
        self.root.update()
        field = ui.training_entries["clip"]
        canvas = field.master.master.master.master.master
        self.assertIsInstance(canvas, tk.Canvas)
        canvas.yview_moveto(0)
        self.root.update()
        field.event_generate("<FocusIn>")
        self.root.update()
        self.assertGreaterEqual(field.winfo_rooty(), canvas.winfo_rooty())
        self.assertLessEqual(field.winfo_rooty() + field.winfo_height(),
                             canvas.winfo_rooty() + canvas.winfo_height())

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

    def test_code_integrity_exit_surfaces_server_failure_and_stops_waiting(self):
        ui = self.ui
        server = Mock()
        server.poll.return_value = -1058471934
        worker = Mock()
        with patch.object(ui, "_stop") as stop, patch.object(ui, "_stop_owned_server") as clear, \
                patch.object(ui.root, "after") as watchdog:
            for monitored in (None, server):
                with self.subTest(monitored=bool(monitored)):
                    ui.worker, ui.server_process, ui.session_server, ui.server_port = worker, server, monitored, 2000
                    ui.stopping, ui.failure = False, None
                    try:
                        ui._check_owned_server()
                        if monitored is None:
                            stop.assert_not_called()
                            self.assertIsNone(ui.failure)
                        else:
                            stop.assert_called_once()
                            clear.assert_called_once()
                            self.assertEqual(watchdog.call_args.args[0], 12000)
                            self.assertIn("Windows App Control", ui.failure)
                            self.assertIn("0xC0E90002", ui.failure)
                            ui._handle({"kind": "status", "text": "Stopped"})
                            self.assertEqual(ui.status.get(), ui.failure)
                    finally:
                        ui.worker = ui.server_process = ui.session_server = ui.server_port = ui.failure = None


    def test_reject_oversized_run_length(self):
        self.ui.inputs["steps"].set("9" * 400)
        try:
            with self.assertRaisesRegex(ValueError, "Steps must be between"):
                self.ui._config("train", False)
        finally:
            self.ui.inputs["steps"].set("10000")

    def test_ppo_early_stop_only_has_no_step_budget_in_setup_or_monitor(self):
        ui = self.ui
        previous_steps = ui.inputs["steps"].get()
        try:
            ui.stopping_mode.set("Early stop only")
            ui.inputs["steps"].set("")
            ui._training_options_changed()
            config = ui._config("train", False)
            self.assertEqual(config["stop_mode"], "plateau")
            self.assertIsNone(config["steps"])
            self.assertEqual(str(ui.training_entries["steps"]["state"]), "disabled")
            ui._handle({"kind": "progress", "steps": 8192, "target": None})
            self.assertEqual(ui.metrics["steps"].get(), "8,192")
            ui._handle({"kind": "early_stop", "eligible": True, "stale": 2, "patience": 5})
            self.assertIn("2 / 5", ui.stopping_progress.get())
        finally:
            ui.stopping_mode.set("Step budget")
            ui.inputs["steps"].set(previous_steps)
            ui._training_options_changed()

    def test_lightweight_preset_uses_vector_environments_without_carla_connection(self):
        ui = self.ui
        inputs = {key: value.get() for key, value in ui.inputs.items()}
        early_stop = {key: value.get() for key, value in ui.early_stop_inputs.items()}
        port, mode = ui.port.get(), ui.stopping_mode.get()
        try:
            ui.training_backend.set("Lightweight pretraining")
            ui.port.set("")
            ui._use_pretraining_preset()
            config = ui._config("train", False)
            self.assertEqual((config["backend"], config["workers"], config["vector_envs"]), ("lightweight", 1, 512))
            self.assertEqual((config["batch"], config["epochs"]), (2048, 3))
            self.assertFalse(config["visual"])
            self.assertEqual(str(ui.traffic_entry["state"]), "disabled")
        finally:
            ui.training_backend.set("CARLA")
            ui.port.set(port)
            ui.stopping_mode.set(mode)
            for key, value in inputs.items():
                ui.inputs[key].set(value)
            for key, value in early_stop.items():
                ui.early_stop_inputs[key].set(value)
            ui._training_options_changed()

    def test_switching_to_carla_restores_its_training_settings_after_pretraining_preset(self):
        root = tk.Toplevel(self.root)
        ui = Studio(root)
        try:
            ui.observation_source.set("CARLA Oracle")
            ui.inputs["rollout"].set("256")
            ui.inputs["batch"].set("128")
            ui.training_backend.set("Lightweight pretraining")
            ui._training_options_changed()
            ui._use_pretraining_preset()
            ui.training_backend.set("CARLA")
            ui._training_options_changed()
            config = ui._config("train", False)
            self.assertEqual((config["rollout"], config["batch"]), (256, 128))
            ui.training_backend.set("Lightweight pretraining")
            ui._training_options_changed()
            config = ui._config("train", False)
            self.assertEqual((config["rollout"], config["batch"]), (64, 2048))
        finally:
            root.destroy()

    def test_lightweight_setup_keeps_each_off_policy_algorithm_selectable(self):
        root = tk.Toplevel(self.root)
        ui = Studio(root)
        try:
            ui.training_backend.set("Lightweight pretraining")
            ui._training_options_changed()
            for algorithm in ("SAC", "TD3", "DQN"):
                with self.subTest(algorithm=algorithm):
                    ui.algorithm.set(algorithm)
                    ui._use_pretraining_preset()
                    settings = ui._config("train", False)
                    self.assertEqual(str(ui.experiment_selects[0]["state"]), "readonly")
                    self.assertEqual((settings["algorithm"], settings["vector_envs"], settings["stop_mode"]),
                                     (algorithm, 8, "budget"))
        finally:
            root.destroy()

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


class WorkspaceTests(unittest.TestCase):
    def test_reentering_a_tab_retries_a_failed_import(self):
        window = tk.Tk()
        with patch("workspace_ui.PANELS", (("Research", "temporary_monitor", "Monitor"),)):
            workspace = Workspace(window)
        self.addCleanup(workspace.close)
        tab, = workspace.pages
        factory = Mock(return_value=Mock(name="controller"))
        with patch("workspace_ui.import_module",
                   side_effect=[ImportError("dependency temporarily unavailable"), SimpleNamespace(Monitor=factory)]):
            window.update()
            workspace.notebook.select(tab)
            window.update()
            factory.assert_not_called()
            workspace.notebook.select(workspace.studio_tab)
            window.update()
            workspace.notebook.select(tab)
            window.update()
        factory.assert_called_once()
        self.assertIs(workspace.controllers[tab], factory.return_value)
        page = workspace.pages[tab][0]
        self.assertFalse(any(isinstance(child, ttk.Label) for child in page.winfo_children()))


class UrbanMonitorTests(unittest.TestCase):
    def test_invalid_saved_run_metadata_is_reported_without_switching_runs(self):
        from model_d_urban import monitor

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "saved"
            run.mkdir()
            for record in ([], {"job": {"stage": "fit"}}, {"job": "fit"}):
                with self.subTest(record=record):
                    (run / "monitor_run.json").write_text(json.dumps(record), encoding="utf-8")
                    ui = SimpleNamespace(process=object(), _active=Mock(return_value=False), _attach_run=Mock())
                    original_process = ui.process
                    with patch.object(monitor, "URBAN", root), \
                         patch.object(monitor.filedialog, "askdirectory", return_value=str(run)), \
                         patch.object(monitor.messagebox, "showerror") as error:
                        monitor.UrbanMonitor._open_run(ui)
                    error.assert_called_once()
                    ui._attach_run.assert_not_called()
                    self.assertIs(ui.process, original_process)


if __name__ == "__main__":
    unittest.main()
