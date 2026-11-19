"""Regression tests for checkpoint validation and the Windows Studio UI."""

import io
import json
import tempfile
import tkinter as tk
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from architecture import MAX_LAYERS, checkpoint_metadata
from studio import Studio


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


if __name__ == "__main__":
    unittest.main()
