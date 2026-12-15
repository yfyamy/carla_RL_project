from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla

from model_final_test import run_model_final_test, run_trial, summarize
from worker import Controls


class FinalModelTests(unittest.TestCase):
    def test_red_trial_requires_twelve_seconds_stopped_before_releasing(self):
        light = Mock(id=7)
        phase = [carla.TrafficLightState.Red]
        light.set_state.side_effect = lambda value: phase.__setitem__(0, value)
        light.get_state.side_effect = lambda: phase[0]
        target = (20., (1, 1), 15., light)
        raw = SimpleNamespace(
            traffic=0, npcs=[], difficulty=SimpleNamespace(settings={"pedestrians": 0}, controllers=[]),
            snapshot=SimpleNamespace(frame=100), collision_frame=None, camera_resyncs=0,
            progress=0., speed=0., max_steps=100, control_delta=.2, route_signals=[target],
            lights=[(light, [])], world=Mock(), _advance=Mock(), _observe=Mock(return_value=[]),
            vehicle=SimpleNamespace(bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(x=2.))),
        )
        env = Mock(unwrapped=raw)
        env.reset.return_value = ([], {})

        def approach(_):
            raw.progress = 20. if phase[0] == carla.TrafficLightState.Green else 15.
            return [], 0., False, False, {"reason": "Driving"}

        env.step.side_effect = approach
        policy = Mock()
        policy.predict.return_value = ([0., 0.], None)
        row = run_trial(env, policy, Controls(listen=False), "Town01", 620101,
                        (None, [SimpleNamespace(id=1)]), target, "red_to_green")
        self.assertEqual(policy.predict.call_count, 61)
        self.assertTrue(row["passed"])
        self.assertEqual(row["outcome"], "Crossed on green")
        self.assertEqual(row["stop_gap_m"], 3.)

    def test_front_crossing_fails_even_without_a_center_line_violation(self):
        light = Mock(id=1)
        light.get_state.return_value = carla.TrafficLightState.Red
        raw = SimpleNamespace(
            traffic=0, npcs=[], difficulty=SimpleNamespace(settings={"pedestrians": 0}, controllers=[]),
            snapshot=SimpleNamespace(frame=100), collision_frame=None, camera_resyncs=0,
            progress=0., route_signals=[(5., (1, 1), 3., light)], max_steps=1,
            vehicle=SimpleNamespace(bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(x=2.))),
        )
        env = Mock(unwrapped=raw)
        env.reset.return_value = ([], {})

        def cross_front(_):
            raw.progress = 4.
            return [], 0., False, True, {"reason": "Time limit", "red_light_violations": 0}

        env.step.side_effect = cross_front
        policy = Mock()
        policy.predict.return_value = ([0., 1.], None)
        row = run_trial(env, policy, Controls(listen=False), "Town02", 620201,
                        (None, [SimpleNamespace(id=1)]), None, "traffic")
        self.assertEqual(row["red_front_crossings"], 1)
        self.assertFalse(row["passed"])

    def test_contacts_during_warmup_are_unscored_and_skip_model_inference(self):
        raw = SimpleNamespace(
            traffic=0, npcs=[], difficulty=SimpleNamespace(settings={"pedestrians": 0}, controllers=[]),
            snapshot=SimpleNamespace(frame=100), collision_frame=98, camera_resyncs=0,
        )
        env = Mock(unwrapped=raw)
        env.reset.return_value = ([], {})
        policy = Mock()
        row = run_trial(env, policy, Controls(listen=False), "Town01", 620101,
                        (None, [SimpleNamespace(id=1)]), None, "traffic")
        self.assertEqual(row["outcome"], "Collision before first policy action")
        self.assertFalse(row["valid"])
        self.assertEqual(row["collision_frame"], 98)
        policy.predict.assert_not_called()

    def test_missing_or_invalid_routes_prevent_a_pass(self):
        traffic = dict(condition="traffic", valid=True, reached_goal=True, outcome="Goal reached")
        signal = dict(condition="red_to_green", valid=True, passed=True, outcome="Crossed on green")
        self.assertEqual(summarize([traffic, signal], 2)["verdict"], "pass")
        self.assertEqual(summarize([traffic, signal], 3)["verdict"], "incomplete")
        self.assertEqual(summarize([traffic, dict(signal, valid=False)], 2)["verdict"], "incomplete")
        self.assertEqual(summarize([dict(traffic, red_front_crossings=1), signal], 2)["verdict"], "fail")

    def test_benchmark_writes_separate_scores_for_both_sources(self):
        def trial(_, policy, controls, town, seed, trip, target, condition):
            return dict(town=town, seed=seed, condition=condition, valid=True, passed=True,
                        reached_goal=condition == "traffic", outcome="Goal reached")

        with TemporaryDirectory() as folder:
            model = Path(folder) / "best.zip"
            model.write_bytes(b"fixture")
            output = Path(folder) / "report.json"
            env = Mock()
            env.unwrapped.inference = None
            with ExitStack() as stack:
                stack.enter_context(patch("model_final_test.benchmark_model", return_value="SAC"))
                stack.enter_context(patch("model_final_test.configuration", side_effect=lambda cfg, **_: cfg))
                start = stack.enter_context(patch("model_final_test.start_worker_server"))
                stack.enter_context(patch("model_final_test.make_driving_env", return_value=env))
                stack.enter_context(patch("model_final_test.load_studio_policy", return_value=(Mock(), 64)))
                stack.enter_context(patch("model_final_test.fixed_trips",
                                          side_effect=lambda env, kind, seeds: [(seeds[0], None, None)]))
                stack.enter_context(patch("model_final_test.run_trial", side_effect=trial))
                start.return_value.get_server_version.return_value = "0.9.15"
                options = dict(perception="both", smoke=True, port=29600, renderer="-dx12",
                               dio_traffic_guard=True, server="CARLA")
                run_model_final_test(model, output, options, Controls(listen=False), Mock())
                run_model_final_test(model, output, dict(options, resume=True), Controls(listen=False), Mock())
            report = json.loads(output.read_text())
            self.assertEqual(report["state"], "completed")
            self.assertEqual((report["algorithm"], report["planned_trials"]), ("SAC", 6))
            self.assertEqual({key: row["verdict"] for key, row in report["summaries"].items()},
                             {"oracle": "pass", "dio54": "pass"})
            self.assertEqual([c.args[0]["dio_traffic_guard"] for c in start.call_args_list],
                             [False, False, True, True])
