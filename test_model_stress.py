from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla

from model_stress_test import ALGORITHMS, FAMILIES, Hazard, cases, clearance, footprint, run_stress_test, trial_count
from worker import Controls


class StressTestTests(unittest.TestCase):
    def test_pilot_and_full_matrix_use_disjoint_seeds(self):
        pilot, full = list(cases(True)), list(cases())
        self.assertEqual((trial_count(True), trial_count(False)), (18, 144))
        self.assertEqual(len({case.seed for case in pilot + full}), 54)
        self.assertEqual({case.town for case in full}, {"Town01", "Town02", "Town05"})
        self.assertTrue(all(case.event in {"hard_brake", "queue", "walker"}
                            for case in full if case.town == "Town02"))
        for family in FAMILIES:
            self.assertEqual(sum(case.family == family for case in pilot), 1)
            self.assertEqual(sum(case.family == family and case.severe for case in full), 4)
            self.assertEqual(sum(case.family == family and not case.severe for case in full), 4)

    def test_clearance_accounts_for_actor_orientation_and_extent(self):
        actor = SimpleNamespace(bounding_box=carla.BoundingBox(
            carla.Location(), carla.Vector3D(x=2., y=1., z=1.)))
        ego = footprint(actor, carla.Transform())
        crosswise = carla.Transform(carla.Location(x=3.5), carla.Rotation(yaw=90.))
        together = carla.Transform(carla.Location(x=2.5), carla.Rotation(yaw=90.))
        self.assertAlmostEqual(clearance(ego, footprint(actor, crosswise)), .5, places=5)
        self.assertLess(clearance(ego, footprint(actor, together)), 0.)

    @patch("model_stress_test.route_transform")
    def test_walker_spawns_above_curb_and_moves_to_grounded_pose(self, transform):
        transform.return_value = carla.Transform(carla.Location(z=.28))
        world = Mock()
        actor = world.try_spawn_actor.return_value
        actor.bounding_box = carla.BoundingBox(carla.Location(z=.2), carla.Vector3D(z=.8))
        hazard = object.__new__(Hazard)
        hazard.raw = SimpleNamespace(world=world, route=None)
        hazard.actors, hazard.poses, hazard.cleanup = {}, {}, Mock()
        hazard.place("crossing", "walker", 42.)
        self.assertAlmostEqual(world.try_spawn_actor.call_args.args[1].location.z, 1.68, places=4)
        self.assertAlmostEqual(actor.set_transform.call_args.args[0].location.z, .67, places=4)
        actor.set_simulate_physics.assert_called_once_with(False)

    @patch("model_stress_test.run_trial")
    @patch("model_stress_test.trip_options", return_value=[((None, [SimpleNamespace(id=1)]), None)])
    @patch("model_stress_test.load_studio_policy", return_value=(Mock(), 1))
    @patch("model_stress_test.make_driving_env")
    @patch("model_stress_test.start_worker_server")
    @patch("model_stress_test.configuration", return_value={})
    @patch("model_stress_test.training_checkpoint_layers", return_value=[])
    def test_all_models_get_dio_and_failed_reference_is_unscored(
            self, layers, configuration, server, make_env, load, trip, trial):
        make_env.return_value.unwrapped.inference.backend = "directml"
        server.return_value.get_server_version.return_value = "fixture"
        template = dict(valid=True, outcome="Goal reached", goal=True, safety_pass=True, collision=False,
                        red_crossings=0, off_road=False, unsafe_gaps=[], cleared_at_s=9.)

        def drive(env, policy, controls, case, trip, target, artifacts=None):
            if case.family == FAMILIES[0] and policy is None:
                return {**template, "goal": False, "safety_pass": False, "outcome": "Collision"}
            return template

        trial.side_effect = drive
        with TemporaryDirectory() as directory, patch("model_stress_test.benchmark_model", side_effect=ALGORITHMS):
            root = Path(directory)
            checkpoints = {}
            for algorithm in ALGORITHMS:
                path = root / f"{algorithm}.zip"
                path.write_bytes(algorithm.encode())
                checkpoints[algorithm] = str(path)
            report = run_stress_test(dict(report=root / "report.json", checkpoints=checkpoints, pilot=True,
                                          port=30000, server="dummy", renderer="-dx12"),
                                     Controls(listen=False), Mock())
        self.assertEqual(report["state"], "incomplete")
        self.assertEqual(report["perception"], "dio54")
        self.assertTrue(configuration.call_args.args[0]["dio_traffic_guard"])
        self.assertEqual(configuration.call_args.args[0]["observation_source"], "dio54")
        self.assertEqual(trial.call_count, 6 + 5 * 3)
        self.assertEqual(len(report["results"]), 18)
        self.assertTrue(all(row["invalid"] == 1 and row["safe"] == 5 for row in report["summaries"].values()))


if __name__ == "__main__":
    unittest.main()
