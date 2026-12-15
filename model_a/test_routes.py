"""Offline regression checks for model_a.routes; no CARLA server is launched."""
import json
from pathlib import Path
import sys
import unittest

import carla

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "RL_project"))

from model_a.routes import (
    DEV_TRIAL_VARIANTS,
    GEOMETRIES,
    build_catalog,
    check_availability,
    load_opendrive_map,
    materialize_fixed_trip,
    materialize_route,
)


class OfflineRouteCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project_root = Path(__file__).resolve().parents[1]
        xodr = project_root / "WindowsNoEditor" / "CarlaUE4" / "Content" / "Carla" / "Maps" / "OpenDrive" / "Town04_Opt.xodr"
        if not xodr.is_file():
            raise unittest.SkipTest("Town04_Opt OpenDRIVE file is not installed")
        cls.road_map = load_opendrive_map(xodr, "Town04_Opt")
        cls.catalog = build_catalog(cls.road_map)

    def test_coverage_and_road_disjoint_splits(self):
        report = check_availability(self.catalog)
        self.assertEqual("PASS", report["status"], report["issues"])
        self.assertGreaterEqual(report["distinct_station_counts"]["dev"]["straight"], 8)
        self.assertGreaterEqual(report["dev_straight_trial_count"], 24)
        for split in ("train", "dev", "test"):
            self.assertTrue(all(self.catalog[split][geometry] for geometry in GEOMETRIES))
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
            left_roads = {road for group in self.catalog[left].values() for route in group for road in route.road_ids}
            right_roads = {road for group in self.catalog[right].values() for route in group for road in route.road_ids}
            self.assertFalse(left_roads & right_roads)
        self.assertEqual(set(self.catalog.all_waypoint_road_ids), set(self.catalog.road_id_to_split))

    def test_entrypoint_default_goal_has_eight_stations_in_every_split(self):
        catalog = build_catalog(self.road_map, goal_distance_m=44.0)
        report = check_availability(catalog)
        self.assertEqual("PASS", report["status"], report["issues"])
        for split in ("train", "dev", "test"):
            for geometry in GEOMETRIES:
                self.assertGreaterEqual(report["distinct_station_counts"][split][geometry], 8)
                self.assertTrue(all(route.length_m + 1e-5 >= 44.0 for route in catalog[split][geometry]))

    def test_geometry_labels_are_signed_and_junction_free(self):
        straight = carla.Transform(carla.Location(), carla.Rotation(yaw=0.0))
        right = straight.get_right_vector()
        turning_right = carla.Transform(carla.Location(), carla.Rotation(yaw=10.0)).get_forward_vector()
        self.assertGreater(turning_right.x * right.x + turning_right.y * right.y, 0.0)
        for route in self.catalog["dev"]["left"]:
            self.assertLess(route.heading_delta_deg, 0.0)
        for route in self.catalog["dev"]["right"]:
            self.assertGreater(route.heading_delta_deg, 0.0)
        for split in self.catalog:
            for geometry in GEOMETRIES:
                for route in self.catalog[split][geometry]:
                    self.assertEqual(1, len(route.road_ids))
                    self.assertTrue(all(not waypoint.is_junction for waypoint in route.waypoints))
                    self.assertGreaterEqual(route.length_m, route.goal_distance_m)
                    json.dumps(route.metadata())
        json.dumps(self.catalog.metadata())

    def test_dev_conditions_materialize_for_environment_route(self):
        route = self.catalog["dev"]["straight"][0]
        variant = DEV_TRIAL_VARIANTS[0]
        start = materialize_route(
            route,
            lateral_offset_m=variant["lateral_offset_m"],
            yaw_offset_deg=variant["yaw_offset_deg"],
        )
        self.assertIs(start.route, route)
        self.assertAlmostEqual(variant["lateral_offset_m"], start.offset, places=3)
        self.assertAlmostEqual(variant["yaw_offset_deg"], start.yaw, places=3)
        spawn, waypoints = materialize_fixed_trip(
            route,
            lateral_offset_m=variant["lateral_offset_m"],
            yaw_offset_deg=variant["yaw_offset_deg"],
            goal_distance_m=route.goal_distance_m,
        )
        base = route.waypoints[0].transform
        right = base.get_right_vector()
        displacement = spawn.location - base.location
        actual_offset = displacement.x * right.x + displacement.y * right.y + displacement.z * right.z
        self.assertAlmostEqual(variant["lateral_offset_m"], actual_offset, places=3)
        yaw_delta = (spawn.rotation.yaw - base.rotation.yaw + 180.0) % 360.0 - 180.0
        self.assertAlmostEqual(variant["yaw_offset_deg"], yaw_delta, places=3)
        self.assertGreaterEqual(len(waypoints), 2)
        from carla_env import Route as EnvironmentRoute
        self.assertGreater(EnvironmentRoute(waypoints).length, 0.0)
        self.assertIsInstance(spawn, carla.Transform)

    def test_catalog_is_deterministic(self):
        repeated = build_catalog(self.road_map)
        ids = lambda catalog: {
            split: {geometry: [route.id for route in catalog[split][geometry]] for geometry in GEOMETRIES}
            for split in ("train", "dev", "test")
        }
        self.assertEqual(ids(self.catalog), ids(repeated))
        self.assertEqual(self.catalog.metadata(), repeated.metadata())


if __name__ == "__main__":
    unittest.main()




