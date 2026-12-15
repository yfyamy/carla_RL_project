"""Regression checks for run-specific CARLA difficulty settings."""

import unittest
from unittest.mock import Mock, call, patch

import carla
import numpy as np

from carla_difficulty import DrivingDifficulty
from carla_env import CarlaEnv
from dio_traffic_guard import DioTrafficGuard
from train_cli import configuration
from training_options import DEFAULT_DIFFICULTY, DIFFICULTY_PRESETS, difficulty_settings, difficulty_summary
from training_perception import PerceptionEnv
from training_session import make_driving_env, reconnect_after_map_load


class DifficultyTests(unittest.TestCase):
    def test_presets_resolve_and_legacy_configs_keep_their_defaults(self):
        self.assertEqual(configuration({"launch_local": False})["difficulty"], DEFAULT_DIFFICULTY)
        for name, (vehicles, settings) in DIFFICULTY_PRESETS.items():
            config = configuration({"launch_local": False, "traffic": vehicles, "difficulty": settings})
            self.assertEqual(difficulty_summary(config["traffic"], config["difficulty"]), name)
        with self.assertRaisesRegex(ValueError, "CARLA Oracle or DIO-54"):
            configuration({"backend": "lightweight", "difficulty": {"pedestrians": 1}})
        with self.assertRaisesRegex(ValueError, "Pedestrians must be an integer"):
            difficulty_settings({"pedestrians": -1})

    def test_fast_oracle_ticks_are_for_headless_oracle_without_dynamic_actors(self):
        base = {"launch_local": False, "fast_oracle": True}
        self.assertTrue(configuration(base)["fast_oracle"])
        for scenario in ({"visual": True}, {"traffic": 1}, {"observation_source": "dio54"},
                         {"difficulty": {"pedestrians": 1}}, {"backend": "lightweight"}):
            with self.subTest(scenario=scenario), self.assertRaisesRegex(ValueError, "Fast Oracle ticks"):
                configuration({**base, **scenario})

    def test_world_weather_and_signal_state_are_restored(self):
        world, light = Mock(), Mock()
        original = world.get_weather.return_value
        light.get_state.return_value = carla.TrafficLightState.Red
        light.is_frozen.return_value = False
        scenario = DrivingDifficulty(Mock(), world, difficulty_settings({"weather": "rain", "traffic_lights": "off"}))
        scenario.apply([light])
        self.assertGreater(world.set_weather.call_args.args[0].precipitation, 0)
        light.set_state.assert_called_once_with(carla.TrafficLightState.Off)
        scenario.close()
        self.assertEqual(world.freeze_all_traffic_lights.call_args_list, [call(True), call(False)])
        self.assertEqual(light.set_state.call_args_list, [call(carla.TrafficLightState.Off), call(carla.TrafficLightState.Red)])
        world.set_weather.assert_called_with(original)

    def test_walkers_use_configured_crossing_and_owned_controllers_are_removed(self):
        world, client = Mock(), Mock()
        walker, controller, blueprint = Mock(id=12), Mock(id=13), Mock(id="walker.pedestrian.0001")
        world.get_blueprint_library.return_value.filter.return_value = [blueprint]
        world.get_random_location_from_navigation.side_effect = [carla.Location(x=1), carla.Location(x=3)]
        world.try_spawn_actor.side_effect = [walker, controller]
        scenario = DrivingDifficulty(client, world, difficulty_settings({"pedestrians": 1, "pedestrian_crossing": 25}))
        scenario.spawn_pedestrians(np.random.default_rng(42), np.array([[0., 0.], [5., 0.]]), lambda: False)
        world.set_pedestrians_cross_factor.assert_called_once_with(.25)
        controller.start.assert_called_once()
        scenario.remove_pedestrians()
        controller.stop.assert_called_once()
        self.assertEqual(len(client.apply_batch_sync.call_args.args[0]), 2)
        self.assertEqual(scenario.controllers, [])
        self.assertEqual(scenario.pedestrians, [])

    def test_town_change_reconnects_before_starting_pedestrian_navigation(self):
        config = configuration({"launch_local": False, "town": "Town01", "difficulty": {"pedestrians": 4}})
        original, fresh = Mock(), Mock()
        original.get_world.return_value.get_map.return_value.name = "/Game/Carla/Maps/Town10HD_Opt"
        with patch("training_session.connect_worker", return_value=fresh) as reconnect, \
                patch("training_perception.PerceptionEnv") as environment:
            make_driving_env(original, config, 2000, camera=False)
        original.load_world.assert_called_once_with("Town01")
        reconnect.assert_called_once_with("127.0.0.1", 2000)
        self.assertIs(environment.call_args.args[0], fresh)

    def test_map_reload_reconnect_primes_a_stalled_stream_and_restores_settings(self):
        world, first, fresh = Mock(), Mock(), Mock()
        original, bootstrap = Mock(), Mock()
        world.get_settings.side_effect = [original, bootstrap]
        first.get_world.side_effect = RuntimeError("time-out while waiting for the simulator")
        with patch("training_session.connect_worker", side_effect=[first, fresh]):
            self.assertIs(reconnect_after_map_load(world, "127.0.0.1", 2000), fresh)
        self.assertTrue(bootstrap.synchronous_mode)
        self.assertEqual(world.apply_settings.call_args_list, [call(bootstrap), call(original)])
        fresh.get_world.return_value.tick.assert_called_once_with(10)

    def test_traffic_manager_keeps_its_fleet_across_episode_spawns(self):
        env = PerceptionEnv.__new__(PerceptionEnv)
        env.traffic, env.traffic_port = 1, 8010
        env.traffic_blueprint_ids = None
        env.traffic_manager = None
        env.client, env.world, env.map, env.difficulty = Mock(), Mock(), Mock(), Mock()
        env.np_random = np.random.default_rng(42)
        env.npcs = []
        env.map.get_spawn_points.return_value = [carla.Transform()]
        blueprint = Mock(id="vehicle.tesla.model3")
        unstable = Mock(id="vehicle.mini.cooper_s_2021")
        unstable.get_attribute.return_value = 4
        blueprint.get_attribute.return_value = 4
        env.world.get_blueprint_library.return_value.filter.return_value = [unstable, blueprint]
        env._spawn_traffic()
        env._spawn_traffic()
        env.traffic_manager.set_random_device_seed.assert_called_once()
        self.assertEqual(env.world.try_spawn_actor.call_count, 1)
        self.assertIs(env.world.try_spawn_actor.call_args.args[0], blueprint)

    def test_red_signal_crossing_penalizes_reward_only_once(self):
        env = PerceptionEnv.__new__(PerceptionEnv)
        env.progress = 0.
        env.total_reward = 0.
        env.steering_limit = 1.
        env.traffic_guard = None
        env.red_light_violations = 0
        env.crossed_signals = set()
        env.difficulty = Mock(settings={"red_light_penalty": 20.})
        light = Mock(id=12)
        light.get_state.return_value = carla.TrafficLightState.Red
        env.route_signals = [(4., None, None, light)]

        def travel(instance, _):
            instance.progress = 5.
            instance.total_reward += 2.
            return None, 2., False, False, {"return": instance.total_reward}

        with patch.object(CarlaEnv, "step", autospec=True, side_effect=travel):
            first = env.step((0, 1))
            env.progress = 3.
            second = env.step((0, 1))
        self.assertEqual((first[1], first[-1]["return"], first[-1]["red_light_violations"]), (-18., -18., 1))
        self.assertEqual((second[1], second[-1]["return"], second[-1]["red_light_violations"]), (2., -16., 1))

    def test_idle_clock_exemption_requires_a_stop_before_a_red_light(self):
        env = PerceptionEnv.__new__(PerceptionEnv)
        env.traffic_guard = None
        env.vehicle = Mock(bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(x=2.)))
        light = Mock()
        env.route_signals = [(20., None, None, light)]
        for progress, speed, perceived, state, expected in (
            (15., .1, "red", carla.TrafficLightState.Red, True),
            (15., .5, "red", carla.TrafficLightState.Red, False),
            (15., .1, "red", carla.TrafficLightState.Green, False),
            (15., .1, "green", carla.TrafficLightState.Red, False),
            (19., .1, "red", carla.TrafficLightState.Red, False),
            (1., .1, "red", carla.TrafficLightState.Red, False),
        ):
            with self.subTest(progress=progress, speed=speed, perceived=perceived, state=state):
                env.progress, env.speed, env.perception = progress, speed, {"signal": perceived}
                light.get_state.return_value = state
                self.assertEqual(env._waiting_at_red(), expected)

    def test_missing_camera_frame_brakes_and_realigns_once(self):
        env = PerceptionEnv.__new__(PerceptionEnv)
        env.samples, env.vehicle, env.world = Mock(), Mock(), Mock()
        env.camera_resyncs = 0
        queues = env.samples.queues
        env.samples.next_bundle.side_effect = RuntimeError("rgb did not deliver scheduled camera frame 42")
        with patch("training_perception.Samples") as replacement:
            self.assertIs(env._next_camera_bundle(), replacement.return_value.next_bundle.return_value)
        replacement.assert_called_once_with(env.world, queues, {})
        self.assertEqual(env.vehicle.apply_control.call_args.args[0].brake, 1.)
        self.assertEqual(env.camera_resyncs, 1)
        env.samples.next_bundle.side_effect = RuntimeError("World snapshot and simulator tick disagree")
        with self.assertRaisesRegex(RuntimeError, "tick disagree"):
            env._next_camera_bundle()

    def test_mapped_signal_without_visible_heads_returns_no_crop(self):
        from test_crops import projection_windows

        nav = {"road_id": 4, "lane_id": -1, "stop_s_m": 30.}
        signal_map = Mock(signals=[{"signal_id": "A7", "stops": [{"road_id": 4, "lane_id": -1, "s_m": 30.}]}])
        signal_map.project.return_value = ([], [], [], [])
        self.assertIsNone(projection_windows(signal_map, nav, np.eye(4), (768, 1280, 3)))

    def test_dio_traffic_guard_holds_brake_through_a_brief_clear_reading(self):
        guard = DioTrafficGuard()
        perception = {"hazard": "blocked", "pedestrian": "outside"}
        self.assertEqual(guard.limit_acceleration(.7, 0., 3., perception, True), -.8)
        perception["hazard"] = "clear"
        for _ in range(3):
            self.assertEqual(guard.limit_acceleration(.7, 0., 3., perception, True), -.45)
        self.assertGreater(guard.limit_acceleration(.7, 0., 3., perception, True), 0.)
        self.assertLess(guard.limit_acceleration(.7, 0., 5., perception, True), 0.)
        self.assertEqual(guard.limit_acceleration(-.9, 0., 3., perception, True), -.9)

    def test_dio_traffic_guard_stops_short_of_red_and_releases_on_green(self):
        guard = DioTrafficGuard()
        perception = {"hazard": "clear", "pedestrian": "outside", "signal": "red", "signal_id": 42}
        self.assertLess(guard.limit_acceleration(.8, 0., 5., perception, False, 8.), 0.)
        self.assertLessEqual(guard.limit_acceleration(.8, 0., .1, perception, False, 3.), -.65)
        perception["signal"] = "unknown"
        for _ in range(15):
            self.assertLessEqual(guard.limit_acceleration(.8, 0., 0., perception, False, 3.), -.65)
        perception["signal"] = "green"
        self.assertEqual(guard.limit_acceleration(.8, 0., 0., perception, False, 3.), .8)
        perception["signal"] = "red"
        guard.limit_acceleration(.8, 0., 0., perception, False, 3.)
        perception.update(signal="unknown", signal_id=43)
        self.assertEqual(guard.limit_acceleration(.8, 0., 0., perception, False, 3.), .8)
