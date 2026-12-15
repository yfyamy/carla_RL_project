"""Model B CARLA session and low-rate observation snapshot for the monitor."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from model_a.__main__ import TrainingWorkers
from model_a.environment import CameraDrivingEnv
from model_a.routes import build_catalog
from model_a.runtime import server


def configure_streaming(world):
    settings = world.get_settings()
    settings.tile_stream_distance = 650.
    settings.actor_active_distance = 500.
    settings.spectator_as_ego = True
    world.apply_settings(settings)


def stream_start(world, start):
    # On Town11, move the spectator before spawning the car so its road tile
    # has time to load. The ego and camera are reset after these setup ticks.
    world.get_spectator().set_transform(start.route.waypoints[0].transform)
    for _ in range(8):
        world.tick(15.)


class MonitoredEnv(CameraDrivingEnv):
    def __init__(self, client, catalog, args, snapshot=None):
        super().__init__(client, catalog, args)
        self.snapshot_file = snapshot
        self.next_snapshot = 0.

    def _observe(self):
        obs = super()._observe()
        now = monotonic()
        if self.snapshot_file and now >= self.next_snapshot:
            self.next_snapshot = now + .5
            pending = self.snapshot_file.with_suffix(".pending.npz")
            np.savez(pending, **obs, speed_mps=self.speed, action=self.last_action,
                     lane_offset_m=self.lane_offset, heading_rad=self.heading_error,
                     progress_m=self.progress, frame=self.snapshot.frame)
            try:
                pending.replace(self.snapshot_file)
            except PermissionError:
                # The monitor may have the last Windows snapshot open.
                pass
        return obs

    def _find_trip(self, fixed_trip=None):
        if fixed_trip is not None and self.map.name.rsplit("/", 1)[-1] == "Town11":
            stream_start(self.world, fixed_trip)
        return super()._find_trip(fixed_trip)


@contextmanager
def open_sim(output, *, port=28300, town="Town03_Opt", workers=1, monitor=False,
             weather="ClearNoon"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(town=town, max_episode_steps=125, stage="straights",
                           train_goal_m=None, train_centering_scale=1., speed_penalty=0.,
                           camera_period=0., numeric_only=False, weather=weather)
    with ExitStack() as stack:
        boot_town = "Town03_Opt" if town == "Town11" else town
        clients = [stack.enter_context(server(port + 10 * index, boot_town, "dx12", "Low", output))[0]
                   for index in range(workers)]
        if town == "Town11":
            for client in clients:
                client.set_timeout(180.)
                world = client.load_world("/Game/Carla/Maps/Town11/Town11")
                configure_streaming(world)
        catalog = build_catalog(clients[0].get_world().get_map(), goal_distance_m=44.)
        for client in clients:
            client.set_timeout(25.)
        envs = [MonitoredEnv(client, catalog, args, output / "live.npz" if monitor and i == 0 else None)
                for i, client in enumerate(clients)]
        for env in envs:
            stack.callback(env.close)
        vector = TrainingWorkers(envs)
        stack.callback(vector.close)
        yield envs[0], vector
