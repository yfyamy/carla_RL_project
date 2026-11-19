"""Fixed Town01 Go-To-Point evaluation and published Phase 2 reference."""

import hashlib
import math
import random
from pathlib import Path
from statistics import mean

import carla

from carla_env import FIXED_DELTA, CarlaEnv, Route
from policy import load_policy


TOWN = "Town01"
TRIPS = 10
ROUTE_LENGTH = 90.0
SECONDS = 30
WAYPOINTS = 5
STEP_METRES = 2.0
MAX_HEADING_CHANGE = 5.0
MAX_STEPS = round(SECONDS / FIXED_DELTA)


def straight_routes(road_map):
    """Select fixed routes before inference so no checkpoint affects route choice."""
    spawns = sorted(road_map.get_spawn_points(), key=lambda spawn: (
        spawn.location.x, spawn.location.y, spawn.location.z, spawn.rotation.yaw,
    ))
    random.Random(310001).shuffle(spawns)
    routes = []
    for spawn in spawns:
        start = road_map.get_waypoint(spawn.location)
        if start is None or start.is_junction:
            continue
        waypoints = [start]
        distance = 0.0
        heading = start.transform.rotation.yaw
        while distance < ROUTE_LENGTH:
            candidates = [point for point in waypoints[-1].next(STEP_METRES) if not point.is_junction
                          and abs((point.transform.rotation.yaw - heading + 180) % 360 - 180)
                          <= MAX_HEADING_CHANGE]
            if len(candidates) != 1:
                break
            following = candidates[0]
            previous = waypoints[-1].transform.location
            location = following.transform.location
            advance = math.hypot(location.x - previous.x, location.y - previous.y)
            if advance < 0.1:
                break
            distance += advance
            waypoints.append(following)
        if distance >= ROUTE_LENGTH:
            routes.append((spawn, waypoints))
            if len(routes) == TRIPS:
                return routes
    raise RuntimeError(f"{TOWN} only provided {len(routes)} of {TRIPS} required straight routes.")


class FinalTestEnv(CarlaEnv):
    def _find_trip(self):
        spawn, waypoints = self.scenario
        blueprint = self.world.get_blueprint_library().find("vehicle.tesla.model3")
        blueprint.set_attribute("role_name", "carla_rl_studio")
        vehicle = self.world.try_spawn_actor(blueprint, spawn)
        if vehicle is None:
            raise RuntimeError("The fixed benchmark spawn is occupied. Use an empty Town01 server.")
        return vehicle, Route(waypoints)


def _require_empty_world(world):
    actors = world.get_actors()
    if actors.filter("vehicle.*") or actors.filter("walker.pedestrian.*"):
        raise RuntimeError("The final test requires a CARLA server without vehicles or pedestrians.")


def run_final_test(client, checkpoint, report_path, cancelled, emit):
    if cancelled():
        raise InterruptedError("Final test stopped")
    _require_empty_world(client.get_world())
    checkpoint = Path(checkpoint)
    model, source_steps = load_policy(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    server_version = client.get_server_version()
    if cancelled():
        raise InterruptedError("Final test stopped")
    env = FinalTestEnv(client, town=TOWN, max_steps=MAX_STEPS, cancel=cancelled)
    original_weather = None
    results = []
    try:
        _require_empty_world(env.world)
        original_weather = env.world.get_weather()
        env.world.set_weather(carla.WeatherParameters.ClearNoon)
        routes = straight_routes(env.map)
        emit("status", text=f"Final test · {checkpoint.name} on {TOWN}")
        for index, scenario in enumerate(routes, 1):
            if cancelled():
                raise InterruptedError("Final test stopped")
            env.scenario = scenario
            observation, info = env.reset()
            stations = [env.route.length * point / (WAYPOINTS + 1) for point in range(1, WAYPOINTS + 1)]
            passed = set()
            while True:
                if cancelled():
                    raise InterruptedError("Final test stopped")
                action, _ = model.predict(observation, deterministic=True)
                previous_progress = info["progress"]
                observation, _, terminated, truncated, info = env.step(action)
                if info["reason"] not in ("Collision", "Off road") and abs(info["lane"]) < 0.55 * env.lane_width:
                    passed.update(index for index, station in enumerate(stations)
                                  if previous_progress < station <= info["progress"])
                if terminated or truncated:
                    break
            spawn = scenario[0]
            results.append(dict(
                route=index, x=spawn.location.x, y=spawn.location.y, yaw=spawn.rotation.yaw,
                length=env.route.length, progress=env.furthest,
                goal=info["is_success"], reason=info["reason"], checkpoints=len(passed),
                reward=info["return"], seconds=env.steps * FIXED_DELTA,
            ))
            emit("benchmark_trip", route=index, target=TRIPS, checkpoints=len(passed),
                 goal=info["is_success"], reason=info["reason"])

        completions = sum(row["goal"] for row in results)
        checkpoints = mean(row["checkpoints"] for row in results)
        report = format_report(checkpoint.name, digest, source_steps, server_version, results)
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        emit("benchmark_done", trials=TRIPS, completions=completions, checkpoints=checkpoints,
             path=str(report_path))
    finally:
        try:
            if original_weather is not None:
                env.world.set_weather(original_weather)
        except RuntimeError as error:
            emit("log", text=f"Final test could not restore the weather. {error}")
        try:
            env.close()
        except RuntimeError as error:
            emit("log", text=f"Final test could not fully clean up CARLA. {error}")


def format_report(name, digest, source_steps, server_version, results):
    completions = sum(row["goal"] for row in results)
    trials = len(results)
    checkpoints = mean(row["checkpoints"] for row in results)
    reward = mean(row["reward"] for row in results)
    lines = [
        "CARLA RL Studio | Final benchmark comparison",
        f"Checkpoint: {name} | Source steps: {source_steps:,} | CARLA: {server_version}",
        f"SHA-256: {digest}",
        "",
        "Published reference",
        "Morgado, Ota, Dong and Pombo (2025), Autonomous Intelligent Systems 5:14.",
        "https://doi.org/10.1007/s43684-025-00102-3",
        "Phase 2 end-to-end PPO, Table 4 (page 12). Methods: sections 4.2-4.8.",
        "",
        "Metric                         Paper Phase 2       Studio checkpoint",
        f"Goal completions               7 reported          {completions}/{trials} ({completions / trials:.1%})",
        f"Mean intermediate checkpoints 4 of 5              {checkpoints:.2f} of {WAYPOINTS}",
        f"Mean episode reward            21.364              {reward:.2f} (Studio reward)",
        "Normalized mean reward         0.320               Unavailable on the paper's scale",
        "",
        "Studio fixed protocol",
        f"{TOWN}, Tesla Model 3, clear noon, empty traffic, deterministic checkpoint inference.",
        f"{TRIPS} fixed straight routes, each approximately {ROUTE_LENGTH:.0f} m. Planned waypoint",
        f"headings stay within {MAX_HEADING_CHANGE:.0f} degrees of the starting lane. Five equally spaced",
        "intermediate checkpoints count when crossed within lane tolerance. The goal is separate.",
        f"The simulation cap is {SECONDS} s ({MAX_STEPS} actions at {FIXED_DELTA:.4f} s). Studio terminates on goal, collision,",
        "departure from the road, time limit or prolonged lack of progress.",
        "",
        "Comparison limits",
        "The paper publishes a completion count without the number of test episodes.",
        "Exact route coordinates, checkpoint placements and author weights were unavailable.",
        "Studio's route length, placement, weather and timing are reproducible choices.",
        "The paper's PPO uses RGB and scalar inputs. Studio uses 31 ray, state and route features.",
        "Reward definitions differ. The paper's rows provide context. Compare Studio checkpoint",
        "versions directly by running them on this same fixed suite.",
        "",
        "Route  Spawn x    Spawn y    Yaw deg  Length m  Progress m  Gates  Seconds   Reward  Outcome",
    ]
    for row in results:
        lines.append(f"{row['route']:>5}  {row['x']:>8.2f}   {row['y']:>8.2f}   {row['yaw']:>7.1f}   "
                     f"{row['length']:>8.2f}   {row['progress']:>9.2f}   {row['checkpoints']:>4}  "
                     f"{row['seconds']:>7.2f}  {row['reward']:>7.2f}  {row['reason']}")
    return "\n".join(lines) + "\n"
