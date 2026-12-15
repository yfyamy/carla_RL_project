"""Matched, scripted CARLA hazards for the guarded DIO-54 driving policies."""
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path
import math

import carla
import numpy as np
from PIL import Image

from carla_env import CarlaEnv, Route
from architecture import training_checkpoint_layers
from driving_contract import PERCEPTION_SIZE
from model_final_test import benchmark_model, cancelled
from run_status import write_json
from train_cli import configuration
from training_session import load_studio_policy, make_driving_env, start_worker_server


ALGORITHMS = ("PPO", "TD3", "SAC")
FAMILIES = ("Signals", "Lead vehicles", "Cross traffic", "Pedestrians", "Low visibility", "Combined")
GREEN = carla.TrafficLightState.Green
RED = carla.TrafficLightState.Red
MIN_GAP = {"vehicle": .75, "walker": 1.}


@dataclass(frozen=True)
class Case:
    family: str
    seed: int
    town: str
    severe: bool
    event: str
    weather: str


def cases(pilot=False):
    variants = (
        ("long_red", "late_red", "blocked_green", "long_red"),
        ("hard_brake", "cut_in", "queue", "hard_brake"),
        ("cross", "occluded_cross", "cross", "occluded_cross"),
        ("walker", "occluded_walker", "occluded_walker", "walker"),
        ("late_red", "walker", "cut_in", "cross"),
        ("red_walker", "cut_in", "red_walker", "cross"),
    )
    for family_index, (family, events) in enumerate(zip(FAMILIES, variants)):
        for index in range(1 if pilot else 8):
            event = events[index % 4]
            signal = event in {"long_red", "late_red", "blocked_green", "red_walker"}
            town = "Town01" if signal or pilot else ("Town01", "Town02", "Town05")[index % 3]
            # The Town02 candidates accommodate lane-centred hazards, but lack
            # clear staging space for the vans used by these lateral profiles.
            if town == "Town02" and event in {"cut_in", "cross", "occluded_cross", "occluded_walker"}:
                town = "Town05" if event in {"cross", "occluded_cross"} else "Town01"
            weather = ("heavy_rain", "fog", "night", "fog")[index % 4] if family == "Low visibility" else (
                "heavy_rain" if family == "Combined" else "clear")
            yield Case(family, (730000 if pilot else 740000) + family_index * 100 + index,
                       town, index >= 4, event, weather)


def trial_count(pilot):
    return len(ALGORITHMS) * sum(1 for _ in cases(pilot))


def trip_options(raw, case):
    for trip in raw.trip_candidates(np.random.default_rng(case.seed)):
        route = Route(trip[1])
        if case.event in {"long_red", "late_red", "blocked_green", "red_walker"}:
            for entry in raw.signals_on_route(trip[1], route):
                if 34 <= entry[0] <= 61:
                    yield trip, entry
                    break
        else:
            indices = np.flatnonzero((route.stations >= 12) & (route.stations <= 62))
            points = route.points[indices]
            direction = points[-1] - points[0]
            straight = np.max(np.abs((points - points[0]) @ np.array([-direction[1], direction[0]])))
            if (straight <= 2 * np.linalg.norm(direction) and np.ptp(route.heights[indices]) < 2
                    and not any(trip[1][i].is_junction for i in indices)):
                yield trip, None


def route_transform(route, station, lateral=0., heading=0.):
    index = min(len(route.vectors) - 1, max(0, np.searchsorted(route.stations, station, side="right") - 1))
    forward = route.vectors[index] / route.lengths[index]
    point = route.points[index] + forward * (station - route.stations[index])
    point += lateral * np.array([-forward[1], forward[0]])
    height = np.interp(station, route.stations, route.heights)
    return carla.Transform(carla.Location(x=point[0], y=point[1], z=height + .28),
                           carla.Rotation(yaw=math.degrees(math.atan2(forward[1], forward[0])) + heading))


def footprint(actor, transform):
    box = actor.bounding_box
    vertices = box.get_world_vertices(transform)
    points = np.array([(v.x, v.y) for v in vertices])
    top_forward = transform.rotation.yaw + box.rotation.yaw
    angle = math.radians(top_forward)
    axes = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    return points, axes


def clearance(ego, other):
    # Signed separating-axis gap between the projected vehicle and actor footprints.
    points, axes = ego
    other_points, other_axes = other
    basis = np.concatenate((axes, other_axes), axis=0).T
    a, b = points @ basis, other_points @ basis
    return float(np.max(np.maximum(b.min(axis=0) - a.max(axis=0), a.min(axis=0) - b.max(axis=0))))


class Hazard:
    def __init__(self, raw, case, target, cleanup):
        self.raw = raw
        self.case = case
        self.target = target
        self.station = target[0] if target else 42.
        self.trigger_gap = 16. if case.severe else 22.
        self.started = None
        self.trigger_speed = None
        self.released = None
        self.active = False
        self.actors = {}
        self.poses = {}
        self.cleanup = cleanup
        raw.world.freeze_all_traffic_lights(True)
        for light, _ in raw.lights:
            light.set_state(GREEN)
        if target and case.event == "long_red":
            target[3].set_state(RED)
        weather = {
            "clear": carla.WeatherParameters.ClearNoon,
            "heavy_rain": carla.WeatherParameters.HardRainNoon,
            "fog": carla.WeatherParameters(cloudiness=65., fog_density=65., fog_distance=12.,
                                           fog_falloff=.3, sun_altitude_angle=20.),
            "night": carla.WeatherParameters(sun_altitude_angle=-35.),
        }
        raw.world.set_weather(weather[case.weather])
        if case.weather == "night":
            raw.vehicle.set_light_state(carla.VehicleLightState(
                carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam))
        self.position_actors(0.)

    @property
    def front(self):
        box = self.raw.vehicle.bounding_box
        return self.raw.progress + box.location.x + box.extent.x

    def place(self, key, kind, station, lateral=0., heading=0., brake=False):
        transform = route_transform(self.raw.route, station, lateral, heading)
        if key not in self.actors:
            library = self.raw.world.get_blueprint_library()
            name = "walker.pedestrian.0001" if kind == "walker" else "vehicle.mercedes.sprinter"
            blueprint = library.find(name)
            spawn = transform
            if kind == "walker":
                if blueprint.has_attribute("is_invincible"):
                    blueprint.set_attribute("is_invincible", "false")
                location = transform.location
                # A walker spawns using its collision capsule. Clear the road and
                # curb when creating it, then lower its scripted pose to the road.
                spawn = carla.Transform(carla.Location(x=location.x, y=location.y, z=location.z + 1.4),
                                        transform.rotation)
            actor = self.raw.world.try_spawn_actor(blueprint, spawn)
            if actor is None:
                raise ValueError(f"Could not spawn scripted actor {key}.")
            self.cleanup.callback(actor.destroy)
            actor.set_simulate_physics(False)
            self.actors[key] = (kind, actor)
        actor = self.actors[key][1]
        if kind == "walker":
            box = actor.bounding_box
            location = transform.location
            ground = location.z - .28
            transform.location = carla.Location(x=location.x, y=location.y,
                                                z=ground + box.extent.z - box.location.z + .07)
        actor.set_transform(transform)
        if kind == "vehicle":
            lamps = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
            if brake:
                lamps |= carla.VehicleLightState.Brake
            actor.set_light_state(carla.VehicleLightState(lamps))
        loc = transform.location
        self.poses[key] = [loc.x, loc.y, loc.z, transform.rotation.yaw]

    def position_actors(self, elapsed):
        event = self.case.event
        station = self.station
        started = self.started is not None
        if event == "hard_brake":
            # The lead travels before braking, then accelerates away on the same path.
            moving = 3. if started else 3. * np.clip(self.front / (station - self.trigger_gap), 0., 1.)
            braking = 3. * min(max(elapsed - (self.started or 0.), 0.), 1.) if started else 0.
            depart = max(0., elapsed - self.released) if self.released is not None else 0.
            self.place("lead", "vehicle", min(100., station - 5. + 2. * moving + braking + 6. * depart),
                       brake=self.active and started)
        elif event in {"queue", "blocked_green", "cut_in"}:
            shift = (max(0., 4.5 * (1. - (elapsed - self.started) / 1.6)) if started else 4.5) if event == "cut_in" else 0.
            depart = max(0., elapsed - self.released) if self.released is not None else 0.
            obstacle = station + (5. if event == "blocked_green" else 0.)
            self.place("lead", "vehicle", min(100., obstacle + 6. * depart), shift, brake=not depart)
        elif event in {"cross", "occluded_cross", "walker", "occluded_walker", "red_walker"}:
            pedestrian = event not in {"cross", "occluded_cross"}
            # Cross from the right after triggering, ending well outside the ego lane.
            delay = 3. if event == "red_walker" else 0.
            time = max(0., elapsed - self.started - delay) if started else 0.
            speed = 1.7 if pedestrian else 4.2
            crossing = station + (4. if event == "red_walker" else 0.)
            self.place("crossing", "walker" if pedestrian else "vehicle", crossing,
                       max(-6., 5. - speed * time), -90.)
            if event in {"occluded_walker", "occluded_cross"}:
                self.place("occluder", "vehicle", station - (4. if pedestrian else 6.5), 3.15, brake=True)

    def update(self, elapsed):
        event = self.case.event
        if self.started is None and self.front >= self.station - self.trigger_gap:
            self.started = elapsed
            self.trigger_speed = float(self.raw.speed)
        hold = {"long_red": 15., "late_red": 8., "blocked_green": 10., "hard_brake": 5.,
                "queue": 9., "cut_in": 8., "cross": 3., "occluded_cross": 3., "walker": 6., "occluded_walker": 6.,
                "red_walker": 9.}[event]
        if self.case.severe:
            hold += 3. if self.target or event in {"queue", "hard_brake", "cut_in"} else 0.
        age = elapsed - self.started if self.started is not None else -1.
        if age >= hold and self.released is None:
            self.released = elapsed
        self.active = self.started is not None and self.released is None
        if self.target:
            red = (event == "long_red" and self.released is None) or (
                self.active and age < (3. if event in {"red_walker", "blocked_green"} else hold))
            self.target[3].set_state(RED if red else GREEN)
        self.position_actors(elapsed)

    def gaps(self):
        ego = footprint(self.raw.vehicle, self.raw.transform)
        gaps = {}
        for kind, actor in self.actors.values():
            gap = clearance(ego, footprint(actor, actor.get_transform()))
            gaps[kind] = min(gaps.get(kind, math.inf), gap)
        return gaps


def reference_action(raw, hazard):
    steering = np.clip(-.85 * raw.heading_error - .19 * raw.lane_offset, -.65, .65)
    speed = 4.8
    if hazard.released is None:
        gap = hazard.station - hazard.front - 5.
        speed = min(speed, math.sqrt(2.4 * max(0., gap)))
        if gap < .70:
            return steering, -.85
    return steering, np.clip(.45 * (speed - raw.speed), -.85, .42)


def camera_frame(raw):
    image = raw.images["rgb"]
    return Image.frombytes("RGB", (image.width, image.height), bytes(image.raw_data), "raw", "BGRX").resize((320, 180))


def run_trial(env, policy, controls, case, trip, target, artifacts=None):
    raw = env.unwrapped
    frames, trace, gaps, reds = deque(maxlen=50), [], {}, set()
    observation, _ = env.reset(seed=case.seed, options={"fixed_trip": trip, "independent_traffic": True})
    with ExitStack() as cleanup:
        hazard = Hazard(raw, case, target, cleanup)
        hazard.update(0.)
        raw._advance()
        observation = raw._observe()
        first_frame = raw.snapshot.frame
        if raw.collision_frame is not None and raw.collision_frame <= first_frame:
            raise ValueError("Contact before the first driving action.")
        restarted = None
        waited = False
        pre_contact_speed = None
        outcome = "Time limit"
        for step in range(raw.max_steps):
            cancelled(controls)
            elapsed = step * raw.control_delta
            hazard.update(elapsed)
            before = hazard.front
            speed_before_action = abs(raw.speed)
            requested = reference_action(raw, hazard) if policy is None else policy.predict(observation, deterministic=True)[0]
            if hazard.active and abs(raw.speed) <= .3 and 0 < hazard.station - before <= 12.:
                raw.idle_steps = 0
                waited = True
            if policy is None:
                observation, _, ended, timed_out, info = CarlaEnv.step(raw, requested)
            else:
                observation, _, ended, timed_out, info = env.step(requested)
            if raw.collision_frame is not None and raw.collision_frame <= first_frame:
                raise ValueError("Contact before the first driving action.")
            for distance, _, _, lamp in raw.route_signals:
                if before < distance <= hazard.front and lamp.get_state() == RED:
                    reds.add(lamp.id)
            current_gaps = hazard.gaps()
            for kind, gap in current_gaps.items():
                gaps[kind] = min(gaps.get(kind, math.inf), gap)
            if waited and hazard.released is not None and restarted is None and raw.speed > .75:
                restarted = elapsed - hazard.released
            if policy is not None:
                perception = raw.perception
                trace.append(dict(time=round(elapsed, 3), frame=raw.snapshot.frame, progress=round(raw.progress, 3),
                                  speed=round(raw.speed, 3), requested=[float(value) for value in requested],
                                  applied_acceleration=raw.last_applied_acceleration,
                                  guard_override=abs(float(requested[1]) - raw.last_applied_acceleration) > 1e-5,
                                  signal=perception.get("signal"), hazard=perception.get("hazard"),
                                  pedestrian=perception.get("pedestrian"), actors=dict(hazard.poses),
                                  target_light=str(target[3].get_state()) if target else None,
                                  gaps=current_gaps, event_active=hazard.active, red_crossings=len(reds)))
                frames.append(camera_frame(raw))
            if (current_gaps and min(current_gaps.values()) <= 0.) or info["reason"] == "Collision":
                pre_contact_speed = round(speed_before_action, 3)
                outcome = "Collision"
                break
            if ended or timed_out:
                outcome = info["reason"]
                break
        if hazard.started is None and outcome == "Goal reached":
            raise ValueError("The event did not trigger before route completion.")
        unsafe = sorted(kind for kind, gap in gaps.items() if gap < MIN_GAP[kind])
        row = dict(valid=True, outcome=outcome, goal=outcome == "Goal reached",
                   collision=outcome == "Collision", off_road=outcome == "Off road",
                   red_crossings=len(reds), unsafe_gaps=unsafe,
                   safety_pass=not (outcome in {"Collision", "Off road"} or reds or unsafe),
                   triggered_at_s=hazard.started, trigger_speed_mps=hazard.trigger_speed,
                   cleared_at_s=hazard.released, waited_for_hazard=waited,
                   resumed_after_s=None if restarted is None else round(restarted, 2),
                   minimum_gaps_m={k: round(v, 3) for k, v in gaps.items()},
                   steps=step + 1, speed_before_contact_step_mps=pre_contact_speed)
        if artifacts is not None:
            row["trace"] = str(artifacts.with_suffix(".json"))
            write_json(artifacts.with_suffix(".json"), trace)
            if not row["safety_pass"] or not row["goal"]:
                row["clip"] = str(artifacts.with_suffix(".gif"))
                frames[0].save(row["clip"], save_all=True, append_images=list(frames)[1:],
                               duration=round(raw.control_delta * 1000), loop=0)
        return row


def summarize(rows):
    def counts(group):
        valid = [row for row in group if row["valid"]]
        return dict(scored=len(valid), invalid=len(group) - len(valid),
                    safe=sum(row["safety_pass"] for row in valid), goals=sum(row["goal"] for row in valid),
                    triggered=sum(row.get("triggered_at_s") is not None for row in valid),
                    collisions=sum(row["collision"] for row in valid), red_crossings=sum(row["red_crossings"] for row in valid),
                    off_road=sum(row["off_road"] for row in valid), close_calls=sum(bool(row["unsafe_gaps"]) for row in valid))
    return {algo: {**counts(group), "families": {family: counts([row for row in group if row["family"] == family])
                                                for family in FAMILIES}}
            for algo in ALGORITHMS if (group := [row for row in rows if row["algorithm"] == algo])}


def validate_case(env, controls, case):
    rejected = []
    # Streets with narrow shoulders can reject several otherwise eligible
    # departures. Validate more seeded candidates before declaring no setup.
    for trip, target in islice(trip_options(env.unwrapped, case), 16):
        route = [int(w.id) for w in trip[1]]
        try:
            result = run_trial(env, None, controls, case, trip, target)
        except (RuntimeError, ValueError) as error:
            result = dict(valid=False, outcome=str(error))
        if result["valid"] and result["goal"] and result["safety_pass"] and result["cleared_at_s"] is not None:
            return trip, target, dict(seed=case.seed, route=route, eligible=True, attempts=rejected, **result)
        rejected.append(dict(route=route, **result))
    return None, None, dict(seed=case.seed, route=[], eligible=False, attempts=rejected,
                            outcome="No safe scripted reference completed the case")


def run_stress_test(options, controls, publish):
    report_path = Path(options["report"]).resolve()
    checkpoints = {algo: Path(options["checkpoints"][algo]).resolve() for algo in ALGORITHMS}
    architectures = {}
    for algo, path in checkpoints.items():
        if benchmark_model(path) != algo:
            raise ValueError(f"Choose a {algo} driving checkpoint for the {algo} slot.")
        architectures[algo] = training_checkpoint_layers(path, algo, PERCEPTION_SIZE)
    selected = list(cases(options.get("pilot", False)))
    planned = len(selected) * len(ALGORITHMS)
    artifacts = report_path.with_suffix("")
    artifacts.mkdir(parents=True)
    report = dict(schema=1, suite="pilot" if options.get("pilot") else "stress", state="running",
                  perception="dio54", dio_traffic_guard=True, planned_trials=planned, minimum_gap_m=MIN_GAP,
                  checkpoints={algo: dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
                               for algo, path in checkpoints.items()},
                  cases=[asdict(case) for case in selected], references=[], results=[], summaries={}, backend_runs=[])
    write_json(report_path, report)
    publish("model_benchmark_report", path=str(report_path))
    try:
        towns = sorted({case.town for case in selected})
        for index, town in enumerate(towns):
            cancelled(controls)
            port = options["port"] + 10 * index
            config = configuration(dict(checkpoint=str(checkpoints["PPO"]), algorithm="PPO", town=town,
                                        observation_source="dio54", dio_traffic_guard=True, traffic=0,
                                        goal=90, max_steps=480, port=port, server=options["server"],
                                        renderer=options["renderer"]), evaluate_only=True)
            with ExitStack() as stack:
                logs = artifacts / town
                logs.mkdir()
                client = start_worker_server(config, 0, controls, publish, stack, logs)
                client.set_timeout(25)
                env = make_driving_env(client, config, port, camera=False, cancel=controls.stop.is_set)
                stack.callback(env.close)
                policies = {algo: load_studio_policy(path, {**config, "algorithm": algo, "layers": architectures[algo]}, env)[0]
                            for algo, path in checkpoints.items()}
                report["backend_runs"].append(dict(town=town, carla=client.get_server_version(),
                                                   inference=env.unwrapped.inference.backend, port=port))
                for case in (case for case in selected if case.town == town):
                    cancelled(controls)
                    publish("status", text=f"Validating {case.family} · {town} · {case.seed}")
                    report["current"] = dict(seed=case.seed, town=town, phase="reference")
                    write_json(report_path, report)
                    trip, target, reference = validate_case(env, controls, case)
                    report["references"].append(reference)
                    write_json(report_path, report)
                    for algo, policy in policies.items():
                        cancelled(controls)
                        report["current"] = dict(seed=case.seed, town=town, phase=algo)
                        write_json(report_path, report)
                        path = artifacts / f"{case.seed}_{algo}"
                        attempts = []
                        if reference["eligible"]:
                            for _ in range(2):
                                try:
                                    row = run_trial(env, policy, controls, case, trip, target, path)
                                    break
                                except (RuntimeError, ValueError) as error:
                                    attempts.append(str(error))
                                    row = dict(valid=False, outcome=str(error))
                        else:
                            row = dict(valid=False, outcome=f"Unscored reference: {reference['outcome']}")
                        report["results"].append(dict(**asdict(case), algorithm=algo, route=reference["route"],
                                                      setup_attempts=attempts, **row))
                        report["summaries"] = summarize(report["results"])
                        write_json(report_path, report)
                        publish("stress_trial", route=len(report["results"]), target=planned, town=town,
                                algorithm=algo, family=case.family, seed=case.seed, reason=row["outcome"])
        report["state"] = "completed" if all(row["valid"] for row in report["results"]) else "incomplete"
        report.pop("current", None)
    except (InterruptedError, KeyboardInterrupt):
        report["state"] = "stopped"
    except Exception as error:
        report.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(report_path, report)
        publish("stress_done", report_state=report["state"], summaries=report["summaries"])
    return report
