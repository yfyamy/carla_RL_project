"""Capture paired Town10HD front-camera samples for weather review."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
import time

import carla
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
from capture_routes import route_objects, sample_path, wait_exact_frame


SCENES = {"bend": "Bend behind a lead car", "intersection": "Signal and pedestrian"}
SIZE = (640, 384)
DEFAULT_WEATHER = {"sun_altitude_angle": 58, "sun_azimuth_angle": 120, "fog_falloff": 0.18}
PRESETS = {
    "00_clear": [("C0", "Clear daylight", {})],
    "01_night": [
        ("N1", "Dusk", {"sun_altitude_angle": 6}),
        ("N2", "Night with streetlights", {"sun_altitude_angle": -18}),
        ("N3", "Night with headlights only", {"sun_altitude_angle": -28}),
    ],
    "02_rain": [
        ("R1", "Wet road after rain", {"cloudiness": 45, "wetness": 65, "precipitation_deposits": 18}),
        ("R2", "Light rain", {"cloudiness": 62, "precipitation": 24, "wetness": 66,
                             "precipitation_deposits": 22, "wind_intensity": 15}),
        ("R3", "Moderate rain", {"cloudiness": 80, "precipitation": 49, "wetness": 82,
                                "precipitation_deposits": 38, "wind_intensity": 32}),
        ("R4", "Heavy rain", {"cloudiness": 95, "precipitation": 78, "wetness": 93,
                             "precipitation_deposits": 55, "wind_intensity": 54, "fog_density": 12}),
    ],
    "03_fog": [
        ("F1", "Light fog", {"cloudiness": 35, "fog_density": 18, "fog_distance": 24}),
        ("F2", "Moderate fog", {"cloudiness": 45, "fog_density": 37, "fog_distance": 12}),
        ("F3", "Dense fog", {"cloudiness": 55, "fog_density": 62, "fog_distance": 4}),
    ],
    "04_night_rain": [
        ("NR1", "Light rain at night", {"sun_altitude_angle": -18, "cloudiness": 65,
                                        "precipitation": 25, "wetness": 70, "precipitation_deposits": 24}),
        ("NR2", "Moderate rain at night", {"sun_altitude_angle": -18, "cloudiness": 83,
                                           "precipitation": 50, "wetness": 85, "precipitation_deposits": 45,
                                           "wind_intensity": 31, "fog_density": 9}),
    ],
}


def launch_server(port, quality, executable, working_dir, *, log_path=None):
    for candidate in (port, port + 1, port + 2):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", candidate))
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return subprocess.Popen([
        str(executable), "/Game/Carla/Maps/Town10HD_Opt", "-dx12", "-RenderOffScreen",
        f"-quality-level={quality}", f"-carla-port={port}",
        f"-abslog={log_path if log_path is not None else ROOT / 'carla_server.log'}",
    ], cwd=str(working_dir), startupinfo=startup)


def connect(port, process):
    deadline = time.monotonic() + 95
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"CARLA exited at startup with status {process.returncode:#x}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                pass
            client = carla.Client("127.0.0.1", port)
            client.set_timeout(6)
            world = client.get_world()
        except (OSError, RuntimeError) as error:
            last_error = error
            time.sleep(0.5)
            continue
        client.set_timeout(15)
        if client.get_server_version() != "0.9.15" or not world.get_map().name.endswith("/Town10HD_Opt"):
            raise RuntimeError("expected CARLA 0.9.15 Town10HD_Opt on the dedicated port")
        return world
    raise TimeoutError(f"CARLA PID {process.pid} did not answer RPC on port {port}: {last_error}")


def route_pose(route, station, z_offset):
    path, distances = route_objects(route)
    x, y, yaw = sample_path(path, distances, station)
    near = min(range(len(distances)), key=lambda i: abs(distances[i] - station))
    z = route["waypoints"][near]["z"] + z_offset
    return carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=math.degrees(yaw)))


def intersection_approach(world):
    candidates = []
    for light in world.get_actors().filter("traffic.traffic_light*"):
        location = light.get_location()
        for stop in light.get_stop_waypoints():
            for start in stop.previous(24.0):
                if start.is_junction or (start.road_id, start.lane_id) != (stop.road_id, stop.lane_id):
                    continue
                pose = start.transform
                delta = location - pose.location
                depth = delta.dot(pose.get_forward_vector())
                lateral = delta.dot(pose.get_right_vector())
                if depth > 14 and abs(lateral) < depth * 0.50:
                    score = abs(depth - 27) + abs(lateral) + 0.15 * abs(pose.location.z)
                    candidates.append((score, light.id, pose, light, start, stop))
    if not candidates:
        raise RuntimeError("no signalized approach has the signal in view")
    return min(candidates, key=lambda item: item[:2])[2:]


def offset_pose(pose, z):
    loc = pose.location
    return carla.Transform(carla.Location(x=loc.x, y=loc.y, z=loc.z + z), pose.rotation)


def spawn(world, actors, blueprint, pose):
    actor = world.spawn_actor(blueprint, pose)
    actors.append(actor)
    actor.set_simulate_physics(False)
    return actor


def add_camera(world, actors, ego):
    camera = world.get_blueprint_library().find("sensor.camera.rgb")
    for key, value in {"image_size_x": SIZE[0], "image_size_y": SIZE[1], "fov": 90,
                       "sensor_tick": 0, "enable_postprocess_effects": "true"}.items():
        camera.set_attribute(key, str(value))
    camera_actor = world.spawn_actor(camera, carla.Transform(
        carla.Location(x=0.8, z=1.45), carla.Rotation(pitch=-4.0)), attach_to=ego)
    actors.append(camera_actor)
    readings = Queue()
    camera_actor.listen(lambda image: readings.put((image.frame, image)))
    return readings


def setup_scenes(world, actors):
    bp = world.get_blueprint_library()
    tesla = bp.find("vehicle.tesla.model3")
    tesla.set_attribute("role_name", "weather_review_ego")
    route_file = PROJECT / "history" / "sensor_rich_ppo" / "run_65536_reference_20261204" / "artifacts" / "route_manifest.json"
    routes = json.loads(route_file.read_text(encoding="utf-8"))["evaluation_route_definitions"]
    route = next(route for route in routes if route["route_id"] == "fresh_right_road6_s40")
    station = route["spawn_station_m"]
    bend = spawn(world, actors, tesla, route_pose(route, station, 0.20))
    lead = spawn(world, actors, bp.find("vehicle.audi.a2"), route_pose(route, station + 16.0, 0.22))
    lead.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Position | carla.VehicleLightState.Brake))

    pose, light, start, stop = intersection_approach(world)
    crossing = spawn(world, actors, tesla, offset_pose(pose, 0.20))
    waypoint = min(start.next(15), key=lambda w: w.transform.location.distance(stop.transform.location))
    walker_pose = waypoint.transform
    right = walker_pose.get_right_vector()
    pedestrian = bp.find("walker.pedestrian.0004")
    rotation = carla.Rotation(yaw=walker_pose.rotation.yaw - 90)
    for side in (1.4, 0.8, -0.8):
        walker_loc = walker_pose.location + carla.Location(x=right.x * side, y=right.y * side, z=0.95)
        walker = world.try_spawn_actor(pedestrian, carla.Transform(walker_loc, rotation))
        if walker is not None:
            actors.append(walker)
            walker.set_simulate_physics(False)
            break
    else:
        raise RuntimeError("could not place the pedestrian in the intersection camera view")
    light.set_state(carla.TrafficLightState.Red)
    light.freeze(True)
    for ego in (bend, crossing):
        ego.set_light_state(carla.VehicleLightState(
            carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam))
    return {"bend": add_camera(world, actors, bend), "intersection": add_camera(world, actors, crossing)}, {
        "bend_route_id": route["route_id"], "bend_station_m": station,
        "intersection_road_id": start.road_id, "intersection_lane_id": start.lane_id,
        "intersection_road_station_m": start.s, "traffic_light_opendrive_id": light.get_opendrive_id(),
    }


def capture(world, actors):
    cameras, scenes = setup_scenes(world, actors)
    lights = world.get_lightmanager()
    streets = lights.get_all_lights(carla.LightGroup.Street)
    lights.set_day_night_cycle(False)
    records = []
    for group, presets in PRESETS.items():
        for identifier, title, overrides in presets:
            values = dict(DEFAULT_WEATHER, **overrides)
            weather = carla.WeatherParameters()
            for key, value in values.items():
                setattr(weather, key, value)
            lit = identifier == "N1" or (values["sun_altitude_angle"] < 0 and identifier != "N3")
            if lit:
                lights.turn_on(streets)
            else:
                lights.turn_off(streets)
            world.set_weather(weather)
            folder = ROOT / group / (identifier + "_" + title.lower().replace(" ", "_"))
            folder.mkdir(parents=True, exist_ok=True)
            for _ in range(24):
                frame = world.tick()
                snapshots = {name: wait_exact_frame(queue, frame, timeout=12) for name, queue in cameras.items()}
            files = {}
            positions = {}
            for name, image in snapshots.items():
                raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
                path = folder / f"{name}.png"
                Image.fromarray(raw[:, :, 2::-1].copy(), "RGB").save(path)
                files[name] = path.relative_to(ROOT).as_posix()
                pose = image.transform
                positions[name] = [pose.location.x, pose.location.y, pose.location.z,
                                   pose.rotation.pitch, pose.rotation.yaw, pose.rotation.roll]
            records.append({"id": identifier, "label": title, "group": group, "frame": frame,
                            "weather": values, "streetlights_on": lit, "files": files, "camera_pose": positions})
            print(identifier, title, frame, flush=True)
    return records, scenes, len(streets)


def make_contact_sheets(records):
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    caption = ImageFont.truetype(str(font_path), 23) if font_path.exists() else ImageFont.load_default(size=23)
    samples = ROOT / "comparisons"
    samples.mkdir(exist_ok=True)
    margin, heading, row_height = 18, 47, SIZE[1] + 45
    for group in PRESETS:
        rows = [r for r in records if r["group"] in ("00_clear", group)]
        sheet = Image.new("RGB", (2 * SIZE[0] + 3 * margin, heading + row_height * len(rows) + margin), "#20242b")
        draw = ImageDraw.Draw(sheet)
        for i, scene in enumerate(SCENES.values()):
            draw.text((margin + i * (SIZE[0] + margin), 10), scene, font=caption, fill="white")
        for i, record in enumerate(rows):
            top = heading + row_height * i
            draw.text((margin, top), f"{record['id']}  {record['label']}", font=caption, fill="white")
            for j, name in enumerate(SCENES):
                with Image.open(ROOT / record["files"][name]) as image:
                    sheet.paste(image, (margin + j * (SIZE[0] + margin), top + 32))
        sheet.save(samples / f"{group}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2894)
    parser.add_argument("--quality", choices=("Epic", "Low"), default="Epic")
    args = parser.parse_args()
    home = PROJECT / "WindowsNoEditor"
    executable = home / "CarlaUE4" / "Binaries" / "Win64" / "CarlaUE4-Win64-Shipping.exe"
    process = launch_server(args.port, args.quality, executable, home)
    print(f"Started dedicated CARLA PID {process.pid} on port {args.port}", flush=True)
    try:
        world = connect(args.port, process)
        settings = world.get_settings()
        original = world.get_settings()
        weather = world.get_weather()
        if world.get_actors().filter("vehicle.*") or world.get_actors().filter("walker.pedestrian.*"):
            raise RuntimeError("capture world contains unrelated vehicles or pedestrians")
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.10
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        actors = []
        try:
            records, scenes, light_count = capture(world, actors)
        finally:
            for actor in reversed(actors):
                if actor.type_id.startswith("sensor."):
                    actor.stop()
                actor.destroy()
            world.set_weather(weather)
            world.apply_settings(original)
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "map": world.get_map().name,
                    "quality": args.quality, "rgb_size": SIZE, "streetlight_count": light_count,
                    "scenes": scenes, "samples": records}
        make_contact_sheets(records)
        (ROOT / "samples.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        print(f"Dedicated CARLA PID {process.pid} exited", flush=True)


if __name__ == "__main__":
    main()
