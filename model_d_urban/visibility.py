"""Measure traffic-light visibility with Model D Urban's 320 × 192 camera.

CARLA ground truth selects mapped stop-line approaches and labels simulator
state for the offline report. Actor inference receives none of these values.
The CLI launches one CARLA server for one map and closes it on exit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
from typing import Any

import carla
import cv2
import numpy as np

from model_a.runtime import server


WIDTH = 320
HEIGHT = 192
FOV_DEGREES = 90.0
FOCAL_PIXELS = WIDTH / (2 * math.tan(math.radians(FOV_DEGREES / 2)))
CAMERA_MOUNT = carla.Transform(carla.Location(x=.8, z=1.45), carla.Rotation(pitch=-4.0))
LIT_STATES = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow,
              carla.TrafficLightState.Green)


@dataclass(frozen=True)
class Approach:
    light_id: int
    signal_id: str
    road_id: int
    lane_id: int
    stop_s_m: float
    stop_waypoint: Any
    stations: tuple[tuple[float, Any], ...]


def braking_distance(speed_mps: float, comfortable_deceleration_mps2: float = 3.0,
                     perception_control_latency_s: float = .5,
                     stand_off_m: float = 2.0) -> float:
    """Return latency + constant-deceleration distance + stop-line stand-off."""
    if speed_mps < 0 or comfortable_deceleration_mps2 <= 0 or perception_control_latency_s < 0 or stand_off_m < 0:
        raise ValueError("Speed, deceleration, latency or stand-off is outside its valid range")
    return speed_mps * perception_control_latency_s + speed_mps ** 2 / (2 * comfortable_deceleration_mps2) + stand_off_m


def braking_table(speeds_mps=(3., 6., 9., 12.), deceleration=3., latency=.5, stand_off=2.):
    return [{"speed_mps": speed, "comfortable_deceleration_mps2": deceleration,
             "perception_control_latency_s": latency, "stop_line_stand_off_m": stand_off,
             "required_distance_m": braking_distance(speed, deceleration, latency, stand_off)}
            for speed in speeds_mps]


def project_world_points(points, camera_transform, width=WIDTH, height=HEIGHT, fov_degrees=FOV_DEGREES):
    """Project CARLA world locations to pixel centers using the RGB camera pose."""
    inverse = np.asarray(camera_transform.get_inverse_matrix(), dtype=np.float64)
    world = np.asarray([(point.x, point.y, point.z, 1.) for point in points], dtype=np.float64)
    camera = world @ inverse.T
    forward, right, up = camera[:, 0], camera[:, 1], camera[:, 2]
    focal = width / (2 * math.tan(math.radians(fov_degrees / 2)))
    safe_forward = np.where(forward > .2, forward, np.nan)
    pixels = np.stack((width / 2 + focal * right / safe_forward,
                       height / 2 - focal * up / safe_forward), axis=1)
    return pixels, forward


def projected_box(vertices, camera_transform, width=WIDTH, height=HEIGHT):
    """Return clipped XYXY, visible geometric fraction, and range for a light box."""
    pixels, forward = project_world_points(vertices, camera_transform, width, height)
    if not np.isfinite(pixels).all() or np.any(forward <= .2):
        return None
    low = pixels.min(axis=0)
    high = pixels.max(axis=0)
    raw_width, raw_height = high - low
    if raw_width <= 0 or raw_height <= 0:
        return None
    clipped_low = np.maximum(low, (0., 0.))
    clipped_high = np.minimum(high, (float(width), float(height)))
    clipped_size = np.maximum(0., clipped_high - clipped_low)
    fraction = float(np.prod(clipped_size) / (raw_width * raw_height))
    box = [int(math.floor(clipped_low[0])), int(math.floor(clipped_low[1])),
           int(math.ceil(clipped_high[0])), int(math.ceil(clipped_high[1]))]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return {"xyxy": box, "width_px": float(raw_width), "height_px": float(raw_height),
            "area_px2": float(raw_width * raw_height), "visible_frame_fraction": fraction,
            "nearest_forward_m": float(forward.min())}


def rgb_evidence(image_rgb, box):
    """Count basic lit-pixel color evidence in a projected single-lamp crop."""
    x0, y0, x1, y1 = box
    chip = image_rgb[max(0, y0 - 1):min(image_rgb.shape[0], y1 + 1),
                     max(0, x0 - 1):min(image_rgb.shape[1], x1 + 1)]
    if not chip.size:
        return {"crop_shape": [0, 0], "pixels": 0, "color_pixels": {"red": 0, "yellow": 0, "green": 0}}
    red, green, blue = chip.astype(np.int16).transpose(2, 0, 1)
    red_mask = (red >= 115) & (red - green >= 26) & (red - blue >= 34)
    green_mask = (green >= 105) & (green - red >= 18) & (green - blue >= 18)
    yellow_mask = ((red >= 125) & (green >= 90) & (red - blue >= 32)
                   & (green - blue >= 24) & ((red - green) >= -12) & ((red - green) <= 30))
    return {"crop_shape": [int(chip.shape[0]), int(chip.shape[1])], "pixels": int(chip.shape[0] * chip.shape[1]),
            "color_pixels": {"red": int(red_mask.sum()), "yellow": int(yellow_mask.sum()),
                             "green": int(green_mask.sum())}}


def route_approaches(world_map, lights, *, max_distance_m=64., sample_interval_m=2., target_distances=(12., 20., 30., 40., 60.)):
    """Choose mapped stop-line approaches with same-lane starts at target ranges."""
    selected = []
    for light in sorted(lights, key=lambda actor: (actor.get_opendrive_id(), actor.id)):
        try:
            signal_id = str(light.get_opendrive_id())
            stop_points = light.get_stop_waypoints()
        except RuntimeError:
            continue
        for stop in stop_points:
            if stop.is_junction:
                continue
            walked = []
            current = stop
            distance = 0.
            visited = set()
            while distance < max_distance_m:
                key = (current.road_id, current.lane_id, round(float(current.s), 2))
                if key in visited or (current.road_id, current.lane_id) != (stop.road_id, stop.lane_id):
                    break
                visited.add(key)
                walked.append((distance, current))
                previous = [waypoint for waypoint in current.previous(sample_interval_m)
                            if not waypoint.is_junction and waypoint.road_id == stop.road_id
                            and waypoint.lane_id == stop.lane_id]
                if not previous:
                    break
                next_point = min(previous, key=lambda waypoint: abs(
                    float(waypoint.s) - (float(current.s) - sample_interval_m)))
                delta = current.transform.location.distance(next_point.transform.location)
                if delta < .5:
                    break
                distance += delta
                current = next_point
            stations = []
            for target in target_distances:
                nearest = min(walked, key=lambda item: abs(item[0] - target))
                if abs(nearest[0] - target) <= sample_interval_m * 1.25:
                    stations.append(nearest)
            if len(stations) >= 3:
                selected.append(Approach(int(light.id), signal_id, int(stop.road_id), int(stop.lane_id),
                                         float(stop.s), stop, tuple(stations)))
    # A controlling signal may expose multiple stop waypoints. Keep distinct
    # incoming road/lane approaches while avoiding repeated stop-line aliases.
    unique = {}
    for approach in selected:
        key = (approach.signal_id, approach.road_id, approach.lane_id, round(approach.stop_s_m, 1))
        unique.setdefault(key, approach)
    return list(unique.values())


def _record_light(approach, light, station_m, rgb_frame, image, camera_transform,
                  speed_scenarios, town, rgb_path):
    """Serialize one synchronized capture. CARLA state is a training label only."""
    heads = []
    for head_index, box in enumerate(light.get_light_boxes()):
        vertices = box.get_world_vertices(carla.Transform())
        projection = projected_box(vertices, camera_transform)
        if projection is None:
            continue
        optics = rgb_evidence(rgb_frame, projection["xyxy"])
        braking_margins = {str(speed): station_m - braking_distance(speed) for speed in speed_scenarios}
        heads.append({"head_index": head_index, **projection,
                      "range_m": float(camera_transform.location.distance(box.location)), **optics,
                      "stop_line_distance_m": station_m,
                      "stop_line_braking_margin_m": braking_margins})
    return {"frame": int(image.frame), "timestamp_s": float(image.timestamp),
            "town": town, "light_id": approach.light_id, "signal_id": approach.signal_id,
            "road_id": approach.road_id, "lane_id": approach.lane_id,
            "stop_s_m": approach.stop_s_m, "station_m_before_stop": float(station_m),
            "camera_size_px": [WIDTH, HEIGHT], "camera_fov_degrees": FOV_DEGREES,
            "camera_mount_xyz_m": [CAMERA_MOUNT.location.x, CAMERA_MOUNT.location.y,
                                    CAMERA_MOUNT.location.z],
            "camera_mount_pitch_degrees": CAMERA_MOUNT.rotation.pitch,
            "speed_scenarios_mps": list(speed_scenarios),
            "simulator_state_label": str(light.get_state()).lower(), "heads": heads,
            "rgb_path": rgb_path}


def _camera_image(image_queue, world, town):
    frame = world.tick()
    while True:
        image = image_queue.get(timeout=5.)
        if image.frame == frame:
            break
        if image.frame > frame:
            raise RuntimeError(f"Camera frame {image.frame} advanced past world tick {frame}")
    bgra = np.frombuffer(image.raw_data, np.uint8).reshape((HEIGHT, WIDTH, 4))
    rgb = np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])
    return image, rgb


class _FrameWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index = 0

    def save(self, rgb):
        path = self.directory / f"frame_{self.index:06d}.png"
        self.index += 1
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr):
            raise OSError(f"Could not save {path}")
        return str(path)


def run_map(town, output, *, port=28480, max_lights=8, distances=(12., 20., 30., 40., 60.),
            speeds=(3., 6., 9., 12.), max_episode_attempts=250):
    """Capture ground-truth-labeled light approaches using the exact Model D RGB size."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "rgb").mkdir(exist_ok=True)
    rows, excluded = [], []
    with server(port, town, "dx12", "Low", output) as (client, _):
        world = client.get_world()
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = .05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        lights = list(world.get_actors().filter("traffic.traffic_light*"))
        approaches = route_approaches(world.get_map(), lights, max_distance_m=max(distances) + 2.,
                                      target_distances=distances)
        if not approaches:
            raise RuntimeError(f"No traffic-light stop-line approaches available in {town}")
        selected = approaches[:max_lights]
        light_by_id = {int(light.id): light for light in lights}
        writer = _FrameWriter(output / "rgb")
        actors = []
        original_states = {int(light.id): light.get_state() for light in lights}
        try:
            library = world.get_blueprint_library()
            vehicle_blueprint = library.find("vehicle.tesla.model3")
            camera_blueprint = library.find("sensor.camera.rgb")
            camera_blueprint.set_attribute("image_size_x", str(WIDTH))
            camera_blueprint.set_attribute("image_size_y", str(HEIGHT))
            camera_blueprint.set_attribute("fov", str(FOV_DEGREES))
            camera_blueprint.set_attribute("sensor_tick", "0.0")
            camera_blueprint.set_attribute("enable_postprocess_effects", "true")
            for approach in selected:
                light = light_by_id[approach.light_id]
                for station_m, waypoint in approach.stations:
                    transform = waypoint.transform
                    transform.location.z += .35
                    vehicle = world.try_spawn_actor(vehicle_blueprint, transform)
                    if vehicle is None:
                        excluded.append({"signal_id": approach.signal_id,
                                         "station_m_before_stop": station_m,
                                         "reason": "Tesla spawn point occupied"})
                        continue
                    actors.append(vehicle)
                    sensor_queue = queue.Queue()
                    camera = world.spawn_actor(camera_blueprint, CAMERA_MOUNT, attach_to=vehicle,
                                               attachment_type=carla.AttachmentType.Rigid)
                    actors.append(camera)
                    camera.listen(sensor_queue.put_nowait)
                    try:
                        # Discard sensor warm-up and require camera/world frame equality.
                        for _ in range(3):
                            _camera_image(sensor_queue, world, town)
                        for state in LIT_STATES:
                            light.set_state(state)
                            for _ in range(2):
                                image, rgb = _camera_image(sensor_queue, world, town)
                            actual_state = light.get_state()
                            if actual_state != state:
                                excluded.append({"signal_id": approach.signal_id,
                                                 "station_m_before_stop": station_m,
                                                 "requested_state": str(state).lower(),
                                                 "actual_state": str(actual_state).lower(),
                                                 "reason": "signal state did not persist to capture"})
                                continue
                            camera_transform = image.transform
                            rgb_path = writer.save(rgb)
                            rows.append(_record_light(approach, light, station_m, rgb, image,
                                                      camera_transform, speeds, town, rgb_path))
                    finally:
                        camera.stop()
                        camera.destroy()
                        actors.remove(camera)
                        vehicle.destroy()
                        actors.remove(vehicle)
                        world.tick()
            plan = {"status": "complete", "town": town, "carla_version": client.get_server_version(),
                    "checkpoint_input_size_px": [WIDTH, HEIGHT], "fov_degrees": FOV_DEGREES,
                    "camera_mount": {"x_m": CAMERA_MOUNT.location.x, "y_m": CAMERA_MOUNT.location.y,
                                     "z_m": CAMERA_MOUNT.location.z,
                                     "pitch_degrees": CAMERA_MOUNT.rotation.pitch},
                    "weather": "ClearNoon", "vehicle": "vehicle.tesla.model3",
                    "traffic": "none", "simulator_states_as_labels_only": True,
                    "training_or_policy_inference": False, "attempts": len(rows),
                    "approaches_selected": len(selected), "lights_in_map": len(lights),
                    "target_distances_m": list(distances), "speed_scenarios_mps": list(speeds),
                    "braking_model": {"deceleration_mps2": 3., "latency_s": .5, "stand_off_m": 2.,
                                      "table": braking_table(speeds)},
                    "excluded_attempts": excluded,
                    "routes": [{"signal_id": a.signal_id, "road_id": a.road_id,
                                "lane_id": a.lane_id, "stop_s_m": a.stop_s_m,
                                "captured_stations_m": [d for d, _ in a.stations]} for a in selected],
                    "captures": rows}
            (output / "visibility.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")
            return plan
        finally:
            for actor in reversed(actors):
                if actor.is_alive:
                    actor.destroy()
            for light in lights:
                light.set_state(original_states[int(light.id)])
            world.apply_settings(original)


def summarize_color_support(rows):
    grouped = {}
    for row in rows:
        state = row["simulator_state_label"]
        key = (row["signal_id"], row["road_id"], row["lane_id"],
               round(row["station_m_before_stop"], 1), state)
        count = grouped.setdefault(key, {"captures": 0, "visible_heads": 0, "head_height_px": [],
                                          "state_color_support_px_per_capture": [],
                                          "color_predictions": Counter()})
        count["captures"] += 1
        evidence = Counter()
        for head in row["heads"]:
            count["visible_heads"] += 1
            count["head_height_px"].append(head["height_px"])
            evidence.update(head["color_pixels"])
        expected_pixels = evidence.get(state, 0)
        prediction = (max(evidence, key=lambda color: (evidence[color], color))
                      if max(evidence.values(), default=0) >= 2 else "unknown")
        count["state_color_support_px_per_capture"].append(expected_pixels)
        count["color_predictions"][prediction] += 1
    summaries = []
    for (signal_id, road_id, lane_id, station, state), value in sorted(grouped.items()):
        support = value["state_color_support_px_per_capture"]
        summaries.append({"signal_id": signal_id, "road_id": road_id, "lane_id": lane_id,
                          "simulator_state_label": state, "station_m_before_stop": station,
                          "captures": value["captures"], "visible_heads": value["visible_heads"],
                          "median_projected_head_height_px": float(np.median(value["head_height_px"]))
                          if value["head_height_px"] else None,
                          "captures_with_at_least_two_matching_hue_pixels": sum(pixels >= 2 for pixels in support),
                          "median_matching_hue_pixels_across_projected_head_boxes": float(np.median(support)),
                          "color_prediction_counts_for_diagnostic_only": dict(value["color_predictions"])})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--town", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=28480)
    parser.add_argument("--max-lights", type=int, default=8)
    parser.add_argument("--summarize-existing", action="store_true",
                        help="Add 320 x 192 hue-support summaries to an existing visibility.json")
    parser.add_argument("--distances", type=float, nargs="+", default=(12., 20., 30., 40., 60.))
    parser.add_argument("--speeds", type=float, nargs="+", default=(3., 6., 9., 12.))
    args = parser.parse_args()
    if args.summarize_existing:
        path = args.output / "visibility.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["summary_by_signal_distance_and_state"] = summarize_color_support(result["captures"])
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Updated {path}")
        return
    result = run_map(args.town, args.output, port=args.port, max_lights=args.max_lights,
                     distances=args.distances, speeds=args.speeds)
    result["summary_by_distance_and_state"] = summarize_color_support(result["captures"])
    path = args.output / "visibility.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"town": result["town"], "lights": result["lights_in_map"],
                      "approaches": result["approaches_selected"], "captures": result["attempts"],
                      "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()
