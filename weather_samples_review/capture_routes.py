"""Map route interpolation and frame alignment for camera capture tools."""


import math
import queue
import time


def wrap_angle_rad(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def path_distances(path):
    if len(path) < 2:
        raise ValueError("lane path requires at least two points")
    out = [0.0]
    for a, b in zip(path, path[1:]):
        out.append(out[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return out


def sample_path(path, distances, station):
    """Interpolate (x, y, yaw_rad) at lane arclength station."""
    station = max(0.0, min(float(station), distances[-1]))
    lo = 0
    hi = len(distances) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if distances[mid] <= station:
            lo = mid
        else:
            hi = mid
    span = distances[hi] - distances[lo]
    t = 0.0 if span <= 1e-9 else (station - distances[lo]) / span
    a = path[lo]
    b = path[hi]
    dyaw = wrap_angle_rad(b[2] - a[2])
    return (
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        wrap_angle_rad(a[2] + t * dyaw),
    )


def wrap_degrees(value):
    return (value + 180.0) % 360.0 - 180.0


def waypoint_row(wp):
    t = wp.transform
    return {
        "x": float(t.location.x), "y": float(t.location.y), "z": float(t.location.z),
        "yaw_rad": math.radians(float(t.rotation.yaw)), "road_id": int(wp.road_id),
        "lane_id": int(wp.lane_id), "s_m": float(wp.s), "lane_width_m": float(wp.lane_width),
    }


def trace_lane(seed, max_length_m=90.0):
    path = [seed]
    total = 0.0
    for _ in range(int(max_length_m / 2.0) + 8):
        current = path[-1]
        candidates = [n for n in current.next(2.0)
                      if n.lane_id == seed.lane_id and not n.is_junction]
        if not candidates:
            break
        current_yaw = float(current.transform.rotation.yaw)
        chosen = min(candidates, key=lambda n: (abs(wrap_degrees(float(n.transform.rotation.yaw) - current_yaw)),
                                                abs(float(n.s) - float(current.s))))
        prev = current.transform.location
        nxt = chosen.transform.location
        step = math.hypot(float(nxt.x - prev.x), float(nxt.y - prev.y))
        if step < 0.5 or step > 4.0:
            break
        path.append(chosen)
        total += step
        if total >= max_length_m:
            break
    return path


def path_for_waypoints(waypoints):
    return [(float(w.transform.location.x), float(w.transform.location.y),
             math.radians(float(w.transform.rotation.yaw))) for w in waypoints]


def route_objects(route_doc):
    path = [tuple(float(v) for v in point) for point in route_doc["route_path"]]
    return path, path_distances(path)


def wait_exact_frame(image_queue, frame_number, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            frame, image = image_queue.get(timeout=max(0.05, deadline - time.monotonic()))
        except queue.Empty as exc:
            raise TimeoutError("camera did not return frame %d" % frame_number) from exc
        if frame < frame_number:
            continue
        if frame != frame_number:
            raise RuntimeError("camera frame mismatch: expected %d got %d" % (frame_number, frame))
        return image
    raise TimeoutError("camera did not return frame %d" % frame_number)
