"""Optional longitudinal limits for PPO driving with DIO-54 perception."""

from math import sqrt


class DioTrafficGuard:
    def __init__(self):
        self.brake_frames_left = 0
        self.signal_id = None
        self.pending_red = False

    def limit_acceleration(self, requested, steering, speed_mps, perception, near_junction, signal_gap=None):
        signal_id = perception.get("signal_id")
        if signal_id != self.signal_id:
            self.pending_red = False
            self.signal_id = signal_id
        signal = perception.get("signal")
        if signal == "red":
            self.pending_red = True
        elif signal == "green":
            self.pending_red = False
        if self.pending_red and signal_gap is not None and signal_gap > 0.:
            target_speed = sqrt(2.4 * max(0., signal_gap - 2.8))
            stop_limit = max(-1., min(1., .65 * (target_speed - speed_mps)))
            if signal_gap <= 3.1:
                stop_limit = min(stop_limit, -.65)
            requested = min(requested, stop_limit)

        hazard = perception["hazard"]
        pedestrian = perception["pedestrian"]
        if hazard == "blocked" or pedestrian == "in_path":
            self.brake_frames_left = 3
            return min(requested, -.80)
        if self.brake_frames_left:
            self.brake_frames_left -= 1
            return min(requested, -.45)
        if hazard == "uncertain" or pedestrian == "uncertain":
            speed_limit = 3.5
        else:
            speed_limit = max(4.0, 8.0 - 8. * abs(steering))
        if near_junction:
            speed_limit = min(speed_limit, 3.5)
        acceleration_limit = max(-.65, min(1., .20 + .65 * (speed_limit - speed_mps)))
        return min(requested, acceleration_limit)
