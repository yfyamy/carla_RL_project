"""Ground-truth signal metrics for assessment and supervised labels only."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SignalSample:
    """One decision-aligned observation of the route's controlling signal."""

    time_s: float
    phase: str
    front_distance_m: float
    speed_mps: float


class SignalAudit:
    """Measure a stop-line encounter without deciding or changing any control."""

    def __init__(self, stop_speed_mps=.15, wait_window_m=8., resume_limit_s=4.):
        self.stop_speed_mps = stop_speed_mps
        self.wait_window_m = wait_window_m
        self.resume_limit_s = resume_limit_s
        self.previous = None
        self.crossing_phase = None
        self.ambiguous_transition_crossing = False
        self.red_stop_distance_m = None
        self.green_time_s = None
        self.resume_time_s = None
        self.unnecessary_stop_seconds = 0.

    def observe(self, sample):
        if sample.phase not in ("red", "yellow", "green"):
            raise ValueError(f"Unexpected relevant traffic-light phase: {sample.phase!r}")
        prior = self.previous
        if prior is not None and sample.time_s <= prior.time_s:
            raise ValueError("Signal samples must have increasing simulation times")
        stopped = abs(sample.speed_mps) <= self.stop_speed_mps
        safely_before = 0. <= sample.front_distance_m <= self.wait_window_m
        waiting = stopped and safely_before and sample.phase == "red"
        if waiting:
            if self.red_stop_distance_m is None or sample.front_distance_m < self.red_stop_distance_m:
                self.red_stop_distance_m = sample.front_distance_m
        if prior is not None:
            if prior.front_distance_m > 0. >= sample.front_distance_m and self.crossing_phase is None:
                self.crossing_phase = sample.phase
                self.ambiguous_transition_crossing = prior.phase != sample.phase
            if self.red_stop_distance_m is not None and prior.phase != "green" and sample.phase == "green":
                if self.green_time_s is None:
                    self.green_time_s = sample.time_s
            if self.green_time_s is not None and self.resume_time_s is None and sample.phase == "green":
                if sample.speed_mps > .5 or sample.front_distance_m < 0.:
                    self.resume_time_s = sample.time_s - self.green_time_s
            if stopped and safely_before and sample.phase == prior.phase == "green":
                self.unnecessary_stop_seconds += sample.time_s - prior.time_s
        self.previous = sample
        return waiting

    def metrics(self):
        return {"red_light_violation": self.crossing_phase == "red" and not self.ambiguous_transition_crossing,
                "transition_crossing_unresolved": self.ambiguous_transition_crossing,
                "crossing_phase": self.crossing_phase, "red_stop_distance_m": self.red_stop_distance_m,
                "green_resumption_eligible": self.green_time_s is not None,
                "green_resume_seconds": self.resume_time_s,
                "green_resumption_success": self.resume_time_s is not None and self.resume_time_s <= self.resume_limit_s,
                "unnecessary_stop_seconds": self.unnecessary_stop_seconds,
                "last_signal_sample": asdict(self.previous) if self.previous is not None else None}
