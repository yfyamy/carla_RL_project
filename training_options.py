"""Stable names shared by Studio, run metadata and training workers."""

import math

ALGORITHMS = ("PPO", "TD3", "SAC", "DQN")
EARLY_STOP_ALGORITHMS = ALGORITHMS
SOURCES = {"DIO-54 CNN": "dio54", "CARLA Oracle": "oracle", "Legacy CARLA rays": "legacy"}
MAX_WORKERS = 8
MAX_PEDESTRIANS = 40
WEATHER_CHOICES = {
    "Map weather": "map", "Clear noon": "clear", "Overcast": "overcast", "Rain": "rain",
    "Heavy rain": "heavy_rain", "Sunset": "sunset", "Night": "night",
}
SIGNAL_CHOICES = {"Map cycles": "cycle", "Always green": "green", "Off": "off"}
DEFAULT_DIFFICULTY = {
    "weather": "map", "traffic_lights": "cycle", "pedestrians": 0,
    "pedestrian_crossing": 0, "red_light_penalty": 0.,
}
DIFFICULTY_PRESETS = {
    "Map defaults": (0, {}),
    "Clear roads": (0, {"weather": "clear", "traffic_lights": "off"}),
    "Local traffic": (6, {"weather": "clear", "red_light_penalty": 20.}),
    "Urban traffic": (16, {"weather": "clear", "pedestrians": 8,
                           "pedestrian_crossing": 15, "red_light_penalty": 25.}),
    "Rainy urban traffic": (16, {"weather": "rain", "pedestrians": 8,
                                 "pedestrian_crossing": 15, "red_light_penalty": 25.}),
}
STOP_MODES = {
    "Step budget": "budget",
    "Step budget or plateau": "budget_or_plateau",
    "Early stop only": "plateau",
}
EARLY_STOP_DEFAULTS = {"min_steps": 32768, "patience": 5, "min_improvement": 0.0}
LIGHTWEIGHT_REPLAY_PRESET = {
    "vector_envs": 8, "steps": 262144, "learning_rate": .0003, "gamma": .99, "batch": 256,
    "buffer": 100000, "warmup_steps": 2048, "eval_episodes": 24, "eval_every": 2048,
    "checkpoint_every": 65536, "stop_mode": "budget", "early_stop": {},
}


def difficulty_settings(values):
    if not isinstance(values, dict) or values.keys() - DEFAULT_DIFFICULTY.keys():
        raise ValueError("Difficulty must contain recognized scenario settings.")
    settings = {**DEFAULT_DIFFICULTY, **values}
    if settings["weather"] not in WEATHER_CHOICES.values() or settings["traffic_lights"] not in SIGNAL_CHOICES.values():
        raise ValueError("Choose a supported weather and traffic light setting.")
    for key, limit in (("pedestrians", MAX_PEDESTRIANS), ("pedestrian_crossing", 100)):
        value = settings[key]
        if type(value) is not int or not 0 <= value <= limit:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be an integer from 0 to {limit}.")
    penalty = settings["red_light_penalty"]
    if type(penalty) not in (int, float) or not 0. <= penalty <= 1000.:
        raise ValueError("Red-light penalty must be a finite value from 0 to 1,000.")
    if not settings["pedestrians"]:
        settings["pedestrian_crossing"] = 0
    if settings["traffic_lights"] != "cycle":
        settings["red_light_penalty"] = 0.
    return settings


def difficulty_summary(traffic, difficulty):
    for name, (vehicles, values) in DIFFICULTY_PRESETS.items():
        if traffic == vehicles and difficulty == difficulty_settings(values):
            return name
    return "Custom"


def validate_fast_oracle(value, backend, source, visual, traffic, difficulty):
    if type(value) is not bool:
        raise ValueError("Fast Oracle ticks must be true or false.")
    if value and (backend != "carla" or source != "oracle" or visual or traffic or difficulty["pedestrians"]):
        raise ValueError("Fast Oracle ticks require CARLA Oracle with visual training, vehicles, and pedestrians off.")
    return value


def stop_settings(mode, options):
    if mode not in STOP_MODES.values():
        raise ValueError("Choose a valid stopping mode.")
    if mode == "budget":
        return {}
    settings = {**EARLY_STOP_DEFAULTS, **options}
    if settings.keys() != EARLY_STOP_DEFAULTS.keys():
        raise ValueError("Unknown early-stopping setting.")
    for name in ("min_steps", "patience"):
        value = settings[name]
        if type(value) is not int or value < (1 if name == "patience" else 0):
            raise ValueError(f"Invalid early-stopping {name.replace('_', ' ')}.")
    threshold = settings["min_improvement"]
    if type(threshold) not in (float, int) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Minimum reward improvement must be finite and nonnegative.")
    return settings


class Plateau:
    """Count complete evaluations after warmup against the last meaningful improvement."""

    def __init__(self, settings):
        self.settings = settings
        self.reference = None
        self.stale = 0

    def observe(self, steps, score):
        if steps >= self.settings["min_steps"]:
            reward_gain = score[1] - self.reference[1] if self.reference else 0.
            if (self.reference is None or score[0] > self.reference[0]
                    or (score[0] == self.reference[0]
                        and reward_gain > 0 and reward_gain >= self.settings["min_improvement"])):
                self.reference = score
                self.stale = 0
            else:
                self.stale += 1
        return self.progress(steps)

    def progress(self, steps):
        patience = self.settings["patience"]
        return dict(steps=steps, min_steps=self.settings["min_steps"], eligible=steps >= self.settings["min_steps"],
                    stale=self.stale, patience=patience, remaining=max(0, patience - self.stale),
                    triggered=self.stale >= patience)


REWARD_DEFAULTS = {
    "progress_gain": 1.0, "max_speed_reward": 0.0, "lane_penalty": 0.12,
    "edge_penalty": 0.6, "heading_penalty": 0.08, "step_penalty": 0.01,
    "crash_penalty": 35.0, "off_road_penalty": 35.0, "goal_reward": 40.0,
    "timeout_penalty": 20.0,
}
TRAINING_FIELDS = [
    ("Run name", "name", "carla_ppo"), ("Training steps", "steps", "10000"),
    ("Rollout steps", "rollout", "128"), ("Batch size", "batch", "64"),
    ("Learning rate", "learning_rate", "0.0003"), ("Epochs", "epochs", "10"),
    ("Discount factor", "gamma", "0.999"), ("GAE lambda", "gae_lambda", "0.95"),
    ("Entropy coefficient", "entropy", "0.01"), ("Clip range", "clip", "0.2"),
    ("Save every (steps)", "checkpoint_every", "1024"),
    ("Evaluate every (steps)", "eval_every", "2048"),
    ("Evaluation episodes", "eval_episodes", "3"),
    ("Replay capacity", "buffer", "100000"), ("Replay warm-up steps", "warmup_steps", "1000"),
]
