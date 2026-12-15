"""Observation scaling shared by CARLA and lightweight PPO pretraining."""

from itertools import product

import numpy as np

LOOKAHEAD = np.array([2.0, 4.0, 8.0, 400.0 / 30.0])
GOAL_SCALE = 200.0
BASE_SPEED = 500.0 / 30.0
PERCEPTION_SIZE = 29
DISCRETE_ACTIONS = tuple(product((-.65, -.30, 0., .30, .65), (-.75, 0., .55)))
CAR_STATES = ("clear", "uncertain", "blocked")
PEDESTRIAN_STATES = ("outside", "uncertain", "in_path")
SIGNAL_STATES = (None, "unknown", "red", "yellow", "green")
SIGNAL_RANGE_M = 45.
