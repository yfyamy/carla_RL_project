"""Batched lane-following pretraining with a simple bicycle dynamics model."""

import numpy as np
from gymnasium.spaces import Box, Discrete
from stable_baselines3.common.vec_env import VecEnv

from driving_contract import BASE_SPEED, DISCRETE_ACTIONS, GOAL_SCALE, LOOKAHEAD, PERCEPTION_SIZE
from policy import ACTIONS


class LightweightDriving(VecEnv):
    render_mode = None
    delta = .20
    wheelbase = 2.85

    def __init__(self, count, config):
        discrete = config.get("algorithm") == "DQN"
        self.action_table = np.asarray(DISCRETE_ACTIONS, dtype=np.float32) if discrete else None
        super().__init__(count, Box(-1., 1., (PERCEPTION_SIZE,), dtype=np.float32),
                         Discrete(len(DISCRETE_ACTIONS)) if discrete else ACTIONS)
        self.config = config
        self.generators = [np.random.default_rng(config["seed"] + lane) for lane in range(count)]
        self.state = np.zeros((10, count), dtype=np.float32)
        (self.position, self.offset, self.heading, self.speed, self.steering, self.curvature,
         self.width, self.traction, self.returns, self.furthest) = self.state
        self.steps = np.zeros(count, dtype=np.int32)
        self.idle = np.zeros_like(self.steps)
        self.anchor = np.zeros_like(self.position)
        self.phase = "Training"
        self.trips = np.zeros_like(self.steps)

    def _reset_lanes(self, lanes):
        if not lanes.size:
            return
        self.state[:, lanes] = 0
        self.steps[lanes] = self.idle[lanes] = 0
        self.anchor[lanes] = 0
        self.trips[lanes] += 1
        draws = np.asarray([self.generators[lane].uniform(-1, 1, 5) for lane in lanes], dtype=np.float32).T
        self.offset[lanes] = draws[0] * .35
        self.heading[lanes] = draws[1] * .10
        self.curvature[lanes] = np.where(abs(draws[2]) < .25, 0., draws[2] * .045)
        self.width[lanes] = 3.5 + draws[3] * .45
        self.traction[lanes] = 1. + draws[4] * .20

    def reset(self):
        for index, seed in enumerate(self._seeds):
            if seed is not None:
                self.generators[index] = np.random.default_rng(seed)
        self._reset_seeds()
        self._reset_lanes(np.arange(self.num_envs))
        return self._observation()

    def _observation(self):
        observation = np.zeros((self.num_envs, PERCEPTION_SIZE), dtype=np.float32)
        remaining = self.config["goal"] - self.position
        observation[:, 0] = self.speed / BASE_SPEED
        observation[:, 1] = self.steering
        observation[:, 2] = self.heading / np.pi
        observation[:, 3] = self.offset / self.width
        observation[:, 4] = remaining / GOAL_SCALE
        distance = np.minimum(np.maximum(0., remaining[:, None]), LOOKAHEAD)
        turn = distance * self.curvature[:, None]
        forward = distance * np.sinc(turn / np.pi)
        right = (distance * .5 * turn * np.sinc(turn / (2. * np.pi))**2) - self.offset[:, None]
        sine, cosine = np.sin(self.heading[:, None]), np.cos(self.heading[:, None])
        observation[:, 5:13:2] = (right * cosine - forward * sine) / LOOKAHEAD[-1]
        observation[:, 6:13:2] = (right * sine + forward * cosine) / LOOKAHEAD[-1]
        observation[:, 13:17] = self.width[:, None] * (2. / 21.)
        # Clear road, no pedestrian and no signal. Match CARLA's one-hot slot layout.
        observation[:, [17, 20, 23, 28]] = 1.
        return np.clip(observation, -1., 1., out=observation)

    def controller_actions(self):
        """Track the lane at moderate speed to bootstrap exploration."""
        curvature = self.curvature - .34 * self.heading - .12 * self.offset
        steering = np.arctan(self.wheelbase * curvature) * (1. + .004 * self.speed**2) / .59
        acceleration = .19 * (6.5 - self.speed) + .32
        return np.column_stack((np.clip(steering, -.85, .85), np.clip(acceleration, -.65, .65)))

    def step_async(self, actions):
        self.actions = (np.clip(actions, -1., 1.) if self.action_table is None
                        else self.action_table[np.asarray(actions).reshape(self.num_envs)])

    def step_wait(self):
        steer, accel = self.actions.T
        self.steering[:] = steer
        self.speed[:] = np.clip(self.speed + self.delta * (self.traction * (3.2 * np.maximum(accel, 0.)
                            + 6.0 * np.minimum(accel, 0.)) - .16 * self.speed), 0., BASE_SPEED * 1.2)
        distance = self.speed * self.delta
        progress = distance * np.cos(self.heading) / np.maximum(.65, 1. - self.curvature * self.offset)
        previous = self.position.copy()
        self.position += progress
        self.offset += distance * np.sin(self.heading)
        wheel_angle = steer * .59 * self.traction / (1. + .004 * self.speed**2)
        self.heading += distance * np.tan(wheel_angle) / self.wheelbase - self.curvature * progress
        self.heading[:] = (self.heading + np.pi) % (2 * np.pi) - np.pi
        self.steps += 1

        weight = self.config["rewards"]
        gained = np.maximum(0., self.position - self.furthest)
        np.maximum(self.furthest, self.position, out=self.furthest)
        advanced = self.furthest >= self.anchor + .2
        self.idle += 1
        self.idle[advanced] = 0
        self.anchor[advanced] = self.furthest[advanced]
        lateral = np.abs(self.offset) / self.width
        edge = np.clip((lateral - .25) * 4., 0., 1.)
        reward = weight["progress_gain"] * (np.minimum(gained / 3.3, .5)
                                           + np.clip((self.position - previous) / 3.3, -.25, 0.))
        reward -= (weight["lane_penalty"] * np.minimum(lateral, 2.)**2
                   + weight["edge_penalty"] * edge**2
                   + weight["heading_penalty"] * np.minimum(1., np.abs(self.heading) / (np.pi / 2.))**2
                   + weight["step_penalty"])
        off_road = lateral >= .72
        goal = (~off_road) & (self.config["goal"] - self.position < 2.5) & (lateral < .55)
        timeout = (~(goal | off_road)) & ((self.steps >= self.config["max_steps"]) | (self.idle >= 50))
        done = off_road | goal | timeout
        reward[off_road] -= weight["off_road_penalty"]
        reward[goal] += weight["goal_reward"]
        reward[timeout] -= weight["timeout_penalty"]
        reward[(~done) & (self.speed >= BASE_SPEED * .98)] += weight["max_speed_reward"]
        self.returns += reward
        info = [{} for _ in range(self.num_envs)]
        terminal = np.flatnonzero(done)
        observation = self._observation()
        for lane in terminal:
            reason = ("Off road" if off_road[lane] else "Goal reached" if goal[lane]
                      else "Time limit" if self.steps[lane] >= self.config["max_steps"] else "Stalled")
            row = self._telemetry(lane, reason)
            info[lane] = {**row, "TimeLimit.truncated": bool(timeout[lane]),
                          "terminal_observation": observation[lane].copy(),
                          "episode": {"r": row["return"], "l": row["length"]}}
        if terminal.size:
            self._reset_lanes(terminal)
            observation[terminal] = self._observation()[terminal]
        return observation, reward.astype(np.float32, copy=False), done, info

    def _telemetry(self, lane, reason):
        return {"map": "Procedural roads", "trip": int(self.trips[lane]), "reason": reason,
                "speed": float(self.speed[lane]) * 3.6, "progress": float(self.position[lane]),
                "remaining": float(self.config["goal"] - self.position[lane]),
                "length": int(self.steps[lane]), "return": float(self.returns[lane]),
                "is_success": reason == "Goal reached", "lane": float(self.offset[lane]), "worker": int(lane) + 1}

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "set_training_phase":
            self.phase = args[0]
            return [None for _ in self._get_indices(indices)]
        if method_name == "training_view":
            return [self._telemetry(lane, "Driving") for lane in list(self._get_indices(indices))[:4]]
        raise AttributeError(method_name)


def initialize_actor(model, config):
    """Bootstrap exploration from a lane controller before reinforcement learning."""
    import torch

    algorithm = config.get("algorithm", "PPO")
    examples = LightweightDriving(2048, config)
    examples.reset()
    rng = np.random.default_rng(config["seed"])
    examples.offset[:] = rng.uniform(-1.4, 1.4, examples.num_envs)
    examples.heading[:] = rng.uniform(-.34, .34, examples.num_envs)
    examples.speed[:] = rng.uniform(0., 12., examples.num_envs)
    examples.position[:] = rng.uniform(0., config["goal"] - 2.5, examples.num_envs)
    features = torch.as_tensor(examples._observation(), device=model.device)
    actions = torch.as_tensor(examples.controller_actions(), device=model.device)
    policy = model.policy
    discrete_targets = None
    if algorithm == "DQN":
        action_table = torch.as_tensor(examples.action_table, device=model.device)
        discrete_targets = (actions[:, None] - action_table).square().sum(dim=2).argmin(dim=1)
    optimizer = torch.optim.Adam(policy.parameters(), lr=.003)
    for _ in range(20):
        for indexes in rng.permutation(examples.num_envs).reshape(-1, 256):
            observations = features[indexes]
            if discrete_targets is not None:
                loss = torch.nn.functional.cross_entropy(policy.q_net(observations), discrete_targets[indexes])
            else:
                if algorithm == "SAC":
                    predicted = policy.actor(observations, deterministic=True)
                elif algorithm == "TD3":
                    predicted = policy.actor(observations)
                else:
                    latent = policy.mlp_extractor.forward_actor(policy.extract_features(observations))
                    predicted = policy.action_net(latent)
                loss = torch.nn.functional.mse_loss(predicted, actions[indexes])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        if algorithm == "PPO":
            policy.log_std.fill_(np.log(.23))
        elif algorithm == "SAC":
            policy.actor.log_std.weight.zero_()
            policy.actor.log_std.bias.fill_(np.log(.23))
        elif algorithm == "TD3":
            policy.actor_target.load_state_dict(policy.actor.state_dict())
        elif algorithm == "DQN":
            policy.q_net_target.load_state_dict(policy.q_net.state_dict())
