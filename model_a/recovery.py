"""Training-only demonstrations and supervised steering for Model A."""

from collections import Counter
from copy import deepcopy
import math

import numpy as np
import torch
from torch.nn import functional as F

from .environment import InvalidCapture, Start


def teacher_action(env):
    # Pure pursuit toward the route center ahead of the car.
    station = min(env.route.length, env.progress + 4.5 + .45 * max(0., env.speed))
    point = np.array([np.interp(station, env.route.stations, env.route.points[:, axis])
                      for axis in range(2)])
    delta = point - env.position
    right = env.transform.get_right_vector()
    curvature = 2. * (right.x * delta[0] + right.y * delta[1]) / max(1., delta @ delta)
    angle = math.degrees(math.atan(2.875 * curvature))
    steering = np.clip(angle / env.wheel_steer_degrees, -.28, .28)
    acceleration = np.clip(.20 + .11 * (5. - env.speed), -.4, .58)
    return np.asarray((steering, acceleration), dtype=np.float32)


def collect(env, output, seed):
    rng = np.random.default_rng(seed)
    routes = env.catalog["train"]["straight"]
    indices = rng.choice(len(routes), min(32, len(routes)), replace=False)
    poses = ((-.75, -8.), (.75, 8.), (-.65, 5.), (.65, -5.), (0., 0.))
    rgb, navigation, steering, route_groups = [], [], [], []
    outcomes = Counter()
    attempts = []
    for index in indices:
        for lateral, yaw in poses:
            route = routes[index]
            pending = []
            try:
                obs, _ = env.reset(options={"fixed_trip": Start(route, lateral, yaw)})
                while True:
                    action = teacher_action(env)
                    # Prioritize the recovery segment while retaining a balanced straight-driving sample.
                    if env.progress < 14. or env.steps % 3 == 0:
                        pending.append((obs["rgb"], obs["navigation"], action[0]))
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        outcome = info["outcome"]
                        break
            except InvalidCapture:
                outcome = "invalid"
            outcomes[outcome] += 1
            attempts.append({"route": route.id, "offset_m": lateral, "yaw_deg": yaw,
                             "outcome": outcome, "samples": len(pending) if outcome == "goal" else 0})
            if outcome == "goal":
                for image, nav, steer in pending:
                    rgb.append(image)
                    navigation.append(nav)
                    steering.append(steer)
                    route_groups.append(int(index))
        print(f"Teacher routes {len(attempts) // len(poses)}/{len(indices)} {dict(outcomes)}", flush=True)
    if outcomes["goal"] < .8 * len(attempts) or len(rgb) < 1500:
        raise RuntimeError(f"Insufficient successful recovery demonstrations: {dict(outcomes)}")
    np.savez(output / "demonstrations.npz", rgb=np.asarray(rgb), navigation=np.asarray(navigation),
             steering=np.asarray(steering), route_group=np.asarray(route_groups))
    return {"samples": len(rgb), "outcomes": dict(outcomes), "attempts": attempts,
            "train_route_groups": len(indices)}


class SteeringWarmStart:
    def __init__(self, model, dataset, seed):
        self.policy = model.policy
        with np.load(dataset, allow_pickle=False) as data:
            self.rgb = data["rgb"]
            self.navigation = data["navigation"]
            self.steering = data["steering"]
            groups = data["route_group"]
        self.rng = np.random.default_rng(seed)
        shuffled = self.rng.permutation(np.unique(groups))
        is_validation = np.isin(groups, shuffled[:max(1, len(shuffled) // 5)])
        self.training = np.flatnonzero(~is_validation)
        self.validation = np.flatnonzero(is_validation)
        if not len(self.training) or not len(self.validation):
            raise ValueError("Steering supervision needs multiple training route windows")
        self.acceleration = np.empty(len(groups), dtype=np.float32)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)

    def predict(self, rows):
        obs = {key: torch.as_tensor(value[rows], device=self.policy.device)
               for key, value in (("rgb", self.rgb), ("navigation", self.navigation))}
        return self.policy.get_distribution(obs).distribution.mean

    def error(self, rows, prediction):
        target = torch.as_tensor(self.steering[rows], device=self.policy.device)
        return F.mse_loss(prediction[:, 0], target)

    def validate(self):
        with torch.no_grad():
            predictions = torch.cat([self.predict(batch)[:, 0]
                                     for batch in self.validation_batches]).cpu().numpy()
        targets = self.steering[self.validation]
        active = np.abs(targets) >= .015
        return {"rmse": float(np.sqrt(np.mean((predictions - targets) ** 2))),
                "steering_sign_accuracy": float(np.mean(
                    np.sign(predictions[active]) == np.sign(targets[active]))) if active.any() else None}

    def fit(self):
        self.validation_batches = batches(self.validation)
        start = self.validate()
        for batch in batches(np.arange(len(self.steering))):
            with torch.no_grad():
                self.acceleration[batch] = self.predict(batch)[:, 1].cpu().numpy()
        best, best_parameters = start, deepcopy(self.policy.state_dict())
        epochs = []
        for epoch in range(20):
            for batch in batches(self.rng.permutation(self.training)):
                prediction = self.predict(batch)
                acceleration = torch.as_tensor(self.acceleration[batch], device=self.policy.device)
                loss = 64. * self.error(batch, prediction) + F.mse_loss(prediction[:, 1], acceleration)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.)
                self.optimizer.step()
            score = self.validate()
            epochs.append(score)
            if score["rmse"] < best["rmse"]:
                best, best_parameters = score, deepcopy(self.policy.state_dict())
        self.policy.load_state_dict(best_parameters)
        with torch.no_grad():
            self.policy.log_std.copy_(self.policy.log_std.new_tensor([math.log(.065), math.log(.16)]))
        self.policy.optimizer.state.clear()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=8e-5)
        return {"before": start, "after": best, "epochs": epochs,
                "training_samples": len(self.training), "validation_samples": len(self.validation)}

    def anchor(self, steps):
        weight = max(0., 1. - steps / 32768)
        if not weight:
            return None
        errors = []
        for _ in range(4):
            batch = self.rng.choice(self.training, 128, replace=False)
            error = self.error(batch, self.predict(batch))
            self.optimizer.zero_grad(set_to_none=True)
            (64. * weight * error).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.)
            # Adam normalizes gradient magnitude. Decay its step size as well.
            self.optimizer.param_groups[0]["lr"] = 8e-5 * weight
            self.optimizer.step()
            errors.append(float(error.detach().cpu()))
        return {"weight": weight, "steering_mse": float(np.mean(errors))}


def batches(rows):
    return [rows[start:start + 128] for start in range(0, len(rows), 128)]
