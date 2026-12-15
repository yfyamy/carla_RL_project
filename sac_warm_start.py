"""Behavior regularization for off-policy fine-tuning from a working checkpoint."""

from copy import deepcopy

import torch
from stable_baselines3 import SAC, TD3


class ActorAnchor:
    def __init__(self, *args, actor_anchor=0., **kwargs):
        self.actor_anchor = actor_anchor
        self.reference_actor = None
        super().__init__(*args, **kwargs)

    def anchor_loaded_actor(self):
        self.reference_actor = deepcopy(self.actor).eval().requires_grad_(False)

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Keep the critic warm-up while using the initialized actor to collect its data.
        return super()._sample_action(0 if self.reference_actor is not None else learning_starts,
                                      action_noise, n_envs)

    def train(self, gradient_steps, batch_size=64):
        if self.reference_actor is None:
            return super().train(gradient_steps, batch_size)

        def regularize_actor(_optimizer, _args, _kwargs):
            observations = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env).observations
            with torch.no_grad():
                reference = self.reference_actor._predict(observations, deterministic=True)
            action = self.actor._predict(observations, deterministic=True)
            penalty = (action - reference).square().mean()
            (self.actor_anchor * penalty).backward()
            self.logger.record("train/actor_anchor_loss", penalty.item())

        hook = self.actor.optimizer.register_step_pre_hook(regularize_actor)
        try:
            return super().train(gradient_steps, batch_size)
        finally:
            hook.remove()

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["reference_actor"]


class AnchoredSAC(ActorAnchor, SAC):
    def anchor_loaded_actor(self):
        super().anchor_loaded_actor()
        # Explore locally around the archived action mean during warm-up.
        with torch.no_grad():
            self.actor.log_std.weight.zero_()
            self.actor.log_std.bias.fill_(-2.4)


class AnchoredTD3(ActorAnchor, TD3):
    def anchor_loaded_actor(self):
        super().anchor_loaded_actor()
        self.actor_target.load_state_dict(self.actor.state_dict())
