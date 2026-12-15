"""Conservative PPO with stage-specific reference-policy protection."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable, Mapping

import gymnasium
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch import nn
from torch.nn import functional as F
from torch.distributions import kl_divergence


@dataclass
class ProtectedPPODiagnostics:
    reference_kl: float = float("nan")
    ppo_approx_kl: float = float("nan")
    clip_fraction: float = float("nan")
    critic_explained_variance: float = float("nan")
    rollback: bool = False


class ProtectedPPO(PPO):
    """PPO with analytic reference KL, separate learning rates and rollback."""

    def __init__(self, *args, visual_lr: float = 1e-5, actor_lr: float = 3e-5,
                 critic_lr: float = 3e-4, reference_kl_coefficient: float = .05,
                 reference_kl_target: float = .01, max_reference_kl: float = .10,
                 **kwargs):
        if min(visual_lr, actor_lr, critic_lr) <= 0:
            raise ValueError("Learning rates must be positive")
        if reference_kl_coefficient < 0 or reference_kl_target <= 0 or max_reference_kl <= 0:
            raise ValueError("KL coefficient and thresholds must be positive")
        self.visual_lr = float(visual_lr)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.reference_kl_coefficient = float(reference_kl_coefficient)
        self.reference_kl_target = float(reference_kl_target)
        self.max_reference_kl = float(max_reference_kl)
        self.reference_policy = None
        self.last_protected_diagnostics = ProtectedPPODiagnostics()
        self._protected_optimizer_groups = False
        super().__init__(*args, **kwargs)
        if hasattr(self, "policy"):
            self._configure_optimizer_groups()
            self._protected_optimizer_groups = True

    def _setup_model(self) -> None:
        super()._setup_model()
        if getattr(self, "_protected_optimizer_groups", False):
            self._configure_optimizer_groups()
        if self.reference_policy is not None:
            self.reference_policy.to(self.device).eval().requires_grad_(False)

    @classmethod
    def load(cls, *args, **kwargs):
        """Load legacy one-group optimizers before splitting them for Urban PPO."""
        model = super().load(*args, **kwargs)
        model._configure_optimizer_groups()
        model._protected_optimizer_groups = True
        if model.reference_policy is not None:
            model.reference_policy.to(model.device).eval().requires_grad_(False)
        return model

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "reference_policy"]

    def _configure_optimizer_groups(self) -> None:
        """Split shared-policy parameters into visual, actor and critic groups."""
        policy = self.policy
        visual = list(policy.features_extractor.vision.parameters())
        actor = list(policy.features_extractor.navigation.parameters())
        actor += list(policy.mlp_extractor.policy_net.parameters())
        actor += list(policy.action_net.parameters())
        if getattr(policy, "log_std", None) is not None:
            actor.append(policy.log_std)
        critic = list(policy.mlp_extractor.value_net.parameters())
        critic += list(policy.value_net.parameters())
        groups_params = (visual, actor, critic)
        assigned = [id(parameter) for group in groups_params for parameter in group]
        expected = [id(parameter) for parameter in policy.parameters() if parameter.requires_grad]
        if len(assigned) != len(set(assigned)) or set(assigned) != set(expected):
            raise ValueError("Policy has shared or unclassified trainable parameters")
        old = policy.optimizer
        if len(old.param_groups) == 3 and all(
            {id(parameter) for parameter in current["params"]} ==
            {id(parameter) for parameter in expected_group}
            for current, expected_group in zip(old.param_groups, groups_params)
        ):
            return
        rates = (self.visual_lr, self.actor_lr, self.critic_lr)
        groups = [{"params": parameters, "lr": rate}
                  for parameters, rate in zip(groups_params, rates)]
        defaults = {key: value for key, value in old.defaults.items() if key != "lr"}
        optimizer = type(old)(groups, lr=self.actor_lr, **defaults)
        for parameter, state in old.state.items():
            optimizer.state[parameter] = state
        policy.optimizer = optimizer

    def attach_reference(self, reference_policy: nn.Module | None = None) -> None:
        """Copy and freeze this stage's reference policy."""
        source = self.policy if reference_policy is None else reference_policy
        self.reference_policy = copy.deepcopy(source).to(self.device).eval()
        self.reference_policy.set_training_mode(False)
        self.reference_policy.requires_grad_(False)

    def reference_kl(self, observations: Mapping[str, torch.Tensor], *,
                     differentiable: bool = False) -> torch.Tensor:
        if self.reference_policy is None:
            raise RuntimeError("Attach a frozen stage reference first")
        was_training = self.policy.training
        self.policy.set_training_mode(False)
        self.reference_policy.set_training_mode(False)
        try:
            with torch.no_grad():
                reference = self.reference_policy.get_distribution(observations)
            grad_context = torch.enable_grad() if differentiable else torch.no_grad()
            with grad_context:
                current = self.policy.get_distribution(observations)
                divergence = kl_divergence(reference.distribution, current.distribution)
        except (AttributeError, NotImplementedError) as error:
            raise TypeError("Analytic reference KL requires diagonal Gaussian actions") from error
        finally:
            if was_training:
                self.policy.set_training_mode(True)
        if divergence.ndim > 1:
            divergence = divergence.sum(dim=-1)
        return divergence.mean()

    @staticmethod
    def _snapshot(module: nn.Module, optimizer: torch.optim.Optimizer):
        return copy.deepcopy(module.state_dict()), copy.deepcopy(optimizer.state_dict())

    @staticmethod
    def _restore(module: nn.Module, optimizer: torch.optim.Optimizer, snapshot) -> None:
        module.load_state_dict(snapshot[0], strict=True)
        optimizer.load_state_dict(snapshot[1])
        optimizer.zero_grad(set_to_none=True)

    def guarded_auxiliary_step(self, loss: torch.Tensor,
                               optimizer: torch.optim.Optimizer,
                               observations: Mapping[str, torch.Tensor],
                               *, on_policy: Mapping[str, torch.Tensor] | None = None,
                               max_reference_kl: float | None = None) -> dict:
        """Rollback an auxiliary encoder step if it is nonfinite or breaks KL cap."""
        if self.reference_policy is None:
            raise RuntimeError("Attach a frozen stage reference first")
        cap = self.max_reference_kl if max_reference_kl is None else float(max_reference_kl)
        snapshot = self._snapshot(self.policy, optimizer)
        if not torch.isfinite(loss).all():
            self._restore(self.policy, optimizer, snapshot)
            return {"applied": False, "reason": "nonfinite_loss", "reference_kl": None}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [parameter.grad for group in optimizer.param_groups
                     for parameter in group["params"] if parameter.grad is not None]
        if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
            self._restore(self.policy, optimizer, snapshot)
            return {"applied": False, "reason": "missing_or_nonfinite_gradient", "reference_kl": None}
        optimizer.step()
        divergences = {"demonstration_reference_kl": float(self.reference_kl(observations))}
        if on_policy is not None:
            divergences["rollout_reference_kl"] = float(self.reference_kl(on_policy))
        finite = all(np.isfinite(value) for value in divergences.values())
        divergence = max(divergences.values()) if finite else None
        divergences = {name: value if np.isfinite(value) else None for name, value in divergences.items()}
        if divergence is None or divergence > cap:
            self._restore(self.policy, optimizer, snapshot)
            return {"applied": False, "reason": "reference_kl_cap", "reference_kl": divergence, **divergences}
        return {"applied": True, "reference_kl": divergence, **divergences}

    def train(self) -> None:
        if self.reference_policy is None:
            self.attach_reference()
        policy = self.policy
        transaction = self._snapshot(policy, policy.optimizer)
        previous_update_count = self._n_updates
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        for group, rate in zip(policy.optimizer.param_groups,
                               (self.visual_lr, self.actor_lr, self.critic_lr)):
            group["lr"] = rate
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = (self.clip_range_vf(self._current_progress_remaining)
                         if self.clip_range_vf is not None else None)
        entropy_losses, pg_losses, value_losses = [], [], []
        clip_fractions, reference_kls, approx_kls = [], [], []
        continue_training = True
        rolled_back = False
        last_loss = torch.zeros((), device=self.device)

        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                actions = batch.actions
                if isinstance(self.action_space, gymnasium.spaces.Discrete):
                    actions = actions.long().flatten()
                values, log_prob, entropy = policy.evaluate_actions(batch.observations, actions)
                values = values.flatten()
                advantages = batch.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - batch.old_log_prob)
                policy_loss = -torch.minimum(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                ).mean()
                clip_fractions.append(float((torch.abs(ratio - 1) > clip_range).float().mean().detach()))
                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = batch.old_values + torch.clamp(
                        values - batch.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(batch.returns, values_pred)
                entropy_loss = -entropy.mean() if entropy is not None else log_prob.mean()
                divergence = self.reference_kl(batch.observations, differentiable=True)
                reference_kls.append(float(divergence.detach()))
                with torch.no_grad():
                    log_ratio = log_prob - batch.old_log_prob
                    approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
                    approx_kls.append(float(approx_kl))
                if self.target_kl is not None and float(approx_kl) > 1.5 * self.target_kl:
                    continue_training = False
                    break

                loss = (policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                        + self.reference_kl_coefficient * divergence)
                if not torch.isfinite(loss):
                    rolled_back = True
                    break
                policy.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(parameter.grad is not None and
                       not torch.isfinite(parameter.grad).all() for parameter in policy.parameters()):
                    rolled_back = True
                    break
                torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()
                post_kl = float(self.reference_kl(batch.observations))
                reference_kls.append(post_kl)
                if not np.isfinite(post_kl) or post_kl > self.max_reference_kl:
                    rolled_back = True
                    break
                pg_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropy_losses.append(float(entropy_loss.detach()))
                last_loss = loss.detach()
            self._n_updates += 1
            if rolled_back or not continue_training:
                break

        if rolled_back:
            self._restore(policy, policy.optimizer, transaction)
            self._n_updates = previous_update_count
            if reference_kls and (not np.isfinite(reference_kls[-1]) or reference_kls[-1] > self.max_reference_kl):
                self.reference_kl_coefficient = min(self.reference_kl_coefficient * 2., 100.)
        else:
            mean_kl = float(np.mean(reference_kls)) if reference_kls else 0.0
            if mean_kl > 1.5 * self.reference_kl_target:
                self.reference_kl_coefficient = min(self.reference_kl_coefficient * 2., 100.)
            elif mean_kl < self.reference_kl_target / 1.5:
                self.reference_kl_coefficient = max(self.reference_kl_coefficient / 2., 1e-5)

        explained = explained_variance(self.rollout_buffer.values.flatten(),
                                       self.rollout_buffer.returns.flatten())
        self.logger.record("train/reference_kl",
                           float(np.mean(reference_kls)) if reference_kls else float("nan"))
        self.logger.record("train/reference_kl_coefficient", self.reference_kl_coefficient)
        self.logger.record("train/approx_kl", float(np.mean(approx_kls)) if approx_kls else float("nan"))
        self.logger.record("train/clip_fraction", float(np.mean(clip_fractions)) if clip_fractions else float("nan"))
        self.logger.record("train/policy_gradient_loss", float(np.mean(pg_losses)) if pg_losses else float("nan"))
        self.logger.record("train/value_loss", float(np.mean(value_losses)) if value_losses else float("nan"))
        self.logger.record("train/entropy_loss", float(np.mean(entropy_losses)) if entropy_losses else float("nan"))
        self.logger.record("train/loss", float(last_loss))
        self.logger.record("train/explained_variance", explained)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("train/rollback", int(rolled_back))
        self.last_protected_diagnostics = ProtectedPPODiagnostics(
            reference_kl=float(np.mean(reference_kls)) if reference_kls else float("nan"),
            ppo_approx_kl=float(np.mean(approx_kls)) if approx_kls else float("nan"),
            clip_fraction=float(np.mean(clip_fractions)) if clip_fractions else float("nan"),
            critic_explained_variance=float(explained), rollback=rolled_back)


def pretrain_critic(policy, training_batches: Iterable[tuple[Mapping, torch.Tensor]],
                    validation_batches: Iterable[tuple[Mapping, torch.Tensor]], *,
                    epochs: int = 5, learning_rate: float = 3e-4,
                    max_grad_norm: float = 1.0) -> dict:
    """Train critic-only layers from student-policy bootstrapped return batches.

    Training targets must already handle terminal states, truncation and
    bootstrapping. Validation batches must come from separate student rollouts.
    The visual encoder and actor stay frozen.
    """
    if epochs < 1 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    training_batches = list(training_batches)
    validation_batches = list(validation_batches)
    policy.set_training_mode(False)
    critic = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    actor = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    if getattr(policy, "log_std", None) is not None:
        actor.append(policy.log_std)
    frozen = list(policy.features_extractor.parameters()) + actor
    flags = [parameter.requires_grad for parameter in frozen]
    for parameter in frozen:
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(critic, lr=learning_rate)

    def score(batches):
        scores = []
        with torch.no_grad():
            for observations, targets in batches:
                obs, _ = policy.obs_to_tensor(observations)
                features = policy.extract_features(obs, policy.vf_features_extractor)
                latent = policy.mlp_extractor.forward_critic(features)
                values = policy.value_net(latent).flatten()
                target = torch.as_tensor(targets, device=values.device, dtype=values.dtype).flatten()
                scores.append(float(F.mse_loss(values, target)))
        return float(np.mean(scores)) if scores else float("nan")

    @torch.no_grad()
    def actor_means(batches):
        means = []
        for observations, _ in batches:
            obs, _ = policy.obs_to_tensor(observations)
            means.append(policy.get_distribution(obs).distribution.mean.detach().cpu().clone())
        return means

    before = score(validation_batches)
    actor_before = actor_means(validation_batches)
    losses = []
    for _ in range(epochs):
        for observations, targets in training_batches:
            obs, _ = policy.obs_to_tensor(observations)
            with torch.no_grad():
                features = policy.extract_features(obs, policy.vf_features_extractor)
            values = policy.value_net(policy.mlp_extractor.forward_critic(features)).flatten()
            target = torch.as_tensor(targets, device=values.device, dtype=values.dtype).flatten()
            loss = F.mse_loss(values, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Critic pretraining produced a nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic, max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
    after = score(validation_batches)
    actor_after = actor_means(validation_batches)
    for parameter, flag in zip(frozen, flags):
        parameter.requires_grad_(flag)
    actor_unchanged = (len(actor_before) == len(actor_after) and
                       all(torch.equal(before, after) for before, after in zip(actor_before, actor_after)))
    if not actor_unchanged:
        raise RuntimeError("Critic pretraining changed actor outputs")
    return {"epochs": epochs, "training_batches": len(losses),
            "training_loss_last": losses[-1] if losses else None,
            "validation_mse_before": before, "validation_mse_after": after,
            "validation_improved": bool(after < before), "actor_and_encoder_frozen": True,
            "actor_outputs_unchanged": actor_unchanged}

