"""Rollout storage and generalised advantage estimation for auto-resetting vector envs.

Conventions (time-major tensors, ``T`` steps of ``B`` environments):

* at step ``t`` the agent sees ``obs[t]`` / ``mask[t]``, takes ``actions[t]`` and receives
  ``rewards[t]``; the environment then is in the *successor* state;
* ``terminated[t]``: the successor state is terminal (the goal was reached) - its value is 0;
* ``truncated[t]``: the episode was cut by a time/step limit - the successor state is an
  ordinary state whose value is ``final_values[t] = V(final_obs)``;
* in both cases the env was reset automatically, so ``obs[t + 1]`` already belongs to the
  next episode and must not be bootstrapped from;
* ``discounts[t]`` is the discount applied to everything after step ``t``: ``gamma`` for a
  plain MDP, ``gamma ** (seconds[t] / tau)`` for the duration-aware (semi-MDP) variant;
* the GAE ``lam`` is a float (per decision) or ``[T, B]`` (one per step, e.g.
  ``lambda ** (seconds[t] / lambda_tau)``: per game time).
"""
from __future__ import annotations

import torch


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor, terminated: torch.Tensor,
                truncated: torch.Tensor, final_values: torch.Tensor, discounts: torch.Tensor | float,
                lam: float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(lambda) with correct termination / truncation handling.

    rewards, values, terminated, truncated, final_values: ``[T, B]``; ``values[t] = V(obs[t])``;
    ``last_value [B] = V(obs[T])`` (the observation after the last step); ``discounts``:
    ``[T, B]`` or a float; ``lam``: a float or ``[T, B]``.  Returns ``(advantages, returns)`` with
    ``returns = advantages + values`` (the lambda-return, used as the value target).

        delta[t] = r[t] + disc[t] * V_next[t] - V[t]
        A[t]     = delta[t] + disc[t] * lam[t] * (1 - done[t]) * A[t + 1]
        V_next[t] = 0 if terminated[t], final_values[t] if truncated[t], else V[t + 1]
    """
    T = rewards.shape[0]
    if not torch.is_tensor(discounts):
        discounts = torch.full_like(rewards, float(discounts))
    lams = lam if torch.is_tensor(lam) else None
    adv = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    next_value = last_value
    zero = torch.zeros_like(last_value)
    for t in range(T - 1, -1, -1):
        v_next = torch.where(truncated[t], final_values[t], next_value)
        v_next = torch.where(terminated[t], zero, v_next)
        delta = rewards[t] + discounts[t] * v_next - values[t]
        cont = (~(terminated[t] | truncated[t])).to(rewards.dtype)
        gae = delta + discounts[t] * (lams[t] if lams is not None else lam) * cont * gae
        adv[t] = gae
        next_value = values[t]
    return adv, adv + values


class RolloutBuffer:
    """Preallocated ``[T, B, ...]`` tensors on the environment's device."""

    def __init__(self, rollout_len: int, num_envs: int, obs_dim: int, n_actions: int, device: torch.device | str):
        T, B = int(rollout_len), int(num_envs)
        self.T, self.B, self.device = T, B, torch.device(device)
        z = lambda *shape, dtype=torch.float32: torch.zeros(T, B, *shape, dtype=dtype, device=self.device)
        self.obs = z(obs_dim)
        self.mask = z(n_actions, dtype=torch.bool)
        self.actions = z(dtype=torch.long)
        self.log_probs = z()
        self.values = z()  # V(obs[t]) in the critic's (scaled) units
        self.rewards = z()  # raw environment rewards
        self.discounts = z()
        self.lambdas = z()  # GAE lambda of each step (used when PPOConfig.lambda_tau > 0)
        self.terminated = z(dtype=torch.bool)
        self.truncated = z(dtype=torch.bool)
        self.final_values = z()  # V(final_obs) where truncated, else 0
        self.last_value = torch.zeros(B, device=self.device)
        self.advantages = z()
        self.returns = z()

    @property
    def size(self) -> int:
        return self.T * self.B

    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in vars(self).values() if torch.is_tensor(v))

    def finish(self, rewards: torch.Tensor, lam: float | None = None) -> None:
        """Compute advantages and value targets; ``rewards`` are the stored rewards in the critic's units.
        ``lam`` None: the per-step lambdas stored in ``self.lambdas``."""
        self.advantages, self.returns = compute_gae(
            rewards, self.values, self.last_value, self.terminated, self.truncated,
            self.final_values, self.discounts, self.lambdas if lam is None else lam)

    def flat(self) -> dict[str, torch.Tensor]:
        """Views of everything the update needs, flattened to ``[T * B, ...]``."""
        n = self.size
        return {
            "obs": self.obs.view(n, -1), "mask": self.mask.view(n, -1), "actions": self.actions.view(n),
            "log_probs": self.log_probs.view(n), "values": self.values.view(n),
            "advantages": self.advantages.reshape(n), "returns": self.returns.reshape(n),
        }
