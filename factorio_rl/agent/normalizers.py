"""Running statistics used to scale rewards.

``ReturnScaler`` implements the usual PPO reward scaling: it tracks the running variance
of a *discounted return* ``R_t = disc_t * R_{t-1} + r_t`` (reset to 0 at episode ends) and
rewards are divided by its standard deviation.  ``disc_t`` is the per-step discount, so
the estimate stays meaningful with duration-aware (semi-MDP) discounting.
The statistics are plain Python floats and are stored in the checkpoint.
"""
from __future__ import annotations

import math

import torch


class RunningMeanStd:
    """Scalar running mean / variance (parallel-variance update, float64 accuracy)."""

    def __init__(self) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, 0.0

    def update_from_moments(self, mean: float, var: float, count: float) -> None:
        if count <= 0:
            return
        if self.count <= 0:
            self.mean, self.var, self.count = float(mean), float(var), float(count)
            return
        tot = self.count + count
        delta = mean - self.mean
        m2 = self.var * self.count + var * count + delta * delta * self.count * count / tot
        self.mean, self.var, self.count = self.mean + delta * count / tot, m2 / tot, tot

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().double().flatten()
        if x.numel():
            self.update_from_moments(float(x.mean()), float(x.var(unbiased=False)), float(x.numel()))

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 0.0))

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean, self.var, self.count = float(state["mean"]), float(state["var"]), float(state["count"])


class ReturnScaler:
    """Running estimate of the std of the discounted return, for reward scaling.

    Call :meth:`step` once per environment step with the raw rewards, the per-step discounts
    and the done flags; call :meth:`commit` at the end of a rollout to fold the collected
    moments into the running statistics.  ``scale`` (= 1 / std) is then constant until the
    next ``commit``, so a whole rollout is scaled consistently.
    """

    MIN_STD = 1e-6

    def __init__(self, num_envs: int, device: torch.device | str):
        self.rms = RunningMeanStd()
        self.ret = torch.zeros(num_envs, device=device, dtype=torch.float64)  # per-env running return
        self._sum = torch.zeros((), device=device, dtype=torch.float64)
        self._sumsq = torch.zeros((), device=device, dtype=torch.float64)
        self._n = 0

    def step(self, reward: torch.Tensor, discount: torch.Tensor | float, done: torch.Tensor) -> None:
        self.ret = self.ret * discount + reward.double()
        self._sum += self.ret.sum()
        self._sumsq += (self.ret * self.ret).sum()
        self._n += self.ret.numel()
        self.ret = torch.where(done, torch.zeros_like(self.ret), self.ret)

    def commit(self) -> None:
        if self._n == 0:
            return
        mean = float(self._sum) / self._n
        var = max(float(self._sumsq) / self._n - mean * mean, 0.0)
        self.rms.update_from_moments(mean, var, self._n)
        self._sum.zero_()
        self._sumsq.zero_()
        self._n = 0

    @property
    def std(self) -> float:
        """Std of the discounted return (1.0 until the first ``commit``)."""
        return max(self.rms.std, self.MIN_STD) if self.rms.count > 0 else 1.0

    @property
    def scale(self) -> float:
        return 1.0 / self.std

    def state_dict(self) -> dict:
        return self.rms.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.rms.load_state_dict(state)
