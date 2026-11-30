"""Small torch-vectorised environments with exactly the ``MacroVecEnv`` interface.

They exist to test and benchmark the learning algorithm without the simulator or the game:

* :class:`TechTreeEnv`       - a miniature of the real task: a long chain of technologies whose
  prerequisites are enforced through the action mask, a resource that has to be mined, labs
  that are an up-front investment, dense shaped rewards plus a large terminal reward,
  actions of different durations, truncation by a step limit.
* :class:`SometimesValidEnv` - the best action is only sometimes allowed by the mask.
* :class:`RateEnv`           - a quick low-reward action against a slow high-reward one:
  only duration-aware discounting finds the higher reward *rate*.
* :class:`ConstRewardEnv`    - reward 1 per step with a fixed episode length that ends by
  termination or truncation: the value function is known in closed form.
* :class:`DummyVecEnv`       - random observations / masks / rewards for throughput benchmarks.

Interface (see ``factorio_rl/envs/macro_vec.py``): attributes ``num_envs, obs_dim, n_actions,
device``; ``reset() -> (obs, mask)``; ``step(actions) -> (obs, mask, reward, done, info)`` with
``info = {terminated, truncated, terms, episodes[, final_obs]}``; ``action_seconds(actions)``.
Finished envs are reset automatically; an invalid action is counted and replaced by action 0.
"""
from __future__ import annotations

import math

import torch


class ToyVecEnv:
    """Episode bookkeeping shared by the toy environments (mirrors ``MacroVecEnv.step``)."""

    A_WAIT = 0  # action 0 must always be valid: it replaces invalid actions

    def __init__(self, num_envs: int, obs_dim: int, n_actions: int, device: torch.device | str = "cpu", seed: int = 0,
                 max_steps: int = 1000, max_seconds: float = math.inf):
        self.num_envs, self.obs_dim, self.n_actions = int(num_envs), int(obs_dim), int(n_actions)
        self.device = torch.device(device)
        self.max_steps, self.max_seconds = int(max_steps), float(max_seconds)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        z = lambda dtype=torch.float32: torch.zeros(self.num_envs, device=self.device, dtype=dtype)
        self.ep_return, self.ep_len, self.ep_invalid, self.t = z(), z(torch.long), z(torch.long), z()
        self.action_secs = torch.ones(self.n_actions, device=self.device)
        self._mask: torch.Tensor | None = None

    # ------------------------------------------------------------------ hooks for subclasses
    def _reset(self, ids: torch.Tensor) -> None:
        raise NotImplementedError

    def _obs(self) -> torch.Tensor:
        raise NotImplementedError

    def _compute_mask(self) -> torch.Tensor:
        raise NotImplementedError

    def _apply(self, actions: torch.Tensor, secs: torch.Tensor) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """Apply valid actions -> (reward [B], reward terms {name: [B]}, terminated [B] bool)."""
        raise NotImplementedError

    def _episode_stats(self) -> dict[str, torch.Tensor]:
        """Per-env tensors merged into the episode summaries (launched, techs, ...)."""
        return {}

    # ------------------------------------------------------------------ API
    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, generator=self.rng)

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._mask = self._compute_mask()
        return self._obs(), self._mask

    @property
    def mask(self) -> torch.Tensor:
        assert self._mask is not None, "call reset() first"
        return self._mask

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.ep_return.zero_(); self.ep_len.zero_(); self.ep_invalid.zero_(); self.t.zero_()
        self._reset(torch.arange(self.num_envs, device=self.device))
        return self._observe()

    def step(self, actions: torch.Tensor):
        assert self._mask is not None, "call reset() first"
        actions = actions.to(self.device).long()
        ok = self._mask.gather(1, actions.unsqueeze(1))[:, 0]
        self.ep_invalid += (~ok).long()
        actions = torch.where(ok, actions, torch.full_like(actions, self.A_WAIT))
        secs = self.action_secs[actions]
        self.t += secs
        reward, terms, terminated = self._apply(actions, secs)
        self.ep_return += reward
        self.ep_len += 1
        truncated = ~terminated & ((self.ep_len >= self.max_steps) | (self.t >= self.max_seconds))
        done = terminated | truncated
        info: dict = {"terminated": terminated, "truncated": truncated, "terms": terms, "episodes": []}
        if bool(done.any()):
            info["final_obs"] = self._obs()
            ids = torch.nonzero(done).flatten()
            cols = {"return": self.ep_return[ids], "length": self.ep_len[ids], "game_hours": self.t[ids] / 3600.0,
                    "invalid": self.ep_invalid[ids]}
            cols.update({k: v[ids] for k, v in self._episode_stats().items()})
            cols = {k: v.tolist() for k, v in cols.items()}
            for n, i in enumerate(ids.tolist()):
                ep = {"env": i, "launched": False, "techs": 0, "rocket_parts": 0.0, "research_units": 0.0}
                ep.update({k: v[n] for k, v in cols.items()})
                info["episodes"].append(ep)
            self._reset(ids)
            self.ep_return[ids] = 0.0
            self.ep_len[ids] = 0
            self.ep_invalid[ids] = 0
            self.t[ids] = 0.0
        obs, mask = self._observe()
        return obs, mask, reward, done, info

    def action_seconds(self, actions: torch.Tensor) -> torch.Tensor:
        return self.action_secs[actions]

    def close(self) -> None:
        pass


class TechTreeEnv(ToyVecEnv):
    """A masked technology chain: a miniature of the macro MDP.

    * ``n_techs`` main technologies form a chain (tech ``i`` needs tech ``i - 1``); finishing
      the last one is the goal (large terminal reward, the episode *terminates*).
    * ``n_decoys`` extra technologies hang off the chain, cost the same but pay nothing.
    * ``RESEARCH(i)`` (valid only if the prerequisites are done, tech ``i`` is not, a lab exists
      and a plate is in stock) consumes 1 plate and adds ``labs`` units of progress (nothing
      with probability ``fail_prob``); a tech needs ``tech_cost`` units.
    * ``MINE`` yields ``mine_yield`` plates; ``BUILD_LAB`` (valid with ``lab_cost`` plates and
      fewer than ``max_labs`` labs) is an investment: no reward now, faster research for the
      rest of the episode.  ``WAIT`` / ``WAIT_LONG`` do nothing.
    * Durations: wait 10 s, wait_long 60 s, mine 10 s, build 2 s, research 2 / 5 / 10 s
      depending on the tech.  Reward: 20 spread over all research units, +1 per main tech,
      +0.5 for the first lab, ``goal_reward`` at the goal, ``-time_penalty`` per second.
    * Truncation after ``max_steps`` decisions: with one lab the chain cannot be finished in
      time, the scripted :meth:`oracle_actions` policy (build every lab first, never idle)
      needs about ``n_techs * ceil(tech_cost / max_labs) * 1.5 / (1 - fail_prob)`` decisions.
    """

    A_WAIT, A_WAIT_LONG, A_MINE, A_BUILD, A_RESEARCH0 = 0, 1, 2, 3, 4

    def __init__(self, num_envs: int, device: torch.device | str = "cpu", seed: int = 0, *, n_techs: int = 30,
                 n_decoys: int = 6, tech_cost: int = 16, lab_cost: int = 6, max_labs: int = 4, mine_yield: int = 2,
                 plate_cap: int = 20, fail_prob: float = 0.1, max_steps: int = 400, goal_reward: float = 40.0,
                 time_penalty: float = 0.002, research_total: float = 20.0):
        self.N, self.D = int(n_techs), int(n_decoys)
        self.M = self.N + self.D
        super().__init__(num_envs, 3 * self.M + 4, self.A_RESEARCH0 + self.M, device, seed, max_steps=max_steps)
        self.tech_cost, self.lab_cost, self.max_labs = float(tech_cost), float(lab_cost), int(max_labs)
        self.mine_yield, self.plate_cap, self.fail_prob = float(mine_yield), float(plate_cap), float(fail_prob)
        self.goal_reward, self.time_penalty, self.research_total = float(goal_reward), float(time_penalty), float(research_total)
        prereq = torch.zeros(self.M, self.M, device=self.device)  # [tech, prerequisite]
        for i in range(1, self.N):
            prereq[i, i - 1] = 1.0
        for j in range(self.D):
            prereq[self.N + j, (j * self.N) // max(self.D, 1)] = 1.0
        self.prereq = prereq
        secs = [10.0, 60.0, 10.0, 2.0] + [(2.0, 5.0, 10.0)[i % 3] for i in range(self.M)]
        self.action_secs = torch.tensor(secs, device=self.device)
        self.time_scale = float(max_steps) * 10.0
        B = self.num_envs
        self.progress = torch.zeros(B, self.M, device=self.device)
        self.plates = torch.zeros(B, device=self.device)
        self.labs = torch.zeros(B, device=self.device)

    # ------------------------------------------------------------------ state helpers
    @property
    def done_techs(self) -> torch.Tensor:
        return self.progress >= self.tech_cost

    def available(self) -> torch.Tensor:
        done = self.done_techs
        missing = (~done).float() @ self.prereq.T
        return ~done & (missing == 0)

    def _reset(self, ids):
        self.progress[ids] = 0.0
        self.plates[ids] = 0.0
        self.labs[ids] = 0.0

    def _obs(self):
        glob = torch.stack([self.plates / self.plate_cap, self.labs / self.max_labs, self.t / self.time_scale,
                            self.ep_len.float() / self.max_steps], -1)
        return torch.cat([self.done_techs.float(), self.progress / self.tech_cost, self.available().float(), glob], -1)

    def _compute_mask(self):
        mask = torch.zeros(self.num_envs, self.n_actions, dtype=torch.bool, device=self.device)
        mask[:, : self.A_BUILD] = True  # wait, wait_long, mine
        mask[:, self.A_BUILD] = (self.plates >= self.lab_cost) & (self.labs < self.max_labs)
        mask[:, self.A_RESEARCH0:] = self.available() & ((self.labs >= 1) & (self.plates >= 1)).unsqueeze(1)
        return mask

    def _apply(self, actions, secs):
        B, N = self.num_envs, self.N
        rows = torch.arange(B, device=self.device)
        mine, build, research = actions == self.A_MINE, actions == self.A_BUILD, actions >= self.A_RESEARCH0
        first_lab = build & (self.labs == 0)
        self.plates = torch.where(mine, (self.plates + self.mine_yield).clamp(max=self.plate_cap), self.plates)
        self.plates = self.plates - self.lab_cost * build.float() - research.float()
        self.labs = self.labs + build.float()
        tech = (actions - self.A_RESEARCH0).clamp(min=0)
        before = self.progress[rows, tech]
        ok = research & (self.rand(B) >= self.fail_prob)
        units = torch.minimum(self.labs, self.tech_cost - before).clamp(min=0) * ok.float()
        self.progress[rows, tech] = before + units
        main = tech < N
        completed = research & main & (before < self.tech_cost) & (before + units >= self.tech_cost)
        terminated = completed & (tech == N - 1)
        terms = {
            "research": self.research_total * units * main.float() / (N * self.tech_cost),
            "tech": completed.float(),
            "first_machine": 0.5 * first_lab.float(),
            "launch": self.goal_reward * terminated.float(),
            "time": -self.time_penalty * secs,
        }
        return sum(terms.values()), terms, terminated

    def _episode_stats(self):
        done = self.done_techs[:, : self.N]
        return {"launched": done[:, -1], "techs": done.sum(-1), "research_units": self.progress[:, : self.N].sum(-1)}

    # ------------------------------------------------------------------ reference policy
    def oracle_actions(self) -> torch.Tensor:
        """Scripted near-optimal policy: build every lab first, then research the chain, mine when out of plates."""
        nxt = self.done_techs[:, : self.N].long().sum(-1).clamp(max=self.N - 1)
        mine = torch.full_like(nxt, self.A_MINE)
        labs_first = torch.where(self.plates >= self.lab_cost, torch.full_like(nxt, self.A_BUILD), mine)
        work = torch.where(self.plates >= 1, self.A_RESEARCH0 + nxt, mine)
        return torch.where(self.labs < self.max_labs, labs_first, work)


class SometimesValidEnv(ToyVecEnv):
    """Contextual task in which the best action is only sometimes valid.

    Every step shows a random context ``c`` (one-hot).  Actions: ``0`` no-op (reward 0, always
    valid); ``1 + c`` "best for c" (reward 1 in context c, 0 otherwise, valid with probability
    ``p_best``); ``1 + K + c`` "good for c" (reward 0.5 in context c, always valid);
    ``1 + 2K`` jackpot (reward 3, valid with probability ``p_jackpot``).  Validity is *not*
    part of the observation: only the mask tells.  Episodes are truncated after ``max_steps``.
    """

    def __init__(self, num_envs: int, device: torch.device | str = "cpu", seed: int = 0, *, n_contexts: int = 6,
                 p_best: float = 0.5, p_jackpot: float = 0.1, max_steps: int = 32):
        self.K = int(n_contexts)
        super().__init__(num_envs, self.K, 2 * self.K + 2, device, seed, max_steps=max_steps)
        self.p_best, self.p_jackpot = float(p_best), float(p_jackpot)
        self.A_JACKPOT = 2 * self.K + 1
        self.ctx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._draw()

    @property
    def optimal_reward_per_step(self) -> float:
        return self.p_jackpot * 3.0 + (1.0 - self.p_jackpot) * (self.p_best * 1.0 + (1.0 - self.p_best) * 0.5)

    def _draw(self) -> None:
        B, K = self.num_envs, self.K
        self.ctx = torch.randint(0, K, (B,), device=self.device, generator=self.rng)
        m = torch.ones(B, self.n_actions, dtype=torch.bool, device=self.device)
        m[:, 1: 1 + K] = self.rand(B, K) < self.p_best
        m[:, self.A_JACKPOT] = self.rand(B) < self.p_jackpot
        self._next_mask = m

    def _reset(self, ids):
        pass  # the context is redrawn every step anyway

    def _obs(self):
        return torch.nn.functional.one_hot(self.ctx, self.K).float()

    def _compute_mask(self):
        return self._next_mask

    def _apply(self, actions, secs):
        K = self.K
        best = (actions >= 1) & (actions <= K) & (actions - 1 == self.ctx)
        good = (actions > K) & (actions <= 2 * K) & (actions - 1 - K == self.ctx)
        jack = actions == self.A_JACKPOT
        reward = best.float() + 0.5 * good.float() + 3.0 * jack.float()
        self._draw()
        return reward, {"reward": reward}, torch.zeros_like(best)


class RateEnv(ToyVecEnv):
    """Two actions: ``0`` takes 1 s and pays 1, ``1`` takes ``slow_seconds`` and pays ``slow_reward``.

    The episode is truncated after ``max_seconds`` of *game time*, so the best policy maximises
    the reward rate (always action 0: return ``max_seconds``).  Per-decision discounting
    prefers the slow action (larger reward per decision); duration-aware discounting does not.
    """

    def __init__(self, num_envs: int, device: torch.device | str = "cpu", seed: int = 0, *, slow_seconds: float = 20.0,
                 slow_reward: float = 3.0, max_seconds: float = 200.0):
        super().__init__(num_envs, 2, 2, device, seed, max_steps=10 ** 9, max_seconds=max_seconds)
        self.slow_reward = float(slow_reward)
        self.action_secs = torch.tensor([1.0, float(slow_seconds)], device=self.device)

    def _reset(self, ids):
        pass

    def _obs(self):
        return torch.stack([torch.ones_like(self.t), self.t / self.max_seconds], -1)

    def _compute_mask(self):
        return torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device)

    def _apply(self, actions, secs):
        reward = torch.where(actions == 0, torch.ones_like(secs), torch.full_like(secs, self.slow_reward))
        return reward, {"reward": reward}, torch.zeros_like(actions, dtype=torch.bool)


class ConstRewardEnv(ToyVecEnv):
    """Reward 1 per step, episodes of exactly ``episode_len`` steps, a single valid action.

    ``terminate=True``: the episode *terminates*; the observation is the one-hot step index, so
    ``V(step k) = (1 - gamma ** (episode_len - k)) / (1 - gamma)``.
    ``terminate=False``: the episode is *truncated* and the observation is constant, so with
    correct bootstrapping ``V = 1 / (1 - gamma)`` everywhere.
    """

    def __init__(self, num_envs: int, device: torch.device | str = "cpu", seed: int = 0, *, episode_len: int = 8,
                 terminate: bool = True, n_actions: int = 3):
        super().__init__(num_envs, episode_len if terminate else 1, n_actions, device, seed,
                         max_steps=10 ** 9 if terminate else episode_len)
        self.episode_len, self.terminate = int(episode_len), bool(terminate)

    def _reset(self, ids):
        pass

    def _obs(self):
        if not self.terminate:
            return torch.ones(self.num_envs, 1, device=self.device)
        return torch.nn.functional.one_hot(self.ep_len.clamp(max=self.episode_len - 1), self.episode_len).float()

    def _compute_mask(self):
        m = torch.zeros(self.num_envs, self.n_actions, dtype=torch.bool, device=self.device)
        m[:, 0] = True
        return m

    def _apply(self, actions, secs):
        terminated = (self.ep_len + 1 >= self.episode_len) if self.terminate else torch.zeros_like(actions, dtype=torch.bool)
        reward = torch.ones(self.num_envs, device=self.device)
        return reward, {"reward": reward}, terminated


class DummyVecEnv(ToyVecEnv):
    """Random observations, masks and rewards with the real task's shapes (throughput benchmarks)."""

    def __init__(self, num_envs: int, device: torch.device | str = "cpu", seed: int = 0, *, obs_dim: int = 1013,
                 n_actions: int = 203, valid_frac: float = 0.2, mean_episode_len: int = 500, max_steps: int = 2000):
        super().__init__(num_envs, obs_dim, n_actions, device, seed, max_steps=max_steps)
        self.valid_frac, self.p_term = float(valid_frac), 1.0 / float(mean_episode_len)
        self.action_secs = torch.tensor([(0.5, 2.0, 10.0, 60.0)[a % 4] for a in range(n_actions)], device=self.device)

    def _reset(self, ids):
        pass

    def _obs(self):
        return self.rand(self.num_envs, self.obs_dim) * 2.0

    def _compute_mask(self):
        m = self.rand(self.num_envs, self.n_actions) < self.valid_frac
        m[:, 0] = True
        return m

    def _apply(self, actions, secs):
        reward = self.rand(self.num_envs) - 0.4
        return reward, {"reward": reward, "time": -0.001 * secs}, self.rand(self.num_envs) < self.p_term


def random_valid_actions(mask: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniformly random valid action per row (the 'random policy' baseline)."""
    u = torch.rand(mask.shape, device=mask.device, generator=generator)
    return torch.where(mask, u, torch.full_like(u, -1.0)).argmax(-1)
