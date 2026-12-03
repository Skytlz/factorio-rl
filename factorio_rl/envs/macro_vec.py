"""Vectorised macro environment: one wrapper for both the surrogate simulator and the real game.

A *backend* owns the dynamics (``FactorySim`` on tensors, or ``RealBackend`` driving N
headless Factorio servers); this wrapper owns everything the agent sees: observation
encoding, action masks, rewards, episode bookkeeping and auto-reset.  Because the same
wrapper + :class:`~factorio_rl.spec.MacroCodec` are used for both backends, a policy
trained in the simulator can be dropped onto the real game unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Protocol

import torch

from ..spec import MacroCodec, RawObs, ShapingState, TICKS_PER_SECOND


COST_TERMS = ("time", "decision", "lost", "action")  # reward terms that are never positive


class MacroBackend(Protocol):
    """Dynamics provider. All tensors live on ``device`` and are batched over ``num_envs``."""

    num_envs: int
    device: torch.device

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Start a fresh episode in the given envs (all when None)."""

    def raw(self) -> RawObs:
        """Current state summary of every env."""

    def step(self, actions: torch.Tensor) -> None:
        """Apply one (valid) action per env and advance each env by that action's duration."""

    def close(self) -> None: ...


@dataclass
class EnvConfig:
    max_game_seconds: float = 12 * 3600.0  # truncate the episode after this much game time
    max_steps: int = 5000  # ...or after this many decisions
    # ...or when nothing has been achieved (no positive reward term) for this much game time.
    # Stuck episodes are cut short so that experience concentrates on the agent's frontier
    # instead of hours of idling; None disables it (always disabled for evaluation).
    stall_seconds: float | None = None
    # The game-time limit as a real end of the episode (terminated, value 0 after it) instead of a truncation
    # that is bootstrapped from the critic.  The elapsed time is part of the observation, so the end can be
    # foreseen; a bootstrapped cut at a limit that slower play reaches more often lets the critic's value of
    # states never followed further stand in for the late game (docs/PPO.md 12).
    time_limit_terminal: bool = False
    # The decision limit as a real end of the episode (terminated, value 0 after it), and the share of the decision
    # budget that is used (decisions so far / max_steps) as one more feature at the end of the observation, so that
    # the end can be foreseen.  As a truncation the limit is bootstrapped from the critic, and the critic cannot see
    # it coming (the decision count is not part of the default observation): a policy that decides ever more often
    # runs into the limit before the launch at no cost to its training (docs/PPO.md 12).  A policy trained with it
    # must be played with it and with the same max_steps.
    step_limit_terminal: bool = False
    obs_time_scale: float = 36000.0  # normalisation of the elapsed-time feature
    # Append the action mask to the observation.  Several preconditions (e.g. whether a hand
    # craft is feasible through intermediates) are expensive to infer from raw quantities;
    # giving the mask to the policy *and the value function* as features makes them explicit.
    mask_in_obs: bool = True


class MacroVecEnv:
    def __init__(self, backend: MacroBackend, codec: MacroCodec, cfg: EnvConfig | None = None):
        self.backend, self.codec, self.cfg = backend, codec, cfg or EnvConfig()
        self.spec = codec.spec
        # A backend of another variant of the MDP would not do what this codec's mask offers.  With the defence
        # variant the tensor shapes give it away; with research switching they are the same, and the switches
        # would silently be refused.
        theirs = getattr(backend, "spec", None)
        if theirs is not None and theirs.fingerprint != self.spec.fingerprint:
            raise ValueError(f"the backend and the codec are built from different specs ({theirs.fingerprint} and "
                             f"{self.spec.fingerprint}): {theirs.summary()} / {self.spec.summary()}")
        self.num_envs, self.device = backend.num_envs, backend.device
        self.n_actions = self.spec.n_actions
        self.obs_dim = codec.obs_dim + (self.n_actions if self.cfg.mask_in_obs else 0) + int(self.cfg.step_limit_terminal)
        self._state: ShapingState | None = None
        self._raw: RawObs | None = None
        self._mask: torch.Tensor | None = None
        z = lambda dtype=torch.float32: torch.zeros(self.num_envs, device=self.device, dtype=dtype)
        self.ep_return, self.ep_len, self.ep_invalid = z(), z(torch.long), z(torch.long)
        self.last_progress_t = z()
        self._cut = z(torch.bool)  # episodes to truncate in the next step (truncate_next)
        # Optional hook ``f(env_ids, episode_dicts)`` called when episodes end, *before* the
        # backend resets those envs (e.g. to save or render the final state of a real game).
        self.on_episode_end = None

    # ------------------------------------------------------------------ helpers
    def _encode(self, raw: RawObs, state: ShapingState, mask: torch.Tensor) -> torch.Tensor:
        parts = [self.codec.encode(raw, state, self.cfg.obs_time_scale)]
        if self.cfg.mask_in_obs:
            parts.append(mask.float())
        if self.cfg.step_limit_terminal:  # share of the decision budget used (ep_len is that of the state encoded)
            parts.append((self.ep_len.float() / float(self.cfg.max_steps)).unsqueeze(1))
        return torch.cat(parts, -1) if len(parts) > 1 else parts[0]

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._raw is not None and self._state is not None
        self._mask = self.codec.action_mask(self._raw)
        return self._encode(self._raw, self._state, self._mask), self._mask

    @property
    def raw(self) -> RawObs:
        assert self._raw is not None, "call reset() first"
        return self._raw

    @property
    def mask(self) -> torch.Tensor:
        assert self._mask is not None, "call reset() first"
        return self._mask

    def truncate_next(self, envs: torch.Tensor) -> None:
        """Truncate the episodes of the envs in the bool mask ``envs`` [B] in the next step: an ordinary truncation
        (bootstrapped by the learner), whatever the limits are configured to be.  Used to stagger the first episodes."""
        self._cut |= envs.to(self.device)

    # ------------------------------------------------------------------ API
    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.backend.reset(None)
        self._raw = self.backend.raw()
        self._state = self.codec.init_state(self._raw)
        self.ep_return.zero_(); self.ep_len.zero_(); self.ep_invalid.zero_()
        self.last_progress_t = self._raw.t.clone()
        self._cut.zero_()
        return self._observe()

    def step(self, actions: torch.Tensor):
        """-> obs, mask, reward, done, info

        ``done`` = terminated | truncated; finished envs are reset automatically and
        ``obs``/``mask`` then belong to the new episode.  ``info`` carries
        ``terminated`` (the launch; with ``time_limit_terminal`` / ``step_limit_terminal`` also that
        limit), ``truncated``, ``final_obs`` (observation before the reset, for
        value bootstrapping on truncation), ``terms`` (reward decomposition) and
        ``episodes`` (a list of summary dicts for the envs that just finished).
        """
        assert self._raw is not None and self._state is not None and self._mask is not None
        actions = actions.to(self.device).long()
        ok = self._mask.gather(1, actions.unsqueeze(1))[:, 0]
        if not bool(ok.all()):  # never let an invalid action reach the game; count it and wait instead
            self.ep_invalid += (~ok).long()
            actions = torch.where(ok, actions, torch.full_like(actions, self.spec.A_WAIT))
        self.backend.step(actions)
        raw = self.backend.raw()
        reward, state, terms = self.codec.step_state(self._state, raw)
        cost = self.codec.action_cost(actions)
        if cost is not None:
            reward = reward + cost
            terms["action"] = cost
        self.ep_return += reward
        self.ep_len += 1
        # progress = any reward that is paid for getting somewhere; the costs (time, decisions, machines
        # lost) must not hide it, or a policy that decides often looks stalled while its research runs
        progress = sum(v for k, v in terms.items() if k not in COST_TERMS) > 1e-6
        self.last_progress_t = torch.where(progress, raw.t, self.last_progress_t)
        terminated = raw.launched.clone()
        timeout = raw.t >= self.cfg.max_game_seconds
        if self.cfg.time_limit_terminal:
            terminated |= timeout
            timeout = torch.zeros_like(timeout)
        spent = self.ep_len >= self.cfg.max_steps
        if self.cfg.step_limit_terminal:
            terminated |= spent
            spent = torch.zeros_like(spent)
        truncated = timeout | spent | self._cut
        self._cut = torch.zeros_like(self._cut)
        stalled = torch.zeros_like(truncated)
        if self.cfg.stall_seconds is not None:
            stalled = (raw.t - self.last_progress_t) >= self.cfg.stall_seconds
        truncated = ~terminated & (truncated | stalled)
        done = terminated | truncated
        self._raw, self._state = raw, state
        info: dict = {"terminated": terminated, "truncated": truncated, "stalled": stalled & truncated, "terms": terms, "episodes": []}
        if bool(done.any()):
            info["final_obs"] = self._encode(raw, state, self.codec.action_mask(raw))
            ids = torch.nonzero(done).flatten()
            # one host transfer for all finished episodes (per-element .item() calls would
            # synchronise the GPU hundreds of times per step with thousands of envs)
            cols = torch.stack([
                self.ep_return[ids], self.ep_len[ids].float(), raw.t[ids] / 3600.0, raw.launched[ids].float(),
                raw.tech_done[ids].sum(-1).float(), raw.rocket_parts[ids].float(), state.research_units[ids],
                self.ep_invalid[ids].float(), (stalled & truncated)[ids].float(),
            ], 1).tolist()
            for i, c in zip(ids.tolist(), cols):
                info["episodes"].append({
                    "env": i, "return": c[0], "length": int(c[1]), "game_hours": c[2], "launched": bool(c[3]),
                    "techs": int(c[4]), "rocket_parts": c[5], "research_units": c[6], "invalid": int(c[7]),
                    "stalled": bool(c[8]),
                })
            if self.on_episode_end is not None:
                self.on_episode_end(ids, info["episodes"])
            self.backend.reset(ids)
            # raw() always describes the current state of *all* envs, so take it wholesale
            # (never write into tensors a backend may still own).
            fresh = self.backend.raw()
            fresh_state = self.codec.init_state(fresh)
            self._raw = fresh
            for f in fields(ShapingState):
                getattr(self._state, f.name)[ids] = getattr(fresh_state, f.name)[ids]
            self.ep_return[ids] = 0.0
            self.ep_len[ids] = 0
            self.ep_invalid[ids] = 0
            self.last_progress_t[ids] = fresh.t[ids]
        obs, mask = self._observe()
        return obs, mask, reward, done, info

    def action_seconds(self, actions: torch.Tensor) -> torch.Tensor:
        return self.codec.action_ticks[actions].float() / TICKS_PER_SECOND

    def close(self) -> None:
        self.backend.close()
