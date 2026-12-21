"""Proximal Policy Optimisation with invalid-action masking for vectorised macro environments.

The trainer targets the interface of :class:`factorio_rl.envs.macro_vec.MacroVecEnv`
(simulator or real game) and of the toy environments in :mod:`factorio_rl.agent.toy_envs`:
batched tensors on ``env.device``, automatic resets, ``info["terminated"/"truncated"/
"final_obs"/"episodes"/"terms"]`` and ``env.action_seconds``.  See ``docs/PPO.md``.
"""
from __future__ import annotations

import copy
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from . import distributions as D
from .logger import RunLogger
from .model import ActorCritic, Policy, check_model, model_class_name
from .normalizers import ReturnScaler
from .rollout import RolloutBuffer

CHECKPOINT_FORMAT = 1
SNAPSHOT_DIR = "snapshots"  # under the run directory (PPOConfig.snapshot_steps)
EPISODE_KEYS = ("return", "length", "game_hours", "launched", "techs", "rocket_parts", "research_units", "invalid", "stalled")


@dataclass
class PPOConfig:
    # ---- data collection
    rollout_len: int = 64  # decisions per env between updates (T); the batch is T * num_envs
    total_steps: int = 20_000_000  # env decisions (summed over envs) after which learn() stops
    stagger_resets: bool = True  # de-synchronise the time/step-limit resets of the envs (see EpisodeStagger)
    # ---- returns
    gamma: float = 0.999  # discount per decision, or per `tau` game seconds with duration_discount
    gae_lambda: float = 0.95  # GAE lambda (per decision, or per `lambda_tau` game seconds)
    duration_discount: bool = True  # semi-MDP: discount = gamma ** (action_seconds / tau)
    tau: float = 10.0  # game seconds that correspond to one factor of gamma
    # 0: gae_lambda applies per decision.  > 0: it applies per this many game seconds, lambda ** (action_seconds /
    # lambda_tau), like the discount.  Per decision, the advantage of an action looks about 1 / (1 - lambda) = 20
    # decisions ahead - three game minutes at 8 s per decision, half a minute at 1.5 s - so a policy that decides
    # faster sees less of what its decisions cost later, and can drift further that way (docs/PPO.md 3.3).
    lambda_tau: float = 0.0
    bootstrap_truncation: bool = True  # bootstrap from V(final_obs) when an episode is truncated
    # An episode that the env cut off because nothing moved any more (info["stalled"]) is an end, not a
    # time limit: no bootstrap.  With a bootstrap the critic's opinion of the stalled state is never
    # tested - the episode is over - and a policy can drift into stalling at no cost (docs/PPO.md 11).
    stall_is_terminal: bool = False
    # ---- reward scaling
    norm_reward: bool = True  # divide rewards by the running std of the discounted return
    reward_scale: float = 1.0  # extra constant factor on the rewards
    reward_clip: float = 0.0  # clip scaled rewards to +-this (0 = no clipping)
    rescale_value_head: bool = True  # keep value predictions consistent when the reward scale moves
    # ---- optimisation
    lr: float = 3e-4
    lr_schedule: str = "linear"  # constant | linear | cosine
    lr_end_frac: float = 0.1  # final lr = lr * lr_end_frac (linear / cosine)
    lr_warmup_frac: float = 0.0  # fraction of total_steps with a linear warm-up from 0
    adam_eps: float = 1e-5
    update_epochs: int = 4  # passes over the batch per update
    minibatch_size: int = 8192
    clip_coef: float = 0.2  # PPO surrogate clipping epsilon
    norm_adv: bool = True  # normalise advantages over the batch
    vf_coef: float = 0.5
    clip_vloss: bool = False  # PPO-style clipped value loss
    vf_clip_coef: float = 0.2  # clip range of the value loss (in scaled-return units)
    # Expectile of the return that the critic estimates: 0.5 is the mean (plain squared error); below 0.5 the
    # critic errs pessimistic.  An experiment: with discounting by game time an optimistic critic charges long
    # actions too much for their time, (1 - gamma ** (dt / tau)) * (V - G), so a pessimistic one might stop the
    # drift towards ever shorter actions.  It did not: 0.45 and 0.40 made it worse (docs/PPO.md 12).  Keep 0.5.
    value_expectile: float = 0.5
    ent_coef: float = 0.01  # entropy bonus at the start
    ent_coef_final: float = 0.002  # ... and at the end of training
    ent_schedule: str = "linear"  # constant | linear | cosine
    max_grad_norm: float = 0.5  # global gradient-norm clipping (0 = off)
    target_kl: float = 0.02  # stop the update when approx. KL > 1.5 * target_kl (0 = off)
    # ---- network
    hidden_size: int = 512
    num_layers: int = 3
    activation: str = "relu"  # relu | tanh | gelu | silu | elu
    layer_norm: bool = True
    separate_value_trunk: bool = True
    policy_head_gain: float = 0.01
    # ---- bookkeeping
    seed: int = 0
    stat_window: int = 512  # episode statistics are averaged over the last N finished episodes
    log_interval: int = 1  # updates between log lines
    save_interval: int = 25  # updates between checkpoints (0 = only at the end)
    # Keep a snapshot of the policy (snapshots/snap_<steps>.pt: network and reward scaling, no optimiser state) each time the step
    # counter passes a multiple of this many env decisions (0 = off).  A run can drift after its peak, and ckpt_best.pt is chosen on
    # the training episodes, which lag the policy, so it can miss the peak; scripts/select_checkpoint.py evaluates the snapshots and
    # keeps the best one (docs/PPO.md section 5).
    snapshot_steps: int = 0
    # ---- anchor (docs/PPO.md section 14): a KL term towards a reference policy, against the slow drift of section 12
    # The clipped surrogate bounds each update, not where some hundred normal updates lead: a drifted run moves no faster per
    # update than a healthy one (approx_kl 0.005 - 0.015 in both) and still walks from 30 % to 85 % hand crafts.  The anchor adds
    # anchor_coef * KL to the policy loss, on the states of the batch.  "forward" is KL(reference || policy), the cross-entropy to the
    # reference: it charges an action the reference takes for losing its probability (the erosions of section 12: WAIT, late
    # RESEARCH); "reverse" is KL(policy || reference).  With a reference and anchor_coef 0 the KL is only measured (anchor/kl_*).
    anchor_coef: float = 0.0
    anchor_kl: str = "forward"  # forward | reverse
    anchor_ref: str = ""  # checkpoint whose policy is the reference from the start ("" = none until the evaluations pick one)
    # train_macro: every anchor_eval_steps env decisions the policy plays anchor_eval_episodes simulated games, always on the same
    # maps; it becomes the reference once it launches in at least anchor_start of them and, after that, whenever it launches in
    # anchor_margin more than the reference did.  The evaluations start once the training episodes launch in anchor_eval_gate of
    # their games (they lag the policy, so this only skips evaluations that could not pick a reference; <= 0: from the start).
    # anchor_eval_steps 0 = no evaluations: the reference is anchor_ref, fixed.
    anchor_eval_steps: int = 0
    anchor_eval_episodes: int = 256
    anchor_eval_gate: float = 0.1
    anchor_start: float = 0.5
    anchor_margin: float = 0.03

    def model_kwargs(self) -> dict:
        return dict(hidden_size=self.hidden_size, num_layers=self.num_layers, activation=self.activation,
                    layer_norm=self.layer_norm, separate_value_trunk=self.separate_value_trunk,
                    policy_head_gain=self.policy_head_gain)

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        """Build from a (possibly older / newer) config dict, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


# ---------------------------------------------------------------------------- helpers
def schedule(kind: str, start: float, end: float, frac: float) -> float:
    """Value of an annealed hyper-parameter at training progress ``frac`` in [0, 1]."""
    frac = min(max(frac, 0.0), 1.0)
    if kind == "constant":
        return start
    if kind == "linear":
        return start + (end - start) * frac
    if kind == "cosine":
        return end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * frac))
    raise ValueError(f"unknown schedule {kind!r} (constant | linear | cosine)")


class EpisodeStagger:
    """Spreads the time-limit resets of a freshly reset vector env uniformly over time.

    All envs start their first episode together.  With a step or game-time limit they would
    also be truncated together, again and again, so every rollout would hold a single phase of
    the game (all envs early, then all envs late) and each phase would be trained on only once
    per episode length.  Therefore every env gets a random budget for its *first* episode - the
    fraction ``f ~ U(0, 1]`` of the env's step limit and of its game-time limit - and is
    truncated as soon as either is used up.  Later episodes are untouched, so the envs keep the
    phase shift they got.  The forced truncations are ordinary truncations for the learner
    (bootstrapped from ``V(final_obs)``); their episode summaries are kept out of the statistics.

    Needs an env with the bookkeeping of ``MacroVecEnv`` / the toy envs: a ``[B]`` step counter
    ``ep_len`` that truncates the episode when it reaches ``max_steps`` (looked up in ``env.cfg``
    or ``env``; the game-time limit is ``max_game_seconds`` or ``max_seconds``).  A truncation is
    forced through ``env.truncate_next(mask)`` where the env has it (``MacroVecEnv``: the step counter stays
    true, and the cut is a truncation even where the step limit is a real end), else by setting ``ep_len``
    to ``max_steps - 1`` right before the step.
    """

    NO_STEP_LIMIT = 10 ** 7  # step limits from here on mean "no step limit"

    def __init__(self, env, max_steps: int, max_seconds: float, generator: torch.Generator | None = None):
        self.env, self.max_steps = env, int(max_steps)
        ep_len = env.ep_len
        B, dev = ep_len.shape[0], ep_len.device
        frac = 1.0 - torch.rand(B, device=dev, generator=generator)  # (0, 1]
        inf = torch.full((B,), math.inf, device=dev)
        self.step_budget = (frac * max_steps).ceil() if max_steps < self.NO_STEP_LIMIT else inf
        self.sec_budget = frac * max_seconds if math.isfinite(max_seconds) else inf
        self.steps = torch.zeros(B, device=dev)  # decisions / game seconds of the running first episodes
        self.secs = torch.zeros(B, device=dev)
        self.first = torch.ones(B, dtype=torch.bool, device=dev)  # still in the first episode
        self.forced = torch.zeros(B, dtype=torch.bool, device=dev)  # truncated by us in the current step

    @staticmethod
    def limits(env) -> tuple[int | None, float]:
        """(step limit or None, game-time limit in seconds or inf) of an env."""
        def find(*names):
            for holder in (getattr(env, "cfg", None), env):
                for name in names:
                    value = getattr(holder, name, None)
                    if value is not None:
                        return value
            return None

        max_steps, max_seconds = find("max_steps"), find("max_game_seconds", "max_seconds")
        return (int(max_steps) if max_steps is not None else None,
                float(max_seconds) if max_seconds is not None else math.inf)

    @classmethod
    def create(cls, env, generator: torch.Generator | None = None) -> "EpisodeStagger | None":
        """A stagger for ``env``, or ``None`` if the env has no limit to stagger or lacks the bookkeeping."""
        max_steps, max_seconds = cls.limits(env)
        if not torch.is_tensor(getattr(env, "ep_len", None)) or max_steps is None or max_steps < 2:
            return None
        if max_steps >= cls.NO_STEP_LIMIT and not math.isfinite(max_seconds):
            return None
        return cls(env, max_steps, max_seconds, generator)

    def before_step(self, seconds: torch.Tensor | None) -> None:
        """Call with the durations of the actions that are about to be executed."""
        self.steps += 1.0
        if seconds is not None:
            self.secs += seconds
        hit = self.first & ((self.steps >= self.step_budget) | (self.secs >= self.sec_budget))
        cut = getattr(self.env, "truncate_next", None)
        if cut is not None:  # the env truncates them itself (also where its step limit is a real end)
            cut(hit)
        else:
            self.env.ep_len.masked_fill_(hit, self.max_steps - 1)  # the env truncates these episodes in this step
        self.forced |= hit

    def after_step(self, done: torch.Tensor) -> None:
        self.first &= ~done

    def take_forced(self) -> list[bool]:
        """Per env: was the episode that just ended cut short by the stagger?  (Clears the flags.)"""
        out = self.forced.tolist()
        self.forced.zero_()
        return out

    @property
    def active(self) -> bool:
        return bool(self.first.any())


def summarize_episodes(episodes: list[dict]) -> dict[str, float]:
    """Aggregate per-episode dicts (as produced by the envs) into the statistics that are logged."""
    nan = float("nan")
    out = {"return_mean": nan, "length_mean": nan, "game_hours_mean": nan, "launched_rate": nan, "techs_mean": nan,
           "techs_max": nan, "rocket_parts_mean": nan, "rocket_parts_max": nan, "research_units_mean": nan,
           "invalid_mean": nan, "stalled_rate": nan}
    n = len(episodes)
    if n == 0:
        return out
    col = lambda k: [float(e.get(k, 0.0)) for e in episodes]
    mean = lambda k: sum(col(k)) / n
    out.update(return_mean=mean("return"), length_mean=mean("length"), game_hours_mean=mean("game_hours"),
               launched_rate=mean("launched"), techs_mean=mean("techs"), techs_max=max(col("techs")),
               rocket_parts_mean=mean("rocket_parts"), rocket_parts_max=max(col("rocket_parts")),
               research_units_mean=mean("research_units"), invalid_mean=mean("invalid"), stalled_rate=mean("stalled"))
    return out


def evaluate(env, policy, episodes: int, deterministic: bool = False, max_env_steps: int | None = None) -> list[dict]:
    """Run ``policy`` in ``env`` and return the summaries of ``episodes`` finished episodes.

    ``policy`` is a :class:`Policy` (or anything with ``act(obs, mask, deterministic)``).  The
    env is reset first.  To avoid the bias towards short episodes of "the first N that finish",
    every env contributes a fixed quota (its first ``episodes / num_envs`` episodes, rounded so
    that the total is exact) when the summaries carry an ``"env"`` index.  Each dict has the
    keys the env reports (return, length, game_hours, launched, techs, rocket_parts,
    research_units, invalid, ...).  ``max_env_steps`` bounds the number of vector steps.

    The default evaluates the *sampled* policy, which is what PPO optimises.  The arg-max
    policy (``deterministic=True``) is often a little better but can also be much worse: where
    two actions have similar probability it may repeat one that changes nothing (WAIT, mining
    into a full stockpile) until the time limit, a loop the sampled policy leaves at once.
    """
    B = env.num_envs
    quota = [episodes // B + (1 if i < episodes % B else 0) for i in range(B)]
    taken = [0] * B
    out: list[dict] = []
    with torch.no_grad():
        obs, mask = env.reset()
    steps = 0
    while len(out) < episodes and (max_env_steps is None or steps < max_env_steps):
        action = policy.act(obs, mask, deterministic)
        with torch.no_grad():
            obs, mask, _, _, info = env.step(action.clone())
        steps += 1
        for ep in info["episodes"]:
            i = ep.get("env")
            if i is None:
                if len(out) < episodes:
                    out.append(dict(ep))
            elif taken[i] < quota[i]:
                taken[i] += 1
                out.append(dict(ep))
    return out


# ---------------------------------------------------------------------------- trainer
class PPO:
    """PPO trainer.  ``PPO(env, cfg, run_dir=...).learn()``; see ``docs/PPO.md``.

    Parameters
    ----------
    env : vector env with the ``MacroVecEnv`` interface; the model lives on ``env.device``.
    model : an already constructed network to train instead of the default MLP - any ``nn.Module``
        with the methods of :class:`~factorio_rl.agent.model.ActorCriticLike` (``act``, ``value``,
        ``evaluate_actions``, ``scale_value_head``, ``config_dict``).  The network fields of
        ``cfg`` (``hidden_size`` ...) are then unused.
    run_dir : directory for ``progress.csv``, TensorBoard files and checkpoints (None: no files).
    spec_fingerprint : stored in checkpoints (default: ``env.spec.fingerprint`` if present).
    action_groups : ``{name: (first, stop)}`` action-index ranges whose usage is logged.
    stats_hook : ``f(trainer) -> {name: float}`` extra scalars to log with every update.
    """

    def __init__(self, env, cfg: PPOConfig | None = None, *, model: nn.Module | None = None,
                 run_dir: str | Path | None = None, spec_fingerprint: str | None = None,
                 action_groups: dict[str, tuple[int, int]] | None = None,
                 stats_hook: Callable[["PPO"], dict] | None = None, tensorboard: bool = True, verbose: bool = True):
        self.env, self.cfg = env, cfg or PPOConfig()
        cfg = self.cfg
        self.device = torch.device(env.device)
        self.num_envs, self.obs_dim, self.n_actions = int(env.num_envs), int(env.obs_dim), int(env.n_actions)
        if spec_fingerprint is None:
            spec_fingerprint = getattr(getattr(env, "spec", None), "fingerprint", None)
        self.spec_fingerprint = spec_fingerprint
        self.action_groups, self.stats_hook = action_groups, stats_hook
        self.run_dir = Path(run_dir) if run_dir is not None else None

        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(cfg.seed)
        if model is None:
            model = ActorCritic(self.obs_dim, self.n_actions, **cfg.model_kwargs())
        check_model(model)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.buffer = RolloutBuffer(cfg.rollout_len, self.num_envs, self.obs_dim, self.n_actions, self.device)
        self.ret_scaler = ReturnScaler(self.num_envs, self.device)
        self.reward_scale = float(cfg.reward_scale)  # effective scale: reward_scale / std(return)
        self._has_seconds = hasattr(env, "action_seconds")
        self._log_gamma = math.log(cfg.gamma)
        if cfg.lambda_tau > 0 and not self._has_seconds:
            raise ValueError("lambda_tau > 0 needs an env with action_seconds()")
        if cfg.clip_vloss and cfg.value_expectile != 0.5:
            raise ValueError("value_expectile applies to the plain value loss, not to clip_vloss")
        self._log_lambda = math.log(cfg.gae_lambda) if cfg.gae_lambda > 0 else -math.inf
        if cfg.anchor_kl not in ("forward", "reverse"):
            raise ValueError(f"anchor_kl must be 'forward' or 'reverse', not {cfg.anchor_kl!r}")
        if cfg.anchor_coef < 0:
            raise ValueError("anchor_coef must be >= 0")
        # the reference of the anchor (set_anchor): a frozen copy of the network, and what is known about it (plain data)
        self.anchor_model: nn.Module | None = None
        self.anchor_info: dict = {}

        self.global_step, self.update_idx, self.episodes_total = 0, 0, 0
        self.best_return = -math.inf
        self.recent: deque[dict] = deque(maxlen=cfg.stat_window)
        self._obs: torch.Tensor | None = None
        self._mask: torch.Tensor | None = None
        self._stagger: EpisodeStagger | None = None
        self._wall = 0.0
        self.logger = RunLogger(self.run_dir, tensorboard=tensorboard, stdout=verbose)
        self.history: list[dict] = []  # one stats row per update of this process

    # ------------------------------------------------------------------ policy access
    @property
    def value_denorm(self) -> float:
        """Factor that turns critic outputs into raw reward units."""
        return 1.0 / self.reward_scale

    @property
    def policy(self) -> Policy:
        """A :class:`Policy` sharing the trainer's network (no copy)."""
        return Policy(self.model, value_denorm=self.value_denorm, spec_fingerprint=self.spec_fingerprint)

    # ------------------------------------------------------------------ rollout
    def _reset_env(self) -> None:
        with torch.no_grad():
            self._obs, self._mask = self.env.reset()
        self._stagger = EpisodeStagger.create(self.env, self.gen) if self.cfg.stagger_resets else None
        self.ret_scaler.ret.zero_()

    def _step_discount(self, secs: torch.Tensor | None) -> torch.Tensor | float:
        if self.cfg.duration_discount and secs is not None:
            return torch.exp(secs * (self._log_gamma / self.cfg.tau))
        return self.cfg.gamma

    def collect(self) -> dict:
        """Fill the rollout buffer with ``rollout_len`` steps of every env and compute advantages."""
        env, buf, cfg, model = self.env, self.buffer, self.cfg, self.model
        if self._obs is None:
            self._reset_env()
        obs, mask = self._obs, self._mask
        model.eval()
        term_sums: dict[str, torch.Tensor] = {}
        n_episodes = 0
        for t in range(buf.T):
            with torch.inference_mode():
                action, log_prob, value = model.act(obs, mask, generator=self.gen)
            buf.obs[t] = obs
            buf.mask[t] = mask
            buf.actions[t] = action
            buf.log_probs[t] = log_prob
            buf.values[t] = value
            with torch.no_grad():
                action = action.clone()  # a normal tensor: the env never sees inference tensors
                secs = env.action_seconds(action).to(torch.float32) if self._has_seconds else None
                disc = self._step_discount(secs)
                if cfg.lambda_tau > 0:
                    buf.lambdas[t] = torch.exp(secs * (self._log_lambda / cfg.lambda_tau))
                if self._stagger is not None:
                    self._stagger.before_step(secs)
                obs, mask, reward, done, info = env.step(action)
                if self._stagger is not None:
                    self._stagger.after_step(done)
            terminated, truncated = info["terminated"], info["truncated"]
            if cfg.stall_is_terminal and "stalled" in info:
                terminated = terminated | info["stalled"]
                truncated = truncated & ~info["stalled"]
            buf.rewards[t] = reward
            buf.discounts[t] = disc
            buf.terminated[t] = terminated
            buf.truncated[t] = truncated
            buf.final_values[t].zero_()
            if cfg.bootstrap_truncation and "final_obs" in info:
                idx = torch.nonzero(truncated).flatten()
                if idx.numel():
                    with torch.inference_mode():
                        fv = model.value(info["final_obs"][idx])
                    buf.final_values[t, idx] = fv
            elif not cfg.bootstrap_truncation:
                buf.terminated[t] = done  # treat a time limit like a real end of the episode
                buf.truncated[t] = False
            self.ret_scaler.step(reward, disc, done)
            for k, v in info.get("terms", {}).items():
                s = v.sum()
                term_sums[k] = term_sums[k] + s if k in term_sums else s
            if info["episodes"]:
                cut = self._stagger.take_forced() if self._stagger is not None else None
                for ep in info["episodes"]:
                    i = ep.get("env")
                    if cut is not None and i is not None and cut[i]:
                        continue  # first episode shortened by the stagger: not a real result
                    self.recent.append({k: ep[k] for k in EPISODE_KEYS if k in ep})
                    n_episodes += 1
        with torch.inference_mode():
            last_value = model.value(obs)
        buf.last_value.copy_(last_value)
        self._obs, self._mask = obs, mask
        self.episodes_total += n_episodes
        if self._stagger is not None and not self._stagger.active:
            self._stagger = None  # every env has finished its first episode

        # reward scale for this batch; keep the critic's predictions consistent with it
        old = self.reward_scale
        self.ret_scaler.commit()
        new = cfg.reward_scale * (self.ret_scaler.scale if cfg.norm_reward else 1.0)
        if cfg.rescale_value_head and new != old:
            f = new / old
            model.scale_value_head(f)
            buf.values.mul_(f)
            buf.final_values.mul_(f)
            buf.last_value.mul_(f)
        self.reward_scale = new
        rewards = buf.rewards * new
        if cfg.reward_clip > 0:
            rewards = rewards.clamp(-cfg.reward_clip, cfg.reward_clip)
        buf.finish(rewards, None if cfg.lambda_tau > 0 else cfg.gae_lambda)

        n = float(buf.size)
        stats = {"episodes": n_episodes, "reward_step": float(buf.rewards.mean())}
        stats["terms"] = {k: float(v) / n for k, v in term_sums.items()}
        return stats

    # ------------------------------------------------------------------ update
    def update(self, lr: float, ent_coef: float) -> dict:
        """Run the PPO epochs on the current buffer."""
        cfg, buf, model = self.cfg, self.buffer, self.model
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        data = buf.flat()
        returns, values_old = data["returns"], data["values"]
        var_y = returns.var()
        explained_var = float(1.0 - (returns - values_old).var() / var_y) if float(var_y) > 0 else float("nan")
        adv = data["advantages"]
        if cfg.norm_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = buf.size
        mb = max(1, min(cfg.minibatch_size, N))
        clip = cfg.clip_coef
        params = list(model.parameters())
        sums = torch.zeros(6, device=self.device)  # policy loss, value loss, entropy, clip fraction, grad norm, anchor KL
        n_steps, last_kl, kl_stop = 0, 0.0, False
        anchor = self.anchor_model
        use_anchor = anchor is not None and cfg.anchor_coef > 0
        meter = self._anchor_meter(data, mb) if anchor is not None else {}
        model.train()
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(N, device=self.device, generator=self.gen)
            for start in range(0, N, mb):
                idx = perm[start:start + mb]
                if use_anchor:  # the full distribution is needed: model(obs) -> (logits, value), as evaluate_actions computes it
                    obs_mb = data["obs"][idx]
                    logits, value = model(obs_mb)
                    logp_all, m = D.masked_log_probs(logits, data["mask"][idx])
                    logp = logp_all.gather(-1, data["actions"][idx].unsqueeze(-1)).squeeze(-1)
                    entropy = D.entropy(logp_all, m)
                    with torch.no_grad():
                        ref_all = D.masked_log_probs(anchor(obs_mb)[0], m)[0]
                    a_kl = (D.kl(ref_all, logp_all, m) if cfg.anchor_kl == "forward" else D.kl(logp_all, ref_all, m)).mean()
                else:
                    logp, entropy, value = model.evaluate_actions(data["obs"][idx], data["mask"][idx], data["actions"][idx])
                    a_kl = torch.zeros((), device=self.device)
                log_ratio = logp - data["log_probs"][idx]
                ratio = log_ratio.exp()
                a = adv[idx]
                pg_loss = -torch.min(ratio * a, ratio.clamp(1.0 - clip, 1.0 + clip) * a).mean()
                ret = returns[idx]
                if cfg.clip_vloss:
                    v_old = values_old[idx]
                    v_clipped = v_old + (value - v_old).clamp(-cfg.vf_clip_coef, cfg.vf_clip_coef)
                    v_loss = 0.5 * torch.max((value - ret) ** 2, (v_clipped - ret) ** 2).mean()
                elif cfg.value_expectile != 0.5:
                    w = torch.where(ret > value, cfg.value_expectile, 1.0 - cfg.value_expectile)
                    v_loss = (w * (value - ret) ** 2).mean()
                else:
                    v_loss = 0.5 * ((value - ret) ** 2).mean()
                ent = entropy.mean()
                loss = pg_loss + cfg.vf_coef * v_loss - ent_coef * ent
                if use_anchor:
                    loss = loss + cfg.anchor_coef * a_kl
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > clip).float().mean()
                    last_kl, loss_val = torch.stack([approx_kl, loss]).tolist()
                if not (math.isfinite(last_kl) and math.isfinite(loss_val)):
                    raise FloatingPointError(
                        f"non-finite PPO loss at update {self.update_idx} (loss={loss_val}, approx_kl={last_kl}); "
                        f"reward scale {self.reward_scale:.4g}, lr {lr:.3g}")
                if cfg.target_kl > 0 and last_kl > 1.5 * cfg.target_kl:
                    kl_stop = True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.max_grad_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                else:
                    grad_norm = torch.zeros((), device=self.device)
                self.optimizer.step()
                sums += torch.stack([pg_loss.detach(), v_loss.detach(), ent.detach(), clip_frac, grad_norm.detach(), a_kl.detach()])
                n_steps += 1
            if kl_stop:
                break
        model.eval()
        pl, vl, en, cf, gn, ak = (sums / max(n_steps, 1)).tolist()
        out = {"policy_loss": pl, "value_loss": vl, "entropy": en, "clip_frac": cf, "grad_norm": gn,
               "approx_kl": last_kl, "kl_stop": float(kl_stop), "minibatches": n_steps, "explained_var": explained_var}
        if use_anchor:
            out["anchor_kl"] = ak  # the KL term of the loss, averaged over the minibatches (in the direction of anchor_kl)
        out["anchor_meter"] = meter
        return out

    @torch.no_grad()
    def _anchor_meter(self, data: dict, n: int) -> dict:
        """KL between the rollout policy and the reference in both directions, on ``n`` states of the batch taken at a fixed stride
        (all time steps and envs, no random draw), before the update: the size of the drift away from the reference.  Also the
        share of each action group in the two distributions (``action_groups``)."""
        N = int(data["obs"].shape[0])
        idx = torch.arange(0, N, max(1, N // max(1, n)), device=self.device)[:n]
        obs, mask = data["obs"][idx], data["mask"][idx]
        logp, m = D.masked_log_probs(self.model(obs)[0], mask)
        ref = D.masked_log_probs(self.anchor_model(obs)[0], m)[0]
        out = {"kl_fwd": float(D.kl(ref, logp, m).mean()), "kl_rev": float(D.kl(logp, ref, m).mean())}
        if self.action_groups:
            p, q = logp.exp(), ref.exp()
            for name, (a, b) in self.action_groups.items():
                out[f"p_{name}"] = float(p[:, a:b].sum(-1).mean())
                out[f"ref_{name}"] = float(q[:, a:b].sum(-1).mean())
        return out

    # ------------------------------------------------------------------ anchor
    @property
    def anchor_configured(self) -> bool:
        """True if this run has (or may get) a reference: then progress.csv carries the anchor columns."""
        c = self.cfg
        return self.anchor_model is not None or c.anchor_coef > 0 or bool(c.anchor_ref) or c.anchor_eval_steps > 0

    def set_anchor(self, source: nn.Module | dict, info: dict | None = None) -> None:
        """Make a frozen copy of ``source`` (a network like the trainer's, or its ``state_dict``) the reference of the anchor.
        ``info`` (plain data: the step it comes from, its evaluation) is kept with it and stored in checkpoints."""
        ref = copy.deepcopy(self.model)
        ref.load_state_dict(source if isinstance(source, dict) else source.state_dict())
        ref.eval()
        ref.requires_grad_(False)
        self.anchor_model, self.anchor_info = ref, dict(info or {})

    def load_anchor(self, path: str | Path) -> dict:
        """Take the policy of the checkpoint ``path`` as the reference (its network must be the trainer's)."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        stored = ckpt.get("model_class", model_class_name(ActorCritic))
        if stored != model_class_name(self.model) or ckpt["model_kwargs"] != self.model.config_dict():
            raise ValueError(f"anchor reference {path}: network {stored} {ckpt['model_kwargs']} does not match the trainer's "
                             f"{model_class_name(self.model)} {self.model.config_dict()}")
        self.set_anchor(ckpt["model"], {"source": str(path), "step": int(ckpt.get("global_step", 0))})
        return ckpt

    # ------------------------------------------------------------------ training loop
    def hyper(self, total_steps: int | None = None) -> tuple[float, float]:
        """(learning rate, entropy coefficient) at the current training progress."""
        cfg = self.cfg
        frac = self.global_step / max(1, total_steps or cfg.total_steps)
        lr = schedule(cfg.lr_schedule, cfg.lr, cfg.lr * cfg.lr_end_frac, frac)
        if cfg.lr_warmup_frac > 0 and frac < cfg.lr_warmup_frac:
            per_update = self.buffer.size / max(1, total_steps or cfg.total_steps)
            lr *= min(1.0, (frac + per_update) / cfg.lr_warmup_frac)
        return lr, schedule(cfg.ent_schedule, cfg.ent_coef, cfg.ent_coef_final, frac)

    def warm_up(self, decisions_per_env: int) -> int:
        """Play ``decisions_per_env`` decisions in every env with the current policy and learn nothing.

        After a resume every environment starts a new game at once (the env state is not in the
        checkpoint), so the next updates would see almost only early-game states and the late game
        would hardly be trained for tens of millions of decisions.  Playing first lets the staggered
        resets spread the envs over the phases of a game as in a running training; that takes about
        as many decisions as the episode limit (an env's staggered first episode can last that long).
        The step counter and the schedules do not move; the return statistics of the reward scaling
        do (and with them the value head, which follows the reward scale).  Returns the number of
        rollouts played."""
        n = max(0, int(decisions_per_env)) // self.cfg.rollout_len
        for _ in range(n):
            self.collect()
        return n

    def train_one_update(self, total_steps: int | None = None) -> dict:
        """One rollout + one PPO update; returns the row of statistics that is logged."""
        cfg, buf = self.cfg, self.buffer
        lr, ent_coef = self.hyper(total_steps)
        t0 = time.perf_counter()
        roll = self.collect()
        t1 = time.perf_counter()
        upd = self.update(lr, ent_coef)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        self.global_step += buf.size
        self.update_idx += 1
        self._wall += t2 - t0

        row: dict[str, float] = {
            "steps": self.global_step, "update": self.update_idx, "fps": buf.size / (t2 - t0),
            "collect_s": t1 - t0, "update_s": t2 - t1, "wall_s": self._wall,
        }
        row.update({f"episode/{k}": v for k, v in summarize_episodes(list(self.recent)).items()})
        row["episode/count"] = roll["episodes"]
        row["episode/total"] = self.episodes_total
        row["reward/step_mean"] = roll["reward_step"]
        row.update({f"reward/{k}": v for k, v in roll["terms"].items()})
        row["reward/return_std"] = self.ret_scaler.std
        row["reward/scale"] = self.reward_scale
        row.update({f"loss/{k}": float(upd[k]) for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                                                          "explained_var", "grad_norm", "kl_stop", "minibatches")})
        if self.anchor_configured:  # every column from the first row on (progress.csv fixes its columns then); NaN without a reference
            nan = float("nan")
            keys = ["kl_fwd", "kl_rev"] + [f"{w}_{g}" for g in (self.action_groups or {}) for w in ("p", "ref")]
            meter = upd["anchor_meter"]
            row["loss/anchor_kl"] = float(upd.get("anchor_kl", nan))
            row.update({f"anchor/{k}": float(meter.get(k, nan)) for k in keys})
            row["anchor/coef"] = self.cfg.anchor_coef
            row["anchor/ref_step"] = float(self.anchor_info.get("step", nan)) if self.anchor_model is not None else nan
            row["anchor/ref_launched_rate"] = float(self.anchor_info.get("launched_rate", nan)) if self.anchor_model is not None else nan
        row["opt/lr"], row["opt/ent_coef"] = lr, ent_coef
        row["value/mean_raw"] = float(buf.values.mean()) * self.value_denorm
        row["policy/valid_actions"] = float(buf.mask.sum(-1, dtype=torch.float32).mean())
        if self.action_groups:
            counts = torch.bincount(buf.actions.view(-1), minlength=self.n_actions).cumsum(0).tolist()
            cum = [0] + counts
            for name, (a, b) in self.action_groups.items():
                row[f"actions/{name}"] = (cum[b] - cum[a]) / buf.size
        if self.stats_hook is not None:
            row.update({k: float(v) for k, v in self.stats_hook(self).items()})
        self.history.append(row)
        return row

    @staticmethod
    def format_row(row: dict) -> str:
        g = lambda k: row.get(k, float("nan"))
        big = lambda x: f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"
        return (f"[{int(g('update')):5d}] steps {big(g('steps'))} fps {big(g('fps'))} | "
                f"ep ret {g('episode/return_mean'):.2f} len {g('episode/length_mean'):.0f} hrs {g('episode/game_hours_mean'):.2f} "
                f"win {g('episode/launched_rate'):.2f} techs {g('episode/techs_mean'):.1f}/{g('episode/techs_max'):.0f} "
                f"parts {g('episode/rocket_parts_max'):.0f} (n={int(g('episode/count'))}) | r/step {g('reward/step_mean'):.4f} | "
                f"ent {g('loss/entropy'):.3f} kl {g('loss/approx_kl'):.4f} clip {g('loss/clip_frac'):.3f} "
                f"ev {g('loss/explained_var'):.3f} vl {g('loss/value_loss'):.4f} pl {g('loss/policy_loss'):.4f} | "
                f"lr {g('opt/lr'):.2e}")

    def learn(self, total_steps: int | None = None, callback: Callable[["PPO", dict], bool | None] | None = None) -> dict:
        """Train until ``global_step >= total_steps`` (default ``cfg.total_steps``).

        ``callback(trainer, row)`` runs after every update; returning ``False`` stops training.
        Returns the last statistics row.
        """
        cfg = self.cfg
        total = int(total_steps or cfg.total_steps)
        row: dict = {}
        self.logger.write_json("config.json", self.describe())
        while self.global_step < total:
            row = self.train_one_update(total)
            if cfg.log_interval > 0 and self.update_idx % cfg.log_interval == 0:
                self.logger.log(self.global_step, row)
                self.logger.print(self.format_row(row))
            if self.run_dir is not None and cfg.save_interval > 0 and self.update_idx % cfg.save_interval == 0:
                self._save_periodic(row)
            n = cfg.snapshot_steps
            if self.run_dir is not None and n > 0 and self.global_step // n > (self.global_step - self.buffer.size) // n:
                self.save_snapshot()
            if callback is not None and callback(self, row) is False:
                break
        if self.run_dir is not None:
            self._save_periodic(row)
        return row

    def _save_periodic(self, row: dict) -> None:
        assert self.run_dir is not None
        self.save(self.run_dir / "ckpt_latest.pt")
        mean_ret = row.get("episode/return_mean", float("nan")) if row else float("nan")
        if len(self.recent) >= min(self.cfg.stat_window, 20) and math.isfinite(mean_ret) and mean_ret > self.best_return:
            self.best_return = mean_ret
            self.save(self.run_dir / "ckpt_best.pt")

    def describe(self) -> dict:
        return {"config": asdict(self.cfg), "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                "num_envs": self.num_envs, "device": str(self.device), "spec_fingerprint": self.spec_fingerprint,
                "model": model_class_name(self.model), "model_kwargs": self.model.config_dict(),
                "parameters": sum(p.numel() for p in self.model.parameters()), "env": type(self.env).__name__,
                "backend": type(getattr(self.env, "backend", None)).__name__ if hasattr(self.env, "backend") else None}

    # ------------------------------------------------------------------ checkpoints
    def checkpoint(self) -> dict:
        """Everything needed to resume training or to deploy the policy (plain tensors / numbers only)."""
        return {
            "format": CHECKPOINT_FORMAT,
            "model": self.model.state_dict(),
            "model_kwargs": self.model.config_dict(),
            "model_class": model_class_name(self.model),
            "optimizer": self.optimizer.state_dict(),
            "return_rms": self.ret_scaler.state_dict(),
            "reward_scale": self.reward_scale,
            "value_denorm": self.value_denorm,
            "config": asdict(self.cfg),
            "spec_fingerprint": self.spec_fingerprint,
            "global_step": self.global_step,
            "update": self.update_idx,
            "episodes_total": self.episodes_total,
            "best_return": self.best_return,
            "wall_s": self._wall,
            "recent_episodes": list(self.recent),
            **({"anchor": {"model": self.anchor_model.state_dict(), "info": dict(self.anchor_info)}}
               if self.anchor_model is not None else {}),
        }

    def snapshot(self) -> dict:
        """The checkpoint without the optimiser state and the window of recent episodes: what ``Policy.load`` needs, and
        enough to resume from (with a fresh optimiser).  About a third of the size of a checkpoint."""
        state = self.checkpoint()
        del state["optimizer"], state["recent_episodes"]
        state.pop("anchor", None)  # a snapshot is a policy; a run trained on from it names its reference again (anchor_ref)
        state["snapshot"] = True
        return state

    def save(self, path: str | Path, state: dict | None = None) -> Path:
        """Write ``state`` (default: the full checkpoint) to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        torch.save(self.checkpoint() if state is None else state, tmp)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint
        return path

    def save_snapshot(self) -> Path:
        """``<run_dir>/snapshots/snap_<global_step>.pt`` (zero-padded, so the names sort by step)."""
        assert self.run_dir is not None
        return self.save(self.run_dir / SNAPSHOT_DIR / f"snap_{self.global_step:012d}.pt", self.snapshot())

    def load(self, path: str | Path, *, strict_spec: bool = True, load_optimizer: bool = True) -> dict:
        """Restore model, optimiser, normaliser statistics and counters from a checkpoint (resume)."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        fp = ckpt.get("spec_fingerprint")
        if strict_spec and fp is not None and self.spec_fingerprint is not None and fp != self.spec_fingerprint:
            from ..spec import retired_spec_reason  # a retired bill version says so (bill v5), instead of a bare mismatch
            why = retired_spec_reason(fp)
            raise ValueError(f"checkpoint {path} was trained for spec {fp}, the environment has {self.spec_fingerprint}" + (f": {why}" if why else ""))
        stored = ckpt.get("model_class", model_class_name(ActorCritic))  # checkpoints without the key hold the MLP
        if stored != model_class_name(self.model) or ckpt["model_kwargs"] != self.model.config_dict():
            raise ValueError(f"checkpoint network {stored} {ckpt['model_kwargs']} does not match the trainer's "
                             f"{model_class_name(self.model)} {self.model.config_dict()}")
        self.model.load_state_dict(ckpt["model"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        elif load_optimizer:  # a snapshot (save_snapshot) holds no optimiser state
            self.logger.print(f"note: {path} holds no optimiser state (a snapshot): Adam starts afresh")
        self.ret_scaler.load_state_dict(ckpt["return_rms"])
        self.reward_scale = float(ckpt["reward_scale"])
        self.global_step, self.update_idx = int(ckpt["global_step"]), int(ckpt["update"])
        self.episodes_total, self.best_return = int(ckpt["episodes_total"]), float(ckpt["best_return"])
        self._wall = float(ckpt.get("wall_s", 0.0))
        self.recent.clear()
        self.recent.extend(ckpt.get("recent_episodes", []))
        if "anchor" in ckpt:
            self.set_anchor(ckpt["anchor"]["model"], ckpt["anchor"]["info"])
        else:
            self.anchor_model, self.anchor_info = None, {}
        self.gen.manual_seed(self.cfg.seed + self.update_idx)  # env state is not restored; continue with fresh noise
        self._obs = self._mask = None
        return ckpt

    def close(self) -> None:
        self.logger.close()
