"""Masked actor-critic network and the :class:`Policy` deployment wrapper.

``ActorCritic`` is the default trainable module (MLP trunk(s) with LayerNorm, a small-gain
policy head, a scalar value head).  The trainer accepts any other ``nn.Module`` that offers
the methods of :class:`ActorCriticLike` (``PPO(env, cfg, model=my_module)``).  ``Policy``
wraps a trained module for use outside training - e.g. to drive the real game with batch
size 1 on the CPU::

    policy = Policy.load("runs/x/ckpt_latest.pt", device="cpu", spec=spec)
    action = policy.act(obs, mask)                          # LongTensor [B], sampled
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

import numpy as np
import torch
from torch import nn

from . import distributions as D

_ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU, "elu": nn.ELU}
MODEL_METHODS = ("act", "value", "evaluate_actions", "scale_value_head", "config_dict")


class ActorCriticLike(Protocol):
    """What the trainer and :class:`Policy` need from a network (besides being an ``nn.Module``).

    Observations arrive as the environment delivers them (``[B, obs_dim]`` float32; a
    convolutional network reshapes them itself), masks as ``[B, n_actions]`` bool.  Values are
    in the critic's own (reward-scaled) units.  Use :mod:`factorio_rl.agent.distributions`
    for the masked distribution, so that an invalid action can never be emitted.
    """

    def act(self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False,
            generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (action [B] long, log-prob of that action [B], value [B])."""

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """-> value [B]."""

    def evaluate_actions(self, obs: torch.Tensor, mask: torch.Tensor,
                         actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (log-prob of ``actions`` [B], entropy [B], value [B]), differentiable."""

    def scale_value_head(self, factor: float) -> None:
        """Multiply every future value prediction by ``factor`` (exactly, in place)."""

    def config_dict(self) -> dict:
        """Constructor arguments as plain Python data (stored in checkpoints, compared on resume)."""


def model_class_name(model) -> str:
    cls = model if isinstance(model, type) else type(model)
    return f"{cls.__module__}.{cls.__qualname__}"


def check_model(model) -> None:
    """Raise ``TypeError`` unless ``model`` is an ``nn.Module`` with the :class:`ActorCriticLike` methods."""
    missing = [m for m in MODEL_METHODS if not callable(getattr(model, m, None))]
    if not isinstance(model, nn.Module) or missing:
        raise TypeError(f"model must be an nn.Module offering {', '.join(MODEL_METHODS)}; "
                        f"{type(model).__name__} " + (f"lacks {', '.join(missing)}" if missing else "is not an nn.Module"))


def _init_linear(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _trunk(in_dim: int, hidden: int, layers: int, activation: str, layer_norm: bool) -> nn.Sequential:
    act = _ACTIVATIONS[activation]
    gain = nn.init.calculate_gain("tanh") if activation == "tanh" else math.sqrt(2.0)
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers):
        mods.append(_init_linear(nn.Linear(d, hidden), gain))
        if layer_norm:
            mods.append(nn.LayerNorm(hidden))
        mods.append(act())
        d = hidden
    return nn.Sequential(*mods)


class ActOutput(NamedTuple):
    action: torch.Tensor  # [B] long
    log_prob: torch.Tensor  # [B]
    value: torch.Tensor  # [B] in the critic's (reward-scaled) units


class ActorCritic(nn.Module):
    """MLP actor-critic for a discrete action space with invalid-action masking.

    Each trunk layer is ``Linear -> LayerNorm -> activation``.  Initialisation: orthogonal
    with gain sqrt(2) in the trunk, ``policy_head_gain`` (small, default 0.01: the initial
    policy is uniform over the valid actions) for the policy head and 1 for the value head;
    all biases zero.  With ``separate_value_trunk`` the critic has its own trunk, so value
    gradients cannot disturb the policy features.
    """

    def __init__(self, obs_dim: int, n_actions: int, *, hidden_size: int = 512, num_layers: int = 3,
                 activation: str = "relu", layer_norm: bool = True, separate_value_trunk: bool = True,
                 policy_head_gain: float = 0.01):
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose from {sorted(_ACTIVATIONS)}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.kwargs = dict(hidden_size=int(hidden_size), num_layers=int(num_layers), activation=activation,
                           layer_norm=bool(layer_norm), separate_value_trunk=bool(separate_value_trunk),
                           policy_head_gain=float(policy_head_gain))
        self.pi_trunk = _trunk(self.obs_dim, hidden_size, num_layers, activation, layer_norm)
        self.v_trunk = _trunk(self.obs_dim, hidden_size, num_layers, activation, layer_norm) if separate_value_trunk else None
        self.pi_head = _init_linear(nn.Linear(hidden_size, self.n_actions), policy_head_gain)
        self.v_head = _init_linear(nn.Linear(hidden_size, 1), 1.0)

    # ------------------------------------------------------------------ forward passes
    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.pi_head(self.pi_trunk(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """[B] state value in the critic's (reward-scaled) units."""
        trunk = self.v_trunk if self.v_trunk is not None else self.pi_trunk
        return self.v_head(trunk(obs)).squeeze(-1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (unmasked logits [B, A], value [B])."""
        h = self.pi_trunk(obs)
        hv = self.v_trunk(obs) if self.v_trunk is not None else h
        return self.pi_head(h), self.v_head(hv).squeeze(-1)

    def act(self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False,
            generator: torch.Generator | None = None) -> ActOutput:
        """Choose one valid action per row (sampled, or the most probable one)."""
        logits, value = self.forward(obs)
        logp_all, mask = D.masked_log_probs(logits, mask)
        action = D.mode(logp_all, mask) if deterministic else D.sample(logp_all, mask, generator)
        return ActOutput(action, logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1), value)

    def evaluate_actions(self, obs: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor):
        """-> (log-prob of ``actions`` [B], entropy over the valid actions [B], value [B])."""
        logits, value = self.forward(obs)
        logp_all, mask = D.masked_log_probs(logits, mask)
        return logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1), D.entropy(logp_all, mask), value

    # ------------------------------------------------------------------ utilities
    @torch.no_grad()
    def scale_value_head(self, factor: float) -> None:
        """Multiply every value prediction by ``factor`` exactly (used when the reward scale changes)."""
        self.v_head.weight.mul_(factor)
        self.v_head.bias.mul_(factor)

    def config_dict(self) -> dict:
        return {"obs_dim": self.obs_dim, "n_actions": self.n_actions, **self.kwargs}

    @classmethod
    def from_config(cls, cfg: dict) -> "ActorCritic":
        cfg = dict(cfg)
        return cls(cfg.pop("obs_dim"), cfg.pop("n_actions"), **cfg)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Policy:
    """A trained policy, usable without any of the training machinery.

    ``act`` accepts torch tensors or numpy arrays, batched (``obs [B, D]``, ``mask [B, A]``) or
    a single state (``obs [D]``, ``mask [A]``), on any device (they are moved to the policy's
    device) and returns a LongTensor of actions on the policy's device (shape ``[B]``, or
    ``[]`` for a single state).  It never returns an action that ``mask`` forbids.

    ``model`` is an :class:`ActorCritic` or any module with the :class:`ActorCriticLike`
    methods; ``probs`` and ``act_info`` additionally need ``model(obs) -> (logits, value)``.
    """

    def __init__(self, model: nn.Module, *, value_denorm: float = 1.0, spec_fingerprint: str | None = None,
                 seed: int | None = None, meta: dict | None = None):
        self.model = model
        self.device = next(model.parameters()).device
        self.obs_dim: int | None = getattr(model, "obs_dim", None)  # None: the shape is not checked
        self.n_actions: int | None = getattr(model, "n_actions", None)
        self.value_denorm = float(value_denorm)  # raw value = critic output * value_denorm
        self.spec_fingerprint = spec_fingerprint
        self.meta = meta or {}
        self.generator: torch.Generator | None = None
        if seed is not None:
            self.seed(seed)

    def seed(self, seed: int) -> "Policy":
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        return self

    # ------------------------------------------------------------------ inputs
    def _prep(self, obs, mask=None):
        obs = torch.as_tensor(np.asarray(obs) if not torch.is_tensor(obs) else obs, dtype=torch.float32, device=self.device)
        single = obs.dim() == 1
        if single:
            obs = obs.unsqueeze(0)
        if obs.dim() != 2 or (self.obs_dim is not None and obs.shape[-1] != self.obs_dim):
            raise ValueError(f"obs has shape {tuple(obs.shape)}, expected [B, {self.obs_dim or 'obs_dim'}]")
        if mask is None:
            return obs, None, single
        mask = torch.as_tensor(np.asarray(mask) if not torch.is_tensor(mask) else mask, device=self.device).bool()
        if single and mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.dim() != 2 or mask.shape[0] != obs.shape[0] or (self.n_actions is not None and mask.shape[1] != self.n_actions):
            raise ValueError(f"mask has shape {tuple(mask.shape)}, expected [{obs.shape[0]}, {self.n_actions or 'n_actions'}]")
        return obs, mask, single

    def _logits_value(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            logits, value = self.model(obs)
        except (NotImplementedError, TypeError, ValueError) as e:
            raise TypeError(f"{type(self.model).__name__} must implement forward(obs) -> (logits, value) "
                            f"for Policy.probs / Policy.act_info") from e
        return logits, value

    # ------------------------------------------------------------------ API
    @torch.inference_mode()
    def act(self, obs, mask, deterministic: bool = False) -> torch.Tensor:
        """Valid action(s) for the given state(s): a sample, or the arg-max if ``deterministic``.

        Sampling is the default on purpose: PPO optimises the *stochastic* policy, and its arg-max
        can sit in a state forever (e.g. repeat WAIT where sampling would soon move on).
        """
        obs, mask, single = self._prep(obs, mask)
        action = self.model.act(obs, mask, deterministic=deterministic, generator=self.generator)[0]
        return action[0] if single else action

    @torch.inference_mode()
    def act_info(self, obs, mask, deterministic: bool = False) -> dict:
        """Like :meth:`act` but also returns ``log_prob``, ``value`` (raw reward units), ``probs`` and ``entropy``."""
        obs, mask, single = self._prep(obs, mask)
        logits, value = self._logits_value(obs)
        logp_all, mask = D.masked_log_probs(logits, mask)
        action = D.mode(logp_all, mask) if deterministic else D.sample(logp_all, mask, self.generator)
        out = {"action": action, "log_prob": logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1),
               "value": value * self.value_denorm, "probs": logp_all.exp(), "entropy": D.entropy(logp_all, mask)}
        return {k: v[0] for k, v in out.items()} if single else out

    @torch.inference_mode()
    def probs(self, obs, mask) -> torch.Tensor:
        """Action probabilities [B, A]; exactly 0 for invalid actions."""
        obs, mask, single = self._prep(obs, mask)
        p = D.masked_log_probs(self._logits_value(obs)[0], mask)[0].exp()
        return p[0] if single else p

    @torch.inference_mode()
    def value(self, obs) -> torch.Tensor:
        """State value in *raw* (unscaled) reward units."""
        obs, _, single = self._prep(obs)
        v = self.model.value(obs) * self.value_denorm
        return v[0] if single else v

    # ------------------------------------------------------------------ persistence
    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: torch.device | str = "cpu", *, spec=None, strict_spec: bool = True,
                        seed: int | None = None, model: nn.Module | Callable[[dict], nn.Module] | None = None) -> "Policy":
        fp = ckpt.get("spec_fingerprint")
        want = getattr(spec, "fingerprint", spec) if spec is not None else None
        if strict_spec and want is not None and fp is not None and want != fp:
            from ..spec import retired_spec_reason  # a retired bill version says so
            why = retired_spec_reason(fp)
            raise ValueError(f"checkpoint was trained for spec {fp}, but the current spec is {want}" + (f": {why}" if why else ""))
        stored = ckpt.get("model_class", model_class_name(ActorCritic))  # checkpoints without the key hold the MLP
        if model is None:
            if stored != model_class_name(ActorCritic):
                raise ValueError(f"the checkpoint holds a {stored}, not the default ActorCritic: pass model=<a constructed "
                                 f"module> or model=<callable(config_dict) -> module> to load it")
            model = ActorCritic.from_config(ckpt["model_kwargs"])
        elif not isinstance(model, nn.Module):
            model = model(ckpt["model_kwargs"])
        check_model(model)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        meta = {k: ckpt.get(k) for k in ("global_step", "update", "config", "episodes_total", "best_return", "model_class")}
        return cls(model, value_denorm=float(ckpt.get("value_denorm", 1.0)), spec_fingerprint=fp, seed=seed, meta=meta)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu", *, spec=None, strict_spec: bool = True,
             seed: int | None = None, model: nn.Module | Callable[[dict], nn.Module] | None = None) -> "Policy":
        """Load the policy stored in a training checkpoint (see ``PPO.save``).

        ``spec`` (a ``MacroSpec`` or a fingerprint string) is compared with the fingerprint in
        the checkpoint; a mismatch raises unless ``strict_spec=False``.  ``model`` is only
        needed for a checkpoint of a custom network (``PPO(env, cfg, model=...)``): the
        constructed module to load the weights into, or a callable that builds it from the
        stored ``config_dict()``.  Checkpoints of the default MLP need nothing.
        """
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        return cls.from_checkpoint(ckpt, device, spec=spec, strict_spec=strict_spec, seed=seed, model=model)
