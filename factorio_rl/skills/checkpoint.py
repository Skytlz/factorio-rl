"""A policy trained in the arena, as a job skill: the checkpoint format of ``PPO.save`` read by ``agent.model.Policy``.

``scripts/micro_train.py`` (and the arena training slice C writes) save ``PPO.checkpoint()`` dicts; ``Policy.load`` rebuilds the network
(the default MLP, or a custom module passed as ``model=``) and checks the ArenaSpec fingerprint.  No arena-trained checkpoint exists
yet: this loader is tested with a randomly initialised network of the right shape (``random_checkpoint``), and says so in the job
record through ``skill_hash``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from ..agent.model import ActorCritic, Policy, model_class_name


class CheckpointSkill:
    def __init__(self, policy: Policy, skill_hash: str, deterministic: bool = True):
        self.policy, self.skill_hash, self.deterministic = policy, skill_hash, deterministic

    @classmethod
    def load(cls, path, arena_spec, *, deterministic: bool = True, model=None, strict_spec: bool = True) -> "CheckpointSkill":
        path = Path(path)
        policy = Policy.load(path, spec=arena_spec, model=model, strict_spec=strict_spec)
        digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        return cls(policy, f"ckpt:{digest}", deterministic)

    def reset(self) -> None:
        pass

    def act(self, obs: torch.Tensor, mask: torch.Tensor) -> int:
        return int(self.policy.act(obs.reshape(1, -1), mask.reshape(1, -1), self.deterministic).reshape(-1)[0])


def random_checkpoint(arena_spec, path, seed: int = 0, hidden: int = 32, layers: int = 2) -> Path:
    """Write a checkpoint of a RANDOMLY initialised default network of the arena's shape (the test of the loader; not a skill)."""
    torch.manual_seed(seed)
    model = ActorCritic(arena_spec.obs_dim, arena_spec.n_actions, hidden_size=hidden, num_layers=layers)
    ckpt = {"format": "ppo-checkpoint/test", "model": model.state_dict(), "model_kwargs": model.config_dict(),
            "model_class": model_class_name(model), "spec_fingerprint": arena_spec.fingerprint, "value_denorm": 1.0}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path
