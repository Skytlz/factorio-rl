"""The arena's observation and mask of a job's window, assembled with the arena's own functions.

The mod (``macro_job_obs``) returns raw facts about the window of the running job: plane writes of ``planes.lua`` (the encoder of the
arena), one row of free anchors per mask class, the tiles the job placed, the bill, the goal tile, the blocked tiles and the ore.
Here they are put into the planes by ``ArenaVecEnv._apply_sense`` and ``_apply_rows`` and the observation and mask are built by
``ArenaVecEnv._observe`` / ``_build_mask``, called on a one-arena stand-in with the same attributes: the tensors are the arena's by
construction, not by a second implementation.  What can differ from an arena of the same layout is listed in docs/EXECUTOR.md 14.3.
"""
from __future__ import annotations

import types as _types

import numpy as np
import torch

from ..envs.micro_env import _DELTA, _SENSE, ORE_LEVELS, ArenaVecEnv
from .task import JobTask


class JobView:
    def __init__(self, jt: JobTask):
        self.jt, self.spec = jt, jt.spec

    def _stand_in(self) -> _types.SimpleNamespace:
        sp = self.spec
        H, W, nt = sp.H, sp.W, sp.n_types
        ns = _types.SimpleNamespace(
            spec=sp, num_envs=1, device=torch.device("cpu"), placement_steps=sp.placement_steps, _t=0,
            _planes=np.zeros((1, sp.n_planes, H, W), np.float32), _counts=np.zeros((1, 2, H, W), np.int16),
            _free=np.zeros((1, sp.n_classes, H, W), bool), _inv=np.zeros((1, nt), np.int64),
            _inv0=np.maximum(sp.counts, 1)[None, :].astype(np.int64), _own=np.zeros((1, H, W), bool), _locked=np.zeros(1, bool),
            _mask_np=np.zeros((1, sp.n_actions), bool), _arange_w=np.arange(W, dtype=np.uint32))
        ns._build_mask = _types.MethodType(ArenaVecEnv._build_mask, ns)
        return ns

    def observe(self, reply: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``macro_job_obs`` reply -> ``(obs [1, obs_dim], mask [1, n_actions])`` exactly as ``ArenaVecEnv`` would give them."""
        sp, task = self.spec, self.jt.task
        ns = self._stand_in()
        planes = ns._planes
        W = sp.W
        for x, y, amount in reply.get("ore") or []:
            level = int(min(ORE_LEVELS, max(1, round(amount / task.ore_unit))))
            planes[0, 0, y, x] = level / ORE_LEVELS
        planes[0, sp.plane("blocked")] = np.asarray(reply["blocked"], np.float32).reshape(W, W)
        if task.goal_planes:
            for x, y in reply["goal"]:
                planes[0, sp.C_GOAL, y, x] = 1.0
        hexs = reply.get("planes") or ""
        sense = np.frombuffer(bytes.fromhex(hexs), _SENSE) if hexs else np.zeros(0, _SENSE)
        ArenaVecEnv._apply_sense(ns, sense, 0)
        entries = [(0, ci, y, int(v)) for ci, r in enumerate(reply["rows"]) for y, v in enumerate(r)]
        rows = np.array(entries, _DELTA)
        ArenaVecEnv._apply_rows(ns, rows, 0)
        ns._inv[0] = np.asarray(reply["inv"], np.int64)
        for x, y in reply["own"]:
            ns._own[0, y, x] = True
        ns._t = int(reply["used"])
        return ArenaVecEnv._observe(ns)
