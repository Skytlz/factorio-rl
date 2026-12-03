"""The stub oracle, acting THROUGH the job interface from the observation (declared ``oracle_skill_stub`` in virtual_scope).

It is plumbing, not a learned skill: it reads the arena-format observation and mask of the job's window (``JobView``), finds the goal
tile (the depot chest, goal plane 0) and plans the chain the level asks for with the ArenaSpec's own geometry: an inserter that picks
up from the goal tile, a furnace on its drop tile, an inserter that picks up from the furnace and a chest on that inserter's drop
tile.  It prefers tiles of the ``powered`` plane.  It never reads anything the observation does not carry.  When the next planned
action has stopped being legal it plans the REST of the chain again around what it has placed; when no chain fits (the block is
blocked) it ends the job (``done``): a clean failure.
"""
from __future__ import annotations

import numpy as np
import torch

from .task import JobTask
from ..envs.micro_oracles import Level4Oracle

ROLES = ("ins1", "furnace", "ins2", "chest")


class OracleSkillStub:
    skill_hash = "oracle"

    def __init__(self, jt: JobTask, shared: bool = True):
        self.spec = jt.spec
        names = self.spec.types
        self.ins = "inserter" if "inserter" in names else next(n for n in names if "inserter" in n)
        self.furnace = next(n for n in names if "furnace" in n)
        self.chest = next(n for n in names if "chest" in n)
        self.queue: list[tuple[str, tuple, int]] | None = None  # (role, (x, y, d), action)
        self.placed: dict[str, tuple] = {}
        self.replans = 0
        # slice C's oracle of the arena level (planes and mask only): the plan of a job that starts from an empty window
        self.shared = Level4Oracle(self.spec) if shared else None
        self.shared_plans = 0
        self.notes: list[str] = []  # why it ended a job early, or planned again (read by the driver)

    def reset(self) -> None:
        self.queue, self.placed, self.replans = None, {}, 0

    def act(self, obs: torch.Tensor, mask: torch.Tensor) -> int:
        spec = self.spec
        m = mask.reshape(-1).numpy() if torch.is_tensor(mask) else np.asarray(mask).reshape(-1)
        planes = (obs.reshape(spec.obs_shape) if torch.is_tensor(obs) else torch.as_tensor(obs).reshape(spec.obs_shape)).numpy()
        if self.queue is None:
            self.queue = self._plan(planes, m, {}) or []
        if self.queue and not m[self.queue[0][2]] and self.replans < 3:
            self.notes.append(f"planned but masked: {spec.describe_action(self.queue[0][2])}; planning the rest again")
            self.replans += 1
            self.queue = self._plan(planes, m, dict(self.placed)) or []
        if self.queue:
            role, pos, a = self.queue.pop(0)
            if m[a]:
                self.placed[role] = pos
                return a
            self.notes.append(f"planned but masked: {spec.describe_action(a)}")
            self.queue = []
        return spec.A_DONE

    # ------------------------------------------------------------------ planning
    def _plan(self, planes: np.ndarray, m: np.ndarray, fixed: dict) -> list | None:
        """The actions of the roles not yet ``fixed`` (placed): search the chain; None when none fits."""
        sp = self.spec
        if not fixed and self.shared is not None:
            acts, why = self.shared._solve(planes, m)
            if acts is not None:
                self.shared_plans += 1
                return [(r, self.spec.decode_action(a)[1:4], a) for r, a in zip(ROLES, acts)]
            self.notes.append(f"shared level-4 oracle gave no plan ({why}); the stub plans itself")
        W, H = sp.W, sp.H
        goal = np.argwhere(planes[sp.C_GOAL] > 0.5)
        if len(goal) == 0:
            return None
        g = (int(goal[0][1]), int(goal[0][0]))
        powered = planes[sp.plane("powered")] > 0.5
        inb = lambda t: 0 <= t[0] < W and 0 <= t[1] < H  # noqa: E731

        def ok(role, ent, x, y, d):
            if role in fixed:  # already standing: the only candidate, and the mask says nothing about it any more
                return fixed[role] == (x, y, d)
            if not inb((x, y)) or not (0 <= x <= W - sp.footprint(ent, d)[0] and 0 <= y <= H - sp.footprint(ent, d)[1]):
                return False
            return bool(m[sp.encode_action(ent, x, y, d)])

        for first in (True, False):  # powered inserters first, then any
            for ix in range(g[0] - 1, g[0] + 2):
                for iy in range(g[1] - 1, g[1] + 2):
                    for d1 in range(4):
                        if not (inb((ix, iy)) and ok("ins1", self.ins, ix, iy, d1) and sp.pickup_tile(self.ins, ix, iy, d1) == g):
                            continue
                        if first and not powered[iy, ix]:
                            continue
                        ft = sp.drop_tile(self.ins, ix, iy, d1)
                        fw, fh = sp.footprint(self.furnace, 0)
                        for fx in range(ft[0] - fw + 1, ft[0] + 1):
                            for fy in range(ft[1] - fh + 1, ft[1] + 1):
                                if not ok("furnace", self.furnace, fx, fy, 0):
                                    continue
                                ftiles = set(sp.tiles(self.furnace, fx, fy, 0))
                                used = ftiles | {(ix, iy), g}
                                if ft not in ftiles or len(used) != len(ftiles) + 2:
                                    continue
                                for jx in range(fx - 1, fx + fw + 1):
                                    for jy in range(fy - 1, fy + fh + 1):
                                        for d2 in range(4):
                                            if (jx, jy) in used or not ok("ins2", self.ins, jx, jy, d2):
                                                continue
                                            if sp.pickup_tile(self.ins, jx, jy, d2) not in ftiles:
                                                continue
                                            if first and not powered[jy, jx]:
                                                continue
                                            ct = sp.drop_tile(self.ins, jx, jy, d2)
                                            if ct in used or ct == (jx, jy) or not inb(ct) or not ok("chest", self.chest, ct[0], ct[1], 0):
                                                continue
                                            parts = {"ins1": (self.ins, ix, iy, d1), "furnace": (self.furnace, fx, fy, 0),
                                                     "ins2": (self.ins, jx, jy, d2), "chest": (self.chest, ct[0], ct[1], 0)}
                                            return [(r, parts[r][1:], sp.encode_action(*parts[r])) for r in ROLES if r not in fixed]
        return None
