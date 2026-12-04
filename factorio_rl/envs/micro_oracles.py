"""ORACLE ONLY.  Scripted oracles, random baselines and demonstration collection for the curriculum levels
(docs/MICRO_ORACLES.md; levels in docs/MICRO_LEVELS.md).

Every oracle here is a measuring instrument and a source of demonstrations.  None of them is a policy, and nothing in this
module may be presented as something the agent learned (docs/LEARNED_LOGISTICS.md 3.7, 4.2).

What an oracle is allowed to read.  An oracle is built from an ``ArenaSpec`` (the public task description: vocabulary,
inventory, planes, geometry) and acts on exactly what the policy gets from ``ArenaVecEnv``: the observation planes
(``obs``) and the action mask (``mask``).  It never sees the level object, ``level.solutions``, ``level.history``,
``level.prefix_len`` or the batch.  Its plan for an arena is made at the first step of the episode (the ``time`` plane
reads 1.0) from that arena's planes and mask alone and is then played one placement per step, then ``done``; the plan is a
memory of the scripted agent, as a recurrent policy would have.  Legality of every placement is read from the mask; the
oracle checks that two entities of its own plan do not claim the same tile, and that is all it adds to the mask.

It plans only from an empty arena (nothing of the agent's stands: the reverse curriculum's prefix is not supported); an
arena in which it finds no layout gets ``done`` at every step and a reason in ``oracle.reasons[i]``.
"""
from __future__ import annotations

import heapq
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .micro_env import ORE_LEVELS, ArenaSpec, entity_reach, task_numbers

ORACLE_ONLY = "ORACLE ONLY: a measuring instrument and a demonstration source; it is never the policy and nothing here was learned"
DIRV = ((0, -1), (1, 0), (0, 1), (-1, 0))  # N E S W: the direction indices of the action layout (micro_env.DIR_NAMES)


class NoPlan(Exception):
    """The oracle found no layout that solves the arena from its observation; the message says why."""


# ------------------------------------------------------------------------------------------------ one arena as the policy sees it
class View:
    """One arena's observation planes (``[C, H, W]``) and mask (``[A]``), with the geometry of the spec."""

    def __init__(self, spec: ArenaSpec, pl: np.ndarray, mask: np.ndarray):
        self.spec, self.pl, self.mask = spec, pl, mask
        self.H, self.W, self.cells = spec.H, spec.W, spec.cells
        self._free: dict = {}

    def plane(self, name: str) -> np.ndarray:
        return self.pl[self.spec.plane(name)]

    def goal(self, i: int) -> list[tuple[int, int]]:
        ys, xs = np.nonzero(self.pl[self.spec.plane(f"goal:{i}")] > 0)
        return sorted((int(x), int(y)) for x, y in zip(xs, ys))

    def free_grid(self, entity: str, d: int = 0, variant: str | None = None) -> np.ndarray:
        """``[H, W]`` bool: the anchors at which the mask allows ``entity`` facing ``d`` (the game's own answer, inventory included)."""
        key = (entity, d, variant)
        if key not in self._free:
            c = self.spec.channel_index(entity, d, variant)
            self._free[key] = self.mask[c * self.cells:(c + 1) * self.cells].reshape(self.H, self.W)
        return self._free[key]

    def can(self, entity: str, x: int, y: int, d: int = 0, variant: str | None = None, taken=frozenset()) -> bool:
        """Is the placement legal in the mask, and does it avoid the tiles ``taken`` by the oracle's own earlier choices?"""
        w, h = self.spec.footprint(entity, d)
        if not (0 <= x <= self.W - w and 0 <= y <= self.H - h) or not self.free_grid(entity, d, variant)[y, x]:
            return False
        return not any(t in taken for t in self.spec.tiles(entity, x, y, d))

    def have(self, entity: str) -> int:
        """How many of ``entity`` the arena still holds: the inventory plane (remaining / initial) times the task's inventory."""
        s = self.spec
        return int(round(float(self.pl[s.plane(f"inv:{entity}")][0, 0]) * int(s.counts[s.type_index(entity)])))

    def power_ok(self):
        """Predicate for an electric consumer's tile: if the observation shows any powered tile, the tile must be one."""
        pw = self.plane("powered") > 0
        H, W = pw.shape
        return (lambda x, y: 0 <= x < W and 0 <= y < H and bool(pw[y, x])) if pw.any() else (lambda x, y: True)


def bbox(tiles) -> tuple[int, int, int, int]:
    xs, ys = [t[0] for t in tiles], [t[1] for t in tiles]
    return min(xs), min(ys), max(xs), max(ys)


def ore_in_area(ore: np.ndarray, x: int, y: int, w: int, h: int, r: float) -> float:
    """Sum of ``ore`` over the tiles whose centres lie within ``r`` (each axis) of the centre of the w x h entity anchored at (x, y)."""
    H, W = ore.shape
    cx, cy = x + w / 2, y + h / 2
    x0, x1 = max(0, math.ceil(cx - r - 0.5 - 1e-9)), min(W - 1, math.floor(cx + r - 0.5 + 1e-9))
    y0, y1 = max(0, math.ceil(cy - r - 0.5 - 1e-9)), min(H - 1, math.floor(cy + r - 0.5 + 1e-9))
    return float(ore[y0:y1 + 1, x0:x1 + 1].sum()) if x1 >= x0 and y1 >= y0 else 0.0


# ------------------------------------------------------------------------------------------------ the oracle base class
class Oracle:
    """``act(obs, mask) -> actions``, one per arena, like a policy.  Subclasses implement ``plan(view)``.  ORACLE ONLY."""

    label = ORACLE_ONLY
    optimal = False  # True: the plan has the fewest placements of any layout that solves the arena (see docs/MICRO_ORACLES.md)
    levels: tuple[str, ...] = ()

    def __init__(self, spec: ArenaSpec):
        self.spec, self.task = spec, spec.task
        self.kinds: dict[str, str] = {}
        for n in spec.types:
            self.kinds.setdefault(spec.info[n].kind, n)
        self.reasons: list[str] = []
        self.notes: list[str] = []
        self.plan_lengths: list[int] = []
        self._plans: list | None = None
        self._note = ""
        self.plan_seconds = 0.0
        self.invalid_plan_actions = 0
        self._claim: bool | None = None       # ``optimal`` as the class (or ``__init__``) declares it, read at the first ``act``
        self._plan_optimal = True             # a ``plan`` that falls back to a plan that is not the fewest placements sets this False
        self._arena_optimal: list = []        # per arena: was its plan from the last call that made one optimal?

    def kind(self, k: str) -> str:
        if k not in self.kinds:
            raise NoPlan(f"the vocabulary of {self.task.name} has no {k}")
        return self.kinds[k]

    def plan(self, v: View) -> list[tuple]:
        """-> ``[(entity, x, y, direction, variant)]`` in the order to place them, or raise ``NoPlan``."""
        raise NotImplementedError

    def _agent_built(self, pl: np.ndarray, m: np.ndarray) -> bool:
        """Does something the agent itself placed already stand?  Agent-built is `occ` AND NOT `fixed` (the mod writes `fixed` for every non-agent entity,
        scenery of a vocabulary type included, and never for an agent one).  The mask's remove channel says the same where the level has one; levels
        without it (3u) are caught by the planes alone."""
        spec = self.spec
        if spec.remove_channel is not None and m[spec.remove_channel * spec.cells:(spec.remove_channel + 1) * spec.cells].any():
            return True
        fixed = pl[spec.plane("fixed")] > 0
        return any(bool(((pl[spec.plane(f"occ:{n}")] > 0) & ~fixed).any()) for n in spec.types)

    def _solve(self, pl: np.ndarray, m: np.ndarray):
        spec = self.spec
        self._note = ""                    # reset BEFORE any early return: an arena that makes no plan must not report the last arena's note or optimality (issue 21, T8)
        self._plan_optimal = True
        if self._agent_built(pl, m):
            return None, "prefix-assisted arena: entities of the agent already stand, and the oracle plans only from an empty arena"
        try:
            plan = self.plan(View(spec, pl, m))
        except NoPlan as e:
            return None, str(e)
        acts = [spec.encode_action(*e) for e in plan]
        bad = [spec.describe_action(a) for a in acts if not m[a]]
        if bad:
            self.invalid_plan_actions += len(bad)
            return None, f"BUG: planned actions the mask does not allow: {bad[:3]}"
        if len(acts) > spec.placement_steps:
            return None, f"the plan has {len(acts)} placements, the episode {spec.placement_steps} steps"
        return acts, ""

    def act(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        spec = self.spec
        pl = spec.unflatten(obs.detach().cpu()).numpy()
        m = mask.detach().cpu().numpy()
        N = pl.shape[0]
        if self._claim is None:
            self._claim = bool(self.optimal)
        if self._plans is None or len(self._plans) != N:
            self._plans = [None] * N
            self._arena_optimal = [True] * N
            self.reasons, self.notes, self.plan_lengths = [""] * N, [""] * N, [0] * N
        t = np.rint((1.0 - pl[:, spec.C_TIME, 0, 0]) * spec.placement_steps).astype(int)  # steps taken so far
        out = np.full(N, spec.A_DONE, np.int64)
        for i in range(N):
            if t[i] == 0:
                t0 = time.perf_counter()
                self._plans[i], self.reasons[i] = self._solve(pl[i], m[i])
                self.notes[i] = self._note
                self._arena_optimal[i] = self._plan_optimal
                self.plan_lengths[i] = len(self._plans[i]) if self._plans[i] is not None else 0
                self.plan_seconds += time.perf_counter() - t0
            p = self._plans[i]
            if p is not None and t[i] < len(p):
                out[i] = p[t[i]]
        self.optimal = self._claim and all(self._arena_optimal)   # per plan, not for ever: a later call whose plans are all optimal says so again
        return torch.from_numpy(out)

    __call__ = act


# ------------------------------------------------------------------------------------------------ pieces shared by the chain levels
def ins_options(v: View, inserter: str, pick: set, taken, power_ok):
    """Inserter placements whose pickup tile lies in ``pick``: -> ``[(x, y, direction, drop tile)]`` on legal tiles outside ``taken``."""
    spec = v.spec
    around = sorted({(x + dx, y + dy) for x, y in pick for dx, dy in DIRV} - pick)
    out = []
    for ix, iy in around:
        if (ix, iy) in taken or not power_ok(ix, iy):
            continue
        for d in range(4):
            if spec.pickup_tile(inserter, ix, iy, d) in pick and v.can(inserter, ix, iy, d, taken=taken):
                out.append((ix, iy, d, spec.drop_tile(inserter, ix, iy, d)))
    return out


def out_options(v: View, inserter: str, chest: str, machine: set, taken, power_ok):
    """An inserter that takes from ``machine`` and a chest on its drop tile: -> ``[(ix, iy, d, (cx, cy))]``, both legal and disjoint."""
    out = []
    for ix, iy, d, c in ins_options(v, inserter, machine, taken, power_ok):
        if c != (ix, iy) and v.can(chest, c[0], c[1], 0, taken=set(taken) | {(ix, iy)}):
            out.append((ix, iy, d, c))
    return out


def furnace_options(v: View, furnace: str, drop: tuple, taken):
    """2 x 2 furnaces that cover the tile ``drop``: -> ``[(fx, fy, tiles)]``."""
    out = []
    for fx in (drop[0] - 1, drop[0]):
        for fy in (drop[1] - 1, drop[1]):
            if v.can(furnace, fx, fy, 0, taken=taken):
                out.append((fx, fy, set(v.spec.tiles(furnace, fx, fy, 0))))
    return out


def machine_options(v: View, machine: str, drop: tuple, taken):
    """Machines of any footprint (a 3 x 3 assembling machine, a 2 x 2 furnace) that cover the tile ``drop``: -> ``[(x, y, tiles)]``."""
    w, h = v.spec.footprint(machine, 0)
    out = []
    for fx in range(drop[0] - w + 1, drop[0] + 1):
        for fy in range(drop[1] - h + 1, drop[1] + 1):
            if v.can(machine, fx, fy, 0, taken=taken):
                out.append((fx, fy, set(v.spec.tiles(machine, fx, fy, 0))))
    return out


def ore_needed(spec: ArenaSpec, drill: str) -> float:
    """Ore a drill must be able to mine under it over the whole episode (scheduled runs plus the window), from the prototype's mining time."""
    ticks = sum(t for _, t in spec.task.runs) + spec.task.final_ticks
    return math.ceil(ticks / task_numbers(drill=drill, ore=spec.task.resource)["mining_ticks"])


class Level3uOracle(Oracle):
    """Burner drill on the richest ore it can stand on, furnace on its drop tile, burner inserter that takes from the furnace, chest on
    the inserter's drop tile.  Four placements, always the fewest.  ORACLE ONLY."""

    levels = ("level-3u",)
    optimal = True

    def plan(self, v):
        spec, task = self.spec, self.task
        D, F, I, C = self.kind("mining-drill"), self.kind("furnace"), self.kind("inserter"), self.kind("container")
        ore = v.plane("ore") * ORE_LEVELS * task.ore_unit  # the plane holds amount / (ORE_LEVELS * ore_unit)
        r, (w, h) = spec.info[D].radius, spec.footprint(D, 0)
        sites = sorted((-ore_in_area(ore, x, y, w, h, r), y, x) for y in range(spec.H - h + 1) for x in range(spec.W - w + 1))
        sites = [s for s in sites if s[0] < 0]
        ok = v.power_ok()
        for _, y, x in sites:
            for d in range(4):
                body, dt = set(spec.tiles(D, x, y, d)), spec.drop_tile(D, x, y, d)
                if dt in body or not v.can(D, x, y, d):
                    continue
                for fx, fy, ft in furnace_options(v, F, dt, body):
                    for ix, iy, di, c in out_options(v, I, C, ft, body | ft, ok):
                        return [(D, x, y, d, None), (F, fx, fy, 0, None), (I, ix, iy, di, None), (C, c[0], c[1], 0, None)]
        raise NoPlan("no ore site with room for drill, furnace, inserter and chest")


class Level4Oracle(Oracle):
    """From the ore chest (goal plane 0): an inserter that takes from it, a furnace on the inserter's drop tile, an inserter that takes
    from the furnace, a chest on that inserter's drop tile; powered tiles only when the observation shows power.  Four placements, always the fewest.  ORACLE ONLY."""

    levels = ("level-4",)
    optimal = True

    def plan(self, v):
        I, F, C = self.kind("inserter"), self.kind("furnace"), self.kind("container")
        src = set(v.goal(0))
        if not src:
            raise NoPlan("no goal plane 0 tile")
        ok = v.power_ok()
        for ix, iy, d, dt in ins_options(v, I, src, frozenset(), ok):
            for fx, fy, ft in furnace_options(v, F, dt, {(ix, iy)}):
                for jx, jy, jd, c in out_options(v, I, C, ft, ft | {(ix, iy)}, ok):
                    return [(I, ix, iy, d, None), (F, fx, fy, 0, None), (I, jx, jy, jd, None), (C, c[0], c[1], 0, None)]
        raise NoPlan("no inserter-furnace-inserter-chest chain fits around the ore chest")


class Level12aOracle(Oracle):
    """Level 12a, insert into an assembler: from the plate chest (goal plane 0) an inserter that takes from it, an assembling machine on
    that inserter's drop tile, an inserter that takes from the machine, a chest on its drop tile; powered tiles only when the observation
    shows power.  The recipe is the task's (the machine is placed with it), so the oracle reads no recipe: planes and mask only.  Four
    placements, always the fewest.  ORACLE ONLY."""

    levels = ("level-12a",)
    optimal = True

    def plan(self, v):
        I, M, C = self.kind("inserter"), self.kind("assembling-machine"), self.kind("container")
        src = set(v.goal(0))
        if not src:
            raise NoPlan("no goal plane 0 tile")
        ok = v.power_ok()
        for ix, iy, d, dt in ins_options(v, I, src, frozenset(), ok):
            for mx, my, mt in machine_options(v, M, dt, {(ix, iy)}):
                for jx, jy, jd, c in out_options(v, I, C, mt, mt | {(ix, iy)}, ok):
                    return [(I, ix, iy, d, None), (M, mx, my, 0, None), (I, jx, jy, jd, None), (C, c[0], c[1], 0, None)]
        raise NoPlan("no inserter-machine-inserter-chest chain fits around the plate chest")


class Level6Oracle(Oracle):
    """The coal chest (goal 0) feeds the furnace (goal 1) and the boiler (goal 2) through one inserter each: the furnace first.  The
    whole task: with the default plates-smelted measure the level sees only the furnace feed (docs/MICRO_LEVELS.md 3.4, not gate-ready); with
    ``measure="share"`` both feeds count; ``oracle.notes[i]`` says when the boiler could not be fed.  Two placements, the fewest that feed
    both.  ORACLE ONLY."""

    levels = ("level-6",)
    optimal = True

    def plan(self, v):
        I = self.kind("inserter")
        chest, furnace, boiler = set(v.goal(0)), set(v.goal(1)), set(v.goal(2))
        ok = v.power_ok()
        opts = ins_options(v, I, chest, frozenset(), ok)
        to_f = [o for o in opts if o[3] in furnace]
        to_b = [o for o in opts if o[3] in boiler]
        if not to_f:
            raise NoPlan("no inserter can carry coal from the chest into the furnace")
        for f in to_f:
            for b in to_b:
                if (b[0], b[1]) != (f[0], f[1]):
                    return [(I, f[0], f[1], f[2], None), (I, b[0], b[1], b[2], None)]
        self._note = "the boiler cannot be fed by a second inserter from the chest: only the furnace is fed"
        self._plan_optimal = False  # one inserter feeds only the furnace: the arena is not solved under measure='share', so no optimality claim for THIS plan
        f = to_f[0]
        return [(I, f[0], f[1], f[2], None)]


# ------------------------------------------------------------------------------------------------ level 5: poles
class PoleNet:
    """Where small poles can stand so that a source, a drill and an inserter are on one network (supply area and wire reach from the
    prototype).  A pole covers a rectangle when its supply area overlaps it; poles connect when their centres are within the wire
    reach.  ``solve`` returns the fewest poles that join the source to every rectangle (exact for up to three terminals: the
    tree has a junction pole from which one shortest chain runs to each terminal)."""

    def __init__(self, v: View, pole: str):
        info = v.spec.info[pole]
        self.v, self.pole, self.H, self.W = v, pole, v.H, v.W
        self.c = int(math.floor(info.supply + 1e-9))  # tiles beyond the pole's own tile that its supply area covers
        wire = entity_reach(pole)
        r = int(wire)
        self.offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if (dx or dy) and dx * dx + dy * dy <= wire * wire + 1e-9]
        self.free0 = v.free_grid(pole, 0)

    def cover(self, rect) -> np.ndarray:
        g = np.zeros((self.H, self.W), bool)
        x0, y0, x1, y1 = rect
        g[max(0, y0 - self.c):y1 + self.c + 1, max(0, x0 - self.c):x1 + self.c + 1] = True
        return g

    def layers(self, init: np.ndarray, free: np.ndarray, maxn: int) -> np.ndarray:
        """Fewest poles in a chain from a pole on a tile of ``init`` to a pole on each tile (99: not within ``maxn``)."""
        H, W = self.H, self.W
        dist = np.full((H, W), 99, np.int16)
        cur = init & free
        dist[cur] = 1
        for n in range(2, maxn + 1):
            if not cur.any():
                break
            nxt = np.zeros_like(cur)
            for dx, dy in self.offs:
                nxt[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] |= cur[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
            new = nxt & free & (dist == 99)
            if not new.any():
                break
            dist[new] = n
            cur = new
        return dist

    def lower_bound(self, base: np.ndarray, rect) -> int:
        w = self.cover(rect) & (base < 99)
        return int(base[w].min()) if w.any() else 99

    def solve(self, rects, src_rect, taken, maxn: int):
        free = self.free0.copy()
        for x, y in taken:
            free[y, x] = False
        terms = [src_rect] + list(rects)
        ds = [self.layers(self.cover(r), free, maxn) for r in terms]
        total = sum(d.astype(np.int32) for d in ds) - (len(terms) - 1)
        total[np.any([d == 99 for d in ds], axis=0)] = 10 ** 6
        y, x = np.unravel_index(int(np.argmin(total)), total.shape)
        if total[y, x] > maxn:
            return None
        poles = set()
        for d in ds:
            cur = (int(x), int(y))
            poles.add(cur)
            while d[cur[1], cur[0]] > 1:
                for dx, dy in self.offs:
                    n = (cur[0] + dx, cur[1] + dy)
                    if 0 <= n[0] < self.W and 0 <= n[1] < self.H and d[n[1], n[0]] == d[cur[1], cur[0]] - 1:
                        cur = n
                        break
                else:
                    return None
                poles.add(cur)
        return sorted(poles) if len(poles) <= maxn else None


class Level5Oracle(Oracle):
    """The powered cell.  Search over every legal drill site and direction, furnace on the drop tile, inserter and chest on the furnace,
    and the fewest small poles that join the free source (goal plane 0) to the drill and the inserter (``PoleNet``), best first by a lower
    bound on the poles, so the layout with the fewest placements is found.  A drill site must hold enough ore for the whole episode
    (from the prototype's mining time) when any site does.  Poles first, then chest, inserter, furnace, drill.  ORACLE ONLY."""

    levels = ("level-5",)
    optimal = True  # fewest placements among drill sites with enough ore (a site with less is used only if none has enough)

    def plan(self, v):
        spec, task = self.spec, self.task
        D, F, I, C, P = (self.kind(k) for k in ("mining-drill", "furnace", "inserter", "container", "electric-pole"))
        src = v.goal(0)
        if not src:
            raise NoPlan("no goal plane 0 tile (the free source)")
        srect, maxn = bbox(src), v.have(P)
        net = PoleNet(v, P)
        base = net.layers(net.cover(srect), net.free0, maxn)
        ore = v.plane("ore") * ORE_LEVELS * task.ore_unit
        r, (w, h) = spec.info[D].radius, spec.footprint(D, 0)
        need = ore_needed(spec, D)
        sites = []
        for d in range(4):
            ys, xs = np.nonzero(v.free_grid(D, d))
            for y, x in zip(ys.tolist(), xs.tolist()):
                body, dt = spec.tiles(D, x, y, d), spec.drop_tile(D, x, y, d)
                if dt in body:
                    continue
                amount = ore_in_area(ore, x, y, w, h, r)
                sites.append((0 if amount >= need else 1, net.lower_bound(base, bbox(body)), -amount, d, x, y))
        sites.sort()
        best = None  # (poles, plan)
        for poor, lb, _, d, x, y in sites:
            if best is not None and (lb >= len(best[0]) or poor > best[2]):
                break
            if lb > maxn:
                continue
            body, dt = set(spec.tiles(D, x, y, d)), spec.drop_tile(D, x, y, d)
            for fx, fy, ft in furnace_options(v, F, dt, body):
                for ix, iy, di, c in out_options(v, I, C, ft, body | ft, lambda *_: True):
                    lb2 = max(lb, net.lower_bound(base, (ix, iy, ix, iy)))
                    limit = (len(best[0]) - 1) if best is not None else maxn
                    if lb2 > limit:
                        continue
                    poles = net.solve([bbox(body), (ix, iy, ix, iy)], srect, body | ft | {(ix, iy), c}, limit)
                    if poles is not None and (best is None or len(poles) < len(best[0])):
                        best = (poles, [(C, c[0], c[1], 0, None), (I, ix, iy, di, None), (F, fx, fy, 0, None), (D, x, y, d, None)], poor)
        if best is None:
            raise NoPlan(f"no cell with at most {maxn} poles joins the source to a drill site and its inserter")
        return [(P, px, py, 0, None) for px, py in best[0]] + best[1]


# ------------------------------------------------------------------------------------------------ belts
def bfs_field(free: np.ndarray, T: tuple, banned=frozenset()) -> dict:
    """Tiles on belt-free ground (4-connected, outside ``banned``) with their distance to ``T`` counted in tiles (T itself: 1)."""
    H, W = free.shape
    field, todo = {T: 1}, deque([T])
    while todo:
        t = todo.popleft()
        for dx, dy in DIRV:
            n = (t[0] + dx, t[1] + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in field and n not in banned and free[n[1], n[0]]:
                field[n] = field[t] + 1
                todo.append(n)
    return field


def bfs_path(free: np.ndarray, P: tuple, T: tuple, banned=frozenset()):
    """A shortest 4-connected path of belt-free tiles from ``P`` to ``T`` (both included), or None."""
    if not free[P[1], P[0]] or P in banned:
        return None
    H, W = free.shape
    prev, todo = {P: None}, deque([P])
    while todo and T not in prev:
        t = todo.popleft()
        for dx, dy in DIRV:
            n = (t[0] + dx, t[1] + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in prev and n not in banned and free[n[1], n[0]]:
                prev[n] = t
                todo.append(n)
    if T not in prev:
        return None
    path, t = [T], T
    while prev[t] is not None:
        t = prev[t]
        path.append(t)
    return path[::-1]


def end_heading(T: tuple, prefer: int, pieces) -> int:
    """Heading of the last belt: the one it arrived with, unless that points into a piece of the run itself (it would feed the run into itself)."""
    for d in [prefer] + [k for k in range(4) if k != prefer]:
        if (T[0] + DIRV[d][0], T[1] + DIRV[d][1]) not in pieces:
            return d
    return prefer


def belts_along(belt: str, path: list) -> list[tuple]:
    pieces = set(path)
    out = []
    for i, t in enumerate(path):
        if i + 1 < len(path):
            d = DIRV.index((path[i + 1][0] - t[0], path[i + 1][1] - t[1]))
        else:
            d = end_heading(t, DIRV.index((t[0] - path[i - 1][0], t[1] - path[i - 1][1])) if i else 0, pieces)
        out.append((belt, t[0], t[1], d, None))
    return out


class Level7Oracle(Oracle):
    """Drill and belt.  Over every legal drill site and direction (the mask), a shortest belt run from the drill's drop tile to the sink's
    pickup tile (goal plane 0) around everything that stands and around the drill itself; the fewest belts wins, ties go to the site with the
    most ore.  Sites with ore for the whole episode (prototype mining time) come first and are used whenever one exists; where the
    observation shows power the drill must overlap a powered tile.  Drill first, then the belts from the drop tile to the sink.  ORACLE ONLY."""

    levels = ("level-7",)
    optimal = True  # fewest placements among drill sites with enough ore

    def plan(self, v):
        spec, task = self.spec, self.task
        D, B = self.kind("mining-drill"), self.kind("transport-belt")
        goal = v.goal(0)
        if len(goal) != 1:
            raise NoPlan("goal plane 0 does not mark exactly one tile")
        T = goal[0]
        free = v.free_grid(B, 0)
        if not free[T[1], T[0]]:
            raise NoPlan("the sink's pickup tile is not free for a belt")
        field = bfs_field(free, T)
        ore = v.plane("ore") * ORE_LEVELS * task.ore_unit
        r, (w, h) = spec.info[D].radius, spec.footprint(D, 0)
        need = ore_needed(spec, D)
        pw = v.plane("powered") > 0
        limit = min(v.have(B), spec.placement_steps - 1)
        cands = []
        for d in range(4):
            ys, xs = np.nonzero(v.free_grid(D, d))
            for y, x in zip(ys.tolist(), xs.tolist()):
                body, P = spec.tiles(D, x, y, d), spec.drop_tile(D, x, y, d)
                if P in body or P not in field or (pw.any() and not any(pw[ty, tx] for tx, ty in body)):
                    continue
                amount = ore_in_area(ore, x, y, w, h, r)
                cands.append((0 if amount >= need else 1, field[P], -amount, d, x, y))
        cands.sort()
        best = None  # (poor, belts, -amount, plan)
        for poor, lb, namount, d, x, y in cands:
            if best is not None and (poor > best[0] or lb > best[1]):
                break
            body, P = set(spec.tiles(D, x, y, d)), spec.drop_tile(D, x, y, d)
            path = bfs_path(free, P, T, body)
            if path is None or len(path) > limit:
                continue
            key = (poor, len(path), namount)
            if best is None or key < best[:3]:
                best = (poor, len(path), namount, [(D, x, y, d, None)] + belts_along(B, path))
        if best is None:
            raise NoPlan("no legal drill site has a belt run to the sink within the belt inventory")
        return best[3]


class BeltOracle(Oracle):
    """Belt run from ``P`` (goal plane 0) to ``T`` (goal plane 1) over what the mask leaves free: a cheapest-route search over (tile,
    heading, inside-a-hop, hops used) with an underground pair as a move of up to the prototype's maximum distance, a belt costing 1 and
    the exit of a pair ``hop_cost`` (1: the fewest placements; 8: hops only where they save a detour, as ``Level.shortest_runs`` counts).
    Hops need the inventory (two undergrounds per pair) and are used only where the search finds them cheaper.  The run is
    checked not to stand on one tile twice.  Depends only on the two goal planes and on what stands in the arena, not on the rig.  ORACLE ONLY."""

    levels = ("level-8a", "level-8b", "level-9")
    optimal = True  # fewest placements for hop_cost=1 (the default)

    def __init__(self, spec: ArenaSpec, hop_cost: int = 1):
        super().__init__(spec)
        self.hop_cost = int(hop_cost)
        self.optimal = self.hop_cost == 1

    def route(self, v: View, P: tuple, T: tuple, B: str, U: str | None, max_hops: int):
        spec, H, W = self.spec, v.H, v.W
        free = v.free_grid(B, 0)
        if not free[P[1], P[0]] or not free[T[1], T[0]]:
            raise NoPlan("the source tile or the sink tile is not free for a belt")
        span = int(entity_reach(U)) if (U and max_hops > 0) else 0
        start = (P, 4, False, 0)
        best, prev, heap, n, goal = {start: 0}, {start: None}, [(0, 0, start)], 0, None

        def on_path(node, tile):  # a run never stands on one tile twice (the search keeps the path of the label it extends)
            while node is not None:
                if node[0] == tile:
                    return True
                node = prev[node][0] if prev[node] else None
            return False
        while heap:
            cost, _, node = heapq.heappop(heap)
            if cost > best[node]:
                continue
            t, h, via, u = node
            if t == T and not via:
                goal = node
                break
            moves = []
            for m, (dx, dy) in enumerate(DIRV):
                if via and m != h:
                    continue
                q = (t[0] + dx, t[1] + dy)
                if 0 <= q[0] < W and 0 <= q[1] < H and free[q[1], q[0]] and not on_path(node, q):
                    moves.append(((q, m, False, u), 1, "step"))
            if h < 4 and not via and u < max_hops and v.free_grid(U, h, "input")[t[1], t[0]]:
                outg = v.free_grid(U, h, "output")
                for k in range(2, span + 1):
                    e = (t[0] + k * DIRV[h][0], t[1] + k * DIRV[h][1])
                    if 0 <= e[0] < W and 0 <= e[1] < H and outg[e[1], e[0]] and not on_path(node, e):
                        moves.append(((e, h, True, u + 1), self.hop_cost, "hop"))
            for nn, c, kind in moves:
                if cost + c < best.get(nn, 10 ** 9):
                    best[nn], prev[nn] = cost + c, (node, kind)
                    n += 1
                    heapq.heappush(heap, (cost + c, n, nn))
        if goal is None:
            raise NoPlan("no belt route from the source tile to the sink tile (with at most %d hops)" % max_hops)
        chain, node = [], goal
        while node is not None:
            chain.append(node)
            node = prev[node][0] if prev[node] else None
        chain.reverse()
        tiles = [c[0] for c in chain]
        if len(set(tiles)) != len(tiles):
            raise NoPlan("the cheapest route stands on one tile twice")
        pieces = set(tiles)
        out = []
        for i, (t, h, via, u) in enumerate(chain):
            nxt = chain[i + 1] if i + 1 < len(chain) else None
            if via:
                out.append((U, t[0], t[1], h, "output"))
            elif nxt is not None and prev[nxt][1] == "hop":
                out.append((U, t[0], t[1], h, "input"))
            elif nxt is not None:
                out.append((B, t[0], t[1], nxt[1], None))
            else:
                out.append((B, t[0], t[1], end_heading(t, h if h < 4 else 0, pieces), None))
        for a, b in zip(chain, chain[1:]):  # an underground pair must not have another underground of the same axis between its ends
            if prev[b][1] == "hop":
                for k in range(1, abs(b[0][0] - a[0][0]) + abs(b[0][1] - a[0][1])):
                    mid = (a[0][0] + k * DIRV[b[1]][0], a[0][1] + k * DIRV[b[1]][1])
                    if any(p[0] == U and (p[1], p[2]) == mid and p[3] % 2 == b[1] % 2 for p in out):
                        raise NoPlan("an underground pair would run under another underground of the same axis")
        return out

    def plan(self, v):
        B = self.kind("transport-belt")
        U = self.kinds.get("underground-belt")
        gp, gt = v.goal(0), v.goal(1)
        if len(gp) != 1 or len(gt) != 1:
            raise NoPlan("goal planes 0 and 1 must each mark one tile")
        hops = (v.have(U) // 2) if U else 0
        out = self.route(v, gp[0], gt[0], B, U, hops)
        nb, nu = sum(p[0] == B for p in out), sum(p[0] == U for p in out)
        if nb > v.have(B) or (U and nu > v.have(U)):
            raise NoPlan("the route needs more belts or undergrounds than the inventory holds")
        return out


ORACLES = {"level-3u": Level3uOracle, "level-4": Level4Oracle, "level-5": Level5Oracle, "level-6": Level6Oracle,
           "level-7": Level7Oracle, "level-8a": BeltOracle, "level-8b": BeltOracle, "level-9": BeltOracle, "level-12a": Level12aOracle}


def make_oracle(spec_or_env, **kw) -> Oracle:
    """The oracle of a task, from its ``ArenaSpec`` (or an env / level that has ``.spec`` / ``.task``)."""
    spec = spec_or_env if isinstance(spec_or_env, ArenaSpec) else ArenaSpec(getattr(spec_or_env, "task", None) or spec_or_env.spec.task)
    if spec.task.name not in ORACLES:
        raise KeyError(f"no oracle for {spec.task.name!r}; have {sorted(ORACLES)}")
    return ORACLES[spec.task.name](spec, **kw)


# ------------------------------------------------------------------------------------------------ the random baseline
class RandomPolicy:
    """The official random baseline of the curriculum levels.  Per arena and per step: uniform over the placement actions the mask allows
    (every legal entity, direction and anchor is one action, equally likely); the ``remove`` channel is never used; ``done`` only when no
    placement is legal (inventory spent or no free ground).  It therefore keeps placing until the steps or the inventory run out.
    Uses its own torch generator, so a fixed seed gives the same actions for the same masks."""

    def __init__(self, spec: ArenaSpec, seed: int = 0):
        self.spec = spec
        self.n_place = spec.n_place_channels * spec.cells
        self.gen = torch.Generator().manual_seed(seed)
        self.plan_seconds = 0.0

    def act(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask[:, :self.n_place].float()
        none = w.sum(1) == 0
        w[none, 0] = 1.0
        a = torch.multinomial(w, 1, generator=self.gen).squeeze(1)
        a[none] = self.spec.A_DONE
        return a

    __call__ = act


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of a rate of k successes in n episodes."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------------------------------------ demonstrations
class DemoRecorder:
    """Collects ``(obs, mask, action)`` of a policy or oracle through the env interface, one row per arena and step up to and including the
    arena's first ``done`` (the padding after it is dropped), and writes shards ``demo_00000.npz`` ... to ``out_dir``.

    Shard arrays: ``obs`` ``[S, obs_dim]`` (float16 by default), ``mask`` ``[S, ceil(A / 8)]`` uint8 (``np.unpackbits(..., count=A)``),
    ``action`` ``[S]`` int32, ``arena`` and ``step`` ``[S]``, ``episode`` ``[S]`` (index into the ``ep_*`` arrays), and per episode
    ``ep_value``, ``ep_success`` (-1 where the level is not gate-ready), ``ep_ideal``, ``ep_length`` (rows), ``ep_invalid``.  Only
    successful episodes are kept by default (``only_successful``); the shard's ``meta`` is JSON with the level, the spec fingerprint, the
    label and the policy.  ORACLE ONLY: demonstrations are labelled as such in every result that uses them."""

    def __init__(self, spec: ArenaSpec, out_dir, *, policy: str = "oracle", obs_dtype=np.float16, only_successful: bool = True):
        self.spec, self.dir, self.policy = spec, Path(out_dir), policy
        self.dir.mkdir(parents=True, exist_ok=True)
        self.obs_dtype, self.only_successful = obs_dtype, only_successful
        self.shards, self.steps_written, self.episodes_written = 0, 0, 0
        self._rows: list = []

    def begin_round(self, n: int) -> None:
        self._active = np.ones(n, bool)
        self._t = 0
        self._rows = []

    def step(self, obs: torch.Tensor, mask: torch.Tensor, act: torch.Tensor) -> None:
        a = act.detach().cpu().numpy()
        idx = np.nonzero(self._active)[0]
        if idx.size:
            self._rows.append((idx, np.full(idx.size, self._t, np.int32), obs[idx].cpu().numpy().astype(self.obs_dtype),
                               np.packbits(mask[idx].cpu().numpy(), axis=1), a[idx].astype(np.int32)))
        self._active &= a != self.spec.A_DONE
        self._t += 1

    def end_round(self, values, success, ideal, invalid) -> None:
        if not self._rows:
            return
        arena = np.concatenate([r[0] for r in self._rows])
        step = np.concatenate([r[1] for r in self._rows])
        obs = np.concatenate([r[2] for r in self._rows])
        mask = np.concatenate([r[3] for r in self._rows])
        act = np.concatenate([r[4] for r in self._rows])
        n = len(values)
        succ = np.full(n, -1, np.int8) if success is None else np.asarray(success, np.int8)
        keep_ep = (succ == 1) if (self.only_successful and success is not None) else np.ones(n, bool)
        rows = keep_ep[arena]
        order = np.lexsort((step[rows], arena[rows]))
        arena, step, obs, mask, act = (x[rows][order] for x in (arena, step, obs, mask, act))
        eps = np.nonzero(keep_ep)[0]
        remap = np.full(n, -1, np.int64)
        remap[eps] = np.arange(eps.size)
        np.savez_compressed(
            self.dir / f"demo_{self.shards:05d}.npz", obs=obs, mask=mask, action=act, arena=arena.astype(np.int32), step=step,
            episode=remap[arena].astype(np.int32), ep_value=np.asarray(values, np.float64)[eps], ep_success=succ[eps],
            ep_ideal=np.asarray(ideal, np.float64)[eps], ep_length=np.bincount(remap[arena], minlength=eps.size).astype(np.int32),
            ep_invalid=np.asarray(invalid, np.int32)[eps],
            meta=np.array(json.dumps({"label": ORACLE_ONLY, "level": self.spec.task.name, "fingerprint": self.spec.fingerprint,
                                      "policy": self.policy, "A": self.spec.n_actions, "obs_shape": list(self.spec.obs_shape)})))
        self.shards += 1
        self.steps_written += int(act.size)
        self.episodes_written += int(eps.size)
        self._rows = []


def load_demonstrations(path) -> dict:
    """Read the shards of a demonstration directory (or one shard): -> dict of arrays (``mask`` unpacked to bool ``[S, A]``)."""
    p = Path(path)
    files = sorted(p.glob("demo_*.npz")) if p.is_dir() else [p]
    parts = [dict(np.load(f)) for f in files]
    out: dict = {}
    off = 0
    for d in parts:
        meta = json.loads(str(d["meta"]))
        d["mask"] = np.unpackbits(d["mask"], axis=1, count=meta["A"]).astype(bool)
        d["episode"] = d["episode"] + off
        off += len(d["ep_value"])
        for k, val in d.items():
            if k != "meta":
                out.setdefault(k, []).append(val)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["meta"] = json.loads(str(parts[0]["meta"])) if parts else {}
    return res


# ------------------------------------------------------------------------------------------------ running a policy on a level
def run_batches(env, act, n_episodes: int, *, seed: int = 0, compare: bool = False, recorder: DemoRecorder | None = None) -> dict:
    """Play at least ``n_episodes`` unassisted episodes (whole batches of ``env.num_envs`` arenas, drawn from ``level.generate`` with
    ``default_rng(seed)``: the same arenas for every policy of one seed) and return the per-episode arrays.  ``k`` must be None.

    ``compare=True`` also records, per arena and read from the level (evaluation side, never given to a policy), the length of the
    generator's own solution (``gen_len``) and ``level.shortest_runs(batch)`` (``shortest``).  Success is ``level.success(value, batch=batch)``
    (at or above floor(ideal) - 1) and is left out (None) for a level that is not gate-ready.  Level 6 also gets ``fuel`` from
    ``level.fuel_report`` on the final observation."""
    level, spec = env.level, env.spec
    if getattr(level, "k", None) is not None:
        raise RuntimeError("run_batches measures the unassisted task: set_k(None) first")
    rng = np.random.default_rng(seed)
    rounds = -(-n_episodes // env.num_envs)
    cols = {k: [] for k in ("value", "invalid", "placed", "removed", "steps", "ret", "ideal", "success", "gen_len", "shortest", "fuel", "arena")}
    gate = getattr(level, "gate_ready", True)
    reasons, notes, plan_len = [], [], []
    t0 = time.perf_counter()
    for r in range(rounds):
        batch = level.generate(rng, env.num_envs)
        if compare:
            cols["gen_len"].append(np.array([len(s) for s in level.solutions]))
            has_runs = level.task.name in ("level-7", "level-8a", "level-8b", "level-9")  # the levels with a shortest-run measure
            cols["shortest"].append(np.asarray(level.shortest_runs(batch)) if has_runs else np.full(env.num_envs, -1))
        obs, mask = env.reset(batch=batch)
        if recorder is not None:
            recorder.begin_round(env.num_envs)
        for _ in range(spec.placement_steps + 1):
            a = act(obs, mask)
            if recorder is not None:
                recorder.step(obs, mask, a)
            obs, mask, _, done, info = env.step(a)
            if bool(done.all()):
                break
        else:
            raise RuntimeError("the episode did not end")
        eps = info["episodes"]
        val = np.array([e["value"] for e in eps])
        cols["value"].append(val)
        for k, key in (("invalid", "invalid"), ("placed", "placed"), ("removed", "removed"), ("steps", "steps"), ("ret", "return")):
            cols[k].append(np.array([e[key] for e in eps]))
        cols["ideal"].append(np.asarray(batch.ideal))
        cols["arena"].append(np.arange(env.num_envs))
        succ = np.asarray(level.success(val, batch=batch)) if gate else None
        if succ is not None:
            cols["success"].append(succ)
        if hasattr(level, "fuel_report") and "final_obs" in info:
            cols["fuel"].append(np.asarray(level.fuel_report(spec, info["final_obs"].cpu().numpy())))
        if hasattr(act, "reasons"):  # an oracle: why it found no plan, and what it could not do, per arena of this batch
            reasons += list(act.reasons)
            notes += list(act.notes)
            plan_len += list(act.plan_lengths)
        if recorder is not None:
            recorder.end_round(val, succ, batch.ideal, cols["invalid"][-1])
    out = {k: (np.concatenate(v) if v else None) for k, v in cols.items()}
    out["seconds"] = time.perf_counter() - t0
    out["plan_seconds"] = float(getattr(act, "plan_seconds", 0.0))
    out["n"] = int(out["value"].size)
    out["rounds"] = rounds
    out["reasons"], out["notes"], out["plan_len"] = (reasons, notes, np.array(plan_len)) if reasons else (None, None, None)
    return out


def collect_demonstrations(env, oracle: Oracle, out_dir, *, min_steps: int, seed: int = 0, obs_dtype=np.float16,
                           only_successful: bool = True, max_rounds: int = 10_000) -> DemoRecorder:
    """Write oracle demonstrations through the env interface until at least ``min_steps`` rows are stored.  Returns the recorder
    (``steps_written``, ``episodes_written``, ``shards``).  Each round draws fresh arenas (seed ``seed + round``).  ORACLE ONLY."""
    rec = DemoRecorder(env.spec, out_dir, policy=type(oracle).__name__, obs_dtype=obs_dtype, only_successful=only_successful)
    r = 0
    while rec.steps_written < min_steps and r < max_rounds:
        run_batches(env, oracle, env.num_envs, seed=seed + r, recorder=rec)
        r += 1
    return rec
