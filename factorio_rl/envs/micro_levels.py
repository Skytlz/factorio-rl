"""The ladder of learned placement skills as levels on the arena engine (docs/MICRO_LEVELS.md).

Every level is a registered :class:`micro_env.Level`: a ``TaskSpec`` (vocabulary, inventory, steps, scheduled runs,
reward from the game's own counters) and a seeded procedural generator that returns an ``EpisodeBatch`` (ore, scenery,
goal planes, the ideal of the reward measure).  Names: ``level-3u``, ``level-4``, ``level-5``, ``level-6``,
``level-8a``, ``level-8b`` (and the stubs of the levels the interface cannot express yet, which raise
``NotImplementedError`` with the reason when made).

Design rules (docs/LEDGER.md, docs/MICRO_LEVELS.md):

* The reward of a level is the game's own outcome in the reward window (``stored``, ``smelted`` or ``flow``) divided by
  the arena's ideal.  No shaping term exists; ``cost_weight`` (what the agent spent) is off by default.
* No scripted solution lives in a rig.  Each generator builds an arena *around* a solution so that every arena is
  solvable by construction; that solution is kept in ``level.solutions`` for tests and for the reverse curriculum
  (``k``: the policy places only the last ``k`` entities of the solution, the rest are pre-placed with ``agent=True``).
  It is never part of the observation.  Oracles (slice C) must read the observation, not ``level.solutions``.
* Power in the arenas is free (an ``electric-energy-interface`` rig) until steam is taught; fuel for burner machines is
  free until level 6, which is where fuel stops being free (``free_fuel=False``).
* Entities in the layout that are not in the vocabulary are listed in ``TaskSpec.layout_entities``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .micro_env import (EpisodeBatch, Placement, RewardSpec, TaskSpec, entity_info, expected_plates, register_level,
                        rotate, sample_patches, task_numbers)

# ------------------------------------------------------------------------------------------------ numbers and their sources
# Measured in the game (docs/MICRO.md 13.1, chest to belt, a five-minute window, three repetitions identical to the last digit).
MEASURED_ITEMS_PER_S = {"burner-inserter": 0.790, "inserter": 0.857, "long-handed-inserter": 1.250, "fast-inserter": 2.500}
MEASURED_BELT_ITEMS_PER_S = 15.0  # yellow belt, both lanes (one lane 7.5); never the bottleneck of one inserter
TICKS_PER_MINUTE = 3600

STAGE1 = ("inserter", "stone-furnace", "wooden-chest", "electric-mining-drill", "small-electric-pole")  # levels 4, 5, 6: one action layout
BELTS = ("transport-belt", "underground-belt", "splitter")  # levels 8, 9, 10: one action layout
SCENERY_CHEST = "iron-chest"  # sources and obstacles: not in any vocabulary, so the agent's own chests stay distinguishable
POLE, SOURCE = "small-electric-pole", "electric-energy-interface"
DIRV = ((0, -1), (1, 0), (0, 1), (-1, 0))  # N E S W


def smelting_ticks() -> int:
    """Ticks a stone furnace needs per iron plate (the data dump: recipe time / crafting speed)."""
    return task_numbers()["smelting_ticks"]


def drill_ticks(drill: str = "electric-mining-drill", ore: str = "iron-ore") -> int:
    """Ticks an electric drill needs per ore (the data dump: mining time / mining speed)."""
    return task_numbers(drill=drill, ore=ore)["mining_ticks"]


def ideal_flow(source: str = "inserter", sink: str = "inserter") -> float:
    """Items per minute that one source inserter and one sink inserter can carry over a belt: the slower of the two
    measured throughputs (MICRO.md 13.1); the belt (15 items/s) is never the bottleneck."""
    return 60.0 * min(MEASURED_ITEMS_PER_S[source], MEASURED_ITEMS_PER_S[sink], MEASURED_BELT_ITEMS_PER_S / 2)


# ------------------------------------------------------------------------------------------------ geometry from the prototypes
def fp(name: str, x: int, y: int, d: int = 0) -> list[tuple[int, int]]:
    """Tiles of the footprint of ``name`` anchored (top-left) at (x, y) facing ``d``."""
    w, h = entity_info([name])[name].footprint(d)
    return [(x + i, y + j) for j in range(h) for i in range(w)]


def _vec_tile(name: str, x: int, y: int, d: int, vec) -> tuple[int, int]:
    w, h = entity_info([name])[name].footprint(d)
    vx, vy = rotate(vec, d)
    return math.floor(x + w / 2 + vx), math.floor(y + h / 2 + vy)


def drop_tile(name: str, x: int, y: int, d: int = 0) -> tuple[int, int]:
    return _vec_tile(name, x, y, d, entity_info([name])[name].drop)


def pickup_tile(name: str, x: int, y: int, d: int = 0) -> tuple[int, int]:
    return _vec_tile(name, x, y, d, entity_info([name])[name].pickup)


def ins_dir(forward: int) -> int:
    """Direction label of an inserter that carries items toward ``forward`` (the label is its pickup side)."""
    return (forward + 2) % 4


def _tiles(p: Placement) -> list[tuple[int, int]]:
    return fp(p.entity, p.x, p.y, p.direction)


def _rect(p: Placement) -> tuple[int, int, int, int]:
    t = _tiles(p)
    xs, ys = [a for a, _ in t], [b for _, b in t]
    return min(xs), min(ys), max(xs), max(ys)


def pole_covers(pole: tuple[int, int], rect: tuple[int, int, int, int], reach: int = 2) -> bool:
    """Does the supply area of a small pole on tile ``pole`` (supply_area_distance 2.5: the tiles within 2) overlap ``rect``?"""
    return pole[0] - reach <= rect[2] and pole[0] + reach >= rect[0] and pole[1] - reach <= rect[3] and pole[1] + reach >= rect[1]


def _wire(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------------------------------------------ random rigid motions of a layout
class _Xf:
    """A rotation by ``r`` quarter turns after a mirror ``m``, then a translation; acts on tiles, directions and placements."""

    def __init__(self, r: int, m: int, tx: int = 0, ty: int = 0):
        self.r, self.m, self.tx, self.ty = r, m, tx, ty

    def raw(self, x: int, y: int) -> tuple[int, int]:
        if self.m:
            x = -x
        for _ in range(self.r):
            x, y = -y, x
        return x, y

    def tile(self, x: int, y: int) -> tuple[int, int]:
        x, y = self.raw(x, y)
        return x + self.tx, y + self.ty

    def direction(self, d: int) -> int:
        if self.m:
            d = (0, 3, 2, 1)[d]
        return (d + self.r) % 4

    def placement(self, p: Placement) -> Placement:
        t = [self.tile(x, y) for x, y in _tiles(p)]
        dirs = entity_info([p.entity])[p.entity].dirs
        return replace(p, x=min(a for a, _ in t), y=min(b for _, b in t), direction=self.direction(p.direction) if dirs > 1 else 0)


def _fit(rng, tiles, size: int, forbid=None, tries: int = 24) -> _Xf | None:
    """A random rotation, mirror and offset that puts ``tiles`` inside the arena and off the tiles in ``forbid``."""
    for _ in range(tries):
        r, m = int(rng.integers(4)), int(rng.integers(2))
        probe = _Xf(r, m)
        pts = [probe.raw(x, y) for x, y in tiles]
        x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if w > size or h > size:
            continue
        ox, oy = int(rng.integers(0, size - w + 1)), int(rng.integers(0, size - h + 1))
        xf = _Xf(r, m, ox - x0, oy - y0)
        if forbid is None or not any(xf.tile(x, y) in forbid for x, y in tiles):
            return xf
    return None

# ------------------------------------------------------------------------------------------------ scenery shared by several levels
@dataclass
class Arena:
    """What a level's generator builds for one episode."""

    ore: np.ndarray  # [S, S] uint8
    layout: list  # fixed scenery (the reverse-curriculum prefix is added when the batch is packed)
    solution: list  # the placements that solve the arena, in the order they are made (production order)
    ideal: float
    blocked: np.ndarray | None = None
    goal: np.ndarray | None = None  # [G, S, S]


def _lattice(rng, size: int) -> list[tuple[int, int]]:
    """Small poles on a lattice of spacing 5 with a random phase, so that every tile of the arena is inside some pole's
    supply area (5 x 5) and neighbours are wired (distance <= 7.07 < 7.5): the free power of levels 4 and 6."""
    def axis() -> list[int]:
        xs = list(range(int(rng.integers(0, 3)), size, 5))
        if xs[-1] + 2 < size - 1:
            xs.append(size - 3)
        return xs
    return [(x, y) for y in axis() for x in axis()]


def _free_anchor(rng, occ: np.ndarray, w: int, h: int, tries: int = 40):
    s = occ.shape[0]
    for _ in range(tries):
        x, y = int(rng.integers(0, s - w + 1)), int(rng.integers(0, s - h + 1))
        if not occ[y:y + h, x:x + w].any():
            return x, y
    return None


def _mark(occ: np.ndarray, p: Placement) -> None:
    for x, y in _tiles(p):
        occ[y, x] = True


def _scenery(rng, occ: np.ndarray, obstacles: tuple[int, int], water_prob: float):
    """Obstacles (scenery chests, water) on free tiles; marks ``occ``.  -> (placements, blocked mask or None)."""
    size = occ.shape[0]
    out = []
    for _ in range(int(rng.integers(obstacles[0], obstacles[1] + 1))):
        free = np.argwhere(~occ)
        if len(free) == 0:
            break
        y, x = free[int(rng.integers(len(free)))]
        occ[y, x] = True
        out.append(Placement(SCENERY_CHEST, int(x), int(y)))
    blocked = None
    if water_prob > 0 and rng.random() < water_prob:
        blocked = np.zeros((size, size), bool)
        for _ in range(int(rng.integers(1, 3))):
            free = np.argwhere(~occ)
            if len(free) == 0:
                break
            y, x = free[int(rng.integers(len(free)))]
            for dx, dy in ((0, 0), (1, 0), (0, 1))[: int(rng.integers(1, 4))]:
                if x + dx < size and y + dy < size and not occ[y + dy, x + dx]:
                    blocked[y + dy, x + dx] = True
                    occ[y + dy, x + dx] = True
    return out, blocked


def _goal(size: int, groups) -> np.ndarray:
    g = np.zeros((len(groups), size, size), np.float32)
    for i, tiles in enumerate(groups):
        for x, y in tiles:
            g[i, y, x] = 1.0
    return g


def _ore_blob(rng, size: int, center, radius=(1.4, 3.0)) -> np.ndarray:
    """One noisy elliptical ore patch around ``center`` (tile coordinates, a float pair), richest in the middle (as ``sample_patches``)."""
    r = rng.uniform(*radius, 2)
    grid = np.arange(size) + 0.5
    dx, dy = (grid[None, :] - center[0]) / r[0], (grid[:, None] - center[1]) / r[1]
    d2 = dx * dx + dy * dy
    ore = d2 + rng.uniform(-0.3, 0.3, d2.shape) < 1.0
    ore[min(size - 1, max(0, int(center[1]))), min(size - 1, max(0, int(center[0])))] = True
    rich = rng.uniform(0.45, 1.0)
    level = np.ceil(15 * rich * (1.0 - 0.6 * np.clip(d2, 0.0, 1.0)))
    return np.where(ore, np.clip(level, 1, 15), 0).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ the common level machinery
class _Ladder:
    """Generates arenas one by one (``_arena``), packs them into an ``EpisodeBatch`` and applies the reverse-curriculum prefix."""

    task: TaskSpec
    max_attempts = 400

    def __init__(self, k: int | None = None, full_fraction: float = 0.5):
        self.k, self.full_fraction = k, float(full_fraction)
        self.solutions: list[list[Placement]] = []

    def _arena(self, rng: np.random.Generator) -> Arena | None:
        raise NotImplementedError

    def set_k(self, k: int | None) -> None:
        """Reverse curriculum: the policy places only the last ``k`` entities of the solution in a share
        ``1 - full_fraction`` of the episodes (``None``: never)."""
        self.k = k

    def _pack(self, rng: np.random.Generator, arenas: list[Arena]) -> EpisodeBatch:
        S = self.task.size
        layouts, solutions = [], []
        for a in arenas:
            lay = list(a.layout)
            if self.k is not None and a.solution and rng.random() >= self.full_fraction:
                lay += [replace(p, agent=True) for p in a.solution[: max(0, len(a.solution) - int(self.k))]]
            layouts.append(lay)
            solutions.append(list(a.solution))
        self.solutions = solutions
        blocked = None
        if any(a.blocked is not None for a in arenas):
            blocked = np.stack([a.blocked if a.blocked is not None else np.zeros((S, S), bool) for a in arenas])
        goal = np.stack([a.goal for a in arenas]).astype(np.float32) if self.task.goal_planes else None
        return EpisodeBatch(ore=np.stack([a.ore for a in arenas]).astype(np.uint8), layout=layouts, blocked=blocked, goal=goal,
                            ideal=np.array([a.ideal for a in arenas], np.float64))

    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch:
        arenas = []
        for _ in range(n):
            for _ in range(self.max_attempts):
                a = self._arena(rng)
                if a is not None:
                    break
            else:
                raise RuntimeError(f"{self.task.name}: no valid arena in {self.max_attempts} attempts")
            arenas.append(a)
        return self._pack(rng, arenas)

_stack_cache: dict[str, int] = {}


def item_stack(name: str) -> int:
    """Stack size of an item from the data dump."""
    if name not in _stack_cache:
        from .micro_env import _raw_dump
        _stack_cache[name] = int(_raw_dump()["item"][name]["stack_size"])
    return _stack_cache[name]


def _out_options(rect, used):
    """Inserter tiles around a machine rectangle with the direction they carry toward, and the tile that receives the item:
    ``[(ix, iy, forward, cx, cy)]`` with the inserter and the receiving tile outside ``used``."""
    x0, y0, x1, y1 = rect
    out = []
    for forward, tiles in ((1, [(x1 + 1, y) for y in range(y0, y1 + 1)]), (3, [(x0 - 1, y) for y in range(y0, y1 + 1)]),
                           (0, [(x, y0 - 1) for x in range(x0, x1 + 1)]), (2, [(x, y1 + 1) for x in range(x0, x1 + 1)])):
        for ix, iy in tiles:
            c = (ix + DIRV[forward][0], iy + DIRV[forward][1])
            if (ix, iy) not in used and c not in used:
                out.append((ix, iy, forward, c[0], c[1]))
    return out


def _build_powered(rng, S, fixed_c, sol_c, goal_c, obstacles, water_prob):
    """Final frame of a level with free power by a pole lattice: random rigid motion of the canonical layout, the lattice, the
    source, obstacles.  -> (layout, solution, blocked, goal) or None."""
    lat = _lattice(rng, S)
    tiles = [t for p in fixed_c + sol_c for t in _tiles(p)]
    xf = _fit(rng, tiles, S, set(lat))
    if xf is None:
        return None
    fixed, sol = [xf.placement(p) for p in fixed_c], [xf.placement(p) for p in sol_c]
    occ = np.zeros((S, S), bool)
    for x, y in lat:
        occ[y, x] = True
    for p in fixed + sol:
        _mark(occ, p)
    a = _free_anchor(rng, occ, 2, 2)
    if a is None:
        return None
    eei = Placement(SOURCE, a[0], a[1], role="source")
    _mark(occ, eei)
    scen, blocked = _scenery(rng, occ, obstacles, water_prob)
    layout = [Placement(POLE, x, y) for x, y in lat] + [eei] + fixed + scen
    return layout, sol, blocked, _goal(S, [[xf.tile(*t) for t in g] for g in goal_c])


def _runs(steps: int, mid: int, warm: int, mid_step: int | None = None) -> tuple:
    """Scheduled runs: an observation run after ``mid_step`` and a warm-up after the last step that settles the layout before the window."""
    runs = []
    if mid:
        runs.append((mid_step if mid_step is not None else max(1, steps * 2 // 3), mid))
    if warm:
        runs.append((steps, warm))
    return tuple(runs)


# ------------------------------------------------------------------------------------------------ level 3u
def plan_burner_chain(ore: np.ndarray, size: int):
    """The level-3 chain on an ore patch, richest drill site first (the search of ``ScriptedOracle`` in short form):
    burner drill on ore, furnace on its drop tile, burner inserter that picks from the furnace, chest on the inserter's drop tile.
    -> ``[drill, furnace, inserter, chest]`` or ``None``.  Used for the reverse-curriculum prefix and to test solvability."""
    D, F, I, C = "burner-mining-drill", "stone-furnace", "burner-inserter", "wooden-chest"
    dw, dh = entity_info([D])[D].footprint(0)
    cand = sorted((-int(ore[y:y + dh, x:x + dw].sum()), y, x) for y in range(size - dh + 1) for x in range(size - dw + 1)
                  if ore[y:y + dh, x:x + dw].any())
    inb = lambda t: 0 <= t[0] < size and 0 <= t[1] < size  # noqa: E731
    for _, y, x in cand:
        for d in range(4):
            dt, dtiles = drop_tile(D, x, y, d), set(fp(D, x, y, d))
            if not inb(dt) or dt in dtiles:
                continue
            for fy in (dt[1] - 1, dt[1]):
                for fx in (dt[0] - 1, dt[0]):
                    ftiles = fp(F, fx, fy)
                    if not all(inb(t) and t not in dtiles for t in ftiles):
                        continue
                    used = dtiles | set(ftiles)
                    for ix in range(fx - 1, fx + 3):
                        for iy in range(fy - 1, fy + 3):
                            if (ix, iy) in used or not inb((ix, iy)):
                                continue
                            for di in range(4):
                                if pickup_tile(I, ix, iy, di) in ftiles:
                                    ct = drop_tile(I, ix, iy, di)
                                    if inb(ct) and ct not in used and ct != (ix, iy):
                                        return [Placement(D, x, y, d), Placement(F, fx, fy), Placement(I, ix, iy, di), Placement(C, ct[0], ct[1])]
    return None


class Level3u(_Ladder):
    """Level 3 again, unshaped: burner drill -> furnace -> burner inserter -> chest on the old level's ore patches and 12 x 12
    arena, the same four entities, steps and 3600-tick window, ``ghost_revive`` build check (collisions only, as in the old
    environment), no scheduled run, no ``remove``; free fuel.  Reward = 0.1 * plates stored, exactly the old level's reward
    without ``shaping_ore`` and ``shaping_smelted`` (``scale = 0.1 * ideal`` with the ideal 14 of ``expected_plates``)."""

    name = "level-3u"

    def __init__(self, size: int = 12, k: int | None = None, full_fraction: float = 0.5, compute_solutions: bool = False):
        super().__init__(k, full_fraction)
        self.compute_solutions = compute_solutions
        self.ideal = float(expected_plates(3600, via_inserter=True))
        self.task = TaskSpec(
            name=self.name, size=size, placement_steps=4, final_ticks=3600, remove=False, build_check="ghost_revive",
            inventory=(("burner-mining-drill", 1), ("stone-furnace", 1), ("burner-inserter", 1), ("wooden-chest", 1)),
            reward=RewardSpec("stored", "iron-plate", 0.1 * self.ideal), items=("iron-plate",))

    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch:
        S = self.task.size
        ore = sample_patches(rng, n, S)
        want = self.k is not None or self.compute_solutions
        arenas = [Arena(ore[i], [], (plan_burner_chain(ore[i], S) or []) if want else [], self.ideal) for i in range(n)]
        return self._pack(rng, arenas)


# ------------------------------------------------------------------------------------------------ level 4
class Level4(_Ladder):
    """Inserter geometry in a powered arena: a chest with iron ore (scenery, any position and orientation) -> electric inserter ->
    stone furnace -> electric inserter -> chest.  Power: a pole lattice that covers the whole arena and one free source; the
    furnace is fuelled by the environment.  Obstacles: scenery chests and small ponds.  Goal plane 0: the ore chest.
    Measure: plates stored in the agent's chest in the 3600-tick window, ideal = window / smelting ticks (the furnace is the
    slowest machine: the inserters carry 0.857 items/s)."""

    name = "level-4"
    ORE_IN_CHEST = 100

    def __init__(self, size: int = 12, placement_steps: int = 8, final_ticks: int = 3600, warm_ticks: int = 300,
                 obstacles: tuple[int, int] = (0, 4), water_prob: float = 0.25, k: int | None = None, full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        self.obstacles, self.water_prob = tuple(obstacles), water_prob
        self.ideal = final_ticks / smelting_ticks()
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=STAGE1, placement_steps=placement_steps, final_ticks=final_ticks,
            inventory=(("inserter", 2), ("stone-furnace", 1), ("wooden-chest", 1)),
            runs=_runs(placement_steps, 0, warm_ticks), reward=RewardSpec("stored", "iron-plate", 1.0),
            items=("iron-ore", "iron-plate"), goal_planes=1, layout_entities=(SCENERY_CHEST, POLE, SOURCE))

    def _arena(self, rng):
        S = self.task.size
        fy = int(rng.integers(-1, 1))
        src = Placement(SCENERY_CHEST, 0, 0, items=(("iron-ore", self.ORE_IN_CHEST),))
        i1, fu = Placement("inserter", 1, 0, ins_dir(1)), Placement("stone-furnace", 2, fy)
        used = {(0, 0), (1, 0)} | set(_tiles(fu))
        opts = _out_options((2, fy, 3, fy + 1), used)
        if not opts:
            return None
        ix, iy, f, cx, cy = opts[int(rng.integers(len(opts)))]
        sol = [i1, fu, Placement("inserter", ix, iy, ins_dir(f)), Placement("wooden-chest", cx, cy)]
        built = _build_powered(rng, S, [src], sol, [[(0, 0)]], self.obstacles, self.water_prob)
        if built is None:
            return None
        layout, solution, blocked, goal = built
        return Arena(np.zeros((S, S), np.uint8), layout, solution, self.ideal, blocked, goal)

# ------------------------------------------------------------------------------------------------ level 5
def _pole_chain(occ: np.ndarray, rect, dst, max_n: int):
    """Small poles from the supply area of the source ``rect`` to within wire reach (7.4 < 7.5) of the pole at ``dst``, greedily
    nearest to ``dst`` at every step on free tiles.  -> list of tiles (source side first), or None if it needs more than ``max_n``."""
    S = occ.shape[0]
    chain: list[tuple[int, int]] = []
    cur = None
    while True:
        if (pole_covers(dst, rect) if cur is None else _wire(cur, dst) <= 7.4):
            return chain
        if len(chain) >= max_n:
            return None
        best, best_d = None, _wire(cur, dst) if cur is not None else 1e9
        for y in range(S):
            for x in range(S):
                t = (x, y)
                if occ[y, x] or t in chain or t == cur:
                    continue
                if not (pole_covers(t, rect) if cur is None else _wire(cur, t) <= 7.4):
                    continue
                d = _wire(t, dst)
                if d < best_d - 1e-9:
                    best, best_d = t, d
        if best is None:
            return None
        chain.append(best)
        occ[best[1], best[0]] = True
        cur = best


class Level5(_Ladder):
    """The powered cell: an electric mining drill on an ore patch drops into a stone furnace, an electric inserter carries the plates
    into a chest, small poles carry the power from a free source (an ``electric-energy-interface`` on the arena edge, goal plane 0)
    to the drill and the inserter.  Obstacles: none.  No power, no plates.  The furnace (192 ticks per plate) is slower than the
    drill (120 ticks per ore), so the ideal is window / smelting ticks.  Inventory: drill, furnace, inserter, chest and ``poles`` poles."""

    name = "level-5"

    def __init__(self, size: int = 16, placement_steps: int = 12, final_ticks: int = 3600, mid_ticks: int = 300, warm_ticks: int = 300,
                 poles: int = 6, k: int | None = None, full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        self.poles = poles
        self.ideal = final_ticks / max(smelting_ticks(), drill_ticks())  # one ore makes one plate; the slower machine sets the rate
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=STAGE1, placement_steps=placement_steps, final_ticks=final_ticks,
            inventory=(("electric-mining-drill", 1), ("stone-furnace", 1), ("inserter", 1), ("wooden-chest", 1), (POLE, poles)),
            runs=_runs(placement_steps, mid_ticks, warm_ticks, max(1, placement_steps * 2 // 3)),
            reward=RewardSpec("stored", "iron-plate", 1.0), items=("iron-ore", "iron-plate"), goal_planes=1, layout_entities=(SOURCE,))

    def _arena(self, rng):
        S, D, F = self.task.size, "electric-mining-drill", "stone-furnace"
        fy = int(rng.integers(0, 2))
        drill, fu = Placement(D, 0, 0, 1), Placement(F, 3, fy)
        used = set(_tiles(drill)) | set(_tiles(fu))
        opts = _out_options((3, fy, 4, fy + 1), used)
        if not opts:
            return None
        ix, iy, f, cx, cy = opts[int(rng.integers(len(opts)))]
        ins, chest = Placement("inserter", ix, iy, ins_dir(f)), Placement("wooden-chest", cx, cy)
        used |= {(ix, iy), (cx, cy)}
        cands = [(px, py) for px in range(-3, 9) for py in range(-4, 7)
                 if (px, py) not in used and pole_covers((px, py), (ix, iy, ix, iy)) and pole_covers((px, py), (0, 0, 2, 2))]
        if not cands:
            return None
        pole = cands[int(rng.integers(len(cands)))]
        sol_c = [drill, fu, ins, chest, Placement(POLE, *pole)]
        xf = _fit(rng, [t for p in sol_c for t in _tiles(p)], S)
        if xf is None:
            return None
        sol = [xf.placement(p) for p in sol_c]
        occ = np.zeros((S, S), bool)
        for p in sol:
            _mark(occ, p)
        edge = [(x, y) for x in (0, S - 2) for y in range(S - 1)] + [(x, y) for y in (0, S - 2) for x in range(S - 1)]
        ax, ay = edge[int(rng.integers(len(edge)))]
        if occ[ay:ay + 2, ax:ax + 2].any():
            return None
        eei = Placement(SOURCE, ax, ay, role="source")
        _mark(occ, eei)
        chain = _pole_chain(occ, _rect(eei), (sol[4].x, sol[4].y), self.poles - 1)
        if chain is None:
            return None
        solution = sol[:4] + [sol[4]] + [Placement(POLE, x, y) for x, y in reversed(chain)]
        d = sol[0]
        centre = (d.x + 1.5 + rng.normal(0, 0.8), d.y + 1.5 + rng.normal(0, 0.8))
        ore = _ore_blob(rng, S, centre)
        ore[d.y + 1, d.x + 1] = max(int(ore[d.y + 1, d.x + 1]), 6)
        return Arena(ore, [eei], solution, self.ideal, None, _goal(S, [_tiles(eei)]))


# ------------------------------------------------------------------------------------------------ level 6
class Level6(_Ladder):
    """The fuel feed, an inserter-only chain, and the level at which fuel stops being free (``free_fuel=False``).  A chest with coal, a
    stone furnace (pre-loaded with a full stack of iron ore and ONE coal, which lasts 2667 ticks) and a boiler (no water, no steam
    consumer: it can be fuelled but never works) stand at random places within inserter reach of the chest; the agent places the
    inserters that carry coal into the furnace and into the boiler.  Power for the inserters: the pole lattice and the free source.
    Goal planes: 0 the coal chest, 1 the furnace, 2 the boiler.

    WHAT IS MEASURED: plates smelted in the final window (``smelted``) against the furnace's ideal, window / smelting ticks.  The
    scheduled runs before the window (300 + 3000 ticks) outlast the pre-loaded coal, so an episode without a fuel feed scores 0.
    WHAT IS NOT: the boiler's fuel and the share of the window in which the furnace works and the boiler is fuelled (the interface has
    no reward source for them): a layout that feeds only the furnace scores the same as one that feeds both.  ``fuel_report`` reads the
    two inventories from the final observation (a diagnostic, not a reward); ``share_of_window`` is the stub of the missing measure."""

    name = "level-6"

    def __init__(self, size: int = 12, placement_steps: int = 8, final_ticks: int = 6000, mid_ticks: int = 300, warm_ticks: int = 3000,
                 inserters: int = 3, obstacles: tuple[int, int] = (0, 3), water_prob: float = 0.2, k: int | None = None,
                 full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        self.obstacles, self.water_prob = tuple(obstacles), water_prob
        self.ideal = final_ticks / smelting_ticks()
        # the furnace holds one stack of ore: it must last the pre-window runs and the window
        need = (mid_ticks + warm_ticks + final_ticks) / smelting_ticks()
        if need > item_stack("iron-ore"):
            raise ValueError(f"the runs and the window need {need:.1f} ore, more than the furnace's {item_stack('iron-ore')}")
        coal_s = task_numbers()["fuel_joules"] / (entity_info(["stone-furnace"])["stone-furnace"].burner_w) * 60  # ticks one coal lasts
        if mid_ticks + warm_ticks <= coal_s:
            raise ValueError(f"the pre-window runs ({mid_ticks + warm_ticks} ticks) must outlast the pre-loaded coal ({coal_s:.0f} ticks)")
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=STAGE1, placement_steps=placement_steps, final_ticks=final_ticks, free_fuel=False,
            inventory=(("inserter", inserters),), runs=_runs(placement_steps, mid_ticks, warm_ticks, max(1, placement_steps // 2)),
            reward=RewardSpec("smelted", None, 1.0), items=("coal", "iron-ore", "iron-plate"), goal_planes=3,
            layout_entities=(SCENERY_CHEST, "boiler", POLE, SOURCE))

    def _arena(self, rng):
        S = self.task.size
        sides = [3, int(rng.choice([0, 1, 2]))]
        rng.shuffle(sides)
        placed, used = [], {(0, 0)}
        sol_c, fixed_c, goals = [], [Placement(SCENERY_CHEST, 0, 0, items=(("coal", 200),))], [[(0, 0)]]
        for kind, s in zip(("stone-furnace", "boiler"), sides):
            ix, iy = DIRV[s]
            tx, ty = 2 * DIRV[s][0], 2 * DIRV[s][1]
            d = int(rng.integers(4)) if kind == "boiler" else 0
            w, h = entity_info([kind])[kind].footprint(d)
            opts = [(ax, ay) for ax in range(tx - w + 1, tx + 1) for ay in range(ty - h + 1, ty + 1)
                    if not ({(ix, iy), (0, 0)} & set(fp(kind, ax, ay, d))) and not (set(fp(kind, ax, ay, d)) & used)]
            if not opts:
                return None
            ax, ay = opts[int(rng.integers(len(opts)))]
            items = (("iron-ore", item_stack("iron-ore")), ("coal", 1)) if kind == "stone-furnace" else ()
            fixed_c.append(Placement(kind, ax, ay, d, items=items))
            used |= set(fp(kind, ax, ay, d)) | {(ix, iy)}
            goals.append(list(fp(kind, ax, ay, d)))
            sol_c.append(Placement("inserter", ix, iy, ins_dir(s)))
        built = _build_powered(rng, S, fixed_c, sol_c, goals, self.obstacles, self.water_prob)
        if built is None:
            return None
        layout, solution, blocked, goal = built
        return Arena(np.zeros((S, S), np.uint8), layout, solution, self.ideal, blocked, goal)

    def fuel_report(self, spec, obs) -> np.ndarray:
        """DIAGNOSTIC, not part of the reward: ``[N, 2]`` bool, whether the furnace and the boiler are fuelled at the time of the
        observation ``obs`` (``[N, C*H*W]`` or ``[N, C, H, W]``, taken after the final window).  The furnace: coal in its inventory
        (the ``item:coal`` plane under goal plane 1).  The boiler: the interface has no item plane for boilers, so the game's own status
        stands in (goal plane 2 and the status planes): a boiler without fuel reads ``no_fuel`` (the ``st:no_power`` group), a fuelled
        one without water reads ``no_input_fluid`` (the ``st:waiting`` group).  Verified in the game (tests/test_micro_levels.py)."""
        pl = np.asarray(obs).reshape(-1, *spec.obs_shape)
        g1, g2 = pl[:, spec.plane("goal:1")], pl[:, spec.plane("goal:2")]
        furnace = (pl[:, spec.plane("item:coal")] * g1).sum((1, 2)) > 0
        boiler = ((pl[:, spec.plane("st:waiting")] * g2).sum((1, 2)) > 0) & ((pl[:, spec.plane("st:no_power")] * g2).sum((1, 2)) == 0)
        return np.stack([furnace, boiler], 1)

    @staticmethod
    def share_of_window(*args, **kwargs):
        raise NotImplementedError("share of the reward window in which the furnace is working and the boiler's fuel inventory is not empty: "
                                  "RewardSpec.source has no such source (docs/MICRO.md 'Left for later'); the reward is plates smelted")

# ------------------------------------------------------------------------------------------------ level 8
def _rig(rng, occ: set, ins: tuple[int, int], size: int | None = None):
    """Local free power for the inserter on tile ``ins``: a small pole beside it and a free source within the pole's supply area, on
    tiles outside ``occ`` (the set is extended).  -> [pole, source] placements or None."""
    sides = [(ins[0] + dx, ins[1] + dy) for dx, dy in DIRV]
    rng.shuffle(sides)
    for pole in sides:
        if pole in occ or (size is not None and not (0 <= pole[0] < size and 0 <= pole[1] < size)):
            continue
        anchors = [(ax, ay) for ax in range(pole[0] - 4, pole[0] + 4) for ay in range(pole[1] - 4, pole[1] + 4)
                   if pole_covers(pole, (ax, ay, ax + 1, ay + 1)) and (size is None or (0 <= ax < size - 1 and 0 <= ay < size - 1))
                   and not ({(ax, ay), (ax + 1, ay), (ax, ay + 1), (ax + 1, ay + 1)} & (occ | {pole}))]
        if anchors:
            ax, ay = anchors[int(rng.integers(len(anchors)))]
            occ |= {pole, (ax, ay), (ax + 1, ay), (ax, ay + 1), (ax + 1, ay + 1)}
            return [Placement(POLE, *pole), Placement(SOURCE, ax, ay, role="source")]
    return None


class Level8(_Ladder):
    """The belt run.  A chest of iron plates and a source inserter put plates on the tile ``P`` (goal plane 0); the sink is an
    inserter that picks from the tile ``T`` (goal plane 1) and a sink chest behind it; the agent lays transport belts from ``P`` to
    ``T``.  ``T`` lies at Manhattan distance 3 - 6 (band A) or 7 - 10 (band B) from ``P`` in a random direction and orientation, so a run
    is straight or has bends; the shortest belt needs distance + 1 belts.  Both inserters are electric, each with a pole and a free
    source beside it (scenery on tiles off the reserved route); obstacles: off.  Measure: plates per minute arriving in the sink
    chest in the window, against the ideal of one inserter (``ideal_flow``: 0.857 items/s from MICRO.md 13.1, 51.4 per minute).  The
    sink inserter is the bottleneck, so the measure saturates at 1 once plates arrive continuously."""

    def __init__(self, band: str = "a", size: int | None = None, placement_steps: int | None = None, final_ticks: int = 3600,
                 mid_ticks: int = 300, warm_ticks: int = 600, k: int | None = None, full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        if band not in ("a", "b"):
            raise ValueError("band must be 'a' (run 3 - 6) or 'b' (run 7 - 10)")
        self.band, self.lo, self.hi = band, *((3, 6) if band == "a" else (7, 10))
        size = size or (16 if band == "a" else 24)
        steps = placement_steps or (12 if band == "a" else 20)
        if steps < self.hi + 1:
            raise ValueError("placement_steps must allow the longest run (distance + 1 belts)")
        self.name = f"level-8{band}"
        self.ideal = ideal_flow("inserter", "inserter")
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=BELTS, inventory=(("transport-belt", steps),), placement_steps=steps,
            final_ticks=final_ticks, runs=_runs(steps, mid_ticks, warm_ticks), reward=RewardSpec("flow", "iron-plate", 1.0),
            items=("iron-plate",), goal_planes=2, layout_entities=(SCENERY_CHEST, "inserter", POLE, SOURCE))

    def _route(self, rng, occ: set):
        """Canonical frame: source chest (0, 0), inserter (1, 0) carrying east, ``P`` = (2, 0); a monotone route to ``T``."""
        D = int(rng.integers(self.lo, self.hi + 1))
        dx = int(rng.integers(0, D + 1))
        vert = 2 if rng.random() < 0.5 else 0
        moves = [1] * dx + [vert] * (D - dx)
        rng.shuffle(moves)
        path, dirs = [(2, 0)], []
        for m in moves:
            dirs.append(m)
            path.append((path[-1][0] + DIRV[m][0], path[-1][1] + DIRV[m][1]))
        dirs.append(moves[-1])  # the last belt keeps its heading: it ends against the sink inserter or beside it
        occ |= set(path)
        return path, dirs

    def _arena(self, rng):
        S = self.task.size
        occ = {(0, 0), (1, 0)}
        path, dirs = self._route(rng, occ)
        T = path[-1]
        sinks = [(f, (T[0] + DIRV[f][0], T[1] + DIRV[f][1]), (T[0] + 2 * DIRV[f][0], T[1] + 2 * DIRV[f][1])) for f in range(4)]
        sinks = [s for s in sinks if s[1] not in occ and s[2] not in occ]
        if not sinks:
            return None
        f, q, c = sinks[int(rng.integers(len(sinks)))]
        occ |= {q, c}
        rigs = []
        for ins in ((1, 0), q):
            r = _rig(rng, occ, ins)
            if r is None:
                return None
            rigs += r
        fixed = [Placement(SCENERY_CHEST, 0, 0, items=(("iron-plate", 400),)), Placement("inserter", 1, 0, ins_dir(1)),
                 Placement("inserter", q[0], q[1], ins_dir(f)), Placement(SCENERY_CHEST, c[0], c[1], role="sink")] + rigs
        belts = [Placement("transport-belt", x, y, d) for (x, y), d in zip(path, dirs)]
        xf = _fit(rng, [t for p in fixed + belts for t in _tiles(p)], S)
        if xf is None:
            return None
        layout, solution = [xf.placement(p) for p in fixed], [xf.placement(p) for p in belts]
        goal = _goal(S, [[xf.tile(*path[0])], [xf.tile(*T)]])
        return Arena(np.zeros((S, S), np.uint8), layout, solution, self.ideal, None, goal)


class Level9(_Ladder):
    """Belt run with a barrier: a strip of water 1 - 4 tiles wide crosses the whole arena between the source and the sink (the only
    way over is one underground belt pair: the prototype's ``max_distance`` allows 4 tiles between entrance and exit), the route bends,
    and scenery walls (short lines of chests) stand beside it.  Source, sink, power, goal planes and measure as in level 8 (a
    window of 24, 32 placements, inventory: belts and two underground pairs).  Orientation and mirror are random."""

    name = "level-9"

    def __init__(self, size: int = 24, placement_steps: int = 32, final_ticks: int = 3600, mid_ticks: int = 300, warm_ticks: int = 600,
                 walls: tuple[int, int] = (0, 3), k: int | None = None, full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        from .micro_env import entity_reach
        self.walls, self.max_water = tuple(walls), int(entity_reach("underground-belt")) - 1
        self.ideal = ideal_flow("inserter", "inserter")
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=BELTS, inventory=(("transport-belt", placement_steps), ("underground-belt", 4)),
            placement_steps=placement_steps, final_ticks=final_ticks, runs=_runs(placement_steps, mid_ticks, warm_ticks),
            reward=RewardSpec("flow", "iron-plate", 1.0), items=("iron-plate",), goal_planes=2,
            layout_entities=(SCENERY_CHEST, "inserter", POLE, SOURCE))

    @staticmethod
    def _stairs(rng, a, b):
        """Monotone route from tile ``a`` to tile ``b`` (east and up or down): tiles and the move leaving each tile (the last one is east)."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        moves = [1] * dx + [2 if dy > 0 else 0] * abs(dy)
        rng.shuffle(moves)
        tiles, dirs = [a], []
        for m in moves:
            dirs.append(m)
            tiles.append((tiles[-1][0] + DIRV[m][0], tiles[-1][1] + DIRV[m][1]))
        dirs.append(moves[-1] if moves else 1)
        return tiles, dirs

    def _arena(self, rng):
        S = self.task.size
        w = int(rng.integers(1, self.max_water + 1))
        px = int(rng.integers(2, 5))
        bx_hi = min(px + 10, S - w - 6)
        if bx_hi < px + 2:
            return None
        bx = int(rng.integers(px + 2, bx_hi + 1))
        ye = int(rng.integers(3, S - 3))
        py = int(np.clip(ye + rng.integers(-4, 5), 2, S - 3))
        A, B = (bx - 2, ye), (bx + w + 1, ye)
        tx = int(rng.integers(B[0], min(S - 4, B[0] + 4) + 1))
        ty = int(np.clip(ye + rng.integers(-4, 5), 2, S - 3))
        left, ldirs = self._stairs(rng, (px, py), A)
        ldirs[-1] = 1  # the last belt before the entrance points at it (east), whatever the last bend was
        right, rdirs = self._stairs(rng, B, (tx, ty))
        T = right[-1]
        occ = {(px - 2, py), (px - 1, py), (bx - 1, ye), (bx + w, ye)} | set(left) | set(right)
        occ |= {(x, y) for x in range(bx, bx + w) for y in range(S)}
        sinks = [(f, (T[0] + DIRV[f][0], T[1] + DIRV[f][1]), (T[0] + 2 * DIRV[f][0], T[1] + 2 * DIRV[f][1])) for f in range(4)]
        inb = lambda t: 0 <= t[0] < S and 0 <= t[1] < S  # noqa: E731
        sinks = [s for s in sinks if inb(s[1]) and inb(s[2]) and s[1] not in occ and s[2] not in occ]
        if not sinks:
            return None
        f, q, c = sinks[int(rng.integers(len(sinks)))]
        occ |= {q, c}
        rigs = []
        for ins in ((px - 1, py), q):
            r = _rig(rng, occ, ins, S)
            if r is None:
                return None
            rigs += r
        wall_tiles = []
        for _ in range(int(rng.integers(self.walls[0], self.walls[1] + 1))):
            for _ in range(10):
                x, y, n, vert = int(rng.integers(S)), int(rng.integers(S)), int(rng.integers(2, 5)), rng.random() < 0.5
                line = [(x, y + i) if vert else (x + i, y) for i in range(n)]
                if all(inb(t) and t not in occ for t in line):
                    occ |= set(line)
                    wall_tiles += line
                    break
        fixed = ([Placement(SCENERY_CHEST, px - 2, py, items=(("iron-plate", 400),)), Placement("inserter", px - 1, py, ins_dir(1)),
                  Placement("inserter", q[0], q[1], ins_dir(f)), Placement(SCENERY_CHEST, c[0], c[1], role="sink")] + rigs
                 + [Placement(SCENERY_CHEST, x, y) for x, y in wall_tiles])
        belt = lambda tiles, dirs: [Placement("transport-belt", x, y, d) for (x, y), d in zip(tiles, dirs)]  # noqa: E731
        sol = (belt(left, ldirs) + [Placement("underground-belt", bx - 1, ye, 1, "input"), Placement("underground-belt", bx + w, ye, 1, "output")]
               + belt(right, rdirs))
        if len(sol) > self.task.placement_steps - 2:
            return None
        water = [(x, y) for x in range(bx, bx + w) for y in range(S)]
        r, m = int(rng.integers(4)), int(rng.integers(2))
        raw = [_Xf(r, m).raw(x, y) for x, y in ((0, 0), (S - 1, S - 1))]
        xf = _Xf(r, m, -min(a for a, _ in raw), -min(b for _, b in raw))
        blocked = np.zeros((S, S), bool)
        for x, y in water:
            tx_, ty_ = xf.tile(x, y)
            blocked[ty_, tx_] = True
        goal = _goal(S, [[xf.tile(*left[0])], [xf.tile(*T)]])
        return Arena(np.zeros((S, S), np.uint8), [xf.placement(p) for p in fixed], [xf.placement(p) for p in sol], self.ideal, blocked, goal)


class Level7(_Ladder):
    """Mining onto a belt.  An iron-ore patch, a sink (an electric inserter and a chest, role sink; goal plane 0 marks the tile it picks
    from) 3 - 8 tiles of belt away from where a drill could drop; the agent places one electric mining drill on the ore and lays the
    belt from the drill's drop tile to the sink.  Power: the pole lattice and the free source (as level 4).  The generator rejects a patch
    from which a drill could drop straight onto the sink's pickup tile, its inserter or its chest.  Measure: ore per minute arriving
    in the sink chest, against the drill's rate from the prototype (3600 / mining ticks per ore = 30 per minute; the inserter takes
    51 per minute, so the drill is the bottleneck)."""

    name = "level-7"

    def __init__(self, size: int = 16, placement_steps: int = 16, final_ticks: int = 3600, mid_ticks: int = 300, warm_ticks: int = 600,
                 run: tuple[int, int] = (3, 8), obstacles: tuple[int, int] = (0, 2), k: int | None = None, full_fraction: float = 0.5):
        super().__init__(k, full_fraction)
        self.run, self.obstacles = tuple(run), tuple(obstacles)
        self.ideal = final_ticks / drill_ticks()
        self.task = TaskSpec(
            name=self.name, size=size, vocabulary=BELTS + ("electric-mining-drill",),
            inventory=(("electric-mining-drill", 1), ("transport-belt", placement_steps - 2)), placement_steps=placement_steps,
            final_ticks=final_ticks, runs=_runs(placement_steps, mid_ticks, warm_ticks), reward=RewardSpec("flow", "iron-ore", 1.0),
            items=("iron-ore",), goal_planes=1, layout_entities=(SCENERY_CHEST, "inserter", POLE, SOURCE))

    def _arena(self, rng):
        S, D = self.task.size, "electric-mining-drill"
        drill = Placement(D, 0, 0, 1)
        P = drop_tile(D, 0, 0, 1)
        n = int(rng.integers(self.run[0], self.run[1] + 1))
        dx = int(rng.integers(0, n + 1))
        end = (P[0] + dx, P[1] + (n - dx) * (1 if rng.random() < 0.5 else -1))
        route, dirs = Level9._stairs(rng, P, end)
        T = route[-1]
        occ = set(fp(D, 0, 0, 1)) | set(route)
        sinks = [(f, (T[0] + DIRV[f][0], T[1] + DIRV[f][1]), (T[0] + 2 * DIRV[f][0], T[1] + 2 * DIRV[f][1])) for f in range(4)]
        sinks = [s for s in sinks if s[1] not in occ and s[2] not in occ]
        if not sinks:
            return None
        f, q, c = sinks[int(rng.integers(len(sinks)))]
        belts = [Placement("transport-belt", x, y, d) for (x, y), d in zip(route, dirs)]
        fixed = [Placement("inserter", q[0], q[1], ins_dir(f)), Placement(SCENERY_CHEST, c[0], c[1], role="sink")]
        sol = [drill] + belts
        built = _build_powered(rng, S, fixed, sol, [[T]], self.obstacles, 0.0)
        if built is None:
            return None
        layout, solution, blocked, goal = built
        d0 = solution[0]
        ore = _ore_blob(rng, S, (d0.x + 1.5 + rng.normal(0, 0.8), d0.y + 1.5 + rng.normal(0, 0.8)))
        ore[d0.y + 1, d0.x + 1] = max(int(ore[d0.y + 1, d0.x + 1]), 6)
        # no drill may drop onto the sink's pickup tile, its inserter or its chest
        bad = {tuple(np.argwhere(goal[0])[0][::-1])} | {(p.x, p.y) for p in layout if p.entity in ("inserter", SCENERY_CHEST) and (p.role == "sink" or p.entity == "inserter")}
        r = entity_info([D])[D].radius
        ys, xs = np.nonzero(ore)
        for d in range(4):  # the drop tile is a fixed offset from the anchor
            ox, oy = drop_tile(D, 0, 0, d)
            for bx_, by_ in bad:
                ax, ay = bx_ - ox, by_ - oy
                if 0 <= ax <= S - 3 and 0 <= ay <= S - 3 and np.any((np.abs(xs + 0.5 - ax - 1.5) <= r) & (np.abs(ys + 0.5 - ay - 1.5) <= r)):
                    return None
        return Arena(ore, layout, solution, self.ideal, blocked, goal)


# ------------------------------------------------------------------------------------------------ levels the interface cannot express yet
NEEDS_RECIPES = ("Placement has no recipe, no action carries one and there is no recipe plane: an assembling machine cannot be told what to "
                 "make or be observed making it (docs/MICRO.md 12.10, 'Left for later')")
STUBS: dict[str, str] = {
    "level-10": "the measure is the lower of the two flows (merge: two sources to one sink; split: one source to two sinks) but RewardSpec 'flow' "
                "sums all sink chests, so one sink or one source alone would score the same as the pair; per-sink counters are missing",
    "level-11": "CONNECT / EXTEND needs an arena of up to 64 x 64 seen through a re-centring 32 x 32 window, and the arena engine has arena size = "
                "window size (<= 32); arenas larger than the window are 'Left for later' in docs/MICRO.md 12.10",
    "level-12": NEEDS_RECIPES,
    "level-13": NEEDS_RECIPES,
    "level-14": "a furnace column is expressible, but it builds on levels 10 and 12 (stubs) and its second measure, the share of furnaces working, "
                "has no reward source (docs/MICRO.md 'Left for later')",
    "level-15": NEEDS_RECIPES,
    "level-F1": "the measure is electric energy delivered (kW) to a consumer and RewardSpec has no such source; the engine can place the pump, "
                "boiler, engines and pipes (and the `powered` plane reads real generators), but nothing counts delivered energy",
    "level-F2": NEEDS_RECIPES + "; the 'no product backing up for 5 minutes' measure needs a share-of-window reward source as well",
}


def _stub(name: str):
    def make(**kw):
        raise NotImplementedError(f"{name}: {STUBS[name]}")
    return make


register_level("level-3u", Level3u)
register_level("level-4", Level4)
register_level("level-5", Level5)
register_level("level-6", Level6)
register_level("level-7", Level7)
register_level("level-8a", lambda **kw: Level8("a", **kw))
register_level("level-8b", lambda **kw: Level8("b", **kw))
register_level("level-9", Level9)
for _n in STUBS:
    register_level(_n, _stub(_n))