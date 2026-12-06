"""Steps of the scripted builder and what each costs in game ticks (slice K of the scripted executor; docs/SOLVER_TRIPS.md).

A job (``trips.JobSpec``) is played out as ``Step``s on one timeline of the one builder: ``walk``, ``take``, ``give``, ``mine``, ``place``,
``pick`` (pick up an entity), ``throw`` (a cliff capsule), ``wait`` (for a hand craft), and on a second track the character's hand-craft
queue (``craft``), which runs beside walking (**[measured]**, E0).  Every time comes from a data file read at run time
(``data/walk_mine.json``: measured walking and mining facts with their source, designed step times labelled) or from ``GameData``
(mining times, mining speed, stack sizes, inventory size, reach, capsule cooldown); nothing is typed here.

Pure Python and numpy; nothing here needs the game.  The grid walk (``GridMetric``) searches its own window and caches its results: it never calls
the belt router (whose per-call cost is proportional to the whole grid).
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from .trees import TreeSet, PLAN_SLACK
from .grid import Own, Terrain, WorldGrid

DATA_FILE = Path(__file__).with_name("data") / "walk_mine.json"
STEP_KINDS = ("walk", "take", "give", "mine", "place", "pick", "throw", "craft", "wait")
TICKS_PER_SECOND = 60
Tile = tuple


class Unreachable(Exception):
    """The walk search found no path between two points (water, cliffs, rocks or foreign entities all round)."""


class Infeasible(Exception):
    """A job cannot be planned from what the stores hold.  ``code`` is ``stock`` (``needs``: item -> count short), ``handcraft`` (an item with no
    hand recipe or a missing one) or ``capacity`` (one unit does not fit the inventory)."""

    def __init__(self, code: str, message: str, needs: Optional[dict] = None):
        super().__init__(f"{code}: {message}")
        self.code, self.reason, self.needs = code, message, dict(needs or {})


@lru_cache(maxsize=8)
def _facts(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_facts(path=None) -> dict:
    """The data file as a dict (``measured``, ``dump``, ``designed``); read-only by convention."""
    return _facts(str(path or DATA_FILE))


def _probe_ore_ticks(gd, measured: Mapping, mining_speed: float) -> int:
    """The ticks per unit that the game data derives for the ore the E0 probe mined (``measured.ore_probe_resource``, a condition of the measurement),
    from ``GameData`` (the resource's mining time, the character's mining speed): the one tick the probe saw on top of it is ``ore_extra_ticks``."""
    name = measured["ore_probe_resource"]
    res = gd.resources.get(name)
    if res is None:
        raise Infeasible("clearing", f"the ore probe of the data file mined {name!r}, which the game data does not have")
    return _ceil(float(res.mining_time) / mining_speed * TICKS_PER_SECOND)


def _box_sides(box) -> tuple:
    """(shortest, longest) of the four half sides of a collision box [[x0, y0], [x1, y1]] around the entity's centre."""
    (x0, y0), (x1, y1) = box
    sides = [abs(x0), abs(x1), abs(y0), abs(y1)]
    return (min(sides), max(sides))


@dataclass(frozen=True)
class Params:
    """Every number a step time needs.  ``Params.load(gd)`` reads them: measured ones from the data file, the character's from ``GameData``,
    designed ones from the data file's ``designed`` group; ``**override`` replaces any field (the tests and the sensitivity runs use it)."""
    walk_speed: float            # tiles per tick, straight, **[measured]**
    follow_factor: float         # ticks over path / speed, **[designed]** upper end of the measured 0.96 to 1.00
    place_ticks: int             # **[designed]**
    transfer_ticks: int          # **[designed]**, once per chest visit
    throw_settle_ticks: int      # **[designed]**
    craft_queue_ticks: int       # **[measured]** constant extra ticks per hand-craft queue entry
    path_ratio: float            # **[designed]** path / straight line without a grid
    tree_tile_cost: float        # **[designed]** weight of a tree tile in the grid walk
    build_reach: float           # GameData character build_distance
    chest_reach: float           # GameData character reach_distance (**[measured]** 10 for chests)
    mining_speed: float          # GameData
    slots: int                   # GameData inventory_size minus the designed reserve
    throw_range: float           # GameData cliff capsule range
    throw_cooldown_ticks: int    # GameData cliff capsule cooldown
    reach_entity: Mapping = field(default_factory=dict)   # reach used by class: tree, big-rock, huge-rock, ore, chest (the measured "yes", data file)
    return_home: bool = True
    source: str = ""
    rock_class: Mapping = field(default_factory=dict)     # rock prototype -> measured reach class
    ore_extra_ticks: int = 0                              # measured ore ticks per unit minus the derived ones (121 - 120)
    facts_hash: str = ""                                  # first 12 hex digits of the sha256 of the data file
    reach_margin: float = 0.0                             # **[designed]** a walk stops this far inside the reach (data file; 0 only for a Params built by hand)
    arrival_tol: float = 0.0                              # **[measured]** how far from its end the executor's walk stops (the mod's tol_end, 0.2, sent by the real builder); ``step_off`` keeps a stand outside a placement's box enlarged by it (0: a Params built by hand; the validator checks the true geometry only and never learns it)
    reach_margin_fallback: tuple = ()                    # **[designed]** smaller margins a walk tries, in order, when no stand exists at ``reach_margin`` (a tight spot is walked to, not refused)
    char_half_width: float = 0.0                          # GameData: half the character's collision box; a walk ends at least this far from blocked ground
    box_half: Mapping = field(default_factory=dict)       # tree or rock prototype -> (shortest, longest) half side of its collision box (data file, from the dump)
    probe_half: Mapping = field(default_factory=dict)     # reach class -> longest half side of the entity its measured reach was probed with (data file reach_probe)
    reach_rule: str = "both"                              # "centre": the measured distance to the entity centre; "both": also the box reading (issue 21)
    clear_info: Mapping = field(default_factory=dict)     # tree prototype -> (mining ticks, yields, reach to its centre): what a walk charges for taking a tree out of its way

    def __post_init__(self):
        if self.reach_rule not in ("centre", "both"):
            raise ValueError(f"reach_rule is 'centre' or 'both', not {self.reach_rule!r}")

    def header(self) -> dict:
        """Every parameter and the data file's hash: what the simulator's duration table records in its header."""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def load(cls, gd, path=None, **override) -> "Params":
        f = load_facts(path)
        m, d = f["measured"], f["designed"]
        ch = gd.character
        cliff = getattr(gd, "cliff", None) or {}
        p = cls(walk_speed=float(m["walk_tiles_per_tick_straight"]), follow_factor=float(d["follow_factor"]), place_ticks=int(d["place_ticks"]),
                transfer_ticks=int(d["transfer_ticks"]), throw_settle_ticks=int(d["throw_settle_ticks"]),
                craft_queue_ticks=int(m["handcraft_extra_ticks_per_queue"]), path_ratio=float(d["path_ratio_open"]),
                tree_tile_cost=float(d["tree_tile_cost"]), build_reach=float(ch["build_distance"]), chest_reach=float(ch["reach_distance"]),
                mining_speed=float(ch["mining_speed"]), slots=int(ch["inventory_size"]) - int(d["reserve_slots"]),
                throw_range=float(cliff.get("range", 0.0)), throw_cooldown_ticks=int(math.ceil(float(cliff.get("cooldown_ticks", 0.0)))),
                reach_entity=dict(d["reach_used"]), return_home=bool(d["return_home"]),
                source=f"{Path(path or DATA_FILE).name}: {m['source']}", rock_class=dict(d["rock_reach_class"]),
                ore_extra_ticks=int(m["mining_ticks"]["ore_per_unit"]) - _probe_ore_ticks(gd, m, float(ch["mining_speed"])),
                facts_hash=hashlib.sha256(Path(path or DATA_FILE).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12],
                reach_margin=float(d["reach_margin"]), reach_margin_fallback=tuple(float(v) for v in d.get("reach_margin_fallback", ())), char_half_width=float(ch.get("collision_half_width", 0.0)),
                box_half={n: _box_sides(b) for n, b in f.get("collision_boxes", {}).get("boxes", {}).items()},
                probe_half={c: _box_sides(f["collision_boxes"]["boxes"][n])[1] for c, n in f.get("reach_probe", {}).get("probed", {}).items()},
                reach_rule=str(d.get("reach_rule", "both")))

        from .clearing import yields_of
        info = {n: (mine_ticks(gd, n, p), yields_of(gd, n), p.reach_of(n, "tree")) for n, c in gd.clearables.items() if c["kind"] == "tree"}
        p = replace(p, clear_info=info)
        return replace(p, **override) if override else p

    def reach_of(self, proto: str, kind: str) -> float:
        """Reach to the centre of a tree or rock: a tree uses the tree figure; a rock uses the figure of its measured class, from the data
        file's explicit ``rock_reach_class`` table (**[designed]** mapping); a rock that is not in the table raises ``Infeasible``.  With
        ``reach_rule == "both"`` (issue 21) the figure is also safe under the box reading of the E0 probes: they measured the distance to the centre
        of the entity they probed (``reach_probe``), so under that reading the character reaches a box at ``yes - a_probed`` (a_probed the probed box's
        longest half side) and a position within ``yes - a_probed + b_proto`` of the centre of a prototype whose box has shortest half side b_proto is
        within that of its box: reach = min(yes, yes - a_probed + b_proto)."""
        if kind == "tree":
            cls = "tree"
        else:
            cls = self.rock_class.get(proto)
            if cls is None:
                raise Infeasible("clearing", f"no measured reach class for the rock {proto!r}: add it to rock_reach_class in the data file")
        base = float(self.reach_entity[cls])
        if self.reach_rule != "both" or not self.box_half:      # a Params built by hand has no boxes: the centre figure
            return base
        lo_hi, a = self.box_half.get(proto), self.probe_half.get(cls)
        if lo_hi is None or a is None:
            raise Infeasible("clearing", f"no collision box or probed entity for {proto!r} (class {cls!r}): add it to the data file")
        return min(base, base - float(a) + float(lo_hi[0]))

@dataclass(frozen=True)
class Step:
    """One step on the timeline.  ``t0`` is the job-relative tick it starts at, ``ticks`` its length, ``track`` ``builder`` or ``hand`` (the craft
    queue).  ``at`` is where the character stands when it starts, ``to`` where a walk ends or the tile of the entity worked on.  ``consume`` and
    ``gain`` (craft: ingredients leave at ``queued``, products arrive at ``t0 + ticks``) are tuples of (item, count)."""
    kind: str
    ticks: int
    t0: int = 0
    track: str = "builder"
    at: Tile = (0.0, 0.0)
    to: Optional[Tile] = None
    tiles: float = 0.0
    item: Optional[str] = None
    count: float = 0.0
    entity: Optional[str] = None
    consume: tuple = ()
    gain: tuple = ()
    queued: int = -1
    trip: int = 0
    note: str = ""
    via: tuple = ()                 # walk: the polyline the builder followed, from ``at`` to ``to`` (points; the segments between them are on walkable ground)
    target: Optional[Tile] = None   # walk: the point the walk was to get within ``reach`` of
    reach: float = 0.0              # the reach the step relies on (walk: to ``target``; place, pick, take, give, mine, throw: from ``at`` to ``to``); 0 = none

    @property
    def end(self) -> int:
        return self.t0 + self.ticks


def _ceil(x: float) -> int:
    return int(math.ceil(x - 1e-9))


def walk_ticks(tiles: float, params: Params) -> int:
    """Ticks to walk ``tiles`` of path: ``tiles / walk_speed`` (measured 38/256 tiles per tick, from the first tick) times ``follow_factor``."""
    return _ceil(tiles / params.walk_speed * params.follow_factor) if tiles > 0 else 0


def mine_ticks(gd, proto: str, params: Params) -> int:
    """Ticks charged to mine one tree or rock: its mining time over the character's mining speed (GameData).  Measured by E0 (tree 66, big rock 241):
    the derived figure is within 1 tick."""
    info = gd.clearables[proto]
    return _ceil(float(info["mining_time"]) / params.mining_speed * TICKS_PER_SECOND)


def ore_ticks(gd, resource: str, units: int, params: Params) -> int:
    """Ticks to hand-mine ``units`` of ore: mining time over mining speed per unit plus the one tick the probe saw on top (measured 121 per unit for a 1 s ore; derived 120)."""
    return int(units) * (_ceil(float(gd.resources[resource].mining_time) / params.mining_speed * TICKS_PER_SECOND) + params.ore_extra_ticks)


def craft_ticks(seconds: float, params: Params) -> int:
    """Ticks of one hand-craft queue entry: crafting seconds at hand speed 1 plus the measured constant extra ticks per queue."""
    return _ceil(seconds * TICKS_PER_SECOND) + params.craft_queue_ticks


def step_ticks(kind: str, params: Params, *, gd=None, tiles: float = 0.0, count: int = 1, proto: Optional[str] = None, seconds: float = 0.0) -> int:
    """The duration of one step from its kind and size: ``walk`` of ``tiles``, ``mine`` of the tree or rock ``proto`` (``count`` of them),
    ``place`` or ``pick`` of ``count`` entities, ``take`` or ``give`` (one chest visit), ``throw`` (one capsule), ``craft`` of ``seconds``."""
    if kind == "walk":
        return walk_ticks(tiles, params)
    if kind == "mine":
        return count * mine_ticks(gd, proto, params)
    if kind in ("place", "pick"):
        return count * params.place_ticks
    if kind in ("take", "give"):
        return params.transfer_ticks
    if kind == "throw":
        return params.throw_cooldown_ticks + params.throw_settle_ticks
    if kind == "craft":
        return craft_ticks(seconds, params)
    raise ValueError(f"no duration for step kind {kind!r}")

# ---------------------------------------------------------------------------------------------------------------- distances
class StraightMetric:
    """Path length without a grid: ``ratio`` times the straight line (``Params.path_ratio``, **[designed]**, inside the measured 0.92 to 1.48)."""

    def __init__(self, ratio: float):
        self.ratio = float(ratio)

    def walk(self, a: Tile, b: Tile) -> float:
        return self.ratio * math.hypot(b[0] - a[0], b[1] - a[1])

    def along(self, a: Tile, b: Tile, s: float) -> Tile:
        """The point after ``s`` tiles of the walk from ``a`` to ``b``: with no grid the path is taken to run along the straight line."""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        length = max(self.walk(a, b), d)       # a ratio below 1 is a measurement spread: the builder cannot walk less than the straight line
        f = min(1.0, s / length) if length > 0 else 1.0
        return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))


def _within_interval(p: Tile, q: Tile, centre: Tile, r: float) -> Optional[tuple]:
    """The parameters (t_in, t_out) within [0, 1] between which the segment p to q is within ``r`` of ``centre``, or None."""
    fx, fy = p[0] - centre[0], p[1] - centre[1]
    c = fx * fx + fy * fy - r * r
    dx, dy = q[0] - p[0], q[1] - p[1]
    a = dx * dx + dy * dy
    if a <= 0.0:
        return (0.0, 0.0) if c <= 0.0 else None
    b = 2.0 * (fx * dx + fy * dy)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    lo, hi = max((-b - sq) / (2.0 * a), 0.0), min((-b + sq) / (2.0 * a), 1.0)
    return (lo, hi) if lo <= hi else None


def _first_within(p: Tile, q: Tile, centre: Tile, r: float) -> Optional[float]:
    """The first parameter t in [0, 1] at which the segment p to q is within ``r`` of ``centre`` (0 when ``p`` already is), or None."""
    fx, fy = p[0] - centre[0], p[1] - centre[1]
    c = fx * fx + fy * fy - r * r
    if c <= 0.0:
        return 0.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    a = dx * dx + dy * dy
    if a <= 0.0:
        return None
    b = 2.0 * (fx * dx + fy * dy)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    t = (-b - math.sqrt(disc)) / (2.0 * a)
    return t if 0.0 <= t <= 1.0 else None


_GOAL_SLACK = 1e-5    # a goal tile must reach this far inside ``r``, so that its nearest point is within ``r`` whatever the rounding
_SQ2 = math.sqrt(2.0)
_MOVES = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, _SQ2), (1, -1, _SQ2), (-1, 1, _SQ2), (-1, -1, _SQ2))


def _seg_through(p: Tile, q: Tile, E: tuple) -> bool:
    """Does the segment p to q pass through the open interior of the box ``E`` = (x0, y0, x1, y1)?  (Touching is not through.)"""
    eps = 1e-7
    lo, hi = 0.0, 1.0
    for a, d, A, B in ((p[0], q[0] - p[0], E[0] + eps, E[2] - eps), (p[1], q[1] - p[1], E[1] + eps, E[3] - eps)):
        if abs(d) < 1e-12:
            if not A < a < B:
                return False
        else:
            t0, t1 = (A - a) / d, (B - a) / d
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
    return hi - lo > 1e-12


def _round_box(p: Tile, q: Tile, E: tuple):
    """The corners of the box ``E`` (one or two, in walking order) of the shortest way from p to q that does not pass through the box's interior, or None."""
    cs = [(E[0], E[1]), (E[2], E[1]), (E[2], E[3]), (E[0], E[3])]
    cands = [[c] for c in cs] + [[cs[i], cs[(i + 1) % 4]] for i in range(4)] + [[cs[(i + 1) % 4], cs[i]] for i in range(4)]
    best = None
    for mid in cands:
        pts = [p] + mid + [q]
        if any(_seg_through(u, v, E) for u, v in zip(pts, pts[1:])):
            continue
        n = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for u, v in zip(pts, pts[1:]))
        if best is None or n < best[0] - 1e-12:
            best = (n, mid)
    return None if best is None else list(best[1])


class GridMetric:
    """Walking path length on a ``WorldGrid``: 8-connected A* over a window around the two points (grown on failure), with its own cache.

    Passable: free ground, ore and own belts (the character walks on belts).  Trees cost ``tree_tile_cost`` per tile (the character slides
    around trees, **[measured]** forest paths 1.08 to 1.48 times straight, so the weight is a **[designed]** stand-in).  Blocked: water, cliffs,
    rocks (they stop the character, **[measured]**), foreign and enemy structures, unexplored ground, own pipes, poles and machines.  No corner
    cutting.  The start and goal tiles are always allowed (the goal is often a chest or a machine).  The returned length is the geometric
    length of the cheapest path.  Cost: the per-call arrays are those of the window, not of the whole grid (the router's per-call cost is
    proportional to the grid); ``__init__`` builds one cost array for the grid (numpy, once).
    """

    def __init__(self, grid: WorldGrid, params: Params, *, margin: int = 16):
        self.grid, self.margin = grid, int(margin)
        self.own_small: dict = {}      # set by ``check_start``: the tiles of own one-tile entities and their true boxes
        t, own = grid.terrain, grid.own
        blocked = np.isin(t, [int(Terrain.WATER), int(Terrain.CLIFF), int(Terrain.ROCK), int(Terrain.FOREIGN), int(Terrain.ENEMY),
                              int(Terrain.UNEXPLORED)])
        blocked |= np.isin(own, [int(Own.PIPE), int(Own.PIPE_UG), int(Own.POLE), int(Own.OTHER)])
        cost = np.where(blocked, np.inf, 1.0)
        cost[(t == int(Terrain.TREE)) & ~blocked] = float(params.tree_tile_cost)
        self.cost = cost
        self.tree = (t == int(Terrain.TREE)) & ~blocked      # tiles the character may cross (weight) but not stand on (issue 21, T7)
        self._cost0, self._tree0 = cost.copy(), self.tree.copy()
        # the trees as boxes (issue 21, T7; docs/SOLVER_TRIPS.md section 11): a walk never crosses a standing tree; ``cnt[k, y, x]`` is how many standing trees
        # block the move k from the tile centre (x + 0.5, y + 0.5) (k = 8: cover the centre itself); a tree is crossed by mining it, charged as walking
        self.params = params
        self.trees = TreeSet(grid, float(params.char_half_width))
        self.cost_t = np.where(blocked, np.inf, 1.0)           # the terrain alone: tree tiles are free ground for the box graph
        self._cost_t0 = self.cost_t.copy()
        self.cnt = np.zeros((len(_MOVES) + 1, grid.H, grid.W), np.int16)
        if self.trees.n:
            k, y, x = self.trees.effects(range(self.trees.n), _MOVES)
            np.add.at(self.cnt, (k, y, x), 1)
        self._cnt0, self._standing0 = self.cnt.copy(), self.trees.standing.copy()
        tpt = float(params.walk_speed) / float(params.follow_factor) if params.follow_factor else float(params.walk_speed)
        self._cross = np.array([(params.clear_info[n][0] * tpt) if n in params.clear_info else np.inf for n in self.trees.name], float)
        self.last_mines: tuple = ()    # the trees the last ``approach`` mines on the way: (index into ``last_via``, entity id, prototype, centre)
        self._blk_cache: dict = {}
        self._cache: dict = {}
        self._acache: dict = {}
        self._saved = None             # the caches of the uncleared grid while a plan has cleared tiles
        self.last_via: tuple = ()      # the polyline of the last ``approach``
        self.searches = 0

    def clear_trees(self, eids=(), at=None) -> None:
        """Take the trees ``eids`` (entity ids of the grid) out of the world: they were mined.  ``at`` (x, y): a tree standing there when no id matches."""
        done = False
        for e in eids:
            if int(e) == -1:                    # no id (the default of a job's clearing); also the synthetic id of the tree on tile (0, 0) of a grid without a table: that one goes by ``at``
                continue
            i = self.trees.index_of(e)
            if i is not None and self.trees.standing[i]:
                self._remove_tree(i)
                done = True
        if at is not None and not done:
            i = self.trees.index_near(float(at[0]), float(at[1]), 1e-3)
            if i is not None:
                self._remove_tree(i)

    def _remove_tree(self, i: int) -> None:
        self.trees.standing[i] = False
        k, y, x = self.trees.effects([i], _MOVES)
        np.add.at(self.cnt, (k, y, x), -1)
        self._blk_cache = {}

    def clear(self, tiles, trees=(), at=None) -> None:
        """Tiles whose tree, rock or cliff has been mined or blown away become walkable for the walks that follow (issue 21, T6).  Only tiles that
        were a tree, rock or cliff and carry no own pipe, pole or machine are freed.  ``reset`` undoes it; ``plan_job`` resets after every plan."""
        g = self.grid
        if self._saved is None:
            self._saved = (self._cache, self._acache)
        self._cache, self._acache = {}, {}
        for x, y in tiles:
            x, y = int(x), int(y)
            if 0 <= x < g.W and 0 <= y < g.H and int(g.terrain[y, x]) in (int(Terrain.TREE), int(Terrain.ROCK), int(Terrain.CLIFF)) \
                    and int(g.own[y, x]) not in (int(Own.PIPE), int(Own.PIPE_UG), int(Own.POLE), int(Own.OTHER)):
                self.cost[y, x] = 1.0
                self.tree[y, x] = False
                self.cost_t[y, x] = 1.0
        if trees or at is not None:
            self.clear_trees(trees, at)

    def can_stand(self, x: float, y: float, hw: float) -> bool:
        """Can the character's box (half width ``hw``) stand at (x, y): inside the grid, on walkable tiles, clear of every standing tree?"""
        g = self.grid
        for cx in (x - hw + 1e-7, x + hw - 1e-7):
            for cy in (y - hw + 1e-7, y + hw - 1e-7):
                tx, ty = int(math.floor(cx)), int(math.floor(cy))
                if not (0 <= tx < g.W and 0 <= ty < g.H) or not math.isfinite(self.cost_t[ty, tx]):
                    return False
        return self.trees.box_clear(x, y)

    def solid(self, name: str, x: float, y: float, box: tuple) -> None:
        """An entity of the plan now stands at (x, y) with the collision box ``box`` (x0, y0, x1, y1 about its centre): the walks that follow go round it, never
        through it (it is a tree that cannot be mined).  ``reset`` takes it away again."""
        if self._saved is None:
            self._saved = (self._cache, self._acache)
        self._cache, self._acache = {}, {}
        i = self.trees.add_solid(name, float(x), float(y), box)
        self._cross = np.append(self._cross, math.inf)
        k, yy, xx = self.trees.effects([i], _MOVES)
        np.add.at(self.cnt, (k, yy, xx), 1)
        self._blk_cache = {}

    def reset(self) -> None:
        """Forget every ``clear``: the grid as it was given."""
        if self._saved is not None:
            self.cost[...] = self._cost0
            self.tree[...] = self._tree0
            self.cost_t[...] = self._cost_t0
            self._cache, self._acache = self._saved
            self._saved = None
        if self.trees.n != self.trees.n0:
            self.trees.truncate()
            self._cross = self._cross[:self.trees.n0]
            self.cnt[...] = self._cnt0
            self._blk_cache = {}
        if not np.array_equal(self.trees.standing, self._standing0):
            self.trees.standing[...] = self._standing0
            self.cnt[...] = self._cnt0
            self._blk_cache = {}

    def check_start(self, a: Tile, own_small=None) -> None:
        """Refuse a start the character cannot be at (issue 21, T5): outside the grid, or on blocked ground (a tile edge counts as the walkable
        tile that meets there, as in ``_start_tile``).  A start exactly on the grid's border is accepted: the first walk steps in by the
        character's half width.  ``own_small`` is ``{tile: (x0, y0, x1, y1)}``: the tiles an own entity of one tile (a pole, a chest, an inserter) fills in
        the grid, with the entity's TRUE box.  A start in such a tile is judged by the character's box against that box (touching is fine), not by the whole
        tile: the character really stands beside a pole, in its tile.  It is refused when the boxes overlap."""
        self.own_small = dict(own_small or {})
        g = self.grid
        x, y = float(a[0]), float(a[1])
        if not (math.isfinite(x) and math.isfinite(y)) or x < 0.0 or y < 0.0 or x > g.W or y > g.H:
            raise Unreachable(f"the start {(x, y)} is outside the grid (0..{g.W} by 0..{g.H})")
        hw = float(self.params.char_half_width)
        for tx in range(int(math.floor(x - hw)), int(math.floor(x + hw)) + 1):          # the tiles the character's box touches: an own one-tile entity on any of them
            for ty in range(int(math.floor(y - hw)), int(math.floor(y + hw)) + 1):      # (a chest on the neighbouring tile too) is judged by its true box
                box = self.own_small.get((tx, ty))
                if box is not None and x - hw < box[2] - 1e-7 and x + hw > box[0] + 1e-7 and y - hw < box[3] - 1e-7 and y + hw > box[1] + 1e-7:
                    raise Unreachable(f"the start {(x, y)} is inside the box of an own entity (tile {(tx, ty)}, box {tuple(round(v, 3) for v in box)})")
        ta = self._start_tile(a)
        if ta in self.own_small and not math.isfinite(self.cost[ta[1], ta[0]]):
            return
        if not math.isfinite(self.cost[ta[1], ta[0]]):
            raise Unreachable(f"the start {(x, y)} is on blocked ground (tile {ta}: water, cliff, rock, a foreign structure or one of our own pipes, poles or machines)")

    def _tile(self, p: Tile) -> tuple:
        return (min(max(int(math.floor(p[0] + 1e-9)), 0), self.grid.W - 1), min(max(int(math.floor(p[1] + 1e-9)), 0), self.grid.H - 1))

    def walk(self, a: Tile, b: Tile) -> float:
        ta, tb = self._tile(a), self._tile(b)
        if ta == tb:
            return 0.0
        key = (ta, tb) if ta <= tb else (tb, ta)
        got = self._cache.get(key)
        if got is None:
            got = self._search(key[0], key[1])
            self._cache[key] = got
        if math.isinf(got[0]):
            raise Unreachable(f"no walking path from {ta} to {tb}")
        return got[0]

    def along(self, a: Tile, b: Tile, s: float) -> Tile:
        """The point after ``s`` tiles of the walk from ``a`` to ``b`` ALONG THE PATH that ``walk`` measured (tile coordinates, on the segments between
        the path's tiles, so never on water or rock); ``s`` of the whole length or more is ``b`` itself, ``s`` <= 0 is ``a``."""
        if s <= 0:
            return (float(a[0]), float(a[1]))
        ta, tb = self._tile(a), self._tile(b)
        if ta == tb:
            return (float(b[0]), float(b[1]))
        self.walk(a, b)                       # fills the cache (or raises Unreachable)
        key = (ta, tb) if ta <= tb else (tb, ta)
        path = self._cache[key][1]
        if key[0] != ta:
            path = path[::-1]
        acc = 0.0
        for p, q in zip(path, path[1:]):
            seg = math.hypot(q[0] - p[0], q[1] - p[1])
            if acc + seg >= s - 1e-9:
                f = (s - acc) / seg
                return (p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]))
            acc += seg
        return (float(b[0]), float(b[1]))

    def approach(self, a: Tile, target: Tile, r: float, hw: float = 0.0) -> tuple:
        """``_approach`` (below), then the way round an own entity the start stands beside: a start in the tile of an own pole, chest or inserter (``check_start``:
        the character stands beside its true box) whose first leg would cross that box (enlarged by ``hw``) first walks round it, by the corners of the enlarged box (one or two
        points, the shortest way), a planned part of the polyline that is charged its length."""
        walked, end = self._approach(a, target, r, hw)
        if not self.own_small or not self.last_via or len(self.last_via) < 2:
            return walked, end
        ta = self._start_tile(a)
        box = self.own_small.get(ta)
        if box is None or math.isfinite(float(self.cost[ta[1], ta[0]])):
            return walked, end
        E = (box[0] - hw, box[1] - hw, box[2] + hw, box[3] + hw)
        via = list(self.last_via)
        if not _seg_through(via[0], via[1], E):
            return walked, end
        mid = _round_box(via[0], via[1], E)
        if mid is None:
            raise Unreachable(f"the start {via[0]} is beside an own entity and no way round it to {via[1]} is clear")
        extra = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip([via[0]] + mid, mid + [via[1]])) - math.hypot(via[1][0] - via[0][0], via[1][1] - via[0][1])
        self.last_via = tuple([via[0]] + mid + via[1:])
        self.last_mines = tuple((m[0] + len(mid),) + tuple(m[1:]) for m in self.last_mines)
        return walked + extra, end

    def _approach(self, a: Tile, target: Tile, r: float, hw: float = 0.0) -> tuple:
        """The shortest walk from ``a`` (the real position) that ends within ``r`` of ``target``: ``(tiles walked, end point)``.  The walk goes from the
        real start over tile CENTRES (never over a corner, so never into water) to the walkable goal tile, and stops at the first point of that polyline
        within ``r``, which may be partway along a segment; the last segment ends at the point of the goal tile nearest the target.  The goal is any
        walkable tile with a point within ``r`` of the target (the target itself may be a tree, a rock or a machine: blocked), found by one search with
        the heuristic ``max(0, distance from the tile's box to the target - r)``, so the walk charged is the shortest one that gets within reach, not the
        path to the target less ``r``.  ``hw`` is the character's half width: the walk never ends nearer than ``hw`` to the edge of the tile it
        is in, so the end point is at least ``hw`` from every blocked tile (a tile is a goal only if its part ``hw`` inside reaches within ``r``).
        Raises ``Unreachable``."""
        ta = self._start_tile(a)
        tx, ty, r, hw = float(target[0]), float(target[1]), float(r), float(hw)
        self.last_mines = ()
        if self.trees.n and self._trees_near(ta, tx, ty, r):
            return self._approach_trees(a, ta, tx, ty, r, hw)
        key = (ta, (tx, ty), r, hw)
        path = self._acache.get(key, 0)
        if path == 0:
            path = self._approach_search(ta, tx, ty, r, hw)
            self._acache[key] = path
        if path is None:
            raise Unreachable(f"no walkable tile within {r} of {(tx, ty)} is reachable from {ta}")
        gx, gy = path[-1]
        end = (min(max(tx, gx + hw), gx + 1.0 - hw), min(max(ty, gy + hw), gy + 1.0 - hw))   # the point of the goal tile, hw inside, nearest the target
        pts = [(float(a[0]), float(a[1]))]
        s0 = (min(max(pts[0][0], ta[0] + hw), ta[0] + 1.0 - hw), min(max(pts[0][1], ta[1] + hw), ta[1] + 1.0 - hw))
        clamped = s0 != pts[0] and ta not in self.own_small     # a start in the tile of an own pole is beside it: stepping to the middle of that tile would be into it
        if clamped:                  # the start is nearer the edge of its tile than the character's width: first step in to ``hw`` from the edge
            pts.append(s0)
        pts += [(x + 0.5, y + 0.5) for x, y in path[1:-1]]
        pts.append(end)
        if self.trees.n and any(self.trees.hits(p, q) for p, q in zip(pts, pts[1:])):
            return self._approach_trees(a, ta, tx, ty, r, hw)       # the window grew onto a standing tree or a placed solid (issue 42, P1): the tree-aware search decides
        walked = 0.0
        for i, (p, q) in enumerate(zip(pts, pts[1:])):
            seg = math.hypot(q[0] - p[0], q[1] - p[1])
            if i == 0 and clamped:   # never stop on that first step (its points can be nearer the edge than the character's width) unless its end is within reach
                t = 1.0 if math.hypot(q[0] - tx, q[1] - ty) <= r else None
            else:
                t = self._first_standable(p, q, (tx, ty), r)
            if t is not None:
                e = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                self.last_via = tuple(pts[:i + 1]) + (e,)
                return walked + t * seg, e
            walked += seg
        self.last_via = tuple(pts)
        return walked, pts[-1]

    # ------------------------------------------------------------------ trees as boxes (issue 21, T7)
    def _trees_near(self, ta: tuple, tx: float, ty: float, r: float) -> bool:
        """Does a standing tree block anything in the window the search starts with?  (When none does the old tile search is the whole story.)"""
        g = self.grid
        x0, x1 = max(0, min(ta[0], int(math.floor(tx - r))) - self.margin), min(g.W - 1, max(ta[0], int(math.floor(tx + r))) + self.margin)
        y0, y1 = max(0, min(ta[1], int(math.floor(ty - r))) - self.margin), min(g.H - 1, max(ta[1], int(math.floor(ty + r))) + self.margin)
        return bool(self.cnt[:, y0:y1 + 1, x0:x1 + 1].any())

    def _blockers(self, p: Tile, q: Tile) -> tuple:
        return tuple(self.trees.hits(p, q))

    def _mblk(self, x: int, y: int, k: int) -> tuple:
        """The standing trees that block the move k from tile (x, y) (a cache over ``cnt``)."""
        key = (x, y, k)
        got = self._blk_cache.get(key)
        if got is None:
            dx, dy, _ = _MOVES[k]
            got = self._blockers((x + 0.5, y + 0.5), (x + dx + 0.5, y + dy + 0.5))
            self._blk_cache[key] = got
        return got

    def _xcost(self, blk: tuple, prev: tuple) -> float:
        return float(sum(self._cross[i] for i in blk if i not in prev))

    def _approach_trees(self, a: Tile, ta: tuple, tx: float, ty: float, r: float, hw: float) -> tuple:
        """``approach`` with the trees as boxes: the shortest way, over tile centres, that never crosses a standing tree unless it mines it first (a mine
        step charged as the walking of the same number of ticks), ending within ``r`` of the target.  Sets ``last_via`` and ``last_mines``."""
        T = self.trees
        p0 = (float(a[0]), float(a[1]))
        s0 = (min(max(p0[0], ta[0] + hw), ta[0] + 1.0 - hw), min(max(p0[1], ta[1] + hw), ta[1] + 1.0 - hw))
        S = [p0] if s0 == p0 or ta in self.own_small else [p0, s0]     # a start beside an own pole in its tile does not step to the middle of that tile (`approach`)
        pre_blk = self._blockers(p0, s0) if len(S) == 2 else ()
        pre_cost = (math.hypot(s0[0] - p0[0], s0[1] - p0[1]) + self._xcost(pre_blk, ())) if len(S) == 2 else 0.0
        g = self.grid
        margin = self.margin
        lo_x, hi_x = min(ta[0], int(math.floor(tx - r))), max(ta[0], int(math.floor(tx + r)))
        lo_y, hi_y = min(ta[1], int(math.floor(ty - r))), max(ta[1], int(math.floor(ty + r)))
        while True:
            x0, x1 = max(0, lo_x - margin), min(g.W - 1, hi_x + margin)
            y0, y1 = max(0, lo_y - margin), min(g.H - 1, hi_y + margin)
            full = x0 == 0 and y0 == 0 and x1 == g.W - 1 and y1 == g.H - 1
            res = self._astar_trees(S[-1], pre_cost, pre_blk, ta, tx, ty, r, hw, x0, y0, x1, y1)
            if full:
                break
            if res is not None and res[0] <= self._ring_bound_circle(ta, tx, ty, r, x0, y0, x1, y1) + 1e-9:
                break
            margin *= 2
        if res is None:
            raise Unreachable(f"no walkable tile within {r} of {(tx, ty)} is reachable from {ta}")
        res = self._refine(res, S, pre_cost, pre_blk, ta, tx, ty, r, hw, x0, y0, x1, y1)
        _, nodes, e = res
        pts = list(S) + [(x + 0.5, y + 0.5) for x, y in nodes] + [e]
        return self._polyline(pts, tx, ty, r, clamped=len(S) == 2)

    def _path_cost(self, res: tuple, S: list, pre_cost: float, pre_blk: tuple) -> tuple:
        """The true cost of the way ``res`` = (cost, tile path, end point) of ``_astar_trees``: its length plus the mining of every tree it passes through,
        each tree once however often the path meets it (the search charges a tree again when the move before did not pass it).  -> (cost, set of trees)."""
        _, nodes, e = res
        pts = [(x + 0.5, y + 0.5) for x, y in nodes]
        length = pre_cost - sum(self._cross[i] for i in pre_blk)
        crossed = set(pre_blk)
        prev = S[-1]
        for p in pts + [e]:
            length += math.hypot(p[0] - prev[0], p[1] - prev[1])
            crossed.update(self._blockers(prev, p))
            prev = p
        return length + sum(self._cross[i] for i in crossed), crossed

    def _refine(self, res: tuple, S: list, pre_cost: float, pre_blk: tuple, ta: tuple, tx: float, ty: float, r: float, hw: float,
                x0: int, y0: int, x1: int, y1: int) -> tuple:
        """The search charges a tree once per run of moves, so a way that meets the same tree twice pays for it twice.  Search again with the trees the best
        way mines free of charge, keep a cheaper true cost, repeat until none is cheaper (exact on every small grid the brute force in the tests tries)."""
        best, trees = self._path_cost(res, S, pre_cost, pre_blk)
        for _ in range(4):
            if len(trees) < 1:
                break
            saved = {i: self._cross[i] for i in trees}
            for i in trees:
                self._cross[i] = 0.0
            try:
                alt = self._astar_trees(S[-1], pre_cost, pre_blk, ta, tx, ty, r, hw, x0, y0, x1, y1)
            finally:
                for i, v in saved.items():
                    self._cross[i] = v
            if alt is None:
                break
            c, more = self._path_cost(alt, S, pre_cost, pre_blk)
            if c < best - 1e-9:
                res, best, trees = (c, alt[1], alt[2]), c, trees | more
                continue
            break
        return res

    def _polyline(self, pts: list, tx: float, ty: float, r: float, clamped: bool = False) -> tuple:
        """Walk the polyline ``pts``: stop at the first point within ``r`` of the target, and before every segment that crosses a standing tree mine the
        tree from the first point of the segment that is within its reach.  Sets ``last_via`` and ``last_mines``; returns (tiles walked, end point)."""
        T, P = self.trees, self.params
        via = [pts[0]]
        mines: list = []
        cleared: set = set()
        walked = 0.0
        cur = pts[0]
        margin = float(P.reach_margin)
        for qi, q in enumerate(pts[1:]):
            if math.hypot(q[0] - cur[0], q[1] - cur[1]) < 1e-12:
                continue
            while True:
                blk = [i for i in T.hits(cur, q) if i not in cleared and T.standing[i]]
                if qi == 0 and clamped:      # the first step in from a tile edge (its points can be nearer the edge than the character's width): stop only at its end, within reach (issue 42, P3)
                    t_stop = 1.0 if math.hypot(q[0] - tx, q[1] - ty) <= r else None
                else:
                    t_stop = _first_within(cur, q, (tx, ty), r)
                t_blk = T._t_enter(cur, q, *(float(v[0]) for v in T.expanded([blk[0]]))) if blk else math.inf
                seg = math.hypot(q[0] - cur[0], q[1] - cur[1])
                if t_stop is not None and t_stop <= t_blk + 1e-12:
                    e = (cur[0] + t_stop * (q[0] - cur[0]), cur[1] + t_stop * (q[1] - cur[1]))
                    if t_stop * seg > 1e-12:
                        via.append(e)
                        walked += t_stop * seg
                    self.last_via, self.last_mines = tuple(via), tuple(mines)
                    return walked, via[-1]
                if not blk:
                    via.append(q)
                    walked += seg
                    cur = q
                    break
                i = blk[0]
                name = T.name[i]
                if name not in P.clear_info:
                    raise Unreachable(f"a tree ({name}) stands in the way and the planner has no mining time for it")
                reach = P.clear_info[name][2] - margin
                c = T.centre(i)
                iv = _within_interval(cur, q, c, reach)
                if iv is None:
                    raise Unreachable(f"the tree {name} at {c} blocks the way and no point of the way is within {reach:.2f} of it")
                tm = iv[0]
                if tm > 1e-12:
                    m = (cur[0] + tm * (q[0] - cur[0]), cur[1] + tm * (q[1] - cur[1]))
                    via.append(m)
                    walked += tm * seg
                    cur = m
                mines.append((len(via) - 1, int(T.eid[i]), name, c))
                cleared.add(i)
        self.last_via, self.last_mines = tuple(via), tuple(mines)
        return walked, via[-1]

    def _astar_trees(self, base: Tile, pre_cost: float, pre_blk: tuple, ta: tuple, tx: float, ty: float, r: float, hw: float,
                     x0: int, y0: int, x1: int, y1: int):
        """A* over tile centres in the window with trees as boxes.  A move costs its length plus the mining of every standing tree it passes through that
        the move before did not already pass through.  The goal is an end point (a point hw inside a walkable tile within ``r`` of the target) that a
        segment from the last centre (or from ``base``) reaches, charged the same way.  -> (cost, tile path, end point) or None."""
        self.searches += 1
        T, g = self.trees, self.grid
        w, h = x1 - x0 + 1, y1 - y0 + 1
        sub = self.cost_t[y0:y1 + 1, x0:x1 + 1].tolist()
        inf = math.inf
        cnt = [self.cnt[k, y0:y1 + 1, x0:x1 + 1].tolist() for k in range(len(_MOVES))]
        best = [inf] * (w * h)
        geo = [0.0] * (w * h)
        par = [-1] * (w * h)
        pbl: list = [()] * (w * h)
        cx, cy = tx - x0, ty - y0

        def hfun(x, y):
            return max(0.0, math.hypot(max(x - cx, 0.0, cx - x - 1.0), max(y - cy, 0.0, cy - y - 1.0)) - r)

        def finish(pc: Tile, tile: tuple, gc: float, prev: tuple):
            """The cheapest end point reached from the point ``pc`` standing in or beside ``tile``: (total cost, point) or None."""
            cands = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    gx, gy = tile[0] + dx, tile[1] + dy
                    if not (0 <= gx < g.W and 0 <= gy < g.H) or not math.isfinite(self.cost_t[gy, gx]):
                        continue
                    if dx and dy and not (math.isfinite(self.cost_t[tile[1], gx]) and math.isfinite(self.cost_t[gy, tile[0]])):
                        continue           # no corner cutting: both tiles beside the diagonal step must be walkable
                    pts = [(min(max(tx, gx + hw), gx + 1.0 - hw), min(max(ty, gy + hw), gy + 1.0 - hw))]
                    pts += [(gx + fx, gy + fy) for fx in (hw, 0.5, 1.0 - hw) for fy in (hw, 0.5, 1.0 - hw)]
                    for e in pts:
                        if math.hypot(e[0] - tx, e[1] - ty) <= r - _GOAL_SLACK:
                            cands.append((math.hypot(e[0] - pc[0], e[1] - pc[1]), e))
            if not cands:
                return None
            cands.sort()
            bestc = None
            for d, e in cands[:8]:
                tot = gc + d + self._xcost(self._blockers(pc, e), prev)
                if bestc is None or tot < bestc[0]:
                    bestc = (tot, e)
            return bestc

        heap: list = []

        def push_goal(pc, tile, gc, prev, node):
            fin = finish(pc, tile, gc, prev)
            if fin is not None and math.isfinite(fin[0]):
                heapq.heappush(heap, (fin[0], 0, fin[0], node[0], node[1], fin[1][0], fin[1][1]))

        # the first nodes: the centres of the start tile and its walkable neighbours that the real position can step to
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = ta[0] + dx, ta[1] + dy
                if not (x0 <= nx <= x1 and y0 <= ny <= y1):
                    continue
                if (dx or dy) and (not math.isfinite(self.cost_t[ny, nx]) or (dx and dy and (not math.isfinite(self.cost_t[ta[1], nx]) or not math.isfinite(self.cost_t[ny, ta[0]])))):
                    continue
                c = (nx + 0.5, ny + 0.5)
                blk = self._blockers(base, c)
                cost = pre_cost + math.hypot(c[0] - base[0], c[1] - base[1]) + self._xcost(blk, pre_blk)
                i = (ny - y0) * w + (nx - x0)
                if cost < best[i]:
                    best[i], geo[i], par[i], pbl[i] = cost, 0.0, -1, blk
                    heapq.heappush(heap, (cost + hfun(nx - x0, ny - y0), 1, cost, nx - x0, ny - y0, 0.0, 0.0))
        push_goal(base, ta, pre_cost, pre_blk, (-1, -1))
        while heap:
            f, kind, gc, x, y, ex, ey = heapq.heappop(heap)
            if kind == 0:
                path, i = [], (y * w + x) if x >= 0 else -1
                while i >= 0:
                    path.append((x0 + i % w, y0 + i // w))
                    i = par[i]
                return gc, path[::-1], (ex, ey)
            idx = y * w + x
            if gc > best[idx] + 1e-12:
                continue
            gx, gy = x0 + x, y0 + y
            if math.hypot(gx + 0.5 - tx, gy + 0.5 - ty) <= r + 2.0:
                push_goal((gx + 0.5, gy + 0.5), (gx, gy), gc, pbl[idx], (x, y))
            for k, (dx, dy, ln) in enumerate(_MOVES):
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                if sub[ny][nx] == inf:
                    continue
                if dx and dy and (sub[y][nx] == inf or sub[ny][x] == inf):
                    continue
                if cnt[k][y][x]:
                    blk = self._mblk(gx, gy, k)
                    extra = self._xcost(blk, pbl[idx])
                    if extra == inf:
                        continue
                else:
                    blk, extra = (), 0.0
                g2 = gc + ln + extra
                ni = ny * w + nx
                if g2 < best[ni] - 1e-12:
                    best[ni] = g2
                    par[ni] = idx
                    pbl[ni] = blk
                    heapq.heappush(heap, (g2 + hfun(nx, ny), 1, g2, nx, ny, 0.0, 0.0))
        return None

    def _first_standable(self, p: Tile, q: Tile, centre: Tile, r: float) -> Optional[float]:
        """The first parameter t of the segment p to q at which the character is within ``r`` of ``centre`` AND stands on a tile that is not a tree
        (issue 21, T7: the path may cross a tree tile at a weight, the builder stops beside it), or None."""
        iv = _within_interval(p, q, centre, r)
        if iv is None:
            return None
        lo, hi = iv
        g = self.grid

        def stand(t: float) -> bool:
            x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
            ix, iy = int(math.floor(x)), int(math.floor(y))
            return not (0 <= ix < g.W and 0 <= iy < g.H and self.tree[iy, ix])
        cuts = {lo, hi}
        for a0, da in ((p[0], q[0] - p[0]), (p[1], q[1] - p[1])):      # where the segment leaves one tile for the next
            if da != 0.0:
                for k in range(int(math.floor(min(a0, a0 + da))) + 1, int(math.floor(max(a0, a0 + da))) + 1):
                    t = (k - a0) / da
                    if lo < t < hi:
                        cuts.add(t)
        ts = sorted(cuts)
        if len(ts) == 1:
            return lo if stand(lo) else None
        for t0, t1 in zip(ts, ts[1:]):
            if stand((t0 + t1) / 2.0):
                return min(t0 if t0 <= lo else t0 + 1e-6, hi)
        return None

    def _start_tile(self, a: Tile) -> tuple:
        """The tile a walk starts in.  ``_tile`` floors, so a start ON a tile edge (a whole-number coordinate: homes and stores are such points) belongs to
        the tile on its upper side even when that tile is water and the lower one is land.  When the floored tile is blocked and a coordinate is whole,
        use the walkable tile on the other side of that edge (the up to four tiles that meet there, in the order x - 1 then x, y - 1 then y, the floored
        one last); with none walkable raise ``Unreachable``.  A blocked start tile with no whole coordinate is kept (the start tile is always allowed)."""
        ta = self._tile(a)
        if math.isfinite(self.cost[ta[1], ta[0]]):
            return ta
        xs = [ta[0] - 1, ta[0]] if abs(a[0] - round(a[0])) < 1e-9 and ta[0] > 0 else [ta[0]]
        ys = [ta[1] - 1, ta[1]] if abs(a[1] - round(a[1])) < 1e-9 and ta[1] > 0 else [ta[1]]
        if len(xs) == 1 and len(ys) == 1:
            return ta
        for y in ys:
            for x in xs:
                if math.isfinite(self.cost[y, x]):
                    return (x, y)
        raise Unreachable(f"the start {tuple(a)} is on an edge where every tile that meets is blocked")

    def _approach_search(self, ta: tuple, tx: float, ty: float, r: float, hw: float = 0.0):
        g = self.grid
        margin = self.margin
        lo_x, hi_x = min(ta[0], int(math.floor(tx - r))), max(ta[0], int(math.floor(tx + r)))
        lo_y, hi_y = min(ta[1], int(math.floor(ty - r))), max(ta[1], int(math.floor(ty + r)))
        while True:
            x0, x1 = max(0, lo_x - margin), min(g.W - 1, hi_x + margin)
            y0, y1 = max(0, lo_y - margin), min(g.H - 1, hi_y + margin)
            full = x0 == 0 and y0 == 0 and x1 == g.W - 1 and y1 == g.H - 1
            cost, _, path = self._astar(ta, ta, x0, y0, x1, y1, circle=(tx, ty, r, hw))
            if full:
                return path
            if path is not None and cost <= self._ring_bound_circle(ta, tx, ty, r, x0, y0, x1, y1) + 1e-9:
                return path
            margin *= 2

    def _ring_bound_circle(self, a, tx, ty, r, x0, y0, x1, y1) -> float:
        """The cheapest conceivable path to the goal circle that leaves the window: octile(a, p) + (centre of p to the target - r), over the ring tiles p."""
        g = self.grid
        xs = np.arange(max(x0 - 1, 0), min(x1 + 1, g.W - 1) + 1)
        ys = np.arange(max(y0 - 1, 0), min(y1 + 1, g.H - 1) + 1)
        pts = []
        if y0 > 0:
            pts.append((xs, np.full_like(xs, y0 - 1)))
        if y1 < g.H - 1:
            pts.append((xs, np.full_like(xs, y1 + 1)))
        if x0 > 0:
            pts.append((np.full_like(ys, x0 - 1), ys))
        if x1 < g.W - 1:
            pts.append((np.full_like(ys, x1 + 1), ys))
        if not pts:
            return math.inf
        px = np.concatenate([p[0] for p in pts]).astype(float)
        py = np.concatenate([p[1] for p in pts]).astype(float)
        dx, dy = np.abs(px - a[0]), np.abs(py - a[1])
        octile = np.maximum(dx, dy) + (_SQ2 - 1.0) * np.minimum(dx, dy)
        rest = np.maximum(0.0, np.hypot(np.maximum(np.maximum(px - tx, 0.0), tx - px - 1.0), np.maximum(np.maximum(py - ty, 0.0), ty - py - 1.0)) - r)
        return float((octile + rest).min())

    def _search(self, a: tuple, b: tuple) -> tuple:
        g = self.grid
        margin = self.margin
        while True:
            x0, x1 = max(0, min(a[0], b[0]) - margin), min(g.W - 1, max(a[0], b[0]) + margin)
            y0, y1 = max(0, min(a[1], b[1]) - margin), min(g.H - 1, max(a[1], b[1]) + margin)
            full = x0 == 0 and y0 == 0 and x1 == g.W - 1 and y1 == g.H - 1
            cost, geo, path = self._astar(a, b, x0, y0, x1, y1)
            if full:
                return geo, path
            # a path inside the window is final only if no path through the ring just outside it can be cheaper: the cheapest possible one is
            # octile(a, p) + octile(p, b) (every tile costs at least 1), minimised over the ring
            if cost <= self._ring_bound(a, b, x0, y0, x1, y1) + 1e-9:
                return geo, path
            margin *= 2

    def _ring_bound(self, a, b, x0, y0, x1, y1) -> float:
        g = self.grid
        xs = np.arange(max(x0 - 1, 0), min(x1 + 1, g.W - 1) + 1)
        ys = np.arange(max(y0 - 1, 0), min(y1 + 1, g.H - 1) + 1)
        pts = []
        if y0 > 0:
            pts.append((xs, np.full_like(xs, y0 - 1)))
        if y1 < g.H - 1:
            pts.append((xs, np.full_like(xs, y1 + 1)))
        if x0 > 0:
            pts.append((np.full_like(ys, x0 - 1), ys))
        if x1 < g.W - 1:
            pts.append((np.full_like(ys, x1 + 1), ys))
        if not pts:
            return math.inf
        px = np.concatenate([p[0] for p in pts]).astype(float)
        py = np.concatenate([p[1] for p in pts]).astype(float)

        def octile(qx, qy, tx, ty):
            dx, dy = np.abs(px - qx), np.abs(py - qy)
            return np.maximum(dx, dy) + (_SQ2 - 1.0) * np.minimum(dx, dy)
        return float((octile(a[0], a[1], 0, 0) + octile(b[0], b[1], 0, 0)).min())

    def _astar(self, a, b, x0, y0, x1, y1, circle=None) -> tuple:
        self.searches += 1
        w, h = x1 - x0 + 1, y1 - y0 + 1
        sub = self.cost[y0:y1 + 1, x0:x1 + 1].tolist()
        trees = self.tree[y0:y1 + 1, x0:x1 + 1].tolist() if circle is not None else None
        inf = math.inf
        start, goal = (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0)
        best = [inf] * (w * h)       # penalised cost
        geo = [0.0] * (w * h)        # geometric length along the best path
        par = [-1] * (w * h)         # the tile before it on the best path
        si = start[1] * w + start[0]
        best[si] = 0.0

        if circle is None:
            def hfun(x, y):
                dx, dy = abs(x - goal[0]), abs(y - goal[1])
                return (dx + dy) + (_SQ2 - 2.0) * min(dx, dy)

            def is_goal(x, y):
                return (x, y) == goal
        else:      # goal: any tile with a point within r of the target (the start tile too, whatever it is)
            cx, cy, cr, chw = circle[0] - x0, circle[1] - y0, circle[2], circle[3]

            def hfun(x, y):
                return max(0.0, math.hypot(max(x - cx, 0.0, cx - x - 1.0), max(y - cy, 0.0, cy - y - 1.0)) - cr)

            def is_goal(x, y):      # the tile less the character's half width on every side must reach within r; and the character can stand there
                return not trees[y][x] and math.hypot(max(x + chw - cx, 0.0, cx - (x + 1.0 - chw)), max(y + chw - cy, 0.0, cy - (y + 1.0 - chw))) <= cr - _GOAL_SLACK
        heap = [(hfun(*start), 0.0, start[0], start[1])]
        while heap:
            f, gc, x, y = heapq.heappop(heap)
            if is_goal(x, y):
                path, i = [], y * w + x
                while i >= 0:
                    path.append((x0 + i % w, y0 + i // w))
                    i = par[i]
                return gc, geo[y * w + x], path[::-1]
            if gc > best[y * w + x] + 1e-12:
                continue
            for dx, dy, ln in _MOVES:
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                c = sub[ny][nx]
                if c == inf and (circle is not None or (nx, ny) != goal):
                    continue
                if dx and dy and (sub[y][nx] == inf or sub[ny][x] == inf):
                    continue
                g2 = gc + ln * (1.0 if c == inf else c)
                ni = ny * w + nx
                if g2 < best[ni] - 1e-12:
                    best[ni] = g2
                    geo[ni] = geo[y * w + x] + ln
                    par[ni] = y * w + x
                    heapq.heappush(heap, (g2 + hfun(nx, ny), g2, nx, ny))
        return inf, inf, None


# ---------------------------------------------------------------------------------------------------------------- the timeline
def mine_key(eid, x, y) -> tuple:
    """What identifies a mined tree or rock inside one plan: its entity id (two stacked trees share a position, not an id), the rounded position only when there is no id."""
    e = int(eid) if eid is not None else -1
    return ("id", e) if e not in (-1, 0) else ("at", round(float(x), 6), round(float(y), 6))


class Timeline:
    """The builder's one timeline plus the hand-craft queue.  ``walk_to`` stops at ``reach`` from the target (straight line: a target within reach
    needs no walk) and puts the character where the walk ends ALONG THE PATH the metric measured (``metric.along``; a metric with no grid runs it
    along the straight line).  ``craft`` queues
    a hand craft at the builder's present tick; the queue is serial, runs beside everything else, and ``wait_until`` makes the builder wait for it."""

    def __init__(self, params: Params, metric, pos: Tile, *, trip: int = 0):
        self.params, self.metric = params, metric
        self.pos = (float(pos[0]), float(pos[1]))
        self.t = 0
        self.craft_free = 0
        self.steps: list = []
        self.trip = trip
        self.mined: set = set()        # the key (``mine_key``: the entity id, else the position) of every tree or rock this plan has mined, walk or clearing, in any stop: nothing is mined twice (issue 42, P2)

    def add(self, kind: str, ticks: int, **kw) -> Step:
        s = Step(kind=kind, ticks=int(ticks), t0=self.t, at=self.pos, trip=self.trip, **kw)
        self.steps.append(s)
        self.t += int(ticks)
        return s

    def walk_to(self, target: Tile, reach: Optional[float] = None, note: str = "") -> int:
        """Walk until the builder stands within ``reach`` of ``target`` (a point; the distance is to the entity's centre, **[measured]**), and no further.
        A metric with ``approach`` (the grid) does the whole job: the shortest walk over tile centres that ends within ``reach`` less
        ``Params.reach_margin``, from the real position, on walkable ground.  Any other metric: ``length - reach`` of its own length, along its
        ``along`` (the straight line when it has none).  ``reach`` None is the builder's own reach (``Params.build_reach``); 0 means walk onto
        the point, which a grid walk cannot do (the target is usually a blocked tile): that is a ``ValueError`` there, not an ``Unreachable``."""
        if reach is None:
            reach = self.params.build_reach
        tx, ty = float(target[0]), float(target[1])
        d = math.hypot(tx - self.pos[0], ty - self.pos[1])
        if d <= reach + 1e-9:
            return 0
        approach = getattr(self.metric, "approach", None)
        if approach is not None:
            if reach <= 0.0:
                raise ValueError("walk_to on a grid needs a positive reach (the target tile is blocked or occupied); pass the reach of the work, or leave it out for the build reach")
            m0 = self.params.reach_margin
            tried = [m0] + [v for v in self.params.reach_margin_fallback if v < m0]
            for k, m in enumerate(tried):
                try:
                    walk, new = approach(self.pos, (tx, ty), reach - m if reach > 2 * m else reach, self.params.char_half_width)
                    break
                except Unreachable:      # no stand within the reach less this margin: the next smaller one (the margin is a preference, the reach is the rule)
                    if k == len(tried) - 1:
                        raise
            new = (float(new[0]), float(new[1]))
            via = tuple((float(x), float(y)) for x, y in self.metric.last_via)
            if walk <= 1e-9:
                return 0
        else:
            via = ()
            length = self.metric.walk(self.pos, (tx, ty))
            walk = max(0.0, max(length, d) - reach)     # never less than the straight line to the edge of the reach (a ratio below 1 is a measurement spread)
            if walk <= 1e-9:
                return 0
            along = getattr(self.metric, "along", None)
            if along is not None:      # the point on the path that was measured (a path that detours must not be cut across water or rock)
                new = along(self.pos, (tx, ty), walk)
                new = (float(new[0]), float(new[1]))
            else:                      # a metric that only measures: the straight line by the fraction walked
                frac = min(1.0, walk / max(length, d)) if max(length, d) > 0 else 1.0
                new = (self.pos[0] + frac * (tx - self.pos[0]), self.pos[1] + frac * (ty - self.pos[1]))
        mines = tuple(getattr(self.metric, "last_mines", ()) or ()) if approach is not None else ()
        if not mines:
            ticks = walk_ticks(walk, self.params)
            self.add("walk", ticks, to=new, tiles=walk, note=note, target=(tx, ty), reach=float(reach), via=via)
            self.pos = new
            return ticks
        return self._walk_and_mine(via, mines, new, (tx, ty), float(reach), note)

    def _walk_and_mine(self, via: tuple, mines: tuple, new: Tile, target: Tile, reach: float, note: str) -> int:
        """The walk of ``via`` with the trees it has to take out of its way mined where the walk meets them (the grid metric's ``last_mines``)."""
        t0 = self.t
        start = 0
        for vi, eid, name, centre in mines:
            leg = via[start:vi + 1]
            if len(leg) >= 2:
                length = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(leg, leg[1:]))
                self.add("walk", walk_ticks(length, self.params), to=leg[-1], tiles=length, note=note, target=target, reach=reach, via=tuple(leg))
                self.pos = (float(leg[-1][0]), float(leg[-1][1]))
            ticks, yields, rch = self.params.clear_info[name]
            self.add("mine", ticks, to=(float(centre[0]), float(centre[1])), entity=name, count=1, gain=yields, reach=rch, note="a tree in the way")
            self.metric.clear_trees((eid,), at=centre)
            self.mined.add(mine_key(eid, centre[0], centre[1]))
            start = vi
        leg = via[start:]
        if len(leg) >= 2:
            length = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(leg, leg[1:]))
            self.add("walk", walk_ticks(length, self.params), to=new, tiles=length, note=note, target=target, reach=reach, via=tuple(leg))
            self.pos = new
        return self.t - t0

    def wait_until(self, tick: int) -> int:
        if tick > self.t:
            n = tick - self.t
            self.add("wait", n, note="hand craft")
            return n
        return 0

    def craft(self, item: str, seconds: float, consume: tuple, gain: tuple) -> int:
        """Queue one hand-craft entry now.  Returns the tick its products are ready."""
        ticks = craft_ticks(seconds, self.params)
        start = max(self.t, self.craft_free)
        s = Step(kind="craft", ticks=ticks, t0=start, track="hand", at=self.pos, item=item, consume=tuple(consume), gain=tuple(gain),
                 queued=self.t, trip=self.trip)
        self.steps.append(s)
        self.craft_free = start + ticks
        return self.craft_free