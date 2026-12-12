"""The CONNECT solver: long-distance connections between placed cells (docs/SCRIPTED_EXECUTOR.md section 8.2 slice R, docs/SOLVER_CONNECT.md).

INTERFACE (fixed by the first commit of slice R; what the executor slices, the mask and the simulator slice build on).

    kit   = ConnectKit.load()                                  # the cell kit plus belt flow; ConnectKit.from_raw(raw) in tests
    world = ConnectWorld.from_layout(layout, kit)              # the grid with the cells stamped, the cells' plans, the runs built so far
    plan  = plan_connect(world, "iron-plate", stock=stock)     # one ConnectPlan, or raises NoConnect (a NoRoute, so one except serves the router)
    errs  = validate_connect(world, plan)                      # an independent check, [] means valid
    world = apply_connect(world, plan)                         # the world after the plan is built (the next CONNECT sees it)
    m     = connect_masks(world, spec.connect_items)           # ConnectMasks: ok [C] bool and need [C] float for the codec's raw.connect_ok / connect_need

* ``target``: one of the spec's ``connect_items``.  A solid item: a belt run from the output slot of a producer cell to the input (or fuel) slot of a
  consumer cell, or a merge of the producer's run into an existing belt of the same item.  ``"power"``: pole lines from the powered network to the
  cells that have an electric entity no powered pole supplies.  A fluid: refused with code ``unsupported`` unless a fluid solver is passed
  (``fluid_solver(world, target, stock) -> ConnectPlan``; slice Q's; fluids.py has merged but its FluidPlan is not yet adapted to cell ports).
* ``ConnectPlan``: what is removed (``removed``: the depot chests at the two ports, a REMOVE-like step that the executor performs first), what is
  placed (``pieces`` in building order, arena encoding through ``placements``), the bill (``bill``: pieces of the mover and of the underground, cliff
  explosives), what goes back to the inventory (``returned``), clearings, the number of mover pieces (``mover_count``, which is ``connect_need``), and the
  throughput numbers (``capacity``, ``carried``, ``fraction``).
* ``NoConnect`` codes: ``unsupported`` (a fluid, an unknown target), ``no_target`` (no cell consumes it, or nothing needs power), ``fed`` (every
  consumer is fully fed, every cell is powered), ``no_source`` (no producer slot is free, no powered pole exists), ``mixed_slot`` (the only slots
  serve several items: one belt carries one item), ``mixed_items`` (a join onto a belt of another item), and the router's ``blocked_endpoint``,
  ``no_path``, ``stock`` (``needs`` is the item -> count the run consumes, so the executor knows what to craft), ``conflict`` and ``search_cap`` (the plan's router work budget ran out:
no verdict).

Pure Python on ``WorldGrid``; nothing here reads, starts or needs the game.  Every number comes from the prototypes (``GameData``, the router's
movers, the cell kit's inserter reader) or from ``solvers/data/connect.json`` (with its source).  What is **[designed]** is named in
docs/SOLVER_CONNECT.md.  Not covered: splitters, lane logic, balancing, a belt of two items, fluids.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .. import paths
from .cells import CellKit, CellPlan, PortSlot
from .costs import INF, Mover, Stock
from .grid import DIRV, Own, Terrain, WorldGrid
from .router import Clearing, NoRoute, Piece, Route, default_search_cap, fair_first_share, fair_later_set, find_pole_line, find_route, validate_route

Tile = tuple  # (x, y) in grid coordinates
DATA_DIR = Path(__file__).with_name("data")
POWER = "power"  # the last CONNECT target (spec.POWER_TARGET; a test keeps the two equal)
_EPS = 1e-9


class NoConnect(NoRoute):
    """No connection.  See the module docstring for the codes.  A ``NoRoute``, so that one ``except`` serves the router, the cells and this solver."""


# ------------------------------------------------------------------------------------------------------------ data
class ConnectKit:
    """The cell kit (``CellKit``: ``GameData``, the cell prototypes, rates, the cost model) plus what a run needs: the belt and pole movers and the
    belt's throughput from the belt prototype's speed.  ``lanes`` is how many lanes of a belt the solver counts on (must be 1: no lane logic, see docs/SOLVER_CONNECT.md section 11)."""

    _cache: dict = {}

    def __init__(self, cells: CellKit, belt_speed: float, flow: Mapping, *, belt: str = "transport-belt", pole: str = "small-electric-pole", lanes: int = 1):
        if lanes != 1:
            raise ValueError("lanes must be 1: lane logic is not modelled, and the reviewer's probe (Factorio 2.1.25) put an inserter-loaded belt and a side-load from the far side on the SAME lane, so a two-lane count would over-promise (docs/SOLVER_CONNECT.md section 11)")
        self.cells, self.gd, self.costs = cells, cells.gd, cells.costs
        self.belt, self.pole, self.lanes = belt, pole, lanes
        self.belt_mover = Mover.belt(self.gd, belt)
        self.pole_mover = Mover.pole(self.gd, pole)
        self.belt_speed = float(belt_speed)
        self.flow = dict(flow)
        self.lane_rate = self.belt_speed * 60.0 * float(flow["belt"]["items_per_lane_per_tile"]["value"])

    @property
    def capacity(self) -> float:
        """Items per second one belt run is counted to carry: the belt prototype's speed x 60 x the lane density x ``lanes``."""
        return self.lane_rate * self.lanes

    @classmethod
    def from_raw(cls, raw: dict, *, lanes: int = 1, belt: str = "transport-belt", pole: str = "small-electric-pole", **cost_kw) -> "ConnectKit":
        """From the raw prototype dict (the same one ``GameData`` reads); the belt's ``speed`` must be in it."""
        proto = (raw.get("transport-belt") or {}).get(belt)
        if proto is None or "speed" not in proto:
            raise ValueError(f"the data holds no transport belt {belt!r} with a speed")
        flow = json.loads((DATA_DIR / "connect.json").read_text(encoding="utf-8"))
        return cls(CellKit.from_raw(raw, **cost_kw), float(proto["speed"]), flow, belt=belt, pole=pole, lanes=lanes)

    @classmethod
    def load(cls, dump: str | Path | None = None, *, lanes: int = 1, **kw) -> "ConnectKit":
        """From the cached dump of the installed game; parsed once per (path, lanes)."""
        path = Path(dump or paths.GAMEDATA_CACHE / "data-raw-dump.json")
        key = (str(path), lanes, tuple(sorted(kw.items())))
        if key not in cls._cache:
            cls._cache[key] = cls.from_raw(json.loads(path.read_text(encoding="utf-8")), lanes=lanes, **kw)
        return cls._cache[key]

    def inserter_vectors(self, name: str) -> tuple:
        """(pickup vector, drop vector) of an inserter prototype, north orientation, relative to its centre.  The ONE place that reads them: today
        cells.py's reader (``CellKit.protos.inserters``); slice H2 moves the fields into ``GameData`` and the switch is this line."""
        v = self.cells.protos.inserters[name]
        return tuple(v["pickup"]), tuple(v["drop"])

    def is_electric_inserter(self, name: str) -> bool:
        return bool(self.cells.protos.inserters.get(name, {}).get("electric"))


# ------------------------------------------------------------------------------------------------------------ plan types
@dataclass(frozen=True)
class SlotRef:
    """One port slot of one placed cell: ``cell`` indexes ``ConnectWorld.cells``, ``slot`` indexes that plan's ``slots`` (-1: the cell as a whole)."""
    cell: int
    slot: int


@dataclass(frozen=True)
class Removal:
    """A REMOVE-like step: the depot chest at a port is mined (the executor performs it before the belt goes down; its contents and the chest go to the
    builder's inventory).  ``role`` is ``source`` (the producer's output chest) or ``sink`` (the consumer's input chest)."""
    entity: str
    x: int
    y: int
    cell: int
    slot: int
    role: str
    items: tuple = ()
    w: int = 1
    h: int = 1


@dataclass(frozen=True)
class Link:
    """A built belt run in the world: one per producer slot.  ``tiles`` are the run's tiles in order, ``dst`` the consumer slot its items end at
    (through a merge, the slot of the run it joined), ``joins`` the index of the run it merges into (None for a run that ends at a consumer itself),
    ``flow`` what it puts on the belt (items/s)."""
    item: str
    src: SlotRef
    dst: SlotRef
    tiles: tuple
    pieces: tuple
    flow: float
    joins: int | None = None
    removed: tuple = ()


@dataclass(frozen=True)
class ConnectPlan:
    """The result of ``plan_connect``.  ``kind``: ``run`` (a belt from a producer slot to a consumer slot), ``merge`` (a belt from a producer slot onto an
    existing belt of the same item; ``joins`` indexes ``ConnectWorld.links``, ``merge_tile`` is the tile joined) or ``power`` (pole lines to one cell,
    ``dst = SlotRef(cell, -1)``).  Order of execution: ``removed`` first (REMOVE-like), then ``pieces`` in building order.  ``mover_count`` is
    ``connect_need`` (pieces of the mover entity ``mover``: belts, or poles); undergrounds are in ``bill`` as their own item.  ``capacity`` is the belt's items per
    second, ``carried`` what the run delivers (the producer's rate capped by the capacity and, on a merge, by the belt it joins), ``fraction`` the share of the
    consumer's remaining need that is (``carried`` / need, at most 1), ``fed_after`` the consumer slot's total fed share afterwards."""
    target: str
    kind: str
    mover: str
    item: str | None
    src: SlotRef | None
    dst: SlotRef
    routes: tuple
    pieces: tuple
    removed: tuple
    bill: dict
    returned: dict
    mover_count: int
    joins: int | None = None
    merge_tile: Tile | None = None
    end_heading: int | None = None
    clearings: tuple = ()
    capsules: tuple = ()
    builder_seconds: float = 0.0
    cost: float = 0.0
    capacity: float = 0.0
    carried: float = 0.0
    fraction: float = 0.0
    fed_after: float = 0.0
    notes: tuple = ()
    proven: bool = True     # False: a candidate whose lower bound is below this plan's cost was cut by the work budget, so a cheaper plan may exist (the plan is the best FOUND)

    def placements(self, grid: WorldGrid | None = None) -> list:
        """The arena encoding ``(entity, x, y, direction, variant)`` of the pieces in building order (world tiles if ``grid`` is given)."""
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(p.entity, p.x + ox, p.y + oy, max(p.direction, 0), p.role) for p in self.pieces]

    def removals(self, grid: WorldGrid | None = None) -> list:
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(r.entity, r.x + ox, r.y + oy) for r in self.removed]


@dataclass
class ConnectMasks:
    """What the codec's mask needs, for every target in ``items``: ``ok[i]`` (a plan exists) and ``need[i]`` (its mover pieces; 0 when not ok),
    the plans themselves (``plans``) and the refusal code of each target that has none (``codes``)."""
    items: tuple
    ok: np.ndarray
    need: np.ndarray
    plans: dict = field(default_factory=dict)
    codes: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)
    seconds: float = 0.0
    world_key: str = ""         # ``world_key(world)`` of the world the masks were made from
    stock_key: tuple = ()       # ``_stock_key(stock)`` of the stock they were made with

    def plan_for(self, world: "ConnectWorld", target: str, stock: Mapping | None = None) -> "ConnectPlan | None":
        """The plan the mask found for ``target``, if ``world`` and ``stock`` are the ones the masks were made from (else None: the plan may be stale, plan
        again).  ``plan_connect(..., masks=m)`` returns it, so the target the mask called ok is executed with the very plan that made it ok."""
        if self.plans.get(target) is None or self.world_key != world_key(world) or self.stock_key != _stock_key(stock):
            return None
        return self.plans[target]


@dataclass
class ConnectWorld:
    """What CONNECT reads: ``grid`` (the ``WorldGrid`` with the cells and the runs built so far stamped as own entities), ``cells`` (the placed
    ``CellPlan``s, in placement order: ``SlotRef.cell`` indexes them), ``links`` (the belt runs built so far), ``power_sources`` (tiles of the powered
    poles; None: every own pole of the grid is powered, as in ``plan_cell``).  Treat it as immutable: ``apply_connect`` returns the next world."""
    kit: ConnectKit
    grid: WorldGrid
    cells: tuple
    links: tuple = ()
    power_sources: tuple | None = None
    _idx: object = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_layout(cls, layout, kit: ConnectKit, power_sources: Iterable | None = None) -> "ConnectWorld":
        """From a ``CellLayout`` (its grid already holds every cell)."""
        return cls(kit, layout.grid, tuple(layout.cells), (), None if power_sources is None else tuple((int(x), int(y)) for x, y in power_sources))

    @property
    def index(self) -> "_Index":
        if self._idx is None:
            self._idx = _Index(self)
        return self._idx

    def slot(self, ref: SlotRef) -> PortSlot:
        return self.cells[ref.cell].slots[ref.slot]

    def fed(self, ref: SlotRef) -> float:
        """The share (0..1) of a consumer slot's planned rate that the runs into it carry (their flows, capped by one belt's capacity)."""
        s = self.slot(ref)
        got = min(self.kit.capacity, sum(self.links[i].flow for i in self.index.into.get(ref, ())))
        return 1.0 if s.rate <= _EPS else min(1.0, got / s.rate)

    def chest_at(self, ref: SlotRef):
        """The depot chest (a ``CellEntity``) that stands on the slot's far tile, or None (belt mode, a drill's drop tile, a slot already converted)."""
        s = self.slot(ref)
        if not s.chest or ref in self.index.converted:
            return None
        for e in self.cells[ref.cell].entities:
            if e.role.startswith("chest") and tuple(s.tile) in e.tiles:
                return e
        return None


class _Index:
    """Lookups over the slots and runs of a world, built once per world."""

    def __init__(self, w: ConnectWorld):
        self.producers: dict = {}      # item -> [SlotRef] of single-item output slots
        self.consumers: dict = {}      # item -> [SlotRef] of single-item input and fuel slots
        self.mixed: dict = {}          # (item, is_output) -> [SlotRef] of slots that serve several items (one belt carries one item)
        self.slot_tiles: set = set()   # every far tile of every slot: a belt that is not meant for it must stay off it
        for ci, plan in enumerate(w.cells):
            for si, s in enumerate(plan.slots):
                ref = SlotRef(ci, si)
                self.slot_tiles.add(tuple(s.tile))
                side = self.producers if s.kind == "out" else self.consumers
                if len(s.items) == 1:
                    side.setdefault(s.items[0], []).append(ref)
                else:
                    for it in s.items:
                        self.mixed.setdefault((it, s.kind == "out"), []).append(ref)
        self.src_of: dict = {l.src: i for i, l in enumerate(w.links)}            # producer slot -> index of its run
        self.into: dict = {}                                                      # consumer slot -> indices of the runs that end there
        for i, l in enumerate(w.links):
            self.into.setdefault(l.dst, []).append(i)
        self.tile_item: dict = {t: l.item for l in w.links for t in l.tiles}      # belt tile -> item
        self.cache: dict = {}
        self.converted: set = {l.src for l in w.links} | {l.dst for l in w.links if l.joins is None}   # slots whose chest is gone


# ------------------------------------------------------------------------------------------------------------ helpers of the planner
def _man(a: Tile, b: Tile) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _lb_factor(kit: ConnectKit) -> float:
    """The router's own per-tile lower bound of a belt run's price (``find_route``'s heuristic): a run of Manhattan distance D costs at least this x D."""
    m, c = kit.belt_mover, kit.costs
    pb = c.piece_price(m.entity)
    if m.hop_entity and m.hop_reach >= 2:
        pug = c.piece_price(m.hop_entity)
        return max(0.0, min(pb, (2 * pug - pb) / m.hop_reach))
    return pb


def _is_electric(kit: ConnectKit, name: str) -> bool:
    m = kit.gd.machines.get(name)
    return m.energy_source == "electric" if m is not None else kit.is_electric_inserter(name)


def _clear_tiles(g: WorldGrid, tiles: Iterable) -> list:
    saved = []
    for x, y in tiles:
        saved.append((x, y, int(g.own[y, x]), int(g.proto[y, x])))
        g.own[y, x], g.proto[y, x] = int(Own.NONE), -1
    return saved


def _restore(g: WorldGrid, saved: list) -> None:
    for x, y, o, pr in saved:
        g.own[y, x], g.proto[y, x] = o, pr


def _toward(a: Tile, b: Tile) -> int | None:
    """The heading from tile a towards tile b when they share a row or a column, else None."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if (dx == 0) == (dy == 0):
        return None
    return DIRV.index(((dx > 0) - (dx < 0), (dy > 0) - (dy < 0)))


def _components(world: ConnectWorld, cliff_ok: bool, hops_ok: bool = True) -> np.ndarray:
    """A conservative map of where a belt run could go: connected parts of the ground a belt may stand on (free of own entities, other ports' far tiles,
    water, foreign, enemy and unexplored ground, and cliffs unless explosives are in stock), joined across any straight gap of at most the underground
    reach.  It over-approximates the router (an underground really needs its gap free of an own underground of the same axis and so on), so two ends in
    different parts surely have no run: the search for them, which explores the whole grid before it says no, is skipped.  Cached per world."""
    c = world.index.cache
    if not cliff_ok:        # 13-R3: on a grid with no cliff the labelling without cliffs is the one with them (as ``PartChecker.has_cliff``): one flood fill, not two
        if "has_cliff" not in c:
            c["has_cliff"] = bool((world.grid.terrain == int(Terrain.CLIFF)).any())
        cliff_ok = not c["has_cliff"]
    key = ("comp", cliff_ok, hops_ok)
    if key in c:
        return c[key]
    g, kit = world.grid, world.kit
    H, W = g.H, g.W
    bad = [int(Terrain.WATER), int(Terrain.FOREIGN), int(Terrain.ENEMY), int(Terrain.UNEXPLORED)] + ([] if cliff_ok else [int(Terrain.CLIFF)])
    ok = ~np.isin(g.terrain, bad) & (g.own == int(Own.NONE))
    for x, y in world.index.slot_tiles:
        if g.in_bounds(x, y):
            ok[y, x] = False
    flat = ok.ravel().tolist()
    lab, n, N = [-1] * (H * W), 0, H * W
    for s in range(N):
        if flat[s] and lab[s] < 0:
            lab[s] = n
            stack = [s]
            while stack:
                v = stack.pop()
                x = v % W
                for u in (v - W if v >= W else -1, v + W if v + W < N else -1, v - 1 if x > 0 else -1, v + 1 if x < W - 1 else -1):
                    if u >= 0 and flat[u] and lab[u] < 0:
                        lab[u] = n
                        stack.append(u)
            n += 1
    L = np.array(lab, np.int32).reshape(H, W)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(2, kit.belt_mover.hop_reach + 1 if kit.belt_mover.hop_entity and hops_ok else 1):
        for a, b in ((L[:, :-k], L[:, k:]), (L[:-k, :], L[k:, :])):
            m = (a >= 0) & (b >= 0) & (a != b)
            if m.any():
                for p, q in np.unique(np.stack([a[m], b[m]], 1), axis=0).tolist():
                    rp, rq = find(p), find(q)
                    if rp != rq:
                        parent[rp] = rq
    root = np.array([find(i) for i in range(n)] + [-1], np.int32)
    out = root[L]          # label -1 indexes the appended -1
    c[key] = out
    return out


def _near_labels(comp: np.ndarray, tile: Tile, reach: int) -> set:
    """The parts a run can enter from an end tile: the parts of its neighbours, and of the tiles an underground starting there could surface on."""
    H, W = comp.shape
    out = set()
    for dx, dy in DIRV:
        for k in range(1, reach + 1):
            x, y = tile[0] + dx * k, tile[1] + dy * k
            if 0 <= x < W and 0 <= y < H and comp[y, x] >= 0:
                out.add(int(comp[y, x]))
    return out


def _joined(comp: np.ndarray, a: Tile, b: Tile, reach: int) -> bool:
    """Whether a run can join the end tiles ``a`` and ``b`` in the parts ``comp``: they share a part through their neighbours, or they ARE neighbours (a pocket of two adjacent ends: the
    neighbours of one end never include the other end, so the parts of the neighbours alone miss the direct run; eleventh review, 11-R1)."""
    if abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1:
        return True
    return bool(_near_labels(comp, a, reach) & _near_labels(comp, b, reach))


class _Labels:
    """What ``_plan_belt`` hands to ``find_route(gate=...)`` (tenth review): the plan has refused the pairs in separate parts of the ground already, so ``labels(a, b)`` is True; the
    constrained labelling (``_components`` for the stock of the call: no underground pair, no explosives) says whether a run is possible with THIS stock, and False makes ``find_route``
    skip the search that would have to exhaust the reachable ground and go to its diagnosis (``stock`` when a run exists with unlimited stock).  One labelling per world and distinct stock
    (``_components`` is cached with the world), not one per search."""

    def __init__(self, world: ConnectWorld, reach: int):
        self.world, self.reach = world, reach

    def __call__(self, a, b) -> bool:
        return True

    def constrained(self, a, b, *, hops: bool = True, cliffs: bool = True, fluid=None) -> bool:
        comp = _components(self.world, cliffs, hops)
        r = self.reach if hops else 1
        return _joined(comp, a, b, r)


def _end_ok(world: ConnectWorld, ref: SlotRef):
    """(chest entity or None, error or None) for a port end: a chest still stands there (it is removed), or the tile is empty (belt mode, a drill's drop)."""
    s = world.slot(ref)
    ch = world.chest_at(ref)
    if ch is not None:
        return ch, None
    x, y = s.tile
    if not world.grid.in_bounds(x, y) or int(world.grid.own[y, x]) != int(Own.NONE):
        return None, f"the port tile {tuple(s.tile)} is neither a depot chest of the cell nor empty"
    return None, None


def _pole_net(world: ConnectWorld) -> list:
    """The powered poles as (x, y, supply, wire): the poles reachable by wire from ``power_sources`` (every own pole when it is None)."""
    g, kit = world.grid, world.kit
    ys, xs = np.nonzero(g.own == int(Own.POLE))
    poles = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        prm = kit.gd.poles.get(g.proto_name(x, y))
        poles.append((x, y, float(prm["supply"]) if prm else kit.pole_mover.supply, float(prm["wire"]) if prm else kit.pole_mover.wire))
    if world.power_sources is None:
        return poles
    src = {tuple(t) for t in world.power_sources}
    powered = [p for p in poles if (p[0], p[1]) in src]
    rest = [p for p in poles if (p[0], p[1]) not in src]
    grew = True
    while grew and rest:
        grew = False
        for p in list(rest):
            if any(math.hypot(p[0] - q[0], p[1] - q[1]) <= min(p[3], q[3]) + _EPS for q in powered):
                powered.append(p)
                rest.remove(p)
                grew = True
    return powered


def _covered(e, net: list) -> bool:
    """Is the footprint of cell entity ``e`` overlapped (edges touching do not count) by the supply area of a pole of ``net``?"""
    for px, py, s, _ in net:
        cx, cy = px + 0.5, py + 0.5
        if cx - s < e.x + e.w - _EPS and cx + s > e.x + _EPS and cy - s < e.y + e.h - _EPS and cy + s > e.y + _EPS:
            return True
    return False


def _unpowered(world: ConnectWorld, net: list) -> dict:
    """cell index -> its electric entities that no powered pole supplies."""
    out = {}
    for ci, plan in enumerate(world.cells):
        unc = [e for e in plan.entities if e.role != "pole" and _is_electric(world.kit, e.entity) and not _covered(e, net)]
        if unc:
            out[ci] = unc
    return out

# ------------------------------------------------------------------------------------------------------------ belts
MASK_BUDGET = 50_000   # router work units per target while the masks are built (``connect_masks``); execution-time ``plan_connect`` uses the router's 1 000 000
_MAX_ROUTES = 80   # candidates searched per call; they are searched in order of their lower bound and the loop stops when no later one can win
_SLICE0 = 250      # work units: the least a candidate's first search is guaranteed (the guarantee is budget / (2 x candidates), see ``_plan_belt``)


@dataclass
class _Cand:
    kind: str                 # run | merge
    p: SlotRef                # the producer slot
    c: SlotRef | None         # run: the consumer slot
    li: int | None            # merge: the run joined
    tile: Tile                # the sink tile of the search
    heading: int | None       # heading of the last belt
    sink: Tile | None = None  # merge: the belt tile joined


def _pick_error(errors: list, what: str) -> NoConnect:
    """One refusal from the router errors of all candidates: ``search_cap`` first (one candidate that ran out of budget leaves the verdict open, whatever
    the others say: a masked-out target has ``codes[t] == "search_cap"`` exactly then), then a stock shortage (the smallest bill), then no_path, conflict,
    blocked_endpoint."""
    cap = [e for e in errors if e.code == "search_cap"]
    if cap:
        return NoConnect("search_cap", cap[0].reason)
    st = [e for e in errors if e.code == "stock"]
    if st:
        e = min(st, key=lambda e: (sum(e.needs.values()), sorted(e.needs.items())))
        return NoConnect("stock", e.reason, e.needs)
    for code in ("no_path", "conflict", "blocked_endpoint"):
        c = [e for e in errors if e.code == code]
        if c:
            return NoConnect(code, c[0].reason)
    return NoConnect("no_path", f"no candidate for {what}")


def _plan_belt(world: ConnectWorld, item: str, stock, *, src: SlotRef | None = None, join: int | None = None, budget: int | None = None) -> ConnectPlan:
    kit, idx, g = world.kit, world.index, world.grid
    cap = kit.capacity
    cons = idx.consumers.get(item, [])
    if not cons:
        if (item, False) in idx.mixed:
            raise NoConnect("mixed_slot", f"every input slot that takes {item} serves several items; one belt carries one item (plan the cell with mix=False)")
        raise NoConnect("no_target", f"no placed cell consumes {item}")
    direct = [r for r in cons if r not in idx.into] if join is None else []
    merge_links = []
    for i, l in enumerate(world.links):
        if (join is None or i == join) and l.item == item and world.fed(l.dst) < 1 - 1e-9 and sum(world.links[j].flow for j in idx.into[l.dst]) < cap - 1e-9:
            merge_links.append(i)
    if not direct and not merge_links:
        raise NoConnect("fed", f"every consumer slot of {item} is fully fed (or its belt is at capacity)")
    prods = [r for r in idx.producers.get(item, []) if r not in idx.src_of and (src is None or r == src)]
    if not prods:
        if (item, True) in idx.mixed:
            raise NoConnect("mixed_slot", f"every output slot that makes {item} serves several items; one belt carries one item")
        raise NoConnect("no_source", f"no free producer slot makes {item} (every one already feeds a run, or none exists)")
    sinks = []   # existing belt tiles of the item that a new run may join: (tile before it, heading into it, run, the tile joined)
    for li in merge_links:
        for pc in world.links[li].pieces:
            if pc.role is not None:
                continue
            for d in range(4):
                if pc.direction == (d + 2) % 4:       # the belt faces the sink tile: head on
                    continue
                t = (pc.x - DIRV[d][0], pc.y - DIRV[d][1])
                if g.in_bounds(*t) and int(g.own[t[1], t[0]]) == int(Own.NONE) and t not in idx.slot_tiles:
                    sinks.append((t, d, li, pc.tile))
    lbf = _lb_factor(kit)
    cands, heap = [], []
    for p in prods:
        pt = tuple(world.slot(p).tile)
        for c in direct:
            if c.cell == p.cell:
                continue
            cs = world.slot(c)
            ct = tuple(cs.tile)
            head = _toward(ct, tuple(cs.inserter)) if cs.inserter is not None else None
            cands.append(_Cand("run", p, c, None, ct, head))
            heapq.heappush(heap, (lbf * _man(pt, ct), (p.cell, p.slot, 0, c.cell, c.slot, -1, -1, -1), len(cands) - 1))
        for t, d, li, b in sinks:
            dst = world.links[li].dst
            if dst.cell == p.cell:
                continue
            cands.append(_Cand("merge", p, None, li, t, d, b))
            heapq.heappush(heap, (lbf * _man(pt, t), (p.cell, p.slot, 1, dst.cell, dst.slot, t[0], t[1], d), len(cands) - 1))
    work = g.copy()
    errors, dead, best, n = [], set(), None, 0
    cands_left = sorted(heap)
    heap = []
    # a search that fails is the dear one (it explores the part of the grid it can reach).  What is skipped without a search is only what surely has no
    # run: a producer whose own endpoint is blocked (``dead``), two ends in separate parts of the ground (``_components``, an over-approximation of the
    # router), and (inside ``find_route``) a goal with no way in.  There is NO "failed twice, so shut in" rule any more (second review, bug 4): a
    # failure says something about one pair of ends, and a consumer that two pocketed producers cannot reach may be reached from a third.  The
    # bound is ``_MAX_ROUTES`` candidates that share ONE router work budget (``default_search_cap``, or ``MASK_BUDGET`` at mask time): a plan costs the time of one search at most.
    # The budget is shared FAIRLY (issue 11) without a restart in the common case: the first pass goes through the candidates in order of the lower bound and gives
    # each search about a quarter of what is left, but never less than the guarantee ``budget / (2 x candidates)`` (and the guarantee of every candidate still to come is set
    # aside first), so an easy candidate behind any number of hard ones still gets its guarantee; the LAST candidate takes what the waiting ones cannot use (twice their last
    # share each: ``router.fair_first_share``); a search that finds its run does not run again.  Only the searches that ran out of their share wait for a
    # later round (``router.fair_later_set``): each whose last share is at most half of an equal share of what is left runs with an equal share of it; if there is none, the most
    # that can each get twice their last one; if still none, the first that can get more than it had takes all that is left.  A plan that finds a run while other candidates could still be cheaper but were cut says so
    # (``ConnectPlan.proven`` False).
    banned_all = idx.slot_tiles
    budget = [default_search_cap(g.W, g.H) if budget is None else int(budget)]       # ONE work budget for every route search of this plan (the router counts its work in it)
    reach = kit.belt_mover.hop_reach if kit.belt_mover.hop_entity else 1
    comp = _components(world, True)     # the pre-check refuses only what no stock could run (cliffs open: a wall of cliffs is a shortage of explosives, ``stock``, not ``no_path``; 11-R5)
    labels = _Labels(world, reach)
    prepared, cut = {}, {}        # candidate -> (chests to lift, source tile, sink tile); candidate -> the ``search_cap`` of its last search
    queue, rnd, gave, cut_lb, skipped_lb = cands_left, 0, {}, {}, []
    guar = max(_SLICE0, budget[0] // (2 * max(1, min(len(queue), _MAX_ROUTES))))     # every candidate's first search is guaranteed this many units
    def _alive(e):         # a waiting or coming candidate that can still be searched and could still win
        return cands[e[2]].p not in dead and not (best is not None and e[0] > best[0][0] + 1e-9)
    while queue and budget[0] > 0:
        waiting, ran = [], False
        run_set = None
        if rnd > 0:       # later rounds: the waiting candidates that can usefully run get the rest, in order of the lower bound (a lone one gets all of it)
            live = [e for e in queue if _alive(e)]
            run_set = {live[p][2] for p in fair_later_set(budget[0], [gave.get(e[2], 0) for e in live])}
        for pos, entry in enumerate(queue):
            lb, key, ci = entry
            if best is not None and lb > best[0][0] + 1e-9:
                break             # the queue is in order of the lower bound: no later candidate can win
            cd = cands[ci]
            if cd.p in dead:
                continue
            if ci not in prepared:
                if n >= _MAX_ROUTES:
                    if not skipped_lb:
                        errors.append(NoRoute("search_cap", f"more than {_MAX_ROUTES} candidates: the ones past the limit were never searched (no verdict about them)"))
                    skipped_lb.append(lb)       # never searched: it counts against ``proven``, and without a plan it is a ``search_cap``, not a verdict
                    continue
                pch, perr = _end_ok(world, cd.p)
                cch, cerr = _end_ok(world, cd.c) if cd.kind == "run" else (None, None)
                if perr or cerr:
                    errors.append(NoRoute("blocked_endpoint", perr or cerr))
                    if perr:
                        dead.add(cd.p)
                    continue
                src, dst = tuple(world.slot(cd.p).tile), cd.tile
                if not _joined(comp, src, dst, reach):
                    errors.append(NoRoute("no_path", f"no belt run can join {src} and {dst}: they lie in separate parts of the ground (water, cell entities, ports)"))
                    continue
                prepared[ci] = (pch, cch, src, dst)
                n += 1
            pch, cch, src, dst = prepared[ci]
            if budget[0] <= 0:
                waiting.append(entry)
                continue
            if rnd == 0:     # first pass, in order of the lower bound: a quarter of what is left once the guarantee of every later candidate is set aside (never less than the guarantee);
                # the last one takes what the waiting ones could not use (``fair_first_share``)
                later = min(sum(1 for e in queue[pos + 1:] if _alive(e)), max(0, _MAX_ROUTES - n))
                a = fair_first_share(budget[0], guar, later, sum(2 * gave.get(e[2], 0) for e in waiting))
            else:            # later rounds: what is left is shared by the waiting candidates that can use it (a search starts again, so it needs more than it had)
                if ci not in run_set:
                    waiting.append(entry)
                    continue
                a = budget[0] // max(1, sum(1 for e in queue[pos:] if e[2] in run_set and cands[e[2]].p not in dead))
                if a <= gave.get(ci, 0) or a <= 0:
                    waiting.append(entry)
                    continue
            ran = True
            gave[ci] = a
            sub = [a]
            used0 = a
            saved = _clear_tiles(work, [t for ch in (pch, cch) if ch is not None for t in ch.tiles])
            try:
                route = find_route(work, kit.belt_mover, src, dst, costs=kit.costs, stock=stock, end_heading=cd.heading, banned=banned_all - {src, dst},
                                   max_nodes=sub, gate=labels)      # ``comp`` above and ``labels`` are the plan's labellings: no flood fill per search (10-R1)
            except NoRoute as e:
                if e.code == "search_cap":
                    cut[ci], cut_lb[ci] = e, lb
                    waiting.append(entry)
                else:
                    cut.pop(ci, None)
                    errors.append(e)
                    if e.code == "blocked_endpoint" and "source" in e.reason:
                        dead.add(cd.p)
                continue
            finally:
                _restore(work, saved)
                budget[0] -= used0 - sub[0]       # all that was spent, the gate's charge after the search too (it may take the share below 0)
            cut.pop(ci, None)
            last = route.pieces[-1]
            if cd.kind == "merge" and last.direction != cd.heading:
                errors.append(NoRoute("no_path", "the run could only end by an underground exit that does not face the belt to join"))
                continue
            k = (round(route.cost, 9), key)
            if best is None or k < best[0]:
                best = (k, cd, route, pch, cch)
        queue, rnd = waiting, rnd + 1
        if not ran:
            break
    errors.extend(cut[ci] for ci in sorted(cut))     # a candidate that is still waiting when the budget is gone: no verdict (search_cap)
    if best is None:
        raise _pick_error(errors, f"a {item} run")
    proven = not any(lb <= best[0][0] + 1e-9 for lb in [e[0] for e in queue] + [cut_lb[ci] for ci in cut] + skipped_lb)     # nothing that could still be cheaper was cut, left unsearched or skipped past _MAX_ROUTES
    _, cd, route, pch, cch = best
    ps = world.slot(cd.p)
    last = route.pieces[-1]
    removed = []
    for ref, ch, role in ((cd.p, pch, "source"), (cd.c, cch, "sink")):
        if ch is not None:
            removed.append(Removal(ch.entity, ch.x, ch.y, ref.cell, ref.slot, role, tuple(ch.items), ch.w, ch.h))
    flow = min(ps.rate, cap)
    if cd.kind == "run":
        dst_ref, need = cd.c, world.slot(cd.c).rate
        carried, got = flow, 0.0
        remaining = need
    else:
        dst_ref = world.links[cd.li].dst
        need = world.slot(dst_ref).rate
        got = min(cap, sum(world.links[j].flow for j in idx.into[dst_ref]))
        remaining = need * (1.0 - world.fed(dst_ref))
        carried = max(0.0, min(flow, cap - got, remaining))      # never more than the consumer still needs
    fraction = 1.0 if remaining <= _EPS else min(1.0, carried / remaining)
    fed_after = 1.0 if need <= _EPS else min(1.0, (got + carried) / need)
    notes = [f"one item per belt; {kit.lanes} lane(s) counted at {kit.lane_rate:.3f} items/s per lane (belt speed {kit.belt_speed} tiles/tick from the prototype)",
             "one lane is right: the reviewer's probe put an inserter-loaded belt and a far-side side-load on the same lane; [unverified] the lane of a side-load from the near side and the throughput of a busy belt with several merged producers (docs/SOLVER_CONNECT.md section 11)"]
    if route.pieces[0].role:
        notes.append("[unverified] the run starts on an underground ENTRY that an inserter drops onto (picking from an underground exit was confirmed by review)")
    if carried < ps.rate - 1e-9:
        notes.append(f"the producer slot makes {ps.rate:.3f} items/s, the run carries {carried:.3f}")
    bill = dict(route.needs)
    return ConnectPlan(
        target=item, kind=cd.kind, mover=kit.belt, item=item, src=cd.p, dst=dst_ref, routes=(route,), pieces=tuple(route.pieces), removed=tuple(removed),
        bill=bill, returned=dict(Counter(r.entity for r in removed)), mover_count=int(bill.get(kit.belt, 0)), joins=cd.li, merge_tile=cd.sink,
        end_heading=cd.heading, clearings=tuple(route.clearings), capsules=tuple(route.capsules), builder_seconds=float(route.builder_seconds),
        cost=float(route.cost), capacity=cap, carried=float(carried), fraction=float(fraction), fed_after=float(fed_after), notes=tuple(notes), proven=proven)

# ------------------------------------------------------------------------------------------------------------ power
def _rect_gap(e, pole: tuple) -> float:
    """Distance from a pole tile to the tile rectangle of cell entity ``e`` (zero inside)."""
    dx = max(e.x - pole[0], 0, pole[0] - (e.x + e.w - 1))
    dy = max(e.y - pole[1], 0, pole[1] - (e.y + e.h - 1))
    return math.hypot(dx, dy)


def _power_cell(world: ConnectWorld, ents: list, net: list):
    """Pole lines for one cell, greedy (farthest uncovered entity first, as ``cells._power``).  Stock is checked by the caller."""
    kit, mv = world.kit, world.kit.pole_mover
    gg, netl, routes = world.grid, list(net), []
    banned = world.index.slot_tiles
    while True:
        unc = [e for e in ents if not _covered(e, netl)]
        if not unc:
            return routes
        e = max(unc, key=lambda e: (min(math.hypot(e.x + e.w / 2 - px - 0.5, e.y + e.h / 2 - py - 0.5) for px, py, _, _ in netl), -e.y, -e.x))
        r = find_pole_line(gg, mv, [(px, py) for px, py, _, _ in netl], e.tiles, costs=kit.costs, banned=banned)
        if not r.pieces:
            raise NoConnect("conflict", "the router reports the entity as covered but the supply rule does not")
        routes.append(r)
        netl += [(pc.x, pc.y, mv.supply, mv.wire) for pc in r.pieces]
        gg = gg.with_route(r)


def _plan_power(world: ConnectWorld, stock) -> ConnectPlan:
    kit, mv = world.kit, world.kit.pole_mover
    if not world.cells:
        raise NoConnect("no_target", "no placed cell")
    net = _pole_net(world)
    unp = _unpowered(world, net)
    if not unp:
        raise NoConnect("fed", "every placed cell is powered")
    if not net:
        raise NoConnect("no_source", "no powered pole exists to wire from")
    pp = kit.costs.piece_price(mv.entity)
    order = []
    for ci, ents in unp.items():
        lbs = []
        for e in ents:
            d = min(_rect_gap(e, (px, py)) for px, py, _, _ in net) - mv.cover * math.sqrt(2.0)
            lbs.append(pp * math.ceil(d / mv.wire - 1e-9) if d > 0 else 0.0)
        order.append((0.999 * max(lbs), ci))
    order.sort()
    best, errors = None, []
    for lb, ci in order:
        if best is not None and lb > best[0][0] + 1e-9:
            break
        try:
            routes = _power_cell(world, unp[ci], net)
        except NoRoute as e:
            errors.append(e)
            continue
        k = (round(sum(r.cost for r in routes), 9), ci)
        if best is None or k < best[0]:
            best = (k, ci, routes)
    if best is None:
        raise _pick_error(errors, "a pole line")
    (cost, _), ci, routes = best
    pieces = tuple(p for r in routes for p in r.pieces)
    total = len(pieces)
    if Stock.of(stock, kit.costs.explosive)[mv.entity] < total:
        raise NoConnect("stock", f"the lines need {total} {mv.entity}", {mv.entity: total})
    clr = tuple({c.entity_id: c for r in routes for c in r.clearings}.values())
    notes = ("the powered network is assumed to have the generation for the cell (generation is not modelled)",
             f"{len(routes)} line(s) from the powered network, greedy per uncovered entity (not the exact Steiner set)")
    return ConnectPlan(
        target=POWER, kind="power", mover=mv.entity, item=None, src=None, dst=SlotRef(ci, -1), routes=tuple(routes), pieces=pieces, removed=(),
        bill={mv.entity: total}, returned={}, mover_count=total, clearings=clr, builder_seconds=float(sum(c.seconds for c in clr)), cost=float(cost),
        capacity=0.0, carried=0.0, fraction=1.0, fed_after=1.0, notes=notes)


def plan_join(world: ConnectWorld, src: SlotRef, joins: int, *, stock: Mapping | None = None) -> ConnectPlan:
    """The run from producer slot ``src`` that joins the existing run ``world.links[joins]`` (a merge by side-load or from behind, ``end_heading`` always
    passed).  One belt carries one item: a producer of another item raises ``NoConnect("mixed_items")``; this solver has no splitter and no lane logic."""
    ps = world.slot(src)
    link = world.links[joins]
    if tuple(ps.items) != (link.item,):
        raise NoConnect("mixed_items", f"slot {src} makes {tuple(ps.items)}, the run it would join carries {link.item}: one belt carries one item")
    try:
        return _plan_belt(world, link.item, stock, src=src, join=joins)
    except NoConnect:
        raise
    except NoRoute as e:
        raise NoConnect(e.code, e.reason, e.needs) from e


# ------------------------------------------------------------------------------------------------------------ the solver call
def world_key(world: ConnectWorld) -> str:
    """A fingerprint of what a plan depends on: the grid layers, the cells, the runs, the power sources and the kit's belt and pole.  Two worlds with the
    same key give the same plan for the same target and stock (``ConnectMasks.plan_for``)."""
    g, h = world.grid, hashlib.blake2b(digest_size=16)
    for a in (g.terrain, g.own, g.own_dir, g.own_fluid, g.gap, g.entity_id, g.proto):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((g.W, g.H, g.origin, world.kit.belt, world.kit.pole, world.kit.lanes, world.cells, world.links, world.power_sources)).encode())
    return h.hexdigest()


def _stock_key(stock: Mapping | None) -> tuple:
    return () if stock is None else tuple(sorted((str(k), v) for k, v in dict(stock).items()))


def _needs_no_more(new: ConnectPlan, old: ConnectPlan) -> bool:
    """Does ``new`` need no more of every item than ``old`` (its bill, belts and undergrounds included) and no more mover pieces?  The mask reported
    ``old.mover_count`` as ``connect_need`` and the codec checks and bills that number, so the plan that is built must not need more."""
    return new.mover_count <= old.mover_count and all(n <= old.bill.get(k, 0) for k, n in new.bill.items())


def plan_connect(world: ConnectWorld, target: str, *, stock: Mapping | None = None, fluid_solver: Callable | None = None, budget: int | None = None,
                 masks: "ConnectMasks | None" = None) -> ConnectPlan:
    """The cheapest connection for ``target`` (see the module docstring).  ``stock``: item -> count, items not listed unlimited (as the router).  The
    ``budget``: the router work units the plan may use (default the router's ``SEARCH_BUDGET``, 1 000 000; ``connect_masks`` passes ``MASK_BUDGET``).  The
    plan is deterministic: candidates are compared by route cost, then by (producer cell, producer slot, kind, consumer cell, consumer slot, sink tile).
    ``masks``: the ``ConnectMasks`` of this very world and stock; a target they called ok returns THE plan that made it ok (the executor should pass them: the
    mask and the execution then agree by construction, not by a second search that happens to find the same) when that plan is ``proven``.  A mask plan
    that is NOT proven (a cheaper candidate was cut by the small mask budget: ``ConnectPlan.proven`` False) is planned again here with this call's budget (the
    execution-time one: ``budget``, default the router's 1 000 000) and the cheaper of the two is returned (the mask plan on a tie, and when the new search finds nothing or
    is cut), so with ``masks=`` the execution is never worse than the mask's plan, and a mask that said ok always gets a plan.  **What is built never needs more
    than the mask reported (fifth review R2):** the new plan replaces the mask plan only if it is cheaper AND needs no more of every item of its bill (belts,
    undergrounds, anything) and no more mover pieces (``connect_need``) than the mask plan; otherwise the mask plan is kept, so the codec's check and bill of
    ``connect_need`` hold for the plan that is executed."""
    gd = world.kit.gd
    if masks is not None:
        reused = masks.plan_for(world, target, stock)
        if reused is not None:
            if reused.proven:
                return reused
            try:
                better = plan_connect(world, target, stock=stock, fluid_solver=fluid_solver, budget=budget)
            except NoConnect:
                return reused
            return better if better.cost < reused.cost - 1e-9 and _needs_no_more(better, reused) else reused
    try:
        if target == POWER:
            return _plan_power(world, stock)
        it = gd.items.get(target)
        if it is None:
            raise NoConnect("unsupported", f"{target!r} is not an item or fluid of the data")
        if it.is_fluid:
            if fluid_solver is None:
                raise NoConnect("unsupported", f"{target} is a fluid: its pipe run belongs to slice Q (solvers/fluids.py, whose FluidPlan is not yet adapted to cell ports); "
                                               "pass fluid_solver(world, target, stock) -> ConnectPlan")
            return fluid_solver(world, target, stock)
        return _plan_belt(world, target, stock, budget=budget)
    except NoConnect:
        raise
    except NoRoute as e:
        raise NoConnect(e.code, e.reason, e.needs) from e


def apply_connect(world: ConnectWorld, plan: ConnectPlan) -> ConnectWorld:
    """The world after ``plan`` is built: the depot chests removed, the run or the poles stamped on the grid, the run recorded as a ``Link``."""
    g = world.grid.copy()
    for r in plan.removed:
        for dy in range(r.h):
            for dx in range(r.w):
                g.own[r.y + dy, r.x + dx], g.proto[r.y + dy, r.x + dx] = int(Own.NONE), -1
    for rt in plan.routes:
        g = g.with_route(rt)
    links, ps = world.links, world.power_sources
    if plan.kind == "power":
        if ps is not None:
            ps = tuple(ps) + tuple(p.tile for p in plan.pieces)
    else:
        links = links + (Link(plan.item, plan.src, plan.dst, tuple(p.tile for p in plan.pieces), tuple(plan.pieces), float(plan.carried), plan.joins,
                              tuple(plan.removed)),)
    return ConnectWorld(world.kit, g, world.cells, links, ps)


def connect_masks(world: ConnectWorld, targets: Sequence[str], *, stock: Mapping | None = None, fluid_solver: Callable | None = None) -> ConnectMasks:
    """``connect_ok`` and ``connect_need`` for every target: plan each one from the current world; ``ok`` exactly when a plan exists, ``need`` its
    ``mover_count`` (pieces of the mover entity).  Each target gets ``MASK_BUDGET`` router work units, so a call costs 46 x (50 000 + 1) units of search at most (the plan's one labelling of the ground is not billed, tenth review 10-R1); a target whose
    search runs out is masked out (``codes[t] == "search_cap"``): conservative, the policy cannot choose what only a longer search finds.  Planning the chosen
    target again with ``plan_connect(world, t)`` (default budget) usually finds the same plan or a cheaper one, but nothing forces it; the executor should call
    ``plan_connect(world, t, masks=m)``: a PROVEN mask plan is reused as it is, an UNPROVEN one (a cheaper candidate was cut) is planned again with the larger budget and
    the cheaper of the two is used when it needs no more of every item than the mask plan (otherwise the mask plan stays), the mask plan being the fallback, so "mask ok" implies "execution ok" and the execution is never dearer than the mask's plan.  The plans are kept (``plans``) so the chosen target is not planned twice: ``ConnectMasks.plan_for(world, target, stock)`` returns the stored plan when the world and the stock are
    the ones of the mask call (``world_key`` / ``stock_key``), and the executor should call ``plan_connect(..., masks=m)`` so that "mask ok" implies
    "execution ok" holds by construction, not by two searches agreeing."""
    t0 = time.perf_counter()
    m = ConnectMasks(tuple(targets), np.zeros(len(targets), bool), np.zeros(len(targets), np.float32), world_key=world_key(world), stock_key=_stock_key(stock))
    for i, t in enumerate(targets):
        try:
            pl = plan_connect(world, t, stock=stock, fluid_solver=fluid_solver, budget=MASK_BUDGET)
        except NoConnect as e:
            m.codes[t], m.reasons[t] = e.code, e.reason
            continue
        m.ok[i], m.need[i], m.plans[t] = True, float(pl.mover_count), pl
    m.seconds = time.perf_counter() - t0
    return m

# ------------------------------------------------------------------------------------------------------------ the independent validator
# Nothing below calls a helper of the planner above.  It turns vectors with its own matrices (the cell slice's validator was a different routine from
# its planner's for the same reason: a shared rotation let a bug through), covers poles by tile arithmetic, chases wires on its own, and reads the cells'
# entities itself.  The run is checked by the router's own ``validate_route`` (written independently of ``find_route``).
_ROT = (((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)))   # clockwise quarter turns as matrices


def _v_slot(world: ConnectWorld, ref: SlotRef) -> PortSlot:
    return world.cells[ref.cell].slots[ref.slot]


def _v_cap(kit: ConnectKit) -> float:
    """Items per second one belt carries: speed x 60 x items per lane and tile x lanes, from the prototype and the data file."""
    return kit.belt_speed * 60.0 * float(kit.flow["belt"]["items_per_lane_per_tile"]["value"]) * kit.lanes


def _v_fed(world: ConnectWorld, ref: SlotRef) -> float:
    """The share of a consumer slot's rate that the runs into it carry, summed here from the links (not ``ConnectWorld.fed``)."""
    rate = _v_slot(world, ref).rate
    got = min(_v_cap(world.kit), sum(l.flow for l in world.links if l.dst == ref))
    return 1.0 if rate <= 1e-9 else min(1.0, got / rate)


def _v_tile_items(world: ConnectWorld) -> dict:
    """Belt tile -> item, from the links (not ``_Index.tile_item``)."""
    out: dict = {}
    for l in world.links:
        for t in l.tiles:
            out[t] = l.item
    return out


def _v_electric(kit: ConnectKit, name: str) -> bool:
    """Does the entity draw electricity?  Machines by their prototype's energy source, inserters by theirs (not the planner's ``_is_electric``)."""
    m = kit.gd.machines.get(name)
    if m is not None:
        return m.energy_source == "electric"
    p = kit.gd.inserter_protos.get(name)
    return p is not None and p.get("energy_source") == "electric"


def _v_vectors(kit: ConnectKit, name: str) -> tuple:
    """(pickup vector, drop vector) of an inserter prototype, north-facing, read from the data (not ``ConnectKit.inserter_vectors``)."""
    p = kit.gd.inserter_protos[name]
    return tuple(p["pickup"]), tuple(p["drop"])


def _v_tile(x: int, y: int, w: int, h: int, vec, d: int) -> Tile:
    (a, b), (c, e) = _ROT[d % 4]
    vx, vy = a * vec[0] + b * vec[1], c * vec[0] + e * vec[1]
    return math.floor(x + w / 2.0 + vx + 1e-9), math.floor(y + h / 2.0 + vy + 1e-9)


def _v_dir(a: Tile, b: Tile) -> int | None:
    """Heading from tile a to tile b along a row or column (0 N, 1 E, 2 S, 3 W), by its own table."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if (dx == 0) == (dy == 0):
        return None
    return {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}[((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))]


def _v_belt_tiles(g: WorldGrid) -> dict:
    ys, xs = np.nonzero((g.own == int(Own.BELT)) | (g.own == int(Own.UNDERGROUND)))
    return {(int(x), int(y)): int(g.own_dir[y, x]) for x, y in zip(xs, ys)}


def _v_ends(world: ConnectWorld, plan: ConnectPlan, errs: list):
    """The slots, the endpoints of the run and the join; returns (ps, cs, cell_p, cell_c, first, last) or None."""
    kit, g = world.kit, world.grid
    item = plan.item
    try:
        ps, cs = _v_slot(world, plan.src), _v_slot(world, plan.dst)
        cell_p, cell_c = world.cells[plan.src.cell], world.cells[plan.dst.cell]
    except (IndexError, KeyError):
        errs.append("a slot reference is outside the world")
        return None
    if ps.kind != "out" or tuple(ps.items) != (item,):
        errs.append(f"the source slot is not a single-item output of {item}")
    if any(l.src == plan.src for l in world.links):
        errs.append("the source slot already feeds a run")
    if cs.kind not in ("in", "fuel") or tuple(cs.items) != (item,):
        errs.append(f"the destination slot is not a single-item input of {item}")
    if plan.src.cell == plan.dst.cell:
        errs.append("a cell is connected to itself")
    if not plan.pieces:
        errs.append("the plan has no pieces")
        return None
    first, last = plan.pieces[0], plan.pieces[-1]
    dirs = _v_belt_tiles(g)
    if plan.kind == "run":
        if any(l.dst == plan.dst for l in world.links):
            errs.append("a run already ends at the consumer slot (join it instead)")
        want_last = tuple(cs.tile)
        if (plan.joins, plan.merge_tile) != (None, None):
            errs.append("a run has no join")
    else:
        if plan.joins is None or not (0 <= plan.joins < len(world.links)) or plan.end_heading is None or plan.merge_tile is None:
            errs.append("a merge needs the run it joins, the tile it joins and a heading")
            return None
        jl = world.links[plan.joins]
        if jl.item != item:
            errs.append(f"mixed items: the run joins a belt of {jl.item}, the run carries {item}")
        if jl.dst != plan.dst:
            errs.append("the merge names a destination that is not the destination of the run it joins")
        if _v_fed(world, plan.dst) >= 1 - 1e-9:
            errs.append("the consumer slot of the run it joins is already fully fed")
        mt = tuple(plan.merge_tile)
        if mt not in jl.tiles or mt not in dirs or int(g.own[mt[1], mt[0]]) != int(Own.BELT):
            errs.append("the merge tile is not a belt tile of the run it joins")
        elif dirs[mt] == (plan.end_heading + 2) % 4:
            errs.append("the merge is head on: the belt it joins faces the new run")
        want_last = (mt[0] - DIRV[plan.end_heading][0], mt[1] - DIRV[plan.end_heading][1])
        if last.direction != plan.end_heading:
            errs.append("the last piece does not face the belt it joins")
    if first.tile != tuple(ps.tile):
        errs.append(f"the run starts at {first.tile}, the source slot's tile is {tuple(ps.tile)}")
    if last.tile != want_last:
        errs.append(f"the run ends at {last.tile}, it should end at {want_last}")
    return ps, cs, cell_p, cell_c, first, last, dirs


def _v_belt(world: ConnectWorld, plan: ConnectPlan, stock) -> list:
    errs: list = []
    kit, g = world.kit, world.grid
    item = plan.item
    if plan.kind not in ("run", "merge") or item is None or plan.src is None:
        return ["a belt plan needs kind run or merge, an item and a source slot"]
    r = _v_ends(world, plan, errs)
    if r is None:
        return errs
    ps, cs, cell_p, cell_c, first, last, dirs = r
    # the chests: every chest on an end is removed, nothing else is
    ends = [("source", cell_p, ps)] + ([("sink", cell_c, cs)] if plan.kind == "run" else [])
    expect = set()
    for role, cell, s in ends:
        for e in cell.entities:
            if e.role.startswith("chest") and tuple(s.tile) in e.tiles:
                expect.add((e.entity, e.x, e.y, role))
        if not s.chest and int(g.own[s.tile[1], s.tile[0]]) != int(Own.NONE):
            errs.append(f"the {role} port tile {tuple(s.tile)} is not empty")
    got = {(r.entity, r.x, r.y, r.role) for r in plan.removed}
    if got != expect or len(got) != len(plan.removed):
        errs.append(f"the chests removed {sorted(got)} differ from the depot chests at the ports {sorted(expect)}")
    g2 = g.copy()
    for rm in plan.removed:
        for dy in range(rm.h):
            for dx in range(rm.w):
                g2.own[rm.y + dy, rm.x + dx], g2.proto[rm.y + dy, rm.x + dx] = int(Own.NONE), -1
    if tuple(p for rt in plan.routes for p in rt.pieces) != tuple(plan.pieces):
        errs.append("the pieces are not the pieces of the routes")
    # the heading of the last belt is derived HERE from the geometry, never taken from the plan: towards the unloading inserter for a run, into the
    # belt joined for a merge
    if plan.kind == "run":
        hd = _v_dir(last.tile, tuple(cs.inserter)) if cs.inserter is not None else None
        if hd is None:
            errs.append("the unloading inserter is not in line with the last belt tile")
    else:
        hd = _v_dir(last.tile, tuple(plan.merge_tile))
        if hd is None or abs(last.x - plan.merge_tile[0]) + abs(last.y - plan.merge_tile[1]) != 1:
            errs.append("the last piece is not next to the belt it joins")
    if hd is not None and plan.end_heading != hd and plan.kind == "run":
        errs.append(f"end_heading {plan.end_heading} of the plan is not the heading {hd} towards the unloading inserter")
    if hd is not None and last.role is None and last.direction != hd:
        errs.append("the last belt does not face " + ("the unloading inserter" if plan.kind == "run" else "the belt it joins"))
    for rt in plan.routes:
        errs += ["route: " + e for e in validate_route(g2, rt, kit.belt_mover, costs=kit.costs, end_heading=hd)]
    # the inserters, by the prototype vectors and this module's own turning
    ents = cell_p.entities
    mach = ents[0]
    if ps.inserter is not None:
        ins = [e for e in ents if (e.x, e.y) == tuple(ps.inserter) and e.role == "output"]
        if len(ins) != 1:
            errs.append(f"no output inserter at {tuple(ps.inserter)} in the producer cell")
        else:
            pick, drop = _v_vectors(kit, ins[0].entity)
            if _v_tile(ins[0].x, ins[0].y, 1, 1, drop, ins[0].direction) != first.tile:
                errs.append("the loading inserter does not drop onto the first belt tile")
            if _v_tile(ins[0].x, ins[0].y, 1, 1, pick, ins[0].direction) not in mach.tiles:
                errs.append("the loading inserter does not pick up from the producer machine")
            if item not in ins[0].items:
                errs.append("the loading inserter does not carry the item")
    else:
        vec = (kit.gd.machines[mach.entity].extra or {}).get("vector_to_place_result")
        if not vec or _v_tile(mach.x, mach.y, mach.w, mach.h, vec, mach.direction) != first.tile:
            errs.append("the drill does not drop onto the first belt tile")
    if plan.kind == "run":
        ins = [e for e in cell_c.entities if cs.inserter is not None and (e.x, e.y) == tuple(cs.inserter) and e.role in ("input", "fuel")]
        if len(ins) != 1:
            errs.append(f"no input inserter at {cs.inserter} in the consumer cell")
        else:
            pick, drop = _v_vectors(kit, ins[0].entity)
            if _v_tile(ins[0].x, ins[0].y, 1, 1, pick, ins[0].direction) != last.tile:
                errs.append("the unloading inserter does not pick up from the last belt tile")
            if _v_tile(ins[0].x, ins[0].y, 1, 1, drop, ins[0].direction) not in cell_c.entities[0].tiles:
                errs.append("the unloading inserter does not drop into the consumer machine")
            if item not in ins[0].items:
                errs.append("the unloading inserter does not carry the item")
    # items never share a tile, a belt of one item never feeds a belt of another
    new = {p.tile for p in plan.pieces}
    tile_items = _v_tile_items(world)
    other_slots = {tuple(s.tile) for ci, c in enumerate(world.cells) for si, s in enumerate(c.slots) if SlotRef(ci, si) not in (plan.src, plan.dst)}
    for t in new:
        if t in tile_items:
            errs.append(f"tile {t} already carries {tile_items[t]}")
        if t in other_slots:
            errs.append(f"tile {t} is the far tile of another port")
    for i, p in enumerate(plan.pieces):
        if p.direction < 0 or p.role == "input":   # an underground entry passes UNDER the tiles in front of it
            continue
        f = (p.x + DIRV[p.direction][0], p.y + DIRV[p.direction][1])
        if f in dirs and not (plan.kind == "merge" and i == len(plan.pieces) - 1 and f == tuple(plan.merge_tile)):
            errs.append(f"the piece at {p.tile} faces the belt at {f}: items would pass between runs")
    for q, d in dirs.items():
        if (q[0] + DIRV[d][0], q[1] + DIRV[d][1]) in new:
            errs.append(f"the belt at {q} feeds a new piece")
    # the bill and the numbers
    cnt = Counter(p.entity for p in plan.pieces)
    if dict(cnt) != {k: v for k, v in plan.bill.items() if k != kit.costs.explosive}:
        errs.append(f"the bill {plan.bill} differs from the pieces {dict(cnt)}")
    if plan.mover_count != cnt.get(kit.belt, 0):
        errs.append("mover_count is not the number of belt pieces")
    if plan.returned != dict(Counter(rm.entity for rm in plan.removed)):
        errs.append("returned is not the chests removed")
    if stock is not None:
        st = Stock.of(stock, kit.costs.explosive)
        errs += [f"the stock holds {st[k]} {k}, the plan needs {v}" for k, v in plan.bill.items() if st[k] < v]
    cap = _v_cap(kit)
    flow = min(ps.rate, cap)
    need = cs.rate
    if plan.kind == "run":
        carried, remaining = flow, need
    else:
        got = min(cap, sum(l.flow for l in world.links if l.dst == plan.dst))
        remaining = need * (1.0 - min(1.0, got / need if need > _EPS else 1.0))
        carried = max(0.0, min(flow, cap - got, remaining))
    if abs(plan.capacity - cap) > 1e-6 or abs(plan.carried - carried) > 1e-6:
        errs.append(f"capacity/carried {plan.capacity}/{plan.carried} differ from {cap}/{carried}")
    if abs(plan.fraction - (1.0 if remaining <= _EPS else min(1.0, carried / remaining))) > 1e-6:
        errs.append("fraction differs from carried over the consumer's remaining need")
    if carried <= _EPS:
        errs.append("the run carries nothing")
    return errs

def _v_power(world: ConnectWorld, plan: ConnectPlan, stock) -> list:
    errs: list = []
    kit, g = world.kit, world.grid
    gd, mv = kit.gd, kit.pole_mover
    if plan.kind != "power" or not (0 <= plan.dst.cell < len(world.cells)):
        return ["a power plan needs kind power and a cell"]
    cell = world.cells[plan.dst.cell]

    def prm(name):
        p = gd.poles.get(name)
        return (float(p["supply"]), float(p["wire"])) if p else (mv.supply, mv.wire)
    ys, xs = np.nonzero(g.own == int(Own.POLE))
    poles = {(int(x), int(y)): prm(g.proto_name(int(x), int(y))) for x, y in zip(xs, ys)}
    powered = dict(poles) if world.power_sources is None else {t: poles[t] for t in map(tuple, world.power_sources) if t in poles}
    if world.power_sources is not None:   # the powered network: the sources and every pole chained to them by wire
        todo = {t: v for t, v in poles.items() if t not in powered}
        moved = True
        while moved:
            moved = False
            for t, v in list(todo.items()):
                if any(math.hypot(t[0] - q[0], t[1] - q[1]) <= min(v[1], w[1]) + 1e-9 for q, w in powered.items()):
                    powered[t] = todo.pop(t)
                    moved = True

    def supplied(tile, net):
        return any(abs(tile[0] - q[0]) < w[0] + 0.5 - 1e-9 and abs(tile[1] - q[1]) < w[0] + 0.5 - 1e-9 for q, w in net.items())
    elec = [e for e in cell.entities if e.role != "pole" and _v_electric(kit, e.entity)]
    if not any(not any(supplied(t, powered) for t in e.tiles) for e in elec):
        errs.append("the cell has no unpowered electric entity")
    if not powered:
        errs.append("no powered pole to wire from")
    if tuple(p for r in plan.routes for p in r.pieces) != tuple(plan.pieces):
        errs.append("the pieces are not the pieces of the routes")
    net, gg = dict(powered), g
    slots = {tuple(s.tile) for c in world.cells for s in c.slots}
    for rt in plan.routes:
        errs += ["route: " + e for e in validate_route(gg, rt, mv, costs=kit.costs, sources=list(net))]
        for p in rt.pieces:
            if p.entity != mv.entity:
                errs.append(f"piece {p.entity} is not the pole mover {mv.entity}")
            if p.tile in slots:
                errs.append(f"the pole at {p.tile} stands on a port tile")
            if not any(math.hypot(p.x - q[0], p.y - q[1]) <= min(mv.wire, w[1]) + 1e-9 for q, w in net.items()):
                errs.append(f"the pole at {p.tile} is out of wire reach of every earlier powered pole")
            net[p.tile] = (mv.supply, mv.wire)
        gg = gg.with_route(rt)
    for e in elec:
        if not any(supplied(t, net) for t in e.tiles):
            errs.append(f"{e.entity} at {(e.x, e.y)} is still unpowered after the plan")
    n = len(plan.pieces)
    if plan.bill != {mv.entity: n} or plan.mover_count != n:
        errs.append("the bill or mover_count is not the pole count")
    if stock is not None and Stock.of(stock, kit.costs.explosive)[mv.entity] < n:
        errs.append(f"the stock holds fewer than {n} {mv.entity}")
    return errs


def validate_connect(world: ConnectWorld, plan: ConnectPlan, *, stock: Mapping | None = None) -> list:
    """An independent check of ``plan`` against ``world`` (see above): the run through the router's validator, the ports, the inserters' pickup and drop
    tiles from the prototype vectors, the chests removed, the items on every tile, the bill and the throughput numbers; for power the wire chain and the
    supply of every electric entity.  [] means valid."""
    return _v_power(world, plan, stock) if plan.kind == "power" else _v_belt(world, plan, stock)