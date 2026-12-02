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
  (``fluid_solver(world, target, stock) -> ConnectPlan``; slice Q's, not merged yet).
* ``ConnectPlan``: what is removed (``removed``: the depot chests at the two ports, a REMOVE-like step that the executor performs first), what is
  placed (``pieces`` in building order, arena encoding through ``placements``), the bill (``bill``: pieces of the mover and of the underground, cliff
  explosives), what goes back to the inventory (``returned``), clearings, the number of mover pieces (``mover_count``, which is ``connect_need``), and the
  throughput numbers (``capacity``, ``carried``, ``fraction``).
* ``NoConnect`` codes: ``unsupported`` (a fluid, an unknown target), ``no_target`` (no cell consumes it, or nothing needs power), ``fed`` (every
  consumer is fully fed, every cell is powered), ``no_source`` (no producer slot is free, no powered pole exists), ``mixed_slot`` (the only slots
  serve several items: one belt carries one item), ``mixed_items`` (a join onto a belt of another item), and the router's ``blocked_endpoint``,
  ``no_path``, ``stock`` (``needs`` is the item -> count the run consumes, so the executor knows what to craft) and ``conflict``.

Pure Python on ``WorldGrid``; nothing here reads, starts or needs the game.  Every number comes from the prototypes (``GameData``, the router's
movers, the cell kit's inserter reader) or from ``solvers/data/connect.json`` (with its source).  What is **[designed]** is named in
docs/SOLVER_CONNECT.md.  Not covered: splitters, lane logic, balancing, a belt of two items, fluids.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .. import paths
from .cells import CellKit, CellPlan, PortSlot
from .costs import INF, Mover, Stock
from .grid import DIRV, Own, Terrain, WorldGrid
from .router import Clearing, NoRoute, Piece, Route, find_pole_line, find_route, validate_route

Tile = tuple  # (x, y) in grid coordinates
DATA_DIR = Path(__file__).with_name("data")
POWER = "power"  # the last CONNECT target (spec.POWER_TARGET; a test keeps the two equal)
_EPS = 1e-9


class NoConnect(NoRoute):
    """No connection.  See the module docstring for the codes.  A ``NoRoute``, so that one ``except`` serves the router, the cells and this solver."""


# ------------------------------------------------------------------------------------------------------------ data
class ConnectKit:
    """The cell kit (``CellKit``: ``GameData``, the cell prototypes, rates, the cost model) plus what a run needs: the belt and pole movers and the
    belt's throughput from the belt prototype's speed.  ``lanes`` is how many lanes of a belt the solver counts on (1, **[designed]**: which lane an
    inserter loads is **[unverified]**)."""

    _cache: dict = {}

    def __init__(self, cells: CellKit, belt_speed: float, flow: Mapping, *, belt: str = "transport-belt", pole: str = "small-electric-pole", lanes: int = 1):
        if lanes not in (1, 2):
            raise ValueError("lanes is 1 or 2")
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

    @classmethod
    def from_layout(cls, layout, kit: ConnectKit, power_sources: Iterable | None = None) -> "ConnectWorld":
        """From a ``CellLayout`` (its grid already holds every cell)."""
        return cls(kit, layout.grid, tuple(layout.cells), (), None if power_sources is None else tuple((int(x), int(y)) for x, y in power_sources))


def plan_connect(world: ConnectWorld, target: str, *, stock: Mapping | None = None, fluid_solver: Callable | None = None) -> ConnectPlan:
    """The cheapest connection for ``target`` (see the module docstring).  ``stock``: item -> count, items not listed unlimited (as the router)."""
    raise NotImplementedError


def validate_connect(world: ConnectWorld, plan: ConnectPlan, *, stock: Mapping | None = None) -> list:
    """An independent check of ``plan`` against ``world`` (not sharing the planner's geometry helpers): [] means valid."""
    raise NotImplementedError


def apply_connect(world: ConnectWorld, plan: ConnectPlan) -> ConnectWorld:
    """The world after ``plan`` is built: chests removed, the run or the poles stamped, the link recorded."""
    raise NotImplementedError


def connect_masks(world: ConnectWorld, targets: Sequence[str], *, stock: Mapping | None = None, fluid_solver: Callable | None = None) -> ConnectMasks:
    """``connect_ok`` and ``connect_need`` for every target: plan each one from the current world; ``ok`` exactly when a plan exists, ``need`` its ``mover_count``."""
    raise NotImplementedError