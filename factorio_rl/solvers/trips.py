"""The trip planner, the inventory model and ``duration(job)`` (slice K of the scripted executor; docs/SOLVER_TRIPS.md).

``JobSpec`` says what a job has to do (stops with placements, deliveries, pick-ups, clearings and capsule throws; where the stockpile or chests are;
what is crafted by hand on the way).  ``plan_job`` turns it into ``JobPlan``: ordered ``steps.Step``s in trips of at most the character's
inventory (``GameData``: 80 slots, stack sizes from the items), each with its time; ``duration(job)`` is the plan's length in ticks.  A
scripted plan is complete when the job begins, so the scheduler knows the duration up front, and the simulator's duration table
(docs/SCRIPTED_EXECUTOR.md section 6) takes this function as its generator.

Pure Python; no game, no router call per trip.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from .steps import (GridMetric, Infeasible, Params, Step, StraightMetric, Tile, Timeline, Unreachable)

JOB_KINDS = ("build", "connect", "remove", "haul", "refuel", "rebuild")   # the row classes of the simulator's duration table


class InventoryError(Exception):
    """An inventory would exceed its slots or go below zero."""


class Inventory:
    """What the character carries: ``slots`` slots, each holding one item up to its stack size.  ``stack_of(item)`` is GameData's stack size.
    Counts may be fractional (expected yields); a stack is full at ``stack_of`` units and a partial stack takes a whole slot."""

    def __init__(self, slots: int, stack_of: Callable[[str], int], contents: Optional[Mapping] = None):
        self.slots, self.stack_of = int(slots), stack_of
        self.contents: dict = {}
        self.peak = 0
        for k, v in (contents or {}).items():
            self.add(k, v)

    @classmethod
    def for_character(cls, gd, params: Optional[Params] = None, contents: Optional[Mapping] = None) -> "Inventory":
        slots = params.slots if params is not None else int(gd.character["inventory_size"])
        return cls(slots, lambda item: stack_size(gd, item), contents)

    def slots_for(self, item: str, n: float) -> int:
        return int(math.ceil(n / self.stack_of(item) - 1e-9)) if n > 1e-9 else 0

    def used(self, extra: Optional[Mapping] = None) -> int:
        tot = dict(self.contents)
        for k, v in (extra or {}).items():
            tot[k] = tot.get(k, 0.0) + v
        return sum(self.slots_for(k, v) for k, v in tot.items())

    @property
    def free(self) -> int:
        return self.slots - self.used()

    def fits(self, item: str, n: float) -> bool:
        return self.used({item: n}) <= self.slots

    def max_fit(self, item: str) -> int:
        """How many more units of ``item`` fit now (whole units)."""
        have = self.contents.get(item, 0.0)
        s = self.stack_of(item)
        other = self.used() - self.slots_for(item, have)
        return max(0, int((self.slots - other) * s - have + 1e-9))

    def add(self, item: str, n: float) -> None:
        if n < -1e-9:
            raise ValueError("negative add")
        if self.used({item: n}) > self.slots:
            raise InventoryError(f"adding {n:g} {item} needs {self.used({item: n})} slots, inventory has {self.slots}")
        self.contents[item] = self.contents.get(item, 0.0) + n
        self.peak = max(self.peak, self.used())

    def remove(self, item: str, n: float) -> None:
        have = self.contents.get(item, 0.0)
        if n > have + 1e-6:
            raise InventoryError(f"removing {n:g} {item} but holding {have:g}")
        left = have - n
        if left <= 1e-9:
            self.contents.pop(item, None)
        else:
            self.contents[item] = left


def stack_size(gd, item: str) -> int:
    it = gd.items.get(item)
    if it is None or it.is_fluid or it.stack_size <= 0:
        raise Infeasible("capacity", f"{item!r} has no stack size (not a carriable item)")
    return int(it.stack_size)


# ---------------------------------------------------------------------------------------------------------------- the job description
@dataclass(frozen=True)
class Placement:
    """One entity to place: the ``item`` that is consumed, the tile, and the ``entity`` prototype when it differs from the item."""
    item: str
    x: float
    y: float
    entity: Optional[str] = None


@dataclass(frozen=True)
class Store:
    """A chest the character takes from and gives to.  ``contents`` None: unlimited (the executor crafts or restocks what is missing, as the
    router's ``Stock`` treats unlisted items); a mapping: exactly those counts, and a bill beyond them is ``Infeasible('stock')``."""
    tile: Tile
    contents: Optional[Mapping] = None


@dataclass(frozen=True)
class Stop:
    """Work at one place.  ``placements`` are placed in order (clearings and capsule throws first, as the tiles need them); ``give`` goes into a
    chest or machine there (refuel, restock); ``take`` is picked up there and carried to the home store (haul); ``clearings`` are trees and
    rocks (``router.Clearing`` or ``clearing.Clear``: x, y, proto, yields) the builder mines; ``capsule_tiles`` are cliff tiles to blow."""
    tile: Tile
    placements: tuple = ()
    give: Mapping = field(default_factory=dict)
    take: Mapping = field(default_factory=dict)
    clearings: tuple = ()
    capsule_tiles: tuple = ()


@dataclass(frozen=True)
class JobSpec:
    """What one job has to do.

    ``kind`` is one of ``JOB_KINDS``.  ``stops`` are visited nearest first from the stores.  ``home`` is the stockpile tile (also where yields and
    pick-ups go); ``start`` is where the character stands at the begin (default ``home``); ``stores`` are the chests items are taken from
    (default: one unlimited store at ``home``).  ``handcraft`` maps items of the bill to the count crafted by hand on the way instead of
    taken from a store (the hand-crafting plan is ``MacroCodec.hand_plan``, never copied).  ``return_home`` None takes ``Params.return_home``."""
    kind: str
    stops: tuple
    home: Tile = (0.0, 0.0)
    start: Optional[Tile] = None
    stores: tuple = ()
    handcraft: Mapping = field(default_factory=dict)
    return_home: Optional[bool] = None

    @classmethod
    def build(cls, site: Tile, placements, *, kind: str = "build", **kw) -> "JobSpec":
        """One site with ``placements`` (a build, connect, remove or rebuild job)."""
        return cls(kind=kind, stops=(Stop(tile=site, placements=tuple(placements), clearings=tuple(kw.pop("clearings", ())),
                                          capsule_tiles=tuple(kw.pop("capsule_tiles", ()))),), **kw)

    @classmethod
    def from_counts(cls, kind: str, site: Tile, bill: Mapping, *, clearings=(), capsule_tiles=(), **kw) -> "JobSpec":
        """A site with ``bill`` (item -> count) placed all at the site tile: the form the simulator's prior has (counts, a distance)."""
        pl = tuple(Placement(item, site[0], site[1]) for item, n in bill.items() for _ in range(int(n)))
        return cls.build(site, pl, kind=kind, clearings=clearings, capsule_tiles=capsule_tiles, **kw)

    @property
    def n_placements(self) -> int:
        return sum(len(s.placements) for s in self.stops)


@dataclass(frozen=True)
class TripPlan:
    """One trip: from the stores out to some stops and back.  ``load`` is what was taken (item -> count, direct items plus the ingredients of
    hand crafts), ``peak_slots`` the most slots the replay saw in use (never above ``slots``), ``t0`` and ``end`` the ticks it spans."""
    index: int
    load: Mapping
    stops: tuple
    peak_slots: int
    slots: int
    t0: int
    end: int


@dataclass(frozen=True)
class JobPlan:
    """The plan of one job: ``steps`` (both tracks, in start order), ``trips``, and ``ticks``, the job's length: the tick the builder finishes.
    ``log_fields()`` gives the numbers ``logi-job/2`` records."""
    job: JobSpec
    params: Params
    steps: tuple
    trips: tuple
    ticks: int
    metric: object = None

    def total(self, kind: str, what: str = "ticks", track: str = "builder") -> float:
        return sum(getattr(s, what) for s in self.steps if s.kind == kind and s.track == track)

    @property
    def walk_ticks(self) -> int:
        return int(self.total("walk"))

    @property
    def walk_tiles(self) -> float:
        return float(self.total("walk", "tiles"))

    @property
    def n_trips(self) -> int:
        return len(self.trips)

    def log_fields(self) -> dict:
        n_clear = int(self.total("mine", "count"))
        return {"kind": self.job.kind, "ticks": int(self.ticks), "walk_ticks": self.walk_ticks, "walk_tiles": round(self.walk_tiles, 3),
                "trips": self.n_trips, "placements": int(self.total("place", "count")), "removed": int(self.total("pick", "count")),
                "clearing": n_clear, "throws": int(self.total("throw", "count"))}


def plan_job(job: JobSpec, gd, *, params: Optional[Params] = None, metric=None, codec=None, grid=None) -> JobPlan:
    """Plan ``job``: trips, steps, times.  ``metric`` (anything with ``walk(a, b) -> tiles``) wins over ``grid``; with neither, walks are
    ``Params.path_ratio`` times the straight line.  ``codec`` is a ``MacroCodec`` (built from the default spec when hand crafts are asked and
    none is given).  Raises ``Infeasible`` or ``steps.Unreachable``."""
    raise NotImplementedError("slice K: plan_job is filled in by the next commit")


def duration(job: JobSpec, gd, *, params: Optional[Params] = None, metric=None, codec=None, grid=None) -> int:
    """The job's length in game ticks (see ``plan_job``): the number the scheduler's ``builder_busy`` and the simulator's duration table use."""
    return plan_job(job, gd, params=params, metric=metric, codec=codec, grid=grid).ticks