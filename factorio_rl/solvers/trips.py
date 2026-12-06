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
import os
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from .clearing import as_clear, capsule_item, capsule_steps, capsule_tiles_for, clearing_steps, nearest_first
from .steps import GridMetric, Infeasible, Params, Step, StraightMetric, Tile, Timeline, Unreachable

VALIDATE_ENV = "FACTORIO_RL_VALIDATE_PLANS"   # when set (the tests' conftest sets it for the whole session), ``plan_job`` checks every plan it makes with ``validate_plan``
VALIDATION: dict = {"plans": 0, "on_grid": 0, "mine_on_grid": 0, "throw_on_grid": 0, "failures": []}   # what that check has seen (reported by the conftest)


class PlanInvalid(AssertionError):
    """``plan_job`` made a plan that ``validate_plan`` refuses (only raised when ``VALIDATE_ENV`` is set)."""


def chest_centre(tile, entity, gd) -> tuple:
    """The centre of a chest, furnace or machine whose top-left tile is ``tile``: the tile plus half its footprint (``GameData.tile_sizes``; one tile
    for ``entity`` None).  The reach to a chest is measured to this point, not to the tile's corner (issue 21, T4)."""
    w, h = (gd.tile_sizes.get(entity) or (1, 1)) if entity else (1, 1)
    return (float(tile[0]) + w / 2.0, float(tile[1]) + h / 2.0)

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
def _turn(box, direction) -> tuple:
    """A box (x0, y0, x1, y1) about an entity's centre turned ``direction`` quarter turns clockwise (0 north, 1 east, 2 south, 3 west: the arena's headings); None: as given."""
    x0, y0, x1, y1 = box
    for _ in range(0 if direction is None else int(direction) % 4):
        x0, y0, x1, y1 = -y1, x0, -y0, x1
    return (x0, y0, x1, y1)


def _footprint(entity: str, direction, gd) -> tuple:
    """(w, h) tiles the entity covers, from the data file's sizes (north), swapped for an east or west heading."""
    w, h = gd.tile_sizes.get(entity) or gd.footprints.get(entity, (1, 1))
    return (h, w) if direction is not None and int(direction) % 2 else (w, h)


def _box_tiles(box) -> set:
    """The tiles whose area a box (x0, y0, x1, y1 in grid coordinates) overlaps with positive area."""
    return {(x, y) for x in range(int(math.floor(box[0] + 1e-7)), int(math.ceil(box[2] - 1e-7)))
            for y in range(int(math.floor(box[1] + 1e-7)), int(math.ceil(box[3] - 1e-7)))}


def own_small_boxes(grid, gd) -> dict:
    """``{tile: (x0, y0, x1, y1)}`` in grid coordinates of the tiles an own entity of ONE tile that closes to the character (a pole, a chest, an inserter, a pipe) fills in
    the grid, with the entity's true collision box about the tile's centre (the data file's: a pole 0.3 wide).  The grid blocks the whole tile (nothing may be placed on it),
    the character walks up to the box.  Machines of several tiles are not here: their tiles stay blocked as a whole."""
    out: dict = {}
    if grid is None or getattr(grid, "own", None) is None:
        return out
    import numpy as np
    from .grid import Own, Terrain
    hard = [int(t) for t in (Terrain.WATER, Terrain.CLIFF, Terrain.ROCK, Terrain.FOREIGN, Terrain.ENEMY, Terrain.UNEXPLORED)]
    mask = np.isin(grid.own, [int(o) for o in (Own.PIPE, Own.PIPE_UG, Own.POLE, Own.OTHER)]) & ~np.isin(grid.terrain, hard)
    for y, x in zip(*np.nonzero(mask)):
        nm = grid.proto_name(int(x), int(y))
        b = solid_box(nm, gd) if nm else None
        if b is None or tuple(gd.tile_sizes.get(nm) or gd.footprints.get(nm, (1, 1))) != (1, 1):
            continue
        out[(int(x), int(y))] = (int(x) + 0.5 + b[0], int(y) + 0.5 + b[1], int(x) + 0.5 + b[2], int(y) + 0.5 + b[3])
    return out


def solid_box(entity: str, gd, direction=None) -> Optional[tuple]:
    """The box (x0, y0, x1, y1 about its centre) a placed ``entity`` closes to the character, or None where the character walks over it.  Both come from the dump
    through ``GameData``: ``collision_boxes`` (a chest 0.7 wide, an inserter 0.3, a furnace 1.4 ...) and ``blocks_character`` (the collision mask of the prototype or the
    default of its type; belts, splitters, pipes to ground are walked over).  The direction of a placement is not known here: a box that is not square is taken as the
    square that holds it turned either way; given ``direction`` (0 to 3 quarter turns clockwise from north) the box is turned as the placement is (issue 42, 7-V3)."""
    if not gd.blocks_character(entity):
        return None
    b = gd.collision_boxes.get(entity)
    if b is None:
        w, h = _footprint(entity, direction, gd)          # no box in the dump: the whole footprint
        return (-w / 2.0, -h / 2.0, w / 2.0, h / 2.0)
    (x0, y0), (x1, y1) = b
    if direction is not None:
        return _turn((x0, y0, x1, y1), direction)
    if abs((x1 - x0) - (y1 - y0)) > 1e-9:
        r = max(abs(x0), abs(y0), abs(x1), abs(y1))
        return (-r, -r, r, r)
    return (x0, y0, x1, y1)


def _placement_box(p, gd) -> tuple:
    """(x0, y0, x1, y1) in grid coordinates of what a placement closes to a tree: the entity's collision box as the data gives it (the orientation of its footprint (w, h)), else its tile footprint."""
    ent = p.entity or p.item
    b = gd.collision_boxes.get(ent)
    if b is None:
        w, h = _footprint(ent, p.direction, gd)
        return (p.x - w / 2.0, p.y - h / 2.0, p.x + w / 2.0, p.y + h / 2.0)
    x0, y0, x1, y1 = _turn((b[0][0], b[0][1], b[1][0], b[1][1]), p.direction)          # as the data gives it, turned as the placement is
    return (p.x + x0, p.y + y0, p.x + x1, p.y + y1)


def _overlaps(tree_box, tree_xy, box) -> bool:
    tx0, ty0, tx1, ty1 = tree_box
    return (tree_xy[0] + tx0 < box[2] - 1e-7 and tree_xy[0] + tx1 > box[0] + 1e-7 and tree_xy[1] + ty0 < box[3] - 1e-7 and tree_xy[1] + ty1 > box[1] + 1e-7)


def step_off(tl, entity: str, x: float, y: float, gd, later=(), direction=None) -> None:
    """The builder stands where the entity goes, or where it would be cut off by it: the game refuses a placement on the character, and the character may not stay
    inside what it places.  The walks start from the character's point, step to the inside of its tile (``hw`` from the edges) and go on over tile centres, so the
    character is cut off when the entity's box (enlarged by the character's half width) holds the point, that inner point or the tile's centre, or lies across
    the first two moves.  Walk before the placement to the nearest point just outside the box that is not cut off and that the character can stand on; the character
    clear of the box already, or an entity it can walk over: nothing to do.  ``later``: (entity, x, y[, direction]) of the placements still to come in the job: the point is
    chosen outside their boxes too when it can be (a stand beside the next placement only moves the same problem on), else outside this one's only."""
    box = solid_box(entity, gd, direction)
    if box is None:
        return
    hw = float(gd.character["collision_half_width"])
    tol = 3e-6                                               # the walks treat a tangent as blocked
    arr = float(getattr(getattr(tl, "params", None), "arrival_tol", 0.0))      # the executor's walk ends up to this far short of its end (macro_builder.lua tol_end): the stand is kept that far outside the box

    def enlarged(ent, ex, ey, ed=None):
        bx = solid_box(ent, gd, ed)
        if bx is None:
            return None
        return (ex + bx[0] - hw - tol - arr, ey + bx[1] - hw - tol - arr, ex + bx[2] + hw + tol + arr, ey + bx[3] + hw + tol + arr)

    def inside(q, B) -> bool:
        return B[0] < q[0] < B[2] and B[1] < q[1] < B[3]

    def across(p, q, B) -> bool:                             # does the open segment p to q pass through the box?
        lo, hi = 0.0, 1.0
        for a, d, A, C in ((p[0], q[0] - p[0], B[0], B[2]), (p[1], q[1] - p[1], B[1], B[3])):
            if abs(d) < 1e-12:
                if not A < a < C:
                    return False
            else:
                t0, t1 = (A - a) / d, (C - a) / d
                lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
        return hi - lo > 1e-12

    def cut_off(pt, B) -> bool:
        tx, ty = math.floor(pt[0] + 1e-9), math.floor(pt[1] + 1e-9)
        inner = (min(max(pt[0], tx + hw), tx + 1.0 - hw), min(max(pt[1], ty + hw), ty + 1.0 - hw))
        pts = [tuple(pt), inner, (tx + 0.5, ty + 0.5)]
        return any(inside(q, B) for q in pts) or any(across(a, b, B) for a, b in zip(pts, pts[1:]))

    X0, Y0, X1, Y1 = mine = enlarged(entity, x, y, direction)
    px, py = tl.pos
    if not cut_off((px, py), mine):
        return
    nxt = [bb for bb in (enlarged(t[0], t[1], t[2], t[3] if len(t) > 3 else None) for t in later) if bb is not None]
    stand = getattr(tl.metric, "can_stand", None)
    for others in (nxt, []):                                 # outside the placements to come as well first, then this one's box only
        for extra in (0.08, 0.5, 1.0, 1.6, 2.4, 3.4):        # nearest first: just outside the box, then a step further out (7-P3: a ring of trees leaves few stands)
            xs, ys = (X0 - extra, x, X1 + extra), (Y0 - extra, y, Y1 + extra)
            ring = {(X0 - extra + (X1 - X0 + 2 * extra) * f, Y0 - extra + (Y1 - Y0 + 2 * extra) * g_) for f in (0, .125, .25, .375, .5, .625, .75, .875, 1)
                    for g_ in (0, .125, .25, .375, .5, .625, .75, .875, 1) if f in (0, 1) or g_ in (0, 1)}      # the whole boundary, not the corners and the middles only
            for c in sorted(({(a, b) for a in xs for b in ys if (a, b) != (x, y)} | ring), key=lambda q: math.hypot(q[0] - px, q[1] - py)):
                if cut_off(c, mine) or any(cut_off(c, bb) for bb in others) or (stand is not None and not stand(c[0], c[1], hw)):
                    continue
                try:
                    tl.walk_to(c, 0.05, note="side")
                except Unreachable:
                    continue
                return
        if not nxt:
            return


@dataclass(frozen=True)
class Placement:
    """One entity to place: the ``item`` that is consumed, the tile, and the ``entity`` prototype when it differs from the item."""
    item: str
    x: float
    y: float
    entity: Optional[str] = None
    direction: Optional[int] = None      # 0 north, 1 east, 2 south, 3 west (the arena's headings); None: not known, a box that is not square is taken as the square that holds it turned either way


@dataclass(frozen=True)
class Store:
    """A chest the character takes from and gives to.  ``contents`` None: unlimited (the executor crafts or restocks what is missing, as the
    router's ``Stock`` treats unlisted items); a mapping: exactly those counts, and a bill beyond them is ``Infeasible('stock')``."""
    tile: Tile
    contents: Optional[Mapping] = None
    entity: Optional[str] = None      # the chest's prototype (its footprint centres the reach; None: one tile)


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
    entity: Optional[str] = None      # what stands at ``tile`` for ``give`` and ``take`` (a furnace, a chest): its footprint centres the reach; None: one tile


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
    reorder: bool = False         # order each stop's placements nearest first (default: keep the order given)
    stop_order: str = "nearest"   # "nearest": stops visited nearest first from the stores (straight lines); "given": in the order of ``stops``
    home_entity: Optional[str] = None   # what stands at ``home`` (None: a one-tile chest); ``Store.tile``, ``Stop.tile`` and ``home`` are TILE NUMBERS, the reach is to the footprint centre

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
    walk_tiles: float = 0.0       # path length walked on this trip, out and back
    straight_tiles: float = 0.0   # the straight-line distance of the same walks (sum over the walk steps)
    return_walk_ticks: int = 0    # the walks back to the stockpile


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
    end_pos: Tile = (0.0, 0.0)     # where the character stands when the job ends (the next job starts here)
    gd: object = None              # the game data and the grid the plan was made with (``validate_plan`` reads them when it is not given its own)
    grid: object = None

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
        ret = sum(s.ticks for s in self.steps if s.kind == "walk" and s.note == "to the stockpile")
        return {"kind": self.job.kind, "ticks": int(self.ticks), "walk_ticks": self.walk_ticks, "walk_tiles": round(self.walk_tiles, 3),
                "return_walk_ticks": int(ret), "wait_ticks": int(self.total("wait")),
                "walk_straight_tiles": round(sum(t.straight_tiles for t in self.trips), 3),
                "trips": self.n_trips, "placements": int(self.total("place", "count")), "removed": int(self.total("pick", "count")),
                "clearing": n_clear, "throws": int(self.total("throw", "count"))}




# ---------------------------------------------------------------------------------------------------------------- hand crafts
class _Crafts:
    """Hand-craft arithmetic.  The planner is ``MacroCodec.hand_plan`` (factorio_rl/spec.py): called, never copied.  Intermediates are crafted
    when the stores do not hold them; the leaves (items with no hand recipe) come from the stores."""

    def __init__(self, gd, codec, stores_state: list):
        import torch
        self.torch = torch
        if codec is None:
            from ..spec import MacroCodec, MacroSpec
            codec = MacroCodec(MacroSpec(gd))
        self.c, self.s = codec, codec.spec
        n = self.s.n_items
        self.n, self.stores = n, stores_state
        self.refresh()

    def refresh(self) -> None:
        """Re-read what the stores hold NOW (call at the start of every trip: earlier trips have taken from them) and drop the cache."""
        torch = self.torch
        unlimited = any(st["left"] is None for st in self.stores)
        stock = torch.zeros(1, self.n)
        for name, i in self.s.item_index.items():
            leaf = int(self.c.item_hand[i]) < 0
            have = sum(float(st["left"].get(name, 0.0)) for st in self.stores if st["left"] is not None)
            stock[0, i] = 1e9 if (leaf and unlimited) else have
        self.stock = stock.to(getattr(self.c, "device", "cpu"))
        self.cache: dict = {}

    def trip(self, crafted: dict) -> dict:
        """{item: (consume, gain, seconds, crafts)} for the hand crafts ``crafted`` ({item: units}) of ONE trip, planned one after the other against
        the stores' current contents: what an earlier item of the trip uses up is not there for the next."""
        key = tuple(sorted((k, int(v)) for k, v in crafted.items() if v > 0))
        got = self.cache.get(key)
        if got is not None:
            return got
        stock = self.stock.clone()
        out = {}
        for item, n in key:
            con, gain, secs, k = self._one(item, n, stock)
            out[item] = (con, gain, secs, k)
            for name, c in con.items():
                i = self.s.item_index[name]
                stock[0, i] = max(0.0, float(stock[0, i]) - c)
        self.cache[key] = out
        return out

    def _one(self, item: str, n: int, stock):
        """(consume {item: n}, gain {item: n}, seconds, units) of crafting ``n`` of ``item`` by hand with everything it needs, from ``stock``."""
        torch, c, s = self.torch, self.c, self.s
        ix = s.item_index.get(item)
        h = int(c.item_hand[ix]) if ix is not None else -1
        if h < 0:
            raise Infeasible("handcraft", f"{item!r} has no hand recipe")
        out = float(torch.as_tensor(c.hand_out[h])[ix])
        k = int(math.ceil(n / out - 1e-6))
        dev = stock.device
        need = (torch.as_tensor(c.hand_in[h]).float().to(dev) * k).view(1, 1, -1)
        ok_h = torch.ones(1, len(s.hand), dtype=torch.bool, device=dev)
        feas, consume, extra, secs = c.hand_plan(stock, need, ok_h)
        if not bool(feas[0, 0]):
            # what is missing: run the plan again with unlimited leaves and compare with what the stores hold
            free = stock.clone()
            for name, i in s.item_index.items():
                if int(c.item_hand[i]) < 0:
                    free[0, i] = 1e9
            feas2, cons2, _, _ = c.hand_plan(free, need, ok_h)
            if not bool(feas2[0, 0]):
                raise Infeasible("handcraft", f"cannot hand craft {n} {item}: an ingredient has no recipe")
            names = list(s.items)
            short = {names[i]: float(cons2[0, 0, i]) - float(stock[0, i]) for i in range(len(names))
                     if int(c.item_hand[i]) < 0 and float(cons2[0, 0, i]) - float(stock[0, i]) > 1e-9}
            raise Infeasible("stock", f"the stores lack ingredients to hand craft {n} {item}: " + ", ".join(f"{k} short {v:g}" for k, v in sorted(short.items())), short)
        seconds = float(secs[0, 0]) + k * float(torch.as_tensor(c.hand_time[h]))
        gain_v = extra[0, 0] + k * torch.as_tensor(c.hand_out[h]).float().to(dev)
        names = list(s.items)
        con = {names[i]: float(consume[0, 0, i]) for i in range(len(names)) if float(consume[0, 0, i]) > 1e-9}
        gain = {names[i]: float(gain_v[i]) for i in range(len(names)) if float(gain_v[i]) > 1e-9}
        return (con, gain, seconds, k)


# ---------------------------------------------------------------------------------------------------------------- the trip fill
class _Work:
    """The work left at one stop."""

    def __init__(self, stop: Stop, idx: int, gd, params: Params, reorder: bool, origin: Tile, grid=None):
        self.stop, self.idx = stop, idx
        self.x, self.y = chest_centre(stop.tile, stop.entity, gd)
        pl = list(stop.placements)
        self.pl = nearest_first(pl, origin) if reorder else pl
        self.give = {k: float(v) for k, v in stop.give.items() if v > 0}
        self.take = {k: float(v) for k, v in stop.take.items() if v > 0}
        self.clears = []
        seen_ids = set()                                    # a multi-tile rock listed once per tile (or twice by two callers) is mined once (issue 42, T8)
        for c in (as_clear(c, gd, params, grid) for c in stop.clearings):
            if int(c.entity_id) > 0 and int(c.entity_id) in seen_ids:
                continue
            seen_ids.add(int(c.entity_id))
            self.clears.append(c)
        table = getattr(grid, "trees", ()) or ()
        if table and stop.placements:                       # a tile can hold two trees, the grid keeps one id per tile: the table is the source (issue 21, T7)
            from .clearing import clearings_in
            have = {int(getattr(c, "entity_id", -1)) for c in self.clears}
            no_id = {}                                       # the clearings the job lists with no id, by prototype and point: each stands for one tree of the table (7-P4)
            for c in self.clears:
                if int(getattr(c, "entity_id", -1)) <= 0:
                    k = (c.proto, round(float(c.x), 6), round(float(c.y), 6))
                    no_id[k] = no_id.get(k, 0) + 1
            tiles = set()
            for p in stop.placements:
                w, h = _footprint(p.entity or p.item, p.direction, gd)
                tiles |= {(x, y) for x in range(int(math.floor(p.x - w / 2 + 1e-7)), int(math.ceil(p.x + w / 2 - 1e-7)))
                          for y in range(int(math.floor(p.y - h / 2 + 1e-7)), int(math.ceil(p.y + h / 2 - 1e-7)))}
                tiles |= _box_tiles(_placement_box(p, gd))          # a box that leaves its footprint (the offshore pump's) touches trees on the tiles beside it (7-P2)
            from .trees import box_of
            boxes = [_placement_box(p, gd) for p in stop.placements]
            for c in clearings_in(grid, sorted(tiles), gd, params):
                if c.kind == "tree" and not any(_overlaps(box_of(c.proto), (c.x, c.y), b) for b in boxes):
                    continue                                # the tree touches a tile of the footprint but not the machine's collision box: the game places over it (issue 42, sixth review)
                k = (c.proto, round(float(c.x), 6), round(float(c.y), 6))
                if no_id.get(k, 0) > 0 and int(c.entity_id) not in have:
                    no_id[k] -= 1
                    continue
                if int(c.entity_id) not in have:
                    self.clears.append(c)
                    have.add(int(c.entity_id))
        foot = set()                                        # the cliff tiles under the placements must be blown too, however thick the wall (issue 42, T4)
        for p in stop.placements:
            w, h = _footprint(p.entity or p.item, p.direction, gd)
            foot |= {(x, y) for x in range(int(math.floor(p.x - w / 2 + 1e-7)), int(math.ceil(p.x + w / 2 - 1e-7)))
                     for y in range(int(math.floor(p.y - h / 2 + 1e-7)), int(math.ceil(p.y + h / 2 - 1e-7)))}
        self.caps = list(capsule_tiles_for(grid, stop.capsule_tiles, sorted(foot), float((getattr(gd, "cliff", None) or {}).get("radius", 0.0))))
        self.cleared, self.thrown = not self.clears, not self.caps

    def pending(self) -> bool:
        return bool(self.pl or self.give or self.take or not self.cleared or not self.thrown)


class _Act:
    """What one trip does at one stop."""

    def __init__(self, work: _Work):
        self.w, self.pl, self.give, self.take, self.clear, self.throw = work, [], {}, {}, False, False


class _Trip:
    def __init__(self):
        self.direct, self.crafted, self.yields, self.picks, self.acts = {}, {}, {}, {}, []

    def snap(self):
        return (dict(self.direct), dict(self.crafted), dict(self.yields), dict(self.picks))

    def restore(self, s):
        self.direct, self.crafted, self.yields, self.picks = (dict(x) for x in s)


def _bump(d: dict, k: str, n: float) -> None:
    d[k] = d.get(k, 0.0) + n


class _Planner:
    def __init__(self, job: JobSpec, gd, params: Params, metric, codec, grid=None, reserve: int = 0):
        self.job, self.gd, self.params, self.metric = job, gd, params, metric
        self.grid = grid if grid is not None else getattr(metric, "grid", None)     # the extent of a multi-tile rock comes from it (T1)
        self.home_c = chest_centre(job.home, job.home_entity, gd)
        self.inv = Inventory.for_character(gd, params)
        self.reserve = int(reserve)     # slots the loads leave free for the wood of a tree a walk mines in the way (plan_job asks for one only when a plan without it overflows)
        stores = job.stores or (Store(job.home, None, job.home_entity),)
        self.stores = [{"store": st, "left": None if st.contents is None else {k: float(v) for k, v in st.contents.items()}} for st in stores]
        self.remove = job.kind == "remove"
        self.crafts: Optional[_Crafts] = None
        self.codec = codec
        self.craft_left = {k: int(v) for k, v in job.handcraft.items() if v > 0}
        if self.craft_left:
            self.crafts = _Crafts(gd, codec, self.stores)

    # ---- slot bound of a partly filled trip (an upper bound of the peak; the replay verifies the real peak)
    def bound(self, T: _Trip) -> int:
        inv = self.inv
        A, B = dict(T.direct), dict(T.direct)
        for item, (con, gain, _, _) in (self.crafts.trip(T.crafted).items() if T.crafted else ()):
            n = T.crafted[item]
            _bump(A, item, -n)
            for i, c in con.items():
                _bump(A, i, c)
            for i, g in gain.items():
                _bump(B, i, g - (n if i == item else 0.0))   # surplus and by-products stay; the n crafted units are already in direct
        for i, v in T.yields.items():
            _bump(B, i, v)
        for i, v in T.picks.items():
            _bump(B, i, v)
        return max(inv.used(A), inv.used(B))

    def fits(self, T: _Trip) -> bool:
        return self.bound(T) <= self.inv.slots - self.reserve

    def add_unit(self, T: _Trip, item: str, n: float = 1.0) -> bool:
        snap = T.snap()
        if self.remove:
            _bump(T.picks, item, n)
        else:
            _bump(T.direct, item, n)
            can = self.craft_left.get(item, 0) - T.crafted.get(item, 0)
            if can > 0:
                _bump(T.crafted, item, min(n, can))
        if self.fits(T):
            return True
        T.restore(snap)
        return False

    def add_many(self, T: _Trip, item: str, n: float) -> float:
        """Add up to ``n`` units of a divisible item (largest count that fits, by bisection); returns how many went in."""
        lo, hi = 0, int(math.ceil(n - 1e-9))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            snap = T.snap()
            ok = self.add_unit(T, item, mid)
            T.restore(snap)
            lo, hi = (mid, hi) if ok else (lo, mid - 1)
        if lo > 0:
            self.add_unit(T, item, lo)
        return float(min(lo, n))

    def fill(self, order: list) -> _Trip:
        T, p = _Trip(), self.params
        if self.crafts is not None:
            self.crafts.refresh()            # plan this trip's crafts against what the stores hold now
        cap = capsule_item(self.gd) if any(w.caps for w in order) else None
        for w in order:
            if not w.pending():
                continue
            act = _Act(w)
            snap0 = T.snap()
            done = True
            if not w.cleared:
                for c in w.clears:
                    for item, n in c.yields:
                        _bump(T.yields, item, n)
                if not self.fits(T):
                    T.restore(snap0)
                    if not T.acts:
                        raise Infeasible("capacity", "the yield of one stop's clearing does not fit the inventory")
                    return T
                act.clear = True
                w.cleared = True
            if not w.thrown:
                snap = T.snap()
                _bump(T.direct, cap, float(len(w.caps)))
                if not self.fits(T):
                    T.restore(snap)
                    if not T.acts and not act.clear:
                        raise Infeasible("capacity", "the capsules of one stop do not fit the inventory")
                    done = False
                else:
                    act.throw = True
                    w.thrown = True
            if done:
                while w.pl:
                    pl = w.pl[0]
                    if not self.add_unit(T, pl.item, 1.0):
                        done = False
                        break
                    act.pl.append(pl)
                    w.pl.pop(0)
            if done:
                for item, n in list(w.give.items()):
                    got = self.add_many(T, item, n)
                    if got > 0:
                        act.give[item] = got
                        w.give[item] = n - got
                        if w.give[item] <= 1e-9:
                            del w.give[item]
                    if got < n - 1e-9:
                        done = False
                        break
            if done:
                for item, n in list(w.take.items()):
                    snap = T.snap()
                    _bump(T.picks, item, n)
                    if self.fits(T):
                        act.take[item] = n
                        del w.take[item]
                    else:
                        T.restore(snap)
                        lo, hi = 0, int(math.ceil(n - 1e-9))
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            s2 = T.snap()
                            _bump(T.picks, item, mid)
                            ok = self.fits(T)
                            T.restore(s2)
                            lo, hi = (mid, hi) if ok else (lo, mid - 1)
                        if lo > 0:
                            _bump(T.picks, item, lo)
                            act.take[item] = float(lo)
                            w.take[item] = n - lo
                        done = False
                        break
            if act.pl or act.give or act.take or act.clear or act.throw:
                T.acts.append(act)
            if not done:
                return T
        return T


    # ---- the job
    def run(self) -> JobPlan:
        reset = getattr(self.metric, "reset", None)
        if reset is not None:
            reset()
        try:
            return self._run()
        finally:
            if reset is not None:
                reset()          # what the plan cleared (T6) is the plan's own: a metric shared by several jobs starts each on the grid as given

    def _run(self) -> JobPlan:
        job, p, gd = self.job, self.params, self.gd
        if job.kind == "remove" and job.handcraft:
            raise ValueError("a remove job crafts nothing")
        start = job.start if job.start is not None else job.home
        check_start = getattr(self.metric, "check_start", None)
        if check_start is not None:
            check_start(start, own_small=own_small_boxes(self.grid, gd))          # T5: a start outside the grid or on blocked ground is refused, not walked straight
        tl = Timeline(p, self.metric, start)
        works = [_Work(s, i, gd, p, job.reorder, self.stores[0]["store"].tile, self.grid) for i, s in enumerate(job.stops)]
        demand: dict = {}
        for w in works:
            for pl in w.pl:
                _bump(demand, pl.item, 1.0)
            for k, v in w.give.items():
                _bump(demand, k, v)
        for k, v in self.craft_left.items():
            if v > demand.get(k, 0.0) + 1e-9:
                raise ValueError(f"handcraft asks {v} {k} but the bill needs {demand.get(k, 0.0):g}")
        if self.craft_left:
            self.crafts.trip(self.craft_left)   # the whole craft, pooled, against the stores first: a shortage is reported for the whole bill, not for a partial trip
        rh = p.return_home if job.return_home is None else bool(job.return_home)
        if job.stop_order not in ("nearest", "given"):
            raise ValueError("stop_order is 'nearest' or 'given'")
        order = nearest_first(works, self.stores[0]["store"].tile) if job.stop_order == "nearest" else list(works)
        trips: list = []
        k = 0
        while any(w.pending() for w in order):
            tl.trip = k
            T = self.fill(order)
            if not T.acts:
                raise Infeasible("capacity", "no unit of the remaining work fits the inventory")
            t_start = tl.t
            loaded = self.execute(tl, T)
            more = any(w.pending() for w in order)
            def _dump() -> dict:
                d: dict = {}
                for st in tl.steps:                   # what the trip's mines really took (clearings and the trees a walk had to take out of its way), once each (P2, P8)
                    if st.kind == "mine" and st.trip == k:
                        for i, v in st.gain:
                            _bump(d, i, float(v))
                for i, v in T.picks.items():
                    _bump(d, i, v)
                for i, v in loaded["surplus"].items():
                    _bump(d, i, v)
                return d
            dump = _dump()
            if more or rh:
                if dump or rh:
                    tl.walk_to(self.home_c, p.chest_reach, note="to the stockpile")
                    dump = _dump()                    # the walk home can mine trees too (P8): their wood goes to the stockpile with the rest
                if dump:
                    first = True
                    for i, v in sorted(dump.items()):
                        tl.add("give", p.transfer_ticks if first else 0, item=i, count=v, to=self.home_c, note="to the stockpile", reach=p.chest_reach)
                        first = False
            trips.append((k, loaded["taken"], tuple(a.w.idx for a in T.acts), t_start, tl.t))
            k += 1
        steps = tuple(sorted(tl.steps, key=lambda s: s.t0))
        peaks, _ = replay(steps, gd, p)
        def walks(i):
            w = [s for s in steps if s.kind == "walk" and s.trip == i]
            return (sum(s.tiles for s in w), sum(math.hypot(s.to[0] - s.at[0], s.to[1] - s.at[1]) for s in w),
                    sum(s.ticks for s in w if s.note == "to the stockpile"))
        tps = tuple(TripPlan(index=i, load=load, stops=st, peak_slots=peaks.get(i, 0), slots=self.inv.slots, t0=a, end=b,
                             walk_tiles=walks(i)[0], straight_tiles=walks(i)[1], return_walk_ticks=walks(i)[2])
                    for i, load, st, a, b in trips)
        return JobPlan(job=job, params=p, steps=steps, trips=tps, ticks=tl.t, metric=self.metric, end_pos=tl.pos, gd=gd, grid=self.grid)

    def allocate(self, taken: dict, pos: Tile) -> list:
        """Split ``taken`` over the stores: nearest store first (straight lines).  Returns [(store index, {item: n})]; raises ``Infeasible('stock')``."""
        # nearest first; on a tie (to 1e-9) the store with the smaller tile x, then y, so the order the caller lists the stores in does not decide (issue 42, T8)
        order = sorted(range(len(self.stores)), key=lambda i: (round(math.hypot(self.stores[i]["store"].tile[0] - pos[0],
                                                                               self.stores[i]["store"].tile[1] - pos[1]), 9),
                                                               self.stores[i]["store"].tile[0], self.stores[i]["store"].tile[1], i))
        got: dict = {}
        short: dict = {}
        for item, n in sorted(taken.items()):
            left = n
            for i in order:
                if left <= 1e-9:
                    break
                have = self.stores[i]["left"]
                take = left if have is None else min(left, have.get(item, 0.0))
                if take > 1e-9:
                    got.setdefault(i, {})[item] = got.get(i, {}).get(item, 0.0) + take
                    left -= take
            if left > 1e-9:
                short[item] = left
        if short:
            raise Infeasible("stock", "the stores do not hold the bill: " + ", ".join(f"{k} short {v:g}" for k, v in sorted(short.items())), short)
        for i, d in got.items():
            have = self.stores[i]["left"]
            if have is not None:
                for item, n in d.items():
                    have[item] = have.get(item, 0.0) - n
        return sorted(got.items())
    def execute(self, tl: Timeline, T: _Trip) -> dict:
        p, gd = self.params, self.gd
        taken = {i: n - T.crafted.get(i, 0.0) for i, n in T.direct.items() if n - T.crafted.get(i, 0.0) > 1e-9}
        vecs = {}
        surplus: dict = {}
        for item, (con, gain, secs, _) in (self.crafts.trip(T.crafted).items() if T.crafted else ()):
            n = T.crafted[item]
            vecs[item] = (con, gain, secs)
            for i, c in con.items():
                _bump(taken, i, c)
            for i, g in gain.items():
                if g - (n if i == item else 0.0) > 1e-9:
                    _bump(surplus, i, g - (n if i == item else 0.0))
        visits = list(self.allocate(taken, tl.pos))
        while visits:
            j = min(range(len(visits)), key=lambda q: (round(math.hypot(self.stores[visits[q][0]]["store"].tile[0] - tl.pos[0],
                                                                        self.stores[visits[q][0]]["store"].tile[1] - tl.pos[1]), 9),
                                                       self.stores[visits[q][0]]["store"].tile[0], self.stores[visits[q][0]]["store"].tile[1], visits[q][0]))
            si, items = visits.pop(j)
            st = self.stores[si]["store"]
            sc = chest_centre(st.tile, st.entity, gd)
            tl.walk_to(sc, p.chest_reach, note="to a store")
            first = True
            for item, n in sorted(items.items()):
                tl.add("take", p.transfer_ticks if first else 0, item=item, count=n, to=sc, reach=p.chest_reach)
                first = False
        ready: dict = {}
        for item, (con, gain, secs) in vecs.items():
            ready[item] = tl.craft(item, secs, tuple(sorted(con.items())), tuple(sorted(gain.items())))
        cu = dict(T.crafted)

        def use_crafted(item: str, n: float) -> None:
            if cu.get(item, 0.0) > 1e-9:
                tl.wait_until(ready[item])
                cu[item] = cu[item] - n
        for a in T.acts:
            w = a.w
            if a.clear:
                clearing_steps(tl, w.clears, gd, p, grid=self.grid)
            if a.throw:
                capsule_steps(tl, w.caps, gd, p)
            for k, pl in enumerate(a.pl):
                tl.walk_to((pl.x, pl.y), p.chest_reach if self.remove else p.build_reach, note="to a placement")   # picking up uses the reach distance, building the build distance
                if self.remove:
                    tl.add("pick", p.place_ticks, item=pl.item, count=1, entity=pl.entity or pl.item, to=(pl.x, pl.y), reach=p.chest_reach)
                else:
                    use_crafted(pl.item, 1.0)
                    ent = pl.entity or pl.item
                    step_off(tl, ent, pl.x, pl.y, gd, later=[(q.entity or q.item, q.x, q.y, q.direction) for q in a.pl[k + 1:]], direction=pl.direction)
                    tl.add("place", p.place_ticks, item=pl.item, count=1, entity=ent, to=(pl.x, pl.y), reach=p.build_reach)
                    shut = getattr(tl.metric, "solid", None)
                    box = solid_box(ent, gd, pl.direction) if shut is not None else None
                    if box is not None:            # what is placed stands in the way of the walks that follow, as its own box (issue 21, T7: the return walk went through a placed chest)
                        shut(ent, pl.x, pl.y, box)
            if a.give:
                tl.walk_to((w.x, w.y), p.chest_reach, note="to a chest")
                first = True
                for item, n in sorted(a.give.items()):
                    use_crafted(item, n)
                    tl.add("give", p.transfer_ticks if first else 0, item=item, count=n, to=(w.x, w.y), reach=p.chest_reach)
                    first = False
            if a.take:
                tl.walk_to((w.x, w.y), p.chest_reach, note="to a chest")
                first = True
                for item, n in sorted(a.take.items()):
                    tl.add("take", p.transfer_ticks if first else 0, item=item, count=n, to=(w.x, w.y), note="pickup", reach=p.chest_reach)
                    first = False
        return {"taken": taken, "surplus": surplus}


# ---------------------------------------------------------------------------------------------------------------- replay
def replay(steps, gd, params: Params, *, slots: Optional[int] = None):
    """Play ``steps`` through an independent ``Inventory`` in time order and check them: it raises ``InventoryError`` when the inventory overflows
    or an item is used that is not held.  Returns ({trip index: peak slots in use}, final contents).  Effects: ``take``, ``mine`` and ``pick``
    add at the step's end, ``give``, ``place`` and ``throw`` remove at its end, a ``craft`` removes its ingredients when queued and adds its
    products when it ends."""
    inv = Inventory.for_character(gd, params)
    if slots is not None:
        inv.slots = int(slots)
    ev = []
    for k, s in enumerate(steps):
        if s.kind in ("take", "pick"):
            ev.append((s.end, k, +1, ((s.item, s.count),), s.trip))
        elif s.kind in ("give", "place", "throw"):
            ev.append((s.end, k, -1, ((s.item, s.count),), s.trip))
        elif s.kind == "mine":
            ev.append((s.end, k, +1, s.gain, s.trip))
        elif s.kind == "craft":
            ev.append((s.queued, k, -1, s.consume, s.trip))
            ev.append((s.end, k, +1, s.gain, s.trip))
    ev.sort(key=lambda e: (e[0], e[1], e[2]))
    peaks: dict = {}
    for _, _, sign, items, trip in ev:
        for item, n in items:
            if sign > 0:
                inv.add(item, n)
            else:
                inv.remove(item, n)
        peaks[trip] = max(peaks.get(trip, 0), inv.used())
    return peaks, dict(inv.contents)

from .validate import charges_of, validate_plan, validate_recorded  # noqa: E402  (the independent check lives in validate.py; kept importable from here)

# ---------------------------------------------------------------------------------------------------------------- entry points
def plan_job(job: JobSpec, gd, *, params: Optional[Params] = None, metric=None, codec=None, grid=None) -> JobPlan:
    """Plan ``job``: trips, steps, times.  ``metric`` (anything with ``walk(a, b) -> tiles``) wins over ``grid``; with neither, walks are
    ``Params.path_ratio`` times the straight line.  ``codec`` is a ``MacroCodec`` (built from the default spec when hand crafts are asked and
    none is given).  Raises ``Infeasible`` or ``steps.Unreachable``."""
    if job.kind not in JOB_KINDS:
        raise ValueError(f"unknown job kind {job.kind!r}; one of {JOB_KINDS}")
    params = params or Params.load(gd)
    if metric is None:
        metric = GridMetric(grid, params) if grid is not None else StraightMetric(params.path_ratio)
    try:
        plan = _Planner(job, gd, params, metric, codec, grid).run()
    except InventoryError as first:
        # a walk that mines a tree in the way takes its wood (stacks of 100, 25 trees a slot) into the slots the loads filled: plan again with one to eight slots
        # left free for it (7-P4: a belt through 100 trees with the slots full of the bill needs five or six).  Only a plan that really overflows pays for it; a map whose trees are all out of the way plans as it did without trees.  The wood goes
        # to the stockpile with the rest of the yields (P8); a route that needs more than eight slots of it is refused as ``Infeasible``, not left to a bare error.
        if not getattr(getattr(metric, "trees", None), "n0", 0):
            raise
        plan = None
        for reserve in range(1, 9):
            try:
                plan = _Planner(job, gd, params, metric, codec, grid, reserve=reserve).run()
                break
            except InventoryError:
                continue
        if plan is None:
            raise Infeasible("capacity", f"the wood of the trees the walks have to mine does not fit the eight slots kept free for it ({first})")
    if os.environ.get(VALIDATE_ENV):
        _self_check(plan, params, job, grid, gd)
    return plan


def _self_check(plan: JobPlan, params: Params, job: JobSpec, grid, gd) -> None:
    """The environment hook: validate the plan ``plan_job`` just made, count what was validated, and keep every failure where a broad ``except`` cannot
    hide it (the conftest fails the session if ``VALIDATION['failures']`` is not empty)."""
    errs = validate_plan(plan, job=job, grid=grid, gd=gd, slots=params.slots, charges=charges_of(params))   # what the caller gave the planner, not what the plan says
    v = VALIDATION
    v["plans"] += 1
    if plan.grid is not None:
        v["on_grid"] += 1
        v["mine_on_grid"] += sum(1 for s in plan.steps if s.kind == "mine")
        v["throw_on_grid"] += sum(1 for s in plan.steps if s.kind == "throw")
    if errs:
        v["failures"].append((plan.job.kind, errs[:5]))
        raise PlanInvalid(f"plan_job made a plan that validate_plan refuses: {errs[:5]}")


def duration(job: JobSpec, gd, *, params: Optional[Params] = None, metric=None, codec=None, grid=None) -> int:
    """The job's length in game ticks (see ``plan_job``): the number the scheduler's ``builder_busy`` and the simulator's duration table use."""
    return plan_job(job, gd, params=params, metric=metric, codec=codec, grid=grid).ticks


def estimate_duration(gd, kind: str, bill: Mapping, distance: float, *, params: Optional[Params] = None, clearings=(), **kw) -> int:
    """Ticks of a one-site job from counts and a distance only (what the simulator's prior has): ``bill`` (item -> count, all placed at the site),
    the site ``distance`` tiles (straight line) from the stockpile, ``clearings`` (trees and rocks on the site, ``clearing.Clear`` or anything with
    x, y, proto).  Walks use ``Params.path_ratio`` times the straight line."""
    job = JobSpec.from_counts(kind, (float(distance), 0.0), bill, clearings=clearings, **kw)
    return duration(job, gd, params=params)


def housekeeping_job(kind: str, gives, *, home: Tile = (0.0, 0.0), takes=(), **kw) -> JobSpec:
    """A hauling, refuelling or restocking batch: ``gives`` is [(tile, {item: n})] deliveries and ``takes`` [(tile, {item: n})] pick-ups.  The
    planner visits the stops nearest first from the stockpile and splits the batch into trips of at most the inventory."""
    stops = [Stop(tile=t, give=dict(g)) for t, g in gives] + [Stop(tile=t, take=dict(g)) for t, g in takes]
    return JobSpec(kind=kind, stops=tuple(stops), home=home, **kw)


def job_from_route(route, *, kind: str = "connect", home: Tile = (0.0, 0.0), gd=None, **kw) -> JobSpec:
    """A ``JobSpec`` for a ``router.Route``: its pieces are the placements (the item is the entity), its clearings and capsule tiles ride along.
    The stop tile is the first piece; the placements keep the route's building order.  A piece stands at the CENTRE of its footprint (reach is measured
    to an entity's centre): its tile number plus half the footprint from ``gd.footprints`` (``gd`` None: one tile, half a tile)."""
    def centre(pc):
        w, h = ((gd.tile_sizes.get(pc.entity) or gd.footprints.get(pc.entity, (1, 1))) if gd is not None else (1, 1))
        return float(pc.x) + w / 2.0, float(pc.y) + h / 2.0
    pl = tuple(Placement(item=pc.entity, x=centre(pc)[0], y=centre(pc)[1], entity=pc.entity) for pc in route.pieces)
    first = (float(route.pieces[0].x), float(route.pieces[0].y)) if route.pieces else home       # a tile number, like every Stop.tile
    return JobSpec(kind=kind, stops=(Stop(tile=first, placements=pl, clearings=tuple(route.clearings),
                                          capsule_tiles=tuple(route.capsules)),), home=home, **kw)