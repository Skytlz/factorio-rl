"""Clearing (trees, rocks) and cliff capsules as steps with times (slice K; docs/SOLVER_TRIPS.md section 4).

The character mines a tree or rock from within its reach (**[measured]**: tree 3.0, big rock 3.5, huge rock 4.0 tiles to the entity centre) and the
executor charges the mining time (``GameData``: mining time over the character's mining speed; ``mine_entity`` itself is instant, E0), then the
yield goes into the inventory.  Cliffs are blown with capsules thrown from within the capsule's range (GameData, 10 tiles): one throw per
capsule tile, each costing the capsule's cooldown plus a settling time (**[designed]**).  Nothing respawns (**[measured]**).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

from .grid import Terrain, WorldGrid
import numpy as np

from .steps import Infeasible, Params, Timeline, mine_ticks


@dataclass(frozen=True)
class _At:
    """A point (and optionally the prototype and entity id standing on it): what ``nearest_first`` and ``as_clear`` read."""
    x: float
    y: float
    proto: str = ""
    entity_id: int = -1


@dataclass(frozen=True)
class Clear:
    """A tree or rock to mine: ``ticks`` charged, ``yields`` as (item, whole count) pairs from the prototype (expected amounts rounded up),
    ``reach`` the measured reach to its centre, ``entity_id`` the grid's id of a multi-tile rock (negative: the tile has none)."""
    entity_id: int
    x: float
    y: float
    proto: str
    kind: str
    ticks: int
    yields: tuple
    reach: float


def yields_of(gd, proto: str) -> tuple:
    """What one mining can put into the inventory, as (item, whole count): the dump's MAXIMUM amount (the inventory bound must hold for the
    luckiest mining; ``GameData.mining_max``); the expected amount rounded up where the prototype gives no maximum."""
    mx = gd.mining_max.get(proto)
    exp = gd.clearables[proto]["yields"]
    if not mx or set(mx) != set(exp):
        mx = exp
    return tuple((item, int(math.ceil(a - 1e-9))) for item, a in sorted(mx.items()))


def centre_of(grid, entity_id: int, x: int, y: int) -> tuple:
    """The centre of the tree or rock whose tile is (x, y): reach is measured to the entity's centre (**[measured]**), not to a tile's top-left corner.
    A one-tile entity: the tile's centre; a multi-tile rock (the grid gives its tiles one id): the centre of the box of those tiles.  Without a
    grid a rock's size is unknown and the tile's centre is the best point (up to about a tile off the centre of a big rock)."""
    if grid is not None and entity_id > 0:
        ys, xs = np.nonzero(grid.entity_id == entity_id)
        if len(xs):
            return (float(xs.min() + xs.max() + 1) / 2.0, float(ys.min() + ys.max() + 1) / 2.0)
    return (float(x) + 0.5, float(y) + 0.5)


def as_clear(c, gd, params: Params, grid=None) -> Clear:
    """Normalise a ``Clear`` or a ``router.Clearing`` (anything with ``x``, ``y`` tile numbers, ``proto``) into a ``Clear`` priced from GameData; a
    ``router.Clearing`` is put at its entity's centre (``centre_of``; ``grid`` gives the extent of a multi-tile rock)."""
    if isinstance(c, Clear):
        return c
    info = gd.clearables[c.proto]
    x, y = (c.x, c.y) if isinstance(c, _At) else centre_of(grid, int(getattr(c, "entity_id", -1)), c.x, c.y)
    return Clear(entity_id=int(getattr(c, "entity_id", -1)), x=float(x), y=float(y), proto=c.proto, kind=info["kind"],
                 ticks=mine_ticks(gd, c.proto, params), yields=yields_of(gd, c.proto), reach=params.reach_of(c.proto, info["kind"]))


def clearings_in(grid: WorldGrid, tiles: Iterable, gd, params: Params) -> tuple:
    """The trees and rocks that stand on ``tiles`` (an iterable of (x, y)), one per entity (a multi-tile rock once), in scan order."""
    seen, out = set(), []
    for x, y in tiles:
        if not grid.in_bounds(x, y) or grid.terrain[y, x] not in (int(Terrain.TREE), int(Terrain.ROCK)):
            continue
        eid = int(grid.entity_id[y, x])
        key = eid if eid > 0 else -(y * grid.W + x + 1)
        if key in seen:
            continue
        seen.add(key)
        name = grid.proto_name(x, y)
        if name not in gd.clearables:
            raise Infeasible("clearing", f"{name!r} on tile {(x, y)} cannot be mined")
        cx, cy = centre_of(grid, eid, x, y)
        out.append(as_clear(_At(cx, cy, name, key), gd, params))
    return tuple(out)


def rect_tiles(x0: int, y0: int, w: int, h: int) -> list:
    return [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]


def nearest_first(points: list, pos) -> list:
    """Greedy nearest-neighbour order of ``points`` (objects with x, y) from ``pos`` (straight lines)."""
    left, order, cur = list(points), [], (float(pos[0]), float(pos[1]))
    while left:
        i = min(range(len(left)), key=lambda k: (math.hypot(left[k].x - cur[0], left[k].y - cur[1]), left[k].x, left[k].y))
        c = left.pop(i)
        order.append(c)
        cur = (c.x, c.y)
    return order


def clearing_steps(tl: Timeline, clears: Iterable, gd, params: Params, grid=None) -> int:
    """Append the steps that mine ``clears`` nearest first: walk to within each entity's reach, mine it (its ticks, its yield).  Returns the ticks added."""
    t0 = tl.t
    for c in nearest_first([as_clear(c, gd, params, grid) for c in clears], tl.pos):
        tl.walk_to((c.x, c.y), c.reach, note="to " + c.proto)
        tl.add("mine", c.ticks, to=(c.x, c.y), entity=c.proto, count=1, gain=c.yields, reach=c.reach)
    return tl.t - t0


def capsule_item(gd) -> str:
    cl = getattr(gd, "cliff", None)
    if not cl:
        raise Infeasible("capsule", "the game data has no cliff explosive")
    return cl["explosive"]


def capsule_steps(tl: Timeline, tiles: Iterable, gd, params: Params) -> int:
    """Append one throw per capsule tile, nearest first: walk to within the capsule's range, throw (cooldown plus settling).  Returns the ticks added."""
    t0 = tl.t
    item = capsule_item(gd)
    pts = [_At(float(x) + 0.5, float(y) + 0.5) for x, y in tiles]      # the centre of the cliff tile, as for trees and rocks
    for q in nearest_first(pts, tl.pos):
        tl.walk_to((q.x, q.y), params.throw_range, note="to cliff")
        tl.add("throw", params.throw_cooldown_ticks + params.throw_settle_ticks, to=(q.x, q.y), item=item, count=1, reach=params.throw_range)
    return tl.t - t0