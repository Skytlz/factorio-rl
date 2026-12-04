"""Clearing (trees, rocks) and cliff capsules as steps with times (slice K; docs/SOLVER_TRIPS.md section 4).

The character mines a tree or rock from within its reach (**[measured]**: tree 3.0, big rock 3.5, huge rock 4.0 tiles to the entity centre) and the
executor charges the mining time (``GameData``: mining time over the character's mining speed; ``mine_entity`` itself is instant, E0), then the
yield goes into the inventory.  Cliffs are blown with capsules thrown from within the capsule's range (GameData, 10 tiles): one throw per
capsule tile, each costing the capsule's cooldown plus a settling time (**[designed]**).  Nothing respawns (**[measured]**).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from .grid import Terrain, WorldGrid
import numpy as np

from .steps import Infeasible, Params, Timeline, mine_key, mine_ticks
from .trees import overlapped_tiles, text_tree_name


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
    tiles: tuple = ()      # the grid tiles the entity stands on (freed for later walks once it is mined); () for a Clear made by hand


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
        t = _tree_row(grid, entity_id)
        if t is not None:
            return (t[2], t[3])                      # a tree stands at its true position, not at the centre of its tiles (issue 21, T7)
        r = _rock_row(grid, entity_id)
        if r is not None:
            return (r[2], r[3])                      # a rock stands where the game says (issue 42 T6), not at the centre of its tiles
        ys, xs = np.nonzero(grid.entity_id == entity_id)
        if len(xs):
            return (float(xs.min() + xs.max() + 1) / 2.0, float(ys.min() + ys.max() + 1) / 2.0)
    return (float(x) + 0.5, float(y) + 0.5)


def _rock_row(grid, entity_id: int):
    """The (id, prototype, x, y) row of the grid's rock table for ``entity_id``, or None (no table, or a tree)."""
    for r in getattr(grid, "rocks", ()) or ():
        if int(r[0]) == int(entity_id):
            return r
    return None


def _tree_row(grid, entity_id: int):
    """The (id, prototype, x, y) row of the grid's tree table for ``entity_id``, or None (no table, or a rock)."""
    for t in getattr(grid, "trees", ()) or ():
        if int(t[0]) == int(entity_id):
            return t
    return None


def tiles_of(grid, entity_id: int, x: int, y: int) -> tuple:
    """The tiles of the tree or rock whose tile is (x, y): all tiles of the grid's entity id, else the tile itself."""
    if grid is not None and entity_id > 0:
        t = _tree_row(grid, entity_id)
        if t is not None:
            return tuple(sorted(p for p in overlapped_tiles(t[2], t[3], t[1]) if grid.in_bounds(*p)))
        ys, xs = np.nonzero(grid.entity_id == entity_id)
        if len(xs):
            return tuple(sorted((int(a), int(b)) for a, b in zip(xs, ys)))
    return ((int(x), int(y)),)


def as_clear(c, gd, params: Params, grid=None) -> Clear:
    """Normalise a ``Clear`` or a ``router.Clearing`` (anything with ``x``, ``y`` tile numbers, ``proto``) into a ``Clear`` priced from GameData; a
    ``router.Clearing`` is put at its entity's centre (``centre_of``; ``grid`` gives the extent of a multi-tile rock, so a caller that has a
    grid must pass it: without it a multi-tile rock is at its tile's centre, up to a tile off, issue 21 T1)."""
    if isinstance(c, Clear):
        return c
    info = gd.clearables[c.proto]
    eid = int(getattr(c, "entity_id", -1))
    if isinstance(c, _At):
        x, y = c.x, c.y
        tiles = tiles_of(grid, eid, int(math.floor(c.x)), int(math.floor(c.y))) if eid > 0 else ((int(math.floor(c.x)), int(math.floor(c.y))),)
    else:
        x, y = centre_of(grid, eid, c.x, c.y)
        tiles = tiles_of(grid, eid, c.x, c.y)
    return Clear(entity_id=eid, x=float(x), y=float(y), proto=c.proto, kind=info["kind"], ticks=mine_ticks(gd, c.proto, params),
                 yields=yields_of(gd, c.proto), reach=params.reach_of(c.proto, info["kind"]), tiles=tiles)


def clearings_in(grid: WorldGrid, tiles: Iterable, gd, params: Params) -> tuple:
    """The trees and rocks that stand on ``tiles`` (an iterable of (x, y)), one per entity (a multi-tile rock once), in scan order."""
    seen, out = set(), []
    table = getattr(grid, "trees", ()) or ()
    on_tile: dict = {}
    if table:                                       # trees overlap several tiles and a tile can hold several trees: the table says which
        for t in table:
            for p in overlapped_tiles(t[2], t[3], t[1]):
                on_tile.setdefault(p, []).append(t)
    for x, y in tiles:
        if not grid.in_bounds(x, y) or grid.terrain[y, x] not in (int(Terrain.TREE), int(Terrain.ROCK)):
            continue
        if table and grid.terrain[y, x] == int(Terrain.TREE):
            for t in on_tile.get((x, y), ()):
                if t[0] in seen:
                    continue
                seen.add(t[0])
                if t[1] not in gd.clearables:
                    raise Infeasible("clearing", f"{t[1]!r} on tile {(x, y)} cannot be mined")
                out.append(replace(as_clear(_At(t[2], t[3], t[1], int(t[0])), gd, params, grid), tiles=tiles_of(grid, int(t[0]), x, y)))
            continue
        eid = int(grid.entity_id[y, x])
        key = eid if eid > 0 else -(y * grid.W + x + 1)
        if key in seen:
            continue
        seen.add(key)
        name = grid.proto_name(x, y)
        if grid.terrain[y, x] == int(Terrain.TREE):
            name = text_tree_name(name)                # a grid with no table: the tree the planner and the validator both put on the tile (P9)
        if name not in gd.clearables:
            raise Infeasible("clearing", f"{name!r} on tile {(x, y)} cannot be mined")
        cx, cy = centre_of(grid, eid, x, y)
        out.append(replace(as_clear(_At(cx, cy, name, key), gd, params), tiles=tiles_of(grid, eid, x, y)))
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
        key = mine_key(getattr(c, "entity_id", -1), c.x, c.y)
        if key in getattr(tl, "mined", ()):           # already mined by a walk on the way, or by another stop of the plan (issue 42, P2)
            continue
        if hasattr(tl, "mined"):
            tl.mined.add(key)
        tl.walk_to((c.x, c.y), c.reach, note="to " + c.proto)
        tl.add("mine", c.ticks, to=(c.x, c.y), entity=c.proto, count=1, gain=c.yields, reach=c.reach)
        free = getattr(tl.metric, "clear", None)
        if free is not None and (c.tiles or c.kind == "tree"):
            if c.kind == "tree" and getattr(tl.metric, "clear_trees", None) is not None:
                free(c.tiles, trees=(c.entity_id,), at=(c.x, c.y))      # the tree no longer stands: the walks that follow may cross its place (issue 21, T7)
            else:
                free(c.tiles)          # a mined tree or rock no longer stops the walks that follow (issue 21, T6)
    return tl.t - t0


def blast_tiles(x: int, y: int, radius: float) -> list:
    """The tiles a capsule thrown at the centre of tile (x, y) reaches: those whose box lies within ``radius`` (the dump's, ``GameData.cliff["radius"]``) of the
    point, tangent excluded.  Radius 1.5: the 3 x 3 tiles round the target, not the three tiles ahead of it."""
    cx, cy = x + 0.5, y + 0.5
    r = int(math.ceil(radius)) + 1
    out = []
    for ty in range(y - r, y + r + 1):
        for tx in range(x - r, x + r + 1):
            dx, dy = max(tx - cx, 0.0, cx - (tx + 1)), max(ty - cy, 0.0, cy - (ty + 1))
            if math.hypot(dx, dy) < radius - 1e-9:
                out.append((tx, ty))
    return out


def capsule_tiles_for(grid, listed, footprint_tiles, radius: float) -> tuple:
    """The aim points of a stop's capsules.  The ``listed`` capsule tiles (the router's: where it paid for a capsule) and the cliff tiles under the stop's
    placements are the cliff tiles TO CLEAR; the aim points are chosen by blast cover (the dump's radius: a throw clears the cliff tiles within it of the
    aim tile's centre), the fewest throws that clear every one of them (issue 42, review of ba18994: one capsule aimed at the middle tile of a wall of three
    clears all three, where the router's aim at the first tile left the third standing).  Exact for up to four throws, greedy beyond; deterministic."""
    listed = [tuple(int(v) for v in t) for t in listed]
    if grid is None or radius <= 0:
        return tuple(listed)
    cliff = int(Terrain.CLIFF)
    is_cliff = lambda t: grid.in_bounds(*t) and int(grid.terrain[t[1], t[0]]) == cliff
    need = {t for t in listed if is_cliff(t)} | {tuple(t) for t in footprint_tiles if is_cliff(tuple(t))}
    if not need:
        return tuple(listed)
    blasts: dict = {}

    def cover(a):
        if a not in blasts:
            blasts[a] = frozenset(t for t in blast_tiles(a[0], a[1], radius) if t in need)
        return blasts[a]

    cands = sorted({a for t in need for a in blast_tiles(t[0], t[1], radius) if grid.in_bounds(*a)}, key=lambda a: (a[1], a[0]))
    cands = [a for a in cands if cover(a)]
    order = lambda a: (-len(cover(a)), 0 if a in need else 1, a[1], a[0])
    cands.sort(key=order)
    for k in range(1, 5):                                            # the fewest throws, exactly while the search is small
        if len(cands) > 60 and k > 2:
            break
        for combo in itertools.combinations(cands, k):
            if frozenset().union(*(cover(a) for a in combo)) == need:
                return tuple(combo)
    left, out = set(need), []
    while left:                                                      # greedy cover for the rest
        best = max(cands, key=lambda a: (len(cover(a) & left), -order(a)[1], -a[1], -a[0]))
        out.append(best)
        left -= cover(best)
    return tuple(out)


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
        free = getattr(tl.metric, "clear", None)
        if free is not None:
            radius = float((getattr(gd, "cliff", None) or {}).get("radius", 0.0))      # the blast frees every cliff tile within the capsule's radius, not only the one aimed at
            tx, ty = int(math.floor(q.x)), int(math.floor(q.y))
            gr = getattr(tl.metric, "grid", None)
            tiles = [(a, b) for a, b in blast_tiles(tx, ty, radius) if gr is None or (gr.in_bounds(a, b) and int(gr.terrain[b, a]) == int(Terrain.CLIFF))] if radius > 0 else []
            free(tiles or [(tx, ty)])     # (issue 21, T6; issue 42, T4)
    return tl.t - t0