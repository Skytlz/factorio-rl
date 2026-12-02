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


_MAX_YIELDS: dict = {}


def _dump_max_yields() -> dict:
    """{prototype: {item: largest amount one mining can give}} for trees and rocks, read once from the game's data dump (GameData keeps only the
    expected amounts).  Empty when the dump is not on disk."""
    if not _MAX_YIELDS:
        import json
        from factorio_rl import paths
        f = paths.GAMEDATA_CACHE / "data-raw-dump.json"
        if f.exists():
            raw = json.loads(f.read_text(encoding="utf-8"))
            for typ in ("tree", "simple-entity"):
                for name, p in (raw.get(typ) or {}).items():
                    m = p.get("minable")
                    if not m:
                        continue
                    ents = m["results"] if "results" in m else ([{"name": m["result"], "amount": m.get("count", 1)}] if "result" in m else [])
                    out = {}
                    for e in ents:
                        a = float(e["amount"]) if "amount" in e else float(e.get("amount_max", 0))
                        a += 1.0 if float(e.get("extra_count_fraction", 0.0)) > 0 else 0.0
                        out[e["name"]] = out.get(e["name"], 0.0) + a
                    _MAX_YIELDS[name] = out
        _MAX_YIELDS.setdefault("", {})
    return _MAX_YIELDS


def yields_of(gd, proto: str) -> tuple:
    """What one mining can put into the inventory, as (item, whole count): the dump's MAXIMUM amount (the inventory bound must hold for the
    luckiest mining); GameData's expected amount rounded up where the dump is not on disk."""
    mx = _dump_max_yields().get(proto)
    exp = gd.clearables[proto]["yields"]
    if not mx or set(mx) != set(exp):
        mx = exp
    return tuple((item, int(math.ceil(a - 1e-9))) for item, a in sorted(mx.items()))


def as_clear(c, gd, params: Params) -> Clear:
    """Normalise a ``Clear`` or a ``router.Clearing`` (anything with ``x``, ``y``, ``proto``) into a ``Clear`` priced from GameData."""
    if isinstance(c, Clear):
        return c
    info = gd.clearables[c.proto]
    return Clear(entity_id=int(getattr(c, "entity_id", -1)), x=float(c.x), y=float(c.y), proto=c.proto, kind=info["kind"],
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
        out.append(as_clear(_At(float(x), float(y), name, key), gd, params))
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


def clearing_steps(tl: Timeline, clears: Iterable, gd, params: Params) -> int:
    """Append the steps that mine ``clears`` nearest first: walk to within each entity's reach, mine it (its ticks, its yield).  Returns the ticks added."""
    t0 = tl.t
    for c in nearest_first([as_clear(c, gd, params) for c in clears], tl.pos):
        tl.walk_to((c.x, c.y), c.reach, note="to " + c.proto)
        tl.add("mine", c.ticks, to=(c.x, c.y), entity=c.proto, count=1, gain=c.yields)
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
    pts = [_At(float(x), float(y)) for x, y in tiles]
    for q in nearest_first(pts, tl.pos):
        tl.walk_to((q.x, q.y), params.throw_range, note="to cliff")
        tl.add("throw", params.throw_cooldown_ticks + params.throw_settle_ticks, to=(q.x, q.y), item=item, count=1)
    return tl.t - t0