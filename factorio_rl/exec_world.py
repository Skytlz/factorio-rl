"""The map around the base as a ``WorldGrid`` (docs/SCRIPTED_EXECUTOR.md section 4.2, slice E3).

``read_world(inst, x0, y0, w, h)`` calls the mod's ``macro_world`` op (``macro_world.lua``: one class per tile, the trees, the rocks and the
player's own entities of a rectangle of at most 128 x 128 tiles) and builds the grid the solvers plan on: ``terrain`` from the rows, the
own-entity layer from the entity list, the id and prototype layers for trees and rocks.  The grid's origin is the world tile ``(x0, y0)``, so
grid coordinates are world coordinates minus the origin and the solvers' headings are the arena's.

The grid is a PLAN, not a verdict (section 4.2): it says what the game said when it was read; every placement is asked from the game with
``can_place_entity`` when its step runs.  Tile classes and what they cost the solvers are in ``factorio_rl/solvers/grid.py``.
"""
from __future__ import annotations

import numpy as np

from .solvers.grid import Own, Terrain, WorldGrid
from .solvers.trees import overlapped_tiles

MAX_SIDE = 128  # the op's limit

_CODE = {".": Terrain.FREE, "o": Terrain.ORE, "T": Terrain.TREE, "R": Terrain.ROCK, "X": Terrain.FOREIGN, "E": Terrain.ENEMY, "#": Terrain.CLIFF,
         "~": Terrain.WATER, "?": Terrain.UNEXPLORED}
_OWN_TYPE = {"transport-belt": Own.BELT, "splitter": Own.BELT, "underground-belt": Own.UNDERGROUND, "pipe": Own.PIPE, "pipe-to-ground": Own.PIPE_UG,
             "electric-pole": Own.POLE}


def grid_from_reply(res: dict) -> WorldGrid:
    """The ``WorldGrid`` of one ``macro_world`` reply."""
    x0, y0, w, h = int(res["x0"]), int(res["y0"]), int(res["w"]), int(res["h"])
    rows = res["rows"]
    if len(rows) != h or any(len(r) != w for r in rows):
        raise ValueError(f"macro_world: {len(rows)} rows of {sorted({len(r) for r in rows})} characters for a {w} x {h} rectangle")
    terrain = np.zeros((h, w), np.uint8)
    for j, r in enumerate(rows):
        for i, ch in enumerate(r):
            terrain[j, i] = int(_CODE[ch])
    names: list[str] = []

    def pid(n: str) -> int:
        if n not in names:
            names.append(n)
        return names.index(n)
    g = WorldGrid(terrain, names=(), origin=(x0, y0))
    eid = 0

    def ok(x, y):
        return 0 <= x < w and 0 <= y < h
    table = []
    for name, tx, ty in (_list(res.get("trees")) or ()):
        # a tree is a box at its true position (issue 21, T7): the table keeps the position, every tile the box overlaps is not free for placement
        eid += 1
        px, py = float(tx) - x0, float(ty) - y0
        table.append((eid, name, px, py))
        for x, y in overlapped_tiles(px, py, name):
            if ok(x, y) and g.terrain[y, x] in (int(Terrain.FREE), int(Terrain.ORE), int(Terrain.TREE)):
                g.terrain[y, x] = int(Terrain.TREE)
                if g.entity_id[y, x] == 0:
                    g.entity_id[y, x], g.proto[y, x] = eid, pid(name)
    rock_table = []
    for name, rpx, rpy, lx, ly, rx, ry in (_list(res.get("rocks")) or ()):
        eid += 1
        rock_table.append((eid, name, float(rpx) - x0, float(rpy) - y0))      # a rock is at the position the game reports (issue 42 T6), not at the centre of its tiles
        for y in range(int(ly) - y0, int(ry) - y0 + 1):
            for x in range(int(lx) - x0, int(rx) - x0 + 1):
                if ok(x, y) and g.terrain[y, x] in (int(Terrain.ROCK), int(Terrain.TREE)):
                    g.terrain[y, x] = int(Terrain.ROCK)
                    g.entity_id[y, x], g.proto[y, x] = eid, pid(name)
    for name, typ, lx, ly, rx, ry, direction in (_list(res.get("own")) or ()):
        cls = _OWN_TYPE.get(typ, Own.OTHER)
        d = (int(direction) // 4) % 4
        for y in range(int(ly) - y0, int(ry) - y0 + 1):
            for x in range(int(lx) - x0, int(rx) - x0 + 1):
                if ok(x, y):
                    g.own[y, x], g.proto[y, x] = int(cls), pid(name)
                    if cls in (Own.BELT, Own.UNDERGROUND, Own.PIPE_UG):
                        g.own_dir[y, x] = d
                    if cls in (Own.PIPE, Own.PIPE_UG):
                        g.own_fluid[y, x] = 1
                    if g.terrain[y, x] in (int(Terrain.TREE), int(Terrain.ROCK)):  # the game's own placement removed it; the read can still see its box
                        g.terrain[y, x], g.entity_id[y, x] = int(Terrain.FREE), 0
    g.names = tuple(names)
    # the wells of crude oil (their centre tiles, grid coordinates): a pumpjack covers a well's tile and the eight around it, and the cell must not
    # put a pole, a chest or an inserter there (issue 30: the well rule of macro_plan.on_well; issue 44 E2)
    g.wells = tuple((int(wx) - x0, int(wy) - y0) for wx, wy in (_list(res.get("wells")) or ()))
    g.rocks = tuple(r for r in rock_table if (g.entity_id == r[0]).any())      # none whose tiles an own entity took
    g.trees = tuple(t for t in table if not (ok(int(np.floor(t[2])), int(np.floor(t[3]))) and g.own[int(np.floor(t[3])), int(np.floor(t[2]))]))   # none under an own entity
    for _, name, px, py in g.trees:                 # a tree that still stands keeps every tile its box overlaps, also the ones inside an own entity's tiles (issue 42, G4)
        for x, y in overlapped_tiles(px, py, name):
            if ok(x, y) and g.terrain[y, x] == int(Terrain.FREE):
                g.terrain[y, x] = int(Terrain.TREE)
                if g.entity_id[y, x] == 0:
                    g.entity_id[y, x] = next(e for e, n, qx, qy in table if (n, qx, qy) == (name, px, py))
    return g


def with_wells_blocked(grid: WorldGrid) -> WorldGrid:
    """A copy of ``grid`` in which the 3 x 3 footprint of every well of crude oil is foreign ground: the free-tile map of the cell planner.  (The walk
    planner keeps the original: the character walks over a well.)  The copy is the grid itself when there is no well."""
    wells = getattr(grid, "wells", ())
    if not wells:
        return grid
    import copy
    import numpy as np
    g = copy.deepcopy(grid)       # the trees and rocks tables are copied with it
    blocked = set()
    for wx, wy in wells:
        for y in range(wy - 1, wy + 2):
            for x in range(wx - 1, wx + 2):
                if g.in_bounds(x, y) and int(g.terrain[y, x]) in (int(Terrain.FREE), int(Terrain.ORE), int(Terrain.TREE), int(Terrain.ROCK)):
                    g.terrain[y, x] = int(Terrain.FOREIGN)
                    g.entity_id[y, x] = 0
                    blocked.add((x, y))
    # the tables stay what the grid says: a tree none of whose tiles is tree ground any more and a rock none of whose tiles is left are no longer there for the cell planner
    def stands(t):            # a tree stays in the table while one of the tiles its box overlaps is still tree ground (the rule of grid_from_reply)
        return any(g.in_bounds(x, y) and int(g.terrain[y, x]) == int(Terrain.TREE) for x, y in overlapped_tiles(t[2], t[3], t[1]))
    g.trees = tuple(t for t in g.trees if stands(t))
    g.rocks = tuple(r for r in g.rocks if (g.entity_id == r[0]).any())
    return g


def _list(v):
    """An empty Lua table reaches Python as ``[]`` or ``{}``."""
    if v is None:
        return []
    if isinstance(v, dict):
        return [v[k] for k in sorted(v, key=lambda s: int(s))] if v else []
    return v


def read_world(inst, x0: int, y0: int, w: int, h: int, timeout: float | None = None) -> WorldGrid:
    """Read the ``w`` x ``h`` tiles from world tile ``(x0, y0)`` (at most 128 on a side) from the running game."""
    if not (1 <= w <= MAX_SIDE and 1 <= h <= MAX_SIDE):
        raise ValueError(f"read_world: the rectangle is at most {MAX_SIDE} x {MAX_SIDE} tiles, got {w} x {h}")
    return grid_from_reply(inst.call("macro_world", timeout=timeout, x0=int(x0), y0=int(y0), w=int(w), h=int(h)))


def ascii_of(grid: WorldGrid) -> list[str]:
    """The grid as text, one string per row (for tests and debugging): the characters of ``WorldGrid.from_text`` and ``P`` pole, ``O`` other
    own entity, ``+`` belt or pipe."""
    inv = {int(v): k for k, v in _CODE.items()}
    out = []
    for y in range(grid.H):
        row = []
        for x in range(grid.W):
            o = int(grid.own[y, x])
            row.append("P" if o == int(Own.POLE) else "O" if o == int(Own.OTHER) else "+" if o else inv[int(grid.terrain[y, x])])
        out.append("".join(row))
    return out
