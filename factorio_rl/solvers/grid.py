"""The world grid that a real map is read into (docs/SCRIPTED_EXECUTOR.md section 4.2, slice H).

A ``WorldGrid`` is a plan, not a verdict: one terrain class per tile plus a layer of the player's own entities, built from plain numpy
arrays so that it needs no game.  The executor fills it from the game (``macro_world``, slice E3, not written yet); the tests build it
from arrays or from ASCII art (:meth:`WorldGrid.from_text`).  Everything in it is in grid coordinates: tile ``(x, y)`` is ``array[y, x]``,
``origin`` is the world tile of ``array[0, 0]``.  Headings are the arena's: 0 N, 1 E, 2 S, 3 W (``DIRV``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

DIRV = ((0, -1), (1, 0), (0, 1), (-1, 0))  # N E S W: the direction indices of the arena layout (micro_env.DIR_NAMES)
Tile = tuple  # (x, y) in grid coordinates


class Terrain(IntEnum):
    """One class per tile (section 4.2).  ``TREE`` and ``ROCK`` can be cleared by mining, ``CLIFF`` only with cliff explosives."""
    FREE = 0
    WATER = 1
    CLIFF = 2
    TREE = 3
    ROCK = 4
    ORE = 5
    FOREIGN = 6      # a structure that is not the player's own (never touched)
    ENEMY = 7
    UNEXPLORED = 8


class Own(IntEnum):
    """The own-entity layer: what the player has already built on the tile."""
    NONE = 0
    BELT = 1         # a transport belt or a splitter half; ``own_dir`` is its heading
    UNDERGROUND = 2  # an underground belt end; ``own_dir`` is its heading
    PIPE = 3
    PIPE_UG = 4      # a pipe-to-ground end; ``own_dir`` is the side of its open connection
    POLE = 5
    OTHER = 6        # a machine, chest, inserter ...


# bits of ``WorldGrid.gap``: a tile that lies between the two ends of an own underground pair, per kind and axis (axis = heading % 2:
# 0 north-south, 1 east-west).  A second underground of the same kind and axis may not stand there.
GAP_BIT = {"belt": (1, 2), "pipe": (4, 8)}

_TEXT = {".": Terrain.FREE, "_": Terrain.FREE, "~": Terrain.WATER, "#": Terrain.CLIFF, "T": Terrain.TREE, "R": Terrain.ROCK,
         "o": Terrain.ORE, "X": Terrain.FOREIGN, "E": Terrain.ENEMY, "?": Terrain.UNEXPLORED}
_ARROWS = {"^": 0, ">": 1, "v": 2, "<": 3}


@dataclass
class WorldGrid:
    """``terrain`` [H, W] holds ``Terrain`` codes; the other layers are optional and default to empty.

    * ``own`` / ``own_dir`` / ``own_fluid``: the own-entity layer (``Own`` code, heading or open side or -1, fluid network id or 0).  A pipe
      beside a foreign fluid joins it, so the router needs the fluid of every own fluid tile (a machine's fluid ports count too).
    * ``proto`` indexes ``names``: the prototype name of the tree or rock on the tile, or of the own entity on it (-1: none).
    * ``entity_id`` is 0 or the id of the tree or rock that covers the tile; the tiles of one big rock share an id, so clearing it is
      charged once.
    * ``gap``: see ``GAP_BIT``.
    * ``trees``: the table of the trees with their true positions (a tree is a box at a point that is not on the tile grid; ``Terrain.TREE`` marks every
      tile its box overlaps).  Empty: the grid has one tree at the centre of every ``Terrain.TREE`` tile (``trees.tree_list``).
    * ``rocks``: the same for the rocks: (entity id, prototype, x, y) at the position the game reports (the centre of the rock's collision box); the tiles of
      the rock share the id in ``entity_id``.  Empty: a rock is at the centre of the box of its tiles (``clearing.centre_of``).
    """
    terrain: np.ndarray
    own: np.ndarray | None = None
    own_dir: np.ndarray | None = None
    own_fluid: np.ndarray | None = None
    proto: np.ndarray | None = None
    entity_id: np.ndarray | None = None
    gap: np.ndarray | None = None
    names: tuple = ()
    origin: Tile = (0, 0)
    trees: tuple = ()              # the trees of a grid read from the game: (entity id, prototype, x, y) at the true position, grid coordinates (solvers/trees.py)
    rocks: tuple = ()              # the rocks of a grid read from the game: (entity id, prototype, x, y) at the position the game reports, grid coordinates

    def __post_init__(self):
        t = np.ascontiguousarray(self.terrain, dtype=np.uint8)
        if t.ndim != 2:
            raise ValueError("terrain must be a 2-D array [H, W]")
        self.terrain = t
        shape = t.shape

        def layer(a, dtype, fill):
            if a is None:
                return np.full(shape, fill, dtype)
            a = np.ascontiguousarray(a, dtype=dtype)
            if a.shape != shape:
                raise ValueError(f"layer shape {a.shape} differs from terrain shape {shape}")
            return a
        self.own = layer(self.own, np.uint8, 0)
        self.own_dir = layer(self.own_dir, np.int8, -1)
        self.own_fluid = layer(self.own_fluid, np.int16, 0)
        self.proto = layer(self.proto, np.int16, -1)
        self.entity_id = layer(self.entity_id, np.int32, 0)
        self.gap = layer(self.gap, np.uint8, 0)
        self.names = tuple(self.names)
        self.origin = (int(self.origin[0]), int(self.origin[1]))

    # ------------------------------------------------------------------ shape
    @property
    def H(self) -> int:
        return int(self.terrain.shape[0])

    @property
    def W(self) -> int:
        return int(self.terrain.shape[1])

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.W and 0 <= y < self.H

    def to_world(self, tile: Tile) -> Tile:
        return (tile[0] + self.origin[0], tile[1] + self.origin[1])

    def proto_name(self, x: int, y: int) -> str | None:
        i = int(self.proto[y, x])
        return self.names[i] if 0 <= i < len(self.names) else None

    # ------------------------------------------------------------------ construction
    @classmethod
    def empty(cls, w: int, h: int, origin: Tile = (0, 0)) -> "WorldGrid":
        return cls(np.zeros((h, w), np.uint8), origin=origin)

    @classmethod
    def from_text(cls, rows, *, tree: str = "tree-01", rock: str = "big-rock", belt: str = "transport-belt",
                  pole: str = "small-electric-pole", pipe: str = "pipe", other: str = "assembling-machine-1",
                  origin: Tile = (0, 0)) -> "WorldGrid":
        """ASCII art, one string per row.  ``.`` free, ``~`` water, ``#`` cliff, ``T`` tree, ``R`` rock (one entity per tile), ``o`` ore,
        ``X`` foreign structure, ``E`` enemy, ``?`` unexplored; own entities on free ground: ``^ > v <`` belts, ``P`` pole, ``=`` pipe (fluid 1),
        ``O`` other machine."""
        rows = [r for r in rows]
        H, W = len(rows), len(rows[0])
        if any(len(r) != W for r in rows):
            raise ValueError("rows differ in length")
        names = (tree, rock, belt, pole, pipe, other)
        g = cls(np.zeros((H, W), np.uint8), names=names, origin=origin)
        nid = 0
        for y, r in enumerate(rows):
            for x, ch in enumerate(r):
                if ch in _TEXT:
                    g.terrain[y, x] = int(_TEXT[ch])
                    if ch in "TR":
                        nid += 1
                        g.entity_id[y, x] = nid
                        g.proto[y, x] = 0 if ch == "T" else 1
                elif ch in _ARROWS:
                    g.own[y, x], g.own_dir[y, x], g.proto[y, x] = int(Own.BELT), _ARROWS[ch], 2
                elif ch == "P":
                    g.own[y, x], g.proto[y, x] = int(Own.POLE), 3
                elif ch == "=":
                    g.own[y, x], g.proto[y, x], g.own_fluid[y, x] = int(Own.PIPE), 4, 1
                elif ch == "O":
                    g.own[y, x], g.proto[y, x] = int(Own.OTHER), 5
                else:
                    raise ValueError(f"unknown map character {ch!r}")
        return g

    def copy(self) -> "WorldGrid":
        return replace(self, terrain=self.terrain.copy(), own=self.own.copy(), own_dir=self.own_dir.copy(), own_fluid=self.own_fluid.copy(),
                       proto=self.proto.copy(), entity_id=self.entity_id.copy(), gap=self.gap.copy())

    # ------------------------------------------------------------------ derived layers
    def entity_tiles(self) -> np.ndarray:
        """[H, W] int32: how many tiles the tree or rock on the tile covers (1 where there is none or it has no id)."""
        ids = self.entity_id
        n = np.bincount(ids.ravel())
        out = np.ones(ids.shape, np.int32)
        m = ids > 0
        out[m] = n[ids[m]]
        return out

    def fed_mask(self) -> np.ndarray:
        """Tiles that an own belt or underground exit points into: a new belt there would be fed by it (side-loading, mixed items)."""
        fed = np.zeros(self.terrain.shape, bool)
        belt = (self.own == int(Own.BELT)) | (self.own == int(Own.UNDERGROUND))
        for d, (dx, dy) in enumerate(DIRV):
            ys, xs = np.nonzero(belt & (self.own_dir == d))
            xs, ys = xs + dx, ys + dy
            ok = (xs >= 0) & (xs < self.W) & (ys >= 0) & (ys < self.H)
            fed[ys[ok], xs[ok]] = True
        return fed

    # ------------------------------------------------------------------ stamping a finished route
    def with_route(self, route, *, fluid: int = 1) -> "WorldGrid":
        """A copy of the grid after ``route`` is built: cleared trees and rocks and destroyed cliffs become free, the pieces become own
        entities, the ground between two underground ends is marked as a gap.  Later routes then never cross it."""
        g = self.copy()
        names = list(g.names)

        def pid(n: str) -> int:
            if n not in names:
                names.append(n)
            return names.index(n)
        for c in route.clearings:
            if c.entity_id > 0:
                m = g.entity_id == c.entity_id
                g.terrain[m & ((g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK)))] = int(Terrain.FREE)
                g.entity_id[m] = 0
                g.proto[m] = -1
            else:
                g.terrain[c.y, c.x] = int(Terrain.FREE)
                g.proto[c.y, c.x] = -1
        pieces = list(route.pieces)
        for p in pieces:
            if g.terrain[p.y, p.x] == int(Terrain.CLIFF):
                g.terrain[p.y, p.x] = int(Terrain.FREE)
            if route.kind == "belt":
                g.own[p.y, p.x] = int(Own.UNDERGROUND if p.role else Own.BELT)
                g.own_dir[p.y, p.x] = p.direction
            elif route.kind == "pipe":
                g.own[p.y, p.x] = int(Own.PIPE_UG if p.role else Own.PIPE)
                g.own_dir[p.y, p.x] = p.direction
                g.own_fluid[p.y, p.x] = fluid
            else:
                g.own[p.y, p.x] = int(Own.POLE)
            g.proto[p.y, p.x] = pid(p.entity)
        if route.kind in GAP_BIT:
            for a, b in zip(pieces, pieces[1:]):
                if a.role == "input" and b.role == "output":
                    axis = abs(b.y - a.y) == 0 and 1 or 0
                    bit = GAP_BIT[route.kind][axis]
                    n = abs(b.x - a.x) + abs(b.y - a.y)
                    sx, sy = (b.x > a.x) - (b.x < a.x), (b.y > a.y) - (b.y < a.y)
                    for k in range(1, n):
                        g.gap[a.y + k * sy, a.x + k * sx] |= bit
        g.names = tuple(names)
        return g