"""Trees as what the game shows them to be: solid boxes at positions that are not on the tile grid (issue 21 T7; docs/SOLVER_TRIPS.md section 11).

A tree stands at a point ``(x, y)`` with the collision box of its prototype around it (``walk_mine.json``, ``collision_boxes``: the dump's boxes, 0.8 x 0.8 for
most trees, 1.2 x 1.2 for the dead ones).  The character, a box of its own (half width ``hw``), cannot overlap a standing tree's box: a walk never crosses
a standing tree; it crosses a tree only after a ``mine`` step has taken it away.

* ``WorldGrid.trees`` is the table of the trees of a grid read from the game: ``(entity id, prototype, x, y)`` at the true position (grid coordinates).
  A grid with no table (``WorldGrid.from_text``, the tests) has one tree on each ``Terrain.TREE`` tile, at the tile's centre (``tree_list``).
* ``TreeSet`` holds the trees of a grid as arrays, with the standing flags a plan changes as it mines them, and answers: which standing trees does the
  character's box hit while it moves along a segment, which tile centres and which moves between tile centres does each tree block.

The tests of overlap are strict (touching is not overlapping) and the planner's box is a hair larger than the validator's (``PLAN_SLACK``), so a polyline the
planner makes is never refused by the validator for a rounding error.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from .grid import Terrain

PLAN_SLACK = 2e-6        # the planner keeps this much more room than the character's width
_DEFAULT_TREE = "tree-01"


_BOXES: dict = {}


def tree_boxes() -> dict:
    """prototype -> (x0, y0, x1, y1), the collision box of every tree and rock of the data file (the dump's, ``collision_boxes``)."""
    from .steps import load_facts
    f = load_facts()
    key = id(f)
    got = _BOXES.get(key)
    if got is None:
        got = {n: (float(b[0][0]), float(b[0][1]), float(b[1][0]), float(b[1][1])) for n, b in f["collision_boxes"]["boxes"].items()}
        _BOXES.clear()
        _BOXES[key] = got
    return got


def box_of(name: str) -> tuple:
    b = tree_boxes().get(name)
    if b is None:
        raise ValueError(f"no collision box for {name!r} in the data file (collision_boxes): a tree the planner cannot walk round")
    return b


def text_tree_name(name) -> str:
    """The prototype a tree of a grid WITHOUT a table has: the grid's own, with its true box (issue 42, 7-P1: the first version renamed a tree whose box leaves its
    tile to ``tree-01``, while the router's and the cells' clearing lists keep the grid's name, so the validator refused the router's own clearing).  Only a
    name with no box in the data file (no prototype named, a rock) falls back to ``tree-01``."""
    return name if name in tree_boxes() else _DEFAULT_TREE


def tree_list(grid) -> list:
    """The trees of ``grid`` as ``(entity id, prototype, x, y)`` in grid coordinates: its table, or one tree at the centre of every ``Terrain.TREE`` tile (the
    id of the tile's entity, or the negative tile key ``clearings_in`` uses when it has none)."""
    if getattr(grid, "trees", ()):
        return [(int(e), str(n), float(x), float(y)) for e, n, x, y in grid.trees]
    ys, xs = np.nonzero(grid.terrain == int(Terrain.TREE))
    out = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        eid = int(grid.entity_id[y, x])
        name = grid.proto_name(x, y)
        out.append((eid if eid > 0 else -(y * grid.W + x + 1), text_tree_name(name), x + 0.5, y + 0.5))
    return out


def overlapped_tiles(x: float, y: float, name: str) -> list:
    """The tiles (tx, ty) whose area the box of the tree at (x, y) overlaps (positive area)."""
    x0, y0, x1, y1 = box_of(name)
    out = []
    for ty in range(int(math.floor(y + y0 + 1e-9)), int(math.ceil(y + y1 - 1e-9))):
        for tx in range(int(math.floor(x + x0 + 1e-9)), int(math.ceil(x + x1 - 1e-9))):
            out.append((tx, ty))
    return out


def seg_hits_boxes(px, py, qx, qy, X0, Y0, X1, Y1):
    """For the segment p to q (scalars) and boxes (arrays): True where the segment passes through the OPEN interior of the box (touching an edge or a
    corner is not a hit; a segment of no length is a hit when it lies inside).  Slab method on the parameter interval."""
    X0, Y0, X1, Y1 = (np.asarray(a, float) for a in (X0, Y0, X1, Y1))
    dx, dy = qx - px, qy - py
    lo = np.zeros(np.broadcast(X0, Y0).shape)
    hi = np.ones(lo.shape)
    ok = np.ones(lo.shape, bool)
    for p, d, A, B in ((px, dx, X0, X1), (py, dy, Y0, Y1)):
        if abs(d) < 1e-12:
            ok &= (A < p) & (p < B)
        else:
            t0, t1 = (A - p) / d, (B - p) / d
            lo = np.maximum(lo, np.minimum(t0, t1))
            hi = np.minimum(hi, np.maximum(t0, t1))
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return ok
    return ok & (hi - lo > 1e-12)


class TreeSet:
    """The trees of one grid: arrays of centres and boxes, a ``standing`` flag each, a bucket per tile for the trees near a point."""

    def __init__(self, grid, hw: float):
        lst = tree_list(grid)
        n = len(lst)
        self.eid = np.array([t[0] for t in lst], np.int64)
        self.name = [t[1] for t in lst]
        self.x = np.array([t[2] for t in lst], float)
        self.y = np.array([t[3] for t in lst], float)
        bx = np.array([box_of(nm) for nm in self.name], float).reshape(n, 4)
        self.bx0, self.by0, self.bx1, self.by1 = (self.x + bx[:, 0], self.y + bx[:, 1], self.x + bx[:, 2], self.y + bx[:, 3])
        self.hw = float(hw)
        self.standing = np.ones(n, bool)
        self.n = self.n0 = n
        self.W, self.H = grid.W, grid.H
        self.rext = self._extent(range(n))                  # how far any box reaches from its entity's centre (a rocket silo's is 5 tiles: issue 42, P4)
        self._by_eid = {int(e): i for i, e in enumerate(self.eid.tolist())}
        self._bucket: dict = {}
        for i in range(n):
            self._bucket.setdefault((int(math.floor(self.x[i])), int(math.floor(self.y[i]))), []).append(i)

    def _extent(self, idx) -> float:
        """The largest distance from an entity's centre to a corner of its box, over ``idx`` (at least 0.9: the trees' own)."""
        r = 0.9
        for i in idx:
            r = max(r, math.hypot(max(abs(self.bx0[i] - self.x[i]), abs(self.bx1[i] - self.x[i])), max(abs(self.by0[i] - self.y[i]), abs(self.by1[i] - self.y[i]))))
        return r

    # ------------------------------------------------------------------ solid boxes (the entities a plan places: the character walks round them, never through)
    def add_solid(self, name: str, x: float, y: float, box: tuple) -> int:
        """Add a box that stands for good (``box`` = (x0, y0, x1, y1) about the centre (x, y)): a placed chest, furnace, inserter or pole.  -> its index."""
        i = self.n
        self.eid = np.append(self.eid, -(10 ** 9) - i)
        self.name.append(name)
        self.x, self.y = np.append(self.x, x), np.append(self.y, y)
        self.bx0, self.by0 = np.append(self.bx0, x + box[0]), np.append(self.by0, y + box[1])
        self.bx1, self.by1 = np.append(self.bx1, x + box[2]), np.append(self.by1, y + box[3])
        self.standing = np.append(self.standing, True)
        self.n += 1
        self._bucket.setdefault((int(math.floor(x)), int(math.floor(y))), []).append(i)
        self.rext = max(self.rext, self._extent([i]))
        return i

    def truncate(self) -> None:
        """Forget the solids added since the grid's trees were read."""
        n = self.n0
        self.eid, self.x, self.y = self.eid[:n], self.x[:n], self.y[:n]
        self.bx0, self.by0, self.bx1, self.by1 = self.bx0[:n], self.by0[:n], self.bx1[:n], self.by1[:n]
        self.standing, self.name, self.n = self.standing[:n], self.name[:n], n
        self.rext = self._extent(range(n))
        self._bucket = {}
        for i in range(n):
            self._bucket.setdefault((int(math.floor(self.x[i])), int(math.floor(self.y[i]))), []).append(i)

    # ------------------------------------------------------------------ lookup
    def index_of(self, eid: int) -> Optional[int]:
        return self._by_eid.get(int(eid))

    def index_near(self, x: float, y: float, tol: float = 1e-6) -> Optional[int]:
        """The standing tree whose centre is within ``tol`` of (x, y)."""
        for i in self.near_indices(x, y, 1.0):
            if self.standing[i] and abs(self.x[i] - x) <= tol and abs(self.y[i] - y) <= tol:
                return int(i)
        return None

    def near_indices(self, x: float, y: float, rad: float) -> list:
        out = []
        for bx in range(int(math.floor(x - rad)), int(math.floor(x + rad)) + 1):
            for by in range(int(math.floor(y - rad)), int(math.floor(y + rad)) + 1):
                out.extend(self._bucket.get((bx, by), ()))
        return out

    def centre(self, i: int) -> tuple:
        return (float(self.x[i]), float(self.y[i]))

    # ------------------------------------------------------------------ the character's box against the trees
    def expanded(self, idx, extra: float = PLAN_SLACK):
        e = self.hw + extra
        idx = np.asarray(idx, int)
        return self.bx0[idx] - e, self.by0[idx] - e, self.bx1[idx] + e, self.by1[idx] + e

    def hits(self, p: tuple, q: tuple) -> list:
        """Indices of the standing trees whose box (enlarged by the character's half width) the segment p to q passes through, nearest to p first."""
        rad = self.rext + self.hw + PLAN_SLACK + 0.5 * math.hypot(q[0] - p[0], q[1] - p[1])
        cx, cy = 0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])
        cand = [i for i in self.near_indices(cx, cy, rad) if self.standing[i]]
        if not cand:
            return []
        X0, Y0, X1, Y1 = self.expanded(cand)
        hit = seg_hits_boxes(p[0], p[1], q[0], q[1], X0, Y0, X1, Y1)
        out = [(self._t_enter(p, q, X0[k], Y0[k], X1[k], Y1[k]), cand[k]) for k in np.nonzero(hit)[0]]
        out.sort()
        return [i for _, i in out]

    @staticmethod
    def _t_enter(p, q, X0, Y0, X1, Y1) -> float:
        lo = 0.0
        for a, d, A, B in ((p[0], q[0] - p[0], X0, X1), (p[1], q[1] - p[1], Y0, Y1)):
            if abs(d) >= 1e-12:
                lo = max(lo, min((A - a) / d, (B - a) / d))
        return lo

    def box_clear(self, x: float, y: float, extra: float = 0.0) -> bool:
        """Is the character's box at (x, y) clear of every standing tree?"""
        for i in self.near_indices(x, y, self.rext + self.hw + extra):
            if self.standing[i]:
                e = self.hw + extra
                if self.bx0[i] - e < x < self.bx1[i] + e and self.by0[i] - e < y < self.by1[i] + e:
                    return False
        return True

    # ------------------------------------------------------------------ what each tree blocks, for the tile-centre graph
    def effects(self, idx: Iterable, moves: tuple) -> tuple:
        """For the trees ``idx``: arrays (k, y, x) of every move ``k`` (index into ``moves``: (dx, dy, length)) from the tile centre (x + 0.5, y + 0.5) whose
        segment the tree blocks (the segment passes through the open interior of its box enlarged by the character's half width), one entry per tree and move;
        and ``k = len(moves)`` for the tile centres the tree covers."""
        idx = np.asarray(list(idx), int)
        ks, ys, xs = [], [], []
        K = len(moves)
        for c0 in range(0, len(idx), 400):
            ch = idx[c0:c0 + 400]
            X0, Y0, X1, Y1 = self.expanded(ch)
            i_lo = np.ceil(X0 - 1.5).astype(int)
            j_lo = np.ceil(Y0 - 1.5).astype(int)
            span = int(np.ceil(np.max(X1 - X0, initial=0.0))) + 3
            off = np.arange(span + 1)
            ii = i_lo[:, None, None] + off[None, :, None]            # (n, s, 1)
            jj = j_lo[:, None, None] + off[None, None, :]            # (n, 1, s)
            ii = np.broadcast_to(ii, (len(ch), span + 1, span + 1))
            jj = np.broadcast_to(jj, (len(ch), span + 1, span + 1))
            cx, cy = ii + 0.5, jj + 0.5
            Xb, Yb, X1b, Y1b = (a[:, None, None] for a in (X0, Y0, X1, Y1))
            for k, (dx, dy, _) in enumerate(moves + ((0, 0, 0.0),)):
                qx, qy = cx + dx, cy + dy
                if dx == 0 and dy == 0:     # the tile centre inside the box
                    hit = (Xb < cx) & (cx < X1b) & (Yb < cy) & (cy < Y1b)
                else:
                    t = np.zeros(cx.shape)
                    hi = np.ones(cx.shape)
                    okk = np.ones(cx.shape, bool)
                    for p, d, A, B in ((cx, dx, Xb, X1b), (cy, dy, Yb, Y1b)):
                        if d == 0:
                            okk &= (A < p) & (p < B)
                        else:
                            t0, t1 = (A - p) / d, (B - p) / d
                            t = np.maximum(t, np.minimum(t0, t1))
                            hi = np.minimum(hi, np.maximum(t0, t1))
                    hit = okk & (hi - t > 1e-12)
                m = hit & (ii >= 0) & (ii < self.W) & (jj >= 0) & (jj < self.H)
                if m.any():
                    ks.append(np.full(int(m.sum()), k if (dx or dy) else K))
                    xs.append(ii[m])
                    ys.append(jj[m])
        if not ks:
            return (np.zeros(0, int), np.zeros(0, int), np.zeros(0, int))
        return (np.concatenate(ks), np.concatenate(ys), np.concatenate(xs))
