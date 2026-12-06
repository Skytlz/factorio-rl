"""An independent check of a planned job (issue 21, T2; issue 42, T1 and T2; docs/SOLVER_TRIPS.md sections 1, 10 and 12).

``validate_plan`` does not read the planner's own numbers, and does not import its helpers (no ``trips.replay``, no ``Params``, no ``plan.params``).  It
takes the world (``WorldGrid``: terrain, entities, the tables of trees and rocks), the game data, the data file (``load_facts``: measured and designed
numbers, boxes, the reach probe) and the job, and derives on its own:

* where each clearing really is and which tiles it stands on: a tree or rock at the position of the grid's table (a rock with no row: the centre of the
  box of its tiles), for a ``router.Clearing`` and for a ``clearing.Clear`` alike (a ``Clear`` that disagrees with the grid is refused); the same entity
  listed twice is one clearing;
* which tiles are blocked, and which the plan's own mining and capsule throws free, in time order (a throw frees the cliff tiles within the capsule's
  blast radius of the tile it hits; a placed solid is a box the character may not enter);
* the reach, speeds and charges: the walk speed and follow factor, ``place_ticks``, ``transfer_ticks``, the throw's cooldown and settling, the mining
  speed and each prototype's mining time and yield, all from the data file and the dump; a caller that planned with other charges on purpose passes them
  as ``charges=charges_of(params)`` (the parameters it gave the planner, never the plan's own header), and no mode skips a check.

Against that it checks every builder step of the plan:

* the timeline: steps follow each other without gaps; a walk passes two checks: the ACCOUNTING check of this planner's step model (at least
  ``ceil(length / 0.1484375 * follow_factor)`` ticks, the designed follow factor 1.0; it is arithmetic, not physics, and a plan that charges more is not
  refused) and the PHYSICAL floor, always on (at least length / the fastest measured speed * the lowest measured follow factor, 0.96, ticks), a placement or pick-up ``place_ticks``, the first transfer of a chest visit ``transfer_ticks``, a throw its cooldown and
  settling, a mine step its mining time, and a mine step gains what the prototype yields;
* the position: every step starts where the one before ended (the first where the job starts), a walk's polyline starts at its ``at`` and ends at its ``to``;
* the ground: every point of every walk, with the character's box around it, overlaps no blocked tile, no standing tree's box, no entity the plan
  placed, and stays inside the grid; a placement is on ground that is free when it is placed (the clearing mined, the cliff blown, nothing standing);
* the work: every placement, pick-up, chest visit, mining and throw is done from within the reach the data allows of the position it really has, each
  placement and clearing once, each listed capsule tile cleared by the blast of some throw (the dump's radius, this module's own geometry) before it is walked or
  built on, and no throw that opens nothing the job needs;
* the job (issue 42, T2): every bill item taken from a store that holds it, within its reach; every delivery of a refuel job made; every pick-up of a
  haul job made; the return to the stockpile when the job requires it, with nothing held (the wood of the trees a walk mined on the way goes to the stockpile like every yield); a mine of a tree that is no clearing of the job must be crossed by a later walk of the plan;
* the order and the inventory: the validator's own replay (a small inventory of its own, not ``trips.replay``) in time order: nothing is placed, given
  or thrown before it is held, the slots are never exceeded;
* the reach to a tree or rock: ``_mine_reach`` works it from the data file's measured "yes" of the class, the entity that class was probed with and the dump's
  boxes (``reach_probe``, ``collision_boxes``).

``Step.reach``, ``Step.target``, ``Step.to`` of the plan are only read where they are the plan's claim about what it did (``to`` of a step is the position
it claims for the work; it is compared with the derived one).  The job, the grid and the game data are required arguments, never read from the plan.  The only choice passed in is ``reach_rule`` (the data file's ``designed.reach_rule`` by
default) and ``slots`` (which may only tighten the data's).  A plan with no grid has no ground to check, only its timeline, positions, charges and reaches.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .grid import Own, Terrain
from .steps import load_facts

_EPS = 1e-7
_HARD = (Terrain.WATER, Terrain.CLIFF, Terrain.ROCK, Terrain.FOREIGN, Terrain.ENEMY, Terrain.UNEXPLORED)
_OWN_HARD = (Own.PIPE, Own.PIPE_UG, Own.POLE, Own.OTHER)


def _seg_in_box(p, q, box) -> bool:
    """Does the segment p to q pass through the open interior of ``box`` (X0, Y0, X1, Y1)?  (Own code; touching is not passing.)"""
    X0, Y0, X1, Y1 = box
    if max(p[0], q[0]) <= X0 + 1e-7 or min(p[0], q[0]) >= X1 - 1e-7 or max(p[1], q[1]) <= Y0 + 1e-7 or min(p[1], q[1]) >= Y1 - 1e-7:
        return False
    lo, hi, ok = 0.0, 1.0, True
    for a, d, A, B in ((p[0], q[0] - p[0], X0 + 1e-7, X1 - 1e-7), (p[1], q[1] - p[1], Y0 + 1e-7, Y1 - 1e-7)):
        if abs(d) < 1e-12:
            ok &= A < a < B
        else:
            t0, t1 = (A - a) / d, (B - a) / d
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
    return bool(ok and hi - lo > 1e-12)


class _Ground:
    """The grid as the plan changes it: blocked tiles (water, cliff, rock, foreign, enemy, unexplored, own pipes, poles, machines) and the standing trees,
    each a box at its true position (issue 21, T7): the grid's table, or one tree at the centre of every tree tile of a grid with no table; the box is the
    data file's (the dump's) for the prototype."""

    def __init__(self, grid, facts, hw: float, gd=None):
        self.grid, self.hw = grid, float(hw)
        t, own = grid.terrain, grid.own
        self.blocked = np.isin(t, [int(x) for x in _HARD]) | np.isin(own, [int(x) for x in _OWN_HARD])
        boxes = facts["collision_boxes"]["boxes"]
        rows = [(int(e), str(n), float(x), float(y)) for e, n, x, y in (getattr(grid, "trees", ()) or ())]
        if not rows:
            for y, x in zip(*np.nonzero(t == int(Terrain.TREE))):
                eid = int(grid.entity_id[y, x])
                nm = grid.proto_name(int(x), int(y))
                rows.append((eid if eid > 0 else -(int(y) * grid.W + int(x) + 1), nm if nm in boxes else "tree-01", int(x) + 0.5, int(y) + 0.5))
        self.t_eid = [r[0] for r in rows]
        self.t_name = [r[1] for r in rows]
        self.t_pos = [(r[2], r[3]) for r in rows]
        self.t_box = []
        for r in rows:
            if r[1] not in boxes:
                raise KeyError(f"no collision box for the tree {r[1]!r} in the data file")
            (bx0, by0), (bx1, by1) = boxes[r[1]]
            self.t_box.append((r[2] + bx0 - self.hw, r[3] + by0 - self.hw, r[2] + bx1 + self.hw, r[3] + by1 + self.hw))   # the box the character's centre may not enter
        self.standing = [True] * len(rows)
        self.n_trees = len(rows)                  # the entries after these are the plan's own placed entities (``solid``)
        # An own entity of one tile (a pole, a chest, an inserter, a pipe) fills its tile in ``blocked`` (nothing is placed on it) but the character walks up to its
        # true box, which the data file gives (a pole 0.3 wide): for walking such a tile is open ground and its box is a solid of its own.  ``small`` marks the tiles.
        self.small = np.zeros_like(self.blocked)
        if gd is not None and grid.own is not None:
            for y, x in zip(*np.nonzero(np.isin(own, [int(o) for o in _OWN_HARD]) & ~np.isin(t, [int(h) for h in _HARD]))):
                nm = grid.proto_name(int(x), int(y))
                b = gd.collision_boxes.get(nm) if nm else None
                if b is None or not gd.blocks_character(nm) or tuple(gd.tile_sizes.get(nm) or gd.footprints.get(nm, (1, 1))) != (1, 1):
                    continue
                self.small[y, x] = True
                self.solid(nm, (int(x) + 0.5, int(y) + 0.5), (b[0][0], b[0][1], b[1][0], b[1][1]))
        self.n_own = len(self.t_name) - self.n_trees    # the own entities of the grid, solids from the start

    def solid(self, name: str, centre, box) -> int:
        """An entity the plan placed stands at ``centre`` with the collision box ``box`` (x0, y0, x1, y1 about its centre): a box the character may not enter, never mined."""
        self.t_eid.append(None)
        self.t_name.append(name)
        self.t_pos.append((float(centre[0]), float(centre[1])))
        self.t_box.append((centre[0] + box[0] - self.hw, centre[1] + box[1] - self.hw, centre[0] + box[2] + self.hw, centre[1] + box[3] + self.hw))
        self.standing.append(True)
        return len(self.t_name) - 1

    def free(self, tiles) -> None:
        g = self.grid
        for x, y in tiles:
            if 0 <= x < g.W and 0 <= y < g.H and int(g.terrain[y, x]) in (int(Terrain.TREE), int(Terrain.ROCK), int(Terrain.CLIFF)) \
                    and int(g.own[y, x]) not in [int(o) for o in _OWN_HARD]:
                self.blocked[y, x] = False

    def free_cliff(self, tiles) -> None:
        """A capsule's blast: every cliff tile in ``tiles`` is open ground from now on."""
        g = self.grid
        for x, y in tiles:
            if 0 <= x < g.W and 0 <= y < g.H and int(g.terrain[y, x]) == int(Terrain.CLIFF) and int(g.own[y, x]) not in [int(o) for o in _OWN_HARD]:
                self.blocked[y, x] = False

    def tree_at(self, name: str, centre, tol: float = 1e-6):
        """Index of the standing tree of prototype ``name`` whose centre is within ``tol`` of ``centre``, or None."""
        for i, (nm, c) in enumerate(zip(self.t_name[:self.n_trees], self.t_pos)):
            if self.standing[i] and nm == name and abs(c[0] - centre[0]) <= tol and abs(c[1] - centre[1]) <= tol:
                return i
        return None

    def crossings(self, p, q, skip=()) -> list:
        """Indices of the standing trees whose box (enlarged by the character's half width) the segment p to q passes through (the open interior: touching
        is fine)."""
        out = []
        for i, (X0, Y0, X1, Y1) in enumerate(self.t_box):
            if not self.standing[i] or i in skip:
                continue
            if max(p[0], q[0]) <= X0 + 1e-7 or min(p[0], q[0]) >= X1 - 1e-7 or max(p[1], q[1]) <= Y0 + 1e-7 or min(p[1], q[1]) >= Y1 - 1e-7:
                continue
            lo, hi, ok = 0.0, 1.0, True
            for a, d, A, B in ((p[0], q[0] - p[0], X0 + 1e-7, X1 - 1e-7), (p[1], q[1] - p[1], Y0 + 1e-7, Y1 - 1e-7)):
                if abs(d) < 1e-12:
                    ok &= A < a < B
                else:
                    t0, t1 = (A - a) / d, (B - a) / d
                    lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
            if ok and (hi - lo > 1e-12 or (math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-12 and hi >= lo)):
                out.append(i)
        return out

    def on_footprint(self, centre, size) -> list:
        """The standing trees whose box (the data file's, not enlarged) overlaps the footprint of ``size`` tiles centred on ``centre``: nothing can be placed on them."""
        w, h = size
        fx0, fy0, fx1, fy1 = centre[0] - w / 2, centre[1] - h / 2, centre[0] + w / 2, centre[1] + h / 2
        hw = self.hw
        return [i for i, (X0, Y0, X1, Y1) in enumerate(self.t_box[:self.n_trees])
                if self.standing[i] and X0 + hw < fx1 - 1e-7 and X1 - hw > fx0 + 1e-7 and Y0 + hw < fy1 - 1e-7 and Y1 - hw > fy0 + 1e-7]

    def on_tiles(self, tiles) -> list:
        """The standing trees whose box touches any of the grid tiles ``tiles`` (a tree's tiles are blocked ground until it is mined)."""
        hw, ts = self.hw, set(tiles)
        out = []
        for i, (X0, Y0, X1, Y1) in enumerate(self.t_box[:self.n_trees]):
            if self.standing[i] and any((a, b) in ts for a in range(int(math.floor(X0 + hw + 1e-7)), int(math.ceil(X1 - hw - 1e-7)))
                                        for b in range(int(math.floor(Y0 + hw + 1e-7)), int(math.ceil(Y1 - hw - 1e-7)))):
                out.append(i)
        return out

    def on_box(self, box) -> list:
        """The standing trees whose box (the data file's, not enlarged) overlaps ``box`` = (x0, y0, x1, y1): nothing can be placed on them."""
        hw = self.hw
        return [i for i, (X0, Y0, X1, Y1) in enumerate(self.t_box[:self.n_trees])
                if self.standing[i] and X0 + hw < box[2] - 1e-7 and X1 - hw > box[0] + 1e-7 and Y0 + hw < box[3] - 1e-7 and Y1 - hw > box[1] + 1e-7]

    def inside(self, pt) -> list:
        """The standing trees whose enlarged box contains the point (the character standing there would overlap them)."""
        return [i for i, (X0, Y0, X1, Y1) in enumerate(self.t_box) if self.standing[i] and X0 + 1e-7 < pt[0] < X1 - 1e-7 and Y0 + 1e-7 < pt[1] < Y1 - 1e-7]

    def box_free(self, xs: np.ndarray, ys: np.ndarray, hw: float) -> np.ndarray:
        """For points (xs, ys): is the character's box (half width ``hw``) clear of every blocked tile and inside the grid?  (True per point.)"""
        g = self.grid
        x0, x1 = np.floor(xs - hw + _EPS).astype(int), np.floor(xs + hw - _EPS).astype(int)
        y0, y1 = np.floor(ys - hw + _EPS).astype(int), np.floor(ys + hw - _EPS).astype(int)
        ok = np.ones(len(xs), bool)
        for tx in (x0, x1):
            for ty in (y0, y1):
                inside = (tx >= 0) & (tx < g.W) & (ty >= 0) & (ty < g.H)
                bad = ~inside
                bad[inside] = self.blocked[ty[inside], tx[inside]] & ~self.small[ty[inside], tx[inside]]
                ok &= ~bad
        return ok

    def seg_blocked(self, p, q, hw: float):
        """The first blocked tile (or ``"edge"``) that the character's box, its centre going from p to q, passes through the open interior of: exact, the box
        swept along the segment against each blocked tile enlarged by ``hw`` (no sampling: a water corner clipped by 0.01 is a hit).  None: clear."""
        g = self.grid
        xlo, xhi, ylo, yhi = min(p[0], q[0]) - hw, max(p[0], q[0]) + hw, min(p[1], q[1]) - hw, max(p[1], q[1]) + hw
        if xlo < -_EPS or ylo < -_EPS or xhi > g.W + _EPS or yhi > g.H + _EPS:
            return "edge"
        tx0, ty0 = max(0, int(math.floor(xlo))), max(0, int(math.floor(ylo)))
        tx1, ty1 = min(g.W - 1, int(math.floor(xhi))), min(g.H - 1, int(math.floor(yhi)))
        for dy, dx in zip(*np.nonzero((self.blocked & ~self.small)[ty0:ty1 + 1, tx0:tx1 + 1])):
            tx, ty = tx0 + int(dx), ty0 + int(dy)
            if _seg_in_box(p, q, (tx - hw, ty - hw, tx + 1 + hw, ty + 1 + hw)):
                return (tx, ty)
        return None

    def overlap_area(self, x: float, y: float, hw: float) -> float:
        """The area of the character's box at (x, y) that lies on blocked tiles or outside the grid."""
        g, area = self.grid, 0.0
        for tx in range(int(math.floor(x - hw)), int(math.floor(x + hw)) + 1):
            for ty in range(int(math.floor(y - hw)), int(math.floor(y + hw)) + 1):
                ix, iy = min(x + hw, tx + 1) - max(x - hw, tx), min(y + hw, ty + 1) - max(y - hw, ty)
                if ix > 0 and iy > 0 and (not (0 <= tx < g.W and 0 <= ty < g.H) or (self.blocked[ty, tx] and not self.small[ty, tx])):
                    area += ix * iy
        return area

    def start_ok(self, x: float, y: float) -> bool:
        """A start point: inside the closed grid and on (or, on a tile edge, beside) a walkable tile."""
        g = self.grid
        if not (0.0 <= x <= g.W and 0.0 <= y <= g.H):
            return False
        ix, iy = int(math.floor(x + _EPS)), int(math.floor(y + _EPS))
        xs = [ix - 1, ix] if abs(x - round(x)) < 1e-9 else [ix]
        ys = [iy - 1, iy] if abs(y - round(y)) < 1e-9 else [iy]
        return any(0 <= a < g.W and 0 <= b < g.H and (not self.blocked[b, a] or self.small[b, a]) for a in xs for b in ys)


def _tile_size(gd, entity) -> tuple:
    """Tiles an entity covers, from the data file's own sizes (every entity with a collision box), not the 12 belt/pipe/pole footprints."""
    s = gd.tile_sizes.get(entity)
    if s:
        return s
    b = gd.collision_boxes.get(entity)
    if b:
        (x0, y0), (x1, y1) = b
        return max(1, math.ceil(x1 - x0 - 1e-6)), max(1, math.ceil(y1 - y0 - 1e-6))
    return gd.footprints.get(entity, (1, 1))


def _quarter_turns(box, d) -> tuple:
    """A box (x0, y0, x1, y1) about an entity's centre turned ``d`` quarter turns clockwise (d: 0 north, 1 east, 2 south, 3 west; None: as given)."""
    x0, y0, x1, y1 = box
    for _ in range(0 if d is None else int(d) % 4):
        x0, y0, x1, y1 = -y1, x0, -y0, x1
    return x0, y0, x1, y1


def _turned_size(gd, entity, d) -> tuple:
    """``_tile_size`` of the entity turned ``d`` quarter turns (an east or west heading swaps width and height)."""
    w, h = _tile_size(gd, entity)
    return (h, w) if d is not None and int(d) % 2 else (w, h)


def _finite_step(s) -> bool:
    """Every number a step carries that the checks compute with is a finite number (a NaN is a finding, not an exception)."""
    try:
        vals = [s.ticks, s.t0, s.tiles, *s.at]
        if s.to is not None:
            vals += list(s.to)
        for pt in (s.via or ()):
            vals += list(pt)
        return all(math.isfinite(float(v)) for v in vals)
    except (TypeError, ValueError):
        return False


def _text_tree(name, facts) -> str:
    """The prototype of a tree of a grid with no table (one per tree tile, at its centre): the grid's own name, ``tree-01`` where the data file has no box for it."""
    return name if name in facts["collision_boxes"]["boxes"] else "tree-01"


def _box_of_entity(gd, entity, centre, d=None) -> tuple:
    """What a placed entity closes to a tree: its collision box about ``centre`` as the data gives it (turned ``d`` quarter turns), else its tile footprint."""
    b = gd.collision_boxes.get(entity)
    if b is None:
        w, h = _turned_size(gd, entity, d)
        return (centre[0] - w / 2.0, centre[1] - h / 2.0, centre[0] + w / 2.0, centre[1] + h / 2.0)
    x0, y0, x1, y1 = _quarter_turns((b[0][0], b[0][1], b[1][0], b[1][1]), d)
    return (centre[0] + x0, centre[1] + y0, centre[0] + x1, centre[1] + y1)


def _tiles_of(box) -> set:
    """The tiles a box (x0, y0, x1, y1) overlaps with positive area."""
    return {(a, b) for a in range(int(math.floor(box[0] + 1e-7)), int(math.ceil(box[2] - 1e-7))) for b in range(int(math.floor(box[1] + 1e-7)), int(math.ceil(box[3] - 1e-7)))}


def footprint_centre(tile, entity, gd) -> tuple:
    """The centre of the entity whose top-left tile is ``tile`` (a chest, furnace ...): the tile plus half its footprint (one tile when unknown)."""
    w, h = (gd.tile_sizes.get(entity) or (1, 1)) if entity else (1, 1)
    return (float(tile[0]) + w / 2.0, float(tile[1]) + h / 2.0)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clear_info(c, grid, gd, facts):
    """(proto, centre, tiles, complaint) of one clearing of the job, derived from the GRID and its tree and rock tables for both forms (a ``router.Clearing``: tile
    numbers and an entity id; a ``clearing.Clear``: the caller's point, tiles and id), never from the object's own position or tiles: the job names WHICH tree or
    rock (an entity id, else the tile its point or tile numbers lie on), the grid says where it stands and which tiles it covers.  ``complaint`` is None, or why the
    grid does not confirm the clearing.  A job with no grid has nothing to derive from: the object's own point."""
    is_clear = hasattr(c, "ticks") and hasattr(c, "reach")
    px, py = float(c.x), float(c.y)
    if grid is None:
        if is_clear:
            return c.proto, (px, py), (tuple(c.tiles) if getattr(c, "tiles", ()) else ((int(math.floor(px)), int(math.floor(py))),)), None
        return c.proto, (px + 0.5, py + 0.5), ((int(c.x), int(c.y)),), None
    kind = gd.clearables.get(c.proto, {}).get("kind")
    tx, ty = (int(math.floor(px + 1e-9)), int(math.floor(py + 1e-9))) if is_clear else (int(c.x), int(c.y))
    on_grid = 0 <= tx < grid.W and 0 <= ty < grid.H
    eid = int(getattr(c, "entity_id", -1))
    here = int(grid.entity_id[ty, tx]) if on_grid else 0
    named = [e for e in (eid, here) if e > 0]
    if kind == "tree":
        rows = getattr(grid, "trees", ()) or ()
        row = next((r for e in named for r in rows if int(r[0]) == e and r[1] == c.proto), None)
        if row is None and rows and is_clear:                  # a tree named by its point: a table row of that prototype stands exactly there
            row = next((r for r in rows if r[1] == c.proto and abs(r[2] - px) <= 1e-6 and abs(r[3] - py) <= 1e-6), None)
        if row is not None:
            ys, xs = np.nonzero(grid.entity_id == int(row[0]))
            tiles = tuple(sorted((int(a), int(b)) for a, b in zip(xs, ys))) or ((int(math.floor(row[2])), int(math.floor(row[3]))),)
            return c.proto, (float(row[2]), float(row[3])), tiles, None
        if not rows and on_grid and int(grid.terrain[ty, tx]) == int(Terrain.TREE) and c.proto == _text_tree(grid.proto_name(tx, ty), facts):
            return c.proto, (tx + 0.5, ty + 0.5), ((tx, ty),), None      # a grid with no table: one tree at the centre of its tile
        return c.proto, (px, py), (), f"the grid has no {c.proto} for the clearing at ({px:g}, {py:g})"
    for e in named:                                            # a rock: the tiles that share its id, the centre the grid's rock table gives, else of their box
        ys, xs = np.nonzero(grid.entity_id == e)
        if len(xs) and grid.proto_name(int(xs[0]), int(ys[0])) == c.proto and int(grid.terrain[ys[0], xs[0]]) == int(Terrain.ROCK):
            row = next((r for r in (getattr(grid, "rocks", ()) or ()) if int(r[0]) == e and r[1] == c.proto), None)
            centre = (float(row[2]), float(row[3])) if row is not None else (float(xs.min() + xs.max() + 1) / 2.0, float(ys.min() + ys.max() + 1) / 2.0)
            return c.proto, centre, tuple(sorted((int(a), int(b)) for a, b in zip(xs, ys))), None
    if on_grid and here <= 0 and int(grid.terrain[ty, tx]) == int(Terrain.ROCK) and grid.proto_name(tx, ty) == c.proto:
        return c.proto, (tx + 0.5, ty + 0.5), ((tx, ty),), None        # a rock with no id: one tile
    return c.proto, (px, py), (), f"the grid has no {c.proto} for the clearing at ({px:g}, {py:g})"


def _blast(tile, radius: float) -> list:
    """The tiles a capsule thrown at the centre of ``tile`` reaches: those whose box is within the dump's radius of that point (tangent not)."""
    cx, cy = tile[0] + 0.5, tile[1] + 0.5
    r = int(math.ceil(radius)) + 1
    return [(tx, ty) for ty in range(tile[1] - r, tile[1] + r + 1) for tx in range(tile[0] - r, tile[0] + r + 1)
            if radius > 0 and math.hypot(max(tx - cx, 0.0, cx - (tx + 1)), max(ty - cy, 0.0, cy - (ty + 1))) < radius - 1e-9] or [tile]


def _yields(gd, proto: str) -> dict:
    """What one mining puts into the inventory by the data: the dump's maximum amount of each item (the expected amount where the prototype gives no maximum),
    rounded up to whole items."""
    mx = gd.mining_max.get(proto)
    exp = gd.clearables[proto]["yields"]
    if not mx or set(mx) != set(exp):
        mx = exp
    return {item: int(math.ceil(a - 1e-9)) for item, a in mx.items()}


def _data(gd, facts) -> dict:
    """Every number the checks need, read from the data files and the game data by this module: the header of the plan is never consulted."""
    m, d, ch = facts["measured"], facts["designed"], gd.character
    cliff = getattr(gd, "cliff", None) or {}
    return {"hw": float(ch.get("collision_half_width", 0.0)), "v_straight": float(m["walk_tiles_per_tick_straight"]), "follow": float(d["follow_factor"]),
            "place_ticks": int(d["place_ticks"]), "transfer_ticks": int(d["transfer_ticks"]), "settle": int(d["throw_settle_ticks"]),
            "cooldown": int(math.ceil(float(cliff.get("cooldown_ticks", 0.0)))), "return_home": bool(d["return_home"]),
            "build_r": float(ch["build_distance"]), "reach_r": float(ch["reach_distance"]), "mining_speed": float(ch["mining_speed"]),
            "slots": int(ch["inventory_size"]) - int(d["reserve_slots"]), "rule": str(d.get("reach_rule", "both")),
            # the physical floor of a walk: the fastest speed measured (straight or diagonal) and the low end of the measured follow range
            "v_fast": max(float(m["walk_tiles_per_tick_straight"]), float(m.get("walk_tiles_per_tick_diagonal", 0.0))),
            "follow_lo": float(min(m.get("follow_path_ticks_over_path_per_speed", [d["follow_factor"]]))),
            "craft_extra": int(m["handcraft_extra_ticks_per_queue"])}


CHARGE_KEYS = ("walk_speed", "follow_factor", "place_ticks", "transfer_ticks", "throw_settle_ticks", "throw_cooldown_ticks", "mining_speed")
_CHARGE_TO_D = {"walk_speed": "v_straight", "follow_factor": "follow", "place_ticks": "place_ticks", "transfer_ticks": "transfer_ticks",
                "throw_settle_ticks": "settle", "throw_cooldown_ticks": "cooldown", "mining_speed": "mining_speed"}


def charges_of(params) -> dict:
    """The charges a CALLER gave the planner (the header parameters it passed in ``Params``), as the mapping ``validate_plan(charges=...)`` takes.  Read the
    parameters the caller passed to ``plan_job``, never the ones recorded in a plan: the validator must not trust the plan about what it should have been charged."""
    return {k: getattr(params, k) for k in CHARGE_KEYS}


def _replay(steps, gd, slots: int) -> tuple:
    """The validator's own inventory: play the builder's and the hand's steps in time order (take, pick and mine add at the step's end; give, place and throw remove
    at its end; a craft removes its ingredients when queued and adds its products when it ends).  Returns (the complaints: an item used that is not held, more
    slots than the character has; what is held at the end)."""
    errs, held = [], {}
    ev = []
    for k, s in enumerate(steps):
        if s.kind in ("take", "pick"):
            ev.append((s.end, k, +1, ((s.item, s.count),)))
        elif s.kind in ("give", "place", "throw"):
            ev.append((s.t0, k, -1, ((s.item, s.count),)))        # what is placed, given or thrown must be held when the step STARTS (a craft's product ready at its end, 7-V1 timing)
        elif s.kind == "mine":
            ev.append((s.end, k, +1, tuple(s.gain)))
        elif s.kind == "craft":
            ev.append((s.queued, k, -1, tuple(s.consume)))
            ev.append((s.end, k, +1, tuple(s.gain)))
    ev.sort(key=lambda e: (e[0], -e[2], e[1]))                   # at one tick what arrives comes before what is used

    def used(extra=None):
        tot = dict(held)
        for i, n in (extra or {}).items():
            tot[i] = tot.get(i, 0.0) + n
        out = 0
        for i, n in tot.items():
            if n > 1e-9:
                it = gd.items.get(i)
                out += int(math.ceil(n / max(1, int(it.stack_size)) - 1e-9)) if it is not None and not it.is_fluid and it.stack_size > 0 else 1
        return out
    for _, k, sign, items in ev:
        for item, n in items:
            if sign > 0:
                if used({item: n}) > slots:
                    errs.append(f"replaying the plan in time order: step {k} adds {n:g} {item} and the inventory needs {used({item: n})} of {slots} slots")
                held[item] = held.get(item, 0.0) + n
            else:
                have = held.get(item, 0.0)
                if n > have + 1e-6:
                    errs.append(f"replaying the plan in time order: step {k} uses {n:g} {item} but the character holds {have:g}")
                held[item] = max(0.0, have - n)
    return errs, {i: n for i, n in held.items() if n > 1e-6}


class _BadCraft(Exception):
    pass


def _hand_recipes(gd) -> dict:
    """{product: [recipe]} of the recipes the character crafts by hand: a category the character has and no fluid among ingredients or products."""
    cats = set(gd.character.get("crafting_categories") or ())
    fluids = set(getattr(gd, "fluids", None) or ())

    def fl(n):
        it = gd.items.get(n)
        return n in fluids or (it is not None and bool(it.is_fluid))
    recs = gd.recipes.values() if isinstance(gd.recipes, dict) else gd.recipes
    by: dict = {}
    for r in recs:
        if cats & set(r.categories) and not any(fl(n) for n in list(r.ingredients) + list(r.products)):
            for p in r.products:
                by.setdefault(p, []).append(r)
    return by


def _craft_errors(i: int, s, gd, D: dict, by: dict) -> list:
    """The validator's own derivation of one hand-craft entry (issue 42, 7-V1): crafting the product the step names with the recipes of the game data, from
    the ingredients it consumes (stock first, then crafted), must use up exactly ``consume``, leave exactly ``gain`` and take the ticks the recipes need."""
    pool = {str(k): float(n) for k, n in s.consume}
    gain = {str(k): float(n) for k, n in s.gain}
    if any(not (n >= 0) for n in list(pool.values()) + list(gain.values())):
        return [f"step {i} (craft): a negative or undefined amount"]
    have: dict = {}
    secs = [0.0]

    def recipe(item):
        c = by.get(item)
        return sorted(c, key=lambda r: (r.main_product != item, r.name != item, r.name))[0] if c else None

    def make(r, k, depth):
        for ing, a in r.ingredients.items():
            need(ing, k * a, depth + 1)
        for p, a in r.products.items():
            have[p] = have.get(p, 0.0) + k * a
        secs[0] += k * float(r.time)

    def need(item, n, depth):
        use = min(pool.get(item, 0.0), n)
        pool[item] = pool.get(item, 0.0) - use
        n -= use
        use = min(have.get(item, 0.0), n)
        have[item] = have.get(item, 0.0) - use
        n -= use
        if n <= 1e-9:
            return
        r = recipe(item)
        if r is None or depth > 12:
            raise _BadCraft(f"{item} is not among the ingredients the craft consumes and has no hand recipe")
        make(r, int(math.ceil(n / float(r.products[item]) - 1e-9)), depth)
        have[item] = have.get(item, 0.0) - n
    r0 = recipe(s.item) if s.item else None
    if r0 is None:
        return [f"step {i} (craft): {s.item!r} has no hand recipe in the game data"]
    kt = gain.get(s.item, 0.0) / float(r0.products[s.item])
    if kt < 1 - 1e-6 or abs(kt - round(kt)) > 1e-6:
        return [f"step {i} (craft): the craft gains {gain.get(s.item, 0.0):g} {s.item}, not a whole number of crafts of its recipe"]
    try:
        make(r0, int(round(kt)), 0)
    except _BadCraft as e:
        return [f"step {i} (craft of {s.item}): {e}"]
    errs = []
    left = {k: v for k, v in pool.items() if v > 1e-6}
    if left:
        errs.append(f"step {i} (craft of {s.item}): consumes {sorted(left.items())} that its recipes do not use")
    made = {k: v for k, v in have.items() if v > 1e-6}
    if set(made) != {k for k, v in gain.items() if v > 1e-6} or any(abs(made[k] - gain[k]) > 1e-6 for k in made):
        errs.append(f"step {i} (craft of {s.item}): gains {sorted(gain.items())}, its recipes make {sorted(made.items())}")
    least = int(math.ceil(secs[0] * 60.0 - 1e-9)) + D["craft_extra"]
    if s.ticks < least:
        errs.append(f"step {i} (craft of {s.item}): charged {s.ticks} ticks, the recipes need {least}")
    return errs


def errs_nonfinite(builder) -> bool:
    return any(not _finite_step(s) for _, s in builder)


def _half_sides(box) -> tuple:
    """(shortest, longest) of the four half sides of a collision box [[x0, y0], [x1, y1]] around the entity's position."""
    (x0, y0), (x1, y1) = box
    sides = [abs(x0), abs(x1), abs(y0), abs(y1)]
    return min(sides), max(sides)


def _mine_reach(proto: str, kind: str, facts: dict, rule: str) -> Optional[float]:
    """The centre distance the data allows for mining a tree or rock.  Centre reading: the measured 'yes' of its class.  Box reading (``rule``
    "both", which also holds the centre reading): the E0 probes measured the distance to the centre of the entity they probed (``reach_probe``:
    one entity per class, the boxes are the dump's), so the character reaches a box at yes - a_probed (a_probed the probed box's longest half side), and a
    point within yes - a_probed + b_proto of the centre of a prototype whose box has shortest half side b_proto is within that of its box:
    min(yes, yes - a_probed + b_proto).  None for a rock with no class, a prototype with no box or a class with no probed entity."""
    yes = facts["measured"]["reach_to_entity_centre_yes_no"]
    cls = "tree" if kind == "tree" else facts["designed"]["rock_reach_class"].get(proto)
    if cls is None:
        return None
    base = float(yes[cls][0])
    if rule != "both":
        return base
    boxes = facts["collision_boxes"]["boxes"]
    probed = facts.get("reach_probe", {}).get("probed", {}).get(cls)
    if proto not in boxes or probed not in boxes:
        return None
    return min(base, base - _half_sides(boxes[probed])[1] + _half_sides(boxes[proto])[0])


def validate_plan(plan, *, job, grid, gd, reach_rule: Optional[str] = None, slots: Optional[int] = None, charges: Optional[dict] = None,
                  tol: float = 1e-6) -> list:
    """Check ``plan`` against the world, the game data and the job on their own (see the module doc); returns the complaints (empty: fine).
    ``job``, ``grid`` and ``gd`` are REQUIRED: the caller gives the job it asked for, the grid it planned on (None: a plan with no ground) and the game data, and
    nothing about them is taken from the plan, so a planner bug that changed what the plan records cannot go unseen (``validate_recorded`` is the
    explicit way to check a plan against its own record, for tests that hold the plan only); ``reach_rule`` to the data file's
    (``designed.reach_rule``); ``slots`` can only tighten the inventory the data gives (a plan made for a smaller one); ``charges`` (``charges_of(params)``: what the caller gave the planner) replaces the data file's size of a charge, for a run made on purpose with others; the checks themselves are never off.
    Nothing is read from ``plan.params``.  A
    plan made with no grid has no ground to check, only its timeline, positions, charges and reaches."""
    errs: list = []
    if gd is None or job is None:
        return ["validate_plan needs the game data and the job (pass gd= and job=)"]
    facts = load_facts()
    D = _data(gd, facts)
    for k, v in (charges or {}).items():
        if k not in _CHARGE_TO_D:
            raise ValueError(f"unknown charge {k!r}; one of {CHARGE_KEYS}")
        D[_CHARGE_TO_D[k]] = int(v) if k.endswith("_ticks") else float(v)
    rule = reach_rule or D["rule"]
    ch = gd.character
    hw = D["hw"]
    build_r, reach_r = D["build_r"], D["reach_r"]
    n_slots = D["slots"] if slots is None else min(D["slots"], int(slots))
    cliff = getattr(gd, "cliff", None) or {}
    ground = _Ground(grid, facts, hw, gd) if grid is not None else None

    # ---- what the job asks for, derived from the job and the world
    start = tuple(float(v) for v in (job.start if job.start is not None else job.home))
    placements = [(pl.item, (float(pl.x), float(pl.y)), pl.entity or pl.item, getattr(pl, "direction", None)) for st in job.stops for pl in st.placements]
    clears = []
    for st in job.stops:
        for c in st.clearings:
            proto, centre, tiles, why = _clear_info(c, grid, gd, facts)
            if why:
                errs.append(why)
            elif hasattr(c, "ticks") and hasattr(c, "reach") and grid is not None and _dist((float(c.x), float(c.y)), centre) > tol:
                errs.append(f"the clearing of {proto} is given at ({float(c.x):g}, {float(c.y):g}), the entity stands at {centre}")
            if any(q == proto and _dist(cc, centre) <= tol for q, cc, _ in clears):
                continue                                    # the same entity listed twice (a rock once per tile): one mining (issue 42, T8)
            clears.append((proto, centre, tiles))
    job_capsule_tiles = [(int(x), int(y)) for st in job.stops for (x, y) in st.capsule_tiles]
    chests = [footprint_centre(s.tile, getattr(s, "entity", None), gd) for s in (job.stores or ())]
    home_c = footprint_centre(job.home, getattr(job, "home_entity", None), gd)
    chests.append(home_c)
    chests += [footprint_centre(st.tile, getattr(st, "entity", None), gd) for st in job.stops if st.give or st.take]
    left_pl, left_cl = list(placements), list(clears)
    cleared: set = set()                                     # the cliff tiles some throw's blast has opened so far (by this module's own geometry)
    pending_way: list = []                                    # (step index, tree index) of the mines of trees that are no clearing of the job: a later walk must cross each one
    needed_cliff = set()                                     # cliff tiles under the job's placements: capsules beyond the listed ones may blow them
    if grid is not None:
        for st in job.stops:
            for pl in st.placements:
                fw, fh = _turned_size(gd, pl.entity or pl.item, getattr(pl, "direction", None))
                needed_cliff |= {(a, b) for a in range(int(math.floor(pl.x - fw / 2 + 1e-7)), int(math.ceil(pl.x + fw / 2 - 1e-7)))
                                 for b in range(int(math.floor(pl.y - fh / 2 + 1e-7)), int(math.ceil(pl.y + fh / 2 - 1e-7)))
                                 if 0 <= a < grid.W and 0 <= b < grid.H and int(grid.terrain[b, a]) == int(Terrain.CLIFF)}
    want_clear = set(job_capsule_tiles) | needed_cliff
    under_job: set = set()                                    # trees whose box a placement of the job covers: mining one is the job's own clearing (the validator's own footprint geometry)
    if ground is not None:
        for st in job.stops:
            for pl in st.placements:
                pe, pd = pl.entity or pl.item, getattr(pl, "direction", None)
                fw, fh = _turned_size(gd, pe, pd)
                under_job |= set(ground.on_tiles({(a, b) for a in range(int(math.floor(pl.x - fw / 2 + 1e-7)), int(math.ceil(pl.x + fw / 2 - 1e-7)))
                                                  for b in range(int(math.floor(pl.y - fh / 2 + 1e-7)), int(math.ceil(pl.y + fh / 2 - 1e-7)))}
                                                 | _tiles_of(_box_of_entity(gd, pe, (float(pl.x), float(pl.y)), pd))))
    holders = [{"c": footprint_centre(s.tile, getattr(s, "entity", None), gd), "left": None if s.contents is None else dict(s.contents), "must": False} for s in (job.stores or ())]
    if not job.stores:                                       # no store listed: the stockpile at home holds what is asked for
        holders.append({"c": home_c, "left": None, "must": False})
    holders += [{"c": footprint_centre(st.tile, getattr(st, "entity", None), gd), "left": dict(st.take), "must": True} for st in job.stops if st.take]
    deliveries = [{"c": footprint_centre(st.tile, getattr(st, "entity", None), gd), "left": {i: float(n) for i, n in st.give.items()}} for st in job.stops if st.give]
    kind_pl = "pick" if job.kind == "remove" else "place"
    rh = D["return_home"] if job.return_home is None else bool(job.return_home)

    if ground is not None and not ground.start_ok(*start):
        errs.append(f"the job starts at {start}, which is outside the grid or on blocked ground")
    start_overlaps = ground is not None and not bool(ground.box_free(np.array([start[0]]), np.array([start[1]]), hw)[0])
    if ground is not None:                                   # the character's box may not overlap the true box of an own entity: it could not stand there (touching is fine)
        for i in ground.inside(start):
            if i >= ground.n_trees:
                errs.append(f"the job starts at {start}, inside the box of the own {ground.t_name[i]} at {ground.t_pos[i]}")
    if ground is not None:                                   # what the job clears and blasts must be there: trees and rocks, cliffs
        g = ground.grid
        for proto, c, tiles in clears:
            want = (Terrain.TREE,) if gd.clearables.get(proto, {}).get("kind") == "tree" else (Terrain.ROCK,)
            for (tx, ty) in tiles:
                if not (0 <= tx < g.W and 0 <= ty < g.H) or int(g.terrain[ty, tx]) not in [int(w) for w in want]:
                    errs.append(f"the clearing of {proto} at {c}: tile ({tx}, {ty}) is not a {'tree' if want[0] == Terrain.TREE else 'rock'} on the grid")
                    break
        for (cx, cy) in job_capsule_tiles:
            if not (0 <= cx < g.W and 0 <= cy < g.H) or int(g.terrain[cy, cx]) != int(Terrain.CLIFF):
                errs.append(f"the capsule tile ({cx}, {cy}) is not a cliff on the grid")

    cur, t_end, first_walk, prev = start, 0, True, None
    builder = [(i, s) for i, s in enumerate(plan.steps) if s.track == "builder"]
    for i, s in builder:
        if not _finite_step(s):
            errs.append(f"step {i} ({s.kind}): a time, length or position that is not a finite number")
            continue
        if s.ticks < 0:
            errs.append(f"step {i} ({s.kind}): charged {s.ticks} ticks")
        if s.t0 != t_end:
            errs.append(f"step {i} ({s.kind}): starts at tick {s.t0} but the step before ended at {t_end}")
        t_end = s.t0 + s.ticks
        if _dist(s.at, cur) > tol:
            errs.append(f"step {i} ({s.kind}): the builder starts it at {s.at} but stood at {cur}")
        if s.kind == "walk":
            pts = [tuple(p) for p in s.via] if s.via else [tuple(s.at), tuple(s.to)]
            if _dist(pts[0], s.at) > tol or _dist(pts[-1], s.to) > tol:
                errs.append(f"step {i} ({s.note}): the polyline runs {pts[0]} to {pts[-1]}, not from {s.at} to {s.to}")
            length = sum(_dist(p, q) for p, q in zip(pts, pts[1:]))
            if s.ticks <= 0 and length > 1e-9:
                errs.append(f"step {i} ({s.note}): a walk of {length:.3f} tiles is charged {s.ticks} ticks")
            least = int(math.ceil(length / D["v_straight"] * D["follow"] - 1e-9)) if length > 1e-9 else 0
            if s.ticks < least:                 # the accounting check: this planner's step model (docs/SOLVER_TRIPS.md section 12), not physics
                errs.append(f"step {i} ({s.note}): {length:.3f} tiles are charged {s.ticks} ticks, the step model of this planner charges {least} (speed {D['v_straight']:.7f} tiles per tick, follow {D['follow']})")
            floor = length / D["v_fast"] * D["follow_lo"]
            if length > 1e-9 and s.ticks + 1e-9 < floor:      # the physical floor, always on: no walk is faster than the fastest measured speed times the low follow factor
                errs.append(f"step {i} ({s.note}): {length:.3f} tiles in {s.ticks} ticks is faster than the character can walk (at least {floor:.1f} ticks)")
            if s.tiles < length - 1e-6:
                errs.append(f"step {i} ({s.note}): the walk is recorded as {s.tiles:.3f} tiles but its polyline is {length:.3f}")
            if ground is not None:
                for k, (p, q) in enumerate(zip(pts, pts[1:])):
                    if first_walk and k == 0 and start_overlaps and _dist(pts[0], start) < tol:
                        # a start nearer blocked ground than the character is wide: the first step OUT of it (within 3 half widths, never onto more blocked ground than the start has)
                        n = max(1, int(math.ceil(_dist(p, q) / 0.05)))
                        f = np.arange(n + 1) / n
                        xs, ys = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                        ok = ground.box_free(xs, ys, hw)
                        a0 = ground.overlap_area(start[0], start[1], hw)
                        for j in np.nonzero(~ok & (np.hypot(xs - p[0], ys - p[1]) <= 3.0 * hw))[0]:
                            ok[j] = ground.overlap_area(float(xs[j]), float(ys[j]), hw) <= a0 + 1e-9
                        if not ok.all():
                            j = int(np.argmin(ok))
                            errs.append(f"step {i} ({s.note}): the character's box at ({xs[j]:.3f}, {ys[j]:.3f}) overlaps blocked ground or leaves the grid")
                            break
                        continue
                    hit = ground.seg_blocked(p, q, hw)
                    if hit is not None:
                        errs.append(f"step {i} ({s.note}): the character's box on segment {k} of the walk overlaps blocked ground or leaves the grid ({'the edge of the grid' if hit == 'edge' else 'tile ' + str(hit)})")
                        break
                skip = {i for i in ground.inside(pts[0]) if i < ground.n_trees} if first_walk and _dist(pts[0], start) < tol else set()      # a start inside a tree's box: that tree is not blamed
                for k, (p, q) in enumerate(zip(pts, pts[1:])):
                    hit = ground.crossings(p, q, skip)
                    if hit:
                        t = hit[0]
                        errs.append(f"step {i} ({s.note}): the character's box passes through the standing tree {ground.t_name[t]} at {ground.t_pos[t]} (segment {k} of the walk)")
                        break
            if ground is not None:
                for pw in pending_way:                         # a tree mined that is no clearing of the job must stand where a later walk crosses it
                    if not pw[2] and any(_seg_in_box(p, q, tuple(v + d * 1e-4 for v, d in zip(ground.t_box[pw[1]], (-1, -1, 1, 1)))) for p, q in zip(pts, pts[1:])):
                        pw[2] = True
            first_walk = False
            cur = tuple(s.to)
            prev = s
            continue
        if s.kind == "wait":
            prev = s
            continue
        if s.kind not in ("place", "pick", "take", "give", "mine", "throw"):
            prev = s
            continue
        if s.to is None:
            errs.append(f"step {i} ({s.kind}): no position recorded for the work")
            prev = s
            continue
        if ground is not None and _dist(cur, start) > tol and ground.inside(cur):
            errs.append(f"step {i} ({s.kind}): the builder stands at {cur}, inside the box of a standing tree")
        if s.kind in ("place", "pick"):
            if s.ticks < D["place_ticks"]:
                errs.append(f"step {i} ({s.kind}): charged {s.ticks} ticks, the data file charges {D['place_ticks']} for a placement")
            if s.kind != kind_pl:
                errs.append(f"step {i}: a {s.kind} in a {job.kind} job")
            m = next((k for k, (item, pt, _, _) in enumerate(left_pl) if item == s.item and _dist(pt, s.to) <= tol), None)
            ent = getattr(s, "entity", None) or s.item
            dirn = None
            if m is None:
                errs.append(f"step {i} ({s.kind}): {s.item} at {s.to} is not (or no longer) a placement of the job")
            else:
                _, _, ent_job, dirn = left_pl.pop(m)               # the entity and its heading are the job's, whatever the step says (issue 42, 7-V2)
                if ent != ent_job:
                    errs.append(f"step {i} ({s.kind}): the step names the entity {ent} at {s.to}, the job places a {ent_job} there")
                ent = ent_job
            if s.count != 1:
                errs.append(f"step {i} ({s.kind}): {s.count!r} of {s.item} for one entity; a {s.kind} moves exactly one")
            fw, fh = _turned_size(gd, ent, dirn)
            ftiles = {(a, b) for a in range(int(math.floor(s.to[0] - fw / 2 + 1e-7)), int(math.ceil(s.to[0] + fw / 2 - 1e-7)))
                      for b in range(int(math.floor(s.to[1] - fh / 2 + 1e-7)), int(math.ceil(s.to[1] + fh / 2 - 1e-7)))}
            if s.kind == "place":
                if ground is not None:
                    g = ground.grid
                    bad = next((t for t in sorted(ftiles) if 0 <= t[0] < g.W and 0 <= t[1] < g.H and ground.blocked[t[1], t[0]]), None)
                    if bad is not None:
                        errs.append(f"step {i} (place): {s.item} at {s.to} stands on tile {bad}, which is blocked ground (water, cliff, a rock still there, a foreign or own structure)")
                    beside = _tiles_of(_box_of_entity(gd, ent, s.to, dirn)) - ftiles          # tiles the box covers beyond the footprint (the offshore pump's): water may lie there, nothing that blocks the land may
                    bad2 = next((t for t in sorted(beside) if 0 <= t[0] < g.W and 0 <= t[1] < g.H and ground.blocked[t[1], t[0]] and int(g.terrain[t[1], t[0]]) != int(Terrain.WATER)), None)
                    if bad2 is not None:
                        errs.append(f"step {i} (place): the box of {s.item} at {s.to} covers tile {bad2} beside its footprint, which is blocked ground that is not water (cliff, rock, a foreign or own structure)")
                    if ground.on_box(_box_of_entity(gd, ent, s.to, dirn)):
                        errs.append(f"step {i} (place): {s.item} at {s.to} stands on a tree that is still there")
            if s.kind == "place" and ground is not None:       # what is placed is a box the character may not stand in nor walk through from now on
                if gd.blocks_character(ent):
                    bx = gd.collision_boxes.get(ent)
                    if bx is None:
                        bx = ((-fw / 2.0, -fh / 2.0), (fw / 2.0, fh / 2.0))
                    (bx0, by0), (bx1, by1) = bx
                    if dirn is not None:                             # the job gives the heading: the box turned as it is
                        bx0, by0, bx1, by1 = _quarter_turns((bx0, by0, bx1, by1), dirn)
                    elif abs((bx1 - bx0) - (by1 - by0)) > 1e-9:      # heading unknown: the square that holds the box turned either way
                        r = max(abs(bx0), abs(by0), abs(bx1), abs(by1))
                        bx0 = by0 = -r
                        bx1 = by1 = r
                    k = ground.solid(ent, s.to, (bx0, by0, bx1, by1))
                    if k in ground.inside(cur):
                        errs.append(f"step {i} (place): the builder stands at {cur}, inside the box of the {ent} it places")
            need = build_r if s.kind == "place" else reach_r
            if _dist(cur, s.to) > need + tol:
                errs.append(f"step {i} ({s.kind}): done from {_dist(cur, s.to):.3f} tiles from {s.to}, the reach is {need}")
        elif s.kind in ("take", "give"):
            if not (s.count >= 0):
                errs.append(f"step {i} ({s.kind}): a count of {s.count!r}")
            same_visit = prev is not None and prev.kind in ("take", "give") and prev.to is not None and _dist(prev.to, s.to) <= tol
            if not same_visit and s.ticks < D["transfer_ticks"]:
                errs.append(f"step {i} ({s.kind}): the first transfer of a chest visit is charged {s.ticks} ticks, the data file charges {D['transfer_ticks']}")
            if not any(_dist(c, s.to) <= tol for c in chests):
                errs.append(f"step {i} ({s.kind}): at {s.to}, which is the centre of no store, stop or the home of the job")
            elif s.kind == "take":
                near = [h for h in holders if _dist(h["c"], s.to) <= tol]
                for h in near:
                    if h["left"] is None or h["left"].get(s.item, 0.0) >= s.count - 1e-6:
                        if h["left"] is not None:
                            h["left"][s.item] = h["left"].get(s.item, 0.0) - s.count
                        break
                else:
                    errs.append(f"step {i} (take): {s.count:g} {s.item} from the chest at {s.to}, which holds no (or no more) {s.item}")
            else:
                owed = s.count
                for dv in deliveries:                              # a delivery the job asks for, or a dump of what is left
                    if _dist(dv["c"], s.to) <= tol and dv["left"].get(s.item, 0.0) > 1e-9 and owed > 1e-9:
                        part = min(owed, dv["left"][s.item])
                        dv["left"][s.item] -= part
                        owed -= part
            if _dist(cur, s.to) > reach_r + tol:
                errs.append(f"step {i} ({s.kind}): done from {_dist(cur, s.to):.3f} tiles from {s.to}, the reach is {reach_r}")
        elif s.kind == "mine":
            m = next((k for k, (proto, c, _) in enumerate(left_cl) if proto == s.entity and _dist(c, s.to) <= tol), None)
            extra = ground.tree_at(s.entity, s.to) if (m is None and ground is not None) else None
            if m is None and extra is None:
                errs.append(f"step {i} (mine): {s.entity} at {s.to} is not (or no longer) a clearing of the job at the centre of its footprint")
                need = None
            else:
                if m is not None:
                    proto, centre, tiles = left_cl.pop(m)
                else:                                              # a tree the walk had to take out of its way: any standing tree of the grid that is no clearing of the job
                    proto, centre, tiles = s.entity, ground.t_pos[extra], ()
                    if extra not in under_job:
                        pending_way.append([i, extra, False])
                kind = gd.clearables[proto]["kind"]
                need = _mine_reach(proto, kind, facts, rule)
                if need is None:
                    errs.append(f"step {i} (mine): no measured reach class for {proto}")
                else:
                    if _dist(cur, centre) > need + tol:
                        errs.append(f"step {i} (mine): {proto} mined from {_dist(cur, centre):.3f} tiles from its centre {centre}, the reach is {need}")
                    least = int(math.ceil(float(gd.clearables[proto]["mining_time"]) / D["mining_speed"] * 60.0 - 1e-9))
                    if s.ticks < least:
                        errs.append(f"step {i} (mine): {proto} mined in {s.ticks} ticks, its mining time is {least}")
                got = {item: n for item, n in s.gain}
                want = _yields(gd, proto)
                if got != want:
                    errs.append(f"step {i} (mine): {proto} yields {sorted(got.items())}, the game data gives {sorted(want.items())}")
                if ground is not None:
                    ground.free(tiles)
                    hit = ground.tree_at(proto, centre)
                    if hit is not None:
                        ground.standing[hit] = False
        elif s.kind == "throw":
            least = D["cooldown"] + D["settle"]
            if s.ticks < least:
                errs.append(f"step {i} (throw): charged {s.ticks} ticks, the cooldown and settling of the data are {least}")
            tile = (int(math.floor(s.to[0])), int(math.floor(s.to[1])))
            blast = _blast(tile, float(cliff.get("radius", 0.0)))
            if ground is not None and not (0 <= tile[0] < ground.grid.W and 0 <= tile[1] < ground.grid.H):
                errs.append(f"step {i} (throw): at {s.to}, outside the grid")
            elif not any(t in want_clear and t not in cleared for t in blast):
                errs.append(f"step {i} (throw): at {s.to}, whose blast opens no cliff tile that the job lists or that a placement of the job stands on")
            cleared |= set(blast)
            if ground is not None:
                ground.free_cliff(blast)
            rng = float(cliff.get("range", 0.0))
            if rng <= 0:
                errs.append(f"step {i} (throw): the game data has no capsule range")
            elif _dist(cur, s.to) > rng + tol:
                errs.append(f"step {i} (throw): thrown from {_dist(cur, s.to):.3f} tiles, the range is {rng}")
        prev = s
    for j, ti, seen in pending_way:
        if not seen:
            errs.append(f"step {j} (mine): the tree {ground.t_name[ti]} at {ground.t_pos[ti]} is neither a clearing of the job nor crossed by a later walk of the plan")
    r_errs, held = _replay(plan.steps, gd, n_slots)          # order and inventory: nothing is used before it is held, the slots are never exceeded
    errs += r_errs
    if builder and not errs_nonfinite(builder) and _dist(cur, plan.end_pos) > tol:
        errs.append(f"the plan says the character ends at {tuple(plan.end_pos)}, its last step ends at {cur}")
    for tp in (plan.trips or ()):
        if tp.peak_slots > n_slots:
            errs.append(f"trip {tp.index} says it needs {tp.peak_slots} slots at most, the character has {n_slots}")
        if tp.end < tp.t0:
            errs.append(f"trip {tp.index} ends at tick {tp.end} before it starts at {tp.t0}")

    if t_end != plan.ticks and builder:
        errs.append(f"the builder's steps end at tick {t_end}, the plan says {plan.ticks}")
    for item, pt, _, _ in left_pl:
        errs.append(f"the job's {item} at {pt} is never {'picked up' if kind_pl == 'pick' else 'placed'}")
    for proto, c, _ in left_cl:
        errs.append(f"the clearing of {proto} at {c} is never mined")
    for t in job_capsule_tiles:
        if t not in cleared and (ground is None or (0 <= t[0] < ground.grid.W and 0 <= t[1] < ground.grid.H and int(ground.grid.terrain[t[1], t[0]]) == int(Terrain.CLIFF))):
            errs.append(f"the capsule tile ({t[0]}, {t[1]}) is never cleared by the blast of a throw")
    for dv in deliveries:
        for item, n in dv["left"].items():
            if n > 1e-6:
                errs.append(f"{n:g} {item} of the delivery to the chest at {dv['c']} is never given")
    for h in holders:
        if h["must"]:
            for item, n in (h["left"] or {}).items():
                if n > 1e-6:
                    errs.append(f"{n:g} {item} of the pick-up at the chest at {h['c']} is never taken")
    worked = [s for _, s in builder if s.kind not in ("wait",)]
    if rh and worked:                                         # the job returns to the stockpile: it ends within reach of it, with nothing left in the hands
        if _dist(cur, home_c) > reach_r + tol:
            errs.append(f"the job returns to the stockpile but ends at {cur}, {_dist(cur, home_c):.3f} tiles from {home_c}, the reach is {reach_r}")
        left = {item: n for item, n in held.items() if n > 1e-6}
        if left:
            errs.append(f"the job returns to the stockpile but ends holding {sorted(left.items())}")
    crafts = sorted(((i, s) for i, s in enumerate(plan.steps) if s.kind == "craft"), key=lambda e: (e[1].t0, e[0]))
    for n, (i, s) in enumerate(crafts):                      # ONE hand queue: each craft starts when it is queued and the craft before it is done (issue 42, timing of the hand)
        if s.queued < 0 or s.t0 < s.queued:
            errs.append(f"step {i} (craft of {s.item}): starts at tick {s.t0}, before it is queued at tick {s.queued}")
        if n and s.t0 < crafts[n - 1][1].end:
            errs.append(f"step {i} (craft of {s.item}): starts at tick {s.t0} while the craft before it runs until tick {crafts[n - 1][1].end}: the hand crafts one thing at a time")
        if n and s.queued < crafts[n - 1][1].queued:
            errs.append(f"step {i} (craft of {s.item}): queued at tick {s.queued}, before the craft that starts ahead of it (queued at {crafts[n - 1][1].queued}): the queue is first in, first out")
    by = None
    for i, s in enumerate(plan.steps):
        if s.track != "builder":
            if s.ticks <= 0:
                errs.append(f"step {i} ({s.kind}): charged {s.ticks} ticks")
            if s.kind not in ("craft", "wait"):                  # the hand's own queue holds crafts only: a take, a mine or a place there is an item from nowhere (issue 42, 7-V1)
                errs.append(f"step {i}: a {s.kind} on the {s.track} track; only crafts and waits run there")
        if s.kind == "craft":
            if s.track == "builder":
                errs.append(f"step {i}: a craft on the builder's track")
            by = by if by is not None else _hand_recipes(gd)
            errs += _craft_errors(i, s, gd, D, by)
    return errs


_RECORDED = object()


def validate_recorded(plan, *, grid=_RECORDED, gd=None, job=None, **kw) -> list:
    """``validate_plan`` against what the plan records of itself (its job, its grid, its game data): for a test that holds only the plan.  A planner's own
    hook and a builder use ``validate_plan`` with the job and grid they hold."""
    return validate_plan(plan, job=job if job is not None else plan.job, grid=getattr(plan, "grid", None) if grid is _RECORDED else grid,
                         gd=gd if gd is not None else getattr(plan, "gd", None), **kw)
