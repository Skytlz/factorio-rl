"""An independent check of a planned job (issue 21, T2; docs/SOLVER_TRIPS.md section 1).

``validate_plan`` does not read the planner's own numbers.  It takes the world (``WorldGrid``: terrain and entities), the game data and the job, and
derives on its own: which tiles are blocked (and which are freed by the plan's own mining and capsule throws, in time order), where each piece of
work really is (a placement at the job's point, a tree or rock at the centre of its footprint in the grid, a capsule at its tile's centre, a chest
at the centre of its footprint), and how far the character may be from it (``GameData`` for building, reaching and the capsule; the data file's
measured "yes" distances for trees and rocks).  Against that it checks every builder step of the plan:

* the timeline: steps follow each other without gaps, every charge is non-negative, a walk is charged at least its length at the fastest speed
  measured, a mine step at least its mining time;
* the position: every step starts where the one before ended (the first where the job starts), a walk's polyline starts at its ``at`` and ends at
  its ``to``;
* the ground: every point of every walk, with the character's collision box (half width from ``GameData``) around it, overlaps no blocked tile and
  stays inside the grid (so no walking on a bank line, no corner cut between two ponds); the builder never ends a walk on a tree tile (**[unverified]**:
  trees are not walkable at the centre of a tile in the game; the walk may cross them at a weight, the builder may not stand on one);
* the trees (issue 21, T7): a tree is a box at its true position (the grid's table, or the centre of its tile; the box is the data file's, the dump's),
  and no walk of the plan passes through a standing tree's box enlarged by the character's half width; a tree stands until a mine step of the plan has
  taken it away (a clearing of the job, or any standing tree of the grid that the walk had to cross);
* the work: every placement, pick-up, chest visit, mining and throw is done from within the reach the data allows of the position it really has, the
  work done is the work the job asked for (each placement once, each clearing once).

* the order and the inventory: the plan is replayed in time order through ``trips.replay`` (a simulator of the steps: it shares the ``Inventory`` class and
  none of the planner's choices): nothing is placed, given or thrown before it is held, the slots are never exceeded; a take must come from a chest that
  holds the item (a store with a ``contents`` mapping, a stop's ``take``);
* the world the job names: each clearing is on trees (a tree) or rocks (a rock) of the grid, each capsule tile is a cliff of the grid;
* the reach to a tree or rock: ``_mine_reach`` works it from the data file's measured "yes" of the class, the entity that class was probed with and the dump's
  boxes (``reach_probe``, ``collision_boxes``), never from ``Params``.

``Step.reach``, ``Step.target``, ``Step.to`` of the plan are only read where they are the plan's claim about what it did (``to`` of a step is the position
it claims for the work; it is compared with the derived one).  ``Params`` is not read except for the choice of reading of the reach
(``Params.reach_rule``, passed as ``reach_rule``).  The one thing it cannot know without the grid is the extent of a multi-tile rock: a plan with no
grid is checked with the tile's centre.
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


class _Ground:
    """The grid as the plan changes it: blocked tiles (water, cliff, rock, foreign, enemy, unexplored, own pipes, poles, machines) and the standing trees,
    each a box at its true position (issue 21, T7): the grid's table, or one tree at the centre of every tree tile of a grid with no table; the box is the
    data file's (the dump's) for the prototype."""

    def __init__(self, grid, facts, hw: float):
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
                bad[inside] = self.blocked[ty[inside], tx[inside]]
                ok &= ~bad
        return ok

    def start_ok(self, x: float, y: float) -> bool:
        """A start point: inside the closed grid and on (or, on a tile edge, beside) a walkable tile."""
        g = self.grid
        if not (0.0 <= x <= g.W and 0.0 <= y <= g.H):
            return False
        ix, iy = int(math.floor(x + _EPS)), int(math.floor(y + _EPS))
        xs = [ix - 1, ix] if abs(x - round(x)) < 1e-9 else [ix]
        ys = [iy - 1, iy] if abs(y - round(y)) < 1e-9 else [iy]
        return any(0 <= a < g.W and 0 <= b < g.H and not self.blocked[b, a] for a in xs for b in ys)


def footprint_centre(tile, entity, gd) -> tuple:
    """The centre of the entity whose top-left tile is ``tile`` (a chest, furnace ...): the tile plus half its footprint (one tile when unknown)."""
    w, h = (gd.tile_sizes.get(entity) or (1, 1)) if entity else (1, 1)
    return (float(tile[0]) + w / 2.0, float(tile[1]) + h / 2.0)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clear_info(c, grid):
    """(proto, centre, tiles) of one clearing of the job, from the grid where there is one: a ``router.Clearing`` (tile numbers, an entity id) is at the
    centre of the box of its entity's tiles; a ``clearing.Clear`` is at its own point."""
    if hasattr(c, "ticks") and hasattr(c, "reach"):          # a Clear: the caller's own point
        tiles = tuple(c.tiles) if getattr(c, "tiles", ()) else ((int(math.floor(c.x)), int(math.floor(c.y))),)
        return c.proto, (float(c.x), float(c.y)), tiles
    eid = int(getattr(c, "entity_id", -1))
    if grid is not None and eid > 0:
        for row in (getattr(grid, "trees", ()) or ()):
            if int(row[0]) == eid:                          # a tree: its true position, the tiles its box overlaps
                ys, xs = np.nonzero(grid.entity_id == eid)
                tiles = tuple(sorted((int(a), int(b)) for a, b in zip(xs, ys))) or ((int(math.floor(row[2])), int(math.floor(row[3]))),)
                return c.proto, (float(row[2]), float(row[3])), tiles
        ys, xs = np.nonzero(grid.entity_id == eid)
        if len(xs):
            return c.proto, (float(xs.min() + xs.max() + 1) / 2.0, float(ys.min() + ys.max() + 1) / 2.0), tuple((int(a), int(b)) for a, b in zip(xs, ys))
    return c.proto, (float(c.x) + 0.5, float(c.y) + 0.5), ((int(c.x), int(c.y)),)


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


def validate_plan(plan, *, grid=None, gd=None, job=None, reach_rule: Optional[str] = None, tol: float = 1e-6) -> list:
    """Check ``plan`` against the world, the game data and the job on their own (see the module doc); returns the complaints (empty: fine).
    ``grid`` defaults to the grid the plan was made on, ``gd`` to the game data it was made with, ``job`` to ``plan.job``; ``reach_rule`` to the
    plan's ``Params.reach_rule`` ("centre" or "both").  A plan made with no grid has no ground to check, only its timeline, positions and reaches."""
    errs: list = []
    grid = grid if grid is not None else getattr(plan, "grid", None)
    gd = gd if gd is not None else getattr(plan, "gd", None)
    job = job if job is not None else plan.job
    if gd is None:
        return ["validate_plan needs the game data (pass gd=, or plan with plan_job, which records it)"]
    rule = reach_rule or getattr(plan.params, "reach_rule", "both")
    facts = load_facts()
    ch = gd.character
    hw = float(ch.get("collision_half_width", 0.0))
    v_max = max(float(facts["measured"]["walk_tiles_per_tick_straight"]), float(facts["measured"].get("walk_tiles_per_tick_diagonal", 0.0)))
    build_r, reach_r = float(ch["build_distance"]), float(ch["reach_distance"])
    cliff = getattr(gd, "cliff", None) or {}
    ground = _Ground(grid, facts, hw) if grid is not None else None

    # ---- what the job asks for, derived from the job and the world
    start = tuple(float(v) for v in (job.start if job.start is not None else job.home))
    placements = [(pl.item, (float(pl.x), float(pl.y))) for st in job.stops for pl in st.placements]
    clears = [_clear_info(c, grid) for st in job.stops for c in st.clearings]
    capsules = [(float(x) + 0.5, float(y) + 0.5) for st in job.stops for (x, y) in st.capsule_tiles]
    job_capsule_tiles = [(int(x), int(y)) for st in job.stops for (x, y) in st.capsule_tiles]
    chests = [footprint_centre(s.tile, getattr(s, "entity", None), gd) for s in (job.stores or ())]
    chests.append(footprint_centre(job.home, getattr(job, "home_entity", None), gd))
    chests += [footprint_centre(st.tile, getattr(st, "entity", None), gd) for st in job.stops if st.give or st.take]
    left_pl, left_cl, left_cap = list(placements), list(clears), list(capsules)
    holders = [{"c": footprint_centre(s.tile, getattr(s, "entity", None), gd), "left": None if s.contents is None else dict(s.contents)} for s in (job.stores or ())]
    if not job.stores:                                       # no store listed: the stockpile at home holds what is asked for
        holders.append({"c": footprint_centre(job.home, getattr(job, "home_entity", None), gd), "left": None})
    holders += [{"c": footprint_centre(st.tile, getattr(st, "entity", None), gd), "left": dict(st.take)} for st in job.stops if st.take]
    kind_pl = "pick" if job.kind == "remove" else "place"

    if ground is not None and not ground.start_ok(*start):
        errs.append(f"the job starts at {start}, which is outside the grid or on blocked ground")
    start_overlaps = ground is not None and not bool(ground.box_free(np.array([start[0]]), np.array([start[1]]), hw)[0])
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

    cur, t_end, first_walk = start, 0, True
    builder = [(i, s) for i, s in enumerate(plan.steps) if s.track == "builder"]
    for i, s in builder:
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
            if s.ticks < length / v_max - 1.0 + 1e-9:
                errs.append(f"step {i} ({s.note}): {length:.3f} tiles cannot be walked in {s.ticks} ticks (fastest measured {v_max:.4f} tiles per tick)")
            if s.tiles < length - 1e-6:
                errs.append(f"step {i} ({s.note}): the walk is recorded as {s.tiles:.3f} tiles but its polyline is {length:.3f}")
            if ground is not None:
                for k, (p, q) in enumerate(zip(pts, pts[1:])):
                    n = max(1, int(math.ceil(_dist(p, q) / 0.05)))
                    f = np.arange(n + 1) / n
                    xs, ys = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                    ok = ground.box_free(xs, ys, hw)
                    if first_walk and k == 0 and start_overlaps and _dist(pts[0], start) < tol:
                        ok |= np.hypot(xs - p[0], ys - p[1]) <= 3.0 * hw      # the first step in from a start nearer blocked ground than the character is wide
                    if not ok.all():
                        j = int(np.argmin(ok))
                        errs.append(f"step {i} ({s.note}): the character's box at ({xs[j]:.3f}, {ys[j]:.3f}) overlaps blocked ground or leaves the grid")
                        break
                skip = set(ground.inside(pts[0])) if first_walk and _dist(pts[0], start) < tol else set()      # a start inside a tree's box: that tree is not blamed
                for k, (p, q) in enumerate(zip(pts, pts[1:])):
                    hit = ground.crossings(p, q, skip)
                    if hit:
                        t = hit[0]
                        errs.append(f"step {i} ({s.note}): the character's box passes through the standing tree {ground.t_name[t]} at {ground.t_pos[t]} (segment {k} of the walk)")
                        break
            first_walk = False
            cur = tuple(s.to)
            continue
        if s.kind == "wait":
            continue
        if s.kind not in ("place", "pick", "take", "give", "mine", "throw"):
            continue
        if s.to is None:
            errs.append(f"step {i} ({s.kind}): no position recorded for the work")
            continue
        if ground is not None and _dist(cur, start) > tol and ground.inside(cur):
            errs.append(f"step {i} ({s.kind}): the builder stands at {cur}, inside the box of a standing tree")
        if s.kind in ("place", "pick"):
            if s.kind != kind_pl:
                errs.append(f"step {i}: a {s.kind} in a {job.kind} job")
            m = next((k for k, (item, pt) in enumerate(left_pl) if item == s.item and _dist(pt, s.to) <= tol), None)
            if m is None:
                errs.append(f"step {i} ({s.kind}): {s.item} at {s.to} is not (or no longer) a placement of the job")
            else:
                left_pl.pop(m)
            if s.kind == "place" and ground is not None:
                size = gd.footprints.get(getattr(s, "entity", None) or s.item, (1, 1))
                if ground.on_footprint(s.to, size):
                    errs.append(f"step {i} (place): {s.item} at {s.to} stands on a tree that is still there")
            if s.kind == "place" and ground is not None:       # what is placed is a box the character may not stand in nor walk through from now on
                ent = getattr(s, "entity", None) or s.item
                if gd.blocks_character(ent):
                    bx = gd.collision_boxes.get(ent)
                    if bx is None:
                        fw, fh = gd.footprints.get(ent, (1, 1))
                        bx = ((-fw / 2.0, -fh / 2.0), (fw / 2.0, fh / 2.0))
                    (bx0, by0), (bx1, by1) = bx
                    if abs((bx1 - bx0) - (by1 - by0)) > 1e-9:       # direction unknown to the plan: the square that holds the box turned either way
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
                else:                                              # a tree the walk had to take out of its way: any standing tree of the grid
                    proto, centre, tiles = s.entity, ground.t_pos[extra], ()
                kind = gd.clearables[proto]["kind"]
                need = _mine_reach(proto, kind, facts, rule)
                if need is None:
                    errs.append(f"step {i} (mine): no measured reach class for {proto}")
                else:
                    if _dist(cur, centre) > need + tol:
                        errs.append(f"step {i} (mine): {proto} mined from {_dist(cur, centre):.3f} tiles from its centre {centre}, the reach is {need}")
                    least = int(math.ceil(float(gd.clearables[proto]["mining_time"]) / float(ch["mining_speed"]) * 60.0 - 1e-9))
                    if s.ticks < least - 1:
                        errs.append(f"step {i} (mine): {proto} mined in {s.ticks} ticks, its mining time is {least}")
                if ground is not None:
                    ground.free(tiles)
                    hit = ground.tree_at(proto, centre)
                    if hit is not None:
                        ground.standing[hit] = False
        elif s.kind == "throw":
            m = next((k for k, c in enumerate(left_cap) if _dist(c, s.to) <= tol), None)
            if m is None:
                errs.append(f"step {i} (throw): at {s.to}, which is no capsule tile of the job")
            else:
                left_cap.pop(m)
                if ground is not None:
                    ground.free(((int(math.floor(s.to[0])), int(math.floor(s.to[1]))),))
            rng = float(cliff.get("range", 0.0))
            if rng <= 0:
                errs.append(f"step {i} (throw): the game data has no capsule range")
            elif _dist(cur, s.to) > rng + tol:
                errs.append(f"step {i} (throw): thrown from {_dist(cur, s.to):.3f} tiles, the range is {rng}")
    try:                                                     # order and inventory: nothing is used before it is held, the slots are never exceeded
        from .trips import InventoryError, replay           # noqa: PLC0415  (a simulator of the plan; shares the Inventory class and nothing of the planner's choices)
        replay(plan.steps, gd, plan.params)
    except InventoryError as e:
        errs.append(f"replaying the plan in time order: {e}")
    if t_end != plan.ticks and builder:
        errs.append(f"the builder's steps end at tick {t_end}, the plan says {plan.ticks}")
    for item, pt in left_pl:
        errs.append(f"the job's {item} at {pt} is never {'picked up' if kind_pl == 'pick' else 'placed'}")
    for proto, c, _ in left_cl:
        errs.append(f"the clearing of {proto} at {c} is never mined")
    for c in left_cap:
        errs.append(f"the capsule tile at {c} is never thrown at")
    for i, s in enumerate(plan.steps):
        if s.track != "builder" and s.ticks <= 0:
            errs.append(f"step {i} ({s.kind}): charged {s.ticks} ticks")
    return errs
