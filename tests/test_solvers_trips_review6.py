"""Issue 42, the sixth review (pull request 45, trees as obstacles): P1 to P11, V1 to V4, G4 reproduced as pure tests (his pickled grids are on his machine, so each
case is rebuilt from the description).  No game.  Each test is named for the finding it pins."""
import dataclasses
import itertools
import math
import random

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import Terrain, WorldGrid
from factorio_rl.solvers.steps import GridMetric, Infeasible, Params, Timeline, Unreachable
from factorio_rl.solvers.clearing import clearings_in, clearing_steps
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, Store, housekeeping_job, plan_job
from factorio_rl.solvers.validate import validate_plan, validate_recorded


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


@pytest.fixture(scope="module")
def P(gd):
    return Params.load(gd)


def open_grid(w, h):
    return WorldGrid(np.zeros((h, w), np.uint8), names=("tree-01", "big-rock", "huge-rock"))


def put_trees(g, rows):
    """rows: (x, y[, proto]) true positions; sets the table and the tiles of each box (the way ``exec_world`` does)."""
    from factorio_rl.solvers.trees import overlapped_tiles
    table = []
    for k, r in enumerate(rows):
        x, y = r[0], r[1]
        name = r[2] if len(r) > 2 else "tree-01"
        table.append((1000 + k, name, float(x), float(y)))
        for tx, ty in overlapped_tiles(x, y, name):
            if 0 <= tx < g.W and 0 <= ty < g.H:
                g.terrain[ty, tx] = int(Terrain.TREE)
                if g.entity_id[ty, tx] == 0:
                    g.entity_id[ty, tx] = 1000 + k
    g.trees = tuple(table)
    return g


def walks_through_standing(plan, g, gd):
    """An independent segment check (own code, the dump's boxes): the number of walk segments that pass through the open interior of a standing tree's box
    (enlarged by the character's half width), trees taken away by the mine steps in time order."""
    from factorio_rl.solvers.steps import load_facts
    boxes = load_facts()["collision_boxes"]["boxes"]
    hw = float(gd.character["collision_half_width"])
    rows = [(float(x), float(y), n) for _, n, x, y in (g.trees or ())]
    standing = [True] * len(rows)
    bad = 0
    for s in plan.steps:
        if s.kind == "mine":
            for i, (x, y, n) in enumerate(rows):
                if standing[i] and abs(x - s.to[0]) < 1e-6 and abs(y - s.to[1]) < 1e-6:
                    standing[i] = False
        if s.kind != "walk":
            continue
        pts = list(s.via) if s.via else [s.at, s.to]
        for p, q in zip(pts, pts[1:]):
            for i, (x, y, n) in enumerate(rows):
                if not standing[i]:
                    continue
                (bx0, by0), (bx1, by1) = boxes[n]
                X0, Y0, X1, Y1 = x + bx0 - hw, y + by0 - hw, x + bx1 + hw, y + by1 + hw
                lo, hi, ok = 0.0, 1.0, True
                for a, d, A, B in ((p[0], q[0] - p[0], X0 + 1e-7, X1 - 1e-7), (p[1], q[1] - p[1], Y0 + 1e-7, Y1 - 1e-7)):
                    if abs(d) < 1e-12:
                        ok &= A < a < B
                    else:
                        t0, t1 = (A - a) / d, (B - a) / d
                        lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
                if ok and hi - lo > 1e-9:
                    bad += 1
    return bad


# ------------------------------------------------------------------------------------------------------------------- P1
def test_p1_a_window_that_grows_onto_a_band_of_trees_is_searched_with_the_trees_as_boxes(gd, P):
    """A water wall whose only gap is 60 tiles from the start, with a band of trees across the gap: the old tile search grew its window onto the trees and
    crossed them at weight 1.3 with no mine step (16 segments through standing trees).  The tree-aware search decides whenever the way found meets one."""
    g = open_grid(130, 100)
    g.terrain[0:80, 60:63] = int(Terrain.WATER)                     # the wall, gap on rows 80..99
    rows = [(x + 0.5, y + 0.5) for x in range(58, 65) for y in range(80, 100)]
    put_trees(g, rows)
    job = JobSpec.build((100.5, 10.5), [Placement("wooden-chest", 100.5, 10.5)], home=(20, 10))
    plan = plan_job(job, gd, grid=g)
    assert walks_through_standing(plan, g, gd) == 0
    assert validate_recorded(plan) == []
    assert any(s.kind == "mine" and s.note == "a tree in the way" for s in plan.steps)


# ------------------------------------------------------------------------------------------------------------------- P3
def test_p3_a_walk_never_ends_on_the_first_step_in_from_a_tile_edge(gd, P):
    """Starts on tile edges and corners, a target just beyond the build reach in eight directions, one tree 13 tiles away, inside the search window (so the tree-aware search runs): no walk
    ends on the first step in from the edge (the validator called such an end 'overlaps blocked ground').
    NOTE: this broad sweep passes without the fix too (a mutant of the fix survives it); the test that kills the P3 mutant is the corner test below."""
    g = put_trees(open_grid(60, 60), [(24.5, 18.5)])
    reach = P.build_reach
    n = 0
    for sx, sy in itertools.product((12.0, 12.05, 20.0), (10.0, 10.05, 30.0)):
        for k in range(16):
            a = k * math.pi / 8
            for extra in (0.05, 0.2, 0.7):
                tx, ty = sx + (reach + extra) * math.cos(a), sy + (reach + extra) * math.sin(a)
                if not (1 < tx < 59 and 1 < ty < 59):
                    continue
                job = JobSpec.build((tx, ty), [Placement("wooden-chest", tx, ty)], home=(int(sx), int(sy)), start=(sx, sy))
                try:
                    plan = plan_job(job, gd, grid=g)
                except Unreachable:
                    continue
                assert validate_recorded(plan) == [], (sx, sy, tx, ty)
                n += 1
    assert n >= 200


# ------------------------------------------------------------------------------------------------------------------- P4
def test_p4_a_placed_entity_larger_than_1_4_tiles_is_solid_over_its_whole_box(gd, P):
    """Boxes are found by their extent, not by their centre within 1.4 tiles: after a rocket silo is placed (and a steam engine) a short segment inside the
    box, far from the centre, hits it, and the box is not clear."""
    from factorio_rl.solvers.trips import solid_box
    g = open_grid(60, 40)
    m = GridMetric(g, P)
    for name, centre in (("rocket-silo", (20.5, 20.5)), ("steam-engine", (40.5, 20.5))):
        box = solid_box(name, gd)
        assert box is not None, name
        m.solid(name, centre[0], centre[1], box)
        i = m.trees.n - 1
        rng = random.Random(4)
        x0, y0, x1, y1 = (centre[0] + box[0], centre[1] + box[1], centre[0] + box[2], centre[1] + box[3])
        hit = 0
        for _ in range(300):
            px, py = rng.uniform(x0 + 0.05, x1 - 0.05), rng.uniform(y0 + 0.05, y1 - 0.05)
            qx, qy = px + rng.uniform(-0.2, 0.2), py + rng.uniform(-0.2, 0.2)
            if i in m.trees.hits((px, py), (qx, qy)) and not m.trees.box_clear(px, py):
                hit += 1
        assert hit == 300, (name, hit)

def test_p3_the_walk_from_a_tile_corner_does_not_stop_inside_the_first_step_in(gd, P):
    """Start on a tile corner (12.0, 10.0), the target 10.0 away along the diagonal (reach 9.95 less nothing): the character first steps in to hw from the edge
    (11.8, 9.8); that step is never a stopping place unless its END is within reach.  Before: the tree-aware polyline stopped at the first point within reach
    of the step (11.874, 9.874), nearer the edge than the character is wide."""
    g = put_trees(open_grid(60, 60), [(24.5, 18.5)])
    m = GridMetric(g, P)
    hw = float(P.char_half_width)
    a = (12.0, 10.0)
    ta = m._start_tile(a)
    s0 = (min(max(a[0], ta[0] + hw), ta[0] + 1.0 - hw), min(max(a[1], ta[1] + hw), ta[1] + 1.0 - hw))
    d = math.dist(a, s0)
    target = (a[0] + 10.0 * (s0[0] - a[0]) / d, a[1] + 10.0 * (s0[1] - a[1]) / d)
    walked, end = m.approach(a, target, 9.95, hw)
    assert math.dist(a, end) >= d - 1e-9, (end, s0)


# ------------------------------------------------------------------------------------------------------------------- P2
def _band_world():
    g = open_grid(60, 20)
    return put_trees(g, [(x + 0.5, y + 0.5) for x in (20, 21) for y in range(20)])


def test_p2a_a_tree_mined_on_the_way_is_not_mined_again_by_its_clearing(gd, P):
    """A walk mines a tree 'in the way' that is also a clearing of the job; the clearing step used to mine it again (60 ticks and 4 wood that do not exist)."""
    g = _band_world()
    m = GridMetric(g, P)
    tl = Timeline(P, m, (5.0, 10.5))
    tl.walk_to((40.5, 10.5), 10.0, note="to a placement")
    way = [s for s in tl.steps if s.kind == "mine"]
    assert way, "the walk across the band mines"
    clears = clearings_in(g, [(int(s.to[0]), int(s.to[1])) for s in way], gd, P)
    assert len(clears) == len(way)
    n0 = len(tl.steps)
    clearing_steps(tl, clears, gd, P, grid=g)
    assert len(tl.steps) == n0, "a clearing that a walk already mined adds no step"


def test_p2b_two_stops_that_share_a_tree_mine_it_once(gd, P):
    """Two stops whose placements overlap the same tree: the table's tree is added to both stops; the plan mines it once (one mined-set for the plan)."""
    g = put_trees(open_grid(60, 20), [(30.95, 10.5)])
    stops = (Stop(tile=(30, 10), placements=(Placement("wooden-chest", 30.5, 10.5),)), Stop(tile=(31, 10), placements=(Placement("wooden-chest", 31.5, 10.5),)))
    job = JobSpec(kind="build", stops=stops, home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    assert len([s for s in plan.steps if s.kind == "mine"]) == 1
    assert validate_recorded(plan) == []


# ------------------------------------------------------------------------------------------------------------------ P5 / V2 / V1
def _only_msg(errs, needle):
    assert errs and all(needle in e for e in errs), errs


@pytest.mark.parametrize("entity, centre, tree", [("stone-furnace", (30.0, 10.0), (29.5, 9.5)), ("assembling-machine-1", (30.5, 10.5), (29.55, 9.55)),
                                                   ("lab", (30.5, 10.5), (31.45, 11.45))])
def test_p5_a_machine_larger_than_one_tile_is_cleared_and_never_placed_on_a_standing_tree(gd, P, entity, centre, tree):
    """The footprint table of GameData holds only belts and poles; a 2x2 furnace and a 3x3 machine used the 1x1 default on both sides, so the planner
    cleared nothing and the validator agreed.  Now both read the data file's sizes: the planner mines the tree under any tile of the box, and a plan
    with that mine removed is refused by the validator's own code."""
    g = put_trees(open_grid(60, 20), [tree])
    job = JobSpec.build(centre, [Placement(entity, centre[0], centre[1])], home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    assert any(s.kind == "mine" for s in plan.steps), "the planner clears the tree under the machine"
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []
    cut = dataclasses.replace(plan, steps=tuple(s for s in plan.steps if s.kind != "mine"))
    errs = validate_plan(cut, job=job, grid=g, gd=gd, slots=P.slots, charges=None)
    assert any("stands on a tree that is still there" in e or "blocked ground" in e for e in errs), errs


def test_v1_a_mine_of_a_tree_that_is_neither_cleared_by_the_job_nor_crossed_is_refused(gd, P):
    """The forgery the review made: a mine of the tree beside the start (yield wood) that no clearing asks for and no walk crosses.  Refused for what it is
    (return_home False, so the yield check does not see the wood either)."""
    g = put_trees(open_grid(60, 20), [(6.5, 10.5)])
    job = dataclasses.replace(JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(5, 10)), return_home=False)
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []
    mine = Step_mine = None
    from factorio_rl.solvers.steps import Step, mine_ticks
    tk = mine_ticks(gd, "tree-01", P)
    mine = Step("mine", tk, t0=0, at=(5.5, 10.5), to=(6.5, 10.5), entity="tree-01", gain=(("wood", 4),), reach=P.reach_margin and 2.0)
    shifted = [dataclasses.replace(s, t0=s.t0 + tk) for s in plan.steps]
    forged = dataclasses.replace(plan, steps=(mine, *shifted))
    errs = validate_plan(forged, job=job, grid=g, gd=gd, slots=P.slots, charges=None)
    assert any("neither a clearing of the job nor crossed by a later walk" in e for e in errs), errs


# ------------------------------------------------------------------------------------------------------------------ G4
def test_g4_a_tree_standing_on_the_corner_of_an_own_entity_keeps_all_its_tiles():
    """The steam engine's tiles freed every tree tile inside them although the tree (its centre outside the engine) still stands on a corner of one: the
    clearing listed four tiles and the grid knew three."""
    from factorio_rl.exec_world import grid_from_reply
    from factorio_rl.solvers.trees import overlapped_tiles
    rows = ["." * 20 for _ in range(20)]
    res = {"x0": 0, "y0": 0, "w": 20, "h": 20, "rows": rows, "trees": [("tree-01", 9.8, 10.5)], "rocks": [],
           "own": [("steam-engine", "generator", 10, 10, 12, 14, 0)]}
    g = grid_from_reply(res)
    assert len(g.trees) == 1
    want = [(x, y) for x, y in overlapped_tiles(9.8, 10.5, "tree-01") if 0 <= x < 20 and 0 <= y < 20]
    assert any(g.own[y, x] for x, y in want), "the tree's box reaches into the engine's tiles"
    assert all(g.terrain[y, x] == int(Terrain.TREE) for x, y in want), [(t, int(g.terrain[t[1], t[0]])) for t in want]


# ------------------------------------------------------------------------------------------------------------------ P8
def test_p8_more_than_25_crossing_mines_do_not_overflow_the_inventory_and_the_wood_goes_to_the_stockpile(gd, P):
    """30 trees in a row to cross: 120 wood, a stack is 100.  The plan reserved one slot for wood (InventoryError); now it reserves what the walk needs
    (or says Infeasible), and every piece of wood is given back at the stockpile."""
    g = put_trees(open_grid(70, 10), [(x + 0.5, y + 0.5) for x in range(15, 45) for y in range(10)])
    job = JobSpec.build((60.5, 5.5), [Placement("wooden-chest", 60.5, 5.5)], home=(2, 5))
    plan = plan_job(job, gd, grid=g)
    mined = sum(1 for s in plan.steps if s.kind == "mine")
    assert mined >= 26, mined
    gain = sum(n for s in plan.steps if s.kind == "mine" for i, n in s.gain if i == "wood")
    given = sum(s.count for s in plan.steps if s.kind == "give" and s.item == "wood")
    assert abs(given - gain) < 1e-9 and gain >= 100, (given, gain)
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []


# ------------------------------------------------------------------------------------------------------------------ P9
def test_p9_a_grid_without_a_tree_table_has_one_model_on_both_sides(gd, P):
    """Text grids hold dead trees (a 1.2 wide box) at tile centres: the planner and the validator both put a tree whose box would leave its tile at
    ``tree-01`` there.  Before, validate_plan refused about one honest plan in four."""
    rng = np.random.default_rng(9)
    n = 0
    for k in range(60):
        g = WorldGrid(np.zeros((30, 40), np.uint8), names=("dead-grey-trunk", "big-rock", "huge-rock"))
        for x, y in zip(*np.nonzero(rng.random((30, 40)) < 0.3)[::-1]):
            g.terrain[y, x] = int(Terrain.TREE)
        free = [(x, y) for y in range(2, 28) for x in range(2, 38) if g.terrain[y, x] == 0]
        beside = [(x, y) for x, y in free if 3 <= y < 27 and x < 37 and not g.terrain[y - 2:y + 2, x:x + 2].any()
                  and (g.terrain[y - 3:y + 3, x - 1:x + 3] == int(Terrain.TREE)).any()]     # the furnace's 2x2 tiles and the chest's are free, a tree beside them: its 1.2 wide box reaches in
        (hx, hy), (tx, ty) = free[int(rng.integers(len(free)))], beside[int(rng.integers(len(beside)))]
        job = JobSpec.build((tx + 1.0, ty + 1.0), [Placement("stone-furnace", tx + 1.0, ty + 1.0), Placement("wooden-chest", tx + 0.5, ty - 1.5)], home=(hx, hy))
        try:
            plan = plan_job(job, gd, grid=g)
        except (Unreachable, Infeasible):
            continue
        assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []
        n += 1
    assert n >= 40


# ------------------------------------------------------------------------------------------------------------------ P11
def test_p11_clear_trees_does_not_take_the_tree_on_tile_0_0_for_a_job_without_an_id(gd, P):
    """-1 is a clearing's 'no id' and also the synthetic id of the tree on tile (0, 0) of a grid without a table: the lookup took that tree out."""
    g = open_grid(20, 20)
    g.terrain[0, 0] = int(Terrain.TREE)
    g.terrain[5, 5] = int(Terrain.TREE)
    m = GridMetric(g, P)
    m.clear_trees((-1,), at=(5.5, 5.5))
    assert m.trees.index_near(0.5, 0.5, 1e-3) is not None and m.trees.standing[m.trees.index_near(0.5, 0.5, 1e-3)]
    assert m.trees.index_near(5.5, 5.5, 1e-3) is None, 'the tree at the given point is taken'


# ------------------------------------------------------------------------------------------------------------------ V3
def _retarget_walk(plan, k, via_mid, P):
    """The k-th walk of the plan with its polyline replaced by start -> via_mid... -> its own end (tiles and ticks charged for it)."""
    from factorio_rl.solvers.steps import walk_ticks
    S = list(plan.steps)
    s = S[k]
    pts = (tuple(s.via[0]), *[tuple(p) for p in via_mid], tuple(s.via[-1]))
    length = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    S[k] = dataclasses.replace(s, via=pts, tiles=length, ticks=walk_ticks(length, P))
    return dataclasses.replace(plan, steps=tuple(S))


def test_v3_the_first_walk_is_excused_only_for_the_trees_the_start_stands_in(gd, P):
    """A mutant that excuses the first walk from every tree passed all tests: a first walk that goes through a tree that is not at the start is refused."""
    g = put_trees(open_grid(60, 30), [(15.5, 18.5)])
    job = dataclasses.replace(JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(5, 10)), return_home=False)
    plan = plan_job(job, gd, grid=g)
    k = next(i for i, s in enumerate(plan.steps) if s.kind == "walk")
    forged = _retarget_walk(plan, k, [(15.5, 18.5)], P)
    errs = validate_plan(forged, job=job, grid=g, gd=gd, slots=P.slots, charges=None)
    assert any("passes through the standing tree" in e for e in errs), errs


def test_v3_the_builder_may_not_stand_inside_the_box_of_the_entity_it_places(gd, P):
    g = open_grid(60, 20)
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    k = max(i for i, s in enumerate(plan.steps) if s.kind == "walk" and i < next(j for j, t in enumerate(plan.steps) if t.kind == "place"))
    S = list(plan.steps)
    s = S[k]
    S[k] = dataclasses.replace(s, to=(30.5, 10.5), via=(*[tuple(p) for p in s.via[:-1]], (30.5, 10.5)), tiles=0.0)
    S[k] = dataclasses.replace(S[k], tiles=sum(math.dist(p, q) for p, q in zip(S[k].via, S[k].via[1:])), ticks=s.ticks + 400)
    errs = validate_plan(dataclasses.replace(plan, steps=tuple(S)), job=job, grid=g, gd=gd, slots=P.slots, charges=None)
    assert any("inside the box of the wooden-chest it places" in e for e in errs), errs


def test_v3_a_mine_charged_fewer_ticks_than_its_mining_time_is_refused(gd, P):
    g = put_trees(open_grid(60, 20), [(30.5, 10.5)])
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    forged = dataclasses.replace(plan, steps=tuple(dataclasses.replace(s, ticks=5) if s.kind == "mine" else s for s in plan.steps))
    errs = validate_plan(forged, job=job, grid=g, gd=gd, slots=P.slots, charges=None)
    assert any("its mining time is" in e for e in errs), errs


# ------------------------------------------------------------------------------------------------------------------ P11 (_refine)
_REFINE_TREES = [(3.7985, 9.0254), (9.3122, 8.9019), (12.6136, 11.5451), (5.8446, 2.8178), (4.231, 10.9631), (12.6198, 1.7521), (10.5819, 1.142), (14.3774, 3.731), (10.3518, 7.4871), (11.9688, 10.6583), (5.7065, 7.8898), (13.8966, 4.5047), (2.1947, 12.4927), (14.0672, 10.2255), (14.0339, 14.6157), (13.0338, 9.8594), (14.1173, 11.8069), (12.1128, 3.3085), (2.9712, 7.6648), (10.4497, 10.2206), (7.1031, 8.3795), (3.1367, 7.4116), (7.7911, 7.9027), (12.2969, 2.2381), (9.3788, 13.4595), (14.1075, 10.5526), (6.5453, 6.7526), (3.545, 11.3574), (5.9754, 11.2266), (13.6641, 7.9324), (3.8147, 1.4403), (10.3048, 9.7805), (14.4267, 3.0302), (1.7411, 12.4021), (6.1273, 13.5145), (11.8089, 6.7353), (1.3487, 11.2402), (9.9719, 1.1371), (7.5298, 7.8794), (8.4081, 13.8628), (7.0408, 12.4297), (4.4319, 10.2159), (13.8271, 3.167), (10.3452, 12.3213), (5.2025, 5.8999), (12.6064, 2.696), (8.3408, 13.147), (6.2313, 9.4345)]


def _refine_cost(P, hw, refine):
    g = put_trees(open_grid(16, 16), _REFINE_TREES)
    m = GridMetric(g, P)
    if not refine:
        m._refine = lambda res, *args, **kw: res          # the search without its second pass
    walked, end = m.approach((2.1224, 13.079), (12.8071, 1.6698), 1.0, hw)
    return walked / P.walk_speed + 66 * len(m.last_mines)


def test_p11_the_refinement_pass_finds_a_cheaper_way_that_the_first_search_misses(gd, P):
    """The search charges a tree once per run of moves; the second pass (``_refine``) searches again with the trees the best way mines free of charge.  On
    this forest (found by a random search) it saves 5 ticks; a planner without it fails here, and nothing else in the suite noticed the missing pass."""
    hw = float(P.char_half_width)
    assert _refine_cost(P, hw, True) < _refine_cost(P, hw, False) - 1.0


def test_p8_the_wood_of_the_walk_home_is_given_at_the_stockpile_too(gd, P):
    """Dense forests at float positions, the builder starts away from its stockpile: the mines of the way home (a way that differs from the way out) came after
    the dump was counted and the wood stayed in the inventory ('the job returns to the stockpile but ends holding wood': 2 of 12 plans of the first fuzz)."""
    rng = random.Random(3)
    n = held = 0
    for k in range(40):
        g = put_trees(open_grid(50, 36), [(rng.uniform(1, 49), rng.uniform(1, 35)) for _ in range(int(0.5 * 50 * 36))])
        a = (rng.uniform(1, 49), rng.uniform(1, 35))
        site = (rng.randint(5, 44) + 0.5, rng.randint(5, 30) + 0.5)
        job = dataclasses.replace(JobSpec.build(site, [Placement("wooden-chest", *site)], home=(rng.randint(1, 48), rng.randint(1, 34)), start=a), return_home=True)
        try:
            plan = plan_job(job, gd, grid=g)
        except (Unreachable, Infeasible):
            continue
        n += 1
        gain = sum(c for s in plan.steps if s.kind == "mine" for i, c in s.gain if i == "wood")
        given = sum(s.count for s in plan.steps if s.kind == "give" and s.item == "wood")
        held += int(abs(gain - given) > 1e-9)
    assert n >= 20 and held == 0, (n, held)


# ------------------------------------------------------------------------------------------------------------------ review of 1f550b4
@pytest.mark.parametrize("pos, names", [((30.5, 10.5), ("tree-01", "tree-02")), ((30.5, 10.5001), ("tree-01", "tree-02")), ((30.0, 10.0), ("tree-01", "tree-01"))])
def test_two_trees_at_one_position_are_two_trees_to_mine(gd, P, pos, names):
    """The mined set was keyed on the rounded position: of two stacked trees only one was mined and the chest was placed on the other (336f64a mined both).
    It is keyed on the entity id now; the validator takes the second tree as a second tree too."""
    g = put_trees(open_grid(60, 20), [(pos[0], pos[1], names[0]), (pos[0], pos[1], names[1])])
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5, entity="wooden-chest")], home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    assert sum(1 for s in plan.steps if s.kind == "mine") == 2
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []


def test_p8_the_reserve_grows_and_the_dump_is_the_mined_wood(gd, P):
    """60 columns of trees (240 wood) and 78 stacks of coal in 80 slots: one reserved slot overflows, the plan needs a second trip and gives every piece of wood
    (kills the mutants 'reserve loop cut to (1,)' and 'dump from the planned yields instead of the mine gains')."""
    from factorio_rl.solvers.trips import housekeeping_job
    W = 100
    g = put_trees(open_grid(W, 3), [(15 + k + 0.5, y + 0.5) for k in range(60) for y in range(3)])
    job = housekeeping_job("refuel", [((W - 5, 1), {"coal": 50 * 78})], home=(2, 1))
    plan = plan_job(job, gd, grid=g)
    wood = sum(c for s in plan.steps if s.kind == "mine" for i, c in s.gain if i == "wood")
    given = sum(s.count for s in plan.steps if s.kind == "give" and s.item == "wood")
    assert wood == 240 and given == 240 and len(plan.trips) == 2, (wood, given, len(plan.trips))


def test_p5_a_tree_that_touches_the_tile_but_not_the_box_of_a_machine_is_not_mined(gd, P):
    """The review's lab at (32.5, 29.5) and tree-02 at (30.795, 29.812): the tree overlaps a tile of the 3x3 footprint, not the lab's collision box, so the game
    places over it; the plan mined it (+247 ticks).  A tree whose box does reach the lab's box is still mined and a plan that leaves it is refused."""
    g = put_trees(open_grid(60, 40), [(30.795, 29.812, "tree-02")])
    job = JobSpec.build((32.5, 29.5), [Placement("lab", 32.5, 29.5)], home=(5, 29))
    plan = plan_job(job, gd, grid=g)
    assert not any(s.kind == "mine" for s in plan.steps)
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []
    g2 = put_trees(open_grid(60, 40), [(31.2, 29.5, "tree-02")])
    plan2 = plan_job(job, gd, grid=g2)
    assert any(s.kind == "mine" for s in plan2.steps)
    cut = dataclasses.replace(plan2, steps=tuple(s for s in plan2.steps if s.kind != "mine"))
    assert any("stands on a tree" in e for e in validate_plan(cut, job=job, grid=g2, gd=gd, slots=P.slots, charges=None))


def test_g4_the_remarked_tile_keeps_the_own_entitys_prototype_and_gets_the_trees_id():
    """The layer ``proto`` holds one name per tile: on a tile inside an own entity it stays the entity's (``cells`` reads poles and belts by it; the trees of a
    grid with a table are found by the table, never by this layer), the entity id of the tile is the tree's."""
    from factorio_rl.exec_world import grid_from_reply
    from factorio_rl.solvers.trees import overlapped_tiles
    rows = ["." * 20 for _ in range(20)]
    res = {"x0": 0, "y0": 0, "w": 20, "h": 20, "rows": rows, "trees": [("tree-01", 9.8, 10.5)], "rocks": [],
           "own": [("steam-engine", "generator", 10, 10, 12, 14, 0)]}
    g = grid_from_reply(res)
    inside = [(x, y) for x, y in overlapped_tiles(9.8, 10.5, "tree-01") if g.own[y, x]]
    assert inside and all(g.proto_name(x, y) == "steam-engine" and int(g.entity_id[y, x]) == g.trees[0][0] for x, y in inside)



@pytest.mark.parametrize("entity, centre", [("steam-engine", (30.5, 10.5)), ("boiler", (30.5, 10.0)), ("rocket-silo", (30.5, 10.5))])
def test_a_non_square_machine_is_cleared_and_validated_by_the_same_box(gd, P, entity, centre):
    """The box that decides which trees a placement must clear is the collision box as the data gives it, on both sides (a first version squared it in the
    validator only: 35 of 119 fuzz plans with steam engines and boilers were refused)."""
    rng = random.Random(11)
    n = 0
    for _ in range(25):
        rows = [(centre[0] + rng.uniform(-4.5, 4.5), centre[1] + rng.uniform(-4.5, 4.5)) for _ in range(rng.randint(3, 12))]
        g = put_trees(open_grid(60, 24), rows)
        job = JobSpec.build(centre, [Placement(entity, *centre)], home=(5, 10))
        plan = plan_job(job, gd, grid=g)
        assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=None) == []
        n += 1
    assert n == 25


@pytest.mark.parametrize("entity, centre, corner", [("stone-furnace", (30.0, 10.0), (29, 9)), ("lab", (30.5, 10.5), (31, 11)), ("assembling-machine-1", (30.5, 10.5), (29, 11))])
def test_a_place_with_a_blocked_corner_tile_of_a_machine_is_refused(gd, P, entity, centre, corner):
    """The blocked-ground check at a place reads the machine's own size: water under a corner tile of a 3x3 machine is refused (with a 1x1 footprint it was not
    looked at); water elsewhere leaves the honest plan accepted.  (A 2x2 furnace at an integer centre cannot tell the two apart: its 1x1 footprint covers the same four tiles.)"""
    g = open_grid(60, 20)
    job = JobSpec.build(centre, [Placement(entity, *centre)], home=(5, 10))
    plan = plan_job(job, gd, grid=g)
    far = g.copy()
    far.terrain[15, 45] = int(Terrain.WATER)
    assert validate_plan(plan, job=job, grid=far, gd=gd, slots=P.slots, charges=None) == []
    pond = g.copy()
    pond.terrain[corner[1], corner[0]] = int(Terrain.WATER)
    errs = validate_plan(plan, job=job, grid=pond, gd=gd, slots=P.slots, charges=None)
    assert any("stands on tile" in e for e in errs), errs
