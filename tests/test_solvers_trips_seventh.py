"""Issue 42, the seventh review (pull request 48): 7-V1 to 7-V6, 7-P1 to 7-P4.  No game.  Each test is named for the finding it pins; a forgery test asserts the
SPECIFIC complaint (not merely that something was refused), so a test dies when its own check is taken out."""
import dataclasses

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import Terrain, WorldGrid
from factorio_rl.solvers.steps import Params
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, Store, plan_job
from factorio_rl.solvers.validate import validate_plan

replace = dataclasses.replace


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


@pytest.fixture(scope="module")
def P(gd):
    return Params.load(gd)


def open_grid(w=60, h=30):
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


def has(errs, needle):
    return any(needle in e for e in errs)


def chests_job(n=4, x=30.5, y=10.5):
    return JobSpec.build((x, y), [Placement("wooden-chest", x + i, y) for i in range(n)], home=(5, 10))


def belts_job(n=10, x=30.5, y=10.5):
    return JobSpec.build((x, y), [Placement("transport-belt", x + i, y) for i in range(n)], home=(5, 10), handcraft={"transport-belt": n})


def plan_of(job, gd, grid=None):
    plan = plan_job(job, gd, grid=grid)
    assert validate_plan(plan, job=job, grid=grid, gd=gd) == []
    return plan


def swap(plan, pred, fn):
    return replace(plan, steps=tuple(fn(s) if pred(s) else s for s in plan.steps))


# ------------------------------------------------------------------------------------------------------------------- 7-V1
def test_v1_honest_hand_crafts_are_accepted(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    assert any(s.kind == "craft" for s in plan.steps)


def test_v1_a_take_on_the_hand_track_is_refused(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "take", lambda s: replace(s, track="hand"))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "a take on the hand track")


def test_v1_a_mine_on_the_hand_track_gaining_the_bill_is_refused(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "take", lambda s: replace(s, kind="mine", track="hand", gain=((s.item, s.count),), entity="tree-01"))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "a mine on the hand track")


def test_v1_a_craft_without_its_ingredients_is_refused(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "take", lambda s: replace(s, kind="craft", track="hand", consume=(), gain=((s.item, s.count),), ticks=1))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "craft of wooden-chest") and has(errs, "not among the ingredients")


def test_v1_a_craft_gaining_more_than_its_recipes_make_is_refused(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "craft", lambda s: replace(s, gain=s.gain + (("coal", 3.0),)))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "its recipes make")
    doubled = swap(plan, lambda s: s.kind == "craft", lambda s: replace(s, gain=tuple((i, n * 2) for i, n in s.gain)))
    assert has(validate_plan(doubled, job=job, grid=None, gd=gd), "not among the ingredients")


def test_v1_a_craft_that_consumes_nothing_the_recipe_uses_is_refused(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "craft", lambda s: replace(s, consume=s.consume + (("coal", 5.0),)))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "that its recipes do not use")


def test_v1_a_craft_charged_fewer_ticks_than_its_recipes_need_is_refused(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "craft", lambda s: replace(s, ticks=s.ticks - 1))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "the recipes need")


def test_v1_a_craft_on_the_builder_track_is_refused(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "craft", lambda s: replace(s, track="builder"))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "a craft on the builder's track")


def test_v1_a_place_of_count_zero_with_no_take_is_refused(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = replace(plan, steps=tuple(replace(s, count=0) if s.kind == "place" else s for s in plan.steps if s.kind != "take"))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "a place moves exactly one")


def test_v1_a_pickup_counted_for_many_is_refused(gd):
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5 + i, 10.5) for i in range(3)], kind="remove", home=(5, 10))
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "pick", lambda s: replace(s, count=21))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "a pick moves exactly one")


def test_v1_a_negative_take_is_refused(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "take", lambda s: replace(s, count=-3))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "a count of")


# ------------------------------------------------------------------------------------------------------------------- 7-V2
def test_v2_a_place_step_names_the_entity_the_job_places_there(gd):
    job = JobSpec.build((30.5, 10.5), [Placement("stone-furnace", 30.0, 10.0), Placement("stone-furnace", 33.0, 10.0)], home=(5, 10))
    plan = plan_of(job, gd)
    forged = swap(plan, lambda s: s.kind == "place", lambda s: replace(s, entity="transport-belt"))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "the job places a stone-furnace there")


def test_v2_a_silo_named_as_a_pole_still_stands_on_the_trees_it_covers(gd):
    """A rocket silo whose place step says small-electric-pole and whose mine of the tree under it is dropped: the 1x1 box of the pole touches no tree, the silo's box does."""
    g = put_trees(open_grid(), [(27.0, 8.0)])
    job = JobSpec.build((30.5, 10.5), [Placement("rocket-silo", 30.5, 10.5)], home=(5, 10), clearings=())
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []
    assert any(s.kind == "mine" for s in plan.steps)
    forged = replace(plan, steps=tuple(replace(s, entity="small-electric-pole") if s.kind == "place" else s for s in plan.steps if s.kind != "mine"))
    errs = validate_plan(forged, job=job, grid=g, gd=gd)
    assert has(errs, "the job places a rocket-silo there")
    assert has(errs, "stands on a tree that is still there")                 # judged by the silo's box, the job's entity


# ------------------------------------------------------------------------------------------------------------------- 7-P1
@pytest.mark.parametrize("name", ["tree-01", "dead-grey-trunk", "dry-tree"])
def test_p1_the_routers_own_clearing_of_a_tree_on_a_grid_without_a_table_validates(gd, name):
    """The reviewer's recipe (no seed): a text grid with no tree table holding one tree of ``name`` on tile (15, 4), a pipe placed there, the clearing list made by the
    router's own helper.  The planner, ``clearings_in`` and the validator all name the tree by the grid's prototype (the rename to tree-01 was one model too many)."""
    from factorio_rl.solvers import CostModel
    from factorio_rl.solvers.router import _clearings
    g = WorldGrid(np.zeros((9, 30), np.uint8), names=(name,))
    g.terrain[4, 15] = int(Terrain.TREE)
    g.proto[4, 15] = 0
    cl = _clearings(g, CostModel.from_gamedata(gd), [(15, 4)])
    assert [c.proto for c in cl] == [name]
    job = JobSpec.build((15, 4), [Placement("pipe", 15.5, 4.5)], home=(2.5, 4.5), clearings=cl, kind="connect")
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []
    assert [s.entity for s in plan.steps if s.kind == "mine"] == [name]


def test_p1_tree_list_and_clearings_in_keep_the_grids_prototype_and_its_true_box(gd):
    from factorio_rl.solvers.clearing import clearings_in
    from factorio_rl.solvers.trees import box_of, tree_list
    for name in ("dead-grey-trunk", "dry-tree"):
        g = WorldGrid(np.zeros((9, 30), np.uint8), names=(name,))
        g.terrain[4, 15] = int(Terrain.TREE)
        g.proto[4, 15] = 0
        assert [(n, x, y) for _, n, x, y in tree_list(g)] == [(name, 15.5, 4.5)]
        assert [c.proto for c in clearings_in(g, [(15, 4)], gd, Params.load(gd))] == [name]
        assert max(abs(v) for v in box_of(name)) > 0.5                                         # a box that leaves its tile: the case the rename was for


# ------------------------------------------------------------------------------------------------------------------- 7-V3, 7-V4, 7-P2
def mines_of(plan):
    return [s for s in plan.steps if s.kind == "mine"]


def test_v3_a_turned_steam_engine_clears_the_trees_in_its_turned_box(gd):
    """The steam engine's box is 2.5 x 4.7 about its centre, 5 x 3 tiles when it heads east.  A tree at (32.5, 10.5) is under the turned engine and beside the
    unturned one: the job that says east clears it and the plan validates; the same plan without the mine is refused; the job that says nothing about the heading
    is judged by its footprint as given (north) and the tree is not its business."""
    g = put_trees(open_grid(), [(32.5, 10.5)])
    east = JobSpec.build((30.5, 10.5), [Placement("steam-engine", 30.5, 10.5, direction=1)], home=(5, 10))
    plan = plan_of(east, gd, g)
    assert len(mines_of(plan)) == 1
    forged = replace(plan, steps=tuple(s for s in plan.steps if s.kind != "mine"))
    assert has(validate_plan(forged, job=east, grid=g, gd=gd), "stands on a tree that is still there")
    north = JobSpec.build((30.5, 10.5), [Placement("steam-engine", 30.5, 10.5)], home=(5, 10))
    assert mines_of(plan_of(north, gd, g)) == []


def test_v3_the_validator_takes_the_footprint_from_the_jobs_heading(gd):
    """A steam engine headed east covers tile (32, 10); with water there the plan of the same job headed north (3 x 5 tiles, 29 to 32) is refused against the east job."""
    g = open_grid()
    g.terrain[10, 32] = int(Terrain.WATER)
    north = JobSpec.build((30.5, 10.5), [Placement("steam-engine", 30.5, 10.5)], home=(5, 10))
    plan = plan_of(north, gd, g)
    east = JobSpec.build((30.5, 10.5), [Placement("steam-engine", 30.5, 10.5, direction=1)], home=(5, 10))
    errs = validate_plan(plan, job=east, grid=g, gd=gd)
    assert has(errs, "is blocked ground") and has(errs, "(32, 10)")


def test_v3_a_turned_boiler_is_solid_in_its_turned_box(gd):
    """After a boiler headed east is placed the next walk may not go through its turned box (the unknown heading took the square that holds it, which is looser for a
    walk along the long side and tighter across)."""
    from factorio_rl.solvers.trips import solid_box
    b = solid_box("boiler", gd, 1)
    assert b == pytest.approx((-0.79, -1.29, 0.79, 1.29))
    assert solid_box("boiler", gd, 0) == pytest.approx((-1.29, -0.79, 1.29, 0.79))
    assert solid_box("boiler", gd, 2) == pytest.approx((-1.29, -0.79, 1.29, 0.79))
    assert solid_box("boiler", gd, 3) == pytest.approx((-0.79, -1.29, 0.79, 1.29))
    r = solid_box("boiler", gd)
    assert r == pytest.approx((-1.29, -1.29, 1.29, 1.29))                    # unknown: the square, as before


def test_p2_a_tree_on_the_tile_above_the_offshore_pump_is_cleared_by_the_pumps_box(gd):
    """The pump is 1 x 1 in the data but its box runs from y -1.05 to +0.3: a tree at (20.5, 9.3) stands on the tile above the footprint and inside the box."""
    g = put_trees(open_grid(), [(20.5, 9.3)])
    job = JobSpec.build((20.5, 10.5), [Placement("offshore-pump", 20.5, 10.5)], home=(5, 10))
    plan = plan_of(job, gd, g)
    assert len(mines_of(plan)) == 1
    forged = replace(plan, steps=tuple(s for s in plan.steps if s.kind != "mine"))
    assert has(validate_plan(forged, job=job, grid=g, gd=gd), "stands on a tree that is still there")


def test_v4_two_trees_of_one_prototype_at_one_position_are_two_mines(gd):
    """Stacked trees (two ids, one prototype, one point): the honest plan mines both and is accepted; the plan that mines one is refused."""
    g = put_trees(open_grid(), [(20.5, 10.5), (20.5, 10.5)])
    job = JobSpec.build((20.5, 10.5), [Placement("wooden-chest", 20.5, 10.5)], home=(5, 10))
    plan = plan_of(job, gd, g)
    ms = [i for i, s in enumerate(plan.steps) if s.kind == "mine"]
    assert len(ms) == 2
    one = replace(plan, steps=tuple(s for i, s in enumerate(plan.steps) if i != ms[-1]))
    assert has(validate_plan(one, job=job, grid=g, gd=gd), "stands on a tree that is still there")


# ------------------------------------------------------------------------------------------------------------------- 7-V5: one test per check
import math

from factorio_rl.solvers.trips import housekeeping_job


def retimed(plan, steps):
    """The builder's steps with a consistent t0 chain and every non-walk step standing where the last walk ended; the plan's tick total follows."""
    t, cur, out = 0, None, []
    for s in steps:
        if s.track == "builder":
            if cur is not None and s.kind != "walk":
                s = replace(s, at=cur)
            s = replace(s, t0=t)
            t = s.t0 + s.ticks
            if s.kind == "walk":
                cur = tuple(s.to)
        out.append(s)
    return replace(plan, steps=tuple(out), ticks=t)


def far(plan, kind, dx):
    """The walk before the first ``kind`` step ends ``dx`` tiles beyond the step's target; the walk is charged what it needs, so only the reach is wrong."""
    st = list(plan.steps)
    j = next(i for i, s in enumerate(st) if s.kind == kind and s.track == "builder")
    k = max(i for i in range(j) if st[i].kind == "walk")
    w, new = st[k], (st[j].to[0] + dx, st[j].to[1])
    length = math.hypot(new[0] - w.at[0], new[1] - w.at[1])
    st[k] = replace(w, to=new, via=(tuple(w.at), new), tiles=length, ticks=int(math.ceil(length / 0.1484375 * 1.15)) + 5)
    return retimed(plan, st)


def cliff_job(gd):
    ex = gd.cliff["explosive"]
    return JobSpec(kind="connect", stops=(Stop(tile=(30, 0), capsule_tiles=((30, 0), (30, 4))),), stores=(Store((0, 0), {ex: 2}),))


def test_v5_place_reach(gd):
    job = chests_job()
    forged = far(plan_of(job, gd), "place", 12.0)
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(place): done from")


def test_v5_take_reach(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    job2 = replace(job, start=(5.0 + 15.0, 10.0))                  # the builder stands 15 tiles from the stockpile when it takes
    assert has(validate_plan(plan, job=job2, grid=None, gd=gd), "(take): done from")


def test_v5_give_reach(gd):
    job = housekeeping_job("refuel", [((30, 10), {"coal": 20})], home=(5, 10))
    forged = far(plan_of(job, gd), "give", 12.0)
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(give): done from")


def test_v5_throw_range(gd):
    job = cliff_job(gd)
    forged = far(plan_of(job, gd), "throw", 40.0)
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(throw): thrown from")


def test_v5_throw_ticks(gd):
    job = cliff_job(gd)
    plan = plan_of(job, gd)
    forged = retimed(plan, [replace(s, ticks=1) if s.kind == "throw" else s for s in plan.steps])
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(throw): charged 1 ticks")


def test_v5_a_capsule_tile_is_never_cleared(gd):
    job = cliff_job(gd)
    plan = plan_of(job, gd)
    forged = retimed(plan, [s for s in plan.steps if s.kind != "throw"])
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "is never cleared by the blast")


def test_v5_the_pickup_is_made(gd):
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5 + i, 10.5) for i in range(3)], kind="remove", home=(5, 10))
    plan = plan_of(job, gd)
    last = max(i for i, s in enumerate(plan.steps) if s.kind == "pick")
    forged = retimed(plan, [s for i, s in enumerate(plan.steps) if i != last])
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "is never picked up")


def test_v5_the_slots_of_the_inventory(gd):
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5), Placement("stone-furnace", 33.0, 10.0), Placement("inserter", 36.5, 10.5)], home=(5, 10))
    plan = plan_of(job, gd)
    assert has(validate_plan(plan, job=job, grid=None, gd=gd, slots=2), "of 2 slots")


def test_v5_the_plans_tick_total(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    assert has(validate_plan(replace(plan, ticks=plan.ticks + 5), job=job, grid=None, gd=gd), "the plan says")


def test_v5_negative_ticks(gd):
    """The second transfer of a chest visit is charged 0, so no other check prices it: a step of -1 ticks is the generic check's."""
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5), Placement("stone-furnace", 33.0, 10.0)], home=(5, 10))
    plan = plan_of(job, gd)
    takes = [i for i, s in enumerate(plan.steps) if s.kind == "take"]
    assert plan.steps[takes[1]].ticks == 0
    forged = replace(plan, steps=tuple(replace(s, ticks=-1) if i == takes[1] else s for i, s in enumerate(plan.steps)))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(take): charged -1 ticks")


def test_v5_the_recorded_tiles_of_a_walk(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    forged = replace(plan, steps=tuple(replace(s, tiles=s.tiles * 0.5) if s.kind == "walk" and s.tiles > 3 else s for s in plan.steps))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "is recorded as")


def test_v5_a_place_in_a_remove_job_and_a_pick_in_a_build_job(gd):
    build = chests_job()
    plan = plan_of(build, gd)
    forged = replace(plan, steps=tuple(replace(s, kind="pick") if s.kind == "place" else s for s in plan.steps))
    assert has(validate_plan(forged, job=build, grid=None, gd=gd), "a pick in a build job")
    remove = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], kind="remove", home=(5, 10))
    plan = plan_of(remove, gd)
    forged = replace(plan, steps=tuple(replace(s, kind="place") if s.kind == "pick" else s for s in plan.steps))
    assert has(validate_plan(forged, job=remove, grid=None, gd=gd), "a place in a remove job")


def test_v5_the_clearing_tiles_are_trees_on_the_grid(gd):
    g = put_trees(open_grid(), [(20.5, 10.5)])
    job = JobSpec.build((20.5, 10.5), [Placement("wooden-chest", 20.5, 10.5)], home=(5, 10))
    plan = plan_of(job, gd, g)
    from factorio_rl.solvers.clearing import clearings_in
    cl = clearings_in(g, [(20, 10)], gd, Params.load(gd))
    job_cl = JobSpec.build((20.5, 10.5), [Placement("wooden-chest", 20.5, 10.5)], home=(5, 10), clearings=cl)
    plan = plan_of(job_cl, gd, g)
    g2 = open_grid()
    g2.trees = g.trees
    g2.entity_id[:] = g.entity_id
    errs = validate_plan(plan, job=job_cl, grid=g2, gd=gd)               # the grid the plan is judged on has no tree on those tiles
    assert has(errs, "is not a tree on the grid")


def test_v5_a_hand_step_charged_nothing(gd):
    job = belts_job()
    plan = plan_of(job, gd)
    forged = replace(plan, steps=tuple(replace(s, ticks=0) if s.kind == "craft" else s for s in plan.steps))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "(craft): charged 0 ticks")


def test_v5_a_tree_in_the_way_is_mined_once(gd):
    g = open_grid(40, 12)
    g.terrain[0:5, 16:26] = int(Terrain.WATER)
    g.terrain[7:12, 16:26] = int(Terrain.WATER)
    put_trees(g, [(20.5, 5.5), (20.5, 6.5)])
    job = JobSpec.build((35.5, 6.5), [Placement("wooden-chest", 35.5, 6.5)], home=(3, 6))
    plan = plan_of(job, gd, g)
    way = [i for i, s in enumerate(plan.steps) if s.kind == "mine" and s.note == "a tree in the way"]
    assert way
    st = list(plan.steps)
    st.insert(way[0] + 1, st[way[0]])
    forged = retimed(plan, st)
    assert has(validate_plan(forged, job=job, grid=g, gd=gd), "not (or no longer) a clearing of the job")


# ------------------------------------------------------------------------------------------------------------------- 7-V5: the builder calls the validator
class _FakeGame:
    def __init__(self, rows, hint, home, char, x0=100, y0=200, stock=None, own=()):
        self.rows, self.hint, self.home, self.char, self.x0, self.y0, self.stock, self.own, self.sent = rows, hint, home, char, x0, y0, stock or {}, list(own), []

    def call(self, op, **kw):
        if op == "macro_builder_prepare":
            return {"ok": True, "hint": self.hint, "home": self.home, "char": self.char, "stock": self.stock, "tick": 1, "origin": [0, 0], "reach": 10}
        if op == "macro_world":
            x, y, w, h = kw["x0"], kw["y0"], kw["w"], kw["h"]
            rows = ["".join(self.rows[j - self.y0][i - self.x0] if 0 <= j - self.y0 < len(self.rows) and 0 <= i - self.x0 < len(self.rows[0]) else "." for i in range(x, x + w)) for j in range(y, y + h)]
            return {"ok": True, "x0": x, "y0": y, "w": w, "h": h, "rows": rows, "trees": [], "rocks": [], "own": self.own}
        if op == "macro_builder_plan":
            self.sent.append(kw)
            return {"ok": True}
        raise AssertionError(op)


def test_v5_the_real_builder_hands_every_plan_to_validate_plan(gd, monkeypatch):
    """A plan the planner side forges (every place consuming 0, no take needed) must come back as a refusal naming validate_plan; with the call removed from
    ``exec_builder._plan`` the builder would send it to the game.  (A test of its own: ``test_exec_builder.py`` passed 24 of 24 without the call.)"""
    from factorio_rl import exec_builder as eb
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(gd, logistics="inserters", builder_jobs=True)
    real = eb._solvers()

    def forged_plan_job(job, gd_, **kw):
        plan = real["plan_job"](job, gd_, **kw)
        return replace(plan, steps=tuple(replace(s, count=0) if s.kind == "place" else s for s in plan.steps if s.kind != "take"))
    game = _FakeGame(["." * 80 for _ in range(60)], hint=[130, 220, 135, 226], home=[120.0, 215.0], char=[120.0, 215.0],
                     stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5},
                     own=[("small-electric-pole", "electric-pole", 118, 215, 118, 215, 0)])
    monkeypatch.setattr(eb, "_solvers", lambda: {**real, "plan_job": forged_plan_job})
    rec = eb.RealBuilder(spec, eb.BuilderConfig()).prepare(game, "stone-furnace:iron-plate")
    assert len(game.sent) == 1 and "plan" not in game.sent[0] and game.sent[0]["fail"].startswith("validate_plan:")      # the game is told the job failed, with the validator's reason


# ------------------------------------------------------------------------------------------------------------------- 7-V6, 7-P4
def test_v6_a_start_box_on_blocked_ground_may_leave_it_but_not_walk_deeper_into_it(gd):
    """The start (9.9, 5.5) has its box 0.1 over a water tile.  The honest first step out is accepted; a first walk that goes 0.55 into the pond is refused."""
    g = open_grid(30, 12)
    g.terrain[4:8, 10] = int(Terrain.WATER)
    job = JobSpec.build((20.5, 5.5), [Placement("wooden-chest", 20.5, 5.5)], home=(5, 5), start=(9.9, 5.5))
    plan = plan_of(job, gd, g)
    w = next(s for s in plan.steps if s.kind == "walk")
    via = (tuple(w.at), (10.45, 5.5))
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(via, via[1:]))
    forged = replace(plan, steps=tuple(replace(s, via=via, to=(10.45, 5.5), tiles=length, ticks=int(math.ceil(length / 0.1484375 * 1.15)) + 5) if s is w else s for s in plan.steps))
    assert has(validate_plan(forged, job=job, grid=g, gd=gd), "overlaps blocked ground")


def test_v6_a_water_corner_clipped_by_a_hundredth_of_a_tile_is_a_hit(gd):
    """The segment from (9.0, 10.62) to (10.62, 9.0) passes 0.014 inside the character's box around the corner (10, 10) of a water tile; the old 0.05 sampling stepped over it."""
    open_g = open_grid(30, 20)
    job = JobSpec.build((20.5, 5.5), [Placement("wooden-chest", 20.5, 5.5)], home=(5, 5), start=(9.0, 10.62))
    plan = plan_of(job, gd, open_g)
    g = open_grid(30, 20)
    g.terrain[10, 10] = int(Terrain.WATER)
    seg = ((9.0, 10.62), (10.62, 9.0))
    L = math.hypot(1.62, 1.62)
    w = next(s for s in plan.steps if s.kind == "walk")
    forged = replace(plan, steps=tuple(replace(s, via=seg, to=seg[1], tiles=L, ticks=int(math.ceil(L / 0.1484375 * 1.15)) + 5) if s is w else s for s in plan.steps))
    assert has(validate_plan(forged, job=job, grid=g, gd=gd), "tile (10, 10)")
    safe = replace(plan, steps=tuple(replace(s, via=((9.0, 10.58), (10.58, 9.0)), to=(10.58, 9.0), tiles=L, ticks=int(math.ceil(L / 0.1484375 * 1.15)) + 5) if s is w else s for s in plan.steps))
    assert not has(validate_plan(safe, job=job, grid=g, gd=gd), "tile (10, 10)")           # 0.02 further out: clear


def test_v6_a_nan_in_a_walk_is_a_finding_not_an_exception(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    w = next(s for s in plan.steps if s.kind == "walk")
    for bad in (replace(w, via=(tuple(w.at), (float("nan"), 1.0))), replace(w, to=(float("nan"), 1.0)), replace(w, ticks=float("nan")), replace(w, tiles=float("inf"))):
        forged = replace(plan, steps=tuple(bad if s is w else s for s in plan.steps))
        assert has(validate_plan(forged, job=job, grid=open_grid(), gd=gd), "not a finite number")


def test_v6_the_end_position_and_the_trips_of_a_plan_are_checked(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    assert has(validate_plan(replace(plan, end_pos=(0.0, 0.0)), job=job, grid=None, gd=gd), "the plan says the character ends at")
    t0 = replace(plan.trips[0], peak_slots=99)
    assert has(validate_plan(replace(plan, trips=(t0,) + plan.trips[1:]), job=job, grid=None, gd=gd), "says it needs 99 slots")
    t2 = replace(plan.trips[0], end=plan.trips[0].t0 - 1)
    assert has(validate_plan(replace(plan, trips=(t2,) + plan.trips[1:]), job=job, grid=None, gd=gd), "before it starts")


def test_p4_the_wood_of_150_trees_in_the_way_gets_the_slots_it_needs(gd, P):
    """150 columns of trees to cross (600 wood, six slots) and 78 stacks of coal in 80 slots: the reserve grows past four slots, the plan makes two trips and every piece of wood is given."""
    W = 200
    g = put_trees(open_grid(W, 3), [(15 + k + 0.5, y + 0.5) for k in range(150) for y in range(3)])
    job = housekeeping_job("refuel", [((W - 5, 1), {"coal": 50 * 78})], home=(2, 1))
    plan = plan_job(job, gd, grid=g)
    wood = sum(c for s in plan.steps if s.kind == "mine" for i, c in s.gain if i == "wood")
    given = sum(s.count for s in plan.steps if s.kind == "give" and s.item == "wood")
    assert wood == 600 and given == 600 and len(plan.trips) == 2, (wood, given, len(plan.trips))


def test_p4_a_clearing_with_the_id_minus_one_listed_twice_is_mined_once(gd, P):
    from factorio_rl.solvers.router import Clearing
    g = put_trees(open_grid(), [(20.5, 10.5)])
    c = Clearing(entity_id=-1, x=20, y=10, proto="tree-01", seconds=0.55, yields=(("wood", 4),))
    job = JobSpec.build((20.5, 10.5), [Placement("wooden-chest", 20.5, 10.5)], home=(5, 10), clearings=(c, c))
    plan = plan_job(job, gd, grid=g)
    assert len(mines_of(plan)) == 1
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []
    g2 = open_grid()                                                           # no table: the tile alone holds the tree
    g2.terrain[10, 20] = int(Terrain.TREE)
    plan2 = plan_job(job, gd, grid=g2)
    assert len(mines_of(plan2)) == 1 and validate_plan(plan2, job=job, grid=g2, gd=gd) == []


# ------------------------------------------------------------------------------------------------------------------- the hand's one queue (opus review of 0a5afb2, item 1)
def two_craft_job():
    x, y = 12.5, 10.5
    pl = [Placement("iron-chest", x + i, y) for i in range(4)] + [Placement("inserter", x + i, y + 2) for i in range(4)]
    return JobSpec.build((x, y), pl, home=(5, 10), handcraft={"iron-chest": 4, "inserter": 4})


def shortened_waits(steps, by):
    return [replace(s, ticks=max(1, s.ticks - by)) if (s.kind == "wait" and s.track == "builder") else s for s in steps]


def test_q1_honest_two_craft_plan_is_accepted_and_runs_one_queue(gd):
    job = two_craft_job()
    plan = plan_of(job, gd)
    cr = [s for s in plan.steps if s.kind == "craft"]
    assert len(cr) == 2 and cr[1].t0 >= cr[0].end and all(c.t0 >= c.queued for c in cr)


def test_q1_parallel_hand_crafts_are_refused(gd):
    job = two_craft_job()
    plan = plan_of(job, gd)
    S = list(plan.steps)
    T = [replace(s, t0=max(0, s.queued)) if s.kind == "craft" else s for s in S]
    cut = max(s.end for s in S if s.kind == "craft") - max(s.end for s in T if s.kind == "craft")
    forged = retimed(plan, shortened_waits(T, cut))
    assert forged.ticks < plan.ticks
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "the hand crafts one thing at a time")


def test_q1_a_craft_that_starts_before_it_is_queued_is_refused(gd):
    job = two_craft_job()
    plan = plan_of(job, gd)
    T = [replace(s, t0=max(0, s.t0 - 60)) if s.kind == "craft" else s for s in plan.steps]
    forged = retimed(plan, shortened_waits(T, 60))
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "before it is queued")


def test_q1_a_product_is_not_used_before_its_craft_ends(gd):
    """The builder's wait is cut so the first placement of a crafted item starts before the craft is done."""
    job = two_craft_job()
    plan = plan_of(job, gd)
    forged = retimed(plan, shortened_waits(plan.steps, 5))
    errs = validate_plan(forged, job=job, grid=None, gd=gd)
    assert has(errs, "but the character holds")


def test_q1_the_queue_is_first_in_first_out(gd):
    job = two_craft_job()
    plan = plan_of(job, gd)
    cr = [i for i, s in enumerate(plan.steps) if s.kind == "craft"]
    st = list(plan.steps)
    st[cr[0]], st[cr[1]] = replace(st[cr[0]], queued=st[cr[1]].queued + 1), st[cr[1]]
    assert has(validate_plan(replace(plan, steps=tuple(st)), job=job, grid=None, gd=gd), "first in, first out")


# ------------------------------------------------------------------------------------------------------------------- 7-P3 (the reviewer's ring.py, seed 5)
def _ring_case(it, gd):
    """Jobs 40, 73 and 138 of the reviewer's ``ring.py 300 5``: a boiler, heat exchanger or storage tank at (26.5, 26.0) inside 1 to 3 rings of trees (radius 2.5 to 6) with a few trees
    inside and a forest around.  Same generator and random streams as his script (one ``Random(5 * 7919 + it)`` a job)."""
    import json
    import math
    import random
    from factorio_rl.solvers.trees import overlapped_tiles
    trees = sorted(json.load(open(paths.GAMEDATA_CACHE / "data-raw-dump.json"))["tree"])
    rng = random.Random(5 * 7919 + it)
    W = H = 50
    g = WorldGrid(np.zeros((H, W), np.uint8), names=("tree-01", "big-rock", "huge-rock"))
    sz = {"boiler": (3, 2), "heat-exchanger": (3, 2), "storage-tank": (3, 3)}
    ent = rng.choice(list(sz))
    w, h = sz[ent]
    cx, cy = 25 + w / 2.0, 25 + h / 2.0
    rows, e = [], 4000
    r0, thick, step = rng.uniform(2.5, 6.0), rng.choice([1, 2, 3]), rng.uniform(0.6, 1.0)
    for k in range(thick):
        r = r0 + 0.9 * k
        n = int(2 * math.pi * r / step)
        for j in range(n):
            a = 2 * math.pi * j / n + rng.uniform(-0.05, 0.05)
            e += 1
            rows.append((e, rng.choice(trees), cx + r * math.cos(a), cy + r * math.sin(a)))
    for _ in range(rng.randint(0, 12)):
        e += 1
        rows.append((e, rng.choice(trees), cx + rng.uniform(-r0 + 0.5, r0 - 0.5), cy + rng.uniform(-r0 + 0.5, r0 - 0.5)))
    for _ in range(int(rng.choice([0, 0.1, 0.3]) * W * H)):
        e += 1
        rows.append((e, rng.choice(trees), rng.uniform(1, W - 1), rng.uniform(1, H - 1)))
    for ee, n, x, y in rows:
        for tx, ty in overlapped_tiles(x, y, n):
            if 0 <= tx < W and 0 <= ty < H:
                g.terrain[ty, tx] = int(Terrain.TREE)
                if g.entity_id[ty, tx] == 0:
                    g.entity_id[ty, tx] = ee
    g.trees = tuple(rows)
    home = (rng.choice([2, 46]), rng.randint(2, 46))
    g.terrain[home[1], home[0]] = 0
    d = rng.choice([None, None, 0, 1, 2, 3])
    if d is not None and d % 2:
        cx, cy = 25 + h / 2.0, 25 + w / 2.0
    job = JobSpec.build((cx, cy), [Placement(ent, cx, cy, entity=ent, direction=d)], home=home)
    return job, g


@pytest.mark.parametrize("it", [40, 73, 138])
def test_p3_a_machine_in_a_ring_of_trees_is_planned_and_the_builder_leaves_its_box(gd, it):
    """The builder had mined its way to the tree under the machine and stood inside the machine's box when it placed it: ``step_off`` found no stand among the nine
    points it tried and went on silently.  It now tries the whole boundary and wider."""
    job, g = _ring_case(it, gd)
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []


# ------------------------------------------------------------------------------------------------------------------- three checks no test pinned (opus review of 0a5afb2, item 3)
def test_v5_a_hauls_pickup_is_taken(gd):
    job = housekeeping_job("haul", [], takes=[((30, 10), {"iron-plate": 120})], home=(5, 10))
    plan = plan_of(job, gd)
    far_takes = [i for i, s in enumerate(plan.steps) if s.kind == "take" and s.to is not None and abs(s.to[0] - 5.5) > 1.0]
    assert far_takes
    forged = retimed(plan, [s for i, s in enumerate(plan.steps) if i not in far_takes])
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "of the pick-up at the chest at")


def test_v5_a_job_that_returns_to_the_stockpile_ends_within_reach_of_it(gd):
    job = chests_job()
    plan = plan_of(job, gd)
    last = max(i for i, s in enumerate(plan.steps) if s.kind == "walk" and s.note == "to the stockpile")
    forged = retimed(plan, [s for i, s in enumerate(plan.steps) if i != last])
    assert has(validate_plan(forged, job=job, grid=None, gd=gd), "the job returns to the stockpile but ends at")


def test_v5_a_throw_outside_the_grid_is_refused(gd):
    job = cliff_job(gd)
    plan = plan_of(job, gd)
    g = open_grid(60, 10)
    forged = replace(plan, steps=tuple(replace(s, to=(-3.0, 3.0)) if s.kind == "throw" else s for s in plan.steps))
    assert has(validate_plan(forged, job=job, grid=g, gd=gd), "outside the grid")


def test_v4_an_offshore_pump_whose_box_covers_a_cliff_or_rock_beside_its_footprint_is_refused(gd):
    """The pump's box runs 1.05 north of its centre: the tile above is under it.  Water there is the pump's business; a cliff or a rock is not."""
    job = JobSpec.build((20.5, 10.5), [Placement("offshore-pump", 20.5, 10.5)], home=(5, 10))
    plan = plan_of(job, gd, open_grid())
    water = open_grid()
    water.terrain[9, 20] = int(Terrain.WATER)
    assert validate_plan(plan, job=job, grid=water, gd=gd) == []
    for what in (Terrain.CLIFF, Terrain.ROCK):
        g = open_grid()
        g.terrain[9, 20] = int(what)
        assert has(validate_plan(plan, job=job, grid=g, gd=gd), "beside its footprint")
