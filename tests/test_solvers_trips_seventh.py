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
