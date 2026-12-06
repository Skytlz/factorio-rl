"""The start of a job is judged by the character's collision box against the TRUE boxes of what stands, not by an entity's whole tile (issue 42, fix-executor-ninth).

An own pole fills its whole tile in the grid (nothing may be placed on it) but its real box is 0.3 wide; the character really stands beside it, in its tile.  The planner's
start rule (``GridMetric.check_start``) and the validator's (``_Ground``) are separate code and both judge by the box.  No game.  Each test names what it pins."""
import dataclasses
import math

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import WorldGrid
from factorio_rl.solvers.steps import Unreachable
from factorio_rl.solvers.trips import JobSpec, Placement, plan_job
from factorio_rl.solvers.validate import validate_plan

replace = dataclasses.replace


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


def grid_with(ch="P", at=(20, 10)):
    rows = ["." * 60 for _ in range(30)]
    r = list(rows[at[1]])
    r[at[0]] = ch
    rows[at[1]] = "".join(r)
    return WorldGrid.from_text(rows)


def job_from(start):
    return JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5 + i, 10.5) for i in range(2)], home=(5, 10), start=start)


POLE = (20.35, 10.35, 20.65, 10.65)       # the pole's true box (the data file: 0.3 wide) about the centre of tile (20, 10)
BESIDE = [(20.85, 10.04), (20.15, 10.5), (20.5, 10.1), (20.5, 10.9), (20.9, 10.9), (20.85, 10.5)]   # the character's box (0.4 wide) touches the pole's box or is clear of it, in the pole's tile


def test_a_start_beside_a_pole_in_its_tile_plans_and_validates(gd):
    g = grid_with()
    for st in BESIDE:
        job = job_from(st)
        plan = plan_job(job, gd, grid=g)
        assert validate_plan(plan, job=job, grid=g, gd=gd) == [], st
        walk = next(s for s in plan.steps if s.kind == "walk")
        assert tuple(walk.at) == pytest.approx(st)


def test_the_first_walk_goes_round_the_pole_not_through_its_box(gd):
    g = grid_with()
    job = job_from((20.5, 10.1))                       # the store is to the west: the straight line to the first point would cut the pole's corner
    plan = plan_job(job, gd, grid=g)
    walk = next(s for s in plan.steps if s.kind == "walk")
    via = [tuple(p) for p in walk.via]
    assert len(via) >= 3, "the way round is part of the polyline"
    E = (POLE[0] - 0.2, POLE[1] - 0.2, POLE[2] + 0.2, POLE[3] + 0.2)
    for p, q in zip(via, via[1:]):                     # no point of any segment is inside the pole's box enlarged by the character's half width
        for k in range(201):
            x, y = p[0] + (q[0] - p[0]) * k / 200, p[1] + (q[1] - p[1]) * k / 200
            assert not (E[0] + 1e-6 < x < E[2] - 1e-6 and E[1] + 1e-6 < y < E[3] - 1e-6), (p, q, x, y)
    length = sum(math.dist(p, q) for p, q in zip(via, via[1:]))
    assert walk.tiles == pytest.approx(length, abs=1e-6) or walk.tiles >= length - 1e-6     # the way round is charged


def test_a_start_inside_the_pole_box_is_refused_by_the_planner(gd):
    g = grid_with()
    for st in [(20.5, 10.5), (20.7, 10.5), (20.5, 10.8)]:          # the character's box overlaps the pole's box
        with pytest.raises(Unreachable, match="inside the box of an own entity"):
            plan_job(job_from(st), gd, grid=g)


def test_a_start_inside_the_pole_box_is_refused_by_the_validator_too(gd):
    g = grid_with()
    honest = job_from((20.85, 10.04))
    plan = plan_job(honest, gd, grid=g)
    errs = validate_plan(plan, job=job_from((20.7, 10.5)), grid=g, gd=gd)      # the same plan, a job that says the character stands in the pole's box
    assert any("inside the box of the own small-electric-pole" in e for e in errs), errs


def test_a_plan_that_starts_away_from_the_characters_real_position_is_refused(gd):
    g = grid_with()
    plan = plan_job(job_from((20.85, 10.04)), gd, grid=g)
    errs = validate_plan(plan, job=job_from((24.5, 10.5)), grid=g, gd=gd)      # the character really stands 3.7 tiles away
    assert any("but stood at" in e for e in errs), errs
    errs = validate_plan(plan, job=job_from((20.15, 10.5)), grid=g, gd=gd)     # beside the pole on the other side, 0.7 away: not within the tolerance either
    assert any("but stood at" in e for e in errs), errs


def test_a_start_on_blocked_ground_is_still_refused(gd):
    rows = ["." * 60 for _ in range(30)]
    rows[10] = "." * 20 + "~" + "." * 39
    g = WorldGrid.from_text(rows)
    with pytest.raises(Unreachable, match="blocked ground"):
        plan_job(job_from((20.5, 10.5)), gd, grid=g)
    with pytest.raises(Unreachable, match="blocked ground"):
        plan_job(job_from((20.9, 10.9)), gd, grid=g)


def test_a_machine_of_several_tiles_stays_blocked_as_a_whole(gd):
    g = grid_with("O")
    with pytest.raises(Unreachable, match="blocked ground"):
        plan_job(job_from((20.9, 10.9)), gd, grid=g)


def test_a_start_beside_a_pole_with_no_way_round_in_the_grid_is_a_plain_walk_elsewhere(gd):
    """The box rule only changes a start in a pole's tile: a start in open ground plans exactly as before."""
    g = grid_with()
    job = job_from((25.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []
    walk = next(s for s in plan.steps if s.kind == "walk")
    assert len(walk.via) == 2 or all(p[0] > 21 for p in map(tuple, walk.via[:1]))


def test_a_start_beside_a_pole_plans_with_trees_on_the_grid_too(gd):
    """With a standing tree in the window the tree-aware search plans the walk (``_approach_trees``): the same start rule, no step into the middle of the pole's tile."""
    from factorio_rl.solvers import Terrain
    from factorio_rl.solvers.trees import overlapped_tiles
    g = grid_with()
    for k, (x, y) in enumerate([(24.5, 10.5), (23.3, 12.2)]):
        g.trees = tuple(g.trees) + ((900 + k, "tree-01", x, y),)
        for tx, ty in overlapped_tiles(x, y, "tree-01"):
            g.terrain[ty, tx] = int(Terrain.TREE)
            g.entity_id[ty, tx] = 900 + k
    for st in BESIDE:
        job = job_from(st)
        plan = plan_job(job, gd, grid=g)
        assert validate_plan(plan, job=job, grid=g, gd=gd) == [], st


def chest_grid():
    g = grid_with(".")
    g.names = tuple(g.names) + ("wooden-chest",)
    g.own[10, 20] = 6                                  # Own.OTHER
    g.proto[10, 20] = len(g.names) - 1
    return g


def test_a_start_whose_box_overlaps_a_chest_on_the_neighbouring_tile_is_refused_by_the_planner(gd):
    g = chest_grid()                                   # the chest's true box: x 20.15 to 20.85 on tile (20, 10)
    with pytest.raises(Unreachable, match="inside the box of an own entity"):
        plan_job(job_from((21.0, 10.5)), gd, grid=g)   # the character's box 20.8 to 21.2, in tile (21, 10): overlaps by 0.05
    job = job_from((21.05, 10.5))                      # touching, in the neighbouring tile: plans and validates
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []


def test_the_validator_also_refuses_a_start_that_overlaps_a_chest_on_the_neighbouring_tile(gd):
    g = chest_grid()
    plan = plan_job(job_from((21.05, 10.5)), gd, grid=g)
    errs = validate_plan(plan, job=job_from((21.0, 10.5)), grid=g, gd=gd)
    assert any("inside the box of the own wooden-chest" in e for e in errs), errs
