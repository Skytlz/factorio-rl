"""Issue 42, the fifth review of the trips slice: the validator against the job and the world, not against the plan.

Pure tests, no game.  ``forgery_gen`` (this directory) makes genuine plans (routes in the ``Clearing`` and ``Clear`` forms, refuel and haul jobs, builds
with clearings, two stores) on worlds with ponds, rocks and trees at their true positions, and forges them by class; every forgery must be refused and
every genuine plan accepted.  The wall tests (T4) and the edge cases (T8) are hand-built worlds.
"""
import dataclasses
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import CostModel, Mover, Terrain, WorldGrid, find_route
from factorio_rl.solvers import clearing as clr
from factorio_rl.solvers.router import Clearing
from factorio_rl.solvers.steps import Infeasible, Params
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, Store, housekeeping_job, job_from_route, plan_job
from factorio_rl.solvers.validate import charges_of, validate_plan, validate_recorded

NOUG = {"underground-belt": 0}


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


@pytest.fixture(scope="module")
def P(gd):
    return Params.load(gd)


@pytest.fixture(scope="module")
def fg(gd):
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        return importlib.import_module("forgery_gen")
    finally:
        sys.path.pop(0)


# ------------------------------------------------------------------------------------------------------------------- T2: forgeries by class
def test_every_forged_plan_is_refused_and_every_genuine_plan_accepted(fg):
    genuine, stat, accepted, bad = fg.run(30, 5)
    assert genuine["plans"] >= 30 and not bad, bad[:3]
    assert not genuine["genuine refused"]
    for cname, _ in fg.CLASSES:
        a, t = stat[cname]
        assert a == 0, f"{cname}: {a} of {t} forged plans accepted, e.g. {accepted[cname][:3]}"
    for cname in ("take dropped", "refuel without deliveries", "return to the stockpile dropped", "placements charged 0", "mine yields doubled",
                  "mining charged 1 tick", "a walk 1 tick short", "a placement charged 1 short"):
        assert stat[cname][1] >= 5, f"the generator made no {cname!r} forgeries: the test proves nothing for it"


# ------------------------------------------------------------------------------------------------------------------- T1: the rock bug, both forms
def _rock_world(rng, gd, rx, ry):
    """60 x 21 open ground with one 3 x 3 huge rock on tiles 30..32 x 9..11 whose true position is (rx, ry) (the box's centre is (31.5, 10.5))."""
    g = WorldGrid(np.zeros((21, 60), np.uint8), names=("tree-01", "big-rock", "huge-rock"))
    g.terrain[9:12, 30:33] = int(Terrain.ROCK)
    g.entity_id[9:12, 30:33] = 7
    g.proto[9:12, 30:33] = 2
    g.rocks = ((7, "huge-rock", float(rx), float(ry)),)
    return g


def _rock_job(g, gd, P, form, home, build):
    tile = (31, 10)
    pls = [Placement("wooden-chest", 31.5, 10.5)]
    cl = clr.clearings_in(g, [tile], gd, P)
    if form == "clearing":
        cl = tuple(Clearing(entity_id=c.entity_id, x=tile[0], y=tile[1], proto=c.proto, seconds=c.ticks / 60.0, yields=c.yields) for c in cl)
    return JobSpec.build(build, pls, home=home, clearings=cl)


def _mine_distances(plan, g):
    out = []
    for s in plan.steps:
        if s.kind == "mine" and s.note != "a tree in the way":
            r = g.rocks[0]
            out.append(math.hypot(s.at[0] - r[2], s.at[1] - r[3]))
    return out


def _box_centre(grid, entity_id, x, y):
    """The old ``clearing.centre_of``: the centre of the box of the entity's tiles, the rocks table ignored."""
    if grid is not None and entity_id > 0:
        ys, xs = np.nonzero(grid.entity_id == entity_id)
        if len(xs):
            return (float(xs.min() + xs.max() + 1) / 2.0, float(ys.min() + ys.max() + 1) / 2.0)
    return (float(x) + 0.5, float(y) + 0.5)


@pytest.mark.parametrize("form", ["clearing", "clear"])
def test_old_rock_bug_put_back_is_refused_in_both_forms(gd, P, monkeypatch, form):
    """The old code stood within reach of the centre of the box of the rock's tiles.  Put back (``clearing.centre_of`` ignoring the rocks table), a plan
    whose mining stand is out of reach of the true position must be refused: every one of at least 31, on worlds where the true position is off the
    box's centre by up to 1.2 tiles, with the builder coming from every side."""
    reach = P.reach_of("huge-rock", "rock")
    rng = np.random.default_rng(42)
    wrong = refused = 0
    real = clr.centre_of
    monkeypatch.setenv("FACTORIO_RL_VALIDATE_PLANS", "")        # the bad plans are made on purpose
    for i in range(80):
        g = _rock_world(rng, gd, 31.5 + rng.uniform(-1.2, 1.2), 10.5 + rng.uniform(-0.9, 0.9))
        home = [(4, 10), (56, 10), (31, 1), (31, 19)][i % 4]
        good = plan_job(_rock_job(g, gd, P, form, home, (31.5, 10.5)), gd, grid=g)
        assert validate_recorded(good) == []
        assert all(d <= reach + 1e-6 for d in _mine_distances(good, g))
        monkeypatch.setattr(clr, "centre_of", _box_centre)
        bad = plan_job(_rock_job(g, gd, P, form, home, (31.5, 10.5)), gd, grid=g)
        monkeypatch.setattr(clr, "centre_of", real)
        if any(d > reach + 1e-6 for d in _mine_distances(bad, g)):
            wrong += 1
            refused += bool(validate_recorded(bad))
    assert wrong >= 31, f"only {wrong} of 80 worlds made the old bug reach out of range: the test is too weak"
    assert refused == wrong, f"{wrong - refused} of {wrong} out-of-reach rock plans were accepted ({form} form)"


def test_the_validator_takes_the_rocks_position_from_the_rocks_table(gd, P):
    """The same plan on the same ground: the table moves the rock out of reach, and the validator notices; with no table the box's centre is used."""
    g = _rock_world(None, gd, 31.5, 10.5)
    job = _rock_job(g, gd, P, "clear", (4, 10), (31.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    g2 = g.copy()
    g2.rocks = ((7, "huge-rock", 38.0, 10.5),)
    assert any("the entity stands at (38.0, 10.5)" in e for e in validate_recorded(plan, grid=g2))


# ------------------------------------------------------------------------------------------------------------------- T4: a wall of any thickness
def _wall_world(t):
    g = WorldGrid.from_text(["." * 20 + "#" * t + "." * (40 - t) for _ in range(12)])
    return g


@pytest.mark.parametrize("t", [1, 2, 3, 4])
def test_a_cliff_wall_of_any_thickness_is_opened_and_walked_through(gd, P, fg, t):
    g = _wall_world(t)
    ex = gd.cliff["explosive"]
    cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
    route = find_route(g, belt, (2, 5), (39, 5), costs=cm, stock={**NOUG, ex: 30})
    assert route.capsules
    plan = plan_job(job_from_route(route, gd=gd, home=(2.0, 5.0), stores=(Store((2.0, 5.0), {"transport-belt": 1000, ex: 30}),)), gd, grid=g)
    assert validate_recorded(plan) == []
    throws = [s for s in plan.steps if s.kind == "throw"]
    assert throws, "a wall that is crossed is opened with capsules"
    # the plan without its last throw leaves a cliff tile under a placement or in the walk: refused
    last = max(i for i, s in enumerate(plan.steps) if s.kind == "throw")
    forged = fg.retime(plan, list(plan.steps[:last]) + list(plan.steps[last + 1:]))
    assert validate_recorded(forged), f"wall of {t}: the plan without its last capsule was accepted"
    # and the capsules of the plan really are the ones the blast radius needs: the radius is the dump's
    assert gd.cliff["radius"] == pytest.approx(1.5)


def test_a_walk_over_a_standing_cliff_tile_is_refused(gd, P, fg):
    g = _wall_world(2)
    ex = gd.cliff["explosive"]
    cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
    route = find_route(g, belt, (2, 5), (39, 5), costs=cm, stock={**NOUG, ex: 30})
    plan = plan_job(job_from_route(route, gd=gd, home=(2.0, 5.0), stores=(Store((2.0, 5.0), {"transport-belt": 1000, ex: 30}),)), gd, grid=g)
    steps = [s for s in plan.steps if s.kind != "throw"]
    errs = validate_recorded(fg.retime(plan, steps))
    assert errs and any("cliff" in e.lower() or "blocked" in e.lower() or "ground" in e.lower() for e in errs), errs[:3]


# ------------------------------------------------------------------------------------------------------------------- T8: three edge cases
@pytest.mark.parametrize("start", [(29.5, 5.5), (29.999, 5.5), (30.0, 5.5), (29.5, 0.0), (29.5, 12.0)])
@pytest.mark.parametrize("target", [(20.5, 5.5), (29.5, 5.5), (28.5, 11.5)])
def test_a_job_that_starts_on_the_east_border(gd, P, start, target):
    """Starts on the last tile column, on the border line (x = 30 is outside a 30 wide grid) and on the top and bottom edges plan and are accepted.  A sweep
    of 2 800 starts with master e995dd6's planner found no failure on a border (only starts beyond the grid raise Unreachable): a regression test, not a fix."""
    g = WorldGrid(np.zeros((12, 30), np.uint8))
    job = JobSpec.build(target, [Placement("wooden-chest", target[0], target[1])], home=(29, 5), start=start)
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []


def test_store_order_on_a_tie_does_not_change_the_plan(gd, P):
    g = WorldGrid(np.zeros((21, 41), np.uint8))
    pls = [Placement("wooden-chest", 20.5 + i, 10.5) for i in range(4)]
    h, a, b = Store((20, 3), {}), Store((10, 3), {"wooden-chest": 2}), Store((30, 3), {"wooden-chest": 2})     # the first store is the origin; a and b tie
    p1 = plan_job(JobSpec.build((22.5, 10.5), pls, home=(20, 3), stores=(h, a, b)), gd, grid=g)
    p2 = plan_job(JobSpec.build((22.5, 10.5), pls, home=(20, 3), stores=(h, b, a)), gd, grid=g)
    assert [s.kind for s in p1.steps].count("take") == 2
    key = lambda p: [(s.kind, s.to, s.item, s.ticks) for s in p.steps]
    assert key(p1) == key(p2)


def test_a_rock_listed_twice_is_mined_once(gd, P):
    g = _rock_world(None, gd, 31.5, 10.5)
    cl = clr.clearings_in(g, [(31, 10)], gd, P)
    lines = tuple(Clearing(entity_id=7, x=x, y=y, proto="huge-rock", seconds=3.0, yields=cl[0].yields) for x, y in [(30, 9), (31, 10), (32, 11)])
    both = JobSpec.build((31.5, 10.5), [Placement("wooden-chest", 31.5, 10.5)], home=(4, 10), clearings=lines + tuple(cl))
    plan = plan_job(both, gd, grid=g)
    assert validate_recorded(plan) == []
    assert len([s for s in plan.steps if s.kind == "mine"]) == 1


def _probe_rows(shift=0.0, n=22):
    rows = []
    for k in range(n):
        rays = {}
        for d in ("east", "south", "north", "west", "northeast", "southwest"):
            h = 0.2 if d in ("east", "south", "north", "west") else 0.28
            rays[d] = {"yes": 2.7 + h - 0.02 + shift, "no": 2.7 + h + 0.03 + shift, "bad": 0, "h": h}
        rows.append({"name": f"p{k}", "made": True, "rays": rays})
    return {"resource_reach_distance": 2.7, "rows": rows}


def test_the_reach_probe_test_asserts_the_rule_not_only_that_rows_exist():
    """The game probe (tests/test_probe_reach_box.py, marked factorio) ends in ``assert_the_rule``: it accepts a measurement that follows the box rule
    and refuses one that follows the centre rule (the same numbers shifted by a box half side), one with too few rays and one with too few prototypes."""
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import test_probe_reach_box as probe
    finally:
        sys.path.pop(0)
    probe.assert_the_rule(_probe_rows())
    with pytest.raises(AssertionError):
        probe.assert_the_rule(_probe_rows(shift=-0.2))          # the centre reading: yes at 2.7 whatever the box
    with pytest.raises(AssertionError):
        probe.assert_the_rule(_probe_rows(shift=0.1))
    short = _probe_rows()
    for r in short["rows"]:
        r["rays"] = dict(list(r["rays"].items())[:4])
    with pytest.raises(AssertionError):
        probe.assert_the_rule(short)
    with pytest.raises(AssertionError):
        probe.assert_the_rule(_probe_rows(n=5))


def _box_distance(p, proto, centre, gd):
    (x0, y0), (x1, y1) = gd.collision_boxes[proto]
    return math.hypot(max(centre[0] + x0 - p[0], 0.0, p[0] - (centre[0] + x1)), max(centre[1] + y0 - p[1], 0.0, p[1] - (centre[1] + y1)))


def test_no_mining_stand_is_beyond_2_7_of_the_box_trees_and_rocks_at_true_positions(gd, P, fg):
    """T6: the stand of every mining, trees (true positions from the table) and rocks (true positions from the rocks table, off the box's centre by up
    to 0.9), is within the game's rule, the distance to the collision box at most reach_resource_distance (2.7)."""
    rr = float(gd.character["reach_resource_distance"])
    rng = np.random.default_rng(11)
    seen = {"tree": 0, "rock": 0}
    for i in range(40):                                     # rocks
        rx, ry = 31.5 + rng.uniform(-0.9, 0.9), 10.5 + rng.uniform(-0.9, 0.9)
        g = _rock_world(rng, gd, rx, ry)
        plan = plan_job(_rock_job(g, gd, P, ("clear", "clearing")[i % 2], [(4, 10), (56, 10), (31, 1), (31, 19)][i % 4], (31.5, 10.5)), gd, grid=g)
        for s in plan.steps:
            if s.kind == "mine":
                assert _box_distance(s.at, "huge-rock", (rx, ry), gd) <= rr + 1e-6
                seen["rock"] += 1
    for k in range(4, 140, 6):                              # trees, on worlds with trees at 30 % density
        g = fg.world(rng, 0.3)
        pos = {(round(t[2], 6), round(t[3], 6)): t[1] for t in g.trees}
        for name, job in fg.jobs_for(rng, g, k):
            try:
                plan = plan_job(job, gd, grid=g)
            except Infeasible:
                continue
            for s in plan.steps:
                if s.kind == "mine" and (round(s.to[0], 6), round(s.to[1], 6)) in pos:
                    assert _box_distance(s.at, pos[(round(s.to[0], 6), round(s.to[1], 6))], s.to, gd) <= rr + 1e-6
                    seen["tree"] += 1
    assert seen["rock"] >= 40 and seen["tree"] >= 30, seen


# ------------------------------------------------------------------------------------------------------------------- review of fix-trips-validator
def _only(errs, needle):
    """The plan is refused, and every complaint is the one asked for: a test of one check, which no other check covers for it."""
    assert errs, "the forged plan was accepted"
    assert all(needle in e for e in errs), errs[:3]


def test_a_job_clearing_relabelled_a_tree_in_the_way_still_has_to_deliver_its_wood(gd, P, fg, monkeypatch):
    """The validator decides what a walk's own mining is from the JOB (a mine that is no clearing of the job), never from the step's note: the job's own
    clearings relabelled 'a tree in the way' and the gives of their wood dropped (the reviewer's 30 of 30) are refused, and a plan whose real way-mines
    lose their label is still accepted."""
    from dataclasses import replace
    rng = np.random.default_rng(3)
    py = __import__("random").Random(3)
    forged = relabelled = 0
    for k in range(800):                       # the 0.15 margin of the data file gives fewer way-mines per world: more worlds, the bar (30 and 5) is the same
        g = fg.world(rng, [0.05, 0.15, 0.3][k % 3])
        for name, job in fg.jobs_for(rng, g, 4 if k % 2 else 0):
            try:
                plan = plan_job(job, gd, grid=g)
            except Exception:
                continue
            S = list(plan.steps)
            jm = [i for i, st in enumerate(S) if st.kind == "mine" and st.note != "a tree in the way"]
            way = [i for i, st in enumerate(S) if st.kind == "mine" and st.note == "a tree in the way"]
            if way:                                         # no label is read: the same plan with its way-mines unlabelled is as good
                relabelled += 1
                assert validate_recorded(fg.retime(plan, [replace(st, note="") if i in way else st for i, st in enumerate(S)])) == []
            yields = {}
            for i in jm:
                for it, n in S[i].gain:
                    yields[it] = yields.get(it, 0) + n
            gives = [i for i, st in enumerate(S) if st.kind == "give" and st.item in yields]
            if not jm or not gives:
                continue
            S2 = [replace(st, note="a tree in the way") if i in jm else st for i, st in enumerate(S) if i not in gives]
            assert validate_recorded(fg.retime(plan, S2)), f"{name} {k}: relabelled job clearings with their gives dropped were accepted"
            forged += 1
        if forged >= 30 and relabelled >= 5:
            break
    assert forged >= 30 and relabelled >= 5, (forged, relabelled)


def test_the_charges_are_the_ones_the_caller_gave_the_planner_never_the_plans(gd, P, monkeypatch):
    """A plan made with place_ticks 60 validates against 60; the same job planned with 30 is refused against 60; a plan whose own header says 0 (or whose
    steps charge 0) is refused against the data's 30: nothing in the plan can switch a charge check off."""
    import dataclasses
    g = WorldGrid(np.zeros((12, 40), np.uint8))
    pls = [Placement("wooden-chest", 20.5 + i, 5.5) for i in range(4)]
    job = JobSpec.build((22.5, 5.5), pls, home=(3, 5))
    p60, p30 = dataclasses.replace(P, place_ticks=60), P
    plan60 = plan_job(job, gd, params=p60, grid=g)
    plan30 = plan_job(job, gd, params=p30, grid=g)
    assert validate_recorded(plan60, charges=charges_of(p60)) == []
    assert validate_recorded(plan30, charges=charges_of(p60))                                   # charged 30 where the caller said 60
    monkeypatch.setenv("FACTORIO_RL_VALIDATE_PLANS", "")
    p0 = dataclasses.replace(P, place_ticks=0)
    plan0 = plan_job(job, gd, params=p0, grid=g)
    assert plan0.params.place_ticks == 0
    assert any("charges 30 for a placement" in e for e in validate_recorded(plan0))              # the plan's own header (0) does not excuse it
    assert any("charges 30 for a placement" in e for e in validate_recorded(plan0, charges=charges_of(P)))
    assert validate_recorded(plan0, charges=charges_of(p0)) == []                               # only the caller can say 0, and then it is 0 for the check
    with pytest.raises(ValueError):
        validate_recorded(plan60, charges={"place_tics": 60})


def test_the_physical_floor_of_a_walk_is_always_on(gd, P, fg, monkeypatch):
    """The accounting check is this planner's step model (exact ceil(L / 0.1484375 * follow)); the floor is physics: length over the fastest measured speed
    times the lowest measured follow factor.  A plan from another planner (here: follow factor 0.5 given as the charge) is refused by the floor even when
    the caller's own charges agree with it; one that charges MORE than the model is not refused (a longer timeline weakens no check)."""
    import dataclasses
    monkeypatch.setenv("FACTORIO_RL_VALIDATE_PLANS", "")
    g = WorldGrid(np.zeros((12, 80), np.uint8))
    job = JobSpec.build((60.5, 5.5), [Placement("wooden-chest", 60.5, 5.5)], home=(3, 5))
    fast = dataclasses.replace(P, follow_factor=0.5)
    plan = plan_job(job, gd, params=fast, grid=g)
    errs = validate_recorded(plan, charges=charges_of(fast))
    assert errs and all("faster than the character can walk" in e for e in errs), errs[:2]
    assert validate_recorded(plan_job(job, gd, grid=g)) == []
    slow = plan_job(job, gd, params=dataclasses.replace(P, follow_factor=1.3), grid=g)      # slower than the model: not refused
    assert validate_recorded(slow) == []
    assert any("step model of this planner" in e for e in validate_recorded(plan))              # and the accounting check names itself


def test_every_genuine_walk_is_charged_exactly_the_step_model_not_one_tick_more(gd, P, fg):
    """For the real planner's own plans exact accounting holds: each walk is charged ceil(length / 0.1484375 * follow) ticks (follow 1.0, designed)."""
    rng = np.random.default_rng(9)
    n = 0
    for k in range(24):
        g = fg.world(rng, [0.0, 0.05, 0.15][k % 3])
        for name, job in fg.jobs_for(rng, g, k):
            try:
                plan = plan_job(job, gd, grid=g)
            except Exception:
                continue
            for st in plan.steps:
                if st.kind == "walk" and st.track == "builder":
                    pts = [tuple(q) for q in st.via] if st.via else [tuple(st.at), tuple(st.to)]
                    L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
                    assert st.ticks == math.ceil(L / 0.1484375 * P.follow_factor - 1e-9), (name, k, st.ticks, L)
                    n += 1
    assert n >= 50


# ---- one forged plan per check, which ONLY that check refuses (the mutation of that check lets it through)
def test_only_the_yield_check_refuses_a_doubled_yield_when_the_job_does_not_return_home(gd, P):
    g = _rock_world(None, gd, 31.5, 10.5)
    job = dataclasses.replace(_rock_job(g, gd, P, "clear", (4, 10), (31.5, 10.5)), return_home=False)
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    steps = [dataclasses.replace(s, gain=tuple((i, n * 2) for i, n in s.gain)) if s.kind == "mine" else s for s in plan.steps]
    _only(validate_recorded(dataclasses.replace(plan, steps=tuple(steps))), "yields")


def test_only_the_free_ground_check_refuses_a_placement_on_a_pond(gd, P):
    g = WorldGrid(np.zeros((12, 40), np.uint8))
    job = JobSpec.build((20.5, 5.5), [Placement("wooden-chest", 20.5, 5.5)], home=(3, 5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    pond = g.copy()
    pond.terrain[5, 20] = int(Terrain.WATER)                # the world the plan did not know: water where it places
    _only(validate_recorded(plan, grid=pond), "stands on tile")


def test_only_the_delivery_check_refuses_a_refuel_that_gives_one_stop_nothing(gd, P, fg):
    g = WorldGrid(np.zeros((20, 60), np.uint8))
    job = housekeeping_job("refuel", [((20, 5), {"coal": 50}), ((40, 12), {"coal": 30})], home=(3, 3))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    S = list(plan.steps)
    last = max(i for i, s in enumerate(S) if s.kind == "give")
    take = next(i for i, s in enumerate(S) if s.kind == "take")
    S[take] = dataclasses.replace(S[take], count=S[take].count - S[last].count)          # take less, give one stop nothing: nothing is left in the hands
    del S[last]
    _only(validate_recorded(fg.retime(plan, S)), "is never given")


def test_only_the_transfer_check_refuses_a_free_first_take(gd, P, fg):
    g = WorldGrid(np.zeros((20, 60), np.uint8))
    job = housekeeping_job("refuel", [((20, 5), {"coal": 50})], home=(3, 3))
    plan = plan_job(job, gd, grid=g)
    S = list(plan.steps)
    t = next(i for i, s in enumerate(S) if s.kind == "take")
    S[t] = dataclasses.replace(S[t], ticks=0)
    errs = validate_recorded(fg.retime(plan, S))
    _only(errs, "first transfer of a chest visit")


def _wall_route(gd, t, target):
    ex = gd.cliff["explosive"]
    cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
    g = _wall_world(t)
    return g, find_route(g, belt, (2, 5), target, costs=cm, stock={**NOUG, ex: 30}), ex


def _wall_job(gd, route, ex, n):
    return job_from_route(route, gd=gd, home=(2.0, 5.0), stores=(Store((2.0, 5.0), {"transport-belt": 1000, ex: n}),))


@pytest.mark.parametrize("target", [(39, 5), (39, 10), (39, 0)])
def test_the_planner_never_throws_more_capsules_than_the_router_asks_for_walls_of_1_to_6(gd, P, target):
    """The job's capsule tiles are cliff tiles to clear and the aim points are chosen by blast cover (review of ba18994): with exactly the router's count in
    the store the job plans, and the throws are never more than ``route.needs``, for walls of 1 to 6 tiles, straight and diagonal.  A case where the router's
    count were below the true minimum cover would be the router slice's bug (reported, not fixed here)."""
    worse = []
    for t in range(1, 7):
        g, route, ex = _wall_route(gd, t, target)
        k = len(route.capsules)
        assert k >= 1 and route.needs[ex] == k
        try:
            plan = plan_job(_wall_job(gd, route, ex, k), gd, grid=g)
        except Infeasible as e:
            worse.append((t, k, str(e)[:60]))
            continue
        throws = [s for s in plan.steps if s.kind == "throw"]
        assert 1 <= len(throws) <= k, (t, k, len(throws))
        assert validate_recorded(plan) == []
    assert not worse, worse


def test_one_capsule_aimed_at_the_middle_tile_clears_a_wall_of_three(gd, P, fg):
    """The reviewer's case: the router aims at the first tile of a 3-tile wall; the planner aims at the middle one and needs no second capsule.  The validator's
    rule is 'every listed tile is cleared by some throw's blast before it is walked or built on', worked by its own geometry: the same plan with the aim moved
    back to the first tile is refused (the third tile stands under a piece), a spare throw that opens nothing new is refused, and dropping the throw leaves the
    listed tile standing."""
    g, route, ex = _wall_route(gd, 3, (39, 5))
    plan = plan_job(_wall_job(gd, route, ex, 1), gd, grid=g)
    throws = [i for i, s in enumerate(plan.steps) if s.kind == "throw"]
    assert len(throws) == 1 and len(route.capsules) == 1 and validate_recorded(plan) == []
    aim = plan.steps[throws[0]].to
    assert int(math.floor(aim[0])) == 21, aim                         # the middle tile of the wall on columns 20..22, not the router's 20
    S = list(plan.steps)
    first = tuple(route.capsules[0])
    S[throws[0]] = dataclasses.replace(S[throws[0]], to=(first[0] + 0.5, first[1] + 0.5))
    assert validate_recorded(fg.retime(plan, S)), "the aim at the first tile leaves the third tile standing under a piece"
    S2 = list(plan.steps)
    S2.insert(throws[0] + 1, dataclasses.replace(S2[throws[0]], t0=0))
    errs = validate_recorded(fg.retime(plan, S2))
    assert any("opens no cliff tile" in e for e in errs), errs[:3]
    S3 = [s for i, s in enumerate(plan.steps) if i != throws[0]]
    assert any("is never cleared by the blast" in e or "blocked ground" in e for e in validate_recorded(fg.retime(plan, S3)))


def test_the_validator_takes_the_job_and_the_grid_from_its_caller_not_from_the_plan(gd, P, fg):
    """validate_plan requires job, grid and gd.  A plan whose recorded job or grid was altered after planning is refused against the caller's, though it
    agrees with its own record (a planner bug that changed what the plan records would otherwise go unseen)."""
    g = WorldGrid(np.zeros((12, 40), np.uint8))
    job = JobSpec.build((20.5, 5.5), [Placement("wooden-chest", 20.5 + i, 5.5) for i in range(3)], home=(3, 5))
    plan = plan_job(job, gd, grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd) == []
    with pytest.raises(TypeError):
        validate_plan(plan)
    # (1) the recorded job altered: one placement removed from the plan and from the record
    S = [s for i, s in enumerate(plan.steps) if not (s.kind == "place" and s.to[0] > 22)]
    small = JobSpec.build((20.5, 5.5), [Placement("wooden-chest", 20.5 + i, 5.5) for i in range(2)], home=(3, 5))
    t = next(i for i, s in enumerate(S) if s.kind == "take")
    S[t] = dataclasses.replace(S[t], count=S[t].count - 1)                                      # and one chest less taken, so nothing is left in the hands
    forged = dataclasses.replace(fg.retime(plan, S), job=small)
    assert validate_recorded(forged) == []                                                    # agrees with its own record
    assert any("is never placed" in e for e in validate_plan(forged, job=job, grid=g, gd=gd))
    # (2) the recorded grid altered: a pond under the walk is cleaned out of the record
    pond = g.copy()
    pond.terrain[0:12, 10:12] = int(Terrain.WATER)
    pond.terrain[5, 10:12] = 0
    pond.terrain[5, 10:12] = 0
    plan2 = plan_job(job, gd, grid=pond)
    clean = dataclasses.replace(plan2, grid=g)
    pond2 = pond.copy()
    pond2.terrain[5, 10:12] = int(Terrain.WATER)                                              # the real world: the gap is closed
    assert validate_recorded(clean) == []
    assert validate_plan(clean, job=job, grid=pond2, gd=gd)
