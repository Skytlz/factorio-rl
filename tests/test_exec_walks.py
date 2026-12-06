"""Plan stops sit inside the reach, not on its edge (fix-executor-walks, docs/EXECUTOR.md 15.8): pure tests, no game."""
import dataclasses
import math

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import WorldGrid
from factorio_rl.solvers.clearing import clearings_in
from factorio_rl.solvers.steps import GridMetric, Params, Unreachable
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, charges_of, plan_job, step_off, validate_plan

MARGIN = 0.15      # derived (9-E2): see test_the_margin_is_derived_from_tol_end_and_the_true_reach


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


def test_the_data_file_keeps_the_margin(gd):
    assert Params.load(gd).reach_margin >= MARGIN


def test_the_margin_is_derived_from_tol_end_and_the_true_reach(gd):
    """9-E2: the game reaches a resource to the nearest point of its box up to ``reach_resource_distance``; the mod's walks end up to ``tol_end`` short.  The margin of
    the data file is at least ``RealBuilder.derived_reach_margin`` (tol_end read from the mod's own DEFAULTS) and is its next 0.05 step."""
    import re
    from factorio_rl.exec_builder import RealBuilder
    from factorio_rl.spec import MacroSpec

    from pathlib import Path
    lua = (Path(__file__).resolve().parents[1] / "mod" / "factorio_rl_bridge" / "scripts" / "macro_builder.lua").read_text(encoding="utf-8")
    tol_end = float(re.search(r"tol_end\s*=\s*([0-9.]+)", lua).group(1))
    b = RealBuilder(MacroSpec(logistics="inserters"))
    need = b.derived_reach_margin(tol_end)
    assert 0.1 < need < 0.15, need                                   # 0.10 has no spare (one lattice step short), 0.15 has
    assert b.params.reach_margin >= need
    assert b.params.reach_margin == pytest.approx(math.ceil(need / 0.05 - 1e-9) * 0.05)


def test_every_work_stop_is_a_margin_inside_the_reach(gd):
    """The walk before a mine, a take, a give or a placement ends at least ``MARGIN`` inside the reach the step relies on (the game's
    can_reach_entity refused the plan's stop 0.05 inside the measured reach: seed 5 job 9)."""
    rows = ["." * 70] * 12
    rows[5] = "." * 45 + "T" + "." * 24
    g = WorldGrid.from_text(rows)
    tree = clearings_in(g, [(45, 5)], gd, Params.load(gd))[0]
    job = JobSpec.build((50.0, 5.0), [Placement("stone-furnace", 50, 5)] * 3, home=(2.0, 5.0), clearings=(tree,))
    plan = plan_job(job, gd, grid=g)
    walks = [s for s in plan.steps if s.kind == "walk" and s.target is not None and s.reach > 1.0]
    assert len(walks) >= 2
    for s in walks:
        d = math.hypot(s.to[0] - s.target[0], s.to[1] - s.target[1])
        assert d <= s.reach - MARGIN + 1e-6, (s.note, d, s.reach)


FOREST = ['TT..TT...TTTTT', 'T.T.T.T.....TT', '...........T.T', 'TT....T....T.T', 'T.....T.T..TT.', 'TT.TT......TTT', '....TT.....TT.', '.............T',
          '.T.........TTT', 'T.TTT.......TT', 'TT........TTTT', '.T.T.....T..T.', 'T.TTTT..TTTTT.', 'T...T...T.T.TT', 'T.T...T.TTT.T.', 'TT.TTTTTT..TT.',
          '.....T.TT..TT.', '....T.TT.T..TT']       # seed 31 at 0.40, job 9, x 18 to 31, y 18 to 35 of the game's window (a forest planted round the cell site)
# what the game had built there: (row, column, own kind, prototype index of NAMES): the boiler and the steam engine east of the site, a pole, two chests
OWN = [(0, 6, 6, 5), (0, 7, 6, 5), (0, 8, 6, 5), (3, 2, 5, 1), (6, 7, 6, 6), (6, 8, 6, 6), (6, 9, 6, 6), (7, 2, 6, 4), (7, 3, 6, 4), (7, 4, 6, 3), (7, 5, 6, 2),
       (7, 7, 6, 6), (7, 8, 6, 6), (7, 9, 6, 6), (8, 2, 6, 4), (8, 3, 6, 4), (8, 4, 6, 3), (8, 5, 6, 2), (8, 7, 6, 6), (8, 8, 6, 6), (8, 9, 6, 6), (9, 6, 5, 1),
       (9, 7, 6, 6), (9, 8, 6, 6), (9, 9, 6, 6), (10, 7, 6, 6), (10, 8, 6, 6), (10, 9, 6, 6), (11, 13, 5, 1), (14, 13, 5, 1)]
NAMES = ("tree-01", "small-electric-pole", "wooden-chest", "inserter", "stone-furnace", "boiler", "steam-engine")


def test_the_side_step_does_not_stand_beside_the_next_placement(gd):
    """The character starts inside the cell's site.  The old step-off walked to the nearest free point for the first placement it was cut off by, which lay in
    the box of a LATER chest, and the step-off for that chest then found no way out in the trees: the plan stood inside the box of the chest it placed
    and ``validate_plan`` refused it (seed 31 at 0.40, job 9 of the forest table; the build then fell back to a flat one)."""
    P = Params.load(gd)
    g = WorldGrid.from_text(FOREST)
    g.names = NAMES
    for r, c, kind, proto in OWN:
        g.own[r, c], g.proto[r, c] = kind, proto
    pl = [("stone-furnace", 6.0, 13.0), ("inserter", 5.5, 11.5), ("wooden-chest", 5.5, 10.5), ("inserter", 6.5, 11.5), ("wooden-chest", 6.5, 10.5)]
    tree = clearings_in(g, [(5, 12)], gd, P)
    job = JobSpec(kind="build", stops=(Stop(tile=(6.0, 13.0), placements=tuple(Placement(item=i, x=x, y=y, entity=i) for i, x, y in pl), clearings=tuple(tree)),),
                  home=(2, 2), start=(6.2421875, 11.65625))
    plan = plan_job(job, gd, params=P, metric=GridMetric(g, P), grid=g)
    assert validate_plan(plan, job=job, grid=g, gd=gd, slots=P.slots, charges=charges_of(P)) == []


def _tight_job(gd, P):
    """A tree at tile (45, 5) in a lake: the one land tile within reach of it whose nearest point is 2.79 from the tree is reached by a one-tile corridor
    (the reviewer's tight7 case).  At the margin 0.25 (a stand within 2.75) no tile does."""
    rows = []
    for y in range(12):
        rows.append("".join("T" if (x, y) == (45, 5) else "~" if 41 <= x <= 49 and 1 <= y <= 9 and not (y == 4 and x <= 42) else "." for x in range(70)))
    g = WorldGrid.from_text(rows)
    tree = clearings_in(g, [(45, 5)], gd, P)[0]
    return g, JobSpec.build((20.0, 5.0), [Placement("wooden-chest", 20.5, 5.5)], home=(2.0, 5.3), clearings=(tree,))


def test_the_margin_is_a_preference_a_tight_spot_is_still_walked_to(gd):
    P = Params.load(gd, reach_margin=0.25)                          # a preferred margin that this spot cannot give
    g, job = _tight_job(gd, P)
    plan = plan_job(job, gd, params=P, grid=g)                       # falls back to the smaller margin of the data file and plans
    mine_walk = [s for s in plan.steps if s.kind == "walk" and s.target == (45.5, 5.5)]
    assert mine_walk and 2.75 < math.hypot(mine_walk[-1].to[0] - 45.5, mine_walk[-1].to[1] - 5.5) <= 3.0 - 0.05 + 1e-6
    with pytest.raises(Unreachable):                                  # without the fallback it is refused, as before
        plan_job(job, gd, params=dataclasses.replace(P, reach_margin_fallback=()), grid=g)


def test_an_open_spot_uses_the_preferred_margin(gd):
    P = Params.load(gd)
    g = WorldGrid.from_text(["." * 70] * 12)
    job = JobSpec.build((50.0, 5.0), [Placement("wooden-chest", 50.5, 5.5)], home=(2.0, 5.3))
    plan = plan_job(job, gd, params=P, grid=g)
    w = [s for s in plan.steps if s.kind == "walk" and s.target is not None and s.reach > 1.0][0]
    assert math.hypot(w.to[0] - w.target[0], w.to[1] - w.target[1]) == pytest.approx(w.reach - P.reach_margin, abs=1e-6)


class _Tl:
    def __init__(self, pos, ok):
        self.pos, self.calls = pos, []
        self.metric = type("M", (), {"can_stand": staticmethod(lambda x, y, hw: ok(x, y))})()

    def walk_to(self, c, reach, note=""):
        self.calls.append(tuple(c))


def test_step_off_falls_back_to_this_placements_box_only_when_the_next_one_leaves_no_point(gd):
    """The character stands in the box of the chest at (5.5, 5.5); the only point it may stand on lies in the box of the NEXT chest.  The first pass (outside
    both) finds nothing, the second (outside this one only) takes it; with another point free the first pass takes that one instead."""
    hw = float(gd.character["collision_half_width"])
    x_in_next = 5.5 + 0.35 + hw + 3e-6 + 0.08                          # just outside this chest's enlarged box, inside the enlarged box of a chest at (6.5, 5.5)
    only = lambda x, y: abs(x - x_in_next) < 1e-9 and abs(y - 5.5) < 1e-9
    tl = _Tl((5.5, 5.5), only)
    step_off(tl, "wooden-chest", 5.5, 5.5, gd, later=[("wooden-chest", 6.5, 5.5)])
    assert tl.calls == [(x_in_next, 5.5)]
    other = lambda x, y: only(x, y) or (abs(x - (5.5 - 0.35 - hw - 3e-6 - 0.08)) < 1e-9 and abs(y - 5.5) < 1e-9)
    tl = _Tl((5.5, 5.5), other)
    step_off(tl, "wooden-chest", 5.5, 5.5, gd, later=[("wooden-chest", 6.5, 5.5)])
    assert len(tl.calls) == 1 and tl.calls[0][0] < 5.5
