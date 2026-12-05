"""Plan stops sit inside the reach, not on its edge (fix-executor-walks, docs/EXECUTOR.md 15.4): pure tests, no game."""
import math

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import WorldGrid
from factorio_rl.solvers.clearing import clearings_in
from factorio_rl.solvers.steps import GridMetric, Params
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, charges_of, plan_job, validate_plan

MARGIN = 0.25


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


def test_the_data_file_keeps_the_margin(gd):
    assert Params.load(gd).reach_margin >= MARGIN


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
