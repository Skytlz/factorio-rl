"""Plan stops sit inside the reach, not on its edge (fix-executor-walks, docs/EXECUTOR.md 15.4): pure tests, no game."""
import math

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import WorldGrid
from factorio_rl.solvers.clearing import clearings_in
from factorio_rl.solvers.steps import Params
from factorio_rl.solvers.trips import JobSpec, Placement, plan_job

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
