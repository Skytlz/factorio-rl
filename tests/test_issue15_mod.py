"""Issue 15, three mod items of the job skill and BUILD (game tests, instance 96, the R1 backend with job materials).

* ``finished0`` (the products counter at the start of the measure window) is read when the window starts, which is ``max(tick, clock)``,
  not when the job reaches the measure phase;
* ``macro_job_obs`` lists ore only when the task has a resource (a nil ``name`` drops the filter of ``find_entities_filtered``);
* a site given up because enemies stand on it does not count its trees as the job's clearing.

Instance ids 96 (this file).  Game tests need the game lock.
"""
import json

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

from test_skill_job import CELL_ITEMS, KIND, DoneSkill, JobGame

SEED = 1234
pytestmark = pytest.mark.factorio


def _backend(monkeypatch=None, no_resource=False):
    if no_resource:
        import factorio_rl.skills as skills

        real = skills.task_request

        def request(task):
            return {**real(task), "resource": None}

        monkeypatch.setattr(skills, "task_request", request)
    spec = MacroSpec(logistics="inserters", defence=True)
    return RealBackend(spec, 1, instance_ids=[96], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True))


@pytest.fixture()
def game():
    be = _backend()
    try:
        be.reset()
        g = JobGame(be)
        g.use(g.oracle)
        yield g
    finally:
        be.close()


def _furnaces(g):
    return json.loads(g.lua(
        "local o = {} for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'}) do "
        "o[#o + 1] = {e.position.x, e.position.y} end rcon.print(helpers.table_to_json(o))"))


def test_the_flow_of_a_job_is_measured_over_its_own_window(game):
    """The products counter is sampled where the window starts, so a connected cell cannot show more than its machine can make."""
    be = game.be
    game.power()
    be.cheat(0, items=CELL_ITEMS)
    game.do("build", KIND)
    rec = game.until_job_ends()
    assert rec["status"] == "connected" and rec["flow"] > 0
    assert rec["flow"] <= rec["ideal"] * 1.02, (rec["flow"], rec["ideal"], rec["window_s"])  # a stone furnace: 0.3125 plates/s at most
    assert rec["job_eta"] <= 1.02


def test_the_trees_a_job_clears_are_counted_as_its_clearing(game):
    """The count of the job's clearing survives taking its starting point before each site is prepared.  What this does not reach:
    a site given up because enemies stand on it.  The planner already avoids every obstacle that can be seen, and units alone do not
    make the game refuse a placement, so a game test cannot put the BUILD into that branch (the fix there is checked by reading)."""
    be = game.be
    game.power()
    be.cheat(0, items=CELL_ITEMS)
    game.do("build", KIND)
    first = game.until_job_ends()
    assert first["status"] == "connected"
    (site,) = _furnaces(game)
    be.reset()
    game.use(game.oracle)
    game.power()
    be.cheat(0, items=CELL_ITEMS)
    sx, sy = site
    area = f"area = {{{{{sx} - 3, {sy} - 3}}, {{{sx} + 3, {sy} + 3}}}}"
    count = f"local n = 0 for _, t in pairs(game.surfaces.nauvis.find_entities_filtered{{type = 'tree', {area}}}) do n = n + 1 end rcon.print(n)"
    planted = int(game.lua(
        "local n = 0 "
        f"for dx = -1, 0 do for dy = 0, 1 do local p = {{x = {sx} + dx, y = {sy} + dy}} "
        "if game.surfaces.nauvis.create_entity{name = 'tree-01', position = p} then n = n + 1 end end end rcon.print(n)"))
    assert planted >= 2  # not vacuous: the cell stands on trees
    before = int(game.lua(count))
    game.do("build", KIND)
    rec = game.until_job_ends()
    assert rec["status"] in ("connected", "partial")
    assert rec["clearing"]["trees"] == before - int(game.lua(count)) > 0, (rec["clearing"], before)


def test_the_job_observation_of_a_task_without_a_resource_lists_no_ore(monkeypatch):
    be = _backend(monkeypatch, no_resource=True)
    try:
        be.reset()
        g = JobGame(be)
        seen = []

        class Probe(DoneSkill):
            skill_hash = "test:probe"

            def act(self, obs, mask):
                seen.append(be.instances[0].call("macro_job_obs", classes=be._drivers[0].classes))
                return super().act(obs, mask)

        g.use(Probe())
        g.power()
        be.cheat(0, items=CELL_ITEMS)
        g.do("build", KIND)
        g.until_job_ends()
        assert seen and all(o["active"] and not o["ore"] for o in seen), [str(o["ore"])[:200] for o in seen]
    finally:
        be.close()
