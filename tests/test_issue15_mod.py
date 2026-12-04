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


def _backend(monkeypatch=None, no_resource=False, executor=None):
    if no_resource:
        import factorio_rl.skills as skills

        real = skills.task_request

        def request(task):
            return {**real(task), "resource": None}

        monkeypatch.setattr(skills, "task_request", request)
    spec = MacroSpec(logistics="inserters", defence=True)
    return RealBackend(spec, 1, instance_ids=[96], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True, executor=executor or {}))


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


class ChargedAfterPlacing:
    """The oracle's four placements, then charged actions (the output chest removed and placed again) until the job's steps are spent: the last charged
    action calls to_measure while the job's clock lies ahead of the game's tick, with the furnace running."""
    skill_hash = "test:charged"

    def __init__(self, inner, spec):
        self.inner, self.spec = inner, spec
        self.issued = []

    def reset(self):
        self.inner.reset()
        self.issued = []

    def act(self, obs, mask):
        n = len(self.issued)
        if n < 4:
            a = self.inner.act(obs, mask)
        else:
            chest = next(x for x in self.issued[:4] if self.spec.decode_action(x)[0] == "wooden-chest")
            ent, x, y, d, _ = self.spec.decode_action(chest)
            a = self.spec.encode_remove(x, y) if n % 2 == 0 else chest
        self.issued.append(a)
        return a


def test_the_flow_of_a_job_is_measured_over_its_own_window():
    """The products counter is sampled where the window starts (max(tick, clock)).  With a placement charge of 3000 ticks (600 left the clock too close behind the tick to show it) the clock is ahead of the game's tick
    when the last charged action ends the job, the furnace runs in between, and a counter read at the tick would count those products in a window that
    does not contain them: the flow would exceed what the machine can make plus one product (counters are whole numbers) over the window."""
    be = _backend(executor={"place_ticks": 3000, "job_timeout": 10**6})
    try:
        be.reset()
        g = JobGame(be)
        g.use(ChargedAfterPlacing(g.oracle, be._jt.spec))
        g.power()
        be.cheat(0, items=CELL_ITEMS)
        g.do("build", KIND)
        rec = g.until_job_ends(limit=200)
        assert rec["status"] in ("connected", "partial") and rec["flow"] is not None
        assert rec["ticks"] >= 4 * 3000 + 3000, rec["ticks"]  # the charged actions really lie after the placements
        assert rec["flow"] <= (rec["ideal"] + 1.0 / rec["window_s"]) * 1.02, (rec["flow"], rec["ideal"], rec["window_s"])
    finally:
        be.close()


def test_the_trees_a_job_clears_are_its_clearing(game):
    """The job's clearing is what the planner removed for the job's own site, counted from a starting point taken before each site is prepared.  This guards
    that the count still equals the trees that disappeared.  NOT shown here: the branch of a site given up because enemy units stand on it.  The reviewer's
    recipe (an enemy `character` on the first site) does not reach it in this game: the planner's slot check already refuses the slot (the second site is
    taken up front, `held` stays 0), so the abandoned site is never prepared and the trees on it stay; the fix there is checked by reading only."""
    be = game.be
    game.power()
    be.cheat(0, items=CELL_ITEMS)
    game.do("build", KIND)
    assert game.until_job_ends()["status"] == "connected"
    (site,) = _furnaces(game)
    be.reset()
    game.use(game.oracle)
    game.power()
    be.cheat(0, items=CELL_ITEMS)
    sx, sy = site
    area = f"area = {{{{{sx} - 3, {sy} - 3}}, {{{sx} + 3, {sy} + 3}}}}"
    count = f"local n = 0 for _, t in pairs(game.surfaces.nauvis.find_entities_filtered{{type = 'tree', {area}}}) do n = n + 1 end rcon.print(n)"
    planted = int(game.lua(
        "local s = game.surfaces.nauvis local n = 0 "
        f"for _, d in ipairs{{{{-1.8, 0.9}}, {{-0.9, 0.9}}, {{-1.8, -0.1}}, {{-0.9, -0.1}}}} do "
        f"if s.create_entity{{name = 'tree-01', position = {{x = {sx} + d[1], y = {sy} + d[2]}}}} then n = n + 1 end end rcon.print(n)"))
    assert planted >= 3  # not vacuous: the cell stands on trees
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
