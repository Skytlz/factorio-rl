"""Slice E7: the job window's owned parts and the per-job clearing, in the real game (review 2, bug 8), and the final counters report
that cannot be lost silently (review 2, bug 5; pure).

Game tests: instance id 97 (a macro game must not share an instance id with a micro game; the micro tests use 40).  The module needs the helpers of ``test_skill_job.py`` (same directory).
"""
import json
import logging

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

from test_skill_job import CELL_ITEMS, KIND, SEED, JobGame

DRILL = "burner-mining-drill:iron-ore"


@pytest.fixture(scope="module")
def e7spec():
    return MacroSpec(logistics="inserters", defence=True)


@pytest.fixture(scope="module")
def e7backend(e7spec):
    be = RealBackend(e7spec, 1, instance_ids=[97], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True))
    yield be
    be.close()


@pytest.fixture()
def e7game(e7backend):
    e7backend._drivers[0].__dict__.pop("advance", None)
    e7backend.reset()
    e7backend.rejected_actions[0] = e7backend.blocked_actions[0] = e7backend.busy_refusals[0] = 0
    g = JobGame(e7backend)
    g.use(g.oracle)
    return g


def _wait_for_act(g, limit=40):
    be = g.be
    for _ in range(limit):
        info = be.info(0)["job"]
        if info and info["phase"] == "act":
            return
        g.do("wait")
    raise AssertionError("the job never reached its action phase")


def _limit_actions(g):
    """The job loop issues at most ``budget[0]`` actions (the oracle's first ones), so a test can look at a window with parts placed."""
    drv = g.be._drivers[0]
    orig = drv.advance
    budget = [0]

    def limited(inst, state, limit=64):
        n = orig(inst, state, limit=min(limit, budget[0])) if budget[0] > 0 else 0
        budget[0] -= n
        return n

    drv.advance = limited
    return budget


def _plant_forest(g, limit=1500):
    """Trees on every second tile around the character and over the bounding box of the iron patch (the mod's console cannot read the
    planner's sites: ``/sc`` has its own ``storage``).  The planner removes the trees of a site it prepares and counts them in
    ``P.cleared`` (``macro_counters``' ``cleared``).  -> trees planted."""
    return int(g.lua(
        "local s = game.surfaces.nauvis local n = 0 local c = s.find_entities_filtered{name = 'character'}[1].position "
        "local boxes = {{c.x - 22, c.y - 22, c.x + 22, c.y + 22}} "
        "local ore = s.find_entities_filtered{name = 'iron-ore', position = c, radius = 300, limit = 3000} "
        "if #ore > 0 then local x0, y0, x1, y1 = 1e9, 1e9, -1e9, -1e9 "
        "for _, r in ipairs(ore) do x0 = math.min(x0, r.position.x) y0 = math.min(y0, r.position.y) x1 = math.max(x1, r.position.x) y1 = math.max(y1, r.position.y) end "
        "boxes[2] = {x0 - 3, y0 - 3, x1 + 3, y1 + 3} end "
        "for _, b in ipairs(boxes) do for x = math.floor(b[1]), math.floor(b[3]), 2 do for y = math.floor(b[2]), math.floor(b[4]), 2 do "
        "if n < %d and s.can_place_entity{name = 'tree-01', position = {x + 0.5, y + 0.5}} and s.create_entity{name = 'tree-01', position = {x + 0.5, y + 0.5}} then n = n + 1 end "
        "end end end rcon.print(n)" % limit))


def _cleared_trees(g) -> int:
    return int(g.be.instances[0].call("macro_counters")["cleared"]["trees"])


def _own_tiles_are_not_fixed(g, reply):
    """The planes of ``macro_job_obs``: no tile of a part the job placed is FIXED; the depot (not the job's) is."""
    from factorio_rl.skills import JobView

    jt = g.be._jt
    sp = jt.spec
    obs, _ = JobView(jt).observe(reply)
    fixed = obs.reshape(sp.obs_shape).numpy()[sp.plane("fixed")]
    assert reply["own"], "the job has placed nothing yet"
    bad = [(x, y) for x, y in reply["own"] if fixed[y, x] != 0]
    gx, gy = reply["goal"][0]
    assert fixed[gy, gx] != 0, "control: the depot chest is not the job's, so it stays FIXED"
    return bad


@pytest.mark.factorio
def test_the_job_window_does_not_mark_the_parts_the_job_placed_as_fixed(e7game):
    """macro_skill.lua keyed the set of the job's parts by LuaEntity; find_entities_filtered returns other objects, so every part read as
    FIXED (review 2, bug 8).  Now it is keyed by unit_number."""
    g, be = e7game, e7game.be
    from factorio_rl.skills import class_request

    g.power()
    be.cheat(0, items=CELL_ITEMS)
    budget = _limit_actions(g)
    g.do("build", KIND)
    _wait_for_act(g)
    budget[0] = 2
    for _ in range(40):
        reply = be.instances[0].call("macro_job_obs", classes=class_request(be._jt))
        if reply["used"] >= 2:
            break
        g.do("wait")
    assert reply["used"] >= 2
    assert _own_tiles_are_not_fixed(g, reply) == []


@pytest.mark.factorio
def test_two_jobs_track_their_own_parts_and_clear_their_own_trees(e7game):
    """Job 1 clears its block, a flat BUILD of another kind clears trees while job 1 runs, then job 2 clears its own block: each record's
    clearing is what the planner removed for that job's site (read from the mod's global counter right after the BUILD), whatever else
    was cleared meanwhile (review 2, bug 8: the record used the difference of the global counter at the job's end)."""
    g, be = e7game, e7game.be
    from factorio_rl.skills import class_request

    g.power()
    be.cheat(0, items={**CELL_ITEMS, "burner-mining-drill": 2, "wooden-chest": 2})
    assert _plant_forest(g) >= 50
    c0 = _cleared_trees(g)
    g.do("build", KIND)
    c1 = _cleared_trees(g)
    own1 = c1 - c0
    assert own1 >= 1, "control: the job's block had trees to clear"
    _wait_for_act(g)
    g.do("build", DRILL)  # a flat BUILD during the job: its clearing is counted globally, not by the job
    c2 = _cleared_trees(g)
    assert c2 - c1 >= 1, "control: the flat build cleared trees too, so the global counter moved during the job"
    rec1 = g.until_job_ends()
    assert rec1["status"] == "connected" and rec1["placements"] == 4
    assert rec1["clearing"]["trees"] == own1, (rec1["clearing"], own1, c2 - c0)
    # job 2: its own block, its own trees, its own parts
    be.cheat(0, items=CELL_ITEMS)
    budget = _limit_actions(g)
    g.do("wait")
    _plant_forest(g)
    d0 = _cleared_trees(g)
    g.do("build", KIND)
    d1 = _cleared_trees(g)
    assert be.info(0)["job"]
    _wait_for_act(g)
    budget[0] = 2
    for _ in range(40):
        reply = be.instances[0].call("macro_job_obs", classes=class_request(be._jt))
        if reply["used"] >= 2:
            break
        g.do("wait")
    assert reply["used"] >= 2 and reply["job"] != rec1["job"]
    assert _own_tiles_are_not_fixed(g, reply) == []
    g.use(g.oracle)
    drv = be._drivers[0]
    drv.__dict__.pop("advance", None)
    rec2 = g.until_job_ends(seen=len(be.job_records[0]))
    assert rec2["job"] == reply["job"] and rec2["clearing"]["trees"] == d1 - d0 >= 1


@pytest.mark.factorio
def test_a_cell_lost_and_built_again_by_a_job_counts_its_parts_lost_and_rebuilt(e7game):
    """lose_machine destroyed the furnace, its inserters and its chest but counted one machine, and a job that built the cell again counted
    nothing as rebuilt (review 2, executor Lua items): the counters' ``lost`` and ``rebuilt`` now agree class by class."""
    g, be = e7game, e7game.be
    g.power()
    be.cheat(0, items=CELL_ITEMS)
    g.do("build", KIND)
    assert g.until_job_ends()["status"] == "connected"
    g.lua("game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'}[1].destroy{raise_destroy = true}")
    g.do("wait")
    ent = be.counters_report(0, force=True)["entities"]
    assert (ent["lost"]["machines"], ent["lost"]["inserters"], ent["lost"]["other"]) == (1, 2, 1), ent
    assert (ent["rebuilt"]["machines"], ent["rebuilt"]["inserters"], ent["rebuilt"]["other"]) == (0, 0, 0), ent
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})
    g.do("build", KIND)
    assert g.until_job_ends(seen=1)["status"] == "connected"
    ent = be.counters_report(0, force=True)["entities"]
    assert (ent["rebuilt"]["machines"], ent["rebuilt"]["inserters"], ent["rebuilt"]["other"]) == (1, 2, 1), ent
    assert ent["lost"]["machines"] == 1 and ent["lost"]["inserters"] == 2 and ent["lost"]["other"] == 1


@pytest.mark.factorio
def test_a_depot_chest_destroyed_before_the_machine_stands_ends_the_job_without_an_error(e7game):
    """The depot is registered only once the machine stands, so nothing told the job; the observation and the next action read an invalid
    entity (review 2, missing .valid checks)."""
    g, be = e7game, e7game.be
    g.power()
    be.cheat(0, items=CELL_ITEMS)
    _limit_actions(g)
    g.do("build", KIND)
    _wait_for_act(g)
    g.lua("game.surfaces.nauvis.find_entities_filtered{name = 'iron-chest', force = 'player'}[1].destroy()")
    g.do("wait")
    be.instances[0].call("macro_job_obs", classes=[])  # the loop's call: must not raise
    rec = g.until_job_ends()
    assert rec["status"] == "entity_destroyed" and "depot" in rec["fail_reason"]


def _entities(g):
    ent = g.be.counters_report(0, force=True)["entities"]
    return {side: (ent[side]["machines"], ent[side]["inserters"], ent[side]["other"]) for side in ("lost", "rebuilt")}


def _lose_the_furnace(g):
    g.lua("game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'}[1].destroy{raise_destroy = true}")
    g.do("wait")


@pytest.mark.factorio
def test_a_rebuild_job_that_fails_after_placing_the_machine_counts_nothing_and_the_next_one_counts_once(e7game):
    """Rebuilt was counted when a part was placed: a job that placed the machine and then failed (its parts taken back) still counted them,
    and the pending lost machine was used up, so the real rebuild counted nothing (review of slice E7).  It is counted when the job ends
    with the cell standing."""
    g, be = e7game, e7game.be
    g.power()
    be.cheat(0, items=CELL_ITEMS)
    g.do("build", KIND)
    assert g.until_job_ends()["status"] == "connected"
    _lose_the_furnace(g)
    assert _entities(g) == {"lost": (1, 2, 1), "rebuilt": (0, 0, 0)}
    # a rebuild that places the machine and is then aborted: nothing is rebuilt
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})
    budget = _limit_actions(g)
    g.do("build", KIND)
    _wait_for_act(g)
    for _ in range(60):
        info = be.info(0)["job"]
        if info and info["machine"] and info["placements"] >= 2:
            break
        budget[0] = 1
        g.do("wait")
    assert info and info["machine"], "the job placed its machine"
    budget[0] = 0  # the skill does nothing more: the job runs into its timeout (job_timeout, 14 400 ticks) and takes its parts back
    failed = g.until_job_ends(limit=120, seen=len(be.job_records[0]))
    assert failed["status"] == "timeout" and failed["job"] == 2 and failed["removed"] >= 1
    assert g.lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{name = {'inserter', 'stone-furnace'}, force = 'player'})").strip() == "0"
    assert _entities(g) == {"lost": (1, 2, 1), "rebuilt": (0, 0, 0)}
    # the next rebuild succeeds: it counts once, machine and parts
    g.use(g.oracle)
    be._drivers[0].__dict__.pop("advance", None)
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})
    g.do("build", KIND)
    assert g.until_job_ends(seen=len(be.job_records[0]))["status"] == "connected"
    assert _entities(g) == {"lost": (1, 2, 1), "rebuilt": (1, 2, 1)}


@pytest.mark.factorio
def test_a_lost_cell_replaced_by_a_flat_build_is_never_credited_with_its_parts(e7game):
    """The flat BUILD has no parts: the lost cell's parts are dropped from the queue (documented in docs/EXECUTOR.md section 14), so a
    later job that builds ANOTHER cell of the kind does not count them rebuilt."""
    g, be = e7game, e7game.be
    g.power()
    be.cheat(0, items=CELL_ITEMS)
    g.do("build", KIND)
    assert g.until_job_ends()["status"] == "connected"
    _lose_the_furnace(g)
    be.cheat(0, items={"stone-furnace": 1})  # no bill: the flat BUILD
    g.do("build", KIND)
    assert not be.info(0)["job"] and not be.job_records[0][1:]
    assert _entities(g) == {"lost": (1, 2, 1), "rebuilt": (1, 0, 0)}  # the machine, counted by the flat build
    be.cheat(0, items=CELL_ITEMS)
    g.do("build", KIND)
    assert g.until_job_ends(seen=len(be.job_records[0]))["status"] == "connected"
    assert _entities(g) == {"lost": (1, 2, 1), "rebuilt": (1, 0, 0)}  # a new cell, not a rebuilt one


# ----------------------------------------------------------------------------- bug 5: the final counters report (pure)
def _closing_backend(spec_logistics=True):
    """A RealBackend with only what ``_close_game_records`` touches: one env whose game has a counters line and a running job."""
    be = object.__new__(RealBackend)
    be.num_envs = 1
    be.spec = type("S", (), {"logistics": spec_logistics})()
    be._obs = [{"t": 900.0}]
    be._counters = [[{"t": 600.0}]]
    be._drivers = [None]
    be.job_stats = [{"started": 2}]
    be.job_stats_archive = [[]]
    be.counter_archive = [[]]
    be.job_archive = [[]]
    be.job_records = [[]]
    be._jobs_seen, be._builder_busy, be._job_running = [3], [0.0], [True]
    be._flow_hist = [type("H", (), {"clear": lambda self: None})()]
    be._flow_cache = [None]
    be.final_report_archive = [[]]
    be.polled = []
    be._poll_jobs = lambda i, abort=False: be.polled.append((i, abort))
    return be


def test_a_final_report_that_fails_is_logged_and_recorded_not_swallowed(tmp_path, caplog):
    be = _closing_backend()

    def boom(i=0, force=False, obs=None):
        raise RuntimeError("the game's virtual_scope changed during the game")

    be.counters_report = boom
    with caplog.at_level(logging.WARNING, logger="factorio_rl.envs.real_backend"):
        be._close_game_records(0)
    assert any("final counters report" in r.getMessage() and r.levelno >= logging.WARNING for r in caplog.records)
    assert be.polled == [(0, True)]  # the running job still gets its record: the failed report does not skip it
    miss = be.final_report_archive[0][-1]
    assert miss["error"].startswith("RuntimeError") and "virtual_scope" in miss["error"] and miss["last_report_t"] == 600.0 and miss["game_t"] == 900.0
    assert be.job_stats_archive[0][-1]["final_report_missing"] == miss["error"]  # trace.meta['job_stats'] carries it (scripts/play.py)
    assert be.counter_archive[0] == [[{"t": 600.0}]]  # the lines taken so far stay
    out = be.write_sidecars(tmp_path / "x.jsonl", env=0, episode=0)
    assert out["final_report_missing"] and json.loads(out["final_report_missing"].read_text())["error"] == miss["error"]
    assert out["counters"] is not None


def test_a_final_report_that_works_leaves_no_marker(tmp_path):
    be = _closing_backend()
    be.counters_report = lambda i=0, force=False, obs=None: be._counters[0].append({"t": 900.0})
    be._close_game_records(0)
    assert be.final_report_archive[0] == [None] and "final_report_missing" not in be.job_stats_archive[0][-1]
    assert be.counter_archive[0] == [[{"t": 600.0}, {"t": 900.0}]]
    assert "final_report_missing" not in be.write_sidecars(tmp_path / "y.jsonl", env=0, episode=0)


def test_a_job_abort_that_fails_is_recorded_too(caplog):
    be = _closing_backend()
    be.counters_report = lambda i=0, force=False, obs=None: be._counters[0].append({"t": 900.0})

    def bad_poll(i, abort=False):
        raise OSError("the server is gone")

    be._poll_jobs = bad_poll
    with caplog.at_level(logging.WARNING, logger="factorio_rl.envs.real_backend"):
        be._close_game_records(0)
    assert be.final_report_archive[0][-1]["error"].startswith("OSError") and "job abort" in be.final_report_archive[0][-1]["what"]
    assert any("job" in r.getMessage() for r in caplog.records)
