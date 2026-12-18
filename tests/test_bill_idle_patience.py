"""docs/SCRIPTED_EXECUTOR.md section 8: the strategist's bill patience counts from the builder's last busy decision (opt-in ``bill_idle_patience``).

Pure tests (CPU), on the real-game strategist of tests/test_scripted_jobs.py: a furnace BUILD (a job kind) whose bill cannot be made (no iron for
the inserters) waits while the builder works.  Without the setting its patience counts that time, so the BUILD goes out flat as soon as the
builder is free (in 16 real games, 97 % of the bill-short flats came right after a job).  With it the 90 s start at the builder's last busy decision; the cap bounds
the wait.
"""
import math

import pytest

from factorio_rl.baselines import ScriptedConfig, ScriptedStrategist
from factorio_rl.spec import MacroSpec
from test_scripted_jobs import FURNACE, decide_many, rich, state

PATIENCE = ScriptedConfig().bill_patience


@pytest.fixture(scope="module")
def sp():
    return MacroSpec(logistics="inserters")


def _short(sp, agent):
    """A furnace with its bill short and nothing to make the inserters from (no iron): the strategist can only wait for it."""
    return state(sp, agent, None, **rich(sp, **{"iron-plate": 0.0}))


def _busy_then_free(sp, agent, busy_until: float, free_at: float):
    """Decisions with the builder busy every 20 s from t to t + busy_until, then one with the builder free at t + free_at -> that decision."""
    sim, raw = _short(sp, agent)
    t0 = float(raw.t[0])
    for dt in range(0, int(busy_until) + 1, 20):
        raw.t[:] = t0 + dt
        raw.builder_busy[:] = 25.0
        got = decide_many(sp, agent, sim, raw, [FURNACE])[0]
        assert got is None or got[0] != "build", got   # one builder: no job kind's BUILD while it works (it may craft the bill meanwhile)
    raw.t[:] = t0 + free_at
    raw.builder_busy[:] = 0.0
    return decide_many(sp, agent, sim, raw, [FURNACE])[0], (sim, raw, t0)


def test_without_the_setting_the_patience_spent_while_the_builder_worked_sends_the_build_out_flat(sp):
    """Today's rule, kept when the setting is off: the patience ran during the job, so the first free decision builds flat."""
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    got, _ = _busy_then_free(sp, agent, busy_until=80, free_at=PATIENCE + 1)
    assert got == ("build", FURNACE)
    assert all(m.last_busy_t == -math.inf for m in agent._mem.values())        # never written without the setting


def test_with_the_setting_the_patience_starts_at_the_builders_last_busy_decision(sp):
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True, bill_idle_patience=True))
    got, (sim, raw, t0) = _busy_then_free(sp, agent, busy_until=80, free_at=PATIENCE + 1)
    assert got is None or got[0] != "build"                                # 11 s after the last busy decision: still waiting for the bill
    assert all(m.last_busy_t == t0 + 80 for m in agent._mem.values())
    raw.t[:] = t0 + 80 + PATIENCE + 1                                       # 91 s of a free builder: the patience is spent, built flat as before
    assert decide_many(sp, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)


def test_the_cap_bounds_the_wait_whatever_the_builder_did(sp):
    cap = ScriptedConfig().bill_wait_cap
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True, bill_idle_patience=True))
    got, _ = _busy_then_free(sp, agent, busy_until=cap - 10, free_at=cap + 1)   # busy until 10 s before the cap, free just after it
    assert got == ("build", FURNACE)


def test_a_bill_in_stock_is_built_at_once_with_the_setting_as_without(sp):
    for on in (False, True):
        agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True, bill_idle_patience=on))
        sim, raw = state(sp, agent, None, **rich(sp, inserter=3.0, **{"wooden-chest": 2.0}))
        assert decide_many(sp, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)


def test_every_decision_records_the_busy_builder_whichever_candidate_it_reaches(sp):
    """``_act_one`` records it before deciding, so a kind the candidate loop did not reach while the builder worked still gets its full patience."""
    for on in (False, True):
        agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True, bill_idle_patience=on))
        sim, raw = _short(sp, agent)
        raw.builder_busy[:] = 25.0
        agent.act(raw, sim.codec.action_mask(raw))
        got = [m.last_busy_t for m in agent._mem.values()]
        assert got == ([float(raw.t[0])] if on else [-math.inf])
