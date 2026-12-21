"""A finished hand craft is counted as produced in the same observation that shows it in the stock (issue 72).

The game does not count the products of a character without a player, so the executor counts them itself
(`logistics.sync_crafts`).  `on_flow` shows in the statistics one tick later, and every observation falls on the tick
of a daemon run, so a hand craft that finished during a decision used to be in `stock` at its end and in `produced`
only at the end of the next one: the audit's "owned or placed beyond start + produced" rule saw it in 5 % of the
snapshots of 50 real games, and failed one whose final snapshot landed there (docs/EXECUTOR.md section 6).

Instance 93: test_instance.py uses it only inside its own tests, so no fixture holds it across this module.
"""
import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

SEED = 800
ITEM = "electric-mining-drill"  # a hand craft with three kinds of intermediates in front of it


@pytest.fixture(scope="module")
def be():
    b = RealBackend(MacroSpec(), 1, instance_ids=[93], seed=SEED, cfg=RealConfig(reseed=False))
    yield b
    b.close()


def _start(be, **items):
    be.reset()
    be.cheat(0, items={"iron-plate": 200, "copper-plate": 100, **items}, techs=["electronics", ITEM])


def _counts(be, obs) -> tuple[float, float]:
    ix = be.spec.item_index[ITEM]
    return float(obs["stock"][ix]), float(obs["produced"][ix])


def test_a_hand_craft_is_counted_in_the_observation_that_shows_it_in_the_stock(be):
    """Decision by decision, the way an agent sees the game.  Decisions last multiples of the daemon's period from tick 0,
    so with the intermediates in stock the drills (2 s each) end on the tick of an observation, as hand crafts in a real
    game do; before issue 72 was fixed each one was in the stock one observation before it was counted."""
    _start(be, **{"iron-gear-wheel": 40, "electronic-circuit": 24})
    ix = be.spec.item_index[ITEM]
    ahead = []
    def look(what):
        raw = be.raw()
        stock, produced = float(raw.stock[0, ix]), float(raw.produced[0, ix])
        if stock > produced:
            ahead.append((what, float(raw.t[0]), stock, produced))
        return stock, produced
    for n in range(8):  # CRAFT decisions of 30 ticks: the queue holds 8
        be.do(0, "craft", ITEM)
        assert be.rejected_actions[0] == 0, be.last_reject
        look(f"craft {n + 1}")
    for n in range(2):
        be.do(0, "wait")
        last = look(f"wait {n + 1}")
    assert ahead == []
    assert last == (8, 8)
    assert be.instances[0].call("macro_counters")["produced"].get(ITEM, 0) == 8  # the counters report reads the same count


def test_no_tick_shows_a_hand_craft_in_the_stock_before_it_is_produced(be):
    """Tick by tick, whatever the phase of the craft's end against the daemon's period."""
    _start(be)
    inst = be.instances[0]
    ahead = []
    for n in (1, 2):
        be.do(0, "craft", ITEM)
        assert be.rejected_actions[0] == 0, be.last_reject
        for _ in range(900):
            inst.run_ticks(1)
            stock, produced = _counts(be, be._read_obs(0, 0))
            if stock > produced:
                ahead.append((inst.tick(), stock, produced))
            if produced == n:
                break
        assert (stock, produced) == (n, n)
        inst.run_ticks(13)  # another phase for the next craft
    assert ahead == []
