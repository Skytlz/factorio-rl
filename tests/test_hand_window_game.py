"""The executor's hand window (cfg ``hand_window``, scripts/play.py --hand-window): products that came into the stockpile
within the window are not fed to machines yet, so hand crafts can take them first, as in the simulator (docs/EXECUTOR.md section 4).

Eight furnaces make about 2.5 iron plates/s and three gear assemblers could use 6/s.  Without the window the daemon hands
every plate on within its run and the stockpile holds almost none at a decision; with a 5 s window it holds about 5 s of
the furnaces' output, enough for a hand craft of eight plates, and the gears are still made at the furnaces' pace.

Instance id 94, one server after the other.  About a minute.
"""
import statistics

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroCodec, MacroSpec

pytestmark = pytest.mark.factorio

SEED = 1234
FURNACE, GEARS = "stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel"


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


def _play(spec: MacroSpec, window: float) -> dict:
    codec = MacroCodec(spec)
    cfg = RealConfig(reseed=False, executor={"hand_window": window} if window else {})
    be = RealBackend(spec, 1, instance_ids=[94], seed=SEED, cfg=cfg)
    try:
        be.reset()
        be.cheat(0, all_techs=True, items={"offshore-pump": 1, "boiler": 1, "steam-engine": 2, "small-electric-pole": 40, "coal": 600,
                                           "stone-furnace": 8, "assembling-machine-1": 3, "iron-ore": 3000})
        for kind, n in (("offshore-pump", 1), ("boiler", 1), ("steam-engine", 2), (FURNACE, 8), (GEARS, 3)):
            for _ in range(n):
                be.do(0, "build", kind)
                assert be.rejected_actions[0] == 0, be.last_reject[0]
        ii, ig = spec.item_index["iron-plate"], spec.item_index["iron-gear-wheel"]
        for _ in range(3):  # the furnaces warm up
            be.do(0, "wait")
        plates, valid = [], []
        g0, t0 = float(be.raw().produced[0, ig]), float(be.raw().t[0])
        for _ in range(9):
            be.do(0, "wait")
            raw = be.raw()
            plates.append(float(raw.stock[0, ii]))
            valid.append(bool(codec.action_mask(raw)[0, spec.encode_action("craft", "iron-chest")]))
        raw = be.raw()
        return {"plates": plates, "chest": valid, "gears_per_s": (float(raw.produced[0, ig]) - g0) / (float(raw.t[0]) - t0),
                "made_per_s": 8 * 1 / 3.2}
    finally:
        be.close()


def test_the_hand_window_leaves_the_last_seconds_of_plates_to_hand_crafts(spec):
    off, on = _play(spec, 0.0), _play(spec, 5.0)
    # without the window the gear assemblers get every plate: the stockpile holds a few at most, an iron chest (8 plates) cannot be made
    assert statistics.median(off["plates"]) <= 4, off
    assert not any(off["chest"]), off
    # with it the stockpile holds about 5 s of the furnaces' 2.5 plates/s at every decision, and the chest can be made
    assert 8 <= statistics.median(on["plates"]) <= 20, on
    assert all(on["chest"]), on
    # the machines lose nothing but the delay: the gears come at the pace of the plates in both games (2 plates a gear)
    for g in (off, on):
        assert g["gears_per_s"] == pytest.approx(g["made_per_s"] / 2, rel=0.25), g
