"""The executor's fair shares (cfg ``fair_share``, scripts/play.py --fair-share): an ingredient the stock cannot give every machine
is shared in proportion to what each machine draws at full speed, as the simulator rations it (docs/EXECUTOR.md section 4).

Eight furnaces make about 2.5 iron plates/s.  Three pipe assemblers could use 1 plate/s each (one plate a craft) and one iron-chest
assembler 8 plates/s (eight a craft).  First come first served, the pipe assemblers take the plates one by one as they come and
the chest assembler, which needs eight at once, gets none (until the pipe stock is full); with fair shares every assembler is given
its entitled share, part of a craft if need be, and the chest assembler gets its share of the plates (8 of 11, as in the
simulator).

The same with a fluid: 9 petroleum gas/s (one basic refinery's) for three plastic plants (20 gas a craft, 20/s each) and one
sulfur plant (30 a craft, 30/s).  First come first served, the plastic plants take every lump and the sulfur plant gets none, as
in a real game that stood for 1.4 game hours (docs/EXECUTOR.md section 4); with fair shares it gets 30 of the 90 gas/s drawn, a third.

Instance id 94, one server after the other.  About twenty seconds.
"""
import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

SEED = 1234
FURNACE, PIPES, CHESTS = "stone-furnace:iron-plate", "assembling-machine-1:pipe", "assembling-machine-1:iron-chest"
PLASTIC, SULFUR = "chemical-plant:plastic-bar", "chemical-plant:sulfur"


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


def _play(spec: MacroSpec, fair: bool) -> dict:
    cfg = RealConfig(reseed=False, executor={"fair_share": True} if fair else {})
    be = RealBackend(spec, 1, instance_ids=[94], seed=SEED, cfg=cfg)
    try:
        be.reset()
        be.cheat(0, all_techs=True, items={"offshore-pump": 1, "boiler": 1, "steam-engine": 2, "small-electric-pole": 40, "coal": 600,
                                           "stone-furnace": 8, "assembling-machine-1": 4, "iron-ore": 3000})
        for kind, n in (("offshore-pump", 1), ("boiler", 1), ("steam-engine", 2), (FURNACE, 8), (PIPES, 3), (CHESTS, 1)):
            for _ in range(n):
                be.do(0, "build", kind)
                assert be.rejected_actions[0] == 0, be.last_reject[0]
        ip, ic, pl = spec.item_index["pipe"], spec.item_index["iron-chest"], spec.item_index["iron-plate"]
        be.do(0, "wait")  # the furnaces warm up
        r0 = be.raw()
        for _ in range(5):  # 50 s, before the pipe stock reaches its cap (200) and the pipe assemblers stop
            be.do(0, "wait")
        r1 = be.raw()
        dt = float(r1.t[0]) - float(r0.t[0])
        pipes = float(r1.produced[0, ip]) - float(r0.produced[0, ip])
        chests = float(r1.produced[0, ic]) - float(r0.produced[0, ic])
        return {"s": dt, "pipes": pipes, "chests": chests, "chest_share": 8 * chests / max(1.0, 8 * chests + pipes),
                "plates_per_s": (pipes + 8 * chests) / dt, "made_per_s": (float(r1.produced[0, pl]) - float(r0.produced[0, pl])) / dt,
                "stock": float(r1.stock[0, pl])}
    finally:
        be.close()


def test_a_short_ingredient_is_shared_in_proportion_to_the_asks(spec):
    off, fair = _play(spec, False), _play(spec, True)
    # first come first served: the chest assembler (eight plates a craft) is starved by the pipe assemblers (one a craft)
    assert off["chest_share"] <= 0.1, off
    # fair shares: about its share of the plates (8 of 11 plates/s at full speed, as in the simulator; measured 0.72)
    assert 0.55 <= fair["chest_share"] <= 0.85, fair
    # nothing is lost: the machines use the plates at the furnaces' pace in both games
    for g in (off, fair):
        assert g["plates_per_s"] == pytest.approx(g["made_per_s"], rel=0.25), g


def _gas(spec: MacroSpec, fair: bool) -> dict:
    cfg = RealConfig(reseed=False, executor={"fair_share": True} if fair else {})
    be = RealBackend(spec, 1, instance_ids=[94], seed=SEED, cfg=cfg)
    try:
        be.reset()
        be.cheat(0, all_techs=True, items={"offshore-pump": 1, "boiler": 2, "steam-engine": 4, "small-electric-pole": 60, "coal": 2000,
                                           "chemical-plant": 4})
        for kind, n in (("offshore-pump", 1), ("boiler", 2), ("steam-engine", 4), (PLASTIC, 3), (SULFUR, 1)):
            for _ in range(n):
                be.do(0, "build", kind)
                assert be.rejected_actions[0] == 0, be.last_reject[0]
        ip, isu = spec.item_index["plastic-bar"], spec.item_index["sulfur"]
        r0 = be.raw()
        for _ in range(6):  # 90 gas every 10 s, in one lump as a refinery delivers it
            be.cheat(0, items={"petroleum-gas": 90})
            be.do(0, "wait")
        r1 = be.raw()
        plastic = float(r1.produced[0, ip]) - float(r0.produced[0, ip])
        sulfur = float(r1.produced[0, isu]) - float(r0.produced[0, isu])
        used = 10 * plastic + 15 * sulfur  # 20 gas -> 2 plastic bars, 30 gas -> 2 sulfur
        return {"plastic": plastic, "sulfur": sulfur, "used": used, "given": 6 * 90, "sulfur_share": 15 * sulfur / max(1.0, used)}
    finally:
        be.close()


def test_a_short_fluid_is_shared_in_whole_units(spec):
    off, fair = _gas(spec, False), _gas(spec, True)
    # first come first served: the plastic plants take every lump, the sulfur plant (30 a craft) gets none
    assert off["sulfur"] == 0, off
    # fair shares: a third of the gas (30 of 90 asked per second; measured 0.33), and every unit of it is used (a share of 9.9999
    # for a craft of 10 would stand for ever)
    assert 0.25 <= fair["sulfur_share"] <= 0.42, fair
    assert fair["used"] >= fair["given"] - 60, fair
