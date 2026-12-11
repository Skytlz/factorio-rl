"""Slice 1 of docs/LOGISTICS_RECONCILIATION.md (docs/EXECUTOR.md 15.9 step 2 and 15.11), the game side.  Instance 94 (as tests/test_exec_kinds_game.py; one game
per test).

* (c) of the design's untouched-path tests: the job kinds and the cell keys of every kind, read through ``macro_info``, are the same with the builder off, on, and on
  with ``MacroSpec(builder_kinds=True)`` (which only ADDS kinds, under keys of their own).
* A cell of each new machine type (an assembler, a steel and an electric furnace, the lab) is walked by the character, the builder is free at the last placement
  while the window runs (``BuilderConfig(release=True)``), and the job connects.

Abstraction: virtual logistics for everything else (the stockpile, the daemon that fills the cell's input chest and empties its output chest, fuel); the power
plant by BUILD; the cell's own bill and 400 of each ingredient put into the stock (``cheat``)."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.factorio

INSTANCE = 94
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 60, "coal": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack", "automation"]
STONE = {f"stone-furnace:{r}" for r in ("iron-plate", "copper-plate", "steel-plate", "stone-brick")}


def _backend(spec, builder, seed=1234):
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    return RealBackend(spec, 1, instance_ids=[INSTANCE], seed=seed, cfg=RealConfig(reseed=False, measure_logistics=True, builder=builder))


def test_the_job_kinds_and_their_cell_keys_are_untouched_and_the_setting_only_adds():
    from factorio_rl.exec_builder import BuilderConfig, builder_kind_names
    from factorio_rl.spec import MacroSpec
    plain, kinds = MacroSpec(logistics="inserters"), MacroSpec(logistics="inserters", builder_kinds=True)
    seen = {}
    for name, spec, builder in (("off", plain, None), ("on", plain, BuilderConfig()), ("kinds", kinds, BuilderConfig(release=True))):
        be = _backend(spec, builder)
        try:
            be.reset()
            seen[name] = be.info(0, kinds=True)
        finally:
            be.close()
    strip = lambda info: [(k["name"], k["job"], k["cell_key"]) for k in info["kinds"]]
    assert strip(seen["off"]) == strip(seen["on"]) == strip(seen["kinds"])
    for name in ("off", "on"):
        ks = seen[name]["kinds"]
        assert not any(k["builder"] or k["builder_cell_key"] for k in ks), name
        assert {k["name"] for k in ks if k["is_job"]} == {k["name"] for k in ks if k["job"]} == STONE, name
        assert seen[name]["measuring"] == 0 and seen[name]["release"] is False
    ks = seen["kinds"]["kinds"]
    assert {k["name"] for k in ks if k["is_job"]} == set(builder_kind_names(kinds))
    assert {k["name"] for k in ks if k["builder"]} == set(builder_kind_names(kinds)) - STONE  # the R1 kinds stay R1 kinds
    keys = {k["name"]: k["builder_cell_key"] for k in ks if k["builder"]}
    assert keys["assembling-machine-1:iron-gear-wheel"] == "cell:3x3:cell" and keys["steel-furnace:iron-plate"] == "cell:2x2:cell" and keys["lab"] == "cell:3x3:cell"
    assert seen["kinds"]["release"] is True


CELLS = {"assembling-machine-1:iron-gear-wheel": [], "steel-furnace:iron-plate": [], "electric-furnace:iron-plate": [], "lab": ["logistics"]}


@pytest.mark.parametrize("kind", sorted(CELLS))
def test_a_cell_of_each_new_machine_is_walked_and_the_builder_released(kind):
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(logistics="inserters", builder_kinds=True)
    be = _backend(spec, BuilderConfig(release=True))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        k = spec.kinds[spec.kind_index[kind]]
        items = dict(be._builder.cell_bills()[kind])
        if k.recipe:
            for ing in spec.gd.recipes[k.recipe].ingredients:
                items[ing] = items.get(ing, 0.0) + 400.0
        else:  # the lab: the packs of the research it is to run
            items["automation-science-pack"] = 400.0
        be.cheat(0, items=items)
        for tech in CELLS[kind]:  # the lab works only while a research runs
            be.do(0, "research", tech)
        seen = len(be.job_records[0])
        be.do(0, "build", kind)
        log = be._builder.log[-1]
        assert log.get("ok") is True, log.get("why")
        released, rec = False, None
        for _ in range(120):  # 10 s decisions: the builder's part is some seconds, the window 20 s or more
            info = be.info(0, kinds=True)
            if info["measuring"] == 1 and info["job"] is False:
                released = True  # the job is in its window and the builder is free
            if len(be.job_records[0]) > seen:
                rec = be.job_records[0][-1]
                break
            be.do(0, "wait")
        assert rec is not None, "the job never ended"
        assert released, "the builder was not free while the window ran"
        assert rec["status"] == "connected", (rec["status"], rec.get("fail_reason"))
        assert rec.get("executor") == "e3" and rec.get("released") is True and rec.get("builder_ticks", 0) > 0 and rec.get("window_ticks", 0) > 0
        assert rec["ticks"] >= rec["builder_ticks"] + rec["window_ticks"] - 1
        assert be.info(0, kinds=True)["measuring"] == 0
        stats = be.job_stats[0]
        assert stats["started"] == 1 and stats["flat"] == 0, stats
    finally:
        be.close()


def test_a_cell_whose_product_is_at_its_cap_is_not_fed():
    """An assembler cell crafted on into its own output chest while its product was at the stock cap, and ate what the stock needed (logi_bk_old_s200: iron plate
    at 3 for 6.4 h while the circuit and red-pack cells filled their chests).  Under MacroSpec(builder_kinds=True) the daemon feeds a cell only while every
    product is under its cap, as collect() does for a flat crafter."""
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(logistics="inserters", builder_kinds=True)
    kind = "assembling-machine-1:iron-gear-wheel"
    be = _backend(spec, BuilderConfig(release=True))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        be.cheat(0, items={**be._builder.cell_bills()[kind], "iron-plate": 600.0})
        seen = len(be.job_records[0])
        be.do(0, "build", kind)
        assert be._builder.log[-1].get("ok") is True
        for _ in range(60):
            if len(be.job_records[0]) > seen:
                break
            be.do(0, "wait")
        assert be.job_records[0][-1]["status"] == "connected"
        gear, plate = spec.item_index["iron-gear-wheel"], spec.item_index["iron-plate"]
        cap = be.info(0, caps=True)["caps"]["iron-gear-wheel"]
        have = float(be._obs[0]["stock"][gear])
        be.cheat(0, items={"iron-gear-wheel": cap + 50.0 - have})
        be.do(0, "wait")  # what the input chest held when the cap was reached is crafted
        p0 = float(be._obs[0]["stock"][plate])
        for _ in range(12):  # two minutes: an assembling machine 1 eats 2 plates a second while it is fed
            be.do(0, "wait")
        p1 = float(be._obs[0]["stock"][plate])
        assert float(be._obs[0]["stock"][gear]) >= cap
        assert p0 - p1 <= 2.0, (p0, p1)  # not fed at all
    finally:
        be.close()
