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


# ----------------------------------------------------------------------------- step 1 of the parallel work on issue 64 (docs/EXECUTOR.md 15.12)
def test_under_builder_jobs_the_job_is_pending_while_the_builder_works_and_the_mask_waits_for_it():
    """MacroSpec(builder_jobs=True, builder_kinds=True) in the real game: the BUILD of an assembler cell is the builder's pending job while it walks and
    places, the mask offers no BUILD and no MINE until the release, and then the builder is free (pending none) while the window runs."""
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import PENDING_NONE, MacroCodec, MacroSpec
    spec = MacroSpec(logistics="inserters", builder_kinds=True, builder_jobs=True)
    codec = MacroCodec(spec)
    kind = "assembling-machine-1:iron-gear-wheel"
    be = _backend(spec, BuilderConfig(release=True))
    try:
        be.reset()
        assert be.info(0, kinds=True)["masked"] is True
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        for _ in range(20):  # the power plant's own walks (flat BUILDs of the executor) end first
            if float(be.raw().builder_busy[0]) <= 0:
                break
            be.do(0, "wait")
        be.cheat(0, items={**be._builder.cell_bills()[kind], "iron-plate": 400.0})
        a = spec.encode_action("build", kind)
        raw = be.raw()
        assert bool(raw.site_ok[0, spec.kind_index[kind]]) and codec.action_mask(raw)[0][a]  # the cell has a site, an engine stands: offered
        seen = len(be.job_records[0])
        be.do(0, "build", kind)
        assert be._builder.log[-1].get("ok") is True
        pending, freed = 0, False
        for _ in range(120):
            raw = be.raw()
            m = codec.action_mask(raw)[0]
            if float(raw.builder_busy[0]) > 0:
                assert int(raw.pending_job[0]) == a and not m[spec.build_slice].any() and not m[spec.mine_slice].any()
                pending += 1
            else:
                assert int(raw.pending_job[0]) == PENDING_NONE
                freed = freed or (be.info(0, kinds=True)["measuring"] == 1)
            if len(be.job_records[0]) > seen:
                break
            be.do(0, "wait")
        rec = be.job_records[0][-1]
        assert pending >= 1 and freed and rec["kind"] == kind and rec["status"] == "connected" and rec.get("released") is True
        assert be.busy_refusals[0] == 0
    finally:
        be.close()


def test_under_builder_jobs_the_game_refuses_no_build_the_mask_offers(tmp_path):
    """500 decisions of the scripted strategist under MacroSpec(builder_jobs=True, builder_kinds=True): every action is in the mask, the game refuses none
    (no "builder busy": the mask waits for the builder), and jobs of the new kinds run."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "play.py"), "--backend", "real", "--policy", "scripted", "--logistics", "inserters",
                        "--job-materials", "--real-builder", "--builder-kinds", "--builder-jobs", "--builder-release",
                        "--seed", "100", "--max-steps", "500", "--instance", str(INSTANCE), "--name", "bj"],
                       capture_output=True, text=True, cwd=tmp_path, timeout=1800,
                       env={**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = [json.loads(x) for x in (tmp_path / "runs" / "play" / "bj.jsonl").read_text().splitlines()]
    head, steps = lines[0], [x for x in lines[1:] if "action" in x]
    assert head["meta"]["spec_flags"].get("builder_jobs") and head["meta"]["spec_flags"].get("builder_kinds")
    assert len(steps) == 500 and all(x["valid"] for x in steps)
    assert [x for x in steps if x.get("refused")] == []
    jobs = [json.loads(x) for x in (tmp_path / "runs" / "play" / "bj.jobs.jsonl").read_text().splitlines()]
    assert any(j["kind"].startswith("assembling-machine") for j in jobs)
    # every job is released at its last placement, but one the game's end cut off while the builder still placed it
    assert all(j.get("released") or j.get("fail_reason") == "the game ended while the job was running" for j in jobs)


def test_under_builder_jobs_a_job_still_set_never_reads_free():
    """The plan's time of a job runs out on the tick of its last step, and the job ends at the next period of the daemon (30 ticks).  In between the mod
    still refuses a cell's BUILD (S.job is set), so under MacroSpec(builder_jobs=True, builder_kinds=True) the builder must not read free there: stepped one
    tick at a time across the end of an assembler job, busy is above 0 on every tick the job is still set (seed 800 of the 8-map run: 1 refusal before)."""
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(logistics="inserters", builder_kinds=True, builder_jobs=True)
    kind = "assembling-machine-1:iron-gear-wheel"
    be = _backend(spec, BuilderConfig(release=True))

    def tick(n=1):
        res = be.instances[0].call("macro_step", v="wait", arg=None, ticks=n)
        assert res.get("ok"), res
        be._obs[0] = be._read_obs(0, n)

    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        for _ in range(20):
            if float(be.raw().builder_busy[0]) <= 0:
                break
            be.do(0, "wait")
        be.cheat(0, items={**be._builder.cell_bills()[kind], "iron-plate": 400.0})
        be.do(0, "build", kind)
        assert be._builder.log[-1].get("ok") is True and be._job_running[0]
        floor, ticks, seen = 0, 0, []
        while be._job_running[0]:
            assert be._builder_busy[0] > 0, f"tick {be._obs[0]['tick']}: the job is set and the builder reads free"
            left = round(be._builder_busy[0] * 60)
            floor += left == 1
            seen.append(left)
            n = max(1, min(120, left - 5))  # close in on the plan's end, then one tick at a time
            tick(n)
            ticks += n
            assert ticks < 7200
        assert floor >= 1, seen[-40:]  # the plan's time ran out before the job ended: the case the floor is for
        assert be._builder_busy[0] == 0 and int(be.raw().pending_job[0]) < 0
    finally:
        be.close()


def test_every_input_chest_of_a_cell_is_filled_and_the_cell_runs_at_its_rate():
    """A cell that carries its machine's full rate has an input chest per input inserter (an electronic circuit: 6).  The daemon fills them all
    (macro_builder.lua attach keeps c.ins; macro_logistics.lua serve_cell, fair_feed): with only the last one filled, one inserter fed the machine and
    circuit cells ran at 0.22 of their rate (the probe of docs/EXECUTOR.md 15.12).  Stocked and under its cap, the cell crafts at 0.8 of its rate or more."""
    import json

    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(logistics="inserters", builder_kinds=True)
    kind = "assembling-machine-1:electronic-circuit"
    be = RealBackend(spec, 1, instance_ids=[INSTANCE], seed=1234,
                     cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(release=True),
                                    executor={"probe_cells": [kind]}))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine", "steam-engine"):
            be.do(0, "build", k)
        for _ in range(20):
            if float(be.raw().builder_busy[0]) <= 0:
                break
            be.do(0, "wait")
        be.cheat(0, items={**be._builder.cell_bills()[kind], "iron-plate": 1500.0, "copper-cable": 3000.0, "coal": 400.0})
        be.do(0, "build", kind)
        assert be._builder.log[-1].get("ok") is True
        for _ in range(40):  # the job, then three game minutes of crafting
            be.do(0, "wait")
        path = be.instances[0].script_output / "probe_cells.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()[1:]]
        cells = [r for r in rows if r["kind"] == kind and r["cell"] and r["n"] >= 100 and r["prod"]["capped"] == 0]
        assert cells, rows[-3:]
        r = cells[-1]
        assert r["n_chests"] == r["n_in"] >= 2, r
        rate = r["crafts"] / (r["full_rate"] * r["n"] * 30 / 60)
        assert rate >= 0.8, (rate, r)
    finally:
        be.close()
