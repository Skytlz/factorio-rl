"""Slice 1 of the logistics programme (docs/EXECUTOR.md 15.9 step 2, 15.11 and 15.12), the CPU side: which kinds the real builder walks under
``MacroSpec(builder_kinds=True)``, what the builder sends the mod and what the strategist claims for those kinds (fix (b) of issue 61 is PR 67's,
tests/test_scripted_jobs.py).  The game side is tests/test_builder_kinds_game.py.  Nothing here starts the game."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from factorio_rl.baselines import ScriptedConfig, ScriptedStrategist
from factorio_rl.exec_builder import BuilderConfig, RealBuilder, builder_kind_names
from factorio_rl.spec import JOB_SETTINGS, MacroSpec
from test_scripted_jobs import decide_many, rich, state

FURNACE = "stone-furnace:iron-plate"
GEARS = "assembling-machine-1:iron-gear-wheel"


@pytest.fixture(scope="module")
def bspec():
    return MacroSpec(logistics="inserters", builder_kinds=True)


@pytest.fixture(scope="module")
def plain():
    return MacroSpec(logistics="inserters")


def test_the_setting_is_a_job_setting_of_the_logistics_mdp_only(bspec, plain):
    assert JOB_SETTINGS["builder_kinds"] == 1 and bspec.builder_kinds and not plain.builder_kinds
    with pytest.raises(ValueError, match="needs logistics"):
        MacroSpec(builder_kinds=True)
    assert plain.fingerprint == "cf2b31eaa26b" and MacroSpec().fingerprint == "55897a13be6c"  # off: nothing moves
    assert bspec.fingerprint != plain.fingerprint and bspec.n_actions == plain.n_actions and bspec.items == plain.items


def test_the_builder_kinds_are_the_furnaces_the_solid_assemblers_and_the_lab(bspec):
    names = builder_kind_names(bspec)
    gd = bspec.gd
    by_machine = Counter(bspec.kinds[bspec.kind_index[n]].machine for n in names)
    assert by_machine["lab"] == 1 and by_machine["stone-furnace"] == 4 and by_machine["steel-furnace"] == 4 and by_machine["electric-furnace"] == 4
    assert set(by_machine) == {"lab", "stone-furnace", "steel-furnace", "electric-furnace", "assembling-machine-1", "assembling-machine-2"}
    for n in names:  # no fluid anywhere in the recipe, and the machine is a furnace, an assembler or the lab
        k = bspec.kinds[bspec.kind_index[n]]
        cols = np.nonzero((bspec.kind_in[k.index] > 0) | (bspec.kind_out[k.index] > 0))[0]
        assert not any(gd.items[bspec.items[int(i)]].is_fluid for i in cols), n
        assert k.role in ("crafter", "lab") and gd.machines[k.machine].proto_type in ("furnace", "assembling-machine", "lab"), n
    out = {k.name for k in bspec.kinds} - set(names)  # what stays flat: drills, the power plant, oil, chemistry, the silo, the fluid recipes
    assert any(n.startswith("electric-mining-drill") for n in out) and any(n.startswith("chemical-plant") for n in out)
    assert any(n.startswith("rocket-silo") for n in out) and "boiler" in out and "steam-engine" in out
    fluid_asm = [n for n in out if bspec.kinds[bspec.kind_index[n]].machine.startswith("assembling-machine")]
    assert fluid_asm and all(any(gd.items[bspec.items[int(i)]].is_fluid
                                 for i in np.nonzero((bspec.kind_in[bspec.kind_index[n]] > 0) | (bspec.kind_out[bspec.kind_index[n]] > 0))[0]) for n in fluid_asm)


@pytest.fixture(scope="module")
def builders(bspec, plain):
    from factorio_rl.solvers.cells import CellKit
    kit = CellKit.load()
    return {"plain": RealBuilder(plain, kit=kit), "kinds": RealBuilder(bspec, kit=kit),
            "release": RealBuilder(plain, BuilderConfig(release=True), kit=kit)}


def test_what_the_mod_is_sent_is_unchanged_without_the_settings(builders, plain):
    cfg = builders["plain"].cfg_for_lua()
    assert set(cfg) == {"bills"} and "release" not in builders["plain"].settings() and "kinds" not in builders["plain"].settings()
    for k in plain.kinds:  # the spec's bill of every kind, as before
        row = plain.kind_bill[k.index]
        assert cfg["bills"][k.name] == {plain.items[i]: float(row[i]) for i in range(len(row)) if row[i] > 0}
    rel = builders["release"].cfg_for_lua()
    assert rel["release"] is True and rel["bills"] == cfg["bills"] and "kinds" not in rel and builders["release"].settings()["release"] is True


def test_the_builder_kinds_and_their_cell_bills_are_sent(builders, bspec):
    b = builders["kinds"]
    cfg = b.cfg_for_lua()
    assert cfg["kinds"] == builder_kind_names(bspec) and "release" not in cfg and b.settings()["kinds"] == cfg["kinds"]
    bills = b.cell_bills()
    assert set(bills) == set(cfg["kinds"])  # every builder kind has a cell (none is NoCell)
    for name, bill in bills.items():
        assert cfg["bills"][name] == bill and "small-electric-pole" not in bill
        k = bspec.kinds[bspec.kind_index[name]]
        assert bill[k.machine] == 1 and bill.get("inserter", 0) >= 1 and bill.get("wooden-chest", 0) >= 1
    assert bills[FURNACE] == {"inserter": 2.0, "stone-furnace": 1.0, "wooden-chest": 2.0}  # the furnace cell is the spec's bill
    assert bills["lab"] == {"inserter": 1.0, "lab": 1.0, "wooden-chest": 1.0}
    # an assembler's cell carries the machine's full rate: more inserters (and a chest at each) than the spec's one per item
    row = bspec.kind_bill[bspec.kind_index[GEARS]]
    spec_ins = float(row[bspec.item_index["inserter"]])
    assert bills[GEARS]["inserter"] > spec_ins and bills[GEARS]["wooden-chest"] == bills[GEARS]["inserter"]


def test_the_strategist_takes_the_builder_kinds_as_jobs_and_claims_the_cell_bill(bspec, plain, builders):
    agent0 = ScriptedStrategist(plain, ScriptedConfig(job_materials=True))
    assert {plain.kinds[k].name for k in range(plain.n_kinds) if agent0.tb.job_kind[k]} == {f"stone-furnace:{r}" for r in
                                                                                                ("iron-plate", "copper-plate", "steel-plate", "stone-brick")}
    bills = builders["kinds"].cell_bills()
    agent = ScriptedStrategist(bspec, ScriptedConfig(job_materials=True, job_bills=bills))
    jobs = {bspec.kinds[k].name for k in range(bspec.n_kinds) if agent.tb.job_kind[k]}
    assert jobs == set(builder_kind_names(bspec))
    k = bspec.kind_index[GEARS]
    got = {bspec.items[i]: n for i, n in agent._bill_list(k)}
    want = {it: n for it, n in bills[GEARS].items() if it != "assembling-machine-1"}
    assert got == want
    # without the bills (a caller that has no builder) the spec's bill is claimed
    assert {bspec.items[i]: n for i, n in ScriptedStrategist(bspec, ScriptedConfig(job_materials=True))._bill_list(k)} == \
        {bspec.items[i]: float(bspec.kind_bill[k, i]) for i in np.nonzero(bspec.kind_bill[k] > 0)[0] if bspec.items[i] != "assembling-machine-1"}


def test_an_assembler_build_waits_for_its_cell_bill(bspec, builders):
    bills = builders["kinds"].cell_bills()
    n_ins = int(bills[GEARS]["inserter"])
    agent = ScriptedStrategist(bspec, ScriptedConfig(job_materials=True, job_bills=bills))
    sim, raw = state(bspec, agent, None, **rich(bspec, inserter=2.0, **{"wooden-chest": 2.0, "assembling-machine-1": 1.0}))
    got, _ = decide_many(bspec, agent, sim, raw, [GEARS])
    assert got is None or got[0] != "build", got  # the spec's two inserters are not the cell's
    agent = ScriptedStrategist(bspec, ScriptedConfig(job_materials=True, job_bills=bills))
    sim, raw = state(bspec, agent, None, **rich(bspec, inserter=float(n_ins), **{"wooden-chest": float(n_ins), "assembling-machine-1": 1.0}))
    assert decide_many(bspec, agent, sim, raw, [GEARS])[0] == ("build", GEARS)


def test_training_refuses_the_setting(tmp_path):
    from factorio_rl import train_macro
    with pytest.raises(SystemExit, match="real game"):
        train_macro.main(["--backend", "sim", "--logistics", "inserters", "--builder-kinds", "--num-envs", "2", "--device", "cpu", "--total-steps", "8",
                          "--runs-dir", str(tmp_path / "x")])


# ----------------------------------------------------------------------------- step 1 of the parallel work on issue 64 (docs/EXECUTOR.md 15.12)
@pytest.fixture(scope="module")
def jspec_bk():
    return MacroSpec(logistics="inserters", builder_kinds=True, builder_jobs=True)


def _mask_build(spec, kind, **state_kw):
    from factorio_rl.sim.durations import DurationTable
    from factorio_rl.sim.factory_sim import FactorySim, SimConfig
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0, **({"duration_table": DurationTable.load()} if spec.builder_jobs else {}))
    sim.set_state(**state_kw)
    raw = sim.raw()
    return raw, sim.codec


def test_builder_jobs_with_builder_kinds_is_a_spec_of_its_own(jspec_bk, bspec):
    assert jspec_bk.builder_jobs and jspec_bk.builder_kinds and jspec_bk.fingerprint == "aa32dec4d569"
    assert jspec_bk.fingerprint not in (bspec.fingerprint, MacroSpec(logistics="inserters", builder_jobs=True).fingerprint)


def test_under_builder_jobs_a_new_builder_kind_needs_a_steam_engine_and_the_entry_furnaces_do_not(jspec_bk, bspec):
    from factorio_rl.spec import MacroCodec, builder_kind_flags
    walks, entry = builder_kind_flags(jspec_bk)
    assert {jspec_bk.kinds[i].name for i in np.nonzero(entry)[0]} == {f"stone-furnace:{r}" for r in ("iron-plate", "copper-plate", "steel-plate", "stone-brick")}
    assert [jspec_bk.kinds[i].name for i in np.nonzero(walks)[0]] == builder_kind_names(jspec_bk)
    codec = MacroCodec(jspec_bk)
    assert sorted(int(i) for i in codec.builder_new) == sorted(int(i) for i in np.nonzero(walks & ~entry)[0]) and len(codec.builder_new) == 89
    assert len(MacroCodec(bspec).builder_new) == 0 and len(MacroCodec(MacroSpec(logistics="inserters", builder_jobs=True)).builder_new) == 0
    st = rich(jspec_bk, **{"assembling-machine-1": 1.0, "lab": 1.0, "inserter": 20.0, "wooden-chest": 20.0})
    gears, lab, furn = (jspec_bk.build_slice.start + jspec_bk.kind_index[n] for n in (GEARS, "lab", FURNACE))
    raw, codec = _mask_build(jspec_bk, GEARS, **st)
    m = codec.action_mask(raw)[0]
    assert m[gears] and m[lab] and m[furn]
    dark = dict(st, machines={"offshore-pump": 1, "boiler": 1})  # no steam engine
    raw, codec = _mask_build(jspec_bk, GEARS, **dark)
    m = codec.action_mask(raw)[0]
    assert not m[gears] and not m[lab] and m[furn]  # the entry furnaces keep their flat build before power
    for sp in (bspec, MacroSpec(logistics="inserters", builder_jobs=True)):  # without the pair nothing changes
        raw, codec = _mask_build(sp, GEARS, **dark)
        assert codec.action_mask(raw)[0][sp.build_slice.start + sp.kind_index[GEARS]]


def test_under_builder_jobs_a_busy_builder_masks_every_build(jspec_bk):
    st = rich(jspec_bk, **{"assembling-machine-1": 1.0, "inserter": 20.0, "wooden-chest": 20.0})
    raw, codec = _mask_build(jspec_bk, GEARS, **st)
    raw.builder_busy = raw.builder_busy + 5.0
    m = codec.action_mask(raw)[0]
    assert not m[jspec_bk.build_slice].any() and not m[jspec_bk.mine_slice].any() and m[jspec_bk.A_WAIT]


def test_under_builder_jobs_the_mod_is_told_the_codec_owns_the_legality(jspec_bk, builders):
    from factorio_rl.solvers.cells import CellKit
    b = RealBuilder(jspec_bk, BuilderConfig(release=True), kit=CellKit.load())
    cfg = b.cfg_for_lua()
    assert cfg["masked"] is True and cfg["kinds"] == builder_kind_names(jspec_bk) and cfg["release"] is True
    assert "masked" not in builders["kinds"].cfg_for_lua() and "masked" not in builders["plain"].cfg_for_lua()


def test_under_builder_jobs_the_strategist_plays_jobs_and_claims_the_cell_bills(jspec_bk, builders):
    bills = builders["kinds"].cell_bills()
    agent = ScriptedStrategist(jspec_bk, ScriptedConfig(job_materials=True, job_bills=bills))
    assert agent.jobs and agent.real_jobs
    k = jspec_bk.kind_index[GEARS]
    assert {jspec_bk.items[i]: n for i, n in agent._bill_list(k)} == {it: n for it, n in bills[GEARS].items() if it != "assembling-machine-1"}
    # builder_jobs without builder_kinds: the simulator's jobs, as before (no real-game bill claims)
    sim_only = ScriptedStrategist(MacroSpec(logistics="inserters", builder_jobs=True), ScriptedConfig(job_materials=True))
    assert sim_only.jobs and not sim_only.real_jobs


def test_the_real_backend_reports_the_builders_pending_job(jspec_bk):
    import torch

    from factorio_rl.envs.real_backend import RealBackend
    from factorio_rl.spec import PENDING_HOUSEKEEPING, PENDING_NONE
    be = object.__new__(RealBackend)
    be._obs = [{}, {}, {}]
    be._pending = [jspec_bk.build_slice.start + 3, PENDING_HOUSEKEEPING, jspec_bk.build_slice.start + 5]
    be._builder_busy = [4.0, 2.0, 0.0]  # the third builder is free: its last BUILD is no longer pending
    got = be._pending_jobs(torch.device("cpu")).tolist()
    assert got == [jspec_bk.build_slice.start + 3, PENDING_HOUSEKEEPING, PENDING_NONE]


def test_play_py_runs_builder_jobs_in_the_real_game_only_with_builder_kinds(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    play = lambda *argv: subprocess.run([sys.executable, str(root / "scripts" / "play.py"), *argv], capture_output=True, text=True, cwd=tmp_path,
                                         env={**__import__("os").environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
    base = ("--backend", "real", "--policy", "scripted", "--logistics", "inserters", "--instance", "97", "--name", "x")
    r = play(*base, "--builder-jobs")
    assert r.returncode == 2 and "--builder-jobs: the real backend does not run the job settings yet" in r.stderr, r.stderr
    r = play(*base, "--builder-jobs", "--builder-kinds", "--job-materials", "--real-builder", "--bill")
    assert r.returncode == 2 and "--bill: the real backend does not run the job settings yet" in r.stderr, r.stderr
    r = play(*base, "--builder-jobs", "--builder-kinds", "--job-materials", "--real-builder", "--duration-table", "t.json")
    assert r.returncode == 2 and "--duration-table is the simulator's" in r.stderr, r.stderr
    assert not (tmp_path / "runs").exists()
