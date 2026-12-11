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
