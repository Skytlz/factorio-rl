"""The mod's measure of the fluid that machines pass on directly (``direct`` / ``direct_unmeasured`` of the evidence, lua_version 4; review of issue 40, fix 3), on hand-made machines in a live game.

Two chemical plants are placed by script with the fluid boxes of one meeting the other's (a sulfuric-acid maker directly north of a battery maker): the mod's ``macro_direct_scan`` (the
same function ``macro_evidence`` uses, over the machines near the given positions; read-only) must report the acid the battery plant could take from its neighbour
(``(products_finished + 1) x 20``); a lone maker reports nothing; a maker with a pipe on its output box reports the fluid as ``direct_unmeasured``.  Run with the game lock held
(``scripts/logi_eval.py`` protocol), instance 21:  ``pytest tests/test_direct_scan_real.py -m factorio -s``."""
from __future__ import annotations

import json

import pytest
import torch

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

CODE = r'''
local s = game.surfaces.nauvis
local out = {}
local function plant(x, y, recipe)
  local e = s.create_entity{name = "chemical-plant", position = {x, y}, force = "player", direction = defines.direction.north}
  e.set_recipe(recipe)
  return e
end
plant(1260.5, 1200.5, "sulfuric-acid")
plant(1260.5, 1203.5, "battery")  -- directly south of the acid maker: its output boxes meet this plant's input boxes
plant(1280.5, 1200.5, "sulfuric-acid")  -- alone
plant(1300.5, 1200.5, "sulfuric-acid")
s.create_entity{name = "pipe", position = {1299.5, 1202.5}, force = "player"}  -- a pipe on the output box
rcon.print("{}")
'''


def test_the_mod_measures_what_joined_machines_could_pass_and_flags_a_pipe():
    spec = MacroSpec()
    be = RealBackend(spec, 1, instance_ids=[21], seed=1234, cfg=RealConfig(reseed=False, record_log=True))
    try:
        be.reset()
        inst = be.instances[0]
        json.loads(inst.lua(CODE, timeout=60))
        joined = inst.call("macro_direct_scan", fresh=True, positions=[[1260.5, 1200.5], [1260.5, 1203.5]])
        alone = inst.call("macro_direct_scan", fresh=True, positions=[[1280.5, 1200.5]])
        piped = inst.call("macro_direct_scan", fresh=True, positions=[[1300.5, 1200.5]])
        assert joined["direct"] == {"sulfuric-acid": 20} and not joined["direct_unmeasured"]  # (0 crafts finished + 1 in progress) x 20 acid per battery
        assert not alone["direct"] and not alone["direct_unmeasured"]
        assert piped["direct_unmeasured"] == ["sulfuric-acid"]
    finally:
        be.close() if hasattr(be, "close") else None

CRAFT = r"""
local s = game.surfaces.nauvis
local function plant(x, y, recipe)
  local e = s.create_entity{name = "chemical-plant", position = {x, y}, force = "player", direction = defines.direction.north}
  e.set_recipe(recipe)
  return e
end
game.forces.player.recipes["sulfuric-acid"].enabled = true  -- (the recipes are not researched in a bare game: the plant would sit at recipe_not_researched)
game.forces.player.recipes["battery"].enabled = true
local eei = s.create_entity{name = "electric-energy-interface", position = {1265, 1203}, force = "player"}
eei.power_production = 20000000 / 60
eei.electric_buffer_size = 20000000
s.create_entity{name = "small-electric-pole", position = {1262.5, 1202.5}, force = "player"}
local acid = plant(1260.5, 1200.5, "sulfuric-acid")
local bat = plant(1260.5, 1203.5, "battery")
acid.insert{name = "sulfur", count = 100}; acid.insert{name = "iron-plate", count = 100}; acid.insert_fluid{name = "water", amount = 5000}
bat.insert{name = "iron-plate", count = 100}; bat.insert{name = "copper-plate", count = 100}
rcon.print("{}")
"""

REBUILD = r"""
local s = game.surfaces.nauvis
local e = s.create_entity{name = "chemical-plant", position = {1260.5, 1203.5}, force = "player", direction = defines.direction.north}
e.set_recipe("battery")
e.insert{name = "iron-plate", count = 100}; e.insert{name = "copper-plate", count = 100}
for _, a in ipairs(s.find_entities_filtered{position = {1260.5, 1200.5}, radius = 1}) do  -- the acid maker is refilled: it has made acid for the first battery maker
  if a.type == "assembling-machine" then a.insert{name = "sulfur", count = 100}; a.insert{name = "iron-plate", count = 100}; a.insert_fluid{name = "water", amount = 5000} end
end
rcon.print("{}")
"""

FINISHED = r"""
local s = game.surfaces.nauvis
local out = {}
for _, e in ipairs(s.find_entities_filtered{position = {1260.5, 1203.5}, radius = 1}) do
  if e.type == "assembling-machine" then out.finished = e.products_finished end
end
rcon.print(helpers.table_to_json(out))
"""


def _until_battery_crafts(be, spec, inst, limit=40):
    for _ in range(limit):
        got = json.loads(inst.lua(FINISHED, timeout=60))
        if got.get("finished", 0) > 0:
            return got["finished"]
        be.step(torch.tensor([spec.A_WAIT_LONG]))
    raise AssertionError("the battery plant never crafted: the test cannot show the measure on machines that work")


def test_the_direct_fluid_of_a_consumer_that_crafts_is_kept_when_it_is_destroyed_and_rebuilt():
    """A joined pair that REALLY crafts (products_finished > 0 is asserted, so the test cannot pass on a pair that never worked): the acid maker feeds the battery maker through their joined boxes.
    The consumer is destroyed (the test op banks what it could have taken, as ``lose_machine`` does for a registered one) and a new one is built in its place: ``direct`` must keep the old
    amount and add the new machine's own, never fall back to the new machine's alone (the evidence's ``direct`` includes the banked amount)."""
    spec = MacroSpec()
    be = RealBackend(spec, 1, instance_ids=[21], seed=1234, cfg=RealConfig(reseed=False, record_log=True, test_ops=True))
    try:
        be.reset()
        inst = be.instances[0]
        json.loads(inst.lua(CRAFT, timeout=60))
        fin0 = _until_battery_crafts(be, spec, inst)
        pos = [[1260.5, 1200.5], [1260.5, 1203.5]]
        d0 = inst.call("macro_direct_scan", positions=pos)
        assert fin0 > 0 and d0["direct"]["sulfuric-acid"] == (fin0 + 1) * 20 and not d0["direct_unmeasured"], (fin0, d0)
        banked = d0["direct"]["sulfuric-acid"]
        assert inst.call("macro_test_lose_consumer", position=[1260.5, 1203.5])["lost"]
        gone = inst.call("macro_direct_scan", positions=pos)
        assert gone["direct"]["sulfuric-acid"] >= banked, gone  # the consumer is gone: what it could have taken stays
        json.loads(inst.lua(REBUILD, timeout=60))
        fin1 = _until_battery_crafts(be, spec, inst)
        d1 = inst.call("macro_direct_scan", positions=pos)
        assert fin1 > 0
        assert d1["direct"]["sulfuric-acid"] >= banked + (fin1 + 1) * 20, (banked, fin1, d1)  # the old amount plus the new machine's own: not the new one's alone
        assert d1["direct"]["sulfuric-acid"] > (fin1 + 1) * 20
        ev = inst.call("macro_evidence")  # the report the audit reads carries the banked amount too (the plants are not in the registry: the kept peaks)
        assert ev["direct"]["sulfuric-acid"] >= banked and ev["lua_version"] == 6
    finally:
        be.close() if hasattr(be, "close") else None


REG = r"""
local S = storage.macro
local k
for i, K in ipairs(S.kinds) do if K.machine == "chemical-plant" then k = i; break end end
local n = 0
for _, e in ipairs(game.surfaces.nauvis.find_entities_filtered{name = "chemical-plant", %s}) do
  local K = S.kinds[k]
  local m = {e = e, k = k, role = "probe", have = {}, moved = 0, every = 1, phase = 0}
  K.recs[#K.recs + 1] = m; S.units[e.unit_number] = m; K.n = K.n + 1; n = n + 1
end
rcon.print(helpers.table_to_json({n = n}))
"""
ALL = "area = {{1258, 1198}, {1263, 1206}}"
AT = "position = {%s, %s}, radius = 1"
DIE = r"""
for _, e in ipairs(game.surfaces.nauvis.find_entities_filtered{name = "chemical-plant", position = {%s, %s}, radius = 1}) do e.die() end
rcon.print("{}")
"""
FIN2 = r"""
local out = {}
for _, e in ipairs(game.surfaces.nauvis.find_entities_filtered{name = "chemical-plant", area = {{1258, 1198}, {1263, 1206}}}) do out[#out + 1] = {y = e.position.y, pf = e.products_finished} end
rcon.print(helpers.table_to_json(out))
"""
REFILL = r"""
for _, a in ipairs(game.surfaces.nauvis.find_entities_filtered{name = "chemical-plant", position = {1260.5, 1200.5}, radius = 1}) do a.insert{name = "sulfur", count = 50}; a.insert_fluid{name = "water", amount = 5000} end
rcon.print("{}")
"""
MAKER = r"""
local s = game.surfaces.nauvis
local e = s.create_entity{name = "chemical-plant", position = {1260.5, 1200.5}, force = "player", direction = defines.direction.north}
e.set_recipe("sulfuric-acid"); e.insert{name = "sulfur", count = 100}; e.insert{name = "iron-plate", count = 100}; e.insert_fluid{name = "water", amount = 5000}
rcon.print("{}")
"""


def test_direct_never_falls_through_the_mods_own_lose_machine_for_a_consumer_and_for_a_maker():
    """The pair is put in the mod's registry (the way ``register_machine`` does it: a record in the kind's list and in ``S.units``), so that ``die()`` on a plant runs the mod's own
    path (on_entity_died -> on_removed -> lose_machine -> note_direct).  The consumer dies, a new one is built, then the MAKER dies and is rebuilt: the evidence's ``direct`` of the acid
    never falls and ends at the sum of the highest values the two consumers had (the reviewer's sequence 220, 220, 220, 440, 220, 640 is now monotone with the same final bound)."""
    spec = MacroSpec()
    be = RealBackend(spec, 1, instance_ids=[21], seed=1234, cfg=RealConfig(reseed=False, record_log=True, test_ops=True))
    seq = []

    def pf(y):
        for r in json.loads(inst.lua(FIN2, timeout=60)):
            if abs(r["y"] - y) < 0.1:
                return r["pf"]
        return None

    def ev():
        d = (inst.call("macro_evidence").get("direct") or {}).get("sulfuric-acid", 0)
        seq.append(d)
        return d

    def wait(n):
        for _ in range(n):
            be.step(torch.tensor([spec.A_WAIT_LONG]))

    try:
        be.reset()
        inst = be.instances[0]
        json.loads(inst.lua(CRAFT, timeout=60))
        wait(6)
        assert json.loads(inst.command("/sc __factorio_rl_bridge__ " + REG % ALL, timeout=60))["n"] == 2
        ev()
        wait(4)
        p1 = pf(1203.5)
        assert p1 and p1 > 0, "the first consumer crafted"
        d1 = ev()
        assert d1 == (p1 + 1) * 20, (d1, p1)
        inst.lua(DIE % ("1260.5", "1203.5"), timeout=60)  # the consumer dies: lose_machine
        wait(1)
        d2 = ev()
        assert d2 >= d1 and d2 == (p1 + 1) * 20, (d2, d1, p1)  # (a consumer lost keeps its peak: the number stays)
        inst.lua(r"""local s = game.surfaces.nauvis
local e = s.create_entity{name = "chemical-plant", position = {1260.5, 1203.5}, force = "player", direction = defines.direction.north}
e.set_recipe("battery"); e.insert{name = "iron-plate", count = 100}; e.insert{name = "copper-plate", count = 100}
for _, a in ipairs(s.find_entities_filtered{name = "chemical-plant", position = {1260.5, 1200.5}, radius = 1}) do a.insert{name = "sulfur", count = 100}; a.insert{name = "iron-plate", count = 100}; a.insert_fluid{name = "water", amount = 5000} end
rcon.print("{}")""", timeout=60)
        inst.command("/sc __factorio_rl_bridge__ " + REG % (AT % ("1260.5", "1203.5")), timeout=60)
        wait(6)
        p2 = pf(1203.5)
        assert p2 and p2 > 0, "the second consumer crafted"
        d3 = ev()
        assert d3 == (p1 + 1) * 20 + (p2 + 1) * 20, (d3, p1, p2)
        inst.lua(REFILL, timeout=60)  # (the maker's input box holds 400 water: ten batteries; it is filled again so that the consumer goes on)
        wait(3)  # the consumer goes on crafting after the last report: its maker dies BEFORE the next one, so only lose_machine can still see the join
        p2b = pf(1203.5)  # the count of the second consumer when its MAKER dies
        assert p2b > p2, (p2, p2b)
        inst.lua(DIE % ("1260.5", "1200.5"), timeout=60)  # the maker dies: lose_machine must keep the consumer's value, which no later scan can see
        wait(1)
        d4 = ev()
        assert d4 >= d3 and d4 >= (p1 + 1) * 20 + (p2b + 1) * 20, (d4, d3, p1, p2b)
        inst.lua(MAKER, timeout=60)  # the maker is rebuilt and registered: the consumer is joined again
        inst.command("/sc __factorio_rl_bridge__ " + REG % (AT % ("1260.5", "1200.5")), timeout=60)
        wait(3)
        p2c = pf(1203.5)
        d5 = ev()
        assert d5 == (p1 + 1) * 20 + (p2c + 1) * 20, (d5, p1, p2c)  # the true bound: the first consumer's peak + the second one's highest value
        assert all(b >= a for a, b in zip(seq, seq[1:])), seq  # never falls
    finally:
        be.close() if hasattr(be, "close") else None


def _lose(kind, how, fluid, amount):
    """A live game: BUILD one machine of ``kind`` (a boiler, an offshore pump, a steam engine), fill its boxes, take it out of the game as ``how`` says, read the evidence."""
    spec = MacroSpec()
    be = RealBackend(spec, 1, instance_ids=[21], seed=1234, cfg=RealConfig(reseed=False, record_log=True, test_ops=True))
    try:
        be.reset()
        inst = be.instances[0]
        be.cheat(0, techs=["electronics", "steam-power", "automation-science-pack"], items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 30, "coal": 300})  # (the macro tests' way to a power plant; the audit refuses such a game, this one is not audited)
        be.do(0, "build", kind)
        assert inst.call("macro_test_lose_fluid_machine", kind=kind, how="peek").get("exists"), "the machine stands"
        before = inst.call("macro_evidence")
        assert before["lua_version"] == 6 and not before["lost_fluid"], before
        assert inst.call("macro_test_lose_fluid_machine", kind=kind, how=how, fluid=fluid, amount=amount)["lost"]
        return inst.call("macro_evidence"), before
    finally:
        be.close() if hasattr(be, "close") else None


@pytest.mark.parametrize("kind,fluid,amount", [("boiler", "water", 150.0), ("offshore-pump", "water", 90.0), ("steam-engine", "steam", 120.0)])
@pytest.mark.parametrize("how", ["die", "remove"])
def test_8a1_the_fluid_of_a_machine_that_dies_or_is_removed_is_counted_as_lost(kind, how, fluid, amount):
    """Eighth review, 8-A1: the fluid inside a machine that biters destroy (``die``: ``lose_machine``) or that a job removes, undoes or picks up (``remove``: ``unregister``) is neither consumed nor
    held, so the mod notes it in ``lost_fluid``.  Boiler, offshore pump and steam engine: the fluid kinds of the game with boxes of their own.  Pipes and tanks are no registered machines:
    their fluid is in no ``held_fluid`` either, so nothing is owed for them."""
    ev, before = _lose(kind, how, fluid, amount)
    assert ev["lost_fluid"].get(fluid, 0.0) >= amount - 0.5, ev["lost_fluid"]
    assert not ev["lost_blind"], ev["lost_blind"]
    assert ev["held_fluid"].get(fluid, 0.0) < before["held_fluid"].get(fluid, 0.0) + amount, "the machine no longer holds it"