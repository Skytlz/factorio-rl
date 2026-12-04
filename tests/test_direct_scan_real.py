"""The mod's measure of the fluid that machines pass on directly (``direct`` / ``direct_unmeasured`` of the evidence, lua_version 4; review of issue 40, fix 3), on hand-made machines in a live game.

Two chemical plants are placed by script with the fluid boxes of one meeting the other's (a sulfuric-acid maker directly north of a battery maker): the mod's ``macro_direct_scan`` (the
same function ``macro_evidence`` uses, over the machines near the given positions; read-only) must report the acid the battery plant could take from its neighbour
(``(products_finished + 1) x 20``); a lone maker reports nothing; a maker with a pipe on its output box reports the fluid as ``direct_unmeasured``.  Run with the game lock held
(``scripts/logi_eval.py`` protocol), instance 30 or 31:  ``pytest tests/test_direct_scan_real.py -m factorio -s``."""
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
    be = RealBackend(spec, 1, instance_ids=[30], seed=1234, cfg=RealConfig(reseed=False, record_log=True))
    try:
        be.reset()
        inst = be.instances[0]
        json.loads(inst.lua(CODE, timeout=60))
        joined = inst.call("macro_direct_scan", positions=[[1260.5, 1200.5], [1260.5, 1203.5]])
        alone = inst.call("macro_direct_scan", positions=[[1280.5, 1200.5]])
        piped = inst.call("macro_direct_scan", positions=[[1300.5, 1200.5]])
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
    be = RealBackend(spec, 1, instance_ids=[30], seed=1234, cfg=RealConfig(reseed=False, record_log=True, test_ops=True))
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
        ev = inst.call("macro_evidence")  # the report the audit reads carries the banked amount too (the plants are not in the registry: banked only)
        assert ev["direct"]["sulfuric-acid"] >= banked and ev["lua_version"] == 4
    finally:
        be.close() if hasattr(be, "close") else None
