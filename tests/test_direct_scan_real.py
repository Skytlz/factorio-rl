"""The mod's measure of the fluid that machines pass on directly (``direct`` / ``direct_unmeasured`` of the evidence, lua_version 4; review of issue 40, fix 3), on hand-made machines in a live game.

Two chemical plants are placed by script with the fluid boxes of one meeting the other's (a sulfuric-acid maker directly north of a battery maker): the mod's ``macro_direct_scan`` (the
same function ``macro_evidence`` uses, over the machines near the given positions; read-only) must report the acid the battery plant could take from its neighbour
(``(products_finished + 1) x 20``); a lone maker reports nothing; a maker with a pipe on its output box reports the fluid as ``direct_unmeasured``.  Run with the game lock held
(``scripts/logi_eval.py`` protocol), instance 30 or 31:  ``pytest tests/test_direct_scan_real.py -m factorio -s``."""
from __future__ import annotations

import json

import pytest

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
