"""The simulator's crude-oil wells (``SimConfig(oil_depletion=True)``) must lose yield as the wells of the running game do.

A fresh map gets five wells of known yield, each with a pumpjack powered by an electric energy interface; the oil is taken out every
20 s (at 200 % a pumpjack fills a fifth of its 1000-unit output box in that time), so the pumpjacks never stall.  The simulator
plays the same wells for the same three hours.  The law it implements (docs/SIM.md section 6): every second of work takes
infinite_depletion_amount x min(yield, 1) / normal of yield, down to max(minimum, starting amount x minimum / normal) / normal.
The fifth well starts at 33 % but was 150 % when the game made it (``initial_amount``), so its floor is 30 %, not 20 %.
"""
import json

import pytest
import torch

from factorio_rl.instance import FactorioInstance, map_gen_settings
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

WELLS = [(600000, None), (330000, None), (150000, None), (66000, None), (100000, 450000)]  # (amount, initial_amount)
DRAIN, SNAP, SNAPS = 1200, 108000, 6  # ticks between drains, ticks between snapshots (30 min), snapshots (3 h)

SETUP = """
local req = helpers.json_to_table('%s')
local s = game.surfaces[1]
local n = #req.wells
local x0, x1 = -20, 14 * n + 10
for _, e in pairs(s.find_entities_filtered{area = {{x0, -20}, {x1, 20}}}) do
  if e.type ~= "character" then e.destroy() end
end
local tiles = {}
for x = x0, x1 do for y = -20, 19 do tiles[#tiles + 1] = {name = "grass-1", position = {x, y}} end end
s.set_tiles(tiles)
local f = game.forces.player
local eei = s.create_entity{name = "electric-energy-interface", position = {-8, 4}, force = f}
eei.power_production = 1e6
eei.electric_buffer_size = 1e7
local prev
storage.oilt = {wells = {}, pjs = {}, produced = {}}
local m = storage.oilt
for i, w in ipairs(req.wells) do
  local x = (i - 1) * 14 + 0.5
  local well = s.create_entity{name = "crude-oil", position = {x, 0.5}, amount = w[1]}
  if w[2] then well.initial_amount = w[2] end
  local pj = s.create_entity{name = "pumpjack", position = well.position, force = f}
  local sub = s.create_entity{name = "substation", position = {x - 0.5, 6}, force = f}
  if prev then
    prev.get_wire_connector(defines.wire_connector_id.pole_copper, true).connect_to(
      sub.get_wire_connector(defines.wire_connector_id.pole_copper, true), false)
  end
  prev = sub
  m.wells[i], m.pjs[i], m.produced[i] = well, pj, 0
end
local nets = {}
for i, pj in ipairs(m.pjs) do nets[i] = pj.electric_network_id or -1 end
rcon.print(helpers.table_to_json({eei = eei.electric_network_id, nets = nets, mprod = f.mining_drill_productivity_bonus}))
"""

DRAIN_LUA = """
local m = storage.oilt
for i, pj in pairs(m.pjs) do
  local r = pj.remove_fluid(1, 1e9)
  if r then m.produced[i] = m.produced[i] + r.amount end
end
"""

SNAPSHOT = """
local m = storage.oilt
local out = {tick = game.tick, amount = {}, produced = {}, status = {}}
for i, w in pairs(m.wells) do out.amount[i] = w.amount; out.produced[i] = m.produced[i]; out.status[i] = m.pjs[i].status end
rcon.print(helpers.table_to_json(out))
"""


@pytest.fixture(scope="module")
def game_wells():
    with FactorioInstance(instance_id=95, mods=()) as inst:
        inst.start(inst.create_map("oilwells", seed=1234, map_gen_settings=map_gen_settings()))
        setup = json.loads(inst.lua(SETUP % json.dumps({"wells": [list(w) for w in WELLS]})))
        working = int(inst.lua("rcon.print(defines.entity_status.working)"))
        snaps = [json.loads(inst.lua(SNAPSHOT))]
        for _ in range(SNAPS):
            for _ in range(SNAP // DRAIN):
                inst.run_ticks(DRAIN)
                inst.lua(DRAIN_LUA)
            snaps.append(json.loads(inst.lua(SNAPSHOT)))
    return setup, working, snaps


def test_the_simulated_wells_lose_yield_as_the_game_wells_do(game_wells):
    setup, working, snaps = game_wells
    assert setup["mprod"] == 0 and all(n == setup["eei"] for n in setup["nets"])  # every pumpjack powered, no mining productivity
    assert all(s == working for s in snaps[-1]["status"])  # none stalled: they worked the whole time

    spec = MacroSpec()
    res = spec.gd.resources["crude-oil"]
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(oil_depletion=True), seed=0)
    sim.set_state(techs=list(spec.techs), wells=[a / res.normal for a, _ in WELLS],
                  machines={"pumpjack:crude-oil": len(WELLS), "boiler": 4, "steam-engine": 8, "offshore-pump": 1})
    for i, (_, initial) in enumerate(WELLS):  # a well the game made larger than it is now keeps the floor of its starting amount
        if initial is not None:
            sim.well_floor[0, i] = max(res.minimum, initial * res.minimum / res.normal) / res.normal
    wait = torch.tensor([spec.encode_action("wait_long")])
    steps = SNAP // int(spec.action_durations[spec.encode_action("wait_long")])
    t0 = snaps[0]["tick"]
    for snap in snaps[1:]:
        for _ in range(steps):
            sim.set_state(stock={"crude-oil": 0.0, "coal": 1e4})
            sim.step(wait)
        assert float(sim.raw().t[0]) * 60 == pytest.approx(snap["tick"] - t0, abs=DRAIN)  # the same game time
        game = [a / res.normal for a in snap["amount"]]
        assert sim.well_y[0, :len(WELLS)].tolist() == pytest.approx(game, abs=5e-3), f"after {(snap['tick'] - t0) / 216000:.1f} h"
    # the floors: 20 % for the well that started at 22 %, 30 % for the one the game made at 150 %
    assert [snaps[-1]["amount"][i] / res.normal for i in (3, 4)] == pytest.approx([0.2, 0.3])
    assert sim.well_y[0, 3:5].tolist() == pytest.approx([0.2, 0.3])
    # and the oil: what the game's pumpjacks gave is what the simulated ones gave
    produced = float(sim.produced[0, spec.item_index["crude-oil"]])
    assert produced == pytest.approx(sum(snaps[-1]["produced"]), rel=0.01)
