"""Measure how crude-oil wells lose yield in the running game, and play the same wells in the simulator (``SimConfig(oil_depletion=True)``).

    .venv/bin/python scripts/oil_wells_measure.py                      # ten wells of 20 - 200 %, 16 game hours (about 30 s)
    .venv/bin/python scripts/oil_wells_measure.py --hours 3 --wells 600000 100000:450000

A fresh map gets one well per ``--wells`` entry (``amount`` or ``amount:initial_amount``; 300 000 = 100 %), each with a pumpjack powered
by an electric energy interface.  The oil is taken out every 20 s, so the pumpjacks never stall.  Every ``--snap-minutes`` the amounts
and the oil pumped are recorded, and the simulator plays the same wells for the same time.  Prints the largest difference per snapshot
and writes both series to ``--out``.  docs/SIM.md section 6 states the law; ``tests/test_oil_vs_game.py`` runs a short version in CI.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DRAIN = 1200  # ticks between drains: at 200 % a pumpjack makes 400 in that time, two fifths of its 1000-unit output box
WELLS = ["600000", "450000", "360000", "300000", "270000", "210000", "150000", "90000", "66000", "60000"]  # 200 % ... 20 %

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
storage.oilm = {wells = {}, pjs = {}, produced = {}}
local m = storage.oilm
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
rcon.print(helpers.table_to_json({eei = eei.electric_network_id, nets = nets, mprod = f.mining_drill_productivity_bonus,
                                  working = defines.entity_status.working}))
"""

DRAIN_LUA = """
local m = storage.oilm
for i, pj in pairs(m.pjs) do
  local r = pj.remove_fluid(1, 1e9)
  if r then m.produced[i] = m.produced[i] + r.amount end
end
"""

SNAPSHOT = """
local m = storage.oilm
local out = {tick = game.tick, amount = {}, produced = {}, status = {}}
for i, w in pairs(m.wells) do out.amount[i] = w.amount; out.produced[i] = m.produced[i]; out.status[i] = m.pjs[i].status end
rcon.print(helpers.table_to_json(out))
"""


def parse_wells(specs: list[str]) -> list[tuple[int, int | None]]:
    """``["600000", "100000:450000"]`` -> [(amount, initial_amount or None)]."""
    out = []
    for w in specs:
        a, _, b = str(w).partition(":")
        out.append((int(float(a)), int(float(b)) if b else None))
    return out


def measure_game(wells: list[tuple[int, int | None]], snaps: int, snap_ticks: int, instance_id: int = 97) -> dict:
    """Play the wells in a fresh game: {"setup": ..., "snaps": [{"tick", "amount", "produced", "status"}, ...]} (snapshot 0 at the start)."""
    from factorio_rl.instance import FactorioInstance, map_gen_settings

    if snap_ticks % DRAIN:
        raise ValueError(f"a snapshot interval must be a multiple of {DRAIN} ticks")
    with FactorioInstance(instance_id=instance_id, mods=()) as inst:
        inst.start(inst.create_map("oilwells", seed=1234, map_gen_settings=map_gen_settings()))
        setup = json.loads(inst.lua(SETUP % json.dumps({"wells": [list(w) for w in wells]})))
        out = [json.loads(inst.lua(SNAPSHOT))]
        for _ in range(snaps):
            for _ in range(snap_ticks // DRAIN):
                inst.run_ticks(DRAIN)
                inst.lua(DRAIN_LUA)
            out.append(json.loads(inst.lua(SNAPSHOT)))
    return {"setup": setup, "snaps": out}


def simulate(wells: list[tuple[int, int | None]], snaps: int, snap_ticks: int) -> dict:
    """The same wells in FactorySim with oil_depletion, every pumpjack powered and the oil taken out before every step:
    {"yield": [[per well] per snapshot], "produced": [crude oil pumped so far per snapshot], "t": [seconds]}."""
    import torch

    from factorio_rl.sim import FactorySim, SimConfig
    from factorio_rl.spec import MacroSpec

    spec = MacroSpec()
    res = spec.gd.resources["crude-oil"]
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(oil_depletion=True, oil_wells=(len(wells), max(24, len(wells)))), seed=0)
    sim.set_state(techs=list(spec.techs), wells=[a / res.normal for a, _ in wells],
                  machines={"pumpjack:crude-oil": len(wells), "boiler": 4, "steam-engine": 8, "offshore-pump": 1})
    for i, (_, initial) in enumerate(wells):  # a well the game made larger than it is now keeps the floor of its starting amount
        if initial is not None:
            sim.well_floor[0, i] = max(res.minimum, initial * res.minimum / res.normal) / res.normal
    wait = spec.encode_action("wait_long")
    steps, rest = divmod(snap_ticks, int(spec.action_durations[wait]))
    if rest:
        raise ValueError("a snapshot interval must be a multiple of WAIT_LONG")
    a = torch.tensor([wait])
    crude = spec.item_index["crude-oil"]
    out = {"yield": [sim.well_y[0, :len(wells)].tolist()], "produced": [0.0], "t": [0.0]}
    for _ in range(snaps):
        for _ in range(steps):
            sim.set_state(stock={"crude-oil": 0.0, "coal": 1e4})
            sim.step(a)
        out["yield"].append(sim.well_y[0, :len(wells)].tolist())
        out["produced"].append(float(sim.produced[0, crude]))
        out["t"].append(float(sim.raw().t[0]))
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--wells", nargs="+", default=WELLS, help="amount or amount:initial_amount per well (300000 = 100 %%)")
    ap.add_argument("--hours", type=float, default=16.0)
    ap.add_argument("--snap-minutes", type=int, default=10)
    ap.add_argument("--instance-id", type=int, default=97)
    ap.add_argument("--out", default=str(ROOT / "runs" / "oil_wells_measure.json"))
    a = ap.parse_args(argv)
    from factorio_rl.gamedata.model import GameData

    normal = GameData.load().resources["crude-oil"].normal
    wells = parse_wells(a.wells)
    snap_ticks = a.snap_minutes * 3600
    snaps = int(round(a.hours * 60 / a.snap_minutes))
    t0 = time.time()
    game = measure_game(wells, snaps, snap_ticks, a.instance_id)
    sim = simulate(wells, snaps, snap_ticks)
    worst = 0.0
    for k, s in enumerate(game["snaps"]):
        g = [x / normal for x in s["amount"]]
        err = max(abs(x - y) for x, y in zip(g, sim["yield"][k]))
        worst = max(worst, err)
        if k % max(1, 60 // a.snap_minutes) == 0:
            print(f"{(s['tick'] - game['snaps'][0]['tick']) / 216000:5.2f} h  game " + " ".join(f"{x:.3f}" for x in g)
                  + f"  largest difference to the simulator {err:.4f}", flush=True)
    pumped = sum(game["snaps"][-1]["produced"])
    print(f"largest difference {worst:.4f} yield; oil pumped: game {pumped:.0f}, simulator {sim['produced'][-1]:.0f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    result = {"wells": wells, "hours": a.hours, "snap_minutes": a.snap_minutes, "normal": normal, "game": game, "sim": sim,
              "worst_yield_difference": worst}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result))
    print(f"wrote {a.out}")
    return result


if __name__ == "__main__":
    main()
