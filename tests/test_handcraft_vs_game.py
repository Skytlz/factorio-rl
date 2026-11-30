"""MacroCodec's hand-crafting planner must agree with the real game's crafting queue.

For random inventories and every hand recipe we compare the planner's prediction
(feasible?, what leaves the inventory when the craft is queued, what is in it when the queue
has run dry, how long that takes) with what ``LuaControl.begin_crafting`` really does on a
character in Factorio.  This pins the one piece of game logic that the simulator shares with
the real game through ``spec.py`` rather than through the engine.
"""
import json

import pytest
import torch

from factorio_rl.instance import FactorioInstance, map_gen_settings
from factorio_rl.spec import MacroCodec, MacroSpec

pytestmark = pytest.mark.factorio

SETUP = r"""
local s = game.surfaces.nauvis
local f = game.forces.player
f.research_all_technologies()
f.character_inventory_slots_bonus = 500
storage.hc = storage.hc or {}
"""

# one batch: [{recipe=..., stock={name=count}}...] -> per trial: started, inventory right after queueing
QUEUE = r"""
local trials = helpers.json_to_table('%s')
local s = game.surfaces.nauvis
local f = game.forces.player
for _, c in pairs(storage.hc) do if c.valid then c.destroy() end end
storage.hc = {}
local out = {}
for i, t in ipairs(trials) do
  local pos = s.find_non_colliding_position("character", {(i %% 10) * 3, 20 + math.floor(i / 10) * 3}, 30, 0.5)
  local c = s.create_entity{name = "character", position = pos, force = f}
  storage.hc[i] = c
  local inv = c.get_main_inventory()
  for name, count in pairs(t.stock) do if count > 0 then inv.insert{name = name, count = count} end end
  local craftable = c.get_craftable_count(t.recipe)
  local started = c.begin_crafting{recipe = t.recipe, count = 1}
  local after = {}
  for _, st in pairs(inv.get_contents()) do after[st.name] = (after[st.name] or 0) + st.count end
  out[i] = {started = started, craftable = craftable, after = after}
end
rcon.print(helpers.table_to_json(out))
"""

POLL = r"""
local out = {}
for i, c in ipairs(storage.hc) do
  local inv = {}
  for _, st in pairs(c.get_main_inventory().get_contents()) do inv[st.name] = (inv[st.name] or 0) + st.count end
  out[i] = {q = c.crafting_queue_size, inv = inv}
end
rcon.print(helpers.table_to_json(out))
"""


@pytest.fixture(scope="module")
def inst():
    with FactorioInstance(instance_id=91, mods=()) as i:
        save = i.create_map("handcraft", seed=77, map_gen_settings=map_gen_settings())
        i.start(save)
        i.lua(SETUP)
        yield i


def _as_vec(spec, d):
    v = torch.zeros(spec.n_items)
    for name, c in (d or {}).items():
        if name in spec.item_index:
            v[spec.item_index[name]] = c
    return v


def test_planner_matches_the_games_crafting_queue(inst):
    spec = MacroSpec()
    codec = MacroCodec(spec)
    g = torch.Generator().manual_seed(1)
    all_tech = torch.ones(1, spec.n_techs, dtype=torch.bool)
    solid = [i for i, n in enumerate(spec.items) if not spec.is_fluid[i]]
    hand_items = sorted({i for lv in spec.hand_levels for i in lv.tolist()} & set(solid))
    n_feasible = n_infeasible = 0
    worst_dt = 0.0
    for batch in range(6):
        trials, preds = [], []
        for hi, recipe in enumerate(spec.hand):
            stock = torch.zeros(spec.n_items)
            # a random, deliberately tight inventory of the items hand crafting can touch
            scale = [3, 12, 40][int(torch.randint(0, 3, (1,), generator=g))]
            for i in hand_items:
                if torch.rand(1, generator=g) < 0.6:
                    stock[i] = int(torch.randint(0, scale + 1, (1,), generator=g))
            ok, consume, gain, seconds = codec.craft_execute(stock[None], all_tech, torch.tensor([hi]))
            trials.append({"recipe": recipe, "stock": {spec.items[i]: int(stock[i]) for i in solid if stock[i] > 0}})
            preds.append((stock, bool(ok), consume[0], gain[0], float(seconds)))
        res = json.loads(inst.lua(QUEUE % json.dumps(trials)))
        for t, (stock, ok, consume, gain, seconds), r in zip(trials, preds, res):
            assert (r["started"] == 1) == ok, (t, r["started"], ok)
            assert (r["craftable"] >= 1) == ok, (t, r["craftable"], ok)
            if ok:
                n_feasible += 1
                assert torch.allclose(_as_vec(spec, r["after"]), stock - consume), (
                    t, "queued", {n: (float(a), float(b)) for n, a, b in zip(spec.items, _as_vec(spec, r["after"]), stock - consume) if a != b})
            else:
                n_infeasible += 1
        # run the queues dry in 0.1 s slices and note when each character finishes
        horizon = max((p[4] for p in preds if p[1]), default=0.0)
        finished_at: dict[int, float] = {}
        ticks = 0
        final = None
        while ticks <= int(horizon * 60) + 30:
            inst.run_ticks(6)
            ticks += 6
            final = json.loads(inst.lua(POLL))
            for i, r in enumerate(final):
                if r["q"] == 0 and i not in finished_at:
                    finished_at[i] = ticks / 60.0
        for i, (t, (stock, ok, consume, gain, seconds), r) in enumerate(zip(trials, preds, final)):
            if not ok:
                continue
            assert r["q"] == 0, (t, "still crafting after the predicted time")
            assert torch.allclose(_as_vec(spec, r["inv"]), stock - consume + gain), (
                t, "final", {n: (float(a), float(b)) for n, a, b in zip(spec.items, _as_vec(spec, r["inv"]), stock - consume + gain) if a != b})
            dt = finished_at[i] - seconds
            worst_dt = max(worst_dt, abs(dt))
            assert -0.11 <= dt <= 0.35, (t, "predicted", seconds, "actual", finished_at[i])
    print(f"\nhand-craft planner vs game: {n_feasible} feasible + {n_infeasible} infeasible trials agree; worst timing error {worst_dt:.2f}s")
    assert n_feasible > 30 and n_infeasible > 30
