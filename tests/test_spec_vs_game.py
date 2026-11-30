"""The numeric tables of MacroSpec must equal what the *running* game reports.

MacroSpec is built from the data-stage dump (``factorio --dump-data``).  Here the same
quantities are read back from the runtime prototypes (``prototypes.recipe``, ``.entity``,
``.technology``, ``.item``) of a live server and compared kind by kind.
"""
import json

import numpy as np
import pytest

from factorio_rl.instance import FactorioInstance, map_gen_settings
from factorio_rl.spec import MINE_TARGETS, START_ITEMS, MacroSpec

pytestmark = pytest.mark.factorio

DUMP = r"""
local req = helpers.json_to_table('%s')
local out = {recipes = {}, machines = {}, techs = {}, items = {}, resources = {}}
local function amount(p)
  local a = p.amount or ((p.amount_min + p.amount_max) / 2)
  return (a + (p.extra_count_fraction or 0)) * (p.probability or 1)
end
for _, name in ipairs(req.recipes) do
  local r = prototypes.recipe[name]
  local ing, prod = {}, {}
  for _, i in ipairs(r.ingredients) do ing[i.name] = (ing[i.name] or 0) + i.amount end
  for _, p in ipairs(r.products) do prod[p.name] = (prod[p.name] or 0) + amount(p) end
  out.recipes[name] = {energy = r.energy, ingredients = ing, products = prod, enabled = r.enabled, categories = r.categories}
end
for _, name in ipairs(req.machines) do
  local e = prototypes.entity[name]
  local m = {type = e.type}
  local t = e.type
  if t == "assembling-machine" or t == "furnace" or t == "rocket-silo" then
    m.crafting_speed = e.get_crafting_speed()
    m.categories = e.crafting_categories
  end
  if t == "mining-drill" then m.mining_speed = e.mining_speed; m.resource_categories = e.resource_categories end
  if t == "lab" then m.researching_speed = e.get_researching_speed(); m.lab_inputs = e.lab_inputs end
  if t == "generator" then m.max_power_w = e.get_max_power_output() * 60 end
  if t == "offshore-pump" then m.pumping_per_s = e.get_pumping_speed() * 60 end
  if t == "rocket-silo" then m.rocket_parts_required = e.rocket_parts_required; m.fixed_recipe = e.fixed_recipe and e.fixed_recipe.name end
  m.max_energy_usage_w = e.get_max_energy_usage() * 60
  local es = e.electric_energy_source_prototype
  if es then m.electric = true; m.drain_w = es.drain * 60 end
  if e.burner_prototype then m.burner = true; m.burner_effectivity = e.burner_prototype.effectivity end
  out.machines[name] = m
end
for _, name in ipairs(req.techs) do
  local t = prototypes.technology[name]
  local pre, ing, unlock, lab = {}, {}, {}, 0
  for p in pairs(t.prerequisites) do pre[#pre + 1] = p end
  for _, i in ipairs(t.research_unit_ingredients) do ing[i.name] = i.amount end
  for _, e in ipairs(t.effects) do
    if e.type == "unlock-recipe" then unlock[#unlock + 1] = e.recipe end
    if e.type == "laboratory-speed" then lab = lab + e.modifier end
  end
  out.techs[name] = {count = t.research_unit_count, time = t.research_unit_energy / 60, prerequisites = pre, ingredients = ing,
                     unlocks = unlock, trigger = t.research_trigger, lab_speed = lab}
end
for _, name in ipairs(req.items) do
  local i = prototypes.item[name]
  out.items[name] = {fuel_value = i.fuel_value, stack_size = i.stack_size, place_result = i.place_result and i.place_result.name}
end
for _, name in ipairs(req.resources) do
  local e = prototypes.entity[name]
  local mp = e.mineable_properties
  local prod = {}
  for _, p in ipairs(mp.products or {}) do prod[p.name] = amount(p) end
  out.resources[name] = {mining_time = mp.mining_time, products = prod, infinite = e.infinite_resource,
                         normal = e.normal_resource_amount}
end
local ch = prototypes.entity["character"]
out.character = {mining_speed = ch.mining_speed, running_speed = ch.running_speed}
out.created_items = remote.call("freeplay", "get_created_items")
rcon.print(helpers.table_to_json(out))
"""


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def game(spec):
    req = {
        "recipes": sorted({k.recipe for k in spec.kinds if k.recipe} | set(spec.hand)),
        "machines": sorted({k.machine for k in spec.kinds}),
        "techs": list(spec.techs),
        "items": [n for i, n in enumerate(spec.items) if not spec.is_fluid[i]],
        "resources": ["iron-ore", "copper-ore", "coal", "stone", "crude-oil"],
    }
    with FactorioInstance(instance_id=92, mods=()) as inst:
        inst.start(inst.create_map("specdump", seed=5, map_gen_settings=map_gen_settings()))
        return json.loads(inst.lua(DUMP % json.dumps(req)))


def sparse(spec, row):
    return {spec.items[i]: float(row[i]) for i in np.nonzero(row)[0]}


def test_kind_tables(spec, game):
    assert len(spec.kinds) > 100
    for k in spec.kinds:
        m = game["machines"][k.machine]
        i = k.index
        if k.role in ("crafter", "silo"):
            r = game["recipes"][k.recipe]
            assert spec.kind_rate[i] == pytest.approx(m["crafting_speed"] / r["energy"], rel=1e-6), k.name
            assert sparse(spec, spec.kind_in[i]) == pytest.approx(r["ingredients"]), k.name
            expected_out = {n: a for n, a in r["products"].items() if n != "rocket-part"}
            assert sparse(spec, spec.kind_out[i]) == pytest.approx(expected_out), k.name
            assert set(r["categories"]) & set(m["categories"]), k.name  # the machine really can run it
            assert spec.kind_enabled0[i] == r["enabled"], k.name
        elif k.role in ("miner", "pumpjack"):
            res = game["resources"][k.resource]
            assert spec.kind_rate[i] == pytest.approx(m["mining_speed"] / res["mining_time"]), k.name
            assert sparse(spec, spec.kind_out[i]) == pytest.approx(res["products"]), k.name
        elif k.role == "offshore":
            assert spec.kind_out[i, spec.item_index["water"]] == pytest.approx(m["pumping_per_s"]), k.name
        # energy
        if m.get("electric") and k.role != "generator":
            # the silo's get_max_energy_usage() is its launch-sequence peak (active_energy_usage,
            # 3.99 MW); while crafting rocket parts it draws its crafting energy_usage (250 kW)
            usage = 250e3 if k.role == "silo" else m["max_energy_usage_w"]
            assert spec.kind_is_electric[i] and spec.kind_elec_w[i] == pytest.approx(usage, rel=1e-4), k.name
            assert spec.kind_drain_w[i] == pytest.approx(m["drain_w"], rel=1e-3), k.name
        elif m.get("burner") and k.role != "boiler":
            assert spec.kind_fuel_w[i] == pytest.approx(m["max_energy_usage_w"], rel=1e-4), k.name
            assert m["burner_effectivity"] == pytest.approx(1.0), k.name
        else:
            assert not spec.kind_is_electric[i] or k.role == "generator", k.name
    boiler = game["machines"]["boiler"]
    assert spec.boiler_w[0] == pytest.approx(boiler["max_energy_usage_w"], rel=1e-4)
    assert spec.generator_w[0] == pytest.approx(game["machines"]["steam-engine"]["max_power_w"], rel=1e-4)
    assert spec.lab_speed[0] == pytest.approx(game["machines"]["lab"]["researching_speed"])
    assert set(spec.science_packs) <= set(game["machines"]["lab"]["lab_inputs"])
    silo = game["machines"]["rocket-silo"]
    assert spec.rocket_parts_required == silo["rocket_parts_required"] and silo["fixed_recipe"] == "rocket-part"


def test_hand_recipes(spec, game):
    for hi, name in enumerate(spec.hand):
        r = game["recipes"][name]
        assert sparse(spec, spec.hand_in[hi]) == pytest.approx(r["ingredients"]), name
        assert sparse(spec, spec.hand_out[hi]) == pytest.approx(r["products"]), name
        assert spec.hand_time[hi] == pytest.approx(r["energy"]), name
        assert spec.hand_enabled0[hi] == r["enabled"], name
        assert "crafting" in r["categories"], name


def test_technologies(spec, game):
    for ti, name in enumerate(spec.techs):
        t = game["techs"][name]
        trig = t.get("trigger")
        if trig:
            assert spec.tech_trigger_item[ti] >= 0 and spec.tech_cost[ti] == 0, name
            item = trig.get("item")
            if isinstance(item, dict):
                item = item.get("name")
            if trig["type"] == "craft-item":
                assert spec.items[spec.tech_trigger_item[ti]] == item, (name, trig)
                assert spec.tech_trigger_count[ti] == pytest.approx(trig.get("count", 1)), (name, trig)
            else:
                assert trig["type"] == "mine-entity" and spec.items[spec.tech_trigger_item[ti]] == "crude-oil", (name, trig)
        else:
            assert spec.tech_trigger_item[ti] == -1, name
            assert spec.tech_cost[ti] == t["count"] and spec.tech_time[ti] == pytest.approx(t["time"]), name
            assert sparse(spec, spec.tech_packs[ti]) == pytest.approx(t["ingredients"]), name
        assert {spec.techs[p] for p in np.nonzero(spec.tech_prereq[ti])[0]} == set(t["prerequisites"]), name
        assert spec.tech_lab_speed[ti] == pytest.approx(t["lab_speed"]), name
        # unlock matrices agree with the game's unlock-recipe effects
        for k in spec.kinds:
            if k.recipe:
                assert bool(spec.kind_unlock[ti, k.index]) == (k.recipe in t["unlocks"]), (name, k.name)
        for hi, h in enumerate(spec.hand):
            assert bool(spec.hand_unlock[ti, hi]) == (h in t["unlocks"]), (name, h)


def test_items_fuel_mining_and_start(spec, game):
    for i, name in enumerate(spec.items):
        if spec.is_fluid[i]:
            continue
        assert spec.fuel_value[i] == pytest.approx(game["items"][name]["fuel_value"]), name
    for k in spec.kinds:
        assert game["items"][k.machine]["place_result"] == k.machine, k.name
    ms = game["character"]["mining_speed"]
    for j, target in enumerate(MINE_TARGETS):
        if target != "wood":
            mt = game["resources"][target]["mining_time"]
            assert spec.mine_yield[j] == np.floor(10 * ms / mt), target
    assert game["resources"]["crude-oil"]["infinite"] is True
    for name, count in START_ITEMS.items():
        assert game["created_items"][name] == count, name
    assert set(game["created_items"]) - set(START_ITEMS) == {"pistol", "firearm-magazine"}
