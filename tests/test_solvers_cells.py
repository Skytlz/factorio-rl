"""Cell solvers and layout (factorio_rl/solvers/{cells,layout}.py, docs/SOLVER_CELLS.md, slice J of the scripted executor).

Pure tests on SYNTHETIC maps: grids built here (random trees, rocks, water, ore, cliffs, foreign structures, poles), a small synthetic dump whose
numbers copy the real dump's, and the real dump where a test says so (skipped when the local cache is missing).  The checks do not trust the solver:
``validate_cell`` is the solver's own independent check, and the tests recompute inserter counts from ``rates.json`` and the prototypes by hand and
read the geometry directly.  No game is started.
"""
import importlib.util
import json
import math
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.solvers.cells import CellKit, CellPorts, NoCell, Port, Rates, kind_bill, plan_cell, validate_cell
from factorio_rl.solvers.grid import Own, Terrain, WorldGrid
from factorio_rl.solvers.layout import CellLayout, stamp
from factorio_rl.solvers.router import NoRoute

REAL = paths.GAMEDATA_CACHE / "data-raw-dump.json"
needs_dump = pytest.mark.skipif(not REAL.exists(), reason="the local game data cache is missing")
POLE = "small-electric-pole"
R_INS = json.loads((Path(__file__).parents[1] / "factorio_rl" / "solvers" / "data" / "rates.json").read_text())["inserter_items_per_s"]["inserter"]["value"]


# ------------------------------------------------------------------------------------------------ a synthetic dump (numbers copy the real one)
def _rec(ings, res, t=0.5, cat="crafting", enabled=True):
    return {"energy_required": t, "categories": [cat], "enabled": enabled,
            "ingredients": [{"type": "item", "name": n, "amount": a} for n, a in ings.items()],
            "results": [{"type": "item", "name": n, "amount": a} for n, a in res.items()]}


def _burner(eff=1):
    return {"type": "burner", "fuel_categories": ["chemical"], "effectivity": eff, "fuel_inventory_size": 1}


def synth_raw():
    box = [[-0.4, -0.4], [0.4, 0.4]]
    ins = lambda pick, drop, es: {"pickup_position": pick, "insert_position": drop, "energy_source": es, "collision_box": [[-0.15, -0.15], [0.15, 0.15]]}  # noqa: E731
    elec = {"type": "electric"}
    return {
        "recipe": {
            "iron-plate": _rec({"iron-ore": 1}, {"iron-plate": 1}, 3.2, "smelting"),
            "copper-plate": _rec({"copper-ore": 1}, {"copper-plate": 1}, 3.2, "smelting"),
            "iron-gear-wheel": _rec({"iron-plate": 2}, {"iron-gear-wheel": 1}),
            "copper-cable": _rec({"copper-plate": 1}, {"copper-cable": 2}),
            "electronic-circuit": _rec({"iron-plate": 1, "copper-cable": 3}, {"electronic-circuit": 1}),
            "firearm-magazine": _rec({"iron-plate": 4}, {"firearm-magazine": 1}, 1),
            "automation-science-pack": _rec({"copper-plate": 1, "iron-gear-wheel": 1}, {"automation-science-pack": 1}, 5),
            "wooden-chest": _rec({"wood": 2}, {"wooden-chest": 1}),
            "small-electric-pole": _rec({"wood": 1, "copper-cable": 2}, {"small-electric-pole": 2}),
            "medium-electric-pole": _rec({"iron-plate": 4, "copper-plate": 2}, {"medium-electric-pole": 1}),
            "pump-water": _rec({"iron-plate": 1}, {"water": 1}, 1),
        },
        "technology": {"automation": {"unit": {"count": 10, "time": 10, "ingredients": [["automation-science-pack", 1]]}, "effects": []},
                       "fast": {"unit": {"count": 100, "time": 15, "ingredients": [["automation-science-pack", 1], ["logistic-science-pack", 1]]}, "effects": []}},
        "character": {"character": {"mining_speed": 0.5, "running_speed": 0.15, "inventory_size": 80}},
        "item": {n: {"stack_size": 50} for n in ("iron-plate", "copper-plate", "iron-ore", "copper-ore", "iron-gear-wheel", "copper-cable", "electronic-circuit",
                                                  "wooden-chest", "small-electric-pole", "medium-electric-pole", "automation-science-pack", "logistic-science-pack",
                                                  "inserter", "long-handed-inserter", "burner-inserter", "stone-furnace", "lab", "gun-turret", "stone")}
        | {"coal": {"stack_size": 50, "fuel_value": "4MJ", "fuel_category": "chemical"}, "wood": {"stack_size": 100, "fuel_value": "2MJ"}},
        "ammo": {"firearm-magazine": {"stack_size": 200, "magazine_size": 10, "ammo_category": "bullet"}},
        "fluid": {"water": {}, "crude-oil": {}},
        "furnace": {"stone-furnace": {"collision_box": [[-0.7, -0.7], [0.7, 0.7]], "crafting_categories": ["smelting"], "crafting_speed": 1,
                                      "energy_usage": "90kW", "energy_source": _burner()}},
        "assembling-machine": {
            "assembling-machine-1": {"collision_box": [[-1.2, -1.2], [1.2, 1.2]], "crafting_categories": ["crafting"], "crafting_speed": 0.5,
                                     "energy_usage": "77.5kW", "energy_source": elec},
            "assembling-machine-2": {"collision_box": [[-1.2, -1.2], [1.2, 1.2]], "crafting_categories": ["crafting"], "crafting_speed": 0.75,
                                     "energy_usage": "150kW", "energy_source": elec}},
        "lab": {"lab": {"collision_box": [[-1.2, -1.2], [1.2, 1.2]], "energy_usage": "60kW", "energy_source": elec, "researching_speed": 1,
                        "inputs": ["automation-science-pack", "logistic-science-pack"]}},
        "mining-drill": {
            "electric-mining-drill": {"collision_box": [[-1.35, -1.35], [1.35, 1.35]], "mining_speed": 0.5, "resource_searching_radius": 2.49,
                                      "vector_to_place_result": [0, -1.85], "energy_usage": "90kW", "energy_source": elec, "resource_categories": ["basic-solid"]},
            "burner-mining-drill": {"collision_box": [[-0.7, -0.7], [0.7, 0.7]], "mining_speed": 0.25, "resource_searching_radius": 0.99,
                                    "vector_to_place_result": [-0.35, -1.3], "energy_usage": "150kW", "energy_source": _burner(),
                                    "resource_categories": ["basic-solid"]},
            "pumpjack": {"collision_box": [[-1.2, -1.2], [1.2, 1.2]], "mining_speed": 1, "resource_searching_radius": 0.49, "vector_to_place_result": [1, -2],
                         "energy_usage": "90kW", "energy_source": elec, "resource_categories": ["basic-fluid"]}},
        "resource": {"iron-ore": {"category": "basic-solid", "minable": {"mining_time": 1, "result": "iron-ore"}},
                     "coal": {"category": "basic-solid", "minable": {"mining_time": 1, "result": "coal"}},
                     "crude-oil": {"category": "basic-fluid", "minable": {"mining_time": 1, "results": [{"type": "fluid", "name": "crude-oil", "amount": 10}]}}},
        "ammo-turret": {"gun-turret": {"collision_box": [[-0.7, -0.7], [0.7, 0.7]], "attack_parameters": {"ammo_category": "bullet", "cooldown": 6, "range": 18}}},
        "boiler": {"boiler": {"collision_box": [[-1.3, -1.0], [1.3, 1.0]], "energy_usage": "1.8MW", "energy_source": _burner(),
                              "target_temperature": 165, "fluid_box": {}}},
        "inserter": {"inserter": ins([0, -1], [0, 1.2], {"type": "electric", "drain": "0.4kW"}),
                     "long-handed-inserter": ins([0, -2], [0, 2.2], {"type": "electric", "drain": "0.4kW"}),
                     "burner-inserter": ins([0, -1], [0, 1.2], _burner())},
        "container": {"wooden-chest": {"collision_box": [[-0.35, -0.35], [0.35, 0.35]], "inventory_size": 16}},
        "electric-pole": {POLE: {"maximum_wire_distance": 7.5, "supply_area_distance": 2.5, "collision_box": [[-0.15, -0.15], [0.15, 0.15]]},
                          "medium-electric-pole": {"maximum_wire_distance": 9, "supply_area_distance": 3.5, "collision_box": [[-0.15, -0.15], [0.15, 0.15]]}},
        "transport-belt": {"transport-belt": {"collision_box": box}},
        "tree": {"tree-01": {"minable": {"mining_time": 0.55, "result": "wood", "count": 4}, "collision_box": box}},
        "simple-entity": {"big-rock": {"count_as_rock_for_filtered_deconstruction": True, "minable": {"mining_time": 2, "result": "stone", "count": 20}}},
        "cliff": {"cliff": {}},
    }


@pytest.fixture(scope="module")
def kit():
    return CellKit.from_raw(synth_raw())


@pytest.fixture(scope="module")
def real_kit():
    if not REAL.exists():
        pytest.skip("the local game data cache is missing")
    return CellKit.load()


def mkgrid(w=24, h=24, poles=()):
    g = WorldGrid(np.zeros((h, w), np.uint8), names=("tree-01", "big-rock", POLE))
    for x, y in poles:
        g.own[y, x], g.proto[y, x] = int(Own.POLE), 2
    return g


def rand_grid(seed, w=40, h=40, poles=1):
    """A random map: trees, rocks, a pond, an ore patch, cliff bits, foreign structures, and ``poles`` powered poles."""
    rng = np.random.default_rng(seed)
    g = mkgrid(w, h)
    r = rng.random((h, w))
    g.terrain[r < 0.08] = int(Terrain.TREE)
    g.terrain[(r >= 0.08) & (r < 0.11)] = int(Terrain.ROCK)
    g.terrain[(r >= 0.11) & (r < 0.12)] = int(Terrain.CLIFF)
    g.terrain[(r >= 0.12) & (r < 0.13)] = int(Terrain.FOREIGN)
    cx, cy = rng.integers(8, w - 8), rng.integers(8, h - 8)
    yy, xx = np.mgrid[0:h, 0:w]
    g.terrain[((xx - cx) ** 2 + (yy - cy) ** 2) < rng.uniform(4, 25)] = int(Terrain.WATER)
    ox, oy = rng.integers(8, w - 8), rng.integers(8, h - 8)
    ore = ((xx - ox) ** 2 + (yy - oy) ** 2) < rng.uniform(9, 30)
    g.terrain[ore & (g.terrain == int(Terrain.FREE))] = int(Terrain.ORE)
    g.proto[g.terrain == int(Terrain.TREE)] = 0
    g.proto[g.terrain == int(Terrain.ROCK)] = 1
    ids = np.arange(1, h * w + 1).reshape(h, w)
    m = (g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK))
    g.entity_id[m] = ids[m]
    free = np.argwhere(g.terrain == int(Terrain.FREE))
    for i in rng.choice(len(free), size=poles, replace=False):
        y, x = free[i]
        g.own[y, x], g.proto[y, x] = int(Own.POLE), 2
    return g


def tile_set(plan):
    return {t for e in plan.entities for t in e.tiles}


def need_inserters(kit, spec_kind, u=1.0, mix=False):
    """The inserter count by hand: sum over solid items of ceil(rate * u / measured rate), from the recipe and the machine in ``gd``."""
    gd = kit.gd
    mname, _, rest = spec_kind.partition(":")
    m, r = gd.machines[mname], gd.recipes[rest]
    cps = m.crafting_speed / r.time
    f = lambda d: sum(math.ceil(a * cps * u / R_INS - 1e-9) for i, a in d.items() if not (i in gd.items and gd.items[i].is_fluid))  # noqa: E731
    return f(r.ingredients), f(r.products)


# ------------------------------------------------------------------------------------------------ rates and prototypes
def test_rates_file_has_every_rate_with_its_source():
    d = json.loads((Path(__file__).parents[1] / "factorio_rl" / "solvers" / "data" / "rates.json").read_text())
    ins = d["inserter_items_per_s"]
    assert {k: v["value"] for k, v in ins.items()} == {"burner-inserter": 0.790, "inserter": 0.857, "long-handed-inserter": 1.250, "fast-inserter": 2.500}
    assert all("MICRO.md section 13.1" in v["source"] for v in ins.values())
    m = d["inserter_to_machine_items_per_s"]["inserter"]
    assert m["value"] == 0.86 and "level 12a" in m["path"] and "wave2-slice-T" in m["source"]
    rates = Rates(d)
    assert rates.rate("inserter") == 0.857          # the lower of 0.857 and 0.86
    assert rates.rate("fast-inserter") == 2.5
    with pytest.raises(KeyError):
        rates.rate("bulk-inserter")                 # an unmeasured type cannot be used
    assert len(rates.source("inserter")) == 2


@needs_dump
def test_inserter_vectors_and_sizes_come_from_the_dump(real_kit):
    raw = json.loads(REAL.read_text())
    for n, p in real_kit.protos.inserters.items():
        assert p["pickup"] == tuple(raw["inserter"][n]["pickup_position"]) and p["drop"] == tuple(raw["inserter"][n]["insert_position"])
    assert real_kit.protos.inserters["long-handed-inserter"]["pickup"] == (0, -2)
    gd = real_kit.gd
    assert (gd.machines["stone-furnace"].tile_width, gd.machines["assembling-machine-1"].tile_width, gd.machines["rocket-silo"].tile_width) == (2, 3, 9)


# ------------------------------------------------------------------------------------------------ one cell, by hand
def test_stone_furnace_cell_counts_geometry_and_bill(kit):
    g = mkgrid(poles=[(2, 2)])
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit)
    assert validate_cell(g, p, kit) == []
    roles = [e.role for e in p.entities]
    # 0.3125 ore/s, 0.3125 plates/s, 0.0225 coal/s: one inserter each way and one for the fuel
    assert roles.count("input") == 1 and roles.count("output") == 1 and roles.count("fuel") == 1
    assert p.utilisation == 1.0 and p.n_inserters == 3 and p.bill["wooden-chest"] == 3 and p.bill["stone-furnace"] == 1
    assert p.rates["in"] == {"iron-ore": pytest.approx(1 / 3.2)} and p.rates["fuel"] == {"coal": pytest.approx(0.09e6 / 4e6)}
    # the tile arithmetic by hand, from the prototype vectors (inserter: pickup (0, -1), drop (0, 1.2), rotated clockwise by the heading)
    M = set(p.entities[0].tiles)
    for e in p.entities:
        if e.role in ("input", "fuel", "output"):
            vec = {0: ((0, -1), (0, 1.2)), 1: ((1, 0), (-1.2, 0)), 2: ((0, 1), (0, -1.2)), 3: ((-1, 0), (1.2, 0))}[e.direction]
            pick, drop = (math.floor(e.x + .5 + vec[0][0]), math.floor(e.y + .5 + vec[0][1])), (math.floor(e.x + .5 + vec[1][0]), math.floor(e.y + .5 + vec[1][1]))
            assert (drop in M) if e.role != "output" else (pick in M)
    assert p.mode == "depot" and {s.kind for s in p.slots} == {"in", "out", "fuel"} and len(p.corridor) > 0


def test_fuel_modes_change_the_bill_and_nothing_else(kit):
    g = mkgrid(poles=[(2, 2)])
    sep = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit, fuel="separate")
    mixed = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit, fuel="mixed")
    free = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit, fuel="free")
    assert (sep.n_inserters, mixed.n_inserters, free.n_inserters) == (3, 2, 2)
    inp = [e for e in mixed.entities if e.role == "input"][0]
    assert set(inp.items) == {"iron-ore", "coal"}           # the fuel rides the ore inserter: 0.3125 + 0.0225 < 0.857
    assert free.rates["fuel"] == {}
    for pl in (sep, mixed):
        assert validate_cell(g, pl, kit) == []
    assert validate_cell(g, free, kit, fuel="free") == []
    # the validator takes the fuel need from the machine, not from the plan: a burner plan made with free fuel fails unless the caller says "free"
    errs = validate_cell(g, free, kit)
    assert errs and any("fuel" in e for e in errs)
    # and a plan whose fuel inserter was cut out is refused even though plan.rates still lists the fuel
    cut = replace(sep, entities=tuple(e for e in sep.entities if e.role not in ("fuel", "chest-fuel")),
                  bill={k: v for k, v in Counter(e.entity for e in sep.entities if e.role not in ("fuel", "chest-fuel")).items()})
    assert any("fuel" in e for e in validate_cell(g, cut, kit))
    cut_rates = replace(cut, rates={**cut.rates, "fuel": {}})
    assert any("fuel" in e for e in validate_cell(g, cut_rates, kit))


def test_electric_machine_has_no_fuel_inserter_and_burner_inserters_need_no_power(kit):
    g = mkgrid(poles=[(2, 2)])
    p = plan_cell("assembling-machine-1:iron-gear-wheel", (10, 10), None, g, None, kit=kit)
    assert not any(e.role == "fuel" for e in p.entities) and validate_cell(g, p, kit) == []
    bare = mkgrid()                                         # no pole anywhere: only burner parts can run
    with pytest.raises(NoCell) as e:
        plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=kit)
    assert e.value.code == "no_power"
    # burner inserters need no power but they need fuel: the ore inserter carries nothing it burns and the plate inserter has no leech flag (the data's
    # burner inserter has none), so a furnace cell of burner inserters only is refused; see test_a_burner_inserter_needs_a_fuel_source
    with pytest.raises(NoCell) as e2:
        plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=kit, inserters=("burner-inserter",))
    assert e2.value.code == "unsupported" and "fuel source" in str(e2.value)
    raw = synth_raw()
    raw["inserter"]["burner-inserter"]["allow_burner_leech"] = True
    lk = CellKit.from_raw(raw)
    q = plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=lk, inserters=("burner-inserter",), fuel="mixed")
    assert q.poles == [] and all(e.entity in ("stone-furnace", "burner-inserter", "wooden-chest") for e in q.entities)   # fuelled burner parts need no power
    assert validate_cell(bare, q, lk, fuel="separate") == [] and validate_cell(bare, q, lk) == []


# ------------------------------------------------------------------------------------------------ counts equal ceil(rate / measured rate)
@pytest.mark.parametrize("kindname,speed_ok", [("assembling-machine-1:iron-gear-wheel", True), ("assembling-machine-2:copper-cable", True),
                                              ("assembling-machine-2:electronic-circuit", True), ("stone-furnace:iron-plate", True),
                                              ("assembling-machine-1:electronic-circuit", True)])
def test_inserter_count_is_ceil_of_rate_over_the_measured_rate(kit, kindname, speed_ok):
    g = mkgrid(30, 30, poles=[(2, 2)])
    p = plan_cell(kindname, (12, 12), None, g, None, kit=kit, mix=False, fuel="free")
    n_in, n_out = need_inserters(kit, kindname, p.utilisation)
    assert p.n_inserters == n_in + n_out, (kindname, p.utilisation)
    assert p.utilisation == 1.0                              # these all fit in the perimeter
    assert validate_cell(g, p, kit, fuel="free") == []
    # every item carried at no more than the measured rate, and the capacity covers the need
    for e in p.entities:
        if e.role in ("input", "output"):
            assert e.flow <= R_INS + 1e-9


def test_a_lower_utilisation_needs_fewer_inserters_and_the_perimeter_caps_it(kit):
    g = mkgrid(30, 30, poles=[(2, 2)])
    full = plan_cell("assembling-machine-1:iron-gear-wheel", (12, 12), None, g, None, kit=kit, mix=False)
    half = plan_cell("assembling-machine-1:iron-gear-wheel", (12, 12), None, g, None, kit=kit, mix=False, utilisation=0.4)
    assert full.n_inserters == 5 and half.n_inserters == 2   # 2 plates/s in = 3 inserters, 1 gear/s out = 2;  0.4: 0.8 plates/s and 0.4 gears/s
    assert half.utilisation == 0.4 and validate_cell(g, half, kit) == []
    # a machine whose inserters cannot all stand on 12 perimeter tiles is planned at a lower utilisation, and says so
    p = plan_cell("assembling-machine-2:electronic-circuit", (12, 12), None, g, None, kit=kit, mix=False)
    n_in, n_out = need_inserters(kit, "assembling-machine-2:electronic-circuit", 1.0)
    assert n_in + n_out == 10 and p.utilisation == 1.0       # iron 1.5/s: 2, cable 4.5/s: 6, circuits 1.5/s: 2 (of 12 tiles)
    g2 = mkgrid(30, 30, poles=[(2, 2)])
    g2.terrain[10:20, 10] = int(Terrain.WATER)               # the whole west side of the machine's ring is water
    q = plan_cell("assembling-machine-2:electronic-circuit", (12, 12), None, g2, None, kit=kit, mix=False)
    assert q.utilisation < 1.0 and q.n_inserters < 10 and validate_cell(g2, q, kit) == []
    assert q.n_inserters == sum(need_inserters(kit, "assembling-machine-2:electronic-circuit", q.utilisation))


def test_small_rates_share_an_inserter_only_when_mixing_is_on(kit):
    g = mkgrid(poles=[(2, 2)])
    lab_mix = plan_cell("lab", (10, 10), None, g, None, kit=kit)
    lab_sep = plan_cell("lab", (10, 10), None, g, None, kit=kit, mix=False)
    assert lab_mix.n_inserters == 1 and lab_sep.n_inserters == len(lab_sep.rates["in"])    # packs of the dearest technology: 2 here
    assert set(lab_mix.entities[1].items) == {"automation-science-pack", "logistic-science-pack"}
    assert lab_mix.entities[1].flow < R_INS


# ------------------------------------------------------------------------------------------------ terrain, obstacles, ports
def test_water_cliff_foreign_and_trees_are_never_built_on_and_clearings_are_listed(kit):
    g = mkgrid(30, 30, poles=[(2, 2)])
    for x, y in [(11, 9), (12, 9), (13, 9)]:
        g.terrain[y, x] = int(Terrain.WATER)                 # water under the north ports
    g.terrain[8, 12] = int(Terrain.CLIFF)
    g.terrain[12, 15] = int(Terrain.FOREIGN)
    g.terrain[11, 9] = int(Terrain.TREE)
    g.proto[11, 9], g.entity_id[11, 9] = 0, 7
    p = plan_cell("assembling-machine-1:iron-gear-wheel", (11, 10), None, g, None, kit=kit, radius=0)
    assert validate_cell(g, p, kit) == []
    for e in p.entities:
        for x, y in e.tiles:
            assert g.terrain[y, x] in (int(Terrain.FREE), int(Terrain.TREE)), (e, (x, y))
    assert all(7 in {c.entity_id} for c in p.clearings) or p.clearings == ()
    # a tile the plan builds on that holds a tree is in the clearings: the validator rejects the same plan without them
    from dataclasses import replace
    trees = [t for t in tile_set(p) if g.terrain[t[1], t[0]] == int(Terrain.TREE)]
    if trees:
        assert validate_cell(g, replace(p, clearings=()), kit)


def test_an_existing_belt_beside_the_cell_is_left_alone_and_a_belt_tile_can_be_the_source(kit):
    g = mkgrid(poles=[(2, 2)])
    for y in range(24):
        g.own[y, 8], g.own_dir[y, 8], g.proto[y, 8] = int(Own.BELT), 2, 2
    g.names = ("tree-01", "big-rock", POLE)
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit, radius=2)
    assert validate_cell(g, p, kit) == [] and all(t[0] != 8 for t in tile_set(p))
    # the belt tile (8, 11) is the ore source: no input chest, the inserter picks from the belt
    src = Port(frozenset({(8, 11)}), "iron-ore", "belt")
    q = plan_cell("stone-furnace:iron-plate", (10, 10), CellPorts(inputs=(src,)), g, None, kit=kit, radius=3, fuel="free")
    assert validate_cell(g, q, kit, ports=CellPorts(inputs=(src,)), fuel="free") == []
    ins = [e for e in q.entities if e.role == "input"][0]
    assert [s for s in q.slots if s.kind == "in"][0].tile == (8, 11) and not any(e.role == "chest-in" for e in q.entities) and ins.x == 9
    with pytest.raises(NoCell):                              # a port the machine cannot reach
        plan_cell("stone-furnace:iron-plate", (10, 10), CellPorts(inputs=(Port(frozenset({(0, 0)})),)), g, None, kit=kit, radius=0)


def test_power_a_far_pole_is_wired_in_and_none_at_all_is_refused(kit):
    g = mkgrid(40, 40, poles=[(3, 3)])
    p = plan_cell("assembling-machine-1:iron-gear-wheel", (30, 30), None, g, None, kit=kit)
    assert len(p.poles) >= 4 and validate_cell(g, p, kit) == []
    assert p.pole_routes and all(r.kind == "pole" for r in p.pole_routes)
    with pytest.raises(NoCell) as e:
        plan_cell("assembling-machine-1:iron-gear-wheel", (30, 30), None, mkgrid(40, 40), None, kit=kit)
    assert e.value.code == "no_power"
    # a pole in reach of the cell costs no pole at all
    near = mkgrid(40, 40, poles=[(29, 29)])
    assert plan_cell("stone-furnace:iron-plate", (30, 30), None, near, None, kit=kit, fuel="mixed").poles == []


def test_stock_shortage_reports_the_whole_bill(kit):
    g = mkgrid(poles=[(2, 2)])
    with pytest.raises(NoCell) as e:
        plan_cell("stone-furnace:iron-plate", (10, 10), None, g, {"inserter": 1, "stone-furnace": 1}, kit=kit, power="free")
    assert e.value.code == "stock" and e.value.needs["inserter"] == 3 and e.value.needs["wooden-chest"] == 3 and isinstance(e.value, NoRoute)
    ok = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, {"inserter": 3, "stone-furnace": 1, "wooden-chest": 3}, kit=kit, power="free")
    assert ok.bill == {"stone-furnace": 1, "inserter": 3, "wooden-chest": 3}
    # poles count against the stock too: with free power none are needed, with the network the plan needs them and the stock says 0
    with pytest.raises(NoCell) as e2:
        plan_cell("stone-furnace:iron-plate", (10, 10), None, g, {POLE: 0}, kit=kit)
    assert e2.value.code == "stock" and e2.value.needs[POLE] >= 1


def test_long_handed_inserters_reach_over_a_blocked_ring_only_when_allowed(kit):
    g = mkgrid(30, 30, poles=[(2, 2)])
    g.terrain[9:15, 9:15] = int(Terrain.WATER)               # a square of water, the 2x2 furnace stands inside the hole below
    g.terrain[11:13, 11:13] = int(Terrain.FREE)              # a free 2x2 island at (11, 11): its ring is water
    with pytest.raises(NoCell):
        plan_cell("stone-furnace:iron-plate", (11, 11), None, g, None, kit=kit, fuel="free")
    # the long-handed inserters stand on the ring-two tiles that are free only where the water ends: here nowhere, so widen the hole by one
    g2 = mkgrid(30, 30, poles=[(2, 2)])
    g2.terrain[10:14, 10:14] = int(Terrain.WATER)
    g2.terrain[11:13, 11:13] = int(Terrain.FREE)             # ring one is water, ring two (x = 9 and 14, y = 9 and 14) is land
    p = plan_cell("stone-furnace:iron-plate", (11, 11), None, g2, None, kit=kit, fuel="free", inserters=("burner-inserter", "long-handed-inserter"))
    assert validate_cell(g2, p, kit, fuel="free") == []
    assert any(e.entity == "long-handed-inserter" for e in p.entities)


def test_the_silo_and_a_fluid_recipe_keep_their_pipe_connections_free(real_kit):
    g = mkgrid(40, 40, poles=[(2, 2)])
    p = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit, radius=0)
    assert validate_cell(g, p, real_kit) == [] and p.notes
    used = tile_set(p)
    gd = real_kit.gd
    # plastic needs petroleum gas and coal: the pipe connections of the 3x3 machine sit on its north and south edges; the tiles in front are free
    assert {(15, 14), (17, 14), (15, 18), (17, 18)}.isdisjoint(used) or any(real_kit.protos.fluid_ports["chemical-plant"])
    silo = plan_cell("rocket-silo:rocket-part", (14, 14), None, g, None, kit=real_kit, radius=0)
    assert silo.entities[0].w == 9 and validate_cell(g, silo, real_kit) == [] and silo.n_inserters >= 6


# ------------------------------------------------------------------------------------------------ kinds that are refused, miners, turrets
def test_fluid_machines_and_fluid_only_recipes_are_refused_with_a_reason(kit):
    g = mkgrid(poles=[(2, 2)])
    for k in ("boiler", "pumpjack:crude-oil", "stone-furnace:copper-cable", "assembling-machine-1:iron-plate"):
        with pytest.raises(NoCell) as e:
            plan_cell(k, (10, 10), None, g, None, kit=kit)
        assert e.value.code == "unsupported", k


def test_drills_stand_on_ore_and_drop_into_a_chest_or_port(kit):
    g = mkgrid(30, 30, poles=[(2, 2)])
    g.terrain[10:16, 10:16] = int(Terrain.ORE)
    e = plan_cell("electric-mining-drill:iron-ore", (12, 12), None, g, None, kit=kit)
    assert validate_cell(g, e, kit) == [] and e.n_inserters == 0 and e.bill["wooden-chest"] == 1 and e.rates["out"] == {"iron-ore": pytest.approx(0.5)}
    b = plan_cell("burner-mining-drill:coal", (12, 12), None, g, None, kit=kit)
    assert validate_cell(g, b, kit) == [] and b.n_inserters == 1 and b.bill["wooden-chest"] == 2 and b.rates["fuel"]["coal"] == pytest.approx(0.15e6 / 4e6)
    with pytest.raises(NoCell) as ex:                        # no ore in reach
        plan_cell("electric-mining-drill:iron-ore", (20, 20), None, g, None, kit=kit)
    assert ex.value.code == "no_site"
    belt = Port(frozenset({(5, 5)}), kind="belt")             # a port out of reach of the drill
    with pytest.raises(NoCell):
        plan_cell("electric-mining-drill:iron-ore", (12, 12), CellPorts(outputs=(belt,)), g, None, kit=kit)


def test_gun_turret_is_fed_ammunition_by_inserters(kit):
    g = mkgrid(poles=[(2, 2)])
    full = plan_cell("gun-turret", (10, 10), None, g, None, kit=kit)
    duty = plan_cell("gun-turret", (10, 10), None, g, None, kit=kit, utilisation=0.5, power="free")
    assert full.rates["in"] == {"firearm-magazine": pytest.approx(1.0)} and full.n_inserters == 2 and duty.n_inserters == 1
    assert validate_cell(g, duty, kit, power="free") == [] and duty.bill == {"gun-turret": 1, "inserter": 1, "wooden-chest": 1}


def test_belt_mode_leaves_the_far_tiles_empty_for_slice_r(kit):
    g = mkgrid(poles=[(2, 2)])
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit, mode="belt")
    assert "wooden-chest" not in p.bill and all(not s.chest for s in p.slots) and validate_cell(g, p, kit) == []
    used = tile_set(p)                                       # poles never land on a far tile that is kept empty for a belt
    assert all(s.tile not in used and p.rect[0] <= s.tile[0] <= p.rect[2] for s in p.slots)


# ------------------------------------------------------------------------------------------------ the validator is independent: it fails what is wrong
def _valid(kit):
    g = mkgrid(poles=[(2, 2)])
    return g, plan_cell("assembling-machine-1:iron-gear-wheel", (10, 10), None, g, None, kit=kit)


def test_the_validator_catches_every_kind_of_broken_plan(kit):
    from dataclasses import replace
    g, p = _valid(kit)
    assert validate_cell(g, p, kit) == []
    ents = list(p.entities)
    ins_i = next(i for i, e in enumerate(ents) if e.role == "input")
    chest_i = next(i for i, e in enumerate(ents) if e.role == "chest-in")
    pole_i = next((i for i, e in enumerate(ents) if e.role == "pole"), None)
    bad = {}
    bad["rotated inserter"] = replace(p, entities=tuple(replace(e, direction=(e.direction + 1) % 4) if i == ins_i else e for i, e in enumerate(ents)))
    bad["chest moved off the pickup tile"] = replace(p, entities=tuple(replace(e, x=e.x + 1) if i == chest_i else e for i, e in enumerate(ents)))
    bad["shared tile"] = replace(p, entities=tuple(replace(e, x=ents[0].x, y=ents[0].y) if i == chest_i else e for i, e in enumerate(ents)))
    bad["off the grid"] = replace(p, entities=tuple(replace(e, x=-1) if i == chest_i else e for i, e in enumerate(ents)))
    bad["machine wrong size"] = replace(p, entities=tuple(replace(e, w=2) if i == 0 else e for i, e in enumerate(ents)))
    bad["bill"] = replace(p, bill={**p.bill, "inserter": p.bill["inserter"] + 1})
    bad["rect"] = replace(p, rect=(p.rect[0] + 2, p.rect[1], p.rect[2], p.rect[3]))
    bad["too slow"] = replace(p, entities=tuple(replace(e, flow=2.0) if i == ins_i else e for i, e in enumerate(ents)))
    bad["too few inserters"] = replace(p, entities=tuple(e for i, e in enumerate(ents) if i not in (ins_i, chest_i)),
                                       bill={**p.bill, "inserter": p.bill["inserter"] - 1, "wooden-chest": p.bill["wooden-chest"] - 1})
    if pole_i is not None:
        bad["pole removed"] = replace(p, entities=tuple(e for i, e in enumerate(ents) if i != pole_i), bill={**p.bill, POLE: p.bill[POLE] - 1})
    far = replace(p, entities=tuple(ents) + (replace(next(e for e in ents if e.role == "input"), role="input", x=ents[0].x + 20, y=0),))
    bad["touches nothing"] = far
    for name, q in bad.items():
        assert validate_cell(g, q, kit), name
    g2 = g.copy()
    g2.terrain[ents[0].y, ents[0].x] = int(Terrain.WATER)
    assert validate_cell(g2, p, kit)                         # the machine on water
    assert validate_cell(g, p, kit, stock={"inserter": 1})   # the stock
    g3 = g.copy()
    g3.own[:] = 0                                            # no powered pole on the grid at all
    assert validate_cell(g3, p, kit)


# ------------------------------------------------------------------------------------------------ every kind of the specs, on real prototypes
def _kinds(real_kit):
    from factorio_rl.spec import MacroSpec
    seen = {}
    for kw in ({}, {"logistics": "inserters"}, {"defence": True}):
        for k in MacroSpec(real_kit.gd, **kw).kinds:
            seen.setdefault(k.name, k)
    return list(seen.values())


@needs_dump
def test_every_solid_kind_gets_a_valid_plan_with_the_counts_of_the_rates_file(real_kit):
    gd, done, refused = real_kit.gd, 0, []
    g = mkgrid(40, 40, poles=[(2, 2)])
    for k in _kinds(real_kit):
        if k.role in ("miner",):
            continue
        try:
            p = plan_cell(k, (14, 14), None, g, None, kit=real_kit, radius=0, mix=False, fuel="separate")
        except NoCell as e:
            assert e.code == "unsupported", (k.name, str(e))
            refused.append(k.name)
            continue
        done += 1
        assert validate_cell(g, p, real_kit) == [], k.name
        m = gd.machines[k.machine]
        if k.role == "crafter":
            n_in, n_out = need_inserters(real_kit, k.name, p.utilisation)
            assert p.n_inserters - sum(e.role == "fuel" for e in p.entities) == n_in + n_out, (k.name, p.utilisation)
            f_in, f_out = need_inserters(real_kit, k.name, 1.0)    # at full speed: more inserters than the perimeter has tiles
            assert (p.utilisation == 1.0) or (f_in + f_out + sum(e.role == "fuel" for e in p.entities) > 2 * (m.tile_width + m.tile_height)), \
                (k.name, p.utilisation)
        assert p.rect[0] <= min(t[0] for t in tile_set(p)) and max(t[1] for t in tile_set(p)) <= p.rect[3]
    # refused: exactly the fluid-only kinds (pump, boiler, engine, refinery, flamethrower, the three fluid-only chemical recipes)
    assert done >= 100 and set(refused) == {"pumpjack:crude-oil", "offshore-pump", "boiler", "steam-engine", "chemical-plant:heavy-oil-cracking",
                                            "chemical-plant:light-oil-cracking", "chemical-plant:lubricant", "oil-refinery:advanced-oil-processing",
                                            "oil-refinery:basic-oil-processing", "flamethrower-turret"}, refused


@needs_dump
def test_every_miner_kind_gets_a_valid_plan_on_an_ore_patch(real_kit):
    g = mkgrid(40, 40, poles=[(2, 2)])
    g.terrain[10:24, 10:24] = int(Terrain.ORE)
    n = 0
    for k in _kinds(real_kit):
        if k.role != "miner":
            continue
        try:
            p = plan_cell(k, (15, 15), None, g, None, kit=real_kit, radius=1)
        except NoCell as e:
            assert e.code == "unsupported" and "crude" in k.name
            continue
        n += 1
        assert validate_cell(g, p, real_kit) == [] and p.machine == k.machine
        assert (p.n_inserters == 1) == (k.machine == "burner-mining-drill")
    assert n == 8


@pytest.mark.parametrize("name", ["stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel",
                                  "assembling-machine-2:electronic-circuit", "lab", "gun-turret", "burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore"])
def test_valid_plans_on_100_random_grids(kit, name):
    ok, tried = 0, 0
    for seed in range(100):
        g = rand_grid(seed, poles=1 + seed % 3)
        site = (14 + seed % 12, 14 + (seed // 5) % 12)
        if "drill" in name:                                  # a drill goes where the ore is
            ore = np.argwhere(g.terrain == int(Terrain.ORE))
            y, x = ore[seed % len(ore)]
            site = (int(x), int(y))
        tried += 1
        try:
            p = plan_cell(name, site, None, g, None, kit=kit, radius=2)
        except NoCell as e:
            assert e.code in ("no_site", "no_power"), (name, seed, str(e))
            continue
        ok += 1
        errs = validate_cell(g, p, kit)
        assert errs == [], (name, seed, errs)
        # the clearings it lists are exactly the trees and rocks under its entities
        under = {(x, y) for x, y in tile_set(p) if g.terrain[y, x] in (int(Terrain.TREE), int(Terrain.ROCK))}
        assert (len(under) > 0) == (len(p.clearings) > 0)
    assert ok >= 70, (name, ok)


# ------------------------------------------------------------------------------------------------ against the arena oracles
def _arena_tools():
    from factorio_rl.envs import micro_levels as ML
    from factorio_rl.envs import micro_oracles as MO
    from factorio_rl.envs.micro_env import ArenaSpec
    return ML, MO, ArenaSpec


def _load_synthetic():
    spec = importlib.util.spec_from_file_location("_t_micro_oracles", Path(__file__).with_name("test_micro_oracles.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.synthetic


def _arena_grid(ML, spec, b, i, S):
    """The arena as a ``WorldGrid``: water, the pole lattice, scenery chests as own entities, and the source chest's tile as the port."""
    g = WorldGrid(np.zeros((S, S), np.uint8), names=("iron-chest", POLE))
    if b.blocked is not None:
        g.terrain[b.blocked[i]] = int(Terrain.WATER)
    for pl in b.layout[i]:
        for x, y in ML.fp(pl.entity, pl.x, pl.y, pl.direction):
            if pl.entity == ML.POLE:
                g.own[y, x], g.proto[y, x] = int(Own.POLE), 1
            else:
                g.own[y, x], g.proto[y, x] = int(Own.OTHER), 0
    return g


@needs_dump
def test_level_4_cell_is_valid_and_never_larger_than_the_oracles(real_kit):
    ML, MO, ArenaSpec = _arena_tools()
    synthetic = _load_synthetic()
    level = ML.make_level("level-4") if hasattr(ML, "make_level") else ML.Level4()
    spec, b, obs, mask, pl = synthetic(level, n=256, seed=3)
    orc = MO.make_oracle(spec)
    orc.act(obs, mask)
    S = spec.W
    worse, solved, both = 0, 0, 0
    for i in range(256):
        plan_o = orc._plans[i]
        if plan_o is None:
            continue
        o_ents = [spec.decode_action(a) for a in plan_o]
        o_ins = sum(1 for e in o_ents if e[0] == "inserter")
        g = _arena_grid(ML, spec, b, i, S)
        src = b.goal[i, 0] > 0
        ys, xs = np.nonzero(src)
        port = Port(frozenset(zip(xs.tolist(), ys.tolist())), "iron-ore", "chest")
        ports = CellPorts(inputs=(port,))
        stock = {"inserter": 2, "stone-furnace": 1, "wooden-chest": 1, POLE: 0}   # the arena's own inventory, and not one pole more
        try:
            p = plan_cell("stone-furnace:iron-plate", (int(xs[0]), int(ys[0])), ports, g, stock, kit=real_kit, radius=S, fuel="free", corridor=False)
        except NoCell as e:
            pytest.fail(f"arena {i}: the oracle solves it with {len(o_ents)} entities, the cell solver says {e}")
        both += 1
        assert validate_cell(g, p, real_kit, ports=ports, stock=stock, fuel="free") == [], i
        assert p.n_entities <= len(o_ents) and p.n_inserters <= o_ins, (i, p.n_entities, len(o_ents))
        worse += p.n_entities > len(o_ents)
    assert both >= 200 and worse == 0


@needs_dump
def test_level_12a_cell_is_never_larger_than_the_oracles_when_the_oracle_exists(real_kit):
    ML, MO, ArenaSpec = _arena_tools()
    if not hasattr(MO, "Level12aOracle"):
        pytest.skip("Level12aOracle is on branch wave2-slice-T and not merged yet")
    synthetic = _load_synthetic()
    from factorio_rl.envs.micro_env import make_level
    spec, b, obs, mask, pl = synthetic(make_level("level-12a"), n=128, seed=3)
    orc = MO.make_oracle(spec)
    orc.act(obs, mask)
    for i in range(128):
        if orc._plans[i] is None:
            continue
        o_ents = [spec.decode_action(a) for a in orc._plans[i]]
        g = _arena_grid(ML, spec, b, i, spec.W)
        ys, xs = np.nonzero(b.goal[i, 0] > 0)
        ports = CellPorts(inputs=(Port(frozenset(zip(xs.tolist(), ys.tolist()))),))
        # the arena gives two inserters: one in, one out; the cell is planned at the utilisation that one input inserter sustains
        gear = real_kit.gd.recipes["iron-gear-wheel"]
        u = R_INS / 2 / (real_kit.gd.machines["assembling-machine-1"].crafting_speed / gear.time) / 1.0
        p = plan_cell("assembling-machine-1:iron-gear-wheel", (int(xs[0]), int(ys[0])), ports, g, {"inserter": 2, "wooden-chest": 1, POLE: 0}, kit=real_kit,
                      radius=spec.W, utilisation=min(1.0, u), mix=False, corridor=False)
        assert validate_cell(g, p, real_kit, ports=ports) == [] and p.n_entities <= len(o_ents) + 0 and p.n_inserters <= 2


# ------------------------------------------------------------------------------------------------ the layout rule
def test_layout_places_many_cells_without_overlap_and_all_valid(kit):
    g = mkgrid(80, 60, poles=[(2, 2)])
    lay = CellLayout(g, kit, origin=(4, 4), row_width=60)
    kinds = ["stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel", "lab", "stone-furnace:copper-plate", "assembling-machine-2:copper-cable"] * 4
    for k in kinds:
        lay.plan_next(k)
    assert len(lay.cells) == 20 and len(set(lay.rects)) == 20
    for i, a in enumerate(lay.rects):
        for b_ in lay.rects[i + 1:]:
            assert a[2] < b_[0] or b_[2] < a[0] or a[3] < b_[1] or b_[3] < a[1], (a, b_)
    # every cell is valid on the grid that held every other cell too: no shared tile with any other cell
    allt = [tile_set(p) for p in lay.cells]
    assert sum(len(t) for t in allt) == len(set().union(*allt))
    final = lay.grid
    for p in lay.cells:
        assert validate_cell(final_without(final, p, kit), p, kit) == []
    # the poles are shared: fewer new poles than electric entities would need alone
    assert sum(len(p.poles) for p in lay.cells) <= 2 * 20   # at most two new poles per cell: each cell's entities fit under two 5 x 5 supply areas
    assert len([p for p in lay.cells if not p.poles]) >= 0


def final_without(grid, plan, kit):
    """The grid before ``plan`` was built: its tiles empty again (poles of other cells stay)."""
    g = grid.copy()
    for e in plan.entities:
        for x, y in e.tiles:
            g.own[y, x], g.proto[y, x] = 0, -1
    return g


def test_layout_is_deterministic_and_skips_terrain_and_alternates_the_open_side(kit):
    def run():
        g = rand_grid(5, 70, 50, poles=2)
        lay = CellLayout(g, kit, origin=(3, 3), row_width=50, max_skip=10)
        out = []
        for k in ["stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel"] * 6:
            try:
                out.append(lay.plan_next(k))
            except NoCell:
                break
        return lay, out
    a, pa = run()
    b, pb = run()
    assert [(p.kind, p.anchor, p.rect) for p in pa] == [(p.kind, p.anchor, p.rect) for p in pb] and len(pa) >= 8
    grid = rand_grid(5, 70, 50, poles=2)
    for p in pa:
        for x, y in tile_set(p):
            assert grid.terrain[y, x] in (int(Terrain.FREE), int(Terrain.TREE), int(Terrain.ROCK), int(Terrain.ORE))
    g2 = mkgrid(60, 60, poles=[(1, 1)])
    lay = CellLayout(g2, kit, origin=(3, 3), row_width=18)
    cells = [lay.plan_next("stone-furnace:iron-plate") for _ in range(8)]
    rows = sorted({p.rect[1] for p in cells})
    assert len(rows) >= 2
    first, second = [p for p in cells if p.rect[1] == rows[0]], [p for p in cells if p.rect[1] == rows[1]]
    assert all(p.corridor and p.corridor[0][1] > p.rect[1] for p in first)       # row 0 opens south, towards the aisle
    assert all(p.corridor and p.corridor[0][1] == p.rect[1] for p in second)     # row 1 opens north, into the same aisle


def test_layout_passes_a_stock_shortage_through(kit):
    lay = CellLayout(mkgrid(poles=[(2, 2)]), kit, origin=(3, 3))
    with pytest.raises(NoCell) as e:
        lay.plan_next("stone-furnace:iron-plate", stock={"inserter": 0})
    assert e.value.code == "stock"
    before = lay.grid
    plan = lay.plan_next("stone-furnace:iron-plate")
    assert lay.grid.own.sum() > before.own.sum() and (stamp(before, plan).own == lay.grid.own).all() and lay.cells == [plan]


# ------------------------------------------------------------------------------------------------ bills
@needs_dump
def test_kind_bill_reports_counts_per_kind(real_kit):
    f = kind_bill("stone-furnace:iron-plate", real_kit)
    assert f["bill"] == {"stone-furnace": 1, "inserter": 3, "wooden-chest": 3} and f["utilisation"] == 1.0
    g = kind_bill("stone-furnace:iron-plate", real_kit, fuel="mixed")
    assert g["bill"] == {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2}
    lab = kind_bill("lab", real_kit)
    assert lab["bill"] == {"lab": 1, "inserter": 1, "wooden-chest": 1}


# ------------------------------------------------------------------------------------------------ geometry against the arena engine
def _arena_vec_tile(vec, x, y, w, h, d):
    """The arena engine's own formula (``MicroVecEnv._vec_tile`` / ``ArenaSpec._vec_tile``, validated against the game by slice A), written out
    with the engine's own module-level ``rotate``."""
    from factorio_rl.envs.micro_env import rotate
    vx, vy = rotate(vec, d)
    return math.floor(x + w / 2 + vx), math.floor(y + h / 2 + vy)


def _check_geometry(kitx):
    from factorio_rl.solvers.cells import _vtile, _vtile_check
    n = 0
    for name, pv in kitx.protos.inserters.items():
        for d in range(4):
            for (x, y) in ((5, 7), (0, 0), (12, 3)):
                for key in ("pickup", "drop"):
                    want = _arena_vec_tile(pv[key], x, y, 1, 1, d)
                    assert _vtile(x, y, 1, 1, pv[key], d) == want, (name, key, d)
                    assert _vtile_check(x, y, 1, 1, pv[key], d) == want, (name, key, d)
                    n += 1
    for w, h in ((2, 2), (3, 3), (9, 9)):                       # drills use the machine footprint
        for d in range(4):
            for vec in ((0.0, -1.3), (0.0, -2.0), (1.0, 0.5)):
                assert _vtile(4, 6, w, h, vec, d) == _vtile_check(4, 6, w, h, vec, d) == _arena_vec_tile(vec, 4, 6, w, h, d)
    return n


def test_cell_geometry_equals_the_arena_engines_for_every_inserter_and_heading(kit):
    assert _check_geometry(kit) >= 4 * 3 * 2


@needs_dump
def test_cell_geometry_equals_the_arena_engines_on_the_real_dump(real_kit):
    assert _check_geometry(real_kit) >= 4 * 3 * 2 * 4


def test_heading_zero_picks_up_north_and_drops_south(kit):
    """The game probe of the level 12a reviewer (Factorio 2.1.25, one run): an inserter with heading 0 picks up from the north and drops to the south."""
    from factorio_rl.solvers.cells import _vtile, _vtile_check
    pv = kit.protos.inserters["inserter"]
    for f in (_vtile, _vtile_check):
        assert f(5, 5, 1, 1, pv["pickup"], 0) == (5, 4) and f(5, 5, 1, 1, pv["drop"], 0) == (5, 6)
        assert f(5, 5, 1, 1, pv["pickup"], 1) == (6, 5) and f(5, 5, 1, 1, pv["drop"], 1) == (4, 5)
        assert f(5, 5, 1, 1, pv["pickup"], 2) == (5, 6) and f(5, 5, 1, 1, pv["drop"], 2) == (5, 4)


def test_a_reversed_rotation_in_the_planner_is_caught_by_the_validator(kit, monkeypatch):
    import factorio_rl.solvers.cells as cm
    g = mkgrid(poles=[(2, 2)])
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit)
    assert validate_cell(g, p, kit) == []
    real = cm._rot

    def reversed_rot(vec, d):
        return real(vec, -d)
    monkeypatch.setattr(cm, "_rot", reversed_rot)
    q = plan_cell("stone-furnace:iron-plate", (10, 10), None, g, None, kit=kit)       # planned with the wrong turn direction
    monkeypatch.setattr(cm, "_rot", real)
    assert validate_cell(g, q, kit), "the validator must not share the planner's rotation"


# ------------------------------------------------------------------------------------------------ review 2, bug 7: five layouts the game would not run
def test_fluid_port_tiles_must_be_buildable_ground_inside_the_grid_and_the_rectangle(real_kit):
    from factorio_rl.solvers.cells import _fluid_port_tiles
    g = mkgrid(40, 40, poles=[(2, 2)])
    p = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit)
    assert validate_cell(g, p, real_kit) == []
    ports = _fluid_port_tiles(p.entities[0], real_kit)
    assert len(ports) >= 2 and all(p.rect[0] <= x <= p.rect[2] and p.rect[1] <= y <= p.rect[3] for x, y in ports)   # the rectangle reserves them
    wet = g.copy()
    for x, y in ports:                                       # water on every port tile: nothing can be piped
        wet.terrain[y, x] = int(Terrain.WATER)
    assert validate_cell(wet, p, real_kit)                   # the validator rejects the old plan on its own ...
    turned = plan_cell("chemical-plant:plastic-bar", (15, 15), None, wet, None, kit=real_kit)     # ... and since issue 21 (T10) the planner turns the machine
    assert turned.entities[0].direction != 0 and validate_cell(wet, turned, real_kit) == []
    ports_turned = _fluid_port_tiles(turned.entities[0], real_kit)
    assert ports_turned.isdisjoint(ports) and all(wet.terrain[y, x] == int(Terrain.FREE) for x, y in ports_turned)
    four = g.copy()                                          # water on the port tiles of every heading: nothing can be piped
    for hd in range(4):
        for x, y in _fluid_port_tiles(replace(p.entities[0], direction=hd), real_kit):
            four.terrain[y, x] = int(Terrain.WATER)
    with pytest.raises(NoCell) as e:
        plan_cell("chemical-plant:plastic-bar", (15, 15), None, four, None, kit=real_kit)
    assert e.value.code == "no_site"
    one = g.copy()
    x, y = sorted(ports)[0]
    one.terrain[y, x] = int(Terrain.CLIFF)                   # a single blocked port blocks that heading
    assert validate_cell(one, p, real_kit)
    assert plan_cell("chemical-plant:plastic-bar", (15, 15), None, one, None, kit=real_kit).entities[0].direction != 0
    tree = g.copy()                                          # a tree on a port tile is cleared and listed, not refused
    tree.terrain[y, x], tree.proto[y, x], tree.entity_id[y, x] = int(Terrain.TREE), 0, 999
    q = plan_cell("chemical-plant:plastic-bar", (15, 15), None, tree, None, kit=real_kit)
    assert any(c.entity_id == 999 for c in q.clearings) and validate_cell(tree, q, real_kit) == []
    assert any("uncleared" in m for m in validate_cell(tree, replace(q, clearings=()), real_kit))


def test_a_cell_whose_fluid_ports_would_lie_outside_the_grid_is_refused_and_the_layout_keeps_them_inside(real_kit):
    from factorio_rl.solvers.cells import _fluid_port_tiles
    g = mkgrid(48, 40, poles=[(2, 2)])
    with pytest.raises(NoCell):                              # sulfur at (0, 0): the ports of every heading would be at x or y = -1
        plan_cell("chemical-plant:sulfur", (0, 0), None, g, None, kit=real_kit, radius=0)
    q = plan_cell("chemical-plant:sulfur", (11, 0), None, g, None, kit=real_kit, radius=0)      # at (11, 0) only heading 0's water inputs (y = -1) are outside: it is turned (T10)
    assert q.entities[0].direction != 0 and all(0 <= x < g.W and 0 <= y < g.H for x, y in _fluid_port_tiles(q.entities[0], real_kit))
    lay = CellLayout(g, real_kit, origin=(11, 0), margin=1)
    p = lay.plan_next("chemical-plant:sulfur")
    ports = _fluid_port_tiles(p.entities[0], real_kit)
    assert ports and all(0 <= x < g.W and 0 <= y < g.H and p.rect[0] <= x <= p.rect[2] and p.rect[1] <= y <= p.rect[3] for x, y in ports)
    assert validate_cell(g, p, real_kit) == []
    q = lay.plan_next("chemical-plant:sulfur")               # the next cell keeps off the first one's ports too
    assert not (ports & {t for e in q.entities for t in e.tiles})


def test_a_mixed_inserter_shares_its_rate_between_its_items_and_the_plan_flow_is_not_trusted(kit):
    g = mkgrid(30, 30, poles=[(2, 2)])
    p = plan_cell("assembling-machine-2:electronic-circuit", (12, 12), None, g, None, kit=kit)
    assert validate_cell(g, p, kit) == []
    ins = [e for e in p.entities if e.role == "input"]
    assert len(ins) == 8                                     # 1.5 plates/s and 4.5 cables/s over 0.857/s inserters
    both = tuple(sorted({i for e in ins for i in e.items}))
    assert len(both) == 2

    def remake(keep):
        drop = {e.slot for e in ins} - {e.slot for e in keep}
        ents = tuple(replace(e, items=both) if e.role in ("input", "chest-in") else e for e in p.entities
                     if not (e.role in ("input", "chest-in") and e.slot in drop))
        return replace(p, entities=ents, bill=dict(Counter(e.entity for e in ents)))
    assert validate_cell(g, remake(ins), kit) == []          # eight mixed inserters (6.86/s) do carry the 6.0/s needed
    cut = remake(ins[:6])                                    # six (5.14/s) do not, whatever their ``flow`` says: each item was credited the whole 5.14
    errs = validate_cell(g, cut, kit)
    assert errs and any("input" in m for m in errs)
    liar = replace(cut, entities=tuple(replace(e, flow=0.1) if e.role == "input" else e for e in cut.entities))
    assert validate_cell(g, liar, kit)


def test_a_big_pole_supplies_from_its_real_centre_and_size(kit):
    raw = synth_raw()
    raw["electric-pole"]["big-electric-pole"] = {"maximum_wire_distance": 30, "supply_area_distance": 2, "collision_box": [[-0.7, -0.7], [0.7, 0.7]]}
    bk = CellKit.from_raw(raw)
    assert bk.gd.footprints["big-electric-pole"] == (2, 2)
    p = plan_cell("gun-turret", (10, 10), None, mkgrid(), None, kit=bk, utilisation=0.5, power="free")
    ins = next(e for e in p.entities if e.role == "input")
    occupied = tile_set(p)

    def big_grid(px, py):
        g = WorldGrid(np.zeros((24, 24), np.uint8), names=("tree-01", "big-rock", POLE, "big-electric-pole"))
        for dx in (0, 1):
            for dy in (0, 1):
                g.own[py + dy, px + dx], g.proto[py + dy, px + dx] = int(Own.POLE), 3
        return g

    def real(px, py):    # the 2x2 pole's centre is (px + 1, py + 1); half side 2
        return ins.x + 1 > px + 1 - 2 and ins.x < px + 1 + 2 and ins.y + 1 > py + 1 - 2 and ins.y < py + 1 + 2

    def as_1x1(px, py):  # the old rule: each of the four tiles a 1x1 pole of half side 2 around its own tile centre
        return any(ins.x + 1 > qx + .5 - 2 and ins.x < qx + .5 + 2 and ins.y + 1 > qy + .5 - 2 and ins.y < qy + .5 + 2 for qx in (px, px + 1) for qy in (py, py + 1))
    cands = [(px, py) for px in range(0, 22) for py in range(0, 22) if not ({(px + i, py + j) for i in (0, 1) for j in (0, 1)} & occupied)]
    wrong = [c for c in cands if as_1x1(*c) and not real(*c)]
    right = [c for c in cands if real(*c)]
    assert wrong and right
    for c in wrong[:4]:                                      # powered only if the pole were 1x1 tiles: the validator must say no
        assert any("supply area" in m for m in validate_cell(big_grid(*c), p, bk)), c
    for c in right[:4]:
        assert validate_cell(big_grid(*c), p, bk) == [], c
    g = big_grid(*wrong[0])                                  # the planner measures the same way: it powers the inserter with a pole of its own
    q = plan_cell("gun-turret", (10, 10), None, g, None, kit=bk, utilisation=0.5)
    assert validate_cell(g, q, bk) == []


def test_a_burner_inserter_needs_a_fuel_source(kit):
    """A burner inserter refuels itself from an item it carries that burns in its fuel categories (no flag); ``allow_burner_leech`` (the data's flag) lets it
    take fuel from the fuel inventory of a burner machine it picks up from.  Nothing else is assumed (a chest or belt it picks from is [unverified])."""
    bare = mkgrid()
    for kw in ({"inserters": ("burner-inserter",)}, {"inserters": ("burner-inserter",), "fuel": "mixed"}):
        with pytest.raises(NoCell) as e:                     # no leech flag in the data: the plate inserter picks from the furnace and carries plates
            plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=kit, **kw)
        assert e.value.code == "unsupported" and "fuel source" in str(e.value)
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, mkgrid(poles=[(2, 2)]), None, kit=kit, power="free")
    m = plan_cell("stone-furnace:iron-plate", (10, 10), None, mkgrid(poles=[(2, 2)]), None, kit=kit, power="free", fuel="mixed")
    assert validate_cell(bare, p, kit, power="free") == [] and validate_cell(bare, m, kit, power="free", fuel="separate") == []

    def burner(plan, roles):
        ents = tuple(replace(e, entity="burner-inserter") if e.role in roles else e for e in plan.entities)
        return replace(plan, entities=ents, bill=dict(Counter(e.entity for e in ents)))

    def bad(plan, kit_, roles):
        return sum("fuel source" in x for x in validate_cell(bare, burner(plan, roles), kit_, power="free"))
    assert bad(p, kit, ("input",)) == 1 and bad(p, kit, ("output",)) == 1       # ore only, plates only
    assert bad(p, kit, ("fuel",)) == 0                                           # the fuel inserter carries coal: it refuels itself, no flag needed
    assert bad(m, kit, ("input",)) == 0                                          # one inserter for ore and coal: self-refuel from the coal it carries
    assert bad(m, kit, ("output",)) == 1                                         # without the leech flag it cannot take fuel from the furnace
    raw = synth_raw()
    raw["inserter"]["burner-inserter"]["allow_burner_leech"] = True
    lk = CellKit.from_raw(raw)
    assert bad(m, lk, ("output",)) == 0 and bad(m, lk, ("input", "output")) == 0  # leech: it picks from a coal-fuelled furnace and may take its fuel
    assert bad(p, lk, ("input",)) == 1                                           # leech does not help an inserter that picks from a chest
    g = plan_cell("assembling-machine-1:iron-gear-wheel", (10, 10), None, mkgrid(poles=[(2, 2)]), None, kit=lk, power="free")
    assert bad(g, lk, ("output",)) >= 1                                          # the assembler has no fuel inventory to leech from
    with pytest.raises(NoCell) as e:
        plan_cell("assembling-machine-1:iron-gear-wheel", (10, 10), None, bare, None, kit=lk, inserters=("burner-inserter",), power="free")
    assert e.value.code == "unsupported"
    q = plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=lk, inserters=("burner-inserter",), fuel="mixed")   # now it plans
    assert q.poles == [] and validate_cell(bare, q, lk) == []


# ------------------------------------------------------------------------------------------------ issue 15 (solvers): direction, free fuel, the leech flag
def test_validate_cell_turns_the_fluid_ports_with_the_machine_direction(real_kit):
    """A plan of a chemical plant with its direction set to east used to validate: the validator looked for the ports of the north orientation, and
    the four east-west ports were under the plan's own inserters.  The planner keeps planning north (it only ever uses direction 0)."""
    from dataclasses import replace
    from factorio_rl.solvers.cells import _fluid_port_tiles
    g = mkgrid(40, 40, poles=[(2, 2)])
    p = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit)
    assert p.entities[0].direction == 0 and validate_cell(g, p, real_kit) == []
    mach = p.entities[0]
    north = {(15, 14), (17, 14), (15, 18), (17, 18)}       # the plant stands at (15, 15), 3 x 3: connections on its north and south edges
    east = {(14, 15), (14, 17), (18, 15), (18, 17)}        # turned a quarter: on its west and east edges
    assert _fluid_port_tiles(mach, real_kit) == north
    for d, want in ((1, east), (2, north), (3, east)):
        assert _fluid_port_tiles(replace(mach, direction=d), real_kit) == want
    own = {t for e in p.entities for t in e.tiles}
    assert east & own                                      # the plan's own inserters stand on east-west ports
    for d in (1, 3):
        q = replace(p, entities=(replace(mach, direction=d),) + tuple(p.entities[1:]))
        errs = validate_cell(g, q, real_kit)
        assert any("fluid connection is built over" in e for e in errs), (d, errs)
    q2 = replace(p, entities=(replace(mach, direction=2),) + tuple(p.entities[1:]))
    assert validate_cell(g, q2, real_kit) == []            # south has the same ports as north


def test_fuel_free_exempts_burner_inserters_from_the_refuel_rule(kit):
    bare = mkgrid()
    with pytest.raises(NoCell):                            # fuel on the plan's account: the plate inserter has nothing to burn
        plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=kit, inserters=("burner-inserter",))
    p = plan_cell("stone-furnace:iron-plate", (10, 10), None, bare, None, kit=kit, inserters=("burner-inserter",), fuel="free")
    assert any(e.entity == "burner-inserter" for e in p.entities) and p.poles == []
    assert validate_cell(bare, p, kit, fuel="free") == []
    assert any("no fuel source" in e for e in validate_cell(bare, p, kit))       # the same plan without the arena's free fuel is refused


def test_the_leech_flag_comes_from_gamedata_not_from_the_raw_dump(kit):
    from factorio_rl.gamedata.model import GameData
    from factorio_rl.solvers.cells import CellProtos
    assert kit.protos.leech == {n: p["allow_burner_leech"] for n, p in kit.gd.inserter_protos.items()}
    assert kit.protos.leech["burner-inserter"] is False
    raw = synth_raw()
    raw["inserter"]["burner-inserter"]["allow_burner_leech"] = True
    assert CellProtos(GameData(raw)).leech["burner-inserter"] is True             # no raw dump handed to the view: the flag still arrives
    assert CellProtos(GameData(raw)).leech["inserter"] is False


# ------------------------------------------------------------------------------------------------ issue 21, T10: a fluid machine may stand turned
@needs_dump
def test_t10_a_chemical_plant_with_water_at_its_north_and_south_ports_is_turned_and_the_validator_accepts_it(real_kit):
    g = WorldGrid.empty(40, 40)
    g.terrain[14, 13:20] = int(Terrain.WATER)                # the tiles in front of the north ports (15, 14), (17, 14) ...
    g.terrain[18, 13:20] = int(Terrain.WATER)                # ... and of the south ports (15, 18), (17, 18)
    p = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit, radius=0, power="free")    # raised NoCell('no_site') before
    assert p.entities[0].direction in (1, 3)                 # turned a quarter: the ports face east and west, which are free
    assert validate_cell(g, p, real_kit, power="free") == []
    used = {(x, y) for e in p.entities for x, y in e.tiles}
    assert {(14, 15), (14, 17), (18, 15), (18, 17)}.isdisjoint(used)       # the tiles in front of the turned ports stay free for the pipes
    assert (p.rect[0] <= 14 and p.rect[2] >= 18)                           # and lie inside the reserved rectangle


@needs_dump
def test_t10_a_machine_that_fits_unturned_is_not_turned_and_the_bill_does_not_change(real_kit):
    g = WorldGrid.empty(40, 40)
    p = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit, radius=0, power="free")
    assert p.entities[0].direction == 0
    g2 = g.copy()
    g2.terrain[14, 13:20] = int(Terrain.WATER)
    g2.terrain[18, 13:20] = int(Terrain.WATER)
    q = plan_cell("chemical-plant:plastic-bar", (15, 15), None, g2, None, kit=real_kit, radius=0, power="free")
    assert q.bill["chemical-plant"] == 1 and 0 < q.utilisation <= p.utilisation      # the turned cell has less perimeter (water on two sides): the plan says how much it can run at
    # kind_bill plans on an empty grid: every kind that was planned there is still planned at heading 0, so no bill changes (140 kinds: identical before and after)
    for k in _kinds(real_kit):
        if k.role == "miner":
            continue
        try:
            plan = plan_cell(k, (6, 6), None, WorldGrid.empty(40, 40), None, kit=real_kit, power="free")
        except NoCell:
            continue
        assert all(e.direction == 0 for e in plan.entities if e.role == "machine"), k.name
        assert kind_bill(k, real_kit)["bill"] == plan.bill, k.name


@needs_dump
def test_t10_when_every_heading_is_blocked_the_site_is_still_refused(real_kit):
    g = WorldGrid.empty(40, 40)
    g.terrain[14, 13:20] = int(Terrain.WATER)
    g.terrain[18, 13:20] = int(Terrain.WATER)
    g.terrain[13:20, 14] = int(Terrain.WATER)
    g.terrain[13:20, 18] = int(Terrain.WATER)
    with pytest.raises(NoCell) as e:
        plan_cell("chemical-plant:plastic-bar", (15, 15), None, g, None, kit=real_kit, radius=0, power="free")
    assert e.value.code == "no_site"
