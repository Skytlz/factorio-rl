"""The prototype fields that GameData gained for the solvers (slice H2): inserters, containers, fuels, burners, fluid boxes, tile rules, recipe fluids,
fluids, generators, boilers, tile fluids, mining maxima, ammunition and turrets (docs/SOLVER_CELLS.md section 7, docs/SOLVER_TRIPS.md section 4).

Pure tests: a small hand-made dump (``raw()``) whose entries copy the real dump's shapes, and the real cached dump where a test says so (skipped when
missing).  Expected values are written in the tests from the dump's own numbers, never read back from the parser.
"""
import json

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import FluidBox, FluidConn, GameData

REAL = paths.GAMEDATA_CACHE / "data-raw-dump.json"
needs_dump = pytest.mark.skipif(not REAL.exists(), reason="no local data dump")


def raw():
    cov = {"north": {"layers": []}}
    return {
        "recipe": {
            "advanced-oil-processing": {"energy_required": 5, "categories": ["oil-processing"], "enabled": False,
                                        "ingredients": [{"type": "fluid", "name": "water", "amount": 50, "fluidbox_index": 1},
                                                        {"type": "fluid", "name": "crude-oil", "amount": 100, "fluidbox_index": 2}],
                                        "results": [{"type": "fluid", "name": "heavy-oil", "amount": 25}, {"type": "fluid", "name": "light-oil", "amount": 45},
                                                    {"type": "item", "name": "stone", "amount": 1, "optional_fluidbox_indexes": [3]}],
                                        "optional_fluidbox_indexes": [4]},
        },
        "technology": {},
        "character": {"character": {}},
        "fluid": {"steam": {"heat_capacity": "0.2kJ", "default_temperature": 15, "max_temperature": 1000}, "water": {"heat_capacity": "0.2kJ", "default_temperature": 15},
                  "odd": {}},
        "tile": {"water": {"fluid": "water"}, "grass-1": {}},
        "item": {"coal": {"stack_size": 50, "fuel_value": "4MJ", "fuel_category": "chemical"}, "wood": {"stack_size": 100, "fuel_value": "2MJ"},
                 "iron-plate": {"stack_size": 100}, "rocket-fuel": {"stack_size": 10, "fuel_value": "100MJ", "fuel_category": "chemical"},
                 "nuclear-fuel": {"stack_size": 1, "fuel_value": "1.2GJ", "fuel_categories": ["nuclear"]},
                 "hybrid-fuel": {"stack_size": 1, "fuel_value": "1MJ", "fuel_categories": ["chemical", "nuclear"]}},
        "transport-belt": {"transport-belt": {"speed": 0.03125, "collision_box": [[-0.4, -0.4], [0.4, 0.4]]}, "fast-transport-belt": {"speed": 0.0625}, "no-speed": {}},
        "ammo": {"firearm-magazine": {"magazine_size": 10, "ammo_category": "bullet"}, "rocket": {"ammo_type": [{"category": "rocket"}]}},
        "ammo-turret": {"gun-turret": {"collision_box": [[-0.7, -0.7], [0.7, 0.7]], "attack_parameters": {"ammo_category": "bullet", "cooldown": 6, "range": 18}}},
        "inserter": {"inserter": {"pickup_position": [0, -1], "insert_position": [0, 1.2], "rotation_speed": 0.014, "extension_speed": 0.035,
                                  "energy_source": {"type": "electric"}},
                     "burner-inserter": {"pickup_position": [0, -1], "insert_position": [0, 1.2], "rotation_speed": 0.01, "extension_speed": 0.02,
                                         "allow_burner_leech": True,
                                         "energy_source": {"type": "burner", "fuel_categories": ["chemical"], "effectivity": 0.5}},
                     "broken": {"insert_position": [0, 1]}},
        "container": {"wooden-chest": {"collision_box": [[-0.35, -0.35], [0.35, 0.35]], "inventory_size": 16},
                      "steel-chest": {"collision_box": [[-0.35, -0.35], [0.35, 0.35]], "inventory_size": 48}, "no-size": {"inventory_size": 5}},
        "furnace": {"stone-furnace": {"collision_box": [[-0.7, -0.7], [0.7, 0.7]], "crafting_categories": ["smelting"], "energy_usage": "90kW",
                                      "energy_source": {"type": "burner", "fuel_categories": ["chemical", "nuclear"], "effectivity": 0.8}}},
        "assembling-machine": {"oil-refinery": {
            "collision_box": [[-2.4, -2.4], [2.4, 2.4]], "crafting_categories": ["oil-processing"], "energy_usage": "420kW", "energy_source": {"type": "electric"},
            "fluid_boxes": [{"production_type": "input", "volume": 1000, "pipe_covers": cov, "pipe_connections": [{"flow_direction": "input", "direction": 8, "position": [-1, 2]}]},
                            {"production_type": "output", "pipe_connections": [{"flow_direction": "output", "direction": 0, "position": [2, -2]}]}],
            "fluid_boxes_off_when_no_fluid_recipe": True,
            "tile_width": 5, "tile_height": 5}},
        "mining-drill": {"pumpjack": {"collision_box": [[-1.2, -1.2], [1.2, 1.2]], "mining_speed": 1, "energy_usage": "90kW", "energy_source": {"type": "electric"},
                                      "output_fluid_box": {"volume": 1000, "production_type": "output", "filter": "crude-oil",
                                                           "pipe_connections": [{"positions": [[1, -2], [2, -1], [-1, 2], [-2, 1]]}]}}},
        "pipe-to-ground": {"pipe-to-ground": {"collision_box": [[-0.29, -0.29], [0.29, 0.2]], "fluid_box": {"volume": 100, "pipe_connections": [
            {"direction": 0, "position": [0, 0]}, {"connection_type": "underground", "direction": 8, "max_underground_distance": 10}]}}},
        "offshore-pump": {"offshore-pump": {"collision_box": [[-0.6, -1.05], [0.6, 0.3]], "tile_width": 1, "tile_height": 1, "pumping_speed": 20, "energy_source": {"type": "void"},
                                            "fluid_box": {"filter": "water", "pipe_connections": [{"position": [0, 1], "direction": 8, "flow_direction": "output"}]},
                                            "tile_buildability_rules": [{"area": [[-0.4, -0.4], [0.4, 0.4]], "required_tiles": {"layers": {"ground_tile": True}},
                                                                         "colliding_tiles": {"layers": {"water_tile": True}}},
                                                                        {"area": [[-1, -2], [1, -1]], "required_tiles": {"layers": {"water_tile": True}}, "colliding_tiles": {"layers": {}}}]}},
        "boiler": {"boiler": {"collision_box": [[-1.3, -1.0], [1.3, 1.0]], "energy_consumption": "1.8MW", "target_temperature": 165, "energy_source": {"type": "burner"},
                              "fluid_box": {"filter": "water", "production_type": "input-output", "pipe_connections": [{"position": [-2, 0.5]}]},
                              "output_fluid_box": {"filter": "steam", "production_type": "output", "pipe_connections": [{"position": [0, -1.5]}]}}},
        "generator": {"steam-engine": {"collision_box": [[-1.35, -2.35], [1.35, 2.35]], "fluid_usage_per_tick": 0.5, "maximum_temperature": 165, "max_power_output": "900kW",
                                       "energy_source": {"type": "electric"}, "fluid_box": {"filter": "steam", "pipe_connections": []}}},
        "tree": {"tree-01": {"minable": {"mining_time": 0.55, "results": [{"type": "item", "name": "wood", "amount_min": 2, "amount_max": 9, "extra_count_fraction": 0.5}]},
                              "collision_box": [[-0.4, -0.4], [0.4, 0.4]]}},
        "simple-entity": {"huge-rock": {"count_as_rock_for_filtered_deconstruction": True, "minable": {"mining_time": 3, "results": [
            {"type": "item", "name": "stone", "amount_min": 24, "amount_max": 50}, {"type": "item", "name": "coal", "amount_min": 24, "amount_max": 50}]}},
                          "no-mine": {}},
    }


@pytest.fixture(scope="module")
def gd():
    return GameData(raw())


def test_inserters_containers_and_fuels(gd):
    assert gd.inserter_protos == {
        "inserter": {"pickup": (0, -1), "drop": (0, 1.2), "energy_source": "electric", "rotation_speed": 0.014, "extension_speed": 0.035,
                     "allow_burner_leech": False},                                                                                       # the flag defaults to false
        "burner-inserter": {"pickup": (0, -1), "drop": (0, 1.2), "energy_source": "burner", "rotation_speed": 0.01, "extension_speed": 0.02,
                            "allow_burner_leech": True}}   # "broken" has no pickup
    assert gd.container_protos == {"wooden-chest": {"size": (1, 1), "inventory_size": 16}, "steel-chest": {"size": (1, 1), "inventory_size": 48}}  # no collision box: not a footprint
    assert gd.containers == {"wooden-chest": 16, "steel-chest": 48, "no-size": 5}                                                                 # the old field is untouched
    assert gd.fuel_items == {"coal": {"categories": ("chemical",), "joules": 4e6}, "wood": {"categories": ("chemical",), "joules": 2e6},   # the singular fuel_category and no field both mean chemical
                             "rocket-fuel": {"categories": ("chemical",), "joules": 1e8}, "nuclear-fuel": {"categories": ("nuclear",), "joules": 1.2e9},
                             "hybrid-fuel": {"categories": ("chemical", "nuclear"), "joules": 1e6}}
    assert gd.belt_speeds == {"transport-belt": 0.03125, "fast-transport-belt": 0.0625}
    assert gd.items["wood"].fuel_value_j == 2e6                                                  # the old field is untouched
    assert gd.burner_protos["stone-furnace"] == {"fuel_categories": ("chemical", "nuclear"), "effectivity": 0.8}
    assert gd.burner_protos["boiler"] == {"fuel_categories": ("chemical",), "effectivity": 1.0}
    assert gd.burner_protos["burner-inserter"]["effectivity"] == 0.5 and "inserter" not in gd.burner_protos and "oil-refinery" not in gd.burner_protos


def test_fluid_boxes_connections_and_sizes(gd):
    ref = gd.fluid_boxes["oil-refinery"]  # the key that is no list (`fluid_boxes_off_when_no_fluid_recipe: true`) is not a box
    assert ref == (FluidBox(0, "fluid_boxes", "input", None, 1000.0, (FluidConn((-1.0, 2.0), None, 2, "input", "normal", None),)),
                   FluidBox(1, "fluid_boxes", "output", None, None, (FluidConn((2.0, -2.0), None, 0, "output", "normal", None),)))
    pj = gd.fluid_boxes["pumpjack"]
    assert len(pj) == 1 and pj[0].source == "output_fluid_box" and pj[0].filter == "crude-oil" and pj[0].production_type == "output"
    c = pj[0].connections[0]
    assert c.position is None and c.positions == ((1.0, -2.0), (2.0, -1.0), (-1.0, 2.0), (-2.0, 1.0)) and c.flow_direction == "input-output"
    ptg = gd.fluid_boxes["pipe-to-ground"][0].connections
    assert [(k.connection_type, k.direction, k.max_underground_distance) for k in ptg] == [("normal", 0, None), ("underground", 2, 10)]
    assert [(b.index, b.source, b.filter) for b in gd.fluid_boxes["boiler"]] == [(0, "fluid_box", "water"), (1, "output_fluid_box", "steam")]
    assert gd.fluid_boxes["steam-engine"][0].connections == () and "stone-furnace" not in gd.fluid_boxes and "inserter" not in gd.fluid_boxes
    assert gd.tile_sizes["oil-refinery"] == (5, 5) and gd.tile_sizes["boiler"] == (3, 2) and gd.tile_sizes["wooden-chest"] == (1, 1)
    assert gd.tile_sizes["offshore-pump"] == (1, 1) and gd.machines["offshore-pump"].tile_height == 2   # tile_width / tile_height win over the collision box
    assert gd.tile_sizes["stone-furnace"] == (2, 2) and gd.tile_sizes["tree-01"] == (1, 1)   # every entity with a collision box, not only fluid ones
    assert (gd.entity_types["pipe-to-ground"], gd.entity_types["boiler"], gd.entity_types["wooden-chest"]) == ("pipe-to-ground", "boiler", "container")
    assert gd.collision_boxes["wooden-chest"] == ((-0.35, -0.35), (0.35, 0.35)) and gd.collision_boxes["stone-furnace"] == ((-0.7, -0.7), (0.7, 0.7))
    assert gd.collision_boxes["boiler"][0][0] < 0 and gd.blocks_character("boiler") and gd.blocks_character("wooden-chest") and gd.blocks_character("stone-furnace")
    assert not gd.blocks_character("pipe-to-ground")                       # by the default of its type (the dump gives no mask)
    assert gd.blocks_character("not-an-entity")                            # unknown: assume it blocks
    r1, r2 = gd.build_rules["offshore-pump"]
    assert (r1.area, r1.required_layers, r1.colliding_layers) == ((-0.4, -0.4, 0.4, 0.4), {"ground_tile"}, {"water_tile"})
    assert (r2.area, r2.required_layers, r2.colliding_layers) == ((-1.0, -2.0, 1.0, -1.0), {"water_tile"}, frozenset())
    assert set(gd.build_rules) == {"offshore-pump"}


def test_recipes_fluids_generators_boilers_tiles(gd):
    io = gd.recipe_io["advanced-oil-processing"]
    assert [(e["name"], e["type"], e["amount"], e["fluidbox_index"]) for e in io["ingredients"]] == [("water", "fluid", 50.0, 1), ("crude-oil", "fluid", 100.0, 2)]
    assert [(e["name"], e["type"], e["fluidbox_index"], e["optional_fluidbox_indexes"]) for e in io["products"]] == [
        ("heavy-oil", "fluid", None, ()), ("light-oil", "fluid", None, ()), ("stone", "item", None, (3,))]
    assert io["optional_fluidbox_indexes"] == (4,)
    assert gd.recipes["advanced-oil-processing"].ingredients == {"water": 50.0, "crude-oil": 100.0}   # the old field is untouched
    assert gd.fluid_protos["steam"] == {"heat_capacity": 200.0, "default_temperature": 15.0, "max_temperature": 1000.0}
    assert gd.fluid_protos["water"]["max_temperature"] is None and gd.fluid_protos["odd"] == {"heat_capacity": None, "default_temperature": None, "max_temperature": None}
    assert gd.generator_protos == {"steam-engine": {"fluid_usage_per_tick": 0.5, "maximum_temperature": 165.0}}
    assert gd.boiler_protos == {"boiler": {"energy_consumption_w": 1.8e6, "target_temperature": 165.0}}
    assert gd.tile_fluids == {"water": "water"}


def test_mining_maxima_ammunition_and_turrets(gd):
    assert gd.mining_max == {"tree-01": {"wood": 10.0},                       # amount_max 9, and a chance of one more (extra_count_fraction): the luckiest mining
                             "huge-rock": {"stone": 50.0, "coal": 50.0}}      # amount_max of each; the expected amount (gd.clearables) is 37
    assert gd.clearables["huge-rock"]["yields"] == {"stone": 37.0, "coal": 37.0}
    assert gd.ammo_magazines == {"bullet": {"firearm-magazine": 10}, "rocket": {"rocket": 1}}
    assert gd.ammo_turrets == {"gun-turret": {"ammo_category": "bullet", "cooldown": 6.0}}


# ============================================================================================ the real dump
@needs_dump
def test_real_dump_inserters_containers_fuels_and_fluid_boxes_equal_the_raw_prototypes():
    d, real = json.loads(REAL.read_text(encoding="utf-8")), GameData.load()
    assert set(real.inserter_protos) == {n for n, p in d["inserter"].items() if "pickup_position" in p and "insert_position" in p} and len(real.inserter_protos) >= 4
    for n, p in real.inserter_protos.items():
        r = d["inserter"][n]
        assert p["pickup"] == tuple(r["pickup_position"]) and p["drop"] == tuple(r["insert_position"])
        assert (p["rotation_speed"], p["extension_speed"], p["energy_source"]) == (r["rotation_speed"], r["extension_speed"], r["energy_source"]["type"])
        assert p["allow_burner_leech"] is bool(r.get("allow_burner_leech", False))
    box = d["character"]["character"]["collision_box"]
    assert real.character["collision_half_width"] == max(abs(v) for pt in box for v in pt) > 0
    assert real.inserter_protos["long-handed-inserter"]["pickup"] == (0, -2) and real.inserter_protos["burner-inserter"]["energy_source"] == "burner"
    assert real.container_protos["wooden-chest"] == {"size": (1, 1), "inventory_size": 16}
    assert real.fuel_items["coal"] == {"categories": ("chemical",), "joules": 4e6} and real.fuel_items["rocket-fuel"]["joules"] == 1e8
    assert real.burner_protos["stone-furnace"]["fuel_categories"] == ("chemical",) and real.burner_protos["boiler"]["effectivity"] == 1.0
    ref = real.fluid_boxes["oil-refinery"]
    raw_boxes = d["assembling-machine"]["oil-refinery"]["fluid_boxes"]
    assert [b.production_type for b in ref] == [b["production_type"] for b in raw_boxes] == ["input", "input", "output", "output", "output"]
    for b, rb in zip(ref, raw_boxes):
        assert [(c.position, c.direction, c.flow_direction) for c in b.connections] == [
            (tuple(float(v) for v in c["position"]), c["direction"] // 4, c.get("flow_direction", "input-output")) for c in rb["pipe_connections"]]
    assert real.tile_sizes["oil-refinery"] == (5, 5) and real.tile_sizes["offshore-pump"] == (1, 1) and real.tile_sizes["chemical-plant"] == (3, 3)
    ptg = [c for b in real.fluid_boxes["pipe-to-ground"] for c in b.connections]
    assert [(c.connection_type, c.direction, c.max_underground_distance) for c in ptg] == [("normal", 0, None), ("underground", 2, 10)]
    assert real.undergrounds["pipe-to-ground"]["reach"] == 10
    pump = d["offshore-pump"]["offshore-pump"]["tile_buildability_rules"]
    assert [(list(r.area[:2]), list(r.area[2:])) for r in real.build_rules["offshore-pump"]] == [(r["area"][0], r["area"][1]) for r in pump]
    pj = real.fluid_boxes["pumpjack"][0]
    assert pj.connections[0].position is None and [list(q) for q in pj.connections[0].positions] == d["mining-drill"]["pumpjack"]["output_fluid_box"]["pipe_connections"][0]["positions"]


@needs_dump
def test_real_dump_recipes_fluids_generators_tiles_mining_and_ammunition():
    d, real = json.loads(REAL.read_text(encoding="utf-8")), GameData.load()
    adv = real.recipe_io["advanced-oil-processing"]
    assert [(e["name"], e["type"]) for e in adv["ingredients"]] == [("water", "fluid"), ("crude-oil", "fluid")]
    assert [e["name"] for e in adv["products"]] == ["heavy-oil", "light-oil", "petroleum-gas"] and adv["optional_fluidbox_indexes"] == ()
    plastic = d["recipe"]["plastic-bar"]["ingredients"]
    assert [(e["name"], e["type"], e["fluidbox_index"]) for e in real.recipe_io["plastic-bar"]["ingredients"]] == [(e["name"], e["type"], e.get("fluidbox_index")) for e in plastic]
    assert {e["type"] for e in plastic} == {"item", "fluid"}
    assert real.fluid_protos["steam"] == {"heat_capacity": 200.0, "default_temperature": 15.0, "max_temperature": 500.0}
    assert d["fluid"]["water"]["heat_capacity"] == "2kJ" and real.fluid_protos["water"]["heat_capacity"] == 2000.0
    assert real.generator_protos["steam-engine"] == {"fluid_usage_per_tick": 0.5, "maximum_temperature": 165.0}
    assert real.boiler_protos["boiler"] == {"energy_consumption_w": 1.8e6, "target_temperature": 165.0}
    assert real.tile_fluids["water"] == "water" and set(real.tile_fluids.values()) == {"water"}
    assert real.mining_max["huge-rock"] == {"stone": 50.0, "coal": 50.0} and real.mining_max["big-rock"] == {"stone": 20.0}
    assert real.ammo_magazines["bullet"]["firearm-magazine"] == 10 and real.ammo_turrets["gun-turret"]["cooldown"] == 6.0


# ============================================================================================ the solver readers use them
def test_cell_protos_are_a_view_of_gamedata_and_read_no_file(gd, monkeypatch):
    from pathlib import Path
    from factorio_rl.solvers.cells import CellProtos
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the dump was opened")))
    pr = CellProtos(gd)
    assert pr.inserters["burner-inserter"] == {"pickup": (0, -1), "drop": (0, 1.2), "electric": False, "burner": True}
    assert pr.containers == {"wooden-chest": (1, 1), "steel-chest": (1, 1)}
    assert pr.fuel_items == {"chemical": {"coal": 4e6, "wood": 2e6, "rocket-fuel": 1e8, "hybrid-fuel": 1e6}, "nuclear": {"nuclear-fuel": 1.2e9, "hybrid-fuel": 1e6}}  # an item under each of its categories
    assert pr.burners == {"stone-furnace": {"cats": ("chemical", "nuclear"), "eff": 0.8}, "boiler": {"cats": ("chemical",), "eff": 1.0}}  # machines only
    assert pr.ammo == {"bullet": {"firearm-magazine": 10}, "rocket": {"rocket": 1}} and pr.turrets == {"gun-turret": {"cat": "bullet", "cooldown": 6.0}}
    assert pr.fluid_ports["oil-refinery"] == [((-1.0, 2.0), 2), ((2.0, -2.0), 0)] and pr.fluid_ports["stone-furnace"] == []


def test_clearing_yields_come_from_the_game_data_it_is_given(gd, monkeypatch):
    from pathlib import Path
    from factorio_rl.solvers.clearing import yields_of
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the dump was opened")))
    assert yields_of(gd, "tree-01") == (("wood", 10),)                       # this dump's tree, not the installed game's (4 wood)
    assert yields_of(gd, "huge-rock") == (("coal", 50), ("stone", 50))


def test_a_nuclear_fuel_is_found_for_a_nuclear_burner_and_not_for_a_chemical_one():
    from factorio_rl.solvers.cells import CellKit, _fuel_item
    kit = CellKit.from_raw(raw())
    assert _fuel_item(kit, ("nuclear",))[0] in ("nuclear-fuel", "hybrid-fuel")
    assert "nuclear-fuel" not in kit.protos.fuel_items["chemical"] and _fuel_item(kit, ("chemical",))[0] != "nuclear-fuel"


@needs_dump
def test_real_dump_uranium_fuel_cell_burns_in_the_nuclear_category_and_belt_speeds_equal_the_dump():
    d, real = json.loads(REAL.read_text(encoding="utf-8")), GameData.load()
    assert real.fuel_items["uranium-fuel-cell"] == {"categories": ("nuclear",), "joules": 8e9} and real.fuel_items["coal"]["categories"] == ("chemical",)
    assert real.burner_protos["nuclear-reactor"]["fuel_categories"] == ("nuclear",)
    assert real.belt_speeds == {n: p["speed"] for n, p in d["transport-belt"].items()} and real.belt_speeds["transport-belt"] == 0.03125
    from factorio_rl.solvers.cells import CellProtos
    assert CellProtos(real).fuel_items["nuclear"] == {"uranium-fuel-cell": 8e9}


def test_a_prototype_name_in_two_types_is_an_error_not_a_silent_first_wins():
    for key, extra in (("fluid_boxes", {"pipe": {"pipe": {"fluid_box": {"pipe_connections": []}}}, "storage-tank": {"pipe": {"fluid_box": {"pipe_connections": []}}}}),
                       ("entity_types", {"container": {"x": {"collision_box": [[0, 0], [1, 1]]}}, "wall": {"x": {"collision_box": [[0, 0], [1, 1]]}}}),
                       ("burner_protos", {"furnace": {"x": {"collision_box": [[-1, -1], [1, 1]], "energy_source": {"type": "burner"}}}, "boiler": {"x": {"collision_box": [[-1, -1], [1, 1]], "energy_source": {"type": "burner"}}}})):
        bad = raw()
        for k in ("container", "furnace", "boiler", "pipe-to-ground", "offshore-pump", "mining-drill", "assembling-machine", "generator", "tree", "simple-entity", "ammo-turret", "inserter"):
            bad.pop(k, None)
        bad.update(extra)
        with pytest.raises(ValueError, match="two data.raw types"):
            GameData(bad)


def test_the_character_walks_over_belts_and_splitters_and_not_over_chests_and_inserters_in_the_real_dump():
    """The boxes of the dump (not the footprint less a margin) and the walk-over rule from the collision mask or the type's default, for the entities a plan places."""
    if not REAL.exists():
        pytest.skip("no local data dump")
    real = GameData.load()
    assert real.collision_boxes["wooden-chest"] == ((-0.35, -0.35), (0.35, 0.35)) and real.collision_boxes["stone-furnace"] == ((-0.7, -0.7), (0.7, 0.7))
    assert real.collision_boxes["inserter"] == ((-0.15, -0.15), (0.15, 0.15)) and real.collision_boxes["splitter"] == ((-0.9, -0.4), (0.9, 0.4))
    assert all(real.blocks_character(n) for n in ("wooden-chest", "stone-furnace", "inserter", "burner-inserter", "small-electric-pole", "pipe", "lab", "assembling-machine-1"))
    assert not any(real.blocks_character(n) for n in ("transport-belt", "fast-transport-belt", "underground-belt", "splitter", "pipe-to-ground", "offshore-pump"))
    assert "offshore-pump" in real.collision_masks and "player" not in real.collision_masks["offshore-pump"]          # walked over by its mask, the others by their type
