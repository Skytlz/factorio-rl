"""World grid, router and cost model of the scripted executor (factorio_rl/solvers, docs/SOLVER_ROUTER.md, slice H).

Pure tests on SYNTHETIC maps (grids built here from text or arrays, no game).  The prototypes come from a small synthetic dump (``raw()``)
whose numbers copy the real dump's, or from the real dump where a test says so (skipped when the local cache is missing).  Verifiers
(``validate_route``) are the router's own independent check; the tests also check the geometry directly.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import (CostModel, Mover, NoRoute, Own, Terrain, WorldGrid, find_pole_line, find_route, raw_values, validate_route)

BELT, UG, PIPE, PTG, POLE = "transport-belt", "underground-belt", "pipe", "pipe-to-ground", "small-electric-pole"
EXPL = "cliff-explosives"


def _rec(ings, res, t=0.5, cat="crafting", enabled=True):
    return {"energy_required": t, "categories": [cat], "enabled": enabled,
            "ingredients": [{"type": "item", "name": n, "amount": a} for n, a in ings.items()],
            "results": [{"type": "item", "name": n, "amount": a} for n, a in res.items()]}


def raw():
    box = [[-0.4, -0.4], [0.4, 0.4]]
    return {
        "recipe": {
            "iron-plate": _rec({"iron-ore": 1}, {"iron-plate": 1}, 3.2, "smelting"),
            "copper-plate": _rec({"copper-ore": 1}, {"copper-plate": 1}, 3.2, "smelting"),
            "iron-gear-wheel": _rec({"iron-plate": 2}, {"iron-gear-wheel": 1}),
            "transport-belt": _rec({"iron-plate": 1, "iron-gear-wheel": 1}, {"transport-belt": 2}),
            "underground-belt": _rec({"iron-plate": 10, "transport-belt": 5}, {"underground-belt": 2}, 1),
            "pipe": _rec({"iron-plate": 1}, {"pipe": 1}),
            "pipe-to-ground": _rec({"pipe": 10, "iron-plate": 5}, {"pipe-to-ground": 2}),
            "small-electric-pole": _rec({"wood": 1, "copper-plate": 1}, {"small-electric-pole": 2}),
            "medium-electric-pole": _rec({"iron-plate": 4, "copper-plate": 2}, {"medium-electric-pole": 1}),
            "explosives": _rec({"coal": 1, "iron-plate": 1}, {"explosives": 2}, 4),
            "grenade": _rec({"iron-plate": 5, "coal": 10}, {"grenade": 1}, 8),
            "barrel": _rec({"iron-plate": 1}, {"barrel": 1}, 1),
            "cliff-explosives": _rec({"explosives": 10, "grenade": 1, "barrel": 1}, {"cliff-explosives": 1}, 8, enabled=False),
        },
        "technology": {},
        "character": {"character": {"mining_speed": 0.5, "running_speed": 0.15, "inventory_size": 80}},
        "transport-belt": {BELT: {"collision_box": box}},
        "underground-belt": {UG: {"max_distance": 5, "collision_box": box}},
        "pipe": {PIPE: {"collision_box": [[-0.29, -0.29], [0.29, 0.29]]}},
        "pipe-to-ground": {PTG: {"collision_box": [[-0.29, -0.29], [0.29, 0.2]],
                                 "fluid_box": {"pipe_connections": [{"direction": 0, "position": [0, 0]},
                                                                     {"connection_type": "underground", "direction": 8, "max_underground_distance": 10}]}}},
        "electric-pole": {POLE: {"maximum_wire_distance": 7.5, "supply_area_distance": 2.5, "collision_box": [[-0.15, -0.15], [0.15, 0.15]]},
                          "medium-electric-pole": {"maximum_wire_distance": 9, "supply_area_distance": 3.5, "collision_box": [[-0.15, -0.15], [0.15, 0.15]]}},
        "tree": {"tree-01": {"minable": {"mining_time": 0.55, "result": "wood", "count": 4}, "collision_box": box}},
        "simple-entity": {"big-rock": {"count_as_rock_for_filtered_deconstruction": True, "minable": {"mining_time": 2, "result": "stone", "count": 20}}},
        "cliff": {"cliff": {"cliff_explosive": EXPL}},
        "capsule": {EXPL: {"capsule_action": {"type": "destroy-cliffs", "radius": 1.5, "attack_parameters": {"range": 10, "cooldown": 30}}}},
    }


@pytest.fixture(scope="module")
def gd():
    return GameData(raw())


@pytest.fixture(scope="module")
def unit():
    return CostModel.unit(GameData(raw()))


@pytest.fixture(scope="module")
def belt(gd):
    return Mover.belt(gd)


def grid(*rows, **kw):
    return WorldGrid.from_text(list(rows), **kw)


def check(g, r, mover, **kw):
    assert validate_route(g, r, mover, **kw) == []
    return r


# ============================================================================================ data: movers and prices
def test_movers_read_the_prototypes(gd):
    b, p, pole = Mover.belt(gd), Mover.pipe(gd), Mover.pole(gd)
    assert (b.entity, b.hop_entity, b.hop_reach) == (BELT, UG, 5)
    assert (p.entity, p.hop_entity, p.hop_reach) == (PIPE, PTG, 10)
    assert (pole.wire, pole.supply, pole.cover) == (7.5, 2.5, 2)
    assert Mover.pole(gd, "medium-electric-pole").cover == 3


def test_movers_equal_the_real_dump():
    cache = paths.GAMEDATA_CACHE / "data-raw-dump.json"
    if not cache.exists():
        pytest.skip("no data dump cache")
    d = json.loads(cache.read_text())
    real = GameData.load()
    assert Mover.belt(real).hop_reach == d["underground-belt"]["underground-belt"]["max_distance"] == 5
    assert Mover.pipe(real).hop_reach == 10
    for name in ("small-electric-pole", "medium-electric-pole", "big-electric-pole", "substation"):
        assert real.poles[name]["wire"] == d["electric-pole"][name]["maximum_wire_distance"]
        assert real.poles[name]["supply"] == d["electric-pole"][name]["supply_area_distance"]
    assert real.cliff["explosive"] == d["cliff"]["cliff"]["cliff_explosive"] == EXPL
    assert real.cliff["radius"] == d["capsule"][EXPL]["capsule_action"]["radius"]
    assert real.clearables["big-rock"]["mining_time"] == d["simple-entity"]["big-rock"]["minable"]["mining_time"]
    for n in ("transport-belt", "underground-belt", "pipe", "pipe-to-ground", "small-electric-pole", EXPL):
        assert CostModel.from_gamedata(real).piece_price(n) > 0


def test_values_come_from_recipes(gd):
    v = raw_values(gd)
    assert v["iron-plate"] == pytest.approx(1 + 0.05 * 3.2)
    assert v[BELT] > v["iron-plate"] and v[UG] > 2 * v[BELT]
    assert v[EXPL] == pytest.approx(10 * v["explosives"] + v["grenade"] + v["barrel"] + 0.05 * 8)
    with pytest.raises(KeyError):
        CostModel.from_gamedata(gd).piece_price("no-such-piece")


# ============================================================================================ one working path
def test_open_ground_run_is_manhattan(gd, belt):
    g = WorldGrid.empty(12, 8)
    r = check(g, find_route(g, belt, (1, 1), (9, 5), costs=CostModel.from_gamedata(gd)), belt)
    assert len(r.pieces) == 8 + 4 + 1 and r.hops == 0
    assert r.pieces[0].tile == (1, 1) and r.pieces[-1].tile == (9, 5)
    assert r.needs == {BELT: 13}
    assert all(p[0] == BELT for p in r.placements())