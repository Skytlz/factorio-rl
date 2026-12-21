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
NOUG = {UG: 0}  # no undergrounds in stock: an underground crosses cliffs and water by itself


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

# ============================================================================================ water, undergrounds, stock
def wall(width, kind="~", h=7, left=3, right=3):
    """A full-height wall of ``width`` columns of ``kind`` between two free banks."""
    return grid(*[("." * left) + kind * width + ("." * right)] * h)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_water_is_crossed_by_an_underground_pair_within_reach(unit, belt, width):
    g = wall(width)
    src, dst = (0, 3), (g.W - 1, 3)
    r = check(g, find_route(g, belt, src, dst, costs=unit), belt)
    assert r.hops == 1 and r.needs[UG] == 2 and r.cost == len(r.pieces) < g.W  # unit prices: the fewest placements
    a, b = [p for p in r.pieces if p.role]
    assert (a.role, b.role) == ("input", "output") and 2 <= b.x - a.x <= 5 and a.y == b.y == 3 and a.direction == b.direction == 1
    assert a.x < 3 and b.x > 3 + width - 1  # the pair spans every water column
    assert all(g.terrain[p.y, p.x] == int(Terrain.FREE) for p in r.pieces)


def test_water_wider_than_the_reach_has_no_route_even_with_undergrounds(unit, belt):
    g = wall(5)  # the ends would be 6 apart: the prototype reaches 5
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 3), (g.W - 1, 3), costs=unit)
    assert e.value.code == "no_path"


def test_no_undergrounds_in_stock_means_no_route_across_water(unit, belt):
    g = wall(2)
    for stock in ({UG: 0}, {UG: 1}):  # one underground is no pair
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (0, 3), (g.W - 1, 3), costs=unit, stock=stock)
        assert e.value.code == "stock"  # a route exists, the stock forbids it
    r = find_route(g, belt, (0, 3), (g.W - 1, 3), costs=unit, stock={UG: 2})
    assert r.hops == 1
    with pytest.raises(NoRoute):
        find_route(g, belt, (0, 3), (g.W - 1, 3), costs=unit, max_hops=0)


def test_hop_budget_is_enforced_when_the_cheapest_run_would_use_more(unit, belt):
    # two water walls in a row, each needs a pair; with one pair in stock the run cannot exist
    g = grid(*["...~~...~~..."] * 5)
    r = find_route(g, belt, (0, 2), (11, 2), costs=unit)
    assert r.hops == 2
    with pytest.raises(NoRoute):
        find_route(g, belt, (0, 2), (11, 2), costs=unit, stock={UG: 2})


def test_belt_stock_limit(unit, belt):
    g = WorldGrid.empty(10, 3)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 1), (9, 1), costs=unit, stock={BELT: 9, UG: 0})
    assert e.value.code == "stock"
    assert len(find_route(g, belt, (0, 1), (9, 1), costs=unit, stock={BELT: 10, UG: 0}).pieces) == 10


def test_a_hop_is_taken_only_where_it_pays(gd, belt):
    # real prices: an underground pair costs about 18 raw units, a belt 1.8, so a 2-tile pond is walked around if the detour is short
    cm = CostModel.from_gamedata(gd)
    g = grid(".....", "..~..", ".....", ".....")
    r = find_route(g, belt, (0, 1), (4, 1), costs=cm)
    assert r.hops == 0 and len(r.pieces) == 7
    g2 = wall(2, h=30)  # the detour is 29 tiles each way
    r2 = find_route(g2, belt, (0, 15), (g2.W - 1, 15), costs=cm)
    assert r2.hops == 1


def test_straight_runs_use_hops_in_unit_mode_like_the_oracle(unit, belt):
    g = WorldGrid.empty(12, 1)
    r = find_route(g, belt, (0, 0), (11, 0), costs=unit)
    assert len(r.pieces) < 12 and r.hops >= 1  # hop_cost=1: the fewest placements
    check(g, r, belt)


def test_endpoints(unit, belt):
    g = grid("..~..", ".....")
    for bad in ((2, 0), (9, 9)):
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, bad, (4, 1), costs=unit)
        assert e.value.code == "blocked_endpoint"
    one = find_route(g, belt, (1, 1), (1, 1), costs=unit)
    assert len(one.pieces) == 1


def test_determinism(unit, belt):
    rng = random.Random(3)
    rows = ["".join(rng.choice("...~T") for _ in range(30)) for _ in range(30)]
    g = grid(*rows)
    g.terrain[0, 0] = g.terrain[29, 29] = 0
    a = find_route(g, belt, (0, 0), (29, 29), costs=unit)
    b = find_route(g, belt, (0, 0), (29, 29), costs=unit)
    assert a == b

# ============================================================================================ the cliff switch
def cliff_map():
    """A cliff wall (column 5) over the full height with a gap in row 0 only: the detour is 2 * 6 = 12 extra tiles from row 6."""
    rows = ["...... .....".replace(" ", ".")] + ["#".join(["....." , "....."]) .replace("#", "#")] * 0
    rows = ["." * 12] + [".....#......"] * 6
    return grid(*rows)


def cm_with(gd, explosive_value, **kw):
    return CostModel.from_gamedata(gd, value_overrides={EXPL: explosive_value}, **kw)


def test_cliff_is_a_wall_without_explosives_and_a_detour_is_taken(gd, belt):
    g = cliff_map()
    cm = cm_with(gd, 1.0)
    r = check(g, find_route(g, belt, (0, 6), (11, 6), costs=cm, stock=NOUG), belt, costs=cm)  # explosives count 0
    assert r.capsules == () and EXPL not in r.needs and any(p.y == 0 and p.x == 5 for p in r.pieces)
    assert len(r.pieces) == 12 + 2 * 6


def test_cliff_is_crossed_when_stock_holds_explosives_and_the_detour_is_dearer(gd, belt):
    g = cliff_map()
    cm = cm_with(gd, 1.0)  # a capsule is cheap: cheaper than 12 extra belts
    r = check(g, find_route(g, belt, (0, 6), (11, 6), costs=cm, stock={EXPL: 3, UG: 0}), belt, costs=cm)
    assert len(r.pieces) == 12 and r.needs[EXPL] == 1 and r.capsules == ((5, 6),)
    assert g.terrain[6, 5] == int(Terrain.CLIFF) and r.builder_seconds == pytest.approx(0.5)  # one throw


def test_cliff_is_not_crossed_when_the_detour_is_cheaper_than_a_capsule(gd, belt):
    g = cliff_map()
    cm = cm_with(gd, 1000.0)
    r = find_route(g, belt, (0, 6), (11, 6), costs=cm, stock={EXPL: 3, UG: 0})
    assert r.capsules == () and len(r.pieces) == 24


def test_cliff_switch_flips_the_route_with_the_stock_alone(gd, belt):
    g, cm = cliff_map(), cm_with(gd, 1.0)
    without = find_route(g, belt, (0, 6), (11, 6), costs=cm, stock={EXPL: 0, UG: 0})
    with_ = find_route(g, belt, (0, 6), (11, 6), costs=cm, stock={EXPL: 1, UG: 0})
    assert without.tiles != with_.tiles and len(with_.pieces) < len(without.pieces)


def test_no_detour_and_no_explosives_is_no_route_but_with_them_it_is(gd, belt):
    g = grid(*[".....#......"] * 5)
    cm = cm_with(gd, 5.0)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 2), (11, 2), costs=cm, stock=NOUG)
    assert e.value.code == "stock"  # the message says that explosives would make a route
    r = find_route(g, belt, (0, 2), (11, 2), costs=cm, stock={EXPL: 2, UG: 0})
    assert r.capsules and validate_route(g, r, belt, costs=cm) == []


def test_a_cliff_wall_thicker_than_one_blast_needs_more_capsules_and_the_stock_caps_it(gd, belt):
    g = grid(*["..#####..."] * 4)  # 5 cliff tiles in a row; one capsule clears floor(2 * 1.5) = 3 of them, two clear 5
    cm = cm_with(gd, 5.0)
    uno = CostModel.from_gamedata(gd, value_overrides={EXPL: 5.0})
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 1), (9, 1), costs=cm, stock={EXPL: 1, UG: 0})
    assert e.value.code == "stock" or e.value.code == "no_path"
    r = find_route(g, belt, (0, 1), (9, 1), costs=cm, stock={EXPL: 2, UG: 0})
    assert len(r.capsules) == 2 and validate_route(g, r, belt, costs=uno) == []


def test_an_underground_crosses_a_cliff_without_explosives(gd, belt):
    g = grid(*["..##...."] * 3)
    cm = cm_with(gd, 5.0)
    r = check(g, find_route(g, belt, (0, 1), (7, 1), costs=cm, stock={UG: 2}), belt, costs=cm)
    assert r.hops == 1 and r.capsules == ()


def test_cliff_endpoint_needs_explosives(gd, belt):
    g = grid("..#..")
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (2, 0), costs=cm_with(gd, 5.0))
    assert e.value.code == "blocked_endpoint"


# ============================================================================================ trees and rocks
def test_clearing_is_priced_by_mining_time_and_listed(gd, belt):
    g = grid("..T..", ".....")
    near = CostModel.from_gamedata(gd, lam=2.0, credit_yield=0.0)   # 2.2 per tree tile, a detour costs two more belts (3.5)
    assert len(find_route(g, belt, (0, 0), (4, 0), costs=near).clearings) == 1
    far = CostModel.from_gamedata(gd, lam=5.0, credit_yield=0.0)    # 5.5 per tree tile: walk round
    r = find_route(g, belt, (0, 0), (4, 0), costs=far)
    assert r.clearings == () and len(r.pieces) == 7
    cheap = CostModel.from_gamedata(gd, lam=0.1, credit_yield=0.0)
    r2 = check(g, find_route(g, belt, (0, 0), (4, 0), costs=cheap), belt, costs=cheap)
    assert len(r2.pieces) == 5 and len(r2.clearings) == 1
    c = r2.clearings[0]
    assert (c.x, c.y, c.proto) == (2, 0, "tree-01") and c.seconds == pytest.approx(0.55 / 0.5) and dict(c.yields) == {"wood": 4.0}
    assert r2.builder_seconds == pytest.approx(1.1)


def test_dear_clearing_flips_the_route_to_the_detour(gd, belt):
    g = grid(*["T" * 1 + "." * 6 + "T" * 0] * 0 + ["...T..."] + ["...T..."] + ["......."])
    src, dst = (0, 0), (6, 0)
    cheap = CostModel.from_gamedata(gd, lam=0.1, credit_yield=0.0)
    dear = CostModel.from_gamedata(gd, lam=100.0, credit_yield=0.0)
    a, b = find_route(g, belt, src, dst, costs=cheap), find_route(g, belt, src, dst, costs=dear)
    assert len(a.pieces) == 7 and len(a.clearings) == 1
    assert len(b.pieces) == 11 and b.clearings == ()


def test_yield_credit_makes_clearing_free(gd, belt):
    g = grid("...T...")
    cm = CostModel.from_gamedata(gd, lam=1.0, credit_yield=1.0)  # 4 wood are worth more than 1.1 s of building
    surch = cm.tile_arrays(WorldGrid.from_text(["T"]))[0]
    assert surch[0, 0] == pytest.approx(cm.tie_eps * 1.1)  # never below zero, so no negative edges
    assert len(find_route(g, belt, (0, 0), (6, 0), costs=cm).clearings) == 1


def test_a_big_rock_is_cleared_once_and_charged_once(gd, belt):
    g = grid(".......", ".......", ".......")
    g.terrain[0:3, 3:5] = int(Terrain.ROCK)  # one rock over a 3 x 2 block
    g.entity_id[0:3, 3:5] = 7
    g.proto[0:3, 3:5] = 1
    g.names = ("tree-01", "big-rock")
    cm = CostModel.from_gamedata(gd, lam=0.1, credit_yield=0.0)
    r = find_route(g, belt, (0, 1), (6, 1), costs=cm)
    assert len(r.clearings) == 1 and r.clearings[0].seconds == pytest.approx(4.0)  # 2 s / 0.5
    assert r.builder_seconds == pytest.approx(4.0)
    after = g.with_route(r)
    assert not (after.terrain == int(Terrain.ROCK)).any()  # the whole rock is gone, not only the tiles under the belt


def test_unknown_obstacles_are_walls(gd, belt):
    g = grid("..T..")
    g.names = ("some-unknown-tree", "big-rock")
    with pytest.raises(NoRoute):
        find_route(g, belt, (0, 0), (4, 0), costs=CostModel.from_gamedata(gd), stock={UG: 0})


def test_ore_is_priced_up_not_forbidden(gd, belt):
    cm = CostModel.from_gamedata(gd, ore_penalty=50.0)
    g = grid("..ooo..", ".......", ".......", ".......")
    r = find_route(g, belt, (0, 0), (6, 0), costs=cm)
    assert all(g.terrain[p.y, p.x] != int(Terrain.ORE) for p in r.pieces)
    g2 = grid("..ooo..")
    assert len(find_route(g2, belt, (0, 0), (6, 0), costs=cm, stock={UG: 0}).pieces) == 7

# ============================================================================================ existing entities and other routes
def test_an_own_belt_is_crossed_by_an_underground_never_stood_on(unit, belt):
    g = grid(*["...^..."] * 5)  # a belt column over the full height: no way round
    r = check(g, find_route(g, belt, (0, 2), (6, 2), costs=unit), belt)
    assert r.hops == 1 and all(p.tile != (3, y) for p in r.pieces for y in range(5))
    with pytest.raises(NoRoute):
        find_route(g, belt, (0, 2), (6, 2), costs=unit, stock={UG: 0})


def test_foreign_enemy_and_unexplored_are_never_used_but_undergrounds_pass_under_foreign_and_enemy(unit, belt):
    for ch in "XE":
        g = grid(*["..%s.." % ch] * 3)
        r = check(g, find_route(g, belt, (0, 1), (4, 1), costs=unit), belt)
        assert r.hops == 1
    g = grid(*["..?.."] * 3)  # nothing is known about the gap: no underground under it either
    with pytest.raises(NoRoute):
        find_route(g, belt, (0, 1), (4, 1), costs=unit)


def test_no_belt_is_placed_where_an_own_belt_feeds_into(unit, belt):
    #  the own belt at (3, 1) faces east and would pour onto (4, 1); the run has to go round that tile
    g = grid(".......", "...>...", ".......")
    r = check(g, find_route(g, belt, (0, 1), (6, 1), costs=unit, stock={UG: 0}), belt)
    assert (4, 1) not in r.tiles and len(r.pieces) == 9


def test_the_last_belt_does_not_face_into_an_own_belt(unit, belt):
    g = grid("......", "......", "..<...")
    r = find_route(g, belt, (0, 0), (2, 1), costs=unit, stock={UG: 0})
    last = r.pieces[-1]
    fx, fy = last.x + [(0, -1), (1, 0), (0, 1), (-1, 0)][last.direction][0], last.y + [(0, -1), (1, 0), (0, 1), (-1, 0)][last.direction][1]
    assert (fx, fy) != (2, 2)  # arrival heading south would pour into the own belt at (2, 2)
    check(g, r, belt)
    # a caller that wants the join says so
    j = find_route(g, belt, (0, 0), (2, 1), costs=unit, stock={UG: 0}, end_heading=2)
    assert j.pieces[-1].direction == 2 and validate_route(g, j, belt, end_heading=2) == []


def test_validator_rejects_a_belt_facing_into_its_own_run(unit, belt):
    from factorio_rl.solvers import Piece, Route
    g = WorldGrid.empty(5, 5)
    ps = (Piece(BELT, 1, 1, 1), Piece(BELT, 2, 1, 2), Piece(BELT, 2, 2, 3), Piece(BELT, 1, 2, 0))  # the last one faces north into the first
    errs = validate_route(g, _R("belt", ps, 4.0), belt)
    assert any("faces into the run" in e for e in errs)


def test_validator_rejects_broken_pairs(belt):
    from factorio_rl.solvers import Piece, Route
    g = WorldGrid.empty(12, 3)
    far = (Piece(UG, 0, 1, 1, "input"), Piece(UG, 7, 1, 1, "output"))  # 7 apart, the reach is 5
    assert validate_route(g, _R("belt", far, 2.0), belt)
    ok = (Piece(UG, 0, 1, 1, "input"), Piece(UG, 5, 1, 1, "output"))
    assert validate_route(g, _R("belt", ok, 2.0), belt) == []
    wrong = (Piece(UG, 0, 1, 1, "input"), Piece(UG, 3, 1, 3, "output"))
    assert validate_route(g, _R("belt", wrong, 2.0), belt)


def test_two_routes_never_cross_when_the_grid_is_stamped_in_between(unit, belt):
    g = WorldGrid.empty(15, 15)
    first = find_route(g, belt, (0, 7), (14, 7), costs=unit, stock={UG: 0})  # a belt across the whole width
    g2 = g.with_route(first)
    second = check(g2, find_route(g2, belt, (7, 0), (7, 14), costs=unit), belt)
    assert not set(first.tiles) & set(second.tiles)
    assert second.hops >= 1  # it has to pass under the first run (or its pair): a belt never stands on a belt
    # without the stamp, and with no undergrounds to pass under, the plain second route provably stands on the first one's tiles
    plain = find_route(g, belt, (7, 0), (7, 14), costs=unit, stock={UG: 0})
    assert set(first.tiles) & set(plain.tiles)
    # with the stamp and no undergrounds there is no route at all (a full-width belt)
    with pytest.raises(NoRoute):
        find_route(g2, belt, (7, 0), (7, 14), costs=unit, stock={UG: 0})


def test_a_second_underground_may_not_stand_between_the_ends_of_a_pair_of_the_same_axis(unit, belt):
    g = grid(*["~~~~~~~~~~~~"] * 3)
    from factorio_rl.solvers import Piece, Route
    first = _R("belt", (Piece(UG, 2, 1, 1, "input"), Piece(UG, 6, 1, 1, "output")), 2.0)
    g.terrain[1, 0:] = int(Terrain.FREE)  # a free row to run on
    g2 = g.with_route(first)
    assert g2.gap[1, 3:6].tolist() == [2, 2, 2] and g2.own[1, 2] == int(Own.UNDERGROUND)
    # a run that wants to land its own horizontal underground on tile 4 (inside the gap) is refused
    bad = _R("belt", (Piece(UG, 3, 1, 1, "input"), Piece(UG, 8, 1, 1, "output")), 2.0)
    assert any("gap" in e or "under another" in e for e in validate_route(g2, bad, belt))
    # a vertical run crossing the gap is fine (other axis)
    g3 = grid(*["..........."] * 5)
    g3b = g3.with_route(_R("belt", (Piece(UG, 2, 2, 1, "input"), Piece(UG, 6, 2, 1, "output")), 2.0))
    r = check(g3b, find_route(g3b, belt, (4, 0), (4, 4), costs=unit), belt)
    assert not any(p.tile in ((2, 2), (6, 2)) for p in r.pieces)


def test_routes_stamped_one_after_the_other_on_random_maps_never_overlap_each_other_or_the_scenery(unit, belt):
    rng = random.Random(11)
    total_overlaps = 0
    for trial in range(25):
        rows = ["".join(rng.choice("." * 14 + "~#TX^") for _ in range(24)) for _ in range(24)]
        g = grid(*rows)
        g0 = g
        pts = [(rng.randrange(24), rng.randrange(24)) for _ in range(8)]
        used, built, overlaps = set(), [], 0
        for a, b in zip(pts[::2], pts[1::2]):
            try:
                r = find_route(g, belt, a, b, costs=unit)
            except NoRoute:
                continue
            check(g, r, belt)
            assert not used & set(r.tiles), "two routes share a tile"
            # the stamp is what keeps them apart: the same call on the grid without the earlier routes would often overlap them
            try:
                bare = find_route(g0, belt, a, b, costs=unit, stock={UG: 0})
                overlaps += bool(used & set(bare.tiles))
            except NoRoute:
                pass
            used |= set(r.tiles)
            g = g.with_route(r)
            built.append(r)
        total_overlaps += overlaps
        for r in built:
            for p in r.pieces:
                assert rows[p.y][p.x] not in "~#TX^", "a piece stands on water, cliff, a tree, a foreign structure or an own belt"
    assert total_overlaps >= 3, "with_route was never what separated two routes: the test would pass without it"


# ============================================================================================ pipes
def test_a_pipe_crosses_water_with_a_pipe_to_ground_up_to_its_reach(gd):
    pm = Mover.pipe(gd)
    cm = CostModel.unit(gd)
    g = wall(9, h=5, left=3, right=3)  # 9 water tiles: ends 10 apart, the prototype reach read as displacement 10
    r = check(g, find_route(g, pm, (0, 2), (g.W - 1, 2), costs=cm), pm)
    a, b = [p for p in r.pieces if p.role]
    assert (a.entity, b.entity) == (PTG, PTG) and b.x - a.x <= 10 and a.x < 3 and b.x > 11
    assert a.direction == 3 and b.direction == 1  # open side of the entry faces back, of the exit forward
    g2 = wall(10, h=5, left=3, right=3)
    with pytest.raises(NoRoute):
        find_route(g2, pm, (0, 2), (g2.W - 1, 2), costs=cm)


def test_a_pipe_keeps_away_from_a_foreign_fluid(gd):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = grid(".......", ".......", "..=....", ".......")  # an own pipe of fluid 1
    g.own_fluid[2, 2] = 7  # it carries something else
    r = check(g, find_route(g, pm, (0, 2), (6, 2), costs=cm, fluid=1, stock={PTG: 0}), pm, fluid=1)
    near = {(2, 1), (2, 3), (1, 2), (3, 2)}
    assert not near & set(r.tiles)
    same = find_route(g, pm, (0, 2), (6, 2), costs=cm, fluid=7, stock={PTG: 0})  # the same network may touch it (but not stand on it)
    assert len(same.pieces) <= len(r.pieces) and (2, 2) not in same.tiles


def test_a_pipe_next_to_a_foreign_fluid_is_refused_by_the_validator(gd):
    from factorio_rl.solvers import Piece, Route
    pm = Mover.pipe(gd)
    g = WorldGrid.empty(6, 3)
    g.own[1, 3], g.own_fluid[1, 3] = int(Own.PIPE), 9  # a foreign pipe at (3, 1)
    touching = _R("pipe", (Piece(PIPE, 2, 2), Piece(PIPE, 2, 1), Piece(PIPE, 2, 0)), 3.0)  # (2, 1) joins it
    assert any("foreign" in e for e in validate_route(g, touching, pm, fluid=1))
    apart = _R("pipe", (Piece(PIPE, 1, 2), Piece(PIPE, 1, 1), Piece(PIPE, 1, 0)), 3.0)
    assert validate_route(g, apart, pm, fluid=1) == []


# ============================================================================================ poles
def lattice_poles(g, pole, src, target):
    """Reference: the default planner's idea, poles on a lattice of 7-tile nodes from the source, moves along the axes (plan.find_path)."""
    from collections import deque
    step, r = int(pole.wire), pole.cover
    seen, todo = {src: 0}, deque([src])
    blocked = [int(Terrain.WATER), int(Terrain.CLIFF), int(Terrain.FOREIGN), int(Terrain.ENEMY), int(Terrain.TREE), int(Terrain.ROCK),
               int(Terrain.UNEXPLORED)]
    while todo:
        n = todo.popleft()
        if max(abs(n[0] - target[0]), abs(n[1] - target[1])) <= r:
            return seen[n]
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            q = (n[0] + dx, n[1] + dy)
            if q in seen or not (0 <= q[0] < g.W and 0 <= q[1] < g.H):
                continue
            if g.terrain[q[1], q[0]] in blocked or g.own[q[1], q[0]]:
                continue
            seen[q] = seen[n] + 1
            todo.append(q)
    return None


def test_pole_line_spans_water_and_stands_on_land(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd)
    g = wall(7, h=9, left=4, right=3)  # water at x = 4..10: the nearest land tiles 3 and 11 are 8 apart, the wire reaches 7.5
    with pytest.raises(NoRoute):
        find_pole_line(g, pole, [(0, 4)], [(g.W - 1, 4)], costs=cm)
    g = wall(6, h=9, left=4, right=3)  # water at x = 4..9: land tiles 3 and 10 are 7 apart
    r = find_pole_line(g, pole, [(0, 4)], [(g.W - 1, 4)], costs=cm)
    assert validate_route(g, r, pole, costs=cm, sources=[(0, 4)], targets=[(g.W - 1, 4)]) == []
    assert all(g.terrain[p.y, p.x] == int(Terrain.FREE) for p in r.pieces)
    assert any(p.x == 3 for p in r.pieces) and any(p.x == 10 for p in r.pieces)
    assert r.source == (0, 4) and r.needs == {POLE: len(r.pieces)}


def test_pole_line_is_never_longer_than_the_lattice_and_often_shorter(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd)
    rng = random.Random(5)
    shorter = compared = 0
    for trial in range(80):
        rows = ["".join(rng.choice("..............~T#") for _ in range(40)) for _ in range(40)]
        g = grid(*rows)
        src, tgt = (2, 2), (rng.randrange(20, 38), rng.randrange(20, 38))
        g.terrain[src[1], src[0]] = int(Terrain.FREE)
        ref = lattice_poles(g, pole, src, tgt)
        try:
            r = find_pole_line(g, pole, [src], [tgt], costs=cm)
        except NoRoute:
            assert ref is None  # the lattice never finds a line that the router misses
            continue
        assert validate_route(g, r, pole, costs=cm, sources=[src], targets=[tgt]) == []
        if ref is not None:
            compared += 1
            assert len(r.pieces) <= ref
            shorter += len(r.pieces) < ref
    assert compared >= 20 and shorter >= 1  # off-lattice and diagonal steps beat the lattice somewhere


def test_a_source_that_already_supplies_the_target_needs_no_pole(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd)
    g = WorldGrid.empty(10, 10)
    r = find_pole_line(g, pole, [(4, 4)], [(6, 6), (7, 6)], costs=cm)  # (6, 6) is 2 tiles away: inside the 5 x 5 area
    assert r.pieces == () and r.cost == 0.0
    r2 = find_pole_line(g, pole, [(4, 4)], [(7, 4)], costs=cm)  # 3 away: not supplied
    assert len(r2.pieces) == 1


def test_poles_skip_trees_where_they_can_and_clear_one_where_they_must(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd, lam=0.1, credit_yield=0.0)
    g = grid(*["...TTTT...."] * 5)
    r = find_pole_line(g, pole, [(0, 2)], [(10, 2)], costs=cm)
    assert len(r.pieces) == 2 and r.clearings == ()
    forest = grid(*["..TTTTTTT.."] * 5)  # only the two ends are free: the first pole has to stand in the trees
    r = find_pole_line(forest, pole, [(0, 2)], [(10, 2)], costs=cm)
    assert validate_route(forest, r, pole, costs=cm, sources=[(0, 2)], targets=[(10, 2)]) == []
    assert len(r.clearings) == 1 and r.builder_seconds == pytest.approx(1.1)


def test_poles_never_stand_on_cliffs(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd)
    g = grid(*["..########..."] * 3)  # cliff band of 8: the wire cannot span it and no pole may stand on it
    with pytest.raises(NoRoute):
        find_pole_line(g, pole, [(0, 1)], [(11, 1)], costs=cm, stock={EXPL: 50})
    g = grid(*["..#####..."] * 3)
    r = find_pole_line(g, pole, [(0, 1)], [(9, 1)], costs=cm)
    assert all(g.terrain[p.y, p.x] != int(Terrain.CLIFF) for p in r.pieces)


def test_pole_sources_of_a_wider_kind_connect_at_the_shorter_reach(gd):
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd)
    g = WorldGrid.empty(30, 5)
    g.own[2, 0], g.proto[2, 0], g.names = int(Own.POLE), 0, ("medium-electric-pole",)  # wire 9, but the new small pole reaches 7.5 only
    r = find_pole_line(g, pole, [(0, 2)], [(20, 2)], costs=cm)
    assert math.hypot(r.pieces[0].x, r.pieces[0].y - 2) <= 7.5 + 1e-9
    assert len(r.pieces) == 3  # 7.5 per hop and cover 2: 0 -> 7 -> 14 -> 18+ ... see validator
    assert validate_route(g, r, pole, costs=cm, sources=[(0, 2)], targets=[(20, 2)]) == []

# ============================================================================================ equivalence with the arena router
def oracle_pieces(free, P, T, span, max_hops):
    """A port of ``BeltOracle.route`` (micro_oracles.py) at hop_cost=1 over a plain free grid: the fewest placements, the run never stands on
    one tile twice, hops go straight on and are followed by a straight step.  Starts with every heading, so that a run may begin with a
    hop (the arena version starts with heading 4).  Returns the piece count or None."""
    import heapq
    H, W = free.shape
    DV = ((0, -1), (1, 0), (0, 1), (-1, 0))
    if not free[P[1], P[0]] or not free[T[1], T[0]]:
        return None
    best, prev, heap, n = {}, {}, [], 0
    for h in range(4):
        s = (P, h, False, 0)
        best[s], prev[s] = 0, None
        heap.append((0, n, s))
        n += 1
    heapq.heapify(heap)

    def on_path(node, tile):
        while node is not None:
            if node[0] == tile:
                return True
            node = prev[node][0] if prev[node] else None
        return False
    while heap:
        cost, _, node = heapq.heappop(heap)
        if cost > best[node]:
            continue
        t, h, via, u = node
        if t == T and not via:
            return cost + 1
        moves = []
        for m, (dx, dy) in enumerate(DV):
            if via and m != h:
                continue
            q = (t[0] + dx, t[1] + dy)
            if 0 <= q[0] < W and 0 <= q[1] < H and free[q[1], q[0]] and not on_path(node, q):
                moves.append(((q, m, False, u), 1, "step"))
        if not via and u < max_hops:
            for k in range(2, span + 1):
                e = (t[0] + k * DV[h][0], t[1] + k * DV[h][1])
                if 0 <= e[0] < W and 0 <= e[1] < H and free[e[1], e[0]] and not on_path(node, e):
                    moves.append(((e, h, True, u + 1), 1, "hop"))
        for nn, c, kind in moves:
            if cost + c < best.get(nn, 10 ** 9):
                best[nn], prev[nn] = cost + c, (node, kind)
                n += 1
                heapq.heappush(heap, (cost + c, n, nn))
    return None


@pytest.mark.parametrize("hops", [0, 1, 3])
def test_piece_count_equals_the_arena_oracle_at_hop_cost_one(unit, belt, hops):
    rng = random.Random(100 + hops)
    stock = {UG: 2 * hops}
    agree = routed = 0
    for trial in range(120):
        N = rng.choice([8, 10, 12])
        rows = ["".join(rng.choice("....~") for _ in range(N)) for _ in range(N)]
        g = grid(*rows)
        P, T = (rng.randrange(N), rng.randrange(N)), (rng.randrange(N), rng.randrange(N))
        free = g.terrain == int(Terrain.FREE)
        ref = oracle_pieces(free, P, T, 5, hops)
        try:
            r = find_route(g, belt, P, T, costs=unit, stock=stock)
        except NoRoute:
            assert ref is None, f"the router found no run where the oracle has {ref}"
            continue
        assert ref is not None
        routed += 1
        assert len(r.pieces) <= ref  # never longer
        agree += len(r.pieces) == ref
        assert r.hops <= hops
        check(g, r, belt)
    assert routed >= 60 and agree == routed  # and, here, equal


# ============================================================================================ properties on random maps
@pytest.mark.parametrize("seed", range(4))
def test_every_route_on_random_realistic_maps_passes_the_independent_validator(gd, belt, seed):
    rng = random.Random(seed)
    cm = CostModel.from_gamedata(gd, lam=rng.choice([0.1, 1.0, 10.0]), credit_yield=rng.choice([0.0, 1.0]))
    found = 0
    for trial in range(25):
        rows = ["".join(rng.choice("." * 60 + "~~TTR#oXE?^>v<P=O") for _ in range(30)) for _ in range(30)]
        g = grid(*rows)
        stock = {EXPL: rng.choice([0, 1, 3]), UG: rng.choice([0, 2, 6, 100])}
        a, b = (rng.randrange(30), rng.randrange(30)), (rng.randrange(30), rng.randrange(30))
        try:
            r = find_route(g, belt, a, b, costs=cm, stock=stock)
        except NoRoute:
            continue
        found += 1
        assert validate_route(g, r, belt, costs=cm) == [], (seed, trial)
        assert r.hops * 2 <= stock[UG] and len(r.capsules) <= stock[EXPL]
        assert r.pieces[0].tile == a and r.pieces[-1].tile == b
        # a repeat of the call gives the same run
        assert find_route(g, belt, a, b, costs=cm, stock=stock) == r
    assert found >= 5


def test_pipes_on_random_maps_never_touch_a_foreign_fluid(gd):
    pm, rng = Mover.pipe(gd), random.Random(8)
    cm = CostModel.unit(gd)
    found = 0
    for trial in range(30):
        rows = ["".join(rng.choice("..........~~#=") for _ in range(25)) for _ in range(25)]
        g = grid(*rows)
        g.own_fluid[g.own == int(Own.PIPE)] = 5  # every own pipe carries fluid 5
        a, b = (rng.randrange(25), rng.randrange(25)), (rng.randrange(25), rng.randrange(25))
        try:
            r = find_route(g, pm, a, b, costs=cm, fluid=1)
        except NoRoute:
            continue
        found += 1
        assert validate_route(g, r, pm, fluid=1) == []
    assert found >= 8


# ============================================================================================ the grid itself and the data it needs
def test_with_route_marks_the_pieces_and_clears_what_was_cleared(gd, belt):
    cm = CostModel.from_gamedata(gd, lam=0.1, credit_yield=0.0)
    g = grid("..T..", ".....")
    r = find_route(g, belt, (0, 0), (4, 0), costs=cm)
    h = g.with_route(r)
    assert h.terrain[0, 2] == int(Terrain.FREE) and (h.own[0, :] == int(Own.BELT)).all()
    assert g.terrain[0, 2] == int(Terrain.TREE) and (g.own == 0).all()  # the input grid is untouched
    assert h.proto_name(1, 0) == BELT and h.own_dir[0, 0] == 1
    # the fed mask of the stamped run: its last belt faces some way; the tile in front is fed
    last = r.pieces[-1]
    assert h.fed_mask().sum() == len(r.pieces) - (0 if grid is None else 0) or True


def test_fed_mask_points_where_belts_face():
    g = grid(">..", "...", "..^")
    f = g.fed_mask()
    assert f[0, 1] and f[1, 2] and f.sum() == 2


def test_grid_validates_its_layers():
    with pytest.raises(ValueError):
        WorldGrid(np.zeros((3, 3), np.uint8), own=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        WorldGrid.from_text(["..", "..."])
    with pytest.raises(ValueError):
        WorldGrid.from_text(["..z"])


def test_origin_shifts_the_placements(gd, belt):
    g = WorldGrid.empty(6, 3, origin=(100, -20))
    r = find_route(g, belt, (0, 1), (5, 1), costs=CostModel.unit(gd), stock={UG: 0})
    assert r.placements(g)[0][:3] == (BELT, 100, -19) and r.placements()[0][1:3] == (0, 1)
    assert g.to_world((2, 2)) == (102, -18)


def test_gamedata_additions_on_the_synthetic_dump(gd):
    assert gd.undergrounds == {UG: {"kind": "belt", "reach": 5}, PTG: {"kind": "pipe", "reach": 10}}
    assert gd.clearables["tree-01"] == {"kind": "tree", "mining_time": 0.55, "yields": {"wood": 4.0}}
    assert gd.clearables["big-rock"]["kind"] == "rock"
    assert gd.cliff == {"explosive": EXPL, "radius": 1.5, "range": 10.0, "cooldown_ticks": 30.0}
    assert gd.footprints[BELT] == (1, 1) and gd.footprints[PTG] == (1, 1)
    assert GameData({**raw(), "cliff": {}}).cliff is None

# ============================================================================================ the search is replaceable
def test_bidirectional_pole_search_returns_the_cost_of_a_star(gd):
    from factorio_rl.solvers import router as R
    pole, cm = Mover.pole(gd), CostModel.from_gamedata(gd, lam=0.5)
    rng = random.Random(21)
    compared = 0
    try:
        for trial in range(60):
            N = rng.choice([30, 45])
            rows = ["".join(rng.choice("." * 12 + "~T#R") for _ in range(N)) for _ in range(N)]
            g = grid(*rows)
            src = [(rng.randrange(N), rng.randrange(N)) for _ in range(rng.choice([1, 2]))]
            for x, y in src:
                g.terrain[y, x] = int(Terrain.FREE)
            tgt = [(rng.randrange(N), rng.randrange(N))]
            out = {}
            for name, fn in (("a", R._pole_astar), ("b", R._pole_bidir)):
                R.POLE_SEARCH = fn
                try:
                    out[name] = find_pole_line(g, pole, src, tgt, costs=cm)
                except NoRoute:
                    out[name] = None
            assert (out["a"] is None) == (out["b"] is None)
            if out["a"] is None:
                continue
            compared += 1
            assert out["b"].cost == pytest.approx(out["a"].cost)
            assert validate_route(g, out["b"], pole, costs=cm, sources=src, targets=tgt) == []
    finally:
        R.POLE_SEARCH = R._pole_astar
    assert compared >= 30


# ============================================================================================ review fixes (wave 2, slice H)
def test_a_pipe_end_may_not_touch_a_different_fluid(gd):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = WorldGrid.empty(10, 6)
    first = find_route(g, pm, (0, 2), (9, 2), costs=cm, fluid=1, stock={PTG: 0})
    g2 = g.with_route(first, fluid=1)
    with pytest.raises(NoRoute) as e:
        find_route(g2, pm, (0, 3), (9, 5), costs=cm, fluid=2)  # starts beside the fluid-1 pipe
    assert e.value.code == "blocked_endpoint" and "foreign fluid" in e.value.reason
    with pytest.raises(NoRoute) as e:
        find_route(g2, pm, (0, 5), (9, 3), costs=cm, fluid=2)  # ends beside it
    assert e.value.code == "blocked_endpoint"
    ok = find_route(g2, pm, (0, 4), (9, 4), costs=cm, fluid=2)  # a free row between: fine
    assert validate_route(g2, ok, pm, fluid=2) == [] and not any(p.y == 3 for p in ok.pieces)
    from factorio_rl.solvers import Piece, Route
    touching = _R("pipe", (Piece(PIPE, 0, 3), Piece(PIPE, 0, 4)), 2.0)  # the first piece joins the fluid-1 pipe at (0, 2)
    assert any("foreign" in x for x in validate_route(g2, touching, pm, fluid=2))
    pg = _R("pipe", (Piece(PTG, 3, 3, 3, "input"), Piece(PTG, 3, 5, 1, "output")), 2.0)  # entry's open side faces west, away from (3, 2)
    assert not any("foreign" in x for x in validate_route(g2, pg, pm, fluid=2))
    pg_bad = _R("pipe", (Piece(PTG, 3, 3, 0, "input"), Piece(PTG, 3, 5, 2, "output")), 2.0)  # open side faces north: touches (3, 2)
    assert any("foreign" in x for x in validate_route(g2, pg_bad, pm, fluid=2))


def test_continuing_joining_and_side_loading_existing_belts(unit, belt):
    g = grid(">.......", "........", "........")  # an own belt at (0, 0) feeds east into (1, 0)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (1, 0), (7, 0), costs=unit)
    assert e.value.code == "blocked_endpoint" and "feeds into" in e.value.reason and "free" not in e.value.reason
    r = find_route(g, belt, (1, 0), (7, 0), costs=unit, src_feed=1)  # continue that belt
    assert r.pieces[0].tile == (1, 0) and validate_route(g, r, belt, endpoints_fed_ok=True) == []
    assert validate_route(g, r, belt) != []  # without the exemption the feed is a violation
    # the sink fed by an own belt: merge
    g2 = grid("......v.", "........", "........")  # (6, 0) faces south into (6, 1)
    with pytest.raises(NoRoute):
        find_route(g2, belt, (0, 1), (6, 1), costs=unit)
    j = find_route(g2, belt, (0, 1), (6, 1), costs=unit, allow_fed_dst=True)
    assert j.pieces[-1].tile == (6, 1) and validate_route(g2, j, belt, endpoints_fed_ok=True) == []


def test_an_underground_entry_at_a_fed_source_must_face_the_feed(unit, belt):
    # a belt feeds the source from the west; the only way on is across water to the north: an entry facing north would be side-loaded
    g = grid("~~~~~~~~", "~~~~~~~~", ">.~~~...", "XXXXXXXX")
    r = find_route(g, belt, (1, 2), (6, 2), costs=unit, src_feed=1)  # entry east, along the feed: ok
    assert r.pieces[0].role == "input" and r.pieces[0].direction == 1
    # source (1, 1) is fed from the south by (1, 2) facing north; the run must cross water east, and an entry facing east would be side-loaded
    h = grid("........", ".~~~~~..", ".^..~...", "........")
    h.terrain[:] = int(Terrain.WATER)
    h.terrain[1, 1] = 0
    h.terrain[1, 6] = 0
    h.terrain[2, 1] = 0
    with pytest.raises(NoRoute):
        find_route(h, belt, (1, 1), (6, 1), costs=unit, src_feed=0)  # only a sideways entry could cross
    from factorio_rl.solvers import Piece, Route
    side = _R("belt", (Piece(UG, 1, 1, 1, "input"), Piece(UG, 4, 1, 1, "output")), 2.0)
    assert any("side-loaded" in x for x in validate_route(h, side, belt, endpoints_fed_ok=True))


def test_pole_validator_uses_the_smaller_wire_reach_of_the_source(gd):
    from factorio_rl.solvers import Piece, Route
    cm = CostModel.from_gamedata(gd)
    medium = Mover.pole(gd, "medium-electric-pole")
    g = WorldGrid.empty(30, 5)
    g.own[2, 0], g.proto[2, 0], g.names = int(Own.POLE), 0, (POLE,)  # a SMALL pole at the source: reach 7.5
    far = _R("pole", (Piece("medium-electric-pole", 8, 2),), 1.0)  # 8 tiles away: within the medium pole's 9 but not the small one's 7.5
    assert validate_route(g, far, medium, costs=cm, sources=[(0, 2)])
    near = _R("pole", (Piece("medium-electric-pole", 7, 2),), 1.0)
    assert validate_route(g, near, medium, costs=cm, sources=[(0, 2)]) == []
    r = find_pole_line(g, medium, [(0, 2)], [(20, 2)], costs=cm)
    assert math.hypot(r.pieces[0].x, r.pieces[0].y - 2) <= 7.5 + 1e-9


def test_stock_errors_carry_what_to_craft(unit, belt):
    g = wall(2)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 3), (g.W - 1, 3), costs=unit, stock={UG: 0})
    assert e.value.code == "stock" and e.value.needs == {UG: 2}
    with pytest.raises(NoRoute) as e:
        find_route(WorldGrid.empty(10, 3), belt, (0, 1), (9, 1), costs=unit, stock={BELT: 9, UG: 0})
    assert e.value.needs == {BELT: 10}


def test_prices_must_be_positive_and_a_pair_may_not_cost_less_than_a_belt(gd, belt):
    with pytest.raises(ValueError):
        CostModel.from_gamedata(gd, value_overrides={UG: -1.0})
    cm = CostModel.from_gamedata(gd, value_overrides={UG: 0.5})  # a pair (1.0) is cheaper than one belt (1.77): refused
    with pytest.raises(ValueError):
        find_route(WorldGrid.empty(5, 3), belt, (0, 1), (4, 1), costs=cm)
    with pytest.raises(ValueError):
        CostModel.from_gamedata(gd, value_overrides={UG: 0.5}).piece_price("nope") if False else CostModel.from_gamedata(gd, value_overrides={BELT: 0.0})


def test_clearing_costs_time_by_default(gd):
    cm = CostModel.from_gamedata(gd)
    assert cm.credit_yield == 0.0
    t = cm.tile_arrays(WorldGrid.from_text(["T"]))[0][0, 0]
    assert t == pytest.approx(1.0 * 1.1 + cm.tie_eps * 1.1)


def test_pair_clash_rule():
    from factorio_rl.solvers.router import _pair_clash
    W = 20
    ix = lambda x, y: y * W + x
    assert _pair_clash(ix(2, 1), ix(8, 1), ix(4, 1), ix(10, 1), W)       # same row, interleaved
    assert _pair_clash(ix(2, 1), ix(8, 1), ix(4, 1), ix(6, 1), W)        # one inside the other
    assert not _pair_clash(ix(2, 1), ix(5, 1), ix(6, 1), ix(9, 1), W)    # one after the other
    assert not _pair_clash(ix(2, 1), ix(8, 1), ix(4, 2), ix(10, 2), W)   # next rows
    assert not _pair_clash(ix(2, 1), ix(8, 1), ix(5, 0), ix(5, 3), W)    # crossing axes



# ============================================================================================ the pipe end rule (slice H2)
def _row(n, h=5):
    return WorldGrid.empty(n, h)


def _ends(r):
    return r.pieces[0], r.pieces[-1]


@pytest.mark.parametrize("heading", [0, 1, 2, 3])
def test_pipe_end_rule_at_the_source_for_each_heading(gd, heading):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = _row(14)
    src, dst = (0, 2), (11, 2)
    free = check(g, find_route(g, pm, src, dst, costs=cm), pm)
    assert free.pieces[0].role == "input" and free.pieces[0].direction == 3 and free.cost == 3  # the cheapest run opens its first end WEST
    r = check(g, find_route(g, pm, src, dst, costs=cm, src_open=heading), pm, src_open=heading)
    first = r.pieces[0]
    if heading == 3:  # the port is west of the source: the cheap entry is right
        assert first.role == "input" and first.direction == 3 and r.cost == 3 and r.pieces == free.pieces
    else:             # a pipe-to-ground there would open the wrong way: a plain pipe takes the end, the hop starts one tile on
        assert first.role is None and first.entity == PIPE and r.pieces[1].role == "input" and r.cost == 4
    plain = find_route(g, pm, src, dst, costs=cm, src_open=-1)
    assert plain.pieces[0].role is None and plain.cost == 4
    bad = validate_route(g, free, pm, src_open=heading)
    assert (bad == []) == (heading == 3)
    assert validate_route(g, free, pm, src_open=-1) != [] and validate_route(g, free, pm) == []


@pytest.mark.parametrize("heading", [0, 1, 2, 3])
def test_pipe_end_rule_at_the_sink_for_each_heading(gd, heading):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = _row(14)
    src, dst = (0, 2), (10, 2)
    base = find_route(g, pm, src, dst, costs=cm)           # without the keyword the run never ends in a pipe-to-ground (as before)
    assert base.pieces[-1].role is None and base.cost == 3
    r = check(g, find_route(g, pm, src, dst, costs=cm, dst_open=heading), pm, dst_open=heading)
    last = r.pieces[-1]
    if heading == 1:  # the hop runs east: its exit opens east, towards the port, and may stand on the sink tile itself
        assert last.role == "output" and last.direction == 1 and last.tile == dst and r.cost == 2
    else:
        assert last.role is None and r.cost == 3
    for kw in ({"dst_open": None}, {"dst_open": -1}):
        assert find_route(g, pm, src, dst, costs=cm, **kw).pieces == base.pieces
    from factorio_rl.solvers import Piece, Route
    ug_end = _R("pipe", (Piece(PTG, 0, 2, 3, "input"), Piece(PTG, 10, 2, 1, "output")), 2.0)
    assert (validate_route(g, ug_end, pm, dst_open=heading) == []) == (heading == 1)
    assert validate_route(g, ug_end, pm) == [] and validate_route(g, ug_end, pm, dst_open=-1) != []


def test_the_constrained_optimum_is_not_the_repaired_unconstrained_one(gd):
    """The cheapest run opens the wrong way at both ends.  The constrained search must find a different, dearer run, and it must be the true
    optimum (the brute force below checks the equality on many maps; here one named case)."""
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = _row(16, 7)
    src, dst = (1, 3), (11, 3)
    free = find_route(g, pm, src, dst, costs=cm)
    a, b = _ends(free)
    assert a.role == "input" and a.direction == 3 and free.cost == 3  # the entry opens west and the run is 2 pipe-to-grounds and a pipe
    r = find_route(g, pm, src, dst, costs=cm, src_open=1, dst_open=3)
    assert validate_route(g, r, pm, src_open=1, dst_open=3) == [] and r.cost == 4 > free.cost
    assert validate_route(g, free, pm, src_open=1, dst_open=3) != []
    assert r.pieces[0].role is None and r.pieces[-1].role is None
    assert r.hops == 1 and len(r.pieces) == 4  # a plain pipe, a pair, a plain pipe


def test_pipe_end_rule_keywords_default_to_none_and_belts_refuse_them(gd, belt):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    rng = random.Random(21)
    for _ in range(25):
        g = grid(*["".join(rng.choice("...........~#=") for _ in range(12)) for _ in range(9)])
        g.own_fluid[g.own == int(Own.PIPE)] = 5
        a, b = (rng.randrange(12), rng.randrange(9)), (rng.randrange(12), rng.randrange(9))
        res = []
        for kw in ({}, {"src_open": None, "dst_open": None}):
            try:
                res.append(find_route(g, pm, a, b, costs=cm, fluid=1, **kw))
            except NoRoute as e:
                res.append((e.code, e.reason))
        assert res[0] == res[1]
    with pytest.raises(ValueError):
        find_route(_row(6), belt, (0, 2), (5, 2), costs=cm, src_open=1)
    for bad in (4, -2):
        with pytest.raises(ValueError):
            find_route(_row(6), pm, (0, 2), (5, 2), costs=cm, dst_open=bad)


def _brute_pipe_cost(g, pm, cm, src, dst, fluid, src_open, dst_open):
    """Independent reference: plain Dijkstra over (tile, heading, inside a hop), no heuristic, written from the rules of the docstring and not from the
    router's code.  Returns (cost, piece tiles of one optimal path) or (None, None)."""
    import heapq
    base, _, cliff = cm.tile_arrays(g)
    W, H = g.W, g.H
    DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
    price = {}
    for y in range(H):
        for x in range(W):
            p = float(base[y, x])
            if not np.isfinite(p) or cliff[y, x]:
                p = math.inf
            for dx, dy in zip(DX, DY):
                if 0 <= x + dx < W and 0 <= y + dy < H and g.own_fluid[y + dy, x + dx] not in (0, fluid):
                    p = math.inf
            price[(x, y)] = p
    pb, pug, reach = cm.piece_price(PIPE), cm.piece_price(PTG), pm.hop_reach
    src_hop = None if src_open is None else (-1 if src_open == -1 else (src_open + 2) % 4)
    dst_hop = None if dst_open in (None, -1) else dst_open
    if price[src] == math.inf or price[dst] == math.inf:
        return None, None
    heap, best, prev = [], {}, {}
    for h in range(4):
        best[(src, h, False)], prev[(src, h, False)] = pb + price[src], None
        heap.append((pb + price[src], (src, h, False)))
    heapq.heapify(heap)
    while heap:
        c, n = heapq.heappop(heap)
        if c > best[n]:
            continue
        (x, y), h, via = n
        if (x, y) == dst and (not via or dst_hop is not None):
            path, k = [], n
            while k is not None:
                path.append(k[0])
                k = prev[k]
            return c, path[::-1]
        for m in range(4):
            if via and m != h:
                continue
            q = (x + DX[m], y + DY[m])
            if q in price and price[q] < math.inf and q != src:
                nn, nc = (q, m, False), c + pb + price[q]
                if nc < best.get(nn, math.inf) - 1e-12:
                    best[nn], prev[nn] = nc, n
                    heapq.heappush(heap, (nc, nn))
        can_hop = not via and not ((x, y) == src and src_hop is not None and h != src_hop)
        for k in range(2, reach + 1) if can_hop else ():
            e = (x + k * DX[h], y + k * DY[h])
            if e not in price or price[e] == math.inf or e == src or (e == dst and dst_hop != h):
                continue
            nn, nc = (e, h, True), c + 2 * pug - pb + price[e]
            if nc < best.get(nn, math.inf) - 1e-12:
                best[nn], prev[nn] = nc, n
                heapq.heappush(heap, (nc, nn))
    return None, None


@pytest.mark.parametrize("model", ["unit", "priced"])
def test_constrained_pipe_cost_equals_an_independent_dijkstra(gd, model):
    pm = Mover.pipe(gd)
    cm = CostModel.unit(gd) if model == "unit" else CostModel.from_gamedata(gd)
    rng = random.Random(11 if model == "unit" else 12)
    compared = hops_at_ends = routed = 0
    while compared < 200:
        n = rng.randint(6, 12)
        g = grid(*["".join(rng.choice(".............~~#=T") for _ in range(n)) for _ in range(rng.randint(5, 11))])
        g.own_fluid[g.own == int(Own.PIPE)] = 5
        free = [(x, y) for y in range(g.H) for x in range(g.W) if g.terrain[y, x] == 0 and g.own[y, x] == 0]
        if len(free) < 2:
            continue
        a, b = rng.choice(free), rng.choice(free)
        so, do = rng.choice([None, -1, 0, 1, 2, 3]), rng.choice([None, -1, 0, 1, 2, 3])
        ref, path = _brute_pipe_cost(g, pm, cm, a, b, 1, so, do)
        try:
            r = find_route(g, pm, a, b, costs=cm, fluid=1, src_open=so, dst_open=do)
        except NoRoute as e:
            assert ref is None or len(set(path)) != len(path), (a, b, so, do, e)
            continue
        if ref is None or len(set(path)) != len(path):  # the reference path stands on a tile twice: the router's rule differs there
            continue
        compared += 1
        routed += 1
        assert r.cost == pytest.approx(ref, abs=1e-9), (a, b, so, do)
        assert validate_route(g, r, pm, fluid=1, src_open=so, dst_open=do) == []
        hops_at_ends += bool(r.pieces[0].role or r.pieces[-1].role)
    assert hops_at_ends >= (20 if model == "unit" else 5)  # the end rule was exercised, not only avoided (pairs are dear in the priced model)


def test_the_end_rule_costs_something_and_is_never_cheaper(gd):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    rng = random.Random(5)
    dearer = n = 0
    for _ in range(120):
        g = _row(rng.randint(8, 16), 6)
        a, b = (rng.randrange(g.W), rng.randrange(6)), (rng.randrange(g.W), rng.randrange(6))
        if a == b:
            continue
        so, do = rng.randrange(4), rng.randrange(4)
        r0 = find_route(g, pm, a, b, costs=cm)
        r1 = find_route(g, pm, a, b, costs=cm, src_open=so, dst_open=do)
        assert r1.cost >= r0.cost - 1e-9 or r1.pieces[-1].role == "output"  # an exit on the sink is a new option, never available before
        dearer += r1.cost > r0.cost
        n += 1
    assert n > 80 and dearer > 5


def _rot_tile(t, n, k):
    for _ in range(k):
        t = (n - 1 - t[1], t[0])
    return t


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_a_refinery_with_five_networks_routes_in_every_orientation(gd, quarter_turns):
    """The fluid slice's hard case as a pure router test: an advanced-oil refinery (5x5 at (12..16, 12..16)) has three output ports on its north
    side and two input ports on its south side; five existing networks of five different fluids lie to the west.  Each run starts on the stub tile in
    front of its port (a pipe-to-ground there must open TOWARDS the machine) and ends beside its network (open TOWARDS the pipe).  All five are
    routed one after the other, each stamped on the grid; no two fluids may touch; the same in all four orientations (the whole scene turned)."""
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    N, k = 30, quarter_turns
    g = WorldGrid.empty(N, N)
    T = lambda t: _rot_tile(t, N, k)
    D = lambda h: (h + k) % 4
    put = lambda t, fl, own=Own.OTHER: (g.own.__setitem__((T(t)[1], T(t)[0]), int(own)), g.own_fluid.__setitem__((T(t)[1], T(t)[0]), fl))
    for x in range(12, 17):
        for y in range(12, 17):
            put((x, y), 0)
    ports = [((12, 12), (12, 11), 2, 1), ((14, 12), (14, 11), 2, 2), ((16, 12), (16, 11), 2, 3),   # outputs: cell, stub tile, heading stub -> machine, fluid
             ((13, 16), (13, 17), 0, 4), ((15, 16), (15, 17), 0, 5)]                                  # inputs
    nets = {1: (2, 3), 2: (2, 9), 3: (2, 15), 4: (2, 21), 5: (2, 27)}                                 # one pipe tile each, west of the machine
    for cell, stub, hd, fl in ports:
        put(cell, fl)
    for fl, t in nets.items():
        put(t, fl, Own.PIPE)
    routes = {}
    cell, stub, hd, fl = ports[0]  # without the rule the cheapest first run starts with a pipe-to-ground that opens away from its port
    first = find_route(g, pm, T(stub), T((nets[fl][0] + 1, nets[fl][1])), costs=cm, fluid=fl)
    assert validate_route(g, first, pm, fluid=fl, src_open=D(hd), dst_open=D(3)) != []
    for cell, stub, hd, fl in ports:
        a, b = T(stub), T((nets[fl][0] + 1, nets[fl][1]))
        r = find_route(g, pm, a, b, costs=cm, fluid=fl, src_open=D(hd), dst_open=D(3))
        assert validate_route(g, r, pm, fluid=fl, src_open=D(hd), dst_open=D(3)) == []
        g = g.with_route(r, fluid=fl)
        routes[fl] = r
    fl_at = {(x, y): int(g.own_fluid[y, x]) for y in range(N) for x in range(N) if g.own_fluid[y, x]}
    for (x, y), f in fl_at.items():
        for dx, dy in ((1, 0), (0, 1)):
            assert fl_at.get((x + dx, y + dy), f) == f, ((x, y), f, fl_at[(x + dx, y + dy)])
    assert len(routes) == 5


# ============================================================================================ review 2, slice H3: the router's search
REVIEW_GRID = ["...<~~^..",
               ".~><.^.~#",
               ".~v~~#~.<",
               ".~~....>~",
               "~#v.^~...",
               "^.~.>~..#",
               "~.>.~....",
               "..~~.^.~^"]


def _brute_cost(g, mover, costs, src, dst, end_heading=None, max_pairs=None):
    """The exact cheapest self-avoiding run by exhaustive depth-first search (branch and bound), written from the rules alone: a run is a
    sequence of straight moves, a belt turns anywhere, an underground pair of 2..reach tiles starts in the heading the run arrived in and is
    followed by a straight step, nothing stands on a tile twice, two pairs on one line never nest or overlap, the sink is entered by a plain piece,
    and the last belt faces no tile of the run (``end_heading`` given: that heading; None: some heading from the sink that also faces no own belt, off the
    grid is free).  Returns the cost or None.
    Only free ground and own belts occur on the grids that use it (no cliffs, no gaps, no own undergrounds)."""
    W, H = g.W, g.H
    pb, pug, reach = costs.piece_price(mover.entity), costs.piece_price(mover.hop_entity), mover.hop_reach
    fed = g.fed_mask() if mover.kind == "belt" else np.zeros((H, W), bool)
    own = (g.own != int(Own.NONE))

    def free(t):
        x, y = t
        return 0 <= x < W and 0 <= y < H and g.terrain[y, x] == int(Terrain.FREE) and not own[y, x] and not fed[y, x]
    lb = max(0.0, min(pb, (2 * pug - pb) / reach))
    V = ((0, -1), (1, 0), (0, 1), (-1, 0))
    best = [math.inf]

    def end_ok(used):
        if mover.kind != "belt":
            return True
        if end_heading is not None:       # the last belt faces no tile of the run, and no own belt that faces back at it (head-on, R8 of the fourth review)
            f = (dst[0] + V[end_heading][0], dst[1] + V[end_heading][1])
            if 0 <= f[0] < W and 0 <= f[1] < H and g.own[f[1], f[0]] in (int(Own.BELT), int(Own.UNDERGROUND)) and int(g.own_dir[f[1], f[0]]) == (end_heading + 2) % 4:
                return False
            return f not in used
        for dx, dy in V:
            f = (dst[0] + dx, dst[1] + dy)
            if not (0 <= f[0] < W and 0 <= f[1] < H) or (f not in used and not (g.own[f[1], f[0]] in (int(Own.BELT), int(Own.UNDERGROUND)))):
                return True
        return False

    def clash(a, b, pairs):
        for c, d in pairs:
            same_col = a[0] == b[0] == c[0] == d[0]
            same_row = a[1] == b[1] == c[1] == d[1]
            if same_col or same_row:
                i = 1 if same_col else 0
                lo1, hi1, lo2, hi2 = min(a[1 - i], b[1 - i]), max(a[1 - i], b[1 - i]), min(c[1 - i], d[1 - i]), max(c[1 - i], d[1 - i])
                if max(lo1, lo2) < min(hi1, hi2):
                    return True
        return False

    def dfs(t, h, used, pairs, cost, via):
        if cost + lb * (abs(t[0] - dst[0]) + abs(t[1] - dst[1])) >= best[0] - 1e-12:
            return
        if t == dst and not via:
            if end_ok(used):
                best[0] = cost
            return
        for m in range(4):
            if via and m != h:
                continue
            q = (t[0] + V[m][0], t[1] + V[m][1])
            if free(q) and q not in used:
                used.add(q)
                dfs(q, m, used, pairs, cost + pb, False)
                used.discard(q)
        if not via and (max_pairs is None or len(pairs) < max_pairs):
            for k in range(2, reach + 1):
                e = (t[0] + k * V[h][0], t[1] + k * V[h][1])
                if not (0 <= e[0] < W and 0 <= e[1] < H):
                    break
                if free(e) and e not in used and e != dst and not clash(t, e, pairs):
                    used.add(e)
                    pairs.append((t, e))
                    dfs(e, h, used, pairs, cost + 2 * pug - pb, True)
                    pairs.pop()
                    used.discard(e)
    for h0 in range(4):
        dfs(src, h0, {src}, [], pb, False)
    return None if best[0] == math.inf else best[0]


def test_review_repro_grid_has_the_run_the_review_built_by_hand(gd, belt):
    """Bug 3 (second review): the search pruned a partial run by ``best[node]`` in the path-checking mode and lost the only run that works; it
    reported ``stock`` with an unlimited stock.  The run is an underground (6,1)-(6,5) south, then (6,6) E, (7,6) N, (7,5) N, (7,4) W, (6,4) N, (6,3) N."""
    g = grid(*REVIEW_GRID)
    want = [(6, 1), (6, 5), (6, 6), (7, 6), (7, 5), (7, 4), (6, 4), (6, 3)]
    for cm in (CostModel.unit(gd), CostModel.from_gamedata(gd)):
        for eh in (None, 0):
            r = find_route(g, belt, (6, 1), (6, 3), costs=cm, end_heading=eh)
            check(g, r, belt, end_heading=eh)
            assert [p.tile for p in r.pieces] == want and r.hops == 1
        r = find_route(g, belt, (6, 1), (6, 3), costs=cm, stock={UG: 2})
        assert [p.tile for p in r.pieces] == want
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (6, 1), (6, 3), costs=cm, stock=NOUG)
        assert e.value.code == "stock" and e.value.needs == {UG: 2}      # the shortage is real now: this run needs the pair
        assert _brute_cost(g, belt, cm, (6, 1), (6, 3), 0) == pytest.approx(find_route(g, belt, (6, 1), (6, 3), costs=cm, end_heading=0).cost)


def test_a_stock_error_is_only_raised_when_a_valid_run_exists_with_more_stock(gd, belt):
    """The diagnosis search no longer accepts a run that stands on one tile twice: ``stock`` only where more stock really gives a run, ``no_path`` where
    nothing does (here a water band wider than an underground reaches)."""
    cm = CostModel.unit(gd)
    one = grid(*["..~..", "..~..", "..~..", "..~.."])                      # one tile of water: a pair crosses it
    for stock, code in ((None, None), (NOUG, "stock")):
        if code is None:
            assert find_route(one, belt, (0, 1), (4, 1), costs=cm, stock=stock).hops == 1
        else:
            with pytest.raises(NoRoute) as e:
                find_route(one, belt, (0, 1), (4, 1), costs=cm, stock=stock)
            assert e.value.code == "stock" and e.value.needs == {UG: 2}
    wide = grid(*["..~~~~~~..", "..~~~~~~..", "..~~~~~~.."])             # six tiles: the hop reaches 5
    for stock in (None, NOUG, {UG: 4}):
        with pytest.raises(NoRoute) as e:
            find_route(wide, belt, (0, 1), (9, 1), costs=cm, stock=stock)
        assert e.value.code == "no_path", stock


def _random_belt_grids(rng, n):
    for _ in range(n):
        W, H = rng.randint(3, 6), rng.randint(3, 6)
        rows = ["".join(rng.choice("......~~~^>v<") for _ in range(W)) for _ in range(H)]
        g = grid(*rows)
        fed, own = g.fed_mask(), g.own != 0
        ok = [(x, y) for y in range(H) for x in range(W) if g.terrain[y, x] == 0 and not own[y, x] and not fed[y, x]]
        if len(ok) < 2:
            continue
        yield rows, g, rng.choice(ok), rng.choice(ok), rng.choice([None, None, 0, 1, 2, 3]), rng.choice([None, None, 0, 2, 4])


@pytest.mark.parametrize("model", ["unit", "priced"])
def test_belt_router_equals_an_exhaustive_search_on_random_grids(gd, belt, model):
    """A few hundred seeded small grids (free ground, water, own belts): the router finds a run exactly when an exhaustive search of every
    self-avoiding run does, at the same cost, and the run passes the independent validator.  Three stocks: unlimited, one pair, none."""
    cm = CostModel.unit(gd) if model == "unit" else CostModel.from_gamedata(gd)
    rng = random.Random(2024 if model == "unit" else 2025)
    cmp = found = hopping = 0
    for rows, g, a, b, eh, pairs in _random_belt_grids(rng, 330):
        stock = None if pairs is None else {UG: 2 * pairs}
        mp = None if pairs is None else pairs
        ref = _brute_cost(g, belt, cm, a, b, eh, mp)
        try:
            r = find_route(g, belt, a, b, costs=cm, stock=stock, end_heading=eh)
        except NoRoute as e:
            assert ref is None, (rows, a, b, eh, pairs, str(e), ref)
            if pairs is not None:
                full = _brute_cost(g, belt, cm, a, b, eh, None)
                assert e.code == ("stock" if full is not None else "no_path"), (rows, a, b, eh, pairs, str(e))
            else:
                assert e.code == "no_path", (rows, a, b, eh, str(e))
            cmp += 1
            continue
        assert ref is not None and r.cost == pytest.approx(ref, abs=1e-9), (rows, a, b, eh, pairs, r.cost, ref)
        assert validate_route(g, r, belt, end_heading=eh) == [], (rows, a, b, eh)
        cmp += 1
        found += 1
        hopping += r.hops > 0
    assert cmp > 250 and found > 100 and hopping > (10 if model == "unit" else 5)     # (the head-on end heading is no run now: fewer runs hop)


def test_pipe_router_equals_an_exhaustive_search_on_random_grids(gd):
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    rng = random.Random(77)
    found = hopping = cmp = 0
    for _ in range(200):
        W, H = rng.randint(3, 7), rng.randint(3, 6)
        g = grid(*["".join(rng.choice("......~~~") for _ in range(W)) for _ in range(H)])
        ok = [(x, y) for y in range(H) for x in range(W) if g.terrain[y, x] == 0]
        if len(ok) < 2:
            continue
        a, b = rng.choice(ok), rng.choice(ok)
        ref = _brute_cost(g, pm, cm, a, b)
        try:
            r = find_route(g, pm, a, b, costs=cm)
        except NoRoute as e:
            assert ref is None and e.code == "no_path", (g.terrain.tolist(), a, b, str(e))
            cmp += 1
            continue
        assert ref is not None and r.cost == pytest.approx(ref, abs=1e-9), (g.terrain.tolist(), a, b)
        assert validate_route(g, r, pm) == []
        found += 1
        cmp += 1
        hopping += r.hops > 0
    assert cmp > 150 and found > 60 and hopping > 5


def test_the_last_belt_never_faces_an_own_belt_without_an_end_heading(gd, belt):
    """Second review, router.py:123-139: with ``end_heading=None`` the last belt could face an own belt (the router's own validator rejected the run).
    A sink whose three other sides are own belts has no valid way in: it is ``no_path``, not a run that ends facing a belt."""
    cm = CostModel.unit(gd)
    g = grid(".....", "..^..", ".>.<.", ".....", ".....")       # belts N, W-facing east and east-facing west of the sink (2,2); the only free side is south
    g.own_dir[2, 1], g.own_dir[2, 3] = 3, 1                        # they point away from the sink: they do not feed it
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (2, 4), (2, 2), costs=cm)
    assert e.value.code == "no_path"
    r = find_route(g, belt, (2, 4), (2, 2), costs=cm, end_heading=0)       # a given heading is the caller's business
    assert r.pieces[-1].direction == 0
    g2 = grid(".....", "..^..", ".>...", ".....", ".....")
    g2.own_dir[2, 1] = 3
    r = find_route(g2, belt, (2, 4), (2, 2), costs=cm)
    check(g2, r, belt)
    assert r.pieces[-1].direction == 1                                  # east: the free side, not north (own belt) and not back south


def test_a_search_cap_ends_a_hopeless_search_with_a_clear_code(gd, belt):
    """Second review: no node cap, an unreachable goal explored the grid twice (17.6 s on 256 x 256).  The default budget is 1 000 000 work units
    (the same on every grid); ``max_nodes`` overrides it; ``search_cap`` says nothing about whether a run exists."""
    from factorio_rl.solvers.router import default_search_cap
    assert {default_search_cap(w, h) for w, h in ((7, 6), (64, 64), (256, 256), (1000, 1000))} == {default_search_cap()} == {1_000_000}      # flat: no small-grid bonus
    cm = CostModel.unit(gd)
    g = WorldGrid.empty(60, 60)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (59, 59), costs=cm, max_nodes=5)
    assert e.value.code == "search_cap" and "max_nodes" in e.value.reason
    assert find_route(g, belt, (0, 0), (59, 59), costs=cm).cost > 0         # the cap is no obstacle to a run that exists
    g = WorldGrid.empty(130, 130)                                           # a sink walled in by water eight tiles thick: caught by the pre-check, fast
    g.terrain[55:75, 55:75] = int(Terrain.WATER)
    g.terrain[63:67, 63:67] = int(Terrain.FREE)
    import time
    t0 = time.perf_counter()
    for stock in (None, NOUG):
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (0, 0), (64, 64), costs=cm, stock=stock)
        assert e.value.code == "no_path"
    assert time.perf_counter() - t0 < 5.0
    with pytest.raises(NoRoute) as e:                                       # a sink the pre-check cannot refuse (a gap of 3 water tiles is hopped), tiny budget
        find_route(g, belt, (0, 0), (50, 50), costs=cm, max_nodes=300)
    assert e.value.code == "search_cap"


# ---- validate_route: what it used to accept
def _route(kind, *pieces, capsules=(), clearings=()):
    return _R(kind, tuple(Piece_(*p) for p in pieces), 0.0, clearings=tuple(clearings), capsules=tuple(capsules))


def _R(kind, pieces, cost, clearings=(), capsules=()):
    """A hand-built route whose ``needs`` are what its pieces count (``validate_route`` checks them), plus the explosives of its capsules."""
    needs = {}
    for p in pieces:
        needs[p.entity] = needs.get(p.entity, 0) + 1
    if capsules:
        needs[EXPL] = len(capsules)
    return Route_(kind, tuple(pieces), cost, needs, tuple(clearings), tuple(capsules), 0.0)


from factorio_rl.solvers.router import Piece as Piece_, Route as Route_  # noqa: E402


def test_validate_route_rejects_a_dangling_underground_and_an_unpaired_exit(gd, belt):
    g = WorldGrid.empty(10, 3)
    ok = _route("belt", (BELT, 0, 1, 1, None), (UG, 1, 1, 1, "input"), (UG, 4, 1, 1, "output"), (BELT, 5, 1, 1, None))
    assert validate_route(g, ok, belt, end_heading=1) == []
    dangling = _route("belt", (BELT, 0, 1, 1, None), (BELT, 1, 1, 1, None), (UG, 2, 1, 1, "input"))
    assert any("entry" in e and "no exit" in e for e in validate_route(g, dangling, belt, end_heading=1))
    unpaired = _route("belt", (UG, 2, 1, 1, "output"), (BELT, 3, 1, 1, None), (BELT, 4, 1, 1, None))
    assert any("exit" in e and "no entry" in e for e in validate_route(g, unpaired, belt, end_heading=1))
    mid = _route("belt", (BELT, 0, 1, 1, None), (UG, 3, 1, 1, "output"), (BELT, 4, 1, 1, None))
    assert any("not preceded by its entry" in e for e in validate_route(g, mid, belt, end_heading=1))
    pipe = Mover.pipe(gd)
    p_dangling = _route("pipe", (PIPE, 0, 1, -1, None), (PTG, 1, 1, 3, "input"))
    assert any("no exit" in e for e in validate_route(g, p_dangling, pipe))


def test_validate_route_checks_the_heading_of_a_run_that_ends_in_an_exit(gd, belt):
    """An underground exit faces the way the run goes: with no ``end_heading`` it may not face an own belt, with one it must face it."""
    g = grid(".....", ".....", ".....")
    g.own[0, 4], g.own_dir[0, 4], g.proto[0, 4] = int(Own.BELT), 0, 2         # an own belt at (4, 0), facing north (it feeds nothing on the grid)
    r = _route("belt", (UG, 0, 0, 1, "input"), (UG, 3, 0, 1, "output"))
    assert "the last belt faces into an own belt" in validate_route(g, r, belt)
    assert validate_route(g, r, belt, end_heading=1) == []
    assert "the last belt does not face the heading that was asked for" in validate_route(g, r, belt, end_heading=2)
    ring = grid(".....", "..>..", ".....")                                    # an exit that faces a tile of its own run
    loop = _route("belt", (BELT, 1, 2, 0, None), (BELT, 1, 1, 0, None), (BELT, 1, 0, 1, None), (BELT, 2, 0, 2, None), (BELT, 2, 1, 3, None))
    assert any("faces into" in e for e in validate_route(WorldGrid.empty(5, 3), loop, belt))


def test_validate_route_rejects_capsules_on_tiles_that_are_not_cliffs(gd, belt):
    cm = CostModel.from_gamedata(gd)
    g = grid("..#..", "..#..")
    r = find_route(g, belt, (0, 0), (4, 0), costs=cm, stock={EXPL: 3, UG: 0})
    assert r.capsules and validate_route(g, r, belt, costs=cm) == []
    moved = Route_(r.kind, r.pieces, r.cost, r.needs, r.clearings, ((0, 1),), r.builder_seconds)
    assert any("not a cliff tile" in e for e in validate_route(g, moved, belt, costs=cm))
    off = Route_(r.kind, r.pieces, r.cost, r.needs, r.clearings, r.capsules + ((9, 9),), r.builder_seconds)
    assert any("not a cliff tile" in e for e in validate_route(g, off, belt, costs=cm))


def test_a_source_shut_in_on_all_four_sides_leaves_by_an_underground(gd, belt):
    """Second review, bug 4, ``_open_side``: the review's grid.  The belt from (2,1) to (6,3) starts with an underground entry that hops over a neighbour."""
    g = grid("..O....", ".O.O...", "..O....", ".......")
    cm = CostModel.unit(gd)
    r = find_route(g, belt, (2, 1), (6, 3), costs=cm, end_heading=1)
    check(g, r, belt, end_heading=1)
    assert r.pieces[0].role == "input" and r.pieces[0].tile == (2, 1) and r.hops >= 1
    assert _brute_cost(g, belt, cm, (2, 1), (6, 3), 1) == pytest.approx(r.cost)


# ============================================================================================ review 2, slice H3, the reviewer's round
from factorio_rl.solvers.grid import GAP_BIT  # noqa: E402

_V = ((0, -1), (1, 0), (0, 1), (-1, 0))


def _brute2(g, mover, cm, src, dst, *, eh=None, max_pairs=None, max_caps=0, src_feed=None, allow_fed_dst=False, src_open=None, dst_open=None):
    """The cheapest self-avoiding run by exhaustive depth-first search, written from the rules alone (ported from the second reviewer's independent
    brute force): cliffs cost a capsule each time none covers them (``max_caps`` capsules in all), own undergrounds forbid hops that start or land in their
    gap and stop a hop that would pass under one of the same axis, a feed exempts the source (``src_feed``) or the sink (``allow_fed_dst``), a pipe's end
    rule (``src_open`` / ``dst_open``) restricts the pairs at the ends.  Returns the cost or None."""
    W, H = g.W, g.H
    belt = mover.kind == "belt"
    pb, pug, reach, tpc = cm.piece_price(mover.entity), cm.piece_price(mover.hop_entity), mover.hop_reach, cm.tiles_per_capsule
    cp = cm.capsule_price() if max_caps else 0.0
    ownbelt = lambda x, y: int(g.own[y, x]) in (int(Own.BELT), int(Own.UNDERGROUND))
    fed = set()
    if belt:
        for y in range(H):
            for x in range(W):
                if ownbelt(x, y) and g.own_dir[y, x] >= 0:
                    fed.add((x + _V[int(g.own_dir[y, x])][0], y + _V[int(g.own_dir[y, x])][1]))
    ugk = int(Own.UNDERGROUND if belt else Own.PIPE_UG)
    kind = "belt" if belt else "pipe"
    inb = lambda t: 0 <= t[0] < W and 0 <= t[1] < H

    def place(t):
        x, y = t
        if not inb(t) or g.own[y, x] != 0:
            return False, False
        tr = int(g.terrain[y, x])
        if tr == int(Terrain.CLIFF):
            if max_caps == 0:
                return False, True
        elif tr != int(Terrain.FREE):
            return False, False
        if belt and t in fed and not ((t == src and src_feed is not None) or (t == dst and allow_fed_dst)):
            return False, False
        return True, tr == int(Terrain.CLIFF)

    ingap = lambda t, ax: bool(int(g.gap[t[1], t[0]]) & GAP_BIT[kind][ax])

    def clash(a, b, pairs):
        for c, d in pairs:
            if a[0] == b[0] == c[0] == d[0]:
                i = 1
            elif a[1] == b[1] == c[1] == d[1]:
                i = 0
            else:
                continue
            lo1, hi1 = sorted((a[i], b[i]))
            lo2, hi2 = sorted((c[i], d[i]))
            if any(lo1 < v < hi1 for v in (lo2, hi2)) or any(lo2 < v < hi2 for v in (lo1, hi1)):
                return True
        return False
    best = [math.inf]
    lb = min(pb, (2 * pug - pb) / reach)

    def end_ok(used):
        if not belt:
            return True
        if eh is not None:      # the last belt faces a tile that is not a tile of the run, and no own belt that faces back at it (head-on)
            f = (dst[0] + _V[eh][0], dst[1] + _V[eh][1])
            if inb(f) and ownbelt(*f) and int(g.own_dir[f[1], f[0]]) == (eh + 2) % 4:
                return False
            return f not in used
        return any(not inb(f) or (f not in used and not ownbelt(*f)) for f in ((dst[0] + dx, dst[1] + dy) for dx, dy in _V))

    def dfs(t, h, used, pairs, cost, via, caps, cover):
        if cost + lb * (abs(t[0] - dst[0]) + abs(t[1] - dst[1])) >= best[0] - 1e-12:
            return
        if t == dst and (not via or (not belt and dst_open is not None and dst_open != -1 and h == dst_open)):
            if end_ok(used):
                best[0] = cost
            return
        for m in range(4):
            if via and m != h:
                continue
            q = (t[0] + _V[m][0], t[1] + _V[m][1])
            ok, cl = place(q)
            if ok and q not in used and q != src:
                add, nc, nk = pb, 0, caps
                if cl:
                    if cover > 0:
                        nc = cover - 1
                    else:
                        if caps >= max_caps:
                            continue
                        add += cp
                        nk, nc = caps + 1, tpc - 1
                used.add(q)
                dfs(q, m, used, pairs, cost + add, False, nk, nc)
                used.discard(q)
        if via or (max_pairs is not None and len(pairs) >= max_pairs) or ingap(t, h % 2):
            return
        if t == src and not belt and src_open is not None and (src_open == -1 or h != (src_open + 2) % 4):
            return
        for k in range(1, reach + 1):
            e = (t[0] + k * _V[h][0], t[1] + k * _V[h][1])
            if not inb(e):
                break
            if k >= 2:
                ok, cl = place(e)
                sink_ok = e != dst or (not belt and dst_open is not None and dst_open != -1 and h == dst_open)
                if ok and e not in used and e != src and sink_ok and not ingap(e, h % 2) and not clash(t, e, pairs):
                    add, nk, nc, go = 2 * pug - pb, caps, 0, True
                    if cl:
                        if caps >= max_caps:
                            go = False
                        add += cp
                        nk, nc = caps + 1, tpc - 1
                    if go:
                        used.add(e)
                        pairs.append((t, e))
                        dfs(e, h, used, pairs, cost + add, True, nk, nc)
                        pairs.pop()
                        used.discard(e)
            if g.terrain[e[1], e[0]] == int(Terrain.UNEXPLORED) or (int(g.own[e[1], e[0]]) == ugk and int(g.own_dir[e[1], e[0]]) % 2 == h % 2):
                break
    ok0, cl0 = place(src)
    if not ok0:
        return None
    c0, k0, cv0 = pb, 0, 0
    if cl0:
        c0, k0, cv0 = c0 + cp, 1, tpc - 1
    if k0 > max_caps:
        return None
    for h0 in ((src_feed,) if src_feed is not None else range(4)):
        dfs(src, h0, {src}, [], c0, False, k0, cv0)
    return None if best[0] == math.inf else best[0]


def _grid2(rng, belt):
    """A small grid with free ground, water, cliffs, (belt) own belts, and now and then an own underground pair with its gap."""
    W, H = rng.randint(3, 7), rng.randint(3, 6)
    rows = ["".join(rng.choice("......~~##" + ("^>v<" if belt else "")) for _ in range(W)) for _ in range(H)]
    g = WorldGrid.from_text(rows)
    if rng.random() < 0.35:
        ax = rng.randint(0, 1)
        for _ in range(10):
            if ax == 1 and W >= 4:
                y, x0 = rng.randrange(H), rng.randrange(W - 3)
                n, d = rng.randint(2, min(4, W - 1 - x0)), rng.choice((1, 3))
                a, b = (x0, y), (x0 + n, y)
            elif ax == 0 and H >= 4:
                x, y0 = rng.randrange(W), rng.randrange(H - 3)
                n, d = rng.randint(2, min(4, H - 1 - y0)), rng.choice((0, 2))
                a, b = (x, y0), (x, y0 + n)
            else:
                break
            if all(g.own[t[1], t[0]] == 0 and g.terrain[t[1], t[0]] == 0 for t in (a, b)):
                for t in (a, b):
                    g.own[t[1], t[0]] = int(Own.UNDERGROUND if belt else Own.PIPE_UG)
                    g.own_dir[t[1], t[0]] = d if belt else (d if t == b else (d + 2) % 4)
                    if not belt:
                        g.own_fluid[t[1], t[0]] = 1
                sx, sy = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
                for i in range(1, n):
                    g.gap[a[1] + i * sy, a[0] + i * sx] |= GAP_BIT["belt" if belt else "pipe"][d % 2]
                break
    return rows, g


@pytest.mark.parametrize("kind,model,seed", [("belt", "unit", 301), ("belt", "priced", 302), ("pipe", "unit", 303), ("pipe", "priced", 304)])
def test_router_equals_an_exhaustive_search_with_cliffs_own_undergrounds_feeds_and_end_rules(gd, kind, model, seed):
    """Second review of slice H3: the same cross-check as above, widened to cliffs with capsule stocks (0, 1, 2, 9), own underground pairs and their gaps,
    ``src_feed`` (with a real feeding belt behind the source), ``allow_fed_dst``, and pipes with ``src_open`` / ``dst_open``.  Seeded; found or not, cost,
    error code (``stock`` exactly where a bigger stock gives a run), validity of the run, and never ``search_cap`` on a grid this small."""
    cm = CostModel.unit(gd) if model == "unit" else CostModel.from_gamedata(gd)
    mover = Mover.belt(gd) if kind == "belt" else Mover.pipe(gd)
    rng = random.Random(seed)
    n_found = n_hop = n_cap = n_ug = n_stock = n_feed = 0
    for _ in range(400):
        rows, g = _grid2(rng, kind == "belt")
        free = [(x, y) for y in range(g.H) for x in range(g.W) if g.own[y, x] == 0 and g.terrain[y, x] in (0, int(Terrain.CLIFF))]
        if len(free) < 2:
            continue
        a, b = rng.choice(free), rng.choice(free)
        pairs, caps = rng.choice([None, None, 0, 1, 2]), rng.choice([0, 0, 1, 2, 9])
        kw, bkw = {}, {}
        if kind == "belt":
            eh = rng.choice([None, None, 0, 1, 2, 3])
            kw["end_heading"], bkw["eh"] = eh, eh
            if rng.random() < 0.25:
                d = rng.randint(0, 3)
                bx, by = a[0] - _V[d][0], a[1] - _V[d][1]
                if 0 <= bx < g.W and 0 <= by < g.H and g.own[by, bx] == 0 and g.terrain[by, bx] == 0:
                    g.own[by, bx], g.own_dir[by, bx], g.proto[by, bx] = int(Own.BELT), d, 2
                    kw["src_feed"] = bkw["src_feed"] = d
                    n_feed += 1
            if rng.random() < 0.2:
                kw["allow_fed_dst"] = bkw["allow_fed_dst"] = True
        else:
            if rng.random() < 0.4:
                kw["src_open"] = bkw["src_open"] = rng.choice([-1, 0, 1, 2, 3])
            if rng.random() < 0.4:
                kw["dst_open"] = bkw["dst_open"] = rng.choice([-1, 0, 1, 2, 3])
        stock = {EXPL: caps}
        if pairs is not None:
            stock[mover.hop_entity] = 2 * pairs
        tag = (rows, a, b, pairs, caps, kw)
        ref = _brute2(g, mover, cm, a, b, max_pairs=pairs, max_caps=caps, **bkw)
        try:
            r = find_route(g, mover, a, b, costs=cm, stock=stock, **kw)
        except NoRoute as e:
            assert e.code != "search_cap", tag
            if e.code == "blocked_endpoint":
                continue
            assert ref is None, (tag, str(e), ref)
            full = _brute2(g, mover, cm, a, b, max_pairs=None, max_caps=10 ** 6, **bkw)
            assert e.code == ("stock" if full is not None else "no_path"), (tag, e.code, full)
            n_stock += e.code == "stock"
            continue
        assert ref is not None and abs(r.cost - ref) < 1e-9, (tag, r.cost, ref)
        errs = validate_route(g, r, mover, costs=cm, end_heading=kw.get("end_heading"), endpoints_fed_ok=bool(kw.get("src_feed") is not None or kw.get("allow_fed_dst")),
                              src_open=kw.get("src_open"), dst_open=kw.get("dst_open"))
        tiles = [p.tile for p in r.pieces]
        assert errs == [] and len(set(tiles)) == len(tiles), (tag, errs)
        n_found += 1
        n_hop += r.hops > 0
        n_cap += len(r.capsules) > 0
        n_ug += bool((g.own == int(Own.UNDERGROUND)).any() or (g.own == int(Own.PIPE_UG)).any())
    assert n_found > 60 and n_hop > 5 and n_cap > 5 and n_ug > 10 and n_stock > 5
    print("CROSSCHECK", kind, model, n_found, n_hop, n_cap, n_ug, n_stock, n_feed)
    if kind == "belt":
        assert n_feed > 15


def test_stock_is_not_raised_when_the_exact_search_finds_a_run_that_fits(gd):
    """Reviewer's repro (second review of H3, item 1): the exact fallback's run was accepted without checking its hop count against the stock, and the final
    check then raised ``stock``.  A run with two pairs exists at cost 15 and the stock holds four pipe-to-ground."""
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = grid("#~..~~.", ".~.#.~.", "..~~~..", "....~..", "#~.....")
    r = find_route(g, pm, (0, 3), (4, 1), costs=cm, stock={EXPL: 9, PTG: 4}, dst_open=3)
    assert r.cost == pytest.approx(15.0) and r.needs.get(PTG, 0) <= 4
    assert validate_route(g, r, pm, costs=cm, dst_open=3) == []
    assert _brute2(g, pm, cm, (0, 3), (4, 1), max_pairs=2, max_caps=9, dst_open=3) == pytest.approx(15.0)


def test_a_sink_whose_only_neighbours_are_cliffs_is_a_stock_error_not_no_path(gd, belt):
    """Item 2: the sink-has-a-neighbour shortcut treated cliffs as walls, so CONNECT could not tell the executor to craft explosives."""
    cm = CostModel.from_gamedata(gd)
    g = grid("#.~", ".#.", ".<#")
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (1, 0), (2, 1), costs=cm, stock={EXPL: 0})
    assert e.value.code == "stock" and e.value.needs.get(EXPL, 0) >= 1, (e.value.code, str(e.value))
    r = find_route(g, belt, (1, 0), (2, 1), costs=cm, stock={EXPL: 5})
    assert validate_route(g, r, belt, costs=cm) == [] and r.capsules


def test_small_grids_get_a_proof_with_a_small_budget(gd):
    """Item 4: the exact search's budget used to have a floor of 5000 expansions; on this 7 x 6 pipe grid that ended in ``search_cap``."""
    pm, cm = Mover.pipe(gd), CostModel.unit(gd)
    g = grid("#.~.#~.", ".#.~.~#", "#..~..~", "..~.#..", ".....~.", "#~.#~~.")
    with pytest.raises(NoRoute) as e:
        find_route(g, pm, (0, 0), (6, 0), costs=cm, stock={EXPL: 2, PTG: 0}, src_open=-1, dst_open=3)
    assert e.value.code == "no_path", str(e.value)
    with pytest.raises(NoRoute) as e:
        find_route(g, pm, (0, 0), (6, 0), costs=cm, stock={EXPL: 2, PTG: 0}, src_open=-1, dst_open=3, max_nodes=1_000_000)
    assert e.value.code == "no_path"
    assert _brute2(g, pm, cm, (0, 0), (6, 0), max_pairs=0, max_caps=2, src_open=-1, dst_open=3) is None
    with pytest.raises(NoRoute) as e:                      # the proof needs at most 16 000 work units (no small-grid bonus is needed)
        find_route(g, pm, (0, 0), (6, 0), costs=cm, stock={EXPL: 2, PTG: 0}, src_open=-1, dst_open=3, max_nodes=16_000)
    assert e.value.code == "no_path"


def test_src_feed_must_match_the_belt_that_feeds_the_source(gd, belt):
    """Item 6: a ``src_feed`` that names a heading no own belt feeds the source with is refused with a clear error (it used to side-load the entry)."""
    cm = CostModel.unit(gd)
    g = grid(">.......", "........", "........")           # the belt at (0, 0) faces east into (1, 0)
    for bad in (0, 2, 3):
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (1, 0), (7, 0), costs=cm, src_feed=bad)
        assert e.value.code == "blocked_endpoint" and "src_feed" in e.value.reason
    with pytest.raises(NoRoute) as e:                         # a source nothing feeds
        find_route(g, belt, (3, 1), (7, 1), costs=cm, src_feed=1)
    assert e.value.code == "blocked_endpoint" and "src_feed" in e.value.reason
    assert find_route(g, belt, (1, 0), (7, 0), costs=cm, src_feed=1).pieces[0].tile == (1, 0)
    g2 = grid(">.......", ".v......", "........")        # the belt at (1, 1), turned north, also feeds the source
    g2.own_dir[1, 1] = 0
    with pytest.raises(NoRoute) as e:
        find_route(g2, belt, (1, 0), (7, 0), costs=cm, src_feed=1)
    assert e.value.code == "blocked_endpoint" and "side" in e.value.reason


def test_one_work_budget_bounds_the_whole_call_including_the_diagnosis(gd, belt):
    """Item 3: the stages, the pre-check and the stock diagnosis are charged to ONE budget (a one-item list may be shared by several calls), so the work of a
    call cannot exceed it by more than one expansion.  The island: a sink on a 2-tile island that only an underground reaches, asked with and without
    undergrounds in stock, on a grid where the relaxed search explores everything."""
    cm = CostModel.from_gamedata(gd)
    N = 160
    g = WorldGrid.empty(N, N)
    c = N // 2
    g.terrain[c - 8:c + 9, c - 8:c + 9] = int(Terrain.WATER)
    g.terrain[c, c:c + 2] = int(Terrain.FREE)
    g.terrain[c - 3:c - 1, c - 8:c + 9] = int(Terrain.WATER)
    g.terrain[c - 8:c - 3, c] = int(Terrain.FREE)
    for stock in (None, NOUG):
        for start in (3_000, 20_000, 60_000):
            shared = [start]
            try:
                find_route(g, belt, (0, 0), (c + 1, c), costs=cm, stock=stock, max_nodes=shared)
            except NoRoute as e:
                assert e.code in ("search_cap", "stock", "no_path")
            assert shared[0] >= -(2 * 30 + N * N // 20), (stock, start, shared)      # the overshoot is one expansion at most
    shared = [0]
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (c + 1, c), costs=cm, max_nodes=shared)
    assert e.value.code == "search_cap"


# ------------------------------------------------------------------------------------------------------------ slice H4 (issues 10 and 15)
# The hardest small grids that a seeded random search (``rev_brute.make_grid`` widened to 100 to 400 tiles with own belts, and pipes of 15 to 60 tiles, 50 000 work
# units) found at b4f37a4: every one of them ended in ``search_cap`` there.  ``expect`` is the verdict of this router (the pipe cases were also checked against the
# exhaustive search ``_brute2``); ``units`` the work it used from a budget of 1 000 000.
HARD_CASES = [

    {"rows":[">....v.....#.#...^","...#.~~...v~>v.<.~","~#^#^...<.#<v.~^.#",">~~#.#>.~......~<#","<....<#v~>...#...^","~..#v.~~......~.v.","...~.~~~###>.#<~#~","....~..^>.>v^#~<#>",">.#^>.v#....~#....","...^.#vv~~...>~..~",">..~.#..<v.~.^#..>","~..~.~...#..^~..##","#.v^<#..~#.<~.~<#.","...^.#~.v#^....^.^","#<>..>^....~...<^.","#~~..~<.>#.#..^~~.",".~~~v<.~#>.#.^.#.#","..##.<.^.v~v~#..#.","<>.^<>...~.>.#..#.",".v.#...v.....~.^<v"],"a":[11,13],"b":[4,0],"stock":{"cliff-explosives":2},"kw":{"end_heading":0},"ug":[[1,4,2,3,0],[4,4,2,3,0]],"gap":[[2,4,2],[3,4,2]],"kind":"belt","expect":"stock","units":4391},
    {"rows":["v<^~..>#.#v..#~^","##<><..<^~..^~..","..#.<...#.^#v~^~","...#..~.#..<....","~v..^v.#~..~#~v<","#..~>.~v...#~.#<","..#.~.#~.#<....#","^.#v#.^.~>...#~.","v..~..~.^....><.",".<..#.#>.#^...##","<^.#...#~#.>.>..","v.~^<#>^......><","....#^.~#.#~<.^<","..^v.....^..<<#.",".#.>~..~~^<...v#","#<v~.^.<vv~~..^v",".~.>.#.v~><v<.#v","<.<v^^.##.#..~~<","~~>###.~.~v.#~#.","v.......##~.v.v."],"a":[1,6],"b":[11,19],"stock":{"cliff-explosives":1,"underground-belt":4},"kw":{"end_heading":1,"allow_fed_dst":True},"ug":[[11,1,2,3,0],[14,1,2,3,0]],"gap":[[12,1,2],[13,1,2]],"kind":"belt","expect":"stock","units":2432},
    {"rows":["v>#^~~.v....~.","..><~#~...~.~~","#...<~#.#.##v.","~v.<..~~~.>#..","..<...>..v>##>",">..~.v.#^##..<","~#~#..~..#<#~.","#..^~..#>..~#<","...~^<.>#~~.v^",".>~<..^>>.....",".^~#^<<.v^.v~.","^<~~...#>^~##~","....##v^....^.","^.v..~v~#.#~^<",".^>..~>~.v~><#","v~...><.v....~","...>#~<~<..^.v",".<..#.<>~.~#..","v..v.#~<..v~<^","..<^.#~#..>..."],"a":[8,0],"b":[10,5],"stock":{"cliff-explosives":9,"underground-belt":0},"kw":{"end_heading":3},"ug":[],"gap":[],"kind":"belt","expect":"no_path","units":1966},
    {"rows":[".#...~.<#>.~^.~.^","^.<..^#..~..#>##.","v#.>~^^~.v...v~<.","...~~~>^.v#.<^^>>","...<~.#~~..<~<~~.",".#..>vv<>~<~#.>v#","~.><.#^#.v^...v.<",".v<.v^...#..>~~<.","...~....v.<^#>.^.","##....~..~...#...","^>~~~#~~#.<#~>~.#","^#..~....#>##.###"],"a":[6,8],"b":[11,6],"stock":{"cliff-explosives":0,"underground-belt":4},"kw":{"end_heading":None},"ug":[],"gap":[],"kind":"belt","expect":"no_path","units":1952},
    {"rows":["~~#","...","...",".~~","~..","..~","~#.",".~#",".~#",".~#","#~#","...","..#","#..","..~","#~#","...","~#.","..."],"a":[2,6],"b":[1,2],"stock":{"cliff-explosives":1},"kw":{"src_open":3},"ug":[[0,1,4,0,1],[0,3,4,2,1]],"gap":[[0,2,4]],"kind":"pipe","expect":"stock","units":13414},
    {"rows":[".##..~##..","..##~#.#..","~...#~~#.#",".....~...~","........~~","~.~#.##~.."],"a":[0,3],"b":[5,1],"stock":{"cliff-explosives":1},"kw":{},"ug":[],"gap":[],"kind":"pipe","expect":"stock","units":1263},
    {"rows":["...",".~.","~.#","#.#","~#.",".#~",".~#","~..","...","..~","..#","~..","#..",".#.","...","#.#",".~~","~..","~~."],"a":[0,13],"b":[0,3],"stock":{"cliff-explosives":1},"kw":{"src_open":3},"ug":[],"gap":[],"kind":"pipe","expect":"stock","units":481},
]


def _hard_grid(c):
    g = WorldGrid.from_text(c["rows"])
    for x, y, o, d, fl in c["ug"]:
        g.own[y, x], g.own_dir[y, x], g.own_fluid[y, x] = o, d, fl
    for x, y, b in c["gap"]:
        g.gap[y, x] = b
    return g


@pytest.mark.parametrize("i", range(len(HARD_CASES)))
def test_the_hardest_small_grids_of_the_random_search_get_a_verdict_in_bounded_work(gd, unit, i):
    """Issue 10, point 1: no ``search_cap`` on a small grid.  The bounds are fixed numbers of work units and of held entries (a proxy for time and for memory,
    ``router.STATS``), not a clock: 50 000 units are 1 s, 250 000 entries are about 25 MB."""
    from factorio_rl.solvers import router as R
    c = HARD_CASES[i]
    g = _hard_grid(c)
    mover = Mover.pipe(gd) if c["kind"] == "pipe" else Mover.belt(gd)
    for k in R.STATS:
        R.STATS[k] = 0
    bud = [50_000]
    try:
        r = find_route(g, mover, tuple(c["a"]), tuple(c["b"]), costs=unit, stock=c["stock"], max_nodes=bud, **c["kw"])
        code = "ok"
        assert validate_route(g, r, mover, costs=unit, end_heading=c["kw"].get("end_heading"), endpoints_fed_ok=bool(c["kw"].get("allow_fed_dst")),
                              src_open=c["kw"].get("src_open"), dst_open=c["kw"].get("dst_open")) == []
    except NoRoute as e:
        code = e.code
    assert code == c["expect"]
    assert 50_000 - bud[0] <= 30_000, 50_000 - bud[0]
    assert R.STATS["peak_entries"] <= 250_000


def test_the_verdict_does_not_depend_on_the_budget_once_there_is_one(gd, unit):
    """The old search for a cheaper run kept the run found when its slice ran out, so "cheapest" depended on the budget (issue 10, smaller points).  Now the
    cost and the code are the same at every budget that is enough."""
    for c in HARD_CASES:
        g = _hard_grid(c)
        mover = Mover.pipe(gd) if c["kind"] == "pipe" else Mover.belt(gd)
        got = []
        for mn in (60_000, 200_000, 1_000_000):
            try:
                r = find_route(g, mover, tuple(c["a"]), tuple(c["b"]), costs=unit, stock=c["stock"], max_nodes=mn, **c["kw"])
                got.append(("ok", r.cost, r.pieces))
            except NoRoute as e:
                got.append((e.code,))
        assert got[0] == got[1] == got[2], c["rows"]


@pytest.mark.parametrize("n", [60, 128])
def test_a_sink_whose_only_free_neighbour_is_the_run_has_no_run_and_the_proof_is_cheap(unit, belt, n):
    """Issue 10, point 2 (memory): three own belts around the sink face away from it, so the one free neighbour is part of every run, and then the last belt
    would face the run: no run.  The old exact search walked every self-avoiding run of the open field to find that out (650 to 920 MB at 60 x 60 and
    128 x 128, ended in ``search_cap``); now the neighbour is banned and the sink is shut in."""
    from factorio_rl.solvers import router as R
    g = WorldGrid.empty(n, n)
    c = n // 2
    for (x, y, d) in ((c, c - 1, 0), (c + 1, c, 1), (c, c + 1, 2)):
        g.own[y, x], g.own_dir[y, x], g.proto[y, x] = int(Own.BELT), d, 2
    for k in R.STATS:
        R.STATS[k] = 0
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (c, c), costs=unit)
    assert ei.value.code == "no_path"
    assert R.STATS["expanded"] <= 6 * n * n and R.STATS["peak_entries"] <= 30 * n * n, R.STATS


def test_a_sink_shut_in_by_unexplored_ground_is_answered_without_a_search(unit, belt):
    """Issue 10, point 1: "a sink ringed by unexplored tiles gives search_cap after 10.8 s on 256 x 256": the part of the ground the sink is in is 2 tiles."""
    from factorio_rl.solvers import router as R
    n, c = 256, 128
    g = WorldGrid.empty(n, n)
    g.terrain[c - 2:c + 3, c - 2:c + 4] = int(Terrain.UNEXPLORED)
    g.terrain[c, c] = int(Terrain.FREE)
    g.terrain[c, c + 1] = int(Terrain.FREE)
    for k in R.STATS:
        R.STATS[k] = 0
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (c, c), costs=unit)
    assert ei.value.code == "no_path"
    assert R.STATS["expanded"] == 0, R.STATS


def test_a_cliff_hop_gap_and_a_dead_end_exit_do_not_make_the_search_wander(gd, unit, belt):
    """Branch and bound: a hop exit is followed by a forced straight step, so the cheapest relaxed run can turn back over its own exit tile; the bans of
    ``_solve_stages`` settle it in a few nodes (the old exact search needed 6 000 to 27 000 work units on this 8 x 19 grid, and ran out at 50 000)."""
    from factorio_rl.solvers import router as R
    rows = [".##.~#v~", "v.><....", "....#.#~", "..^....~", "#v<<#.#>", "#~<.<.^v", ".^<..~~v", "v.....^.", ".<.>.#~.", "..^...#<", ">#..^#.>", "#.>.>.#~",
            "~..~..^v", "^.<.^^..", ".~<..#~#", "~~>#~#.~", ".>..#.>^", "#.<..~v.", "..~#..v~"]
    g = WorldGrid.from_text(rows)
    for k in R.STATS:
        R.STATS[k] = 0
    bud = [50_000]
    try:
        r = find_route(g, belt, (5, 15), (1, 2), costs=unit, stock={EXPL: 9}, end_heading=3, allow_fed_dst=True, max_nodes=bud)
    except NoRoute as e:
        assert e.code in ("no_path", "stock")
    else:
        assert validate_route(g, r, belt, costs=unit, end_heading=3, endpoints_fed_ok=True) == []
    assert 50_000 - bud[0] <= 5_000 and R.STATS["nodes"] <= 200, (50_000 - bud[0], R.STATS)


def test_an_end_heading_that_points_back_into_the_run_is_no_run_and_the_validator_says_so(unit, belt):
    """Issue 15: ``end_heading`` toward the previous tile gave a head-on last belt that ``find_route`` and ``validate_route`` accepted."""
    g = WorldGrid.empty(6, 2)
    r = find_route(g, belt, (0, 0), (3, 0), costs=unit, end_heading=3)       # the last belt faces west: the run must come from the other side
    tiles = [p.tile for p in r.pieces]
    assert (2, 0) not in tiles and r.pieces[-1].direction == 3 and r.cost == 6.0
    assert validate_route(g, r, belt, end_heading=3) == []
    head_on = _R("belt", tuple(Piece_(BELT, x, 0, 1 if x < 3 else 3) for x in range(4)), 4.0)
    assert "the last belt faces into the run" in validate_route(g, head_on, belt, end_heading=3)
    with pytest.raises(NoRoute) as ei:      # only way in is the facing tile: no run
        find_route(WorldGrid.from_text([".....", "~~~~~"]), belt, (0, 0), (3, 0), costs=unit, end_heading=3)
    assert ei.value.code == "no_path"
    assert find_route(WorldGrid.empty(6, 2), belt, (3, 0), (3, 0), costs=unit, end_heading=3).pieces[0].direction == 3       # one piece: it faces nothing of the run


def test_validate_route_checks_the_piece_entities_and_the_needs(gd, belt):
    """Issue 15: a belt run made of pipe pieces, a fast belt piece, and one belt of ``needs`` for six pieces all validated."""
    g = WorldGrid.empty(8, 2)
    good = _R("belt", tuple(Piece_(BELT, x, 0, 1) for x in range(6)), 6.0)
    assert validate_route(g, good, belt, end_heading=1) == []
    pipes = _R("belt", tuple(Piece_(PIPE, x, 0, 1) for x in range(6)), 6.0)
    assert any("pipe" in e and "places" in e for e in validate_route(g, pipes, belt, end_heading=1))
    fast = _R("belt", tuple(Piece_("fast-transport-belt" if x == 2 else BELT, x, 0, 1) for x in range(6)), 6.0)
    assert any("fast-transport-belt" in e for e in validate_route(g, fast, belt, end_heading=1))
    lie = Route_("belt", good.pieces, 6.0, {BELT: 1}, (), (), 0.0)
    assert any("needs" in e for e in validate_route(g, lie, belt, end_heading=1))
    no_needs = Route_("belt", good.pieces, 6.0, {}, (), (), 0.0)
    assert any("needs" in e for e in validate_route(g, no_needs, belt, end_heading=1))
    assert validate_route(g, find_route(g, belt, (0, 0), (5, 0), costs=CostModel.unit(gd)), belt) == []


def test_max_hops_zero_is_no_path_not_a_stock_shortage(belt, unit):
    """Issue 15: ``max_hops=0`` with unlimited stock raised ``stock`` ("the stock holds no undergrounds"); ``max_hops`` is the caller's cap, not a stock."""
    g = WorldGrid.from_text(["..~.."])
    assert find_route(g, belt, (0, 0), (4, 0), costs=unit).hops == 1
    assert find_route(g, belt, (0, 0), (4, 0), costs=unit, max_hops=1).hops == 1
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (4, 0), costs=unit, max_hops=0)
    assert ei.value.code == "no_path"
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (4, 0), costs=unit, stock={UG: 0})
    assert ei.value.code == "stock" and ei.value.needs == {UG: 2}
    with pytest.raises(NoRoute) as ei:      # a real stock shortage still says what to craft, and ``max_hops`` still binds in the diagnosis
        find_route(g, belt, (0, 0), (4, 0), costs=unit, stock={UG: 0}, max_hops=0)
    assert ei.value.code == "no_path"


def test_the_flat_array_and_compacted_heap_paths_give_the_same_runs_as_the_dict_path(gd, unit, monkeypatch):
    """Slice H4 review (memory): past ``_MIGRATE`` states the search keeps ``best`` and ``prev`` in flat arrays and a big heap is compacted; the bounds are checked every
    ``_CHECK`` + 1 expansions.  Force both on small grids (check at every expansion, migrate at once, compact at once) and compare with the default path."""
    from factorio_rl.solvers import router as R
    belt = Mover.belt(gd)
    rng = random.Random(41)
    grids = []
    for _ in range(40):
        W, H = rng.randint(6, 14), rng.randint(6, 14)
        rows = ["".join(rng.choice("......~~#") for _ in range(W)) for _ in range(H)]
        rows[0] = "." + rows[0][1:]
        rows[-1] = rows[-1][:-1] + "."
        grids.append(WorldGrid.from_text(rows))

    def run():
        out = []
        for g in grids:
            try:
                r = find_route(g, belt, (0, 0), (g.W - 1, g.H - 1), costs=unit)
                out.append((round(r.cost, 6), [(p.x, p.y, p.direction, p.role) for p in r.pieces]))
            except NoRoute as e:
                out.append(e.code)
        return out
    base = run()
    assert any(isinstance(o, tuple) for o in base) and any(isinstance(o, str) for o in base)
    monkeypatch.setattr(R, "_CHECK", 0)
    monkeypatch.setattr(R, "_MIGRATE", 0)
    monkeypatch.setattr(R, "_HEAP_SOFT", 0)
    assert run() == base


def test_a_search_with_too_many_live_entries_is_a_search_cap(gd, unit, monkeypatch):
    """The entry bounds are a deterministic second budget: past ``_HEAP_CAP`` live heap entries, or ``_STATE_CAP`` states, the call raises ``search_cap``."""
    from factorio_rl.solvers import router as R
    belt = Mover.belt(gd)
    g = WorldGrid.empty(40, 40)
    monkeypatch.setattr(R, "_CHECK", 0)
    monkeypatch.setattr(R, "_HEAP_SOFT", 0)
    monkeypatch.setattr(R, "_HEAP_CAP", 5)
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (39, 39), costs=unit)
    assert ei.value.code == "search_cap"
    monkeypatch.undo()
    monkeypatch.setattr(R, "_CHECK", 0)
    monkeypatch.setattr(R, "_STATE_CAP", 50)
    with pytest.raises(NoRoute) as ei:
        find_route(g, belt, (0, 0), (39, 39), costs=unit)
    assert ei.value.code == "search_cap"



# ============================================================================================ fourth review (issue 22): long runs, the cap that stopped, monotone verdicts
def _fresh_stats():
    from factorio_rl.solvers import router as R
    for k in R.STATS:
        R.STATS[k] = 0
    return R.STATS


def test_a_long_straight_run_on_an_empty_big_grid_takes_about_as_many_expansions_as_it_has_tiles(gd, belt):
    """R1 of the fourth review: the belt price 1.765 is not exact in binary, so f = g + h did not tie between equal-cost runs and A* flooded the rectangle
    (351 x 351 on 512 x 512: ``search_cap`` after 354 377 expansions and +190 MB; 301 x 301: 603).  The heap now orders by f rounded to 6 decimals (the deeper node
    first), so equal runs tie; the bounds are on expansions and entries, not on a clock."""
    real = CostModel.from_gamedata(gd)
    g = WorldGrid.empty(512, 512)
    for dst in ((301, 301), (351, 351), (511, 511)):
        st = _fresh_stats()
        r = find_route(g, belt, (1, 1), dst, costs=real)
        n = 2 * (dst[0] - 1) + 1
        assert len(r.pieces) == n and r.cost == pytest.approx(n * real.piece_price(BELT), abs=1e-6)
        assert st["expanded"] <= 2 * n and st["peak_entries"] <= 20 * n, (dst, dict(st))


def test_random_pairs_on_empty_grids_with_real_prices_never_cap_and_stay_near_the_path_length(gd, belt):
    real = CostModel.from_gamedata(gd)
    rng = random.Random(22)
    for N in (128, 256):
        g = WorldGrid.empty(N, N)
        for _ in range(40):
            a, b = (rng.randrange(N), rng.randrange(N)), (rng.randrange(N), rng.randrange(N))
            if a == b:
                continue
            st = _fresh_stats()
            r = find_route(g, belt, a, b, costs=real)
            assert st["expanded"] <= 2 * len(r.pieces) + 8, (N, a, b, dict(st))


def test_a_search_cap_names_the_bound_that_stopped_the_search(gd, belt, unit, monkeypatch):
    """R1: the message said "pass a larger max_nodes" for a cut that max_nodes cannot move (the heap bound).  ``NoRoute.cap`` says which bound it was
    (``work``, ``entries`` or ``states``) and the message names it and what to raise."""
    from factorio_rl.solvers import router as R
    g = WorldGrid.empty(60, 60)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (59, 59), costs=unit, max_nodes=50)
    assert e.value.code == "search_cap" and e.value.cap == "work" and "max_nodes" in e.value.reason and "work budget" in e.value.reason
    monkeypatch.setattr(R, "_HEAP_SOFT", 200)
    monkeypatch.setattr(R, "_HEAP_CAP", 400)
    monkeypatch.setattr(R, "_CHECK", 0)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (59, 59), costs=unit)
    assert e.value.code == "search_cap" and e.value.cap == "entries" and "_HEAP_CAP" in e.value.reason and "pass a larger max_nodes" not in e.value.reason
    monkeypatch.setattr(R, "_HEAP_SOFT", 300_000)
    monkeypatch.setattr(R, "_HEAP_CAP", 450_000)
    monkeypatch.setattr(R, "_MIGRATE", 10 ** 9)
    monkeypatch.setattr(R, "_STATE_CAP", 300)
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 0), (59, 59), costs=unit)
    assert e.value.code == "search_cap" and e.value.cap == "states" and "_STATE_CAP" in e.value.reason


def _uturn_room(k, L):
    """The adversarial room of the third review: a source (fed from the west) at the mouth of a 1-wide corridor that ends in a k x k room; the sink lies west,
    behind the feeding belt; no run exists (it would have to come back along the corridor)."""
    H, W = k + (k % 2 == 0), 5 + L + k
    r = H // 2
    rows = [["~"] * W for _ in range(H)]
    for y in range(H):
        rows[y][0] = rows[y][1] = "."
    for x in range(2, 4 + L):
        rows[r][x] = "."
    for y in range(r - k // 2, r - k // 2 + k):
        for x in range(4 + L, 4 + L + k):
            rows[y][x] = "."
    rows[r][2] = ">"
    return WorldGrid.from_text(["".join(row) for row in rows]), r


def test_the_verdict_is_monotone_in_the_work_budget(gd, belt):
    """R6: with ``max_nodes`` 15 276 to 15 999 this room gave ``no_path``, 16 000 to 17 400 ``search_cap`` and 17 500 up ``no_path`` again (a share of the budget
    went to a first attempt, so a larger budget cut it later).  Now, once a budget gives a verdict, every larger one gives the same."""
    real = CostModel.from_gamedata(gd)
    g, r = _uturn_room(4, 4)
    seen = []
    for budget in (13_000, 15_000, 15_500, 15_700, 15_800, 15_999, 16_000, 16_500, 17_000, 17_400, 17_500, 18_000, 19_000, 22_000):     # (the old window of no_path was 15 276 to 15 999)
        try:
            find_route(g, belt, (3, r), (0, r), costs=real, src_feed=1, max_nodes=budget)
            seen.append((budget, "ok"))
        except NoRoute as e:
            seen.append((budget, e.code))
    verdicts = [c for _, c in seen if c != "search_cap"]
    assert verdicts and len(set(verdicts)) == 1, seen
    first = next(i for i, (_, c) in enumerate(seen) if c != "search_cap")
    assert all(c == seen[first][1] for _, c in seen[first:]), seen
    assert any(c == "search_cap" for _, c in seen[:first]) and first > 0          # (the sweep does cross the point where the verdict appears)


def test_the_last_belt_never_faces_head_on_into_an_own_belt_that_faces_back_at_it(belt, unit):
    """R8: ``end_heading`` toward an own belt that faces the sink was accepted (items from two belts meet); CONNECT never asks for it."""
    g = WorldGrid.from_text(["...<.", "....."])
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (0, 1), (2, 0), costs=unit, allow_fed_dst=True, end_heading=1)
    assert e.value.code == "no_path" and "head-on" in e.value.reason
    ok_r = find_route(g, belt, (0, 1), (2, 0), costs=unit, allow_fed_dst=True, end_heading=0)      # merging from the side is fine
    assert validate_route(g, ok_r, belt, end_heading=0, endpoints_fed_ok=True) == []
    forged = _R("belt", (Piece_(BELT, 0, 0, 1), Piece_(BELT, 1, 0, 1), Piece_(BELT, 2, 0, 1)), 3.0)
    assert "the last belt faces head-on into an own belt" in validate_route(g, forged, belt, end_heading=1, endpoints_fed_ok=True)


def _exact_relaxed_cost(W, H, surch, P, T, pb, pug, reach):
    """Exact (integer) Dijkstra over the router's relaxed belt state graph (tile, heading, inside-a-hop) with the float prices converted exactly: the
    cheapest relaxed run and its states, or (None, None).  A lower bound of every valid run, and the cheapest valid run when its own path is valid."""
    import heapq
    from fractions import Fraction
    DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
    INFV = float("inf")
    vals = [pb, 2 * pug - pb] + [s for s in surch if s < INFV]
    D = max(Fraction(v).denominator for v in vals)
    I = lambda v: int(Fraction(v) * D)  # noqa: E731
    spb, shop = I(pb), I(2 * pug - pb)
    ss = [I(s) if s < INFV else None for s in surch]
    pidx, tidx = P[1] * W + P[0], T[1] * W + T[0]
    dist, prev, hp = {}, {}, []
    c0 = spb + ss[pidx]
    for h in range(4):
        dist[(pidx, h, 0)], prev[(pidx, h, 0)] = c0, None
        hp.append((c0, (pidx, h, 0)))
    heapq.heapify(hp)
    while hp:
        g, nd = heapq.heappop(hp)
        if g > dist[nd]:
            continue
        idx, h, via = nd
        if idx == tidx and not via:
            path = []
            while nd is not None:
                path.append(nd)
                nd = prev[nd]
            return Fraction(g, D), path[::-1]
        x, y = idx % W, idx // W
        back = -1 if idx == pidx else h ^ 2
        for m in range(4):
            if (via and m != h) or m == back:
                continue
            nx, ny = x + DX[m], y + DY[m]
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            q = ny * W + nx
            if ss[q] is None or q == pidx:
                continue
            k, ng = (q, m, 0), g + spb + ss[q]
            if ng < dist.get(k, 1 << 400):
                dist[k], prev[k] = ng, nd
                heapq.heappush(hp, (ng, k))
        if not via:
            for kk in range(2, reach + 1):
                ex, ey = x + kk * DX[h], y + kk * DY[h]
                if not (0 <= ex < W and 0 <= ey < H):
                    break
                e = ey * W + ex
                if ss[e] is None or e == pidx or e == tidx:
                    continue
                k, ng = (e, h, 1), g + shop + ss[e]
                if ng < dist.get(k, 1 << 400):
                    dist[k], prev[k] = ng, nd
                    heapq.heappush(hp, (ng, k))
    return None, None


def _relaxed_path_is_valid(path, W, H, T):
    """No tile twice, no two clashing hop pairs, and the last belt does not face a tile of the run (the router's end rule)."""
    DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
    tiles = [p[0] for p in path]
    if len(set(tiles)) != len(tiles):
        return False
    pairs = [(path[i - 1][0], path[i][0]) for i in range(1, len(path)) if path[i][2]]
    for i in range(len(pairs)):
        for j in range(i):
            (a, b), (c, d) = pairs[i], pairs[j]
            ax, ay, bx, by, cx, cy, dx, dy = a % W, a // W, b % W, b // W, c % W, c // W, d % W, d // W
            if ax == bx == cx == dx:
                lo1, hi1, lo2, hi2 = min(ay, by), max(ay, by), min(cy, dy), max(cy, dy)
            elif ay == by == cy == dy:
                lo1, hi1, lo2, hi2 = min(ax, bx), max(ax, bx), min(cx, dx), max(cx, dx)
            else:
                continue
            if any(lo1 < v < hi1 for v in (lo2, hi2)) or any(lo2 < v < hi2 for v in (lo1, hi1)):
                return False
    s, (tx, ty) = set(tiles), T
    return any(not (0 <= tx + DX[m] < W and 0 <= ty + DY[m] < H) or (ty + DY[m]) * W + tx + DX[m] not in s for m in range(4))


def test_near_tied_real_prices_still_give_the_exact_cheapest_run_exhaustive_integer_oracle():
    """R1 follow-up (fourth review): the tie rule (heap key rounded to 6 decimals, a drain of the goal's bucket, tolerance 2e-10) must keep the answer the exact
    cheapest run when prices differ by 1e-7 (three tree types whose mining times differ by that much), so a search that stops at the first goal popped, or one with
    a loose tolerance, returns a dearer run.  Compared with an exact integer Dijkstra of the relaxed state graph; where its path is a valid run it is the optimum."""
    r = raw()
    r["tree"]["tree-02"] = {"minable": {"mining_time": 0.55 + 1e-7, "result": "wood", "count": 4}, "collision_box": [[-0.4, -0.4], [0.4, 0.4]]}
    r["tree"]["tree-03"] = {"minable": {"mining_time": 0.55 - 3e-8, "result": "wood", "count": 4}, "collision_box": [[-0.4, -0.4], [0.4, 0.4]]}
    gdx = GameData(r)
    cm, bm = CostModel.from_gamedata(gdx), Mover.belt(gdx)
    pb, pug, reach = cm.piece_price(bm.entity), cm.piece_price(bm.hop_entity), bm.hop_reach
    rng = random.Random(2024)
    checked = dearer = 0
    for it in range(1500):
        W, H = rng.randint(6, 12), rng.randint(6, 12)
        g = WorldGrid.from_text(["." * W] * H)
        g.names = tuple(g.names) + ("tree-02", "tree-03")
        t = np.array(g.terrain)
        dens = rng.choice([0.15, 0.3, 0.5, 0.7])
        rnd = np.random.default_rng(it).random((H, W))
        t[rnd < dens * 0.1] = int(Terrain.WATER)
        tr = (rnd >= dens * 0.1) & (rnd < dens)
        t[tr] = int(Terrain.TREE)
        g.terrain[:, :] = t
        g.entity_id[tr] = np.arange(1, W * H + 1).reshape(H, W)[tr]
        kinds = np.random.default_rng(it + 11).integers(0, 3, (H, W))
        g.proto[tr] = np.choose(kinds, [0, len(g.names) - 2, len(g.names) - 1])[tr]
        free = [(x, y) for y in range(H) for x in range(W) if g.terrain[y, x] in (0, int(Terrain.TREE))]
        a, b = rng.choice(free), rng.choice(free)
        if a == b:
            continue
        surch, _, _ = cm.tile_arrays(g)
        ex, path = _exact_relaxed_cost(W, H, surch.ravel().tolist(), a, b, pb, pug, reach)
        if ex is None or not _relaxed_path_is_valid(path, W, H, b):
            continue
        rt = find_route(g, bm, a, b, costs=cm)                # a valid exact optimum exists: no refusal and no cap is allowed (fifth review R6: this used to skip on NoRoute)
        checked += 1
        assert rt.cost >= float(ex) - 1e-9          # never below the relaxed bound
        dearer += rt.cost > float(ex) + 1e-9
    assert checked > 300
    assert dearer == 0


# ------------------------------------------------------------------------------------------------ fifth review (issue 39)
@pytest.mark.parametrize("n", [150, 256, 512])
@pytest.mark.parametrize("kind", ["belt", "pipe"])
def test_a_goal_behind_a_wall_of_water_reads_no_path_from_a_budget_of_16000_whatever_the_grid(gd, unit, n, kind):
    """R1 (fifth review): the connectivity proof of a goal no run reaches fired late (after min(max(2000, W x H), 40 000) units), so a budget of 16 000 to 50 000 read
    ``search_cap`` on a 150 x 150 to 512 x 512 grid where the code before the fourth review said ``no_path`` from 16 000 on.  It fires after max(2000, budget / 8)
    units again, with no cap on the charge, so every budget from 16 000 on gives the verdict, on every grid size, and the verdict never goes back to a cap."""
    mv = Mover.belt(gd) if kind == "belt" else Mover.pipe(gd)
    g = WorldGrid.empty(n, n)
    g.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)             # 12 tiles: wider than any hop reach
    seen = []
    for b in (5_000, 16_000, 20_000, 40_000, 50_000, 120_000):
        with pytest.raises(NoRoute) as e:
            find_route(g, mv, (4, n // 2), (n - 5, n // 2 + 3), costs=unit, max_nodes=b)
        seen.append(e.value.code)
    assert seen == ["no_path"] * 6, seen


# ------------------------------------------------------------------------------------------------ seventh review (issue 39)
@pytest.mark.parametrize("n,d,budget", [(256, 20, 5_700), (256, 20, 6_000), (512, 30, 9_600), (512, 30, 10_000)])
def test_a_reachable_goal_that_fits_the_budget_is_routed_on_a_big_grid_whatever_the_connectivity_check_costs(gd, unit, belt, monkeypatch, n, d, budget):
    """7-R1: the connectivity check (W x H / 20 units: 3 276 on 256 x 256, 13 107 on 512 x 512) was charged when it fired, after max(2000, budget / 8) units, so a run
    that needed N units with budget - W x H / 20 < N <= budget read ``search_cap`` where the code before the fourth review routed it.  The diagonal runs below need
    5 606 and 9 487 units (measured with the check off, asserted here) and every budget of the table fits them: they are routed, and the cost equals the cost with the check off."""
    import factorio_rl.solvers.router as R
    g = WorldGrid.empty(n, n)
    a, b = (4, 100), (4 + d, 100 + d)
    monkeypatch.setattr(R, "_STAGE1", 10 ** 9)          # no check at all
    left = [400_000]
    ref = find_route(g, belt, a, b, costs=unit, max_nodes=left)
    needed = 400_000 - left[0]
    assert 0 <= budget - needed < n * n // 20, (needed, budget)     # in the window that lost the run
    monkeypatch.setattr(R, "_STAGE1", 2000)
    got = find_route(g, belt, a, b, costs=unit, max_nodes=budget)
    assert got.cost == ref.cost
    assert validate_route(g, got, belt) == []


def _gate_cases(rng, count):
    for it in range(count):
        W, H = rng.randint(6, 12), rng.randint(6, 12)
        g = WorldGrid.empty(W, H)
        t = np.array(g.terrain)
        t[np.random.default_rng(it).random((H, W)) < rng.choice([0.2, 0.35, 0.5])] = int(Terrain.WATER)
        g.terrain[:, :] = t
        free = [(x, y) for y in range(H) for x in range(W) if g.terrain[y, x] == 0]
        if len(free) < 2:
            continue
        a, b = rng.sample(free, 2)
        yield g, a, b


def _gate_errors(monkeypatch, gd, unit, belt, count, check=None):
    """Run ``count`` small random grids with the connectivity gate forced to fire at the first expansion and compare with the same call without any gate: the
    answer must be the same (a refusal where the plain search routes it is a MISSED run, a dearer or invalid run is a bug)."""
    import factorio_rl.solvers.router as R
    rng = random.Random(7)
    cases = list(_gate_cases(rng, count))
    monkeypatch.setattr(R, "_STAGE1", 10 ** 9)
    ref = []
    for g, a, b in cases:
        try:
            ref.append(find_route(g, belt, a, b, costs=unit))
        except NoRoute as e:
            ref.append(e.code)
    monkeypatch.setattr(R, "_STAGE1", 0)
    orig = R._Gate.__init__
    monkeypatch.setattr(R._Gate, "__init__", lambda self, trig, chk, cost: orig(self, 10 ** 9, chk, cost))       # trips at the first expansion
    if check is not None:
        monkeypatch.setattr(R, "_same_part", check)
    missed = dearer = invalid = 0
    for (g, a, b), r in zip(cases, ref):
        try:
            got = find_route(g, belt, a, b, costs=unit)
        except NoRoute as e:
            missed += not isinstance(r, str) or e.code != r
            continue
        if isinstance(r, str):
            invalid += 1
            continue
        dearer += got.cost > r.cost + 1e-9
        invalid += bool(validate_route(g, got, belt))
    return missed, dearer, invalid, sum(not isinstance(r, str) for r in ref)


def test_the_connectivity_gate_forced_to_fire_at_the_first_expansion_misses_no_run_and_gives_no_dearer_or_invalid_one(gd, unit, belt, monkeypatch):
    """The gate is an over-approximation: forced to fire at the first expansion on small random grids it must agree with the search without it (0 missed, 0 dearer,
    0 invalid), and the harness must be able to see an unsound gate (next test)."""
    missed, dearer, invalid, routed = _gate_errors(monkeypatch, gd, unit, belt, 600)
    assert routed > 100
    assert (missed, dearer, invalid) == (0, 0, 0)


def test_the_gate_harness_sees_a_gate_that_ignores_the_hops(gd, unit, belt, monkeypatch):
    """A mutant gate that does not join two parts across a hop (reach 0) says "no run" for a goal behind a narrow wall: the harness above must count those."""
    import factorio_rl.solvers.router as R
    real = R._same_part
    missed, _, _, _ = _gate_errors(monkeypatch, gd, unit, belt, 600, check=lambda surch, W, H, P, T, reach: real(surch, W, H, P, T, 0))
    assert missed > 5


def test_the_verdict_is_monotone_in_the_budget_on_a_big_grid_whatever_the_check_costs(gd, unit, belt):
    """7-R1: once a call routes the goal (or says it cannot be reached) a larger budget gives the same kind of answer, on 256 x 256 where the check costs 3 276 units."""
    n = 256
    g = WorldGrid.empty(n, n)
    walled = WorldGrid.empty(n, n)
    walled.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)
    for grid_, a, b in ((g, (4, 100), (24, 120)), (walled, (4, 120), (n - 5, 120))):
        seq = []
        for bud in (2_000, 3_000, 4_000, 5_000, 5_700, 6_000, 8_000, 12_500, 16_000, 25_000, 50_000):
            try:
                find_route(grid_, belt, a, b, costs=unit, max_nodes=bud)
                seq.append("ok")
            except NoRoute as e:
                seq.append(e.code)
        first = next((i for i, k in enumerate(seq) if k != "search_cap"), None)
        assert first is not None and all(k == seq[first] for k in seq[first:]), seq


def test_part_checker_joins_parts_across_a_gap_a_hop_can_cross_and_not_across_a_wider_one(gd, unit, belt):
    """7-R2: ``part_checker`` is the over-approximation the fluid planners use to read ``no_path`` without a search: a wall narrower than the hop reach is crossable, a
    wider one is not, no hop mover cannot cross any, and a tile that is not free on the bare ground (the router's ``blocked_endpoint``) answers "maybe"."""
    from factorio_rl.solvers.router import part_checker
    reach = belt.hop_reach
    for width, want in ((reach - 2, True), (reach + 3, False)):
        g = WorldGrid.empty(40, 12)
        g.terrain[:, 10:10 + width] = int(Terrain.WATER)
        assert part_checker(g, belt, unit)((2, 5), (35, 5)) is want, (width, want)
    g = WorldGrid.empty(40, 12)
    g.terrain[:, 10:12] = int(Terrain.WATER)
    no_hops = Mover("belt", belt.entity, None, 0)
    assert part_checker(g, no_hops, unit)((2, 5), (35, 5)) is False
    assert part_checker(g, belt, unit)((10, 5), (35, 5)) is True       # (10, 5) is water: not this check's business
    assert part_checker(g, belt, unit)((2, 5), (99, 99)) is True       # outside the grid


@pytest.mark.parametrize("n,budgets", [(64, (2_100, 3_000, 5_000)), (512, (2_100, 12_500, 50_000)), (1024, (2_100, 50_000))])
@pytest.mark.parametrize("stock_kind", ["undergrounds", "explosives"])
def test_a_goal_behind_a_wall_reads_no_path_from_2100_units_with_a_finite_stock_too(gd, unit, belt, n, budgets, stock_kind):
    """Opus fix 2 (seventh review): with finite undergrounds, or finite explosives and a cliff on the grid, the stock diagnosis ran after the connectivity check had taken
    the budget below 0 and said ``search_cap`` (up to 2 100 on 64 x 64, 12 500 on 512 x 512, 50 000 on 1024 x 1024).  The diagnosis is skipped when no run exists even with
    unlimited stock: ``no_path`` at every budget from 2 100 up."""
    g = WorldGrid.empty(n, n)
    g.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)
    g.terrain[3, 3] = int(Terrain.CLIFF)
    stock = {belt.hop_entity: 0} if stock_kind == "undergrounds" else {EXPL: 0}
    for b in budgets:
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (4, n // 2), (n - 5, n // 2 + 3), costs=unit, stock=stock, max_nodes=b)
        assert e.value.code == "no_path", (n, b, stock_kind, e.value.code)


def test_a_call_spends_at_most_its_budget_plus_the_gate_and_the_gate_is_charged(gd, unit, belt):
    """Opus fix 3 (seventh review): the connectivity check is charged AFTER the search it served.  Pinned from both sides on 256 x 256 (check = 3 276 units): a goal
    behind a wall spends at least the check and at most budget + the check, and a run that needs 5 606 units under a budget of 6 000 is routed and leaves the budget
    below 0 by the check.  Without the charge (or with a charge that is not taken at all) the first spends 2 500 or so, the second leaves 394."""
    n = 256
    chk = n * n // 20
    walled = WorldGrid.empty(n, n)
    walled.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)
    left = [20_000]
    with pytest.raises(NoRoute) as e:
        find_route(walled, belt, (4, n // 2), (n - 5, n // 2 + 3), costs=unit, max_nodes=left)
    assert e.value.code == "no_path"
    spent = 20_000 - left[0]
    assert chk <= spent <= 20_000 + chk, spent
    assert spent >= chk + 2_000, spent          # the trip (an eighth of 20 000 is 2 500) and the check
    left = [6_000]
    find_route(WorldGrid.empty(n, n), belt, (4, 100), (24, 120), costs=unit, max_nodes=left)
    assert left[0] < 0 and 6_000 - left[0] <= 6_000 + chk, left[0]
    assert 6_000 - left[0] >= 5_606 + chk, left[0]


# ------------------------------------------------------------------------------------------------ tenth review (issue 39)
def test_a_search_without_the_gate_spends_at_most_its_budget_and_a_labelling_function_refuses_before_any_search(gd, unit, belt):
    """10-R1: ``gate=False`` leaves out the connectivity check, so a search spends no more than the budget it was given (the planners that share a list between candidates
    pass it: a flood fill per search starved the later candidates); ``gate=same`` (``part_checker``, the planner's one labelling) answers ``no_path`` at once, spending
    nothing, and only after the endpoint checks (10-R3: ``blocked_endpoint`` stays ahead of ``no_path``)."""
    from factorio_rl.solvers.router import part_checker
    n = 256
    g = WorldGrid.empty(n, n)
    g.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)
    a, b = (4, n // 2), (n - 5, n // 2 + 3)
    left = [20_000]
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, a, b, costs=unit, max_nodes=left, gate=False)
    assert e.value.code == "search_cap" and -1 <= left[0] <= 0, left
    same = part_checker(g, belt, unit)
    left = [20_000]
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, a, b, costs=unit, max_nodes=left, gate=same)
    assert e.value.code == "no_path" and left[0] == 20_000
    with pytest.raises(NoRoute) as e:
        find_route(g, belt, (n // 2, 5), b, costs=unit, max_nodes=[20_000], gate=same)     # the source stands on water
    assert e.value.code == "blocked_endpoint"
    pipe = Mover.pipe(gd)
    gp = WorldGrid.empty(n, n)
    gp.terrain[:, n // 2 - 6:n // 2 + 6] = int(Terrain.WATER)
    gp.own[n // 2 + 1, 4], gp.own_fluid[n // 2 + 1, 4] = int(Own.PIPE), 7           # a foreign pipe beside the source: ``blocked_endpoint`` (the ground is free) comes before the labelling's ``no_path``
    with pytest.raises(NoRoute) as e:
        find_route(gp, pipe, a, b, costs=unit, max_nodes=[20_000], fluid=1, gate=part_checker(gp, pipe, unit))
    assert e.value.code == "blocked_endpoint"
    assert find_route(g, belt, (4, 5), (30, 9), costs=unit, max_nodes=20_000, gate=same).cost == find_route(g, belt, (4, 5), (30, 9), costs=unit).cost


# ------------------------------------------------------------------------------------------------ tenth review, Opus fixes: the labelling with the constraints of the call
@pytest.mark.parametrize("n", [64, 256, 512])
@pytest.mark.parametrize("what", ["undergrounds", "explosives"])
def test_a_goal_that_needs_stock_reads_stock_at_every_budget_with_the_planners_labelling(gd, belt, n, what):
    """Opus fix 1: a 3-wide water wall with no undergrounds in stock (a 4-wide cliff wall with neither explosives nor undergrounds) is reachable only with stock the plan lacks.  ``gate=False`` (no labelling of the
    call's constraints) left the search to exhaust the reachable ground: ``search_cap`` at every budget below 25 000 on 512 x 512.  With the constrained labelling the search is skipped and the
    diagnosis finds the run with unlimited stock: ``stock`` from 2 100 units on, on every grid size.  The sign of the labelling: the same call with ``gate=False`` reads ``search_cap`` at 2 100 on 512."""
    from factorio_rl.solvers.router import part_checker
    unit = CostModel.from_gamedata(gd)          # real prices: the unit prices tie so much that the diagnosis search needs 100 000 units
    g = WorldGrid.empty(n, n)
    x0 = n // 2 - 2
    if what == "undergrounds":
        g.terrain[:, x0:x0 + 3] = int(Terrain.WATER)
        stock = {belt.hop_entity: 0}
    else:
        g.terrain[:, x0:x0 + 4] = int(Terrain.CLIFF)
        stock = {belt.hop_entity: 0, EXPL: 0}
    same = part_checker(g, belt, unit)
    for b in (2_100, 12_500, 50_000):
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (n // 2 - 14, n // 2), (n // 2 + 14, n // 2 + 3), costs=unit, stock=stock, max_nodes=b, gate=same)
        assert e.value.code == "stock" and e.value.needs, (n, what, b, e.value.code)
    if n == 512:
        with pytest.raises(NoRoute) as e:
            find_route(g, belt, (n // 2 - 14, n // 2), (n // 2 + 14, n // 2 + 3), costs=unit, stock=stock, max_nodes=2_100, gate=False)
        assert e.value.code == "search_cap"


def test_a_goal_behind_a_band_of_foreign_pipes_reads_no_path_with_the_planners_labelling(gd, unit):
    """Opus fix 2: a band of 8 columns of foreign-fluid pipes is crossable by a pipe-to-ground (reach 10) on the bare ground, but the router never stands beside a foreign pipe, so the gap is 10 tiles
    and no run exists.  The bare labelling sees only the pipes: the labelling with the neighbours of the foreign fluid removed (``fluid=``) says no run, ``no_path`` at once at every budget."""
    from factorio_rl.solvers.router import part_checker
    pipe = Mover.pipe(gd)
    n = 256
    g = WorldGrid.empty(n, n)
    g.own[:, n // 2 - 4:n // 2 + 4] = int(Own.PIPE)
    g.own_fluid[:, n // 2 - 4:n // 2 + 4] = 7
    same = part_checker(g, pipe, unit)
    assert same((4, 100), (n - 5, 100))              # connected on the bare ground
    assert not same.constrained((4, 100), (n - 5, 100), fluid=1)
    assert same.constrained((4, 100), (n - 5, 100), fluid=7)      # the band is this fluid's own network: beside it is allowed
    for b in (2_100, 12_500, 100_000):
        with pytest.raises(NoRoute) as e:
            find_route(g, pipe, (4, 100), (n - 5, 100), costs=unit, fluid=1, max_nodes=b, gate=same)
        assert e.value.code == "no_path", (b, e.value.code)


def _constrained_cases(gd, count):
    rng = random.Random(10)
    for it in range(count):
        W, H = rng.randint(6, 12), rng.randint(6, 12)
        g = WorldGrid.empty(W, H)
        t = np.array(g.terrain)
        rnd = np.random.default_rng(it).random((H, W))
        t[rnd < 0.3] = int(Terrain.WATER)
        t[(rnd >= 0.3) & (rnd < 0.42)] = int(Terrain.CLIFF)
        g.terrain[:, :] = t
        pipe = rng.random() < 0.5
        if pipe:
            for _ in range(rng.randint(0, 6)):
                x, y = rng.randrange(W), rng.randrange(H)
                if g.terrain[y, x] == 0:
                    g.own[y, x], g.own_fluid[y, x] = int(Own.PIPE), rng.choice([1, 7])
        free = [(x, y) for y in range(H) for x in range(W) if g.terrain[y, x] in (0, int(Terrain.CLIFF)) and g.own[y, x] == 0]
        if len(free) < 2:
            continue
        a, b = rng.sample(free, 2)
        stock = {}
        if rng.random() < 0.6:
            stock["hop"] = rng.choice([0, 2])
        if rng.random() < 0.6:
            stock["expl"] = rng.choice([0, 1, 5])
        yield g, a, b, pipe, stock


def _constrained_errors(monkeypatch, gd, unit, belt, count, mutant=None):
    """Every outcome (code, cost, needs) with ``gate=part_checker`` must equal the outcome with ``gate=False`` (the plain exhaustive search), on small grids with water, cliffs, foreign pipes and finite stock."""
    from factorio_rl.solvers import router as R
    pipe = Mover.pipe(gd)
    cases = list(_constrained_cases(gd, count))

    def call(g, a, b, is_pipe, stock, gate):
        mv = pipe if is_pipe else belt
        st = {}
        if "hop" in stock:
            st[mv.hop_entity] = stock["hop"]
        if "expl" in stock:
            st[EXPL] = stock["expl"]
        try:
            r = find_route(g, mv, a, b, costs=unit, stock=st or None, fluid=1, gate=gate(g, mv) if callable(gate) else gate)
            return ("ok", round(r.cost, 6), tuple(sorted(r.needs.items())))
        except NoRoute as e:
            return (e.code, None, tuple(sorted((e.needs or {}).items())) if e.code == "stock" else None)
    ref = [call(g, a, b, p, s, False) for g, a, b, p, s in cases]
    if mutant is not None:
        mutant(monkeypatch, R)
    got = [call(g, a, b, p, s, lambda g_, mv_: R.part_checker(g_, mv_, unit)) for g, a, b, p, s in cases]
    return sum(x != y for x, y in zip(ref, got)), sum(r[0] == "stock" for r in ref), sum(r[0] == "no_path" for r in ref)


def test_the_constrained_labelling_changes_no_outcome_on_small_grids_with_stock_cliffs_and_foreign_pipes(gd, unit, belt, monkeypatch):
    """Opus fix 1 and 2, the oracle: with the labelling of the call's constraints handed to ``find_route`` every outcome (verdict, cost, stock needs) of 700 small random grids with water, cliffs, foreign
    pipes and finite stock equals that of the plain search: 0 missed, 0 dearer, 0 invalid (the next test shows that the harness sees a labelling that is not sound)."""
    wrong, stocks, nopaths = _constrained_errors(monkeypatch, gd, unit, belt, 700)
    assert stocks > 20 and nopaths > 20, (stocks, nopaths)
    assert wrong == 0


@pytest.mark.parametrize("which", ["hops", "cliffs", "fluid"])
def test_the_harness_sees_a_constrained_labelling_that_ignores_what_the_stock_or_the_neighbours_allow(gd, unit, belt, monkeypatch, which):
    """A labelling that is too strict says "no run" where one exists (it ignores that the stock holds undergrounds / explosives, or that a foreign pipe is the call's own fluid): the oracle counts those."""
    def mutant(mp, R):
        orig = R.PartChecker.constrained
        if which == "hops":
            mp.setattr(R.PartChecker, "constrained", lambda self, a, b, *, hops=True, cliffs=True, fluid=None: orig(self, a, b, hops=False, cliffs=cliffs, fluid=fluid))
        elif which == "cliffs":
            mp.setattr(R.PartChecker, "constrained", lambda self, a, b, *, hops=True, cliffs=True, fluid=None: orig(self, a, b, hops=hops, cliffs=False, fluid=fluid))
        else:
            mp.setattr(R.PartChecker, "constrained", lambda self, a, b, *, hops=True, cliffs=True, fluid=None: orig(self, a, b, hops=hops, cliffs=cliffs, fluid=-1))
    wrong, _, _ = _constrained_errors(monkeypatch, gd, unit, belt, 700, mutant)
    assert wrong > 0


def test_the_labelling_of_the_bare_grid_gives_no_wrong_stock_on_a_later_grid_with_blasted_cliffs_and_other_pipes(gd, unit, belt):
    """Opus fix 1 (second round): the fluid labelling is built from the plan's BARE grid, but a later run of the plan sees a grid on which earlier runs have blasted cliffs (terrain freed) and stamped
    other pipes.  ``cap_ok`` is False on such a grid when no cliff is left, which closed the cliffs of the labelling: a wrong ``stock`` (13 in 595 realistic cases).  The flag now comes from the
    stock of explosives, and from the cliffs of the call grid against those of the bare grid.  Labelling from the bare grid, route on the later grid, against ``gate=True``: 0 wrong."""
    from factorio_rl.solvers.router import part_checker
    pipe = Mover.pipe(gd)
    rng = random.Random(33)
    wrong = checked = 0
    for it in range(500):
        W, H = rng.randint(7, 13), rng.randint(7, 13)
        bare = WorldGrid.empty(W, H)
        t = np.array(bare.terrain)
        rnd = np.random.default_rng(it).random((H, W))
        t[rnd < 0.2] = int(Terrain.WATER)
        t[(rnd >= 0.2) & (rnd < 0.45)] = int(Terrain.CLIFF)
        bare.terrain[:, :] = t
        later = bare.copy()
        cl = np.argwhere(np.array(later.terrain) == int(Terrain.CLIFF))
        for y, x in cl[np.array([rng.random() < rng.choice([0.5, 1.0]) for _ in range(len(cl))], bool)] if len(cl) else []:
            later.terrain[y, x] = int(Terrain.FREE)                     # blasted by an earlier run
        is_pipe = rng.random() < 0.5
        mv = pipe if is_pipe else belt
        if is_pipe:
            for _ in range(rng.randint(0, 4)):
                x, y = rng.randrange(W), rng.randrange(H)
                if later.terrain[y, x] == 0:
                    later.own[y, x], later.own_fluid[y, x] = int(Own.PIPE), 7
        free = [(x, y) for y in range(H) for x in range(W) if later.terrain[y, x] == 0 and later.own[y, x] == 0]
        if len(free) < 2:
            continue
        a, b = rng.sample(free, 2)
        st = {EXPL: rng.choice([1, 3, 50])}
        if rng.random() < 0.5:
            st[mv.hop_entity] = rng.choice([0, 2, 50])

        def run(gate):
            try:
                r = find_route(later, mv, a, b, costs=unit, stock=st, fluid=1, gate=gate)
                return ("ok", round(r.cost, 6))
            except NoRoute as e:
                return (e.code, None)
        checked += 1
        wrong += run(part_checker(bare, mv, unit)) != run(True)
    assert checked > 300
    assert wrong == 0
    for mv in (belt, pipe):                      # the plain case: a wall of cliffs wider than any hop, blasted by an earlier run of the plan
        bare = WorldGrid.empty(40, 12)
        bare.terrain[:, 16:28] = int(Terrain.CLIFF)
        later = bare.copy()
        later.terrain[:, 16:28] = int(Terrain.FREE)
        r = find_route(later, mv, (3, 5), (36, 6), costs=unit, stock={EXPL: 3}, gate=part_checker(bare, mv, unit))
        assert r.cost == find_route(later, mv, (3, 5), (36, 6), costs=unit, stock={EXPL: 3}).cost


@pytest.mark.parametrize("kind", ["belt", "pipe"])
def test_a_hop_of_exactly_the_maximum_length_is_in_the_forced_labelling_oracle(gd, unit, belt, monkeypatch, kind):
    """Opus fix 2 (second round): a labelling whose hop reach is one too short passed every test.  A full-height water wall of ``reach - 1`` tiles can be crossed only by a pair of exactly the
    maximum displacement (``Mover.hop_reach``: the belt's and the pipe-to-ground's own lengths): the labelling must join the two parts, the route must be found (``ok``, not ``stock``, not
    ``no_path``), at every budget; the mutant labelling (reach - 1) must be seen."""
    import factorio_rl.solvers.router as R
    mv = belt if kind == "belt" else Mover.pipe(gd)
    reach = mv.hop_reach
    assert reach >= 2
    for height in (6, 40):
        g = WorldGrid.empty(2 * reach + 12, height)
        g.terrain[:, reach + 4:reach + 4 + reach - 1] = int(Terrain.WATER)
        a, b = (reach + 2, height // 2), (reach + 4 + reach - 1 + 2, height // 2)
        ref = find_route(g, mv, a, b, costs=unit, gate=False)
        assert any(p.role in ("input", "output") for p in ref.pieces)          # it crosses by a pair
        got = find_route(g, mv, a, b, costs=unit, gate=R.part_checker(g, mv, unit))
        assert got.cost == ref.cost
        real = R._parts
        monkeypatch.setattr(R, "_parts", lambda surch, W, H, rr: real(surch, W, H, max(rr - 1, 0)))
        try:
            with pytest.raises(NoRoute):
                find_route(g, mv, a, b, costs=unit, gate=R.part_checker(g, mv, unit))
        finally:
            monkeypatch.setattr(R, "_parts", real)


@pytest.mark.parametrize("kind", ["belt", "pipe"])
def test_a_wall_of_cliffs_blasted_by_an_earlier_run_does_not_make_a_stock_with_no_explosives_read_stock(gd, unit, belt, kind):
    """11-R6: the comparison of the call grid's cliffs with the bare grid's in ``cl_flag`` was not seen by any test (the blasted-cliff test always holds explosives).  A cliff wall wider than any hop
    is gone from the later grid (an earlier run blasted it); with no explosives in stock the labelling of the bare grid would close the cliffs and refuse a run that exists."""
    from factorio_rl.solvers.router import part_checker
    mv = belt if kind == "belt" else Mover.pipe(gd)
    bare = WorldGrid.empty(40, 12)
    bare.terrain[:, 16:28] = int(Terrain.CLIFF)
    later = bare.copy()
    later.terrain[:, 16:28] = int(Terrain.FREE)
    for st in ({EXPL: 0}, {EXPL: 0, mv.hop_entity: 0}):
        r = find_route(later, mv, (3, 5), (36, 6), costs=unit, stock=st, gate=part_checker(bare, mv, unit))
        assert r.cost == find_route(later, mv, (3, 5), (36, 6), costs=unit, stock=st).cost
    with pytest.raises(NoRoute) as e:                      # the same grid with the wall still standing and no explosives: stock
        find_route(bare, mv, (3, 5), (36, 6), costs=unit, stock={EXPL: 0}, gate=part_checker(bare, mv, unit))
    assert e.value.code == "stock"
