"""Fluid solvers of the scripted executor (factorio_rl/solvers/fluids.py, docs/SOLVER_FLUIDS.md, slice Q).

Pure tests on SYNTHETIC maps (grids built here from arrays, no game).  The prototypes (fluid boxes, ports, the pump rule, reaches) come from the
real data dump in the project cache (the tests skip when it is missing); the checks of a plan use the validator ``validate_fluid_plan``, which rebuilds
the pipe connection graph from the prototypes and shares nothing with the planners, and, where a test says so, plain geometry written in the test.
"""
import dataclasses
import random

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import Own, Terrain, WorldGrid
from factorio_rl.solvers.fluids import (boiler_rates, load_raw, FluidEnd, FluidError, FluidParams, FluidPlan, FluidProtos, Placed, blocks_for_demand, boilers_per_pump_default,
                                        find_machine_sites, plan_fluid_machine, plan_oil_field, plan_power, plan_pumpjacks, pump_sites, pumpjack_rate,
                                        rot_cell, validate_fluid_plan, _port_end)

pytestmark = pytest.mark.skipif(not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists(), reason="the data dump is not cached on this machine")

W_, E_, N_, S_ = 3, 1, 0, 2


@pytest.fixture(scope="module")
def gd():
    return GameData.load()


@pytest.fixture(scope="module")
def data():
    return FluidProtos.load()


def ok(grid, plan, data, gd, **kw):
    errs = validate_fluid_plan(grid, plan, data, gd, **kw)
    assert errs == [], errs


def net(g, x, y, nid):
    """An existing pipe of network ``nid`` on tile (x, y)."""
    g.own[y, x] = int(Own.PIPE)
    g.own_fluid[y, x] = nid


def runs_of(plan):
    return {f: [(x, y) for x, y, _ in tiles] for f, tiles in plan.info["runs"]}


def never_touch(plan):
    """No pipe of a run of one fluid is the same as, or beside, a pipe of a run of another fluid (the conservative form of the adjacency rule).  A pipe-to-ground
    joins only through its open side, so only plain pipes are compared (the validator checks the open sides)."""
    items = [(f, (x, y)) for f, tiles in plan.info["runs"] for x, y, role in tiles if role is None]
    for i, (f, a) in enumerate(items):
        for g, b in items[i + 1:]:
            if f != g:
                assert abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1, f"{f} at {a} touches {g} at {b}"


def sea(w, h, side, depth=8):
    g = WorldGrid.empty(w, h)
    sl = {"W": (slice(None), slice(0, depth)), "E": (slice(None), slice(w - depth, w)), "N": (slice(0, depth), slice(None)), "S": (slice(h - depth, h), slice(None))}[side]
    g.terrain[sl] = int(Terrain.WATER)
    return g


# ------------------------------------------------------------------------------------------------------------------------------ prototypes
def test_sizes_and_ports_come_from_the_dump(data):
    assert [data.size(e) for e in ("boiler", "steam-engine", "oil-refinery", "chemical-plant", "pumpjack", "offshore-pump", "pipe", "pipe-to-ground")] == \
        [(3, 2), (3, 5), (5, 5), (3, 3), (3, 3), (1, 1), (1, 1), (1, 1)]
    adv = {p.box: p.fluid for p in data.ports("oil-refinery", 0, "advanced-oil-processing")}
    assert adv == {0: "water", 1: "crude-oil", 2: "heavy-oil", 3: "light-oil", 4: "petroleum-gas"}
    basic = {p.box: p.fluid for p in data.ports("oil-refinery", 0, "basic-oil-processing")}
    assert basic == {0: None, 1: "crude-oil", 2: None, 3: None, 4: "petroleum-gas"}      # fluidbox_index 2 and 3 of the recipe
    plastic = {p.box: p.fluid for p in data.ports("chemical-plant", 0, "plastic-bar")}
    assert plastic[0] == "petroleum-gas" and plastic[1] is None and plastic[2] is None and plastic[3] is None
    with pytest.raises(FluidError):
        data.ports("chemical-plant", 0, "basic-oil-processing")     # the wrong machine for the recipe


def test_ports_rotate_with_the_entity(data):
    for ent, rec in (("oil-refinery", "advanced-oil-processing"), ("chemical-plant", "sulfur"), ("boiler", None), ("steam-engine", None)):
        w, h = data.size(ent)
        base = data.ports(ent, 0, rec)
        for d in range(4):
            rw, rh = (h, w) if d % 2 else (w, h)
            for p0, p in zip(base, data.ports(ent, d, rec)):
                assert p.side == (p0.side + d) % 4 and p.fluid == p0.fluid
                assert p.cell == rot_cell(*p0.cell, w, h, d) and 0 <= p.cell[0] < rw and 0 <= p.cell[1] < rh
    # the pumpjack lists its port cell per direction itself: it must agree with a rotation of the north one
    for d in range(4):
        assert data.ports("pumpjack", d)[0].cell == rot_cell(*data.ports("pumpjack", 0)[0].cell, 3, 3, d)


def test_pump_rule_is_read_from_the_prototype(data):
    r1, r2 = data.pump_rules("offshore-pump")
    assert data.rule_offsets(r1, 0) == [(0, 0)]
    assert sorted(data.rule_offsets(r2, 0)) == sorted([(-1, -2), (0, -2), (1, -2), (-1, -1), (0, -1), (1, -1)])   # water two deep and three wide ahead
    assert sorted(data.rule_offsets(r2, 3)) == sorted([(-2, -1), (-2, 0), (-2, 1), (-1, -1), (-1, 0), (-1, 1)])   # facing west


def test_boilers_per_pump_default_is_derived(gd, data):
    r = boiler_rates(data, gd, "offshore-pump", "boiler", "steam-engine")
    # BoilerPrototype: water = 1.8e6 / ((165 - 15) x 2000) = 6 / s, steam = 6 x 2000 / 200 = 60 / s, 2 engines of 30, one 1200 / s pump feeds 200 boilers
    assert (r["water_per_s"], r["steam_per_s"], r["engines_per_boiler"], r["boilers_per_pump"]) == (6.0, 60.0, 2, 200)
    assert boilers_per_pump_default(data, gd, "offshore-pump", "boiler") == 200
    assert FluidParams().pipe_throughput_cap == 20                  # the planners hold a block to 20 only as a designed cap for pipe throughput


# ------------------------------------------------------------------------------------------------------------------------------ the pump
def test_pump_sites_on_a_straight_shore_are_exactly_the_shore(data):
    g = WorldGrid.empty(40, 30)
    g.terrain[:, :12] = int(Terrain.WATER)
    assert set(pump_sites(g, data, "offshore-pump")) == {(12, y, W_) for y in range(1, 29)}      # water at x 10 and 11, three rows wide


def test_no_pump_site_for_a_one_tile_stream_or_no_water(gd, data):
    g = WorldGrid.empty(40, 30)
    g.terrain[:, 10] = int(Terrain.WATER)
    assert pump_sites(g, data, "offshore-pump") == []
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=2)
    assert e.value.code == "no_pump_site"
    with pytest.raises(FluidError) as e:
        plan_power(WorldGrid.empty(40, 30), data, gd, engines=2)
    assert e.value.code == "no_pump_site"


def test_pump_needs_land_under_it_and_a_free_tile(data):
    g = WorldGrid.empty(30, 20)
    g.terrain[:, :10] = int(Terrain.WATER)
    g.terrain[5, 10] = int(Terrain.TREE)
    g.own[8, 10] = int(Own.OTHER)
    s = set(pump_sites(g, data, "offshore-pump"))
    assert (10, 4, W_) in s and (10, 6, W_) in s and (10, 5, W_) not in s and (10, 8, W_) not in s      # a tree and an own entity take their tiles
    assert all(g.terrain[y, x] == int(Terrain.FREE) and g.own[y, x] == 0 for x, y, _ in s)
    # a pond of two columns: pumps on both of its long sides, facing in
    p = WorldGrid.empty(30, 20)
    p.terrain[3:17, 14:16] = int(Terrain.WATER)
    ps = set(pump_sites(p, data, "offshore-pump"))
    assert (13, 8, E_) in ps and (16, 8, W_) in ps and (13, 8, W_) not in ps


# ------------------------------------------------------------------------------------------------------------------------------ power block
def test_power_sizes_the_block_from_the_dump(gd, data):
    g = sea(70, 50, "W")
    p = plan_power(g, data, gd, demand_w=4.0e6, near=(35, 25))
    ent = [q.entity for q in p.placements]
    assert ent.count("steam-engine") == 5 and ent.count("boiler") == 3 and ent.count("offshore-pump") == 1      # 4 MW / 0.9 MW; 2 engines a boiler
    assert p.info["engines_per_boiler"] == int(gd.machines["boiler"].energy_w // gd.machines["steam-engine"].energy_w) == 2
    assert p.info["power_w"] >= 4.0e6
    assert p.bill["burner-inserter"] == 3 and p.bill["wooden-chest"] == 3 and p.bill["offshore-pump"] == 1
    ok(g, p, data, gd)
    one = plan_power(g, data, gd, demand_w=1.8e6, near=(35, 25))
    assert one.info["boilers"] == 1 and one.info["engines"] == 2
    tiny = plan_power(g, data, gd, demand_w=1.0, near=(35, 25))
    assert tiny.info["boilers"] == 1 and tiny.info["engines"] == 1


@pytest.mark.parametrize("side,facing", [("W", W_), ("E", E_), ("N", N_), ("S", S_)])
def test_power_block_on_every_shore_is_valid_and_geometrically_connected(gd, data, side, facing):
    g = sea(70, 50, side)
    p = plan_power(g, data, gd, engines=6, near=(35, 25))
    ok(g, p, data, gd)
    pump = next(q for q in p.placements if q.entity == "offshore-pump")
    assert pump.direction == facing                                 # water ahead
    # plain geometry: the tile in front of every boiler's steam port is the end tile of an engine that faces it
    engines = [q for q in p.placements if q.entity == "steam-engine"]
    for b in (q for q in p.placements if q.entity == "boiler"):
        steam = next(pt for pt in data.ports("boiler", b.direction) if pt.group == "output")
        front = (b.x + steam.cell[0] + [(0, -1), (1, 0), (0, 1), (-1, 0)][steam.side][0], b.y + steam.cell[1] + [(0, -1), (1, 0), (0, 1), (-1, 0)][steam.side][1])
        hit = [e for e in engines if front in data.tiles("steam-engine", e.direction, e.x, e.y)]
        assert hit, f"no engine in front of the boiler at {(b.x, b.y)}"
    never_touch(p)


def test_power_block_clears_trees_and_avoids_everything_else(gd, data):
    for seed in range(8):
        rng = np.random.RandomState(seed)
        g = sea(64, 48, "W", depth=int(rng.randint(5, 9)))
        land = g.terrain == int(Terrain.FREE)
        for kind, frac in ((Terrain.TREE, 0.10), (Terrain.ROCK, 0.02), (Terrain.ORE, 0.05), (Terrain.FOREIGN, 0.03)):
            m = land & (rng.rand(*land.shape) < frac)
            if kind in (Terrain.ORE, Terrain.FOREIGN):
                m[:, :44] = False                      # ore and foreign structures only in the east part: the block can always find room in the west
            g.terrain[m] = int(kind)
        g.names = ("tree-01", "big-rock")
        g.proto[g.terrain == int(Terrain.TREE)] = 0
        g.proto[g.terrain == int(Terrain.ROCK)] = 1
        g.entity_id[(g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK))] = np.arange(1, int(((g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK))).sum()) + 1)
        p = plan_power(g, data, gd, engines=int(rng.randint(1, 9)), near=(40, 24))
        ok(g, p, data, gd)
        never_touch(p)
        # the plan never stands on ore, foreign ground or water
        for q in p.placements:
            for (x, y) in data.tiles(q.entity, q.direction, q.x, q.y):
                assert g.terrain[y, x] in (int(Terrain.FREE), int(Terrain.TREE), int(Terrain.ROCK))


def test_a_block_longer_than_one_pump_can_be_assumed_to_feed_is_refused(gd, data):
    g = sea(70, 50, "W")
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=2 * 21, near=(35, 25))                    # 21 boilers: more than the derived 20
    assert e.value.code == "capacity"
    prm = FluidParams(boilers_per_pump=3)
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=7, near=(35, 25), params=prm)            # 4 boilers
    assert e.value.code == "capacity"
    p = plan_power(g, data, gd, engines=6, near=(35, 25), params=prm)            # 3 boilers: allowed
    ok(g, p, data, gd, boilers_per_pump=3)
    assert validate_fluid_plan(g, p, data, gd, boilers_per_pump=2)               # the validator holds the plan to the limit it is given
    assert blocks_for_demand(data, gd, 2 * 21 * 0.9e6) == [40, 2]
    assert blocks_for_demand(data, gd, 500 * 0.9e6, FluidParams(pipe_throughput_cap=None)) == [400, 100]      # the dump alone allows 200 boilers a pump
    assert blocks_for_demand(data, gd, 3 * 1.8e6, prm) == [6]
    assert blocks_for_demand(data, gd, 7 * 0.9e6, prm) == [6, 1]


def test_a_boiler_needs_a_fuel_feed_that_one_inserter_can_keep_up_with(gd, data):
    g = sea(70, 50, "W")
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=2, near=(35, 25), params=FluidParams(fuel="wood"))     # 0.9 wood/s against 0.79 items/s of a burner inserter
    assert e.value.code == "capacity"
    p = plan_power(g, data, gd, engines=2, near=(35, 25), params=FluidParams(fuel="solid-fuel"))
    ok(g, p, data, gd)
    bare = plan_power(g, data, gd, engines=2, near=(35, 25), params=FluidParams(fuel=None))
    assert "burner-inserter" not in bare.bill and "wooden-chest" not in bare.bill
    # the validator checks the fuel feed: take the inserter away
    broken = dataclasses.replace(p, placements=tuple(q for q in p.placements if q.entity != "burner-inserter"),
                                 bill={k: v for k, v in p.bill.items() if k != "burner-inserter"})
    assert any("no inserter" in m for m in validate_fluid_plan(g, broken, data, gd))


def test_max_run_tiles_is_an_explicit_designed_parameter(gd, data):
    g = sea(70, 50, "W")
    far = plan_power(g, data, gd, engines=2, near=(60, 25), params=FluidParams(pump_candidates=1, block_candidates=1))
    # no limit by default: the run may be as long as it likes
    assert far.info["run_tiles"] >= 1
    # the block is wanted far from the shore and one pump candidate only: a limit below the run refuses, a limit at it accepts
    n = far.info["run_tiles"]
    if n > 1:
        with pytest.raises(FluidError) as e:
            plan_power(g, data, gd, engines=2, near=(60, 25), params=FluidParams(pump_candidates=1, block_candidates=1, max_run_tiles=n - 1))
        assert e.value.code in ("capacity", "no_site", "no_path")
    plan_power(g, data, gd, engines=2, near=(60, 25), params=FluidParams(pump_candidates=1, block_candidates=1, max_run_tiles=n))


def test_power_stock_limits_are_honoured(gd, data):
    g = sea(70, 50, "W")
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=4, near=(35, 25), stock={"boiler": 1})
    assert e.value.code == "stock" and e.value.needs.get("boiler") == 2


# ------------------------------------------------------------------------------------------------------------------------------ machines and ports
def advanced_world():
    g = WorldGrid.empty(50, 40)
    ends = {"water": ((2, 28), W_, 5), "crude-oil": ((2, 32), W_, 6), "heavy-oil": ((20, 2), N_, 7), "light-oil": ((27, 2), N_, 8), "petroleum-gas": ((35, 2), N_, 9)}
    ids, fe = {}, {}
    for f, ((x, y), toward, nid) in ends.items():
        net(g, x, y, nid)
        ids[f] = nid
        dx, dy = [(0, -1), (1, 0), (0, 1), (-1, 0)][toward]
        fe[f] = FluidEnd((x - dx, y - dy), toward)
    return g, fe, ids


def test_refinery_routes_all_five_ports_and_no_two_fluids_touch(gd, data):
    g, fe, ids = advanced_world()
    plan = plan_fluid_machine(g, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), feeds={k: fe[k] for k in ("water", "crude-oil")},
                              sinks={k: fe[k] for k in ("heavy-oil", "light-oil", "petroleum-gas")}, fluid_ids=ids)
    ok(g, plan, data, gd, fluid_ids=ids)
    never_touch(plan)
    assert set(runs_of(plan)) == set(ids)
    assert plan.bill["oil-refinery"] == 1 and plan.bill["pipe"] >= 5
    # every port's stub is the first tile of the run of its fluid
    for fluid, group, stub in plan.info["fluid_ports"]:
        assert runs_of(plan)[fluid][0] == stub
    assert plan.info["unused_ports"] == []


def test_basic_processing_bans_the_unused_ports_and_the_check_catches_a_pipe_there(gd, data):
    g = WorldGrid.empty(50, 40)
    net(g, 2, 30, 6)
    net(g, 40, 2, 9)
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    plan = plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (25, 20, 0), feeds={"crude-oil": FluidEnd((3, 30), W_)},
                              sinks={"petroleum-gas": FluidEnd((40, 3), N_)}, fluid_ids=ids)
    ok(g, plan, data, gd, fluid_ids=ids)
    pipes = {(q.x, q.y) for q in plan.placements if q.entity != "oil-refinery"}
    assert len(plan.info["unused_ports"]) == 3 and not (pipes & set(plan.info["unused_ports"]))
    bad = dataclasses.replace(plan, placements=plan.placements + (Placed("pipe", *plan.info["unused_ports"][0]),), bill={**plan.bill, "pipe": plan.bill["pipe"] + 1})
    assert any("does not use" in m for m in validate_fluid_plan(g, bad, data, gd, fluid_ids=ids))


def test_missing_ends_are_refused_because_the_machine_would_block(gd, data):
    g, fe, ids = advanced_world()
    base = dict(feeds={k: fe[k] for k in ("water", "crude-oil")}, sinks={k: fe[k] for k in ("heavy-oil", "light-oil", "petroleum-gas")}, fluid_ids=ids)
    plan_fluid_machine(g, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), **base)
    for kind, fl in (("feeds", "water"), ("sinks", "light-oil")):
        b = {k: dict(v) if isinstance(v, dict) and k in ("feeds", "sinks") else v for k, v in base.items()}
        b[kind].pop(fl)
        with pytest.raises(FluidError) as e:
            plan_fluid_machine(g, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), **b)
        assert e.value.code == "missing_endpoint" and fl in e.value.reason


def test_a_sink_with_nothing_behind_it_is_caught_by_the_validator(gd, data):
    g, fe, ids = advanced_world()
    g.own[2, 35] = 0
    g.own_fluid[2, 35] = 0       # the petroleum-gas network is gone: the run ends beside nothing
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), feeds={k: fe[k] for k in ("water", "crude-oil")},
                           sinks={k: fe[k] for k in ("heavy-oil", "light-oil", "petroleum-gas")}, fluid_ids=ids)
    assert e.value.code == "missing_endpoint" and "beside nothing" in e.value.reason


def test_an_existing_foreign_pipe_beside_a_port_stub_is_refused_and_one_further_away_is_avoided(gd, data):
    g, fe, ids = advanced_world()
    args = dict(feeds={k: fe[k] for k in ("water", "crude-oil")}, sinks={k: fe[k] for k in ("heavy-oil", "light-oil", "petroleum-gas")}, fluid_ids=ids)
    heavy_stub = _port_end(Placed("oil-refinery", 25, 20, 0, "advanced-oil-processing"), data.ports("oil-refinery", 0, "advanced-oil-processing")[2]).tile
    g1 = g.copy()
    net(g1, heavy_stub[0] - 1, heavy_stub[1], 99)
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g1, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), **args)
    assert e.value.code == "blocked_endpoint"
    g2 = g.copy()
    net(g2, 22, 12, 99)               # a foreign network two tiles from the stub row
    net(g2, 22, 13, 99)
    plan = plan_fluid_machine(g2, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), **args)
    ok(g2, plan, data, gd, fluid_ids=ids)
    for q in plan.placements:
        assert abs(q.x - 22) + abs(q.y - 12) > 1 and abs(q.x - 22) + abs(q.y - 13) > 1 or q.entity == "oil-refinery"


def test_two_ports_whose_stubs_are_adjacent_but_carry_different_fluids_are_refused(gd, data, monkeypatch):
    g, fe, ids = advanced_world()
    # a refinery rotated so that two ports open onto neighbouring tiles cannot exist in the dump; build the case by moving the end tiles instead:
    # the same fluid may share the neighbourhood, two fluids may not.  Put the water end beside the crude end.
    fe2 = dict(fe)
    fe2["crude-oil"] = FluidEnd((fe["water"].tile[0], fe["water"].tile[1] + 1), W_)
    g2 = g.copy()
    g2.own[fe["crude-oil"].tile[1], 2] = 0
    net(g2, 2, 29, 6)
    g2.own_fluid[28, 2] = 5
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g2, data, gd, "oil-refinery", "advanced-oil-processing", (25, 20, 0), feeds={"water": fe2["water"], "crude-oil": fe2["crude-oil"]},
                           sinks={k: fe[k] for k in ("heavy-oil", "light-oil", "petroleum-gas")}, fluid_ids=ids)
    assert e.value.code in ("blocked_endpoint", "invalid", "no_path", "conflict")


def river_world(width, gap_row=None):
    g = WorldGrid.empty(60, 30)
    g.terrain[:, 20:20 + width] = int(Terrain.WATER)
    if gap_row is not None:
        g.terrain[gap_row, 20:20 + width] = int(Terrain.FREE)
    net(g, 4, 15, 6)
    net(g, 55, 2, 9)
    return g, {"crude-oil": FluidEnd((5, 15), W_)}, {"petroleum-gas": FluidEnd((55, 3), N_)}, {"crude-oil": 6, "petroleum-gas": 9}


def test_a_river_on_the_straight_line_is_crossed_by_an_underground_pair_within_the_prototype_reach(gd, data):
    reach = data.reach("pipe-to-ground")
    assert reach == 10                                           # displacement between the two ends, a gap of 9 tiles
    for width in (3, reach - 1):                                  # 9 tiles of water: the ends stand 10 apart
        g, feeds, sinks, ids = river_world(width)
        plan = plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids)
        ok(g, plan, data, gd, fluid_ids=ids)
        crude = runs_of(plan)["crude-oil"]
        hops = [(x, y, r) for x, y, r in dict(plan.info["runs"])["crude-oil"] if r]
        assert len(hops) == 2 and plan.bill["pipe-to-ground"] == 2
        (x0, _, r0), (x1, _, r1) = hops
        assert (r0, r1) == ("input", "output") and abs(x1 - x0) <= reach
        assert not any(g.terrain[y, x] == int(Terrain.WATER) for x, y in crude)
    # ten tiles of water: the ends would stand 11 apart, no route; also none without pipe-to-ground in stock
    g, feeds, sinks, ids = river_world(reach)
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids)
    assert e.value.code == "no_path"
    g, feeds, sinks, ids = river_world(5)
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids, stock={"pipe-to-ground": 0})
    assert e.value.code in ("stock", "no_path")


def test_a_river_too_wide_to_hop_is_detoured_through_a_gap(gd, data):
    reach = data.reach("pipe-to-ground")
    g, feeds, sinks, ids = river_world(reach, gap_row=13)
    plan = plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids)
    ok(g, plan, data, gd, fluid_ids=ids)
    crude = runs_of(plan)["crude-oil"]
    assert all(r is None for _, _, r in dict(plan.info["runs"])["crude-oil"]) and plan.bill.get("pipe-to-ground", 0) == 0
    assert any(x == 25 and y == 13 for x, y in crude)             # through the gap, the only way


def test_stock_of_pipe_limits_a_long_run(gd, data):
    g, feeds, sinks, ids = river_world(3)
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids, stock={"pipe": 3})
    assert e.value.code in ("stock", "no_path")


@pytest.mark.parametrize("d", [0, 1, 2, 3])
def test_chemical_plant_in_every_direction(gd, data, d):
    g = WorldGrid.empty(50, 40)
    net(g, 3, 20, 5)
    net(g, 3, 24, 9)
    ids = {"water": 5, "petroleum-gas": 9}
    sites = find_machine_sites(g, data, gd, "chemical-plant", "sulfur", (25, 20))
    assert sites and all(len(set(s)) for s in sites)
    plan = plan_fluid_machine(g, data, gd, "chemical-plant", "sulfur", (25, 18, d), feeds={"water": FluidEnd((4, 20), W_), "petroleum-gas": FluidEnd((4, 24), W_)}, fluid_ids=ids)
    ok(g, plan, data, gd, fluid_ids=ids)
    never_touch(plan)
    assert plan.info["solid_products"] == ["sulfur"] and plan.info["solid_ingredients"] == []
    assert len(plan.info["unused_ports"]) == 2


def test_runs_of_two_fluids_that_would_run_side_by_side_keep_a_tile_apart(gd, data):
    """Both inputs of a chemical plant open on the same side, two tiles apart, and both networks lie to the west: the straight runs would be
    neighbours.  The plan must keep the fluids apart (by going round or under), and the check must see no touching."""
    g = WorldGrid.empty(50, 40)
    net(g, 2, 17, 5)
    net(g, 2, 19, 9)
    ids = {"water": 5, "petroleum-gas": 9}
    plan = plan_fluid_machine(g, data, gd, "chemical-plant", "sulfur", (25, 18, 0), feeds={"water": FluidEnd((3, 17), W_), "petroleum-gas": FluidEnd((3, 19), W_)}, fluid_ids=ids)
    ok(g, plan, data, gd, fluid_ids=ids)
    never_touch(plan)
    r = runs_of(plan)
    assert min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a in r["water"] for b in r["petroleum-gas"]) >= 2
    assert (3, 17) in r["water"] and (3, 19) in r["petroleum-gas"]


def test_chemical_plant_lists_its_solid_ingredient_for_the_cell_solver(gd, data):
    g = WorldGrid.empty(40, 30)
    net(g, 3, 20, 9)
    plan = plan_fluid_machine(g, data, gd, "chemical-plant", "plastic-bar", (20, 10, 0), feeds={"petroleum-gas": FluidEnd((4, 20), W_)}, fluid_ids={"petroleum-gas": 9})
    ok(g, plan, data, gd, fluid_ids={"petroleum-gas": 9})
    assert plan.info["solid_ingredients"] == ["coal"] and plan.info["solid_products"] == ["plastic-bar"]


def test_find_machine_sites_need_the_port_tiles_free(gd, data):
    g = WorldGrid.empty(30, 30)
    s = find_machine_sites(g, data, gd, "oil-refinery", "basic-oil-processing", (15, 15))
    assert s
    x, y, d = s[0]
    for pt in (q for q in data.ports("oil-refinery", d, "basic-oil-processing") if q.fluid):
        tx, ty = x + pt.cell[0] + [(0, -1), (1, 0), (0, 1), (-1, 0)][pt.side][0], y + pt.cell[1] + [(0, -1), (1, 0), (0, 1), (-1, 0)][pt.side][1]
        assert 0 <= tx < 30 and 0 <= ty < 30
    f = WorldGrid.empty(30, 30)
    f.terrain[:] = int(Terrain.FOREIGN)
    assert find_machine_sites(f, data, gd, "oil-refinery", "basic-oil-processing", (15, 15)) == []


def test_a_machine_on_water_or_ore_or_an_uncleared_obstacle_does_not_fit(gd, data):
    g = WorldGrid.empty(50, 40)
    net(g, 2, 30, 6)
    net(g, 40, 2, 9)
    kw = dict(feeds={"crude-oil": FluidEnd((3, 30), W_)}, sinks={"petroleum-gas": FluidEnd((40, 3), N_)}, fluid_ids={"crude-oil": 6, "petroleum-gas": 9})
    for terr in (Terrain.WATER, Terrain.ORE, Terrain.FOREIGN, Terrain.CLIFF):
        g2 = g.copy()
        g2.terrain[22, 27] = int(terr)
        with pytest.raises(FluidError) as e:
            plan_fluid_machine(g2, data, gd, "oil-refinery", "basic-oil-processing", (25, 20, 0), **kw)
        assert e.value.code == "blocked"
    g3 = g.copy()
    g3.terrain[22, 27] = int(Terrain.TREE)
    g3.names, g3.proto[22, 27], g3.entity_id[22, 27] = ("tree-01",), 0, 1
    plan = plan_fluid_machine(g3, data, gd, "oil-refinery", "basic-oil-processing", (25, 20, 0), **kw)       # a tree is cleared, and says so
    assert len(plan.clearings) >= 1 and plan.builder_seconds > 0
    ok(g3, plan, data, gd, fluid_ids=kw["fluid_ids"])
    with pytest.raises(FluidError):
        plan_fluid_machine(g3, data, gd, "oil-refinery", "basic-oil-processing", (25, 20, 0), params=FluidParams(allow_clearing=False), **kw)


# ------------------------------------------------------------------------------------------------------------------------------ pumpjacks and the oil field
def oil_world():
    g = WorldGrid.empty(60, 40)
    wells = [(50, 8), (52, 20), (47, 33)]
    for x, y in wells:
        g.terrain[y, x] = int(Terrain.ORE)
    net(g, 10, 30, 6)
    return g, wells


def test_pumpjacks_stand_on_wells_and_run_to_the_network(gd, data):
    g, wells = oil_world()
    assert pumpjack_rate(gd, "pumpjack") == 10.0 and pumpjack_rate(gd, "pumpjack", 0.5) == 5.0
    plan = plan_pumpjacks(g, data, gd, wells, FluidEnd((11, 30), W_), count=3, fluid_ids={"crude-oil": 6})
    ok(g, plan, data, gd, wells=wells, fluid_ids={"crude-oil": 6})
    pj = [q for q in plan.placements if q.entity == "pumpjack"]
    assert len(pj) == 3 and {(q.x + 1, q.y + 1) for q in pj} == set(wells)      # each centred on its well
    assert plan.info["rate_per_s"] == 30.0 and plan.bill["pumpjack"] == 3
    # moving a pumpjack off its well is caught
    shifted = dataclasses.replace(plan, placements=tuple(dataclasses.replace(q, x=q.x + 1) if q is pj[0] else q for q in plan.placements))
    assert any("not centred on a well" in m or "overlaps" in m or "stands on" in m for m in validate_fluid_plan(g, shifted, data, gd, wells=wells, fluid_ids={"crude-oil": 6}))
    # sized by rate: 25 crude/s needs three of the 10/s pumpjacks
    p25 = plan_pumpjacks(g, data, gd, wells, FluidEnd((11, 30), W_), crude_per_s=25.0, fluid_ids={"crude-oil": 6})
    assert p25.info["pumpjacks"] == 3
    p5 = plan_pumpjacks(g, data, gd, wells, FluidEnd((11, 30), W_), crude_per_s=5.0, fluid_ids={"crude-oil": 6})
    assert p5.info["pumpjacks"] == 1
    short = plan_pumpjacks(g, data, gd, wells[:1], FluidEnd((11, 30), W_), crude_per_s=25.0, fluid_ids={"crude-oil": 6})
    assert any("less than" in w for w in short.warnings)


def test_a_well_with_no_room_for_a_pumpjack_is_refused(gd, data):
    g, wells = oil_world()
    g.terrain[6:11, 48:53] = int(Terrain.WATER)
    g.terrain[8, 50] = int(Terrain.ORE)
    with pytest.raises(FluidError) as e:
        plan_pumpjacks(g, data, gd, wells[:1], FluidEnd((11, 30), W_), count=1, fluid_ids={"crude-oil": 6})
    assert e.value.code == "no_site"


def test_oil_field_refinery_with_pumpjacks_is_valid_in_a_cluttered_map(gd, data):
    for seed in range(6):
        rng = np.random.RandomState(seed)
        g, wells = oil_world()
        free = g.terrain == int(Terrain.FREE)
        g.terrain[free & (rng.rand(*free.shape) < 0.08)] = int(Terrain.TREE)
        g.names = ("tree-01",)
        tr = g.terrain == int(Terrain.TREE)
        g.proto[tr] = 0
        g.entity_id[tr] = np.arange(1, int(tr.sum()) + 1)
        g.terrain[20, 30:34] = int(Terrain.WATER)
        for x, y in wells:
            g.terrain[y - 1:y + 2, x - 1:x + 2] = int(Terrain.FREE)
            g.terrain[y, x] = int(Terrain.ORE)
            g.proto[y - 1:y + 2, x - 1:x + 2] = -1
            g.entity_id[y - 1:y + 2, x - 1:x + 2] = 0
        net(g, 5, 5, 9)
        ids = {"crude-oil": 6, "petroleum-gas": 9}
        plan = plan_oil_field(g, data, gd, wells, "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, 5), W_)},
                              near=(30, 20), count=2, fluid_ids=ids)
        ok(g, plan, data, gd, wells=plan.info["wells"], fluid_ids=ids)
        never_touch(plan)
        assert plan.info["pumpjacks"] == 2 and plan.info["crude_supply_per_s"] == 20.0 == plan.info["crude_need_per_s"]
        assert plan.bill["oil-refinery"] == 1 and plan.kind == "oil-field"


def test_oil_field_advanced_processing_needs_its_water(gd, data):
    g, wells = oil_world()
    ids = {"crude-oil": 6, "petroleum-gas": 9, "heavy-oil": 10, "light-oil": 11, "water": 12}
    for (x, y), n in zip(((5, 5), (8, 5), (11, 5), (5, 38)), (9, 10, 11, 12)):
        net(g, x, y, n)
    sinks = {"petroleum-gas": FluidEnd((5, 6), N_), "heavy-oil": FluidEnd((8, 6), N_), "light-oil": FluidEnd((11, 6), N_)}
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, wells, "oil-refinery", "advanced-oil-processing", None, sinks=sinks, near=(30, 20), count=2, fluid_ids=ids)
    assert e.value.code == "missing_endpoint"
    plan = plan_oil_field(g, data, gd, wells, "oil-refinery", "advanced-oil-processing", None, feeds={"water": FluidEnd((5, 37), S_)}, sinks=sinks, near=(30, 20), count=2,
                          fluid_ids=ids)
    ok(g, plan, data, gd, wells=plan.info["wells"], fluid_ids=ids)
    never_touch(plan)
    assert set(runs_of(plan)) == {"crude-oil", "petroleum-gas", "heavy-oil", "light-oil", "water"}


# ------------------------------------------------------------------------------------------------------------------------------ the validator itself
def test_validator_rejects_hand_made_faults(gd, data):
    g = sea(70, 50, "W")
    p = plan_power(g, data, gd, engines=4, near=(35, 25))
    ok(g, p, data, gd)
    # an engine missing: a boiler's steam has no consumer
    engines = [q for q in p.placements if q.entity == "steam-engine"]
    one_less = dataclasses.replace(p, placements=tuple(q for q in p.placements if q is not engines[0]), bill={**p.bill, "steam-engine": p.bill["steam-engine"] - 1})
    assert validate_fluid_plan(g, one_less, data, gd)
    # an engine pushed one tile sideways: it is fed by nothing
    moved = dataclasses.replace(p, placements=tuple(dataclasses.replace(q, x=q.x + 1, y=q.y + (1 if q.entity == "steam-engine" else 0)) if q is engines[0] else q for q in p.placements))
    assert any("no source of steam" in m or "overlaps" in m or "stands on" in m for m in validate_fluid_plan(g, moved, data, gd))
    # the pump turned round: the pump rule fails
    pump = next(q for q in p.placements if q.entity == "offshore-pump")
    turned = dataclasses.replace(p, placements=tuple(dataclasses.replace(q, direction=(q.direction + 2) % 4) if q is pump else q for q in p.placements))
    assert any("the rule needs water" in m for m in validate_fluid_plan(g, turned, data, gd))
    # the pump on a tree-less but land-less tile: put it in the sea
    drowned = dataclasses.replace(p, placements=tuple(dataclasses.replace(q, x=2) if q is pump else q for q in p.placements))
    assert any("stands on water" in m for m in validate_fluid_plan(g, drowned, data, gd))
    # the bill must match
    assert any("bill" in m for m in validate_fluid_plan(g, dataclasses.replace(p, bill={**p.bill, "pipe": 99}), data, gd))
    # a boiler pushed out of the water chain loses its water
    boilers = [q for q in p.placements if q.entity == "boiler"]
    assert len(boilers) == 2
    gap = dataclasses.replace(p, placements=tuple(dataclasses.replace(q, x=q.x + 1) if q is boilers[1] else q for q in p.placements))
    assert validate_fluid_plan(g, gap, data, gd)


def test_validator_sees_two_fluids_joined_by_a_stray_pipe(gd, data):
    g = WorldGrid.empty(40, 30)
    net(g, 3, 20, 5)
    net(g, 3, 24, 9)
    ids = {"water": 5, "petroleum-gas": 9}
    p = plan_fluid_machine(g, data, gd, "chemical-plant", "sulfur", (20, 10, 0), feeds={"water": FluidEnd((4, 20), W_), "petroleum-gas": FluidEnd((4, 24), W_)}, fluid_ids=ids)
    ok(g, p, data, gd, fluid_ids=ids)
    stubs = sorted(t for _, _, t in p.info["fluid_ports"])
    mid = ((stubs[0][0] + stubs[1][0]) // 2, stubs[0][1])
    assert abs(stubs[0][0] - stubs[1][0]) == 2 and stubs[0][1] == stubs[1][1]
    bridged = dataclasses.replace(p, placements=p.placements + (Placed("pipe", *mid),), bill={**p.bill, "pipe": p.bill["pipe"] + 1})
    assert any("joined into one pipe system" in m for m in validate_fluid_plan(g, bridged, data, gd, fluid_ids=ids))
    # and an existing foreign pipe that a new run would touch
    g2 = g.copy()
    net(g2, stubs[0][0] + 1, stubs[0][1] - 1, 77)
    touch = dataclasses.replace(p, placements=p.placements + (Placed("pipe", stubs[0][0], stubs[0][1] - 1),), bill={**p.bill, "pipe": p.bill["pipe"] + 1})
    assert validate_fluid_plan(g2, touch, data, gd, fluid_ids=ids)


def test_validator_holds_pipe_to_ground_pairs_to_the_prototype_reach(data):
    g = WorldGrid.empty(40, 10)
    reach = data.reach("pipe-to-ground")

    def pair(dist):
        return FluidPlan("t", (Placed("pipe-to-ground", 5, 5, W_, role="input"), Placed("pipe-to-ground", 5 + dist, 5, E_, role="output")), {"pipe-to-ground": 2})
    assert validate_fluid_plan(g, pair(reach), data) == []
    errs = validate_fluid_plan(g, pair(reach + 1), data)
    assert errs and all("no partner" in m for m in errs)
    # facing the same way: no pair either
    same = FluidPlan("t", (Placed("pipe-to-ground", 5, 5, W_), Placed("pipe-to-ground", 8, 5, W_)), {"pipe-to-ground": 2})
    assert len(validate_fluid_plan(g, same, data)) == 2


def test_validator_lets_a_crossing_underground_of_the_other_axis_stand_inside_a_span(data):
    g = WorldGrid.empty(40, 12)
    span = (Placed("pipe-to-ground", 5, 5, W_, role="input"), Placed("pipe-to-ground", 9, 5, E_, role="output"))
    cross = (Placed("pipe-to-ground", 7, 5, N_, role="input"), Placed("pipe-to-ground", 7, 9, S_, role="output"))
    assert validate_fluid_plan(g, FluidPlan("t", span + cross, {"pipe-to-ground": 4}), data) == []      # [unverified] that the game agrees: probe 6
    # one on the same axis inside the span does block it
    blocker = (Placed("pipe-to-ground", 7, 5, W_),)
    assert validate_fluid_plan(g, FluidPlan("t", span + blocker, {"pipe-to-ground": 3}), data)


def test_validator_footprints(gd, data):
    g = WorldGrid.empty(30, 30)
    g.terrain[10, 10] = int(Terrain.WATER)
    g.own[12, 12] = int(Own.OTHER)
    p = FluidPlan("t", (Placed("chemical-plant", 9, 9, 0, "sulfur"), Placed("chemical-plant", 11, 11, 0, "sulfur"), Placed("pipe", 28, 29)), {})
    errs = validate_fluid_plan(g, p, data)
    assert any("overlaps" in m for m in errs) and any("stands on water" in m for m in errs) and any("own entity" in m for m in errs)
    out = FluidPlan("t", (Placed("oil-refinery", 27, 27, 0, "basic-oil-processing"),), {})
    assert any("outside the grid" in m for m in validate_fluid_plan(g, out, data))
    tree = WorldGrid.empty(10, 10)
    tree.terrain[3, 3] = int(Terrain.TREE)
    assert any("uncleared tree" in m for m in validate_fluid_plan(tree, FluidPlan("t", (Placed("pipe", 3, 3),), {}), data))


def test_random_power_and_oil_plans_always_validate(gd, data):
    rnd = random.Random(11)
    for k in range(12):
        side = rnd.choice("WENS")
        g = sea(64, 48, side, depth=rnd.randint(4, 9))
        rng = np.random.RandomState(100 + k)
        free = g.terrain == int(Terrain.FREE)
        m = free & (rng.rand(*free.shape) < 0.05)
        m[:, 30:34] = False
        m[:, :4] = False
        g.terrain[m & (np.arange(g.W)[None, :] >= 40 if side == "W" else np.arange(g.W)[None, :] < 24)] = int(Terrain.FOREIGN)   # the clutter stays off the shore side
        p = plan_power(g, data, gd, engines=rnd.randint(1, 12), near=(rnd.randint(15, 49), rnd.randint(12, 36)))
        ok(g, p, data, gd)
        never_touch(p)


# ------------------------------------------------------------------------------------------------------------------------------ review fixes
def test_a_tree_on_the_water_path_is_cleared_and_listed(gd, data):
    g = sea(70, 50, "W")
    g.terrain[:, 9] = int(Terrain.TREE)                      # a wall of trees right behind the pumps: every pump's pipe starts on one
    g.names = ("tree-01",)
    g.proto[:, 9] = 0
    g.entity_id[:, 9] = np.arange(1, 51)
    p = plan_power(g, data, gd, engines=4, near=(35, 25))
    ok(g, p, data, gd)
    keys = {c.entity_id for c in p.clearings}
    first_pipe = next(q for q in p.placements if q.tag == "run")
    assert g.terrain[first_pipe.y, first_pipe.x] == int(Terrain.TREE) and int(g.entity_id[first_pipe.y, first_pipe.x]) in keys
    assert p.builder_seconds > 0


def test_a_foreign_pipe_facing_an_open_port_of_the_block_makes_that_block_unusable(gd, data):
    g = sea(70, 50, "W")
    p0 = plan_power(g, data, gd, engines=4, near=(35, 25))
    assert p0.info["open_ports"]                                   # the far water port, the top of every top engine
    g2 = g.copy()
    for (x, y) in p0.info["open_ports"]:
        net(g2, x, y, 77)
    p1 = plan_power(g2, data, gd, engines=4, near=(35, 25))
    ok(g2, p1, data, gd)
    assert set(p1.info["open_ports"]) != set(p0.info["open_ports"])            # another block was taken
    # the open tiles are reserved and no run of the plan uses them
    res = {(r[0], r[1]) for r in p1.reserved}
    assert set(p1.info["open_ports"]) <= res
    assert not ({(x, y) for _, tiles in p1.info["runs"] for x, y, _ in tiles} & set(p1.info["open_ports"]))
    never_touch(p1)


def test_find_machine_sites_refuse_a_pipe_on_an_unused_port_stub(gd, data):
    g = WorldGrid.empty(40, 30)
    s0 = find_machine_sites(g, data, gd, "oil-refinery", "basic-oil-processing", (20, 15))[0]
    m = Placed("oil-refinery", s0[0], s0[1], s0[2], "basic-oil-processing")
    unused = [_port_end(m, p).tile for p in data.ports("oil-refinery", s0[2], "basic-oil-processing") if not p.fluid]
    assert len(unused) == 3
    g2 = g.copy()
    net(g2, unused[1][0], unused[1][1], 44)
    assert s0 not in find_machine_sites(g2, data, gd, "oil-refinery", "basic-oil-processing", (20, 15))
    net(g2, 2, 15, 6)
    net(g2, 38, 2, 9)
    with pytest.raises(FluidError) as e:
        plan_fluid_machine(g2, data, gd, "oil-refinery", "basic-oil-processing", s0, feeds={"crude-oil": FluidEnd((3, 15), W_)}, sinks={"petroleum-gas": FluidEnd((38, 3), N_)},
                           fluid_ids={"crude-oil": 6, "petroleum-gas": 9})
    assert e.value.code == "blocked" and "does not use" in e.value.reason


def test_pipes_may_cross_ore_and_the_validator_accepts_it(gd, data):
    g, feeds, sinks, ids = river_world(3)
    g.terrain[:, 20:23] = int(Terrain.ORE)                     # a full-height ore band instead of water
    plan = plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids, stock={"pipe-to-ground": 0})
    ok(g, plan, data, gd, fluid_ids=ids)
    assert any(g.terrain[y, x] == int(Terrain.ORE) for x, y in runs_of(plan)["crude-oil"])
    # a machine on ore is still a fault
    bad = FluidPlan("t", (Placed("chemical-plant", 20, 5, 0, "sulfur"),), {})
    assert any("stands on ore" in m for m in validate_fluid_plan(g, bad, data))


def test_validator_treats_existing_machine_port_cells_as_fluid_nodes(gd, data):
    g = WorldGrid.empty(30, 10)
    g.own[5, 10] = int(Own.OTHER)
    g.own_fluid[5, 10] = 5                                      # a port cell of an existing machine carrying fluid 5
    net(g, 12, 5, 9)                                            # an existing pipe of fluid 9
    bridge = FluidPlan("t", (Placed("pipe", 11, 5),), {})
    assert any("joined into one pipe system" in m for m in validate_fluid_plan(g, bridge, data, fluid_ids={"water": 5, "petroleum-gas": 9}))


def test_load_raw_without_a_cache_says_how_to_build_it(tmp_path):
    with pytest.raises(FluidError) as e:
        load_raw(tmp_path / "missing.json")
    assert "GameData.load()" in str(e.value)


def test_a_recipe_with_optional_fluid_boxes_is_refused(data):
    raw = dict(data.raw)
    raw["recipe"] = {**data.raw["recipe"], "sulfur": {**data.raw["recipe"]["sulfur"], "optional_fluidbox_indexes": [2]}}
    with pytest.raises(FluidError) as e:
        FluidProtos(raw).ports("chemical-plant", 0, "sulfur")
    assert e.value.code == "recipe" and "optional_fluidbox_indexes" in e.value.reason


def test_the_cap_of_20_boilers_is_only_a_designed_cap(gd, data):
    g = sea(110, 40, "W", depth=6)
    p = plan_power(g, data, gd, engines=42, near=(60, 20), params=FluidParams(pipe_throughput_cap=None), stock=None)
    assert p.info["boilers"] == 21 and p.info["boilers_per_pump"] == 200 and p.info["boilers_per_pump_dump"] == 200
    ok(g, p, data, gd)
    with pytest.raises(FluidError) as e:
        plan_power(g, data, gd, engines=42, near=(60, 20))
    assert e.value.code == "capacity" and "designed" in e.value.reason


def test_the_pumpjack_is_found_by_its_fluid_box_and_the_rate_by_its_categories(gd, data):
    from factorio_rl.solvers.fluids import _pumpjack_entity
    assert _pumpjack_entity(gd, data, None) == "pumpjack"
    assert pumpjack_rate(gd, "pumpjack") == 10.0


def test_an_end_beside_nothing_is_refused_with_its_own_code(gd, data):
    g = WorldGrid.empty(30, 20)
    for x, y in ((10, 10),):
        g.terrain[y, x] = int(Terrain.ORE)
    with pytest.raises(FluidError) as e:
        plan_pumpjacks(g, data, gd, [(10, 10)], FluidEnd((3, 3), W_), count=1, fluid_ids={"crude-oil": 6})
    assert e.value.code == "missing_endpoint"


def test_an_underground_that_cannot_open_towards_its_neighbour_is_repaired_or_the_reason_is_named(gd, data):
    import factorio_rl.solvers.fluids as F
    F.STATS.update(runs=0, bad_first=0, fixed_by_shift=0, fixed_by_fallback=0, failed=0)
    g, feeds, sinks, ids = river_world(5)
    plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (40, 10, 0), feeds=feeds, sinks=sinks, fluid_ids=ids)
    assert F.STATS["runs"] == 2 and F.STATS["failed"] == 0


def test_the_router_end_rule_keeps_underground_ends_open_towards_their_neighbours_and_away_from_another_fluid(gd, data):
    """Slice H2: the end rule is part of the router's search (it replaced the shift of an end underground and the hop-free fallback of slice Q).  Both ends
    are checked in a world with a cliff wall that only an underground crosses cheaply, with and without a foreign pipe beside the tile where a shifted end
    would have stood; the run found is valid, never touches the foreign pipe and every underground end opens towards its neighbour."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers.costs import CostModel, Mover
    from factorio_rl.solvers.router import validate_route
    costs, mover = CostModel.from_gamedata(gd), Mover.pipe(gd)
    a, b = F.FluidEnd((8, 10), E_), F.FluidEnd((17, 10), W_)

    def world(foreign):
        g = WorldGrid.empty(40, 20)
        g.terrain[1:, 12:14] = int(Terrain.CLIFF)            # a wall with one gap in the top row
        if foreign:
            net(g, 9, 11, 77)
        return g
    for foreign in (False, True):
        F.STATS.update(runs=0, failed=0)
        g = world(foreign)
        r = F._connect(g, a, b, 6, mover, costs, None, (), F.FluidParams(), "t")
        assert F.STATS["runs"] == 1 and F.STATS["failed"] == 0
        assert F._end_problems(r, a, b) == [] and validate_route(g, r, mover, costs=costs, fluid=6, src_open=E_, dst_open=W_) == []
        assert (r.pieces[0].role, r.pieces[-1].role) in ((None, None), ("input", None), (None, "output"), ("input", "output"))
        for p in r.pieces:
            assert not foreign or abs(p.x - 9) + abs(p.y - 11) > 1
    free = F._connect(world(False), a, b, 6, mover, costs, None, (), F.FluidParams(), "t")
    assert any(p.entity == "pipe-to-ground" for p in free.pieces)          # the wall is crossed under, ends open the right way
    # an end with no direction (toward=None) never gets an underground, whatever is cheaper
    plain = F._connect(world(False), F.FluidEnd((8, 10), None), F.FluidEnd((17, 10), None), 6, mover, costs, None, (), F.FluidParams(), "t")
    assert plain.pieces[0].role is None and plain.pieces[-1].role is None


def test_validator_flags_a_pipe_to_ground_beside_a_pipe_of_another_fluid(data):
    g = WorldGrid.empty(30, 12)
    net(g, 4, 5, 5)
    pair = (Placed("pipe-to-ground", 5, 5, W_, role="input"), Placed("pipe-to-ground", 9, 5, E_, role="output"))
    plan = FluidPlan("t", pair, {"pipe-to-ground": 2})
    assert not any("stands beside" in m for m in validate_fluid_plan(g, plan, data))
    net(g, 5, 6, 77)                                             # a foreign pipe orthogonally beside the first underground
    assert any("stands beside" in m for m in validate_fluid_plan(g, plan, data))
    g2 = WorldGrid.empty(30, 12)
    net(g2, 4, 5, 5)
    other = FluidPlan("t", pair + (Placed("pipe", 5, 6),), {"pipe-to-ground": 2, "pipe": 1})      # a plain pipe there joins the underground's neighbour: same system is not foreign, but not a joining side either
    assert not any("stands beside" in m for m in validate_fluid_plan(g2, other, data))


# ------------------------------------------------------------------------------------------------------------------------------ review 2, slice H3
def _raw_with(extra):
    import copy
    raw = copy.deepcopy(load_raw())
    extra(raw)
    return raw


def test_the_default_boiler_and_engine_are_chosen_by_availability_and_price_not_by_name(gd):
    """Second review: the default boiler and engine were the alphabetically first names (right only by luck).  Now: available from the start, then the
    cheapest to build, then the name; a boiler that takes heat is no fuel-fired boiler."""
    from factorio_rl.solvers.fluids import _only
    assert (_only(gd, "boiler", None, ("heat",)), _only(gd, "generator", None)) == ("boiler", "steam-engine")

    def add(raw):
        raw["generator"]["aaa-turbine"] = dict(raw["generator"]["steam-engine"], name="aaa-turbine")           # first by name, but no recipe is enabled
        raw["item"]["aaa-turbine"] = dict(raw["item"]["steam-engine"], name="aaa-turbine", place_result="aaa-turbine")
        raw["recipe"]["aaa-turbine"] = dict(raw["recipe"]["steam-engine"], name="aaa-turbine", enabled=False, results=[{"type": "item", "name": "aaa-turbine", "amount": 1}])
        raw["generator"]["aab-engine"] = dict(raw["generator"]["steam-engine"], name="aab-engine")             # enabled, but dearer than the steam engine
        raw["item"]["aab-engine"] = dict(raw["item"]["steam-engine"], name="aab-engine", place_result="aab-engine")
        raw["recipe"]["aab-engine"] = dict(raw["recipe"]["steam-engine"], name="aab-engine", enabled=True,
                                           ingredients=[{"type": "item", "name": "iron-plate", "amount": 500}], results=[{"type": "item", "name": "aab-engine", "amount": 1}])
        raw["boiler"]["aaa-exchanger"] = dict(raw["boiler"]["boiler"], name="aaa-exchanger", energy_source={"type": "heat", "max_temperature": 1000, "specific_heat": "10MJ",
                                                                                                            "max_transfer": "2GW", "connections": []})
        raw["item"]["aaa-exchanger"] = dict(raw["item"]["boiler"], name="aaa-exchanger", place_result="aaa-exchanger")
        raw["recipe"]["aaa-exchanger"] = dict(raw["recipe"]["boiler"], name="aaa-exchanger", results=[{"type": "item", "name": "aaa-exchanger", "amount": 1}])
    gd2 = GameData(_raw_with(add))
    assert sorted(n for n, m in gd2.machines.items() if m.proto_type == "generator")[:2] == ["aaa-turbine", "aab-engine"]     # the old rule would pick the first
    assert _only(gd2, "generator", None) == "steam-engine"
    assert _only(gd2, "boiler", None, ("heat",)) == "boiler"
    assert _only(gd2, "generator", "aab-engine") == "aab-engine"                                                           # a given name is taken as it is


def test_the_fluid_validator_shares_no_helper_with_the_planners(gd, data, monkeypatch):
    """Second review: ``validate_fluid_plan`` used the planners' ports, recipe slots and rotation helpers, so a bug in one passed both.  With every one of
    them broken, a good plan still validates and a bad one still fails."""
    import factorio_rl.solvers.fluids as F
    g = sea(50, 40, "W")
    plan = plan_power(g, data, gd, engines=4, near=(25, 20))
    ok(g, plan, data, gd)

    def boom(*a, **k):
        raise AssertionError("a planner helper was called by the validator")
    for name in ("ports", "_recipe_slots", "tiles", "size", "reach", "inserter_tiles", "pump_rules", "rule_offsets", "type_of", "boxes"):
        monkeypatch.setattr(F.FluidProtos, name, boom)
    for name in ("rot_cell", "rot_vec", "rot_dims", "rot_rect", "bill_of", "_opp"):
        monkeypatch.setattr(F, name, boom)
    assert validate_fluid_plan(g, plan, data, gd) == []
    bad = dataclasses.replace(plan, placements=tuple(p for p in plan.placements if p.entity != "offshore-pump"))
    assert any("no source" in e or "water" in e for e in validate_fluid_plan(g, bad, data, gd))
    wrong_bill = dataclasses.replace(plan, bill={"boiler": 99})
    assert any("bill" in e for e in validate_fluid_plan(g, wrong_bill, data, gd))


# ------------------------------------------------------------------------------------------------------------------------------ slice H4 (issue 10)
def test_every_pipe_run_of_a_plan_draws_on_one_router_budget(gd, data, monkeypatch):
    """Issue 10: ``_connect`` gave each run its own 1 000 000 units, so a plan's worst case was candidates x several seconds.  Now the plan has ONE budget:
    each candidate's search gets a share of it (a quarter of what is left in the first pass; the last candidate takes what the others leave, R2 of the fourth review),
    never more than the plan's whole budget."""
    import factorio_rl.solvers.fluids as F
    seen, real = [], F.find_route

    def spy(*a, **k):
        seen.append(k["max_nodes"][0])
        return real(*a, **k)
    monkeypatch.setattr(F, "find_route", spy)
    g = sea(70, 50, "W")
    plan_power(g, data, gd, engines=2, near=(35, 25))
    assert len(seen) >= 6 and all(0 < x <= F.SEARCH_BUDGET for x in seen) and seen[0] <= F.SEARCH_BUDGET // 4
    seen.clear()
    plan_power(g, data, gd, engines=2, near=(35, 25), params=FluidParams(search_budget=40_000))
    assert len(seen) >= 6 and all(0 < x <= 40_000 for x in seen) and seen[0] <= 10_000
    assert dataclasses.replace(FluidParams(), search_budget=5) == FluidParams(search_budget=5)


def _wall_map(seed):
    """The 70 x 44 map of the starvation hunt (``_builds/h4/fstarve.py``): sea on the west, random water walls and ponds."""
    rng = random.Random(seed)
    W, H = 70, 44
    g = WorldGrid.empty(W, H)
    g.terrain[:, 0:6] = int(Terrain.WATER)
    for _ in range(rng.randint(3, 7)):
        if rng.random() < 0.5:
            x, y0, L = rng.randrange(14, W - 3), rng.randrange(0, H - 10), rng.randint(14, 36)
            g.terrain[y0:y0 + L, x] = int(Terrain.WATER)
        else:
            y, x0, L = rng.randrange(3, H - 3), rng.randrange(8, W - 20), rng.randint(14, 36)
            g.terrain[y, x0:x0 + L] = int(Terrain.WATER)
    for _ in range(rng.randint(0, 3)):
        x, y = rng.randrange(10, W - 4), rng.randrange(2, H - 4)
        g.terrain[y:y + 3, x:x + 3] = int(Terrain.WATER)
    return g, (rng.randrange(10, W - 5), rng.randrange(4, H - 4))


def test_one_hard_candidate_does_not_starve_the_other_candidates_of_a_power_plan(gd, data):
    """Issue 11 in the fluid planners (review of slice H4): the candidates of ``plan_power`` shared one budget one after the other, so the first one that ran out took
    all of it and every later one got ``search_cap`` at once, although an easy one existed.  On this map (seed 13 of the hunt) a plan with a budget of 300 units
    failed with ``search_cap`` before; now each candidate gets its share, a plan is found, and it says that it is not proven (a cut candidate could be cheaper).  With
    the budget of 6 000 the answer is proven and is the cheapest one, the same as with the default budget."""
    g, near = _wall_map(13)
    tight = plan_power(g, data, gd, engines=2, near=near, params=FluidParams(search_budget=300))
    ok(g, tight, data, gd)
    assert tight.proven is False
    wide = plan_power(g, data, gd, engines=2, near=near, params=FluidParams(search_budget=6_000))
    full = plan_power(g, data, gd, engines=2, near=near)
    assert wide.proven and full.proven and wide.cost == full.cost <= tight.cost
    assert wide.placements == full.placements


def test_a_plan_that_finds_all_its_candidates_is_proven_and_independent_of_the_budget(gd, data):
    g = sea(70, 50, "W")
    a = plan_power(g, data, gd, engines=2, near=(35, 25))
    b = plan_power(g, data, gd, engines=2, near=(35, 25), params=FluidParams(search_budget=40_000))
    assert a.proven and b.proven and a.placements == b.placements and a.cost == b.cost


@pytest.mark.parametrize("n", [5, 15, 40])
def test_an_easy_candidate_behind_any_number_of_hard_ones_is_found_and_the_result_grows_with_the_budget(n):
    """Re-review of slice H4: the quarter rule gave candidate k about B x (3/4)^k / 4, so after about 15 hard candidates an easy one got nothing.  Every candidate now has a
    guaranteed first share of budget / (2 x candidates).  N hard candidates (a search that eats whatever it is given) before one easy route that needs 11 909 units, as in the
    reviewer's case: found with a budget of 2.2 x (N + 1) x that, the same on a second call, and a larger budget finds at least what a smaller one did."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers.router import NoRoute
    need = 11_909

    class Route:
        cost = 1.0

    def run(item, p2):
        b = p2._budget
        if item == "easy" and b[0] >= need:
            b[0] -= need
            return Route()
        b[0] = 0
        raise NoRoute("search_cap", "cut")

    def go(budget):
        params = F._with_budget(FluidParams(search_budget=budget))
        res, errs, cut = F._fair(params, ["hard"] * n + ["easy"], run, cost_of=lambda it, r: r.cost, lb_of=lambda it: 0.0)
        return sorted(res), sorted(cut), params._budget[0]
    budget = int(2.2 * (n + 1) * need)
    got = go(budget)
    assert got[0] == [n] and go(budget) == got
    assert set(go(budget // 4)[0]) <= set(got[0]) <= set(go(budget * 4)[0])


# ------------------------------------------------------------------------------------------------------------------------------ fourth review (issue 22)
def test_a_cut_site_makes_plan_oil_field_a_search_cap_whatever_the_other_sites_said(gd, data, monkeypatch):
    """R5: ``plan_oil_field`` kept the FIRST error among the sites (``first = first or e``), so a site that ran out of budget after a site with ``no_path`` read as
    ``no_path`` (the verdict of issue 11, point 2, left in one planner)."""
    import factorio_rl.solvers.fluids as F
    monkeypatch.setattr(F, "find_machine_sites", lambda *a, **k: [(1, 1, 0), (2, 2, 0)])

    def at(grid, data_, gd_, wells, entity, recipe, site, *rest):
        if site[0] == 1:
            raise FluidError("no_path", "the first site has no way")
        raise FluidError("search_cap", "the second site ran out of budget")
    monkeypatch.setattr(F, "_oil_field_at", at)
    g = WorldGrid.empty(30, 30)
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(10, 10)], "oil-refinery", "basic-oil-processing")
    assert e.value.code == "search_cap"


def test_every_fluid_planner_raises_fluid_error_when_the_budget_is_gone(gd, data):
    """R9: ``_join`` re-raised the plain ``NoRoute("search_cap")`` of a candidate that was never searched, where the planners promise ``FluidError``."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers import CostModel, Mover, NoRoute
    g, wells = oil_world()
    params = F._with_budget(FluidParams(search_budget=0))
    with pytest.raises(FluidError) as e:
        F._join(g, FluidEnd((20, 20), None), [(10, 30)], 6, Mover.pipe(gd), CostModel.from_gamedata(gd), None, set(), params, "pumpjack join")
    assert e.value.code == "search_cap"
    for budget in range(20, 400, 20):
        try:
            plan_pumpjacks(g, data, gd, wells, FluidEnd((11, 30), W_), count=3, fluid_ids={"crude-oil": 6}, params=FluidParams(search_budget=budget))
        except FluidError as err:
            assert err.code == "search_cap"
        except NoRoute as err:           # pragma: no cover - the bug
            pytest.fail(f"plain NoRoute at budget {budget}: {err}")


def test_a_single_site_or_candidate_gets_the_whole_plan_budget_not_a_fraction_of_a_fraction(gd, data, monkeypatch):
    """R2 in the fluid planners: ``_fair`` gave the last (or only) candidate a quarter of the budget left and a later round needed twice the last share, so a pipe run
    that needs 60 % of the plan's budget was cut with half of it unspent.  The only candidate now gets everything."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers import NoRoute
    params = F._with_budget(FluidParams(search_budget=100_000))
    got = []

    def run(item, p2):
        got.append(p2._budget[0])
        if p2._budget[0] < 60_000:
            p2._budget[0] -= p2._budget[0]
            raise NoRoute("search_cap", "cut")
        p2._budget[0] -= 60_000
        return "route"
    res, errs, cut = F._fair(params, ["only"], run)
    assert got == [100_000] and res == {0: "route"} and not cut
    # two candidates that both need 30 000: the first gets its quarter-rule share, is cut, and the rest goes to it and the other in later rounds
    params = F._with_budget(FluidParams(search_budget=100_000))
    got.clear()

    def run2(item, p2):
        got.append((item, p2._budget[0]))
        if p2._budget[0] < 30_000:
            p2._budget[0] = 0
            raise NoRoute("search_cap", "cut")
        p2._budget[0] -= 30_000
        return item
    res, errs, cut = F._fair(params, ["a", "b"], run2)
    assert 0 in res and got[0] == ("a", 25_000) and ("a", 50_000) in got       # the cut candidate gets the rest in the next round (twice its share)


# ------------------------------------------------------------------------------------------------------------------------------ fifth review (issue 39)
@pytest.mark.parametrize("first_code", ["stock", "recipe", "missing_endpoint", "no_path"])
def test_a_later_site_that_was_cut_makes_plan_oil_field_a_search_cap_after_any_first_refusal(gd, data, monkeypatch, first_code):
    """R4 (fifth review): a first site refused with ``stock`` (or ``recipe``, ``missing_endpoint``) ended the scan before the cut site was looked at, so the
    plan read ``stock``; a cut is no verdict."""
    import factorio_rl.solvers.fluids as F
    monkeypatch.setattr(F, "find_machine_sites", lambda *a, **k: [(1, 1, 0), (2, 2, 0)])

    def at(grid, data_, gd_, wells, entity, recipe, site, *rest):
        if site[0] == 1:
            raise FluidError(first_code, "the first site is refused")
        raise FluidError("search_cap", "the second site ran out of budget")
    monkeypatch.setattr(F, "_oil_field_at", at)
    with pytest.raises(FluidError) as e:
        plan_oil_field(WorldGrid.empty(30, 30), data, gd, [(10, 10)], "oil-refinery", "basic-oil-processing")
    assert e.value.code == "search_cap"


@pytest.mark.parametrize("budget", [16_000, 20_000, 40_000, 50_000])
def test_plan_pumpjacks_behind_a_water_wall_is_no_path_at_every_budget_from_16000_on(gd, data, budget):
    """R1 (fifth review): on 256 x 256 the planner said ``search_cap`` at a budget of 20 000 where the code before the fourth review said ``no_path`` (the
    connectivity proof fired late); the fluid planners have no component check of their own."""
    n = 256
    g = WorldGrid.empty(n, n)
    g.terrain[:, 122:134] = int(Terrain.WATER)
    wells = [(230, 128)]
    g.terrain[128, 230] = int(Terrain.ORE)
    net(g, 10, 128, 6)
    with pytest.raises(FluidError) as e:
        plan_pumpjacks(g, data, gd, wells, FluidEnd((11, 128), W_), count=1, fluid_ids={"crude-oil": 6}, params=FluidParams(search_budget=budget))
    assert e.value.code == "no_path"


def _kind_sequence(call, budgets):
    out = []
    for b in budgets:
        try:
            call(FluidParams(search_budget=b))
            out.append("ok")
        except FluidError as e:
            out.append(e.code)
    return out


def test_the_verdict_of_every_fluid_planner_is_monotone_in_the_budget_on_small_worlds(gd, data):
    """R6 (fifth review): the sweep covered one planner (it does not guard R1: its worlds are 60 x 30 to 80 x 40 and it passes on e995dd6, where the regression only moved
    the window of budgets; the test below guards R1 on grids of 150 and more).  Once a planner has an answer (a plan or a refusal other than ``search_cap``) a larger budget gives the same
    kind of answer, for ``plan_power``, ``plan_fluid_machine``, ``plan_pumpjacks`` and ``plan_oil_field``, on a world it can solve and on one behind a water wall."""
    budgets = [50, 200, 600, 2_000, 5_000, 10_000, 16_000, 20_000, 40_000, 100_000, 400_000]
    calls = {}
    for wall in (4, 12):
        g, feeds, sinks, ids = river_world(wall)
        calls[f"machine wall {wall}"] = lambda p, g=g, feeds=feeds, sinks=sinks, ids=ids: plan_fluid_machine(
            g, data, gd, "oil-refinery", "basic-oil-processing", (30, 15, 0), feeds=feeds, sinks=sinks, fluid_ids=ids, params=p)
        g2 = WorldGrid.empty(80, 40)
        g2.terrain[:, 36:36 + wall] = int(Terrain.WATER)
        g2.terrain[20, 70] = int(Terrain.ORE)
        net(g2, 5, 20, 6)
        calls[f"pumpjacks wall {wall}"] = lambda p, g2=g2: plan_pumpjacks(g2, data, gd, [(70, 20)], FluidEnd((6, 20), W_), count=1, fluid_ids={"crude-oil": 6}, params=p)
        g3 = WorldGrid.empty(80, 40)
        g3.terrain[:, 36:36 + wall] = int(Terrain.WATER)
        g3.terrain[20, 70] = int(Terrain.ORE)
        net(g3, 5, 20, 9)
        calls[f"oil field wall {wall}"] = lambda p, g3=g3: plan_oil_field(g3, data, gd, [(70, 20)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, 20), W_)},
                                                                         near=(62, 20), count=1, fluid_ids={"crude-oil": 6, "petroleum-gas": 9}, params=p)
    g4 = sea(70, 50, "W")
    calls["power"] = lambda p: plan_power(g4, data, gd, engines=2, near=(35, 25), params=p)
    for name, call in calls.items():
        seq = _kind_sequence(call, budgets)
        first = next((i for i, k in enumerate(seq) if k != "search_cap"), None)
        assert first is not None, (name, seq)
        assert all(k == seq[first] for k in seq[first:]), (name, list(zip(budgets, seq)))


def test_a_candidate_that_never_finds_a_run_does_not_starve_a_later_one_that_the_old_rounds_solved(gd, data):
    """R3 (fifth review): the later rounds gave everything to the first waiting candidate when no equal share was twice the last one, so a candidate with no run at all
    (needs ``None``) in front of one that needs 305 045 units starved it, where the equal shares of the code before the fourth review solved it (19 of 20 000
    simulated calls of the reviewer, 28 of ours).  Every candidate whose last share is at most half an equal share runs."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers.router import NoRoute
    needs = [17_339, None, 305_045, 23_742, 100]

    class Route:
        cost = 1.0

    def run(item, p2):
        b = p2._budget
        n = needs[item]
        if n is not None and b[0] >= n:
            b[0] -= n
            return Route()
        b[0] = 0
        raise NoRoute("search_cap", "cut")
    params = F._with_budget(FluidParams(search_budget=1_000_000))
    res, errs, cut = F._fair(params, [0, 1, 2, 3, 4], run, cost_of=lambda it, r: r.cost, lb_of=lambda it: 0.0)
    assert sorted(res) == [0, 2, 3, 4], (sorted(res), sorted(cut))


# (planner, budget) pairs that must read ``no_path`` on the 160 x 100 grid below.  Recorded on acbae1d, e995dd6 and this branch (units of ``FluidParams.search_budget``):
#   pumpjacks      acbae1d no_path from 16 000, e995dd6 from 20 000, branch from 5 000
#   fluid_machine  acbae1d no_path from 100 000, e995dd6 from 100 000, branch from 10 000
#   oil_field      acbae1d no_path at 1 000 000 only, e995dd6 the same, fifth-review branch from 100 000, now (7-R2: a site whose port cannot reach its sink reads no_path
#                  from the component check, without a search) at every budget from 2 000
# A plan with several candidates (the machine's port orders, the oil field's sites) spreads its budget over them, and a candidate that gets no search or too small a
# share legitimately reads ``search_cap``: the pairs below are the budgets from which the branch gives the verdict, and every budget where acbae1d gave ``no_path`` is among
# them or above them; the budgets under them (for the pumpjacks and the machine) are NOT guarded because ``search_cap`` is a right answer there.
_UNREACHABLE = [("pumpjacks", b) for b in (5_000, 16_000, 20_000, 50_000)] + [("fluid_machine", b) for b in (10_000, 16_000, 20_000, 50_000, 100_000)] + \
               [("oil_field", b) for b in (2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 1_000_000)]


@pytest.mark.parametrize("planner,budget", _UNREACHABLE)
def test_an_unreachable_goal_reads_no_path_from_the_recorded_budget_on_for_every_fluid_planner_on_a_big_grid(gd, data, planner, budget):
    """R1 (fifth review), the guard on a grid of 160 x 100: the verdict for a goal behind a 12-wide wall of water equals the recorded expectation, ``no_path``, at each of the
    budgets of ``_UNREACHABLE`` (see the table above it: which planners and budgets are guarded, and why the others are not).  Fails on e995dd6 for ``pumpjacks`` at 5 000
    and 16 000, for ``fluid_machine`` at 10 000 to 50 000 and for ``oil_field`` at 2 000 to 50 000 (7-R2: the planner has a component check of its own; 5 more cases)."""
    n, m = 160, 100
    g = WorldGrid.empty(n, m)
    g.terrain[:, 74:86] = int(Terrain.WATER)
    p = FluidParams(search_budget=budget)
    with pytest.raises(FluidError) as e:
        if planner == "fluid_machine":
            net(g, 4, 50, 6)
            net(g, 155, 5, 9)
            plan_fluid_machine(g, data, gd, "oil-refinery", "basic-oil-processing", (30, 50, 0), feeds={"crude-oil": FluidEnd((5, 50), W_)},
                               sinks={"petroleum-gas": FluidEnd((155, 6), N_)}, fluid_ids={"crude-oil": 6, "petroleum-gas": 9}, params=p)
        elif planner == "oil_field":
            g.terrain[50, 150] = int(Terrain.ORE)
            net(g, 5, 50, 9)
            plan_oil_field(g, data, gd, [(150, 50)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, 50), W_)}, near=(142, 50),
                           count=1, fluid_ids={"crude-oil": 6, "petroleum-gas": 9}, params=p)
        else:
            g.terrain[50, 150] = int(Terrain.ORE)
            net(g, 5, 50, 6)
            plan_pumpjacks(g, data, gd, [(150, 50)], FluidEnd((6, 50), W_), count=1, fluid_ids={"crude-oil": 6}, params=p)
    assert e.value.code == "no_path", e.value


def test_fair_charges_the_whole_overspend_of_a_candidate_to_the_shared_budget(gd, data):
    """Opus fix 1 (seventh review): a candidate whose search ended below 0 (the gate's charge comes after the search) was charged only its share, so the overspend was
    dropped and a call could cost budget + W x H / 20 without the plan noticing.  The whole spend is charged."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers.router import NoRoute

    class Route:
        cost = 1.0

    seen = []

    def run(item, p2):
        b = p2._budget
        seen.append(b[0])
        b[0] -= b[0] + 500                  # spent its share and 500 more
        return Route()
    params = F._with_budget(FluidParams(search_budget=100_000))
    res, errs, cut = F._fair(params, [0], run, first=True)
    assert sorted(res) == [0] and params._budget[0] == 100_000 - seen[0] - 500, (params._budget, seen)


# ------------------------------------------------------------------------------------------------ tenth review (issue 39)
def _walled_oil_world():
    """160 x 100, a 12-wide water wall at x 74..85; the well and the refinery site are east of it, a petroleum-gas network east too (reachable), another at the far west (behind the wall)."""
    g = WorldGrid.empty(160, 100)
    g.terrain[:, 74:86] = int(Terrain.WATER)
    g.terrain[50, 150] = int(Terrain.ORE)
    net(g, 155, 30, 9)
    net(g, 5, 50, 6)
    return g


def test_plan_oil_field_checks_the_crude_port_the_plan_really_uses_not_a_given_feed_it_replaces(gd, data):
    """10-R2: ``_oil_field_at`` replaces ``feeds["crude-oil"]`` by the pumpjack's output, so a crude feed that cannot be reached (here: behind the wall) must not make the plan ``no_path``:
    e74ec1b plans it, the site check of 7-R2 said ``no_path``."""
    g = _walled_oil_world()
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    plan = plan_oil_field(g, data, gd, [(150, 50)], "oil-refinery", "basic-oil-processing", None, feeds={"crude-oil": FluidEnd((6, 50), E_)},
                          sinks={"petroleum-gas": FluidEnd((154, 30), E_)}, near=(142, 50), count=1, fluid_ids=ids)
    ok(g, plan, data, gd, wells=plan.info["wells"], fluid_ids=ids)


@pytest.mark.parametrize("budget", [2_000, 20_000, 400_000])
def test_a_dead_site_keeps_the_more_specific_verdict_ahead_of_no_path(gd, data, budget):
    """10-R3: a site that does not fit (``blocked``) or a recipe whose water feed is not given (``missing_endpoint``) says so even when the sink is unreachable; ``no_path`` comes from the
    search of the run (the planner's labelling is asked by ``find_route`` after its endpoint checks), as before the labelling existed."""
    g = _walled_oil_world()
    g.terrain[44:56, 138:150] = int(Terrain.WATER)
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(150, 50)], "oil-refinery", "basic-oil-processing", (142, 50, 0), sinks={"petroleum-gas": FluidEnd((6, 50), W_)}, count=1, fluid_ids=ids,
                       params=FluidParams(search_budget=budget))
    assert e.value.code == "blocked", e.value
    g2 = _walled_oil_world()
    ids2 = {"crude-oil": 6, "petroleum-gas": 9, "heavy-oil": 10, "light-oil": 11, "water": 12}
    with pytest.raises(FluidError) as e:
        plan_oil_field(g2, data, gd, [(150, 50)], "oil-refinery", "advanced-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, 50), W_)}, near=(142, 50), count=1,
                       fluid_ids=ids2, params=FluidParams(search_budget=budget))
    assert e.value.code == "missing_endpoint", e.value


def test_a_plan_pays_one_labelling_of_the_bare_ground_and_its_searches_spend_at_most_the_budget(gd, data, monkeypatch):
    """10-R1 / 10-R3: the planners label the BARE grid once per mover (``_same_for``; the searches carry no gate of their own), the labelling costs W x H / 20 units and is charged to the plan's
    list when the plan ends: the list ends at budget - (what the searches spent) - W x H / 20, and the searches spent at most the budget."""
    import factorio_rl.solvers.fluids as F
    g = WorldGrid.empty(160, 100)
    g.terrain[50, 150] = int(Terrain.ORE)
    net(g, 5, 50, 6)
    spent = []
    real = F.find_route

    def spy(*a, **k):
        b = k["max_nodes"]
        b0 = b[0]
        try:
            return real(*a, **k)
        finally:
            spent.append(b0 - b[0])
    monkeypatch.setattr(F, "find_route", spy)
    params = F._with_budget(FluidParams(search_budget=50_000))
    plan_pumpjacks(g, data, gd, [(150, 50)], FluidEnd((6, 50), W_), count=1, fluid_ids={"crude-oil": 6}, params=params)
    assert spent and sum(spent) <= 50_000
    assert params._budget[0] == 50_000 - sum(spent) - 160 * 100 // 20, params._budget          # a plan that starts on a params of its own labels its ground and pays for it (11-R3)
    params2 = FluidParams(search_budget=50_000)
    spent.clear()
    box = []
    orig = F._with_budget
    monkeypatch.setattr(F, "_with_budget", lambda p: (box.append(orig(p)), box[-1])[1])
    plan_pumpjacks(g, data, gd, [(150, 50)], FluidEnd((6, 50), W_), count=1, fluid_ids={"crude-oil": 6}, params=params2)
    assert box and box[0]._budget[0] == 50_000 - sum(spent) - 160 * 100 // 20, (box[0]._budget, spent)


@pytest.mark.parametrize("finite", [False, True])
@pytest.mark.parametrize("n", [160, 256])
@pytest.mark.parametrize("budget", [2_100, 12_500, 50_000, 400_000])
def test_a_band_of_foreign_pipes_across_the_field_reads_no_path_at_every_budget(gd, data, n, budget, finite):
    """Opus fix 2 (tenth review): a band of 8 columns of foreign-fluid pipes is crossable by a pipe-to-ground on the bare ground (the labelling of the plan saw only the pipes), but nothing may
    stand beside it, so no run exists: ``search_cap`` up to 400 000 units with the plan's bare labelling alone, ``no_path`` from 100 000 on c63f29e and e74ec1b.  The labelling with the neighbours of
    other fluids removed says it at once."""
    g = WorldGrid.empty(n, n)
    g.own[:, n // 2 - 4:n // 2 + 4] = int(Own.PIPE)
    g.own_fluid[:, n // 2 - 4:n // 2 + 4] = 77
    g.terrain[n // 2, n - 10] = int(Terrain.ORE)
    net(g, 5, n // 2, 9)
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(n - 10, n // 2)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, n // 2), W_)}, near=(n - 18, n // 2), count=1,
                       fluid_ids={"crude-oil": 6, "petroleum-gas": 9}, params=FluidParams(search_budget=budget), stock={"pipe-to-ground": 40} if finite else None)
    assert e.value.code == "no_path", e.value


def test_a_plan_pays_one_flood_fill_per_distinct_labelling(gd, data, monkeypatch):
    """Opus fixes 1 and 2, the bound: the plan's list ends at budget - (what the searches spent) - W x H / 20 for EVERY labelling the plan built (``PartChecker.floods``: the bare one, and one for the foreign
    pipes of a given fluid), the searches themselves spent at most the budget."""
    import factorio_rl.solvers.fluids as F
    n = 160
    g = WorldGrid.empty(n, n)
    g.own[:, n // 2 - 1:n // 2 + 1] = int(Own.PIPE)
    g.own_fluid[:, n // 2 - 1:n // 2 + 1] = 77
    g.terrain[n // 2, n - 10] = int(Terrain.ORE)
    net(g, 5, n // 2, 9)
    spent = []
    real = F.find_route

    def spy(*a, **k):
        b = k["max_nodes"]
        b0 = b[0]
        try:
            return real(*a, **k)
        finally:
            spent.append(b0 - b[0])
    monkeypatch.setattr(F, "find_route", spy)
    box = []
    orig = F._with_budget
    monkeypatch.setattr(F, "_with_budget", lambda p: (box.append(orig(p)), box[-1])[1])
    try:
        plan_oil_field(g, data, gd, [(n - 10, n // 2)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, n // 2), W_)}, near=(n - 18, n // 2), count=1,
                       fluid_ids={"crude-oil": 6, "petroleum-gas": 9}, params=FluidParams(search_budget=100_000))
    except FluidError:
        pass
    floods = sum(c.floods for c in box[0]._part["same"].values())
    assert floods >= 2 and spent and sum(spent) <= 100_000
    assert box[0]._budget[0] == 100_000 - sum(spent) - floods * (n * n // 20), (box[0]._budget, spent, floods)


@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize("budget", [2_000, 5_000, 50_000])
def test_a_dead_site_reads_no_path_up_front_at_every_budget(gd, data, n, budget):
    """11-R2: a site whose port cannot reach its sink on the bare ground (the sink is behind a water wall) reads ``no_path`` before any run is searched.  With the well far from the site the crude run
    is searched first and cut by a small budget: ``search_cap`` at 2 000 on 256 x 256 and 512 x 256 (c63f29e: ``no_path`` from 2 000)."""
    W, H = n, 256
    g = WorldGrid.empty(W, H)
    g.terrain[:, W // 2 - 6:W // 2 + 6] = int(Terrain.WATER)
    g.terrain[H - 10, W - 10] = int(Terrain.ORE)
    net(g, 5, H // 2 + 30, 9)
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(W - 10, H - 10)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((6, H // 2 + 30), W_)}, near=(W // 2 + 20, 8), count=1,
                       fluid_ids=ids, params=FluidParams(search_budget=budget))
    assert e.value.code == "no_path", (n, budget, e.value)


def test_one_params_that_serves_a_walled_grid_and_then_an_open_grid_labels_each_grid_and_pays_for_each(gd, data):
    """11-R3: ``FluidParams`` that already carry a budget list kept the grid and the labellings of the first plan: the second plan read the stale ``no_path`` of the walled grid and was never charged for
    its own labelling.  A plan that starts on a params no other plan is running with starts afresh."""
    import factorio_rl.solvers.fluids as F
    walled = WorldGrid.empty(160, 100)
    walled.terrain[:, 74:86] = int(Terrain.WATER)
    walled.terrain[50, 150] = int(Terrain.ORE)
    net(walled, 5, 50, 6)
    open_ = WorldGrid.empty(160, 100)
    open_.terrain[50, 150] = int(Terrain.ORE)
    net(open_, 5, 50, 6)
    params = F._with_budget(FluidParams(search_budget=400_000))
    with pytest.raises(FluidError) as e:
        plan_pumpjacks(walled, data, gd, [(150, 50)], FluidEnd((6, 50), W_), count=1, fluid_ids={"crude-oil": 6}, params=params)
    assert e.value.code == "no_path"
    after_first = params._budget[0]
    assert after_first <= 400_000 - 160 * 100 // 20          # the first plan paid for its labelling
    plan = plan_pumpjacks(open_, data, gd, [(150, 50)], FluidEnd((6, 50), W_), count=1, fluid_ids={"crude-oil": 6}, params=params)
    assert plan.placements
    assert params._budget[0] <= after_first - 160 * 100 // 20          # and so did the second


def _small_oil_fields(seed, n):
    """13-R1: small oil worlds (1 to 3 wells, each maybe in a pocket ringed by water, cliffs, trees, rocks or a mix; lakes; stocks of pipe-to-ground and explosives; basic or advanced
    processing), drawn from one seed; the reviewer's generator of the thirteenth review.  Yields (grid, wells, recipe, feeds, sinks, near, stock, fluid ids)."""
    ids = {"crude-oil": 6, "petroleum-gas": 9, "heavy-oil": 10, "light-oil": 11, "water": 12}
    rng = random.Random(seed)
    for it in range(n):
        W, H = rng.randint(44, 72), rng.randint(36, 56)
        g = WorldGrid.empty(W, H)
        g.names = ("tree-01", "big-rock")
        for _ in range(rng.randrange(0, 5)):
            lx, ly = rng.randrange(W), rng.randrange(H)
            g.terrain[ly:ly + rng.randrange(2, 9), lx:lx + rng.randrange(2, 9)] = int(rng.choice([Terrain.WATER, Terrain.CLIFF, Terrain.TREE]))
        wells, kinds = [], []
        for _ in range(rng.randrange(1, 4)):
            wx, wy = rng.randrange(W // 2 + 4, W - 4), rng.randrange(4, H - 4)
            if rng.random() < 0.6:
                r, t = rng.randrange(3, 7), rng.randrange(1, 13)
                mat = rng.choice(["water", "cliff", "tree", "rock", "mix", "water", "cliff"])
                y0, y1, x0, x1 = max(0, wy - r - t), min(H, wy + r + t + 1), max(0, wx - r - t), min(W, wx + r + t + 1)
                if mat == "mix":
                    blk = np.random.default_rng(seed * 7919 + it).choice([int(Terrain.WATER), int(Terrain.CLIFF), int(Terrain.TREE), int(Terrain.ROCK)], size=(y1 - y0, x1 - x0))
                    g.terrain[y0:y1, x0:x1] = blk
                else:
                    g.terrain[y0:y1, x0:x1] = int({"water": Terrain.WATER, "cliff": Terrain.CLIFF, "tree": Terrain.TREE, "rock": Terrain.ROCK}[mat])
                if rng.random() < 0.3:          # a gap in the ring on one side
                    side = rng.randrange(4)
                    gy = rng.randrange(max(0, wy - r), min(H, wy + r + 1))
                    if side == 0:
                        g.terrain[gy:gy + 2, x0:wx] = 0
                    elif side == 1:
                        g.terrain[gy:gy + 2, wx:x1] = 0
                    elif side == 2:
                        g.terrain[y0:wy, wx:wx + 2] = 0
                    else:
                        g.terrain[wy:y1, wx:wx + 2] = 0
                kinds.append((mat, t))
            g.terrain[max(0, wy - r if kinds and len(kinds) == len(wells) + 1 else wy - 2):wy + 3, max(0, wx - 2):wx + 3] = 0
            if kinds and len(kinds) == len(wells) + 1:
                g.terrain[max(0, wy - r):wy + r + 1, max(0, wx - r):wx + r + 1] = 0
            else:
                kinds.append(("open", 0))
            g.terrain[wy, wx] = int(Terrain.ORE)
            wells.append((wx, wy))
        g.proto[g.terrain == int(Terrain.TREE)] = 0
        g.proto[g.terrain == int(Terrain.ROCK)] = 1
        ob = (g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK))
        g.entity_id[ob] = np.arange(1, int(ob.sum()) + 1)
        sy = rng.randrange(3, H - 13)
        g.terrain[max(0, sy - 2):sy + 12, 0:10] = 0
        adv = rng.random() < 0.3
        net(g, 5, sy, 9)
        sinks, feeds, recipe = {"petroleum-gas": FluidEnd((6, sy), W_)}, None, "basic-oil-processing"
        if adv:
            recipe = "advanced-oil-processing"
            net(g, 5, sy + 3, 10)
            net(g, 5, sy + 6, 11)
            net(g, 5, sy + 9, 12)
            sinks.update({"heavy-oil": FluidEnd((6, sy + 3), W_), "light-oil": FluidEnd((6, sy + 6), W_)})
            feeds = {"water": FluidEnd((6, sy + 9), W_)}
        stock = rng.choice([None, None, {"pipe-to-ground": 0}, {"pipe-to-ground": 2}, {"cliff-explosives": 0}, {"cliff-explosives": 4}, {"pipe-to-ground": 0, "cliff-explosives": 0}])
        near = (rng.randrange(W // 2, W - 8), rng.randrange(6, H - 6))
        yield g, wells, recipe, feeds, sinks, near, stock, ids


def _labellings_of_the_plan(gd, data, field, budget=400_000):
    import factorio_rl.solvers.fluids as F
    g, wells, recipe, feeds, sinks, near, stock, ids = field
    params = F._with_budget(FluidParams(search_budget=budget))
    try:
        plan_oil_field(g, data, gd, wells, "oil-refinery", recipe, None, feeds=feeds, sinks=sinks, near=near, count=len(wells), fluid_ids=ids, params=params, stock=stock)
    except FluidError:
        pass
    return sum(c.floods for c in params._part["same"].values()), params


def test_a_fluid_plan_builds_one_labelling_per_hops_cliffs_fluid_key_at_most_four_times_the_fluids_plus_one(gd, data):
    """13-R1: ``PartChecker`` builds one labelling per distinct (hops, cliffs, fluid) key: hops (an underground pair in stock or not) x cliffs (explosives, or a call grid that differs from the bare
    one) x the fluid of the call (a fluid with foreign pipes on the grid; else the bare key).  Called directly it reaches 4 x (F + 1) (24 for the five fluids of advanced oil, 12 on a grid with no
    cliff).  A PLAN reaches at most 2 F + 1: every run gets the plan's one stock (the hops flag is fixed, the cliffs flag changes only by blasting), and ``find_route`` asks at most two keys per
    fluid, its own and the diagnosis key (hops and cliffs open), plus the bare key of the endpoint check: 11 for advanced oil (the reviewer's seed 1, field 2, ``{pipe-to-ground: 0}``), 5 for basic
    oil.  The plan is billed floods x W x H / 20 on top of its budget (+ 1).  (The eleventh review's "2 to 6, at most 6 x W x H / 20" was measured with stock None only.)  Part one pins the
    ceiling on the checker, part two a plan that builds 11 and none above over 16 fields."""
    import factorio_rl.solvers.fluids as F
    from factorio_rl.solvers import CostModel, Mover
    from factorio_rl.solvers.router import part_checker
    n_fluids = 5
    g = WorldGrid.empty(64, 40)
    g.terrain[10:14, 20:40] = int(Terrain.CLIFF)
    for i, f in enumerate((6, 9, 10, 11, 12)):
        net(g, 3 + 3 * i, 30, f)
    cost = CostModel.from_gamedata(gd)
    pc = part_checker(g, Mover.pipe(gd), cost)
    for hops in (True, False):
        for cl in (True, False):
            for fl in (None, 6, 9, 10, 11, 12):
                pc.constrained((1, 1), (60, 38), hops=hops, cliffs=cl, fluid=fl)
    assert pc.floods == 4 * (n_fluids + 1)
    g0 = WorldGrid.empty(64, 40)
    for i, f in enumerate((6, 9, 10, 11, 12)):
        net(g0, 3 + 3 * i, 30, f)
    pc0 = part_checker(g0, Mover.pipe(gd), cost)
    for hops in (True, False):
        for cl in (True, False):
            for fl in (None, 6, 9, 10, 11, 12):
                pc0.constrained((1, 1), (60, 38), hops=hops, cliffs=cl, fluid=fl)
    assert pc0.floods == 2 * (n_fluids + 1)
    # a PLAN asks find_route for at most two keys per fluid f: its own (hops of the plan's stock, cliffs of the plan's stock, f) and the diagnosis key (hops, cliffs open, f), plus the bare key
    # of the endpoint check: at most 2 F + 1 (every run of a plan gets the same stock, the hops flag is fixed, the cliffs flag changes only by blasting, which needs explosives)
    top, one = 0, None
    for k, field in enumerate(_small_oil_fields(1, 16)):
        floods, params = _labellings_of_the_plan(gd, data, field)
        top = max(top, floods)
        assert floods <= (2 * n_fluids + 1 if field[2] == "advanced-oil-processing" else 2 * 2 + 1), (k, floods)
        if k == 2:                  # the reviewer's field (seed 1, index 2): advanced oil, {pipe-to-ground: 0}: all five fluids at both keys
            g = field[0]
            assert floods == 2 * n_fluids + 1, floods
            one = g.W * g.H // 20
            assert -(1 + floods * one) <= params._budget[0] <= 400_000 - floods * one, (params._budget[0], floods)
    assert top == 2 * n_fluids + 1




def test_a_params_that_comes_back_after_an_unproven_plan_starts_the_next_plan_with_no_unproven_candidates(gd, data):
    """13-R4: ``_unproven`` belongs to a plan like the labellings do (11-R3).  On one params a plan that cut a candidate (``proven`` False) must not make the next plan, which cuts nothing, read
    ``proven`` False: the line ``params._unproven.clear()`` of the 11-R3 fix was pinned by no test."""
    import factorio_rl.solvers.fluids as F
    g, near = _wall_map(13)
    params = F._with_budget(FluidParams(search_budget=300))
    first = plan_power(g, data, gd, engines=2, near=near, params=params)
    assert first.proven is False and params._unproven
    params._budget[0] = 6_000                    # the caller gives the next plan its own budget
    second = plan_power(g, data, gd, engines=2, near=near, params=params)
    assert second.proven is True, params._unproven


def test_the_dead_site_probe_spends_nothing_of_the_plans_budget(gd, data):
    """13-R4: a dead site asks ``_oil_field_at`` for a more specific verdict with NO work budget; given the plan's own list the probe would search the crude run and spend it (and every test
    passed).  A plan whose only site is dead reads ``no_path`` and the list holds what it held, less the labelling the plan built."""
    import factorio_rl.solvers.fluids as F
    g = _walled_oil_world()
    net(g, 5, 80, 9)
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    params = F._with_budget(FluidParams(search_budget=50_000))
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(150, 50)], "oil-refinery", "basic-oil-processing", (142, 50, 0), sinks={"petroleum-gas": FluidEnd((6, 80), W_)}, count=1, fluid_ids=ids, params=params)
    assert e.value.code == "no_path"
    floods = sum(c.floods for c in params._part["same"].values())
    assert floods >= 1 and params._budget[0] == 50_000 - floods * (g.W * g.H // 20), params._budget


@pytest.mark.parametrize("budget", [2_000, 5_000, 50_000])
def test_a_site_whose_pumpjacks_are_behind_a_water_wall_reads_no_path_at_every_budget(gd, data, budget):
    """13-R2: the crude port is in the up-front check of a site (the pumpjack stands on its well: the port and every well in separate parts of the bare ground).  Wells behind a 12-wide wall
    read ``search_cap`` at 2 000 and ``no_path`` only from 10 000 before (c63f29e: ``search_cap`` up to 50 000)."""
    n = 256
    g = WorldGrid.empty(n, n)
    g.terrain[:, 122:134] = int(Terrain.WATER)
    g.terrain[128, 20] = int(Terrain.ORE)
    net(g, 250, 100, 9)
    ids = {"crude-oil": 6, "petroleum-gas": 9}
    with pytest.raises(FluidError) as e:
        plan_oil_field(g, data, gd, [(20, 128)], "oil-refinery", "basic-oil-processing", None, sinks={"petroleum-gas": FluidEnd((249, 100), E_)}, near=(200, 128), count=1, fluid_ids=ids,
                       params=FluidParams(search_budget=budget))
    assert e.value.code == "no_path", (budget, e.value)
    assert "any well" in e.value.reason
