"""The CONNECT solver (factorio_rl/solvers/connect.py, docs/SOLVER_CONNECT.md, slice R of the scripted executor).

Pure tests on SYNTHETIC maps (grids built here: water bands, walls, ore, trees, poles) with cells planned by the cell solver on the REAL data dump of the
installed game (skipped without the local cache).  The checks do not trust the solver: the validator under test is the solver's own independent check, and
the tests recompute pickup and drop tiles from the raw prototype vectors with their own turning routine, belt rates from the recipes, and the mask
numbers by planning every target again.  No game is started.
"""
import dataclasses
import json
import math
import random
from collections import Counter

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.solvers import connect as C
from factorio_rl.solvers.cells import NoCell, plan_cell
from factorio_rl.solvers.connect import (ConnectKit, ConnectWorld, NoConnect, SlotRef, apply_connect, connect_masks, plan_connect, plan_join,
                                         validate_connect)
from factorio_rl.solvers.grid import Own, Terrain, WorldGrid
from factorio_rl.solvers.layout import CellLayout, stamp

REAL = paths.GAMEDATA_CACHE / "data-raw-dump.json"
pytestmark = pytest.mark.skipif(not REAL.exists(), reason="the local game data cache is missing")
POLE = "small-electric-pole"
UG = "underground-belt"
BELT = "transport-belt"
FURNACE = "stone-furnace:iron-plate"
GEAR = "assembling-machine-1:iron-gear-wheel"
_RAW: dict = {}


def raw() -> dict:
    if not _RAW:
        _RAW.update(json.loads(REAL.read_text(encoding="utf-8")))
    return _RAW


@pytest.fixture(scope="module")
def kit():
    return ConnectKit.load()


# ------------------------------------------------------------------------------------------------ builders
def blank(w=64, h=24) -> WorldGrid:
    g = WorldGrid.empty(w, h)
    g.names = (POLE,)
    return g


def pole_at(g: WorldGrid, x: int, y: int) -> None:
    g.own[y, x], g.proto[y, x] = int(Own.POLE), 0


def water(g: WorldGrid, x0: int, x1: int, y0: int = 0, y1: int | None = None) -> None:
    g.terrain[y0:y1, x0:x1] = int(Terrain.WATER)


def build(kit, grid, specs, **kw) -> ConnectWorld:
    """Plan and stamp the cells of ``specs`` = [(kind, site) or (kind, site, extra plan_cell keywords)] one after the other; free power unless told."""
    cells, g = [], grid
    for sp in specs:
        kind, site = sp[0], sp[1]
        ekw = sp[2] if len(sp) > 2 else {}
        plan = plan_cell(kind, site, None, g, None, kit=kit.cells, **{"power": "free", **kw, **ekw})
        g = stamp(g, plan)
        cells.append(plan)
    return ConnectWorld(kit, g, tuple(cells))


def slots(world, cell, kind):
    return [SlotRef(cell, i) for i, s in enumerate(world.cells[cell].slots) if s.kind == kind]


def hand_tile(x, y, vec, d):
    """Pickup / drop tile of a 1x1 inserter at tile (x, y) heading d (0 N, 1 E, 2 S, 3 W), turned clockwise by hand, y pointing down."""
    vx, vy = vec
    for _ in range(d):
        vx, vy = -vy, vx
    return math.floor(x + 0.5 + vx), math.floor(y + 0.5 + vy)


def ins_vec(name):
    p = raw()["inserter"][name]
    return tuple(p["pickup_position"]), tuple(p["insert_position"])


def check_world(w: ConnectWorld) -> None:
    """Invariants of every world: link tiles are unique, are belts on the grid, hold one item, and no belt feeds a belt of another item; a converted
    port holds a belt, not a chest."""
    tiles = [t for l in w.links for t in l.tiles]
    assert len(tiles) == len(set(tiles)), "two runs share a tile"
    item_of = {t: l.item for l in w.links for t in l.tiles}
    for t in tiles:
        assert int(w.grid.own[t[1], t[0]]) in (int(Own.BELT), int(Own.UNDERGROUND)), f"{t} is not a belt on the grid"
    for t, it in item_of.items():
        d = int(w.grid.own_dir[t[1], t[0]])
        if int(w.grid.own[t[1], t[0]]) == int(Own.BELT) and d >= 0:
            f = (t[0] + (0, 1, 0, -1)[d], t[1] + (-1, 0, 1, 0)[d])
            assert item_of.get(f, it) == it, f"the belt of {it} at {t} feeds a belt of {item_of[f]}"
    for l in w.links:
        for rm in l.removed:
            assert int(w.grid.own[rm.y, rm.x]) in (int(Own.BELT), int(Own.UNDERGROUND)), "a removed chest tile holds no belt"


# ------------------------------------------------------------------------------------------------ two cells, a belt, both inserters
def two_cells(kit, gap=28):
    g = blank(64, 20)
    return build(kit, g, [(FURNACE, (2, 4)), (GEAR, (2 + gap, 4))])


def test_two_cells_in_a_layout_are_connected_by_a_belt_with_both_inserters(kit):
    w = two_cells(kit)
    pl = plan_connect(w, "iron-plate")
    assert validate_connect(w, pl) == []
    assert pl.kind == "run" and pl.item == "iron-plate" and pl.src.cell == 0 and pl.dst.cell == 1
    ps, cs = w.slot(pl.src), w.slot(pl.dst)
    first, last = pl.pieces[0], pl.pieces[-1]
    assert first.tile == tuple(ps.tile) and last.tile == tuple(cs.tile)
    # the loading inserter: picks up from the furnace, drops onto the first belt tile (recomputed here from the raw prototype vectors)
    ins = next(e for e in w.cells[0].entities if (e.x, e.y) == tuple(ps.inserter))
    pick, drop = ins_vec(ins.entity)
    assert hand_tile(ins.x, ins.y, drop, ins.direction) == first.tile
    assert hand_tile(ins.x, ins.y, pick, ins.direction) in w.cells[0].entities[0].tiles
    # the unloading inserter: picks up from the last belt tile, drops into the assembler
    ins = next(e for e in w.cells[1].entities if (e.x, e.y) == tuple(cs.inserter))
    pick, drop = ins_vec(ins.entity)
    assert hand_tile(ins.x, ins.y, pick, ins.direction) == last.tile
    assert hand_tile(ins.x, ins.y, drop, ins.direction) in w.cells[1].entities[0].tiles
    # the conversion: exactly the two depot chests of the ports are removed, and come back
    chests = {(e.x, e.y) for c in (0, 1) for e in w.cells[c].entities if e.role.startswith("chest") and (e.x, e.y) in (tuple(ps.tile), tuple(cs.tile))}
    assert {(r.x, r.y) for r in pl.removed} == chests == {first.tile, last.tile}
    assert [r.role for r in pl.removed] == ["source", "sink"] and pl.returned == {"wooden-chest": 2}
    # an empty field: no undergrounds, one belt per tile, at least the Manhattan distance + 1 of them
    assert pl.mover_count == len(pl.pieces) == pl.bill[BELT] and UG not in pl.bill
    assert pl.mover_count >= abs(first.x - last.x) + abs(first.y - last.y) + 1
    # throughput: the furnace's 1 / 3.2 plates/s (recipe time of the dump), the gear assembler's 2 plates/s over three inserters
    assert pl.carried == pytest.approx(1.0 / raw()["recipe"]["iron-plate"]["energy_required"] * raw()["furnace"]["stone-furnace"]["crafting_speed"])
    assert pl.carried == pytest.approx(ps.rate) and cs.rate == pytest.approx(2.0 / 3.0)
    assert pl.fraction == pytest.approx(pl.carried / cs.rate) and pl.fed_after == pytest.approx(pl.fraction) and pl.fraction < 1
    assert pl.capacity == pytest.approx(raw()["transport-belt"]["transport-belt"]["speed"] * 60 * 4)   # one lane: 4 items per tile
    w2 = apply_connect(w, pl)
    check_world(w2)
    assert w2.fed(pl.dst) == pytest.approx(pl.fraction) and len(w2.links) == 1
    assert all(int(w2.grid.own[p.y, p.x]) == int(Own.BELT) for p in pl.pieces)


def test_the_belt_capacity_is_one_lane_of_the_measured_fifteen_and_two_lanes_are_refused():
    k = ConnectKit.load()
    assert k.capacity == pytest.approx(7.5) and k.lane_rate * 2 == pytest.approx(15.0)   # docs/MICRO.md 13.1: 15.0 items/s on both lanes of the yellow belt
    with pytest.raises(ValueError):                                                      # lane logic is not modelled: a two-lane count would over-promise
        ConnectKit.load(lanes=2)


def test_the_power_target_name_is_the_specs():
    from factorio_rl.spec import POWER_TARGET
    assert C.POWER == POWER_TARGET


# ------------------------------------------------------------------------------------------------ water: underground hop, detour, none
def across_water(kit, width, opening=None, y=4):
    g = blank(64, y + 18)
    water(g, 28, 28 + width)
    if opening is not None:
        g.terrain[opening[0]:opening[1], 28:28 + width] = int(Terrain.FREE)
    return build(kit, g, [(FURNACE, (2, y)), (GEAR, (44, y))])


def test_a_consumer_across_water_is_reached_by_an_underground_hop(kit):
    w = across_water(kit, 3)
    pl = plan_connect(w, "iron-plate")
    assert validate_connect(w, pl) == []
    assert pl.bill[UG] == 2
    ends = [p for p in pl.pieces if p.role]
    assert [p.role for p in ends] == ["input", "output"] and ends[0].x < 28 and ends[1].x >= 31   # the pair spans the three tiles of water (x 28 to 30)
    assert ends[0].y == ends[1].y and 4 <= ends[1].x - ends[0].x <= raw()["underground-belt"][UG]["max_distance"]
    assert all(int(w.grid.terrain[p.y, p.x]) != int(Terrain.WATER) for p in pl.pieces)
    assert pl.mover_count == len(pl.pieces) - 2 == pl.bill[BELT]


def test_a_consumer_across_water_with_no_undergrounds_in_stock_takes_the_detour(kit):
    w = across_water(kit, 3, opening=(0, 2), y=30)
    hop = plan_connect(w, "iron-plate")
    detour = plan_connect(w, "iron-plate", stock={UG: 0})
    assert validate_connect(w, detour, stock={UG: 0}) == [] and UG not in detour.bill
    assert all(int(w.grid.terrain[p.y, p.x]) != int(Terrain.WATER) for p in detour.pieces)
    assert detour.mover_count > hop.mover_count and UG in hop.bill     # the hop is shorter; the detour costs belts, not undergrounds


def test_water_wider_than_an_underground_reach_is_no_path_and_a_shortage_is_a_stock_error_with_needs(kit):
    assert raw()["underground-belt"][UG]["max_distance"] == 5
    wide = across_water(kit, 8)
    with pytest.raises(NoConnect) as e:
        plan_connect(wide, "iron-plate")
    assert e.value.code == "no_path"
    w = across_water(kit, 3)
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-plate", stock={UG: 1})
    assert e.value.code == "stock" and e.value.needs == {UG: 2}                 # the run exists with one pair: the executor knows what to craft
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-plate", stock={BELT: 5})
    assert e.value.code == "stock" and e.value.needs[BELT] > 5
    ok = plan_connect(w, "iron-plate", stock={BELT: 500, UG: 2})
    assert validate_connect(w, ok, stock={BELT: 500, UG: 2}) == []

# ------------------------------------------------------------------------------------------------ merging, a different item, an already fed consumer
def merge_world(kit, util=0.2):
    """Two iron furnaces A (cell 0) and B (cell 1) and one gear assembler C (cell 2) planned at a utilisation with ONE input inserter (0.4 plates/s):
    after A feeds C, C is fed 0.3125 / 0.4 and B can only join A's belt."""
    g = blank(64, 40)
    return build(kit, g, [(FURNACE, (2, 4)), (FURNACE, (2, 26)), (GEAR, (30, 14), {"utilisation": util})])


def test_a_second_producer_merges_into_an_existing_belt_of_the_same_item_with_end_heading(kit, monkeypatch):
    w = merge_world(kit)
    assert len(slots(w, 2, "in")) == 1
    first = plan_connect(w, "iron-plate")
    assert first.kind == "run" and first.fraction == pytest.approx(0.3125 / 0.4)
    w1 = apply_connect(w, first)
    calls = []
    real = C.find_route
    monkeypatch.setattr(C, "find_route", lambda *a, **k: (calls.append(k.get("end_heading")), real(*a, **k))[1])
    pl = plan_connect(w1, "iron-plate")
    assert pl.kind == "merge" and pl.joins == 0 and pl.dst == first.dst and pl.src.cell != first.src.cell
    assert calls and all(h is not None for h in calls)                       # end_heading is passed on every search, merges and runs alike
    assert pl.end_heading in range(4) and pl.pieces[-1].direction == pl.end_heading
    mt = pl.merge_tile
    assert mt in w1.links[0].tiles and (pl.pieces[-1].x + (0, 1, 0, -1)[pl.end_heading], pl.pieces[-1].y + (-1, 0, 1, 0)[pl.end_heading]) == mt
    assert validate_connect(w1, pl) == []
    assert [r.role for r in pl.removed] == ["source"]                         # only the producer's chest: the joined run already has its sink
    w2 = apply_connect(w1, pl)
    check_world(w2)
    assert w2.fed(first.dst) == pytest.approx(1.0) and pl.fed_after == pytest.approx(1.0) and pl.fraction == pytest.approx(1.0)
    assert pl.carried == pytest.approx(0.4 - 0.3125)                          # capped at what the consumer still needs (0.0875), not the producer's 0.3125
    with pytest.raises(NoConnect) as e:                                       # nothing left to feed
        plan_connect(w2, "iron-plate")
    assert e.value.code == "fed"


def test_a_belt_of_another_item_is_never_joined_and_a_forged_join_is_refused(kit):
    g = blank(80, 44)
    w = build(kit, g, [(FURNACE, (2, 4)), ("stone-furnace:copper-plate", (2, 24)), ("assembling-machine-1:copper-cable", (40, 24), {"utilisation": 0.2}),
                       (GEAR, (40, 4), {"utilisation": 0.2})])
    cu = plan_connect(w, "copper-plate")
    w1 = apply_connect(w, cu)
    assert w1.links[0].item == "copper-plate"
    iron_src = slots(w1, 0, "out")[0]
    with pytest.raises(NoConnect) as e:
        plan_join(w1, iron_src, 0)
    assert e.value.code == "mixed_items"
    fe = plan_connect(w1, "iron-plate")                                       # the run to the gear assembler may not touch the copper belt
    assert fe.kind == "run" and validate_connect(w1, fe) == []
    assert not {p.tile for p in fe.pieces} & set(w1.links[0].tiles)
    check_world(apply_connect(w1, fe))
    forged = dataclasses.replace(fe, kind="merge", joins=0, merge_tile=w1.links[0].tiles[1], end_heading=0, dst=w1.links[0].dst)
    errs = validate_connect(w1, forged)
    assert any("mixed items" in x for x in errs)


def test_an_already_fed_consumer_is_refused_with_a_code_not_silently_connected(kit):
    w = merge_world(kit, util=0.1)                                            # C needs 0.2 plates/s, A makes 0.3125: one run feeds it fully
    pl = plan_connect(w, "iron-plate")
    assert pl.fraction == pytest.approx(1.0) and pl.fed_after == pytest.approx(1.0) and pl.carried == pytest.approx(0.3125)
    w1 = apply_connect(w, pl)
    assert w1.fed(pl.dst) == pytest.approx(1.0)
    assert len(w1.index.producers["iron-plate"]) == 2                         # producer B exists and is free: the refusal is about the consumer
    with pytest.raises(NoConnect) as e:
        plan_connect(w1, "iron-plate")
    assert e.value.code == "fed"


def test_the_producer_with_no_free_slot_and_the_target_nobody_consumes_are_refused(kit):
    w = two_cells(kit)
    w1 = apply_connect(w, plan_connect(w, "iron-plate"))
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-gear-wheel")
    assert e.value.code == "no_target"
    w2 = build(kit, blank(64, 20), [(GEAR, (30, 4))])
    with pytest.raises(NoConnect) as e:
        plan_connect(w2, "iron-plate")
    assert e.value.code == "no_source"
    del w1


def test_a_slot_that_serves_several_items_is_refused_because_one_belt_carries_one_item(kit):
    g = blank(64, 24)
    w = build(kit, g, [("assembling-machine-1:automation-science-pack", (2, 4)), ("lab", (30, 4))])
    lab = w.cells[1]
    assert any(len(s.items) > 1 and s.kind == "in" for s in lab.slots)         # the lab's packs share one inserter and one chest (mix=True)
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "automation-science-pack")
    assert e.value.code == "mixed_slot"
    w2 = build(kit, blank(64, 24), [("assembling-machine-1:automation-science-pack", (2, 4)), ("lab", (30, 4), {"mix": False})])
    pl = plan_connect(w2, "automation-science-pack")
    assert validate_connect(w2, pl) == [] and pl.kind == "run"


def test_a_lab_planned_with_mix_false_is_connectable_for_each_of_its_packs(kit):
    lab = plan_cell("lab", (2, 2), None, blank(30, 30), None, kit=kit.cells, power="free", mix=False)
    packs = sorted({s.items[0] for s in lab.slots if s.kind == "in"})
    assert len(packs) >= 2 and all(len(s.items) == 1 for s in lab.slots if s.kind == "in")
    done = []
    for pack in packs:
        g = blank(70, 24)
        for mach in ("assembling-machine-2", "assembling-machine-3", "assembling-machine-1"):
            try:
                w = build(kit, g, [(f"{mach}:{pack}", (2, 4)), ("lab", (40, 4), {"mix": False})])
                break
            except NoCell:
                continue
        else:
            continue
        pl = plan_connect(w, pack)
        assert validate_connect(w, pl) == [] and pl.kind == "run" and pl.item == pack
        done.append(pack)
    assert len(done) == len(packs), (packs, done)


def test_fluids_are_refused_until_the_fluid_solver_exists_and_the_hook_is_called_when_given(kit):
    w = two_cells(kit)
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "water")
    assert e.value.code == "unsupported" and "slice Q" in e.value.reason
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "no-such-item")
    assert e.value.code == "unsupported"
    seen = []

    def hook(world, target, stock):
        seen.append((target, stock))
        raise NoConnect("no_path", "stub")
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "crude-oil", stock={"pipe": 3}, fluid_solver=hook)
    assert seen == [("crude-oil", {"pipe": 3})] and e.value.code == "no_path"


# ------------------------------------------------------------------------------------------------ a drill as the source, fuel as the target
def ore_world(kit):
    g = blank(64, 30)
    g.terrain[4:12, 2:12] = int(Terrain.ORE)
    return build(kit, g, [("electric-mining-drill:iron-ore", (4, 5)), ("electric-mining-drill:coal", (4, 20)), (FURNACE, (40, 10))])


def test_a_drill_drops_straight_onto_the_first_belt_tile_and_coal_feeds_the_fuel_slot(kit):
    # the second drill stands on no ore (the patch is rows 4 to 11): move the ore under it too
    g = blank(64, 30)
    g.terrain[4:12, 2:12] = int(Terrain.ORE)
    g.terrain[19:27, 2:12] = int(Terrain.ORE)
    w = build(kit, g, [("electric-mining-drill:iron-ore", (4, 5)), ("electric-mining-drill:coal", (4, 20)), (FURNACE, (40, 10))])
    drill = w.cells[0].entities[0]
    pl = plan_connect(w, "iron-ore")
    assert validate_connect(w, pl) == [] and w.slot(pl.src).inserter is None
    vec = raw()["mining-drill"]["electric-mining-drill"]["vector_to_place_result"]
    vx, vy = vec
    for _ in range(drill.direction):
        vx, vy = -vy, vx
    assert pl.pieces[0].tile == (math.floor(drill.x + 1.5 + vx), math.floor(drill.y + 1.5 + vy))       # a 3x3 drill, by hand
    assert [r.role for r in pl.removed] == ["source", "sink"]
    w1 = apply_connect(w, pl)
    fuel = plan_connect(w1, "coal")
    assert validate_connect(w1, fuel) == [] and w1.slot(fuel.dst).kind == "fuel"
    check_world(apply_connect(w1, fuel))


# ------------------------------------------------------------------------------------------------ power
def power_world(kit, dist=30, band=0):
    g = blank(80, 24)
    pole_at(g, 1, 1)
    if band:
        water(g, 10, 10 + band)
    return build(kit, g, [(GEAR, (1 + dist, 8))])


def test_power_reaches_an_unpowered_cell_beyond_one_poles_reach_with_a_wired_chain(kit):
    w = power_world(kit)
    p = raw()["electric-pole"][POLE]
    wire, supply = p["maximum_wire_distance"], p["supply_area_distance"]
    pl = plan_connect(w, "power")
    assert validate_connect(w, pl) == [] and pl.kind == "power" and pl.mover == POLE and pl.dst == SlotRef(0, -1)
    lo = math.ceil((30 - math.floor(supply + 0.5) + 1 - 1) / wire)          # poles needed to bring a supply area to the machine's west edge at x=31
    assert lo <= pl.mover_count <= lo + 2 and pl.bill == {POLE: pl.mover_count} and pl.removed == ()
    chain = [(1, 1)] + [p_.tile for p_ in pl.pieces]
    assert all(math.dist(a, b) <= wire + 1e-9 for a, b in zip(chain, chain[1:]))                 # every link of the chain is within wire reach
    mach = w.cells[0].entities[0]
    assert any(abs(t[0] - c[0]) <= 2 and abs(t[1] - c[1]) <= 2 for c in chain[1:] for t in mach.tiles)   # a supply area (half side 2.5) overlaps the machine
    w1 = apply_connect(w, pl)
    with pytest.raises(NoConnect) as e:
        plan_connect(w1, "power")
    assert e.value.code == "fed"
    assert connect_masks(w, ["power"]).need[0] == pl.mover_count


def test_power_across_water_wider_than_the_wire_is_no_path_and_a_shortage_is_stock(kit):
    ok = power_world(kit, band=6)                                              # wire reach 7.5 spans six tiles of water between two poles on land
    pl = plan_connect(ok, "power")
    assert validate_connect(ok, pl) == [] and all(int(ok.grid.terrain[q.y, q.x]) != int(Terrain.WATER) for q in pl.pieces)
    with pytest.raises(NoConnect) as e:
        plan_connect(power_world(kit, band=12), "power")
    assert e.value.code == "no_path"
    with pytest.raises(NoConnect) as e:
        plan_connect(ok, "power", stock={POLE: 1})
    assert e.value.code == "stock" and e.value.needs == {POLE: pl.mover_count}
    with pytest.raises(NoConnect) as e:
        plan_connect(build(kit, blank(40, 20), [(GEAR, (20, 4))]), "power")
    assert e.value.code == "no_source"                                         # no powered pole anywhere


def test_a_powered_world_has_nothing_to_connect(kit):
    g = blank(64, 24)
    pole_at(g, 4, 3)
    w = build(kit, g, [(GEAR, (3, 6), {"power": "network"})])                  # the cell planner wires its own poles to the network
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "power")
    assert e.value.code == "fed"

# ------------------------------------------------------------------------------------------------ the nearest feasible producer by ROUTE cost, determinism
def test_the_producer_nearest_by_route_cost_wins_not_the_one_nearest_by_distance(kit):
    # consumer C at (40, 14); P_near stands close behind a wall of water that has its only opening far away, P_far stands further in a straight line
    def world(specs):
        g = blank(64, 40)
        water(g, 24, 32, 0, 34)                       # eight tiles wide: no underground crosses it; the opening is the bottom six rows
        return build(kit, g, specs)
    both = world([(FURNACE, (14, 14)), (FURNACE, (36, 30)), (GEAR, (40, 14), {"utilisation": 0.2})])
    pl = plan_connect(both, "iron-plate")
    near = world([(FURNACE, (14, 14)), (GEAR, (40, 14), {"utilisation": 0.2})])
    far = world([(FURNACE, (36, 30)), (GEAR, (40, 14), {"utilisation": 0.2})])
    c_near, c_far = plan_connect(near, "iron-plate").cost, plan_connect(far, "iron-plate").cost
    s0, s1 = both.slot(SlotRef(0, 2)).tile, both.slot(SlotRef(1, 2)).tile
    c = both.slot(SlotRef(2, 0)).tile
    assert abs(s0[0] - c[0]) + abs(s0[1] - c[1]) > abs(s1[0] - c[0]) + abs(s1[1] - c[1]) or c_far < c_near   # by distance the first would not be nearer either way
    assert c_far < c_near
    assert pl.src.cell == 1 and pl.cost == pytest.approx(c_far) and pl.cost <= c_near
    assert validate_connect(both, pl) == []


def test_plans_are_deterministic(kit):
    a = plan_connect(merge_world(kit), "iron-plate")
    b = plan_connect(merge_world(kit), "iron-plate")
    assert a == b
    w = merge_world(kit)
    w1 = apply_connect(w, a)
    assert plan_connect(w1, "iron-plate") == plan_connect(apply_connect(merge_world(kit), b), "iron-plate")
    assert connect_masks(w1, ["iron-plate", "power", "coal"]).need.tolist() == connect_masks(w1, ["iron-plate", "power", "coal"]).need.tolist()


def test_the_run_duration_comes_from_the_trips_slice_for_the_plans_route(kit):
    from factorio_rl.solvers.trips import duration, job_from_route
    pl = plan_connect(two_cells(kit), "iron-plate")
    assert duration(job_from_route(pl.routes[0]), kit.gd) > 0
    longer = plan_connect(two_cells(kit, gap=40), "iron-plate")
    assert duration(job_from_route(longer.routes[0]), kit.gd) > duration(job_from_route(pl.routes[0]), kit.gd)


# ------------------------------------------------------------------------------------------------ the validator is attacked
def test_the_validator_rejects_hand_broken_plans(kit):
    w = two_cells(kit)
    pl = plan_connect(w, "iron-plate")
    assert validate_connect(w, pl) == []
    rt = pl.routes[0]
    short = dataclasses.replace(rt, pieces=rt.pieces[:-1])
    attacks = {
        "the run stops one tile short": (w, dataclasses.replace(pl, routes=(short,), pieces=short.pieces), "ends at"),
        "the chests are not removed": (w, dataclasses.replace(pl, removed=(), returned={}), "chests removed"),
        "a wrong belt count": (w, dataclasses.replace(pl, mover_count=pl.mover_count + 1), "mover_count"),
        "a throughput lie": (w, dataclasses.replace(pl, carried=99.0), "carried"),
        "a wrong bill": (w, dataclasses.replace(pl, bill={BELT: pl.mover_count + 3}), "bill"),
        "a source that was not asked for": (w, dataclasses.replace(pl, src=SlotRef(0, 0)), "source"),
    }
    for name, (world, plan, key) in attacks.items():
        errs = validate_connect(world, plan)
        assert errs and any(key in e for e in errs), f"{name}: {errs}"
    # an inserter turned a quarter: the loading inserter and the unloading inserter each break the geometry check
    for ci, role in ((0, "output"), (1, "input")):
        ents = tuple(dataclasses.replace(e, direction=(e.direction + 1) % 4) if e.role == role else e for e in w.cells[ci].entities)
        cells = tuple(dataclasses.replace(c, entities=ents) if i == ci else c for i, c in enumerate(w.cells))
        errs = validate_connect(dataclasses.replace(w, cells=cells), pl)
        assert any("inserter" in e or "drill" in e for e in errs), f"{role}: {errs}"
    # one check at a time: long-handed inserters drop (or pick up) two tiles away but still touch the machine, so ONLY the drop / pickup check can see them
    for ci, role, key in ((0, "output", "drop onto the first belt tile"), (1, "input", "pick up from the last belt tile")):
        ents = tuple(dataclasses.replace(e, entity="long-handed-inserter") if e.role == role else e for e in w.cells[ci].entities)
        cells = tuple(dataclasses.replace(c, entities=ents) if i == ci else c for i, c in enumerate(w.cells))
        errs = validate_connect(dataclasses.replace(w, cells=cells), pl)
        assert any(key in e for e in errs), f"{role}: {errs}"
    # the last belt turned away from the unloading inserter, with the plan's own end_heading left as it was, and an end_heading that lies
    turned = dataclasses.replace(rt.pieces[-1], direction=(pl.end_heading + 1) % 4)
    cut = dataclasses.replace(rt, pieces=rt.pieces[:-1] + (turned,))
    errs = validate_connect(w, dataclasses.replace(pl, routes=(cut,), pieces=cut.pieces))
    assert any("does not face the unloading inserter" in e for e in errs), errs
    assert any("end_heading" in e for e in validate_connect(w, dataclasses.replace(pl, end_heading=(pl.end_heading + 1) % 4)))
    # a planner that turns the last belt away AND records the same wrong end_heading in the plan: only a validator that derives the heading itself sees it
    lie = dataclasses.replace(pl, routes=(cut,), pieces=cut.pieces, end_heading=turned.direction)
    assert any("does not face the unloading inserter" in e or "end_heading" in e for e in validate_connect(w, lie))
    w1 = apply_connect(w, pl)
    assert any("already feeds" in e or "already ends" in e or "already" in e for e in validate_connect(w1, pl))
    pw = power_world(kit)
    pp = plan_connect(pw, "power")
    cut = dataclasses.replace(pp.routes[0], pieces=pp.routes[0].pieces[:-1])
    errs = validate_connect(pw, dataclasses.replace(pp, routes=(cut,), pieces=cut.pieces, bill={POLE: len(cut.pieces)}, mover_count=len(cut.pieces)))
    assert any("unpowered" in e for e in errs)


# ------------------------------------------------------------------------------------------------ the masks, and a long random sequence
def scenery_world(kit, seed, n=50, w=150, h=110):
    rng = random.Random(seed)
    g = blank(w, h)
    g.names = (POLE, "tree-01")
    for i in range(400):
        x, y = rng.randrange(w), rng.randrange(h)
        g.terrain[y, x], g.entity_id[y, x], g.proto[y, x] = int(Terrain.TREE), i + 1, 1
    for _ in range(3):
        x, y = rng.randrange(20, w - 20), rng.randrange(30, h - 10)
        g.terrain[y:y + 6, x:x + 6] = int(Terrain.WATER)
    pole_at(g, 1, 1)
    pole_at(g, 1, 8)
    kinds = [FURNACE, "stone-furnace:copper-plate", GEAR, "assembling-machine-1:copper-cable", "assembling-machine-2:electronic-circuit",
             "assembling-machine-1:automation-science-pack", "assembling-machine-1:firearm-magazine", "lab", "gun-turret",
             "assembling-machine-1:transport-belt", "assembling-machine-1:inserter"]
    lay = CellLayout(g, kit.cells, origin=(2, 4), axis="x", power="free", max_rows=10, row_width=140)
    placed = 0
    for _ in range(n):
        try:
            lay.plan_next(rng.choice(kinds))
            placed += 1
        except NoCell:
            pass
    return rng, ConnectWorld.from_layout(lay, kit), placed


def test_connect_ok_and_connect_need_match_actually_planning_every_target_on_a_world_of_a_dozen_cells(kit):
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    _, w, placed = scenery_world(kit, 3, n=12, w=90, h=60)
    assert placed >= 10
    for t in ("iron-plate", "copper-plate"):                                   # make some consumers fed, so the masks see more than the empty world
        try:
            w = apply_connect(w, plan_connect(w, t))
        except NoConnect:
            pass
    m = connect_masks(w, spec.connect_items)
    assert m.items == tuple(spec.connect_items) and m.ok.shape == m.need.shape == (len(spec.connect_items),)
    n_ok = 0
    for i, t in enumerate(spec.connect_items):
        try:
            pl = plan_connect(w, t)
        except NoConnect as e:
            assert not m.ok[i] and m.need[i] == 0 and m.codes[t] == e.code, t
            continue
        n_ok += 1
        assert m.ok[i] and m.need[i] == pl.mover_count == sum(1 for p in pl.pieces if p.entity == pl.mover) > 0, t
        assert m.plans[t] == pl and validate_connect(w, pl) == [], t
    assert n_ok >= 3 and n_ok == int(m.ok.sum()) and spec.connect_items[-1] == "power"
    assert set(m.codes.values()) <= {"no_target", "no_source", "fed", "mixed_slot", "unsupported", "no_path", "stock", "blocked_endpoint", "search_cap", "conflict"}
    assert sum(1 for t in spec.connect_items if t in w.kit.gd.items and w.kit.gd.items[t].is_fluid and m.codes.get(t) == "unsupported") >= 1


def test_fifty_mixed_cells_then_a_hundred_random_connect_decisions_stay_valid_and_never_mix_items(kit):
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    rng, w, placed = scenery_world(kit, 5)
    assert placed == 50 and len(w.cells) == 50
    present = sorted({it for c in w.cells for s in c.slots for it in s.items})
    accepted, kinds, codes = 0, Counter(), Counter()
    for step in range(100):
        t = rng.choice(present + ["power"]) if rng.random() < 0.8 else rng.choice(spec.connect_items)
        try:
            pl = plan_connect(w, t)
        except NoConnect as e:
            codes[e.code] += 1
            continue
        assert validate_connect(w, pl) == [], (step, t)
        w = apply_connect(w, pl)
        check_world(w)
        accepted += 1
        kinds[pl.kind] += 1
    assert accepted >= 15 and {"run", "merge", "power"} <= set(kinds)
    assert set(codes) <= {"no_target", "no_source", "fed", "mixed_slot", "unsupported", "no_path", "stock", "blocked_endpoint", "search_cap", "conflict"}
    assert len(w.links) == kinds["run"] + kinds["merge"]

# ------------------------------------------------------------------------------------------------ review 2, slice H3: the shortcuts of the candidate loop
def test_two_failed_producers_do_not_shut_the_consumer_for_a_third_that_can_reach_it(kit, monkeypatch):
    """Second review, bug 4 (fail-twice rule): the consumer's tile was treated as shut in after two searches failed against it, although the failures
    came from the PRODUCERS (their out tiles sit in pockets).  A third producer with an open way must still get its run."""
    w = build(kit, blank(110, 50), [(FURNACE, (4, 4)), (FURNACE, (4, 26)), (FURNACE, (60, 40)), (GEAR, (30, 20), {"utilisation": 0.2})])
    pockets = {tuple(w.slot(SlotRef(c, 1 if False else [i for i, s in enumerate(w.cells[c].slots) if s.kind == "out"][0])).tile) for c in (0, 1)}
    real, tried = C.find_route, []

    def fake(grid, mover, src, dst, **kw):
        tried.append(src)
        if tuple(src) in pockets:
            raise C.NoRoute("no_path", "the source sits in a pocket (test double)")
        return real(grid, mover, src, dst, **kw)
    monkeypatch.setattr(C, "find_route", fake)
    pl = plan_connect(w, "iron-plate")
    assert pl.src.cell == 2 and validate_connect(w, pl) == []
    assert {tuple(t) for t in tried} >= pockets            # both pocket producers were really tried first


def test_a_source_whose_four_neighbours_are_taken_still_leaves_by_an_underground(kit):
    """Second review, bug 4 (``_open_side``): a producer's out tile with no free neighbour was skipped, but the router leaves such a tile with an
    underground entry that hops over a neighbour."""
    w = two_cells(kit)
    ps = w.slot(SlotRef(0, [i for i, s in enumerate(w.cells[0].slots) if s.kind == "out"][0]))
    sx, sy = ps.tile
    g = w.grid.copy()
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        if int(g.own[sy + dy, sx + dx]) == int(Own.NONE):
            g.own[sy + dy, sx + dx] = int(Own.OTHER)                  # a machine, a chest: anything own
    assert all(int(g.own[sy + dy, sx + dx]) != int(Own.NONE) for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))
    w = dataclasses.replace(w, grid=g)
    w._idx = None
    pl = plan_connect(w, "iron-plate")
    assert validate_connect(w, pl) == []
    assert pl.pieces[0].role == "input" and pl.bill[UG] >= 2        # the run starts with an underground entry on the port tile


def test_a_sink_with_no_free_neighbour_is_refused_at_once_with_no_path(kit):
    """A belt enters its sink from a neighbour and never leaves it behind with an underground, so a sink with no free neighbour has no run."""
    from factorio_rl.solvers.costs import CostModel, Mover
    w = two_cells(kit)
    g = w.grid.copy()
    ins_slots = [s for s in w.cells[1].slots if s.kind == "in"]
    for cs in ins_slots:                                             # every input slot of the consumer: the plan may use any of them
        cx, cy = cs.tile
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            if int(g.own[cy + dy, cx + dx]) == int(Own.NONE):
                g.own[cy + dy, cx + dx] = int(Own.OTHER)
    w = dataclasses.replace(w, grid=g)
    w._idx = None
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-plate")
    assert e.value.code == "no_path"
    from factorio_rl.solvers.router import NoRoute, find_route
    with pytest.raises(NoRoute) as e:
        eg = WorldGrid.empty(10, 10)
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            eg.own[5 + dy, 5 + dx] = int(Own.OTHER)
        find_route(eg, kit.belt_mover, (1, 1), (5, 5), costs=kit.costs)
    assert e.value.code == "no_path" and "neighbour" in e.value.reason


def test_the_router_failure_of_a_stock_error_with_unlimited_stock_is_gone(kit):
    """Bug 3 reached CONNECT as ``no_path``; the shortcut that turned a ``stock`` error of an unlimited stock into no_path is no longer needed (and is
    gone): the review's grid, as a world, plans."""
    from factorio_rl.solvers.router import NoRoute, find_route
    rows = ["...<~~^..", ".~><.^.~#", ".~v~~#~.<", ".~~....>~", "~#v.^~...", "^.~.>~..#", "~.>.~....", "..~~.^.~^"]
    g = WorldGrid.from_text(rows)
    r = find_route(g, kit.belt_mover, (6, 1), (6, 3), costs=kit.costs, end_heading=0)
    assert [p.tile for p in r.pieces][:2] == [(6, 1), (6, 5)]


def test_mask_time_budget_is_small_and_a_mask_ok_target_also_plans_at_execution_time(kit, monkeypatch):
    """Round 2 of the H3 review: ``connect_masks`` gives every target ``MASK_BUDGET`` router work units (a target that runs out is masked out as
    ``search_cap``); the chosen target is planned again at execution time with the router's default (1 000 000), and anything ok at mask time must plan then
    too.  100 decisions on a world of 50 cells: the mask's ok targets always plan, a plan never costs more than the mask's plan of the same target."""
    import factorio_rl.solvers.connect as C
    from factorio_rl.spec import MacroSpec
    from factorio_rl.solvers.router import default_search_cap
    assert C.MASK_BUDGET == 50_000 and default_search_cap() == 1_000_000
    spec = MacroSpec(kit.gd, logistics="belts")
    rng, w, _ = scenery_world(kit, 5)
    present = sorted({it for c in w.cells for s in c.slots for it in s.items})
    seen = []
    orig = C.find_route
    def spy(*a, **k):
        seen.append(k["max_nodes"][0])
        return orig(*a, **k)
    monkeypatch.setattr(C, "find_route", spy)
    n_ok = 0
    for step in range(100):
        t = rng.choice(present) if rng.random() < 0.8 else rng.choice(spec.connect_items)
        if step % 10 == 0:
            seen.clear()
            m = connect_masks(w, spec.connect_items)
            assert all(b <= C.MASK_BUDGET for b in seen)
            seen.clear()
            for i, it in enumerate(spec.connect_items):
                if m.ok[i]:
                    pl = plan_connect(w, it)
                    assert validate_connect(w, pl) == [] and pl.cost <= m.plans[it].cost + 1e-9, it
                    n_ok += 1
                else:
                    assert m.codes[it] in ("no_target", "fed", "no_source", "mixed_slot", "unsupported", "no_path", "stock", "search_cap", "conflict", "blocked_endpoint", "mixed_items")
            seen.clear()
        try:
            w = apply_connect(w, plan_connect(w, t))
        except NoConnect:
            pass
    assert n_ok >= 5


def test_a_mask_target_that_runs_out_of_its_budget_is_masked_out_as_search_cap(kit, monkeypatch):
    import factorio_rl.solvers.connect as C
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    _, w, _ = scenery_world(kit, 3, n=12, w=90, h=60)
    base = connect_masks(w, spec.connect_items)
    monkeypatch.setattr(C, "MASK_BUDGET", 1)
    m = connect_masks(w, spec.connect_items)
    lost = [t for i, t in enumerate(spec.connect_items) if base.ok[i] and not m.ok[i]]
    assert lost and all(m.codes[t] == "search_cap" for t in lost), (lost, m.codes)
    try:
        plan_connect(w, "iron-plate")           # the execution-time planning is not limited by the mask budget
    except NoConnect as e:
        assert e.code != "search_cap"


# ------------------------------------------------------------------------------------------------ slice H4 (issue 11): a fair mask budget, honest codes
def wall_world(kit, behind=True, island=False, easy=True):
    """130 x 200, an 8-wide water wall over 196 rows (open at the bottom only); the consumer (a gear cell) at (80, 10) and one producer in the open at (100, 70); with ``behind`` a
    second producer at (30, 10), nearer by lower bound but behind the wall (the search for it explores the strip round the wall); with ``island`` a third
    producer on an island of water; `easy=False` leaves the open producer out."""
    g = blank(130, 200)
    water(g, 38, 46, 0, 196)
    specs = [(GEAR, (80, 10), {"utilisation": 0.2})] + ([(FURNACE, (100, 70))] if easy else [])
    if behind:
        specs.append((FURNACE, (30, 10)))
    if island:
        specs.append((FURNACE, (100, 150)))
    w = build(kit, g, specs)
    if island:
        gg = w.grid.copy()
        x0, y0 = 100, 150
        gg.terrain[y0 - 12:y0 + 14, x0 - 12:x0 + 16] = gg.terrain[y0 - 12:y0 + 14, x0 - 12:x0 + 16]       # (the ring is cut below)
        ring = gg.terrain
        ring[y0 - 12:y0 + 14, x0 - 12:x0 - 4] = int(Terrain.WATER)
        ring[y0 - 12:y0 + 14, x0 + 8:x0 + 16] = int(Terrain.WATER)
        ring[y0 - 12:y0 - 4, x0 - 12:x0 + 16] = int(Terrain.WATER)
        ring[y0 + 6:y0 + 14, x0 - 12:x0 + 16] = int(Terrain.WATER)
        w = dataclasses.replace(w, grid=gg)
    return w


def test_one_hard_candidate_does_not_starve_an_easy_one_of_the_mask_budget(kit):
    """Issue 11, point 1: the 50 000 mask units were per plan, so the producer behind the wall (nearer by lower bound, searched first) used all of them and the
    easy producer got none: adding a producer removed an action.  Now a search gets a quarter of what is left, so the easy one still has its share, and the plan says that it is not proven (``proven`` False: the cut candidate could be cheaper)."""
    easy = build(kit, (lambda g: (water(g, 38, 46, 0, 196), g)[1])(blank(130, 200)), [(GEAR, (80, 10), {"utilisation": 0.2}), (FURNACE, (100, 70))])
    both = wall_world(kit, behind=True)
    m1 = connect_masks(easy, ["iron-plate"])
    assert m1.ok[0], m1.codes
    m2 = connect_masks(both, ["iron-plate"])
    assert m2.ok[0], m2.codes                       # before: search_cap, while the execution below plans the easy one
    pl = plan_connect(both, "iron-plate")
    assert validate_connect(both, pl) == [] and pl.src.cell == 1 and pl.cost == m2.plans["iron-plate"].cost == m1.plans["iron-plate"].cost
    assert m1.plans["iron-plate"].proven and pl.proven and not m2.plans["iron-plate"].proven      # the mask plan is the best FOUND; the execution plan searched everything


def test_a_budget_cut_candidate_makes_the_code_search_cap_not_no_path(kit):
    """Issue 11, point 2: with one candidate out of budget and another on an island the mask said ``no_path`` (``_pick_error`` ranked it above
    ``search_cap``) while execution planned the target.  A masked-out target has ``codes[t] == "search_cap"`` whenever a candidate ran out."""
    w = wall_world(kit, behind=True, island=True, easy=False)
    m = connect_masks(w, ["iron-plate"])
    assert not m.ok[0] and m.codes["iron-plate"] == "search_cap", (m.codes, m.reasons)
    errs = [C.NoRoute("no_path", "island"), C.NoRoute("search_cap", "cut"), C.NoRoute("stock", "dear", {"transport-belt": 3})]
    assert C._pick_error(errs, "x").code == "search_cap"
    assert C._pick_error(errs[::2], "x").code == "stock"
    assert C._pick_error(errs[:1] + [C.NoRoute("blocked_endpoint", "b")], "x").code == "no_path"


def test_the_mask_plan_is_the_execution_plan_by_construction(kit):
    """Issue 11, point 2 (structural): ``connect_masks`` keeps the plans with the world and stock they were made for, and ``plan_connect(masks=...)`` returns
    the very plan for a target the mask called ok; for another world (or stock) it plans again."""
    w = build(kit, blank(64, 20), [(FURNACE, (2, 4)), (GEAR, (30, 4))])
    m = connect_masks(w, ["iron-plate", "copper-plate", "power"])
    assert m.ok[0] and m.plans["iron-plate"] is not None
    assert plan_connect(w, "iron-plate", masks=m) is m.plans["iron-plate"]
    assert m.plan_for(w, "iron-plate") is m.plans["iron-plate"] and m.plan_for(w, "copper-plate") is None
    w2 = apply_connect(w, m.plans["iron-plate"])
    assert m.plan_for(w2, "iron-plate") is None
    assert m.plan_for(w, "iron-plate", stock={UG: 2}) is None
    other = plan_connect(w, "iron-plate", stock={UG: 2}, masks=m)
    assert other is not m.plans["iron-plate"] and other.cost == m.plans["iron-plate"].cost
    assert C.world_key(w) == C.world_key(build(kit, blank(64, 20), [(FURNACE, (2, 4)), (GEAR, (30, 4))])) != C.world_key(w2)


def many_wall_world(kit, nh):
    """``wall_world`` with ``nh`` hard producers behind the wall (nearer by lower bound than the easy one), after the re-review's ``starve2.py``."""
    specs = [(GEAR, (80, 10), {"utilisation": 0.2}), (FURNACE, (110, 150))]
    spots = sorted([(x, y) for y in range(2, 190, 8) for x in (2, 10, 18, 26) if abs(x - 80) + abs(y - 10) < 165], key=lambda s: abs(s[0] - 80) + abs(s[1] - 10))
    placed = 0
    for s in spots:
        if placed >= nh:
            break
        try:
            build(kit, (lambda g: (water(g, 38, 46, 0, 196), g)[1])(blank(130, 200)), specs + [(FURNACE, s)])
            specs.append((FURNACE, s))
            placed += 1
        except Exception:
            continue
    return build(kit, (lambda g: (water(g, 38, 46, 0, 196), g)[1])(blank(130, 200)), specs), placed


@pytest.mark.parametrize("nh", [5, 12, 20])
def test_many_hard_producers_do_not_starve_the_easy_one_of_the_mask_budget(kit, nh):
    """Re-review of slice H4: with the quarter rule 12 or 20 hard producers before the easy one used up the 50 000 mask units (``search_cap`` while the execution plans the target).
    Every candidate has a guaranteed first share now: the mask is ok, deterministic, and its plan is the execution plan."""
    w, placed = many_wall_world(kit, nh)
    assert placed == nh
    m = connect_masks(w, ["iron-plate"])
    assert m.ok[0], m.codes
    again = connect_masks(w, ["iron-plate"])
    assert again.ok[0] and again.plans["iron-plate"].cost == m.plans["iron-plate"].cost
    pl = plan_connect(w, "iron-plate")
    assert validate_connect(w, pl) == [] and pl.cost <= m.plans["iron-plate"].cost + 1e-9


def test_a_candidate_skipped_past_the_route_limit_makes_the_plan_unproven(kit, monkeypatch):
    """A candidate beyond ``_MAX_ROUTES`` is never searched; if its lower bound is at or below the chosen cost the plan says so (``proven`` False)."""
    w, _ = many_wall_world(kit, 5)
    assert plan_connect(w, "iron-plate").proven
    monkeypatch.setattr(C, "_MAX_ROUTES", 1)
    pl = plan_connect(w, "iron-plate")
    assert not pl.proven


# ------------------------------------------------------------------------------------------------ fourth review (issue 22): the whole budget for a lone candidate, proven plans
def test_a_lone_candidate_gets_the_whole_mask_budget_not_half_of_it(kit):
    """R2 of the fourth review: 130 x 80, a water wall at x 56..63 open on the bottom 4 rows, producer at (30, 10), consumer at (80, 10): the search needs about 29 000
    units; ``connect_masks`` gave the one candidate 25 000 (half), found nothing and left 25 000 unspent.  The last candidate takes what the waiting ones cannot use."""
    g = blank(130, 80)
    water(g, 56, 64, 0, 76)
    w = build(kit, g, [(GEAR, (80, 10), {"utilisation": 0.2}), (FURNACE, (30, 10))])
    seen = []
    orig = C.find_route

    def spy(*a, **k):
        b0 = k["max_nodes"][0]
        try:
            return orig(*a, **k)
        finally:
            seen.append((b0, b0 - k["max_nodes"][0]))
    C.find_route = spy
    try:
        m = connect_masks(w, ["iron-plate"])
    finally:
        C.find_route = orig
    assert m.ok[0], (m.codes, seen)
    assert seen and seen[0][0] == C.MASK_BUDGET and 28_000 < seen[0][1] <= C.MASK_BUDGET
    assert m.plans["iron-plate"].proven and validate_connect(w, m.plans["iron-plate"]) == []


def test_the_fair_share_rules_keep_the_guarantee_and_spend_what_a_waiting_candidate_can_use():
    from factorio_rl.solvers.router import fair_first_share, fair_later_set
    # first pass: a quarter once the guarantees of the later candidates are set aside, never less than the guarantee
    assert fair_first_share(50_000, 961, 25, 0) == max(961, (50_000 - 961 * 25) // 4)
    assert fair_first_share(50_000, 25_000, 0, 0) == 50_000                       # a lone candidate: everything
    assert fair_first_share(50_000, 12_500, 0, 25_000) == 25_000                  # the last one: what the waiting ones cannot use (twice their share)
    assert fair_first_share(40_000, 800, 0, 100_000) == 10_000                    # never below the quarter rule
    # later rounds: every candidate whose last share is at most half of an equal share runs; else the most that get twice their last; else the first that can get more than it had
    assert fair_later_set(100_000, [10_000, 10_000, 10_000]) == [0, 1, 2]
    assert fair_later_set(25_000, [12_500, 12_500]) == [0]
    assert fair_later_set(25_000, [25_000]) == [] and fair_later_set(30_000, [25_000]) == [0]
    assert fair_later_set(0, [1]) == []
    # fifth review R3: a front candidate that took a lot (maybe one no run exists for) does not keep a later one from its share, and a stuck front does not strand the budget
    assert fair_later_set(635_155, [170_665, 152_999]) == [1]
    assert fair_later_set(6_353, [7_000, 4_166]) == [1]


def test_an_unproven_mask_plan_is_planned_again_at_execution_and_the_cheaper_plan_is_used_if_it_needs_no_more(kit, monkeypatch):
    """R4 (fourth review): ``proven=False`` was set and nothing read it.  A proven mask plan is reused as it is; an unproven one is planned again with the execution
    budget and the new plan replaces it when it is cheaper AND needs no more of every item and no more mover pieces (fifth review R2: the codec checks and bills
    ``connect_need``, the mask's number); the mask plan stays on a tie, a failure, or a plan that needs more."""
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    monkeypatch.setattr(C, "MASK_BUDGET", 300)
    _, w, _ = scenery_world(kit, 5, n=30, w=120, h=90)
    m = connect_masks(w, spec.connect_items)
    t = "iron-plate"
    mp = m.plans[t]
    assert not mp.proven
    exe = plan_connect(w, t)
    assert exe.cost < mp.cost - 1e-6 and exe.mover_count <= mp.mover_count                 # 10.59 against 32.83, 6 belts against 7
    got = plan_connect(w, t, masks=m)
    assert got.cost == pytest.approx(exe.cost) and validate_connect(w, got) == [] and got.mover_count <= m.need[m.items.index(t)]
    # when the new search finds nothing the mask plan stays the answer (mask ok implies execution ok)
    monkeypatch.setattr(C, "find_route", lambda *a, **k: (_ for _ in ()).throw(C.NoRoute("search_cap", "cut")))
    assert plan_connect(w, t, masks=m) is mp


def test_what_is_built_with_masks_never_needs_more_than_the_mask_reported(kit, monkeypatch):
    """R2 (fifth review): at small mask budgets the re-planned execution needed more belts than the mask's ``connect_need`` (need 7 with 2 undergrounds, built 16 belts) on
    8 of 184 ok targets, and the codec bills ``connect_need``.  The cheaper plan is taken only if it needs no more of every item; the dearer-to-build one is left."""
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    monkeypatch.setattr(C, "MASK_BUDGET", 600)
    _, w, _ = scenery_world(kit, 7, n=30, w=120, h=90)
    m = connect_masks(w, spec.connect_items)
    t = "iron-gear-wheel"
    mp = m.plans[t]
    assert not mp.proven
    exe = plan_connect(w, t)
    assert exe.cost < mp.cost - 1e-6 and exe.mover_count > mp.mover_count                  # cheaper to run, but 16 belts against 7 (and 2 undergrounds)
    assert plan_connect(w, t, masks=m) is mp
    for i, target in enumerate(m.items):
        if m.ok[i]:
            got = plan_connect(w, target, masks=m)
            assert got.mover_count <= m.need[i]
            assert all(n <= m.plans[target].bill.get(k, 0) for k, n in got.bill.items())


def test_candidates_past_the_route_limit_make_the_refusal_a_search_cap_not_a_verdict(kit, monkeypatch):
    """R7: with ``_MAX_ROUTES`` reached the candidates that were never searched read as ``no_path`` or ``stock``; they are no verdict."""
    w, _ = many_wall_world(kit, 5)
    monkeypatch.setattr(C, "_MAX_ROUTES", 1)
    monkeypatch.setattr(C, "find_route", lambda *a, **k: (_ for _ in ()).throw(C.NoRoute("no_path", "the one that was searched")))
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-plate")
    assert e.value.code == "search_cap"


@pytest.mark.parametrize("budget", [5_000, 16_000, 20_000, 50_000])
def test_connect_reads_no_path_for_a_producer_behind_a_closed_wall_at_every_budget(kit, budget):
    """R1 (fifth review): CONNECT is shielded by its component check; this keeps it so on a grid of 130 x 200 whatever the budget (the guard for the fluid planners is in
    tests/test_solvers_fluids.py)."""
    import dataclasses
    w = wall_world(kit, behind=True, easy=False)
    g = w.grid.copy()
    g.terrain[:, 38:46] = int(Terrain.WATER)                                       # close the gap at the bottom of the wall
    w = dataclasses.replace(w, grid=g)
    with pytest.raises(NoConnect) as e:
        plan_connect(w, "iron-plate", budget=budget)
    assert e.value.code == "no_path", e.value


def test_a_cheaper_re_plan_that_needs_fewer_belts_but_more_of_another_item_is_not_taken(kit, monkeypatch):
    """R2 (fifth review): ``_needs_no_more`` compares every item of the bill, not only the mover count: a re-plan with fewer belts and one more underground belt is cheaper
    to run but the mask billed (and the codec checks) the undergrounds too, so the mask plan stays.  Cut down to the mover count this test fails."""
    import dataclasses
    from factorio_rl.spec import MacroSpec
    spec = MacroSpec(kit.gd, logistics="belts")
    monkeypatch.setattr(C, "MASK_BUDGET", 300)
    _, w, _ = scenery_world(kit, 5, n=30, w=120, h=90)
    m = connect_masks(w, spec.connect_items)
    t = "iron-plate"
    mp = m.plans[t]
    assert not mp.proven
    exe = plan_connect(w, t)
    assert exe.mover_count <= mp.mover_count and exe.cost < mp.cost - 1e-6                    # as in the test above the re-plan would be taken
    ug = "underground-belt"
    fewer = dataclasses.replace(exe, mover_count=mp.mover_count - 1, bill={**exe.bill, "transport-belt": mp.bill["transport-belt"] - 1, ug: mp.bill.get(ug, 0) + 1})
    assert fewer.mover_count < mp.mover_count and fewer.bill[ug] > mp.bill.get(ug, 0)
    monkeypatch.setattr(C, "_plan_belt", lambda *a, **k: fewer)
    assert plan_connect(w, t, masks=m) is mp
    same = dataclasses.replace(fewer, bill={**fewer.bill, ug: mp.bill.get(ug, 0)})              # the same re-plan with no more undergrounds IS taken
    monkeypatch.setattr(C, "_plan_belt", lambda *a, **k: same)
    assert plan_connect(w, t, masks=m) is same


def test_a_candidate_that_overspends_its_share_is_charged_in_full_to_the_shared_budget(kit, monkeypatch):
    """Opus fix (seventh review): the router's connectivity check is charged after the search, so a candidate's list may end below 0; ``_plan_belt`` used to take at most
    the candidate's share from the plan's budget (``min(used0, used0 - sub[0])``) and dropped the overspend.  The first search below is made to end at -5 000: the next
    candidate must see the budget less ALL it spent (``used0 + 5 000``), not less its share."""
    seen = []
    real = C.find_route

    def wrap(*a, **k):
        sub = k["max_nodes"]
        seen.append(sub[0])
        try:
            return real(*a, **k)
        finally:
            if len(seen) == 1:
                sub[0] = -5_000
    monkeypatch.setattr(C, "find_route", wrap)
    plan_connect(two_cells(kit), "iron-plate", budget=20_000)
    assert len(seen) >= 2, seen
    assert seen[1] == 20_000 - seen[0] - 5_000, seen


# ------------------------------------------------------------------------------------------------ tenth review (issue 39, 10-R1)
def big_wall_world(kit, n, nh):
    """``many_wall_world`` on an n x n grid: the wall (8 wide) runs over n - 4 rows, the consumer is at (80, 10), the easy producer at (110, 150), ``nh`` hard producers behind the wall."""
    def mk():
        g = blank(n, n)
        water(g, 38, 46, 0, n - 4)
        return g
    specs = [(GEAR, (80, 10), {"utilisation": 0.2}), (FURNACE, (110, 150))]
    spots = sorted([(x, y) for y in range(2, n - 10, 8) for x in (2, 10, 18, 26) if abs(x - 80) + abs(y - 10) < n], key=lambda s: abs(s[0] - 80) + abs(s[1] - 10))
    placed = 0
    for s in spots:
        if placed >= nh:
            break
        try:
            build(kit, mk(), specs + [(FURNACE, s)])
            specs.append((FURNACE, s))
            placed += 1
        except Exception:
            continue
    return build(kit, mk(), specs), placed


@pytest.mark.parametrize("n,nh", [(512, 5), (384, 5), (1024, 2), (256, 20)])
def test_hard_producers_on_a_big_grid_do_not_starve_the_easy_one_and_the_searches_spend_at_most_the_budget(kit, monkeypatch, n, nh):
    """10-R1 (tenth review): a flood fill per search (W x H / 20 units, charged in full to the plan's list) took 54 948 of the 50 000 mask units in 3 searches on 512 x 512 with five hard
    producers ahead of an easy one: ``search_cap`` where e74ec1b and 0d8dd60 plan it (384 x 384 with five, 1024 x 1024 with two the same; 256 x 256 with twenty was fine).  The plan labels the
    ground once (``_components``) and its searches run without a gate: the target is planned, and the searches together spend at most the budget (+ the router's 1 unit)."""
    w, placed = big_wall_world(kit, n, nh)
    assert placed == nh
    spent = []
    real = C.find_route

    def spy(*a, **k):
        b = k["max_nodes"]
        b0 = b[0]
        try:
            return real(*a, **k)
        finally:
            spent.append(b0 - b[0])
    monkeypatch.setattr(C, "find_route", spy)
    m = connect_masks(w, ["iron-plate"])
    assert m.ok[0], (m.codes, spent)
    assert len(spent) > nh and sum(spent) <= C.MASK_BUDGET + 1, (len(spent), sum(spent))


@pytest.mark.parametrize("n", [64, 256, 512])
@pytest.mark.parametrize("wall,w,want", [("water", 3, "stock"), ("cliff", 4, "stock"), ("water", 12, "no_path")])
def test_a_target_that_needs_undergrounds_or_explosives_the_stock_lacks_reads_stock_at_every_budget(kit, n, wall, w, want):
    """Opus fix 1 (tenth review): with the searches run without a gate and ``_components`` blind to the stock, a target behind a 3-wide water wall (a 4-wide cliff wall) with no undergrounds in
    stock exhausted the reachable ground: ``search_cap`` (up to 25 000 units on 512 x 512, and the codec lost the "craft this" answer) where c63f29e, e74ec1b and 0d8dd60 read ``stock`` from
    5 000 to 25 000.  The plan's labelling with the call's stock (``_Labels``: no underground pair, no explosives) skips that search and the diagnosis finds the run with unlimited stock:
    ``stock`` from 2 100 units on; a wall wider than any underground is ``no_path``."""
    g = blank(n, n)
    x0 = n // 2 - w // 2
    if wall == "water":
        water(g, x0, x0 + w, 0, n)
    else:
        g.terrain[:, x0:x0 + w] = int(Terrain.CLIFF)
    world = build(kit, g, [(GEAR, (n // 2 + 20, 4), {"utilisation": 0.2}), (FURNACE, (n // 2 - 24, 4))])
    for b in (2_100, 12_500, 50_000, 400_000):
        with pytest.raises(NoConnect) as e:
            plan_connect(world, "iron-plate", stock={UG: 0}, budget=b)
        assert e.value.code == want, (n, wall, w, b, e.value.code)


def test_a_hop_of_exactly_the_maximum_length_is_planned_with_the_stock_labelling(kit, monkeypatch):
    """Opus fix 2 (second round): the stock labelling (``_components(world, cliffs, hops)``) must join two parts across a gap of ``hop_reach - 1`` tiles; a labelling one tile short read ``stock`` for a
    target that the plan can reach with the undergrounds it holds."""
    reach = kit.belt_mover.hop_reach
    g = blank(80, 24)
    water(g, 40, 40 + reach - 1, 0, 24)
    world = build(kit, g, [(GEAR, (50 + reach, 4), {"utilisation": 0.2}), (FURNACE, (24, 4))])
    pl = plan_connect(world, "iron-plate", stock={UG: 6})
    assert any(p.entity == UG for p in pl.pieces)


def pocket_world(kit, extra=()):
    """11-R1: a furnace's output chest beside an assembler's input chest; the four other free neighbours of the two chests are water (and the tiles of ``extra``)."""
    g = blank(30, 20)
    w0 = build(kit, g, [(FURNACE, (4, 4)), (GEAR, (4, 9), {"utilisation": 0.2})])
    g2 = w0.grid.copy()
    for (x, y) in ((3, 7), (4, 8), (6, 7), (5, 6), *extra):
        g2.terrain[y, x] = int(Terrain.WATER)
    return ConnectWorld(kit, g2, w0.cells)


@pytest.mark.parametrize("stock", [None, {UG: 0}, {UG: 1}, {UG: 2}, {"cliff-explosives": 0}])
@pytest.mark.parametrize("budget", [None, 50_000, 2_100])
def test_two_adjacent_ports_in_a_pocket_are_joined_by_two_belts_with_any_stock_and_budget(kit, stock, budget):
    w = pocket_world(kit)
    pl = plan_connect(w, "iron-plate", stock=stock, budget=budget)
    assert pl.mover_count == 2 and not validate_connect(w, pl, stock=stock)


def test_the_masks_do_not_mask_a_pocket_target_with_need_zero(kit):
    w = pocket_world(kit)
    m = connect_masks(w, ["iron-plate"], stock={UG: 0})
    assert m.ok.any(), (m.ok, m.codes, m.need)


def test_connect_never_reads_a_wrong_stock_on_random_pockets_of_adjacent_ends(kit):
    rng = random.Random(11)
    wrong = []
    keep = {(4, 4), (4, 5), (4, 6), (4, 7), (4, 9), (4, 10), (5, 7), (3, 6), (5, 5), (3, 5)}
    for i in range(60):
        extra = {(rng.randrange(0, 14), rng.randrange(0, 14)) for _ in range(rng.randrange(0, 40))} - keep
        w = pocket_world(kit, extra=sorted(extra))
        for stock in ({UG: 0}, {UG: 1}, {UG: 0, "cliff-explosives": 0}):
            try:
                plan_connect(w, "iron-plate", stock=stock, budget=2_100)
            except NoConnect as e:
                if e.code == "stock" and not e.needs:
                    wrong.append((i, stock, e.code, e.needs))
    assert not wrong, wrong[:5]


def test_ends_that_are_neighbours_are_joined_whatever_the_parts_of_their_neighbours():
    comp = np.full((5, 5), -1, dtype=int)
    comp[1, 1] = 0                      # a pocket of two tiles: no labelled neighbour of either end
    assert C._joined(comp, (1, 1), (2, 1), 1) and C._joined(comp, (1, 1), (1, 1), 1)
    assert not C._joined(comp, (1, 1), (3, 3), 1)


def test_a_pocket_with_no_way_out_even_by_underground_is_joined_by_the_bare_pre_check_too(kit):
    """11-R4: the pre-check of ``_plan_belt`` reads the parts of the neighbours up to the underground reach; with water all round (wider than the reach) adjacent ports share none."""
    keep = {(4, 4), (5, 4), (4, 5), (5, 5), (4, 6), (4, 7), (5, 7), (4, 8)} | {(x, y) for x in range(3, 8) for y in range(8, 13)}
    extra = [(x, y) for x in range(-0, 20) for y in range(0, 20) if (x, y) not in keep and (x, y) not in {(4, 7), (5, 7)}]
    w = pocket_world(kit, extra=extra)
    for stock in (None, {UG: 0}, {UG: 3}):
        pl = plan_connect(w, "iron-plate", stock=stock, budget=50_000)
        assert pl.mover_count == 2


@pytest.mark.parametrize("n", [64, 256])
@pytest.mark.parametrize("budget", [5_000, 50_000])
def test_a_cliff_wall_wider_than_an_underground_with_no_explosives_reads_stock_not_no_path(kit, n, budget):
    """11-R5: the bare pre-check closed the cliffs when the stock held no explosive, so a cliff wall wider than any underground read ``no_path`` at every budget; the truth is ``stock``
    (with 2 explosives it plans).  Measured on these cases (6-wide wall, 10 undergrounds): `stock` from 5 000 units on, `search_cap` below, because the diagnosis that blasts the wall costs more than a water wall's; the threshold depends on the layout."""
    g = blank(n, n)
    x0 = n // 2 - 3
    g.terrain[:, x0:x0 + 6] = int(Terrain.CLIFF)
    world = build(kit, g, [(GEAR, (n // 2 + 20, 4), {"utilisation": 0.2}), (FURNACE, (n // 2 - 24, 4))])
    with pytest.raises(NoConnect) as e:
        plan_connect(world, "iron-plate", stock={UG: 10, "cliff-explosives": 0}, budget=budget)
    assert e.value.code == "stock", e.value.code
    assert plan_connect(world, "iron-plate", stock={UG: 10, "cliff-explosives": 6}, budget=budget).mover_count > 0


def _labels_oracle_errors(kit, seed, n, monkeypatch):
    """The ``_Labels`` oracle (11-R1, in the reviewer's form): small CONNECT worlds (a furnace and a gear cell at random relative places, often adjacent ports), random water and cliffs, random
    stock and budget; ``plan_connect`` runs and EVERY ``find_route`` call it makes (with ``gate=_Labels``) is repeated ungated at 5 million units on a copy of the grid.  A gated ``stock`` or
    ``no_path`` where the ungated search reads another verdict (not ``search_cap``) is a finding; so is a plan-level ``stock`` / ``no_path`` that the plan with no labelling and no pre-check
    does not read, and a ``stock`` with empty needs."""
    rng = random.Random(seed)
    calls, bad = [], []
    orig = C.find_route

    def spy(grid, mover, src, dst, **kw):
        g2 = grid.copy()
        try:
            r = orig(grid, mover, src, dst, **kw)
            a, err = ("ok", r), None
        except C.NoRoute as e:
            a, err = (e.code, None), e
        try:
            orig(g2, mover, src, dst, **{**kw, "gate": True, "max_nodes": 5_000_000})
            b = "ok"
        except C.NoRoute as e:
            b = e.code
        calls.append((src, dst, a[0], b))
        if err is None:
            return a[1]
        raise err
    monkeypatch.setattr(C, "find_route", spy)
    for it in range(n):
        W, H = rng.randint(18, 34), rng.randint(16, 26)
        fx, fy = rng.randint(1, W - 12), rng.randint(1, H - 14)
        gx, gy = fx + rng.choice([0, 0, 1, -1, 2, 4, 6]), fy + rng.choice([5, 5, 5, 6, 7, 9])
        try:
            w0 = build(kit, blank(W, H), [(FURNACE, (fx, fy)), (GEAR, (gx, gy), {"utilisation": 0.2})])
        except Exception:
            continue
        g2 = w0.grid.copy()
        nr = np.random.default_rng(seed * 101 + it).random((H, W))
        free = (g2.terrain == 0) & (g2.own == 0)
        dens = rng.choice([0.0, 0.1, 0.3, 0.5, 0.7])
        g2.terrain[free & (nr < dens)] = int(Terrain.WATER)
        g2.terrain[free & (nr >= dens) & (nr < dens + rng.choice([0.0, 0.05, 0.15]))] = int(Terrain.CLIFF)
        w = ConnectWorld(kit, g2, w0.cells)
        stock = rng.choice([None, {UG: 0}, {UG: 1}, {UG: 2}, {UG: 4}, {UG: 0, "cliff-explosives": 0}, {UG: 2, "cliff-explosives": 1}, {"cliff-explosives": 0}, {"cliff-explosives": 3}])
        budget = rng.choice([2100, 50_000, None])
        calls.clear()
        try:
            plan_connect(w, "iron-plate", stock=stock, budget=budget)
            verdict = ("ok", {})
        except NoConnect as e:
            verdict = (e.code, dict(e.needs))
        for src, dst, a, b in calls:
            if a in ("stock", "no_path") and a != b and b != "search_cap":
                bad.append((it, "call", a, b, stock))
        if verdict[0] == "stock" and not verdict[1]:
            bad.append((it, "empty needs", stock))
        if verdict[0] in ("stock", "no_path"):
            monkeypatch.setattr(C, "find_route", orig)
            jo, co = C._joined, C._Labels.constrained
            C._joined = lambda *a, **k: True
            C._Labels.constrained = lambda *a, **k: True
            try:
                plan_connect(w, "iron-plate", stock=stock, budget=5_000_000)
                ref = "ok"
            except NoConnect as e:
                ref = e.code
            finally:
                C._joined, C._Labels.constrained = jo, co
                monkeypatch.setattr(C, "find_route", spy)
            if ref != verdict[0] and ref != "search_cap":
                bad.append((it, "plan", verdict[0], ref, stock))
    return bad


def test_the_labelling_of_connect_changes_no_verdict_on_small_worlds_with_adjacent_ports_water_and_cliffs(kit, monkeypatch):
    assert _labels_oracle_errors(kit, 1, 250, monkeypatch) == []


def test_the_connect_labelling_cache_is_4_megabytes_an_array_on_1024_by_1024(kit):
    """11-R6: ``_components`` caches one int32 array per distinct (cliffs, hops), 4.2 MB on 1024 x 1024 and 16.8 MB for the four (docs/SOLVER_CONNECT.md)."""
    w = build(kit, blank(1024, 1024), [(FURNACE, (4, 4)), (GEAR, (60, 4), {"utilisation": 0.2})])
    sizes = [C._components(w, c, h).nbytes for c in (False, True) for h in (False, True)]
    assert all(4.0e6 < s < 4.3e6 for s in sizes), sizes
    assert sum(sizes) < 17e6


@pytest.mark.parametrize("stock", [None, {UG: 0}, {"cliff-explosives": 0}])
def test_a_grid_with_no_cliff_builds_one_labelling_of_the_ground_whatever_the_explosives(kit, stock):
    """13-R3: with stock None CONNECT built ``('comp', True, True)`` and ``('comp', False, True)``, identical on a grid with no cliff (+0.3 s on 512 x 512, +0.4 s on 1024 x 1024 per new
    world): ``_components`` takes ``cliff_ok`` as True when the grid has no cliff.  A grid with a cliff keeps both."""
    w = build(kit, blank(128, 64), [(FURNACE, (4, 4)), (GEAR, (60, 4), {"utilisation": 0.2})])
    plan_connect(w, "iron-plate", stock=stock)
    assert len([k for k in w.index.cache if isinstance(k, tuple) and k[0] == "comp" and k[2]]) == 1, list(w.index.cache)
    assert C._components(w, False, True) is C._components(w, True, True)
    g = blank(128, 64)
    g.terrain[:, 30:33] = int(Terrain.CLIFF)
    w2 = build(kit, g, [(FURNACE, (4, 4)), (GEAR, (60, 4), {"utilisation": 0.2})])
    assert C._components(w2, False, True) is not C._components(w2, True, True)
