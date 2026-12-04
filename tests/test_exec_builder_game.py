"""Game tests of the real builder (slice E3; docs/EXECUTOR.md section 15).  Instance ids 94 and 95, which the game lock (``.factorio_game.lock`` beside the
repository) must be held for: every test is marked ``factorio`` and is left out of ``-m "not factorio"``.

The map is read and compared with the game's own answers (on a window with water and natural trees, found by a survey), a furnace cell is planned on it
and built by walking, mining and placing (the character really moves, nothing is lost), a placement the game refuses ends the job with its reason, a site
that cannot be walked to is refused by the plan and built flat (never by the R1 stand-in), and the placement charge is a parameter."""
import json
import math
from dataclasses import replace

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.exec_builder import BuilderConfig
from factorio_rl.exec_world import read_world
from factorio_rl.solvers.grid import Terrain
from factorio_rl.spec import MacroSpec

SEED = 1234
KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 40, "coal": 400}
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]
PARTS = ("stone-furnace", "inserter", "wooden-chest", "small-electric-pole")


@pytest.fixture(scope="module")
def spec():
    return MacroSpec(logistics="inserters")


@pytest.fixture(scope="module")
def backend(spec):
    be = RealBackend(spec, 1, instance_ids=[94], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig()))
    yield be
    be.close()


@pytest.fixture(scope="module")
def wild(spec):
    """A map with a lot of water and trees and a small starting area, for the grid test."""
    be = RealBackend(spec, 1, instance_ids=[95], seed=SEED + 2,
                     cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(), map_gen={"water": 3.0, "trees": 3.0, "starting_area": 0.3}))
    yield be
    be.close()


@pytest.fixture()
def game(backend):
    backend.reset()
    backend.rejected_actions[0] = backend.blocked_actions[0] = backend.busy_refusals[0] = 0
    backend._builder.log.clear()
    backend.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
    for kind in ("offshore-pump", "boiler", "steam-engine"):
        backend.do(0, "build", kind)
    backend.cheat(0, items=CELL_ITEMS)
    return backend


def until_job_ends(be, seen=0, limit=120):
    for _ in range(limit):
        if len(be.job_records[0]) > seen:
            return be.job_records[0][-1]
        be.do(0, "wait_long")
    raise AssertionError("the job did not end")


def lua_json(inst, code):
    return json.loads(inst.lua(f"rcon.print(helpers.table_to_json((function() {code} end)()))"))


def char_pos(inst):
    p = lua_json(inst, "local c = game.surfaces.nauvis.find_entities_filtered{name = 'character'}[1]; return {c.position.x, c.position.y}")
    return p[0], p[1]


def teleport_char(inst, x, y):
    inst.lua(f"local c = game.surfaces.nauvis.find_entities_filtered{{name = 'character'}}[1]; "
             f"c.teleport(game.surfaces.nauvis.find_non_colliding_position('character', {{{x}, {y}}}, 20, 0.5))")


def parts(be):
    """(stock, entities standing) of the parts of a cell."""
    stock = {n: float(be.raw().stock[0, be.spec.item_index[n]]) for n in PARTS}
    names = ", ".join(f"'{n}'" for n in PARTS)
    ents = lua_json(be.instances[0], f"local r = {{}}; for _, n in ipairs({{{names}}}) do r[n] = game.surfaces.nauvis.count_entities_filtered{{name = n, force = 'player'}} end return r")
    return stock, ents


def norm(s):
    return [s.get(str(i)) for i in range(1, 7)] if isinstance(s, dict) else list(s) + [None] * (6 - len(s))


def survey(inst, x0, y0, n=48):
    """The game's own answers for an n x n window: the tiles a character cannot walk on (water) and the tiles of the natural trees."""
    return lua_json(inst, f"""
local s = game.surfaces.nauvis
local water = {{}}
for y = {y0}, {y0 + n - 1} do
  local row = {{}}
  for x = {x0}, {x0 + n - 1} do row[#row + 1] = s.get_tile(x, y).collides_with("player") and 1 or 0 end
  water[#water + 1] = table.concat(row)
end
local trees = {{}}
for _, e in pairs(s.find_entities_filtered{{area = {{{{{x0}, {y0}}}, {{{x0 + n}, {y0 + n}}}}}, type = "tree"}}) do
  trees[#trees + 1] = {{math.floor(e.position.x), math.floor(e.position.y)}}
end
return {{water = water, trees = trees}}""")


@pytest.mark.factorio
def test_the_grid_equals_the_game_on_a_window_with_water_and_natural_trees(wild):
    wild.reset()
    inst = wild.instances[0]
    inst.lua("local s = game.surfaces.nauvis; s.request_to_generate_chunks({0, 0}, 7); s.force_generate_chunk_requests()")
    found = None
    for cy in range(-192, 192, 48):
        for cx in range(-192, 192, 48):
            got = survey(inst, cx, cy)
            w = sum(r.count("1") for r in got["water"])
            if w >= 40 and len(got["trees"]) >= 40:
                found = (cx, cy, got, w)
                break
        if found:
            break
    assert found, "the survey found no 48 x 48 window with 40 water tiles and 40 natural trees on this map"
    cx, cy, got, w = found
    print(f"grid test window: x0 {cx}, y0 {cy}, 48 x 48 on the map of seed {SEED + 2} (water 3.0, trees 3.0, starting_area 0.3): {w} water tiles, {len(got['trees'])} natural trees")
    g = read_world(inst, cx, cy, 48, 48)
    for j in range(48):
        for i in range(48):
            assert (got["water"][j][i] == "1") == (g.terrain[j, i] == int(Terrain.WATER)), (i + cx, j + cy)
    tree_tiles = {tuple(t) for t in got["trees"]}
    grid_trees = {(i + cx, j + cy) for j in range(48) for i in range(48) if g.terrain[j, i] == int(Terrain.TREE)}
    assert grid_trees <= tree_tiles, (cx, cy)
    assert all(g.terrain[t[1] - cy, t[0] - cx] != int(Terrain.FREE) for t in tree_tiles - grid_trees if 0 <= t[0] - cx < 48 and 0 <= t[1] - cy < 48), (cx, cy)  # a tree the grid lost is under another class
    assert len(grid_trees) >= 20 and w >= 40, (cx, cy, len(grid_trees), w)   # the window is not vacuous: its place is in the message above


@pytest.mark.factorio
def test_a_planned_job_is_really_walked_mined_and_placed_and_nothing_is_lost(game):
    be = game
    inst = be.instances[0]
    prep = inst.call("macro_builder_prepare", kind=KIND, items=[])
    teleport_char(inst, prep["hint"][0] + 26, prep["hint"][1])      # the character stands 26 tiles from the site: a walk of more than 5 tiles is needed
    p0 = char_pos(inst)
    s0, e0 = parts(be)
    be.do(0, "build", KIND)
    log = be._builder.log[-1]
    assert log["ok"] and not log.get("error"), log
    assert be.info(0)["job"] and float(be.raw().builder_busy[0]) > 0
    rec = until_job_ends(be)
    p1 = char_pos(inst)
    assert rec["executor"] == "e3" and rec["status"] == "connected", rec
    assert rec["skill_hash"] == "solver:e3" and "displaced" not in str(rec.get("fail_reason"))
    planned_walk = rec["planned"]["walk_tiles"]
    walked = sum(norm(s)[5] or 0 for s in rec["steplog"] if norm(s)[1] == "walk")
    assert planned_walk > 5 and 0.5 * planned_walk <= walked <= 2.0 * planned_walk + 3, (planned_walk, walked)   # the character moved about as far as planned
    assert rec["walk_ticks"] > 0 and rec["actual"].get("walk", 0) > 0
    assert math.dist(p0, p1) > 3.0, (p0, p1)                         # and it is somewhere else afterwards
    assert rec["placements"] >= 5 and rec["actual"].get("place", 0) == 30 * rec["counts"]["place"]
    s1, e1 = parts(be)
    for n in PARTS:                                                  # every part that left the stock stands on the map
        assert s0[n] - s1[n] == e1[n] - e0[n], (n, s0, s1, e0, e1)
    assert e1["stone-furnace"] == e0["stone-furnace"] + 1


@pytest.mark.factorio
@pytest.mark.parametrize("ticks", [0, 30, 60])
def test_the_placement_charge_is_a_parameter(game, ticks):
    be = game
    b = be._builder
    old = (b.params, b.params_avoid)
    b.params, b.params_avoid = replace(b.params, place_ticks=ticks), replace(b.params_avoid, place_ticks=ticks)
    try:
        be.do(0, "build", KIND)
        rec = until_job_ends(be)
    finally:
        b.params, b.params_avoid = old
    assert rec["executor"] == "e3" and rec["status"] == "connected", rec
    n = rec["counts"]["place"]
    assert n >= 5 and rec["actual"].get("place", 0) == ticks * n and rec["planned"]["phases"].get("place", 0) == ticks * n, (ticks, n, rec["actual"], rec["planned"])


@pytest.mark.factorio
def test_a_second_job_in_the_same_game_and_a_rebuild_after_a_loss(game):
    be = game
    inst = be.instances[0]
    be.do(0, "build", KIND)
    first = until_job_ends(be)
    assert first["executor"] == "e3" and first["status"] == "connected", first
    be.cheat(0, items=CELL_ITEMS)
    be.do(0, "build", KIND)
    second = until_job_ends(be, seen=1)
    assert second["executor"] == "e3" and second["status"] == "connected" and second["job"] != first["job"], second
    n0 = int(inst.lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'})"))
    inst.lua("game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'}[1].destroy{raise_destroy = true}")  # a cell lost
    be.cheat(0, items=CELL_ITEMS)
    be.do(0, "build", KIND)
    third = until_job_ends(be, seen=2)
    n1 = int(inst.lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'})"))
    assert third["executor"] == "e3" and third["status"] == "connected", third
    assert n1 == n0, (n0, n1)  # one furnace lost, one built: the factory is as large as before


@pytest.mark.factorio
def test_a_placement_the_game_refuses_ends_the_job_with_its_reason(game):
    be = game
    orig = be._builder.prepare

    def prepare_then_block(i, kind):
        rec = orig(i, kind)
        plan = be._builder.last_plan
        place = [s for s in plan["steps"] if s["k"] == "place" and s["role"] == "chest-out"][0]
        i.lua(f'game.surfaces.nauvis.create_entity{{name = "wooden-chest", position = {{{place["x"]}, {place["y"]}}}, force = "player"}}')
        return rec
    be._builder.prepare = prepare_then_block
    try:
        be.do(0, "build", KIND)
        rec = until_job_ends(be)
    finally:
        be._builder.prepare = orig
    assert rec["status"] == "failed" and "refuses" in str(rec["fail_reason"]), rec
    assert rec["executor"] == "e3"


@pytest.mark.factorio
def test_a_site_that_cannot_be_walked_to_is_refused_by_the_plan_and_built_flat(game):
    be = game
    inst = be.instances[0]
    prep = inst.call("macro_builder_prepare", kind=KIND, items=[])
    # the character stands 40 tiles from the site, walled in by water (a ring two tiles thick, no entity is removed for it): no walk reaches the site
    hx, hy = int(prep["hint"][0]) + 40, int(prep["hint"][1])
    teleport_char(inst, hx, hy)
    prep = inst.call("macro_builder_prepare", kind=KIND, items=[])
    hx, hy = int(prep["char"][0] // 1), int(prep["char"][1] // 1)
    tiles = ",".join(f'{{name = "water", position = {{{x}, {y}}}}}' for x in range(hx - 6, hx + 7) for y in range(hy - 6, hy + 7)
                     if 4 <= max(abs(x - hx), abs(y - hy)) <= 5)
    inst.lua(f"game.surfaces.nauvis.set_tiles({{{tiles}}}, true, false)")
    flat0 = inst.call("macro_jobs", since=0)["flat"]
    be.do(0, "build", KIND)
    log = be._builder.log[-1]
    assert not log["ok"] and log["why"] and not log.get("error"), log        # a refusal of the plan (no way), not a planning error
    after = inst.call("macro_jobs", since=0)
    assert after["flat"] == flat0 + 1                                       # the BUILD was the declared flat build, counted
    why = after["flat_why"]
    assert isinstance(why, dict) and sum(why.values()) == 1 and not any(k.startswith("planning error") for k in why), why
    assert not be.job_records[0] or be.job_records[0][-1].get("executor") != "e3"
