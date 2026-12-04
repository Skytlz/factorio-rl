"""Game tests of the real builder (slice E3; docs/EXECUTOR.md section 15).  Instance ids 94, 95 and 96, which the game lock (``.factorio_game.lock`` beside the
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


@pytest.fixture(scope="module")
def forest(spec):
    """Seed 100 with trees 3.0, water 1.0 and a small starting area: a window of natural trees 25 to 45 tiles east of the spawn (found by a survey: a dry 20 x 20 square
    at x 25, y 15 with 39 natural trees; the starting area itself holds none within 35 tiles whatever the seed)."""
    be = RealBackend(spec, 1, instance_ids=[96], seed=100,
                     cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(), map_gen={"water": 1.0, "trees": 3.0, "starting_area": 0.25}))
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
local boxes = {{}}
for _, e in pairs(s.find_entities_filtered{{area = {{{{{x0}, {y0}}}, {{{x0 + n}, {y0 + n}}}}}, type = "tree"}}) do
  trees[#trees + 1] = {{math.floor(e.position.x), math.floor(e.position.y)}}
  local bb = e.bounding_box   -- the game's own box: every tile its open interior overlaps
  for ty = math.floor(bb.left_top.y), math.ceil(bb.right_bottom.y) - 1 do
    for tx = math.floor(bb.left_top.x), math.ceil(bb.right_bottom.x) - 1 do boxes[#boxes + 1] = {{tx, ty}} end
  end
end
return {{water = water, trees = trees, boxes = boxes}}""")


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
    tree_tiles = {tuple(t) for t in got["boxes"]}        # every tile the box of a natural tree overlaps (trees as boxes, issue 21 T7), by the game's own bounding boxes
    grid_trees = {(i + cx, j + cy) for j in range(48) for i in range(48) if g.terrain[j, i] == int(Terrain.TREE)}
    assert grid_trees <= tree_tiles, (cx, cy)
    assert all(g.terrain[t[1] - cy, t[0] - cx] != int(Terrain.FREE) for t in tree_tiles - grid_trees if 0 <= t[0] - cx < 48 and 0 <= t[1] - cy < 48), (cx, cy)  # a tile the grid lost is under another class
    assert len(g.trees) == len(got["trees"])                   # one table row per natural tree, at its true position (the survey counts the same area)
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
    assert sum(rec["actual"].values()) == rec["builder_ticks"], (rec["actual"], rec["builder_ticks"])   # issue 44 E3: every tick of the job lies in one phase
    s1, e1 = parts(be)
    for n in PARTS:                                                  # every part that left the stock stands on the map
        assert s0[n] - s1[n] == e1[n] - e0[n], (n, s0, s1, e0, e1)
    assert e1["stone-furnace"] == e0["stone-furnace"] + 1


@pytest.mark.factorio
@pytest.mark.parametrize("ticks", [0, 30, 60])
def test_the_placement_charge_is_a_parameter(game, ticks):
    be = game
    b = be._builder
    old = b.params
    b.params = replace(b.params, place_ticks=ticks)
    try:
        be.do(0, "build", KIND)
        rec = until_job_ends(be)
    finally:
        b.params = old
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

    def prepare_then_block(i, kind, env=0):
        rec = orig(i, kind, env)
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


@pytest.mark.factorio
def test_every_flat_build_of_a_job_kind_has_a_reason_that_sums_to_the_flat_count(backend):
    """A BUILD that cannot run as a job (no power, a bill that is not in stock) is the flat build; the reason is counted like the reasons of a refused plan."""
    be = backend
    be.reset()
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400, "small-electric-pole": 10, "coal": 50})
    be.cheat(0, techs=POWER_TECHS)
    be.do(0, "build", KIND)  # no steam engine stands: the flat build
    st = be.instances[0].call("macro_jobs", since=0)
    assert st["flat"] == 1 and sum(st["flat_why"].values()) == 1 and "power" in " ".join(st["flat_why"]), st
    be.cheat(0, items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 30, "coal": 400})
    for kind in ("offshore-pump", "boiler", "steam-engine"):
        be.do(0, "build", kind)
    be.cheat(0, items={"stone-furnace": 1})
    be.do(0, "build", KIND)  # power stands and the bill is in stock: a job
    first = until_job_ends(be)
    assert first["status"] in ("connected", "partial")
    st = be.instances[0].call("macro_jobs", since=0)
    assert st["flat"] == sum(st["flat_why"].values()) == 1, st
    be.cheat(0, items={"stone-furnace": 1})
    be.instances[0].lua("for _, c in pairs(game.surfaces.nauvis.find_entities_filtered{name = 'character'}) do c.get_main_inventory().remove{name = 'inserter', count = 1000} end")
    be.do(0, "build", KIND)  # no inserters in stock any more: flat again, another reason
    st = be.instances[0].call("macro_jobs", since=0)
    assert st["flat"] == 2 and sum(st["flat_why"].values()) == 2 and len(st["flat_why"]) == 2, st


@pytest.mark.factorio
def test_a_tree_planted_in_the_path_after_the_plan_stops_the_character_and_is_mined(game):
    """Mutation guard of the movement test: a stand-in that moves the character by script (a teleport every few ticks) would pass the planned-job test.  A tree
    planted on the middle of the walk after the plan was sent stops a real character: the walk stalls, the job mines the tree (`unstuck`), and the job still ends
    connected with the stall and the mining charged as clearing, which the plan had none of."""
    be = game
    inst = be.instances[0]
    prep = inst.call("macro_builder_prepare", kind=KIND, items=[])
    teleport_char(inst, prep["hint"][0] + 26, prep["hint"][1])
    real_prepare = be._builder.prepare
    planted = {}

    def prepare(i, kind, env=0):
        out = real_prepare(i, kind, env)
        walk = next(s for s in be._builder.last_plan["steps"] if s["k"] == "walk" and not s.get("home") and len(s["via"]) >= 2)
        (ax, ay), (bx, by) = walk["via"][0], walk["via"][1]
        px, py = (ax + bx) / 2, (ay + by) / 2
        planted["at"] = (px, py)
        planted["ok"] = inst.lua(f"rcon.print(tostring(game.surfaces.nauvis.create_entity{{name = 'tree-01', position = {{{px}, {py}}}}} ~= nil))").strip()
        return out

    be._builder.prepare = prepare
    try:
        be.do(0, "build", KIND)
    finally:
        be._builder.prepare = real_prepare
    assert planted.get("ok") == "true", planted
    rec = until_job_ends(be)
    px, py = planted["at"]
    left = int(inst.lua(f"rcon.print(game.surfaces.nauvis.count_entities_filtered{{type = 'tree', area = {{{{{px} - 0.6, {py} - 0.6}}, {{{px} + 0.6, {py} + 0.6}}}}}})"))
    assert rec["executor"] == "e3" and rec["status"] == "connected", rec
    assert (rec.get("unstuck", 0) + rec.get("reactive", 0)) >= 1 and left == 0, (rec.get("unstuck"), rec.get("reactive"), left, rec.get("unstuck_log"))
    assert rec["actual"].get("clear", 0) >= 66, rec["actual"]
    assert sum(rec["actual"].values()) == rec["builder_ticks"], (rec["actual"], rec["builder_ticks"])   # issue 44 E3: every tick of the job lies in one phase, the stalled walk too


@pytest.mark.factorio
def test_jobs_started_in_a_natural_forest_walk_round_the_trees_and_never_stick(forest):
    """Trees as obstacles (issue 21, T7) on natural trees: boxes at positions that are not tile-aligned.  Five jobs, each starting with the character put in a window of natural
    trees (seed 100, map_gen water 1.0, trees 3.0, starting_area 0.25, the point (35, 25)); the cell is at the spawn, so every first walk crosses the forest.  Every job connects,
    the grid has hundreds of tree tiles, the character walks about as far as planned, and nothing is mined in the way that the plan did not know (no unstick, no reactive)."""
    be = forest
    be.reset()
    be._builder.log.clear()
    be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
    for kind in ("offshore-pump", "boiler", "steam-engine"):
        be.do(0, "build", kind)
    inst = be.instances[0]
    for j in range(5):
        be.cheat(0, items=CELL_ITEMS)
        teleport_char(inst, 35, 25)
        seen = len(be.job_records[0])
        be.do(0, "build", KIND)
        log = be._builder.log[-1]
        assert log["ok"] and not log.get("error"), log
        assert log["tiles"].get("TREE", 0) >= 200, log["tiles"]                      # natural trees are in the grid
        rec = until_job_ends(be, seen)
        assert rec["executor"] == "e3" and rec["status"] == "connected", rec
        assert not rec.get("unstuck") and not rec.get("reactive") and not rec.get("adjust_steps"), (j, rec.get("unstuck_log"), rec.get("reactive"))
        planned = rec["planned"]["walk_tiles"]
        walked = sum(norm(s)[5] or 0 for s in rec["steplog"] if norm(s)[1] == "walk")
        assert planned > 20 and 0.8 * planned <= walked <= 1.2 * planned + 2, (j, planned, walked)
        assert log["tree_walk"] == "boxes"


# ------------------------------------------------------------------------------------------------------------------------------ issue 44
def advance(be, n):
    """Run the game ``n`` ticks (a ``wait`` of its own length) and read the world as a step does (the skill drives the jobs)."""
    inst = be.instances[0]
    req = {"v": "wait", "arg": None, "ticks": int(n)}
    if inst.idle_speed:
        req["speed"] = inst.game_speed
    inst.call("macro_step", **req)
    be._obs[0] = be._read_obs(0, int(n))


def current_step(be):
    job = be.info(0)["job"]
    return {"job": bool(job), "phase": job and job["phase"], "k": bool(job and job["step"]) and job["step"]["k"], "age": job["step"]["age"] if job and job["step"] else -1}


def run_until_step(be, kind, min_age=0, max_age=1000, limit=400):
    """Advance two ticks at a time until the builder's current step is a ``kind`` step of at least ``min_age`` ticks (and less than ``max_age``)."""
    for _ in range(limit):
        st = current_step(be)
        if st["k"] == kind and min_age <= st["age"] < max_age:
            return st
        if not st["job"] or st["phase"] != "exec":
            break
        advance(be, 2)
    raise AssertionError(f"no {kind} step was running in the job: {current_step(be)}")


def teleport_by(inst, dx, dy):
    inst.lua("local s = game.surfaces.nauvis; local c = s.find_entities_filtered{name = 'character'}[1]; "
             f"c.teleport(s.find_non_colliding_position('character', {{c.position.x + {dx}, c.position.y + {dy}}}, 20, 0.5))")


def tuned(be, lua):
    """The shared backend with the mod tolerances ``lua`` in force from the next reset on (macro_reset takes the executor cfg again), set up as ``game`` is."""
    saved = be._executor_cfg
    be._executor_cfg = {**saved, "builder": {**saved["builder"], **lua}}
    be.reset()
    be.rejected_actions[0] = be.blocked_actions[0] = be.busy_refusals[0] = 0
    be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
    for kind in ("offshore-pump", "boiler", "steam-engine"):
        be.do(0, "build", kind)
    be.cheat(0, items=CELL_ITEMS)
    return saved


@pytest.fixture()
def no_displacement_check(backend):
    saved = tuned(backend, {"displaced": 1e9})
    yield backend
    backend._executor_cfg = saved


@pytest.fixture()
def faulty(backend):
    saved = tuned(backend, {"fault_tick": 40, "stall_ticks": "x"})   # a tolerance that is not a number is a real Lua error at the first walking tick; the hook raises one at tick 40 otherwise
    yield backend
    backend._executor_cfg = saved


@pytest.mark.factorio
def test_a_flat_build_of_another_kind_is_refused_while_a_job_walks_the_character(game):
    """Issue 44 E1: every flat BUILD prepares its site and teleports the character off it; during a builder job nothing else may move the character.  A lab asked for
    while the job runs is refused with a counted reason (busy), nothing is built, the job connects, and the same BUILD is made once the builder is free."""
    be = game
    inst = be.instances[0]
    be.cheat(0, techs=["automation"], items={"lab": 2})
    be.do(0, "build", KIND)
    assert current_step(be)["phase"] == "exec"
    busy0 = be.busy_refusals[0]
    be.do(0, "build", "lab")
    assert (be.last_refused[0] or "").startswith("blocked: builder_busy"), be.last_refused[0]
    assert be.busy_refusals[0] == busy0 + 1
    assert int(inst.lua("rcon.print(game.surfaces.nauvis.count_entities_filtered{name = 'lab', force = 'player'})")) == 0
    rec = until_job_ends(be)
    assert rec["status"] == "connected" and not rec.get("unstuck"), rec
    be.do(0, "build", "lab")
    assert be.last_refused[0] is None
    assert int(inst.lua("rcon.print(game.surfaces.nauvis.count_entities_filtered{name = 'lab', force = 'player'})")) == 1


@pytest.mark.factorio
def test_a_displacement_of_the_character_in_the_placing_phase_ends_the_job(game):
    """Issue 44 E1: the displacement check ran only while walking; a character moved by other code during a placing went on placing from wherever it stood.
    Moved 12 tiles in the middle of a placing, the job ends failed with the displacement as its reason."""
    be = game
    inst = be.instances[0]
    seen = len(be.job_records[0])
    be.do(0, "build", KIND)
    run_until_step(be, "place", min_age=3, max_age=25)
    teleport_by(inst, 12, 0)
    rec = until_job_ends(be, seen)
    assert rec["status"] == "failed" and "displaced" in str(rec.get("fail_reason")), (rec["status"], rec.get("fail_reason"))


@pytest.mark.factorio
def test_a_placement_asks_for_the_reach_again_at_the_moment_it_places(no_displacement_check):
    """Issue 44 E1: create_entity ignores the reach, and a place step checked it only when it began.  With the displacement check switched off (a test setting), a
    character that is 14 tiles away when the placing time is up does not place: the job fails with the reach as its reason."""
    be = no_displacement_check
    inst = be.instances[0]
    seen = len(be.job_records[0])
    be.do(0, "build", KIND)
    run_until_step(be, "place", min_age=3, max_age=25)
    teleport_by(inst, 14, 0)
    rec = until_job_ends(be, seen)
    assert rec["status"] == "failed" and "reach at the moment of placing" in str(rec.get("fail_reason")), (rec["status"], rec.get("fail_reason"))


@pytest.mark.factorio
def test_a_lua_error_in_the_builder_ends_the_job_with_its_text_and_the_server_goes_on(faulty):
    """Issue 44 E4: on_tick runs outside the bridge's xpcall, so a Lua error there stopped the server.  An error injected 40 ticks into a job ends the job failed with
    the error text; the server answers and the game goes on."""
    be = faulty
    inst = be.instances[0]
    seen = len(be.job_records[0])
    be.do(0, "build", KIND)
    rec = until_job_ends(be, seen)
    assert rec["status"] == "failed" and "lua error in the builder" in str(rec.get("fail_reason")), rec.get("fail_reason")
    assert be.info(0)["tick"] > 0
    assert be.info(0)["job"] is False        # the job is over, the daemon still answers


@pytest.mark.factorio
def test_the_wells_of_oil_are_read_with_the_map(backend):
    backend.reset()
    inst = backend.instances[0]
    inst.lua("local s = game.surfaces.nauvis; s.create_entity{name = 'crude-oil', position = {40.5, 31.5}, amount = 300000}")
    grid = read_world(inst, 20, 10, 40, 40)
    assert (40 - 20, 31 - 10) in grid.wells, grid.wells


@pytest.mark.factorio
def test_the_log_of_the_builder_starts_empty_in_a_new_episode(game):
    be = game
    be.do(0, "build", KIND)
    assert be._builder.logs[0]
    be.reset()
    assert be._builder.logs[0] == [] and be._builder.summary(0)["prepared"] == 0


@pytest.mark.factorio
def test_the_executors_effective_min_wells_is_reported(backend):
    """Issue 44 E6: play.py puts this value in the trace meta (``min_wells``); the mod's default is 8 whether or not a script has the option."""
    assert backend.info(0)["min_wells"] == 8
