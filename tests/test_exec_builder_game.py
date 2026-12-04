"""Game tests of the real builder (slice E3; docs/EXECUTOR.md section 15).  Instance id 94, which the game lock (``.factorio_game.lock`` beside the
repository) must be held for: every test is marked ``factorio`` and is left out of ``-m "not factorio"``.

The map is read and compared with the game's own answers, a furnace cell is planned on it and built by walking, mining and placing, a placement the
game refuses ends the job with its reason, and a site that cannot be walked to is refused by the plan and built flat (never by the R1 stand-in)."""
import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.exec_builder import BuilderConfig
from factorio_rl.exec_world import read_world
from factorio_rl.solvers.grid import Own, Terrain
from factorio_rl.spec import MacroSpec

SEED = 1234
KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 40, "coal": 400}
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]


@pytest.fixture(scope="module")
def spec():
    return MacroSpec(logistics="inserters")


@pytest.fixture(scope="module")
def backend(spec):
    be = RealBackend(spec, 1, instance_ids=[94], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig()))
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


@pytest.mark.factorio
def test_the_grid_equals_the_game(game):
    inst = game.instances[0]
    prep = inst.call("macro_builder_prepare", kind=KIND, items=[])
    assert prep["ok"], prep
    cx, cy = int(prep["char"][0]) - 24, int(prep["char"][1]) - 24
    g = read_world(inst, cx, cy, 48, 48)
    got = inst.lua(f"""
local s = game.surfaces[1]
local out = {{}}
for y = {cy}, {cy + 47} do
  local row = {{}}
  for x = {cx}, {cx + 47} do
    local t = s.get_tile(x, y)
    local w = t.name:find("water") and 1 or 0
    row[#row + 1] = w
  end
  out[#out + 1] = table.concat(row)
end
local trees = {{}}
for _, e in pairs(s.find_entities_filtered{{area = {{{{{cx}, {cy}}}, {{{cx + 48}, {cy + 48}}}}}, type = "tree"}}) do
  trees[#trees + 1] = math.floor(e.position.x) .. "," .. math.floor(e.position.y)
end
return {{water = out, trees = trees}}
""")
    water = got["water"]
    for j in range(48):
        for i in range(48):
            assert (water[j][i] == "1") == (g.terrain[j, i] == int(Terrain.WATER)), (i + cx, j + cy)
    tree_tiles = {tuple(map(int, s.split(","))) for s in got["trees"]}
    grid_trees = {(i + cx, j + cy) for j in range(48) for i in range(48) if g.terrain[j, i] == int(Terrain.TREE)}
    assert grid_trees <= tree_tiles and len(tree_tiles - grid_trees) <= max(2, len(tree_tiles) // 10), (len(grid_trees), len(tree_tiles))


@pytest.mark.factorio
def test_a_planned_job_is_walked_mined_and_placed_and_the_cell_works(game):
    be = game
    be.do(0, "build", KIND)
    log = be._builder.log[-1]
    assert log["ok"], log
    assert be.info(0)["job"] and float(be.raw().builder_busy[0]) > 0
    rec = until_job_ends(be)
    assert rec["executor"] == "e3" and rec["status"] in ("connected", "built"), rec
    assert rec["placements"] >= 5 and rec["planned"]["ticks"] > 0
    assert set(rec["actual"]) <= {"walk", "clear", "place", "other"} and rec["actual"].get("place", 0) >= 30 * rec["placements"] - 10
    assert rec["skill_hash"] == "oracle"  # scripted, not learned (trace.scripted_pieces); the record's own `executor` says who built it


@pytest.mark.factorio
def test_a_placement_the_game_refuses_ends_the_job_with_its_reason(game):
    be = game
    inst = be.instances[0]
    orig = be._builder.prepare

    def prepare_then_block(i, kind):
        rec = orig(i, kind)
        plan = be._builder.last_plan
        place = [s for s in plan["steps"] if s["k"] == "place" and s["role"] == "chest-out"][0]
        i.lua(f'game.surfaces[1].create_entity{{name = "wooden-chest", position = {{{place["x"]}, {place["y"]}}}, force = "player"}}')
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
    hx, hy = (prep["hint"][0] + prep["hint"][2]) // 2, (prep["hint"][1] + prep["hint"][3]) // 2
    tiles = ",".join(f'{{name = "water", position = {{{x}, {y}}}}}' for x in range(hx - 14, hx + 15) for y in range(hy - 14, hy + 15)
                     if 8 <= max(abs(x - hx), abs(y - hy)) <= 13)
    inst.lua(f"game.surfaces[1].set_tiles({{{tiles}}})")
    flat0 = be.job_stats[0]["flat"]
    be.do(0, "build", KIND)
    log = be._builder.log[-1]
    assert not log["ok"] and log["why"], log
    assert be.job_stats[0]["flat"] == flat0 + 1 or be.info(0)["machines"] >= 1
    assert not be.job_records[0] or be.job_records[0][-1].get("executor") != "e3"
