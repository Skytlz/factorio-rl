"""A cliff on the route of the real builder (slice real-builder-kinds, docs/EXECUTOR.md 15.9).  Game test: hold the game lock, instance 94;
``pytest tests/test_exec_cliffs_game.py -m factorio``.

What the code does with cliffs today (read from the code, then shown by this test): ``macro_world`` reads a cliff as ``Terrain.CLIFF`` (blocked for walking), the cell
planner keeps cells off it, and ``exec_builder`` never gives a job ``capsule_tiles`` and maps the plan's ``throw`` step to a ``wait`` of the mod: a capsule is never
thrown by the real builder.  So a cliff that cuts the route is walked around, or the plan is refused with the planner's reason (``Unreachable``) and the BUILD is the
flat build; the job never hangs and never walks through the cliff.  The test builds a cliff wall across the way, with ``cliffs`` on in the map generation and no capsule
in the stock, and checks exactly that."""
from __future__ import annotations

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.exec_builder import BuilderConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 60, "coal": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400}

def _away(inst, kind, dx=30.0):
    """Put the character ``dx`` tiles east of the planner's site and return (hint, char, site centre): the way to the site is then a real walk."""
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    assert h.get("ok"), h
    x0, y0, x1, y1 = h["hint"]
    sx, sy = (x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0
    inst.lua("local s = game.surfaces[1]; local c = s.find_entities_filtered{name = 'character'}[1]; "
             "c.teleport(s.find_non_colliding_position('character', {%f, %f}, 20, 0.5))" % (sx + dx, sy))
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    assert h.get("ok"), h
    return h["hint"], h["char"], (sx, sy)


def test_a_cliff_wall_across_the_route_is_refused_and_built_flat_never_hung():
    spec = MacroSpec(logistics="inserters")
    be = RealBackend(spec, 1, instance_ids=[94], seed=1234,
                     cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(), map_gen={"cliffs": True}))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        be.cheat(0, items=CELL_ITEMS)
        (x0, y0, x1, y1), (cx, cy), (sx, sy) = _away(inst, KIND)
        mx, my = (cx + sx) / 2.0, (cy + sy) / 2.0
        n = max(((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5, 1e-6)
        px, py = -(sy - cy) / n, (sx - cx) / n               # perpendicular to the route
        made = 0
        for k in range(-8, 9):                                # a wall of 17 cliff pieces 4 tiles apart: 64 tiles across the way
            x, y = mx + px * 4.0 * k, my + py * 4.0 * k
            made += int(inst.lua("local s = game.surfaces[1]; local e = s.create_entity{name = 'cliff', position = {%f, %f}, cliff_orientation = 'north-to-south'}; "
                                 "rcon.print(e and 1 or 0)" % (x, y)) or 0)
        assert made >= 8, "the cliff wall could not be built"
        seen = len(be.job_records[0])
        flat0 = inst.call("macro_jobs", since=0)["flat"]
        be.do(0, "build", KIND)
        log = be._builder.log[-1]
        print("CLIFF made", made, "plan ok", log.get("ok"), "why", log.get("why"), "tiles", log.get("tiles"))
        # the branch this wall takes (docs/EXECUTOR.md 15.9): no way round exists, so the planner refuses (Unreachable), the BUILD is the declared flat build
        # with that reason, and no walking job starts (nothing hangs)
        assert log.get("ok") is False and str(log.get("why", "")).startswith("Unreachable"), (log.get("ok"), log.get("why"))
        assert inst.call("macro_jobs", since=0)["flat"] == flat0 + 1, "the BUILD was not counted as the flat build"
        assert be.job_stats[0].get("flat_why") is not None
        for _ in range(5):
            be.do(0, "wait_long")
        assert len(be.job_records[0]) == seen, "a walking job started in spite of the refusal"
    finally:
        be.close()
