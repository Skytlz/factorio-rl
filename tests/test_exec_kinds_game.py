"""The real builder beyond the iron cell (slice real-builder-kinds, docs/EXECUTOR.md 15.9): every furnace cell kind that is a job kind today, a rock on the site and
on the route, a cliff on the route.  Game tests: hold the game lock (``.factorio_game.lock`` beside the repository), instance 94; ``pytest tests/test_exec_kinds_game.py
-m factorio -k <name>`` (one game per hold).

Abstraction: the real builder with ``MacroSpec(logistics="inserters")`` (virtual logistics: the stockpile, the depot daemon that fills the cell's input chest and
empties its output chest, fuel), the power plant by BUILD, one cell bill and the recipe's ingredients put into the stock before every job; forests planted by
``scripts/measure_jobs.py``.  A machine WORKS when it finished a craft or holds output after the last job."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.factorio

_P = Path(__file__).resolve().parents[1] / "scripts" / "measure_jobs.py"
KINDS = ["stone-furnace:iron-plate", "stone-furnace:copper-plate", "stone-furnace:steel-plate", "stone-furnace:stone-brick"]


def _mj():
    spec = importlib.util.spec_from_file_location("measure_jobs", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean(lines: list, kind: str) -> None:
    assert lines
    for ln in lines:
        r = ln["record"] or {}
        where = (kind, ln["seed"], ln["density"], ln["job"])
        assert ln["plan"].get("ok") is True, (where, ln["plan"].get("why"))          # no flat fallback, no plan refused by validate_plan
        # "partial" with this reason is the job record's 20 s measuring window being shorter than a slow recipe's first craft (steel: 16 s, plus the delivery of
        # the ingredients), not a failure of the walk: the furnace is asserted to WORK below, after a longer settle
        window = r.get("status") == "partial" and r.get("fail_reason") == "the furnace made nothing in the measured window"
        assert (r.get("status") == "connected" or window) and r.get("executor") == "e3", (where, r.get("status"), r.get("fail_reason"))
        assert not r.get("unstuck") and not r.get("reactive") and not r.get("adjust_steps") and not r.get("side_steps"), where
        assert sum(r["actual"].values()) == r["builder_ticks"], where
    fur = lines[-1]["furnaces"]
    assert fur and all(f[2] > 0 or f[3] > 0 for f in fur), ("a machine does not work", kind, fur)   # every cell standing crafted or holds output


@pytest.mark.parametrize("kind", KINDS)
def test_furnace_cell_kind_on_the_natural_map(kind):
    _clean(_mj().run(seed=1234, jobs=4, density=0.0, instance=94, kind=kind), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_furnace_cell_kind_in_a_forest(kind):
    _clean(_mj().run(seed=5, jobs=4, density=0.40, instance=94, kind=kind), kind)


def _backend(seed, **kw):
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec

    spec = MacroSpec(logistics="inserters")
    return spec, RealBackend(spec, 1, instance_ids=[94], seed=seed, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(), **kw))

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


def test_a_rock_on_the_site_and_on_the_route():
    """A rock whose box lies on the cell's site and one on the character's way to it: the plan mines them (the planner's rocks), the job connects, the rocks are gone
    from the site, nothing is mined reactively."""
    mj = _mj()
    spec, be = _backend(1234)
    try:
        be.reset()
        be.cheat(0, techs=mj.POWER_TECHS, items=mj.POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        rock = min((n for n, v in spec.gd.clearables.items() if v["kind"] == "rock"), key=lambda n: spec.gd.clearables[n]["mining_time"])   # the quickest rock of the game data
        be.cheat(0, items=mj.cell_items(spec, mj.KIND))
        (x0, y0, x1, y1), (cx, cy), (sx, sy) = _away(inst, mj.KIND)
        spots = [(sx, sy), (cx + (sx - cx) * 0.5, cy + (sy - cy) * 0.5)]
        made = []
        for x, y in spots:
            ok = int(inst.lua(f"local s = game.surfaces[1]; local e = s.create_entity{{name = '{rock}', position = {{{x}, {y}}}}}; rcon.print(e and 1 or 0)") or 0)
            made.append((x, y, ok))
        assert made[0][2], ("the rock could not be created on the site", made)
        assert made[1][2], ("the rock could not be created on the route", made)
        seen = len(be.job_records[0])
        be.do(0, "build", mj.KIND)
        for _ in range(150):
            if len(be.job_records[0]) > seen:
                break
            be.do(0, "wait_long")
        rec = be.job_records[0][-1]
        log = be._builder.log[-1]
        assert log.get("ok") is True, log.get("why")
        assert rec["status"] == "connected" and not rec.get("unstuck") and not rec.get("reactive"), (rec["status"], rec.get("fail_reason"), rec.get("unstuck"), rec.get("reactive"))
        assert rec["clearing"]["rocks"] >= 1, rec["clearing"]
        sx0, sy0 = spots[0]
        left = int(inst.lua(f"rcon.print(game.surfaces[1].count_entities_filtered{{name = '{rock}', position = {{{sx0}, {sy0}}}, radius = 1.5}})") or 0)
        assert left == 0, "the rock on the site still stands"
        rx, ry = spots[1]
        on_route = int(inst.lua(f"rcon.print(game.surfaces[1].count_entities_filtered{{name = '{rock}', position = {{{rx}, {ry}}}, radius = 1.5}})") or 0)
        assert on_route == 1, "the rock on the route was walked around (still stands), not mined"
        assert rec["clearing"]["rocks"] == 1, rec["clearing"]      # only the rock on the site was mined
        assert rec["planned"]["phases"].get("walk", 0) > 100, "the way to the site was a real walk"
    finally:
        be.close()


def test_clearing_is_planned_at_the_forces_real_mining_speed():
    """steel-axe (a technology; in a normal game it researches itself by trigger after 50 steel plates) raises ``LuaForce.manual_mining_speed_modifier``: the mod
    reports it in every prepare and the planner charges mining at base * (1 + it).  Researched through the game (the cheat finishes the technology, its effect is the
    game's), planned and actual clearing ticks of a forest row agree within 3 % (before: 5468 planned against 4714 actual ticks per job)."""
    kind = "stone-furnace:steel-plate"
    lines = _mj().run(seed=5, jobs=4, density=0.40, instance=94, kind=kind, extra_techs=("steel-axe",))
    _clean(lines, kind)
    assert all(ln["plan"].get("mine_mod", 0) > 0 for ln in lines), [ln["plan"].get("mine_mod") for ln in lines]
    planned = sum(ln["record"]["planned"]["phases"].get("clear", 0) for ln in lines)
    actual = sum(ln["record"]["actual"].get("clear", 0) for ln in lines)
    print("STEEL-AXE clear ticks planned", planned, "actual", actual, "mine_mod", lines[0]["plan"]["mine_mod"], "totals",
          sum(ln["record"]["planned"]["ticks"] for ln in lines), sum(ln["record"]["builder_ticks"] for ln in lines))
    assert planned > 0 and abs(planned - actual) <= 0.03 * actual, (planned, actual)
