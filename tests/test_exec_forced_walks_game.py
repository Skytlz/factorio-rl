"""The three walks of ``macro_builder.lua`` that the planner's plans never need in a clean forest (side step, mine adjust, place adjust), forced in the game
(ninth review 9-E1; docs/EXECUTOR.md 15.10).  In the 360 jobs of the walks table and the 170 of the reviewer's forests the adjust and side-step counters are all 0, so
no job ran these walks; the tests here make the plan send the character where the walk is needed and check that the walk runs and the job connects.

Game tests: hold the game lock (``.factorio_game.lock`` beside the repository), instance 94; ``pytest tests/test_exec_forced_walks_game.py -m factorio -k <name>`` (one
game per hold).  Abstraction: the real builder, virtual logistics, the natural map of seed 1234 with the character put 30 tiles east of the site; the plan is the
planner's, validated, with ONE change made after validation (``_force``): where the walk before the first step of the kind ends.  That is the only thing that is not
the planner's; the mod gets the plan as it would a real one."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.factorio

_P = Path(__file__).resolve().parents[1] / "scripts" / "measure_jobs.py"
HW, CHEST_HW = 0.19921875, 0.34765625          # the character's and a chest's half boxes (the game's, on the 1/256 lattice)


def _mj():
    spec = importlib.util.spec_from_file_location("measure_jobs", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _backend(seed=1234):
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    from factorio_rl.exec_builder import BuilderConfig
    from factorio_rl.spec import MacroSpec

    spec = MacroSpec(logistics="inserters")
    return spec, RealBackend(spec, 1, instance_ids=[94], seed=seed, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig()))


def _away(inst, kind, dx=30.0):
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    assert h.get("ok"), h
    x0, y0, x1, y1 = h["hint"]
    sx, sy = (x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0
    inst.lua("local s = game.surfaces[1]; local c = s.find_entities_filtered{name = 'character'}[1]; "
             "c.teleport(s.find_non_colliding_position('character', {%f, %f}, 20, 0.5))" % (sx + dx, sy))
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    assert h.get("ok"), h
    return h, (sx, sy)


def _job(force):
    """One furnace-cell job in which ``force(steps, reach)`` changes the plan the mod receives; -> (job record, builder log entry, the steps, the game instance)."""
    mj = _mj()
    spec, be = _backend()
    try:
        be.reset()
        be.cheat(0, techs=mj.POWER_TECHS, items=mj.POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        be.cheat(0, items=mj.cell_items(spec, mj.KIND))
        h, (sx, sy) = _away(inst, mj.KIND)
        b = be._builder
        orig = b._plan

        def patched(inst_, kind, prep):
            rec = orig(inst_, kind, prep)
            if rec.get("ok"):
                force(rec["lua_plan"]["steps"], float(prep["reach"]), (sx, sy), inst_)
            return rec

        b._plan = patched
        seen = len(be.job_records[0])
        be.do(0, "build", mj.KIND)
        for _ in range(150):
            if len(be.job_records[0]) > seen:
                break
            be.do(0, "wait_long")
        assert len(be.job_records[0]) > seen, f"the job did not end: {b.log[-1].get('ok')} {b.log[-1].get('why')}"
        steps = b.last_plan["steps"] if isinstance(getattr(b, "last_plan", None), dict) and "steps" in b.last_plan else None
        return be.job_records[0][-1], b.log[-1], steps, inst
    finally:
        be.close()


def _walk_before(steps, kind):
    """The index of the walk before the first step of ``kind``, and of that step."""
    i = next(n for n, s in enumerate(steps) if s["k"] == kind)
    j = max(n for n in range(i) if steps[n]["k"] == "walk" and not steps[n].get("home"))
    return j, i


def test_in_box_is_inclusive_a_touch_is_inside():
    """9-E1 (a): the game refuses a placement whose box only TOUCHES the character's box (a chest at centre distance 0.546875: no, 0.55078125: yes), so a point on the
    edge of the enlarged box is inside it.  Read-only hook: the point chosen out of a chest's box is never on that edge."""
    mj = _mj()
    spec, be = _backend()
    try:
        be.reset()
        inst = be.instances[0]
        cx, cy = (float(v) for v in inst.lua("local c = game.surfaces[1].find_entities_filtered{name = 'character'}[1]; rcon.print(c.position.x .. ',' .. c.position.y)").split(","))
        places = [{"name": "wooden-chest", "x": cx + 0.3, "y": cy, "d": 0}]
        edge = cx + 0.3 + CHEST_HW + HW
        r = inst.call("macro_builder_clear_point", pos=[cx, cy], places=places, cands=[[edge, cy]])
        assert r["to"] is False, ("a point on the edge of the enlarged box (touching) was called clear", r)
        r = inst.call("macro_builder_clear_point", pos=[cx, cy], places=places, cands=[[edge + 1.0 / 128.0, cy]])
        assert r["to"], ("a point one lattice step beyond the edge is clear", r)
        # the stop point is checked against EVERY box of the job's placements still to come, also the ones the character started inside (those are only crossed on the
        # way out): a second chest whose box holds the character too, a candidate that lies in that second box and outside the first
        places2 = places + [{"name": "wooden-chest", "x": cx - 0.6, "y": cy, "d": 0}]
        in_second = cx - 0.6 - CHEST_HW - HW + 0.05                      # inside the second enlarged box, left of the first one's box
        r = inst.call("macro_builder_clear_point", pos=[cx, cy], places=places2, cands=[[in_second, cy]])
        assert r["to"] is False, ("a stop point inside a box the character started in was called clear", r)
    finally:
        be.close()


def test_a_side_step_runs_when_the_character_stands_where_the_first_placement_goes():
    """9-E1 (b): the plan's walk before the first placement (the cell's machine, a stone furnace) ends at that placement's centre: the character stands inside its box, the mod walks it out (a side step,
    its first ring of candidates beyond ``tol_end``), the character is outside by more than the touch distance (the game accepted the placement), the job connects."""
    def force(steps, reach, site, inst):
        j, i = _walk_before(steps, "place")
        st = steps[i]
        steps[j]["via"][-1] = [st["x"], st["y"]]
        steps[j]["ticks"] += 10
        force.at = (st["name"], st["x"], st["y"])

    rec, log, _s, inst = _job(force)
    name, x, y = force.at
    assert log.get("ok") is True, log.get("why")
    assert rec["status"] == "connected", (rec["status"], rec.get("fail_reason"))
    assert rec.get("side_steps", 0) >= 1, "the side step did not run"
    assert not rec.get("unstuck") and not rec.get("reactive"), (rec.get("unstuck"), rec.get("reactive"))


def test_a_mine_adjust_runs_when_the_game_refuses_the_reach_to_a_tree():
    """A mine stop 3.4 tiles from a tree (its box then lies 3.0 away, the game's reach is 2.7: ``can_reach_entity`` says no): the plan gets a mine step for a tree made
    for the test at that distance from the stop it walks to, then a walk back to the stop it planned; the mod walks up to the tree (an adjust step), mines it, and the job
    connects (no placement is out of reach, so the adjust counted is the mine's)."""
    def force(steps, reach, site, inst):
        j, i = _walk_before(steps, "place")
        ox, oy = steps[j]["via"][-1]
        n = max(((ox - site[0]) ** 2 + (oy - site[1]) ** 2) ** 0.5, 1e-6)
        tx, ty = ox + 3.4 * (ox - site[0]) / n, oy + 3.4 * (oy - site[1]) / n
        assert int(inst.lua("local e = game.surfaces[1].create_entity{name = 'tree-01', position = {%f, %f}}; rcon.print(e and 1 or 0)" % (tx, ty)) or 0), "no tree"
        steps.insert(j + 1, {"k": "mine", "ph": "clear", "ticks": 66, "x": tx, "y": ty, "name": "tree-01", "note": "forced"})
        steps.insert(j + 2, {"k": "walk", "ph": "walk", "ticks": 40, "via": [[ox, oy], [ox, oy]], "home": False})
        force.tree = (tx, ty)

    rec, log, _s, inst = _job(force)
    assert log.get("ok") is True, log.get("why")
    assert rec["status"] == "connected", (rec["status"], rec.get("fail_reason"))
    assert rec.get("adjust_steps", 0) >= 1, "the mine adjust did not run"
    assert rec["clearing"]["trees"] >= 1 and not rec.get("unstuck") and not rec.get("reactive"), (rec["clearing"], rec.get("unstuck"), rec.get("reactive"))


def test_a_place_adjust_runs_when_the_game_refuses_the_reach_to_a_placement():
    """The plan's walk before the first placement ends 1.2 tiles beyond the build reach: ``can_place_entity`` says no where the world allows it, the mod walks closer
    (an adjust step) and the job connects."""
    def force(steps, reach, site, inst):
        j, i = _walk_before(steps, "place")
        st = steps[i]
        ex, ey = steps[j]["via"][-1]
        n = max(((ex - st["x"]) ** 2 + (ey - st["y"]) ** 2) ** 0.5, 1e-6)
        k = (reach + 1.2) / n
        steps[j]["via"][-1] = [st["x"] + (ex - st["x"]) * k, st["y"] + (ey - st["y"]) * k]
        steps[j]["ticks"] += 10

    rec, log, _s, inst = _job(force)
    assert log.get("ok") is True, log.get("why")
    assert rec["status"] == "connected", (rec["status"], rec.get("fail_reason"))
    assert rec.get("adjust_steps", 0) >= 1, "the place adjust did not run"
    assert rec["clearing"]["trees"] == 0 and not rec.get("unstuck") and not rec.get("reactive"), rec["clearing"]


def _session(forces):
    """One game, one furnace-cell job per entry of ``forces`` (each job: the character 30 tiles east of its site, the plan changed by that force after validation);
    -> the list of (job record, builder log entry)."""
    mj = _mj()
    spec, be = _backend()
    out = []
    try:
        be.reset()
        be.cheat(0, techs=mj.POWER_TECHS, items=mj.POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        b = be._builder
        orig = b._plan
        for force in forces:
            be.cheat(0, items=mj.cell_items(spec, mj.KIND))
            h, (sx, sy) = _away(inst, mj.KIND)

            def patched(inst_, kind, prep, force=force, sx=sx, sy=sy):
                rec = orig(inst_, kind, prep)
                if rec.get("ok"):
                    force(rec["lua_plan"]["steps"], float(prep["reach"]), (sx, sy), inst_)
                return rec

            b._plan = patched
            seen = len(be.job_records[0])
            be.do(0, "build", mj.KIND)
            for _ in range(150):
                if len(be.job_records[0]) > seen:
                    break
                be.do(0, "wait_long")
            out.append((be.job_records[0][-1] if len(be.job_records[0]) > seen else None, b.log[-1]))
        return out
    finally:
        be.close()


def _edge_force(where, inset):
    """A walk from the stand the plan has before the first placement to a point ``inset`` tiles inside the edge of that placement's enlarged box (the box plus the character's), on its ``where`` side
    (west, east, north, south): inset 0 touches, a negative one stands outside by that much.  The mod's walk ends within ``tol_end`` of that point, which is the off-centre
    arrival of the reviewer's stress test."""
    import json

    def force(steps, reach, site, inst):
        j, i = _walk_before(steps, "place")
        st = steps[i]
        c = json.loads(inst.lua("local c = prototypes.entity['%s'].collision_box; local h = prototypes.entity['character'].collision_box; "
                                "rcon.print(helpers.table_to_json({math.max(-c.left_top.x, c.right_bottom.x), math.max(-c.left_top.y, c.right_bottom.y), h.right_bottom.x, h.right_bottom.y}))" % st["name"]))
        ex, ey = c[0] + c[2], c[1] + c[3]
        x, y = {"west": (st["x"] - ex + inset, st["y"]), "east": (st["x"] + ex - inset, st["y"]),
                "north": (st["x"], st["y"] - ey + inset), "south": (st["x"], st["y"] + ey - inset)}[where]
        ox, oy = steps[j]["via"][-1]                       # a walk of its own from the planned stand to that point: the approach path is the planner's
        steps.insert(j + 1, {"k": "walk", "ph": "walk", "ticks": 30 + int(8 * ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5), "via": [[ox, oy], [x, y]], "home": False})
    return force


def test_an_off_centre_arrival_on_the_box_edge_is_never_refused_and_the_stalls_are_counted():
    """The reviewer's stress test (9-E1, docs/EXECUTOR.md 15.10): 16 jobs in one game, the walk before the first placement ends 0.12, 0.06, 0 tiles inside the edge of that
    placement's enlarged box or 1/256 outside it, on each of the four sides.  The character then stands inside the box or on its edge.  What 9-E1 was is asserted away: the placement
    is accepted, a side step runs where one is needed, and no job ends with "refuses" or "cannot step aside".

    What this test does NOT claim: that every job connects.  The NEXT planned walk starts at a point of the plan the character is no longer at; the straight line to the first point
    of that walk can run into the entity just placed, and then the walk stalls (``stuck ... 0 tiles into a walk``).  A rejoin of the walk's path from where the character stands was
    tried and removed (docs/EXECUTOR.md 15.10: no better on the reviewer's own 40-job stress set, 33 against 34 connected).  The stalls are counted here and printed; the bound is the
    number this build has (3 of 16, the west side), so a build that stalls more is seen."""
    forces = [_edge_force(w, d) for w in ("west", "east", "north", "south") for d in (0.12, 0.06, 0.0, -1.0 / 256.0)]
    res = _session(forces)
    bad, sides, refused = [], 0, []
    for n, (rec, log) in enumerate(res):
        where = (n, log.get("why"))
        assert log.get("ok") is True, where
        assert rec is not None, ("the job did not end", where)
        sides += rec.get("side_steps", 0) or 0
        if rec["status"] != "connected":
            bad.append((n // 4, n % 4, rec["status"], rec.get("fail_reason"), rec.get("stuck_near"), log.get("hint")))
            why = str(rec.get("fail_reason"))
            if "refuses" in why or "cannot step aside" in why or "refused" in why:
                refused.append(bad[-1])
    print("STRESS side steps", sides, "not connected", len(bad), bad)
    assert not refused, refused                      # the 9-E1 symptoms
    assert all("stuck" in str(b[3]) for b in bad), bad   # whatever else does not connect is a stall of a later walk, not a refusal of the placement
    assert len(bad) <= 3, bad
    assert sides >= 4, "the stress test made no side step: it tests nothing"
