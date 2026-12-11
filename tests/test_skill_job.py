"""Slice E: the executor's counters, the job protocol and the character's death (docs/EXECUTOR.md section 14).

The tests of this file that do not start a game (the record builders) run in ``-m "not factorio"``; the game tests are marked.
Instance ids 20-22 and 90-99 (this file: 92-94).
"""
import json
from pathlib import Path

import pytest

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec
from factorio_rl.trace import load_jobs

SEED = 1234


# ----------------------------------------------------------------------------- the job protocol (game tests, instances 92-94)
def test_a_job_record_is_converted_with_the_reference_flow(tmp_path):
    from factorio_rl.skills import ORACLE_SKILL_HASH, job_record, skill_record_row

    spec = MacroSpec(logistics="inserters")
    raw = {"job": 1, "kind": "stone-furnace:iron-plate", "t_start": 10.0, "t_end": 60.0, "ticks": 3000, "anchor": [3, 4], "anchor_dist": 9.5,
           "store_dist": 0, "machines_at_start": 4, "walk_ticks": 80, "walk_tiles": 9.0, "trips": 1, "placements": 5, "removed": 0,
           "invalid": 0, "items_spent": {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2}, "clearing": [], "status": "connected",
           "fail_reason": None, "flow": 0.3, "window_s": 20.0, "product": "iron-plate", "machine_status": {"working": 1}}
    rec = job_record(spec, raw)
    assert rec["skill_hash"] == ORACLE_SKILL_HASH and rec["ideal"] == pytest.approx(0.3125, rel=1e-3)  # a stone furnace: 0.3125 plates/s
    assert rec["job_eta"] == pytest.approx(0.3 / 0.3125, rel=1e-3) and rec["clearing"] == {"trees": 0.0, "rocks": 0.0}
    p = tmp_path / "x.jobs.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert load_jobs(p, spec.item_index, spec.kind_index)[0]["status"] == "connected"
    unmeasured = job_record(spec, {**raw, "flow": None, "status": "failed", "fail_reason": "site blocked"})
    assert unmeasured["job_eta"] is None and unmeasured["flow"] is None
    row = skill_record_row([rec, {**rec, "status": "failed", "placements": 1}])
    assert list(row) == pytest.approx([0.5, 3.0, 5.0, 3000.0, 2.0])
    assert not skill_record_row([]).any()


@pytest.fixture(scope="module")
def lspec():
    return MacroSpec(logistics="inserters", defence=True)


@pytest.fixture(scope="module")
def lbackend(lspec):
    be = RealBackend(lspec, 1, instance_ids=[92], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True))
    yield be
    be.close()


KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 40, "coal": 400}
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 1, "iron-ore": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]


class DoneSkill:
    """A skill that ends the job at once (a failed job: the machine was never placed)."""
    skill_hash = "test:done"

    def reset(self):
        pass

    def act(self, obs, mask):
        return int(mask.shape[-1]) - 1  # A_DONE is the last action


class JobGame:
    """One env of the logistics backend with named actions (the strategist's steps) and the mod's own state read back."""

    def __init__(self, be: RealBackend):
        from factorio_rl.skills import OracleSkillStub

        self.be, self.spec = be, be.spec
        self.oracle = OracleSkillStub(be._jt)

    def use(self, policy):
        self.be._drivers[0].policy = policy
        self.be._drivers[0].job_id = None

    def do(self, verb, arg=None, n=1):
        for _ in range(n):
            self.be.do(0, verb, arg)
            assert self.be.rejected_actions[0] == 0, self.be.last_reject[0]

    def raw(self):
        return self.be.raw()

    def stock(self, item):
        return float(self.raw().stock[0, self.spec.item_index[item]])

    def lua(self, code):
        return self.be.instances[0].lua(code)

    def until_job_ends(self, limit=80, seen=0):
        for _ in range(limit):
            if len(self.be.job_records[0]) > seen:
                return self.be.job_records[0][-1]
            self.do("wait_long")
        raise AssertionError("the job did not end")

    def power(self):
        self.be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for kind in ("offshore-pump", "boiler", "steam-engine"):
            self.do("build", kind)


@pytest.fixture()
def jgame(lbackend):
    lbackend._drivers[0].__dict__.pop("advance", None)  # a test may have replaced the loop on the instance; the next one starts with the real one
    lbackend.reset()
    lbackend.rejected_actions[0] = lbackend.blocked_actions[0] = lbackend.busy_refusals[0] = 0
    g = JobGame(lbackend)
    g.use(g.oracle)
    return g


@pytest.mark.factorio
def test_a_smelting_cell_job_runs_through_the_interface_and_the_depot_feeds_it(jgame, lspec):
    """BUILD of a furnace kind under the variant is a job (bill in stock, power): the loop job_obs -> policy -> job_step places a
    furnace, two inserters and a chest while the strategist keeps stepping; the cell smelts from the depot chest through its own
    inserters, and the daemon's ingredient and product counters stay zero for it."""
    from factorio_rl.trace import _check_counters, audit_scopes, load_jobs

    be = jgame.be
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    before = {i: jgame.stock(i) for i in ("stone-furnace", "inserter", "wooden-chest")}
    jgame.do("build", KIND)
    assert be.info(0)["job"] and float(jgame.raw().builder_busy[0]) > 0
    # the builder is busy: a second BUILD is refused, as its own refusal (not an enemy block), and the trace says why
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})  # the bill is in stock again: only the busy builder refuses
    held = jgame.stock("stone-furnace")
    jgame.do("build", KIND)
    assert be.busy_refusals[0] == 1 and be.blocked_actions[0] == 0 and jgame.stock("stone-furnace") == held
    assert be.last_refused[0] and "builder_busy" in be.last_refused[0]
    jgame.do("mine", "wood")
    assert be.last_refused[0] is None  # not a refusal: the field is reset on every step
    rec = jgame.until_job_ends()
    assert rec["status"] == "connected" and rec["fail_reason"] is None and rec["placements"] == 4 and rec["invalid"] == 0
    assert jgame.oracle.shared_plans == 1 and not be._drivers[0].why  # the plan is slice C's Level4Oracle, from the job's planes and mask
    assert rec["items_spent"]["stone-furnace"] == 1 and rec["items_spent"]["inserter"] == 2
    assert rec["trips"] == 0 and rec["store_dist"] == 0 and rec["removed"] == 0
    assert rec["ticks"] >= 4 * 30 + 1200 and rec["job_eta"] is not None and rec["flow"] > 0 and rec["ideal"] > 0
    assert rec["skill_hash"] == "oracle" and rec["window"] == 12 and rec["level"] == 4  # taken from the job task, not constants
    assert rec["format"] == "logi-job/3" and rec["job_type"] == "build" and rec["window_s"] >= 20 and rec["actions"] == 4  # four charged actions; `done` is free
    assert jgame.stock("inserter") == before["inserter"]  # the two it took were replaced by the second cheat of the refused BUILD's bill
    drv = be._drivers[0]
    assert drv.actions >= 5 and drv.rejected == 0  # four placements and done, none refused by the mod
    jgame.do("wait_long", n=3)
    out = be.counters_report(0, force=True)
    _check_counters(out, "job", lspec.gd.items)
    mv = out["moved"]
    assert mv["ingredients"]["inserted"].get("iron-ore", 0) == 0 and mv["products"]["removed"].get("iron-plate", 0) == 0
    assert mv["depot_hauling"]["inserted"]["iron-ore"] > 0 and mv["depot_hauling"]["removed"]["iron-plate"] > 0
    assert out["moved"]["fuel"]["inserted"].get("coal", 0) > 0
    assert "oracle_skill_stub" in out["virtual_scope"]
    assert audit_scopes([out]) == []
    # real_moves, exact from the furnace, against an independent count by the chests: the plates that left the furnace are the ones in the
    # output chest plus the ones the daemon emptied out of it; the ore it took in is what the daemon put into the depot less what lies there
    rm = out["real_moves"]
    truth = json.loads(jgame.lua(
        "local s = game.surfaces.nauvis local o = {plates = 0, ore = 0, depots = 0} "
        "for _, e in pairs(s.find_entities_filtered{name = {'wooden-chest', 'iron-chest'}, force = 'player'}) do "
        "local inv = e.get_inventory(defines.inventory.chest) o.plates = o.plates + inv.get_item_count('iron-plate') "
        "o.ore = o.ore + inv.get_item_count('iron-ore') if e.name == 'iron-chest' then o.depots = o.depots + 1 end end "
        "rcon.print(helpers.table_to_json(o))"))
    assert truth["depots"] == 1 and be.instances[0].call("macro_jobs", since=0)["depots"] == 1  # the depot is the level's scenery chest, counted as a grant
    assert abs(rm["iron-plate"] - (truth["plates"] + mv["depot_hauling"]["removed"]["iron-plate"])) <= 3, (rm, truth, mv["depot_hauling"])
    assert abs(rm["iron-ore"] - (mv["depot_hauling"]["inserted"]["iron-ore"] - truth["ore"])) <= 3, (rm, truth, mv["depot_hauling"])
    import tempfile

    d = Path(tempfile.mkdtemp())
    paths = be.write_sidecars(d / "x.jsonl", episode=len(be.job_archive[0]))
    assert load_jobs(paths["jobs"], lspec.item_index, lspec.kind_index)[0]["job"] == rec["job"]


@pytest.mark.factorio
def test_a_furnace_build_without_the_bill_is_the_flat_build_of_the_default_game(jgame):
    be = jgame.be
    jgame.power()
    be.cheat(0, items={"stone-furnace": 1, "inserter": 1, "wooden-chest": 1})  # one inserter short
    k = jgame.spec.kind_index[KIND]
    jgame.do("build", KIND)
    assert not be.job_records[0] and be.blocked_actions[0] == 0 and be.busy_refusals[0] == 0 and be.last_refused[0] is None
    assert be.info(0)["job"] is False and float(jgame.raw().builder_busy[0]) == 0.0
    assert jgame.raw().machines[0, k] == 1  # placed flat, as in the default game
    st = be.instances[0].call("macro_jobs", since=0)
    assert st["flat"] == 1 and st["started"] == 0
    assert "real_moves" not in be.counters_report(0, force=True)  # no cell ever stood: the key stays out


@pytest.mark.factorio
def test_a_job_the_skill_ends_without_the_machine_fails_and_its_record_is_true(jgame):
    be = jgame.be
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    units0 = be.info(0)["units"]
    before = {k: jgame.stock(k) for k in ("stone-furnace", "inserter", "wooden-chest", "small-electric-pole", "iron-ore")}
    jgame.use(DoneSkill())
    jgame.do("build", KIND)
    rec = jgame.until_job_ends()
    assert rec["status"] == "failed" and rec["placements"] == 0 and rec["removed"] == 0 and rec["trips"] == 0 and rec["store_dist"] == 0
    assert rec["items_spent"].get("stone-furnace", 0) == 0 and rec["items_spent"].get("inserter", 0) == 0  # the bill went back
    spent_poles = before["small-electric-pole"] - jgame.stock("small-electric-pole")
    assert rec["items_spent"].get("small-electric-pole", 0) == spent_poles  # the poles stay in the world and were really consumed
    for k in ("stone-furnace", "inserter", "wooden-chest", "iron-ore"):
        assert jgame.stock(k) == before[k], k
    assert jgame.raw().machines[0, jgame.spec.kind_index[KIND]] == 0 and be.info(0)["job"] is False and be.info(0)["units"] == units0
    jgame.use(jgame.oracle)  # the site is free again: the next job runs on it
    jgame.do("build", KIND)
    again = jgame.until_job_ends(seen=1)
    assert again["status"] == "connected" and again["job"] == rec["job"] + 1


class RemoveFurnaceThenDone:
    """The oracle's four placements; then ore goes into the job's chests (what a running cell would hold), the furnace is removed
    through the interface and the job is ended: the failure path with parts that hold items."""
    skill_hash = "test:remove"

    def __init__(self, inner, game, spec, amount=25):
        self.inner, self.game, self.spec, self.amount = inner, game, spec, amount
        self.issued: list[int] = []

    def reset(self):
        self.inner.reset()
        self.issued = []

    def act(self, obs, mask):
        n = len(self.issued)
        if n < 4:
            a = self.inner.act(obs, mask)
        elif n == 4:
            self.game.lua("for _, c in pairs(game.surfaces.nauvis.find_entities_filtered{name = {'wooden-chest', 'iron-chest'}, force = 'player'}) do "
                          f"c.insert{{name = 'iron-ore', count = {self.amount}}} end")
            ent, x, y, d, _ = self.spec.decode_action(self.issued[1])
            assert ent == "stone-furnace"
            a = self.spec.encode_remove(x, y)
        else:
            a = self.spec.A_DONE
        self.issued.append(a)
        return a


@pytest.mark.factorio
def test_undo_returns_what_the_parts_held_counts_the_moves_and_the_record_is_true(jgame):
    be = jgame.be
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    before = {k: jgame.stock(k) for k in ("stone-furnace", "inserter", "wooden-chest", "iron-ore", "small-electric-pole")}
    n0 = be.counters_report(0, force=True)["moved"]["depot_hauling"]["removed"].get("iron-ore", 0)
    jgame.use(RemoveFurnaceThenDone(jgame.oracle, jgame, be._jt.spec))
    jgame.do("build", KIND)
    rec = jgame.until_job_ends()
    assert rec["status"] == "failed" and rec["placements"] == 4
    assert rec["removed"] == 4  # the furnace by the skill, then the two inserters and the chest by the undo
    for k in ("stone-furnace", "inserter", "wooden-chest"):
        assert jgame.stock(k) == before[k], k
    assert rec["items_spent"].get("inserter", 0) == 0 and rec["items_spent"].get("stone-furnace", 0) == 0
    assert jgame.raw().machines[0, jgame.spec.kind_index[KIND]] == 0 and be.info(0)["job"] is False
    gone = int(jgame.lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{name = {'inserter', 'wooden-chest', 'stone-furnace'}, force = 'player'})"))
    assert gone == 0
    # what the chests held (25 ore each, 2 chests: the depot and the output chest) went back to stock, and the moves are counted
    assert jgame.stock("iron-ore") == before["iron-ore"] + 2 * 25  # everything the two chests held came back (the hook put 25 into each)
    after = be.counters_report(0, force=True)["moved"]["depot_hauling"]["removed"].get("iron-ore", 0)
    assert after - n0 >= 25
    ev = be.instances[0].call("macro_evidence")  # tenth review: the 50 ore came back by a counted move, so the machine did not LOSE them (lost_items would add them to what the removal floor allows a second time)
    assert not (ev.get("lost_items") or {}).get("iron-ore"), ev.get("lost_items")


class NoOutputInserter:
    """The oracle's cell without its output inserter (ins1, furnace, chest; the oracle's third placement, the output inserter, is dropped): the furnace smelts and nothing takes the plates out."""
    skill_hash = "test:no-output"

    def __init__(self, inner):
        self.inner, self.n = inner, 0

    def reset(self):
        self.inner.reset()
        self.n = 0

    def act(self, obs, mask):
        self.n += 1
        a = self.inner.act(obs, mask)
        if self.n == 3:  # the output inserter: not placed, the chest follows
            a = self.inner.act(obs, mask)
        return a


@pytest.fixture(scope="module")
def tbackend(lspec):
    """A game whose job timeout (9 000 ticks) falls inside the measuring window (20 000 ticks): a job whose cell stands and works is ended by the timeout, which undoes it."""
    be = RealBackend(lspec, 1, instance_ids=[98], seed=SEED, cfg=RealConfig(reseed=False, measure_logistics=True, executor={"job_timeout": 9000, "measure_ticks": 20000}))
    yield be
    be.close()


@pytest.mark.factorio
def test_undo_banks_the_cell_s_real_moves_before_it_empties_the_furnace(tbackend):
    """Eleventh review, 11-A5: ``undo`` emptied the furnace before ``unregister`` banked the cell's real moves from its slots, so every plate that was finished read as taken out by the cell's inserters
    (real_out 36 where the truth is 0).  A cell without its output inserter, ended by the job timeout with plates finished: after the undo no plate is lost with the machine (it came back), none
    was taken out by an inserter, and the ore the input inserter put in is counted."""
    tbackend._drivers[0].__dict__.pop("advance", None)
    tbackend.reset()
    g = JobGame(tbackend)
    g.use(NoOutputInserter(g.oracle))
    be = tbackend
    g.power()
    be.cheat(0, items=CELL_ITEMS)
    plates0 = g.stock("iron-plate")
    g.do("build", KIND)
    rec = g.until_job_ends(limit=200)
    ev = be.instances[0].call("macro_evidence")
    plates = g.stock("iron-plate") - plates0
    print("undo/real test:", rec["status"], rec["placements"], "plates", plates, "real_in", ev.get("real_in"), "real_out", ev.get("real_out"), "lost_items", ev.get("lost_items"))
    assert rec["status"] == "timeout" and rec["placements"] == 3, rec
    assert plates > 0, "the furnace finished plates"
    assert not (ev.get("lost_items") or {}).get("iron-plate"), "the plates came back by the undo: not lost with the machine"
    assert not (ev.get("real_out") or {}).get("iron-plate"), "no inserter of the cell took a plate out"
    assert float((ev.get("real_in") or {}).get("iron-ore", 0.0)) >= plates, "the ore the input inserter put in is counted"


@pytest.mark.factorio
def test_a_job_whose_entity_is_destroyed_ends_entity_destroyed_and_the_registry_stays_consistent(jgame):
    be = jgame.be
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    units0 = be.info(0)["units"]
    k = jgame.spec.kind_index[KIND]
    jgame.do("build", KIND)
    info = None
    for _ in range(60):
        info = be.info(0)["job"]
        if info and info["machine"] and info["placements"] >= 2:
            break
        jgame.do("wait")
    assert info and info["placements"] >= 2
    jgame.lua("game.surfaces.nauvis.find_entities_filtered{name = 'stone-furnace', force = 'player'}[1].destroy{raise_destroy = true}")
    jgame.do("wait")
    rec = jgame.until_job_ends()
    assert rec["status"] == "entity_destroyed" and rec["fail_reason"]
    assert jgame.raw().machines[0, k] == 0 and be.info(0)["job"] is False
    assert be.info(0)["units"] == units0
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})
    jgame.do("build", KIND)
    again = jgame.until_job_ends(seen=1)
    assert again["status"] == "connected" and again["job"] == rec["job"] + 1


@pytest.mark.factorio
def test_a_partial_job_keeps_its_cell(jgame):
    """A job whose furnace gets nothing in the window (the depot stays empty) ends partial and the cell stays standing."""
    be = jgame.be
    jgame.power()
    be.cheat(0, items={"stone-furnace": 1, "inserter": 2, "wooden-chest": 1})
    jgame.do("build", KIND)
    rec = jgame.until_job_ends()
    assert rec["status"] == "partial" and rec["fail_reason"]
    assert jgame.raw().machines[0, jgame.spec.kind_index[KIND]] == 1
    parts = int(jgame.lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{name = {'inserter', 'stone-furnace'}, force = 'player'})"))
    assert parts == 3 and rec["items_spent"]["inserter"] == 2 and rec["removed"] == 0


@pytest.mark.factorio
def test_the_job_window_equals_the_arena_built_from_the_same_layout(jgame):
    """The SAME layout in both: the job window's entities (the depot, the poles) are rebuilt in an ArenaVecEnv arena of the job's task, with
    the window's blocked tiles as scenery chests and one power source beside a pole; then the whole observation and the whole mask are compared.
    The differences allowed (docs/EXECUTOR.md 14.3): the planes `fixed` and `st:working` on the frame tiles (the arena's blocked tiles are scenery, the job's are
    the planner's block boundary), and in the mask the anchors beyond the builder's reach (the arena has no reach)."""
    import math

    import numpy as np

    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv, EpisodeBatch, Placement
    from factorio_rl.envs.micro_levels import POLE, SOURCE
    from factorio_rl.skills import JobView, class_request

    be = jgame.be
    jt = be._jt
    sp = jt.spec
    S = sp.W
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    be._drivers[0].advance = lambda inst, state, limit=64: 0  # the loop does not act: the window stays as the walk left it (the fixture restores it)
    jgame.do("build", KIND)
    for _ in range(40):
        if be.instances[0].call("macro_jobs", since=0)["phase"] == "act":
            break
        jgame.do("wait")
    reply = be.instances[0].call("macro_job_obs", classes=class_request(jt))
    assert reply["active"] and reply["phase"] == "act" and reply["used"] == 0
    obs, mask = JobView(jt).observe(reply)
    ox, oy = reply["ox"], reply["oy"]
    ents = json.loads(jgame.lua(
        "local o = {} for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{area = {{%d, %d}, {%d, %d}}, force = 'player'}) do "
        "if e.type ~= 'character' then o[#o + 1] = {name = e.name, x = e.position.x, y = e.position.y, "
        "lx = e.bounding_box.left_top.x, ly = e.bounding_box.left_top.y, rx = e.bounding_box.right_bottom.x, ry = e.bounding_box.right_bottom.y, "
        "ore = e.type == 'container' and e.get_inventory(defines.inventory.chest).get_item_count('iron-ore') or 0} end end "
        "rcon.print(helpers.table_to_json(o))" % (ox, oy, ox + S, oy + S)))
    others = [e for e in ents if e["name"] not in ("iron-chest", "small-electric-pole")]  # the steam engine beside the site: scenery, as chests
    ents = [e for e in ents if e not in others]
    extra = {(x - ox, y - oy) for e in others for x in range(math.floor(e["lx"] + 0.01), math.ceil(e["rx"] - 0.01))
             for y in range(math.floor(e["ly"] + 0.01), math.ceil(e["ry"] - 0.01))}
    extra = {t for t in extra if 0 <= t[0] < S and 0 <= t[1] < S}
    tile = lambda e: (int(e["x"] // 1) - ox, int(e["y"] // 1) - oy)  # noqa: E731
    blocked = np.asarray(reply["blocked"], bool).reshape(S, S)
    layout, used = [], set()
    for e in ents:
        x, y = tile(e)
        used.add((x, y))
        layout.append(Placement(POLE, x, y) if e["name"] == "small-electric-pole" else Placement("iron-chest", x, y, items=(("iron-ore", int(e["ore"])),) if e["ore"] else ()))
    poles = [tile(e) for e in ents if e["name"] == "small-electric-pole"]
    gx, gy = reply["goal"][0]
    assert any(e["name"] == "iron-chest" and tile(e) == (gx, gy) for e in ents)  # the depot is the scenery chest of the level, on the goal tile
    used |= extra
    best = None
    for y in range(S - 1):  # the one source: a 2 x 2 spot of frame tiles with a pole within two tiles of it
        for x in range(S - 1):
            sq = {(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)}
            if all(blocked[b, a] and (a, b) not in used for a, b in sq):
                d = min((max(abs(a - px), abs(b - py)) for a, b in sq for px, py in poles), default=99)
                if d <= 2 and (best is None or d < best[0]):
                    best = (d, x, y, sq)
    assert best is not None, "no frame spot for the arena's power source beside a pole"
    layout.append(Placement(SOURCE, best[1], best[2], role="source"))
    used |= best[3]
    frame = {(x, y) for y in range(S) for x in range(S) if blocked[y, x] and (x, y) not in used}
    layout += [Placement("iron-chest", x, y) for x, y in sorted(frame | extra)]
    goal = np.zeros((1, 1, S, S), np.float32)
    goal[0, 0, gy, gx] = 1.0

    class SameLayout:
        task = jt.task

        def generate(self, rng, n):
            return EpisodeBatch(ore=np.zeros((1, S, S), np.uint8), layout=[layout], blocked=blocked[None].copy(), goal=goal,
                                ideal=np.ones(1, np.float32))

    with ArenaVecEnv(SameLayout(), ArenaConfig(instance_ids=(94,), arenas_per_instance=1, seed=0)) as env:
        aobs, amask = env.reset(seed=0)
    assert obs.shape == aobs.shape and mask.shape == amask.shape and obs.dtype == aobs.dtype and mask.dtype == amask.dtype
    jp, ap = obs.reshape(sp.obs_shape).numpy(), aobs.reshape(sp.obs_shape).numpy()
    differ = {sp.plane_names[c]: {(int(x), int(y)) for y, x in np.argwhere(jp[c] != ap[c])} for c in range(sp.n_planes) if (jp[c] != ap[c]).any()}
    print("planes that differ (plane: tiles):", {k: sorted(v) for k, v in differ.items()})
    assert set(differ) <= {"fixed", "st:working"} and all(v <= frame | extra | best[3] for v in differ.values()), differ
    # the mask: equal where the builder can reach, and the arena's anchors beyond the reach are what the job's mask drops
    c = json.loads(jgame.lua("local c = game.surfaces.nauvis.find_entities_filtered{name = 'character'}[1] "
                             "rcon.print(helpers.table_to_json({x = c.position.x, y = c.position.y, r = prototypes.entity['character'].build_distance}))"))
    expect = amask.numpy().copy().reshape(-1)
    for a in range(sp.A_DONE):
        dec = sp.decode_action(a)
        if dec is None or dec[0] == "remove":
            continue
        ent, x, y, d = dec[0], dec[1], dec[2], dec[3]
        w, h = sp.footprint(ent, d)
        if ((ox + x + w / 2 - c["x"]) ** 2 + (oy + y + h / 2 - c["y"]) ** 2) ** 0.5 > c["r"]:
            expect[a] = False
    assert np.array_equal(mask.numpy().reshape(-1), expect), int((mask.numpy().reshape(-1) != expect).sum())
    assert bool(mask.any()) and bool(amask.any())


@pytest.mark.factorio
def test_a_job_still_running_when_the_game_ends_writes_a_record(jgame, tmp_path):
    from factorio_rl.trace import load_jobs

    be = jgame.be
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    jgame.do("build", KIND)
    assert be.info(0)["job"] and not be.job_records[0]
    paths = be.write_sidecars(tmp_path / "x.jsonl", episode=len(be.job_archive[0]))
    rec = load_jobs(paths["jobs"], jgame.spec.item_index, jgame.spec.kind_index)[-1]
    assert rec["status"] == "timeout" and "game ended" in rec["fail_reason"] and rec["format"] == "logi-job/3" and rec["job_type"] == "build"
    assert be.info(0)["job"] is False


def test_the_checkpoint_loader_runs_a_randomly_initialised_network(tmp_path):
    import torch

    from factorio_rl.skills import CheckpointSkill, load_task, random_checkpoint

    jt = load_task("level-4")
    p = random_checkpoint(jt.spec, tmp_path / "rand.pt", seed=1)
    skill = CheckpointSkill.load(p, jt.spec)
    assert skill.skill_hash.startswith("ckpt:")
    mask = torch.zeros(1, jt.spec.n_actions, dtype=torch.bool)
    mask[0, [3, 17, jt.spec.A_DONE]] = True
    obs = torch.zeros(1, jt.spec.obs_dim)
    assert skill.act(obs, mask) in (3, 17, jt.spec.A_DONE)


@pytest.mark.factorio
def test_the_scripted_strategist_under_the_variant_keeps_what_it_reaches_without_it():
    """B1 regression and slice O: the first version of the job (7720bd8) stalled the scripted strategist at 0 of 62 technologies because a furnace
    BUILD that could not become a cell was refused; a furnace BUILD without its bill is the flat build.  Since slice O the strategist crafts the bill
    of a cell (the spec's, a superset of the real job's) before a furnace BUILD and waits while the builder is busy, so furnace BUILDs run as jobs.
    After one game hour on seed 100 with enemies and defence, with `--job-materials` (job play is opt-in): 12 technologies and 17 to 18 iron furnaces, 7 to 8 jobs started (of 28 to 29 furnace builds,
    the rest flat fall-backs: before a steam engine stands, and while the iron for the inserters is short), no BUILD refused for a busy builder, in two
    measurements on this loaded PC (3 h games of the same code gave 12, 18 and 8 at the 1 h mark twice; the real game is not deterministic under load).  Origin
    97c110e had 14 and 44 at 1 h with 0 jobs: the cost is a slower first hour (the builder works one job at a time, inserters and chests come out of the
    iron).  The thresholds are far under what was measured and far over the failures they must catch: 9 technologies (the refusing version gave 0), 12 iron
    furnaces, at least 4 jobs started (0 before slice O), and every BUILD step carries `refused`."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    name = "b1_regression_tmp"
    out = root / "runs" / "play" / f"{name}.jsonl"
    cmd = [sys.executable, "scripts/play.py", "--backend", "real", "--policy", "scripted", "--seed", "100", "--max-hours", "1", "--max-steps", "3000",
           "--instance", "93", "--name", name, "--enemies", "--defence", "--logistics", "inserters", "--job-materials", "--quiet"]
    done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    try:
        lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
        meta, steps = lines[0]["meta"], lines[1:]
        last = steps[-1]["after"]
        assert len(last["techs"]) >= 9 and last["machines"]["stone-furnace:iron-plate"] >= 12
        builds = [s for s in steps if s["action"].startswith("build(")]
        assert builds and all("refused" in s for s in builds)  # on every BUILD step, null when accepted
        assert meta["enemies"] is True and meta["defence"] is True and meta["logistics"] == "inserters"
        assert meta["job_stats"]["started"] >= 4  # furnace builds run as jobs now: 0 of 77 before slice O
        assert sum(1 for s in builds if s.get("refused") and "builder_busy" in str(s["refused"])) <= 3  # the strategist waits for the builder
    finally:
        for p in (root / "runs" / "play").glob(f"{name}*"):
            p.unlink()


@pytest.mark.factorio
def test_a_flat_build_that_moves_the_character_during_a_job_does_not_stop_the_job(jgame):
    """A BUILD of another kind moves the character off its site (a collision rule of the planner); the builder is put back at its cell,
    so the job goes on and ends connected with all four placements (found in a 20 h game: the mask was empty after the character
    had been moved, and the oracle ended the job after two placements)."""
    be = jgame.be
    jgame.power()
    be.cheat(0, items={**CELL_ITEMS, "burner-mining-drill": 2, "wooden-chest": 2})
    jgame.do("build", KIND)
    for _ in range(40):
        info = be.info(0)["job"]
        if info and info["phase"] == "act":
            break
        jgame.do("wait")
    assert info and info["phase"] == "act"
    before = be.instances[0].lua("local c = game.surfaces.nauvis.find_entities_filtered{name = 'character'}[1] rcon.print(c.position.x .. ',' .. c.position.y)")
    jgame.do("build", "burner-mining-drill:iron-ore")  # a flat build far away: the planner moves the character off its site
    rec = jgame.until_job_ends()
    assert rec["status"] == "connected" and rec["placements"] == 4 and be._drivers[0].rejected == 0, (rec, be._drivers[0].why, before, be._drivers[0].log[-6:], be._drivers[0].calls)


@pytest.mark.factorio
def test_a_cell_over_its_products_cap_eats_no_ingredients_and_a_cell_under_it_is_fed(jgame):
    """Issue 61 (Skytlz): the daemon fed a job cell's input chest whatever the stock of the product, so the cell kept crafting into its own output chest
    (not stock) at the cap.  A flat crafter is held by ``collect``'s ``blocked``; ``serve_cell`` now reads the same rule and skips the feeding, refuelling
    still runs.  A cell under the cap is fed as before."""
    be = jgame.be
    jgame.power()
    be.cheat(0, items={**CELL_ITEMS, "iron-ore": 3000})
    jgame.do("build", KIND)
    jgame.until_job_ends()
    cap = float(be.info(0, caps=True)["caps"]["iron-plate"])

    def fed():
        return be.counters_report(0, force=True)["moved"]["depot_hauling"]["inserted"].get("iron-ore", 0)

    jgame.do("wait_long", n=3)
    before = fed()
    jgame.do("wait_long", n=6)
    assert fed() > before  # under the cap: the cell is fed
    be.cheat(0, items={"iron-plate": cap + 20 - jgame.stock("iron-plate")})  # the product is over its cap
    jgame.do("wait_long", n=2)  # (what the input chest already held is worked off)
    over = fed()
    jgame.do("wait_long", n=8)
    assert jgame.stock("iron-plate") >= cap and fed() == over  # over the cap: not a single ore more
    assert be.instances[0].call("macro_jobs", since=0)["flat"] == 0
    be.cheat(0, items={"iron-plate": -jgame.stock("iron-plate")})  # under the cap again
    jgame.do("wait_long", n=8)
    assert fed() > over

@pytest.mark.factorio
def test_a_job_built_with_its_product_at_the_cap_ends_connected_and_is_held_after_its_window(jgame):
    """Review of issue 61: the cap does not hold a cell while its job runs (``cell.job``): a furnace built with the iron plate over its cap measures a flow
    (connected; it read partial, flow 0, 0 ore fed, when the daemon blocked the feeding from the first service).  After the window the cap holds."""
    be = jgame.be
    jgame.power()
    be.cheat(0, items={**CELL_ITEMS, "iron-ore": 3000})
    cap = float(be.info(0, caps=True)["caps"]["iron-plate"])
    be.cheat(0, items={"iron-plate": cap + 20 - jgame.stock("iron-plate")})
    jgame.do("build", KIND)
    rec = jgame.until_job_ends()
    assert rec["status"] == "connected" and rec["flow"] > 0, (rec["status"], rec["fail_reason"], rec["flow"])

    def fed():
        return be.counters_report(0, force=True)["moved"]["depot_hauling"]["inserted"].get("iron-ore", 0)

    assert fed() > 0
    jgame.do("wait_long", n=2)
    over = fed()
    jgame.do("wait_long", n=8)
    assert jgame.stock("iron-plate") >= cap and fed() == over  # the window is closed: the cap holds
