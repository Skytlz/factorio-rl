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
    assert rec["skill_hash"] == "oracle" and rec["window"] == 12 and rec["level"] == 4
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
    import tempfile

    d = Path(tempfile.mkdtemp())
    paths = be.write_sidecars(d / "x.jsonl")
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
            self.game.lua("for _, c in pairs(game.surfaces.nauvis.find_entities_filtered{name = 'wooden-chest', force = 'player'}) do "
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
def test_the_job_window_is_the_arenas_observation_and_mask(jgame):
    """The job window's observation and mask have the arena's shapes and dtypes; the inventory and time planes are equal to an arena
    of level 4 at its start; the planes at the goal tile are compared and the differing ones are what docs/EXECUTOR.md 14.3 lists."""
    import numpy as np

    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv
    from factorio_rl.skills import JobView, class_request

    be = jgame.be
    jt = be._jt
    jgame.power()
    be.cheat(0, items=CELL_ITEMS)
    be._drivers[0].advance = lambda inst, state, limit=64: 0  # the loop does not act: the window stays as the walk left it
    jgame.do("build", KIND)
    for _ in range(40):
        st = be.instances[0].call("macro_jobs", since=0)
        if st["phase"] == "act":
            break
        jgame.do("wait")
    reply = be.instances[0].call("macro_job_obs", classes=class_request(jt))
    assert reply["active"] and reply["phase"] == "act"
    obs, mask = JobView(jt).observe(reply)
    sp = jt.spec
    with ArenaVecEnv("level-4", ArenaConfig(instance_ids=(94,), arenas_per_instance=1, seed=0)) as env:
        aobs, amask = env.reset(seed=0)
    assert obs.shape == aobs.shape and mask.shape == amask.shape and obs.dtype == aobs.dtype and mask.dtype == amask.dtype
    jp, ap = obs.reshape(sp.obs_shape).numpy(), aobs.reshape(sp.obs_shape).numpy()
    jgoal, agoal = np.argwhere(jp[sp.C_GOAL] > 0.5), np.argwhere(ap[sp.C_GOAL] > 0.5)
    assert len(jgoal) == len(agoal) == 1
    for c in range(sp.C_INV, sp.C_INV + sp.n_types):  # the same bill
        assert np.array_equal(jp[c], ap[c]), sp.plane_names[c]
    assert np.array_equal(jp[sp.C_TIME], ap[sp.C_TIME])
    jt_, at_ = tuple(jgoal[0]), tuple(agoal[0])
    differ = [sp.plane_names[c] for c in range(sp.n_planes) if jp[c][jt_] != ap[c][at_]]
    print("planes that differ at the goal tile (job, arena):", differ)
    # what differs is what a real depot chest is and the arena's goal marker is not (docs/EXECUTOR.md 14.3): a real chest occupies its
    # tile (occ), holds ore (item, fill) and sits where the supply of the poles reaches or not (powered); nothing else may differ
    assert set(differ) <= {"occ:wooden-chest", "powered", "fill", "item:iron-ore", "fixed"}, differ
    assert bool(mask.any()) and bool(amask.any())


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
    """B1 regression: the first version of the job (7720bd8) stalled the scripted strategist at 0 of 62 technologies because a furnace
    BUILD that could not become a cell was refused.  A furnace BUILD without the bill (the scripted strategist crafts none) is now the flat
    build.  After one game hour on seed 100 with enemies and defence, the strategist has what it has on origin 97c110e at the same point
    (14 technologies and 44 iron furnaces on the default game, 12 and 44 here, in one measurement; the real game is not deterministic
    under load, another run of the variant gave 17 and 36, so the thresholds are 10 and 30: far above the 0 of the refusing version), every BUILD step carries `refused`, and the
    furnace BUILDs were all flat fallbacks."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    name = "b1_regression_tmp"
    out = root / "runs" / "play" / f"{name}.jsonl"
    cmd = [sys.executable, "scripts/play.py", "--backend", "real", "--policy", "scripted", "--seed", "100", "--max-hours", "1", "--max-steps", "3000",
           "--instance", "93", "--name", name, "--enemies", "--defence", "--logistics", "inserters", "--quiet"]
    done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    try:
        lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
        meta, steps = lines[0]["meta"], lines[1:]
        last = steps[-1]["after"]
        assert len(last["techs"]) >= 10 and last["machines"]["stone-furnace:iron-plate"] >= 30
        builds = [s for s in steps if s["action"].startswith("build(")]
        assert builds and all("refused" in s for s in builds)  # on every BUILD step, null when accepted
        assert meta["enemies"] is True and meta["defence"] is True and meta["logistics"] == "inserters"
        assert meta["job_stats"]["started"] == 0 and meta["job_stats"]["flat"] >= 55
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
