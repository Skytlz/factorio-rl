"""Oracles, random baselines and demonstrations of the curriculum levels (factorio_rl/envs/micro_oracles.py, docs/MICRO_ORACLES.md).

Pure tests plan on SYNTHETIC observations (planes and masks built here from a generated batch, no game) and check the layouts with
verifiers written in this file; game tests (``factorio``; instance ids 40 - 48) play the oracles through ``ArenaVecEnv`` and
check the level's own success measure with 0 invalid actions.  ORACLE ONLY: nothing here is a policy.
"""
import ast
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl.envs import micro_env as _me
from factorio_rl.envs import micro_levels as ML
from factorio_rl.envs import micro_oracles as MO
from factorio_rl.envs.micro_env import ArenaConfig, ArenaSpec, ArenaVecEnv, make_level

factorio = pytest.mark.factorio
LEVELS = ("level-3u", "level-4", "level-5", "level-6", "level-7", "level-8a", "level-8b", "level-9", "level-12a")


@pytest.fixture
def no_game(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a pure test must not start the game")
    monkeypatch.setattr(_me, "FactorioInstance", boom)


# ============================================================================================ synthetic observations
def synthetic(level, n=24, seed=0):
    """Planes ``[n, C, H, W]`` and masks ``[n, A]`` as the engine would give them at step 0, built from the generated batch with a
    pure model of the mask (footprint free of scenery and water, inventory, a drill only with ore in its mining area)."""
    spec, task = ArenaSpec(level.task), level.task
    b = level.generate(np.random.default_rng(seed), n)
    N, C, H, W = n, spec.n_planes, spec.H, spec.W
    pl = np.zeros((N, C, H, W), np.float32)
    pl[:, 0] = b.ore / 15.0
    mask = np.zeros((N, spec.n_actions), bool)
    for i in range(N):
        fixed = np.zeros((H, W), bool)
        for p in b.layout[i]:
            for x, y in ML.fp(p.entity, p.x, p.y, p.direction):
                fixed[y, x] = True
                if p.entity in spec.types:  # scenery of a vocabulary type (the pole lattice, level 6's furnace and boiler) shows in occ: too
                    pl[i, spec.plane(f"occ:{p.entity}"), y, x] = 1.0
        blocked = b.blocked[i] if b.blocked is not None else np.zeros((H, W), bool)
        pl[i, spec.plane("fixed")], pl[i, spec.plane("blocked")] = fixed, blocked
        if task.goal_planes:
            pl[i, spec.C_GOAL:spec.C_GOAL + task.goal_planes] = b.goal[i]
        poles = [(p.x, p.y) for p in b.layout[i] if p.entity == ML.POLE]
        if any(p.role == "source" for p in b.layout[i]):
            for y in range(H):
                for x in range(W):
                    if any(abs(x - px) <= 2 and abs(y - py) <= 2 for px, py in poles):
                        pl[i, spec.plane("powered"), y, x] = 1.0
        for k, name in enumerate(spec.types):
            pl[i, spec.plane(f"inv:{name}")] = 1.0 if spec.counts[k] > 0 else 0.0
        pl[i, spec.C_TIME] = 1.0
        free = ~(fixed | blocked)
        for c, ch in enumerate(spec.channels):
            name = spec.types[ch.entity]
            w, h = spec.footprint(name, ch.direction)
            if spec.counts[ch.entity] == 0:
                continue
            g = np.zeros((H, W), bool)
            for y in range(H - h + 1):
                for x in range(W - w + 1):
                    g[y, x] = free[y:y + h, x:x + w].all()
            if spec.info[name].kind == "mining-drill" and task.build_check == "manual":
                r, ore = spec.info[name].radius, b.ore[i].astype(float)
                for y in range(H - h + 1):
                    for x in range(W - w + 1):
                        g[y, x] &= MO.ore_in_area(ore, x, y, w, h, r) > 0
            mask[i, c * spec.cells:(c + 1) * spec.cells] = g.reshape(-1)
        mask[i, -1] = True
    return spec, b, torch.from_numpy(pl.reshape(N, -1)), torch.from_numpy(mask), pl


def decode_plan(spec, oracle, i):
    return [spec.decode_action(a) for a in oracle._plans[i]]


# ============================================================================================ verifiers (independent of the oracle)
def tiles(spec, e):
    return spec.tiles(e[0], e[1], e[2], e[3])


def check_disjoint_and_free(spec, pl, placed, b_i):
    used = set()
    fixed, blocked = pl[spec.plane("fixed")] > 0, pl[spec.plane("blocked")] > 0
    for e in placed:
        for x, y in tiles(spec, e):
            assert 0 <= x < spec.W and 0 <= y < spec.H and not fixed[y, x] and not blocked[y, x], e
            assert (x, y) not in used, f"tile {(x, y)} used twice"
            used.add((x, y))
    return used


def verify_chain(spec, pl, placed, chest_goal=None):
    """Level 3u / 4 / 5 cell: [source inserter or drill], furnace, inserter, chest in production order."""
    by = {}
    for e in placed:
        by.setdefault(spec.info[e[0]].kind, []).append(e)
    furn = by["furnace"][0]
    ft = set(tiles(spec, furn))
    ins = [e for e in by["inserter"]]
    out_ins, chest = ins[-1], by["container"][0]
    assert spec.pickup_tile(out_ins[0], *out_ins[1:4]) in ft and spec.drop_tile(out_ins[0], *out_ins[1:4]) == (chest[1], chest[2])
    if "mining-drill" in by:
        d = by["mining-drill"][0]
        assert spec.drop_tile(d[0], *d[1:4]) in ft
    else:
        i1 = ins[0]
        assert spec.pickup_tile(i1[0], *i1[1:4]) == chest_goal and spec.drop_tile(i1[0], *i1[1:4]) in ft
    return by


def pole_network_ok(spec, by, src_rect):
    poles = [(e[1], e[2]) for e in by.get("electric-pole", [])]
    net, todo = set(), [p for p in poles if ML.pole_covers(p, src_rect)]
    while todo:
        p = todo.pop()
        if p in net:
            continue
        net.add(p)
        todo += [q for q in poles if q not in net and ML._wire(p, q) <= 7.5]
    rect = lambda e: (min(t[0] for t in tiles(spec, e)), min(t[1] for t in tiles(spec, e)), max(t[0] for t in tiles(spec, e)), max(t[1] for t in tiles(spec, e)))  # noqa: E731
    assert net == set(poles), "a pole is not connected to the source"
    for e in by["mining-drill"] + by["inserter"]:
        assert any(ML.pole_covers(p, rect(e)) for p in net), f"{e} is not powered"


def verify_route(spec, placed, P, T):
    """Follow the belts from ``P``: every piece is used once, the run ends on a belt at ``T`` (underground pairs jump to the next output piece)."""
    pieces = {(e[1], e[2]): e for e in placed}
    assert len(pieces) == len(placed)
    cur, used, span = P, set(), int(_me.entity_reach("underground-belt"))
    while True:
        e = pieces[cur]
        used.add(cur)
        d = e[3]
        if e[0] == "underground-belt":
            if e[4] == "input":
                for k in range(2, span + 1):
                    q = (cur[0] + k * ML.DIRV[d][0], cur[1] + k * ML.DIRV[d][1])
                    if q in pieces and pieces[q][0] == "underground-belt":
                        assert pieces[q][4] == "output" and pieces[q][3] == d
                        cur = q
                        break
                else:
                    raise AssertionError("an underground entrance without its exit in range")
                continue
            assert e[4] == "output"
        if cur == T and e[0] == "transport-belt":
            break
        cur = (cur[0] + ML.DIRV[d][0], cur[1] + ML.DIRV[d][1])
        assert cur in pieces, f"the run ends at {cur}, not on a piece"
    assert used == set(pieces), "pieces that are not on the run"
    last = pieces[T]
    assert (T[0] + ML.DIRV[last[3]][0], T[1] + ML.DIRV[last[3]][1]) not in pieces  # the end belt does not feed the run into itself


def verify(name, spec, pl, plan, b, i):
    placed = [e for e in plan]
    check_disjoint_and_free(spec, pl, placed, i)
    goal = lambda k: tuple(int(v) for v in np.argwhere(pl[spec.plane(f"goal:{k}")] > 0)[0][::-1])  # noqa: E731
    if name == "level-3u":
        verify_chain(spec, pl, placed)
    elif name == "level-4":
        verify_chain(spec, pl, placed, goal(0))
        pw = pl[spec.plane("powered")] > 0
        assert all(pw[e[2], e[1]] for e in placed if e[0] == "inserter")
    elif name == "level-5":
        by = verify_chain(spec, pl, placed)
        g = np.argwhere(pl[spec.plane("goal:0")] > 0)
        pole_network_ok(spec, by, (g[:, 1].min(), g[:, 0].min(), g[:, 1].max(), g[:, 0].max()))
        assert len(by["electric-pole"]) <= 6
    elif name == "level-6":
        chest = goal(0)
        furn, boil = set(map(tuple, np.argwhere(pl[spec.plane("goal:1")] > 0)[:, ::-1])), set(map(tuple, np.argwhere(pl[spec.plane("goal:2")] > 0)[:, ::-1]))
        drops = {spec.drop_tile(e[0], *e[1:4]) for e in placed if spec.pickup_tile(e[0], *e[1:4]) == chest}
        assert drops & furn and drops & boil
    elif name == "level-12a":  # inserter from the plate chest, the machine on its drop tile, inserter out of the machine, chest on its drop tile
        i1, mach, i2, chest = placed
        assert [e[0] for e in placed] == ["inserter", "assembling-machine-1", "inserter", "wooden-chest"] and len(tiles(spec, mach)) == 9
        assert spec.pickup_tile(i1[0], *i1[1:4]) == goal(0) and spec.drop_tile(i1[0], *i1[1:4]) in tiles(spec, mach)
        assert spec.pickup_tile(i2[0], *i2[1:4]) in tiles(spec, mach) and spec.drop_tile(i2[0], *i2[1:4]) == (chest[1], chest[2])
        pw = pl[spec.plane("powered")] > 0
        assert pw[i1[2], i1[1]] and pw[i2[2], i2[1]] and all(pw[y, x] for x, y in tiles(spec, mach))
    elif name == "level-7":
        D = placed[0]
        assert D[0] == "electric-mining-drill" and MO.ore_in_area(b.ore[i].astype(float), D[1], D[2], 3, 3, spec.info[D[0]].radius) > 0
        verify_route(spec, placed[1:], spec.drop_tile(D[0], *D[1:4]), goal(0))
    else:
        verify_route(spec, placed, goal(0), goal(1))


# ============================================================================================ pure tests
@pytest.mark.parametrize("name", LEVELS)
def test_each_oracle_solves_synthetic_observations_with_valid_actions(no_game, name):
    level = make_level(name)
    spec, b, obs, mask, pl = synthetic(level, 24, 3)
    oracle = MO.make_oracle(spec)
    assert type(oracle) is MO.ORACLES[name] and oracle.label.startswith("ORACLE ONLY")
    a = oracle.act(obs, mask)
    assert a.shape == (24,) and a.dtype == torch.long
    assert all(r == "" for r in oracle.reasons), oracle.reasons
    assert oracle.invalid_plan_actions == 0
    for i in range(24):
        plan = decode_plan(spec, oracle, i)
        assert 0 < len(plan) <= spec.placement_steps and all(mask[i, x] for x in oracle._plans[i])
        verify(name, spec, pl[i], plan, b, i)
    for t in range(1, spec.placement_steps + 1):  # the plan is played one placement per step, then done
        pl_t = pl.copy()
        pl_t[:, spec.C_TIME] = ((spec.placement_steps - t) / spec.placement_steps)
        acts = oracle.act(torch.from_numpy(pl_t.reshape(24, -1)), mask)
        for i in range(24):
            want = oracle._plans[i][t] if t < len(oracle._plans[i]) else spec.A_DONE
            assert int(acts[i]) == want


def test_level_6_oracle_feeds_both_the_furnace_and_the_boiler(no_game):
    level = make_level("level-6")
    spec, b, obs, mask, pl = synthetic(level, 64, 5)
    oracle = MO.make_oracle(spec)
    oracle.act(obs, mask)
    assert all(len(p) == 2 for p in oracle._plans) and not any(oracle.notes)


@pytest.mark.parametrize("name", ["level-7", "level-8a", "level-8b", "level-9"])
def test_belt_oracles_are_never_longer_than_the_levels_own_shortest_run(no_game, name):
    level = make_level(name)
    spec, b, obs, mask, pl = synthetic(level, 48, 7)
    oracle = MO.make_oracle(spec)
    oracle.act(obs, mask)
    assert all(r == "" for r in oracle.reasons), oracle.reasons
    short = level.shortest_runs(b)  # belts (7) or pieces (8, 9) of the best legal layout, read from the generator's batch: evaluation side
    mine = np.array(oracle.plan_lengths) - (1 if name == "level-7" else 0)
    gen = np.array([len(s) for s in level.solutions]) - (1 if name == "level-7" else 0)
    assert (mine <= short).all() and (mine <= gen).all()
    if name in ("level-7", "level-8a", "level-8b"):
        assert (mine == short).mean() >= 0.95  # shortest by construction: the search covers the same legal sites


def test_level_9_oracle_hops_the_barrier_with_one_pair_and_respects_the_inventory(no_game):
    level = make_level("level-9")
    spec, b, obs, mask, pl = synthetic(level, 48, 11)
    oracle = MO.make_oracle(spec)
    oracle.act(obs, mask)
    for i in range(48):
        plan = decode_plan(spec, oracle, i)
        ug = [e for e in plan if e[0] == "underground-belt"]
        assert len(ug) >= 2 and len(ug) % 2 == 0 and len(ug) <= 4
        assert sum(e[0] == "transport-belt" for e in plan) <= 32


def test_the_hop_cost_changes_which_hops_are_used(no_game):
    level = make_level("level-9")
    spec, b, obs, mask, pl = synthetic(level, 24, 13)
    cheap, dear = MO.BeltOracle(spec, hop_cost=1), MO.BeltOracle(spec, hop_cost=8)
    cheap.act(obs, mask)
    dear.act(obs, mask)
    assert cheap.optimal and not dear.optimal
    assert sum(cheap.plan_lengths) <= sum(dear.plan_lengths)
    for i in range(24):  # both are correct
        verify("level-9", spec, pl[i], decode_plan(spec, dear, i), b, i)


def test_an_arena_with_no_route_is_reported_not_hidden(no_game):
    level = make_level("level-8a")
    spec, b, obs, mask, pl = synthetic(level, 4, 1)
    pl = pl.copy()
    m = mask.clone()
    T = np.argwhere(pl[0, spec.plane("goal:1")] > 0)[0]
    for c in range(spec.n_place_channels):  # wall in the sink tile
        m[0, c * spec.cells + T[0] * spec.W + T[1]] = False
    oracle = MO.make_oracle(spec)
    a = oracle.act(torch.from_numpy(pl.reshape(4, -1)), m)
    assert int(a[0]) == spec.A_DONE and oracle.reasons[0] and oracle.reasons[1] == ""


def test_an_arena_that_already_holds_agent_entities_is_not_planned(no_game):
    level = make_level("level-4")
    spec, b, obs, mask, pl = synthetic(level, 2, 1)
    m = mask.clone()
    m[0, spec.encode_remove(3, 3)] = True  # the mask allows removing what the agent placed itself
    oracle = MO.make_oracle(spec)
    a = oracle.act(obs, m)
    assert int(a[0]) == spec.A_DONE and "prefix" in oracle.reasons[0] and oracle.reasons[1] == ""


def test_agent_built_entities_are_detected_on_a_level_without_a_remove_channel(no_game):
    level = make_level("level-3u")
    spec, b, obs, mask, pl = synthetic(level, 2, 1)
    assert spec.remove_channel is None  # level 3u: the mask has no remove channel, so only the planes can say that the agent has built something
    oracle = MO.make_oracle(spec)
    p = pl.copy()
    p[0, spec.plane(f"occ:{oracle.kind('mining-drill')}"), 4, 4] = 1.0  # an occupied tile that is not `fixed`: the agent's own
    p[0, spec.plane("fixed"), 4, 4] = 0.0
    a = oracle.act(torch.from_numpy(p.reshape(2, -1)), mask)
    assert int(a[0]) == spec.A_DONE and "prefix" in oracle.reasons[0] and oracle.reasons[1] == ""


def test_level_6_oracle_is_not_optimal_when_it_can_feed_only_the_furnace(no_game):
    level = make_level("level-6")
    spec, b, obs, mask, pl = synthetic(level, 8, 5)
    fine = MO.make_oracle(spec)
    fine.act(obs, mask)
    assert fine.optimal and not any(fine.notes)
    m = mask.clone()
    for i in range(8):  # no inserter may drop into the boiler: the one-inserter fallback
        boiler = set(MO.View(spec, pl[i], mask[i].numpy()).goal(2))
        for d in range(4):
            c = spec.channel_index(fine.kind("inserter"), d)
            for y in range(spec.H):
                for x in range(spec.W):
                    if spec.drop_tile(fine.kind("inserter"), x, y, d) in boiler:
                        m[i, c * spec.cells + y * spec.W + x] = False
    oracle = MO.make_oracle(spec)
    assert oracle.optimal
    oracle.act(obs, m)
    assert all(len(p) == 1 for p in oracle._plans) and all(oracle.notes) and not oracle.optimal


def test_level_5_oracle_uses_the_fewest_poles_that_a_brute_force_check_allows(no_game):
    level = make_level("level-5")
    spec, b, obs, mask, pl = synthetic(level, 24, 17)
    oracle = MO.make_oracle(spec)
    oracle.act(obs, mask)
    for i in range(24):
        poles = [e for e in decode_plan(spec, oracle, i) if e[0] == "small-electric-pole"]
        assert 1 <= len(poles) <= 6
        g = [e for e in level.solutions[i] if e.entity == "small-electric-pole"]
        assert len(poles) <= len(g)  # never more poles than the generator's own solution


def test_oracles_read_only_the_observation_and_the_mask(no_game):
    """The oracle classes are built from the spec, never mention the level's hidden state in code, and give the same actions when the
    level's solutions, history and prefix bookkeeping and the batch's layout are replaced by traps after the observation was made."""
    assert list(inspect.signature(MO.Oracle.__init__).parameters)[:2] == ["self", "spec"]
    src = Path(MO.__file__).read_text()
    tree = ast.parse(src)
    guarded = {"Oracle", "View", "PoleNet", "BeltOracle", "Level3uOracle", "Level4Oracle", "Level5Oracle", "Level6Oracle", "Level7Oracle", "Level12aOracle",
               "ins_options", "out_options", "furnace_options", "machine_options", "ore_needed", "bfs_field", "bfs_path", "end_heading", "belts_along", "bbox",
               "ore_in_area", "make_oracle"}
    banned = {"solutions", "history", "prefix_len", "assisted", "layout", "generate", "shortest_runs", "ideal", "inventory", "k"}
    seen = 0
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in guarded:
            seen += 1
            for n in ast.walk(node):
                if isinstance(n, ast.Attribute):
                    assert n.attr not in banned - {"k"}, f"{node.name} touches .{n.attr}"
                if isinstance(n, ast.Name):
                    assert n.id not in {"level", "batch"}, f"{node.name} uses the name {n.id}"
    assert seen == len(guarded)
    for name in ("level-4", "level-7", "level-8a"):
        level = make_level(name)
        spec, b, obs, mask, pl = synthetic(level, 16, 2)
        want = MO.make_oracle(spec).act(obs, mask)

        class Trap:
            def __getattr__(self, k):
                raise AssertionError("hidden state touched")
            __iter__ = __len__ = __getitem__ = __getattr__
        level.solutions, level.history, level.prefix_len = Trap(), Trap(), Trap()
        b.layout, b.goal, b.ore, b.ideal = Trap(), Trap(), Trap(), Trap()
        got = MO.make_oracle(spec).act(obs, mask)
        assert (got == want).all()


def test_the_random_policy_is_uniform_over_valid_placements_and_never_removes(no_game):
    level = make_level("level-4")
    spec, b, obs, mask, pl = synthetic(level, 32, 4)
    rp = MO.RandomPolicy(spec, seed=1)
    seen = torch.zeros(spec.n_actions)
    for _ in range(40):
        a = rp.act(obs, mask)
        assert mask[torch.arange(32), a].all()  # valid
        assert (a != spec.A_DONE).all() and (a < spec.remove_channel * spec.cells).all()  # placements only
        seen += torch.bincount(a, minlength=spec.n_actions)
    # empty mask except done: it says done
    m = torch.zeros_like(mask)
    m[:, -1] = True
    assert (MO.RandomPolicy(spec).act(obs, m) == spec.A_DONE).all()
    # same seed, same masks, same actions
    assert (MO.RandomPolicy(spec, 5).act(obs, mask) == MO.RandomPolicy(spec, 5).act(obs, mask)).all()
    # uniform: two valid anchors of one arena are equally likely (a rough check of the spread, not a significance test)
    one = torch.zeros(1, spec.n_actions, dtype=torch.bool)
    one[0, [10, 20, 30, 40]] = True
    counts = torch.bincount(torch.cat([MO.RandomPolicy(spec, s).act(obs[:1], one) for s in range(400)]), minlength=spec.n_actions)[[10, 20, 30, 40]]
    assert counts.min() > 60


def test_wilson_interval_of_zero_successes_has_an_upper_bound():
    lo, hi = MO.wilson(0, 16384)
    assert lo == 0.0 and 0.0002 < hi < 0.0003
    lo, hi = MO.wilson(50, 100)
    assert lo < 0.5 < hi


def test_demonstration_shards_round_trip(no_game, tmp_path):
    level = make_level("level-4")
    spec, b, obs, mask, pl = synthetic(level, 8, 6)
    oracle = MO.make_oracle(spec)
    rec = MO.DemoRecorder(spec, tmp_path, obs_dtype=np.float32)
    rec.begin_round(8)
    for t in range(spec.placement_steps):
        o = obs.clone().reshape(8, *spec.obs_shape)
        o[:, spec.C_TIME] = (spec.placement_steps - t) / spec.placement_steps
        o = o.reshape(8, -1)
        a = oracle.act(o, mask)
        rec.step(o, mask, a)
    rec.end_round(np.full(8, 18.0), np.ones(8, bool), np.full(8, 18.75), np.zeros(8))
    d = MO.load_demonstrations(tmp_path)
    assert d["obs"].shape[0] == d["action"].size == 8 * 5 and d["mask"].shape == (40, spec.n_actions)  # 4 placements and the done, per arena
    assert (d["action"][d["step"] == 4] == spec.A_DONE).all() and d["meta"]["level"] == "level-4" and d["meta"]["label"].startswith("ORACLE ONLY")
    assert d["mask"][np.arange(40), d["action"]].all()  # every demonstrated action was valid in its recorded mask
    assert (d["ep_length"] == 5).all() and rec.steps_written == 40


def test_every_complete_level_has_an_oracle_and_the_old_levels_do_not(no_game):
    assert set(MO.ORACLES) == set(LEVELS)
    for n in LEVELS:
        assert n in make_level(n).task.name


# ============================================================================================ game tests
def make_env(name, iid, n=24, **kw):
    return ArenaVecEnv(make_level(name, **kw), ArenaConfig(instance_ids=(iid,), arenas_per_instance=n, seed=0))


class Poisoned:
    """Replaces the level's hidden attributes by traps while the oracle acts."""

    def __init__(self, level, oracle):
        self.level, self.oracle = level, oracle
        self.plan_seconds = 0.0

    def __call__(self, obs, mask):
        class Trap:
            def __getattr__(self, k):
                raise AssertionError("the oracle touched hidden state")
            __iter__ = __len__ = __getitem__ = __getattr__
        keep = {k: getattr(self.level, k) for k in ("solutions", "history", "prefix_len", "assisted")}
        for k in keep:
            setattr(self.level, k, Trap())
        try:
            return self.oracle.act(obs, mask)
        finally:
            for k, val in keep.items():
                setattr(self.level, k, val)


@factorio
@pytest.mark.parametrize("name,iid", [("level-3u", 40), ("level-4", 41), ("level-5", 42), ("level-7", 43), ("level-8a", 44), ("level-8b", 45), ("level-9", 46),
                                      ("level-12a", 49)])
def test_oracle_reaches_the_levels_success_in_the_game_with_no_invalid_actions(name, iid):
    with make_env(name, iid, 24) as env:
        oracle = MO.make_oracle(env.spec)
        res = MO.run_batches(env, Poisoned(env.level, oracle), 24, seed=1)
        assert (res["invalid"] == 0).all() and oracle.invalid_plan_actions == 0 and all(r == "" for r in oracle.reasons), oracle.reasons
        assert res["success"].all(), res["value"]
        assert res["ideal"].min() > 0 and res["value"].mean() >= env.level.success_floor
        # the same arenas, a do-nothing policy: no success (the oracle's result is not a property of the arenas)
        none = MO.run_batches(env, lambda o, m: torch.full((o.shape[0],), env.spec.A_DONE), 24, seed=1)
        assert not none["success"].any() and (none["value"] == 0).all()


@factorio
def test_level_6_oracle_feeds_the_furnace_and_the_boiler_and_is_labelled_not_gate_ready():
    with make_env("level-6", 47, 24) as env:
        oracle = MO.make_oracle(env.spec)
        res = MO.run_batches(env, oracle, 24, seed=1)
        assert (res["invalid"] == 0).all() and res["success"] is None  # no gate on level 6
        assert res["value"].min() >= 30 and res["fuel"].all()  # furnace and boiler fuelled at the end


@factorio
def test_demonstrations_through_the_env_interface_are_successful_and_valid(tmp_path):
    with make_env("level-4", 48, 24) as env:
        oracle = MO.make_oracle(env.spec)
        rec = MO.collect_demonstrations(env, oracle, tmp_path, min_steps=100, seed=2)
        d = MO.load_demonstrations(tmp_path)
        assert rec.steps_written >= 100 and (d["ep_success"] == 1).all() and (d["ep_invalid"] == 0).all()
        assert d["mask"][np.arange(d["action"].size), d["action"]].all()
        assert (d["ep_length"] == 5).all()  # four placements and the done


# ============================================================================================ wave 2, slice T
def test_the_level_12a_oracle_plans_around_a_three_by_three_machine(no_game):
    level = make_level("level-12a")
    spec, b, obs, mask, pl = synthetic(level, 64, 9)
    oracle = MO.make_oracle(spec)
    assert type(oracle) is MO.Level12aOracle and oracle.optimal
    oracle.act(obs, mask)
    assert all(len(p) == 4 for p in oracle._plans) and not any(oracle.reasons) and oracle.invalid_plan_actions == 0
    # an arena with the plate chest walled in on three sides still gets a plan or an honest reason, never an invalid action
    m = mask.clone()
    for c, ch in enumerate(spec.channels):
        if spec.types[ch.entity] == "assembling-machine-1":
            m[0, c * spec.cells:(c + 1) * spec.cells] = False  # no machine can be placed in arena 0
    o2 = MO.make_oracle(spec)
    o2.act(obs, m)
    assert "no inserter-machine-inserter-chest" in o2.reasons[0] and o2.reasons[1] == ""


@factorio
def test_level_6_share_measure_is_gate_ready_the_oracle_passes_and_a_random_policy_cannot_score_without_the_boiler():
    with make_env("level-6", 47, 24, measure="share") as env:
        oracle = MO.make_oracle(env.spec)
        res = MO.run_batches(env, Poisoned(env.level, oracle), 24, seed=1)
        assert (res["invalid"] == 0).all() and res["success"] is not None and res["success"].all(), res["value"]  # gate-ready now
        assert res["value"].min() >= 0.95 and res["fuel"].all()
    with make_env("level-6", 48, 256, measure="share") as env:
        rnd = MO.run_batches(env, MO.RandomPolicy(env.spec, seed=3), 256, seed=2)
        fuel, v = rnd["fuel"], rnd["value"]
        assert (v[~fuel[:, 1]] == 0).all()  # a boiler that is never fuelled scores nothing, whatever the furnace does
        assert (v[v >= 0.95]).size == 0 or fuel[v >= 0.95].all()  # every full score fed both
        assert rnd["success"] is not None


def test_level_6_optimal_flag_follows_the_plans_of_the_last_call_and_is_not_stuck(no_game):
    level = make_level("level-6")
    spec, b, obs, mask, pl = synthetic(level, 8, 5)
    m = mask.clone()
    boiler = set(MO.View(spec, pl[0], mask[0].numpy()).goal(2))
    kind = MO.make_oracle(spec).kind("inserter")
    for d in range(4):                                     # arena 0 only: no inserter may drop into the boiler
        c = spec.channel_index(kind, d)
        for y in range(spec.H):
            for x in range(spec.W):
                if spec.drop_tile(kind, x, y, d) in boiler:
                    m[0, c * spec.cells + y * spec.W + x] = False
    oracle = MO.make_oracle(spec)
    assert oracle.optimal
    oracle.act(obs, m)
    assert oracle.notes[0] and not oracle.optimal and oracle._arena_optimal[0] is False and all(oracle._arena_optimal[1:])   # one arena fell back
    oracle.act(obs, mask)                                   # the next call plans every arena fully: the old code stayed False for the life of the object
    assert oracle.optimal and not any(oracle.notes)
    other = MO.make_oracle(spec)
    other.act(obs, m)
    assert not other.optimal and MO.make_oracle(spec).optimal


def test_t8_an_arena_that_makes_no_plan_does_not_inherit_the_last_arenas_optimality_or_note(no_game):
    """Issue 21, T8: the early return for a prefix-assisted arena came before the reset of ``_plan_optimal`` and ``_note``, so it reported what the
    arena planned just before it (here arena 0 falls back to a plan that is not optimal)."""
    level = make_level("level-6")
    spec, b, obs, mask, pl = synthetic(level, 8, 5)
    m = mask.clone()
    boiler = set(MO.View(spec, pl[0], mask[0].numpy()).goal(2))
    oracle = MO.make_oracle(spec)
    kind = oracle.kind("inserter")
    for d in range(4):                                     # arena 0 only: no inserter may drop into the boiler, so it falls back
        c = spec.channel_index(kind, d)
        for y in range(spec.H):
            for x in range(spec.W):
                if spec.drop_tile(kind, x, y, d) in boiler:
                    m[0, c * spec.cells + y * spec.W + x] = False
    p = pl.copy()
    p[1, spec.plane(f"occ:{kind}"), 4, 4] = 1.0            # arena 1 already holds something the agent built: it is not planned
    p[1, spec.plane("fixed"), 4, 4] = 0.0
    oracle.act(torch.from_numpy(p.reshape(8, -1)), m)
    assert oracle.notes[0] and oracle._arena_optimal[0] is False          # arena 0 fell back ...
    assert "prefix" in oracle.reasons[1]                                   # ... arena 1 made no plan ...
    assert oracle._arena_optimal[1] is True and oracle.notes[1] == ""      # ... and says nothing about the plan of arena 0 (False and its note before)
    assert oracle._arena_optimal[2] is True and not oracle.optimal         # the others are as before; the oracle as a whole is not optimal this call
