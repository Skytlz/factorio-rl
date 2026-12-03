"""The curriculum levels (factorio_rl/envs/micro_levels.py): generators (pure tests) and the game outcome of hand-written reference
solutions placed through the arena engine's own actions (``factorio`` tests; instance ids 40 - 49, clear of the 30 - 33 that the micro scripts take by default).

The reference solutions below are minimal and read only the observation (``obs`` planes and ``ArenaSpec`` geometry); they are not the
oracles of slice C.  ``level.solutions`` (the generator's own solution) is used only by the reverse-curriculum tests.
"""
import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from factorio_rl.envs import micro_env as _me
from factorio_rl.envs import micro_levels as ML
from factorio_rl.envs.micro_env import (ArenaConfig, ArenaSpec, ArenaVecEnv, Placement, expected_plates, make_level, sample_patches)

factorio = pytest.mark.factorio
COMPLETE = ("level-3u", "level-4", "level-5", "level-6", "level-8a", "level-8b", "level-9", "level-7")


@pytest.fixture
def no_game(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a pure test must not start the game")
    monkeypatch.setattr(_me, "FactorioInstance", boom)


def tiles_of(p):
    return ML.fp(p.entity, p.x, p.y, p.direction)


def power_network(poles, sources_rects, reach=2):
    """Poles (tiles) connected to each other by wire (<= 7.5) and to a source rect by supply area; -> set of poles in a powered network."""
    poles = list(poles)
    seen, todo = set(), [p for p in poles if any(ML.pole_covers(p, r, reach) for r in sources_rects)]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo += [q for q in poles if q not in seen and ML._wire(p, q) <= 7.5]
    return seen


def powered(network, rect):
    return any(ML.pole_covers(p, rect) for p in network)


def check_batch(level, n=64, seed=0):
    """Generic validity of a generated batch; -> the batch."""
    task = level.task
    spec = ArenaSpec(task)
    b = level.generate(np.random.default_rng(seed), n)
    S = task.size
    assert b.ore.shape == (n, S, S) and b.ore.dtype == np.uint8 and b.ore.max() <= 15
    assert len(b.layout) == n and b.ideal.shape == (n,) and (b.ideal > 0).all()
    if task.goal_planes:
        assert b.goal.shape == (n, task.goal_planes, S, S) and b.goal.dtype == np.float32
        assert set(np.unique(b.goal)) <= {0.0, 1.0} and (b.goal.reshape(n, task.goal_planes, -1).sum(-1) >= 1).all()
    else:
        assert b.goal is None
    allowed = set(task.vocab) | set(task.layout_entities) | set(task.fuel_entities)
    gap = max(4, spec.min_gap)
    inv = dict(task.inventory)
    for i in range(n):
        spec.check_layout(b.layout[i], gap)
        sol = level.solutions[i]
        used = {}
        for p in b.layout[i] + sol:
            assert p.entity in allowed, p
            for t in tiles_of(p):
                assert 0 <= t[0] < S and 0 <= t[1] < S, (p, t)
                assert t not in used, f"tile {t} used by {p} and {used[t]}"
                used[t] = p
                if b.blocked is not None:
                    assert not b.blocked[i, t[1], t[0]], f"{p} stands in water"
        for p in sol:
            assert p.entity in task.vocab and not p.agent
            spec.encode_action(p.entity, p.x, p.y, p.direction, p.variant)  # a legal channel and anchor
        for name in {p.entity for p in sol}:
            assert sum(p.entity == name for p in sol) <= inv.get(name, 0), (name, inv)
        assert len(sol) <= task.placement_steps
        assert all(p.agent is False for p in b.layout[i])
    return b


# ============================================================================================ pure tests
def test_the_registry_has_every_level_and_the_stubs_say_why(no_game):
    for name in COMPLETE:
        assert make_level(name).task.name == name
    for name, reason in ML.STUBS.items():
        with pytest.raises(NotImplementedError, match=name):
            make_level(name)
        assert len(reason) > 40
    assert set(ML.STUBS) == {"level-10", "level-11", "level-12", "level-13", "level-14", "level-15", "level-F1", "level-F2"}


@pytest.mark.parametrize("name", COMPLETE)
def test_every_level_generates_valid_reproducible_arenas(no_game, name):
    level = make_level(name)
    if name == "level-3u":
        level.compute_solutions = True
    b = check_batch(level, 96, 0)
    again = make_level(name)
    again.compute_solutions = name == "level-3u"
    b2 = again.generate(np.random.default_rng(0), 96)
    assert (b.ore == b2.ore).all() and b.layout == b2.layout and (b.ideal == b2.ideal).all()  # seeded and reproducible
    b3 = make_level(name).generate(np.random.default_rng(1), 96)
    assert b.layout != b3.layout or (b.ore != b3.ore).any()
    spec = ArenaSpec(level.task)
    assert spec.n_actions <= 0xFFFF and spec.A_DONE == spec.n_actions - 1


def test_level_3u_is_the_old_level_3_without_shaping(no_game):
    level = make_level("level-3u")
    t = level.task
    assert t.size == 12 and t.placement_steps == 4 and t.final_ticks == 3600 and not t.runs and not t.remove
    assert t.build_check == "ghost_revive" and t.free_fuel and t.goal_planes == 0 and t.vocab == tuple(n for n, _ in _me.LEVELS[3])
    assert t.inventory == _me.LEVELS[3]
    assert level.ideal == expected_plates(3600, via_inserter=True) == 14
    assert t.reward.source == "stored" and t.reward.item == "iron-plate" and t.reward.cost_weight == 0.0
    assert math.isclose(t.reward.scale / level.ideal, 0.1)  # reward = 0.1 * plates, as MicroConfig.reward_scale, no shaping term
    b = level.generate(np.random.default_rng(5), 200)
    assert (b.ore == sample_patches(np.random.default_rng(5), 200, 12)).all() and all(lay == [] for lay in b.layout)  # the old patches
    assert sum(ML.plan_burner_chain(b.ore[i], 12) is not None for i in range(200)) == 200  # every patch can be solved in principle
    assert [n for n in COMPLETE if make_level(n).task.build_check == "ghost_revive"] == ["level-3u"]  # the ruling: only 3u


def test_the_new_levels_use_the_players_build_rules_and_have_no_shaping(no_game):
    for name in COMPLETE[1:]:
        t = make_level(name).task
        assert t.build_check == "manual" and t.reward.cost_weight == 0.0 and t.reward.cost == ()
        assert t.reward.scale == 1.0 and t.remove
    assert make_level("level-6").task.free_fuel is False
    assert all(make_level(n).task.free_fuel for n in COMPLETE if n != "level-6")  # fuel is free until level 6


def test_levels_4_5_6_share_one_action_layout_and_8_belts_share_another(no_game):
    ch = {n: ArenaSpec(make_level(n).task).channels for n in ("level-4", "level-5", "level-6")}
    assert ch["level-4"] == ch["level-5"] == ch["level-6"]
    assert ArenaSpec(make_level("level-8a").task).channels == ArenaSpec(make_level("level-8b").task).channels

def test_level_4_geometry_comes_from_the_prototypes_and_power_covers_the_arena(no_game):
    level = make_level("level-4")
    b = check_batch(level, 200, 3)
    S = level.task.size
    heading = set()
    for i in range(200):
        sol, lay = level.solutions[i], b.layout[i]
        i1, fu, i2, ch = sol
        src = next(p for p in lay if p.items)
        assert (src.x, src.y) == tuple(np.argwhere(b.goal[i, 0])[0][::-1]) and src.items == (("iron-ore", 100),)
        assert ML.pickup_tile("inserter", i1.x, i1.y, i1.direction) == (src.x, src.y)
        assert ML.drop_tile("inserter", i1.x, i1.y, i1.direction) in tiles_of(fu)
        assert ML.pickup_tile("inserter", i2.x, i2.y, i2.direction) in tiles_of(fu)
        assert ML.drop_tile("inserter", i2.x, i2.y, i2.direction) == (ch.x, ch.y)
        heading.add(i1.direction)
        poles = [(p.x, p.y) for p in lay if p.entity == ML.POLE]
        eei = next(p for p in lay if p.role == "source")
        net = power_network(poles, [ML._rect(eei)])
        assert net == set(poles)  # every lattice pole is wired and the free source is in the network
        for y in range(S):
            for x in range(S):
                assert powered(net, (x, y, x, y)), f"tile {(x, y)} is not covered by a pole"
    assert heading == {0, 1, 2, 3}  # every orientation occurs
    assert math.isclose(level.ideal, 3600 / 192) and level.task.runs == ((8, 300),)


def test_level_5_cell_power_and_ore(no_game):
    level = make_level("level-5")
    b = check_batch(level, 200, 4)
    D = "electric-mining-drill"
    radius = _me.entity_info([D])[D].radius
    longest = 0
    for i in range(200):
        drill, fu, ins, ch = level.solutions[i][:4]
        poles = [(p.x, p.y) for p in level.solutions[i] if p.entity == ML.POLE]
        longest = max(longest, len(poles))
        assert len(poles) <= level.poles and ML.drop_tile(D, drill.x, drill.y, drill.direction) in tiles_of(fu)
        assert ML.pickup_tile("inserter", ins.x, ins.y, ins.direction) in tiles_of(fu)
        assert ML.drop_tile("inserter", ins.x, ins.y, ins.direction) == (ch.x, ch.y)
        cx, cy = drill.x + 1.5, drill.y + 1.5  # the mining area: tiles within the radius of the drill's centre
        area = [(x, y) for y in range(level.task.size) for x in range(level.task.size) if abs(x + 0.5 - cx) <= radius and abs(y + 0.5 - cy) <= radius]
        assert any(b.ore[i, y, x] > 0 for x, y in area)
        eei = next(p for p in b.layout[i] if p.role == "source")
        assert eei.x in (0, level.task.size - 2) or eei.y in (0, level.task.size - 2)  # at the arena edge
        net = power_network(poles, [ML._rect(eei)])
        assert net == set(poles) and powered(net, ML._rect(drill)) and powered(net, ML._rect(ins))
        assert b.goal[i, 0].sum() == 4  # the 2 x 2 source
    assert longest >= 2  # the sources are far enough that poles must be carried


def test_level_6_fuel_feed_numbers(no_game):
    level = make_level("level-6")
    b = check_batch(level, 200, 6)
    t = level.task
    assert t.free_fuel is False and t.reward.source == "smelted" and t.final_ticks >= 6000
    coal_ticks = 4e6 / 90e3 * 60
    assert sum(tk for _, tk in t.runs) > coal_ticks  # the pre-loaded coal is gone before the window
    assert math.isclose(level.ideal, t.final_ticks / 192)
    assert (sum(tk for _, tk in t.runs) + t.final_ticks) / 192 <= ML.item_stack("iron-ore")  # one stack of ore lasts the episode
    kinds = set()
    for i in range(200):
        chest = next(p for p in b.layout[i] if p.entity == ML.SCENERY_CHEST and p.items == (("coal", 200),))
        fu = next(p for p in b.layout[i] if p.entity == "stone-furnace")
        bo = next(p for p in b.layout[i] if p.entity == "boiler")
        assert fu.items == (("iron-ore", 50), ("coal", 1)) and bo.items == ()
        a, c = level.solutions[i]
        pairs = ((a, fu), (c, bo)) if ML.drop_tile("inserter", a.x, a.y, a.direction) in tiles_of(fu) else ((a, bo), (c, fu))
        for ins, target in pairs:
            assert ML.pickup_tile("inserter", ins.x, ins.y, ins.direction) == (chest.x, chest.y)
            assert ML.drop_tile("inserter", ins.x, ins.y, ins.direction) in tiles_of(target)
        kinds.add(bo.direction)
        assert b.goal[i, 0].sum() == 1 and b.goal[i, 1].sum() == 4 and b.goal[i, 2].sum() == 6
    assert kinds == {0, 1, 2, 3}
    with pytest.raises(NotImplementedError, match="measure='share'"):  # the default reward is plates smelted; the share is make_level("level-6", measure="share")
        level.share_of_window()
    spec = ArenaSpec(t)
    obs = np.zeros((2, spec.obs_dim), np.float32)
    assert level.fuel_report(spec, obs).shape == (2, 2) and not level.fuel_report(spec, obs).any()


def assert_route_connects(sol):
    """Every belt and underground piece of a solution hands its items on to the next piece (a straight underground pair in between)."""
    pieces = [p for p in sol if p.entity in ("transport-belt", "underground-belt")]
    for p, q in zip(pieces, pieces[1:]):
        dx, dy = ML.DIRV[p.direction]
        if p.entity == "underground-belt" and p.variant == "input":
            assert q.entity == "underground-belt" and q.variant == "output" and q.direction == p.direction
            k = abs(q.x - p.x) + abs(q.y - p.y)
            assert (q.x, q.y) == (p.x + k * dx, p.y + k * dy) and 2 <= k <= 5
        else:
            assert (q.x, q.y) == (p.x + dx, p.y + dy), (p, q)
            if q.entity == "underground-belt":
                assert q.variant == "input" and q.direction == p.direction  # an entrance is entered from behind


def bfs_belts(S, wall, a, b):
    """Shortest belt route from tile a to tile b over free tiles (independent of the generator): number of belts, or None."""
    from collections import deque
    seen, q = {a: 1}, deque([a])
    while q:
        x, y = q.popleft()
        if (x, y) == b:
            return seen[(x, y)]
        for dx, dy in ML.DIRV:
            n = (x + dx, y + dy)
            if 0 <= n[0] < S and 0 <= n[1] < S and n not in wall and n not in seen:
                seen[n] = seen[(x, y)] + 1
                q.append(n)
    return None


@pytest.mark.parametrize("name,lo,hi", [("level-8a", 3, 6), ("level-8b", 7, 10)])
def test_level_8_bands_runs_and_ideal(no_game, name, lo, hi):
    level = make_level(name)
    b = check_batch(level, 200, 8)
    S, t = level.task.size, level.task
    assert math.isclose(level.ideal, 60 * 0.790) and math.isclose(b.ideal[0], 47.4)  # one burner inserter, MICRO.md 13.1
    assert t.vocab == ML.BELTS and ArenaSpec(t).min_gap == 6 and t.fuel_entities == ("burner-inserter",) and t.free_fuel and t.reward.source == "flow" and t.runs[-1][0] == t.placement_steps
    dists, bends, detours = set(), 0, 0
    for i in range(200):
        lay = b.layout[i]
        P = tuple(np.argwhere(b.goal[i, 0])[0][::-1])
        T = tuple(np.argwhere(b.goal[i, 1])[0][::-1])
        ins = [p for p in lay if p.entity == "burner-inserter"]
        src = next(p for p in ins if ML.drop_tile("burner-inserter", p.x, p.y, p.direction) == P)
        snk = next(p for p in ins if ML.pickup_tile("burner-inserter", p.x, p.y, p.direction) == T)
        chest = next(p for p in lay if p.role == "sink")
        assert ML.drop_tile("burner-inserter", snk.x, snk.y, snk.direction) == (chest.x, chest.y)
        assert ML.pickup_tile("burner-inserter", src.x, src.y, src.direction) in {(p.x, p.y) for p in lay if p.items}
        d = abs(P[0] - T[0]) + abs(P[1] - T[1])
        assert lo <= d <= hi
        dists.add(d)
        wall = {t_ for p in lay for t_ in tiles_of(p)}
        sol = level.solutions[i]
        shortest = bfs_belts(S, wall - {P, T}, P, T)  # independent search
        assert d + 1 <= shortest == len(sol) <= t.placement_steps  # the solution is a shortest run (no scenery here: the Manhattan distance)
        assert lo <= shortest - 1 <= hi  # the band names the demanded run (shortest belts - 1)
        assert (sol[0].x, sol[0].y) == P and (sol[-1].x, sol[-1].y) == T
        detours += shortest > d + 1
        assert_route_connects(sol)
        bends += len({p.direction for p in sol}) > 1
        assert {p.entity for p in lay} == {"iron-chest", "burner-inserter"}  # no pole, no source: no electric network in the arena (MICRO.md 13.6)
    assert dists == set(range(lo, hi + 1)) and bends > 20  # all distances occur, and many runs have bends
    assert detours == 0  # no obstacles: the demanded run is the Manhattan distance
    assert (level.shortest_runs(b) == [len(sol) for sol in level.solutions]).all()


def test_the_reverse_curriculum_prefix_is_a_prefix_of_the_solution(no_game):
    for name in COMPLETE:
        plain = make_level(name)
        plain.compute_solutions = True if name == "level-3u" else False
        base = plain.generate(np.random.default_rng(2), 40)
        sols = plain.solutions
        for k in (1, 2, 9):
            lv = make_level(name, k=k, full_fraction=0.0)
            b = lv.generate(np.random.default_rng(2), 40)
            for i in range(40):
                sol, m = lv.solutions[i], max(0, len(lv.solutions[i]) - k)
                assert sol == sols[i]  # the same arenas as without the curriculum
                assert b.layout[i] == base.layout[i] + [replace(p, agent=True) for p in sol[:m]]
        full = make_level(name, k=1, full_fraction=1.0).generate(np.random.default_rng(2), 40)
        assert full.layout == base.layout  # full_fraction 1: never a prefix
        mixed = make_level(name, k=1, full_fraction=0.5).generate(np.random.default_rng(2), 400)
        n_pre = sum(any(p.agent for p in lay) for lay in mixed.layout)
        assert 120 < n_pre < 280  # about half the episodes start from a prefix

# ============================================================================================ game: reference solutions
# Each solver gets ``(spec, planes)`` of ONE arena (``[C, H, W]``, straight after reset) and returns a list of
# ``(entity, x, y, direction)``.  They are hand-written, minimal and read the observation only.
def occupied(spec, pl):
    occ = (pl[spec.plane("fixed")] > 0) | (pl[spec.plane("blocked")] > 0)
    for n in spec.types:
        occ |= pl[spec.plane(f"occ:{n}")] > 0
    return occ


def _inb(spec, t):
    return 0 <= t[0] < spec.W and 0 <= t[1] < spec.H


def _free(spec, occ, tiles, extra=()):
    return all(_inb(spec, t) and not occ[t[1], t[0]] and t not in extra for t in tiles)


def _out_chest(spec, occ, furnace_tiles, taken, ins, chest):
    """An inserter that picks from the furnace and a chest where it drops: the first free pair."""
    xs, ys = [t[0] for t in furnace_tiles], [t[1] for t in furnace_tiles]
    for ix in range(min(xs) - 1, max(xs) + 2):
        for iy in range(min(ys) - 1, max(ys) + 2):
            for d in range(4):
                if (ix, iy) in taken or not _free(spec, occ, [(ix, iy)], taken) or spec.pickup_tile(ins, ix, iy, d) not in furnace_tiles:
                    continue
                c = spec.drop_tile(ins, ix, iy, d)
                if c != (ix, iy) and _free(spec, occ, [c], taken | {(ix, iy)}):
                    return [(ins, ix, iy, d), (chest, c[0], c[1], 0)]
    return None


def ref_drill_chain(spec, pl, drill, ins, ore_levels=None):
    """Drill on the richest ore it can stand on, furnace on its drop tile, an inserter out of the furnace and a chest."""
    occ, ore = occupied(spec, pl), pl[spec.plane("ore")]
    w, h = spec.footprint(drill, 0)
    r = spec.info[drill].radius
    sites = []
    for y in range(spec.H - h + 1):
        for x in range(spec.W - w + 1):
            cx, cy = x + w / 2, y + h / 2
            amount = sum(ore[ty, tx] for ty in range(spec.H) for tx in range(spec.W) if abs(tx + .5 - cx) <= r and abs(ty + .5 - cy) <= r)
            if amount > 0:
                sites.append((-amount, y, x))
    for _, y, x in sorted(sites):
        for d in range(4):
            own = set(spec.tiles(drill, x, y, d))
            dt = spec.drop_tile(drill, x, y, d)
            if not _free(spec, occ, own) or dt in own or not _inb(spec, dt):
                continue
            for fy in (dt[1] - 1, dt[1]):
                for fx in (dt[0] - 1, dt[0]):
                    ft = spec.tiles("stone-furnace", fx, fy, 0)
                    if not _free(spec, occ, ft, own):
                        continue
                    rest = _out_chest(spec, occ, ft, own | set(ft), ins, "wooden-chest")
                    if rest:
                        return [(drill, x, y, d), ("stone-furnace", fx, fy, 0)] + rest
    return None


def ref_source_chain(spec, pl):
    """Level 4: from the source chest (goal plane 0): inserter, furnace on its drop tile, inserter, chest."""
    occ = occupied(spec, pl)
    sy, sx = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    for f in range(4):
        ix, iy = sx + ML.DIRV[f][0], sy + ML.DIRV[f][1]
        d = (f + 2) % 4
        if not _free(spec, occ, [(ix, iy)]):
            continue
        assert spec.pickup_tile("inserter", ix, iy, d) == (sx, sy)
        dt = spec.drop_tile("inserter", ix, iy, d)
        for fy in (dt[1] - 1, dt[1]):
            for fx in (dt[0] - 1, dt[0]):
                ft = spec.tiles("stone-furnace", fx, fy, 0)
                if not _free(spec, occ, ft, {(ix, iy)}):
                    continue
                rest = _out_chest(spec, occ, ft, set(ft) | {(ix, iy)}, "inserter", "wooden-chest")
                if rest:
                    return [("inserter", ix, iy, d), ("stone-furnace", fx, fy, 0)] + rest
    return None


def ref_poles(spec, pl, occ_extra, targets):
    """Small poles: one that covers every rectangle in ``targets``, then a chain toward the free source (goal plane 0)."""
    occ = occupied(spec, pl)
    for t in occ_extra:
        occ[t[1], t[0]] = True
    gy, gx = np.nonzero(pl[spec.plane("goal:0")] > 0)
    src = (gx.min(), gy.min(), gx.max(), gy.max())
    cands = [(x, y) for y in range(spec.H) for x in range(spec.W) if not occ[y, x] and all(ML.pole_covers((x, y), r) for r in targets)]
    cur = cands[0]
    out = [cur]
    while not ML.pole_covers(cur, src):
        occ[cur[1], cur[0]] = True
        options = [(x, y) for y in range(spec.H) for x in range(spec.W) if not occ[y, x] and ML._wire(cur, (x, y)) <= 7.4]
        cur = min(options, key=lambda t: ML._wire(t, ((src[0] + src[2]) / 2, (src[1] + src[3]) / 2)))
        out.append(cur)
        assert len(out) <= 8
    return [(ML.POLE, x, y, 0) for x, y in out]


def ref_level3u(spec, pl):
    return ref_drill_chain(spec, pl, "burner-mining-drill", "burner-inserter")


def ref_level4(spec, pl):
    return ref_source_chain(spec, pl)


def ref_level5(spec, pl, power=True):
    plan = ref_drill_chain(spec, pl, "electric-mining-drill", "inserter")
    (_, dx, dy, dd), _, (_, ix, iy, _), _ = plan
    taken = {t for e in plan for t in spec.tiles(e[0], e[1], e[2], e[3])}
    poles = ref_poles(spec, pl, taken, [(dx, dy, dx + 2, dy + 2), (ix, iy, ix, iy)])
    return plan + (poles if power else [])


def ref_level6(spec, pl, furnace=True, boiler=True):
    occ = occupied(spec, pl)
    cy, cx = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    plan = []
    for goal, wanted in ((1, furnace), (2, boiler)):
        tiles = {(int(x), int(y)) for y, x in np.argwhere(pl[spec.plane(f"goal:{goal}")] > 0)}
        for f in range(4):
            ix, iy = cx + ML.DIRV[f][0], cy + ML.DIRV[f][1]
            d = (f + 2) % 4
            if _free(spec, occ, [(ix, iy)]) and spec.drop_tile("inserter", ix, iy, d) in tiles:
                if wanted:
                    plan.append(("inserter", ix, iy, d))
                break
        else:
            return None
    return plan


def ref_level8(spec, pl, skip_last=False):
    from collections import deque
    occ = occupied(spec, pl)
    py, px = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    ty, tx = np.argwhere(pl[spec.plane("goal:1")] > 0)[0]
    P, T = (int(px), int(py)), (int(tx), int(ty))
    prev, q = {P: None}, deque([P])
    while q:
        c = q.popleft()
        for m, (dx, dy) in enumerate(ML.DIRV):
            n = (c[0] + dx, c[1] + dy)
            if _inb(spec, n) and n not in prev and (n in (P, T) or not occ[n[1], n[0]]):
                prev[n] = (c, m)
                q.append(n)
    if T not in prev:
        return None
    path, c = [T], T
    while prev[c]:
        c = prev[c][0]
        path.append(c)
    path.reverse()
    plan = []
    for i, (x, y) in enumerate(path):
        d = prev[path[i + 1]][1] if i + 1 < len(path) else prev[T][1]
        plan.append(("transport-belt", x, y, d))
    return plan[:-1] if skip_last else plan

# ============================================================================================ game: tests
def make_env(name, iid, n=24, **kw):
    return ArenaVecEnv(make_level(name, **kw), ArenaConfig(instance_ids=(iid,), arenas_per_instance=n, seed=0))


def play(env, mask, plans, check=True):
    """Place ``plans`` (``[(entity, x, y, direction[, variant])]`` per arena) one step at a time, asserting that every action is valid in
    the mask, then ``done``; -> (info of the last step, reward of the last step)."""
    spec, N = env.spec, env.num_envs
    acts = [[spec.encode_action(*e) for e in plan] for plan in plans]
    for t in range(spec.placement_steps):
        a = torch.tensor([ac[t] if t < len(ac) else spec.A_DONE for ac in acts])
        if check:
            bad = (~mask[torch.arange(N), a]).nonzero().flatten().tolist()
            assert not bad, f"actions masked invalid in arenas {bad} at step {t}: {[spec.describe_action(int(a[i])) for i in bad[:3]]}"
        obs, mask, r, done, info = env.step(a)
        if done.all():
            return info, r
    raise AssertionError("the episode did not end")


def reference(env, solver, seed=0, edit=None, **kw):
    spec = env.spec
    obs, mask = env.reset(seed=seed)
    pl = spec.unflatten(obs).numpy()
    plans = [solver(spec, pl[i], **kw) for i in range(env.num_envs)]
    assert all(p is not None for p in plans), [i for i, p in enumerate(plans) if p is None]
    if edit:
        plans = [edit(spec, p) for p in plans]
    info, r = play(env, mask, plans)
    return info["episodes"], r, plans, info


def values(eps):
    return [e["value"] for e in eps]


def do_nothing(env):
    obs, mask = env.reset(seed=3)
    return play(env, mask, [[] for _ in range(env.num_envs)])[0]["episodes"]


def prefix_check(env, ks=(0, 1, 2)):
    """The pre-placed prefix of the generator's solution is valid under the mask at every k: the rest of the solution is valid in
    the mask on the prefixed arena, and the outcome is the one of the full solution."""
    level, N = env.level, env.num_envs
    level.full_fraction = 0.0
    out = {}
    try:
        for k in (*ks, 99):
            level.set_k(k, test_only_full_solution=(k == 0))
            obs, mask = env.reset(seed=11)
            sols = level.solutions
            plans = [[(p.entity, p.x, p.y, p.direction, p.variant) for p in s[max(0, len(s) - k):]] for s in sols]
            eps = play(env, mask, plans)[0]["episodes"]
            out[k] = values(eps)
            assert all(e["invalid"] == 0 for e in eps)
    finally:
        level.set_k(None)
    for k in ks:
        assert out[k] == out[99], (k, out[k][:6], out[99][:6])
    assert min(out[99]) > 0  # the generator's own solution scores in every arena
    return out[99]


@factorio
def test_level_3u_reference_reproduces_the_old_oracle_and_the_traps_score_zero():
    with make_env("level-3u", 40, 32) as env:
        eps, r, plans, _ = reference(env, ref_level3u)
        assert values(eps) == [14.0] * 32 and all(e["invalid"] == 0 for e in eps)  # expected_plates(3600, via_inserter=True): the old oracle's 14
        assert np.allclose(r.numpy(), 0.1 * 14)  # the old reward 0.1 * plates, no shaping term
        assert values(do_nothing(env)) == [0.0] * 32
        eps, r, _, _ = reference(env, ref_level3u, edit=lambda s, p: p[2:])  # only the sink side: inserter and chest
        assert values(eps) == [0.0] * 32 and np.allclose(r.numpy(), 0)
        eps, r, _, _ = reference(env, ref_level3u, edit=lambda s, p: p[:2])  # drill and furnace, plates stay in the furnace
        assert values(eps) == [0.0] * 32
    with make_env("level-3u", 41, 32, k=2, full_fraction=0.0, compute_solutions=True) as env:
        assert set(prefix_check(env, (0, 1, 2, 3))) == {14.0}


@factorio
def test_level_4_reference_outcome_and_traps():
    with make_env("level-4", 42, 32) as env:
        eps, r, plans, _ = reference(env, ref_level4)
        v = values(eps)
        assert set(v) <= {18.0, 19.0}, v  # a furnace that never waits makes one plate per 192 ticks: 3600 / 192 = 18.75, so 18 or 19 in a window
        assert np.mean(v) / env.level.ideal >= 0.95 and all(e["invalid"] == 0 for e in eps)  # 18 of 18.75 is one plate of quantisation
        assert np.allclose(r.numpy(), np.array(v) / 18.75)
        assert values(do_nothing(env)) == [0.0] * 32
        assert values(reference(env, ref_level4, edit=lambda s, p: p[2:])[0]) == [0.0] * 32  # only the sink-side inserter and chest
        assert values(reference(env, ref_level4, edit=lambda s, p: p[:3])[0]) == [0.0] * 32  # no chest: plates stay in the furnace
        ore_to_chest = lambda s, p: [p[0], ("wooden-chest", *s.drop_tile(p[0][0], p[0][1], p[0][2], p[0][3]), 0)]  # noqa: E731
        assert values(reference(env, ref_level4, edit=ore_to_chest)[0]) == [0.0] * 32  # ore in the agent's chest is not plates
        assert min(prefix_check(env, (0, 1, 2, 3))) >= 18


@factorio
def test_level_5_reference_outcome_and_traps():
    with make_env("level-5", 43, 24) as env:
        eps, r, plans, _ = reference(env, ref_level5)
        v = values(eps)
        assert set(v) <= {18.0, 19.0}, v
        assert np.mean(v) / env.level.ideal >= 0.97 and all(e["invalid"] == 0 for e in eps)
        assert max(len([e for e in p if e[0] == ML.POLE]) for p in plans) >= 2
        assert values(do_nothing(env)) == [0.0] * 24
        assert values(reference(env, ref_level5, power=False)[0]) == [0.0] * 24  # no power, no plates
        def drill_to_chest(s, p):
            return [p[0], ("wooden-chest", *s.drop_tile(p[0][0], p[0][1], p[0][2], p[0][3]), 0)] + [e for e in p if e[0] == ML.POLE]
        assert values(reference(env, ref_level5, edit=drill_to_chest)[0]) == [0.0] * 24  # ore in the chest is not plates
        assert values(reference(env, ref_level5, edit=lambda s, p: [e for e in p if e[0] != "inserter"])[0]) == [0.0] * 24
        assert min(prefix_check(env, (0, 1, 2, 5))) >= 18


@factorio
def test_level_6_reference_outcome_and_what_the_measure_cannot_see():
    with make_env("level-6", 44, 24) as env:
        eps, r, plans, info = reference(env, ref_level6)
        v = values(eps)
        assert set(v) <= {31.0, 32.0}, v  # 6000 / 192 = 31.25
        assert np.mean(v) / env.level.ideal >= 0.97 and all(e["invalid"] == 0 for e in eps)
        assert env.level.fuel_report(env.spec, info["final_obs"].numpy()).all()  # furnace and boiler both hold coal at the end
        assert values(do_nothing(env)) == [0.0] * 24  # the pre-loaded coal is used up before the window
        eps, _, _, info = reference(env, ref_level6, furnace=False)
        assert values(eps) == [0.0] * 24 and env.level.fuel_report(env.spec, info["final_obs"].numpy())[:, 1].all()  # only the boiler fed
        eps, _, _, info = reference(env, ref_level6, boiler=False)
        rep = env.level.fuel_report(env.spec, info["final_obs"].numpy())
        # the known gap of the measure: a furnace-only feed scores like the full one while the boiler stays empty
        assert set(values(eps)) <= {31.0, 32.0} and rep[:, 0].all() and not rep[:, 1].any()
        assert min(prefix_check(env, (0, 1))) >= 31


@factorio
@pytest.mark.parametrize("name,iid", [("level-8a", 45), ("level-8b", 46)])
def test_level_8_reference_flow_and_traps(name, iid):
    with make_env(name, iid, 24) as env:
        eps, r, plans, _ = reference(env, ref_level8)
        v = values(eps)
        assert set(v) <= {47.0, 48.0}, v  # one burner inserter: 0.790 items/s, 47.4 items per minute
        assert np.mean(v) / env.level.ideal >= 0.98 and all(e["invalid"] == 0 for e in eps)
        assert np.allclose(r.numpy(), np.array(v) / env.level.ideal)
        assert values(do_nothing(env)) == [0.0] * 24
        assert values(reference(env, ref_level8, skip_last=True)[0]) == [0.0] * 24  # one belt short of the sink
        assert values(reference(env, ref_level8, edit=lambda s, p: p[:1] + p[2:])[0]) == [0.0] * 24  # a gap in the run
        back = lambda s, p: [(e[0], e[1], e[2], (e[3] + 2) % 4) for e in p]  # noqa: E731
        assert values(reference(env, ref_level8, edit=back)[0]) == [0.0] * 24  # every belt turned round
        assert min(prefix_check(env, (0, 1, 3))) >= 46

# ============================================================================================ level 9
def route_hops(S, wall, P, T, hop_max=4, hop_cost=8):
    """Cheapest belt route from tile P to tile T with underground hops over up to ``hop_max`` tiles (independent of the generator): a
    belt costs 1, a hop (a pair of undergrounds) ``hop_cost``, so hops are used only where they save a detour.
    -> ``[(entity, x, y, direction[, variant])]`` or None."""
    import heapq
    start = (P, None, False)
    prev, best, heap = {start: None}, {start: 0}, [(0, 0, start)]

    def on_path(node, tile):  # a route never stands on the same tile twice (a belt cannot cross itself)
        while node is not None:
            if node[0] == tile:
                return True
            node = prev[node][0] if prev[node] else None
        return False
    n_push, goal = 0, None
    while heap:
        cost, _, node = heapq.heappop(heap)
        if cost > best[node]:
            continue
        (t, h, via) = node
        if t == T and not via:
            goal = node
            break
        moves = []
        for m, (dx, dy) in enumerate(ML.DIRV):
            n = (t[0] + dx, t[1] + dy)
            if (not via or m == h) and 0 <= n[0] < S and 0 <= n[1] < S and (n not in wall or n == T) and not on_path(node, n):
                moves.append(((n, m, False), 1, "step", m))
        if h is not None and not via:
            dx, dy = ML.DIRV[h]
            for k in range(2, hop_max + 2):
                e = (t[0] + k * dx, t[1] + k * dy)
                if 0 <= e[0] < S and 0 <= e[1] < S and e not in wall and not on_path(node, e):
                    moves.append(((e, h, True), hop_cost, "hop", h))
        for nn, c, kind, m in moves:
            if cost + c < best.get(nn, 1e9):
                best[nn], prev[nn] = cost + c, (node, kind, m)
                n_push += 1
                heapq.heappush(heap, (cost + c, n_push, nn))
    if goal is None:
        return None
    chain, node = [], goal
    while node is not None:
        chain.append(node)
        node = prev[node][0] if prev[node] else None
    chain.reverse()
    plan = []
    for i, (t, h, via) in enumerate(chain):
        nxt = prev[chain[i + 1]] if i + 1 < len(chain) else None
        if via:
            plan.append(("underground-belt", t[0], t[1], h, "output"))
        elif nxt and nxt[1] == "hop":
            plan.append(("underground-belt", t[0], t[1], nxt[2], "input"))
        else:
            plan.append(("transport-belt", t[0], t[1], nxt[2] if nxt else h))
    return plan


def ref_level9(spec, pl, skip_exit=False):
    occ = occupied(spec, pl)
    py, px = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    ty, tx = np.argwhere(pl[spec.plane("goal:1")] > 0)[0]
    P, T = (int(px), int(py)), (int(tx), int(ty))
    wall = {(x, y) for y in range(spec.H) for x in range(spec.W) if occ[y, x]} - {P, T}
    plan = route_hops(spec.W, wall, P, T, hop_max=4)
    if plan is not None and skip_exit:
        plan = [e for e in plan if e[-1] != "output"]
    return plan


def test_level_9_barrier_hop_and_solvability(no_game):
    level = make_level("level-9")
    b = check_batch(level, 200, 9)
    S, t = level.task.size, level.task
    assert level.max_water == 4 and t.vocab == ML.BELTS and ArenaSpec(t).min_gap == 6
    assert dict(t.inventory)["underground-belt"] == 4 and t.placement_steps == 32
    widths, hops = set(), 0
    for i in range(200):
        wall_tiles = {t_ for p in b.layout[i] for t_ in tiles_of(p)} | {(x, y) for y, x in np.argwhere(b.blocked[i])}
        P = tuple(np.argwhere(b.goal[i, 0])[0][::-1])
        T = tuple(np.argwhere(b.goal[i, 1])[0][::-1])
        sol = level.solutions[i]
        ug = [p for p in sol if p.entity == "underground-belt"]
        assert_route_connects(sol)
        assert [p.variant for p in ug] in (["input", "output"], ["input", "output"] * 2)  # one pair, or two where a wall made it cheaper
        width, covered = int(b.blocked[i].sum() // S), False
        for j in range(0, len(ug), 2):
            a_, b_ = ug[j], ug[j + 1]
            assert a_.direction == b_.direction
            gap = abs(b_.x - a_.x) + abs(b_.y - a_.y) - 1
            assert 1 <= gap <= 4
            between = [(a_.x + (k + 1) * ML.DIRV[a_.direction][0], a_.y + (k + 1) * ML.DIRV[a_.direction][1]) for k in range(gap)]
            covered |= sum(b.blocked[i, y, x] for x, y in between) == width and gap >= width  # the whole strip lies under this hop
        assert covered
        widths.add(width)
        plan = route_hops(S, wall_tiles - {P, T}, P, T)  # an independent search with hops finds a route
        assert plan is not None and any(e[0] == "underground-belt" for e in plan)
        assert route_hops(S, wall_tiles - {P, T}, P, T, hop_max=0) is None  # without a hop there is none: the barrier forces the hop
        hops += 1
    assert widths == {1, 2, 3, 4}


@factorio
def test_level_9_reference_hops_the_barrier():
    with make_env("level-9", 47, 24) as env:
        eps, r, plans, _ = reference(env, ref_level9)
        v = values(eps)
        assert set(v) <= {47.0, 48.0}, v
        assert np.mean(v) / env.level.ideal >= 0.98 and all(e["invalid"] == 0 for e in eps)
        assert all(sum(e[0] == "underground-belt" for e in p) == 2 for p in plans)
        assert values(do_nothing(env)) == [0.0] * 24
        assert values(reference(env, ref_level9, skip_exit=True)[0]) == [0.0] * 24  # an entrance without its exit carries nothing over
        assert min(prefix_check(env, (0, 1, 3))) >= 46

# ============================================================================================ level 7
def ref_level7(spec, pl, skip_last=False, belts=True, drill=True):
    limit = int(spec.counts[spec.types.index("transport-belt")])
    from collections import deque
    occ = occupied(spec, pl)
    ore = pl[spec.plane("ore")]
    ty, tx = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    T = (int(tx), int(ty))
    D = "electric-mining-drill"
    r = spec.info[D].radius
    sites = []
    for y in range(spec.H - 2):
        for x in range(spec.W - 2):
            amount = sum(ore[j, i] for j in range(spec.H) for i in range(spec.W) if abs(i + .5 - x - 1.5) <= r and abs(j + .5 - y - 1.5) <= r)
            if amount > 0 and not occ[y:y + 3, x:x + 3].any():
                sites.append((-amount, y, x))
    for _, y, x in sorted(sites):
        for d in range(4):
            own = set(spec.tiles(D, x, y, d))
            P = spec.drop_tile(D, x, y, d)
            if not _inb(spec, P) or P in own or occ[P[1], P[0]] or P == T:
                continue
            prev, q = {P: None}, deque([P])
            while q:
                c = q.popleft()
                for m, (dx, dy) in enumerate(ML.DIRV):
                    n = (c[0] + dx, c[1] + dy)
                    if _inb(spec, n) and n not in prev and n not in own and (n == T or not occ[n[1], n[0]]):
                        prev[n] = (c, m)
                        q.append(n)
            if T not in prev:
                continue
            path, c = [T], T
            while prev[c]:
                c = prev[c][0]
                path.append(c)
            path.reverse()
            if len(path) > limit:
                continue
            plan = [("transport-belt", p[0], p[1], prev[path[i + 1]][1] if i + 1 < len(path) else prev[T][1]) for i, p in enumerate(path)]
            plan = plan[:-1] if skip_last else plan
            return ([(D, x, y, d)] if drill else []) + (plan if belts else [])
    return None


def test_level_7_geometry_and_the_drill_cannot_drop_on_the_sink(no_game):
    level = make_level("level-7")
    b = check_batch(level, 200, 7)
    S, t = level.task.size, level.task
    D = "electric-mining-drill"
    r = _me.entity_info([D])[D].radius
    assert math.isclose(level.ideal, 30.0) and t.reward.source == "flow" and t.reward.item == "iron-ore"  # 3600 / 120 ticks per ore
    assert t.vocab[:3] == ML.BELTS and ArenaSpec(t).channels[:len(ArenaSpec(make_level("level-8a").task).channels)] == ArenaSpec(make_level("level-8a").task).channels
    for i in range(200):
        drill, belts = level.solutions[i][0], level.solutions[i][1:]
        assert_route_connects(belts)
        T = tuple(np.argwhere(b.goal[i, 0])[0][::-1])
        assert ML.drop_tile(D, drill.x, drill.y, drill.direction) == (belts[0].x, belts[0].y) and (belts[-1].x, belts[-1].y) == T
        assert 3 + 1 <= len(belts) <= 8 + 1
        ins = next(p for p in b.layout[i] if p.entity == "inserter")
        sink = next(p for p in b.layout[i] if p.role == "sink")
        assert ML.pickup_tile("inserter", ins.x, ins.y, ins.direction) == T and ML.drop_tile("inserter", ins.x, ins.y, ins.direction) == (sink.x, sink.y)
        ys, xs = np.nonzero(b.ore[i])
        has_ore = lambda ax, ay: bool(np.any((abs(xs + .5 - ax - 1.5) <= r) & (abs(ys + .5 - ay - 1.5) <= r)))  # noqa: E731
        assert has_ore(drill.x, drill.y)
        for ax in range(S - 2):
            for ay in range(S - 2):
                for d in range(4):
                    if has_ore(ax, ay):
                        assert ML.drop_tile(D, ax, ay, d) not in {T, (ins.x, ins.y), (sink.x, sink.y)}  # no shortcut onto the sink


@factorio
def test_level_7_reference_ore_flow_and_traps():
    with make_env("level-7", 48, 24) as env:
        eps, r, plans, _ = reference(env, ref_level7)
        v = values(eps)
        assert set(v) <= {29.0, 30.0, 31.0}, v  # one ore per 120 ticks: 30 per minute
        assert np.mean(v) / env.level.ideal >= 0.97 and all(e["invalid"] == 0 for e in eps)
        assert values(do_nothing(env)) == [0.0] * 24
        assert values(reference(env, ref_level7, skip_last=True)[0]) == [0.0] * 24  # one belt short
        assert values(reference(env, ref_level7, drill=False)[0]) == [0.0] * 24  # belts without a drill
        assert values(reference(env, ref_level7, belts=False)[0]) == [0.0] * 24  # a drill that drops on the ground
        assert min(prefix_check(env, (0, 1, 3))) >= 29


# ---- review fixes: the reverse-curriculum guards, success measures, gates, shortest runs
def test_k_below_one_is_refused_and_prefix_bookkeeping_is_per_batch(no_game):
    for name in COMPLETE:
        for k in (0, -1):
            with pytest.raises(ValueError, match="k="):
                make_level(name, k=k)
        lv = make_level(name)
        with pytest.raises(ValueError):
            lv.set_k(0)
        lv.set_k(0, test_only_full_solution=True)  # the explicit, differently named switch for tests
        lv.set_k(None)
    lv = make_level("level-4", k=1, full_fraction=0.5)
    b1 = lv.generate(np.random.default_rng(0), 64)
    assert lv.assisted and b1.assisted and 0 < int((lv.prefix_len > 0).sum()) < 64 and len(b1.prefix_len) == 64
    for i in range(64):  # the prefix length is what was pre-placed as agent entities
        assert sum(p.agent for p in b1.layout[i]) == b1.prefix_len[i] == (len(b1.solutions[i]) - 1) * (b1.prefix_len[i] > 0)
    sols1 = b1.solutions
    b2 = lv.generate(np.random.default_rng(1), 64)  # "the next batch": level.solutions now describes b2
    assert lv.solutions is b2.solutions and lv.solutions != sols1
    assert lv.history[-2].solutions is sols1 and lv.history[-2].batch_id + 1 == lv.history[-1].batch_id == b2.batch_id
    lv.set_k(None)
    b3 = lv.generate(np.random.default_rng(2), 8)
    assert not lv.assisted and not b3.assisted and not b3.prefix_len.any()


def test_success_is_a_floor_of_the_ideal_and_refuses_assistance(no_game):
    floors = {"level-3u": 13, "level-4": 17, "level-5": 17, "level-6": 30, "level-7": 29, "level-8a": 46, "level-8b": 46, "level-9": 46}
    for name in COMPLETE:
        lv = make_level(name)
        assert lv.success_floor == floors[name] == int(np.floor(lv.ideal)) - 1
        assert lv.success(floors[name]) and not lv.success(floors[name] - 1)
        assert list(lv.success(np.array([0.0, floors[name] + 1.0]))) == [False, True]
        assert lv.gate_ready == (name != "level-6")
        with pytest.raises(RuntimeError, match="k=1"):
            make_level(name, k=1).success(floors[name])
        with pytest.raises(RuntimeError, match="k=1"):
            make_level(name, k=1).success_rate([floors[name]])
        with pytest.raises(RuntimeError, match="k=1"):
            make_level(name, k=1).evaluating()
        if name != "level-6":
            assert lv.success_rate([floors[name], floors[name], 0, floors[name]]) == 0.75
    with pytest.raises(RuntimeError, match="gate-ready"):
        make_level("level-6").success_rate([31, 31])


def test_level_6_solution_ends_with_the_measured_furnace_feed(no_game):
    level = make_level("level-6")
    b = check_batch(level, 100, 6)
    for i in range(100):
        furnace = next(p for p in b.layout[i] if p.entity == "stone-furnace")
        last = level.solutions[i][-1]
        assert ML.drop_tile("inserter", last.x, last.y, last.direction) in tiles_of(furnace)  # the last entity feeds the furnace
        first = level.solutions[i][0]
        assert ML.drop_tile("inserter", first.x, first.y, first.direction) not in tiles_of(furnace)


def test_level_7_shortest_run_over_all_legal_drill_positions(no_game):
    level = make_level("level-7")
    b = level.generate(np.random.default_rng(8), 150)
    sr, gen = level.shortest_runs(b), np.array([len(s) - 1 for s in level.solutions])  # belts of the generator's route
    assert (sr > 0).all() and (sr <= gen).all() and (sr < gen).mean() > 0.9  # the demanded run is shorter than the generator's
    assert sr.min() == 2 and sr.max() <= 9


def test_level_9_hop_cannot_be_avoided_and_shortest_run_is_at_most_the_generators(no_game):
    level = make_level("level-9")
    b = level.generate(np.random.default_rng(9), 100)
    sr = level.shortest_runs(b)
    assert (sr > 0).all() and (sr <= [len(s) for s in level.solutions]).mean() > 0.97  # the cheapest route is not longer (hops cost 8 belts: rarely it differs)
    assert all(level._belt_goal_search(b, i, 0) is None for i in range(100))  # without an underground pair there is no route
    hops = [sum(e[0] == "underground-belt" for e in level._belt_goal_search(b, i, 4)) // 2 for i in range(100)]
    assert min(hops) >= 1 and sum(h == 1 for h in hops) > 90  # one hop over the water (a second one only where it beats a detour)


@factorio
def test_a_k1_prefix_with_a_do_nothing_policy_scores_zero_at_every_level():
    """The last solution entity is always one the measure depends on, so a policy that places nothing gets no credit from the prefix."""
    for name in COMPLETE:
        with make_env(name, 49, 16, k=1, full_fraction=0.0) as env:
            eps = do_nothing(env)
            assert env.level.assisted and values(eps) == [0.0] * 16, (name, values(eps))


def test_the_belt_bands_hold_without_scenery_and_the_slack_is_wide(no_game):
    for name, lo, hi in (("level-8a", 3, 6), ("level-8b", 7, 10)):
        lv = make_level(name)
        b = lv.generate(np.random.default_rng(12), 300)
        run = lv.shortest_runs(b) - 1  # the demanded run: fewest belts - 1
        assert run.min() >= lo and run.max() <= hi and set(run) == set(range(lo, hi + 1))
        assert max(len(s) for s in lv.solutions) <= hi + 1 and lv.task.placement_steps - max(len(s) for s in lv.solutions) >= 5  # slack
        assert not any(p.entity in (ML.POLE, ML.SOURCE) for lay in b.layout for p in lay)


def test_the_evaluation_guard_covers_batches_generated_under_an_old_k(no_game):
    lv = make_level("level-8a", k=1, full_fraction=0.0)
    b = lv.generate(np.random.default_rng(0), 16)
    assert lv.assisted and b.prefix_len.all()
    lv.set_k(None)  # k is None again, but the batch above (and the one an automatic reset would queue) was made under k=1
    with pytest.raises(RuntimeError, match="prefix-assisted"):
        lv.success_rate([51.0] * 16)
    with pytest.raises(RuntimeError, match="prefix-assisted"):
        lv.success([51.0] * 16)
    with pytest.raises(RuntimeError, match="prefix_len"):
        lv.success_rate([51.0] * 16, batch=b)  # the batch form checks the episodes actually scored
    b2 = lv.generate(np.random.default_rng(1), 16)  # one fresh k=None batch: history[-2] is still the assisted one
    assert not b2.prefix_len.any()
    with pytest.raises(RuntimeError, match="prefix-assisted"):
        lv.success_rate([51.0] * 16)
    assert lv.success_rate([51.0] * 16, batch=b2) == 1.0  # ... but the batch form is exact
    lv.generate(np.random.default_rng(2), 16)  # two fresh batches: the fallback guard clears
    assert lv.success_rate([51.0] * 16) == 1.0
    assert lv.success_rate([51.0] * 8 + [0.0] * 8, batch=b2) == 0.5


def test_the_guard_refuses_pooled_values_and_mismatched_batches(no_game):
    lv = make_level("level-8a", k=1, full_fraction=0.0)
    a = lv.generate(np.random.default_rng(0), 8)
    lv.set_k(None)
    c1 = lv.generate(np.random.default_rng(1), 8)
    c2 = lv.generate(np.random.default_rng(2), 8)
    c3 = lv.generate(np.random.default_rng(3), 8)
    pooled = [51.0] * 32  # the assisted batch and three clean ones, pooled
    with pytest.raises(RuntimeError, match="exceed"):
        lv.success_rate(pooled)
    with pytest.raises(RuntimeError, match="exceed"):
        lv.success_rate([51.0] * 25)  # one more than the clean count: 3 clean batches generated, the latest excluded = 16
    assert lv.success_rate([51.0] * 16) == 1.0  # c1 and c2: within the clean count (c3 may be the queued batch)
    with pytest.raises(RuntimeError, match="4 arenas|values scored against"):
        lv.success_rate([51.0] * 8, batch=type("B", (), {"prefix_len": np.zeros(4, np.int64)})())  # 8 values, a 4-arena batch
    with pytest.raises(RuntimeError, match="values scored against"):
        lv.success_rate([51.0] * 16, batch=c1)  # 16 values against an 8-arena batch
    assert lv.success_rate([51.0] * 8, batch=c1) == 1.0 and lv.success_rate([51.0] * 8, batch=c3) == 1.0
    with pytest.raises(RuntimeError, match="prefix-assisted"):
        lv.success_rate([51.0] * 8, batch=a)


def test_the_documented_recipe_after_training_with_k_works(no_game):
    lv = make_level("level-4", k=1, full_fraction=0.5)
    lv.generate(np.random.default_rng(0), 32)  # training batches
    lv.generate(np.random.default_rng(1), 32)
    lv.set_k(None)
    reset = lv.generate(np.random.default_rng(2), 32)  # env.reset(): replaces the batch queued under the old k
    queued = lv.generate(np.random.default_rng(3), 32)  # the automatic reset after the batch above has been played
    assert not reset.prefix_len.any() and not queued.prefix_len.any()
    vals = [17.0] * 30 + [3.0] * 2  # the episodes of `reset`
    assert lv.success_rate(vals, batch=reset) == 30 / 32
    assert lv.success_rate(vals) == 30 / 32  # and without batch=
    with pytest.raises(RuntimeError, match="exceed"):
        lv.success_rate(vals + [17.0])  # one episode more than were generated unassisted


# ============================================================================================ owner review fixes (slice R2)
def route_has_loop(sol):
    """Structural check, independent of the generator: follow what each belt of a solution feeds (the tile it faces; an underground
    entrance feeds its exit, the next output in line) and report a cycle, where items would circulate."""
    at = {(p.x, p.y): p for p in sol}
    nxt = {}
    for p in sol:
        dx, dy = ML.DIRV[p.direction]
        if p.entity == "underground-belt" and p.variant == "input":
            for k in range(1, 7):
                q = at.get((p.x + k * dx, p.y + k * dy))
                if q and q.entity == "underground-belt" and q.variant == "output" and q.direction == p.direction:
                    nxt[(p.x, p.y)] = (q.x, q.y)
                    break
        elif (p.x + dx, p.y + dy) in at:
            nxt[(p.x, p.y)] = (p.x + dx, p.y + dy)
    for start in nxt:
        seen, c = set(), start
        while c in nxt:
            if c in seen:
                return True
            seen.add(c)
            c = nxt[c]
    return False


def test_the_loop_check_sees_a_loop_and_passes_a_chain():
    B = lambda x, y, d: Placement("transport-belt", x, y, d)  # noqa: E731
    assert route_has_loop([B(0, 0, 1), B(1, 0, 2), B(1, 1, 3), B(0, 1, 0)])  # a square of four belts
    assert not route_has_loop([B(0, 0, 1), B(1, 0, 2), B(1, 1, 3)])
    ug = [Placement("underground-belt", 2, 0, 1, "input"), Placement("underground-belt", 5, 0, 1, "output")]
    assert not route_has_loop([B(1, 0, 1)] + ug + [B(6, 0, 2), B(6, 1, 2)])
    assert route_has_loop([B(1, 0, 1)] + ug + [B(6, 0, 2), B(6, 1, 3), B(5, 1, 0)])  # the last belt feeds the exit it came from


def test_shortest_route_last_belt_never_faces_the_route(no_game):
    # found by search on the unfixed code: the detour arrives at T = (1, 3) heading west, into the hop's exit at (0, 3)
    wall = {(0, 4), (0, 5), (1, 1), (1, 2), (1, 6), (1, 7), (2, 1), (2, 7), (3, 1), (4, 6), (4, 7), (6, 1), (6, 7), (7, 6), (7, 7)}
    plan = ML.shortest_route(8, wall, (0, 7), (1, 3), hop_max=2)
    assert plan is not None and len(plan) == 16 and plan[2][:2] == ("underground-belt", 0)
    assert not route_has_loop([Placement(*e) for e in plan])
    tiles = {(e[1], e[2]) for e in plan}
    e = plan[-1]
    assert (e[1], e[2]) == (1, 3) and (e[1] + ML.DIRV[e[3]][0], e[2] + ML.DIRV[e[3]][1]) not in tiles
    assert plan[:-1] == [("transport-belt", 0, 7, 0), ("underground-belt", 0, 6, 0, "input"), ("underground-belt", 0, 3, 0, "output")] + plan[3:-1]


def test_level_9_reference_solutions_contain_no_belt_loop(no_game):
    """5 000 arenas over 5 seeds (the review's loop was seed 103, arena 163 of 1 200, found in the generation before B2)."""
    level = make_level("level-9")
    checked = 0
    for seed in (103, 0, 1, 2, 3):
        level.generate(np.random.default_rng(seed), 1000 if seed != 103 else 1200)
        loops = [i for i, s in enumerate(level.solutions) if route_has_loop(s)]
        assert not loops, (seed, loops)
        checked += len(level.solutions)
    assert checked == 5200


def test_level_7_ideal_is_items_per_minute_whatever_the_window(no_game):
    per_minute = ML.TICKS_PER_MINUTE / ML.drill_ticks()
    short, long = make_level("level-7"), make_level("level-7", final_ticks=7200)
    assert short.ideal == long.ideal == per_minute and short.success_floor == long.success_floor == int(per_minute) - 1
    for lv in (short, long):  # the best the drill can do: one ore per drill_ticks; the reward's flow is sink * (3600 / final_ticks)
        sink = lv.task.final_ticks / ML.drill_ticks()
        flow = sink * ML.TICKS_PER_MINUTE / lv.task.final_ticks
        assert lv.task.reward.source == "flow" and flow >= lv.success_floor and flow == pytest.approx(lv.ideal)
    b = long.generate(np.random.default_rng(0), 4)
    assert (b.ideal == per_minute).all()


def test_every_ideal_is_in_the_unit_of_its_reward(no_game):
    """'flow' rewards are items per minute (the ideal ignores the window); 'stored' and 'smelted' are items per window (it scales)."""
    for name in ("level-7", "level-8a", "level-8b", "level-9"):
        a, b = make_level(name), make_level(name, final_ticks=7200)
        assert a.task.reward.source == "flow" and a.ideal == b.ideal, name
    for name in ("level-4", "level-5"):
        a, b = make_level(name), make_level(name, final_ticks=7200)
        assert a.task.reward.source == "stored" and b.ideal == pytest.approx(2 * a.ideal), name


def test_the_flow_floor_has_one_item_of_slack_per_window_not_per_minute(no_game):
    """'flow' values are ``count * 3600 / final_ticks``: at 1200 ticks one counted plate is 3 per minute, so a perfect level-8a layout
    that counts 15 plates (15.8 of ideal) reads 45 against the old floor of 46 (review 2, micro levels).  The floor gives one COUNTED
    item of slack; at 3600 ticks and longer nothing changes."""
    for name in ("level-7", "level-8a", "level-8b", "level-9"):
        for ft in (600, 1200, 1800, 3600, 7200):
            lv = make_level(name, final_ticks=ft)
            q = ML.TICKS_PER_MINUTE / ft  # one counted item, in items per minute
            assert lv.task.reward.source == "flow"
            assert lv.floor_slack == max(1, math.ceil(q)) and lv.success_floor == int(np.floor(lv.ideal)) - lv.floor_slack
            worst = math.floor(lv.ideal / q + 1e-9)  # the fewest items a perfect layout counts in the window (the sink's phase)
            assert lv.success(worst * q), (name, ft, worst * q, lv.success_floor)
            assert not lv.success(0.0)
    a = make_level("level-8a", final_ticks=1200)
    assert (a.floor_slack, a.success_floor) == (3, 44) and a.success(45.0) and a.success(48.0) and not a.success(42.0)
    for name, floor in (("level-8a", 46), ("level-8b", 46), ("level-9", 46), ("level-7", 29)):
        lv = make_level(name)
        assert lv.floor_slack == 1 and lv.success_floor == floor  # the default window: unchanged
    for name in ("level-3u", "level-4", "level-5", "level-6"):  # items per window: one item, whatever the window
        for ft in (1200, 3600):
            kw = {} if name == "level-3u" else {"final_ticks": ft}
            assert make_level(name, **kw).floor_slack == 1


# ============================================================================================ wave 2, slice T: level 6 share measure, level 12a, the assisted flag
def test_level_6_share_measure_is_opt_in_and_changes_nothing_but_the_reward(no_game):
    old, new = make_level("level-6"), make_level("level-6", measure="share")
    a, b = old.generate(np.random.default_rng(5), 64), new.generate(np.random.default_rng(5), 64)
    assert (a.ore == b.ore).all() and a.layout == b.layout and (a.goal == b.goal).all() and old.solutions == new.solutions
    assert old.task.reward.source == "smelted" and old.gate_ready is False and old.success_floor == 30 and old.ideal == 6000 / ML.smelting_ticks()
    assert new.task.reward.source == "share" and dict(new.task.reward.share) == {"stone-furnace": "working", "boiler": "fuelled"}
    assert new.gate_ready is True and new.ideal == 1.0 and new.success_floor == ML.Level6.SHARE_FLOOR == 0.95
    assert (b.ideal == 1.0).all() and (a.ideal == 6000 / ML.smelting_ticks()).all()
    assert list(new.success(np.array([0.0, 0.94, 0.95, 1.0]))) == [False, False, True, True]
    assert new.success_rate(np.array([1.0, 1.0, 0.0, 0.5])) == 0.5
    with pytest.raises(RuntimeError, match="not gate-ready"):
        old.success_rate(np.array([31.0]))
    with pytest.raises(ValueError, match="measure"):
        make_level("level-6", measure="nonsense")
    assert ArenaSpec(old.task).n_actions == ArenaSpec(new.task).n_actions and ArenaSpec(old.task).fingerprint != ArenaSpec(new.task).fingerprint


def test_level_12a_numbers_come_from_the_dump_and_the_arenas_are_valid(no_game):
    level = make_level("level-12a")
    raw = _me._raw_dump()
    speed = raw["assembling-machine"]["assembling-machine-1"]["crafting_speed"]
    rec = raw["recipe"]["iron-gear-wheel"]
    assert [i["amount"] for i in rec["ingredients"]] == [2] and "energy_required" not in rec  # the prototype default is 0.5 s
    craft_s = 0.5 / speed
    # the slowest of: the machine (one gear per craft), the input inserter (0.857 plates/s, 2 plates a gear), the output inserter (0.857 gears/s)
    assert level.ideal == pytest.approx(60 * min(1 / craft_s, ML.MEASURED_ITEMS_PER_S["inserter"] / 2, ML.MEASURED_ITEMS_PER_S["inserter"]))
    assert level.ideal == pytest.approx(25.71) and level.success_floor == 24  # 60 s * 0.857 / 2
    t = level.task
    assert t.recipes == (("assembling-machine-1", "iron-gear-wheel"),) and t.recipe_planes == ("iron-gear-wheel",)
    assert t.reward.source == "stored" and t.reward.item == "iron-gear-wheel" and dict(t.inventory) == {"inserter": 2, "assembling-machine-1": 1, "wooden-chest": 1}
    b = check_batch(level, 128, 3)
    assert (b.ideal == level.ideal).all()
    for i in range(128):
        i1, mach, i2, chest = level.solutions[i]
        src = tuple(int(v) for v in np.argwhere(b.goal[i, 0])[0][::-1])
        assert len(tiles_of(mach)) == 9  # a 3 x 3 machine
        assert ML.pickup_tile("inserter", i1.x, i1.y, i1.direction) == src and ML.drop_tile("inserter", i1.x, i1.y, i1.direction) in tiles_of(mach)
        assert ML.pickup_tile("inserter", i2.x, i2.y, i2.direction) in tiles_of(mach)
        assert ML.drop_tile("inserter", i2.x, i2.y, i2.direction) == (chest.x, chest.y)
        poles = [(p.x, p.y) for p in b.layout[i] if p.entity == ML.POLE]
        for p in (i1, mach, i2):
            assert any(ML.pole_covers(q, ML._rect(p)) for q in poles), (i, p)  # the lattice powers the whole chain
        source = [p for p in b.layout[i] if p.entity == ML.SCENERY_CHEST and (p.x, p.y) == src]
        assert source and source[0].items == (("iron-plate", level.PLATES_IN_CHEST),)
    with pytest.raises(ValueError, match="one-ingredient"):
        make_level("level-12a", recipe="electronic-circuit")


# --- reference solutions
def ref_machine_chain(spec, pl, machine):
    """Level 12a: from the source chest (goal plane 0): inserter, the machine on its drop tile, inserter, chest."""
    occ = occupied(spec, pl)
    sy, sx = np.argwhere(pl[spec.plane("goal:0")] > 0)[0]
    w, h = spec.footprint(machine, 0)
    for f in range(4):
        ix, iy = sx + ML.DIRV[f][0], sy + ML.DIRV[f][1]
        d = (f + 2) % 4
        if not _free(spec, occ, [(ix, iy)]):
            continue
        dt = spec.drop_tile("inserter", ix, iy, d)
        for fy in range(dt[1] - h + 1, dt[1] + 1):
            for fx in range(dt[0] - w + 1, dt[0] + 1):
                mt = spec.tiles(machine, fx, fy, 0)
                if not _free(spec, occ, mt, {(ix, iy)}):
                    continue
                rest = _out_chest(spec, occ, mt, set(mt) | {(ix, iy)}, "inserter", "wooden-chest")
                if rest:
                    return [("inserter", ix, iy, d), (machine, fx, fy, 0)] + rest
    return None


def ref_level12a(spec, pl):
    return ref_machine_chain(spec, pl, "assembling-machine-1")


@factorio
def test_level_12a_reference_outcome_recipe_plane_and_traps():
    with make_env("level-12a", 40, 32) as env:
        eps, r, plans, info = reference(env, ref_level12a)
        v = values(eps)
        # 3600 ticks of one machine fed by one inserter: the ideal is 25.71 gears, the whole numbers that fit in a window are 25 or 26
        assert set(v) <= {25.0, 26.0}, v
        assert np.mean(v) / env.level.ideal >= 0.95 and all(e["invalid"] == 0 for e in eps)
        assert np.allclose(r.numpy(), np.array(v) / env.level.ideal)
        assert env.level.success(np.array(v)).all()
        # the agent never named a recipe: the machine it placed was a gear assembler, and the recipe plane shows exactly its 9 tiles
        fo = env.spec.unflatten(info["final_obs"]).numpy()
        g = env.spec.plane("recipe:iron-gear-wheel")
        assert (fo[:, g].sum((1, 2)) == 9).all()
        assert values(do_nothing(env)) == [0.0] * 32
        assert values(reference(env, ref_level12a, edit=lambda s, p: p[2:])[0]) == [0.0] * 32  # only the output side
        assert values(reference(env, ref_level12a, edit=lambda s, p: p[:3])[0]) == [0.0] * 32  # no chest: the gears stay in the machine
        assert values(reference(env, ref_level12a, edit=lambda s, p: [p[0], p[3]])[0]) == [0.0] * 32  # no machine, no inserter out
        plates_to_chest = lambda s, p: [p[0], ("wooden-chest", *s.drop_tile(p[0][0], p[0][1], p[0][2], p[0][3]), 0)]  # noqa: E731
        assert values(reference(env, ref_level12a, edit=plates_to_chest)[0]) == [0.0] * 32  # plates in the agent's chest are not gears
        assert min(prefix_check(env, (0, 1, 2, 3))) >= 24


@factorio
def test_level_6_share_measure_sees_the_boiler_and_the_furnace():
    with make_env("level-6", 41, 24, measure="share") as env:
        eps, r, plans, info = reference(env, ref_level6)
        v = values(eps)
        assert min(v) >= 0.95 and all(e["invalid"] == 0 for e in eps), v  # furnace working and boiler fuelled through the whole window
        assert all(e["share"] == e["value"] and e["share_samples"] == 600 for e in eps)  # 6000 ticks sampled every 10
        assert env.level.success(np.array(v)).all() and np.allclose(r.numpy(), v)  # ideal 1.0: reward = value
        assert values(do_nothing(env)) == [0.0] * 24
        assert values(reference(env, ref_level6, boiler=False)[0]) == [0.0] * 24  # the old measure scored this layout full marks
        assert values(reference(env, ref_level6, furnace=False)[0]) == [0.0] * 24  # the boiler alone: the furnace stops
        assert min(prefix_check(env, (1, 2))) >= 0.95
    with make_env("level-6", 42, 24) as env:  # the default measure of the same arenas is unchanged: furnace-only still reads full marks
        eps, _, _, _ = reference(env, ref_level6, boiler=False)
        assert set(values(eps)) <= {31.0, 32.0} and "share" not in eps[0]


@factorio
def test_the_episode_flag_assisted_follows_the_reverse_curriculum_prefix():
    with make_env("level-4", 43, 32, k=1, full_fraction=0.5) as env:
        env.reset(seed=1)
        pl = env.level.prefix_len.copy()
        assert (pl > 0).any() and (pl == 0).any()  # a mixed batch
        eps = play(env, env.mask, [[] for _ in range(32)])[0]["episodes"]
        assert [e["assisted"] for e in eps] == list(pl > 0) and [e["prefix"] for e in eps] == list(pl)
    with make_env("level-4", 44, 8) as env:
        env.reset(seed=1)
        eps = play(env, env.mask, [[] for _ in range(8)])[0]["episodes"]
        assert not any(e["assisted"] for e in eps) and [e["prefix"] for e in eps] == [0] * 8


def test_success_rate_of_episodes_uses_the_episode_level_assisted_flag(no_game):
    level = make_level("level-4")
    eps = [{"value": 18.0, "assisted": False}, {"value": 12.0, "assisted": False}, {"value": 17.0, "assisted": False}]
    assert level.success_rate_of_episodes(eps) == pytest.approx(2 / 3)  # floor(18.75) - 1 = 17
    with pytest.raises(RuntimeError, match="prefix-assisted"):
        level.success_rate_of_episodes(eps + [{"value": 18.0, "assisted": True}])
    with pytest.raises(RuntimeError, match="not gate-ready"):
        make_level("level-6").success_rate_of_episodes(eps)
    assert make_level("level-6", measure="share").success_rate_of_episodes([{"value": 1.0, "assisted": False}, {"value": 0.2, "assisted": False}]) == 0.5
