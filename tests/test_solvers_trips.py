"""Trips, inventory, clearing and step durations of the scripted executor (factorio_rl/solvers/{steps,trips,clearing}.py, docs/SOLVER_TRIPS.md, slice K).

Pure tests, no game.  Prototypes come from the real data dump (skipped when the local cache is missing); maps are built here from text.  Every number
that a test expects is worked by hand in the test from the dump's figures (tree 0.55 s, big rock 2 s, huge rock 3 s at mining speed 0.5, walking
38/256 tiles per tick), never read back from the module under test.
"""
import itertools
import math
import random

import numpy as np
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import Mover, CostModel, Terrain, WorldGrid, find_route
from factorio_rl.solvers.clearing import Clear, clearings_in, yields_of
from factorio_rl.solvers.steps import (GridMetric, Infeasible, Params, StraightMetric, Unreachable, load_facts, mine_ticks, ore_ticks, step_ticks,
                                       walk_ticks)
from factorio_rl.solvers.trips import (Inventory, InventoryError, JobSpec, Placement, Stop, Store, duration, estimate_duration, housekeeping_job,
                                       job_from_route, plan_job, replay)
from factorio_rl.solvers.validate import validate_recorded

V = 38 / 256            # measured walking speed, tiles per tick (E0)
FURN, BELT, IRON = "stone-furnace", "transport-belt", "iron-plate"


@pytest.fixture(scope="module")
def gd():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    return GameData.load()


@pytest.fixture(scope="module")
def P(gd):
    return Params.load(gd)


@pytest.fixture(scope="module")
def codec(gd):
    from factorio_rl.spec import MacroCodec, MacroSpec
    return MacroCodec(MacroSpec(gd))


def job_at(dist, bill, kind="build", **kw):
    return JobSpec.from_counts(kind, (dist, 0.0), bill, **kw)


def kinds(plan, kind, track="builder"):
    return [s for s in plan.steps if s.kind == kind and s.track == track]


def check(plan, gd, P):
    """The independent replay: no overflow, nothing used that is not held; every trip's recorded peak equals the replay's and is within the slots."""
    peaks, final = replay(plan.steps, gd, P)
    for t in plan.trips:
        assert t.peak_slots == peaks[t.index] <= P.slots
    return final


# ------------------------------------------------------------------------------------------------------------------- the facts
def test_facts_have_sources_and_agree_with_the_dump(gd, P):
    f = load_facts()
    assert "tests/test_probes_real.py" in f["measured"]["source"] and "2.1.25" in f["measured"]["conditions"]
    assert f["measured"]["walk_tiles_per_tick_straight"] == pytest.approx(V)
    assert P.walk_speed == pytest.approx(V) and P.walk_speed < gd.character["running_speed"]   # 0.1484 against the dump's 0.15
    assert gd.character["running_speed"] == f["dump"]["running_speed"] and gd.character["inventory_size"] == f["dump"]["inventory_size"] == 80
    yes_no = f["measured"]["reach_to_entity_centre_yes_no"]
    assert yes_no["chest"] == [10.25, 10.5] and yes_no["huge-rock"] == [4.0, 5.0]
    assert P.chest_reach == gd.character["reach_distance"] == 10.0 <= yes_no["chest"][0]
    assert all(yes_no[k][0] >= P.reach_entity[k] for k in P.reach_entity)           # the reach used never exceeds a measured "yes"
    assert P.facts_hash and P.header()["facts_hash"] == P.facts_hash
    assert P.craft_queue_ticks == f["measured"]["handcraft_extra_ticks_per_queue"] == 2


def test_mining_ticks_are_derived_from_gamedata_and_match_the_probe(gd, P):
    m = load_facts()["measured"]["mining_ticks"]
    assert mine_ticks(gd, "tree-01", P) == 66 == m["tree"]                       # 0.55 s / 0.5 = 1.1 s = 66 ticks
    assert mine_ticks(gd, "big-rock", P) == 240 and abs(240 - m["big-rock"]) <= 1  # 2 s / 0.5 = 4 s; the probe saw 241
    assert mine_ticks(gd, "huge-rock", P) == 360                                  # 3 s / 0.5 = 6 s
    assert ore_ticks(gd, "iron-ore", 1, P) == 121 == m["ore_per_unit"]            # 120 derived, 121 measured: the extra tick is charged
    assert ore_ticks(gd, "iron-ore", 5, P) == 605


def test_clearing_yields_come_from_the_dump(gd):
    from factorio_rl.solvers.clearing import yields_of
    assert dict(yields_of(gd, "tree-01")) == {"wood": 4}
    assert dict(yields_of(gd, "big-rock")) == {"stone": 20}
    assert dict(yields_of(gd, "huge-rock")) == {"stone": 50, "coal": 50}   # the dump gives 24 to 50 of each: the bound takes the maximum


def test_step_durations_by_hand(gd, P):
    assert walk_ticks(0, P) == 0
    assert walk_ticks(38, P) == 256                                          # 38 tiles at 38/256 per tick
    assert walk_ticks(10, P) == math.ceil(10 / V)
    assert step_ticks("walk", P, tiles=38) == 256
    assert step_ticks("mine", P, gd=gd, proto="tree-01", count=3) == 198
    assert step_ticks("place", P, count=4) == 4 * P.place_ticks == 120
    assert step_ticks("take", P) == step_ticks("give", P) == 30
    assert step_ticks("throw", P) == 30 + 60                                  # capsule cooldown 30 ticks (dump) plus settling
    assert step_ticks("craft", P, seconds=1.0) == 62                          # 1 s = 60 ticks plus the measured 2 per queue entry
    assert walk_ticks(100, P) > walk_ticks(99, P) >= walk_ticks(50, P)


# ------------------------------------------------------------------------------------------------------------------- inventory
def test_inventory_stack_boundaries(gd, P):
    inv = Inventory.for_character(gd, P)
    assert inv.slots == 80
    assert gd.items[IRON].stack_size == 100 and gd.items[FURN].stack_size == 50
    inv.add(IRON, 100)
    assert inv.used() == 1
    inv.add(IRON, 1)
    assert inv.used() == 2                                                     # the 101st plate opens a second slot
    inv.add(FURN, 50)
    assert inv.used() == 3
    inv.remove(IRON, 101)
    assert inv.used() == 1 and inv.free == 79
    assert inv.max_fit(FURN) == 79 * 50
    with pytest.raises(InventoryError):
        inv.add(FURN, 79 * 50 + 1)
    with pytest.raises(InventoryError):
        inv.remove(IRON, 1)
    with pytest.raises(Infeasible):                                            # a fluid cannot be carried
        Inventory.for_character(gd, P).add("water", 1)

# ------------------------------------------------------------------------------------------------------------------- one trip, by hand
def tk(tiles):
    return math.ceil(tiles / V - 1e-9)


def test_a_single_trip_worked_by_hand(gd, P):
    """4 furnaces at 30 tiles, walks 1.15 times the straight line, reach 10: take 30; out (34.5 - 10) tiles; 4 placements; back to 10 tiles of the chest."""
    plan = plan_job(job_at(30, {FURN: 4}), gd)
    out = tk(34.5 - 10)                                    # the character stops 10 tiles before the site
    x = 30 * (34.5 - 10) / 34.5                            # where it stands: 21.3 tiles out; the placements (30 tiles) are within reach
    back = tk(1.15 * math.hypot(x - 0.5, 0.5) - 10)          # the stockpile chest at tile (0, 0) is reached to its centre (0.5, 0.5) (issue 21, T4)
    assert [s.kind for s in plan.steps] == ["take", "walk", "place", "place", "place", "place", "walk"]
    assert plan.ticks == 30 + out + 4 * 30 + back == 410
    assert plan.n_trips == 1 and check(plan, gd, P) == {}
    assert plan.log_fields()["placements"] == 4 and plan.log_fields()["trips"] == 1


def test_a_bill_beyond_one_inventory_takes_two_trips(gd, P):
    p = Params.load(gd, slots=10)                          # 10 slots of 50 furnaces = 500: a small inventory keeps the test fast
    one = plan_job(job_at(40, {FURN: 500}), gd, params=p)
    two = plan_job(job_at(40, {FURN: 501}), gd, params=p)
    assert one.n_trips == 1 and two.n_trips == 2           # the 501st furnace opens an 11th slot: the stack-size boundary
    assert [t.load for t in two.trips] == [{FURN: 500}, {FURN: 1}]
    assert all(t.peak_slots <= 10 for t in two.trips) and two.trips[0].peak_slots == 10
    assert sum(t.load[FURN] for t in two.trips) == 501 and len(kinds(two, "place")) == 501
    assert two.ticks > one.ticks + 30 + 2 * 30            # a second take, a second walk out and back, one more placement
    assert check(two, gd, p) == {}


def test_the_real_inventory_is_80_slots(gd, P):
    j = lambda n: housekeeping_job("haul", [((30, 0), {IRON: n})])
    assert plan_job(j(8000), gd).n_trips == 1              # 80 stacks of 100 plates
    assert plan_job(j(8001), gd).n_trips == 2
    plan = plan_job(j(20000), gd)
    assert [t.load[IRON] for t in plan.trips] == [8000, 8000, 4000] and max(t.peak_slots for t in plan.trips) == 80
    assert check(plan, gd, P) == {}
    with pytest.raises(Infeasible):                        # a stop that wants an item that cannot be carried
        plan_job(housekeeping_job("refuel", [((5, 5), {"water": 10})]), gd)


def test_a_job_with_nothing_to_carry_takes_no_trip_to_the_store(gd, P):
    j = JobSpec(kind="rebuild", stops=(Stop(tile=(50, 0), clearings=(Clear(-1, 50, 0, "tree-01", "tree", 66, (("wood", 4),), 3.0),)),))
    plan = plan_job(j, gd)
    assert not kinds(plan, "take") and plan.n_trips == 1
    out = tk(57.5 - 3)                                     # to within 3 tiles of the tree
    x = 50 * (57.5 - 3) / 57.5
    back = tk(1.15 * math.hypot(x - 0.5, 0.5) - 10)        # to within 10 of the chest's centre (0.5, 0.5)
    assert plan.ticks == out + 66 + back + 30              # walk, one tree, walk back, one give of the wood
    assert kinds(plan, "give")[0].item == "wood" and check(plan, gd, P) == {}
    empty = plan_job(JobSpec(kind="build", stops=()), gd)
    assert empty.ticks == 0 and empty.n_trips == 0


def test_durations_grow_with_distance_and_with_the_bill(gd):
    rng = random.Random(7)
    base = duration(job_at(20, {FURN: 3, BELT: 20}), gd)
    prev = 0
    for d in range(0, 400, 17):
        cur = duration(job_at(d, {FURN: 3, BELT: 20}), gd)
        assert cur >= prev
        prev = cur
    for _ in range(25):
        a = {FURN: rng.randint(0, 6), BELT: rng.randint(0, 30), "inserter": rng.randint(0, 8)}
        b = {k: v + rng.randint(0, 4) for k, v in a.items()}
        d = rng.uniform(5, 150)
        assert duration(job_at(d, b), gd) >= duration(job_at(d, a), gd)
    assert duration(job_at(20, {FURN: 3, BELT: 20}), gd) == base


def test_plans_are_deterministic_and_the_parameters_move_the_time(gd):
    j = job_at(35, {FURN: 5, "inserter": 4})
    a, b = plan_job(j, gd), plan_job(j, gd)
    assert a.steps == b.steps and a.trips == b.trips and a.ticks == b.ticks
    t = {pt: duration(j, gd, params=Params.load(gd, place_ticks=pt)) for pt in (0, 30, 60)}
    assert t[30] - t[0] == 9 * 30 and t[60] - t[30] == 9 * 30     # 9 placements, nothing else depends on the placement time


def test_yields_take_inventory_slots_and_go_home(gd, P):
    tree = Clear(-1, 30, 1, "tree-01", "tree", 66, (("wood", 4),), 3.0)
    full = housekeeping_job("haul", [((30, 0), {IRON: 8000})])
    assert plan_job(full, gd).n_trips == 1
    j2 = JobSpec(kind="haul", stops=(Stop(tile=(30, 0), give={IRON: 8000}, clearings=(tree,)),))
    plan = plan_job(j2, gd)
    assert plan.n_trips == 2                               # 80 slots of plates and a slot for the wood do not fit together
    assert [t.load for t in plan.trips] == [{IRON: 7900}, {IRON: 100}] and max(t.peak_slots for t in plan.trips) <= 80
    assert kinds(plan, "mine")[0].ticks == 66 and plan.log_fields()["clearing"] == 1
    assert check(plan, gd, P) == {}                        # everything taken was given or placed; the wood went to the stockpile
    assert any(s.kind == "give" and s.item == "wood" and s.count == 4 for s in plan.steps)
    j3 = JobSpec(kind="haul", stops=(Stop(tile=(30, 0), give={IRON: 100}, clearings=(tree,)),), return_home=False)
    stay = plan_job(j3, gd)
    assert check(stay, gd, P) == {"wood": 4.0}             # a job that does not return keeps the yield, and nothing else
    assert check(plan_job(JobSpec(kind="haul", stops=j3.stops), gd), gd, P) == {}

# ------------------------------------------------------------------------------------------------------------------- the grid walk
def dijkstra(grid, a, b):
    """An independent whole-grid search with the same rules as ``GridMetric`` on a grid without trees: 8 neighbours, no corner cutting, the goal always allowed."""
    import heapq
    blocked = np.isin(grid.terrain, [int(Terrain.WATER), int(Terrain.CLIFF), int(Terrain.ROCK), int(Terrain.FOREIGN)]) | (grid.own >= 3)
    best, heap = {a: 0.0}, [(0.0, a)]
    while heap:
        d, (x, y) = heapq.heappop(heap)
        if (x, y) == b:
            return d
        if d > best[(x, y)]:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if (dx, dy) == (0, 0) or not (0 <= nx < grid.W and 0 <= ny < grid.H) or (blocked[ny, nx] and (nx, ny) != b):
                    continue
                if dx and dy and (blocked[y, nx] or blocked[ny, x]):
                    continue
                nd = d + (math.sqrt(2) if dx and dy else 1.0)
                if nd < best.get((nx, ny), 1e18):
                    best[(nx, ny)] = nd
                    heapq.heappush(heap, (nd, (nx, ny)))
    return math.inf


def test_grid_walk_equals_an_independent_search_on_random_maps(gd, P):
    rng = random.Random(11)
    for _ in range(30):
        rows = ["".join(rng.choice("..~~~#R") for _ in range(16)) for _ in range(16)]
        g = WorldGrid.from_text(rows)
        m = GridMetric(g, P, margin=1)                       # a small window: the search has to grow it, and not stop at a longer path inside it
        for _ in range(12):
            a, b = (rng.randrange(16), rng.randrange(16)), (rng.randrange(16), rng.randrange(16))
            want = dijkstra(g, a, b)
            if math.isinf(want):
                with pytest.raises(Unreachable):
                    m.walk(a, b)
            else:
                assert m.walk(a, b) == pytest.approx(want)
                assert m.walk(b, a) == pytest.approx(want)   # symmetric, and answered from the cache


def test_a_wall_of_water_lengthens_the_trip(gd, P):
    rows = ["." * 60 for _ in range(20)]
    wall = [list(r) for r in rows]
    for y in range(18):
        wall[y][25] = "~"
    open_g, wall_g = WorldGrid.from_text(rows), WorldGrid.from_text(["".join(r) for r in wall])
    m = GridMetric(wall_g, P)
    leg = math.sqrt(2) - 1
    by_hand = (22 + 8 * leg) + 1 + 1 + (24 + 8 * leg)       # along the diagonal to (24, 18), through the gap tile (25, 18), on to (50, 10); no corner cutting past the water
    assert m.walk((2, 10), (50, 10)) == pytest.approx(by_hand, abs=1e-6) == pytest.approx(dijkstra(wall_g, (2, 10), (50, 10)))
    assert GridMetric(open_g, P).walk((2, 10), (50, 10)) == pytest.approx(48.0)
    job = JobSpec.build((50.0, 10.0), [Placement(FURN, 50, 10)] * 3, home=(2.0, 10.0))
    near, far = plan_job(job, gd, grid=open_g), plan_job(job, gd, grid=wall_g)
    assert far.walk_tiles > near.walk_tiles + 10 and far.ticks > near.ticks
    sealed = [list(r) for r in rows]
    for y in range(20):
        sealed[y][25] = "~"
    with pytest.raises(Unreachable):
        plan_job(job, gd, grid=WorldGrid.from_text(["".join(r) for r in sealed]))


def test_trees_cost_a_weight_but_not_length_in_a_forest(gd, P):
    g = WorldGrid.from_text(["T" * 20] * 3)
    assert GridMetric(g, P).walk((0, 1), (19, 1)) == pytest.approx(19.0)


# ------------------------------------------------------------------------------------------------------------------- clearing
def test_trees_and_a_big_rock_on_the_site(gd, P):
    rows = ["..............",
            "..TT..........",
            "..T..RR.......",
            "..............",
            "........T....."]
    g = WorldGrid.from_text(rows)
    g.entity_id[2, 6] = g.entity_id[2, 5]                  # the rock covers two tiles: one entity
    tiles = [(x, y) for y in range(5) for x in range(14)]
    cl = clearings_in(g, tiles, gd, P)
    assert sorted(c.proto for c in cl) == ["big-rock"] + ["tree-01"] * 4 and sum(c.ticks for c in cl) == 4 * 66 + 240
    bare = JobSpec.build((6.0, 2.0), [Placement(FURN, 6, 2)] * 2, home=(0.0, 0.0))
    cleared = JobSpec.build((6.0, 2.0), [Placement(FURN, 6, 2)] * 2, home=(0.0, 0.0), clearings=cl)
    a, b = plan_job(bare, gd), plan_job(cleared, gd)
    assert len(kinds(b, "mine")) == 5 and sum(s.ticks for s in kinds(b, "mine")) == 4 * 66 + 240
    assert b.ticks >= a.ticks + 4 * 66 + 240 + 30            # mining, and one give of the yield at the stockpile
    fin = check(b, gd, P)
    assert fin == {}                                       # wood 16 and stone 20 went home
    gives = {s.item: s.count for s in kinds(b, "give")}
    assert gives == {"wood": 16, "stone": 20}
    assert a.ticks == 30 + 2 * 30 and max(t.peak_slots for t in b.trips) == 3   # one slot of furnaces, one of wood, one of stone


def test_clearing_walks_to_the_entity_reach_not_to_its_centre(gd, P):
    for proto, reach in (("tree-01", 3.0), ("big-rock", 3.5), ("huge-rock", 4.0)):
        c = Clear(-1, 40, 0, proto, "tree" if "tree" in proto else "rock", mine_ticks(gd, proto, P), yields_of(gd, proto), reach)
        plan = plan_job(JobSpec(kind="rebuild", stops=(Stop(tile=(40, 0), clearings=(c,)),), return_home=False), gd)
        assert kinds(plan, "walk")[0].ticks == tk(1.15 * 40 - reach)
        assert plan.ticks == tk(1.15 * 40 - reach) + c.ticks

# ------------------------------------------------------------------------------------------------------------------- cliffs, with and without capsules
def cliff_routes(gd):
    """A cliff wall with one far gap: the router detours when it has no capsules and crosses when it has them."""
    rows = ["." * 14 + "##" + "." * 24 for _ in range(40)] + ["." * 40]
    g = WorldGrid.from_text(rows)
    cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
    ex = gd.cliff["explosive"]
    noug = "underground-belt"                              # no undergrounds in stock: they would hop the wall by themselves
    detour = find_route(g, belt, (2, 5), (30, 5), costs=cm, stock={noug: 0})
    cross = find_route(g, belt, (2, 5), (30, 5), costs=cm, stock={noug: 0, ex: 10})
    return g, ex, detour, cross


def test_a_cliff_crossing_with_and_without_capsules(gd, P):
    g, ex, detour, cross = cliff_routes(gd)
    assert not detour.capsules and len(detour.pieces) > len(cross.pieces) + 20      # the detour is long, the crossing short
    assert len(cross.capsules) >= 1 and cross.needs[ex] == len(cross.capsules)
    k = len(cross.capsules)
    far = lambda r, st: job_from_route(r, home=(2.0, 5.0), stores=(Store((2.0, 5.0), st),))
    belts = {BELT: 1000}
    p_detour = plan_job(far(detour, belts), gd)
    assert not kinds(p_detour, "throw")
    with pytest.raises(Infeasible) as e:                                            # the crossing needs capsules the store does not hold
        plan_job(far(cross, belts), gd)
    assert e.value.code == "stock" and e.value.needs == {ex: k}
    p_cross = plan_job(far(cross, {**belts, ex: 3 * k}), gd)
    th = kinds(p_cross, "throw")
    assert len(th) == k and all(s.ticks == 30 + 60 and s.item == ex for s in th)
    assert gd.items[ex].stack_size == 20 and p_cross.trips[0].load[ex] == k
    assert check(p_cross, gd, P) == {} and check(p_detour, gd, P) == {}
    assert p_cross.ticks < p_detour.ticks                                           # the capsule is cheaper in builder time than 70 more belts
    assert sum(1 for s in p_cross.steps if s.kind == "place") == len(cross.pieces)


def test_capsule_steps_stand_within_range_of_the_cliff(gd, P):
    ex = gd.cliff["explosive"]
    j = JobSpec(kind="connect", stops=(Stop(tile=(30, 0), capsule_tiles=((30, 0), (30, 4))),), stores=(Store((0, 0), {ex: 2}),))
    plan = plan_job(j, gd)
    assert kinds(plan, "walk")[0].ticks == tk(1.15 * math.hypot(30.5, 0.5) - 10)  # range 10 from the dump, to the centre of the tile (30.5, 0.5)
    assert len(kinds(plan, "throw")) == 2 and plan.trips[0].load == {ex: 2}


# ------------------------------------------------------------------------------------------------------------------- hand crafting on the way
def test_hand_crafting_runs_beside_the_walk(gd, P, codec):
    bill = {BELT: 10}
    near = job_at(40, bill, handcraft={BELT: 10})
    plan = plan_job(near, gd, codec=codec)
    craft = kinds(plan, "craft", "hand")
    assert len(craft) == 1 and craft[0].ticks == 5 * (30 + 30) + 2                  # 5 crafts of 2 belts, each 0.5 s plus its gear 0.5 s, plus 2 ticks per queue
    take = {s.item: s.count for s in kinds(plan, "take")}
    assert take == {IRON: 15} and BELT not in take                                  # 5 x (1 plate + 1 gear of 2 plates): the plates are carried, not the belts
    assert craft[0].t0 == 30 and dict(craft[0].gain) == {BELT: 10}
    first_place = kinds(plan, "place")[0]
    assert first_place.t0 == craft[0].end                                           # the walk is shorter than the craft: the builder waits for the last belt
    assert kinds(plan, "wait") and check(plan, gd, P) == {}
    plain = plan_job(job_at(40, bill), gd)
    assert plan.ticks == plain.ticks + (craft[0].end - (30 + tk(1.15 * 40 - 10)))   # exactly the waiting time on top of the plain job
    assert plan.ticks < plain.ticks + craft[0].ticks                                # and less than doing the two one after the other
    far = plan_job(job_at(400, bill, handcraft={BELT: 10}), gd, codec=codec)         # a long walk hides the whole craft
    assert not kinds(far, "wait") and far.ticks == plan_job(job_at(400, bill), gd).ticks


def test_hand_crafting_uses_the_stores_intermediates_and_checks_stock(gd, P, codec):
    gear = "iron-gear-wheel"
    with_gears = JobSpec.from_counts("build", (40, 0), {BELT: 10}, handcraft={BELT: 10}, stores=(Store((0, 0), {IRON: 100, gear: 100}),))
    plan = plan_job(with_gears, gd, codec=codec)
    assert {s.item: s.count for s in kinds(plan, "take")} == {IRON: 5, gear: 5}     # the gears in the chest are used, not crafted
    assert kinds(plan, "craft", "hand")[0].ticks == 5 * 30 + 2
    short = JobSpec.from_counts("build", (40, 0), {BELT: 10}, handcraft={BELT: 10}, stores=(Store((0, 0), {IRON: 4}),))
    with pytest.raises(Infeasible) as e:
        plan_job(short, gd, codec=codec)
    assert e.value.code == "stock" and e.value.needs[IRON] == 11
    with pytest.raises(Infeasible) as e:
        plan_job(job_at(40, {"coal": 5}, handcraft={"coal": 5}), gd, codec=codec)    # coal has no hand recipe
    assert e.value.code == "handcraft"
    with pytest.raises(ValueError):
        plan_job(job_at(40, {BELT: 4}, handcraft={BELT: 6}), gd, codec=codec)        # crafts more than the bill needs


# ------------------------------------------------------------------------------------------------------------------- housekeeping, removal, orders
def test_a_housekeeping_batch_goes_nearest_first_within_80_slots(gd, P):
    xs = [120, 10, 90, 40, 70, 20, 110, 60, 30, 100, 50, 80]
    job = housekeeping_job("refuel", [((x, 3), {"coal": 400}) for x in xs])        # 400 coal = 8 slots of 50: ten stops fill 80 slots
    plan = plan_job(job, gd)
    assert plan.n_trips == 2
    near = sorted(range(len(xs)), key=lambda i: xs[i])
    assert list(plan.trips[0].stops) == near[:10] or sorted(plan.trips[0].stops) == sorted(near[:10])
    assert sorted(plan.trips[1].stops) == sorted(near[10:])
    gives = [s for s in kinds(plan, "give") if s.note == "" and s.item == "coal"]
    assert [s.to[0] for s in gives] == [x + 0.5 for x in sorted(xs)]               # delivered in order of distance, each to the centre of its tile (issue 21, T4)
    assert plan.trips[0].peak_slots == 80 and check(plan, gd, P) == {}


def test_a_remove_job_picks_up_and_brings_the_items_home(gd, P):
    job = JobSpec.build((30.0, 0.0), [Placement(FURN, 30 + i, 0) for i in range(5)], kind="remove")
    plan = plan_job(job, gd)
    assert len(kinds(plan, "pick")) == 5 and not kinds(plan, "take") and not kinds(plan, "place")
    assert sum(s.ticks for s in kinds(plan, "pick")) == 150
    assert [s.count for s in kinds(plan, "give")] == [5] and check(plan, gd, P) == {}


def test_stop_order_nearest_first_is_never_better_than_the_best_order(gd):
    rng = random.Random(3)
    gaps = []
    for _ in range(20):
        pts = [(rng.uniform(5, 90), rng.uniform(-40, 40)) for _ in range(rng.randint(2, 4))]
        stops = tuple(Stop(tile=pt, give={"coal": 50}) for pt in pts)
        near = duration(JobSpec(kind="refuel", stops=stops), gd)
        best = min(duration(JobSpec(kind="refuel", stops=tuple(stops[i] for i in perm), stop_order="given"), gd)
                   for perm in itertools.permutations(range(len(pts))))
        assert best <= near
        gaps.append(near / best - 1)
    assert max(gaps) < 0.5                                                          # the gap is measured and reported (docs/SOLVER_TRIPS.md), this only guards a broken order


def test_placements_can_be_ordered_to_stay_in_reach(gd):
    pl = [Placement(BELT, x, 0) for x in (60, 0, 50, 10, 40, 20, 30)]
    given = JobSpec.build((30.0, 0.0), pl, home=(0.0, 0.0))
    sorted_ = JobSpec.build((30.0, 0.0), pl, home=(0.0, 0.0), reorder=True)
    assert duration(sorted_, gd) < duration(given, gd)
    assert [s.to[0] for s in kinds(plan_job(sorted_, gd), "place")] == [0, 10, 20, 30, 40, 50, 60]


# ------------------------------------------------------------------------------------------------------------------- the simulator's call, errors, structure
def test_estimate_duration_is_the_job_duration(gd):
    assert estimate_duration(gd, "build", {FURN: 3, "inserter": 6}, 45.0) == duration(job_at(45, {FURN: 3, "inserter": 6}), gd)
    assert estimate_duration(gd, "build", {FURN: 3}, 90.0) > estimate_duration(gd, "build", {FURN: 3}, 30.0)
    tree = Clear(-1, 45, 0, "tree-01", "tree", 66, (("wood", 4),), 3.0)
    assert estimate_duration(gd, "build", {FURN: 3}, 45.0, clearings=(tree,)) > estimate_duration(gd, "build", {FURN: 3}, 45.0) + 66


def test_bad_jobs_are_refused(gd):
    with pytest.raises(ValueError):
        plan_job(JobSpec(kind="dance", stops=()), gd)
    with pytest.raises(ValueError):
        plan_job(JobSpec(kind="build", stops=(), stop_order="random"), gd)
    stock = JobSpec.from_counts("build", (10, 0), {FURN: 5}, stores=(Store((0, 0), {FURN: 4}),))
    with pytest.raises(Infeasible) as e:
        plan_job(stock, gd)
    assert e.value.code == "stock" and e.value.needs == {FURN: 1}


def test_the_planner_never_calls_the_router():
    import ast
    import inspect
    from factorio_rl.solvers import clearing, steps, trips
    for mod in (steps, trips, clearing):
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").endswith("router") and not any(a.name in ("find_route", "find_pole_line") for a in node.names)

def test_a_window_does_not_hide_a_shorter_path_outside_it(gd, P):
    """Inside the window (margin 1: rows 9 to 11) the only way is a zigzag through two gaps; a straight row outside it is shorter.  A search that
    stops at the first path inside the window returns the zigzag."""
    rows = ["." * 40 for _ in range(21)]
    g = [list(r) for r in rows]
    for x, ys in ((16, (10, 11)), (20, (9, 10)), (24, (10, 11))):
        for y in ys:
            g[y][x] = "~"        # walls with their gaps at row 9, 11 and 9
    grid = WorldGrid.from_text(["".join(r) for r in g])
    m = GridMetric(grid, P, margin=1)
    a, b = (10, 10), (30, 10)
    inside = m._astar(a, b, 9, 9, 31, 11)[1]
    want = dijkstra(grid, a, b)
    assert inside > want + 0.5                        # the window's own best is longer than the true shortest
    assert m.walk(a, b) == pytest.approx(want)
    assert GridMetric(grid, P, margin=16).walk(a, b) == pytest.approx(want)


def test_new_log_fields_and_trip_walks(gd, P):
    plan = plan_job(job_at(60, {FURN: 4}), gd)
    lf = plan.log_fields()
    back = [s for s in plan.steps if s.kind == "walk"][-1]
    assert lf["return_walk_ticks"] == back.ticks > 0 and lf["wait_ticks"] == 0
    t = plan.trips[0]
    assert t.walk_tiles == pytest.approx(lf["walk_tiles"], abs=1e-3) and 0 < t.straight_tiles < t.walk_tiles   # path 1.15 times the straight line, less the reach
    assert t.return_walk_ticks == back.ticks and lf["walk_straight_tiles"] == pytest.approx(t.straight_tiles, abs=1e-3)
    hand = plan_job(job_at(10, {BELT: 10}, handcraft={BELT: 10}), gd)
    assert hand.log_fields()["wait_ticks"] > 0


def test_unknown_rock_is_refused_and_known_ones_map_to_a_measured_class(gd, P):
    centre = Params.load(gd, reach_rule="centre")                  # the measured "yes" to the centre of each class
    assert centre.reach_of("big-sand-rock", "rock") == centre.reach_of("big-rock", "rock") == 3.5 and centre.reach_of("huge-rock", "rock") == 4.0
    # the default also stands within the box reading: min(yes, yes - a_probed + b_proto) with the probed entity of the class (big-rock 1.0, huge-rock 1.5, a 0.4 tree)
    # and the prototype's own shortest half side (huge rock 1.1, big rock 0.9, big sand rock 0.75, dry tree 0.2)
    assert P.reach_rule == "both"
    assert P.reach_of("huge-rock", "rock") == pytest.approx(4.0 - 1.5 + 1.1) and P.reach_of("big-rock", "rock") == pytest.approx(3.5 - 1.0 + 0.9)
    assert P.reach_of("big-sand-rock", "rock") == pytest.approx(3.5 - 1.0 + 0.75)         # 3.25: the box of the sand rock is smaller than the probed big rock's
    assert P.reach_of("tree-01", "tree") == 3.0 and P.reach_of("dry-tree", "tree") == pytest.approx(3.0 - 0.4 + 0.2)
    with pytest.raises(Infeasible):
        P.reach_of("mystery-rock", "rock")


def test_hand_crafts_over_several_trips_use_the_stores_as_they_are_now(gd, P, codec):
    """10 gears and 1000 plates in the chest, 150 inserters by hand, 3 slots: the gears are used once, later trips craft their own."""
    p = Params.load(gd, slots=3)
    st = {"iron-plate": 1000, "copper-plate": 1000, "iron-gear-wheel": 10}
    plan = plan_job(JobSpec.from_counts("build", (40, 0), {"inserter": 150}, handcraft={"inserter": 150}, stores=(Store((0, 0), st),)), gd, params=p, codec=codec)
    taken = {}
    for s in plan.steps:
        if s.kind == "take":
            taken[s.item] = taken.get(s.item, 0) + s.count
    assert plan.n_trips >= 3 and taken["iron-gear-wheel"] == 10 and taken["iron-plate"] <= 1000 and taken["copper-plate"] <= 1000
    assert len(kinds(plan, "place")) == 150 and check(plan, gd, p) == {}
    # two crafted items of one trip share the chest's gears: 7 would be needed, 5 are there, the rest is crafted from plates
    two = JobSpec.from_counts("build", (40, 0), {BELT: 10, "inserter": 2}, handcraft={BELT: 10, "inserter": 2},
                              stores=(Store((0, 0), {"iron-plate": 1000, "copper-plate": 1000, "iron-gear-wheel": 5}),))
    pl2 = plan_job(two, gd, codec=codec)
    take2 = {s.item: s.count for s in kinds(pl2, "take")}
    assert take2["iron-gear-wheel"] == 5 and take2["iron-plate"] == 13 and take2["copper-plate"] == 3
    assert check(pl2, gd, P) == {}


def test_the_params_header_carries_a_hash_of_the_facts(gd, P):
    h = P.header()
    assert h["place_ticks"] == 30 and h["walk_speed"] == pytest.approx(V) and len(h["facts_hash"]) == 12
    assert h["rock_class"]["big-sand-rock"] == "big-rock"


# ------------------------------------------------------------------------------------------------------------------- review 2, bug 7: the walk follows the path
def _lake():
    """80 x 40, a lake at columns 10-63 and rows 5-34: the way from (2, 20) to (66, 20) leads round it, north or south."""
    t = np.zeros((40, 80), np.uint8)
    t[5:35, 10:64] = int(Terrain.WATER)
    return WorldGrid(t)


def test_walk_to_parks_the_builder_on_the_path_and_never_in_the_lake(gd, P):
    from factorio_rl.solvers.steps import Timeline
    g = _lake()
    home, chest = (2.0, 20.0), (66.0, 20.0)
    m = GridMetric(g, P)
    full = m.walk(home, chest)
    assert full > 64 + 10                                    # the straight line is 64 tiles, the way round is much longer
    tl = Timeline(P, m, home)
    tl.walk_to(chest, P.chest_reach, note="to a store")      # stops 10 tiles (the chest reach) before the end of the PATH
    x, y = tl.pos
    assert int(g.terrain[int(math.floor(y)), int(math.floor(x))]) != int(Terrain.WATER)
    assert math.hypot(chest[0] - x, chest[1] - y) <= P.chest_reach + 1e-6           # within reach of the chest, as the path length said
    assert full - P.chest_reach - 1.0 <= tl.steps[-1].tiles <= full - P.chest_reach + 1.0    # the path less the reach, give or take the tile-centre geometry
    tl.walk_to(home, P.chest_reach, note="to the stockpile")  # raised Unreachable when the builder had been parked in the middle of the lake
    for s in tl.steps:
        assert int(g.terrain[int(math.floor(s.to[1])), int(math.floor(s.to[0]))]) != int(Terrain.WATER)


def test_a_job_across_the_lake_is_planned_and_walks_home(gd, P):
    g = _lake()
    job = JobSpec.build((66.0, 20.0), [Placement(FURN, 66.0, 20.0)], home=(2.0, 20.0))
    plan = plan_job(job, gd, grid=g)
    assert plan.end_pos == pytest.approx((2.0, 20.0), abs=P.chest_reach)
    for s in plan.steps:
        if s.kind == "walk":
            assert int(g.terrain[int(math.floor(s.to[1])), int(math.floor(s.to[0]))]) != int(Terrain.WATER)
    check(plan, gd, P)


def test_the_straight_metric_still_walks_the_straight_line(gd, P):
    from factorio_rl.solvers.steps import Timeline
    m = StraightMetric(P.path_ratio)
    tl = Timeline(P, m, (0.0, 0.0))
    tl.walk_to((30.0, 40.0), 10.0)                           # 50 tiles straight, 57.5 of path: stop after 47.5 of them, i.e. at 47.5 / 57.5 of the line
    f = (P.path_ratio * 50 - 10) / (P.path_ratio * 50)
    assert tl.pos == pytest.approx((30 * f, 40 * f))


def test_the_ore_probe_is_derived_from_gamedata_and_the_dump_group_is_never_read(gd, tmp_path):
    import json
    from factorio_rl.solvers.steps import DATA_FILE
    f = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    assert f["measured"]["ore_probe_resource"] in gd.resources
    del f["dump"]                                            # a facts file without the "dump" group (listed there only for checking) loads the same way
    q = tmp_path / "walk_mine.json"
    q.write_text(json.dumps(f), encoding="utf-8")
    assert Params.load(gd, path=q).ore_extra_ticks == Params.load(gd).ore_extra_ticks == 1
    f["measured"]["ore_probe_resource"] = "no-such-ore"
    q = tmp_path / "other_probe.json"                        # (the facts are cached per path)
    q.write_text(json.dumps(f), encoding="utf-8")
    with pytest.raises(Infeasible):
        Params.load(gd, path=q)


# ------------------------------------------------------------------------------------------------------------------- issue 12: the builder stops within reach
def _stands_within(tl, g, target, reach):
    x, y = tl.pos
    assert math.hypot(target[0] - x, target[1] - y) <= reach + 1e-9, (tl.pos, target, reach)
    if g is not None:
        assert int(g.terrain[int(math.floor(y)), int(math.floor(x))]) not in (int(Terrain.WATER), int(Terrain.CLIFF), int(Terrain.ROCK))


def test_issue_12_open_ground_walk_ends_within_ten_tiles_of_the_target(gd, P):
    from factorio_rl.solvers.steps import Timeline
    g = WorldGrid(np.zeros((40, 40), np.uint8))
    a, b = (2.7, 20.7), (30.9, 20.9)                  # the reported walk: it used to end at (20, 20), 10.94 from the target
    tl = Timeline(P, GridMetric(g, P), a)
    tl.walk_to(b, 10.0, note="to a chest")
    _stands_within(tl, g, b, 10.0)
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    assert d - 10.0 <= tl.steps[-1].tiles <= d - 10.0 + 0.3          # no shorter than the straight line allows, and not much longer (it stops short of 10 by the margin)


def test_issue_12_tree_walk_ends_within_the_measured_reach(gd, P):
    from factorio_rl.solvers.steps import Timeline
    g = WorldGrid(np.zeros((40, 40), np.uint8))
    a, tree = (2.5, 20.5), (30.5, 25.5)                # it used to end 3.54 away; the E0 probe measured "cannot reach" at 3.2
    tl = Timeline(P, GridMetric(g, P), a)
    tl.walk_to(tree, P.reach_entity["tree"], note="to tree-01")
    _stands_within(tl, g, tree, P.reach_entity["tree"])
    assert math.hypot(tree[0] - tl.pos[0], tree[1] - tl.pos[1]) <= load_facts()["measured"]["reach_to_entity_centre_yes_no"]["tree"][0]


def _river():
    """40 x 40; a river 3 tiles wide at columns 12-14, rows 0-29: the ford is the open ground at rows 30-39."""
    t = np.zeros((40, 40), np.uint8)
    t[0:30, 12:15] = int(Terrain.WATER)
    return WorldGrid(t)


def test_issue_12_a_target_across_a_river_within_reach_is_charged_about_one_tile(gd, P):
    from factorio_rl.solvers.steps import Timeline
    g = _river()
    a, b = (10.5, 20.5), (17.5, 20.5)                  # 7 tiles away, across 3 tiles of river, reach 6
    m = GridMetric(g, P)
    assert m.walk(a, b) > 20                           # the path to the target goes round by the ford: it used to be charged this length less the reach
    tl = Timeline(P, m, a)
    ticks = tl.walk_to(b, 6.0, note="to a placement")
    _stands_within(tl, g, b, 6.0)
    assert 0.9 <= tl.steps[-1].tiles <= 1.3            # the bank is at 11.55: one tile and a bit
    assert ticks == walk_ticks(tl.steps[-1].tiles, P) and ticks < 10


def test_issue_12_a_blocked_target_with_no_reachable_ground_in_reach_is_unreachable(gd, P):
    from factorio_rl.solvers.steps import Timeline
    t = np.zeros((20, 20), np.uint8)
    t[:, 8:] = int(Terrain.WATER)                      # everything east of column 8 is water: a target at (15, 10) is 7 from the bank
    tl = Timeline(P, GridMetric(WorldGrid(t), P), (2.5, 10.5))
    with pytest.raises(Unreachable):
        tl.walk_to((15.5, 10.5), 3.0)


def _scattered(rng, water):
    t = np.zeros((64, 64), np.uint8)
    if water:
        t[rng.random((64, 64)) < 0.06] = int(Terrain.WATER)
        for _ in range(3):                             # and a few lakes
            x, y, w, h = rng.integers(5, 50), rng.integers(5, 50), rng.integers(3, 10), rng.integers(3, 10)
            t[y:y + h, x:x + w] = int(Terrain.WATER)
    return WorldGrid(t)


@pytest.mark.parametrize("water", [False, True])
def test_issue_12_two_thousand_seeded_walks_end_within_reach_and_never_on_water(gd, P, water):
    from factorio_rl.solvers.steps import Timeline
    rng = np.random.default_rng(12 + int(water))
    reaches = [P.chest_reach, P.build_reach, P.reach_entity["tree"], P.reach_entity["big-rock"], P.reach_entity["huge-rock"]]
    done = skipped = 0
    g = _scattered(rng, water)
    land = np.argwhere(g.terrain == 0)
    m = GridMetric(g, P)
    while done < 2000:
        if water and done % 200 == 0:
            g = _scattered(rng, water)
            land = np.argwhere(g.terrain == 0)
            m = GridMetric(g, P)
        (sy, sx), (ty, tx) = land[rng.integers(len(land))], land[rng.integers(len(land))]
        a = (sx + float(rng.random()), sy + float(rng.random()))
        b = (tx + float(rng.random()), ty + float(rng.random()))
        r = float(reaches[int(rng.integers(len(reaches)))])
        tl = Timeline(P, m, a)
        try:
            tl.walk_to(b, r)
        except Unreachable:
            skipped += 1
            assert water
            continue
        done += 1
        _stands_within(tl, g, b, r)
        walked = sum(s.tiles for s in tl.steps)
        assert walked >= max(0.0, math.hypot(b[0] - a[0], b[1] - a[1]) - r) - 1e-9      # never charged less than the straight line allows
    assert skipped < 400


def test_validate_plan_flags_a_walk_out_of_reach_and_a_builder_parked_in_water(gd, P):
    from dataclasses import replace
    from factorio_rl.solvers.validate import validate_recorded
    g = _river()
    plan = plan_job(JobSpec.build((30.0, 20.0), [Placement(FURN, 30.0, 20.0)], home=(2.0, 20.0)), gd, grid=g)
    assert validate_recorded(plan) == []
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    bad = list(plan.steps)
    bad[i] = replace(bad[i], to=(bad[i].to[0] - 5.0, bad[i].to[1]))
    assert validate_recorded(replace(plan, steps=tuple(bad)))
    wet = list(plan.steps)
    wet[i] = replace(wet[i], to=(13.5, 10.5), via=tuple(wet[i].via[:-1]) + ((13.5, 10.5),))
    assert any("blocked ground" in e for e in validate_recorded(replace(plan, steps=tuple(wet))))
    place = next(k for k, s in enumerate(plan.steps) if s.kind == "place")
    far = list(plan.steps)
    far[place] = replace(far[place], at=(0.0, 0.0))
    assert any("place" in e for e in validate_recorded(replace(plan, steps=tuple(far))))
    assert validate_recorded(replace(plan, steps=tuple(bad))) and validate_recorded(replace(plan, steps=tuple(wet)))


def test_a_rock_is_walked_to_by_its_centre_not_its_top_left_tile(gd, P):
    from factorio_rl.solvers.steps import Timeline
    t = np.zeros((30, 40), np.uint8)
    t[10:12, 20:22] = int(Terrain.ROCK)                # a 2 x 2 rock: tiles (20..21, 10..11), centre (21, 11)
    g = WorldGrid(t, names=("tree-01", "big-rock"))
    g.entity_id[10:12, 20:22] = 7
    g.proto[10:12, 20:22] = 1
    (c,) = clearings_in(g, [(20, 10), (21, 10), (20, 11), (21, 11)], gd, P)
    assert (c.x, c.y) == (21.0, 11.0) and c.reach == pytest.approx(3.5 - 0.1)
    tl = Timeline(P, GridMetric(g, P), (2.5, 11.5))
    from factorio_rl.solvers.clearing import clearing_steps
    clearing_steps(tl, [c], gd, P, grid=g)
    assert math.hypot(21.0 - tl.pos[0], 11.0 - tl.pos[1]) <= c.reach
    # a lone tree: its tile centre
    t2 = np.zeros((30, 40), np.uint8)
    t2[5, 5] = int(Terrain.TREE)
    g2 = WorldGrid(t2, names=("tree-01", "big-rock"))
    g2.entity_id[5, 5] = 1
    g2.proto[5, 5] = 0
    (tr,) = clearings_in(g2, [(5, 5)], gd, P)
    assert (tr.x, tr.y) == (5.5, 5.5)


# ------------------------------------------------------------------------------------------------------------------- review of issue 12: clearance, centres, reach recorded
def _blocked_grid(style, rng):
    t = np.zeros((64, 64), np.uint8)
    W = int(Terrain.WATER)
    if style == "scattered":
        t[rng.random((64, 64)) < 0.08] = W
        for _ in range(3):
            x, y, w, h = rng.integers(5, 50), rng.integers(5, 50), rng.integers(3, 10), rng.integers(3, 10)
            t[y:y + h, x:x + w] = W
    elif style == "maze":                                   # walls on every other row with one or two gaps, and short walls between
        for y in range(2, 62, 2):
            t[y, :] = W
            for gx in rng.integers(0, 64, 2):
                t[y, gx] = 0
        t[rng.random((64, 64)) < 0.03] = W
    else:                                                   # "corners": many small blocks, so that inner and outer corners are everywhere
        for _ in range(60):
            x, y, w, h = rng.integers(0, 60), rng.integers(0, 60), rng.integers(1, 5), rng.integers(1, 5)
            t[y:y + h, x:x + w] = W
    return WorldGrid(t)


def _clearance(m, pos):
    """The distance from ``pos`` to the nearest blocked tile (the tile boxes), looked up over the 5 x 5 tiles around it."""
    ix, iy = int(math.floor(pos[0])), int(math.floor(pos[1]))
    best = math.inf
    H, W = m.cost.shape
    for y in range(max(0, iy - 2), min(H, iy + 3)):
        for x in range(max(0, ix - 2), min(W, ix + 3)):
            if math.isinf(m.cost[y, x]):
                best = min(best, math.hypot(max(x - pos[0], 0.0, pos[0] - x - 1.0), max(y - pos[1], 0.0, pos[1] - y - 1.0)))
    return best


@pytest.mark.parametrize("style", ["scattered", "maze", "corners"])
def test_the_walk_ends_at_least_the_characters_half_width_from_blocked_ground_and_within_reach(gd, P, style):
    from factorio_rl.solvers.steps import Timeline
    hw = gd.character["collision_half_width"]
    assert 0.1 < hw < 0.5 and P.char_half_width == hw       # from the data: the character's collision box, about +-0.2
    rng = np.random.default_rng(77 + len(style))
    reaches = [P.chest_reach, P.reach_entity["tree"], P.reach_entity["big-rock"], P.reach_entity["huge-rock"]]
    walked = 0
    for k in range(10):
        g = _blocked_grid(style, rng)
        m = GridMetric(g, P)
        land = np.argwhere(g.terrain == 0)
        for _ in range(200):
            (sy, sx), (ty, tx) = land[rng.integers(len(land))], land[rng.integers(len(land))]
            a = (sx + float(rng.random()), sy + float(rng.random()))
            b = (tx + float(rng.random()), ty + float(rng.random()))
            r = float(reaches[int(rng.integers(len(reaches)))])
            tl = Timeline(P, m, a)
            try:
                tl.walk_to(b, r)
            except Unreachable:
                continue
            _stands_within(tl, g, b, r)
            if tl.steps:
                walked += 1
                assert _clearance(m, tl.pos) >= hw - 1e-9, (style, a, b, r, tl.pos)
    assert walked > 300


def test_pieces_of_a_route_stand_at_their_footprint_centres_and_capsule_tiles_are_walked_to_by_centre(gd, P):
    from factorio_rl.solvers.router import Piece, Route
    from factorio_rl.solvers.clearing import capsule_steps
    from factorio_rl.solvers.steps import Timeline
    belt = "transport-belt"
    w, h = gd.footprints[belt]
    r = Route("belt", (Piece(belt, 3, 4, 0), Piece(belt, 4, 4, 0)), 0.0)
    j = job_from_route(r, gd=gd)
    assert [(p.x, p.y) for p in j.stops[0].placements] == [(3 + w / 2, 4 + h / 2), (4 + w / 2, 4 + h / 2)] and j.stops[0].tile == (3, 4)    # a Stop.tile is a tile number
    assert [(p.x, p.y) for p in job_from_route(r).stops[0].placements][0] == (3.5, 4.5)         # without GameData: one tile, its centre
    tl = Timeline(P, StraightMetric(P.path_ratio), (0.0, 0.0))
    capsule_steps(tl, [(40, 0)], gd, P)
    assert tl.steps[-1].kind == "throw" and tl.steps[-1].to == (40.5, 0.5)


def test_validate_plan_ignores_the_reach_and_target_a_step_claims(gd, P):
    """Since issue 21 the validator derives every reach and target itself: what a step records about its own reach or target changes nothing."""
    from dataclasses import replace
    plan = plan_job(JobSpec.build((30.0, 0.0), [Placement(FURN, 30.0, 0.0)], home=(0.0, 0.0)), gd)
    assert validate_recorded(plan) == []
    have = {s.kind for s in plan.steps}
    assert {"walk", "place"} <= have
    forged = tuple(replace(s, reach=0.0 if k % 2 else 99.0, target=None if s.kind == "walk" else s.target) for k, s in enumerate(plan.steps))
    assert validate_recorded(replace(plan, steps=forged)) == []


def test_picking_up_uses_the_reach_distance_and_building_the_build_distance(gd, P):
    p2 = Params.load(gd, build_reach=6.0)                    # a character whose build distance is shorter than its reach distance
    far = JobSpec.build((40.0, 0.0), [Placement(FURN, 40.0, 0.0)], home=(0.0, 0.0))
    built = plan_job(far, gd, params=p2)
    picked = plan_job(JobSpec.build((40.0, 0.0), [Placement(FURN, 40.0, 0.0)], home=(0.0, 0.0), kind="remove"), gd, params=p2)
    assert kinds(built, "place")[0].reach == 6.0 and kinds(picked, "pick")[0].reach == P.chest_reach == gd.character["reach_distance"]
    assert kinds(picked, "walk")[0].tiles < kinds(built, "walk")[0].tiles            # the pick-up walk stops 4 tiles earlier


def test_a_start_on_a_tile_edge_next_to_water_starts_on_the_land_side(gd, P):
    from dataclasses import replace
    from factorio_rl.solvers.steps import Timeline
    g = _river()                                           # water at columns 12 to 14, rows 0 to 29
    plan = plan_job(JobSpec.build((5.0, 20.0), [Placement(FURN, 5.0, 20.0)], home=(12.0, 10.0)), gd, grid=g)   # the home is the east edge of land column 11
    assert validate_recorded(plan) == []
    w = next(s for s in plan.steps if s.kind == "walk")
    assert w.at == (12.0, 10.0) and w.via[0] == w.at and all(p[0] < 12.0 for p in w.via[1:])      # it steps west onto the land, never east into the water
    bad = replace(w, via=(w.at, (12.2, 10.0), w.to))                                          # the old step in: (12.2, 10) is water
    assert any("blocked ground" in e for e in validate_recorded(replace(plan, steps=(bad,) + tuple(s for s in plan.steps if s is not w))))
    t = np.zeros((20, 20), np.uint8)
    t[9:11, 11:13] = int(Terrain.WATER)                    # all four tiles that meet at (12, 10) are water
    with pytest.raises(Unreachable):
        Timeline(P, GridMetric(WorldGrid(t), P), (12.0, 10.0)).walk_to((2.5, 10.5), 3.0)


# ======================================================================================================================================================
# Issue 21 (fourth review, T1 to T10): rocks on a route, an independent validator
# ======================================================================================================================================================
from dataclasses import replace as _replace          # noqa: E402

from factorio_rl.solvers import trips as _trips      # noqa: E402
from factorio_rl.solvers.router import Clearing, NoRoute     # noqa: E402
from factorio_rl.solvers.steps import Timeline       # noqa: E402

NOUG = {"underground-belt": 0}                       # no undergrounds in stock: they would hop a wall by themselves
_PROTOS = {"tree": (Terrain.TREE, 0), "big": (Terrain.ROCK, 1), "huge": (Terrain.ROCK, 2)}


def _world(w, h):
    return WorldGrid(np.zeros((h, w), np.uint8), names=("tree-01", "big-rock", "huge-rock"))


def _put(g, x, y, w, h, kind):
    """A tree or rock entity on the tiles (x..x+w-1, y..y+h-1); returns its entity id."""
    terr, proto = _PROTOS[kind]
    eid = int(g.entity_id.max()) + 1
    g.terrain[y:y + h, x:x + w] = int(terr)
    g.entity_id[y:y + h, x:x + w] = eid
    g.proto[y:y + h, x:x + w] = proto
    return eid


def _centre(g, eid):
    ys, xs = np.nonzero(g.entity_id == eid)
    return ((xs.min() + xs.max() + 1) / 2.0, (ys.min() + ys.max() + 1) / 2.0)


def _measured_yes(cls):
    return load_facts()["measured"]["reach_to_entity_centre_yes_no"][cls][0]


# ---------------------------------------------------------------------------------------------------------------- T1
def test_t1_a_cleared_huge_rock_on_a_route_is_mined_from_within_reach_of_its_true_centre(gd, P):
    """The reviewer's case: a column of 3 x 3 rocks at x 40..42, a belt from (30, 14) to (50, 14), planned with ``plan_job`` from the route's own
    ``router.Clearing`` entries.  The planner stood 5.05 from the rock's centre (reach 4.0; the game refused at 5.0); now within 3.6 of it."""
    g = _world(60, 30)
    ids = [_put(g, 40, y0, 3, 3, "huge") for y0 in range(2, 26, 3)]
    route = find_route(g, Mover.belt(gd), (30, 14), (50, 14), costs=CostModel.from_gamedata(gd), stock=NOUG)
    assert route.clearings and all(isinstance(c, Clearing) for c in route.clearings)
    plan = plan_job(job_from_route(route, gd=gd, home=(30.0, 14.0)), gd, grid=g)
    mines = kinds(plan, "mine")
    assert len(mines) == len(route.clearings) == 1                      # the rock at rows 14 to 16 only: one column of tiles
    centre = _centre(g, route.clearings[0].entity_id)
    assert centre == (41.5, 15.5)                                       # worked by hand: tiles 40..42 and 14..16
    (s,) = mines
    assert s.to == centre                                               # the planner's target is the footprint centre, not the tile (40, 14)
    d = math.hypot(s.at[0] - centre[0], s.at[1] - centre[1])
    assert d <= 4.0 and d <= 4.0 - 0.4 + 1e-6                           # the measured "yes" 4.0; the box reading takes 1.5 - 1.1 off (data file)
    assert validate_recorded(plan) == []


def test_t1_2x2_and_1x1_rocks_and_trees_are_walked_to_by_their_own_centres(gd, P):
    for kind, size, cls in (("big", 2, "big-rock"), ("big", 1, "big-rock"), ("tree", 1, "tree")):
        g = _world(60, 30)
        ids = [_put(g, 40, y0, size, size, kind) for y0 in range(2, 26, size)]
        route = find_route(g, Mover.belt(gd), (30, 14), (50, 14), costs=CostModel.from_gamedata(gd), stock=NOUG)
        plan = plan_job(job_from_route(route, gd=gd, home=(30.0, 14.0)), gd, grid=g)
        for s, c in zip(kinds(plan, "mine"), sorted(route.clearings, key=lambda c: (c.y, c.x))):
            centre = _centre(g, c.entity_id)
            assert s.to == centre
            assert math.hypot(s.at[0] - centre[0], s.at[1] - centre[1]) <= _measured_yes(cls) + 1e-9
        assert validate_recorded(plan) == []


def test_t1_without_the_grid_a_multi_tile_rock_is_at_its_tile_centre_and_the_validator_says_the_same(gd, P):
    c = Clearing(entity_id=5, x=45, y=0, proto="big-rock", seconds=4.0, yields=())
    plan = plan_job(JobSpec.build((45.0, 0.0), [Placement(FURN, 45.0, 0.0)], home=(0.0, 0.0), clearings=(c,)), gd)
    (s,) = kinds(plan, "mine")
    assert s.to == (45.5, 0.5) and validate_recorded(plan) == []


# ---------------------------------------------------------------------------------------------------------------- T2
@pytest.fixture()
def forged(gd):
    g = _river()
    plan = plan_job(JobSpec.build((30.0, 20.0), [Placement(FURN, 30.0, 20.0)], home=(2.0, 20.0)), gd, grid=g)
    walks = [i for i, s in enumerate(plan.steps) if s.kind == "walk"]
    assert validate_recorded(plan) == [] and walks
    return g, plan, walks[0]


def _with(plan, i, **kw):
    steps = list(plan.steps)
    steps[i] = _replace(steps[i], **kw)
    return _replace(plan, steps=tuple(steps))


def test_forgery_1_a_walk_charged_zero_ticks_is_refused(forged):
    g, plan, i = forged
    errs = validate_recorded(_with(plan, i, ticks=0))
    assert any("charged 0 ticks" in e or "cannot be walked in 0 ticks" in e for e in errs)


def test_forgery_2_a_walk_charged_minus_300_ticks_is_refused(forged):
    g, plan, i = forged
    errs = validate_recorded(_with(plan, i, ticks=-300))
    assert any("charged -300 ticks" in e for e in errs) and any("step model of this planner charges" in e for e in errs)


def test_forgery_3_a_via_elsewhere_on_the_map_is_refused(forged):
    g, plan, i = forged
    w = plan.steps[i]
    errs = validate_recorded(_with(plan, i, via=((30.5, 3.5), (31.5, 3.5), (32.5, 3.5))))
    assert any("polyline runs" in e for e in errs)
    # a via that starts and ends in the right places but goes through the river
    errs = validate_recorded(_with(plan, i, via=(w.at, (13.5, 5.5), w.to)))
    assert any("overlaps blocked ground" in e for e in errs)


def test_forgery_4_a_builder_parked_on_the_bank_line_is_refused(forged):
    g, plan, i = forged
    w = plan.steps[i]
    bank = (12.0, 20.0)                                    # the east edge of land column 11: the water begins there
    errs = validate_recorded(_with(plan, i, to=bank, via=(w.at, bank)))
    assert any("overlaps blocked ground" in e for e in errs)


def test_forgery_5_a_builder_parked_a_millimetre_from_the_water_is_refused(forged):
    g, plan, i = forged
    w = plan.steps[i]
    near = (11.801, 20.5)                                  # the box's east side 0.001 inside the water
    errs = validate_recorded(_with(plan, i, to=near, via=(w.at, near)))
    assert any("overlaps blocked ground" in e for e in errs)
    ok = (11.799, 20.5)                                    # 0.001 on the right side of the character's half width: the box's side is 0.001 clear of the water
    assert not any("overlaps" in e for e in validate_recorded(_with(plan, i, to=ok, via=(w.at, ok))))


def test_forgery_6_a_walk_through_the_shared_corner_of_two_ponds_is_refused(gd):
    g = _world(40, 20)
    g.terrain[10:12, 10:12] = int(Terrain.WATER)           # ponds (10..11, 10..11) and (12..13, 12..13) share the corner (12, 12)
    g.terrain[12:14, 12:14] = int(Terrain.WATER)
    plan = plan_job(JobSpec.build((30.5, 12.5), [Placement(FURN, 30.5, 12.5)], home=(11.0, 12.0)), gd, grid=g)
    assert validate_recorded(plan) == []
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    w = plan.steps[i]
    corner = ((11.5, 12.5), (12.5, 11.5))                  # the two free tiles on the diagonal: the way between the ponds
    bad = _with(plan, i, via=(w.at,) + corner + (w.to,))
    assert any("overlaps blocked ground" in e for e in validate_recorded(bad))


def _tree_job(gd):
    g = _world(50, 20)
    _put(g, 25, 10, 1, 1, "tree")
    c = Clearing(entity_id=1, x=25, y=10, proto="tree-01", seconds=1.1, yields=())
    plan = plan_job(JobSpec.build((25.5, 10.5), [Placement(FURN, 25.5, 10.5)], home=(2.0, 10.0), clearings=(c,)), gd, grid=g)
    assert validate_recorded(plan) == [] and kinds(plan, "mine")
    return g, plan


def test_forgery_7_a_tree_mined_with_reach_10_is_refused(gd):
    g, plan = _tree_job(gd)
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    m = next(k for k, s in enumerate(plan.steps) if s.kind == "mine")
    w, mine = plan.steps[i], plan.steps[m]
    far = (mine.to[0] - 8.0, mine.to[1])                   # the builder stops 8 tiles from the tree and records "reach 10" everywhere
    forged = _with(plan, i, to=far, via=(w.at, far), reach=10.0, tiles=far[0] - w.at[0])
    forged = _with(forged, m, at=far, reach=10.0)
    errs = validate_recorded(forged)
    assert any("mined from" in e and "the reach is 3.0" in e for e in errs)


def test_forgery_8_a_mine_target_moved_three_tiles_is_refused(gd):
    g, plan = _tree_job(gd)
    m = next(k for k, s in enumerate(plan.steps) if s.kind == "mine")
    s = plan.steps[m]
    errs = validate_recorded(_with(plan, m, to=(s.to[0] + 3.0, s.to[1])))
    assert any("is not (or no longer) a clearing of the job" in e for e in errs)
    assert any("is never mined" in e for e in errs)


def test_the_validator_derives_its_own_blocked_mask_not_the_plans(gd):
    """The metric's cost array is the planner's: change it behind the planner's back and the verdict does not move."""
    g, plan = _tree_job(gd)
    plan.metric.cost[:] = 1.0                              # a metric that thinks every tile is free
    g2 = g.copy()
    g2.terrain[8:13, 10:12] = int(Terrain.WATER)           # water the plan walks across (rows 8..12 at x 10..11 on its way east)
    assert validate_recorded(plan, grid=g2)


def test_the_validator_checks_continuity_placements_and_reach_of_a_placement(gd, forged):
    g, plan, i = forged
    p = next(k for k, s in enumerate(plan.steps) if s.kind == "place")
    s = plan.steps[p]
    assert any("stood at" in e for e in validate_recorded(_with(plan, p, at=(s.at[0] - 5.0, s.at[1]))))          # starts where the builder did not stand
    assert any("not (or no longer) a placement" in e for e in validate_recorded(_with(plan, p, to=(s.to[0] + 3.0, s.to[1]))))
    assert any("never placed" in e for e in validate_recorded(_with(plan, p, to=(s.to[0] + 3.0, s.to[1]))))
    gap = [_replace(x, t0=x.t0 + 7) if k > p else x for k, x in enumerate(plan.steps)]
    assert any("but the step before ended" in e for e in validate_recorded(_replace(plan, steps=tuple(gap))))


def test_a_plan_the_validator_cannot_check_independently_says_so(gd):
    plan = plan_job(JobSpec.build((30.0, 0.0), [Placement(FURN, 30.0, 0.0)]), gd)
    assert validate_recorded(_replace(plan, gd=None)) and validate_recorded(plan, gd=gd) == []


# ---------------------------------------------------------------------------------------------------------------- T3
def test_the_environment_hook_in_plan_job_cannot_be_bypassed(gd, monkeypatch):
    """plan_job validates every plan it makes when the variable is set (conftest sets it for the session): a forged plan raises PlanInvalid and is
    ALSO recorded where a broad ``except`` cannot hide it.  The record is removed again so that the session does not fail on purpose."""
    import os
    assert os.environ.get(_trips.VALIDATE_ENV)
    real = _trips._Planner.run

    def forging(self):
        plan = real(self)
        i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
        steps = list(plan.steps)
        steps[i] = _replace(steps[i], ticks=0)
        return _replace(plan, steps=tuple(steps))
    monkeypatch.setattr(_trips._Planner, "run", forging)
    before = len(_trips.VALIDATION["failures"])
    try:
        try:
            plan_job(job_at(40, {FURN: 1}), gd)
        except Exception:                                  # a test (or caller) with a broad except, as the review feared
            pass
        else:
            pytest.fail("a forged plan was not refused")
        assert len(_trips.VALIDATION["failures"]) == before + 1
    finally:
        del _trips.VALIDATION["failures"][before:]


def _fuzz_world(rng):
    """A random 70 x 40 world: ponds, scattered trees, 1-tile rocks and, across the way, a wall of 2 x 2 or 3 x 3 rocks (or a cliff wall)."""
    g = _world(70, 40)
    for _ in range(int(rng.integers(0, 4))):
        x, y, w, h = int(rng.integers(3, 60)), int(rng.integers(2, 34)), int(rng.integers(2, 7)), int(rng.integers(2, 7))
        g.terrain[y:y + h, x:x + w] = int(Terrain.WATER)
    wx = int(rng.integers(30, 40))
    cliff = rng.random() < 0.35
    size = int(rng.choice([1, 2, 3, 3]))
    if cliff:
        g.terrain[:, wx:wx + 2] = int(Terrain.CLIFF)
    else:
        for y0 in range(0, 40 - size + 1, size):
            if not (g.terrain[y0:y0 + size, wx:wx + size] != 0).any():
                _put(g, wx, y0, size, size, "tree" if size == 1 and rng.random() < 0.3 else ("huge" if size == 3 else "big"))
    for _ in range(int(rng.integers(0, 120))):
        x, y = int(rng.integers(0, 70)), int(rng.integers(0, 40))
        if g.terrain[y, x] == 0:
            _put(g, x, y, 1, 1, "tree" if rng.random() < 0.8 else "big")
    return g, wx, cliff


def _free_point(g, rng, xlo, xhi):
    for _ in range(500):
        x, y = int(rng.integers(xlo, xhi)), int(rng.integers(1, g.H - 1))
        if (g.terrain[y - 1:y + 2, x - 1:x + 2] == 0).all():
            return x, y
    return None


def _fuzz_jobs(gd, n, seed=21, params=None):
    """Yield (grid, plan) for ``n`` seeded jobs: routes with clearings and capsule steps, refuel batches and builds, all on grids."""
    rng = np.random.default_rng(seed)
    cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
    ex = gd.cliff["explosive"]
    made = 0
    while made < n:
        g, wx, cliff = _fuzz_world(rng)
        a, b = _free_point(g, rng, 3, wx - 6), _free_point(g, rng, wx + 6, 67)
        if a is None or b is None:
            continue
        kind = ("route", "route", "route", "refuel", "build")[int(rng.integers(0, 5))]
        home = (float(a[0]), float(a[1]))
        try:
            if kind == "route":
                route = find_route(g, belt, a, b, costs=cm, stock=({**NOUG, ex: 20} if cliff else NOUG))
                job = job_from_route(route, gd=gd, home=home)
            elif kind == "refuel":
                pts = [_free_point(g, rng, 3, 67) for _ in range(int(rng.integers(1, 5)))]
                job = housekeeping_job("refuel", [(p, {"coal": 50}) for p in pts if p], home=home)
            else:
                job = JobSpec.build((b[0] + 1.0, b[1] + 1.0), [Placement(FURN, b[0] + 1.0, b[1] + 1.0), Placement(FURN, b[0] + 3.0, b[1] + 1.0)], home=home,
                                    clearings=clearings_in(g, [(b[0] + i, b[1] + j) for i in range(4) for j in range(2)], gd, params or Params.load(gd)))   # two 2x2 furnaces: 4x2 tiles
            plan = plan_job(job, gd, grid=g, params=params)
        except (NoRoute, Unreachable, Infeasible):
            continue
        made += 1
        yield g, plan


def test_t3_three_hundred_seeded_jobs_on_grids_validate_independently(gd):
    n = {"plans": 0, "mine": 0, "mine_multi": 0, "throw": 0, "give": 0, "walk": 0, "beyond": 0}
    yes = load_facts()["measured"]["reach_to_entity_centre_yes_no"]
    for g, plan in _fuzz_jobs(gd, 300):
        errs = validate_recorded(plan, grid=g, gd=gd)
        assert errs == [], errs[:3]
        n["plans"] += 1
        for s in plan.steps:
            n[s.kind] = n.get(s.kind, 0) + 1
            if s.kind == "mine":
                cx, cy = s.to
                n["mine_multi"] += int(g.entity_tiles()[int(cy - 0.01), int(cx - 0.01)] > 1)
                cls = {"tree-01": "tree", "big-rock": "big-rock", "huge-rock": "huge-rock"}[s.entity]
                n["beyond"] += int(math.hypot(s.at[0] - cx, s.at[1] - cy) > yes[cls][0] + 1e-9)
    assert n["plans"] == 300 and n["beyond"] == 0                    # the reviewer's fuzz: 135 of 676 mine steps beyond reach before
    assert n["mine"] >= 100 and n["mine_multi"] >= 40 and n["throw"] >= 10 and n["walk"] >= 300, n


def test_t3_the_session_hook_counts_what_it_validated(gd):
    v = _trips.VALIDATION
    assert v["plans"] > 0
    plan_job(job_at(30, {FURN: 1}), gd, grid=_world(60, 10))
    assert v["on_grid"] > 0


# ---------------------------------------------------------------------------------------------------------------- T4
def test_t4_a_refuel_job_stands_within_reach_of_the_chest_centre(gd):
    rng = np.random.default_rng(4)
    worst, n = 0.0, 0
    for k in range(400):
        xs = [(int(rng.integers(0, 80)), int(rng.integers(0, 80))) for _ in range(int(rng.integers(1, 5)))]
        job = housekeeping_job("refuel", [(p, {"coal": 50}) for p in xs], home=(int(rng.integers(0, 30)), int(rng.integers(0, 30))))
        plan = plan_job(job, gd, grid=_world(100, 100))                    # on a grid the walk stops exactly at the reach (the straight metric stops 1.3 tiles inside it)
        for s in plan.steps:
            if s.kind in ("give", "take"):
                n += 1
                tile = (math.floor(s.to[0]), math.floor(s.to[1]))
                assert s.to == (tile[0] + 0.5, tile[1] + 0.5)             # a one-tile chest: its tile's centre
                worst = max(worst, math.hypot(s.at[0] - s.to[0], s.at[1] - s.to[1]))
    assert n >= 400 and worst <= 10.0 + 1e-6                            # the measured "cannot reach" is 10.5: it was exceeded in 97 of 400 jobs before


def test_t4_a_two_by_two_furnace_is_reached_to_its_footprint_centre_and_a_store_too(gd):
    furn = Stop(tile=(40, 10), give={"coal": 5}, entity="stone-furnace")
    plan = plan_job(JobSpec(kind="refuel", stops=(furn,), home=(2, 3), stores=(Store((2, 3), None, entity="wooden-chest"),)), gd)
    (g,) = [s for s in plan.steps if s.kind == "give" and s.note == ""]
    assert g.to == (41.0, 11.0)
    t = next(s for s in plan.steps if s.kind == "take")
    assert t.to == (2.5, 3.5)
    assert any("centre of no store" in e for e in validate_recorded(_with_step(plan, plan.steps.index(g), to=(40.0, 10.0))))


def _with_step(plan, i, **kw):
    return _with(plan, i, **kw)


# ---------------------------------------------------------------------------------------------------------------- T5
def test_t5_a_start_outside_the_grid_or_on_blocked_ground_is_refused(gd):
    g = _world(40, 20)
    g.terrain[5:8, 5:8] = int(Terrain.WATER)
    _put(g, 20, 10, 3, 3, "huge")
    for start in ((6.5, 6.5), (21.5, 11.5), (-1.0, 5.0), (41.0, 5.0), (5.0, 25.0), (float("nan"), 3.0)):
        job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(2.0, 2.0), start=start)
        with pytest.raises(Unreachable, match="start"):
            plan_job(job, gd, grid=g)
    ok = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(2.0, 2.0), start=(2.5, 2.5))
    assert plan_job(ok, gd, grid=g).ticks > 0
    edge = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(0.0, 0.0))      # the grid's own border: the walk steps in by the half width first
    assert validate_recorded(plan_job(edge, gd, grid=g)) == []


def test_t5_the_validator_also_refuses_a_forged_start(gd):
    g = _world(40, 20)
    plan = plan_job(JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(2.0, 2.0)), gd, grid=g)
    g2 = g.copy()
    g2.terrain[1:4, 1:4] = int(Terrain.WATER)
    assert any("starts at" in e and "blocked ground" in e for e in validate_recorded(plan, grid=g2))


# ---------------------------------------------------------------------------------------------------------------- T6
def _gap_world():
    """40 x 21, a wall of water at column 20 with one tile of rock at (20, 10) in it: the only way through is to mine the rock."""
    g = _world(40, 21)
    g.terrain[:, 20] = int(Terrain.WATER)
    _put(g, 20, 10, 1, 1, "big")
    return g


def test_t6_after_a_rock_is_mined_the_walks_that_follow_go_through_the_gap(gd):
    g = _gap_world()
    c = Clearing(entity_id=1, x=20, y=10, proto="big-rock", seconds=4.0, yields=())
    job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(5.0, 10.0), clearings=(c,))
    plan = plan_job(job, gd, grid=g)                      # raised Unreachable before: the sealed wall stayed sealed after the rock was gone
    walks = kinds(plan, "walk")
    assert any(any(19.9 < p[0] < 21.1 and 10.0 < p[1] < 11.0 for p in w.via) for w in walks[1:])     # a walk after the mining passes through (20, 10)
    assert plan.ticks == plan.steps[-1].end and validate_recorded(plan) == []
    # and the same job without the rock in the way is not planned across the wall
    with pytest.raises(Unreachable):
        plan_job(JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(5.0, 10.0)), gd, grid=g)


def test_t6_a_cleared_rock_shortens_the_way_round_a_ford_and_a_shared_metric_is_not_left_cleared(gd, P):
    g = _world(40, 41)
    g.terrain[0:38, 20] = int(Terrain.WATER)             # a wall with a ford at the bottom (rows 38 to 40) ...
    _put(g, 20, 10, 1, 1, "big")                          # ... and a rock in the wall at row 10
    m = GridMetric(g, P)
    c = Clearing(entity_id=1, x=20, y=10, proto="big-rock", seconds=4.0, yields=())
    job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)] * 2, home=(5.0, 10.0), clearings=(c,))
    with_rock = plan_job(job, gd, metric=m, params=P)
    no_clear = plan_job(JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)] * 2, home=(5.0, 10.0)), gd, metric=m, params=P)
    assert sum(s.tiles for s in kinds(with_rock, "walk")) < sum(s.tiles for s in kinds(no_clear, "walk")) - 20        # the 28-tile detour by the ford is gone
    assert np.isinf(m.cost[10, 20])                       # the shared metric is back to the grid as given after the plan


# ---------------------------------------------------------------------------------------------------------------- T7
def test_t7_a_walk_never_ends_on_a_tree_tile(gd):
    rng = np.random.default_rng(7)
    ends = on_tree = 0
    for k in range(40):
        g = _world(50, 50)
        for x, y in zip(*np.nonzero(rng.random((50, 50)) < 0.15)[::-1]):
            _put(g, int(x), int(y), 1, 1, "tree")
        free = [(x, y) for y in range(50) for x in range(50) if g.terrain[y, x] == 0]
        home = free[int(rng.integers(len(free)))]
        fit = [(x, y) for x, y in free if x < 49 and y < 49 and not g.terrain[y:y + 2, x:x + 2].any()]      # the furnace is 2x2 tiles
        sites = [fit[int(rng.integers(len(fit)))] for _ in range(3)]
        job = JobSpec.build((sites[0][0] + 1.0, sites[0][1] + 1.0), [Placement(FURN, x + 1.0, y + 1.0) for x, y in sites], home=(float(home[0]), float(home[1])))
        try:
            plan = plan_job(job, gd, grid=g)
        except Unreachable:
            continue
        for s in plan.steps:
            if s.kind == "walk":
                ends += 1
                on_tree += int(g.terrain[int(math.floor(s.to[1])), int(math.floor(s.to[0]))] == int(Terrain.TREE))
    assert ends >= 100 and on_tree == 0                  # 377 of 2 994 before (the review's forest fuzz)


def test_t7_a_band_of_trees_between_the_builder_and_its_target_is_crossed_by_mining_and_never_stood_in(gd, P):
    g = _world(30, 10)
    for x in range(17, 20):
        for y in range(10):
            _put(g, x, y, 1, 1, "tree")                   # a band of trees three tiles wide across the whole map; the target is just behind it
    tl = Timeline(P, GridMetric(g, P), (5.5, 4.5))
    tl.walk_to((20.5, 4.5), 3.0)
    x, y = tl.pos
    mined = [s for s in tl.steps if s.kind == "mine"]
    assert math.hypot(20.5 - x, 4.5 - y) <= 3.0 and mined         # the way is made by mining, not walked through
    assert all(s.note == "a tree in the way" and s.ticks == 66 for s in mined)


# ---------------------------------------------------------------------------------------------------------------- T9
def test_t9_walk_to_has_a_sensible_default_reach_and_never_ends_outside_it_without_a_grid(gd, P):
    g = _world(60, 10)
    tl = Timeline(P, GridMetric(g, P), (2.5, 4.5))
    tl.walk_to((40.5, 4.5))                              # default: the build reach (10 in the data), raised Unreachable on every grid before
    assert math.hypot(40.5 - tl.pos[0], 4.5 - tl.pos[1]) <= P.build_reach
    with pytest.raises(ValueError, match="positive reach"):
        tl.walk_to((50.5, 4.5), 0.0)
    for ratio in (0.92, 1.0, 1.15, 1.48):
        p2 = Params.load(gd, path_ratio=ratio)
        tl2 = Timeline(p2, StraightMetric(ratio), (0.0, 0.0))
        tl2.walk_to((40.0, 0.0), 10.0)
        assert math.hypot(40.0 - tl2.pos[0], tl2.pos[1]) <= 10.0 + 1e-9          # 10.87 for ratio 0.92 before
        if ratio >= 1.0:                                  # unchanged: the old rule `length - reach` along the line, so the end is 10 / ratio from the target
            assert tl2.pos[0] == pytest.approx(40.0 * (ratio * 40.0 - 10.0) / (ratio * 40.0))
        else:
            assert tl2.steps[-1].tiles == pytest.approx(30.0)                    # never less than the straight line to the edge of the reach


# ---------------------------------------------------------------------------------------------------------------- the two readings of the reach
def _dump_boxes():
    import json
    raw = json.load(open(paths.GAMEDATA_CACHE / "data-raw-dump.json", encoding="utf-8"))
    return lambda n: [list(map(float, q)) for q in (raw["tree"].get(n) or raw["simple-entity"][n])["collision_box"][:2]]     # noqa: E731


def _half(box):
    (x0, y0), (x1, y1) = box
    sides = [abs(x0), abs(x1), abs(y0), abs(y1)]
    return min(sides), max(sides)


def test_the_reach_of_every_tree_and_rock_is_safe_under_both_readings_worked_from_the_dump(gd):
    """Worked here from the dump alone (boxes of every clearable, the probed entity of each class from the data file): the safe reach is
    min(yes, yes - a_probed + b_proto); under the box reading a position at that centre distance, on any side, is within yes - a_probed of the box (what the E0
    probe proved the game accepts), and within the game's own rule found by the probe of 2026-12-04 (distance to the box at most reach_resource_distance)."""
    box_of = _dump_boxes()
    f = load_facts()
    yes = f["measured"]["reach_to_entity_centre_yes_no"]
    probed = f["reach_probe"]["probed"]
    P = Params.load(gd)
    rr = float(gd.character["reach_resource_distance"])
    assert set(f["collision_boxes"]["boxes"]) == set(gd.clearables)                       # every tree and rock has its box in the file
    seen = set()
    for name, info in gd.clearables.items():
        kind = info["kind"]
        cls = "tree" if kind == "tree" else f["designed"]["rock_reach_class"][name]
        b = _half(box_of(name))[0]
        a = _half(box_of(probed[cls]))[1]
        want = min(yes[cls][0], yes[cls][0] - a + b)
        assert P.reach_of(name, kind) == pytest.approx(want), name
        assert f["collision_boxes"]["boxes"][name] == box_of(name)                           # the data file's box is the dump's
        # the worst side: along the shortest half side the box is b nearer than the centre
        assert P.reach_of(name, kind) - b <= yes[cls][0] - a + 1e-9, name
        assert P.reach_of(name, kind) - b <= rr + 1e-9, name                                  # and within the game's measured rule (2.7 to the box)
        seen.add(cls)
    assert seen == {"tree", "big-rock", "huge-rock"}
    assert P.reach_of("big-sand-rock", "rock") < 3.5            # the case the first version got wrong: a small box in the big-rock class


def test_the_reach_of_every_mining_position_of_a_fuzz_holds_under_both_readings(gd):
    box_of = _dump_boxes()
    f = load_facts()
    yes = f["measured"]["reach_to_entity_centre_yes_no"]
    probed = f["reach_probe"]["probed"]
    seen = 0
    for g, plan in _fuzz_jobs(gd, 150, seed=5):
        for s in kinds(plan, "mine"):
            cls = "tree" if gd.clearables[s.entity]["kind"] == "tree" else f["designed"]["rock_reach_class"][s.entity]
            (x0, y0), (x1, y1) = box_of(s.entity)
            dx = max(x0 - (s.at[0] - s.to[0]), 0.0, (s.at[0] - s.to[0]) - x1)
            dy = max(y0 - (s.at[1] - s.to[1]), 0.0, (s.at[1] - s.to[1]) - y1)
            assert math.hypot(s.at[0] - s.to[0], s.at[1] - s.to[1]) <= yes[cls][0] + 1e-6
            assert math.hypot(dx, dy) <= yes[cls][0] - _half(box_of(probed[cls]))[1] + 1e-6
            seen += 1
    assert seen >= 30


def test_the_centre_rule_is_still_available_and_the_collision_boxes_are_the_dumps(gd):
    box_of = _dump_boxes()
    boxes = load_facts()["collision_boxes"]["boxes"]
    for name in gd.clearables:
        assert boxes[name] == box_of(name)
    c = Params.load(gd, reach_rule="centre")
    assert c.reach_of("huge-rock", "rock") == 4.0 and c.reach_of("dry-tree", "tree") == 3.0
    with pytest.raises(ValueError):
        Params.load(gd, reach_rule="nearest")


# ---------------------------------------------------------------------------------------------------------------- the review of issue 21: validator gaps
def test_the_validator_computes_its_reach_from_the_probe_and_the_boxes_without_params(gd):
    """validate._mine_reach reads the data file and works the bound itself; a Params with a wrong reach table changes nothing."""
    from factorio_rl.solvers.validate import _mine_reach
    f = load_facts()
    box_of = _dump_boxes()
    yes = f["measured"]["reach_to_entity_centre_yes_no"]
    for name, info in gd.clearables.items():
        cls = "tree" if info["kind"] == "tree" else f["designed"]["rock_reach_class"][name]
        a = _half(box_of(f["reach_probe"]["probed"][cls]))[1]
        assert _mine_reach(name, info["kind"], f, "both") == pytest.approx(min(yes[cls][0], yes[cls][0] - a + _half(box_of(name))[0])), name
        assert _mine_reach(name, info["kind"], f, "centre") == yes[cls][0]
    assert _mine_reach("big-sand-rock", "rock", f, "both") == pytest.approx(3.25)      # not 3.5: the validator catches what the planner's first formula got wrong
    assert _mine_reach("mystery-rock", "rock", f, "both") is None


def test_a_sand_rock_mined_from_3_4_tiles_is_refused_by_the_validator(gd):
    g = _world(50, 20)
    g.names = ("tree-01", "big-sand-rock", "huge-rock")
    eid = _put(g, 25, 10, 2, 2, "big")                      # a 2 x 2 rock of the prototype index 1: big-sand-rock
    c = Clearing(entity_id=eid, x=25, y=10, proto="big-sand-rock", seconds=4.0, yields=())
    plan = plan_job(JobSpec.build((25.5, 10.5), [Placement(FURN, 25.5, 10.5)], home=(2.0, 10.0), clearings=(c,)), gd, grid=g)
    assert validate_recorded(plan) == []
    m = next(k for k, s in enumerate(plan.steps) if s.kind == "mine")
    i = max(k for k in range(m) if plan.steps[k].kind == "walk")
    mine, w = plan.steps[m], plan.steps[i]
    cx, cy = mine.to
    far = (cx - 3.4, cy)                                     # 3.4 from the centre: inside the E0 'yes' 3.5, outside the safe 3.25
    errs = validate_recorded(_with(_with(plan, i, to=far, via=(w.at, far), tiles=far[0] - w.at[0]), m, at=far))
    assert any("mined from" in e and "the reach is 3.25" in e for e in errs)


def test_forgery_9_a_placement_moved_before_the_take_of_its_items_is_refused(forged):
    g, plan, _ = forged
    t = next(k for k, s in enumerate(plan.steps) if s.kind == "take")
    p = next(k for k, s in enumerate(plan.steps) if s.kind == "place")
    errs = validate_recorded(_with(plan, t, t0=plan.steps[p].t0 + 5))
    assert any("replaying the plan in time order" in e for e in errs)


def test_forgery_10_a_take_from_a_store_that_holds_nothing_is_refused(gd):
    g = _river()
    job = JobSpec.build((30.0, 20.0), [Placement(FURN, 30.0, 20.0)], home=(2.0, 20.0), stores=(Store((2, 20), {FURN: 1}),))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == [] and kinds(plan, "take")
    empty = _replace(job, stores=(Store((2, 20), {}),))
    assert any("holds no (or no more)" in e for e in validate_recorded(plan, job=empty))
    two = _replace(job, stores=(Store((2, 20), {FURN: 1}), Store((2, 20), {FURN: 0})))
    assert validate_recorded(plan, job=two) == []                # a second chest at the same place does not matter while the first has it


def test_forgery_11_a_clearing_that_is_not_on_the_grid_and_a_capsule_tile_that_is_not_a_cliff_are_refused(gd):
    g, plan = _tree_job(gd)
    g2 = g.copy()
    g2.terrain[10, 25] = int(Terrain.GRASS) if hasattr(Terrain, "GRASS") else 0           # the tree is not there in the world the validator is given
    errs = validate_recorded(plan, grid=g2)
    assert any("has no tree-01" in e for e in errs)
    ex = gd.cliff["explosive"]
    w = _world(50, 20)
    w.terrain[10, 25] = int(Terrain.CLIFF)
    job = JobSpec(kind="connect", stops=(Stop(tile=(25, 10), capsule_tiles=((25, 10),)),), home=(2, 10), stores=(Store((2, 10), {ex: 1}),))
    cp = plan_job(job, gd, grid=w)
    assert validate_recorded(cp) == [] and kinds(cp, "throw")
    w2 = w.copy()
    w2.terrain[10, 25] = 0
    assert any("is not a cliff on the grid" in e for e in validate_recorded(cp, grid=w2))


def test_the_first_walk_exemption_applies_only_where_the_start_box_overlaps_blocked_ground(gd):
    g = _world(40, 20)
    g.terrain[10, 5] = int(Terrain.WATER)                    # one pond tile (5, 10)
    job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(4.5, 10.5), start=(4.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    w = plan.steps[i]
    into = (5.1, 10.5)                                       # 0.6 from the start, 0.1 into the water; the start's own box (4.3..4.7) is clear
    errs = validate_recorded(_with(plan, i, to=into, via=(w.at, into)))
    assert any("overlaps blocked ground" in e for e in errs)
    near = _replace(job, start=(4.9, 10.5))                  # a start whose own box (4.7..5.1) overlaps the pond: the first step in is not blamed
    p2 = plan_job(near, gd, grid=g)
    assert validate_recorded(p2) == []


# ---------------------------------------------------------------------------------------------------------------- trees as obstacles (T7, the tree slice)
def _forest(w, h, trees):
    """A grid whose trees are boxes at the given true positions: ``trees`` is [(prototype, x, y)]; every tile a box overlaps is a tree tile."""
    from factorio_rl.solvers.trees import overlapped_tiles
    g = WorldGrid(np.zeros((h, w), np.uint8), names=tuple(sorted({n for n, _, _ in trees})) or ("tree-01",))
    rows = []
    for k, (n, x, y) in enumerate(trees, 1):
        rows.append((k, n, float(x), float(y)))
        for tx, ty in overlapped_tiles(x, y, n):
            g.terrain[ty, tx] = int(Terrain.TREE)
            if g.entity_id[ty, tx] == 0:
                g.entity_id[ty, tx], g.proto[ty, tx] = k, g.names.index(n)
    g.trees = tuple(rows)
    return g


def _hits_standing_tree(plan, g, gd, upto=None):
    """Worked in the test from the dump's boxes: does any walk of the plan pass through a tree that no earlier mine step has taken away?  -> [(step, tree)]."""
    import json
    raw = json.load(open(paths.GAMEDATA_CACHE / "data-raw-dump.json", encoding="utf-8"))
    hw = float(gd.character["collision_half_width"])
    standing = {k: (n, x, y) for k, n, x, y in g.trees}
    bad = []
    for i, s in enumerate(plan.steps):
        if s.kind == "mine":
            for k, (n, x, y) in list(standing.items()):
                if abs(x - s.to[0]) < 1e-6 and abs(y - s.to[1]) < 1e-6:
                    del standing[k]
        if s.kind != "walk":
            continue
        pts = list(s.via) if s.via else [s.at, s.to]
        for p, q in zip(pts, pts[1:]):
            for k, (n, x, y) in standing.items():
                (bx0, by0), (bx1, by1) = (raw["tree"].get(n) or raw["simple-entity"][n])["collision_box"][:2]
                X0, Y0, X1, Y1 = x + bx0 - hw, y + by0 - hw, x + bx1 + hw, y + by1 + hw
                for f in np.linspace(0, 1, max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.02))):
                    px, py = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                    if X0 + 1e-6 < px < X1 - 1e-6 and Y0 + 1e-6 < py < Y1 - 1e-6:
                        bad.append((i, k))
                        break
    return bad


def test_trees_a_walk_never_passes_through_a_standing_tree(gd):
    """One tree at a true position off the tile grid on the straight line: the old walk went through its tile at weight 1.3."""
    g = _forest(50, 21, [("tree-01", 25.37, 10.62)])
    job = JobSpec.build((40.5, 10.5), [Placement(FURN, 40.5, 10.5)], home=(5.0, 10.5), start=(5.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == [] and _hits_standing_tree(plan, g, gd) == []
    assert not kinds(plan, "mine")                       # the detour round one tree is cheaper than mining it (66 ticks)
    assert any(abs(y - 10.62) > 0.5 for s in kinds(plan, "walk") for (x, y) in s.via if 24 < x < 27)


def test_trees_a_tree_that_is_crossed_has_an_earlier_mine_step(gd):
    g = _forest(40, 21, [("tree-01", 20.5, y + 0.5) for y in range(21)])        # a wall of trees from edge to edge
    job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(5.0, 10.5), start=(5.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    mines = kinds(plan, "mine")
    assert len(mines) == 1 and mines[0].note == "a tree in the way" and mines[0].ticks == 66 and mines[0].entity == "tree-01"      # once: the way home goes through the gap
    assert _hits_standing_tree(plan, g, gd) == []
    # a forged plan that keeps the walk and drops the mine step is refused
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "mine")
    forged = _replace(plan, steps=tuple(_replace(s, kind="wait", note="forged") if k == i else s for k, s in enumerate(plan.steps)))
    assert any("passes through the standing tree" in e for e in validate_recorded(forged))


def test_trees_a_site_sealed_in_by_trees_is_planned_by_mining_a_way_in(gd):
    """The 2 of 60 at 30 % trees that were Unreachable when trees were blocked: a ring of trees round the site plans, one tree is mined."""
    trees = [("tree-01", x + 0.5, y + 0.5) for x in range(26, 35) for y in range(6, 15) if x in (26, 34) or y in (6, 14)]
    g = _forest(50, 21, trees)
    job = JobSpec.build((30.5, 10.5), [Placement(FURN, 30.5, 10.5)], home=(5.0, 10.5), start=(5.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == [] and _hits_standing_tree(plan, g, gd) == []
    # the furnace is placed from within the build reach (10), so only the walk to within 10 of the site is needed: seal the START instead
    sealed = [("tree-01", x + 0.5, y + 0.5) for x in range(2, 10) for y in range(7, 15) if x in (2, 9) or y in (7, 14)]
    g2 = _forest(50, 21, sealed)
    job2 = JobSpec.build((40.5, 10.5), [Placement(FURN, 40.5, 10.5)], home=(5.0, 10.5), start=(5.5, 10.5))
    plan2 = plan_job(job2, gd, grid=g2)
    assert validate_recorded(plan2) == [] and _hits_standing_tree(plan2, g2, gd) == []
    assert 1 <= len(kinds(plan2, "mine")) <= 3


def test_trees_a_mined_tree_no_longer_stops_the_walks_that_follow(gd, P):
    g = _forest(40, 21, [("tree-01", 20.5, y + 0.5) for y in range(21)])
    m = GridMetric(g, P)
    tl = Timeline(P, m, (5.5, 10.5))
    tl.walk_to((30.5, 10.5), 3.0)
    assert len(kinds_of(tl, "mine")) == 1
    n = len(tl.steps)
    tl.walk_to((5.5, 10.5), 3.0)                                # back: through the place the mined tree stood
    assert not [s for s in tl.steps[n:] if s.kind == "mine"]
    m.reset()
    tl2 = Timeline(P, m, (5.5, 10.5))
    tl2.walk_to((30.5, 10.5), 3.0)
    assert len(kinds_of(tl2, "mine")) == 1                      # reset puts the tree back: the next plan mines it again


def kinds_of(tl, kind):
    return [s for s in tl.steps if s.kind == kind]


def test_trees_reach_to_a_tree_is_to_its_true_centre_and_its_box(gd, P):
    """A dry-tree (box 0.8 x 1.0 about a point that is not its tile's centre) at (20.3, 10.8): the builder stands within the reach of the true centre (2.8), the mine step
    is at the true centre, and the validator refuses a mine from 3.4."""
    g = _forest(40, 21, [("dry-tree", 20.3, 10.8)])
    c = Clearing(entity_id=1, x=20, y=10, proto="dry-tree", seconds=1.1, yields=())
    job = JobSpec.build((20.5, 10.5), [Placement(FURN, 20.5, 10.5)], home=(3.0, 10.5), start=(3.5, 10.5), clearings=(c,))
    plan = plan_job(job, gd, grid=g)
    (m,) = kinds(plan, "mine")
    assert m.to == (20.3, 10.8) and math.hypot(m.at[0] - 20.3, m.at[1] - 10.8) <= P.reach_of("dry-tree", "tree") + 1e-9
    assert validate_recorded(plan) == []
    i = max(k for k in range(plan.steps.index(m)) if plan.steps[k].kind == "walk")
    w = plan.steps[i]
    far = (20.3 - 3.4, 10.8)
    forged = _with(_with(plan, i, to=far, via=(w.at, far), tiles=far[0] - w.at[0]), plan.steps.index(m), at=far)
    assert any("mined from" in e for e in validate_recorded(forged))


def test_trees_clearings_in_gives_every_tree_that_overlaps_a_tile_at_its_true_position(gd, P):
    from factorio_rl.solvers.clearing import clearings_in
    g = _forest(30, 20, [("tree-01", 10.9, 10.5), ("tree-02", 11.3, 10.6), ("tree-03", 14.5, 14.5)])      # two boxes overlapping the tiles (10, 10) and (11, 10)
    cl = clearings_in(g, [(10, 10), (11, 10), (12, 10)], gd, P)
    assert sorted((c.proto, c.x, c.y) for c in cl) == [("tree-01", 10.9, 10.5), ("tree-02", 11.3, 10.6)]
    assert all(c.tiles and all(g.terrain[y, x] == int(Terrain.TREE) for x, y in c.tiles) for c in cl)


def test_trees_the_grid_read_from_the_game_keeps_the_true_positions_and_marks_every_tile_a_box_overlaps():
    from factorio_rl.exec_world import grid_from_reply
    rows = ["." * 6 for _ in range(5)]
    rows[2] = "..T..."
    g = grid_from_reply({"x0": 100, "y0": 200, "w": 6, "h": 5, "rows": rows, "trees": [["tree-01", 102.9, 202.5]], "rocks": [], "own": []})
    assert [(k, n, round(x, 6), round(y, 6)) for k, n, x, y in g.trees] == [(1, "tree-01", 2.9, 2.5)]
    tiles = {(x, y) for y in range(5) for x in range(6) if g.terrain[y, x] == int(Terrain.TREE)}
    assert tiles == {(2, 2), (3, 2)}                                   # the box 0.8 wide about x = 2.9 reaches over the line between tiles 2 and 3
    assert g.entity_id[2, 2] == g.entity_id[2, 3] == 1


def test_trees_without_trees_nothing_changes(gd, P):
    """No tree on the grid: the metric has none, the old tile search answers, and the plan has no mine step."""
    g = _world(50, 21)
    m = GridMetric(g, P)
    assert m.trees.n == 0 and not m.cnt.any()
    plan = plan_job(JobSpec.build((40.5, 10.5), [Placement(FURN, 40.5, 10.5)], home=(5.0, 10.5)), gd, grid=g)
    assert not kinds(plan, "mine") and validate_recorded(plan) == []

def test_trees_two_trees_on_one_tile_are_both_cleared_though_the_job_lists_one(gd):
    """The grid keeps one entity id per tile, so the cells planner lists one of two trees that overlap the furnace's tiles: the trip side takes the rest from the table."""
    g = _forest(40, 21, [("tree-01", 20.9, 10.5), ("tree-02", 21.4, 10.6)])
    first = clearings_in(g, [(20, 10)], gd, Params.load(gd))[:1]
    job = JobSpec.build((20.5, 10.5), [Placement(FURN, 21.0, 11.0)], home=(5.0, 10.5), start=(5.5, 10.5), clearings=tuple(first))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    assert sorted(s.to for s in kinds(plan, "mine")) == [(20.9, 10.5), (21.4, 10.6)]
    # a plan that leaves the second tree standing under the furnace is refused
    forged = _replace(plan, steps=tuple(s for s in plan.steps if not (s.kind == "mine" and s.to == (21.4, 10.6))))
    assert any("tree that is still there" in e or "inside the box" in e or "no longer" in e for e in validate_recorded(forged))


def test_trees_the_slot_reserve_is_paid_only_by_a_plan_that_mines_in_the_way(gd, P):
    """3 slots and a bill of exactly 3 stacks (50 furnaces, 50 chests, 50 inserters).  A wall of trees across the way: the crossing mine's wood needs a 4th slot, the
    plan without a reserve overflows (the control) and ``plan_job`` plans again with one slot free (a second trip).  One tree far off the way: nothing is mined, so
    nothing is reserved and the bill goes in one trip, as on a map with no trees (one far tree once turned a 79.5 stack bill from 1 trip into 2, +274 ticks)."""
    import dataclasses
    from factorio_rl.solvers import trips
    p = dataclasses.replace(P, slots=3)
    job = JobSpec.from_counts("build", (30, 10), {FURN: 50, "wooden-chest": 50, "inserter": 50}, home=(5, 10), start=(5.5, 10.5))
    wall = _forest(40, 21, [("tree-01", 20.5, y + 0.5) for y in range(21)])
    plan = plan_job(job, gd, params=p, grid=wall)
    assert validate_recorded(plan) == [] and len(plan.trips) == 2 and len(kinds(plan, "mine")) == 1
    assert max(t.peak_slots for t in plan.trips) <= 3
    with pytest.raises(InventoryError):                       # the control: the plan with no slot kept free
        trips._Planner(job, gd, p, GridMetric(wall, p), None, wall).run()
    far = _forest(40, 21, [("tree-01", 20.5, 0.5)])
    one = plan_job(job, gd, params=p, grid=far)
    assert validate_recorded(one) == [] and len(one.trips) == 1 and not kinds(one, "mine")
    assert len(plan_job(job, gd, params=p, grid=_world(40, 21)).trips) == 1
    assert abs(one.ticks - plan_job(job, gd, params=p, grid=_world(40, 21)).ticks) <= 2         # a tree in the search window moves a route by a tick or two, not by a trip


def test_trees_the_planned_cost_is_that_of_the_cheapest_walk_and_mine_sequence(gd, P):
    """Brute force on small grids with random trees at true positions: every subset of trees to mine, Dijkstra over the same tile-centre moves with them gone.
    The search's cost (charging a tree once however often the way meets it) equals the best."""
    import heapq
    from factorio_rl.exec_world import grid_from_reply
    from factorio_rl.solvers.steps import _MOVES
    hw = float(gd.character["collision_half_width"])
    rng = random.Random(8)
    names = ["tree-01", "tree-02", "tree-03", "tree-04", "tree-05", "dry-tree"]
    for _ in range(40):
        w = h = rng.choice([4, 5, 6])
        trees = [(rng.choice(names), rng.uniform(0.6, w - 0.6), rng.uniform(0.6, h - 0.6)) for _ in range(rng.randint(5, 9))]
        rows = [["."] * w for _ in range(h)]
        for _, x, y in trees:
            rows[int(y)][int(x)] = "T"
        g = grid_from_reply({"ok": True, "x0": 0, "y0": 0, "w": w, "h": h, "rows": ["".join(r) for r in rows], "trees": trees, "rocks": [], "own": []})
        m = GridMetric(g, P)
        free = [(x, y) for y in range(h) for x in range(w) if math.isfinite(m.cost_t[y, x])]
        a, b = rng.sample(free, 2)
        found = m._astar_trees((a[0] + 0.5, a[1] + 0.5), 0.0, (), a, b[0] + 0.5, b[1] + 0.5, 0.05, hw, 0, 0, w - 1, h - 1)
        if found:
            found = m._refine(found, [(a[0] + 0.5, a[1] + 0.5)], 0.0, (), a, b[0] + 0.5, b[1] + 0.5, 0.05, hw, 0, 0, w - 1, h - 1)
        best = math.inf
        for mask in range(1 << m.trees.n):
            gone = {i for i in range(m.trees.n) if mask >> i & 1}
            pay = sum(m._cross[i] for i in gone)
            dist, heap = {a: 0.0}, [(0.0, a)]
            while heap:
                d, (x, y) = heapq.heappop(heap)
                if d > dist.get((x, y), math.inf):
                    continue
                for k, (dx, dy, ln) in enumerate(_MOVES):
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < w and 0 <= ny < h) or not math.isfinite(m.cost_t[ny, nx]):
                        continue
                    if dx and dy and not (math.isfinite(m.cost_t[y, nx]) and math.isfinite(m.cost_t[ny, x])):
                        continue
                    if any(i not in gone for i in m._mblk(x, y, k)):
                        continue
                    if d + ln < dist.get((nx, ny), math.inf):
                        dist[(nx, ny)] = d + ln
                        heapq.heappush(heap, (d + ln, (nx, ny)))
            if b in dist:
                best = min(best, dist[b] + pay)
        assert abs((found[0] if found else math.inf) - best) < 1e-6


def test_placed_entities_are_boxes_the_walks_go_round_and_reset_takes_them_away(gd, P):
    """A placed chest, furnace, inserter or pole stands in the way of the walks that follow as its box from the dump (the chest 0.7 wide, the inserter 0.3, the furnace
    1.4), not as the tiles it overlaps; a belt, splitter or pipe to ground does not (the character walks over them); ``reset`` takes them away."""
    from factorio_rl.solvers.trips import solid_box
    assert solid_box("wooden-chest", gd) == (-0.35, -0.35, 0.35, 0.35) and solid_box("stone-furnace", gd) == (-0.7, -0.7, 0.7, 0.7)
    assert solid_box("inserter", gd) == (-0.15, -0.15, 0.15, 0.15)
    assert all(solid_box(n, gd) is None for n in ("transport-belt", "fast-transport-belt", "underground-belt", "splitter", "pipe-to-ground", "offshore-pump"))
    g = _world(30, 21)
    m = GridMetric(g, P)
    hw = P.char_half_width

    def way(a, b):
        return m.approach(a, b, 0.05, hw)[0]
    open_walk, open_up = way((5.5, 10.5), (15.5, 10.5)), way((5.5, 9.5), (15.5, 9.5))
    for y in (8.5, 9.5, 10.5, 11.5, 12.5):
        m.solid("stone-furnace", 10.0, y, solid_box("stone-furnace", gd))      # a wall of furnaces
    assert way((5.5, 10.5), (15.5, 10.5)) > open_walk + 1.0          # round them, not through them
    m.reset()
    assert abs(way((5.5, 10.5), (15.5, 10.5)) - open_walk) < 1e-9
    m.solid("inserter", 10.5, 10.5, solid_box("inserter", gd))            # a 0.3 box does not close its tile for a walk that passes at 0.5 tiles
    assert abs(way((5.5, 9.5), (15.5, 9.5)) - open_up) < 1e-9
    m.reset()


def test_a_builder_standing_beside_the_entity_it_places_is_not_cut_off_from_the_walk_home(gd, P):
    """The reviewer's case (1 of 120 cluster jobs): the builder at (58.04, 31.04) places a furnace at (59, 32) whose box (half 0.7) does not reach it.  Closing the
    footprint's tiles closed (58, 31) under the builder's feet and the walk home began in blocked ground: the planner made a plan its own validator refused.  The
    box closes only what it holds; a builder its first steps would be cut off from (the centre of its tile lies inside the box enlarged by its half width) is walked
    clear before the placement, one clear of the box is not moved."""
    from factorio_rl.solvers.trips import solid_box, step_off
    g = _world(70, 40)
    box = solid_box(FURN, gd)
    for start, moved in (((58.04, 31.04), True), ((55.5, 30.5), False), ((58.5, 34.5), False)):
        m = GridMetric(g, P)
        tl = Timeline(P, m, start)
        step_off(tl, FURN, 59.0, 32.0, gd)
        assert (tl.pos != start) == moved
        assert not (58.1 < tl.pos[0] < 59.9 and 31.1 < tl.pos[1] < 32.9)
        m.solid(FURN, 59.0, 32.0, box)
        tl.walk_to((20.5, 28.5), 10.0, note="to the stockpile")          # no Unreachable, and the way out starts outside the box
        first = tl.steps[-1].via[:2]
        assert all(not (58.1 + 1e-6 < p[0] < 59.9 - 1e-6 and 31.1 + 1e-6 < p[1] < 32.9 - 1e-6) for p in first)
        m.reset()
    job = JobSpec.build((59.0, 32.0), [Placement(FURN, 59.0, 32.0)], home=(52.5, 28.5), start=(58.04, 31.04))
    assert validate_recorded(plan_job(job, gd, grid=g)) == []


def test_the_validator_closes_the_ground_of_what_the_plan_places(gd):
    """M7: a plan that walks through a chest it placed is refused.  Forged from a real plan (its walk home turned into a polyline through the chest's centre); with the
    validator not closing placed entities the same forged plan passes this check."""
    from factorio_rl.solvers import validate as V
    g = _world(40, 21)
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(5.5, 10.5), start=(5.5, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == []
    j = max(k for k, s in enumerate(plan.steps) if s.kind == "walk" and s.note == "to the stockpile")
    w = plan.steps[j]
    forged = _replace(plan, steps=tuple(_replace(s, via=(tuple(w.at), (30.5, 10.5), tuple(w.to))) if k == j else s for k, s in enumerate(plan.steps)))
    assert any("passes through the standing tree wooden-chest" in e for e in validate_recorded(forged))
    with pytest.MonkeyPatch.context() as mp:                    # the mutant: placed entities close nothing
        mp.setattr(V._Ground, "solid", lambda self, *a, **k: -1)
        assert not any("passes through the standing tree wooden-chest" in e for e in validate_recorded(forged))


def test_the_validator_refuses_a_builder_standing_inside_the_box_of_a_standing_tree(gd):
    """M9: the job starts inside a tree's box, so the planned way out mines that tree.  A plan that keeps the tree (the mine step dropped) and whose first walk stays inside
    its box, then places from there, is refused; the start itself is not blamed."""
    g = _forest(40, 21, [("tree-01", 10.55, 10.5)])
    job = JobSpec.build((30.5, 10.5), [Placement("wooden-chest", 30.5, 10.5)], home=(11.5, 10.5), start=(11.1, 10.5))
    plan = plan_job(job, gd, grid=g)
    assert validate_recorded(plan) == [] and len(kinds(plan, "mine")) == 1
    j = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    m = next(k for k, s in enumerate(plan.steps) if s.kind == "mine")
    w = plan.steps[j]
    stay = (w.at[0] + 0.02, w.at[1])
    forged = _replace(plan, steps=tuple(_replace(s, kind="wait", note="forged") if k == m else (_replace(s, via=(tuple(w.at), stay), to=stay) if k == j else s)
                                        for k, s in enumerate(plan.steps)))
    assert any("inside the box of a standing tree" in e for e in validate_recorded(forged))
