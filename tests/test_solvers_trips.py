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
from factorio_rl.solvers.clearing import Clear, clearings_in
from factorio_rl.solvers.steps import (GridMetric, Infeasible, Params, StraightMetric, Unreachable, load_facts, mine_ticks, ore_ticks, step_ticks,
                                       walk_ticks)
from factorio_rl.solvers.trips import (Inventory, InventoryError, JobSpec, Placement, Stop, Store, duration, estimate_duration, housekeeping_job,
                                       job_from_route, plan_job, replay, validate_plan)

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
    back = tk(1.15 * x - 10)
    assert [s.kind for s in plan.steps] == ["take", "walk", "place", "place", "place", "place", "walk"]
    assert plan.ticks == 30 + out + 4 * 30 + back == 414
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
    back = tk(1.15 * x - 10)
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
        c = Clear(-1, 40, 0, proto, "tree" if "tree" in proto else "rock", mine_ticks(gd, proto, P), (), reach)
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
    assert [s.to[0] for s in gives] == sorted(xs)                                  # delivered in order of distance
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
    assert t.walk_tiles == pytest.approx(lf["walk_tiles"]) and 0 < t.straight_tiles < t.walk_tiles   # path 1.15 times the straight line, less the reach
    assert t.return_walk_ticks == back.ticks and lf["walk_straight_tiles"] == pytest.approx(t.straight_tiles, abs=1e-3)
    hand = plan_job(job_at(10, {BELT: 10}, handcraft={BELT: 10}), gd)
    assert hand.log_fields()["wait_ticks"] > 0


def test_unknown_rock_is_refused_and_known_ones_map_to_a_measured_class(gd, P):
    assert P.reach_of("big-sand-rock", "rock") == P.reach_of("big-rock", "rock") == 3.5 and P.reach_of("huge-rock", "rock") == 4.0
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
    from factorio_rl.solvers.trips import validate_plan
    g = _river()
    plan = plan_job(JobSpec.build((30.0, 20.0), [Placement(FURN, 30.0, 20.0)], home=(2.0, 20.0)), gd, grid=g)
    assert validate_plan(plan) == []
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    bad = list(plan.steps)
    bad[i] = replace(bad[i], to=(bad[i].to[0] - 5.0, bad[i].to[1]))
    assert any("reach" in e for e in validate_plan(replace(plan, steps=tuple(bad))))
    wet = list(plan.steps)
    wet[i] = replace(wet[i], to=(13.5, 10.5))
    assert any("walkable" in e for e in validate_plan(replace(plan, steps=tuple(wet))))
    place = next(k for k, s in enumerate(plan.steps) if s.kind == "place")
    far = list(plan.steps)
    far[place] = replace(far[place], at=(0.0, 0.0))
    assert any("place" in e for e in validate_plan(replace(plan, steps=tuple(far))))


def test_a_rock_is_walked_to_by_its_centre_not_its_top_left_tile(gd, P):
    from factorio_rl.solvers.steps import Timeline
    t = np.zeros((30, 40), np.uint8)
    t[10:12, 20:22] = int(Terrain.ROCK)                # a 2 x 2 rock: tiles (20..21, 10..11), centre (21, 11)
    g = WorldGrid(t, names=("tree-01", "big-rock"))
    g.entity_id[10:12, 20:22] = 7
    g.proto[10:12, 20:22] = 1
    (c,) = clearings_in(g, [(20, 10), (21, 10), (20, 11), (21, 11)], gd, P)
    assert (c.x, c.y) == (21.0, 11.0) and c.reach == P.reach_entity["big-rock"]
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
    assert [(p.x, p.y) for p in j.stops[0].placements] == [(3 + w / 2, 4 + h / 2), (4 + w / 2, 4 + h / 2)] and j.stops[0].tile == (3 + w / 2, 4 + h / 2)
    assert [(p.x, p.y) for p in job_from_route(r).stops[0].placements][0] == (3.5, 4.5)         # without GameData: one tile, its centre
    tl = Timeline(P, StraightMetric(P.path_ratio), (0.0, 0.0))
    capsule_steps(tl, [(40, 0)], gd, P)
    assert tl.steps[-1].kind == "throw" and tl.steps[-1].to == (40.5, 0.5)


def test_validate_plan_complains_about_a_step_with_no_reach_or_no_target(gd, P):
    from dataclasses import replace
    plan = plan_job(JobSpec.build((30.0, 0.0), [Placement(FURN, 30.0, 0.0)], home=(0.0, 0.0)), gd)
    assert validate_plan(plan) == []
    have = {s.kind for s in plan.steps}
    assert {"walk", "place"} <= have
    for kind in sorted({"walk", "place", "take", "give"} & have):
        i = next(k for k, s in enumerate(plan.steps) if s.kind == kind)
        bad = list(plan.steps)
        bad[i] = replace(bad[i], reach=0.0)
        assert any("no reach" in e for e in validate_plan(replace(plan, steps=tuple(bad)))), kind
    i = next(k for k, s in enumerate(plan.steps) if s.kind == "walk")
    bad = list(plan.steps)
    bad[i] = replace(bad[i], target=None)
    assert any("no target" in e for e in validate_plan(replace(plan, steps=tuple(bad))))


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
    assert validate_plan(plan) == []
    w = next(s for s in plan.steps if s.kind == "walk")
    assert w.at == (12.0, 10.0) and w.via[0] == w.at and all(p[0] < 12.0 for p in w.via[1:])      # it steps west onto the land, never east into the water
    bad = replace(w, via=(w.at, (12.2, 10.0), w.to))                                          # the old step in: (12.2, 10) is water
    assert any("passes" in e for e in validate_plan(replace(plan, steps=(bad,) + tuple(s for s in plan.steps if s is not w))))
    t = np.zeros((20, 20), np.uint8)
    t[9:11, 11:13] = int(Terrain.WATER)                    # all four tiles that meet at (12, 10) are water
    with pytest.raises(Unreachable):
        Timeline(P, GridMetric(WorldGrid(t), P), (12.0, 10.0)).walk_to((2.5, 10.5), 3.0)
