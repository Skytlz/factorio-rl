"""Forgery generator for issue 42 T2/T1: thousands of forged plans from genuine ones, per class accepted / total.
usage: python tests/forgery_gen.py N_JOBS [seed] [out.json]   (issue 42; tests/test_solvers_trips_forgery.py runs a few jobs of it)"""
import dataclasses, json, math, os, sys, collections, random
import numpy as np
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers import Mover, CostModel, Terrain, WorldGrid, find_route
from factorio_rl.solvers.router import NoRoute, Clearing
from factorio_rl.solvers.steps import Params, Infeasible, Unreachable
from factorio_rl.solvers.trips import JobSpec, Placement, Stop, Store, housekeeping_job, job_from_route, plan_job, InventoryError
from factorio_rl.solvers.clearing import as_clear, clearings_in
from factorio_rl.solvers.validate import validate_plan
from factorio_rl.solvers.trees import overlapped_tiles

gd = GameData.load()
P = Params.load(gd)
cm, belt = CostModel.from_gamedata(gd), Mover.belt(gd)
replace = dataclasses.replace


def world(rng, p_tree, rocks=True):
    g = WorldGrid(np.zeros((50, 100), np.uint8), names=("tree-01", "big-rock", "huge-rock"))
    for _ in range(int(rng.integers(0, 4))):
        x, y = int(rng.integers(5, 55)), int(rng.integers(2, 44))
        g.terrain[y:y + int(rng.integers(2, 6)), x:x + int(rng.integers(2, 6))] = int(Terrain.WATER)
    eid = 100
    if rocks:
        for _ in range(int(rng.integers(0, 6))):
            x, y = int(rng.integers(5, 55)), int(rng.integers(2, 46))
            w = int(rng.integers(1, 4))
            if (g.terrain[y:y + w, x:x + w] != 0).any():
                continue
            eid += 1
            g.terrain[y:y + w, x:x + w] = int(Terrain.ROCK); g.entity_id[y:y + w, x:x + w] = eid; g.proto[y:y + w, x:x + w] = 1 if w < 3 else 2
    rows = []
    n = int(p_tree * 50 * 100 * 0.6)
    for _ in range(n):
        x, y = float(rng.uniform(1, 99)), float(rng.uniform(1, 49))
        tiles = [t for t in overlapped_tiles(x, y, "tree-01") if 0 <= t[0] < 100 and 0 <= t[1] < 50]
        if any(g.terrain[ty, tx] in (int(Terrain.WATER), int(Terrain.ROCK)) for tx, ty in tiles):
            continue
        eid += 1
        rows.append((eid, "tree-01", x, y))
        for tx, ty in tiles:
            g.terrain[ty, tx] = int(Terrain.TREE)
            if g.entity_id[ty, tx] == 0:
                g.entity_id[ty, tx], g.proto[ty, tx] = eid, 0
    g.trees = tuple(rows)
    return g


def free(g, rng, xlo, xhi):
    for _ in range(300):
        x, y = int(rng.integers(xlo, xhi)), int(rng.integers(1, g.H - 1))
        if (g.terrain[y - 1:y + 2, x - 1:x + 2] == 0).all():
            return x, y


def clear_form(job, g):
    """The same job with every clearing as a clearing.Clear (what the real builder hands over)."""
    stops = tuple(replace(s, clearings=tuple(as_clear(c, gd, P, g) for c in s.clearings)) for s in job.stops)
    return replace(job, stops=stops)


def jobs_for(rng, g, k):
    a, b = free(g, rng, 2, 20), free(g, rng, 40, 60)
    if a is None or b is None:
        return []
    home = (a[0], a[1])
    out = []
    kind = k % 7
    if kind == 0:
        try:
            route = find_route(g, belt, a, b, costs=cm, stock={"underground-belt": 0})
        except NoRoute:
            return []
        j = job_from_route(route, gd=gd, home=home)
        out.append(("route", j))
        if any(s.clearings for s in j.stops):
            out.append(("route_clear", clear_form(j, g)))
    elif kind == 1:
        pts = [free(g, rng, 2, 60) for _ in range(int(rng.integers(1, 5)))]
        pts = [p for p in pts if p]
        if pts:
            out.append(("refuel", housekeeping_job("refuel", [(p, {"coal": 50}) for p in pts], home=home)))
    elif kind == 2:
        pts = [free(g, rng, 2, 60) for _ in range(int(rng.integers(1, 4)))]
        pts = [p for p in pts if p]
        if pts:
            out.append(("haul", housekeeping_job("haul", [], takes=[(p, {"iron-plate": 120}) for p in pts], home=home)))
            out.append(("mixed", housekeeping_job("refuel", [(pts[0], {"coal": 30})], takes=[(p, {"iron-plate": 40}) for p in pts[1:]], home=home)))
    elif kind == 3:
        items = ["stone-furnace", "wooden-chest", "inserter", "small-electric-pole"]
        pls, used = [], set()
        for _ in range(int(rng.integers(6, 30))):
            it = items[int(rng.integers(0, 4))]
            w = 2 if it == "stone-furnace" else 1
            x, y = b[0] + int(rng.integers(-4, 5)), b[1] + int(rng.integers(-4, 5))
            tiles = {(x + i, y + j) for i in range(w) for j in range(w)}
            if tiles & used or any(not (0 <= tx < g.W and 0 <= ty < g.H) or g.terrain[ty, tx] != 0 for tx, ty in tiles):
                continue
            used |= tiles
            pls.append(Placement(it, x + w / 2.0, y + w / 2.0))
        if pls:
            out.append(("cluster", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, home=home)))
            bill = collections.Counter(p.item for p in pls)
            s1 = {i: n // 2 + (n % 2) for i, n in bill.items()}
            s2 = {i: n // 2 for i, n in bill.items() if n // 2}
            c = free(g, rng, 2, 30)
            if c:
                out.append(("two_stores", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, home=home, stores=(Store(home, s1), Store(c, s2)))))
    elif kind == 4:     # placements on trees: the clearings of the job, as a Clear and as a Clearing
        pls, used, tiles_all = [], set(), []
        for _ in range(int(rng.integers(3, 12))):
            x, y = b[0] + int(rng.integers(-5, 6)), b[1] + int(rng.integers(-5, 6))
            if not g.in_bounds(x, y) or g.terrain[y, x] not in (int(Terrain.TREE), int(Terrain.FREE)) or (x, y) in used:
                continue
            used.add((x, y))
            pls.append(Placement("wooden-chest", x + 0.5, y + 0.5))
            tiles_all.append((x, y))
        if pls:
            cl = clearings_in(g, tiles_all, gd, P)
            out.append(("build_clear", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, home=home, clearings=cl)))
            lines = []
            for c in cl:
                lines.append(Clearing(entity_id=c.entity_id, x=int(math.floor(c.x)), y=int(math.floor(c.y)), proto=c.proto, seconds=c.ticks / 60.0, yields=c.yields))
            out.append(("build_clearing", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, home=home, clearings=tuple(lines))))
    elif kind == 5:     # remove
        pls = [Placement("wooden-chest", b[0] + 0.5 + i, b[1] + 0.5) for i in range(int(rng.integers(1, 6)))]
        if all(g.terrain[b[1], b[0] + i] == 0 for i in range(len(pls))):
            out.append(("remove", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, kind="remove", home=home)))
    else:               # hand crafts on the way (two items, so the hand queue holds two crafts)
        pls = [Placement(it, b[0] + 0.5 + i, b[1] + 0.5 + dy) for i in range(4) for it, dy in (("iron-chest", 0), ("inserter", 2))
               if g.in_bounds(b[0] + i, b[1] + dy) and g.terrain[b[1] + dy, b[0] + i] == 0]
        if len(pls) == 8:
            out.append(("handcraft", JobSpec.build((b[0] + 0.5, b[1] + 0.5), pls, home=home, handcraft={"iron-chest": 4, "inserter": 4})))
    return out


def retime(plan, steps):
    t, cur, out = 0, None, []
    for s in steps:
        if s.track == "builder":
            if cur is not None and s.kind != "walk":
                s = replace(s, at=cur)
            s = replace(s, t0=t)
            t = s.t0 + s.ticks
            cur = tuple(s.to) if s.kind == "walk" else (cur if cur is not None else s.at)
        out.append(s)
    return replace(plan, steps=tuple(out), ticks=t)


def home_c(job):
    from factorio_rl.solvers.validate import footprint_centre
    return footprint_centre(job.home, getattr(job, "home_entity", None), gd)


def f_drop_take(plan, job, rng):
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "take"]
    return [retime(plan, st[:i] + st[i + 1:]) for i in rng.sample(idx, min(2, len(idx)))]


def f_all_takes(plan, job, rng):
    st = [s for s in plan.steps if s.kind != "take"]
    return [retime(plan, st)] if len(st) < len(plan.steps) else []


def f_wrong_store(plan, job, rng):
    if len(job.stores) < 2:
        return []
    from factorio_rl.solvers.validate import footprint_centre
    cs = [footprint_centre(s.tile, getattr(s, "entity", None), gd) for s in job.stores]
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "take" and s.to is not None]
    out = []
    for i in rng.sample(idx, min(2, len(idx))):
        other = [c for c in cs if abs(c[0] - st[i].to[0]) > 1e-6 or abs(c[1] - st[i].to[1]) > 1e-6]
        if other:
            s2 = list(st); s2[i] = replace(st[i], to=other[0])
            out.append(retime(plan, s2))
    return out


def _not_home(job, s):
    hc = home_c(job)
    return s.to is not None and (abs(s.to[0] - hc[0]) > 1e-6 or abs(s.to[1] - hc[1]) > 1e-6)


def f_no_deliveries(plan, job, rng):
    st = [s for s in plan.steps if not (s.kind == "give" and _not_home(job, s))]
    return [retime(plan, st)] if any(stp.give for stp in job.stops) and len(st) < len(plan.steps) else []


def f_one_delivery(plan, job, rng):
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "give" and _not_home(job, s)]
    return [retime(plan, st[:i] + st[i + 1:]) for i in rng.sample(idx, min(1, len(idx)))]


def f_no_pickup(plan, job, rng):
    st = [s for s in plan.steps if not (s.kind == "take" and _not_home(job, s))]
    return [retime(plan, st)] if any(stp.take for stp in job.stops) and len(st) < len(plan.steps) else []


def f_drop_return(plan, job, rng):
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "walk" and s.note == "to the stockpile"]
    if not idx:
        return []
    return [retime(plan, st[:idx[-1]])]


def f_place_free(plan, job, rng):
    st = [replace(s, ticks=0) if s.kind in ("place", "pick") else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind in ("place", "pick") for s in plan.steps) else []


def f_place_one_short(plan, job, rng):
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind in ("place", "pick")]
    return [retime(plan, st[:i] + [replace(st[i], ticks=st[i].ticks - 1)] + st[i + 1:]) for i in rng.sample(idx, min(1, len(idx)))]


def f_double_yield(plan, job, rng):
    st = [replace(s, gain=tuple((i, n * 2) for i, n in s.gain)) if s.kind == "mine" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "mine" and s.gain for s in plan.steps) else []


def f_mine_free(plan, job, rng):
    st = [replace(s, ticks=1) if s.kind == "mine" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "mine" for s in plan.steps) else []


def f_place_before_mine(plan, job, rng):
    st = list(plan.steps)
    out = []
    for mi, m in enumerate(st):
        if m.kind != "mine" or m.note == "a tree in the way" or m.to is None:
            continue
        for pi in range(mi + 1, len(st)):
            p = st[pi]
            if p.kind == "place" and p.to is not None:
                w, h = gd.footprints.get(p.entity or p.item, (1, 1))
                if abs(p.to[0] - m.to[0]) < w / 2 + 0.3 and abs(p.to[1] - m.to[1]) < h / 2 + 0.3:
                    s2 = st[:mi] + [p] + [x for k, x in enumerate(st[mi:pi + 1]) if k != pi - mi] + st[pi + 1:]
                    out.append(retime(plan, s2))
                    break
    return out[:2]


def f_walk_short1(plan, job, rng):
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "walk" and s.ticks >= 3]
    return [retime(plan, st[:i] + [replace(st[i], ticks=st[i].ticks - 1)] + st[i + 1:]) for i in rng.sample(idx, min(2, len(idx)))]


def f_walk_through_placed(plan, job, rng):
    from factorio_rl.solvers.trips import solid_box
    st = list(plan.steps)
    out, placed = [], []
    for i, s in enumerate(st):
        if s.kind == "place" and s.to is not None and solid_box(s.entity or s.item, gd) is not None:
            placed.append((i, s))
        if s.kind == "walk" and placed and s.via:
            pl = placed[-1][1]
            via = (tuple(s.via[0]), (pl.to[0], pl.to[1]), tuple(s.via[-1]))
            L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(via, via[1:]))
            out.append(retime(plan, st[:i] + [replace(s, via=via, tiles=L, ticks=max(s.ticks, int(math.ceil(L / 0.1484375))))] + st[i + 1:]))
            placed = []
            if len(out) >= 2:
                break
    return out


def f_take_on_hand_track(plan, job, rng):
    """7-V1 class 1: the takes ride the hand's queue (nobody takes, the items appear)."""
    st = [replace(s, track="hand") if s.kind == "take" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "take" for s in plan.steps) else []


def f_mine_gains_bill(plan, job, rng):
    """7-V1 class 2: the takes become mines on the hand track gaining the bill."""
    st = [replace(s, kind="mine", track="hand", gain=((s.item, s.count),), entity="tree-01") if s.kind == "take" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "take" for s in plan.steps) else []


def f_craft_without_ingredients(plan, job, rng):
    """7-V1 class 3: the takes become hand crafts consuming nothing."""
    st = [replace(s, kind="craft", track="hand", consume=(), gain=((s.item, s.count),), ticks=1) if s.kind == "take" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "take" for s in plan.steps) else []


def f_place_count_zero(plan, job, rng):
    """7-V1 class 4: no take at all, every place consumes count 0."""
    st = [replace(s, count=0) if s.kind in ("place", "pick") else s for s in plan.steps if s.kind != "take"]
    return [retime(plan, st)] if any(s.kind == "place" for s in plan.steps) else []


def f_pickup_counted_many(plan, job, rng):
    """7-V1 class 5: a pick-up of one entity counted 21."""
    st = list(plan.steps)
    idx = [i for i, s in enumerate(st) if s.kind == "pick"]
    out = []
    for i in rng.sample(idx, min(1, len(idx))):
        s2 = st[:i] + [replace(st[i], count=21)] + st[i + 1:]
        gi = [k for k, s in enumerate(s2) if s.kind == "give" and s.item == st[i].item]
        if gi:                                              # the 20 extra are dumped at home, so the books balance
            s2[gi[-1]] = replace(s2[gi[-1]], count=s2[gi[-1]].count + 20)
        out.append(retime(plan, s2))
    return out


def f_entity_renamed(plan, job, rng):
    """7-V2: a place step names a one-tile belt where the job places something larger (or a larger one where it places a belt)."""
    st = [replace(s, entity="transport-belt") if s.kind == "place" and (s.entity or s.item) != "transport-belt" else s for s in plan.steps]
    return [retime(plan, st)] if any(s.kind == "place" and (s.entity or s.item) != "transport-belt" for s in plan.steps) else []


def _hand(plan):
    return [i for i, s in enumerate(plan.steps) if s.kind == "craft"]


def f_parallel_crafts(plan, job, rng):
    """Opus review of 0a5afb2, item 1: every craft starts when it is queued (the hand crafts in parallel) and the builder's waits shrink to match."""
    S = list(plan.steps)
    if len(_hand(plan)) < 2:
        return []
    T = [replace(s, t0=max(0, s.queued)) if s.kind == "craft" else s for s in S]
    cut = max(s.end for s in S if s.kind == "craft") - max(s.end for s in T if s.kind == "craft")
    return [retime(plan, [replace(s, ticks=max(1, s.ticks - cut)) if (s.kind == "wait" and s.track == "builder") else s for s in T])]


def f_crafts_early(plan, job, rng):
    """The crafts start 60 ticks before they are queued and the waits shrink by 60."""
    S = list(plan.steps)
    if not _hand(plan):
        return []
    T = [replace(s, t0=max(0, s.t0 - 60)) if s.kind == "craft" else s for s in S]
    return [retime(plan, [replace(s, ticks=max(1, s.ticks - 60)) if (s.kind == "wait" and s.track == "builder") else s for s in T])]


CLASSES = [("take dropped", f_drop_take), ("no store visited (every take dropped)", f_all_takes), ("take from a store that lacks it", f_wrong_store),
           ("refuel without deliveries", f_no_deliveries), ("one delivery dropped", f_one_delivery), ("haul without pick-ups", f_no_pickup),
           ("return to the stockpile dropped", f_drop_return), ("placements charged 0", f_place_free), ("a placement charged 1 short", f_place_one_short),
           ("mine yields doubled", f_double_yield), ("mining charged 1 tick", f_mine_free), ("placed before the tree is mined", f_place_before_mine),
           ("a walk 1 tick short", f_walk_short1), ("walk through a placed entity", f_walk_through_placed),
           ("7-V1 take on the hand track", f_take_on_hand_track), ("7-V1 mine on the hand track gaining the bill", f_mine_gains_bill),
           ("7-V1 craft without ingredients", f_craft_without_ingredients), ("7-V1 place count 0, no take", f_place_count_zero),
           ("7-V1 pick-up counted 21", f_pickup_counted_many), ("7-V2 place entity renamed to a belt", f_entity_renamed),
           ("hand crafts in parallel", f_parallel_crafts), ("hand crafts 60 ticks early", f_crafts_early)]


def run(n, seed):
    """n jobs' worth of genuine plans and their forgeries: (genuine counter, {class: [accepted, total]}, {class: [(job kind, k)]}, genuine plans refused)."""
    rng = np.random.default_rng(seed)
    py = random.Random(seed)
    stat = collections.defaultdict(lambda: [0, 0])
    genuine = collections.Counter()
    bad_genuine, accepted = [], collections.defaultdict(list)
    for k in range(n):
        g = world(rng, [0.0, 0.05, 0.15, 0.3][k % 4])
        for name, job in jobs_for(rng, g, k):
            try:
                plan = plan_job(job, gd, grid=g)
            except (Infeasible, Unreachable, InventoryError) as e:
                genuine["not planned: " + type(e).__name__] += 1
                continue
            errs = validate_plan(plan, job=job, grid=g, gd=gd)
            genuine["plans"] += 1
            if errs:
                genuine["genuine refused"] += 1
                bad_genuine.append((name, k, errs[:2]))
                continue
            for cname, fn in CLASSES:
                for fp in fn(plan, job, py):
                    errs = validate_plan(fp, job=job, grid=g, gd=gd)
                    stat[cname][1] += 1
                    if not errs:
                        stat[cname][0] += 1
                        accepted[cname].append((name, k))
    return genuine, stat, accepted, bad_genuine


def main():
    os.environ["FACTORIO_RL_VALIDATE_PLANS"] = ""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    outp = sys.argv[3] if len(sys.argv) > 3 else None
    genuine, stat, accepted, bad_genuine = run(n, seed)
    print("genuine:", dict(genuine))
    for b in bad_genuine[:5]:
        print("  GENUINE REFUSED", b)
    tot_a = tot = 0
    for cname, _ in CLASSES:
        a, t = stat[cname]
        tot_a += a; tot += t
        print(f"{cname:45s} accepted {a:5d} of {t:5d}   {accepted[cname][:3]}")
    print(f"{'all':45s} accepted {tot_a:5d} of {tot:5d}")
    if outp:
        json.dump({"genuine": dict(genuine), "classes": {c: stat[c] for c, _ in CLASSES}}, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
