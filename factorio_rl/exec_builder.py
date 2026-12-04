"""The planner side of the real builder (docs/EXECUTOR.md section 15, docs/SCRIPTED_EXECUTOR.md slice E3).

Python plans, Lua executes: before a BUILD of a job kind, ``RealBuilder.prepare`` asks the mod for the planner's cell site and the character's
position (``macro_builder_prepare``), reads the map around it (``exec_world.read_world``), lays the cell out on that grid with the cell solver
(``solvers.cells.plan_cell``, checked by ``validate_cell``), plans the job - the walks, the clearing, the placements - with the trip solver
(``solvers.trips.plan_job``, checked by ``validate_plan``) on the same grid, turns the steps into the plain tables of ``macro_builder.lua`` and
sends them (``macro_builder_plan``).  A plan that cannot be made is sent as a ``fail`` with the reason: the mod then builds the declared flat
BUILD of the default game and counts the reason.  Nothing here guesses the game: the grid is what the game said, the reaches and times are the
solvers' (data files), and every placement is asked of ``can_place_entity`` by the mod when its step runs.

Coordinates: the grid's tile (x, y) is the world tile (x + x0, y + y0); the solvers work in grid coordinates and everything sent to the mod is
in world coordinates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .exec_world import MAX_SIDE, read_world
from .solvers import Terrain
from .solvers.cells import CellKit, NoCell, validate_cell, plan_cell
from .solvers.clearing import as_clear
from .solvers.steps import GridMetric, Infeasible, Params, Unreachable
from .solvers.trips import JobSpec, Placement, Stop, charges_of, plan_job, validate_plan

BUILDER_HASH = "solver:e3.1"     # what the job records name as the builder's skill; changed with the planner (trees as obstacles, issue 42 sixth review): the games the records group by it are the games of one planner
PHASE = {"walk": "walk", "mine": "clear", "throw": "clear", "place": "place"}
LUA_KIND = {"walk": "walk", "mine": "mine", "place": "place", "take": "take", "give": "give", "pick": "wait", "wait": "wait", "throw": "wait",
            "craft": "wait"}


@dataclass
class BuilderConfig:
    """What the real builder is asked for.  ``margin``: tiles of map read around the cell site, the home and the character.  ``radius``: how far
    (Chebyshev) the cell solver may move the cell from the planner's site.  ``fuel``: the cell's fuel rule (``free``: the daemon fuels the
    furnace, nothing is placed for it).  ``mode``: depot (a chest at the far end of each inserter)."""
    margin: int = 20
    radius: int = 2
    fuel: str = "free"
    mode: str = "depot"
    power: str = "network"
    tree_walk: str = "boxes"                 # the only rule: trees are solid boxes at their true positions, a walk never crosses a standing tree and mines the tree first
                                             # where that is cheaper than walking round or there is no way round (docs/SOLVER_TRIPS.md section 11).  ("avoid" and
                                             # "weighted", the tile rules of the first builder, are gone: the real character cannot walk through a tree.)
    tree_tile_cost: float | None = None      # the weight of a tree tile in the old tile search (no effect on a walk past a tree: the box rule decides)
    place_ticks: int | None = None           # ticks a placement is charged (a header parameter): None takes the data file's designed value (30)
    lua: dict = field(default_factory=dict)  # overrides of the mod's tolerances (macro_builder.lua DEFAULTS)

    def __post_init__(self):
        if self.tree_walk != "boxes":
            raise ValueError(f"BuilderConfig.tree_walk is 'boxes' (the tile rules 'avoid' and 'weighted' are gone), not {self.tree_walk!r}")


class RealBuilder:
    """One per backend.  ``cfg_for_lua`` goes into ``macro_reset`` (``cfg.builder``), ``prepare`` runs before each BUILD of a job kind."""

    def __init__(self, spec, cfg: BuilderConfig | None = None, kit: CellKit | None = None):
        self.spec, self.cfg = spec, cfg or BuilderConfig()
        self.gd = spec.gd
        self.kit = kit or CellKit.load()
        over = {"tree_tile_cost": self.cfg.tree_tile_cost} if self.cfg.tree_tile_cost is not None else {}
        if self.cfg.place_ticks is not None:
            over["place_ticks"] = int(self.cfg.place_ticks)
        self.params = Params.load(self.gd, **over)
        self.lua_tol: dict = {}      # the mod's tolerances in force, from the first prepare
        self.log: list = []          # one dict per prepared BUILD: what was planned, or why not
        self.last_plan: dict | None = None   # the plan of the last prepared BUILD, as sent to the mod

    # ----------------------------------------------------------------------------------------------------------------- the mod's side
    def cfg_for_lua(self) -> dict:
        """The spec's bill of every kind (the machine, its inserters, its chests) by item name, and the tolerances."""
        from .spec import BILL_ITEMS  # noqa: F401  (the names the bill is made of are the spec's)
        sp, bills = self.spec, {}
        for k in sp.kinds:
            row = sp.kind_bill[k.index]
            bills[k.name] = {sp.items[i]: float(row[i]) for i in range(len(row)) if row[i] > 0}
        return {"bills": bills, **self.cfg.lua}

    def bill_items(self, kind: str) -> list:
        from .spec import BILL_ITEMS
        k = next(k for k in self.spec.kinds if k.name == kind)
        row = self.spec.kind_bill[k.index]
        return sorted({self.spec.items[i] for i in range(len(row)) if row[i] > 0} | {BILL_ITEMS["pole"]})

    def settings(self) -> dict:
        """The builder's settings, for the trace's meta (``real_builder``)."""
        p, c = self.params, self.cfg
        return {"hash": BUILDER_HASH, "place_ticks": p.place_ticks, "tree_walk": c.tree_walk, "margin": c.margin, "radius": c.radius, "fuel": c.fuel,
                "mode": c.mode, "power": c.power, "reach_margin": p.reach_margin, "build_reach": p.build_reach, "facts_hash": p.facts_hash,
                "tree_tile_cost": p.tree_tile_cost, "lua": dict(self.lua_tol)}

    def summary(self) -> dict:
        """What the planning side did over the game: BUILDs prepared, planned, refused with a reason, and planning errors (counted apart)."""
        out: dict = {"prepared": len(self.log), "planned": 0, "refused": {}, "errors": {}}
        for r in self.log:
            if r.get("ok"):
                out["planned"] += 1
            else:
                bucket = out["errors"] if r.get("error") else out["refused"]
                key = str(r.get("why"))[:90]
                bucket[key] = bucket.get(key, 0) + 1
        return out

    # ----------------------------------------------------------------------------------------------------------------- one BUILD
    def prepare(self, inst, kind: str) -> dict:
        """Plan the next BUILD of ``kind`` and send the plan (or the reason) to the mod.  -> the log entry (``ok``, ``why``, ``plan``...)."""
        t0 = time.perf_counter()
        rec: dict = {"kind": kind}
        prep = inst.call("macro_builder_prepare", kind=kind, items=self.bill_items(kind))
        if prep.get("tol") and not self.lua_tol:
            self.lua_tol = dict(prep["tol"])
        if not prep.get("ok"):
            rec.update(ok=False, why=str(prep.get("why")), skipped=True)  # not a job kind / busy / no power: macro_step decides and says why
            return rec
        try:
            rec.update(self._plan(inst, kind, prep))
        except (NoCell, Infeasible, Unreachable) as e:
            rec.update(ok=False, why=f"{type(e).__name__}: {e}")
        except (ValueError, KeyError, IndexError, TypeError, ArithmeticError) as e:   # a bug of the planning side must not stop the game: the BUILD is the declared flat build
            rec.update(ok=False, why=f"{type(e).__name__}: {e}", error=True)           # and the entry says so (``error``), the mod counts the reason in job_stats.flat_why
        rec["plan_s"] = round(time.perf_counter() - t0, 3)
        self.last_plan = rec.get("lua_plan")
        if rec["ok"]:
            inst.call("macro_builder_plan", kind=kind, plan=rec.pop("lua_plan"))
        else:
            inst.call("macro_builder_plan", kind=kind, fail=("planning error: " if rec.get("error") else "") + rec["why"])
        rec.pop("lua_plan", None)
        self.log.append(rec)
        return rec

    def _plan(self, inst, kind: str, prep: dict) -> dict:
        cfg, p, gd, kit = self.cfg, self.params, self.gd, self.kit
        hint = [int(v) for v in prep["hint"]]
        home, char = prep["home"], prep["char"]
        xs = [hint[0], hint[2], home[0], char[0]]
        ys = [hint[1], hint[3], home[1], char[1]]
        import math
        x0, y0 = int(math.floor(min(xs))) - cfg.margin, int(math.floor(min(ys))) - cfg.margin
        w, h = int(math.floor(max(xs))) + cfg.margin - x0 + 1, int(math.floor(max(ys))) + cfg.margin - y0 + 1
        if w > MAX_SIDE or h > MAX_SIDE:
            return {"ok": False, "why": f"the site, the home and the character do not fit in a {MAX_SIDE} x {MAX_SIDE} window ({w} x {h})"}
        grid = read_world(inst, x0, y0, w, h)
        import numpy as np
        from .solvers.grid import Terrain
        counts = np.bincount(grid.terrain.ravel(), minlength=len(Terrain))
        rec: dict = {"window": [x0, y0, w, h], "hint": hint, "tiles": {Terrain(i).name: int(c) for i, c in enumerate(counts) if c}}
        from .spec import BILL_ITEMS
        site = (hint[0] - x0, hint[1] - y0)
        cp = plan_cell(kind, site, None, grid, None, kit=kit, mode=cfg.mode, radius=cfg.radius, fuel=cfg.fuel, power=cfg.power,
                       chest=BILL_ITEMS["chest"], pole=BILL_ITEMS["pole"], inserters=(BILL_ITEMS["inserter"],))
        errs = validate_cell(grid, cp, kit, fuel=cfg.fuel, power=cfg.power)
        if errs:
            return {"ok": False, "why": "validate_cell: " + "; ".join(errs[:3])}
        rec["cell"] = {"anchor": list(cp.anchor), "rect": list(cp.rect), "bill": dict(cp.bill), "n": cp.n_entities, "clearings": len(cp.clearings)}
        pieces = [(e.entity, e.x + e.w / 2.0, e.y + e.h / 2.0, e.direction, e.role) for e in cp.entities]
        clears = [as_clear(c, gd, p, grid) for c in cp.clearings]
        bill = {k: int(v) for k, v in cp.bill.items()}
        mach = cp.entities[0]
        centre = (mach.x + mach.w / 2.0, mach.y + mach.h / 2.0)
        placements = tuple(Placement(item=e, x=x, y=y, entity=e) for e, x, y, _d, _r in pieces)
        hm = (float(home[0]) - x0, float(home[1]) - y0)
        st = (float(char[0]) - x0, float(char[1]) - y0)
        home_tile = (math.floor(hm[0]), math.floor(hm[1]))   # ``home`` of a JobSpec is a TILE NUMBER (the reach is to the tile's centre, issue 21); the mod's home is a position
        job = JobSpec(kind="build", stops=(Stop(tile=centre, placements=placements, clearings=tuple(clears)),), home=home_tile, start=st)
        jp = plan_job(job, gd, params=self.params, metric=GridMetric(grid, self.params), grid=grid)   # trees are boxes; the ones in the way are mined (Unreachable only where no way exists)
        rec["tree_walk"] = cfg.tree_walk
        rec["mined_on_the_way"] = sum(1 for s in jp.steps if s.kind == "mine" and s.note == "a tree in the way")
        errs = validate_plan(jp, job=job, grid=grid, gd=gd, slots=self.params.slots, charges=charges_of(self.params))   # against the charges this builder gave the planner (BuilderConfig place_ticks and the rest)
        if errs:
            return {"ok": False, "why": "validate_plan: " + "; ".join(errs[:3])}
        steps, ip = [], 0
        for s in (s for s in jp.steps if s.track == "builder"):
            k = LUA_KIND.get(s.kind, "wait")
            d = {"k": k, "ph": PHASE.get(s.kind, "other"), "ticks": int(s.ticks), "note": s.note or s.kind}
            if s.kind == "walk":
                via = list(s.via) if s.via else [s.at, s.to]
                d["via"] = [[x + x0, y + y0] for x, y in via]
                d["home"] = s.note == "to the stockpile"
            elif s.kind == "mine":
                d["x"], d["y"] = s.to[0] + x0, s.to[1] + y0
                d["name"] = s.entity or s.item or ""
            elif s.kind == "place":
                e, x, y, dr, role = pieces[ip]
                ip += 1
                d.update(name=e, item=e, x=x + x0, y=y + y0, d=int(dr), role=role)
            steps.append(d)
        if ip != len(pieces):
            return {"ok": False, "why": f"the plan places {ip} of {len(pieces)} entities"}
        by_pos = {(round(c.x + x0, 3), round(c.y + y0, 3)): c.proto for c in clears}
        for d in steps:   # a mine step names the prototype of the Clear at its place
            if d['k'] == 'mine':
                d['name'] = by_pos.get((round(d['x'], 3), round(d['y'], 3)), d['name'])
        ph: dict = {}
        for d in steps:
            ph[d["ph"]] = ph.get(d["ph"], 0) + d["ticks"]
        planned = {"ticks": int(jp.ticks), "phases": ph, "trips": jp.n_trips, "walk_tiles": round(jp.walk_tiles, 3),
                   "walk_straight_tiles": round(sum(t.straight_tiles for t in jp.trips), 3), "log": jp.log_fields()}
        lua = {"hint": hint, "rect": [cp.rect[0] + x0, cp.rect[1] + y0, cp.rect[2] + x0, cp.rect[3] + y0], "bill": bill, "planned": planned,
               "steps": steps, "store_dist": round(self._store_dist(hm, centre), 3)}
        rec.update(ok=True, why="", planned=planned, lua_plan=lua, n_steps=len(steps))
        return rec

    @staticmethod
    def _store_dist(home, centre) -> float:
        return ((home[0] - centre[0]) ** 2 + (home[1] - centre[1]) ** 2) ** 0.5
