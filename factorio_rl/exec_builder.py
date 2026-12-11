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

# The solver stack (numpy, the cell, step and trip solvers) is imported when a RealBuilder is made, not when this module is: the backend imports BUILDER_HASH
# in every real game, the builder on or off (issue 44 E5).
MAX_SIDE = 128                   # exec_world.MAX_SIDE, the op's limit


def _solvers():
    """The solver names this module uses, imported once."""
    global _S
    if _S is None:
        from .exec_world import read_world, with_wells_blocked
        from .solvers import Terrain
        from .solvers.cells import CellKit, NoCell, plan_cell, validate_cell
        from .solvers.clearing import as_clear
        from .solvers.steps import GridMetric, Infeasible, Params, Unreachable
        from .solvers.trips import JobSpec, Placement, Stop, charges_of, plan_job, validate_plan
        _S = dict(read_world=read_world, with_wells_blocked=with_wells_blocked, Terrain=Terrain, CellKit=CellKit, NoCell=NoCell, plan_cell=plan_cell,
                  validate_cell=validate_cell, as_clear=as_clear, GridMetric=GridMetric, Infeasible=Infeasible, Params=Params, Unreachable=Unreachable,
                  JobSpec=JobSpec, Placement=Placement, Stop=Stop, plan_job=plan_job, validate_plan=validate_plan, charges_of=charges_of)
    return _S


_S = None

BUILDER_HASH = "solver:e3.1"     # what the job records name as the builder's skill; changed with the planner (trees as obstacles, issue 42 sixth review): the games the records group by it are the games of one planner
PHASE = {"walk": "walk", "mine": "clear", "throw": "clear", "place": "place"}
LUA_KIND = {"walk": "walk", "mine": "mine", "place": "place", "take": "take", "give": "give", "pick": "wait", "wait": "wait", "throw": "wait",
            "craft": "wait"}


def builder_kind_names(spec) -> list[str]:
    """The kinds whose BUILD the real builder walks under ``MacroSpec(builder_kinds=True)`` (docs/EXECUTOR.md 15.9 step 2; slice 1 of
    docs/LOGISTICS_RECONCILIATION.md): the furnaces of every tier and the assembling machines whose recipe moves solid items only, and the lab.  Read
    from the data, nothing by name.  Not the drills (they need the ore survey and a direction), the chemical plant, the silo, nor any kind with a fluid
    (the cell solver lays out no pipe).  The R1 job kinds (the stone furnaces of the job level) are in the list too; the mod keeps them where they are."""
    import numpy as np
    gd, out = spec.gd, []
    for k in spec.kinds:
        m = gd.machines.get(k.machine)
        if m is None:
            continue
        if k.role == "lab":
            out.append(k.name)
            continue
        if k.role != "crafter" or m.proto_type not in ("furnace", "assembling-machine"):
            continue
        cols = np.nonzero((spec.kind_in[k.index] > 0) | (spec.kind_out[k.index] > 0))[0]
        if any(gd.items[spec.items[int(i)]].is_fluid for i in cols):
            continue
        out.append(k.name)
    return out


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
    release: bool = False                    # free the builder at the job's last placement; the cell's first crafts are measured while it works on (docs/EXECUTOR.md 15.11)

    def __post_init__(self):
        if self.tree_walk != "boxes":
            raise ValueError(f"BuilderConfig.tree_walk is 'boxes' (the tile rules 'avoid' and 'weighted' are gone), not {self.tree_walk!r}")


class RealBuilder:
    """One per backend.  ``cfg_for_lua`` goes into ``macro_reset`` (``cfg.builder``), ``prepare`` runs before each BUILD of a job kind."""

    def __init__(self, spec, cfg: BuilderConfig | None = None, kit=None):
        sv = _solvers()
        self.spec, self.cfg = spec, cfg or BuilderConfig()
        self.gd = spec.gd
        self.kit = kit or sv["CellKit"].load()
        over = {"tree_tile_cost": self.cfg.tree_tile_cost} if self.cfg.tree_tile_cost is not None else {}
        if self.cfg.place_ticks is not None:
            over["place_ticks"] = int(self.cfg.place_ticks)
        self.params = sv["Params"].load(self.gd, **over)
        self.mine_mod = 0.0
        self.arrival_tol = None
        self.base_params = self.params   # the data file's mining speed; ``params`` is this with the force's mining bonus of the last prepare
        self.lua_tol: dict = {}      # the mod's tolerances in force, from the first prepare
        self.logs: dict = {}         # per env: one dict per prepared BUILD of the env's running episode (reset(env) empties it), what was planned or why not
        self.counts = {"prepared": 0, "planned": 0, "refused": {}, "errors": {}}   # the same over the whole game (what the trace's meta reports); never reset
        self.last_plan: dict | None = None   # the plan of the last prepared BUILD, as sent to the mod
        self._cell_bills: dict | None = None  # cell_bills(), computed once

    # ----------------------------------------------------------------------------------------------------------------- the mod's side
    def cfg_for_lua(self) -> dict:
        """The spec's bill of every kind (the machine, its inserters, its chests) by item name, and the tolerances.  Under ``MacroSpec(builder_kinds=True)`` also
        the builder's kinds (``kinds``) and, for those, the cell's own bill (``cell_bills``) in place of the spec's; with ``release`` the release flag."""
        from .spec import BILL_ITEMS  # noqa: F401  (the names the bill is made of are the spec's)
        sp, bills = self.spec, {}
        for k in sp.kinds:
            row = sp.kind_bill[k.index]
            bills[k.name] = {sp.items[i]: float(row[i]) for i in range(len(row)) if row[i] > 0}
        out = {"bills": bills, **self.cfg.lua}
        if getattr(sp, "builder_kinds", False):
            out["kinds"] = builder_kind_names(sp)
            bills.update(self.cell_bills())
        if self.cfg.release:
            out["release"] = True
        return out

    def cell_bills(self) -> dict:
        """The bill of one cell of each builder kind, by kind name: what the cell solver lays out on an open grid with this builder's settings (the
        machine, the inserters and the chests that carry the machine's full rate; the poles are the site's, ``pole_need``).  An assembler's cell is far
        dearer than the spec's port count (a basic inserter moves about 0.83 items a second): the strategist claims THIS bill, so that the plan's
        bill is in stock when the BUILD comes (macro_builder.lua refuses a plan whose bill is not)."""
        if self._cell_bills is None:
            from .solvers.cells import NoCell, kind_bill
            from .spec import BILL_ITEMS
            sp, out = self.spec, {}
            for name in builder_kind_names(sp):
                k = sp.kinds[sp.kind_index[name]]
                try:
                    b = kind_bill(k, self.kit, mode=self.cfg.mode, fuel=self.cfg.fuel, chest=BILL_ITEMS["chest"], pole=BILL_ITEMS["pole"],
                                  inserters=(BILL_ITEMS["inserter"],))["bill"]
                except NoCell:
                    continue
                out[name] = {it: float(n) for it, n in sorted(b.items()) if it != BILL_ITEMS["pole"] and n > 0}
            self._cell_bills = out
        return self._cell_bills

    def _set_arrival_tol(self, tol_end: float) -> None:
        """Tell the planner how far from its end a walk of the mod stops (``tol_end``, from the first prepare): ``Params.arrival_tol``, where the planner has that field
        (``step_off`` then keeps its stands outside the placement's box enlarged by it; solvers/trips.py and steps.py are another slice's files: no field, no effect)."""
        from dataclasses import fields, replace
        if "arrival_tol" in {f.name for f in fields(self.params)}:
            self.params = replace(self.params, arrival_tol=tol_end)
            self.base_params = replace(self.base_params, arrival_tol=tol_end)
        self.arrival_tol = tol_end

    def _set_mine_mod(self, mod: float) -> None:
        """Plan mining at the force's real speed: ``manual_mining_speed_modifier`` (LuaForce; the speed is multiplied by 1 + it) read by the mod in each prepare.
        A technology (steel-axe, researched by trigger after 50 steel plates) raises it; ``Params.mining_speed`` and the trees' ``clear_info`` ticks follow, and
        ``validate_plan`` is given the same value through ``charges_of(self.params)``."""
        from dataclasses import replace
        from .solvers.steps import mine_ticks
        from .solvers.clearing import yields_of
        p = replace(self.params, mining_speed=self.base_params.mining_speed * (1.0 + mod))   # only the mining speed: a caller's other charges (place_ticks...) stay
        info = {n: (mine_ticks(self.gd, n, p), yields_of(self.gd, n), p.reach_of(n, "tree")) for n, c in self.gd.clearables.items() if c["kind"] == "tree"}
        self.params = replace(p, clear_info=info)
        self.mine_mod = mod

    def derived_reach_margin(self, tol_end: float) -> float:
        """The smallest margin a mine stop can have and still be inside the game's reach after a walk that ends up to ``tol_end`` short: the game reaches a resource to the
        nearest point of its collision box up to ``reach_resource_distance`` (2.7, the dump's own number; probed: yes at 2.699, no at 2.703); a stop is planned at the
        planner's reach less its box's shortest half side from the box; so ``margin >= tol_end - (limit - worst stop)``, plus one step of the 1/256 position lattice."""
        limit = float(self.gd.character["reach_resource_distance"])
        p = self.base_params
        worst = max(p.reach_of(n, c["kind"]) - float(p.box_half[n][0]) for n, c in self.gd.clearables.items() if n in p.box_half)
        return tol_end - (limit - worst) + 1.0 / 256.0

    def bill_items(self, kind: str) -> list:
        from .spec import BILL_ITEMS
        k = next(k for k in self.spec.kinds if k.name == kind)
        row = self.spec.kind_bill[k.index]
        return sorted({self.spec.items[i] for i in range(len(row)) if row[i] > 0} | {BILL_ITEMS["pole"]})

    def settings(self) -> dict:
        """The builder's settings, for the trace's meta (``real_builder``)."""
        p, c = self.params, self.cfg
        out = {"hash": BUILDER_HASH, "place_ticks": p.place_ticks, "tree_walk": c.tree_walk, "margin": c.margin, "radius": c.radius, "fuel": c.fuel,
               "mode": c.mode, "power": c.power, "reach_margin": p.reach_margin, "build_reach": p.build_reach, "facts_hash": p.facts_hash,
               "tree_tile_cost": p.tree_tile_cost, "lua": dict(self.lua_tol)}
        if c.release:  # (only when set: the meta of every other game stays what it was)
            out["release"] = True
        if getattr(self.spec, "builder_kinds", False):
            out["kinds"] = builder_kind_names(self.spec)
        return out

    @property
    def log(self) -> list:
        """The log of env 0 (the list that the single-env tools and tests read); ``logs[env]`` is the log of each env."""
        return self.logs.setdefault(0, [])

    def reset(self, env: int = 0) -> None:
        """A new episode of ``env``: its log starts empty (the game's counters in ``summary`` go on)."""
        self.logs[int(env)] = []
        self.last_plan = None

    def summary(self, env: int | None = None) -> dict:
        """What the planning side did: BUILDs prepared, planned, refused with a reason, and planning errors (counted apart).  Over the whole game, or of
        the running episode of ``env``."""
        if env is None:
            return {"prepared": self.counts["prepared"], "planned": self.counts["planned"], "refused": dict(self.counts["refused"]), "errors": dict(self.counts["errors"])}
        out: dict = {"prepared": 0, "planned": 0, "refused": {}, "errors": {}}
        for r in self.logs.get(int(env), []):
            self._count(out, r)
        return out

    @staticmethod
    def _count(out: dict, r: dict) -> None:
        out["prepared"] += 1
        if r.get("ok"):
            out["planned"] += 1
        else:
            bucket = out["errors"] if r.get("error") else out["refused"]
            key = str(r.get("why"))[:90]
            bucket[key] = bucket.get(key, 0) + 1

    # ----------------------------------------------------------------------------------------------------------------- one BUILD
    # RCON timeouts (the default of ``inst.call`` is 30 s): the prepare op reads a few tables and refreshes the plans (a second at most); the world op lists every
    # entity of a window of up to 128 x 128 tiles, which in a dense forest takes some seconds (60 s); the plan op stores a table of some hundred numbers (30 s).
    T_PREPARE, T_WORLD, T_PLAN = 30.0, 60.0, 30.0

    def prepare(self, inst, kind: str, env: int = 0) -> dict:
        """Plan the next BUILD of ``kind`` and send the plan (or the reason) to the mod.  -> the log entry (``ok``, ``why``, ``plan``...)."""
        sv = _solvers()
        t0 = time.perf_counter()
        rec: dict = {"kind": kind}
        from .instance import BridgeError
        try:
            prep = inst.call("macro_builder_prepare", timeout=self.T_PREPARE, kind=kind, items=self.bill_items(kind))
        except BridgeError as e:   # the op ran into a Lua error: a counted planning error, the BUILD is the mod's own (no plan was sent)
            rec.update(ok=False, why=f"BridgeError in macro_builder_prepare: {str(e).splitlines()[0][:200]}", error=True, plan_s=round(time.perf_counter() - t0, 3))
            self.last_plan = None
            self.logs.setdefault(int(env), []).append(rec)
            self._count(self.counts, rec)
            return rec
        if prep.get("tol") and not self.lua_tol:
            self.lua_tol = dict(prep["tol"])
            self._set_arrival_tol(float(self.lua_tol["tol_end"]))
        if prep.get("ok"):
            self._set_mine_mod(float(prep.get("mine_mod") or 0.0))
            rec["mine_mod"] = self.mine_mod
        if not prep.get("ok"):
            rec.update(ok=False, why=str(prep.get("why")), skipped=True)  # not a job kind / busy / no power: macro_step decides and says why
            return rec
        try:
            rec.update(self._plan(inst, kind, prep))
        except (sv["NoCell"], sv["Infeasible"], sv["Unreachable"]) as e:   # the planner's own refusals: a reason, not an error
            rec.update(ok=False, why=f"{type(e).__name__}: {e}")
        except Exception as e:   # anything else the planning side raises (a plan that fails its own check, a router or inventory error, an unsupported case, the world op failing)
            # must not stop the game: the BUILD is the declared flat build and the entry says so (``error``), the mod counts the reason in job_stats.flat_why
            rec.update(ok=False, why=f"{type(e).__name__}: {e}", error=True)
        rec["plan_s"] = round(time.perf_counter() - t0, 3)
        self.last_plan = rec.get("lua_plan")
        try:
            if rec["ok"]:
                inst.call("macro_builder_plan", timeout=self.T_PLAN, kind=kind, plan=rec.pop("lua_plan"))
            else:
                inst.call("macro_builder_plan", timeout=self.T_PLAN, kind=kind, fail=("planning error: " if rec.get("error") else "") + rec["why"])
        except BridgeError as e:   # the mod could not take the plan: counted, and the reason is sent instead (the BUILD is then the flat one)
            rec.update(ok=False, why=f"BridgeError in macro_builder_plan: {str(e).splitlines()[0][:200]}", error=True)
            try:
                inst.call("macro_builder_plan", timeout=self.T_PLAN, kind=kind, fail="planning error: " + rec["why"])
            except BridgeError:
                pass
        rec.pop("lua_plan", None)
        self.logs.setdefault(int(env), []).append(rec)
        self._count(self.counts, rec)
        return rec

    def _plan(self, inst, kind: str, prep: dict) -> dict:
        sv = _solvers()
        read_world, plan_cell, validate_cell, as_clear = sv["read_world"], sv["plan_cell"], sv["validate_cell"], sv["as_clear"]
        JobSpec, Placement, Stop, plan_job, validate_plan, GridMetric, charges_of = (sv[n] for n in ("JobSpec", "Placement", "Stop", "plan_job", "validate_plan", "GridMetric", "charges_of"))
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
        grid = read_world(inst, x0, y0, w, h, timeout=self.T_WORLD)
        import numpy as np
        Terrain = sv["Terrain"]
        counts = np.bincount(grid.terrain.ravel(), minlength=len(Terrain))
        rec: dict = {"window": [x0, y0, w, h], "hint": hint, "tiles": {Terrain(i).name: int(c) for i, c in enumerate(counts) if c}}
        from .spec import BILL_ITEMS
        site = (hint[0] - x0, hint[1] - y0)
        if prep.get("centre"):   # a builder kind's cell (its own lattice class, a whole block): the machine starts in the middle of the block, the solver moves it by ``radius``
            mach_gd = gd.machines[next(k.machine for k in self.spec.kinds if k.name == kind)]
            site = (int(math.floor((hint[0] + hint[2] + 1) / 2.0 - mach_gd.tile_width / 2.0)) - x0,
                    int(math.floor((hint[1] + hint[3] + 1) / 2.0 - mach_gd.tile_height / 2.0)) - y0)
        cgrid = sv["with_wells_blocked"](grid)   # the cell's free-tile map: no pole, chest or inserter on the footprint of a well of oil
        cp = plan_cell(kind, site, None, cgrid, None, kit=kit, mode=cfg.mode, radius=cfg.radius, fuel=cfg.fuel, power=cfg.power,
                       chest=BILL_ITEMS["chest"], pole=BILL_ITEMS["pole"], inserters=(BILL_ITEMS["inserter"],))
        errs = validate_cell(cgrid, cp, kit, fuel=cfg.fuel, power=cfg.power)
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
