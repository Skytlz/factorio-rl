"""Fluid solvers of the scripted executor (docs/SCRIPTED_EXECUTOR.md section 8.2 slice Q, docs/SOLVER_FLUIDS.md).  Pure Python on a ``WorldGrid``.

Four solvers, each returns a :class:`FluidPlan` (placements, bill of materials, clearings, reserved rectangle) that has already passed the
independent validator :func:`validate_fluid_plan`, or raises :class:`FluidError` (a ``NoRoute``) with a code and a reason:

* :func:`plan_power`: an offshore pump on a shore, a boiler row with its steam engines (steam by direct adjacency, no pipe), a fuel
  inserter and chest per boiler, and the water pipe run from the pump to the boiler row.
* :func:`plan_pumpjacks`: pumpjacks on crude-oil wells and the pipe run to a given end (a refinery port, a network).
* :func:`plan_fluid_machine`: a refinery or chemical plant on a site, its fluid ports resolved from the recipe, one stub and one run per used port.
* :func:`plan_oil_field`: pumpjacks plus a refinery (or chemical plant) with every port routed.

Everything about the game comes from the prototype dump (:class:`FluidProtos`): sizes, fluid boxes, port cells and sides per orientation,
the offshore pump's placement rule, the pipe-to-ground reach, inserter vectors, the recipe to fluid box mapping.  :class:`FluidProtos` is a view
of ``GameData``'s prototype fields (slice H2; docs/SOLVER_ROUTER.md section 5); it opens the dump only through :func:`load_raw`.

Conventions.  Headings 0 N, 1 E, 2 S, 3 W (the router's).  A :class:`Placed` is anchored at the top-left tile of its rotated footprint
(``x``, ``y`` in grid tiles); a prototype's direction ``d`` rotates the north-facing prototype clockwise by ``d`` quarter turns.  A pipe-to-ground's
direction is its open side (the router's convention).  Pipes join every adjacent pipe, so the validator builds the connection graph from the
prototypes and treats any merge of two fluids as an error; the planners stamp every fluid port cell on the grid so that the router keeps
foreign fluids apart.
"""
from __future__ import annotations

import json
import math
import functools
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import paths
from .costs import CostModel, Mover, raw_values
from ..gamedata.model import GameData
from .grid import DIRV, Own, Terrain, WorldGrid
from .router import SEARCH_BUDGET, Clearing, NoRoute, Piece, Route, _clearings, fair_first_share, fair_later_set, find_route, part_checker, validate_route

Tile = tuple

# Measured inserter throughput (items/s) is data, not code: the cell solvers' solvers/data/rates.json carries the numbers and their source (docs/MICRO.md
# section 13.1).  Used only to check one fuel inserter per boiler.
MEASURED_ITEMS_PER_S = {k: float(v["value"]) for k, v in json.loads((Path(__file__).parent / "data" / "rates.json").read_text(encoding="utf-8"))["inserter_items_per_s"].items()}


class FluidError(NoRoute):
    """A fluid plan that cannot be made.  ``code``: the router's (``blocked_endpoint``, ``no_path``, ``stock``, ``conflict``, ``search_cap``: the router's work budget ran out, no verdict) or ``no_site``,
    ``no_pump_site``, ``capacity``, ``missing_endpoint``, ``recipe``, ``layout``, ``blocked``, ``invalid`` (the validator found faults: a bug)."""


# ------------------------------------------------------------------------------------------------------------------------------ geometry
def rot_dims(w: int, h: int, d: int) -> tuple:
    return (h, w) if d % 2 else (w, h)


def rot_cell(c: int, r: int, w: int, h: int, d: int) -> tuple:
    """Cell ``(c, r)`` of a north-facing ``w`` x ``h`` footprint after ``d`` clockwise quarter turns, in the rotated footprint."""
    d %= 4
    if d == 0:
        return c, r
    if d == 1:
        return h - 1 - r, c
    if d == 2:
        return w - 1 - c, h - 1 - r
    return r, w - 1 - c


def rot_vec(v: tuple, d: int) -> tuple:
    x, y = v
    d %= 4
    return ((x, y), (-y, x), (-x, -y), (y, -x))[d]


def rot_rect(x: int, y: int, w: int, h: int, W: int, H: int, d: int) -> tuple:
    """Rectangle ``[x, x+w) x [y, y+h)`` inside a ``W`` x ``H`` frame, after ``d`` clockwise quarter turns of the frame: ``(x', y', w', h')``."""
    d %= 4
    if d == 0:
        return x, y, w, h
    if d == 1:
        return H - y - h, x, h, w
    if d == 2:
        return W - x - w, H - y - h, w, h
    return y, W - x - w, h, w


def _opp(s: int) -> int:
    return (s + 2) % 4


# ------------------------------------------------------------------------------------------------------------------------------ prototypes
_TYPES = ("offshore-pump", "boiler", "generator", "mining-drill", "assembling-machine", "pipe", "pipe-to-ground", "storage-tank", "inserter",
          "container", "furnace", "lab")
_RAW: dict = {}


def load_raw(dump=None) -> dict:
    """The cached raw dump (``data-raw-dump.json``), read once.  Without the cache it raises an error that says how to build it."""
    p = Path(dump) if dump else paths.GAMEDATA_CACHE / "data-raw-dump.json"
    key = str(p)
    if key not in _RAW:
        if not p.exists():
            raise FluidError("layout", f"the prototype dump {p} is missing.  Build it once with `GameData.load()` (it runs `factorio --dump-data` with only the base mod "
                                    f"and caches the result in factorio_rl/gamedata/cache/), or pass the path of a data-raw-dump.json to FluidProtos.load(dump=...).")
        _RAW[key] = json.loads(p.read_text(encoding="utf-8"))
    return _RAW[key]


@dataclass(frozen=True)
class Conn:
    """One pipe connection of a fluid box: ``cells[d]`` and ``sides[d]`` are the cell inside the footprint and the side it faces when the entity
    has direction ``d``."""
    cells: tuple
    sides: tuple
    flow: str


@dataclass(frozen=True)
class Box:
    index: int
    group: str          # ``input`` (consumes), ``output`` (produces), ``pass`` (consumes and relays: boiler water, steam engine)
    filter: str | None
    conns: tuple


@dataclass(frozen=True)
class Port:
    """A resolved connection: ``cell`` in the rotated footprint, ``side`` it faces, ``fluid`` (None: the recipe does not use this box)."""
    box: int
    group: str
    fluid: str | None
    cell: tuple
    side: int


@dataclass(frozen=True)
class Rule:
    area: tuple         # (x0, y0, x1, y1) around the entity centre, north-facing
    required: frozenset
    colliding: frozenset


class FluidProtos:
    """Fluid-relevant prototypes, a view of ``GameData``'s fields (``fluid_boxes``, ``tile_sizes``, ``build_rules``, ``recipe_io``, ``fluid_protos``,
    ``tile_fluids``, ``inserter_protos``, ``machines``, ``resources``; added in slice H2).  Built from a ``GameData`` or from a raw dump dict (which is
    parsed by ``GameData`` and kept as ``raw`` for callers that want to edit a prototype); it opens no file except through :func:`load_raw`."""

    def __init__(self, source):
        if isinstance(source, GameData):
            self.gd, self.raw = source, None
        else:
            self.gd, self.raw = GameData(source), source
        self._boxes: dict = {}

    @classmethod
    def load(cls, dump=None) -> "FluidProtos":
        return cls(load_raw(dump))

    def type_of(self, entity: str) -> str:
        t = self.gd.entity_types.get(entity)
        if t in _TYPES:
            return t
        m = self.gd.machines.get(entity)
        return m.proto_type if m is not None and m.proto_type in _TYPES else ""

    def size(self, entity: str) -> tuple:
        """Tiles (w, h) of the north-facing footprint: the prototype's ``tile_width`` / ``tile_height`` where given, else the collision box rounded up
        (``GameData.tile_sizes``)."""
        if entity not in self.gd.tile_sizes:
            raise KeyError(f"no fluid-relevant prototype {entity!r} in the dump")
        return self.gd.tile_sizes[entity]

    def tiles(self, entity: str, d: int, x: int, y: int) -> list:
        w, h = rot_dims(*self.size(entity), d)
        return [(x + i, y + j) for j in range(h) for i in range(w)]

    # ----------------------------------------------------------------------------------------------------- fluid boxes and ports
    def boxes(self, entity: str) -> tuple:
        if entity in self._boxes:
            return self._boxes[entity]
        w, h = self.size(entity)
        raw_boxes = [b for b in self.gd.fluid_boxes.get(entity, ()) if b.source in ("fluid_boxes", "fluid_box", "output_fluid_box")]
        out = []
        for i, b in enumerate(raw_boxes):
            conns = []
            for c in b.connections:
                if c.connection_type == "underground":
                    continue
                cells, sides = [], []
                for d in range(4):
                    w2, h2 = rot_dims(w, h, d)
                    if c.positions is not None:
                        px, py = c.positions[d]
                        cells.append(self._cell(px, py, w2, h2, entity))
                    else:
                        px, py = c.position
                        cells.append(rot_cell(*self._cell(px, py, w, h, entity), w, h, d))
                    sides.append((c.direction + d) % 4)
                conns.append(Conn(tuple(cells), tuple(sides), c.flow_direction))
            flows = {c.flow for c in conns}
            tp = b.production_type or ("output" if flows == {"output"} else "input")
            group = "pass" if (tp == "input" and flows == {"input-output"}) else tp
            out.append(Box(i, group, b.filter, tuple(conns)))
        self._boxes[entity] = tuple(out)
        return self._boxes[entity]

    @staticmethod
    def _cell(px: float, py: float, w: int, h: int, entity: str) -> tuple:
        c, r = px + (w - 1) / 2, py + (h - 1) / 2
        if abs(c - round(c)) > 1e-6 or abs(r - round(r)) > 1e-6 or not (0 <= round(c) < w and 0 <= round(r) < h):
            raise ValueError(f"{entity}: connection position {(px, py)} is not a cell of its {w}x{h} footprint")
        return int(round(c)), int(round(r))

    def reach(self, entity: str) -> int:
        """Underground reach (displacement between the two ends) of a pipe-to-ground, from ``max_underground_distance``."""
        best = 0
        for b in self.gd.fluid_boxes.get(entity, ()):
            for c in b.connections:
                if c.connection_type == "underground":
                    best = max(best, c.max_underground_distance or 0)
        return best

    def crafting_categories(self, entity: str) -> tuple:
        m = self.gd.machines.get(entity)
        return tuple(m.crafting_categories) if m is not None else ()

    def _recipe_slots(self, entity: str, recipe: str) -> dict:
        """``{box index: fluid}`` of a recipe in a crafting machine: fluid ingredients go to the input boxes (``fluidbox_index`` 1-based where given,
        else the lowest free one in order of appearance), fluid products to the output boxes the same way."""
        rec = self.gd.recipe_io.get(recipe)
        if rec is None:
            raise FluidError("recipe", f"no recipe {recipe!r} in the dump")
        if rec["optional_fluidbox_indexes"] or any(e["optional_fluidbox_indexes"] for e in rec["ingredients"] + rec["products"]):
            raise FluidError("recipe", f"{recipe} uses optional_fluidbox_indexes (new in 2.1): its fluid box mapping is not modelled, refused")
        cats = tuple(self.gd.recipes[recipe].categories)
        if not set(cats) & set(self.crafting_categories(entity)):
            raise FluidError("recipe", f"{entity} cannot craft {recipe} (categories {cats})")
        res = {}
        for group, key in (("input", "ingredients"), ("output", "products")):
            boxes = [b.index for b in self.boxes(entity) if b.group == group]
            items = [x for x in rec[key] if x["type"] == "fluid"]
            slot, used = {}, set()
            for k, it in enumerate(items):
                if it["fluidbox_index"]:
                    slot[k] = int(it["fluidbox_index"]) - 1
                    used.add(slot[k])
            free = [i for i in range(len(boxes)) if i not in used]
            for k, it in enumerate(items):
                if k not in slot:
                    if not free:
                        raise FluidError("recipe", f"{recipe} has more fluid {'ingredients' if group == 'input' else 'results'} than {entity} has fluid boxes")
                    slot[k] = free.pop(0)
            for k, it in enumerate(items):
                if not 0 <= slot[k] < len(boxes):
                    raise FluidError("recipe", f"{recipe}: fluid box {slot[k] + 1} does not exist on {entity}")
                res[boxes[slot[k]]] = it["name"]
        return res

    def boiler_fluids(self, boiler: str) -> tuple:
        """``(input fluid, output fluid)`` of a boiler, from the filters of its fluid boxes."""
        ins = [b.filter for b in self.boxes(boiler) if b.group == "pass" and b.filter]
        outs = [b.filter for b in self.boxes(boiler) if b.group == "output" and b.filter]
        if len(ins) != 1 or len(outs) != 1:
            raise FluidError("layout", f"{boiler}: expected one filtered input box and one filtered output box")
        return ins[0], outs[0]

    def fluid_heat(self, name: str) -> tuple:
        """``(heat capacity in J per unit and degree, default temperature)`` of a fluid prototype."""
        p = self.gd.fluid_protos.get(name)
        if p is None or p["heat_capacity"] is None or p["default_temperature"] is None:
            raise FluidError("layout", f"the fluid prototype {name!r} lacks heat_capacity or default_temperature")
        return p["heat_capacity"], p["default_temperature"]

    def water_fluid(self) -> str:
        return self.gd.tile_fluids.get("water", "water")

    def well_fluid(self, entity: str) -> str | None:
        """The fluid a mining drill with an output fluid box pumps: the product of the first resource in its categories."""
        m = self.gd.machines.get(entity)
        cats = set(m.resource_categories) if m is not None else set()
        for n, r in sorted(self.gd.resources.items()):
            if r.category in cats:
                for name in r.products:
                    if self.gd.items[name].is_fluid:
                        return name
        return None

    def ports(self, entity: str, d: int = 0, recipe: str | None = None) -> list:
        t = self.type_of(entity)
        slots = self._recipe_slots(entity, recipe) if (t == "assembling-machine" and recipe) else {}
        out = []
        for b in self.boxes(entity):
            if b.filter:
                fl = b.filter
            elif t == "offshore-pump":
                fl = self.water_fluid()
            elif t == "mining-drill":
                fl = self.well_fluid(entity)
            elif t == "assembling-machine":
                fl = slots.get(b.index)
            else:
                fl = None
            for c in b.conns:
                out.append(Port(b.index, b.group, fl, c.cells[d % 4], c.sides[d % 4]))
        return out

    # ----------------------------------------------------------------------------------------------------- pump rule, inserters
    def pump_rules(self, entity: str) -> tuple:
        return tuple(Rule(r.area, r.required_layers, r.colliding_layers) for r in self.gd.build_rules.get(entity, ()))

    @staticmethod
    def rule_offsets(rule: Rule, d: int) -> list:
        """Tile offsets (from the entity's tile) that the rule's area overlaps with positive area, for direction ``d``."""
        x0, y0, x1, y1 = rule.area
        (ax, ay), (bx, by) = rot_vec((x0, y0), d), rot_vec((x1, y1), d)
        lx, hx, ly, hy = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
        xs = [i for i in range(-6, 7) if i + 0.5 > lx + 1e-9 and i - 0.5 < hx - 1e-9]
        ys = [j for j in range(-6, 7) if j + 0.5 > ly + 1e-9 and j - 0.5 < hy - 1e-9]
        return [(i, j) for j in ys for i in xs]

    def inserter_tiles(self, entity: str, x: int, y: int, d: int) -> tuple:
        """``(pickup tile, drop tile)`` of an inserter on tile ``(x, y)`` facing ``d`` (the arena's convention: it picks up ahead of the way it faces)."""
        p = self.gd.inserter_protos[entity]
        out = []
        for key in ("pickup", "drop"):
            vx, vy = rot_vec(tuple(p[key]), d)
            out.append((math.floor(x + 0.5 + vx), math.floor(y + 0.5 + vy)))
        return out[0], out[1]


# ------------------------------------------------------------------------------------------------------------------------------ plans
@dataclass(frozen=True)
class Placed:
    """One entity: ``x``, ``y`` the top-left tile of the rotated footprint (grid tiles), ``direction`` 0..3, ``recipe`` for crafting machines, ``role``
    ``input`` / ``output`` for the two ends of a pipe-to-ground pair, ``tag`` a label of the planner (the validator ignores it)."""
    entity: str
    x: int
    y: int
    direction: int = 0
    recipe: str | None = None
    role: str | None = None
    tag: str = ""


@dataclass(frozen=True)
class FluidEnd:
    """Where a run ends: the last pipe stands on free tile ``tile``; ``toward`` is the heading from it to the thing it connects to (a machine port, a
    pipe of an existing network).  ``toward=None``: any neighbour, and the end piece must then be a plain pipe."""
    tile: tuple
    toward: int | None = None


@dataclass(frozen=True)
class FluidParams:
    """[designed] parameters.  None means "derived from the dump" (``boilers_per_pump``) or "no rule" (``max_run_tiles``)."""
    boilers_per_pump: int | None = None   # explicit limit on boilers per pump; None: min(derived from the dump, pipe_throughput_cap)
    pipe_throughput_cap: int | None = 20  # [designed] cap on boilers per pump ONLY because pipe throughput over distance is not modelled (the dump alone allows 200); None: no cap
    max_run_tiles: int | None = None      # longest pump-to-block run (tiles incl. hop gaps); no number is invented: pipe throughput over distance is not settled
    fuel: str | None = "coal"             # [designed] choice: fuel item of the boiler feed; None: no fuel inserter and chest are planned
    fuel_inserter: str = "burner-inserter"  # [designed] choice: needs no power, so a cold start works
    fuel_chest: str = "wooden-chest"      # [designed] choice
    pump: str | None = None
    boiler: str | None = None
    engine: str | None = None
    pump_candidates: int = 6
    block_candidates: int = 6
    site_candidates: int = 4
    allow_clearing: bool = True
    near_weight: float = 0.1
    search_budget: int | None = None      # router work units of one whole plan (every pipe run and every candidate of it share them); None: the router's SEARCH_BUDGET
    _budget: object = field(default=None, repr=False, compare=False)   # the one-item list of work units left, made by ``_with_budget`` at the entry of a plan
    _part: object = field(default=None, repr=False, compare=False)     # the plan's labellings of the bare ground (``_same_for``): a dict made by ``_with_budget``
    _unproven: object = field(default=None, repr=False, compare=False)  # a list that a search of candidates appends to when a candidate that could win was cut (``FluidPlan.proven``)


def _with_budget(params: "FluidParams") -> "FluidParams":
    """``params`` carrying the ONE router work budget of this plan (kept when it already has one, so a plan that calls another shares it).  Before this every
    ``_connect`` had its own 1 000 000 units, so a plan's worst case was the number of candidates times several seconds (issue 10)."""
    if params._budget is not None:
        return params
    return replace(params, _budget=[SEARCH_BUDGET if params.search_budget is None else int(params.search_budget)], _unproven=[], _part={})


_FAIR_FLOOR = 100     # work units: the least a candidate's first search is guaranteed (the guarantee is budget / (2 x candidates); a hard one is cut and waits for a later round)


def _lb_per_tile(costs, mover) -> float:
    """The router's per-tile lower bound of a run (``hs`` of ``router._search``): a run of Manhattan distance d between two tile ends costs at least this x d."""
    pb = _price(costs, mover.entity)
    if mover.hop_entity and mover.hop_reach >= 2:
        return max(0.0, min(pb, (2 * _price(costs, mover.hop_entity) - pb) / mover.hop_reach))
    return pb


def _fair(params, items, run, cost_of=None, lb_of=None, first: bool = False) -> tuple:
    """Search the candidates ``items`` (in the order given) with ``run(item, params2)`` so that no candidate can starve another of its guaranteed share of the plan's work budget (issue 11
    in the fluid planners).  The first pass gives each candidate about a quarter of the budget left, but at least ``budget / (2 x candidates)`` (the guarantee of every later candidate is set aside
    first), so no number of hard candidates can starve an easy one (a search spends at most what it was given: the planners' searches carry no gate of their own, the plan's ONE labelling of the bare ground, ``_same_for``, is charged once when the plan ends, tenth review 10-R1), and the LAST candidate takes what the waiting ones could not use (``router.fair_first_share``: a lone
    candidate gets the whole budget, not half of it); the candidates that ran out wait for later rounds, which share what is left among those that can use it
    (``router.fair_later_set``: the candidates whose last share is at most half of an equal share run, as before the fifth review; if there are none, the most that can each get twice their last
    share; if still none, the first that can get more than it had takes all that is left), so no budget stays unspent while a waiting candidate has had less than is left (a candidate that needs more than that was never going to be solved by a restart).  A nested plan receives the share that is left of its candidate, not a further fixed fraction.  ``params2`` carries the candidate's own budget list.
    ``cost_of(item, result)`` and ``lb_of(item)`` (a lower bound of the cost) let a candidate that surely cannot beat the best result be skipped; ``first`` means that
    the first candidate in the order that works is the answer (later ones are not needed).  Returns ``(results, errors, cut)``: dicts by index; ``cut`` has a
    ``search_cap`` for every candidate that ran out of budget or was never searched.  When a result exists but a candidate that could still beat it (or, with
    ``first``, one that comes before it) was cut, the plan is marked unproven (``params._unproven``)."""
    total = params._budget
    res, errs, cut, gave = {}, {}, {}, {}
    queue, rnd = list(range(len(items))), 0
    guar = max(_FAIR_FLOOR, total[0] // (2 * max(1, len(items))))      # every candidate's first search is guaranteed this many units

    def best():
        return min((cost_of(items[i], r) for i, r in res.items()), default=None) if cost_of is not None else None
    def live(j):      # could this candidate still be searched and still matter?
        if first and res and j > min(res):
            return False
        bc = best()
        return not (bc is not None and lb_of is not None and lb_of(items[j]) > bc + 1e-9)
    while queue and total[0] > 0:
        wait, ran = [], False
        run_set = None
        if rnd > 0:      # later rounds: what is left goes to the waiting candidates that can use it, in their order (a lone one gets all of it)
            lv = [j for j in queue if live(j)]
            run_set = {lv[p] for p in fair_later_set(total[0], [gave[j] for j in lv])}
        for pos, i in enumerate(queue):
            if total[0] <= 0:
                wait.extend(queue[pos:])
                break
            if first and res and i > min(res):
                continue
            bc = best()
            if bc is not None and lb_of is not None and lb_of(items[i]) > bc + 1e-9:
                continue
            if rnd == 0:     # a quarter of what is left once the guarantee of every later candidate is set aside, never less than the guarantee; the last one takes what the waiting could not use
                a = fair_first_share(total[0], guar, sum(1 for j in queue[pos + 1:] if live(j)), sum(2 * gave[j] for j in wait))
            else:            # an equal share of what is left among the candidates that run this round; a search starts again, so it needs more than it had
                if i not in run_set:
                    wait.append(i)
                    continue
                a = total[0] // max(1, sum(1 for j in queue[pos:] if j in run_set))
                if a <= gave[i] or a <= 0:
                    wait.append(i)
                    continue
            ran = True
            gave[i] = a
            sub = [a]
            try:
                r = run(items[i], replace(params, _budget=sub))
            except NoRoute as e:
                total[0] -= a - sub[0]       # all that was spent, the gate's charge after the search too (it may take the share below 0)
                if e.code == "search_cap":
                    cut[i] = e
                    wait.append(i)
                else:
                    cut.pop(i, None)
                    errs[i] = e
                continue
            total[0] -= a - sub[0]       # all that was spent, the gate's charge after the search too (it may take the share below 0)
            cut.pop(i, None)
            res[i] = r
        queue, rnd = wait, rnd + 1
        if not ran:
            break
    for i in queue:
        if i not in res and i not in errs and i not in cut:
            cut[i] = NoRoute("search_cap", "the plan's work budget ran out before this candidate was searched")
    if res and cut and params._unproven is not None:
        bc = best()
        lo = min(res)
        if any((i < lo) if first else (bc is None or lb_of is None or lb_of(items[i]) <= bc + 1e-9) for i in cut):
            params._unproven.append(True)
    return res, errs, cut


def _owed(st: dict) -> int:
    """W x H / 20 units for every labelling the plan built (``PartChecker.floods``: the bare one and one per distinct stock or foreign-pipe constraint)."""
    g = st.get("grid")
    return 0 if g is None else sum(c.floods for c in st.get("same", {}).values()) * (g.W * g.H // 20)


def _same_for(params: "FluidParams", mover, costs):
    """The plan's ONE labelling of the bare ground for ``mover`` (``router.part_checker``, built on first use and then asked by every search of the plan, 10-R1): a search that
    the labelling cannot refuse needs no flood fill of its own.  None when the plan has no bare grid (the router then checks by itself).  Its cost, W x H / 20 units, is
    charged to the plan's budget once, when the plan ends (and once more for every further labelling a call asks of it, ``PartChecker.constrained``: no underground in stock, no explosives, foreign pipes)."""
    st = params._part
    if not st or "grid" not in st:
        return None
    key = (mover.entity, mover.hop_entity, mover.hop_reach)
    same = st.setdefault("same", {})
    if key not in same:
        same[key] = part_checker(st["grid"], mover, costs)
    return same[key]


def _proven(fn):
    """The public planners: one budget and one "unproven" list per plan, and ``FluidPlan.proven`` False when a candidate that could have been cheaper was cut."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        given = k.get("params")
        params = _with_budget(given or FluidParams())
        k["params"] = params
        st = params._part
        outer = st is not None and not st.get("depth")     # the plan that another plan calls (depth > 0) shares its budget and its labellings; a params that comes back after its plan ended starts afresh (11-R3)
        if outer:
            st.clear()
            params._unproven.clear()
            st["grid"] = a[0] if a else k["grid"]        # the BARE grid of the plan: every grid a search sees later has more on it, never less ground
        if st is not None:
            st["depth"] = st.get("depth", 0) + 1
        try:
            plan = fn(*a, **k)
        finally:
            if st is not None:
                st["depth"] -= 1
            if outer and st.get("same"):
                params._budget[0] -= _owed(st)     # the labellings of ``_same_for``, charged once at the end: a plan costs its budget plus one W x H / 20 per labelling
        return replace(plan, proven=False) if params._unproven else plan
    return wrapper


@dataclass(frozen=True)
class FluidPlan:
    kind: str
    placements: tuple
    bill: dict
    clearings: tuple = ()
    capsules: tuple = ()
    cost: float = 0.0
    builder_seconds: float = 0.0
    fluids: dict = field(default_factory=dict)     # fluid name -> network id stamped on the grid
    reserved: tuple = ()                            # rectangles (x0, y0, x1, y1), end exclusive, in grid tiles
    warnings: tuple = ()
    info: dict = field(default_factory=dict)
    proven: bool = True      # False: a candidate that could have been cheaper (or came first) was cut by the work budget, so this is the best plan FOUND, not the best

    def arena(self, grid: WorldGrid | None = None) -> list:
        """``(entity, x, y, direction, variant)`` in the arena's shape; ``x``, ``y`` the top-left tile of the footprint (world tiles if ``grid`` is given)."""
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(p.entity, p.x + ox, p.y + oy, p.direction, p.role or p.recipe) for p in self.placements]


def item_map(gd) -> dict:
    """entity -> the item that places it."""
    return {it.place_result: n for n, it in gd.items.items() if getattr(it, "place_result", None)}


def bill_of(placements, gd) -> dict:
    im = item_map(gd)
    bill: dict = {}
    for p in placements:
        k = im.get(p.entity, p.entity)
        bill[k] = bill.get(k, 0) + 1
    return bill


def _only(gd, proto_type: str, given: str | None, exclude: tuple = ()) -> str:
    """The entity of ``proto_type`` the planners use when the caller names none: ``given``, else among the machines of that prototype type (leaving out the
    energy sources in ``exclude``) one that can be obtained (a recipe for its item is enabled or unlocked by a technology), then the cheapest to build
    (the item's raw value, ``costs.raw_values``), then by name.  It used to be the alphabetically first name, which only happened to be right."""
    if given:
        return given
    names = [n for n, m in gd.machines.items() if m.proto_type == proto_type and m.energy_source not in exclude]
    if not names:
        raise FluidError("layout", f"no {proto_type} in the data")
    item_of = item_map(gd)
    values = raw_values(gd)

    def key(n):
        it = item_of.get(n)
        obtainable = it is not None and any(r.enabled or gd.unlocking_tech(r.name) for r in gd.recipes_producing(it))
        return (not obtainable, values.get(it, math.inf) if it is not None else math.inf, n)
    return min(names, key=key)


# ------------------------------------------------------------------------------------------------------------------------------ the validator's own geometry
# Nothing in ``validate_fluid_plan`` calls ``FluidProtos.ports`` / ``_recipe_slots`` / ``tiles`` / ``size`` / ``reach`` / ``inserter_tiles`` /
# ``pump_rules`` / ``rule_offsets``, ``rot_cell`` / ``rot_vec`` / ``rot_dims`` / ``rot_rect`` or ``bill_of`` (the planners' helpers: a bug in one of them
# would pass both the planner and its check).  What follows reads ``GameData`` (the prototypes) and turns things with centre-based vectors and clockwise
# quarter-turn matrices instead of the planners' index arithmetic.
_V_ROT = (((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)))     # clockwise turns, y pointing down
_V_HEAD = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}


def _v_turn(v, d: int) -> tuple:
    (a, b), (c, e) = _V_ROT[d % 4]
    return a * v[0] + b * v[1], c * v[0] + e * v[1]


def _v_type(G, entity: str) -> str:
    t = G.entity_types.get(entity)
    if t not in _TYPES:
        m = G.machines.get(entity)
        t = m.proto_type if m is not None else ""
    return t if t in _TYPES else ""


def _v_dims(G, entity: str, d: int) -> tuple:
    w, h = G.tile_sizes[entity]
    return (h, w) if d % 2 else (w, h)


def _v_tiles(G, entity: str, d: int, x: int, y: int) -> list:
    w, h = _v_dims(G, entity, d)
    return [(x + i, y + j) for i in range(w) for j in range(h)]


def _v_reach(G, entity: str) -> int:
    return max([c.max_underground_distance or 0 for b in G.fluid_boxes.get(entity, ()) for c in b.connections if c.connection_type == "underground"] or [0])


def _v_inserter_tiles(G, entity: str, x: int, y: int, d: int) -> tuple:
    proto = G.inserter_protos[entity]
    out = []
    for key in ("pickup", "drop"):
        vx, vy = _v_turn(tuple(proto[key]), d)
        out.append((math.floor(x + 0.5 + vx + 1e-9), math.floor(y + 0.5 + vy + 1e-9)))
    return tuple(out)


def _v_rule_offsets(rule, d: int) -> list:
    """Tiles (offsets from the entity's tile) that a pump rule's area overlaps with positive area, facing ``d``."""
    (x0, y0, x1, y1) = rule.area
    ax, ay = _v_turn((x0, y0), d)
    bx, by = _v_turn((x1, y1), d)
    lo_x, hi_x, lo_y, hi_y = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
    return [(i, j) for j in range(-6, 7) for i in range(-6, 7) if lo_x + 1e-9 < i + 0.5 and i - 0.5 < hi_x - 1e-9 and lo_y + 1e-9 < j + 0.5 and j - 0.5 < hi_y - 1e-9]


def _v_recipe_fluids(G, entity: str, recipe: str, boxes: list) -> dict:
    """``{index in the entity's boxes: fluid}`` of a recipe: per side (ingredients into input boxes, products into output boxes) the fluid entries in order,
    an entry with a ``fluidbox_index`` on that (1-based) box of its group, the others on the lowest box of the group that no entry claimed."""
    rec = G.recipe_io.get(recipe)
    if rec is None:
        raise FluidError("recipe", f"no recipe {recipe!r} in the dump")
    if rec["optional_fluidbox_indexes"] or any(e["optional_fluidbox_indexes"] for e in rec["ingredients"] + rec["products"]):
        raise FluidError("recipe", f"{recipe} uses optional_fluidbox_indexes: not modelled, refused")
    m = G.machines.get(entity)
    if m is None or not set(G.recipes[recipe].categories) & set(m.crafting_categories):
        raise FluidError("recipe", f"{entity} cannot craft {recipe}")
    out = {}
    for group, entries in (("input", rec["ingredients"]), ("output", rec["products"])):
        slots = [bx["i"] for bx in boxes if bx["group"] == group]
        fl = [e for e in entries if e["type"] == "fluid"]
        taken = {int(e["fluidbox_index"]) - 1 for e in fl if e["fluidbox_index"]}
        spare = [k for k in range(len(slots)) if k not in taken]
        for e in fl:
            if e["fluidbox_index"]:
                k = int(e["fluidbox_index"]) - 1
            elif spare:
                k = spare.pop(0)
            else:
                raise FluidError("recipe", f"{recipe} has more fluid {group} entries than {entity} has {group} boxes")
            if not 0 <= k < len(slots):
                raise FluidError("recipe", f"{recipe}: fluid box {k + 1} does not exist on {entity}")
            out[slots[k]] = e["name"]
    return out


@dataclass(frozen=True)
class _VPort:
    box: int
    group: str
    fluid: str | None
    cell: tuple
    side: int


def _v_ports(G, entity: str, d: int, recipe: str | None) -> list:
    """The connections of an entity facing ``d``: (box, group, fluid, cell in the rotated footprint, side), resolved from ``GameData.fluid_boxes``."""
    t = _v_type(G, entity)
    w, h = G.tile_sizes[entity]
    w2, h2 = _v_dims(G, entity, d)
    raw = [b for b in G.fluid_boxes.get(entity, ()) if b.source in ("fluid_boxes", "fluid_box", "output_fluid_box")]
    boxes = []
    for i, b in enumerate(raw):
        conns = [c for c in b.connections if c.connection_type != "underground"]
        flows = {c.flow_direction for c in conns}
        kind = b.production_type or ("output" if flows == {"output"} else "input")
        boxes.append({"i": i, "group": "pass" if (kind == "input" and flows == {"input-output"}) else kind, "box": b, "conns": conns})
    slots = _v_recipe_fluids(G, entity, recipe, boxes) if (t == "assembling-machine" and recipe) else {}
    out = []
    for bx in boxes:
        b = bx["box"]
        if b.filter:
            fl = b.filter
        elif t == "offshore-pump":
            fl = G.tile_fluids.get("water", "water")
        elif t == "mining-drill":
            m = G.machines.get(entity)
            cats = set(m.resource_categories) if m is not None else set()
            fl = next((n for _, r in sorted(G.resources.items()) if r.category in cats for n in r.products if G.items[n].is_fluid), None)
        elif t == "assembling-machine":
            fl = slots.get(bx["i"])
        else:
            fl = None
        for c in bx["conns"]:
            if c.positions is not None:
                px, py = c.positions[d % 4]
                cx, cy = px + (w2 - 1) / 2, py + (h2 - 1) / 2
            else:
                px, py = _v_turn(c.position, d)
                cx, cy = px + (w2 - 1) / 2, py + (h2 - 1) / 2
            if abs(cx - round(cx)) > 1e-6 or abs(cy - round(cy)) > 1e-6 or not (0 <= round(cx) < w2 and 0 <= round(cy) < h2):
                raise ValueError(f"{entity}: connection position {c.position or c.positions} is not a cell of its {w}x{h} footprint")
            side = _V_HEAD[_v_turn(((0, -1), (1, 0), (0, 1), (-1, 0))[c.direction], d)]
            out.append(_VPort(bx["i"], bx["group"], fl, (int(round(cx)), int(round(cy))), side))
    return out


def _v_bill(P, G) -> dict:
    """The items that place the entities, counted."""
    item_of: dict = {}
    for n, it in G.items.items():
        if getattr(it, "place_result", None):
            item_of[it.place_result] = n
    bill: dict = {}
    for q in P:
        k = item_of.get(q.entity, q.entity)
        bill[k] = bill.get(k, 0) + 1
    return bill


# ------------------------------------------------------------------------------------------------------------------------------ validator
def validate_fluid_plan(grid: WorldGrid, plan: FluidPlan, data: FluidProtos, gd=None, *, fluid_ids: dict | None = None, wells=(), banned=(),
                        boilers_per_pump: int | None = None) -> list:
    """Independent check of a plan, from its placements and the prototypes alone (nothing of the search is reused).  Returns the faults, [] if valid.

    * every footprint tile is in the grid, free ground (a tree or rock only if the plan clears it, ore only under a pumpjack's well tile), has no own
      entity, is not banned, and no two placements share a tile;
    * an offshore pump meets every rule of its prototype (water ahead, land under it); a pumpjack stands on a well tile you pass in ``wells``;
    * the connection graph is rebuilt from the fluid boxes: a pipe joins every neighbouring pipe, a machine port joins the pipe or port it faces, a
      pipe-to-ground joins its open side and the next pipe-to-ground facing it within the prototype's reach.  Two fluids in one connected system, a
      consumer with no source, a product with no consumer, a pipe at a box the recipe does not use, a pipe-to-ground with no partner: faults;
    * every boiler of a plan with fuel has an inserter that picks from a container and drops into it; pumps and boilers respect ``boilers_per_pump``;
    * the bill equals the entities counted (needs ``gd``).
    """
    errs: list = []
    G = data.gd
    ids = dict(plan.fluids)
    ids.update(fluid_ids or {})
    inv: dict = {}
    for k, v in sorted(ids.items()):
        inv.setdefault(v, k)
    P = list(plan.placements)
    W = grid.W
    cleared = {c.entity_id for c in plan.clearings}
    wellset = {(int(w[0]), int(w[1])) for w in wells}
    bannedset = {(int(x), int(y)) for x, y in banned}
    occ: dict = {}
    ptiles: list = []
    for i, p in enumerate(P):
        try:
            tiles = _v_tiles(G, p.entity, p.direction, p.x, p.y)
        except KeyError:
            errs.append(f"placement {i}: no prototype {p.entity!r}")
            ptiles.append([])
            continue
        ptiles.append(tiles)
        t = _v_type(G, p.entity)
        for (x, y) in tiles:
            if not grid.in_bounds(x, y):
                errs.append(f"{p.entity} at {(p.x, p.y)}: tile {(x, y)} is outside the grid")
                continue
            if (x, y) in occ:
                errs.append(f"{p.entity} at {(p.x, p.y)} overlaps {P[occ[(x, y)]].entity} on {(x, y)}")
            else:
                occ[(x, y)] = i
            ter = Terrain(int(grid.terrain[y, x]))
            if ter in (Terrain.TREE, Terrain.ROCK):
                eid = int(grid.entity_id[y, x])
                if (eid if eid > 0 else -(y * W + x + 1)) not in cleared:
                    errs.append(f"{p.entity} at {(p.x, p.y)} stands on an uncleared {ter.name.lower()} at {(x, y)}")
            elif ter == Terrain.ORE:
                # pipes and pipe-to-ground may stand on ore (the game allows it; the router prices it); machines may not, except a pumpjack on its well
                if t not in ("pipe", "pipe-to-ground") and not (t == "mining-drill" and (x, y) in wellset):
                    errs.append(f"{p.entity} at {(p.x, p.y)} stands on ore at {(x, y)}")
            elif ter != Terrain.FREE:
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on {ter.name.lower()} at {(x, y)}")
            if int(grid.own[y, x]) != int(Own.NONE):
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on an own entity at {(x, y)}")
            if (x, y) in bannedset:
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on the banned tile {(x, y)}")
        if t == "offshore-pump":
            for rule in G.build_rules.get(p.entity, ()):
                for dx, dy in _v_rule_offsets(rule, p.direction):
                    x, y = p.x + dx, p.y + dy
                    ter = Terrain(int(grid.terrain[y, x])) if grid.in_bounds(x, y) else None
                    is_w = ter == Terrain.WATER
                    is_g = ter is not None and ter not in (Terrain.WATER, Terrain.UNEXPLORED)
                    if "water_tile" in rule.required_layers and not is_w:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: the rule needs water at {(x, y)}")
                    if "ground_tile" in rule.required_layers and not is_g:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: the rule needs land at {(x, y)}")
                    if "water_tile" in rule.colliding_layers and is_w:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: water at {(x, y)} collides")
        if t == "mining-drill":
            w2, h2 = _v_dims(G, p.entity, p.direction)
            if (p.x + w2 // 2, p.y + h2 // 2) not in wellset:
                errs.append(f"{p.entity} at {(p.x, p.y)} is not centred on a well tile")

    # ---- fuel feed of the boilers
    if plan.info.get("fuel"):
        for i, p in enumerate(P):
            if _v_type(G, p.entity) != "boiler":
                continue
            fed = 0
            for q in P:
                if _v_type(G, q.entity) == "inserter":
                    pick, drop = _v_inserter_tiles(G, q.entity, q.x, q.y, q.direction)
                    if drop in ptiles[i] and _v_type(G, P[occ[pick]].entity) == "container" if pick in occ else False:
                        fed += 1
            if fed == 0:
                errs.append(f"boiler at {(p.x, p.y)} has no inserter that takes from a container and drops into it")

    # ---- the connection graph
    parent: dict = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb, key=str)] = min(ra, rb, key=str)

    pts: dict = {}
    info: dict = {}
    ug: dict = {}
    ug_names = sorted(n for n, u in G.undergrounds.items() if u["kind"] == "pipe")
    grid_reach = _v_reach(G, ug_names[0]) if ug_names else None
    neutral = ("pipe", "pipe-to-ground")
    for i, p in enumerate(P):
        t = _v_type(G, p.entity)
        if t in ("inserter", "container", ""):
            continue
        try:
            ports = _v_ports(G, p.entity, p.direction, p.recipe)
        except FluidError as e:
            errs.append(f"{p.entity} at {(p.x, p.y)}: {e.reason}")
            continue
        for port in ports:
            key = (i, port.box)
            tile = (p.x + port.cell[0], p.y + port.cell[1])
            pts.setdefault((tile, port.side), []).append(key)
            info.setdefault(key, {"fluid": None if t in neutral else port.fluid, "group": None if t in neutral else port.group,
                                  "label": f"{p.entity} at {(p.x, p.y)}", "ext": False})
        if t == "pipe-to-ground":
            ug[(p.x, p.y)] = (p.direction, (i, 0), _v_reach(G, p.entity), True)
    gp = np.argwhere((grid.own == int(Own.PIPE)) | (grid.own == int(Own.PIPE_UG)))
    for y, x in gp:
        y, x = int(y), int(x)
        key = ("g", x, y)
        nid = int(grid.own_fluid[y, x])
        info[key] = {"fluid": inv.get(nid, f"net{nid}") if nid else None, "group": "ext", "label": f"existing pipe at {(x, y)}", "ext": True}
        if int(grid.own[y, x]) == int(Own.PIPE):
            for s in range(4):
                pts.setdefault(((x, y), s), []).append(key)
        else:
            s = int(grid.own_dir[y, x])
            pts.setdefault(((x, y), s), []).append(key)
            if grid_reach is None:
                raise FluidError("layout", "the grid holds a pipe-to-ground but the data has no pipe-to-ground prototype")
            ug[(x, y)] = (s, key, grid_reach, False)
    for y, x in np.argwhere((grid.own == int(Own.OTHER)) & (grid.own_fluid != 0)):   # an existing machine's fluid port cell: any pipe beside it joins it
        y, x = int(y), int(x)
        key = ("g", x, y)
        nid = int(grid.own_fluid[y, x])
        info[key] = {"fluid": inv.get(nid, f"net{nid}"), "group": "ext", "label": f"existing port cell at {(x, y)}", "ext": True}
        for s in range(4):
            pts.setdefault(((x, y), s), []).append(key)
    for (tile, side), keys in pts.items():
        nb = (tile[0] + DIRV[side][0], tile[1] + DIRV[side][1])
        for k2 in pts.get((nb, ((lambda s_: (s_ + 2) % 4))(side)), ()):
            for k1 in keys:
                union(k1, k2)
    matched: set = set()
    for tile, (o, key, reach, _) in ug.items():
        u = ((lambda s_: (s_ + 2) % 4))(o)
        for k in range(1, reach + 1):
            t2 = (tile[0] + k * DIRV[u][0], tile[1] + k * DIRV[u][1])
            if t2 in ug:
                if ug[t2][0] % 2 != u % 2:     # an underground on the other axis does not look along this line [unverified: probe 6]
                    continue
                if ug[t2][0] == u:
                    union(key, ug[t2][1])
                    matched.add(tile)
                    matched.add(t2)
                break
    for tile, (o, key, reach, mine) in ug.items():
        if mine and tile not in matched:
            errs.append(f"pipe-to-ground at {tile} has no partner facing it within reach {reach}")
    comps: dict = {}
    for key in info:
        comps.setdefault(find(key), []).append(key)
    for keys in comps.values():
        fl = sorted({info[k]["fluid"] for k in keys if info[k]["fluid"]})
        if len(fl) > 1:
            errs.append(f"fluids {fl} are joined into one pipe system ({', '.join(sorted(info[k]['label'] for k in keys)[:4])} ...)")
        prod = any(info[k]["ext"] or (info[k]["group"] == "output" and info[k]["fluid"]) for k in keys)
        cons = any(info[k]["ext"] or (info[k]["group"] in ("input", "pass") and info[k]["fluid"]) for k in keys)
        for k in keys:
            inf = info[k]
            if inf["group"] in ("input", "pass", "output") and inf["fluid"] is None and len(keys) > 1:
                errs.append(f"something is joined to the fluid box of {inf['label']} that its recipe does not use")
            if inf["fluid"] and inf["group"] in ("input", "pass") and not prod:
                errs.append(f"{inf['label']} has no source of {inf['fluid']}")
            if inf["fluid"] and inf["group"] == "output" and not cons:
                errs.append(f"the {inf['fluid']} of {inf['label']} has no consumer (the machine would block)")

    # ---- the conservative rule: no pipe-to-ground stands orthogonally beside a pipe or port cell of a different fluid
    # (the game probably accepts it, a pipe-to-ground's sides do not connect, but the router keeps the rule everywhere else; a probe could relax it)
    comp_fluid = {}
    for keys in comps.values():
        fl = sorted({info[k]["fluid"] for k in keys if info[k]["fluid"]})
        for k in keys:
            comp_fluid[k] = fl[0] if len(fl) == 1 else None
    for i, p in enumerate(P):
        if _v_type(G, p.entity) != "pipe-to-ground" or comp_fluid.get((i, 0)) is None:
            continue
        mine_f = comp_fluid[(i, 0)]
        for (x, y) in ptiles[i]:
            for dx, dy in DIRV:
                nx, ny = x + dx, y + dy
                if (nx, ny) in occ and occ[(nx, ny)] != i:
                    j = occ[(nx, ny)]
                    other = comp_fluid.get((j, 0)) if _v_type(G, P[j].entity) in ("pipe", "pipe-to-ground") else None
                    what = f"{P[j].entity} at {(nx, ny)}"
                elif grid.in_bounds(nx, ny) and (nx, ny) not in occ and int(grid.own_fluid[ny, nx]) and int(grid.own[ny, nx]) in (int(Own.PIPE), int(Own.PIPE_UG), int(Own.OTHER)):
                    nid = int(grid.own_fluid[ny, nx])
                    other = inv.get(nid, f"net{nid}")
                    what = f"existing {other} pipe or port cell at {(nx, ny)}"
                else:
                    continue
                if other is not None and other != mine_f:
                    errs.append(f"pipe-to-ground of {mine_f} at {(x, y)} stands beside {other}: {what} (the conservative rule keeps different fluids apart)")

    # ---- capacity and bill
    nb = sum(1 for p in P if _v_type(G, p.entity) == "boiler")
    npump = sum(1 for p in P if _v_type(G, p.entity) == "offshore-pump")
    lim = boilers_per_pump if boilers_per_pump is not None else plan.info.get("boilers_per_pump")
    if lim is not None and npump and nb > lim * npump:
        errs.append(f"{nb} boilers on {npump} pump(s): more than the {lim} boilers per pump that are assumed")
    if gd is not None and _v_bill(P, G) != dict(plan.bill):
        errs.append(f"the bill {dict(plan.bill)} differs from the entities counted {_v_bill(P, G)}")
    return errs


# ------------------------------------------------------------------------------------------------------------------------------ helpers
def _ids_for(grid: WorldGrid, names, given: dict | None) -> dict:
    """Network ids for fluid names: the caller's where given, new ones above every id on the grid otherwise (deterministic, by name)."""
    ids = dict(given or {})
    nxt = max([int(grid.own_fluid.max()), 100] + [int(v) for v in ids.values()]) + 1
    for n in sorted(set(names)):
        if n not in ids:
            ids[n] = nxt
            nxt += 1
    return ids


def _price(costs: CostModel, entity: str) -> float:
    try:
        return float(costs.piece_price(entity))
    except (KeyError, ValueError):
        return 0.0


def _footprint_blocked(grid: WorldGrid, costs: CostModel, params: FluidParams, banned=()) -> np.ndarray:
    """[H, W] bool: tiles where no machine footprint may stand.  Trees and rocks are allowed when clearing is (``params.allow_clearing`` and the
    cost model prices it); ore, cliffs, water, foreign, enemy, unexplored ground, own entities and banned tiles never."""
    surch, _, _ = costs.tile_arrays(grid)
    t = grid.terrain
    blocked = ~np.isfinite(surch) | (t == int(Terrain.ORE)) | (t == int(Terrain.CLIFF))
    if not params.allow_clearing:
        blocked |= (t == int(Terrain.TREE)) | (t == int(Terrain.ROCK))
    for x, y in banned:
        if grid.in_bounds(int(x), int(y)):
            blocked[int(y), int(x)] = True
    return blocked


def _free_origins(blocked: np.ndarray, w: int, h: int) -> tuple:
    """Top-left tiles (xs, ys) of every free ``w`` x ``h`` rectangle, by a summed-area table."""
    H, W = blocked.shape
    if w > W or h > H or w < 1 or h < 1:
        return np.zeros(0, int), np.zeros(0, int)
    S = np.zeros((H + 1, W + 1), np.int32)
    S[1:, 1:] = blocked.astype(np.int32).cumsum(0).cumsum(1)
    s = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]
    ys, xs = np.nonzero(s == 0)
    return xs, ys


def _shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """``out[y, x] = a[y + dy, x + dx]``, False outside the array."""
    H, W = a.shape
    out = np.zeros_like(a)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    if ys0 < ys1 and xs0 < xs1:
        out[ys0:ys1, xs0:xs1] = a[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
    return out


def pump_sites(grid: WorldGrid, data: FluidProtos, entity: str, banned=()) -> list:
    """Every ``(x, y, direction)`` where the offshore pump's prototype rules hold (water ahead, land under it), by the rule areas of the prototype.
    The tile must be free ground.  The tile behind the pump (its connection) is not tested here: the router tests it."""
    water = grid.terrain == int(Terrain.WATER)
    land = ~water & (grid.terrain != int(Terrain.UNEXPLORED))
    okfree = (grid.terrain == int(Terrain.FREE)) & (grid.own == int(Own.NONE))
    for x, y in banned:
        if grid.in_bounds(int(x), int(y)):
            okfree[int(y), int(x)] = False
    rules = data.pump_rules(entity)
    sites = []
    for d in range(4):
        m = okfree.copy()
        for rule in rules:
            for dx, dy in data.rule_offsets(rule, d):
                sw, sl = _shift(water, dx, dy), _shift(land, dx, dy)
                if "water_tile" in rule.required:
                    m &= sw
                if "ground_tile" in rule.required:
                    m &= sl
                if "water_tile" in rule.colliding:
                    m &= ~sw
        ys, xs = np.nonzero(m)
        sites += [(int(x), int(y), d) for y, x in zip(ys, xs)]
    return sites


def _stamp_entities(grid: WorldGrid, data: FluidProtos, placements, ids: dict, clearings=()) -> WorldGrid:
    """The grid after ``placements`` (non-pipe entities) stand: footprints are own entities and every fluid port cell carries its fluid's id, so that the
    router keeps foreign fluids away from it.  ``clearings`` are applied first."""
    g = grid.with_route(Route("pipe", (), 0.0, clearings=tuple(clearings)))
    names = list(g.names)
    for p in placements:
        if p.entity not in names:
            names.append(p.entity)
        pid = names.index(p.entity)
        for (x, y) in data.tiles(p.entity, p.direction, p.x, p.y):
            if g.in_bounds(x, y):
                g.own[y, x] = int(Own.OTHER)
                g.proto[y, x] = pid
        for port in data.ports(p.entity, p.direction, p.recipe):
            if port.fluid and port.fluid in ids:
                g.own_fluid[p.y + port.cell[1], p.x + port.cell[0]] = ids[port.fluid]
    g.names = tuple(names)
    return g


def _stamp_pipe(grid: WorldGrid, tile: Tile, fluid_id: int) -> WorldGrid:
    return grid.with_route(Route("pipe", (Piece("pipe", int(tile[0]), int(tile[1]), -1, None),), 0.0), fluid=fluid_id)


def _port_end(placed: Placed, port: Port) -> FluidEnd:
    """The tile in front of a port (where its stub stands) and the heading back to the machine."""
    tile = (placed.x + port.cell[0] + DIRV[port.side][0], placed.y + port.cell[1] + DIRV[port.side][1])
    return FluidEnd(tile, _opp(port.side))


def _run_tiles(route: Route) -> int:
    ps = route.pieces
    return 1 + sum(abs(b.x - a.x) + abs(b.y - a.y) for a, b in zip(ps, ps[1:]))


def _end_problems(route: Route, a: FluidEnd, b: FluidEnd) -> list:
    """A pipe-to-ground connects only through its open side, so an underground at either end must open towards what the run connects to."""
    ps = route.pieces
    out = []
    if ps[0].role == "input" and (a.toward is None or ps[0].direction != a.toward):
        out.append("starts with a pipe-to-ground whose open side does not face its machine")
    if ps[-1].role == "output" and (b.toward is None or ps[-1].direction != b.toward):
        out.append("ends with a pipe-to-ground whose open side does not face what it joins")
    return out


# Counters for fuzzing (reset by the caller): ``runs`` pipe runs asked for, ``failed`` runs for which the router found nothing.  The other keys are kept at 0
# for callers written against slice Q's end repair (``bad_first``, ``fixed_by_shift``, ``fixed_by_fallback``), which no longer exists.
STATS = {"runs": 0, "bad_first": 0, "fixed_by_shift": 0, "fixed_by_fallback": 0, "failed": 0}


def _connect(grid, a: FluidEnd, b: FluidEnd, fid: int, mover: Mover, costs, stock, banned, params: FluidParams, label: str) -> Route:
    """The cheapest pipe run from ``a`` to ``b`` that also satisfies the end rules.  A pipe-to-ground connects only through its open side, so an underground at
    an end must open towards its neighbour: the router's end rule (``src_open`` / ``dst_open``, slice H2) is part of its search, so the run found is the cheapest
    one that keeps it.  ``toward=None`` at an end means any neighbour, so a plain pipe only (``src_open=-1``; at the sink no underground is ever placed
    without ``dst_open``).  Raises ``FluidError``."""
    STATS["runs"] += 1
    try:
        r = find_route(grid, mover, a.tile, b.tile, costs=costs, stock=stock, banned=banned, fluid=fid,
                       src_open=-1 if a.toward is None else a.toward, dst_open=b.toward, max_nodes=params._budget, gate=_same_for(params, mover, costs) or True)
    except NoRoute as e:
        STATS["failed"] += 1
        raise FluidError(e.code, f"{label}: {e.reason}", e.needs)
    if params.max_run_tiles is not None and _run_tiles(r) > params.max_run_tiles:
        raise FluidError("capacity", f"{label}: the run is {_run_tiles(r)} tiles, more than max_run_tiles={params.max_run_tiles} [designed]")
    return r


def _run_placed(route: Route, tag: str) -> list:
    return [Placed(p.entity, p.x, p.y, max(p.direction, 0), None, p.role, tag) for p in route.pieces]


def _check_stock(bill: dict, stock) -> None:
    if not stock:
        return
    need = {k: v for k, v in bill.items() if k in stock and stock[k] < v}
    if need:
        raise FluidError("stock", f"the plan needs {need} more than the stock holds", need)


def _finish(kind, grid, data, gd, placements, clearings, routes, costs, ids, reserved, warnings, info, stock, banned, wells=(),
            extra_cost=0.0, limit=None, route_fluids=None) -> FluidPlan:
    bill = bill_of(placements, gd)
    _check_stock(bill, stock)
    clr_price = 0.0
    clr_secs = 0.0
    for c in clearings:
        cc = costs.clearing(c.proto)
        clr_price += cc[1] if cc else 0.0
        clr_secs += c.seconds
    machines = [p for p in placements if p.tag not in ("run", "stub")]
    cost = sum(r.cost for r in routes) + sum(_price(costs, p.entity) for p in machines) + clr_price + extra_cost
    info = dict(info)
    if route_fluids is not None:
        info["runs"] = [(f, tuple((q.x, q.y, q.role) for q in r.pieces)) for f, r in zip(route_fluids, routes)]
    plan = FluidPlan(kind, tuple(placements), bill, tuple(clearings), tuple(c for r in routes for c in r.capsules), cost,
                     clr_secs + sum(r.builder_seconds for r in routes), dict(ids), tuple(reserved), tuple(warnings), info)
    errs = validate_fluid_plan(grid, plan, data, gd, fluid_ids=ids, wells=wells, banned=banned, boilers_per_pump=limit)
    if errs:
        raise FluidError("invalid", f"the planner produced a plan that the validator refuses ({len(errs)} faults): " + "; ".join(errs[:4]))
    return plan


# ------------------------------------------------------------------------------------------------------------------------------ power
def boiler_rates(data: FluidProtos, gd, pump: str, boiler: str, engine: str) -> dict:
    """What a boiler and a pump do, from the dump (BoilerPrototype: the boiler heats the input fluid to the target temperature, output = input x c_in / c_out):

    water per boiler = power / ((target temperature - input temperature) x c_in)       = 1.8e6 / (150 x 2000)      = 6 per second,
    steam per boiler = water x c_in / c_out                                           = 6 x 2000 / 200            = 60 per second,
    engines per boiler = floor(steam per boiler / steam per engine)                   = 60 / 30                   = 2,
    boilers per pump = pump output per second / water per boiler                       = 1200 / 6                  = 200.

    Every number on the right is read from the dump (fluid heat capacities and temperatures, boiler power and target temperature, the engine's fluid usage,
    the pump's pumping speed); the right-hand values are what the current dump gives.  The cap that the planners apply on top of 200 is not from the
    dump (see ``FluidParams.pipe_throughput_cap``)."""
    bp = gd.boiler_protos[boiler]
    f_in, f_out = data.boiler_fluids(boiler)
    c_in, t_in = data.fluid_heat(f_in)
    c_out, _ = data.fluid_heat(f_out)
    water_s = bp["energy_consumption_w"] / ((float(bp["target_temperature"]) - t_in) * c_in)
    steam_s = water_s * c_in / c_out
    return {"water_per_s": water_s, "steam_per_s": steam_s, "engines_per_boiler": max(1, int(steam_s / (gd.generator_protos[engine]["fluid_usage_per_tick"] * 60.0) + 1e-9)),
            "boilers_per_pump": max(1, int(float(gd.machines[pump].extra["pumping_speed_per_s"]) / water_s + 1e-9)), "water": f_in, "steam": f_out}


def boilers_per_pump_default(data: FluidProtos, gd, pump: str, boiler: str, engine: str | None = None) -> int:
    """Boilers one pump feeds by the dump alone (200, see :func:`boiler_rates`)."""
    return boiler_rates(data, gd, pump, boiler, engine or _only(gd, "generator", None))["boilers_per_pump"]


def boilers_per_pump_limit(data: FluidProtos, gd, pump: str, boiler: str, engine: str, params: FluidParams) -> int:
    """The limit the planners hold a block to: ``params.boilers_per_pump`` if given, else the dump's number capped by ``params.pipe_throughput_cap``
    (**[designed]**, 20: only because pipe throughput over distance is not modelled)."""
    if params.boilers_per_pump is not None:
        return params.boilers_per_pump
    derived = boiler_rates(data, gd, pump, boiler, engine)["boilers_per_pump"]
    return min(derived, params.pipe_throughput_cap) if params.pipe_throughput_cap is not None else derived


def _power_template(data: FluidProtos, boiler: str, engine: str, counts: list, fuel_inserter: str | None, fuel_chest: str, d: int) -> dict:
    """The boiler row in the template frame (north: engines on top, boilers below, fuel inserters and chests under them), rotated ``d`` quarter turns:
    ``items`` (anchored in the block's rotated frame), ``W``, ``H`` (rotated frame size) and ``ends`` (tile and heading back into the block of each open
    water port outside the block)."""
    bw, bh = data.size(boiler)
    ew, eh = data.size(engine)
    if bw != ew:
        raise FluidError("layout", f"{boiler} is {bw} wide and {engine} {ew}: the stacked template needs equal widths")
    bports, eports = data.ports(boiler, 0), data.ports(engine, 0)
    steam = [p for p in bports if p.group == "output"]
    if len(steam) != 1 or steam[0].side != 0 or steam[0].cell != (bw // 2, 0):
        raise FluidError("layout", f"the steam port of {boiler} is not top-centre facing north: the template does not fit")
    if sorted((p.side, p.cell) for p in eports) != sorted([(0, (ew // 2, 0)), (2, (ew // 2, eh - 1))]):
        raise FluidError("layout", f"the ports of {engine} are not at the two ends of its length: the template does not fit")
    n, emax = len(counts), max(counts)
    ytop = eh * emax
    W = bw * n
    H = ytop + bh + (2 if fuel_inserter else 0)
    items = []
    for i, e in enumerate(counts):
        x0 = bw * i
        items.append(Placed(boiler, x0, ytop, 0, tag="boiler"))
        for j in range(e):
            items.append(Placed(engine, x0, ytop - eh * (j + 1), 0, tag="engine"))
        if fuel_inserter:
            items.append(Placed(fuel_inserter, x0 + bw // 2, ytop + bh, 2, tag="fuel"))   # faces south: picks from the chest below, drops north
            items.append(Placed(fuel_chest, x0 + bw // 2, ytop + bh + 1, 0, tag="fuel"))
    ends = []
    for p in (q for q in bports if q.group == "pass"):
        for i in sorted({0, n - 1}):
            tx, ty = bw * i + p.cell[0] + DIRV[p.side][0], ytop + p.cell[1] + DIRV[p.side][1]
            if not (0 <= tx < W and 0 <= ty < H):
                ends.append(((tx, ty), _opp(p.side)))
    out = []
    for it in items:
        w, h = data.size(it.entity)
        x, y, _, _ = rot_rect(it.x, it.y, w, h, W, H, d)
        out.append(Placed(it.entity, x, y, (it.direction + d) % 4, None, None, it.tag))
    ends_r = [((rot_rect(t[0], t[1], 1, 1, W, H, d)[0], rot_rect(t[0], t[1], 1, 1, W, H, d)[1]), (to + d) % 4) for t, to in ends]
    Wd, Hd = rot_dims(W, H, d)
    return {"items": out, "W": Wd, "H": Hd, "ends": ends_r}


def plan_power(grid: WorldGrid, data: FluidProtos, gd, *, demand_w: float | None = None, engines: int | None = None, near: Tile | None = None,
               costs: CostModel | None = None, stock=None, banned=(), params: FluidParams | None = None, fluid_ids: dict | None = None) -> FluidPlan:
    """An offshore pump on a shore, a boiler row with its steam engines and the water run between them.

    Size: ``engines`` (or ``ceil(demand_w / engine power)``) steam engines, ``engines_per_boiler`` per boiler from the dump's formula (:func:`boiler_rates`:
    water = power / ((target - water temperature) x c_water), steam = water x c_water / c_steam, engines = steam / engine usage; 2 in the dump), steam
    by direct adjacency (the boiler's steam port faces the engine's end port: no steam pipe).  More boilers than the limit
    (``params.boilers_per_pump``, else the dump's 200 per pump capped at ``params.pipe_throughput_cap`` = 20, a **[designed]** cap for the pipe throughput that is
    not modelled) is refused (``capacity``): ask for several smaller plans, each with its own pump (:func:`blocks_for_demand`).  Fuel: one inserter and one chest
    per boiler (``params.fuel``; the inserter is checked against the measured rate), power poles are not planned.  The open ports of the block (the far water
    port, the top end of each top engine) are banned for pipes and a candidate whose open port faces an existing pipe is skipped.  ``near``: where the block is
    wanted (default the grid centre); the pump candidates and the block position are ranked by the run length and, lightly, by the distance to it.
    Raises ``FluidError``."""
    params = _with_budget(params or FluidParams())
    costs = costs or CostModel.from_gamedata(gd)
    mover = Mover.pipe(gd)
    pump_e, boiler_e, engine_e = _only(gd, "offshore-pump", params.pump), _only(gd, "boiler", params.boiler, ("heat",)), _only(gd, "generator", params.engine)
    rates = boiler_rates(data, gd, pump_e, boiler_e, engine_e)
    eng_w, boil_w = gd.machines[engine_e].energy_w, gd.machines[boiler_e].energy_w
    k = rates["engines_per_boiler"]
    water, steam = rates["water"], rates["steam"]
    if data.water_fluid() != water:
        raise FluidError("layout", f"the pump delivers {data.water_fluid()} but {boiler_e} takes {water}")
    if engines is None:
        if demand_w is None:
            raise ValueError("give demand_w or engines")
        engines = max(1, math.ceil(demand_w / eng_w - 1e-9))
    nboil = math.ceil(engines / k)
    limit = boilers_per_pump_limit(data, gd, pump_e, boiler_e, engine_e, params)
    if nboil > limit:
        raise FluidError("capacity", f"{engines} engines need {nboil} boilers, more than the {limit} that one pump is held to (the dump allows {rates['boilers_per_pump']}; "
                                     f"the cap is [designed] for unmodelled pipe throughput); plan {math.ceil(nboil / limit)} blocks with blocks_for_demand")
    counts = [min(k, engines - k * i) for i in range(nboil)]
    warnings = [f"[designed] one pump is held to {limit} boilers (the dump gives {rates['boilers_per_pump']}); pipe throughput over the run is not modelled (not settled)",
                "power poles are not planned: the engines (tags 'engine') need a pole in range to deliver"]
    if params.fuel:
        fj = gd.items[params.fuel].fuel_value_j
        need = boil_w / fj if fj else float("inf")
        rate = MEASURED_ITEMS_PER_S.get(params.fuel_inserter)
        if rate is None:
            warnings.append(f"no measured rate for {params.fuel_inserter}: one fuel inserter per boiler is not checked")
        elif need > rate:
            raise FluidError("capacity", f"a boiler burns {need:.3f} {params.fuel}/s, more than one {params.fuel_inserter} moves ({rate}/s)")
        warnings.append(f"fuel: a chest and a {params.fuel_inserter} per boiler; the chest must be filled with {params.fuel} (hauling is the executor's)")
    ids = _ids_for(grid, [water, steam], fluid_ids)
    tems = {d: _power_template(data, boiler_e, engine_e, counts, params.fuel_inserter if params.fuel else None, params.fuel_chest, d) for d in range(4)}
    blocked = _footprint_blocked(grid, costs, params, banned)
    origins = {d: _free_origins(blocked, tems[d]["W"], tems[d]["H"]) for d in range(4)}
    sites = pump_sites(grid, data, pump_e, banned)
    if not sites:
        raise FluidError("no_pump_site", "no tile satisfies the offshore pump's placement rules (water ahead, land under it)")
    if not any(len(origins[d][0]) for d in range(4)):
        raise FluidError("no_site", f"no free rectangle for the boiler block ({tems[0]['W']}x{tems[0]['H']} tiles)")
    nx, ny = near if near is not None else (grid.W // 2, grid.H // 2)
    sites.sort(key=lambda s: (abs(s[0] - nx) + abs(s[1] - ny), s[1], s[0], s[2]))
    pipe_here = (grid.own == int(Own.PIPE)) | (grid.own == int(Own.PIPE_UG)) | (grid.own_fluid != 0)
    items, skipped_open = [], 0
    tried = 0
    for (px, py, pd) in sites:
        if tried >= params.pump_candidates:
            break
        pport = [q for q in data.ports(pump_e, pd)][0]
        pend = _port_end(Placed(pump_e, px, py, pd), pport)
        tx, ty = pend.tile
        if not grid.in_bounds(tx, ty) or blocked[ty, tx]:
            continue
        tried += 1
        cands = []
        for d in range(4):
            xs, ys = origins[d]
            if not len(xs):
                continue
            Wd, Hd = tems[d]["W"], tems[d]["H"]
            inside = ((px >= xs) & (px < xs + Wd) & (py >= ys) & (py < ys + Hd)) | ((tx >= xs) & (tx < xs + Wd) & (ty >= ys) & (ty < ys + Hd))
            for e, (rel, toward) in enumerate(tems[d]["ends"]):
                ex, ey = xs + rel[0], ys + rel[1]
                inb = (ex >= 0) & (ex < grid.W) & (ey >= 0) & (ey < grid.H)
                ok = inb & ~inside
                ok[inb] &= ~blocked[ey[inb], ex[inb]]
                dist = np.abs(ex - tx) + np.abs(ey - ty) + params.near_weight * (np.abs(xs + Wd / 2 - nx) + np.abs(ys + Hd / 2 - ny))
                idx = np.nonzero(ok)[0]
                idx = idx[np.lexsort((xs[idx], ys[idx], dist[idx]))][:params.block_candidates * 4]
                cands += [(float(dist[i]), d, e, int(xs[i]), int(ys[i])) for i in idx]
        cands.sort()
        usable = 0
        for (score, d, e, ox, oy) in cands:
            if usable >= params.block_candidates:
                break
            tem = tems[d]
            block = [Placed(it.entity, it.x + ox, it.y + oy, it.direction, None, None, it.tag) for it in tem["items"]]
            pump = Placed(pump_e, px, py, pd, None, None, "pump")
            machines = [pump] + block
            tiles = [t for pl in machines for t in data.tiles(pl.entity, pl.direction, pl.x, pl.y)]
            tileset = set(tiles)
            rel, toward = tem["ends"][e]
            inlet = (ox + rel[0], oy + rel[1])
            # the ports that stay open (the far water port, the top end of each top engine): nothing foreign may face them, and the run may not use them
            open_tiles = sorted({(pl.x + pt.cell[0] + DIRV[pt.side][0], pl.y + pt.cell[1] + DIRV[pt.side][1]) for pl in block for pt in data.ports(pl.entity, pl.direction)} - tileset - {inlet})
            if any(grid.in_bounds(*o) and pipe_here[o[1], o[0]] for o in open_tiles):
                skipped_open += 1
                continue
            usable += 1
            clr = _clearings(grid, costs, tiles)
            items.append({"score": score, "d": d, "e": e, "ox": ox, "oy": oy, "px": px, "py": py, "pd": pd, "pump": pump, "block": block, "machines": machines, "clr": clr,
                          "pend": pend, "inlet": inlet, "toward": toward, "open": open_tiles, "rect": (ox, oy, ox + tem["W"], oy + tem["H"]),
                          "base": sum(_price(costs, p.entity) for p in machines) + sum((costs.clearing(c.proto) or (0, 0))[1] for c in clr)})
    ppt = _lb_per_tile(costs, mover)

    def run(it, p2):
        g = _stamp_entities(grid, data, it["machines"], ids, it["clr"])
        return _connect(g, it["pend"], FluidEnd(it["inlet"], it["toward"]), ids[water], mover, costs, stock, set(banned) | set(it["open"]), p2, "water run")
    res, errs, cut = _fair(params, items, run, cost_of=lambda it, r: it["base"] + r.cost, lb_of=lambda it: it["base"] + ppt * max(0, _dist(it["pend"].tile, it["inlet"]) - 1))
    best, best_key = None, None
    for i in sorted(res):
        it, route = items[i], res[i]
        key = (route.cost + it["base"], it["score"], it["d"], it["e"], it["ox"], it["oy"], it["px"], it["py"])
        if best_key is None or key < best_key:
            best_key = key
            best = ([it["pump"]] + _run_placed(route, "run") + it["block"], it["clr"], route, it["rect"], (it["px"], it["py"], it["pd"]), it["d"], it["ox"], it["oy"], it["open"])
    if best is None:
        first_err = cut[min(cut)] if cut else (errs[min(errs)] if errs else None)
        if first_err is not None:
            raise FluidError(first_err.code, f"no pump and boiler block could be connected: {first_err.reason}", first_err.needs)
        if skipped_open:
            raise FluidError("no_site", f"every free boiler block faces an existing pipe with an open port ({skipped_open} candidates skipped)")
        raise FluidError("no_site", "no pump site has a free boiler block within reach")
    placements, clr, route, rect, (px, py, pd), d, ox, oy, open_tiles = best
    info = {"boilers": nboil, "engines": engines, "engines_per_boiler": k, "power_w": engines * eng_w, "pumps": 1, "boilers_per_pump": limit,
            "boilers_per_pump_dump": rates["boilers_per_pump"], "water_per_boiler_s": rates["water_per_s"], "steam_per_boiler_s": rates["steam_per_s"],
            "fuel": params.fuel, "run_tiles": _run_tiles(route), "demand_w": demand_w, "direction": d, "open_ports": open_tiles,
            "engine_anchors": [(p.x, p.y) for p in placements if p.tag == "engine"]}
    return _finish("power", grid, data, gd, placements, list(clr) + list(route.clearings), [route], costs, ids,
                   [rect, (px, py, px + 1, py + 1)] + [(o[0], o[1], o[0] + 1, o[1] + 1) for o in open_tiles], warnings, info, stock, banned,
                   limit=limit, route_fluids=[water])


def blocks_for_demand(data: FluidProtos, gd, demand_w: float, params: FluidParams | None = None) -> list:
    """Engines per block when the demand needs more boilers than one pump is held to: ``[n_engines, ...]``, each fit for :func:`plan_power`."""
    params = _with_budget(params or FluidParams())
    pump_e, boiler_e, engine_e = _only(gd, "offshore-pump", params.pump), _only(gd, "boiler", params.boiler, ("heat",)), _only(gd, "generator", params.engine)
    eng_w = gd.machines[engine_e].energy_w
    k = boiler_rates(data, gd, pump_e, boiler_e, engine_e)["engines_per_boiler"]
    limit = boilers_per_pump_limit(data, gd, pump_e, boiler_e, engine_e, params)
    engines = max(1, math.ceil(demand_w / eng_w - 1e-9))
    per = k * limit
    out = [per] * (engines // per)
    if engines % per:
        out.append(engines % per)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ fluid machines
def _dist(a: Tile, b: Tile) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _end_supported(grid: WorldGrid, end: FluidEnd, fid: int) -> bool:
    """Something of network ``fid`` (a pipe, a port cell) lies beside the end tile, on the ``toward`` side if given."""
    sides = [end.toward] if end.toward is not None else range(4)
    for s in sides:
        x, y = end.tile[0] + DIRV[s][0], end.tile[1] + DIRV[s][1]
        if grid.in_bounds(x, y) and int(grid.own_fluid[y, x]) == fid:
            return True
    return False


def _route_machine(grid, data, gd, machine: Placed, feeds: dict, sinks: dict, ids: dict, mover, costs, stock, banned, params, label: str) -> tuple:
    """Stamp ``machine`` on ``grid`` and run one pipe from the stub tile of every USED port to its end (``feeds`` by fluid for inputs, ``sinks`` for
    outputs).  The stubs of the ports not yet routed are on the grid while a run is searched (so no run passes beside another fluid's stub), the ports
    the recipe does not use are banned.  Several orders are tried when one fails.  Returns ``(routed [(port, route)], grid with everything)``."""
    ports = data.ports(machine.entity, machine.direction, machine.recipe)
    used = [p for p in ports if p.fluid]
    ban = {(int(x), int(y)) for x, y in banned} | {_port_end(machine, p).tile for p in ports if not p.fluid}
    for p in (q for q in ports if not q.fluid):
        x, y = _port_end(machine, p).tile
        if grid.in_bounds(x, y) and (int(grid.own[y, x]) in (int(Own.PIPE), int(Own.PIPE_UG)) or int(grid.own_fluid[y, x]) != 0):
            raise FluidError("blocked", f"an existing pipe stands in front of a port of {machine.entity} that {machine.recipe} does not use ({(x, y)}): it would join it")
    starts, ends = [], []
    for p in used:
        s = _port_end(machine, p)
        if not grid.in_bounds(*s.tile):
            raise FluidError("blocked", f"the {p.fluid} port of {machine.entity} opens onto {s.tile}, outside the grid")
        table = feeds if p.group == "input" else sinks
        if p.fluid not in table:
            raise FluidError("missing_endpoint", f"{machine.entity} with {machine.recipe} {'needs' if p.group == 'input' else 'makes'} {p.fluid} "
                                                 f"but no {'feed' if p.group == 'input' else 'sink'} end was given (it would block)")
        if not _end_supported(grid, table[p.fluid], ids[p.fluid]):
            raise FluidError("missing_endpoint", f"nothing of {p.fluid} (network {ids[p.fluid]}) lies beside the end tile {table[p.fluid].tile} that was given for it: "
                                                 f"the run would end beside nothing")
        starts.append(s)
        ends.append(table[p.fluid])
    for i in range(len(used)):
        for j in range(i + 1, len(used)):
            if used[i].fluid != used[j].fluid and _dist(starts[i].tile, starts[j].tile) <= 1:
                raise FluidError("conflict", f"the {used[i].fluid} and {used[j].fluid} ports of {machine.entity} open onto adjacent tiles: they would join")
    base = _stamp_entities(grid, data, [machine], ids)
    n = len(used)
    if n == 0:
        return [], base
    order0 = sorted(range(n), key=lambda i: (_dist(starts[i].tile, ends[i].tile), i))
    orders = []
    for o in [order0, order0[::-1]] + [order0[i:] + order0[:i] for i in range(1, n)]:
        if o not in orders:
            orders.append(o)
    def attempt(order, p2):
        routed = []
        for pos, i in enumerate(order):
            g = base
            for j in order[pos + 1:]:
                g = _stamp_pipe(g, starts[j].tile, ids[used[j].fluid])
            for (j, r) in routed:
                g = g.with_route(r, fluid=ids[used[j].fluid])
            routed.append((i, _connect(g, starts[i], ends[i], ids[used[i].fluid], mover, costs, stock, ban, p2, f"{label}: {used[i].fluid} run")))
        return routed
    res, errs, cut = _fair(params, orders[:6], attempt, first=True)
    if res:
        routed = res[min(res)]
        final = base
        for (j, r) in routed:
            final = final.with_route(r, fluid=ids[used[j].fluid])
        return [(used[i], r) for i, r in sorted(routed)], final
    err = cut[min(cut)] if cut else errs[min(errs)]
    raise FluidError(err.code, err.reason, err.needs)


def _solid_parts(gd, recipe: str | None) -> dict:
    if not recipe or recipe not in gd.recipes:
        return {}
    r = gd.recipes[recipe]
    return {"solid_ingredients": sorted(n for n in r.ingredients if not gd.items[n].is_fluid) if all(n in gd.items for n in r.ingredients) else [],
            "solid_products": sorted(n for n in r.products if not gd.items[n].is_fluid) if all(n in gd.items for n in r.products) else []}


def find_machine_sites(grid: WorldGrid, data: FluidProtos, gd, entity: str, recipe: str | None, near: Tile, *, costs: CostModel | None = None, banned=(),
                       params: FluidParams | None = None, limit: int = 8) -> list:
    """Candidate ``(x, y, direction)`` for a fluid machine: the footprint is placeable and the tile in front of every used port is placeable too,
    nearest to ``near`` first (centre distance; ties by direction, row, column)."""
    params = _with_budget(params or FluidParams())
    costs = costs or CostModel.from_gamedata(gd)
    blocked = _footprint_blocked(grid, costs, params, banned)
    pipe_here = (grid.own == int(Own.PIPE)) | (grid.own == int(Own.PIPE_UG)) | (grid.own_fluid != 0)
    out = []
    for d in range(4):
        w, h = rot_dims(*data.size(entity), d)
        xs, ys = _free_origins(blocked, w, h)
        if not len(xs):
            continue
        ok = np.ones(len(xs), bool)
        for p in (q for q in data.ports(entity, d, recipe) if q.fluid):
            tx, ty = xs + p.cell[0] + DIRV[p.side][0], ys + p.cell[1] + DIRV[p.side][1]
            inb = (tx >= 0) & (tx < grid.W) & (ty >= 0) & (ty < grid.H)
            ok &= inb
            ok[inb] &= ~blocked[ty[inb], tx[inb]]
        for p in (q for q in data.ports(entity, d, recipe) if not q.fluid):      # a pipe in front of a port the recipe does not use would join it
            tx, ty = xs + p.cell[0] + DIRV[p.side][0], ys + p.cell[1] + DIRV[p.side][1]
            inb = (tx >= 0) & (tx < grid.W) & (ty >= 0) & (ty < grid.H)
            ok[inb] &= ~pipe_here[ty[inb], tx[inb]]
        for i in np.nonzero(ok)[0]:
            out.append((abs(xs[i] + w / 2 - near[0]) + abs(ys[i] + h / 2 - near[1]), d, int(ys[i]), int(xs[i])))
    out.sort()
    return [(x, y, d) for _, d, y, x in out[:limit]]


def plan_fluid_machine(grid: WorldGrid, data: FluidProtos, gd, entity: str, recipe: str, site: tuple, *, feeds: dict | None = None, sinks: dict | None = None,
                       costs: CostModel | None = None, stock=None, banned=(), params: FluidParams | None = None, fluid_ids: dict | None = None) -> FluidPlan:
    """A refinery or chemical plant at ``site = (x, y, direction)`` (top-left tile of the rotated footprint) with ``recipe``.  Every port the recipe uses gets
    a stub tile in front of it and a pipe run to ``feeds[fluid]`` (inputs) or ``sinks[fluid]`` (outputs), each a :class:`FluidEnd` (the run's last
    pipe stands on that tile, the thing it joins lies ``toward`` from it; for an existing network use a free tile beside one of its pipes).  A used port
    with no end is refused (``missing_endpoint``: the machine would block); the ports the recipe does not use are banned for pipes.  Fluid ports and
    their sides come from the prototype; the recipe's fluids go to the boxes in order, or by ``fluidbox_index``.  Solid ingredients and products are
    listed in ``info`` for the cell solver of slice J (inserters are not planned here)."""
    params = _with_budget(params or FluidParams())
    costs = costs or CostModel.from_gamedata(gd)
    mover = Mover.pipe(gd)
    x, y, d = int(site[0]), int(site[1]), int(site[2])
    machine = Placed(entity, x, y, d, recipe, None, "machine")
    ports = data.ports(entity, d, recipe)
    ids = _ids_for(grid, {p.fluid for p in ports if p.fluid}, fluid_ids)
    blocked = _footprint_blocked(grid, costs, params, banned)
    tiles = data.tiles(entity, d, x, y)
    bad = [t for t in tiles if not grid.in_bounds(*t) or blocked[t[1], t[0]]]
    if bad:
        raise FluidError("blocked", f"{entity} at {(x, y)} facing {d} does not fit: tile {bad[0]} is not placeable")
    clr = _clearings(grid, costs, tiles)
    g0 = _stamp_entities(grid, data, [], ids, clr)
    routed, _ = _route_machine(g0, data, gd, machine, feeds or {}, sinks or {}, ids, mover, costs, stock, banned, params, f"{entity}/{recipe}")
    placements = [machine]
    for port, r in routed:
        placements += _run_placed(r, "run")
    w, h = rot_dims(*data.size(entity), d)
    stubs = [_port_end(machine, p).tile for p, _ in routed]
    info = {"fluid_ports": [(p.fluid, p.group, _port_end(machine, p).tile) for p, _ in routed],
            "unused_ports": [_port_end(machine, p).tile for p in ports if not p.fluid], "footprint": (x, y, x + w, y + h), **_solid_parts(gd, recipe)}
    warnings = ["[unverified] a pipe at a port the recipe does not use is refused here; the game may accept it",
                "solid ingredients and products need the inserter cell of slice J; keep it clear of the stub tiles in info['fluid_ports']"]
    return _finish("machine", grid, data, gd, placements, list(clr) + [c for _, r in routed for c in r.clearings], [r for _, r in routed], costs, ids,
                   [(x, y, x + w, y + h)] + [(t[0], t[1], t[0] + 1, t[1] + 1) for t in stubs], warnings, info, stock, banned,
                   route_fluids=[p.fluid for p, _ in routed])


# ------------------------------------------------------------------------------------------------------------------------------ pumpjacks and oil
def _pumpjack_entity(gd, data: FluidProtos, given: str | None) -> str:
    """A mining drill with a fluid output box (the dump's pumpjack)."""
    if given:
        return given
    names = sorted(n for n, m in gd.machines.items() if m.proto_type == "mining-drill" and data.type_of(n) == "mining-drill" and data.boxes(n))
    if not names:
        raise FluidError("layout", "no mining drill with a fluid box (pumpjack) in the data")
    return names[0]


def pumpjack_rate(gd, pumpjack: str, yield_fraction: float = 1.0) -> float:
    """Fluid per second of one pumpjack on a well of ``yield_fraction`` (1.0 = the resource's normal amount): mining speed x fraction x the
    resource's amount per cycle / its mining time, all from the dump; the resource is the first one in the categories the pumpjack mines."""
    cats = set(gd.machines[pumpjack].resource_categories)
    res = sorted((n, r) for n, r in gd.resources.items() if r.category in cats)
    if not res:
        raise FluidError("layout", f"{pumpjack} mines no resource in the data")
    r = res[0][1]
    return gd.machines[pumpjack].mining_speed * yield_fraction * sum(r.products.values()) / r.mining_time


def _select_pumpjacks(grid, data, gd, wells, anchor: Tile, pj: str, blocked: np.ndarray, count: int | None, need: float | None) -> list:
    """Wells nearest to ``anchor`` first; on each a pumpjack in the direction whose output tile is nearest to the anchor.  Stops at ``count`` pumpjacks or
    when the rate reaches ``need``.  Returns ``[(Placed, FluidEnd, rate)]``."""
    wl = sorted(((int(w[0]), int(w[1]), float(w[2]) if len(w) > 2 else 1.0) for w in wells), key=lambda w: (_dist((w[0], w[1]), anchor), w[0], w[1]))
    used: set = set()
    out, total = [], 0.0
    for wx, wy, yf in wl:
        if count is not None and len(out) >= count:
            break
        if count is None and need is not None and out and total >= need - 1e-9:
            break
        best = None
        for d in range(4):
            w2, h2 = rot_dims(*data.size(pj), d)
            x, y = wx - w2 // 2, wy - h2 // 2
            tiles = data.tiles(pj, d, x, y)
            if any((not grid.in_bounds(*t)) or (blocked[t[1], t[0]] and t != (wx, wy)) or t in used for t in tiles):
                continue
            end = _port_end(Placed(pj, x, y, d), data.ports(pj, d)[0])
            if not grid.in_bounds(*end.tile) or blocked[end.tile[1], end.tile[0]] or end.tile in used or end.tile in tiles:
                continue
            key = (_dist(end.tile, anchor), d)
            if best is None or key < best[0]:
                best = (key, Placed(pj, x, y, d, None, None, "pumpjack"), end, tiles)
        if best is not None:
            out.append((best[1], best[2], pumpjack_rate(gd, pj, yf)))
            used |= set(best[3]) | {best[2].tile}
            total += out[-1][2]
    return out


def _join(g, start: FluidEnd, trunk: list, fid: int, mover, costs, stock, banned, params, label: str) -> Route:
    """A run from ``start`` to the nearest tile beside a plain pipe of the trunk (a pipe joins every neighbour of its fluid)."""
    cands = set()
    for (x, y) in trunk:
        for dx, dy in DIRV:
            t = (x + dx, y + dy)
            if g.in_bounds(*t) and int(g.own[t[1], t[0]]) == int(Own.NONE):
                cands.add(t)
    ts = sorted(cands, key=lambda t: (_dist(t, start.tile), t))[:6]
    ppt = _lb_per_tile(costs, mover)
    res, errs, cut = _fair(params, ts, lambda t, p2: _connect(g, start, FluidEnd(t, None), fid, mover, costs, stock, banned, p2, label),
                           cost_of=lambda t, r: r.cost, lb_of=lambda t: ppt * max(0, _dist(start.tile, t) - 1))
    best = None
    for i in sorted(res):
        if best is None or res[i].cost < best.cost:
            best = res[i]
    if best is None:
        err = cut[min(cut)] if cut else (errs[min(errs)] if errs else None)
        if err is None:
            raise FluidError("no_path", f"{label}: no free tile beside the trunk")
        raise err if isinstance(err, FluidError) else FluidError(err.code, f"{label}: {err.reason}", err.needs)
    return best


def plan_pumpjacks(grid: WorldGrid, data: FluidProtos, gd, wells, dst: FluidEnd, *, count: int | None = None, crude_per_s: float | None = None,
                   costs: CostModel | None = None, stock=None, banned=(), params: FluidParams | None = None, fluid_ids: dict | None = None,
                   pumpjack: str | None = None) -> FluidPlan:
    """Pumpjacks on the wells nearest to ``dst`` and the pipe run from the first to ``dst``; each further pumpjack runs to the nearest tile beside the
    existing trunk.  ``wells``: ``[(x, y)]`` or ``[(x, y, yield_fraction)]`` (grid tiles of the crude-oil resource entities).  Number: ``count``, else
    enough for ``crude_per_s``, else one.  A shortfall of wells is a warning, no wells that fit is ``no_site``.  Electric poles for the pumpjacks are
    not planned."""
    params = _with_budget(params or FluidParams())
    costs = costs or CostModel.from_gamedata(gd)
    mover = Mover.pipe(gd)
    pj = _pumpjack_entity(gd, data, pumpjack)
    crude = data.well_fluid(pj)
    ids = _ids_for(grid, [crude], fluid_ids)
    if not _end_supported(grid, dst, ids[crude]):
        raise FluidError("missing_endpoint", f"nothing of {crude} (network {ids[crude]}) lies beside the destination tile {dst.tile}: the run would end beside nothing")
    blocked = _footprint_blocked(grid, costs, params, banned)
    sel = _select_pumpjacks(grid, data, gd, wells, dst.tile, pj, blocked, count if count is not None else (None if crude_per_s else 1), crude_per_s)
    if not sel:
        raise FluidError("no_site", "no well can take a pumpjack (every direction is blocked)")
    pjs = [s[0] for s in sel]
    tiles = [t for p in pjs for t in data.tiles(p.entity, p.direction, p.x, p.y)]
    clr = _clearings(grid, costs, tiles)
    g = _stamp_entities(grid, data, pjs, ids, clr)
    routes = [_connect(g, sel[0][1], dst, ids[crude], mover, costs, stock, banned, params, "pumpjack run")]
    g = g.with_route(routes[0], fluid=ids[crude])
    for (p, end, _) in sel[1:]:
        trunk = [(q.x, q.y) for r in routes for q in r.pieces if q.role is None]
        r = _join(g, end, trunk, ids[crude], mover, costs, stock, banned, params, "pumpjack join")
        routes.append(r)
        g = g.with_route(r, fluid=ids[crude])
    placements = list(pjs)
    for r in routes:
        placements += _run_placed(r, "run")
    total = sum(s[2] for s in sel)
    warnings = ["pumpjacks are electric: poles are not planned"]
    if crude_per_s and total < crude_per_s - 1e-9:
        warnings.append(f"the wells given supply {total:.2f}/s, less than the {crude_per_s:.2f}/s asked for")
    info = {"pumpjacks": len(sel), "rate_per_s": total, "fluid": crude, "wells": [(p.x + rot_dims(*data.size(pj), p.direction)[0] // 2,
                                                                                p.y + rot_dims(*data.size(pj), p.direction)[1] // 2) for p in pjs]}
    reserved = [(p.x, p.y, p.x + rot_dims(*data.size(pj), p.direction)[0], p.y + rot_dims(*data.size(pj), p.direction)[1]) for p in pjs]
    return _finish("pumpjacks", grid, data, gd, placements, list(clr) + [c for r in routes for c in r.clearings], routes, costs, ids, reserved, warnings, info,
                   stock, banned, wells=[(w[0], w[1]) for w in wells], route_fluids=[crude] * len(routes))


def _oil_field_at(grid, data, gd, wells, entity, recipe, site, feeds, sinks, count, costs, stock, banned, params, fluid_ids, pumpjack) -> FluidPlan:
    mover = Mover.pipe(gd)
    pj = _pumpjack_entity(gd, data, pumpjack)
    crude = data.well_fluid(pj)
    x, y, d = site
    machine = Placed(entity, x, y, d, recipe, None, "machine")
    ports = data.ports(entity, d, recipe)
    ids = _ids_for(grid, {p.fluid for p in ports if p.fluid} | {crude}, fluid_ids)
    cp = [p for p in ports if p.fluid == crude and p.group == "input"]
    if not cp:
        raise FluidError("recipe", f"{recipe} does not take {crude} in {entity}")
    anchor = _port_end(machine, cp[0]).tile
    ban_all = {(int(bx), int(by)) for bx, by in banned} | {_port_end(machine, p).tile for p in ports if not p.fluid}
    blocked = _footprint_blocked(grid, costs, params, banned)
    mt = data.tiles(entity, d, x, y)
    bad = [t for t in mt if not grid.in_bounds(*t) or blocked[t[1], t[0]]]
    if bad:
        raise FluidError("blocked", f"{entity} at {(x, y)} facing {d} does not fit: tile {bad[0]} is not placeable")
    rec = gd.recipes[recipe]
    need = rec.ingredients.get(crude, 0.0) / (rec.time / gd.machines[entity].crafting_speed)
    gm = _stamp_entities(grid, data, [machine], ids)
    sel = _select_pumpjacks(gm, data, gd, wells, anchor, pj, _footprint_blocked(gm, costs, params, banned), count, need)
    if not sel:
        raise FluidError("no_site", "no well can take a pumpjack next to the machine")
    pjs = [s[0] for s in sel]
    tiles = mt + [t for p in pjs for t in data.tiles(p.entity, p.direction, p.x, p.y)]
    clr = _clearings(grid, costs, tiles)
    gA = _stamp_entities(grid, data, pjs, ids, clr)
    feeds2 = dict(feeds or {})
    feeds2[crude] = sel[0][1]
    routed, final = _route_machine(gA, data, gd, machine, feeds2, sinks or {}, ids, mover, costs, stock, banned, params, f"{entity}/{recipe}")
    routes = [r for _, r in routed]
    joins = []
    for (p, end, _) in sel[1:]:
        trunk = [(q.x, q.y) for (pt, r) in routed if pt.fluid == crude for q in r.pieces if q.role is None] + [(q.x, q.y) for r in joins for q in r.pieces if q.role is None]
        r = _join(final, end, trunk, ids[crude], mover, costs, stock, ban_all, params, "pumpjack join")
        joins.append(r)
        final = final.with_route(r, fluid=ids[crude])
    placements = [machine] + pjs
    for r in routes + joins:
        placements += _run_placed(r, "run")
    total = sum(s[2] for s in sel)
    warnings = ["pumpjacks and the machine are electric: poles are not planned",
                "solid ingredients and products need the inserter cell of slice J; keep it clear of the stub tiles in info['fluid_ports']",
                "oil balancing is out of scope: one machine, pumpjacks sized to its crude need at crafting speed 1 per module-free machine"]
    if total < need - 1e-9:
        warnings.append(f"the wells given supply {total:.2f}/s of the {need:.2f}/s {crude} the machine can use")
    w, h = rot_dims(*data.size(entity), d)
    info = {"pumpjacks": len(sel), "crude_supply_per_s": total, "crude_need_per_s": need, "fluid_ports": [(p.fluid, p.group, _port_end(machine, p).tile) for p, _ in routed],
            "unused_ports": [_port_end(machine, p).tile for p in ports if not p.fluid], "footprint": (x, y, x + w, y + h), **_solid_parts(gd, recipe)}
    reserved = [(x, y, x + w, y + h)] + [(p.x, p.y, p.x + rot_dims(*data.size(pj), p.direction)[0], p.y + rot_dims(*data.size(pj), p.direction)[1]) for p in pjs]
    pjw = [(p.x + rot_dims(*data.size(pj), p.direction)[0] // 2, p.y + rot_dims(*data.size(pj), p.direction)[1] // 2) for p in pjs]
    info["wells"] = pjw
    return _finish("oil-field", grid, data, gd, placements, list(clr) + [c for r in routes + joins for c in r.clearings], routes + joins, costs, ids, reserved,
                   warnings, info, stock, banned, wells=pjw, route_fluids=[p.fluid for p, _ in routed] + [crude] * len(joins))


def plan_oil_field(grid: WorldGrid, data: FluidProtos, gd, wells, entity: str, recipe: str, site: tuple | None = None, *, feeds: dict | None = None,
                   sinks: dict | None = None, count: int | None = None, near: Tile | None = None, costs: CostModel | None = None, stock=None, banned=(),
                   params: FluidParams | None = None, fluid_ids: dict | None = None, pumpjack: str | None = None) -> FluidPlan:
    """Pumpjacks on crude-oil wells, a refinery (or chemical plant that takes crude) at ``site`` (or the first of :func:`find_machine_sites` that works),
    the crude run from the pumpjacks to the machine's crude port, and a run for every other port.  Other input fluids (water for advanced oil processing)
    come from ``feeds``, every product fluid goes to ``sinks`` (:class:`FluidEnd`), as in :func:`plan_fluid_machine`."""
    params = _with_budget(params or FluidParams())
    costs = costs or CostModel.from_gamedata(gd)
    if site is not None:
        sites = [site]
    else:
        ws = [(int(w[0]), int(w[1])) for w in wells]
        if not ws:
            raise FluidError("no_site", "no wells given")
        centre = near if near is not None else (sum(w[0] for w in ws) // len(ws), sum(w[1] for w in ws) // len(ws))
        sites = find_machine_sites(grid, data, gd, entity, recipe, centre, costs=costs, banned=banned, params=params, limit=params.site_candidates)
        if not sites:
            raise FluidError("no_site", f"no free site for {entity} with its port tiles")
    same = _same_for(params, Mover.pipe(gd), costs) or part_checker(grid, Mover.pipe(gd), costs)     # 7-R2, 11-R2: the plan's own labelling (charged once, shared with every search): a site whose port cannot reach its feed or sink on the bare ground reads no_path without a search or a share of the budget, at every budget
    crude = data.well_fluid(_pumpjack_entity(gd, data, pumpjack))
    ends = {**{f: e for f, e in (feeds or {}).items() if f != crude}, **{f: e for f, e in (sinks or {}).items()}}     # the crude port is fed by the pumpjacks of the plan, never by a feed given for it (10-R2)
    dead = {}
    for i, st in enumerate(sites):
        m = Placed(entity, st[0], st[1], st[2], recipe, None, "machine")
        for p in data.ports(entity, st[2], recipe):
            e = ends.get(p.fluid) if p.fluid else None
            why = None
            if p.fluid == crude and p.group == "input" and wells and not any(same(_port_end(m, p).tile, (int(w[0]), int(w[1]))) for w in wells):
                why = f"{entity} at {st[:2]}: the {crude} port cannot reach any well (no ground connects them, hops included)"      # 13-R2: a pumpjack stands on its well
            elif e is not None and not same(_port_end(m, p).tile, e.tile):
                why = f"{entity} at {st[:2]}: the {p.fluid} port cannot reach {tuple(e.tile)} (no ground connects them, hops included)"
            if why is None:
                continue
            dead[i] = FluidError("no_path", why)
            try:        # a more specific verdict of the site (10-R3: ``blocked``, ``missing_endpoint``, ``recipe``) comes before the runs; ``stock`` does not (a dead site is dead whatever the stock): ask with no work budget, so no run is searched
                _oil_field_at(grid, data, gd, wells, entity, recipe, st, feeds, sinks, count, costs, stock, banned, replace(params, _budget=[0], _unproven=[]), fluid_ids, pumpjack)
            except FluidError as ex:
                if ex.code not in ("no_path", "search_cap"):
                    dead[i] = ex
            break
    live = [i for i in range(len(sites)) if i not in dead]
    res, errs, cut = {}, dict(dead), {}
    if live:
        r2, e2, c2 = _fair(params, [sites[i] for i in live], lambda st, p2: _oil_field_at(grid, data, gd, wells, entity, recipe, st, feeds, sinks, count, costs, stock, banned, p2, fluid_ids, pumpjack),
                           first=True)
        res.update({live[j]: v for j, v in r2.items()})
        errs.update({live[j]: v for j, v in e2.items()})
        cut = {live[j]: v for j, v in c2.items()}
    first = None
    for i in range(len(sites)):
        if i in res:
            return res[i]
        e = errs.get(i) or cut.get(i)
        first = first or e
        if i in errs and errs[i].code in ("missing_endpoint", "recipe", "stock"):
            break
    capped = cut[min(cut)] if cut else None      # any cut site, also one after the site that ended the scan above (fifth review R4: a first ``stock`` hid it)
    if capped is not None:       # a site that ran out of budget leaves the verdict open, whatever the others said (a cut is no ``no_path``, issue 11)
        raise FluidError("search_cap", f"no site worked and at least one was cut by the work budget (no verdict): {capped.reason}", capped.needs)
    raise FluidError(first.code, f"no site worked, first failure: {first.reason}", first.needs)


plan_power, plan_fluid_machine, plan_pumpjacks, plan_oil_field = _proven(plan_power), _proven(plan_fluid_machine), _proven(plan_pumpjacks), _proven(plan_oil_field)


__all__ = ["FluidError", "FluidProtos", "FluidParams", "FluidPlan", "FluidEnd", "Placed", "Port", "validate_fluid_plan", "plan_power", "blocks_for_demand",
           "plan_pumpjacks", "plan_fluid_machine", "plan_oil_field", "find_machine_sites", "pump_sites", "pumpjack_rate", "boilers_per_pump_default", "boilers_per_pump_limit", "boiler_rates",
           "load_raw", "bill_of", "item_map", "MEASURED_ITEMS_PER_S"]

