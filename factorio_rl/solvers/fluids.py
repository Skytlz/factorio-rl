"""Fluid solvers of the scripted executor (docs/SCRIPTED_EXECUTOR.md section 8.2 slice Q, docs/SOLVER_FLUIDS.md).  Pure Python on a ``WorldGrid``.

Four solvers, each returns a :class:`FluidPlan` (placements, bill of materials, clearings, reserved rectangle) that has already passed the
independent validator :func:`validate_fluid_plan`, or raises :class:`FluidError` (a ``NoRoute``) with a code and a reason:

* :func:`plan_power`: an offshore pump on a shore, a boiler row with its steam engines (steam by direct adjacency, no pipe), a fuel
  inserter and chest per boiler, and the water pipe run from the pump to the boiler row.
* :func:`plan_pumpjacks`: pumpjacks on crude-oil wells and the pipe run to a given end (a refinery port, a network).
* :func:`plan_fluid_machine`: a refinery or chemical plant on a site, its fluid ports resolved from the recipe, one stub and one run per used port.
* :func:`plan_oil_field`: pumpjacks plus a refinery (or chemical plant) with every port routed.

Everything about the game comes from the prototype dump (:class:`FluidProtos`): sizes, fluid boxes, port cells and sides per orientation,
the offshore pump's placement rule, the pipe-to-ground reach, inserter vectors, the recipe to fluid box mapping.  ``GameData`` does not keep
fluid boxes, so :class:`FluidProtos` reads the cached raw dump itself (a temporary measure, see docs/SOLVER_FLUIDS.md section 6).

Conventions.  Headings 0 N, 1 E, 2 S, 3 W (the router's).  A :class:`Placed` is anchored at the top-left tile of its rotated footprint
(``x``, ``y`` in grid tiles); a prototype's direction ``d`` rotates the north-facing prototype clockwise by ``d`` quarter turns.  A pipe-to-ground's
direction is its open side (the router's convention).  Pipes join every adjacent pipe, so the validator builds the connection graph from the
prototypes and treats any merge of two fluids as an error; the planners stamp every fluid port cell on the grid so that the router keeps
foreign fluids apart.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import paths
from .costs import CostModel, Mover
from .grid import DIRV, Own, Terrain, WorldGrid
from .router import Clearing, NoRoute, Piece, Route, _clearings, find_route

Tile = tuple

# Measured inserter throughput (items/s), copied from docs/MICRO.md section 13.1 (slice A, measured in the game).  Slice J keeps the home of these
# numbers (solvers/data/rates.json); this copy is only used to check that one fuel inserter feeds one boiler.  Reconcile when J merges.
MEASURED_ITEMS_PER_S = {"inserter": 0.857, "burner-inserter": 0.790, "long-handed-inserter": 1.250, "fast-inserter": 2.500}


class FluidError(NoRoute):
    """A fluid plan that cannot be made.  ``code``: the router's (``blocked_endpoint``, ``no_path``, ``stock``, ``conflict``) or ``no_site``,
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


def _si(s) -> float:
    """``"1.8MW"`` -> 1.8e6, ``"0.2kJ"`` -> 200.0 (the prefix only; the unit letters are ignored)."""
    if isinstance(s, (int, float)):
        return float(s)
    m = re.match(r"^\s*([0-9.eE+-]+)\s*([kKMGT]?)[JjWw]?\s*$", str(s))
    if not m:
        raise ValueError(f"cannot read {s!r}")
    return float(m.group(1)) * {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}[m.group(2)]


def _dir4(v) -> int:
    """A prototype direction (16-way integer in 2.x, or a name) as a heading 0..3."""
    if isinstance(v, str):
        return {"north": 0, "east": 1, "south": 2, "west": 3}[v]
    if v % 4:
        raise ValueError(f"diagonal fluid connection {v}")
    return (int(v) // 4) % 4


# ------------------------------------------------------------------------------------------------------------------------------ prototypes
_TYPES = ("offshore-pump", "boiler", "generator", "mining-drill", "assembling-machine", "pipe", "pipe-to-ground", "storage-tank", "inserter",
          "container", "furnace", "lab")
_RAW: dict = {}


def load_raw(dump=None) -> dict:
    """The cached raw dump (``data-raw-dump.json``), read once."""
    p = Path(dump) if dump else paths.GAMEDATA_CACHE / "data-raw-dump.json"
    key = str(p)
    if key not in _RAW:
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
    """Fluid-relevant prototypes read from the raw dump (a temporary accessor: ``GameData`` has no fluid boxes)."""

    def __init__(self, raw: dict):
        self.raw = raw
        self._idx: dict = {}
        for t in _TYPES:
            for n, p in raw.get(t, {}).items():
                self._idx.setdefault(n, (t, p))
        self._boxes: dict = {}

    @classmethod
    def load(cls, dump=None) -> "FluidProtos":
        return cls(load_raw(dump))

    def proto(self, entity: str) -> dict:
        if entity not in self._idx:
            raise KeyError(f"no fluid-relevant prototype {entity!r} in the dump")
        return self._idx[entity][1]

    def type_of(self, entity: str) -> str:
        return self._idx[entity][0] if entity in self._idx else ""

    def size(self, entity: str) -> tuple:
        """Tiles (w, h) of the north-facing footprint: the prototype's ``tile_width`` / ``tile_height`` where given, else the collision box rounded up."""
        p = self.proto(entity)
        if "tile_width" in p and "tile_height" in p:
            return int(p["tile_width"]), int(p["tile_height"])
        (x0, y0), (x1, y1) = p["collision_box"][:2]
        return max(1, math.ceil(x1 - x0 - 1e-6)), max(1, math.ceil(y1 - y0 - 1e-6))

    def tiles(self, entity: str, d: int, x: int, y: int) -> list:
        w, h = rot_dims(*self.size(entity), d)
        return [(x + i, y + j) for j in range(h) for i in range(w)]

    # ----------------------------------------------------------------------------------------------------- fluid boxes and ports
    def boxes(self, entity: str) -> tuple:
        if entity in self._boxes:
            return self._boxes[entity]
        p = self.proto(entity)
        w, h = self.size(entity)
        raw_boxes = list(p.get("fluid_boxes") or [])
        for key in ("fluid_box", "output_fluid_box"):
            if p.get(key):
                raw_boxes.append(p[key])
        out = []
        for i, b in enumerate(raw_boxes):
            conns = []
            for c in b.get("pipe_connections") or []:
                if c.get("connection_type") == "underground":
                    continue
                cells, sides = [], []
                for d in range(4):
                    w2, h2 = rot_dims(w, h, d)
                    if "positions" in c:
                        px, py = c["positions"][d]
                        cells.append(self._cell(px, py, w2, h2, entity))
                    else:
                        px, py = c["position"]
                        cells.append(rot_cell(*self._cell(px, py, w, h, entity), w, h, d))
                    sides.append((_dir4(c["direction"]) + d) % 4)
                conns.append(Conn(tuple(cells), tuple(sides), c.get("flow_direction", "input-output")))
            flows = {c.flow for c in conns}
            tp = b.get("production_type") or ("output" if flows == {"output"} else "input")
            group = "pass" if (tp == "input" and flows == {"input-output"}) else tp
            out.append(Box(i, group, b.get("filter"), tuple(conns)))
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
        for c in (self.proto(entity).get("fluid_box") or {}).get("pipe_connections") or []:
            if c.get("connection_type") == "underground":
                best = max(best, int(c.get("max_underground_distance", 0)))
        return best

    def crafting_categories(self, entity: str) -> tuple:
        return tuple(self.proto(entity).get("crafting_categories") or ())

    def _recipe_slots(self, entity: str, recipe: str) -> dict:
        """``{box index: fluid}`` of a recipe in a crafting machine: fluid ingredients go to the input boxes (``fluidbox_index`` 1-based where given,
        else the lowest free one in order of appearance), fluid products to the output boxes the same way."""
        rec = self.raw["recipe"].get(recipe)
        if rec is None:
            raise FluidError("recipe", f"no recipe {recipe!r} in the dump")
        cats = tuple(rec.get("categories") or [rec.get("category", "crafting")])
        if not set(cats) & set(self.crafting_categories(entity)):
            raise FluidError("recipe", f"{entity} cannot craft {recipe} (categories {cats})")
        res = {}
        for group, key in (("input", "ingredients"), ("output", "results")):
            boxes = [b.index for b in self.boxes(entity) if b.group == group]
            items = [x for x in (rec.get(key) or []) if x.get("type") == "fluid"]
            slot, used = {}, set()
            for k, it in enumerate(items):
                if it.get("fluidbox_index"):
                    slot[k] = int(it["fluidbox_index"]) - 1
                    used.add(slot[k])
            free = [i for i in range(len(boxes)) if i not in used]
            for k, it in enumerate(items):
                if k not in slot:
                    if not free:
                        raise FluidError("recipe", f"{recipe} has more fluid {key} than {entity} has fluid boxes")
                    slot[k] = free.pop(0)
            for k, it in enumerate(items):
                if not 0 <= slot[k] < len(boxes):
                    raise FluidError("recipe", f"{recipe}: fluid box {slot[k] + 1} does not exist on {entity}")
                res[boxes[slot[k]]] = it["name"]
        return res

    def water_fluid(self) -> str:
        return self.raw.get("tile", {}).get("water", {}).get("fluid", "water")

    def well_fluid(self, entity: str) -> str | None:
        """The fluid a mining drill with an output fluid box pumps: the product of the first resource in its categories."""
        cats = set(self.proto(entity).get("resource_categories") or ())
        for n, r in sorted(self.raw.get("resource", {}).items()):
            if r.get("category", "basic-solid") in cats:
                for x in (r.get("minable") or {}).get("results") or []:
                    if x.get("type") == "fluid":
                        return x["name"]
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
        out = []
        for r in self.proto(entity).get("tile_buildability_rules") or []:
            (x0, y0), (x1, y1) = r["area"]
            req = frozenset(((r.get("required_tiles") or {}).get("layers") or {}).keys())
            col = frozenset(((r.get("colliding_tiles") or {}).get("layers") or {}).keys())
            out.append(Rule((x0, y0, x1, y1), req, col))
        return tuple(out)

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
        p = self.proto(entity)
        out = []
        for key in ("pickup_position", "insert_position"):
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
    boilers_per_pump: int | None = None   # how many boilers one pump may be assumed to feed
    max_run_tiles: int | None = None      # longest pump-to-block run (tiles incl. hop gaps); no number is invented: pipe throughput over distance is not settled
    fuel: str | None = "coal"             # fuel item of the boiler feed; None: no fuel inserter and chest are planned
    fuel_inserter: str = "burner-inserter"
    fuel_chest: str = "wooden-chest"
    pump: str | None = None
    boiler: str | None = None
    engine: str | None = None
    pump_candidates: int = 6
    block_candidates: int = 6
    site_candidates: int = 4
    allow_clearing: bool = True
    near_weight: float = 0.1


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


def _only(gd, proto_type: str, given: str | None) -> str:
    if given:
        return given
    names = sorted(n for n, m in gd.machines.items() if m.proto_type == proto_type)
    if not names:
        raise FluidError("layout", f"no {proto_type} in the data")
    return names[0]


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
            tiles = data.tiles(p.entity, p.direction, p.x, p.y)
        except KeyError:
            errs.append(f"placement {i}: no prototype {p.entity!r}")
            ptiles.append([])
            continue
        ptiles.append(tiles)
        t = data.type_of(p.entity)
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
                if not (t == "mining-drill" and (x, y) in wellset):
                    errs.append(f"{p.entity} at {(p.x, p.y)} stands on ore at {(x, y)}")
            elif ter != Terrain.FREE:
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on {ter.name.lower()} at {(x, y)}")
            if int(grid.own[y, x]) != int(Own.NONE):
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on an own entity at {(x, y)}")
            if (x, y) in bannedset:
                errs.append(f"{p.entity} at {(p.x, p.y)} stands on the banned tile {(x, y)}")
        if t == "offshore-pump":
            for rule in data.pump_rules(p.entity):
                for dx, dy in data.rule_offsets(rule, p.direction):
                    x, y = p.x + dx, p.y + dy
                    ter = Terrain(int(grid.terrain[y, x])) if grid.in_bounds(x, y) else None
                    is_w = ter == Terrain.WATER
                    is_g = ter is not None and ter not in (Terrain.WATER, Terrain.UNEXPLORED)
                    if "water_tile" in rule.required and not is_w:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: the rule needs water at {(x, y)}")
                    if "ground_tile" in rule.required and not is_g:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: the rule needs land at {(x, y)}")
                    if "water_tile" in rule.colliding and is_w:
                        errs.append(f"pump at {(p.x, p.y)} facing {p.direction}: water at {(x, y)} collides")
        if t == "mining-drill":
            w2, h2 = rot_dims(*data.size(p.entity), p.direction)
            if (p.x + w2 // 2, p.y + h2 // 2) not in wellset:
                errs.append(f"{p.entity} at {(p.x, p.y)} is not centred on a well tile")

    # ---- fuel feed of the boilers
    if plan.info.get("fuel"):
        for i, p in enumerate(P):
            if data.type_of(p.entity) != "boiler":
                continue
            fed = 0
            for q in P:
                if data.type_of(q.entity) == "inserter":
                    pick, drop = data.inserter_tiles(q.entity, q.x, q.y, q.direction)
                    if drop in ptiles[i] and data.type_of(P[occ[pick]].entity) == "container" if pick in occ else False:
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
    neutral = ("pipe", "pipe-to-ground")
    for i, p in enumerate(P):
        t = data.type_of(p.entity)
        if t in ("inserter", "container", ""):
            continue
        try:
            ports = data.ports(p.entity, p.direction, p.recipe)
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
            ug[(p.x, p.y)] = (p.direction, (i, 0), data.reach(p.entity), True)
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
            ug[(x, y)] = (s, key, data.reach("pipe-to-ground") if "pipe-to-ground" in data._idx else 10, False)
    for (tile, side), keys in pts.items():
        nb = (tile[0] + DIRV[side][0], tile[1] + DIRV[side][1])
        for k2 in pts.get((nb, _opp(side)), ()):
            for k1 in keys:
                union(k1, k2)
    matched: set = set()
    for tile, (o, key, reach, _) in ug.items():
        u = _opp(o)
        for k in range(1, reach + 1):
            t2 = (tile[0] + k * DIRV[u][0], tile[1] + k * DIRV[u][1])
            if t2 in ug:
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

    # ---- capacity and bill
    nb = sum(1 for p in P if data.type_of(p.entity) == "boiler")
    npump = sum(1 for p in P if data.type_of(p.entity) == "offshore-pump")
    lim = boilers_per_pump if boilers_per_pump is not None else plan.info.get("boilers_per_pump")
    if lim is not None and npump and nb > lim * npump:
        errs.append(f"{nb} boilers on {npump} pump(s): more than the {lim} boilers per pump that are assumed")
    if gd is not None and bill_of(P, gd) != dict(plan.bill):
        errs.append(f"the bill {dict(plan.bill)} differs from the entities counted {bill_of(P, gd)}")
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


def _connect(grid, a: FluidEnd, b: FluidEnd, fid: int, mover: Mover, costs, stock, banned, params: FluidParams, label: str) -> Route:
    """The cheapest pipe run from ``a`` to ``b`` that also satisfies the end rules (a pipe-to-ground at an end must open towards its neighbour); if
    the cheapest does not, the cheapest without underground pairs is tried.  Raises ``FluidError``."""
    first = None
    for hops in (None, 0):
        try:
            r = find_route(grid, mover, a.tile, b.tile, costs=costs, stock=stock, banned=banned, fluid=fid, max_hops=hops)
        except NoRoute as e:
            first = first or e
            if e.code == "blocked_endpoint":
                break
            continue
        bad = _end_problems(r, a, b)
        if bad:
            first = first or FluidError("conflict", "; ".join(bad))
            continue
        if params.max_run_tiles is not None and _run_tiles(r) > params.max_run_tiles:
            first = first or FluidError("capacity", f"the run is {_run_tiles(r)} tiles, more than max_run_tiles={params.max_run_tiles} [designed]")
            continue
        return r
    raise FluidError(first.code, f"{label}: {first.reason}", first.needs)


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
def boilers_per_pump_default(data: FluidProtos, gd, pump: str, boiler: str) -> int:
    """How many boilers one pump is assumed to feed: the pump's output per second over a boiler's steam per second at full load
    (boiler power / ((target temperature - water temperature) x steam heat capacity)), from the dump.  **[designed]** conservative reading
    (one unit of water per unit of steam: 1200 / 60 = 20); with the dump's water heat capacity of 2 kJ the boiler may use only a tenth of that
    water.  **[unverified]**: a game test settles it.  Pipe throughput over distance is not part of it."""
    rate = float(gd.machines[pump].extra["pumping_speed_per_s"])
    bm = gd.machines[boiler]
    water_t = float(data.raw["fluid"]["water"].get("default_temperature", 15))
    steam_heat = _si(data.raw["fluid"]["steam"]["heat_capacity"])
    steam_s = bm.energy_w / ((float(bm.extra["target_temperature"]) - water_t) * steam_heat)
    return max(1, int(rate / steam_s + 1e-9))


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

    Size: ``engines`` (or ``ceil(demand_w / engine power)``) steam engines, ``floor(boiler power / engine power)`` per boiler (2 in the dump), steam
    by direct adjacency (the boiler's steam port faces the engine's end port: no steam pipe).  More boilers than one pump may be assumed to feed
    (``params.boilers_per_pump``, **[designed]**) is refused (``capacity``): ask for several smaller plans, each with its own pump
    (:func:`blocks_for_demand`).  Fuel: one inserter and one chest per boiler (``params.fuel``; the inserter is checked against the measured
    rate), power poles are not planned.  ``near``: where the block is wanted (default the grid centre); the pump candidates and the block
    position are ranked by the run length and, lightly, by the distance to it.  Raises ``FluidError``."""
    params = params or FluidParams()
    costs = costs or CostModel.from_gamedata(gd)
    mover = Mover.pipe(gd)
    pump_e, boiler_e, engine_e = _only(gd, "offshore-pump", params.pump), _only(gd, "boiler", params.boiler), _only(gd, "generator", params.engine)
    eng_w, boil_w = gd.machines[engine_e].energy_w, gd.machines[boiler_e].energy_w
    k = max(1, int(boil_w / eng_w + 1e-9))
    if engines is None:
        if demand_w is None:
            raise ValueError("give demand_w or engines")
        engines = max(1, math.ceil(demand_w / eng_w - 1e-9))
    nboil = math.ceil(engines / k)
    limit = params.boilers_per_pump if params.boilers_per_pump is not None else boilers_per_pump_default(data, gd, pump_e, boiler_e)
    if nboil > limit:
        raise FluidError("capacity", f"{engines} engines need {nboil} boilers, more than the {limit} that one pump is assumed to feed [designed]; "
                                     f"plan {math.ceil(nboil / limit)} blocks with blocks_for_demand")
    counts = [min(k, engines - k * i) for i in range(nboil)]
    warnings = [f"[designed] one pump is assumed to feed {limit} boilers; pipe throughput over the run is not modelled (not settled)",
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
    ids = _ids_for(grid, [data.water_fluid(), "steam"], fluid_ids)
    water = data.water_fluid()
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
    best, best_key, first_err = None, None, None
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
                idx = idx[np.lexsort((xs[idx], ys[idx], dist[idx]))][:params.block_candidates]
                cands += [(float(dist[i]), d, e, int(xs[i]), int(ys[i])) for i in idx]
        cands.sort()
        for (score, d, e, ox, oy) in cands[:params.block_candidates]:
            tem = tems[d]
            block = [Placed(it.entity, it.x + ox, it.y + oy, it.direction, None, None, it.tag) for it in tem["items"]]
            pump = Placed(pump_e, px, py, pd, None, None, "pump")
            machines = [pump] + block
            tiles = [t for pl in machines for t in data.tiles(pl.entity, pl.direction, pl.x, pl.y)]
            clr = _clearings(grid, costs, tiles)
            g = _stamp_entities(grid, data, machines, ids, clr)
            rel, toward = tem["ends"][e]
            try:
                route = _connect(g, pend, FluidEnd((ox + rel[0], oy + rel[1]), toward), ids[water], mover, costs, stock, banned, params, "water run")
            except NoRoute as err:
                first_err = first_err or err
                continue
            placements = [pump] + _run_placed(route, "run") + block
            key = (route.cost + sum(_price(costs, p.entity) for p in machines) + sum((costs.clearing(c.proto) or (0, 0))[1] for c in clr)
                   , score, d, e, ox, oy, px, py)
            if best_key is None or key < best_key:
                best_key = key
                best = (placements, clr, route, (ox, oy, ox + tem["W"], oy + tem["H"]), (px, py, pd), d, ox, oy)
    if best is None:
        if first_err is not None:
            raise FluidError(first_err.code, f"no pump and boiler block could be connected: {first_err.reason}", first_err.needs)
        raise FluidError("no_site", "no pump site has a free boiler block within reach")
    placements, clr, route, rect, (px, py, pd), d, ox, oy = best
    info = {"boilers": nboil, "engines": engines, "engines_per_boiler": k, "power_w": engines * eng_w, "pumps": 1, "boilers_per_pump": limit,
            "fuel": params.fuel, "run_tiles": _run_tiles(route), "demand_w": demand_w, "direction": d,
            "engine_anchors": [(p.x, p.y) for p in placements if p.tag == "engine"]}
    return _finish("power", grid, data, gd, placements, clr, [route], costs, ids, [rect, (px, py, px + 1, py + 1)], warnings, info, stock, banned,
                   limit=limit, route_fluids=[water])


def blocks_for_demand(data: FluidProtos, gd, demand_w: float, params: FluidParams | None = None) -> list:
    """Engines per block when the demand needs more boilers than one pump may be assumed to feed: ``[n_engines, ...]``, each fit for :func:`plan_power`."""
    params = params or FluidParams()
    pump_e, boiler_e, engine_e = _only(gd, "offshore-pump", params.pump), _only(gd, "boiler", params.boiler), _only(gd, "generator", params.engine)
    eng_w, boil_w = gd.machines[engine_e].energy_w, gd.machines[boiler_e].energy_w
    k = max(1, int(boil_w / eng_w + 1e-9))
    limit = params.boilers_per_pump if params.boilers_per_pump is not None else boilers_per_pump_default(data, gd, pump_e, boiler_e)
    engines = max(1, math.ceil(demand_w / eng_w - 1e-9))
    per = k * limit
    out = [per] * (engines // per)
    if engines % per:
        out.append(engines % per)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ fluid machines
def _dist(a: Tile, b: Tile) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _route_machine(grid, data, gd, machine: Placed, feeds: dict, sinks: dict, ids: dict, mover, costs, stock, banned, params, label: str) -> tuple:
    """Stamp ``machine`` on ``grid`` and run one pipe from the stub tile of every USED port to its end (``feeds`` by fluid for inputs, ``sinks`` for
    outputs).  The stubs of the ports not yet routed are on the grid while a run is searched (so no run passes beside another fluid's stub), the ports
    the recipe does not use are banned.  Several orders are tried when one fails.  Returns ``(routed [(port, route)], grid with everything)``."""
    ports = data.ports(machine.entity, machine.direction, machine.recipe)
    used = [p for p in ports if p.fluid]
    ban = {(int(x), int(y)) for x, y in banned} | {_port_end(machine, p).tile for p in ports if not p.fluid}
    starts, ends = [], []
    for p in used:
        s = _port_end(machine, p)
        if not grid.in_bounds(*s.tile):
            raise FluidError("blocked", f"the {p.fluid} port of {machine.entity} opens onto {s.tile}, outside the grid")
        table = feeds if p.group == "input" else sinks
        if p.fluid not in table:
            raise FluidError("missing_endpoint", f"{machine.entity} with {machine.recipe} {'needs' if p.group == 'input' else 'makes'} {p.fluid} "
                                                 f"but no {'feed' if p.group == 'input' else 'sink'} end was given (it would block)")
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
    err = None
    for order in orders[:6]:
        routed = []
        try:
            for pos, i in enumerate(order):
                g = base
                for j in order[pos + 1:]:
                    g = _stamp_pipe(g, starts[j].tile, ids[used[j].fluid])
                for (j, r) in routed:
                    g = g.with_route(r, fluid=ids[used[j].fluid])
                routed.append((i, _connect(g, starts[i], ends[i], ids[used[i].fluid], mover, costs, stock, ban, params, f"{label}: {used[i].fluid} run")))
        except NoRoute as e:
            err = err or e
            continue
        final = base
        for (j, r) in routed:
            final = final.with_route(r, fluid=ids[used[j].fluid])
        return [(used[i], r) for i, r in sorted(routed)], final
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
    params = params or FluidParams()
    costs = costs or CostModel.from_gamedata(gd)
    blocked = _footprint_blocked(grid, costs, params, banned)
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
    params = params or FluidParams()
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
def _pumpjack_entity(gd, given: str | None) -> str:
    if given:
        return given
    names = sorted(n for n, m in gd.machines.items() if m.proto_type == "mining-drill" and "basic-fluid" in m.resource_categories)
    if not names:
        raise FluidError("layout", "no pumpjack (a mining drill for basic-fluid resources) in the data")
    return names[0]


def pumpjack_rate(gd, pumpjack: str, yield_fraction: float = 1.0) -> float:
    """Fluid per second of one pumpjack on a well of ``yield_fraction`` (1.0 = the resource's normal amount): mining speed x fraction x the
    resource's amount per cycle / its mining time, all from the dump."""
    res = sorted((n, r) for n, r in gd.resources.items() if r.category == "basic-fluid")
    if not res:
        raise FluidError("layout", "no basic-fluid resource in the data")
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
    best, err = None, None
    for t in sorted(cands, key=lambda t: (_dist(t, start.tile), t))[:6]:
        try:
            r = _connect(g, start, FluidEnd(t, None), fid, mover, costs, stock, banned, params, label)
        except NoRoute as e:
            err = err or e
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise err or FluidError("no_path", f"{label}: no free tile beside the trunk")
    return best


def plan_pumpjacks(grid: WorldGrid, data: FluidProtos, gd, wells, dst: FluidEnd, *, count: int | None = None, crude_per_s: float | None = None,
                   costs: CostModel | None = None, stock=None, banned=(), params: FluidParams | None = None, fluid_ids: dict | None = None,
                   pumpjack: str | None = None) -> FluidPlan:
    """Pumpjacks on the wells nearest to ``dst`` and the pipe run from the first to ``dst``; each further pumpjack runs to the nearest tile beside the
    existing trunk.  ``wells``: ``[(x, y)]`` or ``[(x, y, yield_fraction)]`` (grid tiles of the crude-oil resource entities).  Number: ``count``, else
    enough for ``crude_per_s``, else one.  A shortfall of wells is a warning, no wells that fit is ``no_site``.  Electric poles for the pumpjacks are
    not planned."""
    params = params or FluidParams()
    costs = costs or CostModel.from_gamedata(gd)
    mover = Mover.pipe(gd)
    pj = _pumpjack_entity(gd, pumpjack)
    crude = data.well_fluid(pj)
    ids = _ids_for(grid, [crude], fluid_ids)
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
    pj = _pumpjack_entity(gd, pumpjack)
    crude = data.well_fluid(pj)
    x, y, d = site
    machine = Placed(entity, x, y, d, recipe, None, "machine")
    ports = data.ports(entity, d, recipe)
    ids = _ids_for(grid, {p.fluid for p in ports if p.fluid} | {crude}, fluid_ids)
    cp = [p for p in ports if p.fluid == crude and p.group == "input"]
    if not cp:
        raise FluidError("recipe", f"{recipe} does not take {crude} in {entity}")
    anchor = _port_end(machine, cp[0]).tile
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
        r = _join(final, end, trunk, ids[crude], mover, costs, stock, banned, params, "pumpjack join")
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
    params = params or FluidParams()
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
    first = None
    for s in sites:
        try:
            return _oil_field_at(grid, data, gd, wells, entity, recipe, s, feeds, sinks, count, costs, stock, banned, params, fluid_ids, pumpjack)
        except NoRoute as e:
            first = first or e
            if e.code in ("missing_endpoint", "recipe", "stock"):
                break
    raise FluidError(first.code, f"no site worked, first failure: {first.reason}", first.needs)


__all__ = ["FluidError", "FluidProtos", "FluidParams", "FluidPlan", "FluidEnd", "Placed", "Port", "validate_fluid_plan", "plan_power", "blocks_for_demand",
           "plan_pumpjacks", "plan_fluid_machine", "plan_oil_field", "find_machine_sites", "pump_sites", "pumpjack_rate", "boilers_per_pump_default",
           "load_raw", "bill_of", "item_map", "MEASURED_ITEMS_PER_S"]
