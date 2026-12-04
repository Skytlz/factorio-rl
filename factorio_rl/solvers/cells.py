"""Cell solvers: the layout of one machine with its inserters, depot chests, fuel feed and poles on a ``WorldGrid``
(docs/SCRIPTED_EXECUTOR.md section 8.2 slice J, docs/SOLVER_CELLS.md).

INTERFACE (this is what slice R and the executor slices build on; the first commit of slice J fixed it).

    kit = CellKit.load()                                   # or CellKit.from_raw(raw_dump_dict) in tests
    plan = plan_cell(kind, site, ports, grid, stock, kit=kit, ...)   # -> CellPlan, or raises NoCell (a NoRoute)
    errs = validate_cell(grid, plan, kit, ports=ports)               # independent check, [] means valid
    plan.placements(grid)                                  # the arena encoding (entity, x, y, direction, variant), world tiles
    plan.bill                                              # item -> count that the cell consumes (machine, inserters, chests, poles)

* ``kind``: the strategist's kind as a string ``"machine:recipe"`` (``"stone-furnace:iron-plate"``, ``"assembling-machine-1:iron-gear-wheel"``,
  ``"electric-mining-drill:iron-ore"``, ``"rocket-silo:rocket-part"``) or a bare machine name (``"lab"``, ``"gun-turret"``), or any object with
  ``.machine`` and ``.recipe`` / ``.resource`` attributes (``spec.Kind``).  Fluid-only machines (pumpjack, offshore pump, boiler, steam engine,
  flamethrower turret) raise ``NoCell("unsupported")``: they are slice Q's.
* ``site``: grid tile (x, y) of the top-left corner of the machine (the arena's anchor).  ``radius`` > 0 lets the solver move the machine up to
  that many tiles (Chebyshev) from the site and keep the best valid plan.
* ``ports``: ``None`` (depot mode: a chest at the far end of every inserter) or a ``CellPorts`` naming existing things (a chest, a belt tile,
  another machine) that the inserters must pick from or drop into; no chest is placed for a port.
* ``stock``: ``{item: count}``, items not listed are unlimited (as the router).  A cell that needs more than the stock raises
  ``NoCell("stock", needs={item: count})``: ``needs`` is the whole bill, so the executor crafts the difference.
* Coordinates are grid coordinates; a machine's ``(x, y)`` is its top-left tile, headings are the arena's (0 N, 1 E, 2 S, 3 W).  How a plan becomes
  game placements (centres, ``can_place_entity``) is slice E3 / E4, not this module.

Nothing here reads, starts or needs the game.  Every number comes from the prototypes (``CellProtos``, ``GameData``) or from
``solvers/data/rates.json`` (measured, with its source).  What is **[designed]** is named in docs/SOLVER_CELLS.md.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple

import numpy as np

from .. import paths
from ..gamedata.model import GameData
from .costs import INF, RAW_BASE, CostModel, Mover, Stock
from .grid import Own, Terrain, WorldGrid
from .router import Clearing, NoRoute, Route, find_pole_line

Tile = tuple  # (x, y) in grid coordinates

DATA_DIR = Path(__file__).with_name("data")
_BAD = (int(Terrain.WATER), int(Terrain.FOREIGN), int(Terrain.ENEMY), int(Terrain.UNEXPLORED), int(Terrain.CLIFF))
_EPS = 1e-9


class NoCell(NoRoute):
    """No cell.  ``code``: ``unsupported`` (a kind this module does not lay out, with the reason), ``no_site`` (no valid layout within the radius),
    ``no_power`` (no pole line reaches the cell), ``no_ports`` (the given ports cannot be served), ``stock`` (a plan exists with more items than
    held; ``needs`` is the whole bill, item -> count, so the executor knows what to craft).  A ``NoRoute`` so that one ``except`` serves the router."""


@dataclass(frozen=True)
class Port:
    """An existing thing that a cell reads from or writes to: ``tiles`` are the tiles of a chest, a belt end or another machine.  The inserter's
    far tile (pickup for an input, drop for an output) must lie on ``tiles``.  ``item`` is informational (slice R decides what a belt carries)."""
    tiles: frozenset
    item: str | None = None
    kind: str = "chest"  # informational: chest | belt | machine


@dataclass(frozen=True)
class CellPorts:
    """Existing ends for the three flows of a cell; an empty tuple means depot mode for that flow (the solver places its own chests).  Fuel given
    no ports shares the ``inputs`` ports when ``fuel='mixed'`` (the fuel rides the input inserter) and gets its own chest otherwise."""
    inputs: tuple = ()
    outputs: tuple = ()
    fuel: tuple = ()


@dataclass(frozen=True)
class CellEntity:
    """One placement of a cell.  ``x, y`` is the top-left tile of the footprint ``w`` x ``h``; ``direction`` the arena heading (0 for entities
    without one); ``role``: ``machine``, ``input``, ``output``, ``fuel`` (inserters), ``chest-in``, ``chest-out``, ``chest-fuel``, ``pole``.
    ``items`` are the items an inserter carries (a chest holds those of its inserter); ``flow`` the items per second it must sustain."""
    entity: str
    x: int
    y: int
    direction: int = 0
    role: str = "machine"
    w: int = 1
    h: int = 1
    items: tuple = ()
    flow: float = 0.0
    slot: int = -1

    @property
    def tiles(self) -> list:
        return [(self.x + i, self.y + j) for j in range(self.h) for i in range(self.w)]


@dataclass(frozen=True)
class PortSlot:
    """The end of one inserter line: where a courier (R3) or a belt (R4, slice R) meets the cell.  ``tile`` is the far tile (the chest's tile in
    depot mode, left empty in ``mode='belt'``), ``inserter`` the inserter's tile (None for a drill, which drops straight onto ``tile``),
    ``kind`` ``in`` / ``out`` / ``fuel``."""
    kind: str
    tile: Tile
    inserter: Tile | None
    items: tuple
    rate: float
    chest: bool = True


@dataclass(frozen=True)
class CellPlan:
    """The result of ``plan_cell``.  ``entities`` are in building order (machine first, then inserters and chests, poles last).  ``rect`` is the
    reserved rectangle ``(x0, y0, x1, y1)`` inclusive that holds every entity and the corridor; ``corridor`` the free tiles kept for the courier
    or a belt on the open side.  ``bill`` counts every item the cell consumes (machine, inserters, chests, poles).  ``utilisation`` is the share of
    the machine's full speed that the planned inserters sustain (the requested one unless the perimeter cannot hold them).  ``rates`` are items per
    second at that utilisation: ``{"in": {...}, "out": {...}, "fuel": {...}}``."""
    kind: str
    machine: str
    recipe: str | None
    role: str
    site: Tile
    anchor: Tile
    entities: tuple
    slots: tuple
    rect: tuple
    corridor: tuple
    bill: dict
    utilisation: float
    rates: dict
    clearings: tuple = ()
    pole_routes: tuple = ()
    builder_seconds: float = 0.0
    cost: float = 0.0
    mode: str = "depot"
    notes: tuple = ()

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    @property
    def n_inserters(self) -> int:
        return sum(1 for e in self.entities if e.role in ("input", "output", "fuel"))

    @property
    def poles(self) -> list:
        return [e for e in self.entities if e.role == "pole"]

    def placements(self, grid: WorldGrid | None = None) -> list:
        """The arena encoding ``(entity, x, y, direction, variant)`` in building order; world tiles if ``grid`` is given."""
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(e.entity, e.x + ox, e.y + oy, e.direction, None) for e in self.entities]


# ------------------------------------------------------------------------------------------------------------ data
class Rates:
    """Measured inserter rates from ``solvers/data/rates.json`` (items per second, with their source)."""

    def __init__(self, data: Mapping):
        self.data = dict(data)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Rates":
        return cls(json.loads(Path(path or DATA_DIR / "rates.json").read_text(encoding="utf-8")))

    def rate(self, inserter: str) -> float:
        """The lower of the recorded measurements of ``inserter`` (items/s).  KeyError for a type with no measurement."""
        vals = [float(sec[inserter]["value"]) for k, sec in self.data.items() if k.startswith("inserter") and isinstance(sec, dict) and inserter in sec]
        if not vals:
            raise KeyError(f"no measured rate for {inserter!r} in rates.json")
        return min(vals)

    def source(self, inserter: str) -> list:
        return [sec[inserter]["source"] for k, sec in self.data.items() if k.startswith("inserter") and isinstance(sec, dict) and inserter in sec]


def _rot(vec, d: int) -> tuple:
    """Rotate a north-orientation vector by ``d`` clockwise quarter turns (the arena's ``rotate``)."""
    x, y = vec
    for _ in range(d % 4):
        x, y = -y, x
    return x, y


def _vtile(x: int, y: int, w: int, h: int, vec, d: int) -> Tile:
    """The tile that a hand-over vector of an entity anchored at (x, y) with footprint w x h and heading d points at (the arena's ``_vec_tile``)."""
    vx, vy = _rot(vec, d)
    return math.floor(x + w / 2 + vx), math.floor(y + h / 2 + vy)


def _vtile_check(x: int, y: int, w: int, h: int, vec, d: int) -> Tile:
    """The same tile as ``_vtile`` by a separate route (a complex number turned by ``i ** d``), used only by ``validate_cell`` so that a sign error
    in ``_rot`` cannot pass both.  ``tests`` also compares both with the arena engine's game-validated ``micro_env.rotate``."""
    z = complex(vec[0], vec[1]) * (1j ** (d % 4))
    return math.floor(x + w / 2 + round(z.real, 9)), math.floor(y + h / 2 + round(z.imag, 9))


class CellProtos:
    """The prototype fields that the cell solvers read beyond ``GameData``'s machines: inserter pickup and drop vectors, containers, fuel items and
    machines' fuel categories, ammunition, turret cooldowns and the fluid connections of crafting machines.  A view of ``GameData``'s prototype fields
    (``inserter_protos``, ``container_protos``, ``fuel_items``, ``burner_protos``, ``ammo_magazines``, ``ammo_turrets``, ``fluid_boxes``), in the shapes the
    solvers use; it no longer opens the dump itself."""

    # the order in which the dump's fluid box keys were read before the fields moved to GameData: the order of ``fluid_ports``
    _FLUID_KEY_ORDER = ("fluid_boxes", "fluid_boxes_off_when_no_fluid_recipe", "fluid_box", "input_fluid_box", "output_fluid_box")

    def __init__(self, gd: GameData, raw: Mapping | None = None):
        # ``allow_burner_leech`` of each inserter prototype (the data's own flag, ``GameData.inserter_protos``): True lets a burner inserter take fuel for
        # itself from the fuel inventory of the entity it picks up from.  ``raw`` is no longer read (kept so that callers need not change).
        self.leech: dict = {name: bool(p["allow_burner_leech"]) for name, p in gd.inserter_protos.items()}
        self.inserters: dict = {name: {"pickup": p["pickup"], "drop": p["drop"], "electric": p["energy_source"] == "electric",
                                       "burner": p["energy_source"] == "burner"} for name, p in gd.inserter_protos.items()}
        self.containers: dict = {name: p["size"] for name, p in gd.container_protos.items()}
        self.fuel_items: dict = {}  # fuel category -> {item: joules}
        for name, p in gd.fuel_items.items():
            for cat in p["categories"]:   # an item burns in every category it names
                self.fuel_items.setdefault(cat, {})[name] = p["joules"]
        self.burners: dict = {name: {"cats": p["fuel_categories"], "eff": p["effectivity"]}   # machine -> {"cats": fuel categories, "eff": effectivity}
                              for name, p in gd.burner_protos.items() if name in gd.machines}
        self.ammo: dict = {cat: dict(mags) for cat, mags in gd.ammo_magazines.items()}  # ammo category -> {item: magazine size}
        self.turrets: dict = {name: {"cat": p["ammo_category"], "cooldown": p["cooldown"]} for name, p in gd.ammo_turrets.items()}
        self.fluid_ports: dict = {}  # machine -> [(position, heading 0..3)] of its pipe connections, north orientation, relative to the centre
        for name, m in gd.machines.items():
            if m.proto_type in ("assembling-machine", "furnace", "rocket-silo"):
                boxes = sorted(gd.fluid_boxes.get(name, ()), key=lambda b: self._FLUID_KEY_ORDER.index(b.source))  # stable: a key's boxes keep their order
                self.fluid_ports[name] = [(c.position or (c.positions[0] if c.positions else None), c.direction)
                                          for b in boxes for c in b.connections if (c.position or (c.positions[0] if c.positions else None))]


class CellKit:
    """Everything a solver reads: ``gd`` (``GameData``), ``protos`` (``CellProtos``), ``rates`` and ``costs`` (the router's ``CostModel``)."""

    _cache: dict = {}

    def __init__(self, gd: GameData, protos: CellProtos, rates: Rates, costs: CostModel):
        self.gd, self.protos, self.rates, self.costs = gd, protos, rates, costs

    @classmethod
    def from_raw(cls, raw: dict, *, rates: Rates | None = None, costs: CostModel | None = None, **cost_kw) -> "CellKit":
        gd = GameData(raw)
        return cls(gd, CellProtos(gd, raw), rates or Rates.load(), costs or CostModel.from_gamedata(gd, **cost_kw))

    @classmethod
    def load(cls, dump: str | Path | None = None, **cost_kw) -> "CellKit":
        """From the cached dump of the installed game (``factorio_rl/gamedata/cache/data-raw-dump.json``); parsed once per path."""
        path = Path(dump or paths.GAMEDATA_CACHE / "data-raw-dump.json")
        key = (str(path), tuple(sorted(cost_kw.items())))
        if key not in cls._cache:
            cls._cache[key] = cls.from_raw(json.loads(path.read_text(encoding="utf-8")), **cost_kw)
        return cls._cache[key]


# ------------------------------------------------------------------------------------------------------------ what a kind needs
@dataclass
class _Spec:
    kind: str
    machine: str
    role: str                # crafter | silo | lab | miner | turret
    recipe: str | None
    resource: str | None
    w: int
    h: int
    electric: bool
    inputs: dict = field(default_factory=dict)    # item -> items per second at full speed
    outputs: dict = field(default_factory=dict)
    fuel: dict = field(default_factory=dict)      # item -> items per second
    fluid_tiles: tuple = ()                       # tiles (relative to the anchor) outside the machine that a pipe will need (machine heading 0)
    fluid_dirs: tuple = ()                        # the same for headings 0 to 3 of a square fluid machine (``fluid_dirs[0] == fluid_tiles``); () for no fluid ports
    drill: dict | None = None                     # {"vec": ..., "radius": ...}
    notes: tuple = ()


def _solid(gd: GameData, item: str) -> bool:
    return not (item in gd.items and gd.items[item].is_fluid)


def _split(kind) -> tuple:
    if isinstance(kind, str):
        m, _, r = kind.partition(":")
        return m, (r or None), None
    return getattr(kind, "machine"), getattr(kind, "recipe", None), getattr(kind, "resource", None)


def _fuel_item(kit: CellKit, cats: tuple) -> tuple:
    """(item, joules): among the items burnable in ``cats``, a raw-material one (coal, wood) with the most energy, else the cheapest per joule."""
    cand = {i: j for c in cats for i, j in kit.protos.fuel_items.get(c, {}).items() if i in kit.gd.items or not kit.gd.items}
    if not cand:
        raise NoCell("unsupported", f"no item burns in the fuel categories {cats}")
    base = {i: j for i, j in cand.items() if i in RAW_BASE}
    if base:
        i = max(sorted(base), key=lambda k: base[k])
        return i, base[i]
    i = min(sorted(cand), key=lambda k: kit.costs.values.get(k, INF) / cand[k])
    return i, cand[i]


def _resolve(kind, kit: CellKit) -> _Spec:
    gd, pr = kit.gd, kit.protos
    mname, rest, res = _split(kind)
    if mname not in gd.machines:
        raise NoCell("unsupported", f"unknown machine {mname!r}")
    m = gd.machines[mname]
    pt = m.proto_type
    electric = m.energy_source == "electric"
    spec = _Spec(kind=mname + (f":{rest or res}" if (rest or res) else ""), machine=mname, role="crafter", recipe=None, resource=None,
                 w=m.tile_width, h=m.tile_height, electric=electric)
    if pt in ("boiler", "generator", "offshore-pump", "fluid-turret", "electric-turret", "solar-panel"):
        raise NoCell("unsupported", f"{mname} has no solid item to feed (fluid solvers, slice Q)")
    if pt == "mining-drill":
        resource = rest or res
        r = gd.resources.get(resource)
        if r is None:
            raise NoCell("unsupported", f"{mname}: unknown resource {resource!r}")
        if r.required_fluid or any(not _solid(gd, i) for i in r.products) or r.category not in m.resource_categories:
            raise NoCell("unsupported", f"{mname} on {resource}: a fluid or fluid-assisted resource (slice Q)")
        spec.role, spec.resource = "miner", resource
        vec = (m.extra or {}).get("vector_to_place_result")
        if not vec:
            raise NoCell("unsupported", f"{mname} has no output vector in the data")
        spec.drill = {"vec": tuple(vec), "radius": float((m.extra or {}).get("radius") or 0.0)}
        per_s = m.mining_speed / r.mining_time
        spec.outputs = {i: a * per_s for i, a in r.products.items() if _solid(gd, i)}
    elif pt == "lab":
        spec.role = "lab"
        # the worst technology: packs per second summed over its pack types = lab speed * units' pack count / unit time; the rate of each pack
        # type is its share in the technology that asks the most of all packs together, so that a lab never needs more than the dearest technology
        techs = [t for t in gd.techs.values() if t.unit_count > 0 and t.unit_time > 0 and t.unit_ingredients]
        if techs:
            worst = max(techs, key=lambda t: sum(t.unit_ingredients.values()) / t.unit_time)
            spec.inputs = {p: m.crafting_speed * a / worst.unit_time for p, a in worst.unit_ingredients.items() if p in gd.lab_inputs}
            spec.notes = (f"pack rates = lab speed x pack count / unit time of the technology that asks for most packs per second ({worst.name})",)
        else:
            spec.inputs = {p: m.crafting_speed for p in gd.lab_inputs}
            spec.notes = ("no technology in the data: one pack of each type per second",)
    elif pt == "ammo-turret":
        t = pr.turrets.get(mname, {})
        mags = pr.ammo.get(t.get("cat"), {})
        if not mags:
            raise NoCell("unsupported", f"{mname}: no ammunition of category {t.get('cat')!r} in the data")
        item = min(sorted(mags), key=lambda i: kit.costs.values.get(i, INF))
        spec.role, spec.recipe = "turret", None
        spec.inputs = {item: (60.0 / t["cooldown"]) / mags[item]}  # magazines per second under continuous fire
        spec.notes = ("ammunition rate = continuous fire; the duty factor is the caller's `utilisation`",)
    elif pt in ("assembling-machine", "furnace", "rocket-silo"):
        recipe = rest or ((m.extra or {}).get("fixed_recipe") if pt == "rocket-silo" else None)
        r = gd.recipes.get(recipe) if recipe else None
        if r is None:
            raise NoCell("unsupported", f"{mname}: no recipe {recipe!r}")
        if not (set(r.categories) & set(m.crafting_categories)):
            raise NoCell("unsupported", f"{mname} cannot craft {recipe!r} (categories {r.categories})")
        spec.recipe = recipe
        spec.role = "silo" if pt == "rocket-silo" else "crafter"
        cps = m.crafting_speed / r.time
        spec.inputs = {i: a * cps for i, a in r.ingredients.items() if _solid(gd, i)}
        spec.outputs = {} if spec.role == "silo" else {i: a * cps for i, a in r.products.items() if _solid(gd, i)}
        fluids = [i for i in list(r.ingredients) + list(r.products) if not _solid(gd, i)]
        if not spec.inputs and not spec.outputs:
            raise NoCell("unsupported", f"{kind}: the recipe moves only fluids (slice Q)")
        if fluids:
            w, h = m.tile_width, m.tile_height
            dirs = []
            for md in range(4 if w == h else 1):         # the connections turn with the machine (issue 21, T10): a square machine may stand in any heading
                tiles = []
                for (px, py), d in pr.fluid_ports.get(mname, []):
                    px, py = _rot((px, py), md)
                    d = (d + md) % 4
                    for q in ((px, py), (px + (0, 1, 0, -1)[d], py + (-1, 0, 1, 0)[d])):  # the position itself and its outward neighbour
                        t = (math.floor(w / 2 + q[0]), math.floor(h / 2 + q[1]))
                        if (t[0] in (-1, w) and 0 <= t[1] < h) or (t[1] in (-1, h) and 0 <= t[0] < w):
                            tiles.append(t)
                dirs.append(tuple(sorted(set(tiles))))
            spec.fluid_tiles, spec.fluid_dirs = dirs[0], tuple(dirs)
            spec.notes = (f"fluid ports ({', '.join(fluids)}) are not laid out here; the tiles in front of the pipe connections are kept free",)
    else:
        raise NoCell("unsupported", f"{mname} ({pt}) is not a machine this module lays out")
    if mname in pr.burners:
        b = pr.burners[mname]
        item, joules = _fuel_item(kit, b["cats"])
        spec.fuel = {item: m.energy_w / (joules * b["eff"])}
    return spec


# ------------------------------------------------------------------------------------------------------------ ground
class _Ground:
    """Which tiles can hold a new entity and at what price, from the router's cost model (trees and rocks are priced, never cliffs)."""

    def __init__(self, grid: WorldGrid, costs: CostModel):
        self.grid, self.costs = grid, costs
        surch, secs, cliff = costs.tile_arrays(grid)
        self.surch = surch
        self.blocked = ~np.isfinite(surch) | (grid.terrain == int(Terrain.CLIFF)) | cliff
        self.ore = grid.terrain == int(Terrain.ORE)

    def ok(self, x: int, y: int) -> bool:
        return 0 <= x < self.grid.W and 0 <= y < self.grid.H and not self.blocked[y, x]

    def price(self, x: int, y: int, drill: bool = False) -> float:
        p = float(self.surch[y, x])
        if drill and self.ore[y, x]:
            p = max(0.0, p - self.costs.ore_penalty)
        return p


def _clearings(grid: WorldGrid, costs: CostModel, tiles: Iterable) -> tuple:
    seen, out = set(), []
    for x, y in tiles:
        if grid.terrain[y, x] in (int(Terrain.TREE), int(Terrain.ROCK)):
            eid = int(grid.entity_id[y, x])
            key = eid if eid > 0 else -(y * grid.W + x + 1)
            if key in seen:
                continue
            seen.add(key)
            name = grid.proto_name(x, y)
            secs, _, yields = costs.clearing(name)
            out.append(Clearing(key, x, y, name, secs, yields))
    return tuple(out)


class _Pole(NamedTuple):
    """A pole as the supply and wire rules see it: ``cx, cy`` the centre of its footprint in tile units (a 2x2 pole's centre lies on a tile corner),
    ``s`` the half side of its supply area, ``x, y`` its top-left tile, ``wire`` its wire reach."""
    cx: float
    cy: float
    s: float
    x: int
    y: int
    wire: float


def _own_poles(grid: WorldGrid, kit: CellKit) -> list:
    """Top-left tiles of the own poles on the grid: a pole of w x h tiles marks w x h tiles as pole (row-major scan, one anchor per block)."""
    seen: set = set()
    out = []
    for y, x in zip(*np.nonzero(grid.own == int(Own.POLE))):
        x, y = int(x), int(y)
        if (x, y) in seen:
            continue
        nm = grid.proto_name(x, y)
        w, h = kit.gd.footprints.get(nm, (1, 1)) if nm in kit.gd.poles else (1, 1)
        for j in range(h):
            for i in range(w):
                if grid.in_bounds(x + i, y + j) and int(grid.own[y + j, x + i]) == int(Own.POLE) and grid.proto_name(x + i, y + j) == nm:
                    seen.add((x + i, y + j))
        out.append((x, y))
    return out


def _supply(grid: WorldGrid, kit: CellKit, poles: Iterable, default_supply: float, default_wire: float = 0.0) -> list:
    """``_Pole`` of the given pole anchors (top-left tiles), the supply, wire and footprint read from the pole's prototype name on the grid."""
    out = []
    for x, y in poles:
        nm = grid.proto_name(x, y) if grid.in_bounds(x, y) else None
        if nm in kit.gd.poles:
            w, h = kit.gd.footprints.get(nm, (1, 1))
            out.append(_Pole(x + w / 2, y + h / 2, float(kit.gd.poles[nm]["supply"]), x, y, float(kit.gd.poles[nm]["wire"])))
        else:
            out.append(_Pole(x + 0.5, y + 0.5, default_supply, x, y, default_wire))
    return out


def _powered(ent_rect: tuple, poles: list) -> bool:
    """An entity is supplied when the supply area of a pole overlaps it (strictly: touching edges do not count)."""
    x0, y0, w, h = ent_rect
    return any(x0 + w > p.cx - p.s + _EPS and x0 < p.cx + p.s - _EPS and y0 + h > p.cy - p.s + _EPS and y0 < p.cy + p.s - _EPS for p in poles)


def _coverage(grid: WorldGrid, poles: list) -> np.ndarray:
    cov = np.zeros((grid.H, grid.W), bool)
    for p in poles:
        x0, x1 = math.floor(p.cx - p.s + _EPS), math.ceil(p.cx + p.s - _EPS)
        for y in range(max(0, math.floor(p.cy - p.s + _EPS)), min(grid.H, math.ceil(p.cy + p.s - _EPS))):
            cov[y, max(0, x0):min(grid.W, x1)] = True
    return cov


def _wired(base: list, new: list) -> bool:
    """Every pole of ``new`` is joined to ``base`` by wires (centre to centre, at most the smaller reach of the two), directly or through the others."""
    wired, pending, grew = list(base), list(new), True
    while pending and grew:
        grew = False
        for p in list(pending):
            if any(math.hypot(p.cx - q.cx, p.cy - q.cy) <= min(p.wire, q.wire) + 1e-9 for q in wired):
                wired.append(p)
                pending.remove(p)
                grew = True
    return not pending


def _fuel_ok(kit: CellKit, inserter: str, items: Iterable, pickup_burner: bool = False) -> bool:
    """Does a burner inserter keep itself fuelled?  Yes if it carries an item that burns in its own fuel categories (it refuels from what it moves:
    engine behaviour, no flag), or if its prototype has ``allow_burner_leech`` (the data's flag: it may take fuel from the fuel inventory of the entity it
    picks up from) and ``pickup_burner`` says that entity is a burner machine.  An electric inserter needs no fuel.  [unverified]: whether a burner inserter
    also refuels from a chest or belt it picks from when empty (the wiki says so; no flag, no probe yet), which this rule does NOT assume."""
    if not kit.protos.inserters[inserter]["burner"]:
        return True
    cats = kit.gd.burner_protos.get(inserter, {}).get("fuel_categories", ())
    if any(i in kit.protos.fuel_items.get(c, {}) for c in cats for i in items):
        return True
    return bool(pickup_burner and kit.protos.leech.get(inserter, False))


# ------------------------------------------------------------------------------------------------------------ loads: how many inserters, carrying what
def _pack(need: dict, R: float, mix: bool) -> list:
    """The inserter loads for the items ``need`` (items/s): an item above half an inserter gets ceil(need / R) inserters of its own; with ``mix`` the
    smaller items are packed first-fit into inserters whose rates add up to at most ``R``.  -> [(items, flow)] one entry per inserter."""
    loads, small = [], []
    for it, n in sorted(need.items(), key=lambda kv: (-kv[1], kv[0])):
        if n <= 1e-12:
            continue
        if not mix or n > R / 2 + 1e-12:
            k = max(1, math.ceil(n / R - 1e-9))
            loads += [((it,), n / k)] * k
        else:
            small.append((it, n))
    bins: list = []
    for it, n in small:
        for b in bins:
            if b[1] + n <= R + 1e-9:
                b[0].append(it)
                b[1] += n
                break
        else:
            bins.append([[it], n])
    return loads + [(tuple(b[0]), b[1]) for b in bins]


def _loads(spec: _Spec, u: float, R: float, fuel: str, mix: bool) -> dict:
    need_in = {i: r * u for i, r in spec.inputs.items()}
    need_fuel = {i: r * u for i, r in spec.fuel.items()} if fuel != "free" else {}
    out = {"in": [], "fuel": [], "out": []}
    if fuel == "mixed":
        merged = dict(need_in)
        for i, n in need_fuel.items():
            merged[i] = merged.get(i, 0.0) + n
        out["in"] = _pack(merged, R, mix)
    else:
        out["in"] = _pack(need_in, R, mix)
        out["fuel"] = _pack(need_fuel, R, False)
    out["out"] = _pack({i: r * u for i, r in spec.outputs.items()}, R, mix)
    return out


# ------------------------------------------------------------------------------------------------------------ lines and options
@dataclass(frozen=True)
class _Opt:
    typ: str
    p: Tile            # the inserter's tile
    d: int             # its arena heading
    far: Tile          # pickup tile (inputs) or drop tile (outputs)
    chest: bool        # a chest goes on ``far`` (depot) ; False: an existing port or a tile kept free for a belt
    ents: int
    price: float
    covered: bool      # the inserter's tile is already inside the supply area of a powered pole (or the type needs no power)


class _Line:
    """One line of the machine's perimeter: ``side`` (0 N, 1 E, 2 S, 3 W) and ``col`` along it; one inserter at most stands on it."""

    def __init__(self, side: int, col: int, n: int):
        self.side, self.col, self.n = side, col, n
        self.geom = {"in": [], "out": []}
        self.best: dict = {}


_OUT = ((0, -1), (1, 0), (0, 1), (-1, 0))  # outward vector of side 0 N, 1 E, 2 S, 3 W


def _lines(ax: int, ay: int, w: int, h: int, spec: _Spec, kit: CellKit, types: list, reserved: set) -> list:
    """The perimeter lines of the machine anchored at (ax, ay) and, per line, every geometric option: an inserter of an allowed type at distance 1 to 4
    from the machine whose drop tile (inputs) or pickup tile (outputs) lies on the machine and whose other end lies on the same line."""
    M = {(ax + i, ay + j) for j in range(h) for i in range(w)}
    lines = []
    for side in range(4):
        n = w if side in (0, 2) else h
        ox, oy = _OUT[side]
        for col in range(n):
            if (side, col) in reserved:
                continue
            mx = ax + col if side == 0 or side == 2 else (ax + w - 1 if side == 1 else ax)
            my = ay + col if side == 1 or side == 3 else (ay if side == 0 else ay + h - 1)
            L = _Line(side, col, n)
            for ti, t in enumerate(types):
                pv = kit.protos.inserters[t]
                for k in range(1, 5):
                    p = (mx + ox * k, my + oy * k)
                    for d in range(4):
                        pick, drop = _vtile(p[0], p[1], 1, 1, pv["pickup"], d), _vtile(p[0], p[1], 1, 1, pv["drop"], d)
                        if drop in M and pick not in M and pick != p and _on_line(pick, p, (ox, oy)):
                            L.geom["in"].append((ti, t, k, p, d, pick))
                        if pick in M and drop not in M and drop != p and _on_line(drop, p, (ox, oy)):
                            L.geom["out"].append((ti, t, k, p, d, drop))
            if L.geom["in"] or L.geom["out"]:
                lines.append(L)
    return lines


def _on_line(far: Tile, p: Tile, o: tuple) -> bool:
    dx, dy = far[0] - p[0], far[1] - p[1]
    return (dx * o[1] == dy * o[0]) and (dx * o[0] + dy * o[1] > 0)


def _best_opt(L: _Line, role: str, ground: _Ground, port_tiles, mode: str, cov: np.ndarray | None, kit: CellKit, rate0: float, free_power: bool,
              forbid: frozenset = frozenset()):
    """The cheapest option of a line for ``role`` (in | out): ports (a set of tiles) decide where the far tile may be."""
    best = None
    for ti, t, k, p, d, far in L.geom["out" if role == "out" else "in"]:
        if kit.rates.rate(t) < rate0 - 1e-9:
            continue
        if not ground.ok(*p) or p in forbid or far in forbid:
            continue
        price = ground.price(*p)
        if port_tiles:
            if far not in port_tiles:
                continue
            chest, ents = False, 1
        else:
            if not ground.ok(*far):
                continue
            price += ground.price(*far)
            chest, ents = (mode == "depot"), 1 + (mode == "depot")
        needs_power = kit.protos.inserters[t]["electric"] and not free_power
        covered = (not needs_power) or bool(cov is not None and cov[p[1], p[0]])
        o = _Opt(t, p, d, far, chest, ents, price, covered)
        key = (o.ents, round(o.price, 6), not o.covered, ti, k)
        if best is None or key < best[0]:
            best = (key, o)
    return best[1] if best else None


def _pref(role: str, rel: int) -> int:
    return {"in": (0, 1, 2, 1), "out": (2, 1, 0, 1), "fuel": (1, 0, 1, 2)}[role][rel]


def _assign(lines: list, need: dict, feed: int):
    """Give every role (in, fuel, out) as many lines as it needs, scarcest role first, cheapest lines first (then those whose inserter is already
    powered, then the side preference: ingredients enter on the ``feed`` side, products leave opposite, fuel beside)."""
    free = list(lines)
    chosen = {r: [] for r in need}
    roles = [r for r in need if need[r] > 0]
    elig = {r: [L for L in free if L.best.get("fuel" if r == "fuel" else r)] for r in roles}
    if any(len(elig[r]) < need[r] for r in roles):
        return None
    for r in sorted(roles, key=lambda r: len([L for L in free if L.best.get(r)]) / need[r]):
        pool = [L for L in free if L.best.get(r)]
        if len(pool) < need[r]:
            return None
        pool.sort(key=lambda L: ((L.best[r].ents, round(L.best[r].price, 6)), not L.best[r].covered, _pref(r, (L.side - feed) % 4),
                                 abs(L.col - (L.n - 1) / 2), L.side, L.col))
        take = pool[:need[r]]
        chosen[r] = take
        free = [L for L in free if L not in take]
    return chosen


# ------------------------------------------------------------------------------------------------------------ stamping
def stamp_entities(grid: WorldGrid, entities: Iterable, clearings: Iterable = ()) -> WorldGrid:
    """A copy of ``grid`` with ``entities`` built (own entities on their tiles, poles as poles) and the cleared trees and rocks free."""
    g = grid.copy()
    names = list(g.names)
    for c in clearings:
        m = (g.entity_id == c.entity_id) if c.entity_id > 0 else None
        if m is not None:
            g.terrain[m & ((g.terrain == int(Terrain.TREE)) | (g.terrain == int(Terrain.ROCK)))] = int(Terrain.FREE)
            g.entity_id[m] = 0
            g.proto[m] = -1
        else:
            g.terrain[c.y, c.x] = int(Terrain.FREE)
            g.proto[c.y, c.x] = -1
    for e in entities:
        if e.entity not in names:
            names.append(e.entity)
        for x, y in e.tiles:
            if g.in_bounds(x, y):
                if g.terrain[y, x] in (int(Terrain.TREE), int(Terrain.ROCK)):
                    g.terrain[y, x], g.entity_id[y, x] = int(Terrain.FREE), 0
                g.own[y, x] = int(Own.POLE if e.role == "pole" else Own.OTHER)
                g.proto[y, x] = names.index(e.entity)
    g.names = tuple(names)
    return g


# ------------------------------------------------------------------------------------------------------------ the solver
def _footprint_ok(ground: _Ground, spec: _Spec, ax: int, ay: int):
    tiles = [(ax + i, ay + j) for j in range(spec.h) for i in range(spec.w)]
    if not all(ground.ok(x, y) for x, y in tiles):
        return None
    return tiles, sum(ground.price(x, y, drill=spec.role == "miner") for x, y in tiles)


def _mining_ore(ground: _Ground, spec: _Spec, ax: int, ay: int) -> int:
    r = spec.drill["radius"]
    cx, cy = ax + spec.w / 2, ay + spec.h / 2
    x0, x1 = max(0, math.ceil(cx - r - 0.5 - 1e-9)), min(ground.grid.W - 1, math.floor(cx + r - 0.5 + 1e-9))
    y0, y1 = max(0, math.ceil(cy - r - 0.5 - 1e-9)), min(ground.grid.H - 1, math.floor(cy + r - 0.5 + 1e-9))
    return int(ground.ore[y0:y1 + 1, x0:x1 + 1].sum()) if x1 >= x0 and y1 >= y0 else 0


def _ports_tiles(ports: CellPorts | None, role: str, fuel: str) -> frozenset:
    if ports is None:
        return frozenset()
    pl = {"in": ports.inputs, "out": ports.outputs, "fuel": ports.fuel or (ports.inputs if fuel == "mixed" else ())}[role]
    return frozenset(t for p in pl for t in p.tiles)


def _corridor(grid: WorldGrid, bbox: tuple, occupied: set, prefer: int | None = None) -> tuple:
    """The open side: the strip along one side of the bounding box with the fewest entities on that edge, free and walkable for its whole length."""
    x0, y0, x1, y1 = bbox
    strips = {0: [(x, y0 - 1) for x in range(x0, x1 + 1)], 1: [(x1 + 1, y) for y in range(y0, y1 + 1)],
              2: [(x, y1 + 1) for x in range(x0, x1 + 1)], 3: [(x0 - 1, y) for y in range(y0, y1 + 1)]}
    edge = {0: lambda t: t[1] == y0, 1: lambda t: t[0] == x1, 2: lambda t: t[1] == y1, 3: lambda t: t[0] == x0}
    for s in sorted(strips, key=lambda s: (s != prefer, sum(1 for t in occupied if edge[s](t)), (2, 1, 0, 3).index(s))):
        tl = strips[s]
        if all(grid.in_bounds(x, y) and int(grid.terrain[y, x]) in (int(Terrain.FREE), int(Terrain.ORE)) and int(grid.own[y, x]) == int(Own.NONE)
               and (x, y) not in occupied for x, y in tl):
            return tuple(tl)
    return ()


def plan_cell(kind, site: Tile, ports: CellPorts | None = None, grid: WorldGrid | None = None, stock: Mapping | None = None, *,
              kit: CellKit, mode: str = "depot", radius: int = 0, utilisation: float = 1.0, fuel: str = "separate", mix: bool = True,
              inserters: Iterable = ("inserter",), chest: str = "wooden-chest", pole: str = "small-electric-pole",
              power_sources: Iterable | None = None, power: str = "network", corridor: bool = True, open_side: int | None = None) -> CellPlan:
    """See the module docstring.  ``mode``: ``depot`` (a chest at the far end of each inserter) or ``belt`` (the far tile is kept empty, a ``PortSlot``
    marks it for slice R).  ``utilisation``: the share of the machine's full speed the supply must sustain (the plan lowers it when the perimeter
    cannot hold the inserters, and says so in ``plan.utilisation``).  ``fuel``: ``separate`` (a fuel inserter and chest of its own), ``mixed`` (the fuel
    is one more item of an input chest and rides its inserter) or ``free`` (arenas: nothing is placed).  ``mix``: items whose rates add up to one
    inserter's may share one inserter and chest.  ``inserters``: the inserter types the solver may use, the first is the default and sets the count; a
    later type is used only on a line where the default cannot stand and only if it is at least as fast.  ``power_sources``: tiles of the powered poles
    (default: every own pole of the grid); ``power="free"`` treats everything as powered (bills, arenas with free power).  ``open_side``: the side
    (0 N, 1 E, 2 S, 3 W) where the corridor goes if a free strip exists there (the layout rule sets it).  Raises ``NoCell``."""
    if mode not in ("depot", "belt") or fuel not in ("separate", "mixed", "free") or power not in ("network", "free"):
        raise ValueError("mode is depot|belt, fuel is separate|mixed|free, power is network|free")
    if not 0 < utilisation <= 1.0:
        raise ValueError("utilisation must be in (0, 1]")
    types = list(inserters)
    for t in types:
        if t not in kit.protos.inserters:
            raise NoCell("unsupported", f"no inserter {t!r} in the data")
    if chest not in kit.protos.containers:
        raise NoCell("unsupported", f"no container {chest!r} in the data")
    R = kit.rates.rate(types[0])
    spec = _resolve(kind, kit)
    grid = grid if grid is not None else WorldGrid.empty(max(site[0] + spec.w + 12, 24), max(site[1] + spec.h + 12, 24))
    free_power = power == "free"
    mover = Mover.pole(kit.gd, pole)
    ground = _Ground(grid, kit.costs)
    own_poles = _own_poles(grid, kit) if power_sources is None else [(int(x), int(y)) for x, y in power_sources]   # anchors (top-left tiles)
    sup = _supply(grid, kit, own_poles, mover.supply, mover.wire)
    cov = _coverage(grid, sup) if sup else None
    in_ports, out_ports, fuel_ports = (_ports_tiles(ports, r, fuel) for r in ("in", "out", "fuel"))
    best = None
    reason = "no anchor within the radius holds the machine and its lines"
    anchors = sorted(((site[0] + dx, site[1] + dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)),
                     key=lambda a: (max(abs(a[0] - site[0]), abs(a[1] - site[1])), abs(a[0] - site[0]) + abs(a[1] - site[1]), a[1], a[0]))
    for ax, ay in anchors:
        fp = _footprint_ok(ground, spec, ax, ay)
        if fp is None:
            continue
        mtiles, mprice = fp
        for md in (range(4) if spec.role == "miner" else (0,)):
            if spec.role == "miner":
                if _mining_ore(ground, spec, ax, ay) < 1:
                    reason = "no ore under any anchor within the radius"
                    break
                drop = _vtile(ax, ay, spec.w, spec.h, spec.drill["vec"], md)
                if (ports is not None and out_ports and drop not in out_ports) or (not out_ports and not ground.ok(*drop)) or drop in mtiles:
                    continue
            cur = spec
            res = _eval(spec, kit, ground, grid, (ax, ay), md, mtiles, mprice, types, R, utilisation, fuel, mix, mode, chest, mover, cov, sup,
                        in_ports, out_ports, fuel_ports, free_power, best[1]["n_ent"] if best is not None else INF)
            if isinstance(res, str) and spec.role != "miner":
                first = res
                for hd in range(1, len(spec.fluid_dirs)):          # a fluid machine whose ports are blocked in heading 0 may stand turned (T10); only tried where heading 0 fails
                    cur = copy.copy(spec)
                    cur.fluid_tiles = spec.fluid_dirs[hd]
                    res = _eval(cur, kit, ground, grid, (ax, ay), hd, mtiles, mprice, types, R, utilisation, fuel, mix, mode, chest, mover, cov, sup,
                                in_ports, out_ports, fuel_ports, free_power, best[1]["n_ent"] if best is not None else INF)
                    if not isinstance(res, str):
                        break
                else:
                    res = first
            if isinstance(res, str):
                reason = res
                continue
            key = (-round(res["u"], 9), res["n_ent"], round(res["price"], 6), max(abs(ax - site[0]), abs(ay - site[1])))
            if best is None or key < best[0]:
                best = (key, res, (ax, ay), cur)
        if best is not None and best[0][0] == -round(utilisation, 9) and best[0][2] == 0.0 and not best[1]["poles"]:
            break  # the first perfect anchor: full utilisation, nothing to clear, no pole needed
    if best is None:
        raise NoCell("no_power" if reason.startswith("no pole") else ("unsupported" if reason.startswith("no fuel source") else "no_site"), reason)
    res, anchor = best[1], best[2]
    entities = tuple(res["entities"]) + tuple(res["poles"])
    bill = dict(Counter(e.entity for e in entities))
    st = Stock.of(stock or {}, None)
    if any(st[i] < n for i, n in bill.items()):
        raise NoCell("stock", f"the cell needs {bill}, the stock holds {dict(stock or {})}", bill)
    tiles = {t for e in entities for t in e.tiles}
    ftiles = {(anchor[0] + tx, anchor[1] + ty) for tx, ty in best[3].fluid_tiles}   # the tiles in front of the pipe connections (of the heading chosen) are part of the cell
    reserved = set(tiles) | {s.tile for s in res["slots"]} | ftiles
    xs, ys = [t[0] for t in reserved], [t[1] for t in reserved]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    cor = _corridor(grid, bbox, reserved, open_side) if corridor else ()
    rect = (min([bbox[0]] + [t[0] for t in cor]), min([bbox[1]] + [t[1] for t in cor]),
            max([bbox[2]] + [t[0] for t in cor]), max([bbox[3]] + [t[1] for t in cor]))
    clr = {c.entity_id: c for c in _clearings(grid, kit.costs, tiles | ftiles)}
    for r in res["routes"]:
        for c in r.clearings:
            clr.setdefault(c.entity_id, c)
    notes = list(spec.notes) + res["notes"]
    if corridor and not cor:
        notes.append("no free strip for a corridor on any side")
    cost = sum(kit.costs.piece_price(i) * n if i in kit.costs.values or kit.costs.unit_prices else n for i, n in bill.items()) \
        + sum(kit.costs.clearing(c.proto)[1] for c in clr.values())
    return CellPlan(kind=spec.kind, machine=spec.machine, recipe=spec.recipe or spec.resource, role=spec.role, site=tuple(site), anchor=anchor,
                    entities=entities, slots=tuple(res["slots"]), rect=rect, corridor=cor, bill=bill, utilisation=res["u"],
                    rates={"in": {i: r * res["u"] for i, r in spec.inputs.items()}, "out": {i: r * res["u"] for i, r in spec.outputs.items()},
                           "fuel": {i: r * res["u"] for i, r in spec.fuel.items()} if fuel != "free" else {}},
                    clearings=tuple(clr.values()), pole_routes=tuple(res["routes"]), builder_seconds=sum(c.seconds for c in clr.values()),
                    cost=cost, mode=mode, notes=tuple(notes))


def _eval(spec, kit, ground, grid, anchor, md, mtiles, mprice, types, R, u0, fuel, mix, mode, chest, mover, cov, sup, in_ports, out_ports, fuel_ports,
          free_power, bound):
    """The best plan for one machine position, or a reason string."""
    ax, ay = anchor
    w, h = spec.w, spec.h
    for tx, ty in spec.fluid_tiles:   # a pipe has to stand on the tile in front of each connection: it must be inside the grid and buildable
        if not ground.ok(ax + tx, ay + ty):
            return f"the tile {(ax + tx, ay + ty)} in front of a fluid connection is outside the grid or cannot be built on"
    reserved = set()
    for tx, ty in spec.fluid_tiles:  # a pipe will need the tile in front of the connection: no inserter line through it
        if ty == -1:
            reserved.add((0, tx))
        elif tx == w:
            reserved.add((1, ty))
        elif ty == h:
            reserved.add((2, tx))
        elif tx == -1:
            reserved.add((3, ty))
    lines = _lines(ax, ay, w, h, spec, kit, types, reserved)
    drop = None
    forbid = frozenset()
    if spec.role == "miner":  # the drill drops straight onto one tile: no inserter or chest may use it
        drop = _vtile(ax, ay, w, h, spec.drill["vec"], md)
        forbid = frozenset({drop})
    for L in lines:
        L.best = {r: _best_opt(L, r, ground, {"in": in_ports, "out": out_ports, "fuel": fuel_ports}[r], mode, cov, kit, R, free_power, forbid)
                  for r in ("in", "out", "fuel")}
    # candidate utilisations: the requested one and every point where an item needs one more inserter
    cands = {u0}
    for d in (spec.inputs, spec.outputs, spec.fuel):
        for r in d.values():
            if r > 0:
                for k in range(1, math.ceil(r * u0 / R - 1e-9) + 1):
                    cands.add(min(u0, k * R / r))
    plan_ = None
    for u in sorted(cands, reverse=True):
        loads = _loads(spec, u, R, fuel, mix)
        if spec.role == "miner":
            loads["out"] = []  # a drill drops its ore onto its own drop tile
        need = {"in": len(loads["in"]), "fuel": len(loads["fuel"]), "out": len(loads["out"])}
        sels = [(f, _assign(lines, need, f)) for f in range(4)]
        sels = [(f, s) for f, s in sels if s is not None]
        if sels:
            plan_ = (u, loads, sels)
            break
    if plan_ is None:
        return "the perimeter of the machine cannot hold even the fewest inserters, or a port is out of reach"
    u, loads, sels = plan_
    best = None
    seen = set()
    nofuel = False
    for feed, chosen in sels:
        ents, slots, extra_tiles = _entities(spec, kit, chosen, loads, chest, mode, anchor, md, drop, out_ports, ground, fuel)
        if fuel != "free" and any(e.role in ("input", "output", "fuel") and not _fuel_ok(kit, e.entity, e.items, e.role == "output" and spec.machine in kit.gd.burner_protos)
                                  for e in ents):
            nofuel = True   # a burner inserter that carries nothing it can burn has no fuel source
            continue
        sig = tuple(sorted((e.entity, e.x, e.y, e.direction) for e in ents))
        if sig in seen:
            continue
        seen.add(sig)
        poles, routes, note = [], [], []
        if not free_power:
            if len(ents) + (1 if any(_electric(e.entity, kit) and not _powered((e.x, e.y, e.w, e.h), sup) for e in ents) else 0) > bound:
                continue  # even one pole more makes it larger than the best plan so far
            try:
                poles, routes = _power(grid, ents, kit, mover, sup, [s.tile for s in slots if not s.chest] + [(ax + tx, ay + ty) for tx, ty in spec.fluid_tiles])
            except NoRoute:  # no_power or no_path: this selection cannot be powered, try the next feed side
                continue
        price = mprice + sum(ground.price(*t) for t in extra_tiles) + sum(r.cost for r in routes)
        n_ent = len(ents) + len(poles)
        key = (n_ent, round(price, 6))
        if best is None or key < best[0]:
            best = (key, {"u": u, "entities": ents, "slots": slots, "poles": poles, "routes": routes, "n_ent": n_ent, "price": price,
                          "notes": note})
    if best is None:
        return "no fuel source for a burner inserter of the cell (it carries nothing it can burn)" if nofuel else "no pole line reaches the cell"
    return best[1]


def _entities(spec, kit, chosen, loads, chest, mode, anchor, md, drop, out_ports, ground, fuel):
    ax, ay = anchor
    cw, ch = kit.protos.containers[chest]
    ents = [CellEntity(spec.machine, ax, ay, md if (spec.role == "miner" or spec.fluid_dirs) else 0, "machine", spec.w, spec.h)]
    slots, extra, k = [], [], 0
    for role, lines in chosen.items():
        ld = loads[role]
        for L, (items, flow) in zip(lines, ld):
            o = L.best[role]
            erole = {"in": "input", "fuel": "fuel", "out": "output"}[role]
            ents.append(CellEntity(o.typ, o.p[0], o.p[1], o.d, erole, 1, 1, tuple(items), float(flow), k))
            extra.append(o.p)
            if o.chest:
                ents.append(CellEntity(chest, o.far[0], o.far[1], 0, {"in": "chest-in", "fuel": "chest-fuel", "out": "chest-out"}[role], cw, ch,
                                       tuple(items), float(flow), k))
            if o.chest or mode == "belt":
                extra.append(o.far)
            slots.append(PortSlot({"in": "in", "fuel": "fuel", "out": "out"}[role], o.far, o.p, tuple(items), float(flow), o.chest))
            k += 1
    if spec.role == "miner":
        items = tuple(spec.outputs)
        flow = sum(spec.outputs.values())
        if out_ports:
            slots.append(PortSlot("out", drop, None, items, float(flow), False))
        elif mode == "depot":
            ents.append(CellEntity(chest, drop[0], drop[1], 0, "chest-out", cw, ch, items, float(flow), k))
            slots.append(PortSlot("out", drop, None, items, float(flow), True))
            extra.append(drop)
        else:
            slots.append(PortSlot("out", drop, None, items, float(flow), False))
            extra.append(drop)
    return ents, slots, extra


def _power(grid, ents, kit, mover, sup, banned=()):
    """Poles for the electric entities that no pole of the network supplies: the router's pole line, greedy, farthest entity first.  ``banned``: tiles
    that stay empty (the far ends of belt-mode lines)."""
    elec = [e for e in ents if _electric(e.entity, kit)]
    net = list(sup)
    if not any(not _powered((e.x, e.y, e.w, e.h), net) for e in elec):
        return [], []
    if not net:
        raise NoCell("no_power", "no powered pole on the grid to connect to")
    g = stamp_entities(grid, ents)
    new, routes = [], []
    while True:
        unc = [e for e in elec if not _powered((e.x, e.y, e.w, e.h), net)]
        if not unc:
            if not _wired(list(sup), net[len(sup):]):   # the router measures wires between tiles; the rule here between footprint centres
                raise NoCell("no_power", "a new pole is out of wire reach of the network (measured between pole centres)")
            return new, routes
        e = max(unc, key=lambda e: min(math.hypot(e.x + e.w / 2 - p.cx, e.y + e.h / 2 - p.cy) for p in net))
        r = find_pole_line(g, mover, [(p.x, p.y) for p in net], e.tiles, costs=kit.costs, banned=banned)
        if not r.pieces:
            raise NoCell("no_power", "the router reports the entity as covered but the supply rule does not")
        routes.append(r)
        for pc in r.pieces:
            pe = CellEntity(pc.entity, pc.x, pc.y, 0, "pole", 1, 1)
            new.append(pe)
            net.append(_Pole(pc.x + 0.5, pc.y + 0.5, mover.supply, pc.x, pc.y, mover.wire))
        g = stamp_entities(g, [CellEntity(pc.entity, pc.x, pc.y, 0, "pole") for pc in r.pieces], r.clearings)


def _electric(entity: str, kit: CellKit) -> bool:
    if entity in kit.gd.machines:
        return kit.gd.machines[entity].energy_source == "electric"
    return bool(kit.protos.inserters.get(entity, {}).get("electric"))


# ------------------------------------------------------------------------------------------------------------ bills
def kind_bill(kind, kit: CellKit, **kw) -> dict:
    """The bill of one cell of ``kind`` on an empty grid with free power (no poles): item -> count, from a real plan, plus the plan's utilisation."""
    kw.setdefault("power", "free")
    p = plan_cell(kind, (6, 6), None, WorldGrid.empty(40, 40), None, kit=kit, **kw)
    return {"bill": p.bill, "utilisation": p.utilisation, "n_inserters": p.n_inserters, "n_entities": p.n_entities}


# ------------------------------------------------------------------------------------------------------------ validation
def _capacity_errors(label: str, need: dict, caps: list) -> list:
    """Can inserters ``caps`` = [(items they carry, measured rate)] move ``need`` = {item: items/s}?  An inserter's rate is shared by every item it
    carries (a mixed inserter is NOT worth its full rate to each item).  Feasible iff for every set S of items the inserters that carry any item of
    S can move at least the sum of S's needs (Hall's condition of the transport problem); the smallest violated set is reported."""
    items = sorted(i for i, n in need.items() if n > 1e-12)
    if len(items) > 16:   # too many sets to list: the total is the only bound checked
        want, have = sum(need[i] for i in items), sum(c for _, c in caps)
        return [f"{label}: {have:.3f}/s of inserters for {want:.3f}/s needed"] if have + 1e-6 < want else []
    for mask in sorted(range(1, 1 << len(items)), key=lambda m: (bin(m).count("1"), m)):
        sel = {items[k] for k in range(len(items)) if mask >> k & 1}
        want = sum(need[i] for i in sel)
        have = sum(c for its, c in caps if sel & set(its))
        if have + 1e-6 < want:
            return [f"{label} {sorted(sel)}: the inserters that carry them can move {have:.3f}/s for {want:.3f}/s needed"]
    return []


def _fluid_port_tiles(mach: CellEntity, kit: CellKit) -> set:
    """The tiles in front of the machine's pipe connections, from the data's fluid boxes, the machine's own footprint and its DIRECTION (the data gives
    the connections for north; they turn clockwise with the machine, by a complex-number turn, not the planner's ``_rot``).  The planner's helper is not used."""
    out: set = set()
    cx, cy = mach.x + mach.w / 2, mach.y + mach.h / 2
    d = mach.direction % 4
    for b in kit.gd.fluid_boxes.get(mach.entity, ()):
        for c in b.connections:
            pos = c.position or (c.positions[0] if c.positions else None)
            if not pos:
                continue
            z = complex(pos[0], pos[1]) * (1j ** d)
            px, py = round(z.real, 9), round(z.imag, 9)
            dvx, dvy = ((0, -1), (1, 0), (0, 1), (-1, 0))[(c.direction + d) % 4]
            for qx, qy in ((px, py), (px + dvx, py + dvy)):
                tx, ty = math.floor(cx + qx), math.floor(cy + qy)
                col, row = mach.x <= tx < mach.x + mach.w, mach.y <= ty < mach.y + mach.h
                if (not (col and row)) and (col or row) and mach.x - 1 <= tx <= mach.x + mach.w and mach.y - 1 <= ty <= mach.y + mach.h:
                    out.add((tx, ty))
    return out


def validate_cell(grid: WorldGrid, plan: CellPlan, kit: CellKit, *, ports: CellPorts | None = None, power_sources: Iterable | None = None,
                  stock: Mapping | None = None, power: str = "network", inserters: Iterable | None = None, fuel: str = "separate") -> list:
    """An independent check of a finished plan from its entities alone (not from the search): footprints on free ground or on listed clearings, no
    shared tile, every pickup and drop tile of every inserter (from the prototype vectors) lands on the machine, a chest or a port, every electric
    entity is in the supply area of a pole that is wired to the network, no inserter carries more than the measured rate, every input and output
    has enough inserter capacity at ``plan.utilisation``, the reserved rectangle holds everything and the bill matches.  [] means valid."""
    errs: list = []
    gd, pr = kit.gd, kit.protos
    ents = list(plan.entities)
    if not ents or ents[0].role != "machine":
        return ["the first entity is not the machine"]
    mach = ents[0]
    mp = gd.machines.get(mach.entity)
    if mp is None:
        return [f"unknown machine {mach.entity}"]
    if (mach.w, mach.h) != (mp.tile_width, mp.tile_height):
        errs.append(f"machine footprint {(mach.w, mach.h)} differs from the prototype {(mp.tile_width, mp.tile_height)}")
    used: dict = {}
    cleared = {c.entity_id for c in plan.clearings}
    W = grid.W
    for e in ents:
        for x, y in e.tiles:
            if not grid.in_bounds(x, y):
                errs.append(f"{e.entity} at {(x, y)} is outside the grid")
                continue
            t = int(grid.terrain[y, x])
            if t in _BAD:
                errs.append(f"{e.entity} at {(x, y)} stands on {Terrain(t).name.lower()}")
            if int(grid.own[y, x]) != int(Own.NONE):
                errs.append(f"{e.entity} at {(x, y)} stands on an own entity")
            if t in (int(Terrain.TREE), int(Terrain.ROCK)):
                eid = int(grid.entity_id[y, x])
                if (eid if eid > 0 else -(y * W + x + 1)) not in cleared:
                    errs.append(f"{e.entity} at {(x, y)} stands on an uncleared tree or rock")
            if (x, y) in used:
                errs.append(f"tile {(x, y)} is used by {used[(x, y)]} and {e.entity}")
            used[(x, y)] = e.entity
    chest_at = {e.tiles[0]: e for e in ents if e.role.startswith("chest")}
    mtiles = set(mach.tiles)
    port_in = {t for p in (ports.inputs if ports else ()) for t in p.tiles} | {t for p in (ports.fuel if ports else ()) for t in p.tiles}
    port_out = {t for p in (ports.outputs if ports else ()) for t in p.tiles}
    reserved_far = {s.tile for s in plan.slots}
    spec = None
    try:
        spec = _resolve(plan.kind, kit)
    except NoCell as e:
        errs.append(f"the kind does not resolve: {e}")
    for e in ents:
        if e.role in ("input", "output", "fuel"):
            pv = pr.inserters.get(e.entity)
            if pv is None:
                errs.append(f"unknown inserter {e.entity}")
                continue
            pick, drop = _vtile_check(e.x, e.y, 1, 1, pv["pickup"], e.direction), _vtile_check(e.x, e.y, 1, 1, pv["drop"], e.direction)
            far = pick if e.role != "output" else drop
            near = drop if e.role != "output" else pick
            if near not in mtiles:
                errs.append(f"{e.role} inserter at {(e.x, e.y)} does not touch the machine ({near})")
            ok_far = (far in chest_at and chest_at[far].items == e.items) or far in (port_out if e.role == "output" else port_in) \
                or (plan.mode == "belt" and far in reserved_far and far not in used)
            if not ok_far:
                errs.append(f"{e.role} inserter at {(e.x, e.y)} reaches {far}: no chest, port or reserved belt end there")
            if far in mtiles:
                errs.append(f"{e.role} inserter at {(e.x, e.y)} has its far end on the machine")
            rate = kit.rates.rate(e.entity)
            if e.flow > rate + 1e-6:
                errs.append(f"inserter at {(e.x, e.y)} must carry {e.flow:.3f}/s, its measured rate is {rate}")
            if pv["burner"] and fuel != "free":   # a burner inserter must be able to refuel itself: carry an item it burns, or leech from a burner machine it picks from (fuel="free": arenas that give every fuel for free)
                cats = set(gd.burner_protos.get(e.entity, {}).get("fuel_categories", ()))
                burns = {it for it, f in gd.fuel_items.items() if cats & set(f["categories"])}
                leeches = bool(pr.leech.get(e.entity, False)) and e.role == "output" and mach.entity in gd.burner_protos
                if not (burns & set(e.items) or leeches):
                    errs.append(f"burner inserter at {(e.x, e.y)} has no fuel source (carries {e.items}, leech flag {pr.leech.get(e.entity, False)}, picks from {near if e.role == 'output' else far})")
    # flows: the capacity of the inserters (their measured rates, not the plan's own ``flow``) must cover the machine's need at ``plan.utilisation``;
    # an inserter's rate is shared by all the items it carries
    if spec is not None:
        u = plan.utilisation
        need_in = {i: r * u for i, r in spec.inputs.items()}
        if fuel != "free":                                  # the fuel need comes from the machine's own data, never from the plan
            for i, r in spec.fuel.items():
                need_in[i] = need_in.get(i, 0.0) + r * u
        errs += _capacity_errors("input (and fuel)", need_in, [(e.items, kit.rates.rate(e.entity)) for e in ents if e.role in ("input", "fuel") and e.entity in pr.inserters])
        if spec.role != "miner":
            errs += _capacity_errors("output", {i: r * u for i, r in spec.outputs.items()},
                                     [(e.items, kit.rates.rate(e.entity)) for e in ents if e.role == "output" and e.entity in pr.inserters])
        if spec.role == "miner":
            drop = _vtile_check(mach.x, mach.y, mach.w, mach.h, spec.drill["vec"], mach.direction)
            if not (drop in chest_at or drop in port_out or (plan.mode == "belt" and drop in reserved_far)):
                errs.append(f"the drill drops onto {drop}: no chest or port there")
            x0 = math.ceil(mach.x + mach.w / 2 - spec.drill["radius"] - 0.5 - 1e-9)
            x1 = math.floor(mach.x + mach.w / 2 + spec.drill["radius"] - 0.5 + 1e-9)
            y0 = math.ceil(mach.y + mach.h / 2 - spec.drill["radius"] - 0.5 - 1e-9)
            y1 = math.floor(mach.y + mach.h / 2 + spec.drill["radius"] - 0.5 + 1e-9)
            if not any(grid.in_bounds(x, y) and int(grid.terrain[y, x]) == int(Terrain.ORE) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)):
                errs.append("no ore in the mining area of the drill")
    rec = gd.recipes.get(plan.recipe) if plan.recipe else None
    if rec is not None and any(i in gd.items and gd.items[i].is_fluid for i in list(rec.ingredients) + list(rec.products)):
        for (x, y) in sorted(_fluid_port_tiles(mach, kit)):   # a pipe has to stand in front of each connection
            if not grid.in_bounds(x, y):
                errs.append(f"the tile {(x, y)} in front of a fluid connection is outside the grid")
                continue
            t = int(grid.terrain[y, x])
            if t in _BAD:
                errs.append(f"the tile {(x, y)} in front of a fluid connection is {Terrain(t).name.lower()}")
            if int(grid.own[y, x]) != int(Own.NONE):
                errs.append(f"the tile {(x, y)} in front of a fluid connection is taken by an own entity")
            if (x, y) in used:
                errs.append(f"the tile {(x, y)} in front of a fluid connection is built over")
            if t in (int(Terrain.TREE), int(Terrain.ROCK)) and (int(grid.entity_id[y, x]) if int(grid.entity_id[y, x]) > 0 else -(y * W + x + 1)) not in cleared:
                errs.append(f"the tile {(x, y)} in front of a fluid connection holds an uncleared tree or rock")
            if not (plan.rect[0] <= x <= plan.rect[2] and plan.rect[1] <= y <= plan.rect[3]):
                errs.append(f"the tile {(x, y)} in front of a fluid connection is outside the reserved rectangle {plan.rect}")
    # power: supply areas and wires from the pole prototypes' real footprints (a pole is w x h tiles, its centre the centre of that footprint)
    if power == "network":
        def pole_at(x, y, nm):
            if nm in gd.poles:
                w, h = gd.footprints.get(nm, (1, 1))
                return (x + w / 2, y + h / 2, float(gd.poles[nm]["supply"]), float(gd.poles[nm]["wire"]))
            return (x + 0.5, y + 0.5) + min((float(v["supply"]), float(v["wire"])) for v in gd.poles.values()) if gd.poles else (x + 0.5, y + 0.5, 0.0, 0.0)
        if power_sources is None:
            marked, taken, srcs = {(int(x), int(y)) for y, x in zip(*np.nonzero(grid.own == int(Own.POLE)))}, set(), []
            for (x, y) in sorted(marked, key=lambda t: (t[1], t[0])):
                if (x, y) in taken:
                    continue
                nm = grid.proto_name(x, y)
                fw, fh = gd.footprints.get(nm, (1, 1)) if nm in gd.poles else (1, 1)
                taken |= {(x + i, y + j) for j in range(fh) for i in range(fw) if (x + i, y + j) in marked and grid.proto_name(x + i, y + j) == nm}
                srcs.append((x, y))
        else:
            srcs = [(int(x), int(y)) for x, y in power_sources]
        wired = [pole_at(x, y, grid.proto_name(x, y) if grid.in_bounds(x, y) else None) for x, y in srcs]
        newp = [e for e in ents if e.role == "pole"]
        for e in newp:
            if e.entity in gd.footprints and (e.w, e.h) != gd.footprints[e.entity]:
                errs.append(f"pole {e.entity} at {(e.x, e.y)} is listed as {(e.w, e.h)} tiles, the prototype is {gd.footprints[e.entity]}")
        pending = [pole_at(e.x, e.y, e.entity) + ((e.x, e.y),) for e in newp if e.entity in gd.poles]
        if len(pending) != len(newp):
            errs.append("a pole of the plan is not an electric pole of the data")
        wired = [p + (None,) for p in wired]
        grew = True
        while pending and grew:
            grew = False
            for p in list(pending):
                if any(math.hypot(p[0] - q[0], p[1] - q[1]) <= min(p[3], q[3]) + 1e-9 for q in wired):
                    wired.append(p)
                    pending.remove(p)
                    grew = True
        if pending:
            errs.append(f"poles {[p[4] for p in pending]} are not wired to the network")
        for e in ents:
            if _electric(e.entity, kit):
                if not any(tx + 1 > p[0] - p[2] + 1e-9 and tx < p[0] + p[2] - 1e-9 and ty + 1 > p[1] - p[2] + 1e-9 and ty < p[1] + p[2] - 1e-9
                           for tx, ty in e.tiles for p in wired):
                    errs.append(f"{e.entity} at {(e.x, e.y)} is not in the supply area of a powered pole")
    # bill, rect, corridor, stock
    if dict(Counter(e.entity for e in ents)) != plan.bill:
        errs.append(f"the bill {plan.bill} differs from the entities {dict(Counter(e.entity for e in ents))}")
    x0, y0, x1, y1 = plan.rect
    for e in ents:
        for x, y in e.tiles:
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                errs.append(f"{e.entity} at {(x, y)} is outside the reserved rectangle {plan.rect}")
    for t in plan.corridor:
        if not (x0 <= t[0] <= x1 and y0 <= t[1] <= y1) or t in used or not grid.in_bounds(*t) or int(grid.own[t[1], t[0]]) != int(Own.NONE) \
                or int(grid.terrain[t[1], t[0]]) not in (int(Terrain.FREE), int(Terrain.ORE)):
            errs.append(f"corridor tile {t} is not free")
    for s in plan.slots:
        if not (x0 <= s.tile[0] <= x1 and y0 <= s.tile[1] <= y1):
            errs.append(f"port tile {s.tile} is outside the reserved rectangle")
    if stock is not None:
        st = Stock.of(stock, None)
        for i, n in plan.bill.items():
            if st[i] < n:
                errs.append(f"the stock holds {st[i]} {i}, the plan needs {n}")
    return errs
