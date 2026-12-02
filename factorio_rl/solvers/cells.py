"""Cell solvers: the layout of one machine with its inserters, depot chests, fuel feed and poles on a ``WorldGrid``
(docs/SCRIPTED_EXECUTOR.md section 8.2 slice J, docs/SOLVER_CELLS.md).

INTERFACE (this is what slice R and the executor slices build on; the first commit of slice J fixes it).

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
  that many tiles (Chebyshev) from the site and keep the cheapest valid plan.
* ``ports``: ``None`` (depot mode: a chest at the far end of every inserter) or a ``CellPorts`` naming existing things (a chest, a belt tile,
  another machine) that the inserters must pick from or drop into; no chest is placed for a port.
* ``stock``: ``{item: count}``, items not listed are unlimited (as the router).  A cell that needs more than the stock raises
  ``NoCell("stock", needs={item: count})``: the executor crafts the difference.
* Coordinates are grid coordinates; a machine's ``(x, y)`` is its top-left tile, headings are the arena's (0 N, 1 E, 2 S, 3 W).  How a plan becomes
  game placements (centres, ``can_place_entity``) is slice E3 / E4, not this module.

Nothing here reads, starts or needs the game.  Every number comes from the prototypes (``CellProtos``, ``GameData``) or from
``solvers/data/rates.json`` (measured, with its source).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from ..gamedata.model import GameData
from .costs import CostModel
from .grid import WorldGrid
from .router import Clearing, NoRoute, Route

Tile = tuple  # (x, y) in grid coordinates

DATA_DIR = Path(__file__).with_name("data")


class NoCell(NoRoute):
    """No cell.  ``code``: ``unsupported`` (a kind this module does not lay out, with the reason), ``no_site`` (no valid layout within the radius),
    ``no_power`` (no pole line reaches the cell), ``no_ports`` (the given ports cannot be served), ``stock`` (a plan exists with more items than
    held; ``needs`` is the whole bill, item -> count, so the executor knows what to craft).  A ``NoRoute`` so that one ``except`` serves the router."""


@dataclass(frozen=True)
class Port:
    """An existing thing that a cell reads from or writes to: ``tiles`` are the tiles of a chest, a belt end or another machine.  The inserter's
    far tile (pickup for an input, drop for an output) must lie on ``tiles``.  ``item`` None: any item."""
    tiles: frozenset
    item: str | None = None
    kind: str = "chest"  # informational: chest | belt | machine


@dataclass(frozen=True)
class CellPorts:
    """Existing ends for the three flows of a cell; an empty tuple means depot mode for that flow (the solver places its own chests).  Fuel
    given no ports shares the ``inputs`` ports when ``fuel='mixed'`` (the fuel rides the input inserter) and gets its own chest otherwise."""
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
    depot mode, left empty in ``mode='belt'``), ``inserter`` the inserter's tile, ``kind`` ``in`` / ``out`` / ``fuel``."""
    kind: str
    tile: Tile
    inserter: Tile
    items: tuple
    rate: float
    chest: bool = True


@dataclass(frozen=True)
class CellPlan:
    """The result of ``plan_cell``.  ``entities`` are in building order (machine first, then inserters, chests, poles last).  ``rect`` is the
    reserved rectangle ``(x0, y0, x1, y1)`` inclusive that holds every entity and the corridor; ``corridor`` the free tiles kept for the courier
    or a belt on the open side.  ``bill`` counts every item the cell consumes (machine, inserters, chests, poles).  ``utilisation`` is the share of
    the machine's full speed that the planned inserters sustain (1.0 when the perimeter holds them all).  ``rates`` are items per second at that
    utilisation: ``{"in": {...}, "out": {...}, "fuel": {...}}``."""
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

    def placements(self, grid: WorldGrid | None = None) -> list:
        """The arena encoding ``(entity, x, y, direction, variant)`` in building order; world tiles if ``grid`` is given."""
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(e.entity, e.x + ox, e.y + oy, e.direction, None) for e in self.entities]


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


class CellKit:
    """Everything a solver reads: ``gd`` (``GameData``), ``protos`` (``CellProtos``: inserters, fuel, ammo, vectors), ``rates`` and ``costs``."""

    def __init__(self, gd: GameData, protos, rates: Rates, costs: CostModel):
        self.gd, self.protos, self.rates, self.costs = gd, protos, rates, costs

    @classmethod
    def from_raw(cls, raw: dict, *, rates: Rates | None = None, costs: CostModel | None = None, **cost_kw) -> "CellKit":
        raise NotImplementedError("slice J: implemented in the next commit")

    @classmethod
    def load(cls, dump: str | Path | None = None, **cost_kw) -> "CellKit":
        raise NotImplementedError("slice J: implemented in the next commit")


def plan_cell(kind, site: Tile, ports: CellPorts | None = None, grid: WorldGrid | None = None, stock: Mapping | None = None, *,
              kit: CellKit, mode: str = "depot", radius: int = 0, utilisation: float = 1.0, fuel: str = "separate", mix: bool = True,
              inserters: Iterable = ("inserter",), chest: str = "wooden-chest", pole: str = "small-electric-pole",
              power_sources: Iterable | None = None, corridor: bool = True) -> CellPlan:
    """See the module docstring.  ``mode``: ``depot`` (a chest at the far end of each inserter) or ``belt`` (the far tile is left empty, a
    ``PortSlot`` marks it for slice R).  ``utilisation``: the share of the machine's full speed the supply must sustain (the plan lowers it when the
    perimeter cannot hold the inserters, and says so in ``plan.utilisation``).  ``fuel``: ``separate`` (a fuel inserter and chest of its own), ``mixed``
    (the fuel is one more item of an input chest and rides its inserter) or ``free`` (arenas: nothing is placed).  ``mix``: items whose rates add
    up to one inserter's may share one inserter and chest.  ``inserters``: the inserter types the solver may use (the first is the default).
    ``power_sources``: tiles of the powered poles (default: every own pole of the grid).  Raises ``NoCell``."""
    raise NotImplementedError("slice J: implemented in the next commit")


def validate_cell(grid: WorldGrid, plan: CellPlan, kit: CellKit, *, ports: CellPorts | None = None, power_sources: Iterable | None = None,
                  stock: Mapping | None = None) -> list:
    """An independent check of a finished plan from its entities alone (not from the search): footprints on free ground or on clearings, no shared
    tile, every pickup and drop tile of every inserter from the prototype vectors lands on the machine, a chest or a port, every electric entity is
    in the supply area of a pole of the network, the reserved rectangle holds everything, the bill matches the entities.  [] means valid."""
    raise NotImplementedError("slice J: implemented in the next commit")
