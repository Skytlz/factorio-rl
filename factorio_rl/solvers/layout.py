"""Where the next cell goes (docs/SCRIPTED_EXECUTOR.md section 8.2 slice J, docs/SOLVER_CELLS.md).

INTERFACE (fixed by the first commit of slice J).

    lay = CellLayout(grid, kit, origin=(x, y), axis="x", aisle=1)
    plan = lay.plan_next(kind, stock=stock, ports=None)    # CellPlan on lay.grid, which then holds the cell; raises NoCell
    lay.cells                                              # the plans in the order they were placed
    lay.grid                                               # the WorldGrid with every placed cell stamped as own entities
    stamp(grid, plan, kit) -> WorldGrid                    # a grid after one plan is built (cleared obstacles free, entities own)

The rule (**[designed]**): cells stand in rows along ``axis``; a cell's reserved rectangle (placements plus an open-side corridor) never overlaps
another cell's; the next site is the first free slot along the current row at the pitch of the rectangles, then up to ``max_skip`` later slots
(terrain), then the next row, which is mirrored so that two rows share one aisle of ``aisle`` tiles.  Deterministic.
"""
from __future__ import annotations

from typing import Mapping

from .cells import CellKit, CellPlan, CellPorts, NoCell
from .grid import WorldGrid


def stamp(grid: WorldGrid, plan: CellPlan, kit: CellKit) -> WorldGrid:
    """A copy of ``grid`` after ``plan`` is built."""
    raise NotImplementedError("slice J: implemented in the next commit")


class CellLayout:
    def __init__(self, grid: WorldGrid, kit: CellKit, *, origin: tuple = (0, 0), axis: str = "x", aisle: int = 1, max_skip: int = 6, **plan_kw):
        self.grid, self.kit, self.origin, self.axis, self.aisle, self.max_skip = grid, kit, origin, axis, aisle, max_skip
        self.plan_kw = plan_kw
        self.cells: list = []

    def plan_next(self, kind, stock: Mapping | None = None, ports: CellPorts | None = None) -> CellPlan:
        raise NotImplementedError("slice J: implemented in the next commit")
