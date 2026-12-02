"""Where the next cell goes (docs/SCRIPTED_EXECUTOR.md section 8.2 slice J, docs/SOLVER_CELLS.md).

INTERFACE (fixed by the first commit of slice J).

    lay = CellLayout(grid, kit, origin=(x, y), axis="x", max_skip=6)
    plan = lay.plan_next(kind, stock=stock, ports=None)    # CellPlan on lay.grid, which then holds the cell; raises NoCell
    lay.cells                                              # the plans in the order they were placed
    lay.grid                                               # the WorldGrid with every placed cell stamped as own entities
    stamp(grid, plan, kit) -> WorldGrid                    # a grid after one plan is built (cleared obstacles free, entities own)

The rule (**[designed]**): cells stand in rows along ``axis``.  Each cell's reserved rectangle (every placement plus a one tile corridor strip on the
open side) is kept apart from every other cell's.  The next cell takes the first slot along the current row at the end of the last rectangle; if
the plan fails or its rectangle meets an earlier one (terrain, water, an own entity) the cursor moves on by two tiles, at most ``max_skip`` times;
then the next row starts below the tallest rectangle of this one, and rows alternate their open side (south, north, south ...) so that a pair
of rows shares one aisle of two strips.  A row ends at ``row_width`` tiles.  Later cells see the poles of earlier ones as the network, so a pole
is built once and shared.  Deterministic: the same grid, kit and kinds give the same layout.
"""
from __future__ import annotations

from typing import Mapping

from .cells import CellKit, CellPlan, CellPorts, NoCell, plan_cell, stamp_entities
from .grid import WorldGrid


def stamp(grid: WorldGrid, plan: CellPlan, kit: CellKit | None = None) -> WorldGrid:
    """A copy of ``grid`` after ``plan`` is built: the cell's entities are own entities (poles as poles), cleared trees and rocks are free."""
    return stamp_entities(grid, plan.entities, plan.clearings)


def _meets(a: tuple, b: tuple) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


class CellLayout:
    def __init__(self, grid: WorldGrid, kit: CellKit, *, origin: tuple = (0, 0), axis: str = "x", max_skip: int = 6, margin: int = 4,
                 row_width: int = 48, max_rows: int = 8, **plan_kw):
        if axis not in ("x", "y"):
            raise ValueError("axis is x or y")
        self.grid, self.kit, self.origin, self.axis, self.max_skip, self.margin = grid, kit, origin, axis, max_skip, margin
        self.row_width, self.max_rows, self.plan_kw = row_width, max_rows, plan_kw
        self.cells: list = []
        self.rects: list = []
        self._row, self._cur, self._edge, self._row_end = 0, 0, 0, 0   # row index, cursor along the axis, start of the row across, its far end

    # -- the grid frame: (u, v) = (along the row, across rows) -> (x, y)
    def _xy(self, u: int, v: int) -> tuple:
        return (self.origin[0] + u, self.origin[1] + v) if self.axis == "x" else (self.origin[0] + v, self.origin[1] + u)

    def _side(self) -> int:
        # rows alternate their open side so that two rows share one aisle: x rows open south then north, y rows open east then west
        return (2, 0)[self._row % 2] if self.axis == "x" else (1, 3)[self._row % 2]

    def plan_next(self, kind, stock: Mapping | None = None, ports: CellPorts | None = None) -> CellPlan:
        rows_tried = 0
        while rows_tried < self.max_rows:
            skips = 0
            while skips <= self.max_skip and self._cur < self.row_width:
                site = self._xy(self._cur + self.margin, self._edge + self.margin)
                try:
                    plan = plan_cell(kind, site, ports, self.grid, stock, kit=self.kit, open_side=self._side(), **self.plan_kw)
                    plan = self._tighten(kind, stock, ports, plan)
                except NoCell as e:
                    if e.code in ("stock", "unsupported"):
                        raise
                    skips += 1
                    self._cur += 2
                    continue
                hit = [r for r in self.rects if _meets(plan.rect, r)]
                out_of_grid = not (0 <= plan.rect[0] and 0 <= plan.rect[1] and plan.rect[2] < self.grid.W and plan.rect[3] < self.grid.H)
                if hit or out_of_grid:
                    skips += 1
                    self._cur += 2
                    continue
                self.grid = stamp(self.grid, plan)
                self.cells.append(plan)
                self.rects.append(plan.rect)
                x0, y0, x1, y1 = plan.rect
                u1, v1 = (x1, y1) if self.axis == "x" else (y1, x1)
                self._cur = u1 - (self.origin[0] if self.axis == "x" else self.origin[1]) + 1
                self._row_end = max(self._row_end, v1 - (self.origin[1] if self.axis == "x" else self.origin[0]) + 1)
                return plan
            rows_tried += 1                      # the next row starts below (beside) the tallest rectangle of this one
            self._row += 1
            self._cur, self._edge = 0, max(self._row_end, self._edge)
        raise NoCell("no_site", f"no slot for {kind} in {self.max_rows} rows of {self.row_width} tiles from {self.origin}")

    def _tighten(self, kind, stock, ports, plan: CellPlan) -> CellPlan:
        """Plan the cell again, shifted back so that its rectangle starts at the cursor (the first plan was made with a margin)."""
        x0, y0, _, _ = plan.rect
        cur_x, cur_y = self._xy(self._cur, self._edge)
        dx, dy = cur_x - x0, cur_y - y0
        if dx == 0 and dy == 0:
            return plan
        try:
            again = plan_cell(kind, (plan.site[0] + dx, plan.site[1] + dy), ports, self.grid, stock, kit=self.kit, open_side=self._side(), **self.plan_kw)
        except NoCell:
            return plan
        return again if again.rect[0] >= cur_x and again.rect[1] >= cur_y else plan
