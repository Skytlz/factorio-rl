"""The router: belts (with underground hops), pipes and pole lines on a ``WorldGrid`` (docs/SCRIPTED_EXECUTOR.md sections 4.3 and 8.2, slice H).

Public calls (everything else is internal):

* ``find_route(grid, mover, src, dst, *, costs, stock=None, end_heading=None, banned=(), max_hops=None, fluid=1) -> Route``
  for a belt or pipe mover: the cheapest run from tile ``src`` to tile ``dst`` (both get a piece).  Dijkstra with an A* bound over
  (tile, heading, inside-a-hop) after ``BeltOracle.route`` (micro_oracles.py), with an underground pair as one move of 2 to ``hop_reach``
  tiles, priced by ``CostModel``.  Raises ``NoRoute`` (codes in its docstring; a search is capped at ``default_search_cap`` node expansions, ``max_nodes`` overrides).
* ``find_pole_line(grid, mover, sources, targets, *, costs, stock=None, banned=()) -> Route``
  for a pole mover: new poles that connect one of the pole tiles ``sources`` to a pole whose supply area reaches a tile of ``targets``.
* ``validate_route(grid, route, mover, ...) -> list[str]``: an independent check of a finished route (empty list: valid).

Rules the router keeps: a run never stands on one tile twice; the last belt never faces into the run (nor, unless ``end_heading`` is
given, into an own belt); no run stands on a tile an own belt feeds into; an underground never has another underground of its kind and axis
between its ends; a pipe never stands beside a foreign fluid; nothing is placed on an own, foreign or enemy entity, on water, on
unexplored ground; a cliff tile is used only with cliff explosives in stock (capsules are listed in the result).  A route is a plan: the game
still asks ``can_place_entity`` for every step (section 4.2).
"""
from __future__ import annotations

import heapq
import math
from array import array
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

from .costs import INF, CostModel, Mover, Stock
from .grid import DIRV, GAP_BIT, Own, Terrain, Tile, WorldGrid


class NoRoute(Exception):
    """No route.  ``code``: ``blocked_endpoint``, ``no_path``, ``stock`` (a valid route exists only with more items than held; ``needs`` says how many), ``conflict``,
    ``search_cap`` (the search used up its node budget: no verdict, see ``find_route(max_nodes=)``)."""

    def __init__(self, code: str, message: str, needs: dict | None = None):
        super().__init__(f"{code}: {message}")
        self.code, self.reason = code, message
        self.cap = None                 # for ``search_cap``: which bound stopped the search (``work``, ``entries`` or ``states``)
        self.needs = dict(needs or {})  # for ``stock``: item -> count that the run would consume, so that the executor knows what to craft


@dataclass(frozen=True)
class Piece:
    """One placement, in the arena's encoding ``(entity, x, y, direction, variant)``: ``direction`` 0 N 1 E 2 S 3 W (-1: none),
    ``role`` the variant (None, ``input`` or ``output`` of an underground pair).  A pipe-to-ground's direction is the side of its open
    connection (**[unverified]** until the game test of slice E3)."""
    entity: str
    x: int
    y: int
    direction: int = -1
    role: str | None = None

    @property
    def tile(self) -> Tile:
        return (self.x, self.y)


@dataclass(frozen=True)
class Clearing:
    """A tree or rock that the builder mines before the pieces go down: ``seconds`` is the full mining time over mining speed (charged
    once however many route tiles the entity covers), ``entity_id`` the grid's id (negative: the tile has none)."""
    entity_id: int
    x: int
    y: int
    proto: str
    seconds: float
    yields: tuple


@dataclass(frozen=True)
class Route:
    """The result.  ``pieces`` run from the source to the sink in building order.  ``needs`` counts the items the route consumes
    (pieces by entity, and the cliff explosive); ``capsules`` are the tiles to throw them at; ``builder_seconds`` is clearing plus throws
    (walking and placing are left out: they are the same for every route).  ``cost`` is the price the search minimised."""
    kind: str
    pieces: tuple
    cost: float
    needs: dict = field(default_factory=dict)
    clearings: tuple = ()
    capsules: tuple = ()
    builder_seconds: float = 0.0
    source: Tile | None = None     # pole lines: the existing pole the first new pole is wired to

    @property
    def tiles(self) -> list:
        return [p.tile for p in self.pieces]

    @property
    def hops(self) -> int:
        return sum(1 for p in self.pieces if p.role == "input")

    def placements(self, grid: WorldGrid | None = None) -> list:
        """The arena encoding ``(entity, x, y, direction, variant)``, direction 0 where the piece has none; in world tiles if ``grid`` is given."""
        ox, oy = grid.origin if grid is not None else (0, 0)
        return [(p.entity, p.x + ox, p.y + oy, max(p.direction, 0), p.role) for p in self.pieces]


# ---------------------------------------------------------------------------------------------------------------- helpers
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


def _axis_masks(grid: WorldGrid, kind: str):
    """Flat lists per axis: tiles inside an own underground's gap (``bad``), tiles holding an own underground end (``piece``), and unexplored."""
    own_ug = int(Own.UNDERGROUND if kind == "belt" else Own.PIPE_UG)
    bad, piece = [], []
    for ax in (0, 1):
        bad.append(((grid.gap & GAP_BIT[kind][ax]) != 0).ravel().tolist())
        piece.append(((grid.own == own_ug) & (grid.own_dir >= 0) & ((grid.own_dir % 2) == ax)).ravel().tolist())
    return bad, piece, (grid.terrain == int(Terrain.UNEXPLORED)).ravel().tolist()


def _end_heading(grid, T, arrival, tiles, belt: bool, forced):
    if forced is not None:
        return int(forced)
    order = ([arrival] if arrival is not None else []) + [d for d in range(4) if d != arrival]
    own = (int(Own.BELT), int(Own.UNDERGROUND))
    best = None
    for d in order:
        fx, fy = T[0] + DIRV[d][0], T[1] + DIRV[d][1]
        if (fx, fy) in tiles:
            continue
        if grid.in_bounds(fx, fy) and int(grid.own[fy, fx]) in own:
            best = d if best is None else best
            continue
        return d
    if best is not None:
        return best
    return arrival if arrival is not None else 0


# ---------------------------------------------------------------------------------------------------------------- belt / pipe search
def _pair_clash(a, b, c, d, W) -> bool:
    """Do the underground pairs (a, b) and (c, d) (tile indices, ends in a line) break the rule that no underground of the same axis stands
    between the ends of another?  Pairs on different axes or lines never clash."""
    ax, ay, bx, by, cx, cy, dx, dy = a % W, a // W, b % W, b // W, c % W, c // W, d % W, d // W
    vert1, vert2 = ax == bx, cx == dx
    if vert1 != vert2:
        return False
    if vert1:
        if not ax == cx:
            return False
        lo1, hi1, lo2, hi2 = min(ay, by), max(ay, by), min(cy, dy), max(cy, dy)
    else:
        if not ay == cy:
            return False
        lo1, hi1, lo2, hi2 = min(ax, bx), max(ax, bx), min(cx, dx), max(cx, dx)
    return any(lo1 < v < hi1 for v in (lo2, hi2)) or any(lo2 < v < hi2 for v in (lo1, hi1))


# Counters for the tests.  They ACCUMULATE over calls of ``find_route`` and are never reset by the router (a caller that wants the numbers of one call sets them
# to 0 before it; the tests do): ``searches`` relaxed searches run, ``expanded`` node expansions, ``peak_entries`` the most dict and heap entries one
# search held (best + prev + pushes: about 3 entries of 100 bytes per node), ``nodes`` branch-and-bound nodes (searches of ``_solve_stages``).
STATS = {"searches": 0, "expanded": 0, "peak_entries": 0, "nodes": 0}


class _Inf(dict):
    """``best`` of a search while it is small: a missing state costs INF (nothing is inserted by a read)."""
    def __missing__(self, key):
        return INF


class _Neg(dict):
    """``prev`` of a search while it is small: a missing state has no predecessor (-1)."""
    def __missing__(self, key):
        return -1


# Memory bounds of one relaxed search (slice H4 review): a live heap of more than ``_HEAP_SOFT`` entries is compacted (superseded entries dropped); more than
# ``_HEAP_CAP`` live entries after that, or a dict of more than ``_STATE_CAP`` states, is a ``_SearchCap`` (deterministic, like the work budget).  Past
# ``_MIGRATE`` states the two dicts become flat arrays indexed by the packed state (16 bytes a state instead of about 110) when the state space is at most
# ``_ARRAY_MAX``.  About 150 bytes a heap entry, so the heap is at most about 70 MB; with the arrays a call on 512 x 512 stays under 200 MB.
_HEAP_SOFT, _HEAP_CAP, _MIGRATE, _ARRAY_MAX, _STATE_CAP = 300_000, 450_000, 150_000, 6_500_000, 1_500_000
_QM, _TIE, _TIE_REL = 1e6, 2e-10, 1e-13     # the heap orders by f rounded to 6 decimals (int(f * _QM + 0.5): a cheap round) (then by h: the deeper node first), so that equal-cost runs tie although their float sums differ by dust
_CHECK = 8191     # the bounds are checked every 8 192 expansions (a mask: the tests set it to 0 to exercise them on small grids)


class _Disconnected(Exception):
    """Internal: the connectivity pre-check found no run can exist (``_solve_run`` answers None)."""


class _Gate:
    """One-shot trip wire of a ``_solve_run``: when its budget falls below ``trig`` (that much work done), ``_search`` calls ``check`` once
    (False: ``_Disconnected``).  ``cost`` is what the check is worth in work units; ``_solve_run`` charges it AFTER the search (7-R1)."""

    def __init__(self, trig, check, cost):
        self.trig, self.check, self.cost, self.armed = trig, check, cost, True

    def fire(self, budget):
        self.armed = False
        # the cost is NOT taken from the budget here: the search that carries the gate must not lose a run that fits its budget to the check (seventh review 7-R1);
        # ``_solve_run`` charges it when that search is over, so the call (and the searches after this one) still pay for it
        if not self.check():
            raise _Disconnected()


class _SearchCap(Exception):
    """Internal: a search was cut off (``find_route`` turns it into ``NoRoute("search_cap")``).  ``kind`` says which bound did it: ``work`` (the work budget,
    ``max_nodes``), ``entries`` (live heap entries over ``_HEAP_CAP``) or ``states`` (dict states over ``_STATE_CAP``); ``size`` is the count that crossed it."""

    def __init__(self, kind: str = "work", size: int = 0):
        super().__init__(kind)
        self.kind, self.size = kind, size


# Work units: one node expansion of the relaxed search is 1 (about 19 us of CPython on 256 x 256 maps with real prices).  A call's budget counts
# expansions of all its searches (the branch and bound of ``_solve_stages`` runs several), so one number bounds the TIME of a call; it is not a clock
# (determinism).


_STAGE1 = 2000    # a ``_solve_run`` that has not ended after max(this, an eighth of its budget) units gets the connectivity pre-check (see there)
SEARCH_BUDGET = 1_000_000   # work units of a ``find_route`` call by default (execution-time planning); CONNECT's mask-time planning passes far less


def default_search_cap(W: int = 0, H: int = 0) -> int:
    """The work budget of one ``find_route`` call (all its searches, the stock diagnosis and the pre-check together), ``SEARCH_BUDGET`` = 1 000 000 units,
    the same for every grid.  A unit is one relaxed node expansion (about 19 us of CPython on 256 x 256 with real prices) and no more.  The bounded flood fill of ``_closed_off`` (at most 128 tiles per end) is not charged; the pre-check ``_same_part`` counts W x H / 20.
    What it bounds is TIME, not a clock (determinism).  The budget never changes WHICH run is the cheapest: a search that runs out raises
    ``search_cap``, it never returns a dearer run (slice H4).  ``router.STATS`` counts expansions, searches and live entries of the last call, the proxy
    that the tests bound instead of a clock or a memory meter; docs/SOLVER_ROUTER.md has the tables.  ``find_route(max_nodes=...)`` takes an int or a
    shared one-item list; CONNECT passes 50 000 per target when it builds the masks (``connect.MASK_BUDGET``), shared out in round-robin slices
    among the candidates of a target."""
    return SEARCH_BUDGET


def fair_first_share(left: int, guar: int, later: int, reserve: int) -> int:
    """The work units a candidate's FIRST search gets when ``left`` units remain (CONNECT and the fluid planners share the rule, issue 11 and R2 of the fourth review):
    about a quarter of what is left once the guarantee ``guar`` of each of the ``later`` candidates still to come is set aside, never less than ``guar``.  The
    last candidate (``later`` 0) takes everything the candidates that are already waiting cannot use anyway: a search starts again from nothing when it is cut, so a
    lone candidate that needs 60 % of the budget must get that much at once (``reserve`` = twice the last share of each waiting candidate, the least a second
    search of it needs to be worth running)."""
    a = min(left, max(guar, (left - guar * later) // 4))
    if later <= 0:
        a = max(a, left - reserve)
    return max(0, min(left, a))


def fair_later_set(left: int, gaves: list) -> list:
    """Which of the waiting candidates run in the next round with ``left`` units (``gaves``: the share each had last time, in the order of their turn): the
    positions, in order.  A search starts again from nothing, so it needs more than it had.  (1) Every candidate whose last share is at most half of an equal share
    of what is left among ALL the waiting (``left // len(gaves)``) runs: the rule of the code before the fifth review.  It is not free of loss: in 1 call of 60 000 the old code solves a needy candidate that these rounds starve, one that sits behind a candidate that never finds a run (the cause is the first-pass shares, not the rounds).  (2) If there
    is none, the most candidates, from the front of those that qualify, that can each get an equal share of at least twice their last one.  (3) If still none, the
    first candidate that can get more than it had runs alone and takes everything that is left.  Empty when nobody can usefully run, i.e. every waiting candidate
    had at least as much as is left (then no budget is left that a waiting candidate could use)."""
    n = len(gaves)
    if n == 0 or left <= 0:
        return []
    S = [i for i in range(n) if 2 * gaves[i] <= left // n]
    if S:
        return S
    for k in range(n - 1, 1, -1):
        el = [i for i in range(n) if 2 * gaves[i] <= left // k]
        if len(el) >= k:
            return el[:k]
    for i in range(n):
        if gaves[i] < left:
            return [i]
    return []


def _parts(surch, W: int, H: int, reach: int):
    """The labelling behind ``_same_part``: returns ``same(P, T)``, the answer for a pair of tiles, so one flood fill serves any number of pairs."""
    ok = np.asarray(surch, dtype=float).reshape(H, W) < INF
    flat = ok.ravel().tolist()
    N = W * H
    lab, n = [-1] * N, 0
    for s0 in range(N):
        if flat[s0] and lab[s0] < 0:
            lab[s0] = n
            stack = [s0]
            while stack:
                v = stack.pop()
                x = v % W
                for u in (v - W if v >= W else -1, v + W if v + W < N else -1, v - 1 if x > 0 else -1, v + 1 if x < W - 1 else -1):
                    if u >= 0 and flat[u] and lab[u] < 0:
                        lab[u] = n
                        stack.append(u)
            n += 1
    L = np.array(lab, np.int64).reshape(H, W)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(2, reach + 1):
        for a, b in ((L[:, :-k], L[:, k:]), (L[:-k, :], L[k:, :])):
            m = (a >= 0) & (b >= 0) & (a != b)
            if m.any():
                for pa, pb_ in np.unique(np.stack([a[m], b[m]], 1), axis=0).tolist():
                    ra, rb = find(pa), find(pb_)
                    if ra != rb:
                        parent[ra] = rb

    def same(P: tuple, T: tuple) -> bool:
        lp, lt = int(L[P[1], P[0]]), int(L[T[1], T[0]])
        return lp >= 0 and lt >= 0 and find(lp) == find(lt)
    return same


def _same_part(surch, W: int, H: int, P: tuple, T: tuple, reach: int) -> bool:
    """A cheap over-approximation of "a run can exist": are the tiles ``P`` and ``T`` in one part of the ground a belt or pipe may stand on (4-connected
    tiles with a finite price), where two parts also join across a straight gap of 1 to ``reach - 1`` tiles?  The router needs more than this (the
    gap rules, headings, the end rule), so True means "maybe" and False means surely no run."""
    return _parts(surch, W, H, reach)(P, T)


class PartChecker:
    """The labellings of the bare ground that a planner with several candidates builds once and hands to ``find_route(gate=...)`` (seventh and tenth review).

    ``checker(a, b)``: False means SURELY no run between two free tiles of the grid (the over-approximation of ``_same_part``: only the terrain prices count; the stock, the fed
    belts, other fluids and the banned tiles can only remove ground, and the hop reach is the mover's whole reach): ``no_path`` with no search and no budget.  A tile that is not
    free on the bare ground, or outside the grid, answers True (the router says why, ``blocked_endpoint``).
    ``checker.constrained(a, b, hops=, cliffs=, fluid=)``: the same with the constraints of the call applied, False meaning "no run with THIS stock and THESE neighbours": ``hops`` False
    leaves out the joins across a gap (no underground pair in stock), ``cliffs`` False closes the cliffs (no explosives), ``fluid`` (pipes) removes the tiles beside a pipe of ANOTHER fluid
    (the router never stands beside one).  Disconnected here but connected for ``checker(a, b)`` is the stock (or the adjacency) case: ``find_route`` then skips the search that would have to
    exhaust the reachable ground and asks for the diagnosis, as the connectivity gate of the search did before the tenth review.  One labelling per distinct set of constraints
    (``floods`` counts them, W x H / 20 units each), a constraint that changes nothing on this grid (no cliff on it, no foreign pipe) is the bare one."""

    def __init__(self, grid: WorldGrid, mover: Mover, costs: CostModel):
        self.grid, self.mover = grid, mover
        self.W, self.H = grid.W, grid.H
        self.base, _, self.cliff = costs.tile_arrays(grid)
        self.reach = mover.hop_reach if mover.hop_entity and mover.hop_reach >= 2 else 0
        self.has_cliff = bool(self.cliff.any())
        self.floods = 0
        self._same: dict = {}
        self._surf: dict = {}
        self._bare = self._get(True, True, None)

    def _foreign(self, fluid):
        if fluid is None or self.mover.kind != "pipe":
            return None
        f = (self.grid.own_fluid != 0) & (self.grid.own_fluid != fluid)
        return f if f.any() else None

    def _get(self, hops, cliffs, fluid):
        hops = bool(hops) and self.reach > 0
        cliffs = bool(cliffs) or not self.has_cliff
        foreign = self._foreign(fluid)
        key = (hops, cliffs, int(fluid) if foreign is not None else None)
        if key not in self._same:
            surf = self.base.copy()
            if not cliffs:
                surf[self.cliff] = INF
            if foreign is not None:
                adj = np.zeros(foreign.shape, bool)
                adj[1:, :] |= foreign[:-1, :]
                adj[:-1, :] |= foreign[1:, :]
                adj[:, 1:] |= foreign[:, :-1]
                adj[:, :-1] |= foreign[:, 1:]
                surf[adj] = INF
            self._surf[key] = surf
            self._same[key] = _parts(surf.ravel().tolist(), self.W, self.H, self.reach if hops else 0)
            self.floods += 1
        return key

    def _ask(self, key, a, b):
        surf = self._surf[key]

        def free(t):
            return 0 <= int(t[0]) < self.W and 0 <= int(t[1]) < self.H and np.isfinite(surf[int(t[1]), int(t[0])])
        return not (free(a) and free(b)) or self._same[key]((int(a[0]), int(a[1])), (int(b[0]), int(b[1])))

    def __call__(self, a, b) -> bool:
        return self._ask(self._bare, a, b)

    def constrained(self, a, b, *, hops: bool = True, cliffs: bool = True, fluid=None) -> bool:
        return self._ask(self._get(hops, cliffs, fluid), a, b)


def part_checker(grid: WorldGrid, mover: Mover, costs: CostModel) -> PartChecker:
    """The :class:`PartChecker` of ``grid`` for ``mover`` (see there)."""
    return PartChecker(grid, mover, costs)


def _search(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, max_u, max_k, start_heads=(0, 1, 2, 3),
            src_hop=None, dst_hop=None, budget=None, floor=0, sban=None, eban=None, gate=None):
    """The RELAXED search: the cheapest run in the state graph, or None.  Node = (tile index, heading, inside a hop, hops used, capsules used, blast cover
    left), packed in ONE int (``base + 8 W H * extra``, ``base = (tile * 4 + heading) * 2 + inside``) so that the dicts hold ints, not tuples; the hops and
    capsules are carried only where they matter: ``max_u`` / ``max_k`` None means the count is not tracked (``_solve_stages`` checks it afterwards).
    Pipe end rule (``src_hop`` / ``dst_hop``, both None for belts and for the default): ``src_hop`` is the only heading in which a hop may start on the
    source tile (-1: none), ``dst_hop`` the only heading in which a hop may end on the sink tile (None: none, as always).  They restrict the moves of
    the one search, so the result is the cheapest run that keeps the rule.

    The search knows no path rule (a tile once only, no two clashing pairs): it is a lower bound of the real answer, and ``_solve_stages`` makes it
    exact by banning what the run it returns breaks: ``sban`` (a set of packed ``base`` states: no run may be in that state of that tile) and ``eban``
    (a set of ``entry * W * H + exit`` of hops that may not be used).  ``budget`` (a one-item list, the work units left: 1 per expansion; ``_SearchCap``
    when it falls below ``floor``) bounds it.  The end rule of a belt run (the last belt faces neither the run nor, without ``end_heading``, an own belt)
    is NOT checked here: it only forbids one tile of the run (the tile the last belt faces), so ``_solve_end`` gets it by searching with that tile banned
    (``surch`` INF)."""
    DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
    N = W * H
    N8 = 8 * N
    pidx, tidx, tx, ty = P[1] * W + P[0], T[1] * W + T[0], T[0], T[1]
    hop = reach >= 2 and pug is not None and (max_u is None or max_u >= 1)
    # a step costs at least pb for one tile, a hop at least 2 * pug - pb for at most ``reach`` tiles: both bounds per tile of Manhattan distance
    hs = max(0.0, min(pb, (2 * pug - pb) / reach)) if hop else pb
    U = max_u + 1 if max_u is not None else 1       # extra = u + U * (k + K * c): hops used, capsules used, blast cover left
    K = max_k + 1 if max_k is not None else 1
    cost0, k0, c0 = pb + surch[pidx], 0, 0
    if cliff is not None and cliff[pidx]:
        if max_k is not None and max_k < 1:
            return None
        cost0, k0, c0 = cost0 + cap_price, (1 if max_k is not None else 0), tpc - 1
    best, prev, heap, cnt, hmax = _Inf(), _Neg(), [], 0, 0
    SZ = N8 * U * K * (tpc if cliff is not None else 1)
    h0 = hs * (abs(P[0] - tx) + abs(P[1] - ty))
    if cost0 + h0 < INF:
        for h in start_heads:
            b0 = (pidx * 4 + h) * 2
            if sban is not None and b0 in sban:
                continue
            n = b0 + N8 * U * (k0 + K * c0)
            best[n], prev[n] = cost0, -1
            heap.append((int((cost0 + h0) * _QM + 0.5), h0, cnt, n, cost0 + h0))
            cnt += 1
    heapq.heapify(heap)
    goal, goal_q, goal_g = None, 0.0, 0.0
    nexp = 0
    lim = gate.trig if gate is not None and gate.armed and gate.trig >= floor else floor
    try:
        while heap:
            qf, _, _, node, f = heapq.heappop(heap)
            base, ext = node % N8, node // N8
            via, h, idx = base & 1, (base >> 1) & 3, base >> 3
            x, y = idx % W, idx // W
            g = best[node]
            if f != g + hs * (abs(x - tx) + abs(y - ty)):      # a superseded entry (the node was reached cheaper after this one was pushed)
                continue
            if goal is not None and (qf > goal_q or f >= goal_g - _TIE - _TIE_REL * goal_g):     # after a goal: only a node that can still beat it is worth an expansion
                if qf > goal_q:
                    break
                continue
            nexp += 1
            if budget is not None:
                budget[0] -= 1
                if budget[0] < lim:
                    if gate is not None and gate.armed:
                        gate.fire(budget)
                    lim = floor
                    if budget[0] < floor:
                        raise _SearchCap("work")
            if not nexp & _CHECK:
                if len(heap) > hmax:
                    hmax = len(heap)
                if len(heap) > _HEAP_SOFT:
                    heap = [e for e in heap if e[4] == best[e[3]] + hs * (abs((e[3] % N8 >> 3) % W - tx) + abs((e[3] % N8 >> 3) // W - ty))]
                    heapq.heapify(heap)
                    if len(heap) > _HEAP_CAP:
                        raise _SearchCap("entries", len(heap))
                if isinstance(best, dict):
                    if len(best) > _MIGRATE and SZ <= _ARRAY_MAX:
                        nb_, np_ = array("d", [INF]) * SZ, array("q", [-1]) * SZ
                        for k_, v_ in best.items():
                            nb_[k_] = v_
                        for k_, v_ in prev.items():
                            np_[k_] = v_
                        best, prev = nb_, np_
                    elif len(best) > _STATE_CAP:
                        raise _SearchCap("states", len(best))
            if ext:
                u = ext % U
                k = (ext // U) % K
                c = ext // (U * K)
            else:
                u = k = c = 0
            if idx == tidx and (not via or dst_hop is not None):
                goal, goal_q, goal_g = node, qf, g         # not the end yet: the nodes of the same price bucket may still be cheaper by float dust
                continue
            x, y = idx % W, idx // W
            back = -1 if idx == pidx else h ^ 2   # a step straight back would stand on the tile just left: no valid run does it (the first heading is only the hop direction)
            for m in range(4):
                if via and m != h:
                    continue
                if m == back:
                    continue
                nx, ny = x + DX[m], y + DY[m]
                if nx < 0 or ny < 0 or nx >= W or ny >= H:
                    continue
                q = ny * W + nx
                s = surch[q]
                if s == INF or q == pidx:  # a run never comes back to its source tile
                    continue
                nb = (q * 4 + m) * 2
                if sban is not None and nb in sban:
                    continue
                add, nk, nc = pb + s, k, 0
                if cliff is not None and cliff[q]:
                    if c > 0:
                        nc = c - 1
                    else:
                        if max_k is not None and k >= max_k:
                            continue
                        add += cap_price
                        nk = k + 1 if max_k is not None else 0
                        nc = tpc - 1
                ng = g + add
                hh = hs * (abs(nx - tx) + abs(ny - ty))
                nn = nb + N8 * (u + U * (nk + K * nc))
                if ng < best[nn]:
                    best[nn], prev[nn] = ng, node
                    heapq.heappush(heap, (int((ng + hh) * _QM + 0.5), hh, cnt, nn, ng + hh))
                    cnt += 1
            if hop and not via and (max_u is None or u < max_u) and not bad[h % 2][idx] and not (idx == pidx and src_hop is not None and h != src_hop):
                ax, bd, pcs = h % 2, bad[h % 2], pc[h % 2]
                ex, ey = x, y
                for kk in range(1, reach + 1):
                    ex, ey = ex + DX[h], ey + DY[h]
                    if ex < 0 or ey < 0 or ex >= W or ey >= H:
                        break
                    e = ey * W + ex
                    if kk >= 2:
                        s = surch[e]
                        nb = (e * 4 + h) * 2 + 1
                        if s < INF and (e != tidx or dst_hop == h) and e != pidx and not bd[e] \
                                and not (sban is not None and nb in sban) and not (eban is not None and idx * N + e in eban):   # the sink is entered by a belt, never left behind
                            add, nk, nc, ok = 2 * pug - pb + s, k, 0, True
                            if cliff is not None and cliff[e]:
                                if max_k is not None and k >= max_k:
                                    ok = False
                                else:
                                    add += cap_price
                                    nk = k + 1 if max_k is not None else 0
                                    nc = tpc - 1
                            if ok:
                                ng = g + add
                                hh = hs * (abs(ex - tx) + abs(ey - ty))
                                nn = nb + N8 * ((u + 1 if max_u is not None else 0) + U * (nk + K * nc))
                                if ng < best[nn]:
                                    best[nn], prev[nn] = ng, node
                                    heapq.heappush(heap, (int((ng + hh) * _QM + 0.5), hh, cnt, nn, ng + hh))
                                    cnt += 1
                    if nogap[e] or pcs[e]:
                        break
    finally:       # the counters of the tests (a proxy for time and memory, no clock): see ``STATS``
        STATS["searches"] += 1
        STATS["expanded"] += nexp
        STATS["peak_entries"] = max(STATS["peak_entries"], (len(best) if isinstance(best, dict) else SZ) + max(hmax, len(heap)))
    if goal is None:
        return None
    chain, kinds, node = [], [], goal
    while node != -1:
        base, ext = node % N8, node // N8
        via = base & 1
        chain.append((base >> 3, (base >> 1) & 3, bool(via), ext % U, (ext // U) % K, ext // (U * K), 0))
        kinds.append("hop" if via else "step")
        node = prev[node]
    kinds[-1] = None
    chain.reverse()
    kinds.reverse()
    return chain, kinds, best[goal]


_POCKET = 128   # tiles: a part of the ground this small, shut in, is found without a search


def _closed_off(surch, W: int, H: int, A: tuple, B: tuple, reach: int, nogap, pc, hop_at_a: bool) -> bool:
    """Is the part of the ground that ``A`` is in (4-connected tiles with a finite price, plus straight jumps of 2 to ``reach`` tiles over anything but
    unexplored ground and an own underground end of the axis: ``nogap`` and ``pc``, as the search's hop loop stops there) a pocket of at most ``_POCKET``
    tiles that does not hold ``B``?  True is "surely no run" (the same over-approximation as ``_same_part``, but it costs a search of the pocket, not of
    the grid: a sink or a source shut in by water, foreign ground, unexplored ground or its own entities is answered at once, where the A* from the other
    end would have explored the whole grid to find out).  False is "maybe", and costs about 130 tiles of a flood fill.  ``hop_at_a``: may an underground
    start or end ON ``A`` (the sink is entered by a belt and never left behind, so for the sink of a belt run it may not)."""
    a, b = A[1] * W + A[0], B[1] * W + B[0]
    if a == b:
        return False
    seen = {a}
    order = [a]
    stack = [a]

    def add(u):
        seen.add(u)
        order.append(u)
        stack.append(u)

    def grow():
        while stack:
            v = stack.pop()
            x, y = v % W, v // W
            for u in ((v - W) if y > 0 else -1, (v + W) if y < H - 1 else -1, (v - 1) if x > 0 else -1, (v + 1) if x < W - 1 else -1):
                if u < 0 or u in seen:
                    continue
                if u == b:
                    return False
                if surch[u] < INF:
                    add(u)
                    if len(seen) > _POCKET:
                        return False
        return True
    if not grow():
        return False
    i = 0
    while reach >= 2 and i < len(order):     # the pocket is shut in for steps: can an underground leave it?
        v = order[i]
        i += 1
        if v == a and not hop_at_a:
            continue
        x, y = v % W, v // W
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            pcs = pc[0 if dx == 0 else 1]
            for k in range(1, reach + 1):
                nx, ny = x + dx * k, y + dy * k
                if nx < 0 or ny < 0 or nx >= W or ny >= H:
                    break
                u = ny * W + nx
                if k >= 2:
                    if u == b:
                        return False
                    if u not in seen and surch[u] < INF:
                        add(u)
                        if len(seen) > _POCKET or not grow():
                            return False
                if nogap[u] or pcs[u]:
                    break
    return True


def _solve_run(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, budget, gate_on=True):
    """``_solve_stages`` with a cheap exit for the goal that no run reaches: once the search has used ``trip = max(_STAGE1, budget // 8)`` units without a
    verdict (the first stage of the code before the fourth review, so a goal no run reaches reads ``no_path`` from a budget of 16 000 units on, on every grid, and
    an ordinary search of the default budget, whose trip is 125 000 units, never pays for the check), the connectivity pre-check (``_same_part``, W x H / 20
    units, charged AFTER the search it served so that a run that fits the budget is never lost to it, seventh review 7-R1; the charge may take the budget below 0) says whether the goal can be reached at all, and the search goes on only if it can.  The same single search carries
    on (no restart) and the trip point never falls when the budget grows, so the verdict is monotone in the budget: a call that gives a verdict with ``max_nodes = n``
    gives the same one with every larger number."""
    total = budget[0]
    if total <= 0:
        raise _SearchCap("work")
    jump = reach if pug is not None else 0
    if _closed_off(surch, W, H, T, P, jump, nogap, pc, dst_hop is not None) or _closed_off(surch, W, H, P, T, jump, nogap, pc, src_hop != -1):
        return None
    args = (W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, budget)
    trip = max(_STAGE1, total // 8)
    gate = _Gate(total - trip, lambda: _same_part(surch, W, H, P, T, reach if pug is not None else 0), W * H // 20) if total > trip and gate_on else None
    try:
        return _solve_stages(*args, 0, gate)
    except _Disconnected:
        return None
    finally:
        if gate is not None and not gate.armed:
            budget[0] -= gate.cost            # the flood fill of the gate, charged after the search it served (it may take the budget below 0)


def _solve_stages(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, budget, floor, gate=None):
    """The cheapest valid run, or None; ``_SearchCap`` if the work budget falls below ``floor``.  Exact (no budget-dependent "cheapest", no hash):
    branch and bound over relaxed searches.  ``_search`` knows no path rule, so its answer is a lower bound; a node of the tree is a set of bans
    (``sban``: states of a tile; ``eban``: hops) and carries the cheapest run of the relaxed search under them.  The node of the least cost is taken:
    if its run is valid, it is the answer (every other node costs at least as much, and every valid run lies in some node); else the run breaks one rule
    and the node splits in two, both keeping every valid run of the parent:

    * a tile used twice, first in the state ``a``: a valid run uses the tile once or never, so it either uses it in state ``a`` (child 1: every other
      state of the tile is banned) or not in state ``a`` (child 2: ``a`` is banned);
    * two hop pairs that clash (the same axis, one end between the ends of the other): a valid run has not both, so the children ban the one and the other;
    * more hops or capsules than the stock holds: the counts are tracked from then on (in the state of the search, so exactly) and the node is searched
      again.

    The work budget is the sum of the expansions of all the searches (1 each).  A run that exists is a node whose relaxed run is valid (most calls: the
    root); "no run" is the tree running empty, and the bans keep the tree small, since each one removes the family of runs that share the clash."""
    N = W * H
    trk = [False, False]       # are the hops / the capsules counted in the state yet

    def run(sb, eb):
        return _search(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug if trk[0] else None, cap_k if trk[1] else None,
                       starts, src_hop, dst_hop, budget, floor, sb or None, eb or None, gate)
    heap, seen, cnt = [], set(), 0

    def push(sb, eb):
        nonlocal cnt
        if (sb, eb) in seen:
            return
        seen.add((sb, eb))
        STATS["nodes"] += 1
        r = run(sb, eb)
        if r is not None:
            heapq.heappush(heap, (r[2], len(sb) + len(eb), cnt, sb, eb, (trk[0], trk[1]), r))
            cnt += 1
    push(frozenset(), frozenset())
    while heap:
        _, _, _, sb, eb, tr, res = heapq.heappop(heap)
        chain, kinds, cost = res
        flip = False
        if cap_ug is not None and not tr[0] and sum(1 for k in kinds if k == "hop") > cap_ug:      # a node found before the counts were tracked
            trk[0], flip = True, True
        if cap_k is not None and not tr[1] and len(_capsule_idx(chain, kinds, cliff)) > cap_k:
            trk[1], flip = True, True
        if flip:
            seen.discard((sb, eb))
            push(sb, eb)
            continue
        first, dup = {}, None
        for i, n in enumerate(chain):
            if n[0] in first:
                dup = (chain[first[n[0]]], n)
                break
            first[n[0]] = i
        if dup is not None:
            sa, sbb = ((a[0] * 4 + a[1]) * 2 + (1 if a[2] else 0) for a in dup)
            if sa == sbb:
                raise NoRoute("conflict", "the cheapest run keeps standing on one tile twice")
            x0 = dup[0][0] * 8
            push(sb | (frozenset(range(x0, x0 + 8)) - {sa}), eb)       # the tile is used, in the state of its first visit only
            push(sb | {sa}, eb)                                         # or not in that state (in another one, or not at all)
            continue
        pairs = [(chain[i - 1][0], chain[i][0]) for i in range(1, len(chain)) if kinds[i] == "hop"]
        clash = next(((pairs[i], pairs[j]) for j in range(len(pairs)) for i in range(j) if _pair_clash(*pairs[i], *pairs[j], W)), None)
        if clash is not None:
            (a, b), (c, d) = clash
            push(sb, eb | {a * N + b})
            push(sb, eb | {c * N + d})
            continue
        return res
    return None


def _solve_end(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, own_belt, forced, budget, gate_on=True):
    """``_solve_run`` plus the end rule of a belt run, exactly.  The rule says: the last belt faces a tile that is not a tile of the run.  With
    ``forced`` (the tile index the last belt faces, given ``end_heading``; None: no rule, pipes) that tile is banned from the run.  Without it
    (``own_belt``: flat list of own belt tiles) some neighbour of the sink that holds no own belt must stay out of the run (a neighbour off the
    grid always does): the cheapest run is the best over those neighbours with that one banned.  The run that ignores the rule is searched first;
    it is the answer when it keeps the rule (it is a lower bound of every other)."""
    pidx, tidx = P[1] * W + P[0], T[1] * W + T[0]

    def banned(f):
        s = list(surch)
        s[f] = INF
        return s

    def solve(s):
        return _solve_run(W, H, s, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, budget, gate_on)
    if forced is not None:
        if forced == pidx and pidx != tidx:
            return None            # the last belt would face the first one
        return solve(surch if forced == pidx else banned(forced))
    res = solve(surch)
    if res is None or own_belt is None:
        return res
    cand = []
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        fx, fy = T[0] + dx, T[1] + dy
        if fx < 0 or fy < 0 or fx >= W or fy >= H:
            return res             # off the grid is always free
        if not own_belt[fy * W + fx]:
            cand.append(fy * W + fx)
    run = {n[0] for n in res[0]}
    if any(f not in run for f in cand):
        return res
    best = None
    for f in cand:
        if f == pidx and pidx != tidx:
            continue
        r = solve(banned(f))
        if r is not None and (best is None or r[2] < best[2] - 1e-12):
            best = r
    return best


def _terrain_name(grid, x, y) -> str:
    t = Terrain(int(grid.terrain[y, x]))
    o = Own(int(grid.own[y, x]))
    return t.name.lower() + (f" with own {o.name.lower()}" if o != Own.NONE else "")


def _capsule_idx(chain, kinds, cliff_l) -> list:
    """Tiles where the search paid for a capsule: a cliff tile entered with no blast cover left (a hop exit always pays)."""
    out = []
    if cliff_l is None:
        return out
    for i, n in enumerate(chain):
        if cliff_l[n[0]] and (i == 0 or kinds[i] == "hop" or chain[i - 1][5] == 0):
            out.append(n[0])
    return out


def find_route(grid: WorldGrid, mover: Mover, src: Tile, dst: Tile, *, costs: CostModel, stock=None, end_heading: int | None = None,
               banned: Iterable = (), max_hops: int | None = None, fluid: int = 1, src_feed: int | None = None,
               allow_fed_dst: bool = False, src_open: int | None = None, dst_open: int | None = None, max_nodes=None, gate=True) -> Route:
    """Cheapest belt or pipe run from ``src`` to ``dst`` (grid tiles; both get a piece; ``src == dst`` gives one piece).

    ``stock``: a mapping item -> count, or None.  Items not listed are unlimited, except the cliff explosive, which is 0 unless listed (the
    cost switch: with 0 a cliff tile is a wall; with enough the run may cross it and the result lists the capsules, ``Route.capsules``).
    Undergrounds are used only if the stock holds two per pair (``max_hops`` caps the pairs further).  ``end_heading`` fixes the heading of the
    last belt (e.g. into the machine or the belt it joins); without it the last belt faces the way it arrived unless that points into the run
    itself or into an own belt.  ``banned``: extra tiles that stay empty (reserved areas, routes planned but not built).  ``fluid`` is the id of
    the network a pipe belongs to: a pipe is never put beside a different one, ends included.

    Joining existing belts (additive keywords): ``src_feed`` is the heading of an own belt that already feeds the source tile (the run
    continues that belt: the source is then exempt from the "an own belt feeds in" rule, and an underground entry at the source may only
    face that heading, otherwise it would be side-loaded); ``allow_fed_dst`` exempts the sink tile in the same way (an own belt feeds it: the
    run merges into it).  To end by joining a belt, put the sink on the tile before that belt and give ``end_heading`` towards it.
    Pipe end rule (additive keywords, pipes only; a belt mover raises ``ValueError``): a pipe-to-ground connects only through its open side, which
    is its ``direction``.  ``src_open`` / ``dst_open`` are the headings (0 N, 1 E, 2 S, 3 W) from the source / sink tile to the thing the run must
    join there (a machine port, an existing pipe).  A plain pipe at an end satisfies any heading.  A pipe-to-ground at the source (the entry of a
    first hop) is allowed only if its open side faces ``src_open``, so the hop runs the other way (``src_open=-1``: no pipe-to-ground at the
    source).  At the sink a pipe-to-ground (the exit of a last hop) is allowed only if ``dst_open`` is given and its open side, which is the
    heading the hop runs in, equals ``dst_open``; with ``dst_open=None`` (or -1) the run ends in a plain pipe, as before.  None means "no rule" and
    gives exactly the results of a call without the keyword.  The search itself keeps the rule (it finds the cheapest run that satisfies it, it
    does not repair a cheaper one), and ``validate_route`` checks it with the same keywords.
    ``gate``: True (the default) lets the search carry its own connectivity check (``_Gate``); False leaves it out, and the check before the stock diagnosis; a labelling (``part_checker``: a :class:`PartChecker`, or CONNECT's ``_Labels``) is the planner's own, asked after the endpoint checks: ``labels(src, dst)`` False is ``no_path`` (no search, no budget);
    ``labels.constrained(src, dst, hops=, cliffs=, fluid=)`` with the call's stock and neighbours False skips the search that would have to exhaust the reachable ground (the old gate's job) and goes to the
    stock diagnosis, so a goal that needs undergrounds or explosives the stock lacks reads ``stock`` and one beside a foreign pipe or behind it ``no_path``; and no gate of the search: for a planner with
    several candidates that must not pay for a flood fill per search
    (tenth review 10-R1: ``search_cap`` for a candidate that the fair shares had left enough units for).  A search without the gate spends at most the budget it is given.
    ``max_nodes``: the work budget of the whole call (default ``default_search_cap()`` = ``SEARCH_BUDGET``, 1 000 000 work units, see there; every search of the call, the stock diagnosis and the pre-checks are charged to it), or a one-item
    list that several calls share (CONNECT).  A call that uses it up raises ``NoRoute("search_cap")``, which says nothing about whether a run exists.
    ``src_feed`` must name the heading of an own belt that really feeds the source tile (else ``blocked_endpoint``).
    Raises ``NoRoute``; for ``stock`` its ``needs`` says what the run would consume (only when a valid run exists with an unlimited stock).
    """
    if mover.kind not in ("belt", "pipe"):
        raise ValueError("find_route routes belts and pipes; poles go through find_pole_line")
    if mover.kind != "pipe" and (src_open is not None or dst_open is not None):
        raise ValueError("src_open and dst_open are the pipe end rule; a belt takes end_heading")
    for name, v in (("src_open", src_open), ("dst_open", dst_open)):
        if v is not None and not -1 <= int(v) <= 3:
            raise ValueError(f"{name} is a heading 0..3 (or -1: plain pipe only)")
    src_hop = None if src_open is None else (-1 if int(src_open) == -1 else (int(src_open) + 2) % 4)
    dst_hop = None if dst_open is None or int(dst_open) == -1 else int(dst_open)
    W, H = grid.W, grid.H
    src, dst = (int(src[0]), int(src[1])), (int(dst[0]), int(dst[1]))
    for name, t in (("source", src), ("sink", dst)):
        if not grid.in_bounds(*t):
            raise NoRoute("blocked_endpoint", f"the {name} tile {t} is outside the grid")
    stock = Stock.of(stock, costs.explosive)
    base, secs, cliff = costs.tile_arrays(grid)
    terrain_blocked = ~np.isfinite(base)
    fedm = np.zeros(base.shape, bool)
    adj = np.zeros(base.shape, bool)
    if mover.kind == "belt":
        fedm = grid.fed_mask()
        if src_feed is not None:
            fedm[src[1], src[0]] = False
        if allow_fed_dst:
            fedm[dst[1], dst[0]] = False
        base[fedm] = INF
    else:
        foreign = (grid.own_fluid != 0) & (grid.own_fluid != fluid)
        adj = np.zeros(foreign.shape, bool)
        adj[1:, :] |= foreign[:-1, :]
        adj[:-1, :] |= foreign[1:, :]
        adj[:, 1:] |= foreign[:, :-1]
        adj[:, :-1] |= foreign[:, 1:]
        base[adj] = INF  # the ends too: a pipe end beside a foreign fluid joins it
    banned_set = set()
    for x, y in banned:
        if grid.in_bounds(int(x), int(y)):
            base[int(y), int(x)] = INF
            banned_set.add((int(x), int(y)))
    ncaps = stock[costs.explosive] if (costs.explosive and cliff.any()) else 0
    cap_ok = ncaps >= 1
    off = base.copy()
    off[cliff] = INF
    sl_off, sl_on, cl_all = off.ravel().tolist(), base.ravel().tolist(), cliff.ravel().tolist()
    surch_l, cliff_l = (sl_on, cl_all) if cap_ok else (sl_off, None)
    for name, t in (("source", src), ("sink", dst)):
        if surch_l[t[1] * W + t[0]] == INF:
            if cliff[t[1], t[0]] and not cap_ok:
                why = "a cliff and no cliff explosives in stock"
            elif terrain_blocked[t[1], t[0]]:
                why = _terrain_name(grid, *t)
            elif fedm[t[1], t[0]]:
                why = "an own belt feeds into it (src_feed=<heading> continues that belt, allow_fed_dst=True merges into it)"
            elif adj[t[1], t[0]]:
                why = "beside a foreign fluid"
            elif t in banned_set:
                why = "banned"
            else:
                why = "not placeable"
            raise NoRoute("blocked_endpoint", f"the {name} tile {t} cannot take a piece ({why})")
    if src_feed is not None and not (0 <= int(src_feed) <= 3):
        raise ValueError("src_feed is a heading 0..3")
    if src_feed is not None:
        bx, by = src[0] - DIRV[int(src_feed)][0], src[1] - DIRV[int(src_feed)][1]
        if not (grid.in_bounds(bx, by) and int(grid.own[by, bx]) in (int(Own.BELT), int(Own.UNDERGROUND)) and int(grid.own_dir[by, bx]) == int(src_feed)):
            raise NoRoute("blocked_endpoint", f"src_feed={int(src_feed)}, but no own belt at {(bx, by)} faces {int(src_feed)} into the source tile {src} "
                                              "(an entry or a belt that does not continue the feeding belt would side-load it)")
    if src_feed is not None:
        for d2, (ddx, ddy) in enumerate(DIRV):          # a second own belt that feeds the source from the side would be merged into it: refused
            if d2 != int(src_feed):
                ox, oy = src[0] - ddx, src[1] - ddy
                if grid.in_bounds(ox, oy) and int(grid.own[oy, ox]) in (int(Own.BELT), int(Own.UNDERGROUND)) and int(grid.own_dir[oy, ox]) == d2:
                    raise NoRoute("blocked_endpoint", f"src_feed={int(src_feed)}, but another own belt at {(ox, oy)} also feeds the source tile {src} from the side")
    if mover.kind == "belt" and src != dst and not any(grid.in_bounds(dst[0] + dx, dst[1] + dy) and sl_on[(dst[1] + dy) * W + dst[0] + dx] < INF
                                                      for dx, dy in DIRV):   # cliffs count: with explosives in stock they are ground (``stock`` says so)
        # a belt run enters its sink from a neighbouring tile (an underground never ends ON the sink: the sink is "entered by a belt, never left behind")
        raise NoRoute("no_path", f"the sink tile {dst} has no free neighbour to be entered from")
    if callable(gate) and not gate(src, dst):          # the planner's one labelling of the bare ground (``part_checker``): surely no run, and no search and no budget for it
        raise NoRoute("no_path", f"no {mover.kind} run from {src} to {dst} over this terrain: they lie in separate parts of the ground")
    pb = costs.piece_price(mover.entity)
    hop_name = mover.hop_entity if mover.hop_reach >= 2 else None
    cap_u = INF
    if hop_name is not None:
        cap_u = stock[hop_name] // 2 if stock[hop_name] != INF else INF
        if max_hops is not None:
            cap_u = min(cap_u, max_hops)
        if cap_u < 1:
            hop_name = None
    pug = costs.piece_price(hop_name) if hop_name else None
    if pug is not None and 2 * pug - pb < 0:
        raise ValueError(f"an underground pair ({2 * pug}) costs less than one belt ({pb}): the prices are not usable by the router")
    starts = (int(src_feed),) if src_feed is not None else (0, 1, 2, 3)
    bad, pc, nogap = _axis_masks(grid, mover.kind)
    tpc = costs.tiles_per_capsule
    cap_price = costs.capsule_price() if cap_ok else 0.0
    cap_ug = int(cap_u) if cap_u != INF else None
    cap_k = int(ncaps) if ncaps != INF else None
    reach = mover.hop_reach if hop_name else 0
    own_belt, forced = None, None
    if mover.kind == "belt" and end_heading is None:
        own_belt = ((grid.own == int(Own.BELT)) | (grid.own == int(Own.UNDERGROUND))).ravel().tolist()
    elif mover.kind == "belt":
        fx, fy = dst[0] + DIRV[int(end_heading)][0], dst[1] + DIRV[int(end_heading)][1]
        forced = fy * W + fx if grid.in_bounds(fx, fy) else None
        if forced is not None and int(grid.own[fy, fx]) in (int(Own.BELT), int(Own.UNDERGROUND)) and int(grid.own_dir[fy, fx]) == (int(end_heading) + 2) % 4:
            raise NoRoute("no_path", f"the last belt at {dst} would face head-on into the own belt at {(fx, fy)}, which faces back at it (items would meet): no run ends so")
    gate_on = gate is True
    bud = max_nodes if isinstance(max_nodes, list) else [default_search_cap(W, H) if max_nodes is None else int(max_nodes)]
    budget_n = bud[0]
    reach = mover.hop_reach if hop_name else 0

    def cap_error(cut):
        where = f"between {src} and {dst} on a {W}x{H} grid"
        if cut.kind == "entries":
            e = NoRoute("search_cap", f"the search held {cut.size} live heap entries {where}, over its memory bound of {_HEAP_CAP}: no verdict (a run may or may "
                                      "not exist); max_nodes does not raise this bound (it is router._HEAP_CAP, about 150 bytes an entry); route in shorter pieces or raise it")
        elif cut.kind == "states":
            e = NoRoute("search_cap", f"the search stored {cut.size} states {where}, over its memory bound of {_STATE_CAP}: no verdict (a run may or may not exist); "
                                      "max_nodes does not raise this bound (it is router._STATE_CAP); route in shorter pieces or raise it")
        else:
            e = NoRoute("search_cap", f"the search used up its work budget (of {budget_n} units at the start of the call) {where}: "
                                      "no verdict (a run may or may not exist); pass a larger max_nodes to search on")
        e.cap = cut.kind
        return e
    cons = getattr(gate, "constrained", None) if callable(gate) else None
    fl = fluid if mover.kind == "pipe" else None
    # the cliffs are closed for the labelling only when the stock holds no explosives AND the grid of the call still has the cliffs the plan's bare grid had (a plan that blasted some earlier
    # leaves a call grid with more ground than the labelling's: ``cap_ok`` is False there only because no cliff is left, not because the stock lacks explosives)
    bare_cliff = getattr(gate, "cliff", None) if cons is not None else None
    cl_flag = (bool(costs.explosive) and stock[costs.explosive] >= 1) or (bare_cliff is not None and not np.array_equal(bare_cliff, cliff))
    res = None
    if cons is None or cons(src, dst, hops=hop_name is not None, cliffs=cl_flag, fluid=fl):     # False: no run with THIS stock and THESE neighbours, no search needed to know it
        try:
            res = _solve_end(W, H, surch_l, cliff_l, bad, pc, nogap, src, dst, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop,
                             own_belt, forced, bud, gate_on)
        except _SearchCap as cut:
            raise cap_error(cut) from None
    if res is None:
        hop_stock = mover.hop_entity is not None and mover.hop_reach >= 2 and stock[mover.hop_entity] != INF
        cap_stock = bool(costs.explosive) and bool(cliff.any()) and ncaps != INF      # explosives matter only where there is a cliff
        if hop_stock or cap_stock:  # is there a run if stock were not a limit?  then say so (``max_hops`` is no stock: it still binds)
            full = mover.hop_reach >= 2 and mover.hop_entity is not None and (max_hops is None or max_hops >= 1)
            if cons is not None and not cons(src, dst, hops=full, cliffs=True, fluid=fl):
                raise NoRoute("no_path", f"no {mover.kind} run from {src} to {dst} over this terrain, whatever the stock")      # not even with unlimited stock (beside a foreign pipe, say)
            if gate_on and budget_n - bud[0] >= max(_STAGE1, budget_n // 8) and not _same_part(sl_on, W, H, src, dst, mover.hop_reach if full else 0):
                # the search above ran past its trip, so the connectivity check was charged and the diagnosis below has little budget left (it could only say search_cap): but no run exists even with unlimited stock (the same
                # over-approximation, on the ground with every cliff and every hop allowed), so the verdict is no_path (seventh review, Opus fix 2)
                raise NoRoute("no_path", f"no {mover.kind} run from {src} to {dst} over this terrain, whatever the stock")
            try:
                r2 = _solve_end(W, H, sl_on, cl_all, bad, pc, nogap, src, dst, pb, costs.piece_price(mover.hop_entity) if full else None,
                                mover.hop_reach if full else 0, tpc, costs.capsule_price() if costs.explosive or costs.unit_prices else 0.0,
                                max_hops if full else None, None, starts, src_hop, dst_hop, own_belt, forced, bud, gate_on)
            except _SearchCap as cut:
                raise cap_error(cut) from None
            if r2 is not None:
                h2 = sum(1 for k in r2[1] if k == "hop")
                c2 = len(_capsule_idx(r2[0], r2[1], cl_all))
                need2 = {}
                if h2:
                    need2[mover.hop_entity] = 2 * h2
                if c2:
                    need2[costs.explosive] = c2
                raise NoRoute("stock", f"a run exists only with {2 * h2} {mover.hop_entity or 'underground'} and {c2} cliff explosives; "
                                       f"the stock holds {'no' if hop_name is None else 2 * cap_u} undergrounds and {ncaps} explosives", need2)
        raise NoRoute("no_path", f"no {mover.kind} run from {src} to {dst} over this terrain")
    chain, kinds, cost = res
    tiles_xy = [(n[0] % W, n[0] // W) for n in chain]
    tileset = set(tiles_xy)
    belt = mover.kind == "belt"
    uname = mover.hop_entity
    pieces = []
    for i, n in enumerate(chain):
        x, y = tiles_xy[i]
        nxt = chain[i + 1] if i + 1 < len(chain) else None
        if n[2]:  # exit of a pair
            pieces.append(Piece(uname, x, y, n[1], "output"))
        elif nxt is not None and kinds[i + 1] == "hop":
            pieces.append(Piece(uname, x, y, nxt[1] if belt else (nxt[1] + 2) % 4, "input"))
        elif nxt is not None:
            pieces.append(Piece(mover.entity, x, y, nxt[1] if belt else -1, None))
        else:
            d = _end_heading(grid, (x, y), n[1] if len(chain) > 1 else None, tileset, True, end_heading) if belt else -1
            pieces.append(Piece(mover.entity, x, y, d, None))
    needs = {}
    for p in pieces:
        needs[p.entity] = needs.get(p.entity, 0) + 1
    for e in list(needs):
        if needs[e] > stock[e]:
            raise NoRoute("stock", f"the run needs {needs[e]} {e} and the stock holds {stock[e]}", dict(needs))
    cap_tiles = tuple((i % W, i // W) for i in _capsule_idx(chain, kinds, cliff_l))
    if cap_tiles:
        needs[costs.explosive] = len(cap_tiles)
    clr = _clearings(grid, costs, tiles_xy)
    return Route(mover.kind, tuple(pieces), float(cost), needs, clr, cap_tiles, sum(c.seconds for c in clr) + len(cap_tiles) * costs.throw_seconds)

# ---------------------------------------------------------------------------------------------------------------- pole searches
# The search is one replaceable function: ``POLE_SEARCH(spl, gpl, W2, offsets, srcw, pp, hfun, wire) -> (path, first_source, cost) | None``
# over padded flat arrays (``spl`` price of a pole on a tile, INF = none; ``gpl`` goal flags; ``offsets(w)`` index deltas within wire ``w``;
# ``srcw`` source node -> its wire; ``hfun`` admissible heuristic).  ``path`` lists the new pole nodes from the source side.
# Belts and pipes go through ``_search`` (also one function: directed edges, so only A* is implemented there).
def _pole_astar(spl, gpl, W2, offsets, srcw, pp, hfun, wire):
    best, prev, heap, cnt = {}, {}, [], 0
    for n in srcw:
        best[n], prev[n] = 0.0, None
        heap.append((hfun(n), hfun(n), cnt, 0.0, n))
        cnt += 1
    heapq.heapify(heap)
    while heap:
        _, _, _, g, n = heapq.heappop(heap)
        if g > best[n]:
            continue
        if gpl[n] and n not in srcw:
            path = []
            while prev[n] is not None:
                path.append(n)
                n = prev[n]
            return path[::-1], n, g
        for d in offsets(srcw.get(n, wire)):
            q = n + d
            s = spl[q]
            if s == INF:
                continue
            ng = g + pp + s
            if ng < best.get(q, INF):
                best[q], prev[q] = ng, n
                hq = hfun(q)
                heapq.heappush(heap, (ng + hq, hq, cnt, ng, q))
                cnt += 1
    return None


def _pole_bidir(spl, gpl, W2, offsets, srcw, pp, hfun, wire):
    """Bidirectional Dijkstra (no heuristic): forward from the sources, backward from every tile that supplies the target.  Wire links are
    symmetric except the first, which is limited by the source's own reach.  Stops when the two fronts together cannot beat the best meeting."""
    N = len(spl)
    gl = [n for n in range(N) if gpl[n] and spl[n] < INF]
    F, B, pf, pb_, hf, hb = {}, {}, {}, {}, [], []
    cnt = 0
    for n in srcw:
        F[n], pf[n] = 0.0, None
        hf.append((0.0, cnt, n))
        cnt += 1
    for n in gl:
        B[n], pb_[n] = 0.0, None
        hb.append((0.0, cnt, n))
        cnt += 1
    heapq.heapify(hf)
    heapq.heapify(hb)
    best, meet = INF, None
    done_f, done_b = set(), set()
    while hf and hb:
        if hf[0][0] + hb[0][0] >= best:
            break
        if hf[0][0] <= hb[0][0]:
            g, _, n = heapq.heappop(hf)
            if g > F[n] or n in done_f:
                continue
            done_f.add(n)
            if n in B and n not in srcw and g + B[n] < best:
                best, meet = g + B[n], n
            for d in offsets(srcw.get(n, wire)):
                q = n + d
                s = spl[q]
                if s == INF:
                    continue
                ng = g + pp + s
                if ng < F.get(q, INF):
                    F[q], pf[q] = ng, n
                    heapq.heappush(hf, (ng, cnt, q))
                    cnt += 1
                    if q in B and q not in srcw and ng + B[q] < best:
                        best, meet = ng + B[q], q
        else:
            g, _, n = heapq.heappop(hb)
            if g > B[n] or n in done_b:
                continue
            done_b.add(n)
            for d in offsets(wire):
                m = n + d
                if m in srcw:
                    if abs(((m % W2) - (n % W2))) ** 2 + abs((m // W2) - (n // W2)) ** 2 > srcw[m] ** 2 + 1e-9:
                        continue
                    # a source is reached from pole n: total = (cost of poles from n to the goal) = g + w(n)
                    tot = g + pp + spl[n]
                    if tot < best:
                        best, meet = tot, ("src", m, n)
                    continue
                s = spl[m]
                if s == INF:
                    continue
                ng = g + pp + spl[n]
                if ng < B.get(m, INF):
                    B[m], pb_[m] = ng, n
                    heapq.heappush(hb, (ng, cnt, m))
                    cnt += 1
                    if m in F and m not in srcw and F[m] + ng < best:
                        best, meet = F[m] + ng, m
    if meet is None:
        return None
    if isinstance(meet, tuple):
        _, first, mid = meet
        head = []
    else:
        head, n, mid = [], meet, meet
        while pf[n] is not None:
            head.append(n)
            n = pf[n]
        first = n
        head.reverse()
    # head: poles from the source up to and including ``meet`` (empty for a source meeting); tail: poles after the meeting node to the goal
    tail = []
    if isinstance(meet, tuple):
        n = mid
        tail.append(n)
    else:
        n = pb_[meet]
        if n is not None:
            tail.append(n)
    if tail:
        while pb_[tail[-1]] is not None:
            tail.append(pb_[tail[-1]])
    return head + tail, first, best


POLE_SEARCH = _pole_astar

# ---------------------------------------------------------------------------------------------------------------- pole lines
def find_pole_line(grid: WorldGrid, mover: Mover, sources: Iterable, targets: Iterable, *, costs: CostModel, stock=None,
                   banned: Iterable = ()) -> Route:
    """The cheapest new poles that wire one of the pole tiles ``sources`` (existing or already planned poles, grid tiles) to a pole whose
    supply area reaches a tile of ``targets`` (the tiles of the machine to power).  Poles stand on land, never on cliff, water or an
    entity; trees and rocks are cleared at their price; the wire spans anything.  A source whose supply area already reaches the target
    gives an empty route of cost 0.  One target entity per call; for several, call again with the poles of the earlier route as sources
    (greedy, not the exact Steiner tree of ``PoleNet``).  Wire reach between two poles is the smaller of the two kinds' reach.  A pole on
    a cliff tile is never used (a cliff band wider than the wire reach is then no route; **[designed]**, listed in docs/SOLVER_ROUTER.md)."""
    if mover.kind != "pole":
        raise ValueError("find_pole_line needs a pole mover")
    sources = [(int(x), int(y)) for x, y in sources]
    targets = [(int(x), int(y)) for x, y in targets]
    if not sources or not targets:
        raise ValueError("sources and targets must not be empty")
    stock = Stock.of(stock, costs.explosive)
    W, H, r = grid.W, grid.H, mover.cover
    goal = np.zeros((H, W), bool)
    for tx, ty in targets:
        goal[max(0, ty - r):max(0, ty + r + 1), max(0, tx - r):max(0, tx + r + 1)] = True
    for s in sources:
        if grid.in_bounds(*s) and goal[s[1], s[0]]:
            return Route("pole", (), 0.0, {}, (), (), 0.0, source=s)
    surch, secs, cliff = costs.tile_arrays(grid)
    surch[cliff] = INF
    for x, y in banned:
        if grid.in_bounds(int(x), int(y)):
            surch[int(y), int(x)] = INF
    pp = costs.piece_price(mover.entity)
    pad = max(1, int(math.floor(mover.wire)))
    W2, H2 = W + 2 * pad, H + 2 * pad
    sp = np.full((H2, W2), INF)
    sp[pad:pad + H, pad:pad + W] = surch
    gp = np.zeros((H2, W2), bool)
    gp[pad:pad + H, pad:pad + W] = goal
    spl, gpl = sp.ravel().tolist(), gp.ravel().tolist()
    offcache = {}

    def offsets(w):
        if w not in offcache:
            offcache[w] = [dy * W2 + dx for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)
                           if (dx or dy) and dx * dx + dy * dy <= w * w + 1e-9]
        return offcache[w]
    bx0, bx1 = min(t[0] for t in targets) + pad, max(t[0] for t in targets) + pad
    by0, by1 = min(t[1] for t in targets) + pad, max(t[1] for t in targets) + pad
    reach_cover = r * math.sqrt(2.0)
    known = costs.gd.poles if costs.gd is not None else {}

    def hfun(n):
        x, y = n % W2, n // W2
        d = math.hypot(max(bx0 - x, 0, x - bx1), max(by0 - y, 0, y - by1)) - reach_cover
        return pp * math.ceil(d / mover.wire - 1e-9) if d > 0 else 0.0
    srcw = {}
    for s in sources:
        n = (s[1] + pad) * W2 + s[0] + pad
        wname = grid.proto_name(*s) if grid.in_bounds(*s) else None
        srcw[n] = min(mover.wire, float(known[wname]["wire"])) if wname in known else mover.wire
    found = POLE_SEARCH(spl, gpl, W2, offsets, srcw, pp, hfun, mover.wire)
    if found is None:
        raise NoRoute("no_path", "no pole line reaches the target over this terrain")
    path, first, cost = found
    tiles = [(q % W2 - pad, q // W2 - pad) for q in path]
    if len(tiles) > stock[mover.entity]:
        raise NoRoute("stock", f"the line needs {len(tiles)} {mover.entity} and the stock holds {stock[mover.entity]}", {mover.entity: len(tiles)})
    clr = _clearings(grid, costs, tiles)
    pieces = tuple(Piece(mover.entity, x, y, -1, None) for x, y in tiles)
    return Route("pole", pieces, float(cost), {mover.entity: len(tiles)}, clr, (), sum(c.seconds for c in clr),
                 source=(first % W2 - pad, first // W2 - pad))

# ---------------------------------------------------------------------------------------------------------------- independent check
def validate_route(grid: WorldGrid, route: Route, mover: Mover, *, costs: CostModel | None = None, fluid: int = 1,
                   end_heading: int | None = None, sources: Iterable = (), targets: Iterable = (), endpoints_fed_ok: bool = False,
                   src_open: int | None = None, dst_open: int | None = None) -> list:
    """Every rule of the module docstring, re-checked from the pieces alone (not from the search).  Returns the violations, [] if valid.
    ``endpoints_fed_ok`` mirrors ``src_feed`` / ``allow_fed_dst`` of ``find_route``: the first and last tile may be fed by an own belt.
    ``src_open`` / ``dst_open`` mirror the pipe end rule of ``find_route`` (None: not checked)."""
    errs, pcs = [], list(route.pieces)
    if not pcs:
        return errs
    W, kind = grid.W, route.kind
    tiles = [p.tile for p in pcs]
    if len(set(tiles)) != len(tiles):
        errs.append("a tile is used twice")
    cleared = {c.entity_id for c in route.clearings}
    fed = None     # the tiles an own belt faces, found here from the own layer (not ``WorldGrid.fed_mask``, which the search uses)
    if kind == "belt":
        fed = set()
        for fy, fx in np.argwhere(((grid.own == int(Own.BELT)) | (grid.own == int(Own.UNDERGROUND))) & (grid.own_dir >= 0)).tolist():
            fdx, fdy = DIRV[int(grid.own_dir[fy, fx])]
            fed.add((fx + fdx, fy + fdy))
    foreign = (grid.own_fluid != 0) & (grid.own_fluid != fluid)
    ug_own = int(Own.UNDERGROUND if kind == "belt" else Own.PIPE_UG)
    bad_t = (Terrain.WATER, Terrain.FOREIGN, Terrain.ENEMY, Terrain.UNEXPLORED)
    cliff_run, runs = 0, []
    for i, p in enumerate(pcs):
        if not grid.in_bounds(p.x, p.y):
            errs.append(f"piece {i} {p.tile} is outside the grid")
            continue
        t = Terrain(int(grid.terrain[p.y, p.x]))
        if t in bad_t:
            errs.append(f"piece {i} {p.tile} stands on {t.name.lower()}")
        if int(grid.own[p.y, p.x]) != int(Own.NONE):
            errs.append(f"piece {i} {p.tile} stands on an own entity")
        if t in (Terrain.TREE, Terrain.ROCK):
            eid = int(grid.entity_id[p.y, p.x])
            if (eid if eid > 0 else -(p.y * W + p.x + 1)) not in cleared:
                errs.append(f"piece {i} {p.tile} stands on an uncleared {t.name.lower()}")
        if kind == "pole" and t == Terrain.CLIFF:
            errs.append(f"pole {i} {p.tile} stands on a cliff")
        if fed is not None and (p.x, p.y) in fed and not (endpoints_fed_ok and i in (0, len(pcs) - 1)):
            errs.append(f"piece {i} {p.tile} stands where an own belt feeds in")
        if kind == "belt" and p.role == "input":  # an underground entry takes items from behind only
            for d, (dx, dy) in enumerate(DIRV):
                nx, ny = p.x - dx, p.y - dy
                if grid.in_bounds(nx, ny) and int(grid.own[ny, nx]) in (int(Own.BELT), int(Own.UNDERGROUND)) and int(grid.own_dir[ny, nx]) == d \
                        and d != p.direction:
                    errs.append(f"underground entry {i} {p.tile} would be side-loaded by the own belt at {(nx, ny)}")
        if kind == "pipe":  # every pipe joins every neighbour; a pipe-to-ground only the one on its open side
            for dx, dy in ([DIRV[p.direction]] if p.role else DIRV):
                nx, ny = p.x + dx, p.y + dy
                if grid.in_bounds(nx, ny) and foreign[ny, nx]:
                    errs.append(f"pipe {i} {p.tile} stands beside a foreign fluid")
        if p.role and kind in GAP_BIT and int(grid.gap[p.y, p.x]) & GAP_BIT[kind][p.direction % 2]:
            errs.append(f"underground end {i} {p.tile} stands inside the gap of an own underground of the same axis")
        if t == Terrain.CLIFF and kind != "pole":
            joined = i > 0 and pcs[i - 1].tile in [(p.x + dx, p.y + dy) for dx, dy in DIRV] and cliff_run > 0 and pcs[i - 1].role != "input"
            cliff_run = cliff_run + 1 if joined else 1
            if not joined:
                runs.append(0)
            runs[-1] += 1
        else:
            cliff_run = 0
    for i, p in enumerate(pcs):         # the entities: a plain piece is the mover's, an underground end is its hop entity; ``needs`` is what the pieces count
        want = mover.hop_entity if p.role in ("input", "output") else mover.entity
        if p.entity != want:
            errs.append(f"piece {i} {p.tile} is a {p.entity}, a {mover.kind} run places {want} there")
    expect = {}
    for p in pcs:
        expect[p.entity] = expect.get(p.entity, 0) + 1
    if route.capsules and costs is not None and costs.explosive:
        expect[costs.explosive] = len(route.capsules)
    have = {e: n for e, n in route.needs.items() if n}
    if costs is None and route.capsules:
        have = {e: n for e, n in have.items() if e in expect}      # (without the prices the explosive's name is not known)
    if have != expect:
        errs.append(f"the route says it needs {dict(sorted(route.needs.items()))}, its pieces count {dict(sorted(expect.items()))}")
    for c in route.capsules:
        cx, cy = int(c[0]), int(c[1])
        if not grid.in_bounds(cx, cy) or int(grid.terrain[cy, cx]) != int(Terrain.CLIFF):
            errs.append(f"a capsule is thrown at {(cx, cy)}, which is not a cliff tile")
    if runs:
        tpc = costs.tiles_per_capsule if costs is not None else 1
        need = sum(math.ceil(n / tpc) for n in runs)
        if len(route.capsules) < need:
            errs.append(f"the run crosses cliffs and needs {need} capsules, the route lists {len(route.capsules)}")
    if kind in ("belt", "pipe"):
        belt = kind == "belt"
        hop_tiles = {p.tile for p in pcs if p.role}
        for i, (a, b) in enumerate(zip(pcs, pcs[1:])):
            dx, dy = b.x - a.x, b.y - a.y
            n = abs(dx) + abs(dy)
            if a.role == "input":
                d = DIRV.index(((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))) if (dx == 0) != (dy == 0) else None
                if b.role != "output" or d is None or not 2 <= n <= mover.hop_reach:
                    errs.append(f"piece {i} starts an underground that does not end straight within reach {mover.hop_reach}")
                    continue
                if belt and not (a.direction == d == b.direction):
                    errs.append(f"underground {i} faces the wrong way")
                if not belt and not (a.direction == (d + 2) % 4 and b.direction == d):
                    errs.append(f"pipe-to-ground {i} faces the wrong way")
                for k in range(1, n):
                    mx, my = a.x + k * DIRV[d][0], a.y + k * DIRV[d][1]
                    if grid.terrain[my, mx] == int(Terrain.UNEXPLORED):
                        errs.append(f"underground {i} passes under unexplored ground")
                    if (int(grid.own[my, mx]) == ug_own and int(grid.own_dir[my, mx]) % 2 == d % 2) or \
                            ((mx, my) in hop_tiles and next(q for q in pcs if q.tile == (mx, my)).direction % 2 == d % 2):
                        errs.append(f"underground {i} passes under another underground of the same axis")
            else:
                if n != 1:
                    errs.append(f"pieces {i} and {i + 1} are not neighbours")
                    continue
                d = DIRV.index((dx, dy))
                if a.role == "output" and a.direction != d:
                    errs.append(f"the exit {i} is not followed straight")
                if belt and a.role is None and a.direction != d:
                    errs.append(f"belt {i} does not face the next piece")
                if belt and b.role == "input" and b.direction != d:
                    errs.append(f"underground entry {i + 1} is side-loaded")
                if not belt and b.role == "input" and b.direction != (d + 2) % 4:
                    errs.append(f"pipe-to-ground {i + 1} does not open towards the run")
        last = pcs[-1]
        if last.role == "input":
            errs.append(f"the run ends in an underground entry at {last.tile} that has no exit")
        if pcs[0].role == "output":
            errs.append(f"the run starts with an underground exit at {pcs[0].tile} that has no entry")
        for i, p in enumerate(pcs):
            if p.role == "output" and i > 0 and pcs[i - 1].role != "input":
                errs.append(f"underground exit {i} at {p.tile} is not preceded by its entry")
            if p.role not in (None, "input", "output"):
                errs.append(f"piece {i} has an unknown role {p.role!r}")
        if not belt:
            if src_open is not None and pcs[0].role and pcs[0].direction != src_open:
                errs.append(f"the pipe-to-ground at the source opens towards {pcs[0].direction}, the end rule asks for {src_open}")
            if dst_open is not None and last.role and last.direction != dst_open:
                errs.append(f"the pipe-to-ground at the sink opens towards {last.direction}, the end rule asks for {dst_open}")
        if belt and not 0 <= last.direction <= 3:
            errs.append("the last belt has no heading")
        elif belt and end_heading is None:    # a plain belt and an underground exit alike: items leave in the direction it faces
            fx, fy = last.x + DIRV[last.direction][0], last.y + DIRV[last.direction][1]
            if (fx, fy) in set(tiles):
                errs.append("the last belt faces into the run")
            elif grid.in_bounds(fx, fy) and int(grid.own[fy, fx]) in (int(Own.BELT), int(Own.UNDERGROUND)):
                errs.append("the last belt faces into an own belt")
        elif belt and last.direction != end_heading:
            errs.append("the last belt does not face the heading that was asked for")
        elif belt and (last.x + DIRV[last.direction][0], last.y + DIRV[last.direction][1]) in set(tiles):     # a given heading may point at an own belt, never into the run
            errs.append("the last belt faces into the run")
        elif belt:                  # nor head-on into an own belt that faces back at it
            fx, fy = last.x + DIRV[last.direction][0], last.y + DIRV[last.direction][1]
            if grid.in_bounds(fx, fy) and int(grid.own[fy, fx]) in (int(Own.BELT), int(Own.UNDERGROUND)) and int(grid.own_dir[fy, fx]) == (last.direction + 2) % 4:
                errs.append("the last belt faces head-on into an own belt")
    else:
        known = costs.gd.poles if costs is not None and costs.gd is not None else {}
        src = [(int(x), int(y)) for x, y in sources]
        prevs = ([s for s in src] if src else []) + []
        first = pcs[0]
        if src:
            known = costs.gd.poles if costs is not None and costs.gd is not None else {}

            def reach_of(s):
                nm = grid.proto_name(*s) if grid.in_bounds(*s) else None
                return min(mover.wire, float(known[nm]["wire"])) if nm in known else mover.wire
            if not any(math.hypot(first.x - s[0], first.y - s[1]) <= reach_of(s) + 1e-9 for s in src):
                errs.append("the first pole is out of wire reach of every source (the smaller of the two poles' reach counts)")
        for a, b in zip(pcs, pcs[1:]):
            if math.hypot(a.x - b.x, a.y - b.y) > mover.wire + 1e-9:
                errs.append(f"poles {a.tile} and {b.tile} are out of wire reach")
        tg = [(int(x), int(y)) for x, y in targets]
        if tg and not any(max(abs(pcs[-1].x - tx), abs(pcs[-1].y - ty)) <= mover.cover for tx, ty in tg):
            errs.append("the last pole's supply area does not reach the target")
    return errs