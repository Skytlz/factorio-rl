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


class _SearchCap(Exception):
    """Internal: a search used up its node budget (``find_route`` turns it into ``NoRoute("search_cap")``)."""


_MASK64 = (1 << 64) - 1


def _zob(v: int) -> int:
    """A fixed 64-bit hash of an int (splitmix64 finaliser): the search keys a partial run by the set of tiles and hops it used."""
    z = (v * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


# Work units: one node expansion is 1 (about 19 us of CPython on 256 x 256 maps with real prices); a path-checking (``simple`` / ``exact``) expansion
# also walks the partial run, and every ``_WALK`` steps of such a walk are one more unit (measured: 363 us per ``simple`` and 534 us per ``exact`` expansion on
# long runs, 5 to 20 us on short ones).  So a budget counts work, not expansions, and one number bounds the TIME of a call; it is not a clock (determinism).
_WALK = 64


SEARCH_BUDGET = 1_000_000   # work units of a ``find_route`` call by default (execution-time planning); CONNECT's mask-time planning passes far less


def default_search_cap(W: int = 0, H: int = 0) -> int:
    """The work budget of one ``find_route`` call (all its searches, the stock diagnosis and the pre-check together), ``SEARCH_BUDGET`` = 1 000 000 units,
    the same for every grid.  A unit is one relaxed node expansion (about 19 us of CPython on 256 x 256 with real prices) plus one unit per 64 steps a
    path-checking expansion walks along its partial run; the pre-check counts W x H / 20.  What it bounds is TIME, not a clock (determinism):
    in the worst case every unit is a full-price relaxed expansion, 1 000 000 x 19 us = 19 s per call; measured (CPU seconds on the shared dev PC)
    the hardest 256 x 256 instance built, a sink on a two-tile island that only an underground reaches, takes about 3.1 s per 400 000 units, see
    docs/SOLVER_ROUTER.md for the table.  A run that exists is found in a part of the grid (a 60 x 60 open grid on tie-rich unit prices takes about
    25 000 units, the 7 x 6 grid of the second review proves "no run" in at most 16 000), a goal walled off by terrain is caught long before the cap
    by the connectivity pre-check (``_same_part``).  ``find_route(max_nodes=...)`` takes an int or a shared one-item list; CONNECT passes 50 000 per
    target when it builds the masks (``connect.MASK_BUDGET``)."""
    return SEARCH_BUDGET


def _same_part(surch, W: int, H: int, P: tuple, T: tuple, reach: int) -> bool:
    """A cheap over-approximation of "a run can exist": are the tiles ``P`` and ``T`` in one part of the ground a belt or pipe may stand on (4-connected
    tiles with a finite price), where two parts also join across a straight gap of 1 to ``reach - 1`` tiles?  The router needs more than this (the
    gap rules, headings, the end rule), so True means "maybe" and False means surely no run."""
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
    lp, lt = int(L[P[1], P[0]]), int(L[T[1], T[0]])
    return lp >= 0 and lt >= 0 and find(lp) == find(lt)


def _search(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, max_u, max_k, simple, start_heads=(0, 1, 2, 3),
            src_hop=None, dst_hop=None, exact=False, ub=INF, budget=None, own_belt=None, floor=0):
    """Cheapest run, or None.  Node = (tile index, heading, inside a hop, hops used, capsules used, blast cover left, path hash); the hops and
    capsules are carried only where they matter: ``max_u`` / ``max_k`` None means the count is not tracked (it is checked afterwards).
    Pipe end rule (``src_hop`` / ``dst_hop``, both None for belts and for the default): ``src_hop`` is the only heading in which a hop may start on the
    source tile (-1: none), ``dst_hop`` the only heading in which a hop may end on the sink tile (None: none, as always).  They restrict the moves of
    the one search, so the result is the cheapest run that keeps the rule.

    ``simple`` forbids a tile twice and two clashing pairs.  Then the pruning by ``best[node]`` is NOT sound (a cheaper partial run that already used a
    tile removes the only continuation that works), so a ``simple`` search is a fast heuristic: it never returns an invalid run, and it may miss one.
    ``exact`` (implies ``simple``) keys a partial run by the hash of its tiles and hops, so only two runs that used exactly the same ones are
    compared: the answer is the true cheapest self-avoiding run.  It is as slow as that sounds: ``ub`` (only runs cheaper than it are kept) and
    ``budget`` (a one-item list, the work units left: 1 per expansion and 1 per ``_WALK`` steps walked along partial runs; ``_SearchCap`` when it falls below ``floor``) bound it.  ``own_belt`` (flat list of tiles that hold an own belt)
    switches on the end rule of a belt run without ``end_heading``: a run is accepted at the sink only if some heading from it faces neither the
    run nor an own belt."""
    simple = simple or exact
    walked = [0]        # steps taken walking partial runs since the last expansion (charged to the budget as work)
    DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
    pidx, tidx, tx, ty = P[1] * W + P[0], T[1] * W + T[0], T[0], T[1]
    hop = reach >= 2 and pug is not None and (max_u is None or max_u >= 1)
    # a step costs at least pb for one tile, a hop at least 2 * pug - pb for at most ``reach`` tiles: both bounds per tile of Manhattan distance
    hs = max(0.0, min(pb, (2 * pug - pb) / reach)) if hop else pb
    ubf = ub - 1e-9
    cost0, k0, c0 = pb + surch[pidx], 0, 0
    if cliff is not None and cliff[pidx]:
        if max_k is not None and max_k < 1:
            return None
        cost0, k0, c0 = cost0 + cap_price, (1 if max_k is not None else 0), tpc - 1
    best, prev, heap, cnt = {}, {}, [], 0
    h0 = hs * (abs(P[0] - tx) + abs(P[1] - ty))
    z0 = _zob(pidx) if exact else 0
    if cost0 + h0 < ubf:
        for h in start_heads:
            n = (pidx, h, False, 0, k0, c0, z0)
            best[n], prev[n] = cost0, None
            heap.append((cost0 + h0, h0, cnt, cost0, n))
            cnt += 1
    heapq.heapify(heap)

    def on_path(node, idx):
        n = 0
        while node is not None:
            n += 1
            if node[0] == idx:
                walked[0] += n
                return True
            pr = prev[node]
            node = pr[0] if pr else None
        walked[0] += n
        return False

    def pair_clash(node, a, b):
        nd, n = node, 0
        while nd is not None:
            n += 1
            pr = prev[nd]
            if pr is None:
                break
            if pr[1] == "hop" and _pair_clash(a, b, pr[0][0], nd[0], W):
                walked[0] += n
                return True
            nd = pr[0]
        walked[0] += n
        return False

    def end_has_heading(node, arrival):
        """Does some heading from the sink face neither a tile of the run nor an own belt (off the grid counts as free)?"""
        run = set()
        while node is not None:
            run.add(node[0])
            walked[0] += 1
            pr = prev[node]
            node = pr[0] if pr else None
        for d in range(4):
            fx, fy = tx + DX[d], ty + DY[d]
            if fx < 0 or fy < 0 or fx >= W or fy >= H:
                return True
            f = fy * W + fx
            if f not in run and not own_belt[f]:
                return True
        return False
    goal = None
    while heap:
        _, _, _, g, node = heapq.heappop(heap)
        if g > best[node]:
            continue
        if budget is not None:
            budget[0] -= 1 + walked[0] // _WALK
            walked[0] = 0
            if budget[0] < floor:
                raise _SearchCap()
        idx, h, via, u, k, c, z = node
        if idx == tidx and (not via or dst_hop is not None):
            if own_belt is None or end_has_heading(node, h):
                goal = node
                break
            continue
        x, y = idx % W, idx // W
        for m in range(4):
            if via and m != h:
                continue
            nx, ny = x + DX[m], y + DY[m]
            if nx < 0 or ny < 0 or nx >= W or ny >= H:
                continue
            q = ny * W + nx
            s = surch[q]
            if s == INF or q == pidx:  # a run never comes back to its source tile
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
            if simple and on_path(node, q):
                continue
            ng = g + add
            hh = hs * (abs(nx - tx) + abs(ny - ty))
            if ng + hh >= ubf:
                continue
            nn = (q, m, False, u, nk, nc, z ^ _zob(q) if exact else 0)
            if ng < best.get(nn, INF):
                best[nn], prev[nn] = ng, (node, "step")
                heapq.heappush(heap, (ng + hh, hh, cnt, ng, nn))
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
                    if s < INF and (e != tidx or dst_hop == h) and e != pidx and not bd[e] and not (simple and (on_path(node, e) or pair_clash(node, idx, e))):  # the sink is entered by a belt, never left behind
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
                            if ng + hh < ubf:
                                nn = (e, h, True, u + 1 if max_u is not None else 0, nk, nc, z ^ _zob(e) ^ _zob(W * H + idx * (W * H) + e) if exact else 0)
                                if ng < best.get(nn, INF):
                                    best[nn], prev[nn] = ng, (node, "hop")
                                    heapq.heappush(heap, (ng + hh, hh, cnt, ng, nn))
                                    cnt += 1
                if nogap[e] or pcs[e]:
                    break
    if goal is None:
        return None
    chain, kinds, node = [], [], goal
    while node is not None:
        pr = prev[node]
        chain.append(node)
        kinds.append(pr[1] if pr else None)
        node = pr[0] if pr else None
    chain.reverse()
    kinds.reverse()
    return chain, kinds, best[goal]


def _solve_run(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, own_belt, budget):
    """``_solve_stages`` with a cheap exit for the goal that no run reaches: the stages first get an eighth of ``budget``; if that is not enough, the
    connectivity pre-check (``_same_part``) says whether the goal can be reached at all, and only then do they go on with the rest."""
    total = budget[0]
    if total <= 0:
        raise _SearchCap()
    args = (W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, own_belt, budget)
    if total // 8 >= 2000:
        try:
            return _solve_stages(*args, total - total // 8)
        except _SearchCap:
            pass
        budget[0] -= W * H // 20
        if not _same_part(surch, W, H, P, T, reach if pug is not None else 0):
            return None
    return _solve_stages(*args, 0)


def _solve_stages(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop, own_belt, budget, floor):
    """The cheapest valid run, or None; ``_SearchCap`` if the work budget falls below ``floor``.  One budget serves every stage:

    1. the relaxed search (a tile may be used twice) with the hops and capsules untracked: fast, and a lower bound of everything below;
    2. where a run (of any stage) uses more hops or capsules than the stock holds, or repeats a tile, or lets two undergrounds clash, the search is repeated
       with the counts tracked / the path checked (``simple``: sound but pruned by ``best[node]``, so it may miss a run);
    3. a ``simple`` search that finds nothing is repeated ``exact`` (it can still find a run, and says None only if there is none): on a small region this
       is a proof, on a big one the budget ends it (``_SearchCap``, reported as ``search_cap``, "no verdict");
    4. a ``simple`` run dearer than the relaxed lower bound is looked up again ``exact`` for a cheaper one (``ub`` = its cost, the counts tracked), with a
       thirty-second of the budget at most; running out of it keeps the run already found.
    ``exact`` keys a partial run by a 64-bit hash of its tiles and hops, so "the cheapest" and "no run" hold up to a hash collision."""
    total = budget[0]

    def run(simple, tu, tk, floor=floor, **kw):
        return _search(W, H, surch, cliff, bad, pc, nogap, P, T, pb, pug, reach, tpc, cap_price, cap_ug if tu else None, cap_k if tk else None, simple,
                       starts, src_hop, dst_hop, own_belt=own_belt, budget=budget, floor=floor, **kw)
    track_u = track_k = simple = False
    lower, res = 0.0, None
    for _ in range(8):
        was_simple = simple
        res = run(simple, track_u, track_k)
        if res is None and simple:
            res = run(True, track_u, track_k, exact=True)
        if res is None:
            break
        chain, kinds, cost = res
        tiles = [n[0] for n in chain]
        again = False
        if cap_ug is not None and sum(1 for k in kinds if k == "hop") > cap_ug and not track_u:
            track_u, again = True, True
        if cap_k is not None and len(_capsule_idx(chain, kinds, cliff)) > cap_k and not track_k:
            track_k, again = True, True
        pairs = [(chain[i - 1][0], chain[i][0]) for i in range(1, len(chain)) if kinds[i] == "hop"]
        clash = any(_pair_clash(*pairs[i], *pairs[j], W) for i in range(len(pairs)) for j in range(i))
        if (len(set(tiles)) != len(tiles) or clash) and not simple:
            simple, again = True, True
        if not was_simple:
            lower = max(lower, cost)       # a relaxed run is a lower bound of every constrained one
        if not again:
            break
    else:
        raise NoRoute("conflict", "the cheapest run keeps standing on one tile twice")
    if res is not None and simple and res[2] > lower + 1e-9:
        try:
            better = run(True, True, True, exact=True, ub=res[2], floor=max(floor, budget[0] - max(2000, total // 32)))
        except _SearchCap:
            better = None
        if better is not None:
            res = better
    return res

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
               allow_fed_dst: bool = False, src_open: int | None = None, dst_open: int | None = None, max_nodes=None) -> Route:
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
    ``max_nodes``: the work budget of the whole call (default ``default_search_cap()`` = ``SEARCH_BUDGET``, 1 000 000 work units, see there; the path-checking and exact searches, the stock diagnosis and the pre-check are charged to it too), or a one-item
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
    own_belt = None
    if mover.kind == "belt" and end_heading is None:
        own_belt = ((grid.own == int(Own.BELT)) | (grid.own == int(Own.UNDERGROUND))).ravel().tolist()
    bud = max_nodes if isinstance(max_nodes, list) else [default_search_cap(W, H) if max_nodes is None else int(max_nodes)]
    budget_n = bud[0]
    reach = mover.hop_reach if hop_name else 0

    def cap_error():
        return NoRoute("search_cap", f"the search used up its work budget (of {budget_n} units at the start of the call) between {src} and {dst} on a {W}x{H} grid: "
                                     "no verdict (a run may or may not exist); pass a larger max_nodes to search on")
    try:
        res = _solve_run(W, H, surch_l, cliff_l, bad, pc, nogap, src, dst, pb, pug, reach, tpc, cap_price, cap_ug, cap_k, starts, src_hop, dst_hop,
                         own_belt, bud)
    except _SearchCap:
        raise cap_error() from None
    if res is None:
        if cap_u != INF or not cap_ok or ncaps != INF:  # is there a run if stock were not a limit?  then say so
            full = mover.hop_reach >= 2 and mover.hop_entity is not None
            try:
                r2 = _solve_run(W, H, sl_on, cl_all, bad, pc, nogap, src, dst, pb, costs.piece_price(mover.hop_entity) if full else None,
                                mover.hop_reach if full else 0, tpc, costs.capsule_price() if costs.explosive or costs.unit_prices else 0.0,
                                None, None, starts, src_hop, dst_hop, own_belt, bud)
            except _SearchCap:
                raise cap_error() from None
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