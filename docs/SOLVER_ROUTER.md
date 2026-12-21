# World grid, router and cost model (slice H of the scripted executor)

Status: interface committed first (wave 2, branch `wave2-slice-H`), implementation and tests in the same slice.  Labels as in
`docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/{grid,costs,router}.py`,
tests `tests/test_solvers_router.py`.  Pure Python; nothing here runs, reads or needs the game.  Nothing in `factorio_rl/spec.py`, the
simulator or the arena code changed.

## 1. Interface (what slices J, K, Q, R call)

```python
from factorio_rl.solvers import (WorldGrid, Terrain, Own, Mover, CostModel, Stock, NoRoute, Piece, Clearing, Route,
                                 find_route, find_pole_line, validate_route, raw_values)
```

* `WorldGrid(terrain, own=None, own_dir=None, own_fluid=None, proto=None, entity_id=None, gap=None, names=(), origin=(0, 0))`: arrays
  `[H, W]`, tile `(x, y)` is `array[y, x]`.  `terrain` holds `Terrain` (FREE, WATER, CLIFF, TREE, ROCK, ORE, FOREIGN, ENEMY, UNEXPLORED), `own` holds
  `Own` (NONE, BELT, UNDERGROUND, PIPE, PIPE_UG, POLE, OTHER) with the heading in `own_dir` (0 N, 1 E, 2 S, 3 W, the arena's) and the fluid network
  in `own_fluid`; `proto` indexes `names` (the tree, rock or own entity on the tile); `entity_id` groups the tiles of one big rock.  Helpers:
  `WorldGrid.empty(w, h)`, `WorldGrid.from_text(rows)` (ASCII art for tests), `copy()`, `fed_mask()`, `with_route(route, fluid=1)` (the grid after the route
  is built: use it for the next route so that routes never cross), `to_world(tile)`.
* `Mover.belt(gd, belt="transport-belt", underground="")`, `Mover.pipe(gd)`, `Mover.pole(gd, pole)`: profiles read from `GameData`
  (underground reach, wire reach, supply area).
* `CostModel.from_gamedata(gd, lam=1.0, credit_yield=0.0, ore_penalty=3.0, value_overrides=None)` and `CostModel.unit(gd)` (every piece costs 1, trees and rocks
  are walls, ore is ordinary ground: the model of `BeltOracle` at `hop_cost=1`).  Prices must be positive and an underground pair may not cost less than one belt
  (`ValueError`).
* `find_route(grid, mover, src, dst, *, costs, stock=None, end_heading=None, banned=(), max_hops=None, fluid=1, src_feed=None, allow_fed_dst=False, src_open=None, dst_open=None, max_nodes=None) -> Route`: belts and pipes.
  `src_feed` (a heading) says that an own belt already feeds the source tile: the run continues it, and an underground entry at the source may only face that heading;
  `allow_fed_dst=True` lets the sink be a tile that an own belt feeds (a merge).  Both are additive; without them such an endpoint is `blocked_endpoint` with the reason
  "an own belt feeds into it".  A pipe end beside a different fluid is `blocked_endpoint` ("beside a foreign fluid").
* `find_pole_line(grid, mover, sources, targets, *, costs, stock=None, banned=()) -> Route`: poles.
* `Route(kind, pieces, cost, needs, clearings, capsules, builder_seconds, source)`; `Route.placements(grid=None)` gives the arena encoding
  `(entity, x, y, direction, variant)`; `Piece(entity, x, y, direction, role)` with role `input` / `output` for an underground pair.
* `NoRoute(code, reason, needs)`, codes `blocked_endpoint`, `no_path`, `stock`, `conflict`, `search_cap`; for `stock`, `needs` is a dict item -> count that the run would consume,
  so that the executor knows what to craft (the router does not search for a run that fits the stock: no material-limited search).  `stock` is raised only where a VALID run
  (one that never stands on a tile twice) exists with an unlimited stock.  `search_cap` (slice H3) says that the search used up its work budget (`max_nodes`, default
  `default_search_cap()` = `SEARCH_BUDGET` = 1 000 000 work units): no verdict, a run may or may not exist.  After the second review's round 2 `stock` is true to its
  word: every search stage re-checks the hop and capsule counts of its run against the stock, so it is raised only when no run fits the stock and one with an unlimited stock exists.
  `src_feed` must name the heading of an own belt that really feeds the source tile, and no other own belt may feed that tile from the side (else `blocked_endpoint`: it used to side-load the entry silently).
* `validate_route(grid, route, mover, ...)` (slice H4) also checks the pieces' entities against the mover, `Route.needs` against what the pieces and capsules consume, and a head-on `end_heading`.  `max_hops` is the caller's
  cap, not a stock: with `max_hops=0` a grid whose only runs need an underground is `no_path` (it used to raise `stock` regardless), and the `stock` diagnosis keeps the cap (`stock` is raised only where a run with the cap exists and the stock is what is short).
* `stock`: a mapping item -> count.  Items not listed are unlimited, except the cliff explosive, which counts 0 unless listed.
## 2. What it does

**Search.**  Belts and pipes: A* over (tile, heading, inside-a-hop); an underground pair is one edge of 2 to `hop_reach` tiles (`hop_reach` is the displacement between
the two ends: belt 5, a gap of 4; pipe-to-ground 10, a gap of 9, both read from the prototype and settled in docs/MICRO.md section 13.1) that must leave straight and is
followed by a straight step, as in `BeltOracle.route`.  The heuristic per tile of Manhattan distance is `max(0, min(belt, (2 * underground - belt) / reach))` with hops on,
`belt` without: admissible and consistent.  **The router may start a run with an underground at the source** (the arena oracle cannot), so the real `BeltOracle` can be up to one
hop longer than the router; the planned game test is therefore "the router's count is never longer", not "equal".  A run never comes back to its source and never passes
the sink before ending; a later hop never passes under an earlier underground of the same axis (a pair clash, banned edge by edge by the exact search below).  Edges are directed (heading, entry and
exit), so only the one-directional search exists for them: `router._search` is the single function, replaceable.  Pole lines: the tile is the state,
wire reach links any two land tiles within it (the wire spans water, cliffs and everything else); `router.POLE_SEARCH` is the single replaceable search,
`_pole_astar` (default) or `_pole_bidir` (bidirectional Dijkstra, no heuristic, same interface and same cost).  The caller's interface is unchanged by the choice.
Bidirectional search was **considered, not needed**: `_pole_bidir` is correct (same cost on 60 random maps) but it is not bidirectional A*, and with the tighter
heuristic plain A* is fast enough.
Stock limits (undergrounds, explosives) are tracked in the state only when the cheapest run exceeds them (a second search, with a counter in the state of the
nodes that need it); a run that stands on a tile twice, or two hops that clash, is excluded by the exact search below.

**The exact search (slice H4, issues 10, 11, 15).**  The relaxed search (a tile may be used twice, no stock counters) is exact and its cost is a lower bound.  The cheapest
VALID run is found by branch and bound over relaxed searches (`_solve_stages`): search the relaxed problem; if the run it returns is valid and fits the stock, it is the
answer; if it stands on a tile twice, split into two sub-problems, one that bans the tile in the state where the run first used it and one that bans the other use (the second
use of the tile, and for a clash of two undergrounds the hop edge), and take the cheaper valid answer of the best-first queue; a sub-problem whose relaxed cost is not below the best valid run is dropped.
A step that reverses the one before it is never taken (a U-turn on one tile is not a branch), which keeps the tree small.  The old "simple" heuristic, the hash-keyed "exact" search and the quarter,
sixteenth and thirty-second of the budget are gone: no stage keys a partial run by a hash of its tiles.  The state is a packed integer `(tile, heading, inside-a-hop)`; the counters of hops
and capsules are added to it only for the nodes whose relaxed run exceeds the stock (a flag per node).  Memory is one entry per live state (and bounded, see the memory table of section 3), and the answer is **independent of the budget**:
a budget that is too small raises `search_cap`, it never returns a dearer run (the old "cheapest" depended on how much of the budget the heuristic stage had left).  The end rule of a belt run (the
last belt faces a tile that is not a tile of the run) is decomposed the same way, by banning the tile the last belt faces, so a head-on `end_heading` (the last belt facing back at the tile it came
from) is no longer a run: `find_route` and `validate_route` both reject it (issue 15; the old brute-force oracles of the suite accepted it too).  A sink with no free neighbour is `no_path`
at once, a sink whose neighbours are all water or foreign entities too; a cliff neighbour is not a wall, it can be blasted, so that sink is a `stock` error where the explosives are missing.

**Long runs, ties and the verdict (fourth review, R1 R6 R8).**  *Ties.*  The real belt price (1.765) is not exact in floating point, so on a long straight run the f values of the nodes along the run differ by dust (1e-13 and more), the heap broke those ties by dust, and the search expanded every node of a growing plateau (a straight run of 200 tiles on an empty 512 x 512 grid used 986 894 units and ended in `search_cap`).  The cause is fixed, not the budget: the heap key is `(f rounded to 6 decimals, h, count, node, f)` (`int(f x 1e6 + 0.5)`, not `round`, which costs 6 % of a search), so nodes of one price bucket are taken by the larger g (smaller h) first, and after the goal is popped the search goes on only for entries whose f is below the goal's g by more than `_TIE = 2e-10 + 1e-13 x g`, which keeps the answer the exact cheapest run (the brute-force comparison below is unchanged).  Costs are the same as before the change.  *Cap names.*  A `search_cap` now says which bound stopped the search: the work budget (`max_nodes`, with its value), the heap (`router._HEAP_CAP` live entries) or the state dict (`router._STATE_CAP` states); `NoRoute.cap` is `"work"`, `"entries"` or `"states"` (None for other codes).  *The verdict is monotone in `max_nodes`.*  The disconnected-ground proof used to be a pre-check that was charged only when the budget was big enough, so a budget of 16 000 units could say `search_cap` where 15 000 said `no_path`.  Now `_solve_run` hands the search a one-shot connectivity gate (`_Gate`): when the search has used `trip = max(2000, budget / 8)` units (`_STAGE1`; the first stage of the code before the fourth review, so a goal no run reaches reads `no_path` from a budget of 16 000 on, on every grid size, as it did, and an ordinary search of the default budget, whose trip is 125 000 units, never pays for the flood fill; a trip of 2 000 on every search made it a tax, 22 ms on 128 x 128, +60 % on the typical-call median with unit prices; a trip of `min(max(2000, W x H), 40 000)` in the fourth review's last commit fired late on big grids, the fifth review's R1: `search_cap` up to 20 000 units on 150 x 150, 40 000 on 256 x 256 and 50 000 on 512 x 512) it runs the flood fill once (W x H / 20 units, charged AFTER the search it served, seventh review 7-R1: charged when it fired, it took a run that fitted the budget on a big grid, see below; the charge may take the budget below 0, and a later search of the same call then pays for it, so a disconnected goal is `no_path` at every budget from 16 000 on whatever the grid); a disconnected pair is `no_path`, a connected pair goes on to `search_cap` or its proof.  `no_path` therefore never turns into `search_cap` when the budget grows, and a verdict that a budget gives, every larger budget gives too, although it does NOT cost the same units at every budget: the trip, hence the units a `no_path` costs, grows with the budget (an eighth of it, at least 2 000), see the seventh review below (measured on grids of 4 x 3 to 5 x 3 tiles, steps of 250 units from 0 to 50 000, unit and real prices: 0 violations after, 8 before, the first at 16 000 to 17 250 units where 15 603 had been enough on a 4 x 4 grid).  *Head-on into an own belt (R8).*  A belt run whose `end_heading` makes the last belt face an own belt or underground that faces back at it (a head-on pair: neither carries anything) is `no_path` for `find_route` and an error for `validate_route`, like the head-on into the run's own tile; the exhaustive oracles of the suite and the reviewer's brute force apply the same rule.

**Bounded pockets (slice H4).**  `_closed_off` floods at most 128 tiles (`_POCKET`) around the source and around the sink (jumps over a gap and the banned neighbour of the sink included);
if either end is shut in by a pocket that no underground leaves, the answer is `no_path` before any search.  A sink ringed by unexplored ground, a sink walled in by its own belts and an island that
a hop reaches are decided by that check or by a small search.  The pre-check `_same_part` of slice H3 (parts joined across gaps up to the hop reach: an over-approximation, so "different parts" means
surely no run) still answers `no_path` once an eighth of the budget is spent.

**Counters and the budget.**  `router.STATS` (`searches`, `expanded`, `peak_entries`, `nodes`) **accumulates over calls** and is never reset by the router (a test or a tool that wants one call's numbers sets the four counters to 0 first, as `_fresh_stats` of the tests does) so it describes the calls since the last reset: the tests bound work units and live entries, never a
wall clock or a memory meter.  **One work budget bounds the time of a call**: a single list of work units shared by every search of the call, the stock diagnosis and the pre-checks; `max_nodes` may be such a
list so that several calls share it (CONNECT shares one per target, fluids one per plan: `FluidParams.search_budget`, default `SEARCH_BUDGET`; before slice H4 every pipe run of a plan had its own 1 000 000
units).  A relaxed expansion is 1 unit (about 19 us on 256 x 256), the flood fill of the pocket check is not charged (at most 128 tiles per end), the pre-check W x H / 20 (charged after the search that carried it).  No wall clock is read, so a call is deterministic.  Default (`SEARCH_BUDGET`) 1 000 000
units for every grid.  CONNECT passes 50 000 per target while it builds the masks (`connect.MASK_BUDGET`), in round-robin slices per candidate (docs/SOLVER_CONNECT.md), and the default when it plans the chosen
target.  **Worst case:** at most 1 000 000 x 19 us = 19 s per call if every unit were a full relaxed expansion; the hardest instance built so far (the island of the table in section 3) takes 1.6 s at 128 x 128 and
5.0 s at 256 x 256.  The earlier text of this section, that the budget is split in fractions between a heuristic and an exact stage, described the code of slice H3 and is gone with it.

**Prices** (`costs.py`).  piece = raw-material value of its recipe closure from `GameData` (`raw_values`: ore, coal, stone, wood 1, crude oil 0.1, water 0, plus
0.05 per crafting second; the idea of `MacroSpec._item_values` over all recipes); clearing a tree or rock = `max(0, lam * mining_time / mining_speed -
credit_yield * value(yield))` plus a tie-break epsilon (an entity that covers several tiles is charged once, in equal shares); ore = `ore_penalty`;
a cliff tile = nothing while a capsule's blast covers it, else one capsule (`value(cliff-explosives) + lam * throw seconds`); a capsule covers
`floor(2 * radius)` = 3 tiles in a line (**[designed]**; capsules per crossing are **[unverified]** until slice E3's game test).  `lam = 1.0`, `credit_yield =
0.0`, `ore_penalty = 3.0` are **[guess]**es and parameters.  With the default `credit_yield=0` clearing always costs builder time (a tree 1.1 s, a rock 4 to 6 s,
against a belt tile at 1.77 raw units); a positive credit sets the yield against it, never below 0.

**Terrain** (`Terrain` x piece).  Belt and pipe: free ok; tree, rock priced; ore priced up; water, foreign, enemy, unexplored, own entities impassable but
an underground passes under water, cliffs, trees, rocks, foreign and own entities (not under unexplored ground, not under an underground of its own kind and
axis); cliff impassable while the explosive stock is 0, else capsules (listed in `Route.capsules`).  Pole: land only (never cliff, a deviation from
the design table, listed below), trees and rocks priced, wire spans anything.  A belt is never put where an own belt feeds in; a pipe is never put beside a
different fluid (`own_fluid`); the last belt never faces into the run or, unless `end_heading` says so, into an own belt (the search enforces it, so `end_heading=None` no longer yields a run that `validate_route` rejects).

**Stock.**  Listed items have their count; unlisted items are unlimited, except the cliff explosive, which is 0 unless listed.  A route that needs more
than the stock raises `NoRoute("stock")` when a valid one exists with more stock, `no_path` otherwise.

## 3. Tests and measurements

`tests/test_solvers_router.py` (130 pure tests after the fourth review, 124 after the review fixes of slice H4; 107 after slice H3 and its round 2) on synthetic maps (text maps, random maps of 8x8 to 45x45, seeds named in the tests).  Adversarial cases:
water wider than the reach (no route), no undergrounds in stock, a full-height own belt (must be crossed under), cliff with stock 0 (detour or no route), with
stock and a dear detour (crosses, capsules listed), with stock and a cheap detour (detours), the same map flipped by the stock alone, a cliff band thicker than one
blast (two capsules; stock 1 fails), an underground under a cliff with no explosives, dear against cheap clearing flipping the route, a multi-tile rock charged once,
a pole line over water within wire reach and refused beyond it, poles never on cliffs, no foreign fluid beside a pipe, an own belt feeding a tile, the last belt
not facing an own belt, the validator rejecting hand-built bad runs, 25 random maps with runs stamped one after the other (no shared tile, none on scenery) and
every result of 100 random realistic runs passing `validate_route`.  Equivalence: on 360 random grids (8 to 12 tiles, hop budgets 0, 1, 3) the piece count of
`find_route` in unit mode equals a port of `BeltOracle.route` at `hop_cost=1` in every routed case, and the router finds a run whenever the port does.  Pole lines
are never longer than a 7-tile-lattice A* on 80 random 40x40 maps (and shorter in some); bidirectional and A* pole searches return the same cost on 60 random maps.
The `factorio` game tests of section 8.2 (observations of 2 048 arenas of levels 8a, 8b, 9 and level 5) are **not written**: no game was run here.

Router speed, re-measured after the review fixes, one run on a shared Windows PC (other jobs were running), median of 5, CPython, maps with 15 % scattered trees, rocks, water
and cliffs, a 100-tile run, real prices: belt 128x128 19 ms, 256x256 29 ms, 512x512 58 ms (before the tighter heuristic: 319 / 454 / 505 ms); unit prices (hops
everywhere) 91 / 99 / 194 ms; pipe 47 / 80 / 86 ms; pole line (100 x 40 tiles) A* 25 / 29 / 54 ms, bidirectional Dijkstra 264 / 493 / 540 ms (about 10 times slower).
Numbers vary with the machine; they are for scale, not a claim.

**Round 2 tests (the second reviewer's six items).**  `test_router_equals_an_exhaustive_search_with_cliffs_own_undergrounds_feeds_and_end_rules` (4 parametrisations, 400 seeded grids of 3 to 7 by 3 to 6 tiles each, a port of the reviewer's independent brute force): cliffs with capsule stocks 0, 1, 2 and 9, own underground pairs with their gaps, `src_feed` with a real feeding belt, `allow_fed_dst`, pipes with `src_open` / `dst_open`, unit and real prices; found or not, cost, error code (`stock` exactly where more stock gives a run), `validate_route` and never `search_cap`: 1 600 grids, 0 mismatches (belt 118 + 137 runs found, 41 + 33 with a feed, pipe 288 + 300 found; 45 to 119 with capsules, 11 and 10 belt runs with hops).  On the old router the two belt parametrisations fail.  Single repros, each failing on the router of f23a128: the pipe grid where a run of two pairs fits the stock (`stock` was raised), the cliff-only sink (`stock` needs one explosive, was `no_path`), the 7 x 6 pipe grid (`no_path`, was `search_cap`), `src_feed` that no belt feeds (`blocked_endpoint`), and the shared work budget (a one-item list is charged, never overdrawn by more than one expansion).

**Slice H3 (second review) tests.**  The review's repro grid with the run it built by hand (fails on the old router with `stock`); `stock` only where more stock gives a valid run;
`test_belt_router_equals_an_exhaustive_search_on_random_grids`: 330 seeded grids of 3 to 6 tiles per side (free ground, water, own belts), unit and real prices, stock unlimited / one
pair / none, `end_heading` None or given: the router finds a run exactly when an exhaustive self-avoiding depth-first search does, at the same cost, with the right error code, and every
run passes `validate_route`; the same for pipes (200 grids); the last belt never facing an own belt; the search cap; `validate_route` on a dangling entry, an unpaired exit, an exit that faces an
own belt or a wrong heading, capsules on tiles that are not cliffs.  Each fails on the old router (8 failures, run before the fix).  `validate_route` also computes the tiles an own belt feeds on its own
(not `WorldGrid.fed_mask`, which the search uses).

**Slice H4 tests (issues 10 and 15, router items).**  Each fails on the router of 520008f.  Bounds are work units and entry counts from `router.STATS`, never seconds: a corpus of 7 small grids that the old router
capped (`HARD_CASES`: 3 x 19 pipes, 17 x 20 belts and others) gets the right verdict in at most 30 000 of a 50 000 budget and 250 000 live entries each; a sink whose only free neighbour is the run is proved
`no_path` in at most 6 n^2 expansions and 30 n^2 entries on n x n grids; a sink shut in by unexplored ground is answered with no search; the verdict is the same for budgets of three sizes and a search that runs
short raises `search_cap`; a head-on `end_heading` is `no_path` for `find_route` and an error for `validate_route`; `validate_route` rejects a wrong entity and a wrong `needs`; `max_hops=0` is `no_path`
as stated above; the two exhaustive oracles of the suite (`_brute_cost`, `_brute2`) now reject the head-on end, and their 1 600 and 330 grid comparisons still pass.  Independent check (24 000 seeded grids of 15 to
60 tiles in four runs, belt and pipe, unit and real prices, the reviewer's brute force with the new end rule): 0 missed, 0 dearer, 0 invalid, 0 `search_cap`.

**Slice H4 measurements** (one call each, CPU seconds on a shared Windows PC with other jobs running; seeded random grids of the reviewer's generator, belt and pipe, unit prices; budget 200 000 where a budget is named).

| | before (520008f) | after |
|---|---|---|
| `search_cap` on 20 000 pipe grids of 15 to 60 tiles | 12 (1 in 1 666) | 0 |
| `search_cap` on 20 000 belt grids of 15 to 60 tiles | 0 | 0 |
| `search_cap` on 6 000 belt grids of 100 to 400 tiles | 47 (1 in 127) | 0 |
| slowest call of those runs | 0.50 s | 0.06 s |
| 17 x 20 belt grid that capped, tracemalloc | `search_cap`, 17.9 s, 77 MB | `no_path`, 0.06 s, 0.1 MB |
| 19 x 3 pipe grid that capped, tracemalloc | `search_cap`, 17.5 s, 73 MB | `no_path`, 0.02 s, 0.0 MB |
| 128 x 128 ring of own belts round the sink, real prices | `search_cap`, 1.7 s | `no_path`, under 0.01 s (263 units, 3 060 entries) |
| 60 x 60 same ring, unit / real prices | 0.48 s / 0.66 s | 0.05 s / 0.00 s |
| island that only a hop reaches, 128 / 256 / 512 (default budget) | 3.7 s / `search_cap` at 9.9 s / not finished | 1.6 s / 5.0 s / `search_cap` at 9.9 s |
| 200 random routes on 128 x 128 (20 to 45 % water), median, real prices | 15.6 ms | 15.6 ms |
| the same, unit prices | 62.5 ms | 39 to 47 ms |
| the same, mean, real / unit prices | 123 / 260 ms (one `search_cap`, 9.7 s / 12.1 s) | 23 / 67 ms |

The old router's memory grew with the budget (a table of hashed partial runs); the peak in the table is at a budget of 200 000, so at the default 1 000 000 it is larger (not measured here).  The 7 of 200 random routes
that are `no_path` now were routes in the old code: each ended with a head-on `end_heading` (checked on three of them: the last belt faces the tile it came from), which `validate_route` rejects.  The island on
512 x 512 still ends in `search_cap` at the default budget: it is the one known instance above 1 000 000 units (open item below).

**Slice H4 review fixes: memory, execution-time planning, a known limit.**

*Memory at the default budget* (1 000 000 units, real prices, one call per process, Windows peak working set minus the process at the start of the call, and the `tracemalloc` peak; the old router, as the reviewer measured it: island on 512 x 512 420 MB process / 289 MB tracemalloc with 3.45 million entries, 256 x 256 169 MB).  Entries are smaller and bounded: the heap holds `(f, h, count, node)` (no `g`: a superseded entry is recognised by `f != best[node] + h`), a heap of more than 300 000 entries is compacted, more than 450 000 live entries after that is a `search_cap` (deterministic, like the work budget), the two dicts `best` and `prev` become flat arrays indexed by the packed state once they pass 150 000 states (16 bytes a state instead of about 110; where the state space is at most 6.5 million), and a dict of more than 1.5 million states is a `search_cap`.

| shape (default budget, real prices) | 60 | 128 | 256 | 512 |
|---|---|---|---|---|
| island that only a hop reaches: process / tracemalloc, code, CPU | 8 / 6 MB, `no_path`, 0.1 s | 31 / 23 MB, `no_path`, 1.5 s | 84 / 67 MB, `no_path`, 4.9 s | 152 / 138 MB, `search_cap`, 10.0 s |
| U-turn ring (own belts on three sides of the sink): process / tracemalloc | 0 / 1 MB | 3 / 3 MB | 12 / 11 MB | 45 / 41 MB |
| dead-end room behind a hop exit (`uturn_hopexit`): units, process peak incl. about 80 MB of imports | 5.5 k, 81 MB | 17.7 k, 81 MB | 68.5 k, 122 MB | 406 k, 201 MB |

The `tracemalloc` runs are 40 to 70 times slower than the others (the island on 512 x 512 took 351 s under it), so the table's CPU figures are from the process-peak runs.  Under 200 MB of growth per call at the default budget holds up to 512 x 512 (the largest there is the island, 152 to 164 MB, measured twice) and is NOT claimed for 1024 x 1024: see the table below, where the per-tile arrays alone cost about 170 MB.  The island on 512 x 512 still ends in `search_cap`.

*Execution-time planning* (the 100-decision world of the reviewer's `world100.py`, total CPU and slowest `plan_connect`; this PC was loaded by other jobs, so compare within a column set, not with the reviewer's idle-machine 16.0 s / 3.2 s): the code before slice H4 (520008f) 29.3 s / 8.2 s, the first H4 commit (every search sliced at 2 000 units, restarted each round) 38.4 s / 6.2 s (the reviewer: 38.9 s / 6.1 s), after the quarter rule 27.1 s / 5.5 s; in one later session, the code before slice H4 25.8 s / 7.2 s and the guaranteed-share rule below 27.9 s / 6.1 s.  The first pass no longer slices: a search that finds its run is never run again, and only the searches that ran out of their share are restarted, with at least twice the units.  `connect_masks` over the 46 targets of that world: 0.14, 0.11, 0.12, 1.06 s (0.12, 0.17, 0.20, 0.86 s before).

*Typical calls* (200 random routes on 128 x 128, 20 to 45 % water, own belts, hop budgets None, 0, 1, 2, 3; `_builds/h4/bench.py`, **seed 11**, `random.Random(11)` and `numpy.random.default_rng(11)`): median 15.6 ms with real prices and 46.9 ms with unit prices after this fix (15.6 and 62.5 ms before slice H4); mean 24.8 / 71.2 ms; the slowest 234 / 406 ms.

*Known limit: a source that faces into a dead-end room.*  A source facing (`src_feed`) into a 1-wide corridor that ends in a k x k room whose far side is beyond the hop reach, so that the only way out is back through the corridor, makes the branch and bound grow quickly: the relaxed run goes in, turns, and comes back over the corridor tiles, and every ban of a corridor tile state gives a sibling that does the same one tile further.  There is no run (`no_path`), the proof is the cost.  Measured (`h3review/attack.py uturn_room N`, one call each, unit prices, default budget; N is the side of the grid, the room is N / 8 tiles wide): N = 48 100 k units (0.44 s), 56 294 k, 64 385 k (1.8 s), 128 and 192 `search_cap` after 1 000 000 units (5.2 s); with real prices N = 60 276 k units (1.5 s), 128 745 k (4.4 s), 256 and 512 `search_cap` (about 6 s); the reviewer's runs: 105 tiles 319 k units, 273 tiles 873 k, 345 tiles `search_cap`.  Memory stays small (the live entries are few, 6 000 to 18 000).  No dominance rule was implemented: the two ideas of the slice brief (ban a tile's first visit only for the tile nearest the conflict; memoise sub-problems by their ban set) were not tried; they are open ideas, untried, and neither was checked for exactness. The verdict is honest (`search_cap`, never a wrong run), the time is bounded by the budget, and the shape needs a hand-built corridor with a forced feed heading; it is documented here and not fixed.

**Fourth review (issue 22, R1 to R10): measurements.**  Machine: AMD Ryzen 7 7800X3D (8 cores, 16 threads), 31 GB, Windows 11 Home, CPython 3.13.2, other jobs running on it all the time, so CPU figures are for scale and comparisons are back to back on the same machine; counts (units, entries, caps, verdicts) are exact and do not depend on the machine.  "Before" is master at acbae1d, "after" the branch.

*R1, long runs* (random corner-to-corner pairs on an EMPTY grid, real belt prices, seed 7; `router.STATS["expanded"]` is the number of work units):

| grid, pairs | before | after |
|---|---|---|
| 256 x 256, 20 pairs | 0 caps, worst 3 448 units (37.8 per tile of run) | 0 caps of 200, worst 406 units (1.00 per tile) |
| 512 x 512 | 2 caps of 20 (`search_cap` at 354 377 live entries), worst 91 454 units | 0 caps of 200, worst 811 units |
| 1024 x 1024 | 2 caps of 6, worst 89 474 units | 0 caps of 200, worst 1 621 units, 33 s CPU for the 200 |

With UNIT prices on an empty grid the cost of a run is its length and the heuristic is exact only without hops (a hop costs less than `reach` belts, so h is 0.2 a tile): the flood is the same before and after (256 x 256: worst 396 116 units before, 445 768 after, 0 caps of 20; 512 x 512: 5 caps of 20 in both).  That is the cost model of the tests, not the one the planners use (`CostModel.from_gamedata`), and it is not changed here.  Costs of the runs are unchanged (the sum of the 193 routes of the typical-call set is 36 339.685 with real and 7 047.0 with unit prices before and after).

*R6, small-grid verdicts* (a source that faces a dead-end room of k x k tiles behind a corridor of L tiles, `tests/test_solvers_router.py::test_the_verdict_is_monotone_in_the_work_budget` and the scratch sweep with steps of 250 units from 500 to 60 000 plus the exact need; "need" is the units the verdict takes, "first" the first sweep point that is not `search_cap`):

| model, k, L | need before / after | violations before / after |
|---|---|---|
| unit 4, 3 | 8 497 / 8 500 | 0 / 0 |
| unit 4, 4 | 16 525 / 16 528 | 0 / 0 |
| unit 4, 5 | 37 979 / 37 982 | 0 / 0 |
| unit 5, 3 | 32 660 / 32 663 | 0 / 0 |
| real 4, 3 | 7 385 / 7 388 | 0 / 0 |
| real 4, 4 | 15 603 / 15 605 | 6 (`search_cap` at 16 000 to 17 250 after `no_path` at 15 603) / 0 |
| real 4, 5 | 30 453 / 30 455 | 0 / 0 |
| real 4, 6 | 39 719 / 39 721 | 0 / 0 |
| real 5, 3 | 29 524 / 29 577 | 0 / 0 |

Before, the sweep found 8 violations in all (the log of the scratch sweep lists the first 6 of the grid above); after, 0.

*R3, the dead-end room limit.*  Not fixed; the true limit, measured by `r3shapes.py` on the final commit of this slice (a 1-wide corridor of c tiles that the source faces, then a k x k room, on a grid 9 tiles high, default budget of 1 000 000 units; real prices / unit prices; "tiles" is the corridor plus the room, c + k x k, without the 18 start tiles of the two first columns that the grid also has):

| corridor c, room k | tiles (c + k x k) | units, real / unit |
|---|---|---|
| 6, 4 | 22 | 39 724 / 73 803 |
| 10, 4 | 26 | 182 709 / 368 172 |
| 6, 5 | 31 | 144 950 / 335 178 |
| 3, 8 | 67 | 146 255 / 171 126 |
| 4, 7 | 53 | 206 921 / 277 774 |
| 6, 6 | 42 | 377 673 / 824 578 |
| 14, 5 | 39 | `search_cap` / `search_cap` |
| 14, 6 / 20, 7 / 30, 8 / 14, 8 | 50 / 69 / 94 / 78 | `search_cap` / `search_cap` |
| 2, 9 and 0, 10 (the room is the start) | 83, 100 | 256 and 387 units (a route) |

Counted as room plus corridor, the limit is **about 40 tiles**: corridor 6 with a 6 x 6 room (6 + 36 = 42) still gets its `no_path` proof in 377 673 units (real) or 824 578 (unit), corridor 14 with a 5 x 5 room (14 + 25 = 39) is `search_cap`; that matches the co-owner's 35 to 40 tiles.  (An earlier version of this table gave master's unit counts, 307 696, 502 675 and 949 579, and "about 60 free tiles", which counted the 18 start tiles and the corridor too.)  A depth-first search of the hop-exit states tried as a fallback did not move the limit (it was dropped, not committed).  Everything above the limit is an honest `search_cap` and the time is bounded by the budget (about 3 s per call on this PC); a game position needs a hand-made corridor with a forced feed heading to get there.

*Two more known limits (found by the reviewer).*  (a) Costs that differ by more than the tie tolerance (2e-10) but by less than the bucket of the heap key (1e-6) still flood long runs: with artificial tree types whose mining times differ by 1e-7, 3 of 76 corner-to-corner runs on grids of 430 to 650 tiles a side end in `search_cap` by the entries bound (master caps the same 3); the trees of the real dump differ by far more.  The same holds for a price with a 5 in the 7th decimal (for instance 0.0000005 more than another): two costs that straddle the rounding boundary of the heap key land in different buckets and the dust between them is not a tie any more.  That costs speed (the plateau may flood) and never exactness: the bucket of a larger f never holds a cheaper node, so the goal popped first is still a cheapest one (fifth review R5; artificial prices).  (b) Executing a target whose mask plan was unproven now costs up to a full 1 000 000-unit plan (R4: the plan is searched again and the cheaper one kept) where it used to reuse the mask plan at once: on the 100-decision world that was 1 to 3 targets per snapshot at 13 of 20 snapshots, each re-plan finding the same cost; and the mask CPU is 23 % higher in total (12.1 s to 14.9 s) because of the share rule of R2 (the last candidate of a target uses what is left of its budget).  (c) Express belts cap on 13 of 28 long random pairs (the reviewer's figure; 14 before the fourth review): the reviewer traces it to the hop heuristic, whose per-tile bound is far below the real price per tile when undergrounds are cheap, so the search floods; it is not made worse by the tie rule and is not changed here (fifth review R5).

*Test of the tie rule.*  `test_near_tied_real_prices_still_give_the_exact_cheapest_run_exhaustive_integer_oracle`: grids of 6 to 12 tiles a side with three tree types whose mining times differ by 1e-7 and 3e-8, compared with an exact integer Dijkstra over the relaxed state graph (the optimum wherever its path is a valid run); a router that stops at the first goal it pops, or that widens the tie tolerance to 1e-3, returns a dearer run on 104 of the grids that are checked and fails it.

*R10, memory at 256, 512 and 1024* (default budget of 1 000 000 units, real prices, one call per process, Windows peak working set minus the working set at the start of the call (43 to 54 MB, the imports), and in a second run the `tracemalloc` peak):

| shape | 256 | 512 | 1024 |
|---|---|---|---|
| run corner to corner on an empty grid: process / tracemalloc, units, peak entries | 12 / 10 MB, 349, 2 275 | 43 / 40 MB, 701, 4 563 | 166 / 157 MB, 1 403, 9 126 |
| ring of own belts round the sink (`no_path`): process / tracemalloc, units, peak entries | 12 / 10 MB, 508, 3 417 | 45 / 41 MB, 1 020, 6 873 | 175 MB, 2 044, 13 785 |
| island that only a hop reaches: process, code, units, peak entries | 91 MB, `no_path`, 517 621, 734 226 | 164 MB, `search_cap`, 986 894, 2 422 416 | 367 MB, `search_cap`, 229 376, 1 164 384 |

The cost is dominated by the per-tile arrays of the call (about 160 bytes a tile: 166 MB for a 1024 x 1024 grid, whatever the run).  **The earlier claim "under 200 MB of growth per call" holds up to 512 x 512 (largest 164 MB, the island) and does NOT hold at 1024 x 1024 (167 MB for a run corner to corner, 367 MB for the island)**; the island at 1024 ends in `search_cap` after 229 376 of the 1 000 000 units, so a memory cap (`_HEAP_CAP` or `_STATE_CAP`), not the work budget, stopped it.  Real worlds of the planners are far smaller than 1024 x 1024 (the open item below is the windowing that would also bring this down).

*Other checks of the fourth review.*  Brute-force equality with the reviewer's exhaustive oracle (head-on end rule included), 40 000 seeded grids of 15 to 60 tiles (seeds 7301 to 7304: belt unit, belt real, pipe unit, pipe real, 10 000 each; 39 995 compared): 0 missed, 0 dearer, 0 invalid, 0 `search_cap`.  Random grids of 15 to 400 tiles (`caprate2.py`, seed 9101, 5 000 per kind and price model, budget 200 000): 0 `search_cap` before and after (the 12 more `no_path` of the belt grids after are the head-on rule, R8).  Random grids of 15 to 100 tiles at the 50 000-unit mask budget (24 000 per model, belt and pipe): 0 `search_cap`, worst 837 units (belt), 6 710 (real pipe) and 15 635 (unit pipe) after against 21 673 before.  Typical calls (200 random routes on 128 x 128, seed 11, three back-to-back runs each): median 15.6 ms (real) and 46.9 ms (unit) before and after; mean 26.1 to 27.1 ms before and 26.6 to 27.0 ms after (real), 75.4 to 79.0 and 79.3 to 81.4 ms (unit).  100-decision world (28 plans accepted in both): total CPU 28.4 and 28.7 s before, 29.2 and 29.2 s after; slowest `plan_connect` 6.2 to 6.4 s before, 6.6 s after; `connect_masks` over the 46 targets 0.11, 0.12, 0.09 to 0.14, 1.11 s before and 0.09 to 0.14, 1.34 to 1.36 s after (the heaviest mask call is 20 % dearer because the last candidate of a target now uses what is left of its budget instead of half of it, R2).

**Fifth review (issue 39): measurements.**  Same machine as above (Ryzen 7 7800X3D, loaded by other jobs: compare back to back); "before" is master at e995dd6 (the fourth review's code), "old" acbae1d.

*R1, an unreachable goal.*  A wall of water 12 tiles wide across the grid (wider than any hop), belt, first budget of a sweep (300, 1 000, 2 000, 5 000, 10 000, 15 999, 16 000, 16 001, 20 000, 30 000, 40 000, 50 000, 100 000, 300 000, 1 000 000) at which the verdict is `no_path`:

| grid | old (acbae1d) | before (e995dd6) | after |
|---|---|---|---|
| 64 x 64 | 15 999 | 5 000 | 5 000 |
| 150 x 150 | 16 000 | 30 000 | 5 000 |
| 256 x 256 | 16 000 | 50 000 | 5 000 |
| 512 x 512 | 16 000 | 100 000 | 5 000 |

The pipe sweep is the same (256 x 256: `search_cap` up to 40 000, `no_path` from 50 000 before).  After, every budget from 5 000 (the old code: from 16 000) says `no_path`, none of the 16 cases (64 to 512, water and cliff walls, belt and pipe) has a verdict that differs from the old code's where the old code gave one (0 of 240 budget points), and none is non-monotone.  The cliff walls of that sweep (12 wide, no explosives in stock) read `stock` from 100 000 units on 256 x 256 and `search_cap` below, before and after; that holds for this configuration only: the reviewer saw the first `stock` verdict vary from 1 800 to 1 000 000 units with the grid size and the thickness of the wall.  `plan_pumpjacks` at 20 000 on 256 x 256 is `no_path` again (tests).  The trip of the proof is `max(2 000, budget / 8)`: the first stage of the old code, so ordinary searches of the default budget (trip 125 000) never pay for it, typical-call medians are 15.6 ms (real) and 46.9 ms (unit) as before.

*R2, what is built with `masks=`.*  Scan of 12 scenery worlds at mask budgets 300, 600, 1 500 and 4 000 (250 ok targets, 43 of them with an unproven plan): the plan built needed more than the mask's `connect_need` in 4 before (need 7 with 2 undergrounds, built 16 belts; need 7, built 14; need 7, built 15) and in 0 after; none is dearer than the mask plan.  The rule: the re-plan replaces the mask plan only if it is cheaper AND needs no more of every item and no more mover pieces.  The price: in 337 mask-ok targets the reviewer counted 11 cheaper re-plans that were rejected, and the plan that was kept is 2.9 % to 20.9 % dearer than the re-plan (a re-plan that needs fewer belts but more of another item is among them: 2 of the 11).  Where the re-plan needs no more it is still taken (seed 5, budget 300: 10.59 against 32.83 with 6 belts against 7; seed 8, budget 600: 24.71 against 28.24).

*R3, rounds that spend the budget.*  Simulation (`_builds/r5/r3sim.py`, 20 000 calls of 2 to 6 candidates with hidden needs, 30 % with no run, budgets 50 000 and 1 000 000), seeds 5, 6, 7: budget left while a waiting candidate that could have used it (need at most what is left) is unsolved: old rounds 5 137, 5 324, 5 338; the rounds of e995dd6 2, 1 (seeds 5, 6); the rounds of this commit 0, 0, 0.  A candidate the old rounds solve and these do not: 0, 0, 1 of 20 000 (the one: a candidate needing 297 497 units behind a last candidate that has no run, which takes all but twice the first one's share; the e995dd6 rounds starved 28 per 20 000, the reviewer's count 19); candidates these solve and the old rounds do not: 2 549, 2 633, 2 712.  The claim is now exactly "no budget stays unspent while a waiting candidate had less than is left", and `test_a_candidate_that_never_finds_a_run_does_not_starve_a_later_one_that_the_old_rounds_solved` solves the first of the starved cases.

*Checks of this commit.*  Exhaustive oracle, 40 000 seeded grids of 15 to 60 tiles (seeds 7301 to 7304, 39 995 compared): 0 missed, 0 dearer, 0 invalid, 0 `search_cap`.  Random grids of 15 to 400 tiles (`caprate2.py`, seed 9101, 5 000 per kind and model, budget 200 000): 0 `search_cap`.  Monotone sweep (9 small grids, steps of 250 units to 60 000): 0 violations.  Typical calls (200 routes, 128 x 128, seed 11, two runs each back to back): median 15.6 / 46.9 ms (real / unit) before and after; mean 27.8, 28.8 / 81.0, 83.2 ms before, 26.6, 27.5 / 77.1, 76.7 ms after.  100-decision world: 28 plans in both, total CPU 26.8, 27.3 s before and 26.5, 27.3 s after, slowest plan 6.06, 5.98 s before and 5.86, 6.09 s after; `connect_masks` over its 46 targets 1.57 s and 1.57 s before (0.17, 0.14, 0.09, 1.17 and 0.11, 0.12, 0.11, 1.25) and 1.67 s and 1.68 s after (0.14, 0.11, 0.12, 1.30 and 0.09, 0.11, 0.14, 1.34): +7 %.  Tests: the five solver files, 395 passed.

**Seventh review (issue 39, 7-R1 to 7-R3).**  *7-R1, the charge of the gate.*  The gate charged W x H / 20 units (3 276 on 256 x 256, 13 107 on 512 x 512, 52 428 on 1024 x 1024) when it fired, so a reachable goal that needed N units, with budget - W x H / 20 < N <= budget, read `search_cap` where e995dd6 (and the code before the fourth review) routed it.  Now `_Gate.fire` charges nothing and `_solve_run` charges the cost when the search it carried is over (in a `finally`: it also pays when the gate said "disconnected"), so every run that fits the budget is found, the call as a whole stays bounded: it spends at most `budget + W x H / 20` units, the budget list may end below 0, a later search of the same call pays the charge, and the planners that share a list between candidates (`fluids._fair`, `connect._plan_belt`) now take the WHOLE spend of a candidate from it, the overspend included (before they took at most the candidate's share, so the overspend was dropped; `test_fair_charges_the_whole_overspend_...`).  An unreachable goal still reads `no_path` at every budget where the gate trips (`budget > max(2000, budget / 8)`, that is from 2 100 up) because the verdict does not wait for the charge, also with a finite stock of undergrounds or explosives: when the search ran past its trip and the stock diagnosis would start with the budget gone, `find_route` first asks the same flood fill on the ground with every cliff and hop allowed (not charged, once per call) and answers `no_path` if even unlimited stock gives no run (the diagnosis alone read `search_cap` up to 2 100 units on 64 x 64, 12 500 on 512 x 512 and 50 000 on 1024 x 1024; `test_a_goal_behind_a_wall_reads_no_path_from_2100_units_with_a_finite_stock_too`).  `test_a_call_spends_at_most_its_budget_plus_the_gate_and_the_gate_is_charged` pins the bound and the charge.  Tests: `test_a_reachable_goal_that_fits_the_budget_is_routed_on_a_big_grid_whatever_the_connectivity_check_costs` (fails on 5d6a5d2 in 4 of 4 cases, passes now), `test_the_verdict_is_monotone_in_the_budget_on_a_big_grid_whatever_the_check_costs`, and the soundness harness: with the gate forced to fire at the first expansion on 600 small random grids (water 20 to 50 %, hops of the real belt) the answer equals the search without a gate, 0 missed, 0 dearer, 0 invalid, and a mutant gate that ignores hops (reach 0) is seen by the same harness (`test_the_connectivity_gate_forced_...`, `test_the_gate_harness_sees_a_gate_that_ignores_the_hops`).  `router.part_checker(grid, mover, costs)` gives the planners that route several candidates the same over-approximation as a function `same(a, b)` of one labelling (7-R2, `docs/SOLVER_FLUIDS.md`).  *7-R3, what the verdict costs and what fairness traded.*  A goal no run reaches at the default budget is not free: the gate trips after `budget / 8` = 125 000 units (the reviewer: 125 001 units against 40 001 on e995dd6, 0.71 s against 0.21 s; on a 256 x 256 grid with a 12-wide wall of water and real prices: 128 277 units, 0.95 s here, against 43 277, 0.32 s on e995dd6), so the units a `no_path` costs are not the same at every budget; a trip that fell with the budget would bring back the non-monotone verdicts of the fourth review.  The fair rounds of R3 (fifth review) trade starvation for exactness of shares: starved calls (budget left while a waiting candidate could have used it) 0 against 1 413 in the reviewer's simulation, but e995dd6 solves a candidate that the head does not in 120 of 20 000 simulated calls and the head solves one that e995dd6 does not in 205.  That trade is kept: a candidate that is not solved in a later round only ever lacked the units that another candidate got.

**Tenth review (issue 39, 10-R1).**  *The full charge starved later candidates.*  The seventh review's charge (the gate's W x H / 20 units, taken in full from the list that several candidates share) made every search of a plan with many candidates pay for its own flood fill: CONNECT at the mask budget of 50 000 on 512 x 512 with five hard producers ahead of an easy one read `search_cap` after 3 searches (54 948 units) where e74ec1b and 0d8dd60 plan it (e74ec1b billed the flood fills too: its list ended at -45 174, and 16 532 of the units were real expansions); 384 x 384 with five and 1024 x 1024 with two the same, 256 x 256 with twenty was fine; `fluids._fair` did the same (one of 209 random oil fields at 50 000: a proven plan became `search_cap`).  `find_route` has a keyword `gate`: True (the default, a single call) keeps the search's own gate, charged after the search; False leaves it out; a function `same(src, dst)` (`part_checker`) is the planner's ONE labelling, asked after the endpoint checks (False: `no_path`, no search, no budget).  CONNECT passes `_Labels` (its `_components` with the stock of the call, below), the fluid planners pass the labelling of the bare grid of the plan (`fluids._same_for`).  The bound: a search of a shared list spends at most what it was given (+1 unit of the router), a plan spends at most its budget in searches, and a fluid plan builds 2 to 6 labellings (the bare ground and one per distinct constraint, not one per mover), each W x H / 20 units, charged once when the plan ends: at most 6 x W x H / 20 over its budget, so a 192 x 256 field bills 64 743 at a budget of 50 000 (CONNECT's labellings are not billed: at most four, 0.6 s on 512 x 512, 2.6 s on 1024 x 1024 on a loaded machine).  A single `find_route` call still costs at most its budget + W x H / 20 (+1) and an unreachable goal still reads `no_path` from 2 001 units.  Tables: `docs/SOLVER_CONNECT.md` and the tenth-review tests.

*Tenth review, the labelling with the constraints of the call (Opus review of the first fix).*  Without a gate the search could not tell "no run with THIS stock" from "no run yet": a target reachable only with undergrounds (a 3-wide water wall) or explosives (a 4-wide cliff wall) that the stock lacks had to exhaust the reachable ground, `search_cap` where c63f29e, e74ec1b and 0d8dd60 read `stock` (from 5 000 units on 64 x 64, 12 500 on 256 x 256, 25 000 on 512 x 512; `search_cap` at 400 000 on 512 x 512 with `gate=False`), and a band of foreign-fluid pipes across an oil field (the bare ground sees only the pipes, a pipe-to-ground can cross 8 columns; the router never stands beside a foreign pipe, so the gap is 10) read `search_cap` up to 100 000 on c63f29e and e74ec1b, `no_path` from there.  `PartChecker.constrained(a, b, hops=, cliffs=, fluid=)` is the same over-approximation with the constraints applied: no joins across a gap when no underground pair is in stock, cliffs closed when no explosives are, the tiles beside a pipe of another fluid removed (belts have the fed tiles, which it ignores; the labelling is built from the plan's BARE grid and a later call may see a grid with more ground, cliffs blasted by an earlier run, so the cliffs are closed only when the stock holds no explosives AND the call grid still has the bare grid's cliffs, `find_route`'s `cl_flag`, not its `cap_ok`, which is False on a grid with no cliff left: a wrong `stock` in 13 of 595 realistic cases before; the hop flag comes from the stock of the call alone and the pipes of earlier runs only remove ground; so it can only be too loose, never too strict: `test_the_labelling_of_the_bare_grid_gives_no_wrong_stock_on_a_later_grid_with_blasted_cliffs_and_other_pipes`, and a hop of exactly the maximum length is in the forced oracle, `test_a_hop_of_exactly_the_maximum_length_is_in_the_forced_labelling_oracle`).  `find_route` asks it once after the bare check; False skips the search and goes to the stock diagnosis (`stock` when a run exists with unlimited stock, else `no_path`), and the diagnosis itself is skipped when even the unlimited stock with the neighbours removed has no run.  Disconnected here but connected on the bare ground is the stock (or the adjacency) case, disconnected on both is `no_path`.  CONNECT hands `_Labels`, which asks `_components(world, cliffs, hops)` (cached with the world: at most four labellings per world).  Cost: one flood fill per distinct set of constraints per plan (`PartChecker.floods`, W x H / 20 units each, charged to a fluid plan's list when it ends; the constraints that change nothing on the grid, no cliff, no foreign pipe, add none), so the bound is: the searches of a plan spend at most its budget (+1 unit), and its labellings cost floods x W x H / 20 on top (CONNECT's: at most four, not billed, 0.6 s on 512 x 512 each).  Tables: `docs/SOLVER_CONNECT.md`.  Tests: `test_a_goal_that_needs_stock_reads_stock_at_every_budget_with_the_planners_labelling`, `test_a_goal_behind_a_band_of_foreign_pipes_reads_no_path_with_the_planners_labelling`, the oracle with the labelling forced on 700 small grids with water, cliffs, foreign pipes and finite stock (0 missed, 0 dearer, 0 invalid; three mutants that ignore the stock or the neighbours are seen), and the connect and fluid versions.

**Open item.**  Every call costs time proportional to the whole grid, even for a 5-tile route (the reviewer measured about 11 ms on 256x256 and 35 to 55 ms on 512x512):
the per-tile arrays (`CostModel.tile_arrays`, the masks, the list conversions) are rebuilt per call.  Remedy: cache the arrays per grid version (a grid is rebuilt rarely, routes are many), or search a window around the
two endpoints and grow it on failure.

## 4. What a real map still needs (not in this slice)

Filling the grid from the game (`macro_world`, slice E3) with the entity classes and the fluid ids; poles of more than one tile (big pole, substation) are refused
(`NotImplementedError`); splitters and lane logic (slice R); rails; pole lines are greedy over several targets, not the exact Steiner tree of `PoleNet`; a pole on a
cliff tile is never considered; capsule reach (range 10) and the real number of capsules per crossing; the pipe-to-ground reach rule (displacement against gap) and its
direction convention need a game test; belts and pipes next to an existing underground pair's end are checked only by gap and axis.  Character walking is not
this grid's job: it will use the game's own pathfinder (`LuaSurface.request_path`, confirmed by the E0 probes, `entity_to_ignore` set to the character); this
grid plans routes and may estimate trip costs, it does not steer.

## 5. GameData prototype fields (slice H2)

`gamedata/model.py` gained these fields (additive; every existing field, the spec fingerprints and the observation sizes are untouched).  They are parsed in `GameData._parse_protos` from the
same dump `GameData` already loads, and shaped exactly as the solver readers that opened the dump themselves parsed it (so those readers could switch with no change of result).  There is no
other game-data document in the repo; this table is it.  `FluidBox`, `FluidConn` and `BuildRule` are frozen dataclasses in `model.py`.

| Field | Shape | Read by |
|---|---|---|
| `inserter_protos` | name -> `{pickup (x, y), drop (x, y), energy_source (type string, "void" if none), rotation_speed, extension_speed, allow_burner_leech (bool, default false)}`; only inserters that have both positions | `CellProtos`; fluid slice (`inserter_tiles`) |
| `container_protos` | name -> `{size (w, h) from the collision box rounded up, inventory_size}` | `CellProtos` |
| `fuel_items` | item -> `{categories (tuple: `fuel_categories`, else the singular `fuel_category`, else ("chemical",)), joules}`; items with a `fuel_value` of any item type.  `CellProtos.fuel_items` lists an item under each of its categories (uranium-fuel-cell: nuclear, 8 GJ) | `CellProtos` |
| `burner_protos` | any entity with a burner energy source -> `{fuel_categories, effectivity}` | `CellProtos` (machines only) |
| `fluid_boxes` | entity -> tuple of `FluidBox(index, source, production_type, filter, volume, connections)`; `FluidConn(position, positions, direction 0..3, flow_direction, connection_type, max_underground_distance)`.  `index` counts the keys `fluid_boxes`, `fluid_box`, `output_fluid_box`, `input_fluid_box`, `fluid_boxes_off_when_no_fluid_recipe` in that order (`source` names the key) | `CellProtos` (`fluid_ports`); fluid slice (`boxes`, `reach`, `boiler_fluids`) |
| `tile_sizes` | every entity with a collision box or a tile size -> `(w, h)`: `tile_width` / `tile_height` where both are given (the offshore pump), else the collision box rounded up | fluid slice (`size`) |
| `entity_types` | every entity with a collision box -> its `data.raw` type | fluid slice (`type_of`) |
| `build_rules` | entity -> tuple of `BuildRule(area (x0, y0, x1, y1), required_layers, colliding_layers)` from `tile_buildability_rules` (the pump's placement rule) | fluid slice (`pump_rules`) |
| `recipe_io` | recipe -> `{ingredients, products, optional_fluidbox_indexes}`; entry `{name, type ("item" / "fluid"), amount (expected), fluidbox_index (1-based or None), optional_fluidbox_indexes}` | fluid slice (`_recipe_slots`) |
| `fluid_protos` | fluid -> `{heat_capacity (J per unit and degree), default_temperature, max_temperature}`, None where the prototype lacks it | fluid slice (`fluid_heat`, boiler rates) |
| `generator_protos` | name -> `{fluid_usage_per_tick, maximum_temperature}` | fluid slice (engine steam use) |
| `boiler_protos` | name -> `{energy_consumption_w, target_temperature}` | fluid slice (boiler rates) |
| `tile_fluids` | tile -> fluid (tiles with a `fluid`) | fluid slice (`water_fluid`) |
| `mining_max` | tree / simple-entity -> `{item: largest amount one mining can give}` (`amount` or `amount_max`, plus 1 where `extra_count_fraction` > 0; not weighted by probability) | `clearing.yields_of` |
| `ammo_magazines` | ammo category -> `{item: magazine size}` | `CellProtos` |
| `belt_speeds` | transport belt -> `speed` (tiles per tick; belt, fast and express in this dump) | slice R (`ConnectKit.from_raw`, to switch after it merges) |
| `ammo_turrets` | ammo turret -> `{ammo_category, cooldown (ticks, default 60)}` | `CellProtos` |

**Defaults applied when a field is absent** (silent fallbacks, none is a game rule: they only fill a gap in a prototype): an ammo turret's `cooldown` 60 ticks; an inserter's `rotation_speed` and `extension_speed` 0.0; an inserter's `energy_source` "void" (so neither electric nor burner); a burner energy source's fuel categories ("chemical",) when it names none; an item's fuel categories ("chemical",) when it names none; a generator's `fluid_usage_per_tick` 0.0; a boiler's `energy_consumption_w` 0.0 (`parse_energy(None)`); a connection's `flow_direction` "input-output", `connection_type` "normal", `direction` 0 (north); a recipe entry's `type` "item".  Fluid temperatures, heat capacity, `maximum_temperature` and `target_temperature` have no default: they are None when absent.  The maps keyed by entity name (`fluid_boxes`, `entity_types`, `tile_sizes`, `build_rules`, `burner_protos`) raise `ValueError` at load if a name occurs in two `data.raw` types; there is no collision in the 2.1.25 dump.

Not added because it exists: a machine's `fixed_recipe` is `GameData.machines[name].extra["fixed_recipe"]` (crafting machines and silos); a drill's `resource_categories`, a resource's category and fluid
products are in `machines` / `resources`; engine and pump numbers are in `machines[...].extra` (`fluid_per_s`, `maximum_temperature`, `pumping_speed_per_s`, `target_temperature`).  Not parsed because nobody reads it: the
maximum amount of a resource's products, the turrets' range and min range beyond `threat["turrets"]`.

**What the fluid slice's `FluidProtos` should read from `GameData`** (so that its builder can switch in a few lines; names are the ones of its branch `wave2-slice-Q`):
`type_of`: `gd.entity_types[name]` (else `gd.machines[name].proto_type`); `size`: `gd.tile_sizes[entity]`; `boxes`: `gd.fluid_boxes[entity]`, keeping only boxes
whose `source` is `fluid_boxes`, `fluid_box` or `output_fluid_box` (what `FluidProtos.boxes` reads, so its indices stay the same), skipping connections whose `connection_type` is `underground`, per connection `position` or
`positions[d]`, `direction` (already 0..3: no `_dir4`), `flow_direction`; `reach`: `gd.undergrounds[entity]["reach"]`; `crafting_categories`: `gd.machines[entity].crafting_categories`; `_recipe_slots`: `gd.recipe_io[recipe]`
(`ingredients` / `products` entries: `type == "fluid"`, `fluidbox_index`; refuse when `optional_fluidbox_indexes` is non-empty on the recipe or on any entry) and `gd.recipes[recipe].categories`; `boiler_fluids`: the `filter` of the
boiler's boxes in `gd.fluid_boxes`; `fluid_heat`: `gd.fluid_protos[name]["heat_capacity"]` and `["default_temperature"]` (None: refuse); `water_fluid`: `gd.tile_fluids.get("water", "water")`; `well_fluid`: for the sorted
resources whose `category` is in `gd.machines[entity].resource_categories`, the first product `n` of `resource.products` with `gd.items[n].is_fluid`; `pump_rules`: `gd.build_rules[entity]` (`area`, `required_layers`,
`colliding_layers` are the fields of its `Rule`); `inserter_tiles`: `gd.inserter_protos[entity]["pickup"]` and `["drop"]`; `boiler_rates`: `gd.boiler_protos[boiler]["energy_consumption_w"]` and `["target_temperature"]`, the
engine's use per second `gd.generator_protos[engine]["fluid_usage_per_tick"] * 60`, the pump's `gd.machines[pump].extra["pumping_speed_per_s"]`.  `load_raw` and `FluidProtos.raw` can then go.

**Proof that cells and clearing did not change** (scratch script, old code from commit b96425c against the new): `plan_cell` for every kind of the default, `logistics=inserters` and `defence` specs (130 kinds) with three parameter sets each, on the real dump, plus six kinds on the synthetic dump of `tests/test_solvers_cells.py`, and `yields_of` for every clearable: 442 results, all identical as printed text; the view `CellProtos` has the same content (only the order of the `burners` entries differs, which nothing reads).  `tests/test_solvers_cells.py`, `test_solvers_trips.py` and `test_spec.py` pass unmodified; `tests/test_gamedata_fields.py` (8 tests) pins the new fields on a hand-made dump and on the real one.

Eleventh review (11-R1 to 11-R6).  *Neighbouring ends.*  `_near_labels` takes the parts of an end's neighbours, never the other end, so two adjacent end tiles in a pocket shared no label and `_Labels.constrained` skipped the search: a wrong `stock` with empty needs (regression against 0d8dd60, e74ec1b and c63f29e).  `connect._joined` is True for ends at distance 1 or less, in the labelling and in the bare pre-check.  *Cliffs in the pre-check (11-R5).*  `_plan_belt`'s pre-check opens the cliffs, so a missing explosive is `stock`.  *Fluids (11-R2, 11-R3).*  `plan_oil_field` asks the plan's own labelling (`_same_for`, charged once) for a site's feed and sink ports before any run is searched, so a dead site reads `no_path` at every budget again (the site's own verdicts, `blocked`, `missing_endpoint` and `recipe`, are asked first with no budget and win; `stock` does not: a dead sink plus a crude run whose pipe-to-ground is not in stock reads `no_path`, as c63f29e does, where 83ca4d8 read `stock`, because the site is dead whatever the stock and a shortage the caller cannot fill would send it to craft what cannot help); the labellings belong to a plan: a `FluidParams` that comes back after its plan ended (depth 0) starts afresh with the grid it is given and pays for its own labellings, while a plan that another plan calls shares them.  *Numbers corrected.*  The CONNECT cache is 4.2 MB per array on 1024 x 1024 (16.8 MB for four); e74ec1b billed its flood fills (the tenth review's "95 174 real units" was wrong the same way).
