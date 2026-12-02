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
* `find_route(grid, mover, src, dst, *, costs, stock=None, end_heading=None, banned=(), max_hops=None, fluid=1, src_feed=None, allow_fed_dst=False, src_open=None, dst_open=None) -> Route`: belts and pipes.
  `src_feed` (a heading) says that an own belt already feeds the source tile: the run continues it, and an underground entry at the source may only face that heading;
  `allow_fed_dst=True` lets the sink be a tile that an own belt feeds (a merge).  Both are additive; without them such an endpoint is `blocked_endpoint` with the reason
  "an own belt feeds into it".  A pipe end beside a different fluid is `blocked_endpoint` ("beside a foreign fluid").
* `find_pole_line(grid, mover, sources, targets, *, costs, stock=None, banned=()) -> Route`: poles.
* `Route(kind, pieces, cost, needs, clearings, capsules, builder_seconds, source)`; `Route.placements(grid=None)` gives the arena encoding
  `(entity, x, y, direction, variant)`; `Piece(entity, x, y, direction, role)` with role `input` / `output` for an underground pair.
* `NoRoute(code, reason, needs)`, codes `blocked_endpoint`, `no_path`, `stock`, `conflict`; for `stock`, `needs` is a dict item -> count that the run would consume,
  so that the executor knows what to craft (the router does not search for a run that fits the stock: no material-limited search).
* `stock`: a mapping item -> count.  Items not listed are unlimited, except the cliff explosive, which counts 0 unless listed.
## 2. What it does

**Search.**  Belts and pipes: A* over (tile, heading, inside-a-hop); an underground pair is one edge of 2 to `hop_reach` tiles (`hop_reach` is the displacement between
the two ends: belt 5, a gap of 4; pipe-to-ground 10, a gap of 9, both read from the prototype and settled in docs/MICRO.md section 13.1) that must leave straight and is
followed by a straight step, as in `BeltOracle.route`.  The heuristic per tile of Manhattan distance is `max(0, min(belt, (2 * underground - belt) / reach))` with hops on,
`belt` without: admissible and consistent.  **The router may start a run with an underground at the source** (the arena oracle cannot), so the real `BeltOracle` can be up to one
hop longer than the router; the planned game test is therefore "the router's count is never longer", not "equal".  A run never comes back to its source and never passes
the sink before ending; a later hop never passes under an earlier underground of the same axis (checked by the search in its path-checking mode, which is entered when
the cheapest run breaks that rule).  Edges are directed (heading, entry and
exit), so only the one-directional search exists for them: `router._search` is the single function, replaceable.  Pole lines: the tile is the state,
wire reach links any two land tiles within it (the wire spans water, cliffs and everything else); `router.POLE_SEARCH` is the single replaceable search,
`_pole_astar` (default) or `_pole_bidir` (bidirectional Dijkstra, no heuristic, same interface and same cost).  The caller's interface is unchanged by the choice.
Bidirectional search was **considered, not needed**: `_pole_bidir` is correct (same cost on 60 random maps) but it is not bidirectional A*, and with the tighter
heuristic plain A* is fast enough.
Stock limits (undergrounds, explosives) are tracked in the state only when the cheapest run exceeds them (a second, bounded search); a run that stands on a
tile twice triggers a third search with an explicit path check.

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
different fluid (`own_fluid`); the last belt never faces into the run or, unless `end_heading` says so, into an own belt.

**Stock.**  Listed items have their count; unlisted items are unlimited, except the cliff explosive, which is 0 unless listed.  A route that needs more
than the stock raises `NoRoute("stock")` when one exists with more stock, `no_path` otherwise.

## 3. Tests and measurements

`tests/test_solvers_router.py`, 70 pure tests on synthetic maps (text maps, random maps of 8x8 to 45x45, seeds named in the tests).  Adversarial cases:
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