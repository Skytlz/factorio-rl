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
tile twice triggers a search with an explicit path check.

**The path-checking search (slice H3, second review bug 3).**  The relaxed search (a tile may be used twice) is exact and its cost is a lower bound.  The path-checking search
(`simple`) cannot prune by `best[node]`: the node does not say which tiles the path used, so a cheaper partial run that already used a tile removed the only continuation that
works (6 missed runs in 15 000 random grids; the diagnosis search then returned a run on one tile twice and reported `stock` with an unlimited stock).  Now: (1) `simple` is a
fast heuristic that never returns an invalid run (a quarter of the budget); (2) where it finds nothing, an `exact` search keys a partial run by a hash of its tiles and
hops, so only runs with the same history are compared, and says None only if no run exists (a sixteenth of the budget; exponential, so on a large region it ends in
`search_cap`); (3) where the `simple` run costs more than the relaxed lower bound, an `exact` search with that cost as an upper bound looks for a cheaper one (a
thirty-second of the budget; running out keeps the run found).  A run whose cost equals the lower bound is certified optimal without it.  The diagnosis search for `stock` runs the
same procedure, so `stock` means what it says (the exact fallback's run is re-checked against the stock too, fixed in round 2).  `exact` keys a partial run by a 64-bit Zobrist hash of its tiles and hops, so "the true cheapest run" and "no run" hold up to a hash collision (about 2^-64 per pair of partial runs; not detected).  The sink rule of a belt run without `end_heading` (some heading from the sink faces neither the run nor an own belt) is checked at the
goal in the search, so no run ends facing an own belt; a sink whose neighbours are all water or foreign entities is `no_path` at once (a belt enters its sink from a neighbour); a cliff neighbour is not a wall, it can be blasted, so that sink is a `stock` error where the explosives are missing.

**Search cap and pre-check (slice H3).**  Before, a goal that no run reaches explored the whole grid twice (17.6 s on 256 x 256, 89 s on 512 x 512 with real prices, as measured by
the second review; the stock diagnosis was the second search).  Now: a search that has used an eighth of its budget without an answer runs the connectivity pre-check `_same_part` (4-connected
tiles that a run may stand on, parts joined across straight gaps up to the hop reach: an over-approximation, so "different parts" means surely no run) and answers `no_path`
at once if the ends are in different parts; otherwise it goes on to the whole budget and then raises `search_cap`.  **One work budget bounds the time of a call** (round 2): the budget is a single list of work units shared by every stage (relaxed, `simple`, `exact`, the stock diagnosis, the pre-check), and
`max_nodes` may be such a list so that several calls share it (CONNECT shares one per plan).  A relaxed expansion is 1 unit (about 19 us on 256 x 256), a path-checking expansion is 1 plus one unit per 64 steps it
walks along its partial run (measured 363 us per `simple` and 534 us per `exact` expansion on long runs), the pre-check W x H / 20.  No wall clock is read, so a call is deterministic.  Default (`SEARCH_BUDGET`) 1 000 000
units, the same for every grid (the small-grid bonus of the first round 2 commit is gone: the 7 x 6 proof needs at most 16 000 units, and the bonus let a hopeless call on a 14 x 10 to 40 x 40 grid run 9.5 to 15.5 s).
CONNECT passes 50 000 per target while it builds the masks (`connect.MASK_BUDGET`) and the default 1 000 000 when it plans the chosen target.  **Worst case:** at most 1 000 000 x 19 us = 19 s per call if every unit
were a full relaxed expansion.  Measured (CPU seconds on a shared PC, one call): the hardest 256 x 256 instance built (a sink on a two-tile island that only an underground reaches) 0.53 s at 50 000 units, 5.7 to 8.1 s at
1 000 000 (the old code 4.1 to 4.5 s, and 17.6 s on the unreachable-goal grid of the first review); a hopeless call on a 16 x 17 to 33 x 24 grid with stock limits 11 to 11.5 s at 1 000 000, about 0.5 s at 50 000.
Typical calls are unchanged (median 30 to 60 ms).  Cost of a cap: at 400 000 units 5 of 60 runs that exist on random 256 x 256 maps with 20 to 45 % water (old code 2.2 to 5.2 s, 10 to 16 hops) ended in
`search_cap`; at 1 000 000 all of them are found again (the slowest 5.2 s).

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

`tests/test_solvers_router.py` (107 pure tests after slice H3 and its round 2) on synthetic maps (text maps, random maps of 8x8 to 45x45, seeds named in the tests).  Adversarial cases:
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
