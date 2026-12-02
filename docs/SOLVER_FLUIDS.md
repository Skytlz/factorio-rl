# Fluid solvers (slice Q of the scripted executor)

Status: built on branch `wave2-slice-Q` (wave 2, on top of slice H's router, tip 1f08769).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**,
**[derived]**, **[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/fluids.py`, tests `tests/test_solvers_fluids.py`.  Pure Python on a
`WorldGrid`; nothing here runs, reads or needs the game.  Nothing in `factorio_rl/spec.py`, the simulator, the arena code, `gamedata/model.py` or slice H's
files changed (the package `__init__.py` is H's and is not touched: import from `factorio_rl.solvers.fluids`).

## 1. Interface

```python
from factorio_rl.solvers.fluids import (FluidProtos, FluidParams, FluidEnd, FluidPlan, Placed, FluidError, plan_power, blocks_for_demand,
                                        plan_pumpjacks, plan_fluid_machine, plan_oil_field, find_machine_sites, pump_sites, validate_fluid_plan)
data = FluidProtos.load()        # the fluid boxes of the dump, see section 6
gd = GameData.load()
```

Every planner takes the `WorldGrid`, `data`, `gd` and keywords `costs` (default `CostModel.from_gamedata(gd)`), `stock` (as the router's), `banned` (tiles), `params`
(`FluidParams`), `fluid_ids` (fluid name to the network id the grid uses in `own_fluid`; new ids are made above every id on the grid).  Each returns a
`FluidPlan` that has already passed `validate_fluid_plan`, or raises `FluidError` (a `NoRoute`: codes `blocked_endpoint`, `no_path`, `stock` and `conflict` from the
router, plus `no_site`, `no_pump_site`, `capacity`, `missing_endpoint`, `recipe`, `layout`, `blocked`, and `invalid`, which means the validator refused the planner's own output
and is a bug).

* `FluidPlan(kind, placements, bill, clearings, capsules, cost, builder_seconds, fluids, reserved, warnings, info)`.  `placements` are `Placed(entity, x, y, direction,
  recipe, role, tag)`: `x, y` is the **top-left tile of the rotated footprint** in grid tiles (a boiler facing east is 2 wide and 3 tall), `direction` 0 N 1 E 2 S 3 W, a
  pipe-to-ground's direction is its open side (the router's convention), `role` is `input` / `output` for its two ends.  `bill` is items by count (entity to item through
  `place_result`).  `reserved` are rectangles `(x0, y0, x1, y1)`, end exclusive.  `info` holds `runs` (fluid, tiles of every run), and per kind the sizes, the port stubs
  (`fluid_ports`, `unused_ports`), the solid ingredients and products of the recipe for slice J, `wells`.  `plan.arena(grid)` gives `(entity, x, y, direction, variant)`.
* `FluidEnd(tile, toward)`: where a run ends.  The run's last pipe stands on the free `tile`; `toward` is the heading from it to the thing it connects to (a pipe of an
  existing network, a port); `None` means any neighbour and then the end piece must be a plain pipe.
* `plan_power(grid, data, gd, demand_w=None | engines=None, near=None)`: offshore pump, boiler row, steam engines, fuel feed, water run (section 2.1).
  `blocks_for_demand` splits a demand into engines per block when one pump may not feed it.
* `plan_pumpjacks(grid, data, gd, wells, dst, count=None | crude_per_s=None)`: pumpjacks on wells (`[(x, y)]` or `[(x, y, yield_fraction)]`) and the crude run to `dst`.
* `plan_fluid_machine(grid, data, gd, entity, recipe, site, feeds=, sinks=)`: refinery or chemical plant at `site=(x, y, direction)`; `find_machine_sites` lists sites.
* `plan_oil_field(grid, data, gd, wells, entity, recipe, site=None, feeds=, sinks=, count=)`: pumpjacks, the machine, every port routed.
* `validate_fluid_plan(grid, plan, data, gd, fluid_ids=, wells=, banned=, boilers_per_pump=)`: the independent validator (section 4).
* `FluidParams` holds the **[designed]** parameters: `boilers_per_pump` (None: derived), `max_run_tiles` (None: no rule), the fuel item and inserter, candidate counts,
  `allow_clearing`.

## 2. What each solver covers

### 2.1 Power: offshore pump, boilers, engines

* **Pump.** `pump_sites` applies the prototype's own `tile_buildability_rules` to every tile and direction: land under the pump (`ground_tile` required, `water_tile`
  colliding in a 0.8 x 0.8 area) and water in the area `[-1, -2] .. [1, -1]` ahead.  The tiles that the area overlaps with positive area are the three columns and two rows
  ahead **[measured]** from the dump (the test `test_pump_rule_is_read_from_the_prototype` pins this).  Its single output connection faces away from the water; the pipe starts
  on the tile behind it.  The direction convention (pump `direction` = the side of the water, the prototype's `fluid_source_offset` `[0, -1]` rotated) and whether the game needs
  the whole overlapped tiles to be water are **[unverified]** (game test: place the pump by the rule on a shore and on a one-tile stream and compare with `can_place_entity`).
* **Block.** Boilers in a row, 3 wide each (dump), water passes through their side ports `input-output`, so adjacent boilers share water and the row needs one inlet at either end
  (the plan uses the nearer end).  Each boiler's steam port faces the end port of a steam engine standing directly on it, a second engine on that one: steam by **direct adjacency, no
  steam pipe**.  The engines per boiler is `floor(boiler power / engine power)` = 2 **[derived]** (1.8 MW and 0.9 MW from the dump).  The template is built for direction north and
  rotated 0 to 3 quarter turns, so the pump and block can be on any shore; the template refuses (`layout`) if the dump's boiler or engine ports are not where it expects.
* **Fuel.** One fuel inserter (default `burner-inserter`, needs no power) and one chest per boiler under it, picking up ahead (the arena's convention, docs/MICRO.md, the real mechanics: a burner inserter picks up one tile ahead of the way it faces) and
  dropping into the boiler.  The inserter is checked against the measured rate in `factorio_rl/solvers/data/fluid_inserter_rates.json` (items/s, source docs/MICRO.md section 13.1, slice A, game 2.1.25; J's `rates.json` is the eventual home): a boiler burning more than one inserter moves is refused (`capacity`; 0.45 coal/s against 0.79 items/s passes, wood would not).  The coal, the burner inserter and the wooden chest are **[designed]** choices (`FluidParams`), not game rules.  Filling the chest is the executor's.
* **Size limit.** Boiler numbers come from the dump's own formula (`boiler_rates`): water per second = boiler power / ((target temperature - water temperature) x water heat capacity) = 6 / s, steam = water x water capacity / steam capacity = 60 / s, so 2 engines per boiler **[derived]**, and a pump (1200 / s) feeds 200 boilers **[derived]**.  The names of the fluids, the water temperature and the underground reach are read from the prototypes (no literal "steam", "water" or 10 in the code).  Because pipe throughput over the length of a run is NOT modelled (no number is invented), `FluidParams.pipe_throughput_cap = 20` boilers per pump is a **[designed]** cap, and only that; `boilers_per_pump` overrides it.  A block that needs more is refused with `capacity`; `blocks_for_demand` gives blocks that each fit, each planned with its own pump.  `max_run_tiles` (default None) is the hook for a run-length rule, and a plan warns that throughput is not modelled.
* **Placement.** Pump candidates nearest to `near` first (default grid centre); for each, the free rectangles for the block in the four rotations are found with a summed-area table
  and ranked by the run length to the water inlet and, lightly, by the distance to `near`; the best few are routed with slice H's pipe mover (stamped grid: block and pump are own
  entities with every fluid port cell carrying its fluid's id) and the cheapest total (pieces, machines, clearing) wins.
* **Checks against the world.** The block's open fluid ports (water ends, steam ports facing nothing) are checked against foreign pipes on the grid and against every other port of the block (a candidate that would join a foreign network is skipped, its tiles banned and the cells reserved); the plan carries the tree and rock `clearings` of the block, the pump and the run.
* **Not covered.** Electric poles for the engines and the pumpjacks (the pole mover's job; `info['engine_anchors']` says where the generators are), hauling fuel into the chests,
  more than one block per call, solar and other power.

### 2.2 Refinery and chemical plant

* **Ports from the dump.** The fluid boxes of the prototype give, per box, the production type, the connection cell and side; `FluidProtos.ports(entity, direction, recipe)` rotates
  them and resolves the recipe: fluid ingredients go to the input boxes by `fluidbox_index` (1-based) where the recipe gives it, else in order of appearance, products to the output
  boxes the same way.  Results **[measured]** from the dump: advanced oil processing puts water in box 1, crude in box 2, heavy / light / petroleum gas on outputs 1, 2, 3;
  basic oil processing puts crude in input box 2 and petroleum gas on output 3 (its other three ports are unused); `plastic-bar` takes petroleum gas in box 1 (coal is solid, no
  port).  A recipe the machine cannot craft, or with more fluids than boxes, is refused (`recipe`).
* **Stubs and runs.** Every USED port gets a stub (the pipe on the tile in front of it, the first tile of its run) and a run to its end (`feeds[fluid]`, `sinks[fluid]`).  A used port
  with no end is refused (`missing_endpoint`: the machine would block when its output is full).  The ports the recipe does not use are banned for pipes
  (**[unverified]**: the game may accept a pipe there; refusing is the safe side).
* **Adjacency.** Pipes join every neighbour of the same fluid system.  The grid has every fluid port cell stamped with its fluid's id, the stubs of the ports not yet routed are
  stamped while a run is searched, and slice H's pipe mover never puts a pipe on or beside a different fluid, ends included.  If a fixed order of runs fails, up to six orders are
  tried.  Two ports of different fluids whose stubs are adjacent are refused (`conflict`).  A foreign pipe beside a stub makes it `blocked_endpoint`.
* **Pipe-to-ground ends.** A pipe-to-ground connects only through its open side, and the router has no end rule for pipes.  `_connect` therefore (1) repairs the cheapest run with `_fix_ends` (the end underground moves one tile along its hop and a plain pipe takes the end tile; needs a hop of 3 or more), else (2) uses the cheapest run without underground pairs, else (3) refuses with `no_path` naming this limit.  This does cost validity of the attempt, not only pipes: the reviewer measured 548 failures in 1320 bad first routes on oil fields (they surfaced as `conflict`), and an advanced-oil refinery on a clean empty map with five networks to the west was refused in 3 of 4 orientations.  With `_fix_ends` and the neighbour rule below, 1200 cluttered fuzz maps (60235 runs) had 1585 bad first routes (2.6% of runs): 167 repaired by the shift, 1072 by the hop-free fallback, 346 failed (22% of the bad first routes, 0.57% of all runs; the failures surface as `no_path`, `conflict` or `stock`).  Before the neighbour rule the failures were 96 of 1338 (7% of bad first routes, 0.16% of runs), so the rule raised the failure rate about three times, because most shifts landed beside another fluid and the fallback uses more pipes (`stock` refusals rose from about 1% to about 3% of machine plans).  **The neighbour rule (conservative reading).** `_fix_ends` refuses a shift when the moved pipe-to-ground would stand orthogonally beside any tile carrying a different fluid id on the grid (an earlier run, a pipe of another network, a port cell), and then the hop-free fallback takes over; `validate_fluid_plan` reports a pipe-to-ground orthogonally beside a pipe or port cell of another fluid as a fault.  The game would most likely accept such a plan (a pipe-to-ground's sides do not connect), but the slice keeps the rule the router keeps everywhere else.  A game probe (a pipe-to-ground's side next to another fluid's pipe) could relax it and would bring the shift rate back to its earlier level; that is probe 6b in section 7.  Fuzz result: 0 plans with a pipe-to-ground beside a foreign fluid.  

**The remedy is a pipe end rule in the router (open side of an underground at the first and last piece), slice H's frozen file, scheduled separately.**
* **Sizes and rotation.** Footprints come from `tile_width` / `tile_height` where the prototype has them (the pump) else the collision box rounded up: refinery 5x5, chemical
  plant 3x3, boiler 3x2, engine 3x5, pumpjack 3x3.  A machine on water, ore, a cliff, foreign ground or an own entity does not fit (`blocked`); trees and rocks are cleared and
  listed in `clearings` (`allow_clearing=False` refuses them).
* **Not covered.** The inserter cell of a recipe's solid ingredients and products (slice J: `info['solid_ingredients']`, `info['solid_products']` list them, `info['fluid_ports']` the stub
  tiles to keep clear), storage tanks, several machines sharing a feed, balancing oil products (out of scope in section 8.2), two input ports of one fluid.

### 2.3 Pumpjacks and the oil field

* `plan_pumpjacks` puts a pumpjack on each chosen well (nearest to the destination first), centred on the well tile (3x3), in the direction whose output tile is nearest to the
  destination; the first runs to `dst`, each further one to the nearest free tile beside a plain pipe of the trunk (a pipe joins every neighbour).  Rate per pumpjack is `mining speed
  x yield x amount / mining time` = 10 / s at 100 % from the dump (`pumpjack_rate`); `count` or `crude_per_s` sizes the set; too few wells is a warning, none that fit is `no_site`.
* `plan_oil_field` takes a site (or tries `find_machine_sites` in order), sizes the pumpjacks to the machine's crude need at crafting speed 1 (`crude / (recipe time / speed)`:
  20 / s for oil processing, two pumpjacks at 100 %), runs the crude from the first pumpjack's output tile to the machine's crude stub, joins the others to that trunk, and routes
  every other port.  Wells are given in grid tiles; the grid's `ORE` class under a well tile is allowed only for the pumpjack on it.

## 3. Game rules: verified from the dump, derived, unverified

| rule | status | where it comes from |
|---|---|---|
| sizes of boiler, engine, refinery, chemical plant, pumpjack, pump | **[measured]** | dump, `tile_width` / `collision_box` |
| fluid boxes: cells, sides, filters, production types, per entity, rotation by direction | **[measured]** | dump `fluid_box`, `output_fluid_box`, `fluid_boxes`; the 2.x position is a cell inside the entity and the direction points out of it; pumpjack lists one position per direction (agrees with a rotation of the north one, tested) |
| recipe fluids to boxes (`fluidbox_index`, else order) | **[measured]** for the recipes above; the general rule is the order of appearance | dump recipes; the rule itself is the documented prototype behaviour, **[unverified]** in the game for recipes with a mix of indexed and unindexed fluids (none in the base game) |
| pipe-to-ground reach 10 as the displacement between the two ends (a gap of 9) | **[measured]** (settled by review; tested at 9 tiles of water crossed, 10 refused) | dump `max_underground_distance` |
| pipe-to-ground direction is its open side, the underground side the opposite | settled by review, matches the dump's connection list (regular connection `direction` 0, underground 8) | dump |
| pipes join every adjacent pipe, so different fluids must never be adjacent | settled by review | validator: any two fluids in one connected system is a fault |
| pump placement rule | the rule itself **[measured]**; its reading as whole overlapped tiles and the direction convention **[unverified]** | dump `tile_buildability_rules` |
| engines per boiler 2, 6 water / s and 60 steam / s per boiler, a pump feeds 200 boilers | **[derived]** from the dump formula (boiler power, temperatures, heat capacities); the cap of 20 is **[designed]** and stands only for unmodelled pipe throughput | dump |
| an underground on the other axis inside a tunnel's span does not block it | **[unverified]** (probe 6); the validator and the router both allow it | game test |
| pipes and pipe-to-ground on ore tiles | accepted by the validator (the router allows it); **[unverified]** in the game | game test |
| steam passes boiler to engine and engine to engine by adjacency of their end ports | follows from the fluid boxes; **[unverified]** in the game | game test: build the block of a plan and read the engines' output |
| unused fluid boxes may not be joined | **[unverified]** (conservative) | game test: pipe at an unused refinery port |
| inserter pickup ahead, drop 1.2 tiles behind | **[measured]** docs/MICRO.md (the real mechanics list) | micro engine |
| pipe throughput over distance (since 2.0.7) | **not settled**: not modelled, hook `max_run_tiles` | wiki, **[unverified]** |
| pumpjack output 10 / s at 100 % | **[derived]** from the dump (mining speed 1, amount 10, mining time 1) | dump |
| conversion of `Placed` to game positions (centre = x + w / 2) | **[unverified]**, E5's job | game test |

## 4. The validator

`validate_fluid_plan` shares nothing with the search.  It rebuilds, from the placements, the prototypes and the grid, every footprint (in the grid, free ground, a tree or rock only
if the plan clears it, ore only under a pumpjack on a well tile, no own entity, not banned, no overlap), the pump rule per pump (water ahead, land under it), a pumpjack on a well,
the fuel inserter of each boiler (picks from a container, drops into the boiler), and the whole connection graph: every fluid-box connection joins the box it faces if that
box has a connection facing back; pipes join all four sides; a pipe-to-ground joins its open side and the next pipe-to-ground on the underground side within the prototype's reach
whose open side faces the same way.  Existing grid pipes (with their ids) are nodes too.  Faults reported: two fluids in one system, a consuming box with no producer in its system, a
producing box with no consumer, something joined to a box the recipe does not use, a pipe-to-ground with no partner within reach, a pump or boiler count above `boilers_per_pump`,
a bill that differs from the entities.  Grid cells of an existing machine's fluid port (`Own.OTHER` with `own_fluid`) count as port cells, so a pipe beside one joins its fluid.  A pipe-to-ground is blocked only by an underground on the same axis.  Pipes and pipe-to-ground are accepted on ore.

## 5. Tests and measurements

`tests/test_solvers_fluids.py`, 57 pure tests, all on synthetic grids (arrays built in the test, sizes 30x20 to 128x128, named seeds) with the prototypes from the real dump
(skipped when the cache is missing).  They cover: sizes and ports from the dump and their rotation; the pump rule offsets; exact pump sites on a straight shore (every row from 1 to
H-2, facing the sea) and none on a one-tile stream, none without water, none on a tree or own entity; sizing (4 MW gives 5 engines and 3 boilers, 1.8 MW one boiler); a valid block on
each of four shores with the steam geometry checked in the test; 8 seeded random maps with trees, rocks, ore and foreign ground; the boiler limit (21 boilers refused at the derived 20,
4 refused at 3, `blocks_for_demand`, the validator holding a plan to a limit); the fuel inserter rate (wood refused, solid fuel accepted); `max_run_tiles` as an explicit parameter; stock;
the advanced refinery with five ports to five existing networks and no two fluids touching; basic processing with its three banned ports; missing ends refused; a sink with nothing behind
it caught; a foreign pipe beside a stub refused and one near it avoided; a river of 3 and of 9 tiles crossed by one underground pair (ends 10 apart), of 10 tiles not crossable, a gap
used instead of a hop, no underground in stock; two input stubs that would run side by side; a chemical plant in all four directions; the solid parts listed for slice J; machines on water,
ore, cliff, foreign ground refused and a tree cleared; pumpjacks on wells, sized by rate, a well with no room; the oil field with two pumpjacks in 6 cluttered maps and with advanced
processing (needs its water end); the validator on hand-made faults (missing engine, moved engine, turned and drowned pump, bad bill, boiler out of the water chain, two fluids bridged
by a stray pipe, a foreign network touched, pipe-to-ground pairs at displacement 10 and 11, same-facing pair, overlaps, outside the grid, uncleared tree); 12 seeded random power plans.

Mutation checks (made once by hand with a patch script, not part of the suite): with the clearing of footprints dropped 3 tests fail; with the footprint mask emptied 10 fail; with the router's
foreign-fluid test switched off (the grid's fluid layer zeroed inside `find_route`) 5 fail, the parallel-runs test among them; with the end-direction rule switched off 2 fail.  Stamping the
stubs of unrouted ports is an ordering aid: with it off the order search finds the same plans on the test maps (no test depends on it).

Speed, one run on a shared Windows PC with the full test suite running at the same time, CPython: `plan_power` 0.04 to 0.22 s on 64x64 and 0.13 to 0.25 s on 128x128 with 10 % trees (2, 12
and 40 engines); `plan_oil_field` with three pumpjacks on 128x128 0.49 s.  For scale only.

Fuzz (`C:\\Users\\yunus\\fuzz_q*.py`, scratch, not in the repo): 1200 cluttered maps (trees, rocks, ore, foreign ground, cliff, water, 0 to 3 foreign networks), 4 planners each: 0 refusals with code `invalid`; the other refusals are named (`blocked_endpoint` 9 % of machine plans, `no_site` 1 %, `stock` 3 %; 0 plans with a pipe-to-ground beside a foreign fluid, checked by a fuzz-side geometry test independent of the validator).  One earlier `invalid` was the validator treating a perpendicular underground inside a span as a blocker, now fixed.

The game tests that would settle the **[unverified]** rows are not written: no game was run here.

## 6. What GameData lacks (the temporary accessor)

`GameData` (`gamedata/model.py`, frozen for this slice) keeps no fluid boxes.  `FluidProtos` reads the cached raw dump (`data-raw-dump.json`) through `load_raw` (a missing dump raises a `FluidError` (code `layout`) with the how-to-build message) and exposes: `size`, `boxes` / `ports`, `_recipe_slots` (`fluidbox_index`, `type`; a recipe that uses `optional_fluidbox_indexes` is refused), `pump_rules`, `reach`, `inserter_tiles`,
`boiler_fluids`, `fluid_heat`, `water_fluid`, `well_fluid`.  This is a **temporary measure**.  GameData fields to add (owner: whoever edits `model.py` next): fluid boxes with their connections (position, direction,
production type, filter, volume), tile buildability rules, inserter pickup and insert positions, recipe fluid typing and `fluidbox_index`, fluid heat capacity and temperatures (default and maximum), generator
fluid usage, tile `fluid` (what water a tile gives).

## 7. Open game probes (in order; items 1 to 5 must be probed before any pipe is placed in the real game)

1. Does the game accept a pipe at a fluid box the recipe does not use (basic oil processing's spare ports)?  Refused here, which only costs layouts.
2. The pump rule's reading (whole tiles) and the pump's direction convention in `create_entity`.
3. Boiler water use (6 / s by the formula) and the real pipe throughput over distance (`max_run_tiles` is the hook; 20 boilers per pump is only a designed cap).
4. Steam by direct adjacency (boiler steam port into engine end port, engine into engine): build a plan's block and read the engines' output.
5. The pipe-to-ground rules the validator relies on: open side, reach 10 as displacement, nearest facing partner.
6. (6b: whether a pipe-to-ground's side beside another fluid's pipe joins it; the validator forbids it.)  Whether an underground on the other axis inside a tunnel's span blocks it, and whether pipes and underground ends may stand on ore.
7. Conversion of `Placed` to game positions (centre = x + w / 2), E5's job; wells versus ore in the grid reader (slice E3: wells are passed as `wells` tiles here).
8. A router end rule for pipes (section 2.2): not a probe but a change in slice H's file; it removes the hop-free fallback in `_connect`.
