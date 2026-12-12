# Fluid solvers (slice Q of the scripted executor)

Status: built on branch `wave2-slice-Q` (wave 2, on top of slice H's router, tip 1f08769).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**,
**[derived]**, **[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/fluids.py`, tests `tests/test_solvers_fluids.py`.  Pure Python on a
`WorldGrid`; nothing here runs, reads or needs the game.  Nothing in `factorio_rl/spec.py`, the simulator, the arena code, `gamedata/model.py` or slice H's
files changed (the package `__init__.py` is H's and is not touched: import from `factorio_rl.solvers.fluids`).  **Slice H2 later** (wave 2, after this slice merged) added the router's pipe end rule and GameData's prototype fields and switched this module to them (sections 2.2 and 6).

## 1. Interface

```python
from factorio_rl.solvers.fluids import (FluidProtos, FluidParams, FluidEnd, FluidPlan, Placed, FluidError, plan_power, blocks_for_demand,
                                        plan_pumpjacks, plan_fluid_machine, plan_oil_field, find_machine_sites, pump_sites, validate_fluid_plan)
data = FluidProtos.load()        # the fluid boxes of the dump, see section 6
gd = GameData.load()
```

Every planner takes the `WorldGrid`, `data`, `gd` and keywords `costs` (default `CostModel.from_gamedata(gd)`), `stock` (as the router's), `banned` (tiles), `params`
(`FluidParams`), `fluid_ids` (fluid name to the network id the grid uses in `own_fluid`; new ids are made above every id on the grid).  Each returns a
`FluidPlan` that has already passed `validate_fluid_plan`, or raises `FluidError` (a `NoRoute`: codes `blocked_endpoint`, `no_path`, `stock`, `conflict` and `search_cap` (the router's work budget ran out: no verdict; one budget per PLAN, `FluidParams.search_budget`, default the router's 1 000 000 units, shared by every pipe run and candidate of the plan: before slice H4 each run had its own; the candidates of `plan_power`, the port orders of `_route_machine`, the trunk tiles of `_join` and the sites of `plan_oil_field` are searched fairly (the rule of `router.fair_first_share`: about a quarter of what is left to each in the first pass, never less than the guaranteed share `budget / (2 x candidates)`, and the LAST candidate takes what the waiting ones cannot use, so a lone candidate gets the whole budget, not half; later rounds, `router.fair_later_set` (docs/SOLVER_CONNECT.md section 7), run the cut candidates whose last share is at most half of an equal share of what is left, else the most that can each get twice their last share, else the first that can get more than it had, alone; a nested plan gets the share that is left of its candidate, not a further fixed fraction; fourth review R2).  **A cut is no `no_path`** (fourth review R5, R9; fifth review R4): `plan_oil_field` raises `search_cap` when any site ran out of budget and none worked, whatever the other sites said, also after a first site refused with `stock`, `recipe` or `missing_endpoint` (the scan stopped there and the cut site after it was never looked at); `_join` turns a plain `NoRoute` of the router into a `FluidError` with its code (`plan_pumpjacks` could let a bare `NoRoute` escape); the other planners (`plan_power`, `plan_machine`, `plan_pumpjacks`) put `search_cap` first already (audited, tests in tests/test_solvers_fluids.py), and `FluidPlan.proven` is False when a candidate that could have been cheaper was cut) from the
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
* `validate_fluid_plan(grid, plan, data, gd, fluid_ids=, wells=, banned=, boilers_per_pump=)`: the independent validator (section 4).  Since slice H3 it calls none of the planners' helpers (`FluidProtos.ports`, `_recipe_slots`, `tiles`, `size`, `reach`, `inserter_tiles`, `pump_rules`, `rule_offsets`, `type_of`, `rot_cell`, `rot_vec`, `rot_dims`, `rot_rect`, `bill_of`, `_opp`): it resolves ports, recipe slots, footprints and rotations itself from `GameData` with centre-based vectors and quarter-turn matrices (`_v_ports` and friends); a test breaks every planner helper and still validates a plan.
* The default boiler, engine and pump (when `FluidParams` names none) are chosen by `_only`: among the machines of the prototype type (a boiler that takes heat is left out) one that can be obtained (a recipe is enabled or unlocked by a technology), then the cheapest to build (`costs.raw_values` of its item), then by name; it used to be the alphabetically first name (second review).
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
  dropping into the boiler.  The inserter is checked against the measured rate in `factorio_rl/solvers/data/rates.json` (items/s, source docs/MICRO.md section 13.1, slice A, game 2.1.25; the one file of measured inserter rates, shared with the cell solvers since slice H2: the duplicate `fluid_inserter_rates.json` is deleted): a boiler burning more than one inserter moves is refused (`capacity`; 0.45 coal/s against 0.79 items/s passes, wood would not).  The coal, the burner inserter and the wooden chest are **[designed]** choices (`FluidParams`), not game rules.  Filling the chest is the executor's.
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
* **Pipe-to-ground ends (the router's end rule, slice H2).**  A pipe-to-ground connects only through its open side.  `_connect` passes the ends to the router's pipe end rule: `src_open = FluidEnd.toward` (`-1`, a plain pipe only, where `toward` is None) and `dst_open = FluidEnd.toward` of the sink (None: the run ends in a plain pipe, as the router always did without the keyword).  The rule is part of the router's search, so the run is the cheapest one that keeps it; the slice's own repair (`_fix_ends`, which shifted an end underground one tile along its hop) and the hop-free fallback are gone, and nothing needs a fallback any more (`max_run_tiles` is checked on the one run found).  The conservative rule stays in the router: no pipe, a pipe-to-ground included, stands orthogonally beside another fluid, ends included.  Measured on the same 300 seeded cluttered maps (fuzz below, four planners, about 15 000 pipe runs): before, the cheapest run opened an end the wrong way in 372 runs (2.5 % of runs), 40 were repaired by the shift, 257 by the hop-free fallback and 75 failed (0.50 % of all runs, 20 % of the awkward ones); after, the unconstrained search would still open wrongly in 286 runs (1.9 %), none needs repair, and 5 runs failed for lack of any run that keeps the rule (0.034 % of runs, 1.7 % of the awkward ones: stubs boxed in so that only a plain pipe could join and it cannot).  The advanced-oil refinery with five networks to the west of an empty map, 120 random layouts in each of the four orientations (480 plans): before 87 refused (34, 21, 20 and 12 per orientation, 18 %, code `stock` or `blocked_endpoint`), after all 480 planned.  The reviewer's figures (22 % of awkward runs, 3 of 4 orientations refused) were measured on other layouts.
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
  Component check (7-R2, redone in the tenth review 10-R1 to 10-R3): the plan labels the BARE grid once per mover (`fluids._same_for`: `router.part_checker`, an over-approximation, hops of the pipe-to-ground included; it can only say "maybe" too often), and `_connect` hands that labelling to `find_route(gate=same)`, which asks it AFTER its endpoint checks: a pair in separate parts is `no_path` at once, with no search and no share of the work budget, at every budget (the 7-R2 table: `no_path` at 2 000 where `search_cap` stood up to 50 000), and none of the plan's searches carries a gate (and a flood fill billed to its share) of its own.  The labelling also answers with the constraints of the call (`PartChecker.constrained`: no joins across a gap without undergrounds in stock, cliffs closed without explosives, the tiles beside a foreign pipe removed): a band of foreign pipes across the field, which the bare labelling sees only as pipes, reads `no_path` at every budget from 2 100 (c63f29e and e74ec1b: `search_cap` up to 50 000, `no_path` from 100 000), and a stock that lacks the undergrounds reads `stock`.  Because it sits inside the route, the verdicts `blocked`, `missing_endpoint` and `blocked_endpoint` still come first (10-R3), and the crude port is checked against the port the plan really uses, not against a `feeds["crude-oil"]` that the plan replaces by the pumpjack (10-R2).  The labelling costs W x H / 20 units per mover; it is charged to the plan's list when the plan ends (the list may end below 0) for EVERY labelling the plan built (`PartChecker.floods`: the bare one and one per distinct set of constraints that changes something on the grid), so a plan costs its budget plus floods x W x H / 20, and `floods` is the number of distinct (hops, cliffs, fluid) keys the plan asked: a fluid plan builds one labelling per distinct (hops, cliffs, fluid) key, and a PLAN asks `find_route` for at most two keys per fluid and one bare key: its own key (the hops and cliffs flags that follow from the plan's one stock, which every run of it shares, so they are fixed; the cliffs flag changes only by blasting, which needs explosives, and then the flag is True anyway) and the diagnosis key (hops and cliffs open, same fluid), plus the bare key of the endpoint check, so a plan builds at most 2F + 1 labellings for F fluids: 11 for advanced oil processing (F = 5, reached with `{pipe-to-ground: 0}` and also with `{cliff-explosives: 0}`: the reviewer's seed 1, field 2), 5 for basic oil processing (F = 2); the checker called directly can reach 4 x (F + 1) (24 for F = 5, 12 on a grid with no cliff), a plan cannot; each labelling is W x H / 20 units, charged once when the plan ends: a plan costs at most budget + 1 + floods x W x H / 20 (the +1 is the router's own unit; a 192 x 128 field with 10 labellings bills the budget + 12 281; pinned by `test_a_fluid_plan_builds_one_labelling_per_hops_cliffs_fluid_key_at_most_four_times_the_fluids_plus_one`: the 24 on the checker, 11 and none above in a plan); the labelling itself takes 0.6 s on 512 x 512 and 2.6 s on 1024 x 1024 on a loaded machine.  A plan that starts on a `FluidParams` that no plan is running with (a params that already carries a budget list from an earlier plan) starts its labellings afresh on the grid it is given and pays for them (11-R3); a site whose feed or sink port, or whose crude port and every well (13-R2: the pumpjack stands on its well; a bare-ground labelling joins the port to a well tile), is cut off on the bare ground reads `no_path` before any run is searched, at every budget (11-R2; the order of verdicts now: `no_site`, `blocked`, `missing_endpoint`, `recipe` and `conflict` of the site first (every code of the site's own check except `no_path` and `search_cap`), then `no_path` of a dead site, then the verdicts of the runs; a dead sink with a crude run that lacks its pipe-to-ground reads `no_path`, not `stock`, because the site is dead whatever the stock).  It is built on the grid the plan was called with: every grid a search sees later has more on it, never less ground, so "surely no" stays sound.  Pinned by `test_a_plan_pays_one_labelling_of_the_bare_ground_and_its_searches_spend_at_most_the_budget`.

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

`tests/test_solvers_fluids.py`, 59 pure tests, all on synthetic grids (arrays built in the test, sizes 30x20 to 128x128, named seeds) with the prototypes from the real dump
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

Fuzz (`C:\\Users\\yunus\\fuzz_q*.py`, scratch, not in the repo): 1200 cluttered maps (trees, rocks, ore, foreign ground, cliff, water, 0 to 3 foreign networks), 4 planners each: 0 refusals with code `invalid`; the other refusals are named (`blocked_endpoint` 9 % of machine plans, `no_site` 1 %, `stock` 3 %; 0 plans with a pipe-to-ground beside a foreign fluid, checked by a fuzz-side geometry test independent of the validator).  One earlier `invalid` was the validator treating a perpendicular underground inside a span as a blocker, now fixed.  After slice H2 (the same fuzz, 300 maps, seed 1): `plan_power` 298 of 300 planned, machines 280 (`blocked_endpoint` 18, `no_path` 2), pumpjacks 290 of 290, oil fields 284 (`blocked_endpoint` 5, `stock` 1); 0 plans with a pipe-to-ground beside a foreign fluid; plans are identical to before the switch of `FluidProtos` to `GameData` on all 1 180 plan records (the router rule then changed 91 of them, to the cheapest valid run).

Slice H2 changed one test: `test_a_shifted_underground_end_never_lands_beside_another_fluid_and_the_hop_free_fallback_takes_over` tested the removed shift and fallback and is replaced by `test_the_router_end_rule_keeps_underground_ends_open_towards_their_neighbours_and_away_from_another_fluid` (the same world with and without a foreign pipe, every underground end open towards its neighbour, no piece beside the foreign pipe, `toward=None` gives plain ends); `test_an_underground_that_cannot_open_towards_its_neighbour_is_repaired_or_the_reason_is_named` still passes unmodified.  The other 55 tests pass unmodified.

The game tests that would settle the **[unverified]** rows are not written: no game was run here.

## 6. Prototype data: `FluidProtos` is a view of `GameData`

Since slice H2 `FluidProtos` reads no raw dump: it is built from `GameData`'s prototype fields (`fluid_boxes`, `tile_sizes`, `entity_types`, `build_rules`, `recipe_io`, `fluid_protos`, `tile_fluids`, `inserter_protos`, `boiler_protos`, `generator_protos`, `machines`, `resources`; the table is in docs/SOLVER_ROUTER.md section 5).  `FluidProtos(raw_dict)` still works (it builds a `GameData` and keeps the dict as `.raw`) and `FluidProtos.load()` reads the cached dump through `load_raw`, which only opens the file (a missing dump raises a `FluidError`, code `layout`, with the how-to-build message).  A recipe that uses `optional_fluidbox_indexes` is still refused.  `boiler_rates` reads `gd.boiler_protos` and `gd.generator_protos`.  The switch changed no result (identical plans on 300 fuzz maps, the 57 tests unmodified except the one about the removed shift, see below).


## 7. Open game probes (in order; items 1 to 5 must be probed before any pipe is placed in the real game)

1. Does the game accept a pipe at a fluid box the recipe does not use (basic oil processing's spare ports)?  Refused here, which only costs layouts.
2. The pump rule's reading (whole tiles) and the pump's direction convention in `create_entity`.
3. Boiler water use (6 / s by the formula) and the real pipe throughput over distance (`max_run_tiles` is the hook; 20 boilers per pump is only a designed cap).
4. Steam by direct adjacency (boiler steam port into engine end port, engine into engine): build a plan's block and read the engines' output.
5. The pipe-to-ground rules the validator relies on: open side, reach 10 as displacement, nearest facing partner.
6. (6b: whether a pipe-to-ground's side beside another fluid's pipe joins it; the validator forbids it.)  Whether an underground on the other axis inside a tunnel's span blocks it, and whether pipes and underground ends may stand on ore.
7. Conversion of `Placed` to game positions (centre = x + w / 2), E5's job; wells versus ore in the grid reader (slice E3: wells are passed as `wells` tiles here).
8. The router's end rule for pipes (section 2.2) is done (slice H2); what remains is the game probe of item 5 (open side and reach of a pipe-to-ground).
