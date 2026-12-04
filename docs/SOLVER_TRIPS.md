# Trips, inventory, clearing and step durations (slice K of the scripted executor)

Status: built on branch `wave2-slice-K` (interface in the first commit, planner and tests after).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**,
**[unverified]**.  Code: `factorio_rl/solvers/{steps,trips,clearing}.py`, data `factorio_rl/solvers/data/walk_mine.json`, tests `tests/test_solvers_trips.py`.  Pure Python; nothing here runs or
needs the game.  Nothing in `factorio_rl/spec.py`, the simulator, the router files (`grid.py`, `costs.py`, `router.py`, `__init__.py`), `gamedata/model.py` or the arena code changed: this slice adds new files and
this document, and one status line in `docs/SCRIPTED_EXECUTOR.md` section 8.2.

## 1. Interface (what the simulator slice and the executor slices call)

```python
from factorio_rl.solvers.steps import Params, Step, GridMetric, StraightMetric, Infeasible, Unreachable, step_ticks, load_facts
from factorio_rl.solvers.trips import (JobSpec, Stop, Placement, Store, JobPlan, TripPlan, Inventory, plan_job, duration,
                                       estimate_duration, housekeeping_job, job_from_route, replay, validate_plan)
from factorio_rl.solvers.clearing import Clear, clearings_in
```

* `JobSpec(kind, stops, home, start, stores, handcraft, return_home, reorder, stop_order)`: what a job does.  `kind` is one of `build connect remove haul refuel rebuild` (the row classes of the simulator's duration table).
  A `Stop` is a tile with `placements`, `give` (items put into a chest or machine there), `take` (items picked up there), `clearings` (trees and rocks) and `capsule_tiles` (cliff tiles).
  `JobSpec.build(site, placements)` and `JobSpec.from_counts(kind, site, bill)` make the common one-site job; `housekeeping_job(kind, gives, takes=...)` a hauling, refuelling or restocking batch;
  `job_from_route(route)` the job of a `router.Route` (its pieces, clearings and capsule tiles).
* `duration(job, gd, *, params=None, metric=None, codec=None, grid=None) -> int`: the job's length in game ticks.  `plan_job(...)` returns the `JobPlan` behind it: `steps` (each a `Step`: kind, start tick `t0`,
  `ticks`, `track`, where, what it moves), `trips` (`TripPlan`: load, stops, `peak_slots`, `slots`, `t0`, `end`), `ticks`, `end_pos`, and `log_fields()` (the numbers `logi-job/2` records: `ticks`,
  `walk_ticks`, `walk_tiles`, `trips`, `placements`, `removed`, `clearing`, plus `throws`, `return_walk_ticks`, `wait_ticks`, `walk_straight_tiles`; each `TripPlan` also has `walk_tiles`, `straight_tiles` and `return_walk_ticks`).  `Params.header()` is every parameter plus `facts_hash`, the first 12 hex digits of the sha256 of `walk_mine.json`: the full `Params` and that hash are meant for the header of the simulator's duration table (the wiring is another slice's).  `metric` is anything with `walk(a, b) -> tiles`; `grid` builds a `GridMetric`; with neither, walks are
  `Params.path_ratio` times the straight line.  `codec` is a `MacroCodec` (built from the default spec when a job asks for hand crafts and none is given).
* `estimate_duration(gd, kind, bill, distance, *, params=None, clearings=())`: the same from counts and a distance only, which is all the simulator has (section 7).
* Errors: `Infeasible(code)` with `code` `stock` (the stores do not hold the bill; `needs` is the shortfall), `handcraft`, `capacity`; `Unreachable` (no walking path); `ValueError` for a malformed job.
* `validate_plan(plan) -> list of complaints` (empty: fine): the independent position check.  Every `walk` ends within the reach it relied on of its target (`Step.target`, `Step.reach`) and, for a plan made on a grid, on a walkable tile (never water,
  cliff or rock); every `place`, `pick`, `take`, `give`, `mine` and `throw` is done from within its `Step.reach` of the tile it works on.  It reads only the steps.  `tests/conftest.py` runs it on every job any test plans (an autouse fixture patching the planner).  A `walk`, `place`, `pick`, `take`, `give`, `mine` or `throw` step with no reach (or a walk with no target) is itself a complaint.  `pick` uses the character's `reach_distance`, `place` the `build_distance` (both 10 in the vanilla data).
* `replay(steps, gd, params)`: plays any step list through an independent `Inventory` and raises `InventoryError` on overflow or on using what is not held.  The tests, and slice E3, use it as the check.

## 2. The step model (what a job is made of, and each step's time)

A job is played as steps on **one builder timeline**, plus the character's hand-craft queue on a second track that runs beside the builder (hand crafting continues while walking, **[measured]**).  The job's length is the tick the builder
finishes.  Every constant comes from `walk_mine.json` (measured facts with source and conditions, designed step times labelled) or from `GameData`; none is typed in code.  The file's `dump` group is only the dump's figures the measurements were checked against: no code reads it (review 2; `ore_extra_ticks` is the measured 121 ticks per unit minus what `GameData` derives for `measured.ore_probe_resource`).

| step | time in ticks | rests on |
|---|---|---|
| `walk` of `L` tiles of path | `ceil(L / 0.1484375 * follow_factor)` | speed **[measured]** (38/256 tiles per tick straight, from the first tick; the dump says 0.15: 1 % faster); `follow_factor` 1.0 **[designed]**, the upper end of the measured 0.96 to 1.00 for following a pathfinder path |
| path length `L` | grid: the cheapest 8-connected path on the grid (section 5); no grid: `1.15 x` the straight line | the measured pathfinder range is 0.92 to 1.48 times the straight line, forest 1.08 to 1.48; 1.15 is **[designed]** inside it; the weight of a tree tile (1.3) is **[designed]** |
| stopping short | a walk ends at the FIRST point of its path that is within the entity's reach less `reach_margin` (0.05, **[designed]**, data file): 10 tiles for a placement or a chest, 3.0 tree, 3.5 big rock, 4.0 huge rock, the capsule range for a throw | the probes bracket the reach to the entity centre, yes / no: chest 10.25 / 10.5, ore 2.797 / 3.0, tree 3.0 / 3.2, big rock 3.5 / 4.0, huge rock 4.0 / 5.0 (**[measured]**, stored verbatim); the reach USED is the "yes" (chests: `GameData` 10, below the measured yes), a **[designed]** choice that never under-charges a walk; a rock maps to its class by an explicit table in the data file (`big-sand-rock` is `big-rock`), an unlisted rock raises |
| `mine` a tree or rock | `ceil(mining_time / mining_speed * 60)`: tree 66, big rock 240, huge rock 360 | `GameData` (0.55 s, 2 s, 3 s over 0.5) **[derived]**; the probe measured 66 and 241 (within one tick); `mine_entity` is instant, so these ticks are time the executor charges |
| hand-mining ore (`ore_ticks`, for the E6 slice) | `units x (ceil(mining_time / mining_speed * 60) + 1)`: 121 per iron ore | 120 **[derived]** against 121 **[measured]**; the one tick the probe saw on top is charged |
| `place` or `pick` one entity | 30 | **[designed]** (`SCRIPTED_EXECUTOR.md` open question 2; the game charges none inside reach) |
| `take` or `give` at a chest | 30 once per visit, however many item kinds | **[designed]** |
| `throw` one cliff capsule | capsule cooldown 30 (dump) + settling 60 = 90 | cooldown `GameData`, settling **[designed]**; how `use_capsule` behaves is **[unverified]** until slice E3 |
| `craft` (hand-craft queue entry) | `ceil(seconds * 60) + 2`, seconds from `MacroCodec.hand_plan` (all intermediates, recipe time at hand speed 1) | the +2 per queue is **[measured]**; the planner is `MacroCodec`'s, called and not copied |
| `wait` | until the products of the craft that the next placement needs are ready | derived from the timeline |

**What a trip is.**  Out of the stores with a load, to the stops (nearest first from the stores, straight lines), at each stop clearing and capsule throws first, then the placements in the order given (or nearest first with
`reorder=True`), then deliveries and pick-ups; back to the stockpile (within chest reach) with the yield, pick-ups and craft surplus, which are given there.  A job returns to its stockpile unless `return_home=False`
(**[designed]**: the next job then starts there).  A trip stops when the next unit would not fit the inventory; the next trip takes the rest.

## 3. The inventory model

`Inventory(slots, stack_of)`: `slots` is `GameData.character["inventory_size"]` (80) less a designed reserve of 0, a slot holds one item up to its `GameData` stack size, a partial stack takes a whole slot.  A fluid cannot be
carried (`Infeasible('capacity')`).  A trip's load is chosen against an upper bound of its peak: everything carried at once, plus the yield of every clearing of the trip (wood 4 per tree, 20 stone per big rock, 50 stone and 50 coal
per huge rock: the dump's MAXIMUM amounts, `GameData.mining_max` since slice H2 (before, `clearing.py` opened the dump itself), so the bound holds for the luckiest mining; the expected amounts are lower), plus pick-ups, plus the surplus of hand crafts; for hand crafts the larger of the ingredient stage and the product stage.  The bound is conservative: items leave the
inventory as they are placed.  The plan is then **replayed through an independent `Inventory`** in time order, and each trip's recorded peak is the replay's, never above the slots (a test).  A bill of 20 000 iron plates is three trips
(8 000, 8 000, 4 000: 80 stacks of 100); 8 001 is two; 4 100 stone furnaces (stack 50) are two trips of 80 and 2 slots (planned in 41 ms; the test uses a 10-slot inventory for speed).

**Hand crafting on the way.**  `JobSpec.handcraft = {item: count}` crafts the first `count` units of the item by hand instead of taking them.  The crafts are queued as the character leaves the stores, in one queue entry per item and trip, and
the ingredients are carried: iron plates for belts, not belts.  `MacroCodec.hand_plan` does the arithmetic against what the stores hold NOW: every trip re-reads the stores, and the crafted items of one trip are planned one after the other from one stock, so what the first uses up
is not there for the second (a gear in the chest is used once, then later trips craft their own; a leaf item with no hand recipe comes from the stores or the job is `Infeasible('stock')` with the shortfall, checked first for the whole bill pooled).  Surplus that a craft leaves is given back at the stockpile but not counted as store stock for later trips (conservative).  The builder waits (`wait` step) when it reaches a placement before the craft is done; a long walk hides the whole craft.

## 4. Clearing and capsules (`clearing.py`)

`clearings_in(grid, tiles, gd, params)` lists the trees and rocks standing on tiles (a multi-tile rock once, by the grid's entity id); `as_clear` also accepts a `router.Clearing`.  `clearing_steps` mines them nearest first: walk to within
the measured reach of each entity's CENTRE (a tree or one-tile rock: the tile's centre; a multi-tile rock: the centre of the box of its tiles, `clearing.centre_of`; it used to walk to the top-left tile), mine (its ticks), the yield goes into the inventory.  `capsule_steps` throws one capsule per cliff tile, standing within the capsule's range.  The capsules are items of the bill: a job with capsule tiles
and a store without them is `Infeasible('stock')`; `job_from_route` carries `Route.capsules`, so the router's own cost switch (detour with no capsules in stock, crossing with them) shows up as two jobs with their own durations.
Nothing respawns (**[measured]**), so cleared ground stays clear.
## 5. Distances without the router (`steps.py`)

`StraightMetric(ratio)` is the straight line times a ratio.  `GridMetric(grid, params)` is an 8-connected A* of its own over a window around the two points, with a cache that keeps each path as well as its length.  Both metrics have `along(a, b, s)`, the point after `s` tiles of the walk from `a` to `b`: along the path for the grid (on the segments between its tiles), along the straight line for `StraightMetric`.

**How `Timeline.walk_to` stops (issue 12, 2026-12-03).**  With a grid, `GridMetric.approach(a, target, r)` answers it, from the REAL start position: one search whose goal is any walkable tile that has a point within `r` of the target (`r` = reach less `reach_margin`; the target itself may be a tree, rock or machine, which is blocked),
with the heuristic `max(0, distance from the tile's box to the target - r)`.  The path is the real start, then the CENTRES of the tiles of the path (a straight segment between two centres stays on walkable ground: moves are 8-connected without corner cutting), then the point of the goal tile nearest the target, kept the character's half width (`GameData.character["collision_half_width"]`, the collision box, 0.2 in the vanilla data) inside the tile; a start nearer its tile's edge than that first steps in to that distance without stopping on the way.  A start on a tile edge (a whole-number coordinate, as homes and stores are) next to blocked ground starts in the walkable tile on the other side of the edge (`GridMetric._start_tile`; none walkable raises `Unreachable`).  `validate_plan` checks the start, the polyline (`Step.via`) and the end of every walk for walkable ground.  Shrinking every goal tile by the half width on all sides also removes standing room at edges between two walkable tiles: over-strict in theory (2 of 10 960 independent random walks, only at made-up reaches of 1.0 and 0.5, none at the real reaches), accepted.  So the end point is at least that far from every blocked tile (a tile is a goal only when its part that far inside reaches within `r`); the
builder stops at the first point of that polyline within `r` (a quadratic per segment), which is partway along a segment, and the walk charged is the polyline's length up to there.  This replaces the old "path to the target less `reach`, read off a path whose points were whole tile numbers", which (a) started from the start's tile
corner and ended on tile corners, so the builder stopped up to 1.4 tiles beyond its reach (2 000 random walks on open ground: 1 007 beyond reach, worst 1.375; now 0, and on maps with lakes 0 of 2 000), and (b) charged the whole path to the target less the reach, though a target 7 tiles away across a 3-tile river needs
about one tile of walking to get within reach 6 (the issue's map charged it 79 tiles (534 ticks) before the change; the test's own 40 x 40 map with a 3-tile river and a ford 10 tiles south charged 19.2 tiles before and 1.05 now: the two maps are different, so the two "before" numbers are not a pair).  A tile whose centre is not within `r` but which has a point within `r` is a goal (the bank of the river above); a target with no walkable ground within `r` that the builder can reach raises `Unreachable`.  `StraightMetric` and any metric with only `walk` keep the old rule
(`length - reach`, along the straight line: the builder ends at `reach / ratio` from the target, inside its reach), so no straight-metric duration changed (the simulator's prior is untouched).  The reach is measured to the entity's CENTRE (the E0 probes measured the distance to the centre of one entity per prototype); whether the game
measures to the centre or to the nearest point of a big rock's box was not probed (**[unverified]**), so the conservative reading, the centre, is used.  A path found inside the window is accepted only when it costs no more than the cheapest conceivable path through the ring of tiles just outside it (octile(a, p) + octile(p, b), minimised over the ring); otherwise the window doubles.  (The first version grew the window only when it found no path at all, and returned a longer path when the better one left the window: found by review, fixed here.)  Free ground, ore and own belts free ground, ore and own belts
are walkable, trees cost 1.3 per tile (the character slides round trees), and water, cliffs, rocks (they stop the character, **[measured]**), foreign and enemy structures, unexplored ground, own pipes, poles and machines
are blocked; no corner cutting; the start and goal tiles are always allowed.  It does not call `find_route`: the router's per-call cost is proportional to the whole grid (11 ms on 256 x 256 and 35 to 55 ms on 512 x 512 even for a
short route).  Cost, one run on the shared Windows PC, maps with 15 % trees and 3 % water scattered, 20 random pairs each, re-measured after the window fix (before it: 3.1 and 3.0 ms) (tests: the length equals an independent whole-grid Dijkstra on 360 random pairs of water, cliff and rock maps at margin 1, on a map where the best path inside the window is 0.8 tiles longer than the true shortest, and on the hand-worked wall; the equality is for grids without trees, where the tree weight makes the cheapest path differ from the shortest):

| grid | building the cost array | a 5-tile walk | a 100-tile walk (median, max) | `plan_job` of 30 belts 100 tiles away, 25 to 30 searches |
|---|---|---|---|---|
| 256 x 256 | 0.9 ms | 0.3 ms | 2.7 ms, 3.7 ms | 12 ms |
| 512 x 512 | 3.4 ms | 0.1 ms | 2.5 ms, 3.3 ms | 14 ms |

The cost array is built once per grid; a walk costs about its window.  The worst case is a goal that cannot be reached: the window grows to the whole grid before `Unreachable` is raised.  Ordering the stops of a trip
uses straight lines, not the grid, so a batch of n stops is n searches for its walks, not n squared.

## 6. Example durations (`place_ticks` 30, walks 1.15 times the straight line, one trip each)

The simulator's prior (`docs/SIM.md` section 14.2) charges 5 placements at 120 ticks and `2 r / 0.15` of walking at the geometric middle radius `r` of each machine-count bucket; its medians are 660, 770, 940, 1 173.  The same four
jobs here, at the radii that the stub's medians imply (4.5, 12.75, 25.5 and 43 tiles), and then at the stub's own `place_ticks` of 120 to separate the two causes of the difference:

| job (bill, at the site) | radius | this slice, `place_ticks` 30 | this slice, `place_ticks` 120 | stub median |
|---|---|---|---|---|
| stone furnace, 2 inserters, small pole, wooden chest | 4.5 | 180 | 630 | 660 |
| assembling machine 1, 3 inserters, pole, chest | 12.75 | 242 | 782 | 770 |
| electric mining drill, chest, 2 poles | 25.5 | 344 | 704 | 940 |
| lab, 2 inserters, pole | 43 | 615 | 975 | 1 173 |
| 40 belts and 2 undergrounds | 60 | 2 019 | - | (`connect`, 12 placements: 12 x 120 + 800 = 2 240) |
| 25 poles | 100 | 2 128 | - | - |

The jobs at 4.5 tiles need no walk at all (the site is within the 10 tiles of reach of the stockpile), which the stub's `2 r / 0.15` does not see; the placement time (30 against 120) is the bigger difference.  With hand crafting:
the assembler cell with 3 inserters and the pole crafted by hand on the way, at 12.75 tiles, is 632 ticks, of which 360 are waiting for the inserter craft (a 422-tick queue entry, then 62 for the pole); the same cell
taken from the stockpile is 242.  Four trees (66 ticks each) on the lab's site add 436 to 615 (1 051).  Refuelling 12 furnaces with 50 coal each, 10 to 109 tiles out, is 2 022 ticks in one trip
(241 tiles walked).  These are what the formulas give, not what a game does.

## 7. How slice M calls it

The simulator's prior has a kind, a placement count, a trip count and a radius.  Replace its formula by

```python
from factorio_rl.solvers.trips import estimate_duration, plan_job, JobSpec, housekeeping_job
ticks = estimate_duration(gd, kind, bill, radius)              # bill: item -> count of what the kind places; radius in tiles from the stockpile
log = plan_job(JobSpec.from_counts(kind, (radius, 0.0), bill), gd).log_fields()   # ticks, walk_ticks, walk_tiles, trips, placements, ...
```

`bill` is the machine's item plus its inserters, poles and chest (what slice J's cell plans give); the trip count comes out of the bill and the 80 slots, it is not an input.  For the housekeeping rows
(`haul`, `refuel`, `rebuild`) use `housekeeping_job(kind, gives, takes=...)` with the cells to visit.  Pass `params=Params.load(gd, place_ticks=...)` to set the placement time (it is **[designed]**: report at 0, 30 and 60,
`SCRIPTED_EXECUTOR.md` open question 2).  The call is pure and deterministic, so the prior is reproducible; no constant is typed in the caller.  Cost: 0.13 ms per one-site job (mean of 200 calls, shared PC); the tests, including a
20 000-plate haul and a 501-furnace bill, run in a few seconds.

## 8. Tests (`tests/test_solvers_trips.py`, 52 pure tests, 18 s)

Each expected number is worked by hand in the test from the dump's figures.  Built to fail without the behaviour: a bill that exceeds one inventory (two trips, loads 500 and 1 on a 10-slot inventory; 8 000 and 8 001 plates on
80 slots, 20 000 plates in three trips), the stack boundary (the 501st furnace, the 8 001st plate), a site across water (the grid walk equals an independent Dijkstra on 144 random pairs and the hand-worked 54.63 tiles round a
wall; a sealed wall raises `Unreachable`), trees and a two-tile rock on the site (one mine step per entity, 66 and 240 ticks, the yield takes slots and goes home), a cliff crossing with and without capsules in stock (the router's detour and
its crossing, built through `job_from_route`; `Infeasible('stock')` with the shortfall; 90 ticks per throw), hand crafting on the way (the craft runs beside the walk: 302 ticks for 10 belts, exact waiting time, a far site hides it,
the chest's gears are used once over several trips, two crafted items share one stock, a shortage reports the whole bill pooled), a job with nothing to carry (no take step), removal, a housekeeping batch nearest first within 80 slots, determinism, monotone in distance and in the bill, and the
parameters.  Thirteen mutations of the code were run against the tests (stale craft stock, crafts not pooled, a window accepted without the ring bound, no trip splitting, no wait for crafts, no reach, mining speed ignored, free yields, no stock check, walkable water, a floor instead of a ceiling on stacks, craft ready
time ignored, the throw settling dropped): every one fails a test.  Nothing in a test reads a number back from the module under test.

Issue 12 tests: the three reported walks (open ground (2.7, 20.7) to (30.9, 20.9) at reach 10; (2.5, 20.5) to a tree at (30.5, 25.5); the river), 2 000 seeded walks on open ground and 2 000 on maps with scattered water and lakes (0 beyond reach, 0 on water, never charged less than the straight line allows), a sealed target is `Unreachable`, `validate_plan` flags a walk out of reach,
a builder parked in water and a placement done out of reach, and a rock is walked to by its centre; over randomized walks on three map styles (scattered water, a maze, many corners) the end point is at least the character's half width from blocked ground and within reach; route pieces and capsule tiles stand at centres; `validate_plan` flags a step with no reach or target; pick-up uses the reach distance.  Before the change the same random runs gave 806 and 718 walks beyond reach (worst 1.25 and 1.35 tiles) and the river walk 19.2 tiles.

**Durations changed by issue 12** (`GridMetric`, seeded, 20 maps of 200 x 200 with 10 % trees and 3 % scattered water, one furnace-cell job and one 40-belt job each, 70 to 140 tiles out, `place_ticks` 30): mean 987.2 to 971.9 ticks, every job 0 to 38 ticks shorter (the old walk charged the path to the target less the reach and then the tile-corner slack; the new one stops at the first point within reach less 0.05 and the character's half width inside the tile).
`StraightMetric` durations: 37 of 42 seeded rows (the six bills of section 6 at six radii, placed by `JobSpec.from_counts`) are unchanged.  Five change because an entity is now at its centre (tile + half its footprint) instead of its tile number: a furnace cell with a `router.Clearing` tree at tile (30, 0) 634 to 642 (+8), with a big rock at (45, 0) 1 034 to 1 041 (+7), 20 belts from `job_from_route` at 30 tiles out 1 183 to 1 191 (+8) and at 60 tiles 1 645 to 1 654 (+9), and two capsule tiles (30, 0), (30, 4) 474 to 481 (+7).  Nothing in the simulator reads these functions (its prior is the stub, hash 812b17de7b3c, untouched).

## 8a. What `ticks` means here and what slice E3 must record

Two definitions of a job's `ticks` exist and they differ.  Slice E stage 2 (`docs/EXECUTOR.md` 14.3 on `wave1-slice-E2`) defines `ticks` as start to end of a job that walks one way in a straight line, charged `ceil(tiles / 0.15)`, then
teleports, then acts (actions x 30), then runs a measure window of 1 200 ticks or more; it has no return walk and no clearing time.  Here `ticks` is the BUILDER-BUSY time: out and back by the grid or `1.15 x` the straight line at
0.1484375 tiles per tick less the reach, with clearing, capsule throws, the craft waits and every trip, and no measure window.  Return walk stays in these ticks (project manager's ruling).  A table fitted from E2-style logs and
this prior are therefore not comparable until the real builder (slice E3) records, per job: the builder-busy ticks apart from the measure window; the walk out and the walk back apart (`walk_ticks`, `return_walk_ticks`);
`walk_tiles` and the straight-line distance per trip (`TripPlan.walk_tiles`, `straight_tiles`), so that the path ratio (designed 1.15) and the tree weight can be fitted; the clearing ticks and the craft wait; and the trip count.
`log_fields()` writes exactly those names.  `place_ticks` stays 30 and is **[designed]**: 120 is the flat "walk over and place" guess of the default MDP and would count the modelled walk twice; one value serves all entities for now.

## 9. Measured here, designed here, open

**Nearest first against the best order** (200 random cases of 3 to 7 stops, 5 to 100 tiles out and 60 either side, a closed tour from the stockpile, straight lines, brute force over every order): mean gap 5.1 %,
median 2.1 %, 90th percentile 15.2 %, worst 31.4 %, nearest-first is the best order in 43 % of cases.  Through the planner's own ticks (60 cases of 3 to 5 stops, 50 coal each): mean 2.4 %, worst 13.2 %, optimal in 23 %.
Reported, not asserted.  Nearest-first is not monotone in the stops: adding a stop can shorten a batch (the review found 13 of 300 cases, worst 9.3 %), so a property test must not assume it.

**Designed (nobody measured it):** `place_ticks` 30 and `transfer_ticks` 30; the capsule settling time 60; the straight-line path ratio 1.15 and the tree weight 1.3 of the grid walk; the follow factor 1.0; `return_home`;
the reach used is the measured "yes" and a rock maps to its class by an explicit table; stops are ordered with straight lines; a trip's load is bounded by "everything at once".

**Walk position (was a known limit of up to 0.7 tiles; fixed, issue 12):** the builder now stops within `reach` of its target on walkable ground, checked on every planned job by `validate_plan`.  **Centres:** a `router.Clearing` of a multi-tile rock without a grid is put at its tile's centre (up to about a tile off the rock's centre); with a
grid (the planner passes its own) the centre of the box of the rock's tiles is used.  Cliff capsule tiles are walked to by the tile's centre.  `job_from_route(route, gd=gd)` stands each piece at the centre of its footprint (`gd.footprints`; without `gd` one tile, tile + 0.5).

**Not modelled:** the pathfinder's request and snapping time; the character stuck on a big rock and the recovery; steering lag beyond the follow factor; enemies; the position of the character between jobs other than `end_pos`
(since issue 12 it is the first point of the walk within `reach` of the target, never in water; with no grid it is the straight line); items that are not in any store being bought or crafted by the executor (an unlimited store stands for it); the second inventory
(ammo, armour) of the character; ghosts and blueprints; the time of a failed placement and the re-plan.
**Open questions** for slices E3 and M: whether the executor's `ticks` in `logi-job/2` should include the return walk (here it does; one flag, `return_home`); whether the first game runs should record `walk_tiles` per
trip so that the path ratio and the tree weight can be fitted instead of designed; whether `place_ticks` should differ by entity (a pole against a refinery).

**Measured in the real game by E3 (point results of the builder core, docs/EXECUTOR.md section 15; Factorio 2.1.25, ids 94 to 96).**  (1) The walk's end is a point, the character stands within 0.2 tiles of it: a placement planned at the reach (10 with the 0.05 margin) came out 10.08 from the character in the first run, so the mod adds a short adjust walk (at most 1.5 tiles beyond the reach); the plan's each_margin is below what a walk leaves out.  (2) A character cannot walk through a tree's tile centre and a tree's collision box reaches into the next tile: 	ree_tile_cost is a **[designed]** weight that the game contradicts at forest densities of 0.25 planted trees per tile and above; the cell builder plans with the tree tiles blocked first and the weight only when that finds no way (BuilderConfig.tree_walk).  (3) Walk ticks: the game took 1.13 to 1.34 times the planned walk ticks in 40 jobs (the plan charged path / speed x follow_factor; the adjust steps and the character's start off a tile centre are what the plan did not have).  (4) Mining a tree took exactly 66 ticks in all 37 mine steps (E0's figure).  (5) A scripted placement takes no game time; the 30 ticks are the design charge.
