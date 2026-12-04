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
* `validate_plan(plan, *, grid=None, gd=None, job=None, reach_rule=None) -> list of complaints` (empty: fine): the independent check (`factorio_rl/solvers/validate.py`, re-exported from `trips`; rewritten in issue 21,
  section 10).  It takes the world (`WorldGrid`: default the grid the plan was made on), the game data and the job, and derives everything itself: the blocked tiles (and the ones the plan's own mining and capsule throws free, in time order), where each piece
  of work really is (the job's placement points; a tree or rock at the centre of its footprint in the grid; a capsule at its tile's centre; a chest at the centre of its footprint), the reach each may be done from (`GameData` for building, reaching and the capsule; the
  data file's measured "yes" for trees and rocks, less the box slack under `reach_rule` "both"), and checks every builder step: the steps follow each other without gaps and every charge is non-negative; a walk is charged at least its polyline at the fastest speed measured
  and at least its recorded tiles; every step starts where the one before ended (the first where the job starts); the character's collision box (half width from `GameData`) overlaps no blocked tile at any point of any walk and stays inside the grid (so no walking on a bank line, no corner cut between two
  ponds); a walk never ends on a tree tile; each placement, pick-up, chest visit, mining and throw is done from within the derived reach of the derived position, and the work done is the work the job asked for (each placement once, each clearing once, each capsule tile once).
  `Step.reach`, `Step.target` and `Step.via` are not trusted (`via` is checked, `reach` and `target` ignored).  `plan_job` itself runs it on every plan when the environment variable `trips.VALIDATE_ENV` (`FACTORIO_RL_VALIDATE_PLANS`) is set (`tests/conftest.py` sets it for the whole session): a refused plan raises `trips.PlanInvalid`
  and is also recorded in `trips.VALIDATION['failures']`, which fails the session at the end even when a test swallowed the exception.  `pick` uses the character's `reach_distance`, `place` the `build_distance` (both 10 in the vanilla data).
  cliff or rock); every `place`, `pick`, `take`, `give`, `mine` and `throw` is done from within its `Step.reach` of the tile it works on.  It reads only the steps.  `tests/conftest.py` runs it on every job any test plans (an autouse fixture patching the planner).  A `walk`, `place`, `pick`, `take`, `give`, `mine` or `throw` step with no reach (or a walk with no target) is itself a complaint.  `pick` uses the character's `reach_distance`, `place` the `build_distance` (both 10 in the vanilla data).
* **Tile numbers and centres (issue 21, T4).**  `Store.tile`, `Stop.tile` and `JobSpec.home` are TILE NUMBERS (the top-left tile of the chest, furnace or machine); the reach is measured to the centre of its footprint: the tile plus half the footprint of `Store.entity`, `Stop.entity` or `JobSpec.home_entity`
  (`GameData.tile_sizes`; None: one tile, so tile + 0.5).  `JobSpec.start` is a point.  `job_from_route` still stands each piece at the centre of its footprint (`Placement.x, y` are points) but its stop's tile is now the first piece's tile number.  `JobPlan` also carries `gd` and `grid`.
* `replay(steps, gd, params)`: plays any step list through an independent `Inventory` and raises `InventoryError` on overflow or on using what is not held.  The tests, and slice E3, use it as the check.

## 2. The step model (what a job is made of, and each step's time)

A job is played as steps on **one builder timeline**, plus the character's hand-craft queue on a second track that runs beside the builder (hand crafting continues while walking, **[measured]**).  The job's length is the tick the builder
finishes.  Every constant comes from `walk_mine.json` (measured facts with source and conditions, designed step times labelled) or from `GameData`; none is typed in code.  The file's `dump` group is only the dump's figures the measurements were checked against: no code reads it (review 2; `ore_extra_ticks` is the measured 121 ticks per unit minus what `GameData` derives for `measured.ore_probe_resource`).

| step | time in ticks | rests on |
|---|---|---|
| `walk` of `L` tiles of path | `ceil(L / 0.1484375 * follow_factor)` | speed **[measured]** (38/256 tiles per tick straight, from the first tick; the dump says 0.15: 1 % faster); `follow_factor` 1.0 **[designed]**, the upper end of the measured 0.96 to 1.00 for following a pathfinder path |
| path length `L` | grid: the cheapest 8-connected path on the grid (section 5); no grid: `1.15 x` the straight line | the measured pathfinder range is 0.92 to 1.48 times the straight line, forest 1.08 to 1.48; 1.15 is **[designed]** inside it; the weight of a tree tile (1.3) is **[designed]** |
| stopping short | a walk ends at the FIRST point of its path that is within the entity's reach less `reach_margin` (0.05, **[designed]**, data file): 10 tiles for a placement or a chest, 3.0 tree, 3.5 big rock, 4.0 huge rock (under the default `reach_rule` "both" less the box slack of section 10: 3.4 and 3.6, dry tree 2.4), the capsule range for a throw | the probes bracket the reach to the entity centre, yes / no: chest 10.25 / 10.5, ore 2.797 / 3.0, tree 3.0 / 3.2, big rock 3.5 / 4.0, huge rock 4.0 / 5.0 (**[measured]**, stored verbatim); the reach USED is the "yes" (chests: `GameData` 10, below the measured yes), a **[designed]** choice that never under-charges a walk; a rock maps to its class by an explicit table in the data file (`big-sand-rock` is `big-rock`), an unlisted rock raises |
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
(`length - reach`, along the straight line: the builder ends at `reach / ratio` from the target, inside its reach), so no straight-metric duration changed (the simulator's prior is untouched).  The reach is measured to the entity's CENTRE (the E0 probes measured the distance to the centre of one entity per prototype); the game measures to
the nearest point of the collision box (**[measured]** by the probe of 2026-12-04, section 10), and since issue 21 the walk stands where BOTH readings hold (`Params.reach_rule` "both", the default; "centre" is the old rule).  A path found inside the window is accepted only when it costs no more than the cheapest conceivable path through the ring of tiles just outside it (octile(a, p) + octile(p, b), minimised over the ring); otherwise the window doubles.  (The first version grew the window only when it found no path at all, and returned a longer path when the better one left the window: found by review, fixed here.)  Free ground, ore and own belts free ground, ore and own belts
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

## 8. Tests (`tests/test_solvers_trips.py`, 80 pure tests, 40 s; the 28 added by issue 21 are in section 10)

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
grid the centre of the box of the rock's tiles is used (until issue 21 `plan_job` did NOT pass its grid to the clearing, so a multi-tile rock on a route was walked to by one tile's centre, up to a tile off: T1, fixed).  Cliff capsule tiles are walked to by the tile's centre.  `job_from_route(route, gd=gd)` stands each piece at the centre of its footprint (`gd.footprints`; without `gd` one tile, tile + 0.5).

**Not modelled:** the pathfinder's request and snapping time; the character stuck on a big rock and the recovery; steering lag beyond the follow factor; enemies; the position of the character between jobs other than `end_pos`
(since issue 12 it is the first point of the walk within `reach` of the target, never in water; with no grid it is the straight line); items that are not in any store being bought or crafted by the executor (an unlimited store stands for it); the second inventory
(ammo, armour) of the character; ghosts and blueprints; the time of a failed placement and the re-plan.
**Open questions** for slices E3 and M: whether the executor's `ticks` in `logi-job/2` should include the return walk (here it does; one flag, `return_home`); whether the first game runs should record `walk_tiles` per
trip so that the path ratio and the tree weight can be fitted instead of designed; whether `place_ticks` should differ by entity (a pole against a refinery).

## 10. Issue 21: rocks on a route and an independent validator (fourth review, T1 to T10)

Fixed on `fix-trips-rocks`.  Every number below is from `_builds/t4/meas.py` (300 seeded route, refuel and build jobs on 70 x 40 grids with ponds, trees, 1, 2 and 3-tile rocks, rock and cliff walls; the same seeds before and after) unless it says otherwise.

| id | what was wrong | now | before / after |
|---|---|---|---|
| T1 | `_Planner` called `as_clear` without the grid: a multi-tile rock on a route was walked to by one tile's centre | `plan_job` passes its grid (`_Work`, `clearing_steps`); `as_clear` records the rock's tiles | the reviewer's column of 3 x 3 rocks: builder 5.05 from the rock's centre (reach 4.0) before, 3.55 after (reach 3.6); fuzz: 80 of 152 mine steps beyond the measured "yes" to the true centre (32 beyond the measured "no") before, 0 of 174 after |
| T2 | `validate_plan` took its blocked mask, reach, target and position from the plan | rewritten as an independent check (section 1); the eight forged plans of the review are tests that it refuses (`test_forgery_1` to `_8`) | a walk charged 0 or -300 ticks, a `via` elsewhere on the map, a builder parked on the bank line or 0.001 from water, a walk through the shared corner of two ponds, a tree mined with reach 10, a mine target moved 3 tiles: all passed before, all refused now |
| T3 | the autouse fixture covered little (349 validations, 11 on a grid, 0 mine or throw steps on a grid) and could be bypassed | the hook is in `plan_job` (environment variable, set by `conftest.py`), failures are recorded outside any exception; `test_t3_three_hundred_seeded_jobs_on_grids_validate_independently` plans 300 jobs on grids (routes with clearings, capsule steps, refuels, builds) | the three solver test files alone (trips, cells, micro oracles: 162 tests) validate 1 250 plans, 916 of them on a grid with 260 mine and 25 throw steps (the pytest session summary prints these counts; before, over the two files that plan jobs: 349, 11, 0 and 0); a separate run of 1 500 more seeded jobs (3 seeds, `_builds/t4/big.py`) gave 886 mine steps, 74 throw steps, 30 603 walks and 0 complaints |
| T4 | chests, stores, homes and give / take stops were reached by tile numbers | reached to the centre of their footprint (`chest_centre`; `Store.entity`, `Stop.entity`, `JobSpec.home_entity`); see section 1 for the convention | 400 refuel jobs on an open grid: 387 had a visit beyond 10.0 of the chest's centre and 336 beyond the measured "cannot reach" 10.5 (worst 10.66) before; 0 after (worst 9.95). Without a grid the straight metric stops 1.3 tiles inside the reach and never exceeded it |
| T5 | a start on a blocked tile or outside the grid was walked straight | `GridMetric.check_start`: `Unreachable` with the start and the reason (a start exactly on the grid's border is still accepted: the first walk steps in by the half width) | start in water, left of the grid, right of the grid: Unreachable, accepted, accepted before; Unreachable x 3 after |
| T6 | after a rock was mined or a cliff blown, walks still used the uncleared grid | `GridMetric.clear` after every mine and throw step of a plan (`reset` at the end: a metric shared by several jobs is not left cleared) | a wall of water with one rock tile in it: `Unreachable` before, planned (471 ticks) after; with a ford 28 tiles round: 111.07 tiles of walking before, 20.77 after |
| T7 | walks ended on tree tiles | tree tiles are never goal tiles and a walk stops at the first point within reach that is NOT on a tree tile (`GridMetric._first_standable`); the walk may still cross a tree tile at weight 1.3.  **[unverified]**: the E0 probes did not stand a character on a tree; the data says trees block the character (collision box 0.8 x 0.8 around a position that is not tile-aligned, the character's box is 0.4 wide), so the tile is excluded; the probe below settles it | 8 of 139 walk ends on a tree tile in the forest fuzz (15 % trees) before, 0 after (the review: 377 of 2 994) |
| T8 | `Oracle._solve` returned early before resetting `_plan_optimal` and `_note` | the reset is first (`docs/MICRO_ORACLES.md`) | an arena that makes no plan reported the previous arena's non-optimal flag and note |
| T9 | `walk_to` defaulted to `reach=0.0` (always `Unreachable` on a grid); `path_ratio` 0.92 parked 10.87 from a reach-10 target | `reach=None` is `Params.build_reach`; an explicit 0 on a grid is a `ValueError`; the straight metric never walks less than the straight line to the edge of the reach | 10.87 before, 10.0 after (ratios at or above 1 are unchanged) |
| T10 | a chemical plant whose north and south ports are in water was refused although east and west were free | the cell planner tries the machine's other headings where heading 0 fails (`cells.py`, `docs/SOLVER_CELLS.md`); `validate_cell` unchanged, `kind_bill` unchanged | `NoCell('no_site')` before, a plan turned a quarter after |

**The two readings of the reach (the "Suspected" paragraph), settled by a game probe on 2026-12-04.**  The E0 brackets (chest 10.25 / 10.5, ore 2.797 / 3.0, tree 3.0 / 3.2, big rock 3.5 / 4.0, huge rock 4.0 / 5.0) were measured as the distance to the entity centre, from the east, and fit both "to the centre" and "to the nearest point of the collision box".  The rule was not changed on that guess; the planner stands where both hold.

*The probe* (`tests/test_probe_reach_box.py`, marked `factorio`, instance 92 under the game lock; Factorio 2.1.25 headless, seed 1234): one entity of each of the 23 tree and rock prototypes on open ground, the character teleported to 0.3 to 8.0 tiles from its position in steps of 0.05 along eight compass rays, `can_reach_entity` asked each time.  Result: the reach to a tree or rock IS the distance from the character to the nearest point of the collision box, at most `reach_resource_distance` (2.7, from `GameData`).
Along a ray the threshold centre distance is 2.7 + h, h the box's extent in that direction: 184 rays (23 prototypes x 8), the farthest "yes" lies between 0.0007 and 0.048 below 2.7 + h and the nearest "no" between 0.001 and 0.05 above it, i.e. inside the 0.05 step everywhere.  Examples (farthest yes centre distance, east / south / north-east): tree-01 (box 0.4 square) 3.10 / 3.05 / 3.25; dead-dry-hairy-tree (0.6 square) 3.30 / 3.25 / 3.50; dry-tree (box x -0.4..0.4, y -0.8..0.2) 3.10 / 2.85 / 3.50;
big-sand-rock (0.75 square) 3.45 / 3.40 / 3.75; big-rock (x -1..1, y -0.9..1) 3.70 / 3.65 / 4.00; huge-rock (x -1.5..1.5, y -1.1..1.1) 4.20 / 3.75 / 4.50.  The E0 brackets are consistent with this for a 0.4 tree (3.0 yes, 3.2 no), the big rock and the huge rock; the ore (2.797 / 3.0) and the chest (10.25 / 10.5) were not probed again here (**[inferred]** only: 2.7 plus a 0.1 half box would give 2.8 for an ore, the build reach 10 plus a 0.25 half box 10.25 for a chest; the boxes were not read from the dump).  The raw results are in `_builds/t4/probe_reach_box.json` (outside the repository); the summary is in the data file (`measured_box`).

*What the planner does with it.*  The exact rule would let the builder stand at 2.7 + (shortest half side of the box) from the centre of any prototype (tree 3.1, big rock 3.6, huge rock 3.8, big sand rock 3.45, dry tree 2.9).  The planner keeps the conservative rule, which is valid under both readings and needs no new measurement: the E0 "yes" means a box distance of at most yes - a_probed (a_probed the longest half side of the probed entity; the probe came along +x), so a position within
min(yes, yes - a_probed + b_proto) of the centre, b_proto the shortest half side of the prototype's own box, is within it from every side.  Probed entities per class (`reach_probe` in the data file, **[inferred]**: the E0 log kept no prototype name; the brackets fit only these): tree = a tree with the 0.4 box (tree-01), big-rock, huge-rock.
The first version of this rule (review of 60d5441) subtracted the target's own long-short difference and so gave `big-sand-rock` 3.5 where the safe value is 3.25; it is now: tree 3.0 (the 0.6 trees also 3.0, `min` with yes), dry tree 3.0 - 0.4 + 0.2 = 2.8, big rock 3.5 - 1.0 + 0.9 = 3.4, big sand rock 3.5 - 1.0 + 0.75 = 3.25, huge rock 4.0 - 1.5 + 1.1 = 3.6.  Every one of these is also inside the measured rule (centre distance minus b_proto at most 2.7), checked by a test over all 23 prototypes.
`Params.load(gd, reach_rule="centre")` is the old rule.  A rule "box" (stand at 2.7 + b_proto) is not implemented: it would shorten walks by 0.1 to 0.5 per mined entity (**[open question]**: take it when a probe of the placement and chest reach is also in).  The validator computes its bound from `reach_probe` and the boxes in the data file by its own code (`validate._mine_reach`, no `Params`), so a wrong planner formula is caught (`test_a_sand_rock_mined_from_3_4_tiles_is_refused_by_the_validator`).
The collision boxes are the dump's, all 23 of them in the data file (`collision_boxes`), checked against the dump by a test.  In the first fuzz, 119 of 174 mine walks ended at another point under "both" than under "centre" and 116 of 300 jobs had other ticks (mean +3.2, from -18 to +29).

**Validator gaps closed after the review of 60d5441.**  (a) `validate_plan` replays the plan in time order (`trips.replay`, a simulator of the steps; it shares the `Inventory` class and none of the planner's choices): a placement moved before the take of its items, or an overflowing inventory, is refused (`test_forgery_9`).  (b) A `take` must come from a chest that holds the item: a store with a `contents` mapping (counted down over the plan) or a stop's `take` (`test_forgery_10`).
(c) Every clearing of the job must stand on trees (a tree) or rocks (a rock) of the grid and every capsule tile on a cliff (`test_forgery_11`).  (d) The first walk is let out of ground nearer blocked tiles than the character is wide only where the start's own box overlaps blocked ground (`test_the_first_walk_exemption_applies_only_where_the_start_box_overlaps_blocked_ground`).  (e) `exec_builder.py` passed the mod's home POSITION as `JobSpec.home`, a tile number since issue 21, so the planned stand for the home visit could be 0.7 tiles from the real chest: it passes `floor(home)` now (`test_the_return_walk_ends_within_reach_of_the_home_chests_true_centre`).

**Open probe for T7 (the game; the reach part is done above).**  Place a `tree-01` at (0.5, 0.5) and at (0.37, 0.81) on a flat, empty patch and ask `surface.can_place_entity{name = "character", position = (0.5 + dx, 0.5 + dy)}` and `find_non_colliding_position` for dx, dy in -0.7 to 0.7 in steps of 0.05: the set of free points around a tree says whether any point of the tree's tile is standable (the planner assumes none; the dump gives the tree a 0.8 x 0.8 collision box, the character's is 0.4 wide, so a character fits between two trees one tile apart only at the tile's edge).  Part (1) of the earlier version of this probe (the rock reach by direction) was run, see above; the alignment question (entities off the tile grid) is not settled: the probe put the entities at exact positions on open ground, `WorldGrid` stores tiles.

**Next slice, not started: trees as box obstacles.**  The grid walks over trees at weight 1.3 and never stands on them; the real trees are 0.8 x 0.8 boxes at positions that are not tile-aligned (`macro_world` reads them with their true positions), and a character can cut a tree down to pass it.  The slice: (1) trees are box obstacles from the true positions and boxes (`exec_world.read_world` keeps them), (2) crossing a tree costs the mining of it (66 ticks) instead of a weight, (3) the cell planner's clearings and the walk planner agree on which trees stand in the way.  The reviewer's table (60 build jobs on 60 x 60 forest maps, trees walkable at weight 1.3 against trees blocked):
| trees | planned ticks, weight 1.3 / blocked | note |
|---|---|---|
| 5 % | 668.7 / 673.1 | |
| 15 % | 634.5 / 655.9 | |
| 30 % | 663.3 / 804.2 | 60 plans against 58 plans with 2 `Unreachable` when blocked |

**Behaviour changes that the real builder (slice E3) must know.**  (a) `Store.tile`, `Stop.tile`, `home` are tile numbers and the reach is to the footprint centre: a caller that already passes centres will be half a tile off (pass tile numbers, and `entity=` for a footprint larger than one tile); `job_from_route`'s stop tile is the first piece's tile number.  (b) `plan_job` raises
`Unreachable` for a start on blocked ground or outside the grid, and when no non-tree standing tile within reach is reachable.  (c) `walk_to` with no reach is `Params.build_reach`; reach 0 on a grid is a `ValueError`.  (d) `validate_plan` has new optional keyword arguments, reads `plan.gd` and `plan.grid` (recorded by `plan_job`) and no longer trusts or reports "no reach / no target" for a step; complaints are worded differently.  (e) `Params` has three more fields
(`box_half`, `probe_half`, `reach_rule`) and the data file's hash changed.  (f) The reach to a rock is shorter by 0.1 to 0.4 (huge rock 3.6, big rock 3.4, big sand rock 3.25, dry tree 2.8; a few ticks per mined rock).  (g) `JobSpec.home` is a tile number: a caller that has a game position passes its floor (the real builder does since the review).

**StraightMetric durations that changed** (`_builds/t3/durations.py`, seeded; before / after): 26 of 39 straight rows are 2 to 4 ticks shorter (the return walk now ends within reach of the stockpile chest's centre (0.5, 0.5) instead of its corner (0, 0): 374 to 371, 645 to 641, 909 to 905, 1 528 to 1 525 for the furnace cell at 25.5, 43, 60 and 100 tiles; the 4.5 and 12.75 tile rows are unchanged; the router tree at 30
tiles 642 to 638, the router rock at 45 tiles 1 041 to 1 039, which also has the shorter reach); 36 of 40 grid rows changed (mean 971.875 to 971.85 ticks, largest change 22: tree tiles are no longer stood on, the home chest is reached to its centre).  Nothing in the simulator reads these functions.

## Measured in the real game by E3

Point results of the builder core (docs/EXECUTOR.md section 15, Factorio 2.1.25): a character cannot walk through a tree's tile centre, so the cell builder plans with tree tiles blocked first and uses `tree_tile_cost` only when that finds no way (`BuilderConfig.tree_walk`); a walk ends within 0.2 tiles of its end point while `reach_margin` is 0.05 (the mod now asks the game's own reach rule, the nearest point of the collision box, so the natural map needs no adjust walks); a scripted placement takes no game time (the 30 ticks are the design charge, now `BuilderConfig.place_ticks`).
