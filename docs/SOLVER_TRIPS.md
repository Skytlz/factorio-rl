# Trips, inventory, clearing and step durations (slice K of the scripted executor)

Status: built on branch `wave2-slice-K` (interface in the first commit, planner and tests after).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**,
**[unverified]**.  Code: `factorio_rl/solvers/{steps,trips,clearing}.py`, data `factorio_rl/solvers/data/walk_mine.json`, tests `tests/test_solvers_trips.py`.  Pure Python; nothing here runs or
needs the game.  Nothing in `factorio_rl/spec.py`, the simulator, the router files (`grid.py`, `costs.py`, `router.py`, `__init__.py`), `gamedata/model.py` or the arena code changed: this slice adds new files and
this document, and one status line in `docs/SCRIPTED_EXECUTOR.md` section 8.2.

## 1. Interface (what the simulator slice and the executor slices call)

```python
from factorio_rl.solvers.steps import Params, Step, GridMetric, StraightMetric, Infeasible, Unreachable, step_ticks, load_facts
from factorio_rl.solvers.trips import (JobSpec, Stop, Placement, Store, JobPlan, TripPlan, Inventory, plan_job, duration,
                                       estimate_duration, housekeeping_job, job_from_route, replay)
from factorio_rl.solvers.clearing import Clear, clearings_in
```

* `JobSpec(kind, stops, home, start, stores, handcraft, return_home, reorder, stop_order)`: what a job does.  `kind` is one of `build connect remove haul refuel rebuild` (the row classes of the simulator's duration table).
  A `Stop` is a tile with `placements`, `give` (items put into a chest or machine there), `take` (items picked up there), `clearings` (trees and rocks) and `capsule_tiles` (cliff tiles).
  `JobSpec.build(site, placements)` and `JobSpec.from_counts(kind, site, bill)` make the common one-site job; `housekeeping_job(kind, gives, takes=...)` a hauling, refuelling or restocking batch;
  `job_from_route(route)` the job of a `router.Route` (its pieces, clearings and capsule tiles).
* `duration(job, gd, *, params=None, metric=None, codec=None, grid=None) -> int`: the job's length in game ticks.  `plan_job(...)` returns the `JobPlan` behind it: `steps` (each a `Step`: kind, start tick `t0`,
  `ticks`, `track`, where, what it moves), `trips` (`TripPlan`: load, stops, `peak_slots`, `slots`, `t0`, `end`), `ticks`, `end_pos`, and `log_fields()` (the numbers `logi-job/2` records: `ticks`,
  `walk_ticks`, `walk_tiles`, `trips`, `placements`, `removed`, `clearing`, plus `throws`).  `metric` is anything with `walk(a, b) -> tiles`; `grid` builds a `GridMetric`; with neither, walks are
  `Params.path_ratio` times the straight line.  `codec` is a `MacroCodec` (built from the default spec when a job asks for hand crafts and none is given).
* `estimate_duration(gd, kind, bill, distance, *, params=None, clearings=())`: the same from counts and a distance only, which is all the simulator has (section 7).
* Errors: `Infeasible(code)` with `code` `stock` (the stores do not hold the bill; `needs` is the shortfall), `handcraft`, `capacity`; `Unreachable` (no walking path); `ValueError` for a malformed job.
* `replay(steps, gd, params)`: plays any step list through an independent `Inventory` and raises `InventoryError` on overflow or on using what is not held.  The tests, and slice E3, use it as the check.

## 2. The step model (what a job is made of, and each step's time)

A job is played as steps on **one builder timeline**, plus the character's hand-craft queue on a second track that runs beside the builder (hand crafting continues while walking, **[measured]**).  The job's length is the tick the builder
finishes.  Every constant comes from `walk_mine.json` (measured facts with source and conditions, designed step times labelled) or from `GameData`; none is typed in code.

| step | time in ticks | rests on |
|---|---|---|
| `walk` of `L` tiles of path | `ceil(L / 0.1484375 * follow_factor)` | speed **[measured]** (38/256 tiles per tick straight, from the first tick; the dump says 0.15: 1 % faster); `follow_factor` 1.0 **[designed]**, the upper end of the measured 0.96 to 1.00 for following a pathfinder path |
| path length `L` | grid: the cheapest 8-connected path on the grid (section 5); no grid: `1.15 x` the straight line | the measured pathfinder range is 0.92 to 1.48 times the straight line, forest 1.08 to 1.48; 1.15 is **[designed]** inside it; the weight of a tree tile (1.3) is **[designed]** |
| stopping short | a walk ends at the entity's reach: 10 tiles for a placement or a chest, 3.0 tree, 3.5 big rock, 4.0 huge rock, the capsule range for a throw | reach to the entity centre **[measured]** (chests 10, ore 2.8, tree 3.0, big rock 3.5, huge rock 4.0); build and chest reach 10 and the capsule range 10 from `GameData` |
| `mine` a tree or rock | `ceil(mining_time / mining_speed * 60)`: tree 66, big rock 240, huge rock 360 | `GameData` (0.55 s, 2 s, 3 s over 0.5) **[derived]**; the probe measured 66 and 241 (within one tick); `mine_entity` is instant, so these ticks are time the executor charges |
| hand-mining ore (`ore_ticks`, for the E6 slice) | `units x ceil(mining_time / mining_speed * 60)`: 120 per iron ore | **[derived]**, the probe measured 121 per unit |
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
carried (`Infeasible('capacity')`).  A trip's load is chosen against an upper bound of its peak: everything carried at once, plus the yield of every clearing of the trip (wood 4 per tree, 20 stone per big rock, 37 stone and 37 coal
per huge rock: expected amounts of the dump rounded up), plus pick-ups, plus the surplus of hand crafts; for hand crafts the larger of the ingredient stage and the product stage.  The bound is conservative: items leave the
inventory as they are placed.  The plan is then **replayed through an independent `Inventory`** in time order, and each trip's recorded peak is the replay's, never above the slots (a test).  A bill of 20 000 iron plates is three trips
(8 000, 8 000, 4 000: 80 stacks of 100); 8 001 is two; 4 100 stone furnaces (stack 50) are two trips of 80 and 2 slots (planned in 41 ms; the test uses a 10-slot inventory for speed).

**Hand crafting on the way.**  `JobSpec.handcraft = {item: count}` crafts the first `count` units of the item by hand instead of taking them.  The crafts are queued as the character leaves the stores, in one queue entry per item and trip, and
the ingredients are carried: iron plates for belts, not belts.  `MacroCodec.hand_plan` does the arithmetic against what the stores hold (a gear in the chest is used, not crafted; a leaf item with no hand recipe comes from the
stores or the job is `Infeasible('stock')` with the shortfall for the whole bill).  The builder waits (`wait` step) when it reaches a placement before the craft is done; a long walk hides the whole craft.

## 4. Clearing and capsules (`clearing.py`)

`clearings_in(grid, tiles, gd, params)` lists the trees and rocks standing on tiles (a multi-tile rock once, by the grid's entity id); `as_clear` also accepts a `router.Clearing`.  `clearing_steps` mines them nearest first: walk to within
the measured reach of each, mine (its ticks), the yield goes into the inventory.  `capsule_steps` throws one capsule per cliff tile, standing within the capsule's range.  The capsules are items of the bill: a job with capsule tiles
and a store without them is `Infeasible('stock')`; `job_from_route` carries `Route.capsules`, so the router's own cost switch (detour with no capsules in stock, crossing with them) shows up as two jobs with their own durations.
Nothing respawns (**[measured]**), so cleared ground stays clear.
## 5. Distances without the router (`steps.py`)

`StraightMetric(ratio)` is the straight line times a ratio.  `GridMetric(grid, params)` is an 8-connected A* of its own over a window around the two points (the window grows on failure), with a cache; free ground, ore and own belts
are walkable, trees cost 1.3 per tile (the character slides round trees), and water, cliffs, rocks (they stop the character, **[measured]**), foreign and enemy structures, unexplored ground, own pipes, poles and machines
are blocked; no corner cutting; the start and goal tiles are always allowed.  It does not call `find_route`: the router's per-call cost is proportional to the whole grid (11 ms on 256 x 256 and 35 to 55 ms on 512 x 512 even for a
short route).  Cost, one run on the shared Windows PC, maps with 15 % trees and 3 % water scattered, 10 random pairs each (a test also checks the path length against an independent Dijkstra on 144 random pairs):

| grid | building the cost array | a 5-tile walk | a 100-tile walk (median, max) | `plan_job` of 30 belts 100 tiles away, 25 to 30 searches |
|---|---|---|---|---|
| 256 x 256 | 0.9 ms | 0.1 ms | 3.1 ms, 4.5 ms | 13 ms |
| 512 x 512 | 3.4 ms | 0.1 ms | 3.0 ms, 4.3 ms | 13 ms |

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
`SCRIPTED_EXECUTOR.md` open question 2).  The call is pure and deterministic, so the prior is reproducible; no constant is typed in the caller.  Cost: 0.13 ms per one-site job (mean of 200 calls, shared PC); the 28 tests, including a
20 000-plate haul and a 501-furnace bill, run in 2 s.

## 8. Tests (`tests/test_solvers_trips.py`, 28 pure tests, 2 s)

Each expected number is worked by hand in the test from the dump's figures.  Built to fail without the behaviour: a bill that exceeds one inventory (two trips, loads 500 and 1 on a 10-slot inventory; 8 000 and 8 001 plates on
80 slots, 20 000 plates in three trips), the stack boundary (the 501st furnace, the 8 001st plate), a site across water (the grid walk equals an independent Dijkstra on 144 random pairs and the hand-worked 54.63 tiles round a
wall; a sealed wall raises `Unreachable`), trees and a two-tile rock on the site (one mine step per entity, 66 and 240 ticks, the yield takes slots and goes home), a cliff crossing with and without capsules in stock (the router's detour and
its crossing, built through `job_from_route`; `Infeasible('stock')` with the shortfall; 90 ticks per throw), hand crafting on the way (the craft runs beside the walk: 302 ticks for 10 belts, exact waiting time, a far site hides it,
the chest's gears are used, a shortage reports the whole bill), a job with nothing to carry (no take step), removal, a housekeeping batch nearest first within 80 slots, determinism, monotone in distance and in the bill, and the
parameters.  Ten mutations of the code were run against the tests (no trip splitting, no wait for crafts, no reach, mining speed ignored, free yields, no stock check, walkable water, a floor instead of a ceiling on stacks, craft ready
time ignored, the throw settling dropped): every one fails a test.  Nothing in a test reads a number back from the module under test.

## 9. Measured here, designed here, open

**Nearest first against the best order** (200 random cases of 3 to 7 stops, 5 to 100 tiles out and 60 either side, a closed tour from the stockpile, straight lines, brute force over every order): mean gap 5.1 %,
median 2.1 %, 90th percentile 15.2 %, worst 31.4 %, nearest-first is the best order in 43 % of cases.  Through the planner's own ticks (60 cases of 3 to 5 stops, 50 coal each): mean 2.4 %, worst 13.2 %, optimal in 23 %.
Reported, not asserted.

**Designed (nobody measured it):** `place_ticks` 30 and `transfer_ticks` 30; the capsule settling time 60; the straight-line path ratio 1.15 and the tree weight 1.3 of the grid walk; the follow factor 1.0; `return_home`;
rocks that are not `big-rock` or `huge-rock` take the reach of the nearer measured class (a name containing `huge` takes 4.0, any other 3.5); stops are ordered with straight lines; a trip's load is bounded by "everything at once".
**Not modelled:** the pathfinder's request and snapping time; the character stuck on a big rock and the recovery; steering lag beyond the follow factor; enemies; the position of the character between jobs other than `end_pos`
(a path in the plan walks to the reach point along the straight line, which is right only for open ground); items that are not in any store being bought or crafted by the executor (an unlimited store stands for it); the second inventory
(ammo, armour) of the character; ghosts and blueprints; the time of a failed placement and the re-plan.
**Open questions** for slices E3 and M: whether the executor's `ticks` in `logi-job/2` should include the return walk (here it does; one flag, `return_home`); whether the first game runs should record `walk_tiles` per
trip so that the path ratio and the tree weight can be fitted instead of designed; whether `place_ticks` should differ by entity (a pole against a refinery).