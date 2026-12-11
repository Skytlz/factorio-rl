# The CONNECT solver (slice R of the scripted executor)

Status: built on branch `wave2-slice-R` (wave 2; interface in the first commit, solver, validator and tests after).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**,
**[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/connect.py`, data `factorio_rl/solvers/data/connect.json`, tests `tests/test_solvers_connect.py`.  Pure Python on
`WorldGrid`; nothing here reads, starts or needs the game.  Nothing in `spec.py`, the simulator, the arena code, `solvers/{grid,costs,router,cells,layout,steps,trips,clearing}.py`,
`solvers/__init__.py` or `gamedata/model.py` changed (the new module imports them).

## 1. Interface

```python
from factorio_rl.solvers.connect import (ConnectKit, ConnectWorld, ConnectPlan, ConnectMasks, SlotRef, Removal, Link, NoConnect,
                                         plan_connect, plan_join, validate_connect, apply_connect, connect_masks)

kit   = ConnectKit.load()                                # cell kit + belt flow; ConnectKit.from_raw(raw) with the belt's "speed" in the dump
world = ConnectWorld.from_layout(layout, kit)            # grid with the cells stamped, their CellPlans, the runs built so far (none), power_sources=None
plan  = plan_connect(world, "iron-plate", stock=stock)   # ConnectPlan, or NoConnect (a NoRoute: one except serves router, cells and this)
errs  = validate_connect(world, plan, stock=stock)       # independent check, [] means valid
world = apply_connect(world, plan)                       # the world the next CONNECT sees
m     = connect_masks(world, spec.connect_items)         # m.ok [C] bool -> raw.connect_ok, m.need [C] float -> raw.connect_need; m.plans, m.codes
plan  = plan_join(world, src_slot, run_index)            # a producer's run joined onto ONE named run; another item raises NoConnect("mixed_items")
```

`ConnectWorld(kit, grid, cells, links=(), power_sources=None)`: `cells` are the placed `CellPlan`s (`SlotRef.cell` indexes them, `SlotRef.slot` indexes `plan.slots`), `links` the belt runs built
so far, `power_sources` the tiles of the powered poles (None: every own pole of the grid is powered, as in `plan_cell`).  `ConnectKit` holds the cell kit and the belt: its throughput is the belt
prototype's `speed` (tiles per tick, read from the dump) x 60 x the lane density of `connect.json` x 1 lane (`lanes` must be 1: `ConnectKit(lanes=2)` raises, see section 11).

**`ConnectPlan`**: `kind` (`run`, `merge`, `power`), `mover` (the entity of the mover), `item`, `src` and `dst` (`SlotRef`; power: `dst = SlotRef(cell, -1)`), `routes` (the router's `Route`s),
`pieces` (building order; `placements()` is the arena encoding), `removed` (`Removal`s), `bill` (item -> count: belts, undergrounds, cliff explosives, poles), `returned` (what the removals give back),
`mover_count` (pieces of the mover entity: **this is `connect_need`**; undergrounds are in `bill` under their own name), `joins` and `merge_tile` and `end_heading` (a merge), `clearings`, `capsules`,
`builder_seconds`, `cost`, and the numbers `capacity`, `carried`, `fraction`, `fed_after`.  Order of execution: `removed` first, then `pieces`.  `trips.job_from_route(plan.routes[0])` gives the job
for the duration model (tested).

## 2. What a connection is

**A solid item** is a belt run from a producer cell's output slot to a consumer cell's input (or fuel) slot, or from the producer's slot onto an existing run of the same item (a merge).  A slot is
the end of one inserter line (`PortSlot`): `tile` is the far tile (a depot chest's tile, or empty for a belt-mode cell or a drill's drop), `inserter` the inserter's tile (None for a drill).

**The port conversion** (cells planned in depot mode, which is what R3 builds): the cell's own inserters stay where they are and nothing new is added for them.  What changes at each end is the
far tile.  Removed: the depot chest standing on it (`Removal`: entity, tile, cell, slot, role `source` or `sink`; a **REMOVE-like step that the executor performs first**, the chest and what is in it
go to the builder's inventory, listed in `returned`).  Added: the belt run, whose first piece stands on the producer's far tile and whose last piece on the consumer's far tile.  So the loading
inserter picks up from the producer machine and now drops onto the first belt tile; the unloading inserter picks up from the last belt tile and drops into the consumer.  A drill has no inserter:
it drops straight onto the first belt tile.  A belt-mode cell has no chest to remove; its empty far tile just receives the belt.  (The brief asks the solver to "place the inserters that load and
unload the belt": the cell slice already placed them, one per slot, so the plan has no inserter to add.  If a cell were built with a different far tile, `Removal` and the validator's inserter check
would fail and the plan would be refused.)  A merge removes only the producer's chest: the run it joins already has its sink.

**Power** is one or more pole lines from the powered network to one cell that has an electric entity no powered pole supplies (`find_pole_line`, greedy, farthest uncovered entity first, as
`cells._power`); `bill = {pole: n}`, `mover_count = n`, nothing is removed.

## 3. Decisions **[designed]** (the project manager's rulings and what follows from them)

* One item per belt, no lane logic, no splitters, no balancing: a belt that would need to carry two items is refused.  A slot that serves several items (the cell slice's `mix=True` shares an
  inserter and a chest between low-rate items, so a lab's four packs are one slot) is refused with `mixed_slot`; plan such a cell with `mix=False` to connect it (see the `mixed_slot` bullet below).
* The solver picks the producer slot, the consumer slot and the sink by **route cost** (the router's own price, clearings included), ties by (producer cell, producer slot, run before merge,
  consumer cell, consumer slot, sink tile, heading).  Candidates are searched in order of the router's lower bound (per-tile heuristic x Manhattan distance) and the search stops when no later one can
  win, at most 80 route searches per call.  Pairs inside one cell are not made.
* A consumer slot that is already fully fed (the flows of the runs into it reach its planned rate) is refused with `fed`.  A partly fed consumer can be joined by another producer's run (a merge).
* Every search is given `banned` = the far tile of every other port, so a belt never passes where a different inserter would load or unload it; every search passes `end_heading` (towards the
  unloading inserter for a run, into the belt joined for a merge).
* `carried` = the producer slot's planned rate capped by the belt capacity (`capacity` = belt speed x 60 x the measured lane density, ONE lane); `fraction` = what the run adds over the consumer's
  remaining need (at most 1); a merge adds only what the belt still has room for **and at most what the consumer still needs** (`carried` is capped at the consumer slot's remaining need, so a merge
  never reports more than the consumer can use).  The plan never reports more than it carries.  **`lanes=2` is forbidden** (`ValueError`) until lanes are modelled: the reviewer's probe showed an
  inserter-loaded belt and a side-load from the far side put both items on the SAME lane (Factorio 2.1.25, one run), so the one-lane count is right and a two-lane count would over-promise.
* **`mixed_slot`.**  With the cell slice's default `mix=True`, 24 of the 111 plannable kinds (the lab and all the science-pack assemblers among them) cannot be connected, because one of their slots serves
  several items; on realistic layouts about 4.3 of the 46 targets are connectable per world (reviewer's figure).  The remedy, ruled by the project manager **[designed]**: under `logistics="belts"` the cells are
  planned with `mix=False` (and that variant's bill uses `mix=False`), which costs on average 1.54 more inserters and chests per affected kind.  `cells.py`'s default is not changed.  A test plans a lab with
  `mix=False` and connects each of its packs.* The choice of what to connect is a **scripted decider**.  Its virtual-scope class is **`port_selection`** (`trace.DECIDER_CLASSES`; its comment is "the nearest-port rule picks the source port and the
  starved machine"); the pole runs fall under the existing `pole_lattice_wiring` decider.  A learned connector may replace it later; whether a scripted CONNECT may be permanent is open question 6 of
  `docs/SCRIPTED_EXECUTOR.md` and is not presumed here.  The belts and inserters themselves are real, so no physics class is declared by this solver.
* Search shortcuts **[designed]**, all of which only skip searches that the router would answer `no_path` (second review, bug 4: two of them did not, and are gone): two ends in different parts of a conservative
  connectivity map (ground a belt may stand on, ports banned, parts joined across any straight gap up to the underground reach) are skipped; a producer whose own port is blocked is skipped.  Gone: the
  "fails against two different partners, so shut in" rule (the failures came from the partners: two pocketed producers shut a consumer that a third could reach) and `_open_side` (a source with no free neighbour
  still leaves under a neighbour by an underground entry; a SINK with no free neighbour is `no_path` inside `find_route` now, because a belt enters its sink from a neighbour).  Failing searches are cheap
  through the router's own pre-check and node budget (`docs/SOLVER_ROUTER.md` section 2).  So "nearest" is exact among the producers that can reach the consumer, up to `_MAX_ROUTES` searches.

## 4. The masks

`connect_masks(world, targets)` plans every target from the current world; `ok[t]` is True exactly when a plan exists and `need[t]` is its `mover_count` (0 otherwise); the plans are kept in
`m.plans` (the chosen target is not planned twice) and the refusal code of every other target in `m.codes`.  For the codec's mask the stock is not passed (route existence); pass `stock=` to get the
codec's `connect_feasible` question answered here too.  Fluid targets are refused (`unsupported`) until slice Q's solver is passed as `fluid_solver(world, target, stock) -> ConnectPlan`, which is the
call this module will make: `plan_connect` calls it for a fluid target and nothing else.

Cost: section 7.

## 5. What is refused, and why

| code | when |
|---|---|
| `unsupported` | a fluid target with no `fluid_solver` (pipes are slice Q's: `solvers/fluids.py` has merged with its own `FluidPlan`, not yet adapted to cell ports), a name the data does not know |
| `no_target` | no placed cell consumes the item (power: no cell) |
| `fed` | every consumer slot of the item is fully fed or its belt is at capacity (power: every cell is powered) |
| `no_source` | no free producer slot makes it (each already feeds a run, or none exists); power: no powered pole |
| `mixed_slot` | the only slots for the item serve several items (`mix=True` cells; plan with `mix=False`, section 3) |
| `mixed_items` | `plan_join` onto a run of another item |
| `no_path`, `blocked_endpoint`, `conflict` | the router's: water wider than the underground reach, a port shut in, a pole line over water wider than the wire |
| `stock` | a run exists with more pieces than held; `needs` is item -> count (the whole run, so the executor crafts the difference) |

## 6. The validator

`validate_connect` shares nothing with the planner but the data types (slice H3: it used the planner's `_is_electric`, `ConnectWorld.fed`, `_Index.tile_item` and `ConnectKit.inserter_vectors`; it now has its own, `_v_electric`, `_v_fed`, `_v_tile_items`, `_v_vectors`, `_v_slot`, `_v_cap`, and a test that breaks the planner's versions and still validates).  It turns inserter vectors with its own matrices (the cell slice's review found a shared rotation let a bug through), reads the
cells' entities itself, covers poles by tile arithmetic and chases the wire chain on its own.  The run is checked by the router's `validate_route` (independent of `find_route`).  It checks: the
source and destination slots (single item, kinds, not already used), first and last tile, the chests removed (exactly the depot chests at the ports), the loading inserter drops onto the first tile and
picks from the producer, the unloading inserter picks from the last tile and drops into the consumer (a drill's drop tile from the prototype vector), no tile carries two items, no belt feeds a belt of
another item (an underground entry passes under what is in front of it), a merge joins the same item, head-on is refused, the bill, `mover_count`, `returned`, the stock and the throughput numbers; for
power the wire chain, the supply of every electric entity and the bill.  The inserter vectors come from `ConnectKit.inserter_vectors`, which reads cells.py's `CellProtos`; when slice H2 moves the
fields into `GameData` the switch is that one method.
## 7. Results (every number names what it was measured on)

Router budget (slice H4, issue 11): one `plan_connect` shares ONE router work budget over its (at most `_MAX_ROUTES` = 80) route searches, and **no candidate can starve another of its guaranteed share** (tenth review 10-R1: a search spends at most the units it was given; nothing is billed to the list on top, see the end of this paragraph).  The first pass goes through the candidates in order of their lower bound
and gives each search about a quarter of the budget that is left, but never less than its **guaranteed share** `budget / (2 x candidates)` (at least `_SLICE0` = 250 units; the guarantee of every candidate still to come is set aside before the quarter is taken; the rule is `router.fair_first_share`, shared with the fluid planners).  **The last candidate takes what the waiting ones cannot use** (fourth review R2): a search that is cut starts again from nothing, so a lone candidate, or the last of several, gets everything that is left minus twice the last share of each waiting candidate (the least a second search of it would need to be worth running), not a quarter or a half; a plan whose only candidate needs 60 % of the budget is therefore found at 50 000 units (it was `search_cap` at 50 000 and 60 000, ok at 1 000 000, because the first search got half and was cut).  A candidate that has a run is not counted as waiting.  Later rounds: later rounds (`router.fair_later_set`) run every waiting candidate whose last share is at most half of an equal share of what is left (the rule of the code before the fourth review; a candidate with no run at all in front of one that needs 305 045 units no longer starves it; the rule is not free of loss: in 1 call of 60 000 the old code solves a needy candidate behind one that never finds a run that these rounds starve, the cause being the first-pass shares), else the most that can each get twice their last share, else the first that can get more than it had, alone, with everything that is left; nobody runs only when every waiting candidate had at least as much as is left (fifth review R3: in a simulation of 20 000 calls with hidden needs the budget stayed unspent while a waiting candidate had had less than was left in 5 137 calls with the old rounds, 0 with these, and a candidate the old rounds solved was starved in 0 to 1 of 20 000, against 2 500 to 2 700 that these solve and the old do not).  No candidate can starve another of its share, so no number of hard candidates (producers behind a long wall) can starve an easy one whose search needs no more than its share (tested with 5, 12 and 20 hard producers at the 50 000-unit mask budget); a search that finds its run
is not run again, so a plan with an easy first candidate costs what it did before.  Only the searches that ran out of their share wait for later rounds (see above; a search starts again from its start: the search state is not
kept; resuming it was not needed once the first pass is not sliced).  The first version of this slice sliced every search at 2 000 units and doubled; on the 100-decision world that made execution-time planning slower (38.9 s CPU and a slowest plan of 6.1 s, against 16.0 s
and 3.2 s on the code before the slice), see the table in docs/SOLVER_ROUTER.md section 3 for the figures of the quarter rule.  **`ConnectPlan.proven`:** False when a candidate whose lower bound is at or below the plan's cost was cut by the budget, left unsearched, or skipped past `_MAX_ROUTES` (fourth review R7: the candidates skipped past the limit are now reported as one `search_cap` refusal, so a target whose every searched candidate had no run but whose later candidates were never tried is `search_cap`, not `no_path`): the plan is the best FOUND, a cheaper one may exist.  **Two budgets.**  `connect_masks`
gives every target `MASK_BUDGET` = 50 000 router work units, so one call is bounded by 46 x (50 000 + 1) units of search (the +1 is the router's own unit; tenth review 10-R1: the version of the seventh review billed a connectivity flood fill of W x H / 20 units to the list for EVERY search, so on 512 x 512 five hard producers ahead of an easy one used 54 948 of the 50 000 units in 3 searches and the target read `search_cap`, where the code before it planned it; now the plan labels the ground ONCE, `_components`, which also refuses a pair in separate parts before any search, and its searches run with `find_route(gate=labels)` (`_Labels`: no flood fill per search; the labelling with the call's stock, `_components(world, cliffs, hops)`, cached in `world.index.cache` keyed by `(cliffs, hops)` (at most 4 arrays per world, 4.2 MB each on 1024 x 1024, 16.8 MB for the four, 0.6 to 2.6 s each, not billed; stale only if the grid of a world is mutated in place, which no code does), skips a search that would have to exhaust the reachable ground, so a target that needs undergrounds or explosives the stock lacks reads `stock` from 2 100 units on, as 0d8dd60 reads it from 12 500 on 64 x 64, from 50 000 on 256 x 256 and between 50 000 and 75 000 on 512 x 512 (0d8dd60 with the test's own layout: a 3-wide water wall and a 4-wide cliff wall between a furnace and a gear cell, no undergrounds; the owner's 400 000 and our 100 000 are each the first point of a budget grid above the threshold, not a different layout; c63f29e and e74ec1b were not measured again); `test_a_target_that_needs_undergrounds_or_explosives_the_stock_lacks_reads_stock_at_every_budget`), so the table of the tenth review, 512 x 512 with 5, 384 x 384 with 5, 1024 x 1024 with 2 and 256 x 256 with 20 hard producers, is planned again; the labelling itself, one flood fill of the grid per plan, 0.6 s on 512 x 512 and 2.6 s on 1024 x 1024 on a loaded machine, is not billed, as before the seventh review: `test_hard_producers_on_a_big_grid_do_not_starve_the_easy_one_and_the_searches_spend_at_most_the_budget` pins the bound); `plan_connect(world, target)` (the chosen action, and the cells and fluids callers through the router default) uses the router's
1 000 000 units (`SEARCH_BUDGET`).  **Codes.**  A target whose candidates were not all decided when the budget ended is `search_cap` (`ok` False, `codes[target] == "search_cap"`: no verdict, conservative, the policy cannot choose
what only a longer search finds); `no_path` is reported only when every candidate has a proof.  The error of a target with several refusals is picked in a fixed order with `search_cap` first, so a budget cut is never hidden behind a `no_path` of another candidate.
**Mask ok implies execution ok, by construction.**  `connect_masks` keeps the plan of every ok target in `m.plans`; `world_key(world)` (a hash of the grid layers, the cells, the runs, the power sources and the kit's belt and pole) and the stock key tell whether the world and stock are
still the ones the masks were made from, `ConnectMasks.plan_for(world, target, stock)` returns the plan then, and `plan_connect(world, target, masks=m)` returns it instead of searching again.  **The executor should pass `masks=`**: the target the
mask called ok is then built from the very plan that made it ok when that plan is `proven`; an UNPROVEN mask plan (the 50 000-unit budget left a cheaper candidate unsearched) is re-planned with the default budget and the new plan replaces the mask plan only if it is cheaper AND needs no more of every item of its bill and no more mover pieces than the mask plan (fifth review R2: the codec checks and bills `connect_need`, the mask's number, so what is built must never need more than the mask reported, at a price: 11 cheaper re-plans were rejected in 337 mask-ok targets, the kept plan 2.9 % to 20.9 % dearer; at small mask budgets the cheaper re-plan needed 16 belts where the mask said 7 with 2 undergrounds, 8 of 184 ok targets), otherwise the mask plan stays; the mask plan also stays if the new search finds none or a dearer one; with a changed world or stock the plan is searched afresh (the answer then holds by the monotonicity of the budget, as before).  Tests: `test_mask_time_budget_is_small_and_a_mask_ok_target_also_plans_at_execution_time`
(100 decisions), and in slice H4 a wall world where a hard candidate does not starve an easy one, the `search_cap` code of a cut target, and the reuse of a mask plan (each fails on the old code).  Fourth review (R2, R4, R7), 4 more tests, each fails on the old code: a lone candidate gets the whole budget, the share rules `fair_first_share` and `fair_later_set`, an unproven mask plan is re-planned at execution and the cheaper plan used, and candidates skipped past `_MAX_ROUTES` read as `search_cap`.

Tests: `tests/test_solvers_connect.py`, 32 pure tests (23, plus 4 of slice H3, 2 of its round 2 and 3 of slice H4 (the wall world also checks `proven`), the mask budget: two pocketed producers do not shut a consumer, a source shut in on all sides leaves by an underground, a sink with no free neighbour is `no_path`, the review's grid) (they need the local game data cache and skip without it; the cells are planned on the real dump, the grids are synthetic).  Each fails without the
behaviour it tests; mutations of the code were run (chests not removed, `end_heading` not passed, a fully fed consumer still joined) and each fails a test; the validator's own checks were then mutated one at a time (the
loading-drop check, the unloading-pickup check, the last-belt-faces-the-unloading-inserter check with the heading taken from the plan instead of derived) and each fails the validator attack test, which
uses long-handed inserters (a drop or pickup two tiles away that still touches the machine) and a last belt turned away with the plan's `end_heading` changed to match.  The validator derives the end heading
itself (towards the unloading inserter for a run, into the belt joined for a merge) and hands that to `validate_route`; it never trusts `plan.end_heading`.  Cases: two cells joined by a belt
with both inserters (pickup and drop tiles recomputed by hand from the raw vectors, the chests removed and returned, the throughput worked from the recipe), a consumer across three tiles of water (a pair of
undergrounds, 4 to 5 tiles apart), the same with no undergrounds in stock (the detour, longer than the hop), water wider than the reach (`no_path`), a stock shortage (`stock` with `needs` {underground: 2}), a
second producer merging into an existing run with `end_heading` passed on every search (spy on the router), a belt of another item never joined and a forged join refused, an already fed consumer refused, power
to a cell 30 tiles from the only pole (the chain within wire reach, a supply area over the machine, the pole count bracketed by hand), power across water within and beyond the wire reach, `no_source`, `fed`,
`mixed_slot`, fluids refused and the hook called, a drill as the source and coal to a fuel slot, the nearest producer by route cost (the Manhattan-nearest one stands behind water), determinism, the trips
duration, the validator attacked with hand-broken plans (nine kinds), `connect_ok` and `connect_need` against planning every one of the 46 `connect_items` of `MacroSpec(logistics="belts")` on a world of 12
cells (ok exactly when a plan exists, need equal to the plan's mover count and to the belt pieces counted by hand), and a **CellLayout of 50 mixed cells then 100 random CONNECT decisions on a 150 x 110
map with 400 trees, three ponds and two poles (seed 5): 30 plans accepted (runs, merges and power lines), every one valid, no two runs ever on one tile, no belt feeding a belt of another item**.

**Cost per decision** (one run on a shared Windows PC with 16 logical processors at about 75 % load from other jobs, CPython; numbers are for scale): `connect_masks` over the 46 targets on a world of
50 cells on 150 x 110 (4 seeds, 6 rounds each, 24 calls): mean 0.144 s, median 0.117 s, max 0.418 s; a single `plan_connect` is typically 2 to 60 ms.  The slow cases are searches that fail: the router
explores the whole grid before it says no (0.8 s for a sink in a pocket on this map, 5 to 7 s under load when it reports a run standing on one tile twice, section 9); the shortcuts of section 3 remove the
cheap ones.  Before them, the 100-decision test took 189 s on the same loaded PC; now 16 s.  **Slice H3** (second review, CPU seconds, a PC shared with other jobs; the same 100-decision test, same seed):
  the 100 decisions on 50 cells: 18.6 s before, 12.1 s after (28 plans accepted instead of 27: the old shortcuts refused one that exists); `connect_masks` over the 46 targets of that world, fresh: 0.23 s before, 0.50 s after (the shortcuts are gone, the failing searches are cheaper); one search for a goal walled off by water on 256 x 256: 5.0 s before, 0.6 s after (pre-check); a sink with no free neighbour on 256 x 256: 5.1 s before, 0.0 s after; the router alone, 5 runs on 128 x 128 / 256 x 256 maps with trees and water, unit prices and two pairs in stock: 8.9 / 31.2 s before, 3.8 / 10.7 s after; real prices 0.09 / 0.19 s before, 0.11 / 0.22 s after.

## 8. Not covered

Splitters, lane logic and balancing; a belt of two items (a lab's packs on one belt, a mixed chest's items); fluids (the call is defined; slice Q's `FluidPlan` still has to be adapted to the ports of placed cells); a producer that feeds two consumers
(one slot, one belt: a branch needs a splitter); a consumer that takes from a belt passing by (it would need no run, only the inserter); several producers into one consumer beyond what one belt run carries
(the merge counts `capacity`); belts on cliffs only with explosives in the stock (the router's switch); big poles and substations (the router refuses them); the generation behind the poles (`power` assumes
the network can carry the cell); removing a connection; the choice among targets (the strategist's).

## 9. Findings for other slices

* **Router (slice H).  Both items below are fixed in slice H3** (the workaround that turned such a `stock` into `no_path` is gone, the router no longer raises it; the early exit for ends in separate parts is the router's `_same_part`); kept as the record.  (1) `find_route` could raise `stock` with the message "the stock holds inf undergrounds" when the stock is unlimited: its
  first search fails in path-checking mode and its unlimited search then returns a run that stands on one tile twice.  This slice keeps a workaround (`connect.py` turns such an error into `no_path`: `needs`
  non-empty and the stock listing no limit on those items) and the cost of those searches (5 to 7 s under load) is cut by treating the ends as shut in.  (2) Every failing search explores the whole grid
  before it says no (0.8 s for a sink in a pocket on the 150 x 110 map of the repro); an early exit for ends in separate parts of the ground would help every caller.  Repro for both: `scenery_world(kit, 5)`
  of `tests/test_solvers_connect.py`, calling `find_route` directly for the ends of `plan_connect(world, "iron-plate")` and `"copper-cable"` after the first 45 and 63 decisions of the 100-decision test.
* **Cells (slice J):** far tiles of neighbouring slots sit next to each other (the gear assembler's three input slots on one row) and a port can be shut in by neighbours' ports and inserters; the
  solver refuses such an end, so a layout that leaves one side of each port open (the corridor strip) matters for CONNECT.  `mix=True` makes a lab's packs one slot that cannot take a belt (section 3).
* **Slice H2** moves the inserter vectors into `GameData` (`CellProtos` keeps the same keys) and adds a belt speed field.  Switching `ConnectKit.inserter_vectors` and the belt speed read to `GameData` is a
  later one-line change each; it is **not done here**.
* **Simulator (slice M):** see section 10.
## 10. For the simulator's CONNECT distance model

The simulator has no map.  `connect_need[t]` (belts for a solid, poles for power) on 4 random worlds of 50 mixed cells each (seeds 1 to 4 of `scenery_world`: 150 x 110, 400 trees, three ponds, two
poles, the layout of `CellLayout`, kinds drawn from 11 solid kinds, cells planned with `power="free"` so power can be asked; 6 rounds per world, 3 random plans applied between rounds; 24 mask calls,
101 accepted solid targets, 24 power targets):

| target | n | mean belts | min | max |
|---|---|---|---|---|
| iron-plate | 22 | 7.6 | 1 | 17 |
| copper-cable | 24 | 8.7 | 2 | 27 |
| iron-gear-wheel | 24 | 12.0 | 5 | 35 |
| copper-plate | 11 | 21.5 | 9 | 65 |
| electronic-circuit | 20 | 23.4 | 6 | 65 |
| all solids | 101 | 13.5 (median 10, p10 4, p90 24) | 1 | 65 |
| power | 24 | 1.46 poles (median 1) | 1 | 3 |

Targets with no producer or no consumer are not `ok` (about 5 of 46 are `ok` per decision, 4 to 6; the reviewer's recount with the default `mix=True` gives 4.3 of 46).  These are distances inside one dense layout
(rows of cells packed by `CellLayout`, the nearest feasible pair), not the long distances of a real map (a second iron patch 150 to 200 tiles away: `docs/MAP_SURVEY.md`); a simulator model should add the
distance between the cells' districts and treat these numbers as the local part.  The reviewer recomputed the figures on more worlds:

| cells planned with | belt need mean | median | p90 | max |
|---|---|---|---|---|
| `mix=True` (default) | 19.2 | 13 | 39 | 136 |
| `mix=False` (the belts variant) | 22.7 | 14 | 53 | (not given) |

Power: poles mean 1.92.  Fit the belts as a heavy-tailed positive count and power as a small count; a cell far from the network needs about `distance / 7.5` poles (the small pole's wire reach from the
dump), which the pole test shows for 30 tiles (4 poles).  **The simulator stub's median (26.7 tiles) is about twice these medians, and its `connect_ok` is far more permissive** (this solver refuses
unreachable, fed, mixed and sourceless targets); and compact layouts do not represent the 150 to 200 tile base-to-patch distances, so the local figures above are a floor, not the whole distance.  The simulator should
also know that a connection removes the depot chest (the courier's route loses that stop) and that a run carries at most one lane of the belt (`capacity` 7.5 items/s), each slot at most what its inserters carry.
## 11. Probes: the reviewer's point results and what is still open

The reviewer ran four point probes (Factorio 2.1.25, one run each).  They are **[measured]** as single results, not as rates:

1. An inserter drops onto a belt tile: works.
2. An inserter picks from a belt dead end (the last tile): works.
3. An inserter picks from an underground exit: works.
4. Removing a chest under a working inserter is harmless.

A fifth probe, the lane probe: an inserter-loaded belt and a side-load from the far side put both items on the **same lane**.  So the solver counts ONE lane, and **`lanes=2` is forbidden** (`ConnectKit`
raises) until lanes are modelled: a two-lane count would promise capacity the game does not deliver.

Still open **[unverified]**:

1. An inserter dropping onto an underground ENTRY (a plan can start on one when a hop is cheaper; the plan carries a note for it).
2. Throughput on a busy belt with three merged producers over 10 minutes (does the belt keep the 7.5 items/s the plan counts, with no starved merge).
3. Which lane a side-load fills from the near side (only the far side was probed).

The belt throughput of 15.0 items/s (both lanes) and the lane density of 8.0 items per tile (4 per lane) are **[measured]** (`docs/MICRO.md` 13.1: 8.0 per tile, 7.5 per lane, 15.0 both lanes), not derived;
`connect.json` cites that section.

## 12. Open questions

1. Should a lab (or any `mix=True` slot) be connectable by lanes or by a second chest on another tile?  Today it is refused; the project manager's ruling is `mix=False` for `logistics="belts"` **[designed]**.
2. May the connection be planned with the router's undergrounds at the very first or last tile (next to an inserter)?  Today it may; open probe 1 decides.
3. Should a producer be allowed to feed two consumers (a splitter)?  A later slice; the plan type would need `branches`.
4. Lanes: **forbidden until modelled** (`ConnectKit(lanes=2)` raises); modelling them needs the near-side side-load probe (open probe 3) and the item-per-lane rules.

Two end tiles that are neighbours (a furnace's output chest beside an assembler's input chest in a pocket) are joined by the direct run of two belts with any stock: the parts of an end's neighbours never include the other end, so `_joined` answers True for ends at distance 1 or less, both in the stock-constrained labelling and in the bare pre-check (eleventh review, 11-R1).

Eleventh review (11-R4, 11-R5).  The bare pre-check of `_plan_belt` joins ends that are neighbours (`_joined`, as the labelling does) and opens the cliffs (`_components(world, True)`): it refuses only what no stock could run, so a cliff wall wider than an underground with no explosives in stock reads `stock` (with 2 explosives it plans), not `no_path`; the diagnosis that finds the run with unlimited stock blasts the wall and costs more than a water wall's: measured, 64, 256 and 512 with a 6-wide wall and 10 undergrounds in stock read `stock` from 5 000 (`search_cap` at 2 100 and 3 000), the reviewer's 7 cases from 500, and the threshold depends on the layout.  `test_a_cliff_wall_wider_than_an_underground_with_no_explosives_reads_stock_not_no_path`, `test_a_pocket_with_no_way_out_even_by_underground_is_joined_by_the_bare_pre_check_too`, and the `_Labels` oracle `test_the_labelling_of_connect_changes_no_verdict_on_small_worlds_with_adjacent_ports_water_and_cliffs` (every `find_route` call of a plan repeated ungated at 5 million units, and the plan against one with no labelling and no pre-check: 0 wrong in 7 500 plans; a labelling that ignores the neighbours is seen).  A labelling that ignores the stock or the hops is not a harmless over-approximation: it turns `stock` into `search_cap` at budgets from 2 100 up to 50 000 on 256 and 512, and `test_a_target_that_needs_undergrounds_or_explosives_the_stock_lacks_reads_stock_at_every_budget` kills all three such mutants.

Thirteenth review (13-R3).  `_components` takes `cliff_ok` as True when the grid has no cliff (as `PartChecker.has_cliff` does), so stock `None` builds one labelling of a cliff-free world, not two identical ones: 1 500 random small worlds give identical verdicts, needs, bills and pieces on 0d5620c and on this tree, and a fresh world on a blank grid plans in 0.19 to 0.21 s instead of 0.35 to 0.37 s on 512 x 512 and in 0.81 to 0.83 s instead of 1.48 to 1.53 s on 1024 x 1024 (both trees measured at the same time on a loaded machine; `test_a_grid_with_no_cliff_builds_one_labelling_of_the_ground_whatever_the_explosives`).
