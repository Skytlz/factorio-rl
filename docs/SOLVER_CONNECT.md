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
prototype's `speed` (tiles per tick, read from the dump) x 60 x the lane density of `connect.json` x `lanes` (default 1).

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
  inserter and a chest between low-rate items, so a lab's four packs are one slot) is refused with `mixed_slot`; plan such a cell with `mix=False` to connect it.
* The solver picks the producer slot, the consumer slot and the sink by **route cost** (the router's own price, clearings included), ties by (producer cell, producer slot, run before merge,
  consumer cell, consumer slot, sink tile, heading).  Candidates are searched in order of the router's lower bound (per-tile heuristic x Manhattan distance) and the search stops when no later one can
  win, at most 80 route searches per call.  Pairs inside one cell are not made.
* A consumer slot that is already fully fed (the flows of the runs into it reach its planned rate) is refused with `fed`.  A partly fed consumer can be joined by another producer's run (a merge).
* Every search is given `banned` = the far tile of every other port, so a belt never passes where a different inserter would load or unload it; every search passes `end_heading` (towards the
  unloading inserter for a run, into the belt joined for a merge).
* `carried` = the producer slot's planned rate capped by the belt capacity (`capacity` = belt speed x 60 x lane density x `lanes`, one lane by default: **[designed]**, which lane an inserter loads is
  **[unverified]**); `fraction` = what the run adds over the consumer's remaining need (at most 1); a merge adds only what the belt still has room for.  The plan never reports more than it carries.
* The choice of what to connect is a **scripted decider**.  Its virtual-scope class is **`port_selection`** (`trace.DECIDER_CLASSES`; its comment is "the nearest-port rule picks the source port and the
  starved machine"); the pole runs fall under the existing `pole_lattice_wiring` decider.  A learned connector may replace it later; whether a scripted CONNECT may be permanent is open question 6 of
  `docs/SCRIPTED_EXECUTOR.md` and is not presumed here.  The belts and inserters themselves are real, so no physics class is declared by this solver.
* Search shortcuts **[designed]**, all of which only skip searches that the router would answer `no_path`: an end with no free neighbour is skipped; two ends in different parts of a conservative
  connectivity map (ground a belt may stand on, ports banned, parts joined across any straight gap up to the underground reach) are skipped; a source or sink that fails against two different partners and
  never succeeded is treated as shut in for the rest of the call.  So "nearest" is exact among the ends that can be reached.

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
| `mixed_slot` | the only slots for the item serve several items |
| `mixed_items` | `plan_join` onto a run of another item |
| `no_path`, `blocked_endpoint`, `conflict` | the router's: water wider than the underground reach, a port shut in, a pole line over water wider than the wire |
| `stock` | a run exists with more pieces than held; `needs` is item -> count (the whole run, so the executor crafts the difference) |

## 6. The validator

`validate_connect` shares nothing with the planner but the data types.  It turns inserter vectors with its own matrices (the cell slice's review found a shared rotation let a bug through), reads the
cells' entities itself, covers poles by tile arithmetic and chases the wire chain on its own.  The run is checked by the router's `validate_route` (independent of `find_route`).  It checks: the
source and destination slots (single item, kinds, not already used), first and last tile, the chests removed (exactly the depot chests at the ports), the loading inserter drops onto the first tile and
picks from the producer, the unloading inserter picks from the last tile and drops into the consumer (a drill's drop tile from the prototype vector), no tile carries two items, no belt feeds a belt of
another item (an underground entry passes under what is in front of it), a merge joins the same item, head-on is refused, the bill, `mover_count`, `returned`, the stock and the throughput numbers; for
power the wire chain, the supply of every electric entity and the bill.  The inserter vectors come from `ConnectKit.inserter_vectors`, which reads cells.py's `CellProtos`; when slice H2 moves the
fields into `GameData` the switch is that one method.
## 7. Results (every number names what it was measured on)

Tests: `tests/test_solvers_connect.py`, 22 pure tests (they need the local game data cache and skip without it; the cells are planned on the real dump, the grids are synthetic).  Each fails without the
behaviour it tests; four mutations of the code were run (chests not removed, `end_heading` not passed, a fully fed consumer still joined, the validator's drop check removed): the first three fail a test,
the last one is caught only by the hand-computed geometry of the first test (the attack test also breaks the pickup check), which is where the geometry is pinned.  Cases: two cells joined by a belt
with both inserters (pickup and drop tiles recomputed by hand from the raw vectors, the chests removed and returned, the throughput worked from the recipe), a consumer across three tiles of water (a pair of
undergrounds, 4 to 5 tiles apart), the same with no undergrounds in stock (the detour, longer than the hop), water wider than the reach (`no_path`), a stock shortage (`stock` with `needs` {underground: 2}), a
second producer merging into an existing run with `end_heading` passed on every search (spy on the router), a belt of another item never joined and a forged join refused, an already fed consumer refused, power
to a cell 30 tiles from the only pole (the chain within wire reach, a supply area over the machine, the pole count bracketed by hand), power across water within and beyond the wire reach, `no_source`, `fed`,
`mixed_slot`, fluids refused and the hook called, a drill as the source and coal to a fuel slot, the nearest producer by route cost (the Manhattan-nearest one stands behind water), determinism, the trips
duration, the validator attacked with seven hand-broken plans, `connect_ok` and `connect_need` against planning every one of the 46 `connect_items` of `MacroSpec(logistics="belts")` on a world of 12
cells (ok exactly when a plan exists, need equal to the plan's mover count and to the belt pieces counted by hand), and a **CellLayout of 50 mixed cells then 100 random CONNECT decisions on a 150 x 110
map with 400 trees, three ponds and two poles (seed 5): 30 plans accepted (runs, merges and power lines), every one valid, no two runs ever on one tile, no belt feeding a belt of another item**.

**Cost per decision** (one run on a shared Windows PC with 16 logical processors at about 75 % load from other jobs, CPython; numbers are for scale): `connect_masks` over the 46 targets on a world of
50 cells on 150 x 110 (4 seeds, 6 rounds each, 24 calls): mean 0.144 s, median 0.117 s, max 0.418 s; a single `plan_connect` is typically 2 to 60 ms.  The slow cases are searches that fail: the router
explores the whole grid before it says no (0.8 s for a sink in a pocket on this map, 5 to 7 s under load when it reports a run standing on one tile twice, section 9); the shortcuts of section 3 remove the
cheap ones.  Before them, the 100-decision test took 189 s on the same loaded PC; now 16 s.

## 8. Not covered

Splitters, lane logic and balancing; a belt of two items (a lab's packs on one belt, a mixed chest's items); fluids (the call is defined; slice Q's `FluidPlan` still has to be adapted to the ports of placed cells); a producer that feeds two consumers
(one slot, one belt: a branch needs a splitter); a consumer that takes from a belt passing by (it would need no run, only the inserter); several producers into one consumer beyond what one belt run carries
(the merge counts `capacity`); belts on cliffs only with explosives in the stock (the router's switch); big poles and substations (the router refuses them); the generation behind the poles (`power` assumes
the network can carry the cell); removing a connection; the choice among targets (the strategist's).

## 9. Findings for other slices

* **Router (slice H), found by this slice's random worlds, `router.py` is not ours:** `find_route` can raise `stock` with the message "the stock holds inf undergrounds" when the stock is unlimited: its
  first search fails in path-checking mode and its unlimited search then returns a run that stands on one tile twice.  This slice turns it into `no_path` (`needs` non-empty and the stock listing no limit
  on those items).  Such a search takes 5 to 7 s under load.  A repro: `scenery_world(kit, 5)` of the test file, targets `iron-plate` and `copper-cable`.  Every failing search also costs a whole-grid
  exploration; an early exit for ends in separate parts of the ground would remove most of the cost for every caller.
* **Cells (slice J):** far tiles of neighbouring slots sit next to each other (the gear assembler's three input slots on one row) and a port can be shut in by neighbours' ports and inserters; the
  solver refuses such an end, so a cell layout that leaves one side of each port open (the corridor strip) matters for CONNECT.  `mix=True` makes a lab's packs one slot that cannot take a belt.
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

Targets with no producer or no consumer are not `ok` (about 5 of 46 are `ok` per decision, 4 to 6).  These are distances inside one dense layout (rows of cells packed by `CellLayout`, the nearest feasible
pair), not the long distances of a real map (a second iron patch 150 to 200 tiles away: `docs/MAP_SURVEY.md`); a simulator model should add the distance between the cells' districts and treat these
numbers as the local part.  Fit the belts as a heavy-tailed positive count (mean 13.5, median 10), power as a small count (mean 1.46, median 1, at most 3 inside a layout); a cell far from the network needs
about `distance / 7.5` poles (the small pole's wire reach from the dump), which the pole test shows for 30 tiles (4 poles).  The simulator should also know that a connection removes the depot chest
(the courier's route loses that stop) and that a run carries at most one lane of the belt (`capacity` 7.5 items/s), each slot at most what its inserters carry.

## 11. **[unverified]** (what only the game can settle) and the probe

1. Which lane an inserter drops onto and whether it can drop onto a belt tile at all while the belt moves at full flow: place one output inserter beside a belt, run 1 000 ticks, read both lanes
   of `get_transport_line(1/2)`.  The solver counts one lane.
2. An inserter picking from the last tile of a belt (a dead end) at the measured inserter rate: a belt of plates ending at an inserter into an assembler; compare plates/s with 0.857.
3. A side-load (a run ending beside a belt, `end_heading` into it) fills one lane of the belt it joins: put a belt of items, side-load a second one, read the lanes.
4. An inserter dropping onto, or picking from, an underground belt end (a plan can start or end on one when a hop is cheaper): same rig with an underground entry as the first tile.
5. Removing the depot chest while the inserter holds an item (what the inserter does with it) and what the chest's contents become in the builder's inventory.
6. The belt throughput of 15.0 items/s is **[measured]** (`docs/MICRO.md` 13.1); the lane density 4 per tile per lane is **[derived]** from it and the prototype speed.

## 12. Open questions

1. Should a lab (or any `mix=True` slot) be connectable by lanes or by a second chest on another tile?  Today it is refused; the cell slice's `mix=False` avoids it at the price of one inserter per pack.
2. May the connection be planned with the router's undergrounds at the very first or last tile (next to an inserter)?  Today it may; probe 4 decides.
3. Should a producer be allowed to feed two consumers (a splitter)?  A later slice; the plan type would need `branches`.
4. Is one lane the right default for `capacity`?  Probes 1 and 3 decide; `ConnectKit.load(lanes=2)` switches the whole solver.