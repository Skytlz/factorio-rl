# Cell solvers and layout (slice J of the scripted executor)

Status: built on branch `wave2-slice-J` (wave 2).  Labels as in `docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**,
**[unverified]**.  Code: `factorio_rl/solvers/cells.py`, `factorio_rl/solvers/layout.py`, data `factorio_rl/solvers/data/rates.json`, tests
`tests/test_solvers_cells.py`.  Pure Python on `WorldGrid` (slice H); nothing here reads, starts or needs the game.  Nothing in `spec.py`, the simulator, the
arena code or `solvers/{grid,costs,router}.py` changed (the new modules import them; `solvers/__init__.py` is not edited, import from
`factorio_rl.solvers.cells` and `.layout`).

## 1. Interface (what slice R and the executor slices call)

```python
from factorio_rl.solvers.cells import (CellKit, CellPorts, Port, CellPlan, CellEntity, PortSlot, NoCell, plan_cell, validate_cell, kind_bill, stamp_entities)
from factorio_rl.solvers.layout import CellLayout, stamp

kit  = CellKit.load()                  # the cached game dump; CellKit.from_raw(dict) for tests
plan = plan_cell(kind, site, ports, grid, stock, kit=kit, mode="depot", radius=0, utilisation=1.0, fuel="separate", mix=True,
                 inserters=("inserter",), chest="wooden-chest", pole="small-electric-pole", power_sources=None, power="network",
                 corridor=True, open_side=None)
errs = validate_cell(grid, plan, kit, ports=ports)      # [] means valid; independent of the search
lay  = CellLayout(grid, kit, origin=(x, y), axis="x"); lay.plan_next(kind, stock)   # the rule for the next cell
```

* `kind`: `"machine:recipe"` or `"drill:resource"`, a bare machine (`"lab"`, `"gun-turret"`), or any object with `.machine`, `.recipe` / `.resource` (`spec.Kind`).
* `site`: the top-left tile of the machine (the arena's anchor); `radius` lets the solver move it (Chebyshev) and keep the best plan.
* `ports`: `None` (depot mode) or `CellPorts(inputs, outputs, fuel)` of `Port(tiles, item, kind)`: existing chests, belt tiles or machines; the inserter's far tile
  must lie on them and no chest is placed for them.  `mode="belt"` places no chest at all: the far tile stays empty and a `PortSlot` marks it for slice R.
* `CellPlan`: `entities` (machine first, poles last, each `CellEntity(entity, x, y, direction, role, w, h, items, flow, slot)`), `slots` (`PortSlot`: far tile,
  inserter tile, items, rate, whether a chest stands there), `rect` and `corridor`, `bill`, `utilisation`, `rates`, `clearings`, `pole_routes` (the router's
  `Route`s), `builder_seconds`, `cost`, `notes`; `plan.placements(grid)` is the arena encoding `(entity, x, y, direction, variant)` in world tiles.  How a
  plan becomes game placements (centres, `can_place_entity`) is slice E3 / E4's.
* Errors: `NoCell` is a `NoRoute` (one `except` serves the router).  Codes: `unsupported` (fluid-only kinds, with the reason), `no_site`, `no_power`, `no_ports`,
  `stock`.  For `stock`, `needs` is the **whole bill** (item -> count, poles included), so the executor knows what to craft.
* Coordinates and headings are the arena's: a heading `d` rotates the prototype's pickup and drop vectors clockwise by `d` quarter turns, and the tile is
  `floor(x + w/2 + vx)` (`micro_env._vec_tile`, read from `GameData.inserter_protos`, not imported).

## 2. What it solves, and from which numbers

**Prototypes.**  Machine sizes, crafting speeds, energy, recipes, drill vectors and radii, lab inputs, pole reach and supply come from `GameData`; inserter
pickup and drop vectors, containers, fuel items and the fuel categories of burner machines, ammunition and the fluid connections of crafting machines come from
`GameData`'s prototype fields (`inserter_protos`, `container_protos`, `fuel_items`, `burner_protos`, `ammo_magazines`, `ammo_turrets`, `fluid_boxes`, added in slice H2) through
`CellProtos`, a view of them in the shapes the solvers use.  Nothing is typed in the code and no solver opens the dump.

**Rates** (`solvers/data/rates.json`, each with its source, **[measured]**): burner inserter 0.790, inserter 0.857, long-handed 1.250, fast 2.500 items/s chest to
chest (`docs/MICRO.md` section 13.1, three repetitions in the game, slice A); chest to assembling machine 0.86 plates/s for the basic inserter (the level 12a
reviewer's 12 000-tick run, 86 gears against an ideal 85.7, `docs/MICRO_ORACLES.md` section 4 and `docs/MICRO_LEVELS.md` level 12a, a point result).  The solver sizes with the lower value of the
type (0.857).  An inserter type with no entry cannot be used.  Not measured: an inserter that has to wait for a gap on a busy belt (`docs/MICRO.md` 13.1).

**Counts** (**[derived]**).  At utilisation `u` an item moves `amount x crafting_speed / recipe_time x u` items per second (a lab: lab speed x packs per unit / unit time of
the technology that asks for most packs per second; a gun turret: shots per second / magazine size, continuous fire times `u`; a drill: mining speed / mining time;
fuel: `energy_usage / (fuel value x effectivity)`).  An item gets `ceil(rate / measured rate)` inserters.  With `mix=True` (default **[designed]**) items below half an
inserter's rate share inserters (first-fit, the sum at most one inserter's rate) and so one chest; items above get inserters of their own.  `mix=False` gives the
plain per-item rule.  `fuel="separate"` (default) gives the fuel an inserter and chest of its own, `"mixed"` makes it one more item of an input chest (the
fuel rides the ore inserter; **[unverified]** in the game), `"free"` places nothing (arenas).  The fuel item is the raw-material item (coal, wood) of the machine's fuel
category with the most energy.

**Layout of one cell.**  An inserter stands on a line perpendicular to a side of the machine (a 3 x 3 machine has 12 lines, a 2 x 2 has 8, the silo 36); only one inserter
per line, so the perimeter caps the count.  For every allowed inserter type and distance 1 to 4 the solver tries both headings, keeps those whose drop tile (input)
or pickup tile (output) is on the machine and whose far end is on the same line, and takes the cheapest option per line (fewest entities, then the clearing
price of the tiles, then one already inside a powered pole's supply area).  Lines are given to the roles, scarcest first, with ingredients on one side, products
opposite and fuel beside, tried for each of the four feed sides.  A later type of `inserters=(...)` (a long-handed one) is used only on a line where the default cannot
stand (water or a cliff on the ring tile: the arm passes over it) and only if it is at least as fast.  If the perimeter cannot hold `ceil(rate / measured)` inserters the
plan is made at the largest utilisation that fits and `plan.utilisation` says so; it is never silently lower.  Machines whose recipe has fluids keep the tiles in front of
their pipe connections for a pipe (the fluid ports themselves are slice Q's): each of those tiles must lie inside the grid and be buildable (a tree or rock there is cleared and
listed in `clearings`; water, cliff, foreign or enemy ground, an own entity or the edge of the grid refuse that anchor), no line of inserters runs through it, and it is part of `rect`, so that a layout
reserves it.  (Review 2, bug 7: they were only kept free of own entities, so a plan could put a pipe tile in a lake or outside the grid.)  A drill is placed where its mining area holds ore, drops onto the tile its vector points at
(a chest, a port, or a tile kept for a belt), and a burner drill gets a fuel inserter.  Kinds refused (`unsupported`): pumpjack, offshore pump, boiler, steam engine,
flamethrower turret, refinery, and the chemical recipes with no solid item (cracking, lubricant).

**Power.**  Electric entities (machine, drill, lab, electric inserters; not furnaces, turrets or burner inserters) must be inside a supply area (overlap, edges touching do not count)
of a pole of the network.  A pole is read with its real footprint (`GameData.footprints`): the supply area is centred on the centre of the w x h tiles (a 2 x 2 big pole's centre lies on a tile corner) and wire
distances run between those centres; the pole tiles of the grid are grouped into poles by that footprint.  New poles are still 1 x 1 (`Mover.pole` refuses bigger ones); the router measures a wire from the
tile of an existing pole, so after the router's line the planner checks the wires between centres again and raises `no_power` for a pole that is out of reach (review 2, bug 7).  The wire check is the one
place where a big existing pole can make the planner refuse a site that a larger search would serve: a router change (`find_pole_line` with sources of any footprint) is the remedy.  The network is `power_sources` (default every own pole on the grid, assumed connected and powered).  For entities no pole supplies, the router's
`find_pole_line` is called with the cell stamped on the grid, farthest entity first, until all are covered; the line's clearings and poles go in the plan, the poles in the bill.  No pole on
the grid: `NoCell("no_power")`.  `power="free"` skips all this (bills; arenas with free power).  Greedy, not the exact Steiner set (`PoleNet`).

**Terrain.**  Footprints and chests stand on free ground or ore; trees and rocks are cleared at the router's price and listed in `clearings` (seconds from the prototypes);
water, cliff, foreign, enemy, unexplored and own entities are never built on.  The reserved rectangle `rect` holds every placement, every kept-empty belt end and a one tile
corridor strip on the open side (the side with the fewest entities on its edge, or `open_side` if free), if one is free and walkable.

**Where the next cell goes** (`layout.py`, **[designed]**).  Rows along an axis; a cell's rectangle never meets another's; the next cell takes the slot at the end of the
last rectangle (planned with a margin, then shifted back to touch it); if the plan fails or collides the cursor moves two tiles, up to `max_skip` times; then the next row starts beyond the
tallest rectangle of this one, and rows alternate their open side so that two rows share one aisle of two strips.  Cells see earlier cells' poles as the network.  `stock` and
`unsupported` errors pass through.  Deterministic.

## 3. Results

Every number names what it was measured on.  Pure tests: `tests/test_solvers_cells.py`, 42 tests (the real-dump and arena tests need the local dump and skip without it).

**Against the arena oracles** (synthetic observations of the arena engine's own generator, as in `tests/test_micro_oracles.py`, seed 3, the oracle reading planes and mask only; the cell solver
reading the arena as a `WorldGrid`: water, scenery chests as own entities, the pole lattice as poles, the source chest tile as the input port, the arena's own inventory as the stock with 0 poles, `radius` = the arena):

| level | arenas | solved by oracle | cell solver valid | entities <= oracle | inserters <= oracle | equal entities | entities summed (cell / oracle) |
|---|---|---|---|---|---|---|---|
| level-4 (`stone-furnace:iron-plate`, `fuel="free"`) | 256 | 256 | 256 | 256 | 256 | 256 | 1024 / 1024 |
| level-12a (`assembling-machine-1:iron-gear-wheel`, `mix=False`, utilisation 0.4285 = what the arena's one input inserter sustains) | 128 | 128 | 128 | 128 | 128 | 128 | 512 / 512 |

Both oracles are optimal (4 placements, always the fewest), so equal is the best possible; the solver never used a pole in these arenas (the stock said 0).  The level 12a comparison is equal because the test sets the utilisation to 0.4285, the rate that the arena's one input inserter sustains (read from the recipe time in the dump, not typed); at full speed that cell needs five inserters and the arena's stock of two would refuse it.  Level 12a's oracle
exists on `origin/Yunushans_Branch` since slice T merged; the test skips when `Level12aOracle` is missing.

**Real bills** (default, `inserters` and `defence` specs together, 130 solid kinds of crafter, silo, lab, turret and miner roles, each planned on an empty 40 x 40 grid with free power, `mix=True`, `fuel="separate"`; `kind_bill`).  The floor is the spec's bill (`bill: v1`, since replaced by v2, which drops the fuel inserter of a burner crafter)
(section 10.3 of `docs/MACRO_SPEC.md`): one inserter per solid ingredient and product (v1: plus one for fuel), two chests, lab and turret one and one, miners one chest.

| kind | floor (inserters, chests) | real v2 (inserters = chests) | utilisation | with `fuel="mixed"` | with `mix=False` |
|---|---|---|---|---|---|
| stone-furnace:iron-plate | 3, 2 | 3, 3 | 1.0 | 2 | 3 |
| steel-furnace:iron-plate | 3, 2 | 3, 3 | 1.0 | 3 | 3 |
| electric-furnace:iron-plate | 2, 2 | 2, 2 | 1.0 | 2 | 2 |
| assembling-machine-1:iron-gear-wheel | 2, 2 | 5, 5 | 1.0 | 5 | 5 |
| assembling-machine-2:electronic-circuit | 3, 2 | 10, 10 | 1.0 | 10 | 10 |
| assembling-machine-1:automation-science-pack | 3, 2 | 2, 2 | 1.0 | 2 | 3 |
| assembling-machine-2:copper-cable | 2, 2 | 6, 6 | 1.0 | 6 | 6 |
| chemical-plant:plastic-bar | 2, 2 | 5, 5 | 1.0 | 5 | 5 |
| lab | 1, 1 | 1, 1 | 1.0 | 1 | 4 |
| gun-turret (continuous fire) | 1, 1 | 2, 2 | 1.0 | 2 | 2 |
| rocket-silo:rocket-part | 3, 1 | 12, 12 | 1.0 | 12 | 12 |
| burner-mining-drill:iron-ore | 1, 1 | 1, 2 | 1.0 | 1 | 1 |
| electric-mining-drill:iron-ore | 0, 1 | 0, 1 | 1.0 | 0 | 0 |

Across the 130 kinds: mean inserters 5.49 including the miner kinds (5.82 over the crafter, silo, lab and turret kinds alone; floor 3.12), mean chests 5.55 (floor 1.88); 77 kinds need more inserters than the floor, 27 the same, 26 fewer.  The chests equal the inserters
because a chest serves one inserter (a chest has no second tile that an inserter on the machine can reach, see `cells.py`); the floor's "one chest per direction" is lower than any
geometry allows when a flow needs more than one inserter.  12 assembler kinds that make machine-sized recipes (e.g. `assembling-machine-1:assembling-machine-1` 0.514, `assembling-machine-1:rocket-silo` 0.206, `assembling-machine-2:rocket-silo` 0.137,
`assembling-machine-1:steam-engine` 0.343, `assembling-machine-2:iron-chest` 0.714) need more inserters at full speed than the 12 perimeter tiles hold, so their cell runs below full speed; the plan says by how much.
The bill of the next version (`bill: v3`) should therefore be the plan's, not a formula; `kind_bill(kind, kit)` gives it (bill, utilisation, inserters, entities), poles aside (`pole_need` is the site's).

Speed: 100 random 40 x 40 grids (trees 8 %, rocks 3 %, a pond, an ore patch, cliff and foreign tiles, 1 to 3 poles), `radius=2`, per kind 10 to 25 s on a loaded PC (a point measurement).
Valid plans on those grids: at least 70 of 100 for each of the 7 kinds tested (furnace, gear assembler, circuit assembler, lab, turret, electric and burner drill); the rest are `no_site` or `no_power` by construction (a pond or cliff on every ring, no ore in reach).

## 4. Tests (what fails without the behaviour)

Counts equal `ceil(rate / measured rate)` computed by hand in the test from the recipe and `rates.json` (not read from the solver); the geometry is recomputed from the
prototype vectors; the validator is attacked with 10 broken plans (rotated inserter, chest off the pickup tile, shared tile, off the grid, wrong size, bill, rectangle, too slow, too few inserters,
a pole removed, a far-away inserter), each must be rejected, as must a machine on water, a stock shortage and no powered pole.  Adversarial sites: water under the north ports, a cliff, a foreign
structure, a tree on a tile the plan uses (the clearing is listed and the validator rejects the plan without it), an own belt beside the cell, a belt tile as the port, a far pole (a line is routed and wired), no pole at all,
a burner machine with burner inserters (refused unless each carries an item it burns or leeches from the burner machine it picks from; section 6), 3 x 3, 2 x 2 and 9 x 9 machines, the silo, a fluid recipe's pipe connections, a stock shortage with the whole bill in `needs`, long-handed inserters over a
ring of water, belt mode.  Layout: 20 mixed cells, no overlapping rectangles, no shared tile, each valid on the final grid, deterministic on a random map, rows alternate their open side.
Real-dump tests (skipped without the cache): every solid kind of three specs (122 planned, exactly the 10 fluid-only ones refused), every miner kind, the arena oracles.

## 5. What a real map needs that this does not cover

* Fluid machines and fluid ports (slice Q); the pipe connections of crafting machines are only kept free.  A square machine with fluid ports (chemical plant 3 x 3, refinery 5 x 5) is turned when heading 0 fails (issue 21, T10): the planner tries headings 1 to 3 at an anchor only where heading 0 is refused, so every plan that was
  found before is the same plan; the connections turn with the machine (`CellEntity.direction`), the tiles in front of them are kept free and reserved in the rectangle as before, `validate_cell` is unchanged (it already turned the ports by the entity's direction) and `kind_bill` does not change.
* The pole network is assumed connected and powered (`power_sources`); real map poles come from `macro_world` (slice E3) with their network.  Big poles and substations are refused by the router as NEW poles; existing ones on the grid are read with their real size.
* Belt ports: `mode="belt"` leaves the far tile empty; the belt, its lane and merge rules are slice R.  A belt tile as `Port` is accepted; its flow is not modelled.
* The direction convention of the inserter in the game and `can_place_entity` on every tile are asked at execution (E3, E4); the cell is a plan.
* Mixed chests (`mix=True`, `fuel="mixed"`) are **[unverified]** in the game: an inserter feeding a machine from a chest of several items is assumed to take what the machine needs.
* Ammunition rate is continuous fire times `utilisation`; the duty of a real turret is not measured (**[guess]**).
* Moving a machine on ore costs `ore_penalty` in the router's model; a machine on ore blocks future drills.  Ore amounts are not on the grid, only the class.
* Several cells sharing one chest (a bus) or one inserter feeding two machines are not planned.

**Known limits (listed by the second review's reviewers, not fixed in slice J2).**  The planner places machines in the north orientation only (direction 0) and reads the fluid ports for it; `validate_cell` turns the ports with the machine's direction (issue 15: a plan with the plant turned east used to validate with its four ports under its own inserters, now it is refused with "built over");
a big pole or substation standing at the edge of the grid is read from the tiles inside the grid only; the router's pole line
measures wires and coverage from the tile of an existing pole, not from its footprint centre (`find_pole_line` in `router.py` is another slice's), so a site next to a big pole can be refused as `no_power` (never planned wrongly,
because the wires are checked again between centres).

## 6. Validator independence and the reviewer's game probes

**Review 2, bug 7 (what the validator now does on its own).**  *Flows:* an inserter's measured rate is shared by all the items it carries; the validator checks Hall's condition per input side (input and fuel inserters, needs = ingredients + the
machine's fuel) and per output side: for every set of items, the inserters that carry any of them must move at least their summed need.  `CellEntity.flow` is not used for capacity (a plan that lies about its flow is still refused).
*Fluid ports:* recomputed from `GameData.fluid_boxes` and the machine's footprint, checked for the grid, the terrain, own entities, uncleared trees and `rect`.  *Poles:* supply and wire from the data's footprints, not
the planner's `_supply`.  *Burner inserters:* each must be able to refuel itself.  Rule (the game prototype API 2.1.25, `InserterPrototype.allow_burner_leech`: "whether this burner inserter can fuel itself from the fuel
inventory of the entity it is picking up items from", default false): a burner inserter is fuelled if (1) it carries an item that burns in its own fuel categories (it refuels from what it moves: engine behaviour, no flag),
or (2) its prototype has `allow_burner_leech` (read from the data through `GameData.inserter_protos[...]["allow_burner_leech"]`, shown as `CellProtos.leech`; the dump's burner inserter has none) and it picks up from a burner machine (an output inserter of a furnace or other burner crafter,
which has a fuel inventory).  Anything else is refused: an ore or plate inserter that picks from a chest, an output inserter without the flag, an output inserter of an electric machine.  The planner (`_fuel_ok`) and
the validator (own code, from the data's fuel items and burner prototypes) apply it to the plan's inserters: with the data as it stands a furnace cell of burner inserters only is `NoCell('unsupported')` ("no fuel source"),
because the plate inserter carries plates and the flag is absent; with the flag and `fuel="mixed"` (ore and coal on one inserter) it plans and needs no pole.  **[unverified]:** the wiki's claim that a burner inserter
pulls fuel from a chest or belt it picks from when its own is empty; there is no flag for it and no probe, so the rule does not assume it (a game probe should check it).  A burner cell that someone fuels by hand is not
modelled (open question: a `hand_fuel` option that books the refuel jobs).

`validate_cell` reads the fuel need from the machine (burner energy source and fuel categories of the dump), never from `plan.rates`: a burner plan made with `fuel="free"` is refused
unless the caller passes `fuel="free"` too (arenas that give fuel for free).  `fuel="free"` also exempts the plan's burner inserters from the refuel rule above, in the planner and in the validator (issue 15: the arena gives every fuel; before, a furnace cell of burner inserters was refused as "no fuel source" even with `fuel="free"`).  It turns inserter and drill vectors with its own routine (`_vtile_check`, a complex-number turn) and not the planner's
`_rot`; a test compares both with the arena engine's game-validated `micro_env.rotate` for every inserter of the synthetic and the real dump at all four headings, a test pins "heading 0 picks up
north and drops south", and a test reverses the planner's turn and requires the validator to reject the resulting plan.  The validator still shares `_resolve` and `CellProtos` with the planner
(the machine's recipe, rates and burner data); a wrong reading of the dump would pass both.  The silo's recipe is the prototype's `fixed_recipe`, and a drill is refused when its resource needs a fluid or
yields a fluid (not by the category name).

**The reviewer's game probes** (the reviewer's point results, Factorio 2.1.25, one run each, nothing of mine): a mixed chest of coal and iron ore feeding a stone furnace through one inserter made 17 plates by
tick 3613 with no clog; mixed science packs fed a lab; a mixed chest of plates and cable fed an assembler at about 0.857 items per second; the silo accepted inserter input at this module's geometry; an inserter with
heading 0 picks up from the north and drops to the south.  So the mixed-chest rule and the silo geometry are no longer plain [designed]; each rests on one short run.

**Probes still needed before the executor uses these cells:** (i) every kind's placements built through the arena engine with `can_place_entity`, each inserter's `drop_target` and `pickup_target` checked; (ii) ten minutes at
full machine speed with an unevenly refilled mixed chest; (iii) burner drill fuel through its inserter; (iv) the output inserter's rate from a machine; (v) turret ammunition duty.

## 7. For other slices (proposals, not built here)

* **Bill v4** (the names `bill: v2` and `bill: v3` are taken by the waiver of what cannot be obtained yet and by the bootstrap and container rule, MACRO_SPEC 10.3).  A site-independent table from `kind_bill(kind, kit, power="free")` on the empty grid with the defaults: machine 1, inserters n_k, chests c_k, plus `kind_util[K]` that the simulator multiplies into
  `kind_rate`.  Twelve of the 130 kinds plan below full speed (section 3) and the simulator assumes full speed.  Poles stay per site.
* **Poles per cell.**  The layout's pole count was 3.10 per cell on the reviewer's 200-cell run (85 pure relays).  Remedy: one reserved pole tile beside the machine per cell, consecutive cells within wire reach, goal 1 to 1.5 poles per cell.
* **Chest reach.**  A chest is reachable by the character's reach, not by adjacency: 33 of 1140 chests on that run touched no walkable tile, all within 2 tiles of one.
* **Reader (slice H2).**  `CellProtos` was a private reader of the raw dump (it duplicated slice Q's `FluidProtos`); since slice H2 it is a view of `GameData`'s fields and opens no file.  The fields (all parsed in `GameData._parse_protos` exactly as the reader parsed them): inserters (`pickup`, `drop`, `energy_source`, `rotation_speed`, `extension_speed`), containers (`size`, `inventory_size`), fuel items (`categories`, `joules`; an item is listed under every category it names, fixed after review: the old reader read the singular `fuel_category` and recorded every fuel as chemical), burner entities (`fuel_categories`, `effectivity`; the view keeps machines only), ammunition by category (magazine size), ammo turrets (`ammo_category`, `cooldown`) and the fluid boxes of every entity (`FluidBox`, `FluidConn`; the view lists a crafting machine's connections in the old key order).  The field table is in docs/SOLVER_ROUTER.md section 5.  Proof of no change: see there (plans for every kind and the view's dictionaries identical before and after).

**Probe (i) of the list above, done by E3.**  The 55 connected cells of the measurement games and the one-hour game (furnace cells on the real map, a furnace, two inserters, two chests and the poles the network needed) were placed through create_entity after can_place_entity on every entity, and every furnace smelted (products_finished > 0): the heading convention of the arena holds in the game for the furnace cell.  The layout is the solver's on the real map (plan_cell(..., radius=2, fuel="free", power="network")), not the lattice slot's fixed layout.  Not probed: the other kinds, mixed chests in a long run.
