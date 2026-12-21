# The scripted executor: a realistic game first, learning piece by piece

Status: design, written 2026-12-02 on branch `design-scripted-first` (from `Yunushans_Branch` at 8e11a49).  This document changes no
code.  Labels as in `docs/LEARNED_LOGISTICS.md`: **[measured]** (a number from the game's own files or a run, with its source),
**[derived]** (arithmetic on measured numbers), **[designed]** (a choice of this document that nobody has decided or tested),
**[guess]**, and two more: **[decided]** (a decision of the owners, in their words, with its ledger row) and **[unverified]** (a fact
about the game that was not checked here).  What the owners decided is written as decided.  Everything about how or when is **[designed]**.

## 0. Summary

* **The direction** (decided 2026-12-02).  The agent first gets a real game to run in: real belts, inserters and pipes, a character
  that walks and carries a real inventory, no daemon moving items for free.  Realistic logistics arrive through scripted solvers in the
  executor.  Learned skills replace scripted pieces one at a time, wherever a skill beats the script on LOGI-EVAL.  Everything learned
  stays the end goal.  The rule that says when a skill has beaten the script is `docs/LEARNED_LOGISTICS.md` section 3.7.1.
* **What exists** (section 3).  Of twelve pieces of real logistics none is complete for a real map.  Four have a scripted core that
  works only in an arena or only in the default planner: inserter cells, short belts, power poles and site choice.  Fuel feed exists in an
  arena and is not gate-ready.  Long belts with splitters, pipes, walking and inventory trips, real clearing, cliffs, rails and trains,
  and robots do not exist.  The memo's list of promoted oracles is partly wrong: there is no furnace-column oracle (level 14 is a stub) and
  the battery planner is a Lua module of the executor, not an arena oracle (section 3.3).
* **The scheduler** (section 5) gets simpler: a scripted plan is complete when a job begins, so its duration is known when it begins,
  the builder-busy feature is exact, and the simulator needs one pending-job slot per environment.  What does not get simpler is
  housekeeping (hauling, refuelling, rebuilding), which a single courier makes continuous.
* **Durations** (section 6) reach the simulator as a table fitted from the executor's job log (`logi-job/2`), indexed by kind and by
  machine count, drawn per build with one `torch.rand` and a gather.  No per-environment loop, no constant typed by hand.
* **The order** (sections 7 and 8).  Five steps after the merge of wave 1's executor slice, R2 to R6, and seventeen slices, two of them (U, V) named and deferred.  The probes slice E0 and the arena-engine slice T can start now.  The first game
  the strategist can run in with real costs is R3: every solid-item kind is a scripted inserter cell, the character walks and carries 80
  slots, and clearing is real.  The first step with no virtual physics class is R5 (belts, pipes, routed poles, real hand mining, the
  character can die), in a game without enemies, provided slice N's caps-off setting exists (otherwise `stock_caps` stays declared).  With enemies on, `repairs` stays virtual until construction robots (R6), or only until R5 if the executor does not repair (open question 3, option B), because the
  repo found that a player-less character cannot be driven to repair (`docs/EXECUTOR.md` section 11.6).
* **The small environments** (section 9).  Furnace and powered-cell insertion, short belts and the belt hop are built (levels 3u to 9).
  Missing for the owner's examples: an assembler level (no recipe interface in the arena), a pole run to an outpost (arena larger than the
  window), anything about trains.  Skill training is deferred behind the scripted executor (ledger, 2026-12-02); nothing here is trained.

## 1. What the owners decided

Skytlz, memo of 2026-12-02, which Yunushan accepted the same day: "The priority is an agent we can drop into a **real game of
Factorio**: real belts, inserters, pipes and trains, a character that walks and carries a real inventory, and no daemon moving items for
free.  Learning every subsystem comes second."  And: "So realistic logistics should arrive first through **scripted solvers in the
executor**.  Learned skills then replace them **one piece at a time, wherever a skill beats the script** on LOGI-EVAL."  The memo's
suggested order of replacement, easiest and most local first: inserter cells, short belts (band A), fuel feed, site choice, long-distance
`CONNECT` "last or never, depending on the measurements".

Yunushan: "Yes, sounds good. First realistic game to run and have the agent working on, then comes the learning. I also like the idea
of the learning first coming from small pieces in small ideal environments that teach the bot how to say insert into an assembler or
furnace, or how to run power poles to outposts, how to set up train networks, etc."

`docs/LEDGER.md`, last three rows of the work table (2026-12-02): the direction change; how the learning comes in; the consequences (slice
E's skill job runs the scripted solver behind the job interface, slice D moves behind the scripted executor, next slices are a router for
real maps with cost switches, walking and inventory trips, measured job durations fed back into the simulator).

Earlier decisions that still stand (`docs/LEARNED_LOGISTICS.md` section 9.2): a learned `CONNECT` and a learned site choice judged on LOGI-EVAL
outcomes are the end state (item 1); the pen action set is the fallback for belt runs, after the open-end planes have been tried (item 7); the cap is 20 game hours; the inventory is realistic;
the character is the courier, can be killed and respawns; clearing trees and rocks is not free; biters from the start, driven by
pollution with evolution and migration; free power until steam is taught; free fuel in arenas until the fuel level; the agent builds its
own belts, inserters and poles; the small arenas have no biters; builds run alongside the running factory; hand mining becomes real, at
low priority; the camera rule of `CONNECT` is accepted.

## 2. Rules that bind this design

* One contract, two backends.  Masks, observation encoding, reward, stock caps and the hand-crafting planner live only in `MacroCodec`
  (`factorio_rl/spec.py`).  A solver, the executor and the simulator never repeat them.
* `FactorySim` (`factorio_rl/sim/factory_sim.py`) has no per-environment Python loop in `step` or `raw`.
* A change of MDP semantics is an opt-in `MacroSpec` variant with its own fingerprint, as `defence` and `research_switch` are.  The
  default spec, its fingerprint (55897a13be6c) and its checkpoints stay unchanged bit for bit; every slice below that touches the spec
  says how that is verified (`docs/LEARNED_LOGISTICS.md` section 6, five checks).
* No hand-coded game knowledge: every number is read from the game's data dump through `GameData` or from a measurement, and the
  tables below say which.  The Lua API is looked up with `tools/apidoc.py`, never guessed.
* Every result names its abstraction: the header of `docs/LOGI_EVAL.md` plus, from this design on, the executor's piece table (section 7.1).
  A launch under any virtual class is not an unassisted win.  A scripted piece is never presented as learned.
* One game per cell is a point result.  Rates are claimed over jobs, with the counts printed, never from eight games.
## 3. What exists and what must be written

### 3.1 The pieces of real logistics

State: **exists** (works for its purpose), **partial** (works in part or only in an arena), **missing**.  "Arena" means
`factorio_rl/envs/micro_oracles.py` and `micro_levels.py`, which read a 12 to 24 tile window through planes and a mask.  Slice E is
on branches `wave1-slice-E1` and `wave1-slice-E2` (E2's head is 1602bd3; `macro_skill.lua` is identical to the version at 0c66968 that I read) and is **not merged**; I read it and
changed nothing.

| piece | state | where | what a real map needs that the arena version lacks |
|---|---|---|---|
| inserter cells (furnace, assembler, lab, drill) | partial | arena: `Level4Oracle`, `Level5Oracle`, helpers `ins_options`, `out_options`, `furnace_options` (`micro_oracles.py`); real window: `OracleSkillStub` (`factorio_rl/skills/oracle.py`, E2), one chain, a depot chest the executor puts at a fixed tile (`skill.begin`, `macro_skill.lua`) | assemblers: the arena has no recipe (`Placement` has none, no recipe plane: `docs/MICRO_LEVELS.md` section 5, levels 12, 13, 15); several ingredients and so several inserters per machine (one inserter caps a gear assembler near 42 % of its speed, `docs/LEARNED_LOGISTICS.md` section 2.3); long-handed inserters; sources that are belts or other machines, not a fixed chest; the cell's own poles (the E2 stub relies on the lattice); room: the default planner packs four machines into a 7x7 block with no tile for logistics (`macro_plan.lua` header) |
| short belts (about 10 tiles) | exists in the arena only | `BeltOracle.route`, `bfs_path`, `belts_along`, `Level7Oracle` (`micro_oracles.py`); the generators' own routes `shortest_route`, `Level8._route`, `Level9._stairs` (`micro_levels.py`) | terrain beyond the window and several kinds of obstacle with different prices (the arena treats every tile the mask refuses as a wall); joining an existing belt at a port with measured flow instead of a fixed rig tile; lanes and side-loading (level 10 stub); the belts must be in stock |
| long belts, undergrounds, splitters | partial (undergrounds), missing (splitters, long runs) | undergrounds: the hop move of `BeltOracle` (distance from the prototype, measured gap 4 tiles, `docs/MICRO.md` section 13.1); splitters: in the `BELTS` vocabulary, no oracle uses them; long runs: level 11 is a stub (arena larger than the window, `docs/MICRO_LEVELS.md` section 5) | runs of 30 to 200 tiles: the second iron patch is typically 150 to 200 tiles away and the nearest oil well 208 / 427 / 503 tiles (p10 / median / p90, `docs/MAP_SURVEY.md`); a router over a map-sized grid, not a 32 tile window; crossing one's own belts by underground; splitters with lane discipline; the yellow belt carries 15.0 items/s (measured, `docs/MICRO.md` section 13.1), so a trunk is several belts |
| pipes and fluids | missing | the micro engine can place pipes, pipe-to-ground and a pump (`docs/MICRO.md` section 12) but no oracle uses them and levels F1, F2 are stubs; the default game's water and steam are the daemon's (`macro_logistics.lua`: `feed`, `collect`); only the sites of the pump and the pumpjack are scripted (`plan.offshore_site`, `plan.well_site`) | a pipe router with the adjacency rule (pipes join every neighbour, so a pipe beside a foreign fluid is a fault), pipe-to-ground reach 10 (prototype `max_underground_distance`, **[measured]** in the dump), boiler and engine clusters sized from the power demand, refinery and chemical plant recipes with several outputs that block when one is full, throughput that depends on how full a pipe is since 2.0.7 (wiki, **[unverified]**) |
| power poles to outposts | partial | the lattice and its A* over 7-tile nodes (`plan.find_path`, `ensure_cover`, `place_poles`, `macro_plan.lua`), obstacles through `node_usable`, `ghost_ok`, `no_water`; arena: `PoleNet` (exact three-terminal search, `micro_oracles.py`), level 5 | pole kinds by cost (dump: small 7.5 wire and 2.5 supply, medium 9 and 3.5, big 32 and 2, substation 18 and 9); wire spans over water and cliffs; lines of 30 to 70 poles to oil (`docs/MAP_SURVEY.md`); routing off the lattice (class `pole_lattice_wiring`); rebuilding poles that enemies destroy (class `pole_healing`) |
| fuel feed | partial (arena) | `Level6Oracle` (two inserters from a coal chest to a furnace and a boiler); level 6 is built and not gate-ready, its reward cannot see the boiler (`docs/MICRO_ORACLES.md` section 4); the default game's `refuel`, `pick_fuel` (`macro_logistics.lua`) are virtual | a coal supply (a drill on coal, a belt or a haul), burner drills, furnaces and boilers at scale, one inserter and one coal source per machine or a fuel belt; free in arenas until the fuel level (decided) |
| site choice and port selection | site choice exists (scripted); port selection is a fixed scaffold | `plan.district_site`, `ore_site`, `well_site`, `offshore_site`, `site_plan`, `prepare_site` (`macro_plan.lua`); E2: the planner's block plus a depot chest at a fixed tile (`skill.begin`) | area reservation that leaves logistics room and corridors; port choice among real belts and chests with measured flow (needs the belt-content planes of `planes.lua`); distance to ports in the score; ore edges and enemy range |
| walking and inventory trips | missing | default: the character never walks, `inventory_bonus` is 20 000 stacks (`macro.lua` lines 52 and 188) and it is indestructible (line 194); E2: walking is charged as `ceil(distance / running_speed)` and then a teleport, the log writes `trips = 0` and `store_dist = 0` (`macro_skill.lua` lines 304 - 312 and 240) | stores (chests) and carrying with 80 slots (`inventory_size` 80 in the dump) and stack sizes from `GameData`; a trip planner; a real path (`LuaSurface.request_path` is asynchronous, its result arrives in `on_script_path_request_finished`, `tools/apidoc.py`) and steering by `walking_state`; reach 10 (`can_reach_entity`); a stuck character; death and respawn of a character that has no player (**[unverified]**, `docs/LEARNED_LOGISTICS.md` section 2.5) |
| tree and rock clearing | partial (free) | `clear_area` and `plan.prepare_site` destroy them at once (`macro_plan.lua`), counted in `cleared`, class `free_clearing`; the rocks give nothing (`docs/EXECUTOR.md` section 14.1) | `LuaControl.mine_entity` (exists; its behaviour for a player-less character is **[unverified]**) with time = mining time / mining speed (dump: `tree-01` 0.55 s, `big-rock` 2 s, `huge-rock` 3 s, character mining speed 0.5, so 1.1 s, 4 s, 6 s **[derived]**; `mine_entity` itself is instant, the apidoc says it mines "as if this player mined it", so these seconds are time that the executor charges, like `place_ticks`, and not game physics), a yield into the inventory (a `huge-rock` gives 24 - 50 stone and 24 - 50 coal), reach 2.7 (`reach_resource_distance`) |
| cliffs, with the cost switch | missing | nothing: maps are generated with cliffs off (`map_gen_settings(cliffs=False)`, `factorio_rl/instance.py`; `docs/MAP_SURVEY.md`); `macro_plan.lua` does not test for cliffs | facts below the table; a router cost switch (section 4.3); the explosives chain as opt-in vocabulary; a throw primitive |
| rails and trains | missing | no rail or train code exists in the repo (searched `*.py`, `*.lua`, `*.md`); the default vocabulary already holds the item `rail` and the technology `railway`; locomotive, train stop and signals are absent | a rail router on the rail grid with curves, signals and blocks, stations with loading inserters and chests, schedules, a train layout planner; fuel for locomotives.  Later wave (section 8) |
| robots | missing | nothing | roboports, ghosts, repairs, the requester chest rule (`docs/LEARNED_LOGISTICS.md` section 4.1, **[unverified]**).  Later wave |

Cliff facts **[measured]** from the dump of 2.1.25 (`factorio_rl/gamedata/cache/data-raw-dump.json`, read 2026-12-02): the `cliff` entity
has no `minable` field, and its `cliff_explosive` is `cliff-explosives`, so explosives are the only way through; the capsule
`cliff-explosives` has the action `destroy-cliffs` with radius 1.5, a throw range of 10 and a stack size of 20; its recipe is disabled at
the start, takes 8 s and needs 10 `explosives`, 1 `grenade` and 1 `barrel`; `explosives` takes 4 s from 1 `sulfur`, 1 `coal` and 10
`water` for 2; `grenade` takes 8 s from 5 iron plates and 10 coal; `barrel` is 1 steel plate; the technology `cliff-explosives` costs 200
units of red and green, 15 s each, and needs `explosives` (which needs `sulfur-processing`, which needs `oil-processing`) and
`military-2`.  In the default `MacroSpec` the item `cliff-explosives`, the item `explosives`, the item `barrel` and the technologies
`explosives` and `cliff-explosives` are **absent**; `sulfur`, `oil-processing` and `sulfur-processing` are present; `grenade` and
`military-2` are present only with `defence`.  The memo calls the item optional: it is, and it sits behind oil.  How the script throws
it (`LuaItemStack.use_capsule`, documented as "use the capsule item with the entity as the source, targeting the given position", or
creating the projectile entity of the same name) and how many capsules one crossing needs are **[unverified]** until a game test (slice E3).

### 3.2 Pieces outside the memo's list that the executor also needs

| piece | state | where | note |
|---|---|---|---|
| hand mining (`MINE`) | partial (bookkeeping) | `macro.lua` `MINE`, class `hand_mining_bookkeeping` | the same `mine_entity` primitive as clearing; walk to a patch, mine, return; low priority (decided) |
| repairs | missing, blocked | `macro_logistics.lua` repair step, class `repairs` | `docs/EXECUTOR.md` section 11.6: the manual repair "could not be driven from a script (`repair_state` of a player-less character does nothing)"; real only with construction robots, or if the character can be given a player (**[unverified]**) |
| turret placement | exists, scripted | `defence.analyse`, `defence.site` (`macro_defence.lua`), class `battery_planner` | a decider, not an abstraction of the physics (section 7.1) |
| character death and respawn | missing | `macro.lua` line 194, `docs/LEARNED_LOGISTICS.md` section 2.5 | executor respawn and a corpse test; step R5 |
| removing a machine (`REMOVE`) | missing | `move_drill`, `relocate_drill` (`macro.lua`) do it for free for drills only | action and mask belong to the spec variant (slice N) |

### 3.3 Corrections to the memo

The memo's table says the oracles are "(BFS belt router, furnace column, battery planner)".  Checked: the BFS and Dijkstra belt routes are
in `micro_oracles.py` (`bfs_path`, `BeltOracle.route`); there is **no furnace-column oracle** (level 14 is a stub that needs levels 10 and
12 first, `docs/MICRO_LEVELS.md` section 5); the battery planner is `macro_defence.lua`, part of the executor.  The arena oracles read
planes and a mask of a window and are labelled ORACLE ONLY (`docs/MICRO_ORACLES.md`): they are the algorithms to build from and the
references to test against, not code the real executor can call, because a real map has no 32 tile window.  Wave 1 said the oracles are
never used as the policy; under the new direction that sentence becomes: the arena oracles stay measuring instruments, and the solvers of
section 4 are the executor.
## 4. The shape of the scripted executor

Everything in this section is **[designed]**.

### 4.1 One interface, two implementers

A job is what `docs/LEARNED_LOGISTICS.md` section 3.3 and slice E already define: the strategist chooses `BUILD(kind)` (later
`CONNECT(item)` and `REMOVE(kind)`), the executor makes a site and a bill of materials, a skill acts on the window until it says `done`,
and the result is one record of the job log.  The skill sits behind two ops that E2 already has, `macro_job_obs` and `macro_job_step`
(`macro_skill.lua`, driven by `factorio_rl/skills/driver.py`), and acts in the arena's encoding: `(entity, x, y, direction)`, `remove`, `done`.

A scripted solver implements that interface in one of two ways: as `act(obs, mask)`, as the oracle stub does, or as
`plan(view, goal, stock) -> steps` that the driver plays out through the same two ops.  A plan holds two kinds of step.  *Placements*
are in the arena encoding, identical to what a learned skill emits, so the job log, the demonstrations and the replacement rule treat both
alike.  *Executor steps* are what the arena has no word for: `walk`, `take`, `give`, `mine`, `throw`, `wait`.  A learned skill replacing a
piece emits placements only; walking and hauling stay scripted until they have pieces of their own.  "Replace piece P" therefore means:
the solver of P is swapped, and the interface, the job log and the header stay.

The solvers are new code in `factorio_rl/solvers/`.  They generalise the algorithms of the arena oracles; they do not import
`micro_oracles.py`, and it does not import them in this wave.  Equivalence tests tie the two (slice H).

### 4.2 Reading the world

The arena's planes (`planes.lua`, a window of at most 32 x 32) are right for a skill and too small for a router.  The executor gets a
second read op, `macro_world` (new, in `macro_world.lua`, slice E3; it also returns the wells of crude oil, issue 44 E2: EXECUTOR.md 15.7; while a builder job walks the character, no flat BUILD, pole healing or drill relocation runs): for a rectangle of up to 128 x 128 tiles it returns one class per
tile: `free`, `water`, `cliff`, `tree`, `rock`, `ore`, `own` (with the entity type), `foreign`, `enemy`, `unexplored`.  The classes come from
the game: water from the tile collision (`macro_plan.lua` already counts `collision_mask = "water_tile"`), the rest from
`find_entities_filtered` by `type`.  The grid is a plan, not a verdict.  Legality of every placement is asked from the game when the step
runs, with `can_place_entity`, as the arena asks for its masks (compared with fresh calls for more than 270 000 mask bits,
`docs/LEARNED_LOGISTICS.md` section 1.2).  A step the game refuses ends the plan; the driver asks the solver to plan again from a fresh
read, up to a configured number of times, and then the job ends `failed` with the reason in `fail_reason`.

Python plans and Lua executes.  A solver is then a pure function of a grid, a stock and a goal, so every solver has pure tests on
synthetic grids and the game tests only have to show that plans execute and that the grid matches the game.

### 4.3 The router and its cost switches

One router, several movers.  A mover is a profile read from the prototypes: belt (four headings, turns, an underground pair of the
prototype's `max_distance`, 5 in the dump), pipe (pipe-to-ground, `max_underground_distance` 10, the adjacency rule), pole (wire reach and
supply area per pole kind), rail (a later wave).  The search is Dijkstra over (tile, heading) and, for movers with an underground, over
(tile, heading, layer); `BeltOracle.route` is the model.  The price of a step is the material value of what it places (the raw-material
weights of `GameData`, the weights `tech_value` uses) plus `lambda` times the builder seconds it costs (mining a tree or rock on the tile:
mining time over mining speed; walking is the same for every route and is left out).  `lambda` is one exchange rate between a raw-material
unit and a builder second, a parameter of the executor and a **[guess]**: results are reported at several values, never at one hidden
value, and it may later come from measurement (the factory's output per builder second).

Terrain enters as prices, not walls, and that is how the memo's cost switch is written:

| class | belt or pipe | pole (wires span gaps) |
|---|---|---|
| free | step price | step price |
| tree, rock | price of mining it (time; the yield credited at its raw value) | same |
| water | impassable; an underground pair may cross | the wire may span it (wire reach); poles stand on land |
| cliff | impassable while the stock of `cliff-explosives` is 0; else the price of one capsule (the raw value of its recipe closure from `GameData`, plus the throw) | same |
| ore | priced up: it blocks future drills (ore edges) | same |
| foreign or enemy structure | impassable | impassable |
| own entity | a belt may go under an own belt; otherwise impassable | impassable |

The cliff switch is data, not code: the capsule price is infinite while the stock (inventory plus stores) is below what the crossing
needs and finite otherwise, so the router takes the detour or the capsule by price alone.  The strategist's only decision is whether
explosives are worth making, the kind of decision it already learns.  A crossing is priced as one capsule per cliff entity on the path
(**[guess]**; the dump gives a destroy radius of 1.5 and cliff pieces on a 4 x 4 grid) until a game test measures capsules per crossing.

### 4.4 Where each number comes from

| quantity | source | status |
|---|---|---|
| running speed 0.15 tiles/tick, build and reach distance 10, mining speed 0.5, resource reach 2.7, 80 inventory slots | dump, `character` | **[measured]** (read 2026-12-02) |
| stack sizes, recipes, raw-material weights | `GameData` | **[measured]** |
| mining time and yield of trees and rocks | dump, `tree`, `simple-entity` | **[measured]**; the time is charged by the executor, `mine_entity` is instant (`tools/apidoc.py`) |
| inserter 0.857, burner inserter 0.790, long-handed 1.250, fast 2.500 items/s; yellow belt 15.0 items/s; underground gap 4 tiles | slice A, `docs/MICRO.md` section 13.1 | **[measured]** in the game |
| underground belt distance, pipe-to-ground reach, pole wire reach and supply area | dump | **[measured]** |
| capsule radius, range, recipe and technology | dump | **[measured]** |
| capsules per cliff crossing | game test, slice E3 | **[unverified]** |
| walked path length against straight line | the game's pathfinder in slice E3 | to be measured |
| game time of one placement (`place_ticks`) | executor parameter; E2 reads `S.cfg.place_ticks` | **[guess]** (open question 2) |
| `lambda`, builder second against raw-material unit | executor parameter | **[guess]** |
## 5. The scheduler for jobs, trips and strategist steps

What exists.  In E2 a job has a clock: every action advances `J.clock` by `place_ticks`, and after every strategist step
`SkillDriver.advance` issues the actions the clock allows (`factorio_rl/skills/driver.py`); `skill.busy_seconds` estimates the seconds
until the builder is free from the steps left (`macro_skill.lua`).  The strategist's own steps last what `MacroCodec.action_duration`
says (`DUR_BUILD` 120 ticks, `DUR_CRAFT` 30; `factorio_rl/spec.py` lines 36 - 42).  `RawObs.builder_busy` exists and the simulator
fills it with zeros (`factory_sim.py`, `raw()`).

**Is it simpler with a scripted executor?  Yes, in three ways.**

1. *A plan is complete when the job begins*, so its duration is known when it begins: the sum of the step durations (walk = path length
   over running speed; mine = mining time over mining speed; place = `place_ticks`; hand crafts run in parallel with walking).  Only a
   failure or a death shortens it.  `builder_busy` is exact, the BUILD mask is exact, and a learned skill, whose duration is not known in
   advance, reports an estimate through the same field.
2. *No decision per placement* is needed during the job, so a replayed plan gives the same game.  (The RCON cost per action is not the reason:
   a call costs about 0.06 ms, `docs/LEARNED_LOGISTICS.md` section 3.3.)
3. *The simulator mirrors it with one pending-job slot per environment* (section 6), because there is one builder.

**Proposal** (**[designed]**):

* One builder, one timeline, as decided.  Each step has a due tick computed when it becomes current.  The mod advances the timeline at the
  existing daemon period (`cfg.period`, 30 ticks): while `game.tick` has reached the due tick it executes the step (a placement after
  `can_place_entity`, a `take`, a `give`, a `mine`, a `throw`) and computes the next one.  A walk steers with `walking_state` from a handler that
  is registered only while a walk is current, so the character turns at tick granularity; whether steering works under the bridge's
  `ticks_to_run` stepping is checked by slice E3's first game test.
* `BUILD(kind)`, `CONNECT(item)` and `REMOVE(kind)` are accepted only while the builder is idle and return after an issue time like `CRAFT`'s
  (`DUR_CRAFT`, 30 ticks, queueing work), not after `DUR_BUILD`; the job then runs beside the factory (decided) and the strategist goes on
  with `WAIT`, `RESEARCH`, `CRAFT` and `LAUNCH`.  `MINE` is masked while the builder is busy, because it is the same character.  That `CRAFT`
  may go on while the character walks is the game's rule for a player; for a character without a player it is **[unverified]**.
* The strategist sees `builder_busy` in seconds (exact at begin) and, from the job log, the skill record per kind.
* *Housekeeping* (hauling, refuelling, restocking depots, rebuilding lost entities, from step R3) is the same kind of job, created by the
  executor and not chosen by the strategist.  Rule: when the builder is idle and the strategist started no job in its last step, take the
  oldest of (a) cells whose machines report no ingredients, no fuel or output full for longer than a threshold, (b) lost entities to
  rebuild, poles first.  Never preempt a running job.  Its time is inside `builder_busy`, so the strategist sees a busy builder; the simulator models its occupancy in section 6.
* Failures: a step the game refuses means re-plan, then `failed`; an entity of the job destroyed means `entity_destroyed`; the character's death
  means `character_died`, the queue is cleared and the executor respawns it (R5).  The statuses are those of `factorio_rl.trace.JOB_STATUSES`.
* An option for E3 to decide, not required: release the builder after the last step and let the flow-measurement window of the finished cell
  run passively, so the builder's cost of a job is its steps only.  It changes what `ticks` means in `logi-job/2`, so it is a format change
  for slices P and E3 together.

**What does not get simpler.**  With one courier and cells fed from depots, hauling is continuous work, and "which cells to visit in which
order within 80 slots" is a vehicle-routing problem.  The proposal does not optimise it: trips are planned per job (its bill) and per
housekeeping batch, nearest first.  The measure that decides whether this is enough is the courier's busy share of game time, from the job log;
the remedy for a saturated courier is belts (R4), not a cleverer route.  This is risk 18 in `docs/LEARNED_LOGISTICS.md` section 9.1.

## 6. How measured durations reach the simulator

**Source.**  `X.jobs.jsonl` of every real game, format `logi-job/2` (`docs/LOGI_EVAL.md` section 5.2, `factorio_rl.trace.load_jobs`): per job
the kind, `ticks`, `walk_ticks`, `walk_tiles`, `trips`, `placements`, `removed`, `items_spent`, `clearing`, `anchor_dist`, `store_dist`,
`machines_at_start`, `status` and `job_eta`.  E2's writer emits the record with `trips = 0` and `store_dist = 0` (`macro_skill.lua` line 240);
slice E3 fills them with real values.

**The table** (**[designed]**; new `factorio_rl/sim/durations.py`, built offline by `scripts/fit_durations.py`, slice M).  `DurationTable` is
indexed by kind `k` and by a bucket `b` of `machines_at_start`.  The simulator has machine counts and no geometry, and the distances that
drive walking grow with the base (the planner fills blocks around the spawn), so the log measures that growth and the dependence on distance
sits inside each bucket's distribution instead of being a second input.  Bucket edges are quantiles of the pooled logs, so every bucket has
jobs.  Per `(k, b)` it holds: the quantile function of `ticks` (33 quantiles, from the minimum to the maximum), the quantile function of
`job_eta`, the share of jobs that end `connected`, the mean `items_spent` vector, the job count.  Its header holds the hash of the job files,
the executor commit, the executor's piece table and the parameters it was measured under (`place_ticks`, `lambda`).  A bucket with fewer jobs than
a floor (a parameter) borrows from the nearest populated bucket of the same kind, and every such draw is counted and printed (`docs/LEARNED_LOGISTICS.md`
section 5.4).  Until real logs exist the table is a **prior**: it is computed by the same duration function that the trip planner (slice K) uses
to predict a plan, applied to anchors sampled from `SimConfig`'s ranges, and it is labelled `prior` in every header; it contains no typed constant.

**In `FactorySim`** (slice M; no per-environment loop anywhere):

* Today `ticks = np.asarray(s.action_durations, np.int64)` (`factory_sim.py` line 294) builds the static per-action tables `act_ticks`,
  `act_nsub`, `act_dt`, `act_end`.  Under the variant, a BUILD keeps its static entry, now the issue time.  The job's duration is not in
  that table: in `_apply_actions`, for the environments that started a build, one `torch.rand` per environment picks `u`; the bucket comes from
  a `bucketize` of the machine count; the duration is a gather and a linear interpolation over `ticks_q[k, b]` at `u`; success is `rand < p_success[k, b]`.
* One pending slot per environment, because there is one builder: `pend_kind[B]`, `pend_due[B]`, `pend_ok[B]`, `pend_items[B, I]`.
  `builder_busy` is `clamp(pend_due - t, min=0)`.  The bill is taken from stock at the start, as the real executor takes it at job begin.
* When the simulator clock passes `pend_due` (a mask over the batch inside the existing sub-step loop), the machine delta `act_mdelta[kind]`
  is applied where `pend_ok`, and the bill returns where not.  The sub-step machinery (`_stages`) is untouched because the action's own
  length stays static.
* The `skill_record` feature (`SKILL_RECORD` in `spec.py`: success, placements, items, ticks, jobs per kind) is updated from the simulator's
  own draws by an exponential average per (environment, kind), the same vector operations, and comes from the job log in the real backend.
* Housekeeping occupies the one builder (section 5), so the table has a term for it: for the kinds `haul`, `refuel` and `rebuild` it holds an
  arrival rate per machine-hour and a quantile function of `ticks`, from the same log.  In each sub-step, for the environments whose builder is
  idle and that started no job, one `torch.rand` against the arrival probability decides whether a housekeeping job takes the pending slot, and
  its duration is drawn as for a build.  `builder_busy` then includes it, and the courier's busy share comes out of the simulator as it comes
  out of the log.  Before real logs the rates are a prior from slice K's duration function.
* `REMOVE` and `CONNECT` need effects in the simulator, and the scripted strategist (slice O) needs them: slice M adds them (`REMOVE` returns
  a share of the bill and lowers the machine count; `CONNECT` draws from the rows of kind `connect`).  The codec's masks stay in slice N.
* `SimConfig` gets multiplicative ranges on duration and on success probability, so that the strategist is not fitted to one executor.  Their
  limits come from the spread between maps and executors in the logs, not from typed numbers.
* Default: `duration_table=None` keeps the present branch and no `pend_*` tensor exists; the pinned trajectory `PEACEFUL_FINGERPRINT` of
  `tests/test_sim.py` must stay equal, and a variant spec with no table plays the flat 120 ticks and says `flat_build_time`.
* The table's hash goes into checkpoint metadata and every header; the checkpoint loader warns on a hash mismatch, and the `SimConfig` ranges are
  recorded with it.  The table is not part of the spec fingerprint: it is simulator data, not MDP semantics.  The semantics (a BUILD returns at
  issue, `builder_busy` masks the next build) belong to the variant and its fingerprint (slice N).  This is a project manager's ruling, and it
  stands provided those semantics are in the fingerprint (section 10.1).

Calibration is the loop of `docs/LEARNED_LOGISTICS.md` section 5.3: rebuild the table from a fresh log and compare it with the table in use;
play the scripted strategist with the scripted executor and in the simulator on the same eight maps and compare hours to milestones, idle by
cause and entities per pack; where they differ, that is a finding.
## 7. Steps, and what is still virtual at each

### 7.1 How the header says it

`virtual_scope` has 27 classes (`factorio_rl.trace`: `FLOW_SCOPES` 11, `ABSTRACTIONS` 16).  A scripted executor puts a new question to that
list: a router that chooses the route is not a daemon that moves the item.  I propose to keep the 27 names and print them in three groups
(**[designed]**, slice P; open question 1):

* **physics classes** (21): the game would do it differently.  The 11 flow scopes (`ingredients`, `products`, `drill_output`, `fuel`,
  `boiler_water`, `steam`, `lab_packs`, `silo_parts`, `ammunition`, `repairs`, `depot_hauling`) and `flat_build_time`, `free_clearing`,
  `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`, `hand_craft_from_stockpile`, `stock_caps`,
  `pole_healing`, `stockpile_hub`;
* **scripted deciders** (5): a script chooses, the game runs what was chosen: `planner_site_choice`, `port_selection`, `oracle_skill_stub`,
  `battery_planner`, `pole_lattice_wiring`;
* **the accepted rule** (1): `character_only_courier`, which the owner accepted ("the character is the courier ... as a human plays the
  early game").

**The audit's minimum has to follow the step.**  `trace.min_virtual_scope` is keyed on the spec only: for any `logistics` variant it requires,
among others, `free_clearing`, `character_indestructible`, `hand_craft_from_stockpile`, `stock_caps` and `stockpile_hub`.  A game at R2 to R5
that declares fewer classes would fail the audit although its game is more realistic.  A minimum keyed on (spec, executor step) is needed
(**[designed]**).  Owner: slice P, in `trace.py` and `scripts/audit_trace.py`, with the table of section 7.2 as its content; E3's `derive_virtual`
supplies the step the game ran at.  A game that declares more than the minimum passes; one that declares fewer fails.

The header also prints the executor's **piece table**: for each of cells, short belts, long connect, poles, fuel feed, site choice, trips,
clearing and turret placement, `scripted` or `learned:<checkpoint hash>`.  A result that does not print it is not a result.

### 7.2 The steps

R1 is wave 1's slice E once merged; R2 to R6 are new.  "Declared" means named in `virtual_scope`.

| step | delivered by | what is real afterwards | physics classes still declared | deciders declared |
|---|---|---|---|---|
| R0, today | - | nothing | all 21 (the stage 0 row assumes all 27 classes, `docs/LOGI_EVAL.md` section 7) | `planner_site_choice`, `pole_lattice_wiring` (`battery_planner` with `defence`) |
| R1, stage 1 partial | slice E merged, P | one cell kind (`stone-furnace:iron-plate`) as a job with real inserters; walking charged, then a teleport | the minimum of `docs/LOGI_EVAL.md` section 6: `depot_hauling`, `fuel`, `boiler_water`, `steam`, `lab_packs`, `silo_parts`, `free_clearing`, `hand_mining_bookkeeping`, `character_indestructible`, `hand_craft_from_stockpile`, `stock_caps`, `stockpile_hub` (12; with `defence` also `ammunition`, `repairs`, `pole_healing`); and, for every kind not built by a job, `ingredients`, `products`, `drill_output`, `flat_build_time`, `free_drill_moves`, `inventory_bonus` | `planner_site_choice`, `port_selection`, `oracle_skill_stub`, `pole_lattice_wiring` (`battery_planner` with `defence`) |
| R2, a real builder | E3 | the character walks a real path, carries 80 slots, takes from and gives to chests, mines trees and rocks with time and yield, can die and respawn; the builder timeline of section 5 | R1's list without `free_clearing`, `hand_craft_from_stockpile`, `inventory_bonus`, `character_indestructible` | as R1 |
| R3, the first realistic game | E4, J, K, M, N, O | every solid-item kind (furnaces, assemblers, labs, drills, silo, turrets) is a scripted inserter cell with depot chests; the courier hauls, refuels and restocks; `REMOVE`; durations from the job log | `boiler_water`, `steam`, `hand_mining_bookkeeping`, `stock_caps`; `ingredients`, `products`, `drill_output` and `flat_build_time` for the fluid kinds that stay flat jobs (pumpjack, pump, boiler, engine; the refinery and the chemical plant have solid inputs and outputs, so their solid ports are real cells and only their fluid ports are flat); `fuel` for boilers until R4 (R3 refuels burner machines and furnaces); with `defence` `repairs`, `pole_healing` and `ammunition` for the flamethrower turret's fluid part.  `stockpile_hub` is dropped at R3 (**[designed]**, a departure from section 2.2 of `docs/LEARNED_LOGISTICS.md`, which removes it at stage 2): from R3 the stock is chests that the courier walks to, with real trips, so no hub moves items for free | as R1 |
| R4, belts, pipes, routed poles | E5, H, Q, R | `CONNECT(item)`; belts, undergrounds, splitters and pipes between cells; offshore pump, boilers and engines by real fluids; poles routed by the pole mover; rebuild jobs for lost entities; the cliff switch | `hand_mining_bookkeeping`; with `defence` `repairs`; `stock_caps` unless slice N's caps-off setting exists (below) | `planner_site_choice`, `port_selection`, `oracle_skill_stub` (`battery_planner` with `defence`) |
| R5, no virtual physics class | E6 | hand mining by the character (`mine_entity` loop); nothing else left | none without enemies; with enemies `repairs`, unless the executor does not repair (below) | as R4 |
| R6, robots | a robots wave | construction robots repair; logistic robots carry | none | as R4; `character_only_courier` no longer holds for what robots carry |

**The first realistic game the strategist can run in is R3**, with real costs (walking, hauling, 80 slots, real clearing, jobs that take tens
of game seconds) and a courier economy that is the early game of a human player.  It cannot launch honestly: crude oil, water and steam are
still the daemon's, which the header says.  **The first step with no virtual physics class is R5, in a game without enemies, provided slice N's caps-off setting exists.**  With enemies
on, which every full game has by the owners' decision, it is R6 by the strict reading, because `repairs` cannot be driven for a character
without a player (section 3.2).  R2 and R3 stay under `defence` and enemies as the owners decided; the deciders never leave the header until a
learned piece replaces them by the rule of `docs/LEARNED_LOGISTICS.md` section 3.7.1.

**An earlier honest path for repairs** (open question 3).  The executor can simply not repair: a damaged entity stays damaged, and a destroyed
one is rebuilt by the rebuild jobs of R4.  The `repairs` counter is then 0 and the class need not be declared, because nothing is moved or healed
for free.  "No virtual physics with enemies" then arrives at R5 instead of R6.  The price is a factory that decays under attack more than a
human's, which the header does not hide: the game is labelled "no repairs".  Whether this counts as real is for the owners.

**Stock caps.**  `stock_caps` is a `MacroCodec` rule that only slice N may change.  **[designed]** N adds an opt-in caps-off setting with its own
fingerprint, used from R4 when stock is chests.  Without it `stock_caps` stays declared through R5, and the claim of R5 reads "no virtual physics
except `stock_caps`", which is not "none".  The default spec keeps its caps.

R3 and R4 are built in parallel (the two routes share nothing except the executor core, E3).  R3 is the quicker to a realistic game
because it needs no router; R4 is the one that scales.  The first R3 games say how busy the courier is, which decides how much R4 is
needed before the strategist trains in earnest (section 10.1, ruling 1).
## 8. The next wave, cut into slices

All of this is **[designed]**.  Style and rules as the wave 1 table of `docs/LEARNED_LOGISTICS.md` section 8: no two concurrent slices own a file;
the slices that share files (E3 to E6) run one after the other.  The slice letters continue after wave 1's A to G, with I and L left
out so they cannot be misread.  Every slice reports test counts before and after, pure and game, and says what it could not run.  The
baseline is the ledger's last count: 311 pure tests and 48 micro game tests (the 2026-12-02 R2 row); re-count before starting.

### 8.1 Order

| slice | what | owns | depends on | can start |
|---|---|---|---|---|
| H | world grid, router, cost model | `factorio_rl/solvers/{__init__,grid,costs,router}.py`, `factorio_rl/gamedata/model.py` (additive; only H edits it, J and N read it), `tests/test_solvers_router.py`, `docs/SOLVER_ROUTER.md` | none; first commit is the `WorldGrid` and `Mover` interface | now |
| J | cell solvers and layout | `solvers/{cells,layout}.py`, `solvers/data/rates.json`, `tests/test_solvers_cells.py`, `docs/SOLVER_CELLS.md` | H's interface | after H's first commit |
| K | trips, inventory, clearing, step durations | `solvers/{steps,trips,clearing}.py`, `tests/test_solvers_trips.py`, `docs/SOLVER_TRIPS.md` | H's interface | after H's first commit |
| M | measured durations in the simulator, `REMOVE` and `CONNECT` effects in `FactorySim`, the housekeeping occupancy draw | `sim/factory_sim.py`, `sim/durations.py`, `scripts/fit_durations.py`, `tests/test_sim.py` (additions), `tests/test_sim_durations.py`, `docs/SIM.md` | K's `duration()` (or a stub with its signature until K lands); N for the mask in the integration test | now, with a stub |
| P | evaluation: header groups, replacement test, per-step minimum of `virtual_scope` | `scripts/logi_eval.py`, `scripts/logi_compare.py`, `trace.py`, `scripts/audit_trace.py`, `tests/test_logi_eval.py`, `tests/test_trace.py`, `docs/LOGI_EVAL.md` | none; E3's `derive_virtual` for the integration | now, with the per-step minimum of `virtual_scope` |
| E0 | probes: the game facts that are unverified | `tests/test_probes_real.py` (a new game-test file, nothing shared) | none | now |
| E3 | executor core: real builder | the macro mod modules, `macro_world.lua`, `macro_exec.lua`, `real_backend.py` (all but N's functions `_SCALARS`, `raw()` and `_parse()`; E3 gives N the field list and does not edit them), `factorio_rl/skills/`, `tests/test_skill_job.py`, `tests/test_real_macro.py`, `tests/test_exec_real.py`, `docs/EXECUTOR.md` | slice E merged; K's `steps.py`; E0's findings | after E merges |
| N | spec variant: `REMOVE`, bill, builder-busy, `belts`, `cliffs`, a caps-off setting | `spec.py`, `real_backend.py` (`_SCALARS`, `raw()`, `_parse()` only), `train_macro.py`, `scripts/play.py`, `scripts/eval_real.py`, `tests/test_spec.py`, `docs/MACRO_SPEC.md`, `DESIGN.md` section 10 | the `spec.py` parts: none (can start now); the `real_backend.py` parts and `scripts/play.py`: slice E merged and E3's field list.  N is the only owner of those functions and of `play.py`; a flag E3 needs in `play.py` is added by N on E3's request | `spec.py` now, the rest in sequence after E3, before E4 |
| O | scripted strategist under the variants | `baselines/scripted.py`, `tests/test_scripted.py` | N | after N |
| E4 | every solid-item kind as a scripted cell, housekeeping, `REMOVE` | E3's files | E3, J, K, N | after them (R3) |
| Q | fluid solvers | `solvers/fluids.py`, `tests/test_solvers_fluids.py`, `docs/SOLVER_FLUIDS.md` | H | after H's first commit |
| R | `CONNECT` solver: ports, trunks, runs | `solvers/connect.py`, `tests/test_solvers_connect.py`, `docs/SOLVER_CONNECT.md` | H, J | after J |
| E5 | belts, pipes, routed poles, cliff crossing in the real game | E3's files | E4, H, Q, R, N (the `belts` variant) | after them (R4) |
| E6 | real hand mining | E3's files | E5 | after E5 (R5), low priority |
| T | arena-engine gaps (recipe interface, share-of-window reward, arena larger than the window, per-sink counters) and the levels that need them | `envs/micro_env.py`, `micro.lua`, `micro_levels.py`, their tests and docs | none for the engine gaps (project manager's ruling, 2026-12-02); skill training itself is deferred behind the scripted executor | engine gaps: **now**; training: deferred |
| U | strategist training against the real costs (memo point 4; the two old wave 2 items "first strategist under `inserters` and `belts`") | `train_macro.py` runs, `docs/PPO.md` | R3 games, M with real logs | **deferred** |
| V | re-fit of the attack model on real games with enemies (`docs/LEARNED_LOGISTICS.md` section 5.1; risk 14) | `sim/threat.py`, its tests | R3 games with enemies | **deferred** |

**Start order.**  Can start now: H; P with the per-step minimum; M with stub durations; the `spec.py` parts of N; E0 (probes); T (arena-engine
gaps).  After H's first commit: J and K.  After N: O.  Everything that touches `real_backend.py` or the mod waits for slice E to merge: E3, then E4.
The critical path to R3 is: slice E merged, then E3, then E4; H, J, K, M, N, O, P run meanwhile.  R4 follows from H, Q, R finished in parallel
with that path and E5 after E4.

### 8.2 The slices

**H, world grid and router.**  *Goal.*  The `WorldGrid` of section 4.2 (a class per tile plus an own-entity layer), the movers of 4.3 (belt,
pipe, pole) read from the prototypes, the price model, and a Dijkstra router; runnable without a game.  *Why.*  The arena routes cannot be
called on a real map; the memo asks for "a general belt and rail router with cost switches".  *Done means.*  Pure tests: mover numbers
equal the dump (underground 5, pipe-to-ground 10, pole reaches); the cliff switch (stock 0: detour or no route; stock enough and the detour
dearer than a capsule: the route crosses and lists its capsules; detour cheaper: it detours; ties break deterministically); water is crossed
only by an underground pair within reach, poles span it; an own belt is crossed by an underground; a route never stands on one tile twice
and never faces a belt into itself (the level 9 loop of the ledger's R2 row); a pole line equals the lattice A* in length or is shorter.
Game test (`factorio`): on the observations of 2 048 arenas each of levels 8a, 8b and 9 the router's piece count is never
longer than `BeltOracle`'s at `hop_cost=1` (the router may start with an underground at the source, the oracle cannot, so it can be shorter by up to one hop; equality is not required), and on level 5 the pole count is at most `PoleNet`'s.  The time per 100-tile route
on 256 x 256 and 512 x 512 grids is reported.  *Status (wave 2):* built on branch `wave2-slice-H`; interface, results and gaps in `docs/SOLVER_ROUTER.md`; the game tests are not written yet.  *Out of scope.*  Executing anything; rails (a later wave); splitter lane logic (slice R).

**J, cell solvers.**  *Goal.*  `plan_cell(kind, site, ports, grid, stock)` for every kind whose recipe has solid ingredients and
products: the machine, an input inserter per ingredient with the count from the recipe rate over the measured inserter rate (long-handed
where the layout needs reach), output inserters, depot chests as sources and sinks (R3) or belt ports (R4), the cell's own poles where
the lattice does not cover it, a fuel inserter for burner machines, and the area to reserve with a corridor on the open side.  Kinds: stone
and steel furnace, assembling machines by recipe from `GameData`, lab, mining drill with chest, gun turret feed, silo inputs.  *Done
means.*  Pure tests: every solid-recipe kind of the default and `inserters` specs gets a valid plan on an empty 24 x 24 grid and on 100
random grids with trees, water and ore (no shared tile, every pickup and drop tile from the prototypes lands on the machine or the port, every
electric entity is covered); the inserter count equals ceil(needed rate / measured rate) from the data file `solvers/data/rates.json`, which holds the measured rates with their source (`docs/MICRO.md` section 13.1); the reserved rectangle contains every placement.  Game test: for `stone-furnace:iron-plate` the plan is valid and has no more entities and no more inserters than `Level4Oracle`'s, on 256 stored level 4 observations.  *Out of scope.*  Belts and pipes between cells; fluid machines (Q); executing. *Status (wave 2):* built on branch `wave2-slice-J`; interface, rules, measurements, the real bill table for `bill: v2` and the gaps are in `docs/SOLVER_CELLS.md`. On synthetic arenas of the arena engine's generator (seed 3) the planner is valid and equal to the optimal Level4Oracle on 256 of 256 and to Level12aOracle on 128 of 128; 122 solid kinds of the real dump get plans, 10 fluid-only kinds are refused for slice Q; nothing here has run in the game.

**K, trips, inventory, clearing.**  *Goal.*  From a bill of materials, an inventory (80 slots, stack sizes from `GameData`), stores and a
site: ordered `walk`, `take`, `mine`, `give` and placement steps, each with a duration from the prototypes (`duration(step)`, the function
the prior table of section 6 also uses); clearing steps for the trees and rocks in a footprint with their yield; placements ordered so the
character stays within reach 10; a housekeeping batch nearest first within 80 slots.  *Done means.*  Property tests: no trip carries more than
80 slots; everything taken is placed or given back; clearing of one tree is 1.1 s, a `big-rock` 4 s, a `huge-rock` 6 s with the dump's yields
(hand-worked in the test); durations are monotone in distance and in the bill; deterministic; the gap of nearest-first to the best order is
measured on 200 random cases of at most 7 stops and reported, not asserted.  *Out of scope.*  The game's pathfinder (E3); optimising the route.  *Status (wave 2):* built on branch `wave2-slice-K`; the step model, its numbers and their sources, the examples and the measured gap are in `docs/SOLVER_TRIPS.md`; the walking and mining facts of the E0 probes are in `factorio_rl/solvers/data/walk_mine.json`; `duration(job)` is `factorio_rl/solvers/trips.py`; no game test is written.

**M, durations in the simulator.**  As section 6.  *Done means.*  With `duration_table=None` the default simulator is bit for bit as before:
`PEACEFUL_FINGERPRINT` of `tests/test_sim.py` is equal and a stored batch of `RawObs` is identical; with a hand-made table the sampled
durations follow its quantile function (exact check at fixed seeds), the machine appears at `pend_due` and not at the start, a failed draw
returns the bill, `builder_busy` equals `pend_due - t`; borrowing from a neighbour bucket is counted; `fit_durations.py` on synthetic
`logi-job/2` files recovers the distribution that generated them; at 4 096 environments a step with the table costs within a stated factor of
a step without (reported), and no code path loops over environments.  *Out of scope.*  The codec's mask (N); real logs (E3, E4).
**P, evaluation.**  *Goal.*  (0) The per-step minimum of `virtual_scope` of section 7.1: `trace.min_virtual_scope` keyed on (spec, executor step), whose content is the table of section 7.2, with E3's `derive_virtual` supplying the step; a game that declares fewer classes than its step's minimum fails the audit.  (1) The three-group header and the executor piece table (`pieces` in `X.logi.json`).  (2) `scripts/logi_compare.py`, the
replacement test of `docs/LEARNED_LOGISTICS.md` section 3.7.1 on two sets of games: reliable share with Wilson bounds, paired cost differences with
a bootstrap over games, the guard figures, and "no verdict: not enough jobs" under the floor.  (3) Job types in the log (`build`, `connect`,
`remove`, `haul`, `refuel`, `rebuild`) and the courier's busy share, which needs a `logi-job/3` agreed with E3.  *Done means.*  Tests on synthetic
job logs for equal, better, worse and too-few cases; the bootstrap is seeded and repeatable; every existing trace gives byte-identical output
(the four stage 0 figures unchanged); the audit still refuses an undeclared daemon move.  *Out of scope.*  Running games.

**E0, probes.**  *Goal.*  One new game-test file, no shared files, that settles the unverified facts: `walking_state` steering for a player-less character, also under `ticks_to_run` stepping; `LuaSurface.request_path` under paused stepping; hand crafting while walking; the corpse and its contents after the death of a player-less character; `mine_entity` and `mining_state`; `can_reach_entity`; whether a character with a player can be created in the headless server (the probe of open question 3).  *Done means.*  Each probe is a game test that prints what it found and passes either way, and a short result table is written to `docs/EXECUTOR.md` by E3 (E0 does not edit it).  *Out of scope.*  Fixing anything the probes find.

**E3, executor core.**  *Goal.*  `macro_world`, a real walk, the real inventory and stores, real clearing by `mine_entity`, death and
respawn (they go together with the inventory: `docs/LEARNED_LOGISTICS.md` section 2.5), the builder timeline and exact `builder_busy`
(section 5), the job log with real `walk_ticks`, `trips`, `store_dist`, `clearing`, `derive_virtual` for R2.  The game facts that are **[unverified]** are settled first by slice E0; E3 starts from its findings.  *Done means.*  Game tests: the grid equals the game on 64 x 64 windows of three maps
(and of a map generated with `cliffs=True`); a walk of N tiles takes within 5 % of path length over 0.15 tiles/tick; a tree is charged 1.1 s (the executor charges it like `place_ticks`; `mine_entity` is instant) and yields
4 wood in the inventory; the inventory never exceeds 80 slots and a take beyond reach 10 is refused; the job log equals hand-measured values;
the declared scope of an R2 game is the table's; with the flag off every test of `tests/test_real_macro.py` passes with identical results.
*Out of scope.*  Other cell kinds, belts, pipes.
*Status (the builder core of E3, built on branch `real-builder-e3`; `docs/EXECUTOR.md` section 15, `factorio_rl/exec_world.py`, `factorio_rl/exec_builder.py`, `macro_world.lua`, `macro_builder.lua`).*  The brief for this first part of E3 was narrower than the
text above: **a furnace cell built by walking, mining and placing in the real game, planned by the solvers**, opt-in (`RealConfig.builder`, `scripts/play.py --real-builder`).  What it does: `macro_world` and the grid; the cell solver and
the trip solver plan on that grid; the character walks (`walking_state`), mines (`mining_state`) and places; the job record carries planned against actual ticks per phase.  What it does not do, which this section's list for E3 still asks for:
the real inventory with 80 slots and stores (the stockpile stays the character's 20 000-slot inventory; `take` and `give` cost ticks), death and respawn, real clearing for the flat builds, `derive_virtual` for R2.  So **the
game stays step R1 in the audit and drops no scope** (an R2 claim needs `free_clearing`, `hand_craft_from_stockpile` and `character_indestructible` dropped).  Game facts that differed from what the solvers assume: the character stands
off the tile centre (the game measures reach to the nearest point of the entity's box, so the mod now asks the game's own `can_place_entity`), trees stop a walk through a tile centre, a scripted placement has no time of its own (the 30 ticks are charged; `place_ticks` is a parameter).

*Issue 15, not done:* the `cleared0` item.  The branch cannot be reached: `refresh_plans` runs in the same tick before `prepare_site`, so the planner already refuses a site with an enemy `character` on it (ten positions tried, `held` stayed 0) and no test fails on the old code.  A change there would also stop crediting an abandoned site's rocks to the job while they stay in the global cleared counter, so the audit's stone allowance (capped by the job log's rocks) could refuse an honest enemy game.

*Open R2 items of the builder core (next slice, not started):* (done by issue 44, EXECUTOR.md 15.7: the displacement threshold of 0.5 tiles per tick in every phase, and no flat BUILD, pole healing or drill relocation while a job walks); **next slice, not started:** a builder-busy MASK for flat BUILDs in the real game (BUILD unavailable while the builder walks, as the simulator's `builder_jobs` variant does; better than the refusal, which costs about 1.6 % of the packs and a counted `builder_busy` per delayed BUILD; it touches the codec and the real backend's raw observation, so it needs the co-owner), a natural-forest test whose window really has trees (seed 100 with trees 4.0 gave only 3 tree tiles in the window), and `relocate_drill` with a real depleting patch (the drill test of issue 44 takes the ore away by script); the undo of poles on a failed job (poles stay standing and count as spent); game tests with a cliff, big and huge rocks, water on the route, a failure after placements with conservation of items, save and load in the middle of a job; (done by slice trees-as-obstacles, EXECUTOR.md 15.4: trees as boxes at their true positions, `grid_from_reply` marking every tile a box covers, a game test with natural trees; the 0.40 forest connects 10 of 10 with no unstick and no reactive mining, the trace meta's `real_builder` records `tree_walk` `"boxes"` and games before and after are different groups for the audit and `logi_compare`); the 128-tile window cap; a shared `on_tick` dispatcher; a hand MINE that ran during a builder job (decisions 148 to 149 of the one-hour game).

**N, the spec variant.**  *Goal.*  `REMOVE(kind)`, the bill-of-materials clause of the BUILD mask (the ledger's follow-up to slice F), the
builder-busy mask (BUILD, CONNECT, REMOVE and MINE off while busy; BUILD returns at issue time), `CONNECT(item)` for R4, `logistics="belts"`
with the underground belt, the splitter and the pipe-to-ground, an opt-in caps-off setting for `stock_caps` (section 7.2), and an opt-in `cliffs` flag that adds `explosives`, `barrel`,
`cliff-explosives` and the technologies `explosives` and `cliff-explosives`, with kinds and recipes derived from `GameData`; without `defence` the technology closure of `cliff-explosives` must also bring in what its prerequisites and its recipe need (the review names `military`, `military-2` and `grenade`, and the barrel from `fluid-handling`, already in the default spec; the test computes the set from `GameData` and compares, with no typed list).  Each has its own
fingerprint.  *Done means.*  The five checks of `docs/LEARNED_LOGISTICS.md` section 6: `MacroSpec().fingerprint` is 55897a13be6c as before,
`encode` and `action_mask` identical on a stored batch with each flag off, `PEACEFUL_FINGERPRINT` equal, an old checkpoint loads and plays,
new `RawObs` fields zero by default; the new vocabulary equals the closure computed from `GameData`, with no typed item list beyond the names
of the technology and the capsule; mismatched backends are refused; a test that with `cliffs` on and `defence` off the closure contains every prerequisite technology and recipe ingredient of the capsule, and that with `cliffs` off the vocabulary is unchanged.  *Out of scope.*  The executor's side (E3, E4, E5).

**O, the scripted strategist.**  *Goal.*  `ScriptedStrategist` plays under the variants: waits while the builder is busy, issues `REMOVE` and
`CONNECT`, and decides whether to make explosives when a cliff crossing is worth it.  *Done means.*  Default behaviour byte-identical (the existing
tests); under the variant in the simulator with a prior table it reaches the first running lab on 4 seeds, counts named; the real run is E4's.

*Status (slice O, built; `factorio_rl/baselines/scripted.py`, `tests/test_scripted_jobs.py`).*  What the strategist now does, and what it does not:

* **Simulator, `remove` + `bill` + `builder_jobs`** (`FactorySim` with `DurationTable.load()`): before a BUILD it crafts what the cell's bill lacks with CRAFT
  actions (the bill is `spec.kind_bill`; the planner would craft it inside the job, which lengthens the job and blocks the builder); it issues BUILD and
  REMOVE only when `builder_busy` is 0 and `pending_job` is idle, otherwise it crafts ahead, researches, launches or waits (a 10 s WAIT while the job
  has under 90 s left, not a 60 s one), and never re-issues a pending job; a kind whose `skill_record` has at least 3 jobs and a success share under 0.5 is tried
  once per 900 s; REMOVE is used for one case only (every slot of a resource taken, ore left in the ground, the standing drills reaching under half a
  slot's ore: the weakest removable drill goes, so that a drill that reaches the whole slot can stand there).  It never issues CONNECT (no belts logic yet).
* **Caps** are the codec's: `ScriptedStrategist._cap` reads `MacroCodec.caps(machines)`, so `caps_off` is honoured; the hardcoded 120 s of `_Tables` is gone.  The
  other two numbers that looked like caps are planner horizons, not codec knowledge: `ammo_seconds` (120 s in which missing magazines are to be produced) and `missing / 120.0`
  (trigger-technology items produced within 120 s) are rates the plan asks for, unrelated to when machines stop outputting.
* **Real game, `--logistics inserters` (step R1), opt-in with `scripts/play.py --job-materials` (`ScriptedConfig.job_materials`, off by default until a 20 h job-play game launches, `docs/EXECUTOR.md` 14.4)**: for the kinds the real backend runs as jobs (the furnace kinds of the entry tier, derived from `GameData` and `spec.item_value`:
  the stone furnace; steel and electric furnaces are flat builds) it crafts the **spec's bill** before the BUILD and does not start such a BUILD while `builder_busy > 0`
  (nor while `pending_job` names a job).  If an item of the bill cannot be hand-crafted yet (no `electronics`), it builds flat at once; if the bill is not complete after `bill_patience` = 90 s, it builds flat as before (the patience restarts with every BUILD of the kind: `_build` drops `bill_t0`, flat builds included).  The chest role of the claim is the bill's one container (`bill_wcols[bill_w_chest]`, the wooden chest), so a wood shortfall for the chests is mined at once, as under bill v3, instead of being left to `_hand_mine` (issue 61).  A pole's wood is mined at once the same way (`obtain(..., mine=True)` on the pole path, job play only, the same helper `mine_now`): left to `_hand_mine`, which reads only the first blocked shortfall of the decision, it was never mined while an earlier candidate lacked something else; in PR #70's real games (hand window and fair shares on) a pumpjack short of steel held the steel furnace short of a pole short of wood from 1.1 h to the 14 h cap at seeds 700 and 800; with the fix those 8 games launch 8 of 8, seeds 700 and 800 at 4.32 and 4.46 h, the other six within 0.04 h of before (pinned by `test_real_game_a_wood_shortfall_for_a_pole_is_mined_at_once`).  A version that also restarted the claim with a `bill_skip` window was built, measured and withdrawn: the patience already resets.  **The two bills disagree** (read from the code): the spec's bill of a stone furnace (v2; v1 had a third, fuel inserter) is 1 furnace + 2 inserters + 2 wooden chests, the real job takes the level-4
  task's inventory, 1 stone furnace + 2 inserters + 1 wooden chest (the depot chest is the arena's scenery chest, granted).  The bridge is the superset: the strategist crafts the spec's
  bill, the job finds its 2 + 1 in stock and 1 chest stays in the stockpile (a standing reserve of one chest, not a cost per furnace: the next bill needs 1 more
  chest, which is what the job takes; since bill v2 the inserters match exactly).  `--job-materials` in the real game therefore now crafts 2 inserters per stone-furnace job instead of 3: `kind_bill` changed for burner crafters in every spec (not fingerprinted, because it is read only by this opt-in path and by `bill`).  What this costs is a chest more at every moment: the wood.  The late flat builds once blamed on the wood near the base being gone (the 3 h game of
  seed 100: from 2 h) were the claim waiting its 90 s for wood that nothing mined (issue 61: on 8 maps MINE(wood) still yields 33 to 36 wood a time after every burst); the chest role above mines it at once.
  The two numbers should come from one place (the level's `TaskSpec` through `RealConfig.job_level`, or a `bill` setting that the real backend reads); that is a change of the real backend, not made here.
* **`--bill-idle-patience` (opt-in, `ScriptedConfig.bill_idle_patience`, with `--job-materials` only; off by default).**  The 90 s of `bill_patience` above count from the first decision that found the bill short (`bill_t0`), and `claim_bill` runs before the check that holds a job's BUILD back while the builder is busy.  So the patience also runs out while the BUILD could not be issued anyway: when the builder becomes free the BUILD goes out flat at once, often with its bill's crafts still in the hand queue.  With the setting, the patience counts from the later of `bill_t0` and the builder's last busy decision (`_Memory.last_busy_t`, written by every decision, in `_act_one` and `_build`, only under the setting), and a bill still short `bill_wait_cap` (600 s) after `bill_t0` is built flat as before, whatever the builder did.  Without the setting `last_busy_t` is never written and the rule is the one above, unchanged; the trace's `meta.bill_idle_patience` is written only when it is set.  It is a strategist setting, not a `MacroSpec` flag: no mask, observation or fingerprint changes.  Measured on a later builder (the real builder with its cell kinds, a branch not on `master`), 16 real maps, scripted, virtual logistics, paired with the same code without the setting: the flat builds for "the bill is not in stock" fell from 656 to 287, 430 more cells were built (all of them standing), 16 of 16 launched against 15 of 16, and the launch came a median +0.246 h later over the 15 maps both launched (10 of 15 slower).  On `master` the job kinds are the stone furnaces only (they made 116 of those 656), so the effect here is expected to be smaller; it is not measured on `master`.  Tests: `tests/test_bill_idle_patience.py`.
* **Plain `--logistics inserters` (simulator or real game without the flag) is origin's game, action for action** (a stored-sequence test, default config).  Switching the job materials on in the simulator's
  plain inserters game crafts inserters and chests it never uses (measured again for issue 61, seeds 1 to 4, simulator, virtual logistics, no table, `SimConfig()` defaults, one game each: launch at 4.11 / 4.74 / 4.24 / 5.07 h without; with them 4.23 / 4.71 / 4.21 / 5.15 h on `master` `6ee58a7` and 4.21 / 4.72 / 4.23 / 5.17 h with the chest mining, which this simulator game also runs; local measurement files, not in git: `_builds/i61/simjm.py`, `simjm_M2.log`, `simjm_B.log`.  The numbers printed here before, 4.41 / 5.21 / 4.16 / 5.13 and 4.37 / 5.28 / 4.20 / 5.20 h, did not reproduce on seeds 1 to 4 and their seeds are not recorded: they are replaced).
* **Under `bill`, patience.**  A candidate whose bill stays incomplete for `bill_patience` (90 s; typically an item hand crafting cannot make yet) is left alone for `bill_skip` (300 s) so that other work goes on.
  The start deadlock was open here; `bill: v2` removes it (MACRO_SPEC 10.9, 6, `tests/test_bill_v2.py`).
* **Recovery rule: tried and left out.**  A rule that rebuilds the coal supply and poles when the coal drills are gone, coal is out and power is down (a raid) was written and tested, and it fires in the stored defence game
  (first changed decision at step 6661 of environment 0, 35 collapse steps), so it cannot keep the default decisions identical to origin.  Left out; it stays an owner question whether the plain game should
  get it as its own change with its own sequences.  It would apply to job play and the plain game alike.
* **The default game is unchanged**: with none of the settings and no logistics variant, the decisions are those of origin e6eb835, action for action, over the stored games of `tests/data/scripted_sequences.json.gz`
  (default, defence and research switch, 2 seeded envs each; `tests/seq_baseline.py` regenerates them from a given commit).
* **Found by this slice, fixed by `bill: v2`** (docs/MACRO_SPEC.md 10.9, 6): under `bill` the first furnace could not be built from the start inventory (3 inserters need `electronics`, which needs 10 copper plates, which need a furnace): 4 seeds, 20 game hours, 1 machine, 0 technologies.
  The simulator numbers below start from 6 inserters and 4 wooden chests in the start stock (the first two furnaces' bill); that seed lived in the measurement script only, and was needed only under v1.
  Done (second review, bug 1): in `MacroCodec.bill_need` a part (inserter, chest) whose hand recipe is not unlocked yet does not count beyond the stock (early furnaces fed by hand, as a player does), and a burner crafter's fuel shares the ingredient inserter and chest: a furnace cell is the furnace, 2 inserters, 2 chests.  Still open, not built: a burner-inserter bill as the more faithful later option;
  the real job should read this bill from the spec (it takes 2 inserters + 1 chest plus a granted scenery depot today); the real backend
  should publish its job kinds and report `pending_job` while a job runs (`busy_seconds` reads 0 a moment before the job ends: the cause of the 2 refusals); `_Tables.job_kind` re-derives which kinds the mod runs as jobs and can disagree with the mod.  All owner questions.

*Numbers (point results, each on its abstraction; one game per seed).*  **Simulator, virtual logistics, stub duration table `DurationTable.load()`, scripted strategist, `SimConfig()` randomised maps, seeds 0 to 3, 20 game hours**: `remove` + `bill` + `builder_jobs` with the seeded start:
zero invalid actions, every build a job (589 / 519 / 602 / 586 jobs finished), first lab running at 0.16 h on all four, all 48 technologies and the launch at 6.75 / 7.12 / 6.17 / 6.14 h, the builder busy 0.40 to 0.55 of the time, no REMOVE issued (the case it is for did not arise);
the same seeds with the settings off (plain `inserters`, origin's decisions): first lab 0.09 h, launch at 4.41 / 5.21 / 4.16 / 5.13 h, 742 / 647 / 771 / 559 machines against 528 / 473 / 562 / 517; the strict start (no seeded stock): all four stay at one machine for 20 h.
**Real game, `--logistics inserters --defence --enemies`, seed 100, one game each, loaded PC**: see `docs/EXECUTOR.md` 14.4.

**E4, every solid-item kind (R3).**  *Goal.*  Every solid-item kind is built as a scripted cell from J and K's plans; the planner stops
packing four machines to a block and reserves the cell's area; the courier hauls, refuels and restocks as housekeeping (section 5); `REMOVE`;
`real_moves` emitted from inserter counts; `derive_virtual` for R3.  *Done means.*  A known-layout game test of the counters (the ledger's
follow-up: a move in the wrong scope passes the audit otherwise); real games of the scripted strategist on seeds 100 and 200, enemies off and
on, with `AUDITED`, no daemon move in a scope declared real, the courier busy share, job reliability by status and the first lab running
(or "not reached" with the cause).  Results are point results with their header.

**Q, fluid solvers.**  *Goal.*  Offshore pump, pipe run, boilers and engines sized from the demand; pumpjack to refinery and chemical plant
clusters with the recipes' ports from `GameData`; the adjacency rule; uses H's pipe mover.  *Done means.*  Pure tests: valid plans on synthetic
grids, no foreign fluid beside a pipe, every product port connected, pipe-to-ground reach from the prototype.  *Out of scope.*  Executing; oil
balancing.  *Status (wave 2):* built on branch `wave2-slice-Q`; interface, results, the game rules that are verified from the dump and the ones that are [unverified], and the gaps (`GameData` has no fluid boxes: `FluidProtos` reads the raw dump as a temporary measure) are in `docs/SOLVER_FLUIDS.md`; the game tests are not written yet.

**R, `CONNECT` solver.**  *Goal.*  From a source port (a belt end with measured flow, a chest, a machine output) and a target region of starved
machines: the belt, pipe or pole run with splitters for branching, trunk size from the item's rate over the measured 15.0 items/s, a
corridor-aware route, and port selection by route length among ports with positive flow.  *Done means.*  Pure tests on synthetic grids with
obstacles: every run connects source to target; a trunk has ceil(rate / 15.0) belts; a merge or split by splitter never puts two items on one
input lane; a pole run equals H's pole mover; the nearest-by-route port wins. *Status (wave 2):* built on branch `wave2-slice-R`; interface, rules, the port conversion, the masks, measurements and the unverified list are in `docs/SOLVER_CONNECT.md`; one item per belt, no splitters or lane logic (a merge is a side-load onto a belt of the same item), fluids refused until slice Q lands (the call is defined); on a 50-cell synthetic world 100 random CONNECT decisions gave 30 valid plans; nothing here has run in the game.

**E5, belts, pipes, routed poles (R4).**  *Goal.*  The real game executes R's and Q's plans over large grids; the daemon loses its water and steam
rules; poles are routed; a lost entity is rebuilt by a job; the throw primitive and the cliff crossing when the map has cliffs.  *Done means.*
Real games with `CONNECT` on two or more maps with `AUDITED` and the R4 declaration; `real_moves` within the audit's bound; on a map generated
with cliffs the router crosses one with explosives in stock and the log records capsules per crossing.

**E6, real hand mining (R5).**  The `MINE` action becomes a walk, `mine_entity` and a return, with the charged time and the yield from the dump.  E0 also probes whether `mining_state` works for a player-less character (`repair_state` did not); if it does, hand mining can run for real game time.  Low priority
(decided).

**T, arena-engine gaps.**  The engine pieces of the ledger that the levels of section 9.2 need: recipe setting and observing (level 12a), a
share-of-window reward source (level 6's gate), arenas larger than the window, per-sink counters.  These may go ahead now as a slice of their own
(project manager's ruling, 2026-12-02).  Skill training is deferred behind the scripted executor (ledger, 2026-12-02) and is not scoped here.

**U, strategist training on real costs** and **V, re-fit of the attack model.**  Two old wave 2 items that were dropped silently and are
marked deferred here: the strategist trained under `logistics="inserters"` and then `"belts"` against the real costs (memo point 4), and the
re-fit of `sim/threat.py` on real games with enemies (`docs/LEARNED_LOGISTICS.md` section 5.1, risk 14, which still cites it).  Both need real
logs from R3.

### 8.3 Later waves, named

**Wave 3, robots**: roboports, ghost mode, repairs by construction robots (R6), the requester chest rule checked in the game first.
**Wave 4, rails and trains** (an opt-in variant of its own): a rail router on the rail grid, a train layout planner, stations, signals
and schedules, locomotive fuel; the first learning pieces (levels) for it.  Neither is scoped here.  The order was trains first (open
question 4, answered as recommended on 2026-12-03); Skytlz reversed it on 2026-12-13 (`docs/LEDGER.md`), standing unless Yunushan
objects: rails are not needed for the first rocket (`docs/LOGISTICS_RECONCILIATION.md` 5.5), and construction robots remove the
one-builder bottleneck and do the repairs of the defence variant.
## 9. The small-environment learning track

Skill training is deferred behind the scripted executor (ledger, 2026-12-02).  Nothing here is designed in detail or run; this section only maps what the owners named onto the levels that
exist (`docs/MICRO_LEVELS.md` section 1) and says what is missing.  Yunushan: the learning comes "from small pieces in small ideal
environments".  The arenas are those environments, and the scripted solvers are their baselines and demonstration sources.

### 9.1 The owner's three examples

| skill, in the owner's words | levels that exist | what is missing |
|---|---|---|
| "insert into an assembler or furnace" | furnace: `level-3u` (burner chain, no shaping), `level-4` (inserter geometry, chest to furnace to chest), `level-5` (powered cell); each has an oracle that scores 2 048 of 2 048 and a random policy that scores 0 of 16 384 (`docs/MICRO_ORACLES.md` section 4, one seed, point results) | an assembler: no level.  The engine has no recipe for a placed machine (`Placement` has none, no action sets one, no plane shows one: `docs/MICRO_LEVELS.md` section 5), which also blocks levels 12, 13, 15 and F2.  I suggest a level 12a, chest-fed gear assembler with one inserter in and one out, before the belt-fed 12 (**[designed]**) |
| "run power poles to outposts" | `level-5` teaches poles from a free source at the arena edge to a cell in a 16 x 16 window, with the `PoleNet` oracle | an outpost: a run longer than the window, over water.  Needs an arena larger than the window (the level 11 stub) and a level "5b" with a water gap and a wire span; `CONNECT(power)` of level 11; F1 (steam) lacks a reward source that counts energy delivered |
| "set up train networks" | none | the whole track: no rail entity in the arena vocabulary and no rail-grid placement.  Named in wave 4, not scoped |

### 9.2 Skytlz's order of replacement against the ladder

| order | piece | levels | state | missing |
|---|---|---|---|---|
| 1 | inserter cells | 3u, 4, 5 | built, gate-ready | assemblers (above); several ingredients; long-handed reach |
| 2 | short belts, band A | 7 (mining onto a belt), 8a (3 to 6 tiles); also 8b (7 to 10), 9 (water barrier and an underground hop) | built, gate-ready | merge and split (level 10 stub: the measure needs per-sink counters); lanes |
| 3 | fuel feed | 6 | built, **not gate-ready**: its reward cannot see the boiler, and a random policy scores full in 103 of 16 384 arenas (`docs/MICRO_ORACLES.md` section 4) | a reward source for "share of the window working or fuelled" (listed in the ledger as slice A follow-up) |
| 4 | site choice | none | no arena level exists | `docs/LEARNED_LOGISTICS.md` section 8 plans a mid-scale environment of 64 x 64 windows with several patches; I recommend none: site choice is judged only in real games (rule step 4 of section 3.7.1), because an arena cannot show room, distance and ports |
| 5 | long-distance connect, "last or never" | 10 and 11 (stubs) | not buildable: per-sink counters, an arena larger than the window | everything; the engine follow-ups of the ledger's "left for a wave 2 follow-up" row |

The missing levels, in one list: 10 (merge and split), 11 (`CONNECT`), 12, 13, 14, 15 (assemblers, furnace column, red science block), F1, F2,
the new 12a and 5b, rail levels, the robot levels R1 to R3 of `docs/LEARNED_LOGISTICS.md` section 4.1, and level 6's gate.  The engine pieces behind
them are the ledger's: recipe setting and observing, a share-of-window reward source, arenas larger than the window, per-sink counters.  They are slice T's files: the engine gaps may go ahead now (project manager's ruling), and the training waits.

### 9.3 What the scripted executor gives the track

The solvers are the baseline every level's learned skill is compared with in real games (section 3.7.1 of `docs/LEARNED_LOGISTICS.md`).  Their
real-map jobs go through the same interface as a learned skill, so the same recorder can write them as `(observation, mask, action)` rows for
behaviour cloning, labelled "scripted executor demonstration"; the ledger's finding that the generator's reference solutions are longer than the
oracle's (level 9: 14.0 pieces against 9.1) is a reason to seed the reverse curriculum from the solver instead.  Both uses are labelled in every
result that has them.

## 10. Open questions for the owners

Each is something only an owner can settle.  The recommendation is mine.

1. **Do scripted deciders count as virtual abstractions in the header?**  CLAUDE.md says every result names its abstraction and a launch
   under virtual logistics is not an unassisted win.  A router that chooses a belt route does not move an item for free.  *Recommendation:* keep
   all 27 names, print them in three groups (physics, scripted deciders, the accepted courier rule) and the piece table, and call a game
   "no virtual physics" when the first group is empty (section 7.1).  A launch with scripted deciders is then labelled "scripted executor", not "unassisted".
2. **How much game time does one placement cost?**  The game charges none inside reach; E2 charges `place_ticks` (**[guess]** 30 ticks, 0.5 s).
   The memo's "about 45 s per BUILD" is, per `docs/LEARNED_LOGISTICS.md` section 3.3, about 15 s of placements plus 30 s of run windows, plus
   walking.  It decides whether the strategist trains against human-like or bot-like building speed.  *Recommendation:* keep it a header
   parameter, default 30 ticks, report the first strategist runs at 0, 30 and 60, and let the owner choose after seeing walking, mining and
   hauling, which cost real time whatever the value.  The same holds for mining time: `mine_entity` is instant, the seconds are charged.
3. **May the executor decline to repair, or a script-written repair at a measured rate count as real?**  `repairs` cannot be driven by a
   character without a player (`docs/EXECUTOR.md` section 11.6).  Option A: keep `repairs` declared until robots (R6).  Option B: the executor
   does not repair, damaged stays damaged, destroyed entities are rebuilt by R4's rebuild jobs; the counter is 0, the class need not be declared, and
   "no virtual physics with enemies" comes at R5 instead of R6, labelled "no repairs" (section 7.2).  *Recommendation:* B for the first realistic
   enemy games, because it names the loss instead of hiding it, and ask whether a character with a player can be created in the headless server
   (an E0 probe, **[unverified]**) before deciding on a scripted repair.
4. **Trains before robots?**  *Recommendation:* trains first: the distances to the second iron patch (150 to 200 tiles) and to oil (208 to 503
   tiles, `docs/MAP_SURVEY.md`) are where belts get long, and robots remove only `repairs` from the header.  **Answered** as recommended on
   2026-12-03, then **reversed** on 2026-12-13 (`docs/LEDGER.md`: robots before trains, standing unless Yunushan objects).  Robots are wave 3
   and trains wave 4 in this document (8.3) and in `docs/LEARNED_LOGISTICS.md` section 8.
5. **Do full games have cliffs?**  Every map the repo generates has cliffs off (`map_gen_settings(cliffs=False)`).  The cost switch has nothing to
   do until they are on, and explosives sit behind oil.  *Recommendation:* cliffs stay off through R3, and are turned on from R4 as an opt-in
   `cliffs` map and spec setting, so the explosives decision is a real one.
6. **May a scripted `CONNECT` be permanent?**  The memo says long-distance `CONNECT` is replaced "last or never, depending on the measurements";
   decided item 1 of `docs/LEARNED_LOGISTICS.md` section 9.2 says a learned `CONNECT` owns global layout as the end state.  The two differ in
   whether "never" is allowed.  *Recommendation:* yes, if a learned `CONNECT` does not win under rule 3.7.1 after a fair run, the scripted one
   stays and the header says so, which is what the replacement rule already implies; decided item 1 then reads "end state if it wins".

### 10.1 Project manager's rulings (technical, not for the owners)

1. **Is the courier stage (R3) worth running before belts?**  One courier hauling for hundreds of cells may saturate.  Ruling: build R3 and R4
   in parallel as in section 8, run the first R3 games to measure the courier's busy share, and start the strategist's real training on R4 if that
   share is near full.
2. **Is the duration table part of the spec fingerprint?**  Ruling: no.  It is simulator data; its hash goes into checkpoint metadata and every
   header, the checkpoint loader warns on a mismatch, and the `SimConfig` ranges are recorded too.  The ruling stands provided the MDP semantics
   (BUILD returns at issue, the builder-busy mask) are in the variant's fingerprint (section 6, slice N).
3. **Which slice may go ahead now?**  E0 (probes), T (arena-engine gaps), H, P, M with stub durations and the `spec.py` parts of N (section 8.1).
   Skill training is deferred behind the scripted executor (ledger, 2026-12-02).

## 11. What I could not verify

* Nothing was run: no game started, no test run.  The pure and game suite counts in section 8 are the ledger's, not re-counted here.
* Slice E is read from its branches (`wave1-slice-E1`, `wave1-slice-E2`, whose head is now 1602bd3; the earlier read was at 0c66968 and
  `macro_skill.lua` is identical), which are not merged and may change; what I say about walking, `trips = 0`, `store_dist = 0` and the job clock is
  what those files say on 2026-12-02.  I did not check whether E's variant switches `inventory_bonus` off.
* The game facts in section 3.1 come from the data dump and `tools/apidoc.py`.  Not tested in the game: `LuaControl.mine_entity` and
  `walking_state` for a character without a player, `mining_state`, `LuaSurface.request_path` under the bridge's paused stepping,
  `LuaItemStack.use_capsule` and the creation of the `cliff-explosives` projectile for a script, capsules needed per cliff crossing, hand crafting
  that goes on while the character walks, the corpse of a player-less character.  Slice E0 settles them.
* `docs/CALIBRATION.md`, which `docs/SIM.md` names, does not exist.
* The memo's claim that the arena oracles can be "promoted" is checked in section 3.3 only by reading `micro_oracles.py` and
  `MICRO_ORACLES.md`; I did not run them.
* The wording of `trace.min_virtual_scope` is read from `factorio_rl/trace.py`; the per-step minimum of section 7.2 is not implemented.