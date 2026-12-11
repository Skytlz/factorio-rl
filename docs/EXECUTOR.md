# The executor: macro actions in the real game

The executor turns one strategist-level action (`docs/MACRO_SPEC.md`) into Lua API calls in a
running Factorio 2.1.25 game and reports the state back as a `RawObs`.  It is the *ground
truth* backend of the macro MDP: `MacroVecEnv(RealBackend(spec, n), codec)` is used exactly
like `MacroVecEnv(FactorySim(spec, n, device), codec)`.

| file | content |
|---|---|
| `mod/factorio_rl_bridge/scripts/macro.lua` | the RCON ops, the actions, the observation |
| `mod/factorio_rl_bridge/scripts/macro_survey.lua` | map survey at the start of an episode |
| `mod/factorio_rl_bridge/scripts/macro_plan.lua` | placement planner: sites and electric poles |
| `mod/factorio_rl_bridge/scripts/macro_logistics.lua` | the virtual-logistics daemon, book-keeping, turret feeding, repairs |
| `mod/factorio_rl_bridge/scripts/macro_defence.lua` | where turrets go (section 11) |
| `factorio_rl/envs/real_backend.py` | `RealBackend`, `RealConfig` (the `MacroBackend` protocol over N servers) |
| `tests/test_real_macro.py` | 28 tests against the running game (about 100 seconds) |
| `scripts/real_smoke.py` | a hand-written opening without cheats, up to the first researches |
| `scripts/real_rocket.py` | oil, chemistry, silo and rocket launch, fast-forwarded |
| `scripts/real_bench.py` | throughput measurements (section 8) |
| `scripts/real_threat.py` | what the enemies do, with and without gun turrets (section 11) |

```python
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroCodec, MacroSpec

spec = MacroSpec()
backend = RealBackend(spec, num_envs=4, instance_ids=[10, 11, 12, 13], seed=0)   # 4 headless servers
env = MacroVecEnv(backend, MacroCodec(spec), EnvConfig())
obs, mask = env.reset()                    # 4 fresh freeplay maps (seeds 0, 2, 4, 6)
obs, mask, reward, done, info = env.step(actions)
env.close()                                # stops the servers
```

`scripts/play.py --backend real --policy scripted|random|ckpt:<path> --instance 10 --seed 0 [--render]`
plays one episode with any policy and records its trace; it builds the backend with
`RealBackend(spec, 1, instance_ids=[id], seed=seed)` and uses `backend.instances[i]` (the
`FactorioInstance` of env `i`) for the picture.

## 1. What is real and what is not

Real, i.e. done by the game engine: every entity is created with `LuaSurface.create_entity`
after the game's own placement check (`can_place_entity` with the *manual* build check, the
rules a player's click obeys) and is paid for from the stockpile; recipes, crafting times and
machine speeds; burner fuel; the electric network with its brown-outs; ore depletion; oil
wells and their decaying yield; research in labs with real science packs; the character's
hand-crafting queue (`LuaControl.begin_crafting`); the 100 rocket parts, the launch sequence
and the victory (`on_rocket_launched` → the freeplay scenario's `game_finished`).

Not real, by design of the macro MDP (rung 1 of DESIGN.md section 10):

| abstraction | what the executor does |
|---|---|
| **logistics** | a daemon moves items and fluids between the stockpile and the machines (section 4); no belts, inserters or pipes |
| the stockpile | the main inventory of the agent's character (enlarged by `character_inventory_slots_bonus`) plus a Lua table of fluid amounts |
| manual mining | `MINE` is book-keeping on real entities: ore tiles near the spawn lose `mine_yield` units (and disappear when empty), the nearest trees are removed until they have yielded the wood |
| walking, reach | none: the character never moves; BUILD takes its fixed 2 s wherever the site is |
| clearing a site | trees and rocks on a site are removed without yield at the moment of the build |
| exhausted drills | ore is one pool per resource in the macro MDP: a drill that has emptied its slot is moved to a fresh slot at no cost, or picked up into the stockpile (section 5) |
| water | an offshore pump is really placed on the shore, but its water is credited to the stockpile (1200/s, up to the cap) instead of being pumped into pipes |
| steam | moved from the boilers' output to the steam engines by the daemon |

The test-only op `macro_cheat` (items, fluids, technologies) is not an action and is never
used by `MacroVecEnv`; tests and the fast-forward script use it to reach late-game states.

## 2. Protocol

All ops go through the bridge's console command (`/rl <json>`, `scripts/bridge.lua`).

| op | request | effect / reply |
|---|---|---|
| `macro_reset` | `spec` = `MacroSpec.to_json()`, `cfg` = overrides of `DEFAULT_CFG` in `macro.lua` | creates the character with `START_ITEMS`, surveys the map (section 3), starts the daemon; replies with the survey summary |
| `macro_step` | `v` (verb), `arg` (name), `ticks`, optional `speed`, `fail_ticks` | applies the action, sets `game.speed` and `game.ticks_to_run`; replies `{ok, err}` |
| `macro_obs` | optional `idle` | `"busy,<ticks left>"` while the step runs, else the observation string (and `game.speed = idle`) |
| `macro_info` | `sites`, `caps`, `entities` flags | diagnostics: counters, survey, planned sites, every machine with status / connection / throughput |
| `macro_cheat` | `items`, `techs`, `all_techs` | test aid |
| `macro_profile` | `n` | times the daemon and the observation with the game's profiler |

One decision is: `macro_step` → the engine runs the action's duration
(`spec.action_duration`; LAUNCH: until `on_rocket_launched`, at most 3600 ticks - measured
1164 ticks = 19.4 s) → `macro_obs`.  `RealBackend` polls `macro_obs` with the same adaptive
sleep as `FactorioInstance.run_ticks`; all environments of a vector step run in parallel
threads, each to the end of its own action.

The server stays tick-paused between decisions, so a step is exact and deterministic:
the same map and the same actions give bit-identical observations
(`test_same_map_and_actions_give_identical_observations`).
The pause starts with the map: the mod's `on_init` sets `game.tick_paused`, the pause is saved
by `--create`, and a server started on the save stands at tick 0 until the first step
(`test_a_new_map_stands_paused_at_tick_zero_at_every_start`).  Before that the launcher's first
RCON command paused the game, 2 to 4 ticks into the map on one Linux machine and a number that
depends on the wall clock: the episode's first tick and the phase of the logistics daemon (every
30 ticks, at absolute multiples) then differed from start to start.

**Observation string**: thirteen `|`-separated sections of comma-separated numbers in the order
of the spec's vocabularies - scalars (ticks since the start, research index and fraction,
queue length and seconds, power capacity / demand / satisfaction, rocket parts, ready,
launched, plus diagnostics) | stock | produced | consumed | machines | working | tech_done |
ore | spots_free | mine_ok | site_ok | pole_need | tech_progress (last, so the other sections
keep their index; `%.6f` like the research fraction).  About 1.5 kB.  Numbers are written with
`string.format("%d")` or a table of small integers: `tostring` / `table.concat` on numbers
cost 0.7 µs each in the game's Lua, which made the first version of the observation take
0.6 ms; it now takes 0.08 ms.

**Sources of the `RawObs` fields**

| field | source in the game |
|---|---|
| `t` | `game.tick` − tick of the reset |
| `stock` | character main inventory (`get_contents`); fluids: the executor's fluid table |
| `produced`, `consumed` | `force.get_item_production_statistics(surface)` / `get_fluid_production_statistics`: `input_counts` / `output_counts`.  Added by the executor because the game does not count them: manually mined items, the virtual water, and the *products* of hand crafts (section 6) |
| `machines` | executor registry |
| `working` | machines with `entity.status == working`, plus `power_sat` for each machine in `low_power` (fractional utilisation under a brown-out); offshore pumps count as working while water is below its cap |
| `tech_done`, `research_cur`, `research_frac` | `LuaTechnology.researched`, `force.current_research`, `force.research_progress` |
| `tech_progress` | current research: `force.research_progress`; other unresearched technologies: `LuaTechnology.saved_progress`; researched: 0 |
| `queue_len`, `queue_time` | `character.crafting_queue`: entries that are not prerequisites; Σ count × recipe time − progress of the first |
| `power_cap` | min(engines that touch a supplied tile × 0.9 MW, boilers that have water and fuel × 1.8 MW), the prototype values of the running game |
| `power_demand`, `power_sat` | `flow_last_tick` of the factory's electric network: `maximum_consumption × 60`, `consumption_satisfaction` |
| `ore` | surveyed total per solid resource − production so far; crude oil: Σ `amount / normal_resource_amount` of the known wells |
| `spots_free` | free drill slots per resource / wells without pumpjack |
| `mine_ok` | a valid ore tile in the manual-mining list / a tree is left |
| `site_ok`, `pole_need` | placement planner (section 5) |
| `rocket_parts`, `rocket_ready`, `launched` | `silo.rocket_parts` (held at 100 once the silo leaves `building_rocket`), `rocket_silo_status == rocket_ready`, the `on_rocket_launched` event |

## 3. Reset and map survey

`RealBackend.reset` kills the server, generates a new freeplay map with
`--create --map-gen-seed` (`RealConfig.map_gen`, default: vanilla generator without enemies
and cliffs), starts the server and calls `macro_reset`.  Environment `e` plays its `k`-th
episode on seed `seed + 2·(e + num_envs·k)`: seeds step by 2 because seeds 2n and 2n+1
generate the same map.  `RealConfig(reseed=False)` replays one map per environment.

The survey (`macro_survey.lua`), all relative to the spawn:

* **Oil** is far away (docs/MAP_SURVEY.md), so chunks are generated in rings of 12, 20 and
  32 chunks (384 / 640 / 1024 tiles) until at least `min_wells` (8 by default) wells are known; the
  nearest 24 wells are kept.
  The default was 3, which is too few on about one map in five: 10 of 48 surveyed maps then
  had 4 wells or fewer, and the recipe policy failed on every such map it was played on, for
  want of oil (`docs/PPO.md` section 13).  With 8 the same maps have 13 - 24 wells, the next
  field 38 - 93 poles away.  `min_wells` is a setting of the executor (`RealConfig(executor=
  {"min_wells": 3})` restores the old search; `play.py --min-wells N`, `eval_real.py --min-wells N`).
  A map whose first ring holds 8 or more wells is surveyed exactly as before.  On 48 maps (seeds 3000 to 3094, even; default
  search) the executor knows at least 8 wells everywhere (p10 9, median 16 - 17, 13 maps at the cap of 24); two maps (3036, 3062)
  reach ring 32 only because of the change (reset 5.6 s to 10.4 s).  The search stops at ring 32 whether or not 8 wells were found.
  **Only wells a line of the executor's pole lattice can reach are known (issue 36).**  A pole stands on a lattice node on land and a line walks from node to
  node (section 5), so a well on land that water cuts off from the spawn's part of the lattice never gets a pumpjack.  Before the
  wells of a ring are counted against `min_wells`, the survey floods the lattice from the first usable node at the spawn inside the
  searched square (`plan.reach`) and drops every well that neither a lattice node of that part covers nor an off-lattice pole next
  to it can be wired to (`plan.reachable`, the two ways of `ensure_cover`); `wells_found` and `wells_unreachable` of the reset
  summary say how many there were.  The flood stops at the searched square, and `find_path` does not; the difference does not show
  today, since the chunks beyond the square are not generated when the survey runs.  On the same 48 maps: 44 are surveyed exactly as before (the same wells, the same sequence of
  pole needs), and four change.  Seed 3006: 18 wells known, was 22 with 4 that could not be built on; 3068: 17, was 18 with 1;
  3062: 24 others of its 43 (11 unreachable), was 24 with 2; 3012: its second ring holds 14 wells of which 4 can be reached, so
  the search goes on to ring 32 and knows 24 of 77 (29 unreachable).  All 817 known wells get a pumpjack from a small base (before:
  795 of 812).  The flood costs under 0.2 s of the reset.  It hides the wells, which is a stopgap: the direction is that the policy
  bridges the water with landfill (issue 36), and then the same wells count again.
* **Solid ore** within 384 tiles (the first ring): totals per resource, drill slots on the
  block grid (section 5), and the 400 nearest tiles per resource for manual mining.
* **Trees**: the nearest ones (up to 4000, searched in growing radii up to the whole
  generated map) in order of distance; the list is refilled from further out when it runs dry.
* **Shore**: land tiles next to the nearest water where `can_place_entity` accepts an offshore
  pump (six positions).

## 4. Virtual logistics

The daemon (`macro_logistics.lua`) runs every 30 ticks (`cfg.period`).  Machines are served
in rotating order; a machine whose cycle is longer than the period is served only every
second or fourth run.

* **Products out, under the cap.**  A product moves from the machine to the stockpile only
  while `stock < cap` (`MacroCodec.caps`: `max(cap_base, 120 s × consumption of everything
  built)`, recomputed on every build).  Otherwise it stays in the machine and the machine is
  no longer fed; a recipe with several products is blocked when any of them is
  (`test_stock_caps_stall_machines`: gears stop at 200-204, a refinery stops when heavy oil
  is at its cap).  Without this rule a blocked assembler would go on until its output stack
  is full (measured: 200 copper cables), far beyond the cap.
* **Ingredients in, in whole crafts.**  The input buffer is topped up to what the machine can
  use until its next service (twice that, at least one craft), and only if *every* ingredient
  of a whole craft is available, so scarce items are not parked in machines that cannot use
  them.
* **Fuel**: an empty fuel slot of a burner drill, stone/steel furnace or boiler receives the
  first fuel of `FUEL_PRIORITY` that is in stock (one or two items: what it burns in two
  service intervals).
* **Mining drills** drop into their chest (limited to one stack with the chest's bar; the
  drill then waits like any drill with a full chest); the chest is emptied under the cap.
  A drill that reports `no_minable_resources` is handed to the planner (section 5).
  Pumpjacks' crude oil is taken from their fluid box the same way.
* **Power plant**: boilers get water from the stockpile and fuel; their steam is handed to
  the engines that have room (first boilers first, so at low load only some boilers burn).
  Measured: the coal burnt equals the electric energy generated (0.2 MW of coal for 186 kW,
  0.9 MW at full load of one engine).
* **Labs** get the packs of the current research (three units ahead), the **silo** the
  rocket-part ingredients - never more than the rocket still needs, so exactly 1000 of each
  are consumed for the 100 parts.

Buffers inside machines are therefore small but not zero: a machine holds one or two crafts
of ingredients and, when its product is at the cap, a few finished items.

## 4a. RESEARCH and research switching

`do_research` (`macro.lua`).  **Default**: a RESEARCH is refused ("another research is
running") while a research runs; otherwise `force.add_research(tech)` starts it (refused if the
game refuses; there is no lab check, the mask excludes that case), and the daemon brings each lab its packs on the lab's turn.

**With `MacroSpec(research_switch=True)`** (the flag comes from the spec JSON at reset) the
executor checks the variant's mask rule on the game's own state and refuses with "no
laboratory", "it is the current research", "a prerequisite is not researched" (only while a
research runs: behind it the game would queue such a technology) or "the game refuses"; a
refused RESEARCH changes nothing.  A switch calls `force.add_research(tech)` (behind a running
research this only queues it), then writes `force.research_queue = { tech }`, so the new
research runs alone and nothing starts by itself when it is done; should the game not have
switched, the old research is put back.  Then `logistics.feed_labs` hands every lab the packs of
the new research at once (three units ahead, as the daemon does), instead of on its turn: with
decisions that alternate between two technologies the daemon alone would show each lab the
same technology on every one of its turns.  The executor never writes `saved_progress` or
`research_progress`.

Verified in the running game (2.1.25): when the research changes, the game keeps the
interrupted technology's progress in `LuaTechnology.saved_progress` (0 while it is the current
research) and resumes from it exactly when it is chosen again - by writing the queue, and by
`cancel_current_research()` followed by `add_research`; the progress survives a save and
reload.  Science packs inside labs stay there at a switch and are used when a research needs
them again, so nothing is lost or returned; the stockpile therefore runs below the
simulator's by what the labs hold (up to three units of each pack type per lab).

## 5. Placement planner

The agent only says *which kind*; the planner (`macro_plan.lua`) decides *where* and which
electric poles that needs.

**Lattice and blocks.**  The map is covered by a lattice of pole nodes with pitch 7 tiles.
A small pole reaches 7.5 tiles (lattice neighbours are wired) and supplies 5×5 tiles, so
every footprint of at least 3×3 tiles overlaps the supply square of a node.  The 7×7 tiles
around a node form a block; node tiles are never used for machines.

* **District.**  Machines that only need room fill blocks along a square spiral around the
  spawn.  A block is claimed by one footprint class and packed greedily: four 3×3 machines
  (assemblers, chemical plants, electric furnaces, labs), nine 2×2 furnaces, six boilers,
  two steam engines, one refinery; the 9×9 silo takes 2×2 blocks.  Slots on water or on ore
  are skipped.
* **Ore.**  Blocks with ore are reserved at the survey.  Each has four drill slots, two
  facing south and two facing north, dropping into a shared chest row; an electric drill
  (3×3) uses the slot, a burner drill (2×2) the corner of the slot next to the same chest
  tile.  The four 5×5 mining areas of a block cover all of its tiles.  Slots are used nearest
  block ring first, richest first; a slot counts only while at least 1500 ore lie under the
  electric drill's 5×5 area (300 under a burner drill).  When a planned slot runs dry
  (`on_resource_depleted`) the plan moves on.
* **Exhausted drills.**  In the macro MDP a drill mines "the resource", not twenty-five
  tiles, so the executor keeps drills on ore the way a player would: (1) a burner drill
  whose 2×2 tiles are empty gets the rest of its slot's ore gathered under it (the ore of
  the 5×5 area is moved, not created); (2) a drill whose slot is empty is moved with its
  chest to the next free slot of the resource at no cost - an electric drill only to a slot
  that existing poles already supply; (3) if there is no such slot, drill and chest return
  to the stockpile as items and `machines[kind]` drops by one, so the strategist sees the
  lost capacity and can place the drill again (paying the poles of a new area).
* **Wells and shore.**  A pumpjack sits on its well, nearest wells first; offshore pumps on
  the surveyed shore positions.

**Poles.**  Poles stand on lattice nodes and always form one connected network.  The pole
plan of a placement is the cheapest path over usable nodes (A* over the lattice, around
water) from the existing poles to a node whose supply square touches the new entity; if
the only such node is unusable (under the entity itself, or water) one pole goes on a free
tile next to the entity.  No pole, on the lattice or off it, goes on a tile of the 3×3
footprint of a known well: the game would accept it (a pole does not collide with a
resource), and no pumpjack fits on that well afterwards.  Before this rule (issue 30) 30 of
812 known wells on 48 surveyed maps were lost that way, on 23 of the maps
(`min_wells` 8; one game per map).  `pole_need[kind]` is the length of that plan and exactly what the
BUILD consumes (checked on every build in the tests).  With no pole anywhere, the first
electric consumer starts the network with a single pole wherever it is placed.

**Steam engines** must touch a supplied tile too, but generator kinds never ask for poles
(the contract in MACRO_SPEC section 4).  An engine is placed on a slot that an existing pole
supplies when there is one; otherwise it is *pending* (not counted in `power_cap`).  A
pending engine is hooked up by the pole plan of the next electric consumer, and - when a
network exists already - by the executor itself as soon as the stockpile holds the poles for
it (`hook_up_pending`: after every build and every 30 ticks from the daemon; the poles are
paid for like all others).  Each consumer plan also adds at most one node towards the next
four free engine slots, so later engines usually find supplied slots.  Consequences for the
strategist: `power_cap` rises only when the engine is connected, i.e. when poles are in stock
or a consumer is built after it; the first lab of a game typically needs 3 poles (engine
hook-up + its own + one node ahead).

Typical pole costs on seed 1234: the first lab 3; most district builds 0 or 1; the first
electric drill of a resource 2-7; the first pumpjack 73 (well 354 tiles away, around a
lake, including the hook-up of 20 engines), further pumpjacks 0-2.

**Kinds.**  All 116 kinds of the spec can be built and work in the real game:
`test_every_kind_can_be_built_and_works` places one machine of every kind with BUILD
actions and checks, after five game minutes with every item at half its cap, that each of
the 100 crafter kinds (12 furnace, 37 + 41 assembling-machine-1/-2, 10 chemical-plant and
2 oil-refinery kinds) finished its recipe and delivered, each of the 8 drill kinds and the
pumpjack delivered, the silo made rocket parts, the lab researched, the offshore pump,
boilers and engines ran, and every electric entity was on the powered network.

## 6. What the real game does differently from what one might expect

Measured on 2.1.25 while building the executor; relevant for the simulator and for anyone
who changes the mod.

* A character **without a player** crafts normally, and the ingredients of its finished
  crafts are counted as consumed, but the **products are not counted** in the production
  statistics and do not fire `craft-item` **trigger technologies**.  The executor counts the
  products itself (intermediates included, when each craft leaves the queue) and completes
  trigger technologies as MACRO_SPEC defines them (prerequisites done and enough produced);
  machine crafts trigger them natively.
* `LuaFlowStatistics.on_flow` becomes visible one tick later; `set_input_count` at once.
* `can_place_entity`: `script` checks nothing at all; `manual` is the player's rule set
  (blocked by trees, rocks, water, entities, the character; a drill needs ore under it, a
  pumpjack a well); `manual_ghost` with `forced = true` ignores trees and rocks **and
  water**, so the planner adds a tile test.
* Under a brown-out the network reports a demand 16/15 of the nominal draw (machines also
  try to refill their buffers): `power_sat = cap / demand` is 0.567 for eight electric
  furnaces on one engine while they really run at 0.605 of full speed.
* An unconnected offshore pump reports `working` but pumps nothing; a boiler stops burning
  when its steam is not taken (`full_output`).
* A furnace's source slot takes one item type and 48 items more than a stack; assembling
  machines accept script inserts up to a stack + 48.
* `rocket_parts` restarts at 0 for the next rocket as soon as the 100th part is made, and
  the silo would start the next rocket from leftover ingredients; the executor reports 100
  from then on and stops feeding.
* After `launch_rocket()` the rocket leaves 1164 ticks later; on a server without players
  the victory shows as `game.finished_but_continuing`.
* A mining drill that has run out of ore (`no_minable_resources`) does not notice resource
  entities created under it later; `LuaEntity.update_connections()` makes it look again.
* Numbers are slow to turn into strings in the game's Lua: `tostring(n)`, `n .. ""` and
  `table.concat` on numbers cost about 0.7 µs each, `helpers.table_to_json` 1.7 µs per
  number; `string.format("%d", n)` takes 0.1 µs.
* The first map-generation ring (12 chunks) takes 0.8 s, the next two 2 s and 4.5 s.

## 7. Differences from the surrogate simulator worth knowing

* `pole_need` is 0 or 1 for most district builds (one pole serves four machines) but can
  be 2-3 when engines are hooked up; in the simulator every district build costs one pole.
* Engines produce nothing until a consumer has been built after them (section 5).
* Machines keep one or two crafts of ingredients and the daemon serves them every 0.5-2 s;
  the simulator is a fluid model.
* Ore is not one pool: a patch offers a fixed number of slots (within 384 tiles: 226 iron
  slots on 2257 ore tiles on seed 1234, 140 on 1487 on seed 100) and drills work through
  them one after the other (section 5); `machines[drill kind]` can therefore *decrease* when
  an exhausted drill has nowhere to go, which never happens in the simulator.
* Manual mining of wood needs trees: 1251 within reach on seed 1234, 9 per action.
* Wood is a fuel: when coal runs out, burners eat the wood that poles and chests need.

## 7a. A complete game

`scripts/play.py --backend real --policy <policy> --seed <seed> --max-hours 14` plays the
real game through this executor, without cheats.  With the scripted strategist of
`factorio_rl/baselines/scripted.py` (written against the simulator) and with a PPO policy
trained only in the simulator (`runs/ppo_smoke_sim/ckpt_latest.pt`):

| policy | map seed | result | game time | decisions | machines at the end | wall clock |
|---|---|---|---|---|---|---|
| scripted | 1234 | **rocket launched** | 8.45 h | 2586 (538 builds, 862 crafts, 305 manual minings, 43 researches) | 520 | 73 s |
| scripted | 100 | **rocket launched** | 11.99 h | 2476 (420 builds) | 393 | 88 s |
| PPO from the simulator | 100 | **rocket launched** | 8.71 h | 4138 (1300 builds, 1396 crafts, 1012 manual minings) | 1290 | 223 s |

No action was invalid and no build was without effect; 18, 27 and 10 exhausted drills were
picked up and placed again by the strategist.  These are wins of the macro MDP (virtual
logistics), not unassisted wins.  The traces are `runs/play/real_scripted_s1234.jsonl`,
`real_scripted_s100.jsonl` and `real_ppo_smoke_s100_recheck.jsonl`.

The drill handling of section 5 was added because of two failed games.  With drills that
stayed on their exhausted slots the same strategist reached 46 of 47 technologies in 14
game hours on seed 1234 and no rocket: 12 of its 19 electric iron drills had no ore left
under them while 2.4 M iron ore remained on the map, the stock of iron plates was 3 and of
steel 0.  A policy trained in the simulator (trace `runs/play/real_ppo_smoke_s100.jsonl`)
placed 47 burner drills and 6 electric drills on the 53 iron slots it then had within 256
tiles; a burner drill only mined the 2×2 tiles under it, all iron drills were idle after
seven hours with 39 % of the iron mined (130 k of 332 k) and 201 k stranded between the
drills, iron plates and steel were at 0 from hour 5 on, 3 production science packs and no
utility science pack were ever made, and the three technologies that need those packs
stayed open.  In the simulator neither can happen: ore is one pool per resource.  With the
drill handling (and ore surveyed out to 384 tiles: 140 iron slots) the same checkpoint on
the same map mined 680 k iron ore and launched the rocket (third row of the table).

## 8. Performance

Measured with `scripts/real_bench.py` (fresh server processes, Factorio 2.1.25 headless,
Ryzen 7800X3D with 16 hardware threads; other jobs kept the machine at a load average of
5 - 8 during the run, so the wall-clock figures are slightly pessimistic; raw results in
`runs/real_bench.json`).  Settings: `RealConfig` defaults, i.e. `update_threads=1`,
`game_speed=100000` while ticks run, `idle_speed=100` between decisions, daemon period
30 ticks; the codec on the CPU with one torch thread.

**Reset** (new map): 2.1 - 2.2 s = `--create` 0.9 s + server start 0.35 s + survey 0.9 s
when the first ring (12 chunks) contains oil, as on the four seeds measured; a map that
needs the second ring took 4.2 s (seeds 1246 and 1248 of the well survey).  With `min_wells` 8 (the default)
a map whose first ring holds fewer than 8 wells also needs the second ring: seed 1234 (5 wells in the first ring)
resets in 3.0 - 3.5 s with `min_wells` 3 and 5.5 s with 8 (`macro_reset` 1.0 s and 3.0 s, two resets each); seeds 100,
7016, 7020, 1246 and 1248 generate the second ring in either case (the ore survey needs it) and reset in the same
time with both settings (4.9 - 5.7 s).  Eight games
reset in parallel in 2.4 s.

**Game speed and per-decision cost by factory size.**  The benchmark factory is built with
BUILD actions from machines handed over by the cheat: per unit 7 electric drills, 7 electric
furnaces, 15 assembling machines (gears, cables, circuits, both early science packs, ...)
and 3 labs researching, plus the steam plant; about half of the machines are working at
any time.  "CRAFT" is a 30-tick decision (a hand craft), "WAIT" a 600-tick one, both
through `MacroVecEnv` (codec included).

| machines (working) | game ticks / s | × real time | daemon, ms per run (share of the tick time) | `macro_obs` in Lua, ms (with re-planning) | `macro_obs` from Python, ms | CRAFT decision, ms (per s) | of that backend, ms | WAIT decision, ms |
|---|---|---|---|---|---|---|---|---|
| 0 | 102 760 | 1713 | 0.006 (2 %) | 0.067 (0.37) | 0.24 | 2.03 (493) | 1.41 | 8.1 |
| 42 (20) | 59 814 | 997 | 0.026 (5 %) | 0.103 (0.65) | 0.34 | 2.28 (439) | 1.30 | 11.4 |
| 121 (58) | 56 274 | 938 | 0.054 (10 %) | 0.099 (0.59) | 0.34 | 2.36 (424) | 1.44 | 14.6 |
| 319 (148) | 38 844 | 647 | 0.145 (19 %) | 0.135 (0.71) | 0.34 | 2.44 (409) | 1.49 | 15.6 |
| 633 (303) | 26 990 | 450 | 0.149 (13 %) | 0.211 (0.67) | 0.36 | 2.74 (365) | 1.74 | 19.3 |

The ticks per *CPU-second* of the server process (independent of the other jobs) are within
3 % of the wall-clock column.  The observation is re-planned only after a build or when an
ore tile runs out.  Of a 2.4 ms CRAFT decision about 0.9 ms are `MacroCodec` and the wrapper
(mask 0.3 ms, reward 0.13 ms, encoding 0.09 ms for one env on the CPU), 0.35 ms the
observation round trip, 0.5 ms the 30 ticks, the rest the step call and polling.

A whole game: the scripted strategist's 8.45 game hours on seed 1234 (1.8 M ticks, 2586
decisions, up to 520 machines) took 73 s of wall clock including the strategist's own
planning, i.e. about 420 × real time end to end.

**Update threads.**  Game ticks per second for `update_threads` = 1 / 2 / 4 / game default
(one per core, 16 here):

| machines | 1 | 2 | 4 | default |
|---|---|---|---|---|
| 0 | 102 760 | 33 931 | 32 272 | 8 456 |
| 42 | 59 814 | 26 770 | 26 195 | 8 219 |
| 121 | 56 274 | 26 780 | 26 943 | 10 178 |
| 319 | 38 844 | 23 211 | 21 317 | 9 441 |
| 633 | 26 990 | 14 111 | 16 837 | 8 458 |

One update thread is the fastest setting at every size measured, by 3.2 × over the default
even with 633 machines (more than any game of the scripted strategist builds); there is no
crossover up to there.  The default costs 3 - 4 ms of thread hand-over per decision as
well (CRAFT decision 4.6 - 5.8 ms).

**Parallel games** (121 machines each, one update thread each): 58 076 ticks/s for one
game, 116 032 in total for two, 226 782 for four, 369 188 for eight (46 149 per game) on
the 16-thread machine that other jobs were using too.

**Idle servers.**  A tick-paused server spins its main loop 60 × `game.speed` times per
second: 100 % of a core at speed 100 000, 55 % at 1000, 8 - 10 % at 100, 0 % at 1 - but at
speed 1 a command waits 16.7 ms.  `RealBackend` therefore raises the speed in `macro_step`
and drops it to `RealConfig.idle_speed = 100` in `macro_obs`; the price is 0.1 ms of latency
on the first command of a decision (RCON round trip 0.16 ms instead of 0.06 ms).

## 9. Tests and scripts

```bash
.venv/bin/python -m pytest tests/test_real_macro.py -q          # 28 tests, instance ids 20-23, about 100 s
.venv/bin/python scripts/real_smoke.py --render                 # the opening, runs/real_smoke.png
.venv/bin/python scripts/real_rocket.py --render                # oil ... launch, runs/real_rocket.png
.venv/bin/python scripts/real_bench.py                          # section 8, runs/real_bench.json
.venv/bin/python scripts/real_threat.py --seeds 200 202 204     # section 11: enemies against the scripted strategist
.venv/bin/python scripts/play.py --backend real --policy scripted --instance 10 --seed 0 --render
```

| test | what it establishes |
|---|---|
| `test_reset_gives_the_spec_start_state` | `RawObs` after reset equals `MacroCodec.blank_raw` plus the surveyed world; the first mask |
| `test_mining_crafting_and_durations_are_exact` | MINE yields, depletion, statistics; CRAFT equals `MacroCodec.craft_execute` (consumption, delivery, queue); durations to the tick |
| `test_burner_drill_and_furnace_run_on_real_fuel` | no cheats: drill → chest → furnace → plates at the spec's rates, fuel priority, the 50-plate trigger technology |
| `test_legitimate_opening_reaches_a_researched_technology` | no cheats: the build order of `real_smoke.py` up to `automation` researched with hand-made packs (about 10 game minutes) |
| `test_a_planned_drill_site_that_runs_dry_is_replaced` | the plan follows `on_resource_depleted` |
| `test_drills_move_on_when_their_ore_is_exhausted` | exhausted burner and electric drills move to fresh (supplied) slots for free |
| `test_an_exhausted_drill_without_a_free_slot_is_picked_up` | ... or return to the stockpile; `machines` drops |
| `test_a_burner_drill_gets_at_the_whole_slot` | a burner drill mines its whole slot; the ore is conserved exactly |
| `test_power_research_and_brownout` | pending engine, pole plan, 0.9 MW per engine, research at 0.1 unit/s per lab, medium poles, brown-out numbers, fuel = electricity |
| `test_pumpjacks_on_every_well_with_a_pole_line` | the pole line to the oil field (354 tiles), a pole off the lattice, 10 crude/s per 100 % yield, the "mine crude oil" trigger technology |
| `test_no_pole_is_planned_inside_the_footprint_of_a_well` | seed 3002, 24 wells a few tiles apart: no pole on a well's footprint, a pumpjack on every well (issue 30) |
| `test_stock_caps_stall_machines` | caps, stalling, resuming, multi-product blocking |
| `test_every_kind_can_be_built_and_works` | all 116 kinds (section 5) |
| `test_silo_rocket_and_launch_end_the_episode` | 100 parts from exactly 1000 of each ingredient, LAUNCH only when ready, the game's victory state, termination and auto-reset of `MacroVecEnv` |
| `test_random_valid_actions_are_never_refused` | 260 random mask-valid actions (and the pole line to the oil field): the executor refuses none, every build costs `pole_need` poles, all electric entities end up connected |
| `test_same_map_and_actions_give_identical_observations` | determinism |
| `test_an_episode_survives_saving_and_reloading_the_game` | the executor's state lives in the mod's `storage`: identical observation after save + restart, the episode goes on |
| `test_two_envs_have_their_own_maps_clocks_and_resets` | vector stepping with different durations, partial reset, seeds |
| `test_vector_env_truncation_starts_a_new_map` | truncation → new map, `final_obs` |
| `test_an_engine_built_after_the_first_lab_is_wired_from_the_stockpile` | a pending engine is hooked up as soon as poles are in stock |
| `test_a_map_poor_in_one_resource_gets_a_wider_ore_survey` | the ore survey widens (384 → 640 → 1024 tiles) until every resource has enough tiles |
| `test_destroyed_buildings_are_unregistered_and_the_network_heals` | a machine, a drill's chest and poles die or are removed: no error, `machines` and `losses` follow, sites are reused, poles come back from the stockpile |
| `test_the_agents_character_cannot_be_killed` | the stockpile's character takes no damage |
| `test_enemy_mode_has_nests_pollution_and_reports_the_threat` | `RealConfig(enemies=True)`: nests, pollution, `evolution`, `kills`; the peaceful default has none of it |
| `test_an_attack_on_a_defended_factory_is_repelled_from_the_stockpile` | 6 turrets placed by the policy stand among the furnaces; 25 small and 10 medium biters are killed without a loss; magazines come from the stockpile, better ones replace worse ones |
| `test_turrets_without_ammunition_are_useless_and_machines_are_lost` | 12 small biters against 4 empty turrets: no kill, at least 6 machines lost, the book-keeping stays exact |
| `test_damaged_buildings_are_repaired_with_packs_from_the_stockpile` | 60 health per daemon run and building, one pack per 600 health, nothing without packs |
| `test_flamethrower_turrets_burn_fluid_from_the_stockpile` | 100 units of crude oil per turret from the fluid stock; a wave of 15 is burnt |
| `test_a_long_random_run_with_enemies_survives_attacks` | 300 random valid actions with pollution and nests while four groups (91 units) attack: no refused action, no Lua error, consistent counters |
| `test_without_research_switching_the_executor_refuses_a_second_research` | default MDP: a RESEARCH during a research is refused; `tech_progress` is reported all the same |
| `test_research_switching_keeps_the_progress_of_the_interrupted_technology` | section 4a, against the game's `saved_progress`, `research_progress`, research queue and lab contents; every unit paid for once |
| `test_with_research_switching_the_executor_refuses_what_the_mask_excludes` | every refusal of section 4a changes nothing; over all research actions the executor accepts exactly what the mask offers |
| `test_the_simulator_and_the_game_agree_on_a_switching_sequence` | same current research, mask and per-technology progress as the simulator, but for the labs' wait for their first packs |
| `test_the_laboratories_keep_up_when_the_research_goes_back_and_forth` | alternating RESEARCH (with and without a craft in between): `feed_labs` keeps the game at the simulator's speed |
| `test_random_research_switches_are_never_refused` | random RESEARCH and waits under the variant's mask: none refused, `RawObs` agrees with the game, the progress measure never falls |
| `test_an_interrupted_research_survives_saving_and_reloading` | saved progress and the setting survive save + restart |
| `test_a_research_about_to_finish_reads_as_complete_and_is_not` | a research within 5e-7 of completion reads 1.0, is not done, and is finished when chosen again |

## 10. Limits

* Rung 1 only: logistics are virtual (section 1); a launch through this executor is not an
  unassisted win.
* Only drills are ever moved or picked up (section 5); every other machine stays where it
  was built.  Moving a drill takes no game time.
* One silo, six offshore-pump positions, 24 wells, ore within 384 tiles of the spawn.
* Burner drills (2×2) and electric drills (3×3) only: a modded drill of another size gets
  `site_ok = false`.
* Poles are planned with the small pole's reach and supply area; medium poles are placed on
  the same nodes.
* One `macro_reset` per map (production statistics are per save); `RealBackend` always
  starts from a freshly generated map.
* An engine built where no pole reaches stays unconnected until the stockpile holds the
  poles for the hook-up or an electric consumer is built.
* With enemies: section 11.7.
* Oil, found with `min_wells` 8 (issue 18; for the owner of the pole lattice and the real-game evaluation, not changed here):
  (1) FIXED (issue 30, section 5): the pole planner could place a pole inside the footprint of a well that has no pumpjack yet, and
  the well was lost; on seed 1234 that was build 17, and 21 of the 22 wells could be built on.  The planner now keeps poles out of
  every known well's footprint and all 22 are built (`test_pumpjacks_on_the_22_wells_of_the_default_search`).  Wells
  that no line of the executor's pole lattice reaches across water are no longer known to the executor (issue 36, section 3: the survey floods the lattice).
  (2) Wells are built in order of distance from the spawn, not by pole cost, so more known wells can put a far-field well ahead of
  cheap ones and keep BUILD masked while the pole stock is short of a long line (the pole cap was 50 when this
  was written and is 200 since issue 18).  Seen once on 48 maps: on seed 3012 the fifth pumpjack, placed from a small base, needs a line of 296 poles (the
  detour round the water), more than the cap.  A full game is not stopped by it: the scripted strategist's game on that map has four
  pumpjacks from hour 2.2, the fifth at hour 11.8 and nine at its launch (12.9 h).
  (3) The stock cap of crude oil (CAP_FLUID 10 000) stops the daemon's drain when nothing consumes oil, so most pumpjacks read
  `waiting_for_space_in_destination` (17 of 21 in the test above, 60 % of the uncapped rate; the 30-tick drain itself keeps up).
  (4) Under the former pole cap of 50 seed 1234 stopped at 14 pumpjacks, because build 15 needs 129 poles (proposal 1 of issue 18, now `CAP_POLE` 200).
  (5) The simulator's `oil_wells` range (5, 18) no longer covers the real maps: up to 24 wells are known, and 21 of 48 surveyed maps are
  above 18.

## 11. Defence: playing with enemies

`RealBackend(MacroSpec(defence=True), n, cfg=RealConfig(enemies=True))` plays on maps with
enemy bases (default enemy settings of the map generator, expansion on) and with pollution
on.  The default (`enemies=False`) is unchanged: a peaceful map, pollution switched off.

### 11.1 Buildings die: what the executor does

Everything below also holds on peaceful maps (a script or a test can remove entities too).

* **Machines.**  `on_entity_died` and `script_raised_destroy` are handled at once; entities that
  vanish without an event are found by the daemon and by the next observation.  The machine is
  taken out of every list, `machines[kind]` drops, the stock caps are recomputed, its slot,
  well or shore position becomes free again (the next BUILD of the kind goes there), and
  `losses` rises by one.  **A drill and its chest are one machine**: when either dies the
  other is removed too and one loss is counted.  **Items inside a destroyed machine or chest
  are lost**, as in the game.  If the silo dies before the launch, the rocket is gone with
  it and another silo may be built.
* **Poles** are not counted as losses.  A destroyed pole is put back on the same node as
  soon as the stockpile holds a pole of `POLE_PRIORITY` (paid for like every pole; the daemon
  does it every 30 ticks), so the network heals to what it was.  Until then the missing
  poles are part of every electric kind's pole plan: `pole_need` includes them, so a
  strategist that wants to build is told to bring them.
* **The agent's character** - the stockpile and the hands - is part of the logistics
  abstraction: it is indestructible (`LuaEntity.destructible = false`) and enemies do not
  attack it.  The stockpile can therefore not be lost.
* **Builds blocked by enemies.**  If enemy units (or a nest founded by an expansion party) stand
  on the planned site at the moment of a BUILD the game refuses the placement.  The site is
  then put **on hold** for `blocked_hold` = 7200 ticks (two game minutes) - neither offered nor
  marked unusable - together with the free drill slots within `blocked_radius` = 12 tiles of
  it (a drill next to a pack of biters is their next meal), and the same BUILD goes to the
  next site at once (up to `blocked_tries` = 4 sites; needing more poles than the stockpile has
  ends the attempt).  When the hold runs out the site is offered again, in the old order.
  Only if every try met enemies does nothing happen: nothing is consumed, the step takes its
  normal time and `RealBackend.blocked_actions` counts it - the only kind of action that the
  mask allows and the executor may not carry out.  `macro_info` reports `held` and `blocked`.
  Why the hold exists: biters that have eaten a drill stay where it stood, and a turret
  without magazines does not chase them away.  Before the hold the same site was offered
  for hours; a strategist that insists on placing the machine it holds (the scripted one
  does) then did nothing else - in four of the first seven full games with enemies it
  repeated one blocked BUILD 2 500 - 10 700 times while the factory ran out of magazines
  and fuel (`tests/test_real_macro.py::test_a_build_goes_elsewhere_while_enemies_stand_on_the_site`).

### 11.2 Observation

`RawObs.evolution` = `game.forces.enemy.get_evolution_factor(surface)`; `kills` = the sum of
`force.get_kill_count_statistics(surface).input_counts` (enemy units, worms and nests killed by
the player force); `losses` = machines of spec kinds lost so far.  The op `macro_threat`
(`RealBackend.threat(env)`) reports the enemy side in detail: pollution emitted / absorbed by
source, nests and units in a radius, and - with executor cfg `threat_log` - every unit group
when it sets off (size, unit types, target) and every loss with its killer.

### 11.3 What the enemies do to an undefended factory (measured)

`scripts/real_threat.py --seeds 200 202 204 --hours 5 --no-heal`: the scripted strategist
(which built no turrets and makes poles only when a placement needs them) on three maps,
default enemy settings, sampled every five game minutes.  These games were played before the
strategist got a defence of its own and a peaceful mode (`ScriptedConfig(defend=False)`, which
the script uses now): the peaceful mode does not replay them exactly - seed 202 without
turrets gave its first loss at 1.5 h and 143 losses in a later run.

| | seed 200 | seed 202 | seed 204 |
|---|---|---|---|
| enemy spawners within 1000 tiles at the start (nearest) | 69 (259 tiles) | 61 (246) | 53 (243) |
| pollution emitted in the first 30 / 60 min | 4.4 k / 14.7 k | 4.9 k / 15.8 k | 4.8 k / 15.8 k |
| evolution after 0.5 / 1 / 2 h | 0.011 / 0.027 / 0.044 | 0.012 / 0.028 / 0.047 | 0.011 / 0.028 / 0.055 |
| first attack group sets off | 1.14 h | 1.27 h | 1.03 h |
| first machine lost | 1.14 h | 1.28 h | 1.04 h |
| attack groups in 5 h: sizes | 63, 19 | 5, 5 | 3, 5, 1, 3, 6, 6, 5 |
| unit types | small biters only | small biters only | small biters only |
| machines lost | 108 (the whole factory, within 15 min) | 173 (within 20 min) | 374 (two rounds: 172 in 20 min, 202 in 35 min, the strategist had rebuilt) |
| machines lost per 5 min while under attack | 78, 25, 5 | 36, 62, 63, 12 | 26, 36, 75, 35 / 15, 49, 49, 2, 11, 60, 16 |
| share of the losses within 60 tiles of the spawn | 94 % | 92 % | 95 % |
| enemy units killed | 0 | 0 | 0 |

* **Pollution.**  About 250 per minute on average in the first hour (60 - 100 machines), 350
  per minute at the end of it.  Sources: burner drills 37 - 44 %, electric drills 23 - 39 %,
  assembling machines 13 - 15 %, boilers 10 - 12 %, stone furnaces 10 %.  Almost all of it is
  absorbed by the ground (about half) and by trees (45 %); the nests had absorbed only 41 - 331
  units when they attacked.
* **Evolution** follows time and pollution: 0.027 after one hour, then, with the factory dead,
  +0.0125 per hour from the time factor alone.  Below 0.1 only small biters come.
* **Attacks** start when pollution reaches a nest: after 1.0 - 1.3 hours in all three games,
  from nests 240 - 260 tiles away; the group is at the factory less than a minute after
  setting off.  Typical groups are 1 - 6 small biters; one group had gathered 63.
* **Damage.**  Small biters go for whatever stands in the polluted district.  By damage
  taken: stone furnaces 25 - 61 %, assembling machines 12 - 20 %, small poles 7 - 15 %, labs
  5 - 7 %, steam engines 4 - 7 %, electric drills 3 - 6 %, chests 3 - 6 %.  Five to ten small
  biters destroy 100 - 190 machines in 15 - 25 minutes (25 - 78 machines per five minutes);
  nothing stops them, so the size of the group hardly matters.  When the factory is dead the
  pollution stops and so do the attacks.
* **Expansion.**  A settler party of 5 - 10 units sets off every 0.9 hours from 0.96 h on; the
  nearest nest moved from 259 to 145 tiles (seed 200) and from 246 to 121 tiles (seed 202).

### 11.4 Gun turrets against real attacks (measured)

Two experiments with `scripts/real_threat.py`.  In both the turrets and 100 magazines per
turret come from the cheat op, the turrets are placed with BUILD actions - i.e. by the policy
of 11.5 - and the strategist plays its peaceful policy (`ScriptedConfig(defend=False)`).

**(a) Controlled waves** (`--waves --give-at 50 --seeds 200 202 --turrets 0 8 24 60 --ammo
firearm-magazine piercing-rounds-magazine`, `runs/real_threat_waves.json`).  The strategist
plays 50 game minutes: 85 machines on seed 200, 99 on seed 202 - the district with the power
plant and drills on the ore fields, up to 122 / 66 tiles from the middle.  Then all enemies
are removed, the turrets are placed, and unit groups of one type and doubling size attack the
middle of the factory (`attack_area`, distracted by anything; alternately from the side of the
nearest nest and from the opposite side).  A wave has three game minutes; what is left of it
is removed.  One game per row and unit type, so a row reads from left to right as one battle
after another against the same, weakening defence.  No damage upgrade was researched.

Cells: machines lost on seed 200, seed 202 / turrets lost on seed 200, seed 202; `*` = not all
attackers were killed; `x` = the game had ended before (less than 30 % of the factory left).

| small biters (15 health): turrets, magazines | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|
| 0 | 11, 15 | 13, 9 | 1, 5 | 18, 9 | 16, 10 | 11, 23 |
| 8, firearm | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 1, 1 / 0, 0 | 5, 6 / 4, 2 | 27, 10 / 4, 1 \* |
| 8, piercing | 0, 0 / 0, 0 | 0, 1 / 0, 0 | 0, 1 / 0, 0 | 1, 0 / 0, 0 | 5, 1 / 4, 1 | 2, 1 / 0, 0 |
| 24, firearm | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 3, 3 | 0, 0 / 3, 4 |
| 24, piercing | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 2, 2 | 0, 1 / 2, 2 |
| 60, firearm | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 1, 1 | 0, 0 / 4, 2 |
| 60, piercing | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 2, 1 |

| medium biters (75 health, armour 4 / 10 %): turrets, magazines | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| 0 | 11, 14 | 21, 15 | 0, 6 | 11, 12 | 16, 11 |
| 8, firearm | 0, 0 / 2, 3 | 23, 2 / 6, 5 \* | 14, 18 / 0, 0 \* | 20, 19 / 0, 0 \* | 6, 11 / 0, 0 \* |
| 8, piercing | 0, 0 / 0, 0 | 3, 0 / 0, 0 \* | 4, 1 / 3, 4 | 26, 46 / 4, 4 \* | 32, 19 / 1, 0 \* |
| 24, firearm | 1, 2 / 3, 2 | 0, 0 / 3, 3 | 16, 1 / 12, 13 \* | 34, 22 / 2, 6 \* | 12, 23 / 0, 0 \* |
| 24, piercing | 0, 0 / 0, 0 | 0, 0 / 0, 1 | 1, 0 / 6, 6 | 0, 2 / 5, 4 | 40, 35 / 9, 13 \* |
| 60, firearm | 0, 0 / 0, 0 | 0, 0 / 3, 2 | 0, 0 / 13, 12 | 4, 2 / 12, 15 | 57, 39 / 23, 29 \* |
| 60, piercing | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 3, 3 | 0, 0 / 5, 5 | 4, 3 / 13, 24 |

| big biters (375 health, armour 8 / 10 %): turrets, magazines | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| 0 | 12, 15 | 18, 15 | 2, 6 | 19, 14 |
| 8, firearm | 55, 11 / 8, 8 \* | 15, 15 / 0, 0 \* | x, 11 / x, 0 \* | x, 17 / x, 0 \* |
| 8, piercing | 18, 48 / 8, 8 \* | 18, 11 / 0, 0 \* | 3, 12 / 0, 0 \* | 13, x / 0, x \* |
| 24, firearm | 2, 19 / 18, 17 \* | 23, 17 / 0, 0 \* | 11, 10 / 0, 7 \* | 11, 12 / 0, 0 \* |
| 24, piercing | 14, 16 / 18, 17 \* | 18, 28 / 0, 7 \* | 10, 12 / 0, 0 \* | 14, 13 / 0, 0 \* |
| 60, firearm | 3, 30 / 29, 49 \* | 34, 10 / 10, 9 \* | 3, 5 / 0, 0 \* | 6, 20 / 6, 0 \* |
| 60, piercing | 0, 1 / 15, 21 | 16, 39 / 28, 30 \* | 13, 13 / 0, 7 \* | 15, 15 / 6, 0 \* |

* **No turrets:** a wave destroys 0 - 23 machines in its three minutes (median 12) whatever its
  size and unit type: the buildings are eaten one after the other and the attackers spend
  most of the time walking between them.
* **Small biters** (the only attackers below evolution 0.2): 8 turrets kill groups of up to 40
  without a loss worth mentioning (0 - 1 machine), a group of 80 costs 1 - 6 machines and 1 - 4
  of the 8 turrets, a group of 160 breaks 8 turrets with firearm magazines (10 - 27 machines).
  24 turrets lose at most one machine up to 160 attackers, but 2 - 4 turrets from 80 on.
* **Medium biters** (from evolution 0.2 on; 75 health, 4 flat / 10 % physical armour) make
  firearm magazines nearly useless: a round does 0.9 damage instead of 5, 8 - 13 magazines per
  kill.  8 turrets with firearm magazines hold 5 of them and lose 2 - 3 turrets doing it; 24
  hold 10; 60 hold 20 - 40 and lose 12 - 15 turrets.  With piercing rounds (3.6 damage, 1.4 - 4.4
  magazines per kill) 8 turrets hold 5 - 10, 24 hold 40 (losing 4 - 6 turrets), 60 hold 80
  (losing 13 - 24).
* **Big biters** (from evolution 0.5; 375 health, 8 flat / 10 %) are beyond gun turrets without
  damage upgrades: a piercing round does 0.45 damage (110 - 120 magazines per kill), a firearm
  round 0.18 (about 280).  Five of them destroy 8 of 8, 17 - 18 of 24 or 15 - 49 of 60 turrets.
* **Magazines per kill**, small biters: firearm 0.1 - 0.7 (median 0.3; a kill takes 3 rounds of
  a magazine's 10), piercing 0.1 - 0.5 (median 0.2); the more turrets fire at once the more is
  wasted on targets that are already dying.

**(b) Whole games** (`--seeds 200 202 --hours 6 --turrets 0 8 24 60 --ammo firearm-magazine
piercing-rounds-magazine`, `runs/real_threat_turrets.json`): six game hours of the strategist's
peaceful policy; N turrets with 100 magazines each are handed over once, after 30 minutes
(60 - 100 machines stand then), and placed at once.  The script crafts poles when the network
has holes (11.7).  "Lost within 18 tiles of a turret" counts lost machines that stood in
range of a turret that was still standing at the end.

| seed | turrets (placed) | magazines | attack groups: units (largest) | killed | machines lost | 1st / 10th / 50th loss (h) | lost within 18 tiles of a turret | magazines per kill | turrets left | technologies / machines / working at 6 h |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 0 (0) | - | 6: 127 (63) | 0 | 571 | 1.14 / 1.15 / 1.15 | - | - | - | 28 / 31 / 0 |
| 200 | 8 (8) | firearm | 14: 488 (106) | 488 | 150 | 1.60 / 5.72 / 5.74 | 13 (9 %) | 0.77 | 4 | 51 / 304 / 85 |
| 200 | 8 (8) | piercing | 34: 791 (62) | 791 | 227 | 1.21 / 3.98 / 4.22 | 33 (15 %) | 0.39 | 5 | 50 / 280 / 24 |
| 200 | 24 (24) | firearm | 73: 2124 (143) | 2075 | 445 | 3.54 / 3.73 / 3.78 | 26 (6 %) | 0.33 | 16 | 53 / 387 / 39 |
| 200 | 24 (24) | piercing | 75: 3540 (200) | 3539 | 530 | 3.25 / 3.48 / 3.67 | 74 (14 %) | 0.27 | 21 | 55 / 352 / 38 |
| 200 | 60 (60) | firearm | 108: 4224 (200) | 4219 | 317 | 3.16 / 3.37 / 3.38 | 67 (21 %) | 0.34 | 58 | 58 / 526 / 219 |
| 200 | 60 (60) | piercing | 102: 7534 (200) | 7275 | 722 | 2.74 / 3.26 / 3.61 | 120 (17 %) | 0.17 | 49 | 59 / 449 / 68 |
| 202 | 0 (0) | - | 2: 12 (6) | 0 | 143 | 1.50 / 1.51 / 1.62 | - | - | - | 30 / 48 / 1 |
| 202 | 8 (8) | firearm | 18: 903 (200) | 677 | 116 | 1.14 / 1.75 / 2.40 | 15 (13 %) | 0.46 | 4 | 41 / 139 / 12 |
| 202 | 8 (8) | piercing | 34: 2370 (200) | 2115 | 242 | 1.09 / 1.10 / 2.85 | 50 (21 %) | 0.31 | 4 | 47 / 262 / 46 |
| 202 | 24 (24) | firearm | 25: 1816 (200) | 1668 | 187 | 1.11 / 1.12 / 4.51 | 33 (18 %) | 0.42 | 15 | 30 / 226 / 132 |
| 202 | 24 (24) | piercing | 98: 4211 (200) | 3676 | 1270 | 3.38 / 3.51 / 3.67 | 91 (7 %) | 0.29 | 18 | 58 / 442 / 53 |
| 202 | 60 (60) | firearm | 157: 10315 (200) | 9791 | 1563 | 1.41 / 2.05 / 2.46 | 289 (18 %) | 0.27 | 37 | 58 / 311 / 51 |
| 202 | 60 (60) | piercing | 131: 3897 (200) | 3386 | 476 | 3.58 / 3.64 / 3.78 | 33 (7 %) | 0.22 | 58 | 59 / 609 / 398 |

* **What holds, and for how long.**  Without turrets the factory is dead within minutes of
  the first attack (1.1 - 1.5 h) and stays dead.  With turrets it lives on and keeps
  researching (41 - 59 of 61 technologies after six hours in 11 of the 12 games, 30 in the
  twelfth, against 28 - 30 without turrets), and most attackers are killed (488 - 9791 per game,
  75 - 100 % of the units in the logged groups).  But no single batch of turrets kept the losses
  away for six hours: the tenth machine was lost after 1.1 - 5.7 hours, and 116 - 1563 machines
  were lost in all.
* **Where the attackers get through.**  79 - 94 % of the machines lost stood more than 18 tiles
  from every turret.  The batch covers the factory of minute 30; later the factory has up to
  600 machines, most of them outside that cover, it pollutes up to 2200 per minute instead of
  250, and the groups reach the game's limit of 200 units.  What is lost is mostly electric
  drills, steel furnaces and assembling machines.  Of the turrets 3 - 4 of 8, 3 - 9 of 24 and
  2 - 23 of 60 were lost in the six hours.
* **Ammunition:** 0.17 - 0.77 magazines per kill (median 0.3) as in the waves; 12 - 82 magazines
  per turret in six hours.
* These games are chaotic: one early loss changes what the strategist builds and with it
  every later attack, so two runs of one row can differ by a factor of two or more.  The
  ordering of the rows carries no meaning beyond "0 turrets = dead"; the wave table (a) is
  the reproducible measurement.

**(c) A defence that grows with the factory** (`--defend --seeds 200 202 204 --hours 6`,
`runs/real_threat_defend.json`).  The scripted strategist's own defence
(`ScriptedConfig.defend`, written by the strategist's engineer while these measurements
were running) makes turrets and firearm magazines itself, about 0.15 turrets per machine;
nothing is handed over.  The executor places, loads and repairs them as described below.

| seed | turrets standing after 1 / 2 / 3 / 6 h | attack groups: units (largest) | killed | machines lost (of them turrets) | first loss (h) | evolution at 6 h | technologies / machines / working at 6 h |
|---|---|---|---|---|---|---|---|
| 200 | 11 / 42 / 67 / 83 | 72: 1475 (87) | 1475 | 5 (2) | 2.48 | 0.18 | 52 / 544 / 212 |
| 202 | 12 / 42 / 148 / 158 | 186: 10718 (200) | 24808 | 337 (137) | 2.57 | 0.42 | 55 / 889 / 500 |
| 204 | 18 / 40 / 51 / 67 | 57: 1971 (87) | 1966 | 1 (1) | 4.62 | 0.24 | 53 / 383 / 145 |

* On seeds 200 and 204 what attacked in six hours was killed (1475 of 1475 and 1966 of 1971
  units in the logged groups) for the loss of 5 and 1 buildings - the policy of 11.5 keeps up
  with the factory when turrets keep coming.
* On seed 202 the factory grew to 950 machines, polluted 3400 per minute and was attacked by
  more than 10 000 units; evolution reached 0.42 and with it spitters (3297 in the logged
  groups) and medium biters (2036), against which firearm magazines do little (see (a)).  From the
  fourth hour it lost 46, 138 and 139 buildings per hour, 137 of the 337 being turrets, while
  killing 6400 - 8900 units per hour - and it still stood with 500 machines at work.  What
  breaks a gun-turret defence in the end is therefore evolution, not numbers of small biters:
  piercing rounds from evolution 0.2, damage upgrades or flamethrower turrets before 0.5.


### 11.5 Where turrets go

BUILD(`gun-turret`) and BUILD(`flamethrower-turret`) name no place; `macro_defence.lua` chooses
it each time from the factory as it stands (the choice is cached while nothing changes; its
cost was not measured separately).

* **Assets.**  Every machine the agent has built weighs 1 + its pollution per minute / 6
  (attack groups head for polluted places: a burner drill weighs 3, an electric drill 2.7, a
  boiler 6, an assembling machine 1.7, a lab 1), times 1 ... 2 on the side of the factory that
  faces the nests (the nests within `nest_radius` = 700 tiles of the spawn are listed at reset
  and every five game minutes; nearer nests count more).  A place where a machine was lost in
  the last 15 game minutes weighs 3 more, so new turrets follow the attacks.  Weights are
  summed in cells of 6 tiles.
* **Batteries.**  Turrets stand in groups: turrets within 8 tiles of a battery's first turret
  belong to it, and a battery covers the assets within 14 tiles (a gun turret shoots 18).
* **The next turret** goes where it adds most protection.  Assets covered by c turrets count as
  protected to c / (c + 3); the turret either joins a battery or founds a new one (at least 12
  tiles from the others), whichever raises the protected weight more.  A battery of one is
  completed to a pair first, so turrets are always within reach of another one.  The effect:
  the district gets the first turrets, and every other cluster that pollutes - each ore field
  with drills, the power plant, the oil field - gets a pair long before the district has all
  it could use.  Measured in the games of 11.4 (b), turrets placed at minute 30 on seeds 200 /
  202: of 8 turrets 4 stand in the district (within 30 tiles of the spawn) and 2 + 2 at the
  two nearest ore fields with drills; of 24, 12 / 15 in the district and 2 - 4 at each of three
  to five other places; of 60, 34 / 31 in the district.
* **The spot** is the free one nearest to the battery on a 3-tile grid (no water, no ore, no
  pole node, nothing in the way; trees and rocks are cleared as for every build), so there is
  a tile to walk between two turrets.  A district slot that a turret has taken is skipped by
  the planner like any occupied slot.  Flamethrower turrets face away from the middle of the
  factory.
* `site_ok` of a turret kind is true while one of the 40 best places has a free spot within
  12 tiles; gun turrets need no poles (`pole_need` = 0).  A turret that dies is a lost machine
  (`losses`), its spot is free again.

### 11.6 Ammunition, flamethrower fluid, repairs

All of it is done by the daemon (every 30 ticks) from the stockpile, like the feeding of
machines:

* **Gun turrets** are kept at `turret_magazines` = 10 magazines (refilled when fewer than 5 are
  left) of the best type of `ammo_priority` the stockpile holds - what an inserter would keep
  in them.  The slot holds one type: when better magazines arrive, the worse ones go back to
  the stockpile.  Magazines inside turrets are not part of `stock`; they are lost with the
  turret.  Without magazines in the stockpile a turret does nothing (tested: 12 small biters
  destroy the camp around four empty turrets).
* **Flamethrower turrets** are refilled to 100 units when they hold fewer than 50, with the
  first fluid of `turret_fluid_priority` that the fluid stock has; a turret keeps the kind of
  fluid it holds.
* **Repairs.**  Every damaged entity of the agent (machines, chests, poles, turrets) regains up
  to `repair_hp_per_s` x 0.5 s = 60 health per daemon run, turrets first, as long as the
  stockpile has `repair_item`.  One pack restores 600 health - the game's own value (durability
  300 x repair speed 2); packs are taken from the stockpile as they are opened and counted
  as consumed.  The rate of 120 health per second and building is an assumption: the game's
  manual repair could not be driven from a script (`repair_state` of a player-less character
  does nothing), so the rate at which a player repairs was not measured.

### 11.7 Limits with enemies

* Turrets are never moved.  A turret protects what stands within about 18 tiles of it at the
  time of the attack; what is built later needs turrets of its own (11.4).
* Gun turrets only shoot what comes to them; the executor has no action against nests, no
  walls and no mines, so expansion parties settle nearer and nearer (11.3) and the attacks
  grow with the factory's pollution.
* The executor heals the pole network and re-wires machines only from the stockpile: an agent
  that never makes poles keeps its holes.  `scripts/real_threat.py` therefore adds a reflex
  that crafts poles for a broken network; the scripted strategist makes poles only when a
  placement needs them.
* A BUILD moves to another site while enemy units stand on the planned one (11.1).
* The repair rate is assumed (11.6).  Flamethrower turrets are fed and tested against one
  wave, but not part of the measurements of 11.4.
* `kills` counts everything the player force kills - with turrets only units; nests and worms
  never come into range.

## 14. Counters and `virtual_scope` (wave 1, slice E, stage 1)

Code: `macro_logistics.lua` (the counters), `macro.lua` (`derive_virtual`, the ops `macro_counters`, `macro_logi`), `macro_plan.lua` (clearing
counts), `factorio_rl/envs/real_backend.py` (`counters_report`, `write_sidecars`, `_measured_features`).  Tests: `tests/test_real_macro.py`
(the counters on a known layout, on a defended layout, the derived `virtual_scope`).  The record format is that of `docs/LOGI_EVAL.md`
section 5 (`logi-counters/3`: steam and every fluid by name, no `moved_unlisted`, `other_moves` with the keys `mine`, `pickup`, `ore_moved`,
`drill_moved`, `cheat`; `real_moves` optional).

### 14.1 The counters (every game, default MDP included)

Every move of an item or fluid between the stockpile and an entity that a script makes is counted in the flow scope it belongs to, per
item and cumulatively (`S.mv[scope].inserted | removed`; `logistics.count`).  `inserted` is what went INTO an entity, `removed` what
came OUT of one:

| scope | counted where | inserted | removed |
|---|---|---|---|
| `ingredients` | `feed`, crafters | ingredients put into a machine | - |
| `products` | `collect`, crafters | - | products taken out of a machine |
| `drill_output` | miner chests, pumpjacks, and the chest and fuel of a drill that is moved or picked up | - | ore, crude oil |
| `fuel` | `refuel`, and the fuel slot of a drill that is moved or picked up | fuel into burners | fuel taken back out |
| `boiler_water` | boilers, offshore pumps | water into a boiler | the offshore pump's credit to the stockpile |
| `steam` | boilers to engines | steam into an engine | steam out of a boiler |
| `lab_packs` | `feed` on a lab | packs into labs | - |
| `silo_parts` | `feed` on the silo | rocket-part ingredients into the silo | - |
| `ammunition` | turrets | magazines and flamethrower fluid into a turret | magazines taken out when better ones arrive |
| `repairs` | the repair step | repair packs used | - |
| `depot_hauling` | a cell's depot chest (a later stage; zero and not declared in the default game) | - | - |

Moves that belong to no scope are kept apart in `other_moves` (required, five keys, each a cumulative non-negative gross count per item):
`mine` (hand mining yield), `pickup` (the machine and chest items an exhausted drill returns when it is picked up), `ore_moved`, `drill_moved`
(below), `cheat` (the test-only `macro_cheat` op).  Counts of what was placed and cleared (`placed`, `cleared`) are required too.  **Steam is
a name of `moved` and `path` like any item**: the names are those of the game data (`spec.gd.items`, which has steam; the spec's own item list
does not, and `spec.py` is unchanged), so the steam the daemon hands from boilers to engines is in the `steam` scope and in `path["steam"]`;
`moved_unlisted` is gone.  `real_moves` (optional) is omitted by this stage: no real entity exists yet (the job stage, 14.3, emits it
once a cell stands).

Per item, `path` takes `consumed` and `produced` from the game's own production statistics at the time of the report (the same numbers as the
observation's `consumed` and `produced`) and `daemon_inserted` and `daemon_removed` as the sums over the scopes, so the format's own check
(sum over scopes = path) holds by construction.  `entities`: `lost` counts machines (`machines`, `turrets`) when a registered machine is
destroyed and `poles` from the planner's pole losses; `rebuilt` counts a BUILD of a kind that has lost machines (the loss is then paid
back), and `poles` the poles the planner put back.  `belts` and `inserters` read zero until a job's inserters are counted as entities of
their own (a later stage).

**What `other_moves` holds, and what is not a move.**  `mine`: the yield of hand mining, put into the stockpile by the script.  `pickup`:
the machine and chest items an exhausted drill returns.  `cheat`: the test-only `macro_cheat` op, gross (a negative item count adds what
was really removed as a positive count of its own: the format refuses a falling count; fluids are counted too).  `ore_moved`: ore that a burner drill gathers under itself (`gather_slot_ore` destroys the ore
tiles of its slot and creates them again under the drill, amounts conserved): ore does not enter or leave the world, it is counted here
by resource and belongs to the abstraction `free_drill_moves`.  `drill_moved`: drills the daemon re-created on a fresh slot (`move_drill`;
the drill and its chest are also counted in `placed`).  Rocks the planner clears for a site (`cleared.rocks`) give nothing: the game's
rock entities carry mining results (stone and coal, from the prototype's `mineable_properties.products`) that a player mining the rock
would receive; the executor destroys the entity and credits none of it (abstraction `free_clearing`: clearing is free and gives nothing,
so a game that clears many rocks is poorer in stone than a player's would be).

**What `path.*` contains, per source.**  `consumed` and `produced` are the game's own item and fluid statistics (the same numbers as the
observation) and are NOT purely the game's: the scripts add to them (`on_flow`) in exactly four places.  (1) `produced`: hand-craft products
when the craft queue finishes a craft (`sync_crafts`: the game does not count items a script makes, and a hand craft that is begun and
finished by the script is accounted here); (2) `produced`: the yield of MINE (`other_moves.mine`); (3) `produced` of water: the
offshore pump's credit to the stockpile's water pool (the same number as `boiler_water.removed`); (4) `consumed`: the repair packs the repair
step spends (the same number as `repairs.inserted`).  Everything else (drills, furnaces, assemblers, labs, boilers, pumpjacks, rockets)
is the game's native count.  The known-layout tests therefore check the scopes against quantities that the scripts do not write: the
entities' inventories and fluid boxes, the stockpile, the turrets' ammunition slots, and the game's statistics for steam and crude oil.

`RealBackend` asks the mod for a report (`macro_counters`) at the start of every game, whenever `RealConfig.counters_every` (300) game
seconds have passed since the last one (the format asks for at most 600), and when a game ends (`_close_game_records`, before the server is
stopped) or when `scripts/play.py` asks for the end of a game it has not reset.  A final report (or the abort of a running job) that
fails there is never swallowed (review 2, bug 5): it is logged at WARNING and written down as a marker (`what`, `error`, `last_report_t`,
`game_t`) in `RealBackend.final_report_archive` (aligned with `counter_archive`), in the game's `job_stats` as `final_report_missing`
(`scripts/play.py` copies `job_stats` into the trace's meta) and by `write_sidecars` in `X.final_report_missing.json`.  It is recorded and
not re-raised: the call runs in the middle of a reset or a close, where a dead server is a normal cause and an exception would skip the
archiving and the other envs' resets; the two steps (report, job abort) are tried independently, so a failed report does not cost the
running job its record.  **The audit reads the marker (slice P2, `trace.load_final_report_marker`):** a game with `X.final_report_missing.json`, or with
`final_report_missing` in its meta's `job_stats`, is UNAUDITED (`audit_trace.py` exit 3, never `audited`), the marker's fields are printed, a malformed marker
is refused (exit 2), and a marker that names the job abort (or comes from the meta alone) flags the job statistics INCOMPLETE.  `scripts/play.py` stamps
`final_report_forced` in the real game's trace meta: for such a trace the last counters report must lie within 1 s of the end of the game, which catches a
final report that went missing without a marker (docs/LOGI_EVAL.md section 5.1).  **A game that HAS the marker is UNAUDITED whatever the stamp says (slice P3):** the marker
explains why the last report is missing, so the one-second rule is not applied to it (`audit_coverage(..., final_marked=True)`; before, the stamp made the rule fail
the game and `audit_trace.py` exited 1 where this text promised 3); a finding elsewhere in the same game still gives 1.  The stamp cannot be switched off from outside: a
settings file `X.logi.json` whose `final_report_forced` contradicts the trace's own stamp is refused (exit 2).  `scripts/play.py` moves the old trace and the files of an earlier game of
the same `--name` (`trace.SIDECAR_SUFFIXES`: counters, jobs, marker, counts, settings, audit text) together into `replaced/X.<UTC time>/` (`trace.move_aside`, fourth review A9) before it starts (a `--name` with a path separator or `..` is refused, so the move cannot leave `runs/play`), so a leftover `X.jobs.jsonl` is never read with the new
trace.  `scripts/play.py` writes `X.counters.jsonl` (and
`X.jobs.jsonl` when jobs ran, a later stage) beside the trace, **before** it reads the job records for the piece table and the job statistics (the write ends a job still running with its record, so that job's `skill_hash` is in them).  A consequence: the sidecars are written before the trace is saved.  **Since slice P3 `RealBackend.write_sidecars` of a game that is still running guards its two calls** (the job abort and the forced report, `episode_counters`): when either raises it logs a WARNING, writes the marker `X.final_report_missing.json` (`{what, error, last_report_t, game_t}`, built by the same `_final_marker` as in `_close_game_records`), puts the error text into the game's `job_stats` as `final_report_missing`, writes the counters it has, and returns, so `play.py` saves the trace with the marker and the game audits as UNAUDITED instead of being lost.  A failure for a game that is not the one in progress (a bad `episode` number) is still raised: that is a bug, not a marker.  Emitting counters changes nothing in the game: the counters are additions in Lua tables,
the reports are read-only calls between steps.

**Snapshot version 3 (measured evidence, logged by the mod).** Under `RealConfig.record_log` (`scripts/play.py` sets it) the bridge's `macro_evidence` op (read-only) reports what the machines hold in their output slots and fluid boxes and what the cells' own movers delivered and took out, `RealBackend.raw()` asks for it once per decision, `trace.snapshot()` writes it into every snapshot, and the mod writes its own SHA-256-chained log of the actions it ran and of those reports (`script-output/macro_log.jsonl`, collected as `X.modlog.jsonl`). The audit holds the removals, the fluid balance and the cells' real moves to the measurement, and checks the trace against the log; "consistent with the mod's unsigned log" (log-consistent: two agreeing files, not a proof of either; the 0.25 residual needs the log collected out of process, which nothing does today). A state-changing op outside the protocol (`macro_cheat`, `macro_profile`, the test-only `macro_test_kill_cell`, which refuses unless `macro_reset` is given `test_ops`) and any console command other than `/rl` write a line to that log, and the audit refuses such a game. It changes nothing in the game (counters and job log byte-identical to the previous code's); an untraced game pays nothing. docs/LOGI_EVAL.md section 5.6 has the rules, the limits, the residual tables and the cost.

**What the fifth review added to the audit (docs/LOGI_EVAL.md 5.7).**  The mod's log is format 5 (evidence `lua_version` 5; docs/LOGI_EVAL.md 5.10): every skill job (the real builder's too, its start written at the end and marked `late`) writes a `job_start` line, a `job` line with `rh`, the hash of the whole job record (machine_status included), and a `job_skill` line with the skill identity, window and level the executor ASSERTED (`macro_skill.lua`, `macro_job_skills`), and the audit compares them with `X.jobs.jsonl` (docs/LOGI_EVAL.md 5.8); a job log the log does not witness gets no cell credit in a simulator trace and is printed as "job log not independently witnessed" in a real one.  The evidence is `lua_version` 4: `direct` / `direct_unmeasured` say how much of each fluid the machines whose fluid boxes join a maker's could have taken without the daemon (`LuaEntity.get_fluid_box_neighbours`; a pipe, a tank or a consumer without a recipe in the way makes the fluid unmeasured); the audit holds the daemon's fluid counters to the full floor less that.  (Version 3's `links`, fluid segment ids, are unusable for machines: the API gives none for a machine's own fluid boxes.)  **For an executor that builds pipes (CONNECT with pipes):** the daemon's fluid counters would move less than the statistics say (the pipe carries the rest); the floors of 5.7 tolerate 75 % of that, a larger share needs the executor to report what its pipes carried as a real fluid move (LOGI_EVAL section 8) and the audit to credit it; the game has no flow statistic for a pipe.  `play.py --render` uses the read-only op `macro_world_dump`; a `/sc` anywhere in a game is a console line in the log and refuses it.


### 14.2 `virtual_scope`: read from the game, recomputed on every report, constant through a game

`derive_virtual` (macro.lua) reads the declaration from the game and the backend asks for it again on EVERY counters report; if it
differs from the first report the backend raises (`virtual_scope changed during the game`), so a flip in the middle of a game (the
character made destructible, the inventory bonus removed) is an error and never a stale declaration.  The entries are of two kinds, and
the table says which: **DERIVED** from state that can differ between games or change during one, or **DECLARED** because the code path
always runs (a constant of the executor: such an entry is true of every game of this mod, and no state can contradict it).  The list is
not "derived from nothing": the DECLARED entries are constants and say so.

| class | kind | declared when | read from |
|---|---|---|---|
| `ingredients`, `products` | DERIVED | the spec has a crafting machine | `S.kinds` roles |
| `drill_output` | DERIVED | the spec has a drill or a pumpjack | roles |
| `fuel` | DERIVED | there is a fuel priority list | `S.fuel_priority` |
| `boiler_water` | DERIVED | there is a boiler or an offshore pump | roles |
| `steam` | DERIVED | there is a boiler and an engine | roles |
| `lab_packs`, `silo_parts` | DERIVED | there is a lab, a silo | roles |
| `ammunition` | DERIVED | a turret kind and ammunition or turret fluids | roles, `S.ammo_priority`, `S.turret_fluids` |
| `repairs` | DERIVED | a turret kind and a repair item | `S.repair_item` |
| `depot_hauling` | DERIVED | the job kinds, or the logistics variant's depot service, which `port_selection` already reads (never in the default game, where `depot_service` is false) | `S.job_kinds`, `S.depot_service` |
| `flat_build_time` | DERIVED | some kind is built instantly (no job skill) | `S.job_kinds` |
| `character_indestructible` | DERIVED, read now | the character cannot be damaged | `S.char.destructible == false` |
| `inventory_bonus` | DERIVED, read now | the force's inventory bonus is positive | `force.character_inventory_slots_bonus > 0` |
| `hand_mining_bookkeeping` | DERIVED | the spec has mine targets | `#S.mine_targets` |
| `stock_caps` | DERIVED | the spec has stock caps | `S.cap_base` |
| `battery_planner` | DERIVED | the spec has a turret kind | roles |
| `port_selection` | DERIVED | the spec is a logistics variant; it also names the executor's grant of a free depot chest of the arena level's scenery type at every job (14.3), counted in `job_stats.depots` | `S.depot_service` |
| `oracle_skill_stub` | DERIVED | a kind has a job skill (the oracle stub) | `S.job_kinds` |
| `free_clearing` | DECLARED | clearing trees and rocks costs nothing (and gives nothing) | `P.clear_cost`, a field that is always false |
| `free_drill_moves` | DECLARED | the daemon relocates an exhausted drill at no cost, and moves its ore (`other_moves.ore_moved`) | `logistics.relocate` is always set |
| `hand_craft_from_stockpile` | DECLARED | the character crafts from the stockpile, which is its own inventory | `S.stock_is_character`, always true |
| `pole_healing` | DECLARED | the executor puts destroyed poles back | `heal_poles` is always called |
| `pole_lattice_wiring` | DECLARED | the lattice is the only wiring | `P.lattice`, always true |
| `planner_site_choice` | DECLARED | the planner chooses every site | `find_site` is always used |
| `stockpile_hub` | DECLARED | every item passes through the stockpile, no other store | `S.depot_hub`, always false |
| `character_only_courier` | DECLARED | the character is the only carrier | `S.couriers`, always 1 |

**What `character_only_courier` also covers, named here because no class names it.**  (1) The character is TELEPORTED off a site before the
planner builds on it (`move_character_away` in macro_plan.lua: the only movement of the character in a default build; the character never
walks).  (2) Any walking the executor charges (a later stage) is the straight line to the site, ignoring obstacles (water, cliffs,
trees, buildings), followed by a teleport.  A player's walk is neither; slice G should say whether these need their own class.

`test_the_declared_virtual_scope_is_derived_from_the_games_state_and_never_changes` plays a game whose executor setting `inventory_bonus`
is 0 and finds exactly that class missing, makes the character destructible in a running game and finds the next report raising, and
finds `depot_hauling` absent from the default game.  The audit's minimum (`trace.min_virtual_scope`) no longer lists `depot_hauling` for the default variant (slice G), so the default game's declaration
passes `audit_virtual_scope` as it stands (the test asserts `audit_virtual_scope(spec, first) == []`).  What the format cannot show: an abstraction without a counter can only be declared, so a
declaration that is wrong in the other direction (declared real, but virtual) is not caught by the audit; for the DECLARED entries the
only defence is this table.

### 14.3 The job protocol and the action interface (wave 1, slice E, stage 2)

Code: `macro_skill.lua` (the job and the two ops of the interface), `macro.lua` (`use_cell`, `do_build`, the cell plan in `refresh_plans`),
`macro_plan.lua` (`cell_class`, `node_plan`), `macro_logistics.lua` (`serve_cell`), `factorio_rl/skills/` (`task.py`, `view.py`, `oracle.py`,
`checkpoint.py`, `driver.py`, `jobs.py`), `real_backend.py` (`_drive_jobs`, `_poll_jobs`, `_builder_fields`).  Tests: `tests/test_skill_job.py`.

**When a BUILD is a job.**  Under `MacroSpec(logistics="inserters")` a BUILD of a furnace kind is a job only when the cell can be built:
(1) a cell site exists, (2) the bill of materials is in stock, (3) the factory has power (an engine stands).  Otherwise it is the flat build of
the default game (a fallback `flat_build_time` already declares), with the flat site and its `pole_need`; the observation's `site_ok` and
`pole_need` follow whichever of the two the next BUILD of the kind would be.  The first version refused the furnace BUILD when the cell could
not be built; the scripted strategist crafts neither inserters nor chests, so it built no furnace at all and reached 0 of 62 technologies
(reviewer's finding, replacing the earlier remark that the stall was the policy's and not the executor's: it was the executor's).  The bill
is the inventory of the arena level the skill is trained on (`factorio_rl/envs/micro_levels.py`, level 4): 2 inserters, 1 stone furnace,
1 wooden chest.  Nothing of the bill is granted: it is taken from the stockpile at the start and what the job does not use goes back.  The DEPOT chest (the
cell's source, the arena's ore chest) is a **grant**: the executor creates, free, at a fixed tile of the block, a chest of the level's SCENERY type
(`TaskSpec.layout_entities[0]`, the arena's iron chest: not a vocabulary type, so the agent's own wooden chests stay distinguishable, exactly as in
the arena).  It is not in the bill and costs nothing; it is scaffolding named under `port_selection` and counted in `job_stats.depots` (one per job).  One builder (the character) runs one job at a time: a second BUILD of a job kind while a job runs is refused as
`builder_busy` and nothing happens (its own `refused` reason and counter, not an enemy block).

**Lifecycle.**  `begin`: the planner chooses the cell's block (`planner_site_choice`), the trees and rocks on it are cleared
(`free_clearing`; the job's own count, fixed at the end of `begin` from the planner's counter as it stood before the site was
prepared), the bill is taken, the poles of the cell are placed as for any build
(`pole_lattice_wiring`), the depot is placed.  `walk`: `ceil(straight-line tiles / running speed)` ticks are charged, then the character is
placed at the block: a **teleport after a charged straight-line walk that ignores obstacles**, named under `character_only_courier`
(no class of its own; the ruling is the coordinator's).  `act`: the skill acts through the interface below; every action costs `place_ticks`
(30, a declared guess like the flat build time) of game time.  `measure`: after `done` (or the step budget) the factory runs `measure_ticks`
(1200, or three crafts of the machine when its cycle is longer: a steel plate takes 16 s) and the furnace's `products_finished` over that window gives the cell's flow.  End: `connected` (the furnace made products and every
inserter has power), `partial` (it did not; **the cell stays**: the strategist decides), `failed` (the skill ended without the machine, or
every placement was refused; the parts are taken back), `entity_destroyed`, `character_died`, `timeout`.

**The record is true.**  `removed` is counted after the undo (every part taken back counts one, a `remove` action counts one);
`items_spent` is what was really consumed (taken minus returned: a failed job spends only its poles, which stay in the world);
`clearing` is what the planner removed for THIS job's block and poles, between the start of the BUILD and the end of `begin` (not the
difference of the global counter at the job's end, which also held the trees and rocks of the flat BUILDs the strategist makes while the
job runs: review 2, bug 8); undo returns the CONTENTS of the parts to the stockpile (counted as removals in
`depot_hauling`, `ingredients`, `products` and `fuel` by where they were) and then the parts themselves; `trips` is 0 and `store_dist` 0
(the depot is beside the cell: there is no carrying); `actions` counts the actions used.  A failed job leaves the site free for the
next one (`plan.free_site`) and the registry as it was (checked by the tests on the unit table).

**The job's window and its parts (review 2, `tests/test_skill_job_e7.py`).**  `macro_job_obs` writes every entity of the window that the
job did not place as FIXED.  The set of the job's parts is keyed by `unit_number`, not by the LuaEntity (find_entities_filtered returns
other objects than the ones `J.owner` holds, so every part read as FIXED: the game test fails on that before the change).  The API doc
(`LuaEntity.unit_number`): set only for entities inheriting from `EntityWithOwnerPrototype` (and item-request proxies and ghosts), which
is every type the job places; for one that has none the code falls back to the tile of the entity's position and its name (it does not use
`script.register_on_object_destroyed`, whose registration number is stable for any object but is a permanent global side effect).  The
depot is registered only once the machine stands, so a depot destroyed before that told nobody: `macro_job_obs` and `macro_job_step` now
end the job `entity_destroyed` (`the depot chest is gone`) instead of reading an invalid entity.  **Lost and rebuilt cells.**  A cell lost in the game counts its
parts besides the machine as lost, by the prototype's TYPE (`inserter` -> `inserters`, `electric-pole` -> `poles`, `transport-belt`,
`underground-belt`, `splitter` -> `belts`, everything else, the chests, -> `other`; the poles go to `poles_lost` / `poles_healed`, which
`macro_counters` reports as `entities.*.poles`); the depot is scaffolding and is not counted.  The lost parts are queued PER KIND, oldest
first (`S.lost_cells[kind]`), beside the machine's own pool `S.lost_pending[kind]` that the flat BUILD uses.  **Rebuilt is counted when a
job ENDS with its cell standing** (`connected`, `partial`, or a kept cell), not when a part is placed: the machine is rebuilt when the kind
has a lost machine pending (it takes one from `lost_pending`), and the parts are credited, class by class and no more than were lost,
against the oldest queued lost cell of the same kind and for the parts standing at the end.  A job that fails takes its parts back and
counts nothing, and leaves the pending machine for the next one; a part removed and placed again counts once.  A lost cell that a FLAT
BUILD replaces (no bill in stock) is not rebuilt as a cell: the flat build counts the machine, and the cell's queue entry is dropped the
next time a job of that kind ends or a cell of it is lost (entries beyond `lost_pending` are dropped), so its parts stay counted lost,
are never credited to another kind's job and never wait forever.  Limit: pairing is by kind and age, so when machines of a kind are
lost both as cells and as flat machines, the oldest queued cell is paired with whichever rebuild comes first.  `do_build` refreshes the planner's plans before it reads
`S.cell_ok` for a job kind (a stale 1 refused the BUILD with "no site").  All of it is inside the job protocol: with the variant off no
job kind exists and none of these code paths runs.

**The action interface (what a policy trained in the arena sees).**  Two bridge ops, with the arena's own encoding
(`factorio_rl/envs/micro_env.py` `ArenaSpec`, level 4 of `micro_levels.py`: vocabulary inserter, stone furnace, wooden chest, electric
mining drill, small electric pole; window 12 x 12; 8 placement steps; the goal plane marks the ore chest):

* `macro_job_obs(classes)` returns the raw facts of the window of the running job, centred on the cell's block: plane writes made by
  `planes.lua` (the encoder of the arena's mod), one row of free anchors per mask class (`can_place_entity` with the manual check and
  `not can_fast_replace`, as the arena's rows), the tiles of what the job placed, the bill, the goal tile, the tiles that are blocked and the
  ore.  `factorio_rl/skills/view.py` (`JobView`) assembles the observation `[1, obs_dim]` and the mask `[1, n_actions]` with the arena's own
  `ArenaVecEnv._apply_sense`, `_apply_rows`, `_build_mask` and `_observe`, called on a one-arena stand-in: the tensors are the arena's by
  construction, not a second implementation.
* `macro_job_step(kind, t, x, y, d)` takes ONE action in the arena's encoding (`place` of vocabulary type `t` at window tile `(x, y)` with
  direction index `d`; `remove` of the job's part at a tile; `done`).  It refuses what the mask would forbid and says why (`s = 2`, no time
  charged); every other action advances the job clock by `place_ticks`.

`factorio_rl/skills/driver.py` (`SkillDriver`) is the loop `job_obs -> policy -> job_step`.  A policy is any object with
`act(obs, mask) -> action`, `reset()` and `skill_hash`: `OracleSkillStub` (`oracle.py`: the scripted solver acting THROUGH the interface from the observation only.  It asks slice C's
`micro_oracles.Level4Oracle` (`_solve(planes, mask)`, the oracle of the arena level, planes and mask only) for the plan: ore chest, inserter,
furnace, inserter, chest.  Where that oracle returns no plan the stub plans itself with the ArenaSpec's geometry, and it also plans the rest
of the chain again (at most three times) when the next planned action has stopped being legal.  Where the shared oracle does not fit a real cell (by its code; the windows of the tests, flat land beside the spawn, showed none of these, and the tests assert that no fall-back note was written): (1) it plans once, from an empty window with the time plane full, so a job that has to plan again (the character was moved by a flat build and some anchors became unreachable) is replanned by the stub from what stands; (2) it refuses a window in which something of the agent already stands (its prefix rule), which is exactly the replanning case; (3) it has no notion of reach: the mod's mask drops anchors beyond `build_distance` of the character, and a plan with an action the mask forbids is not used (the oracle reports it as a bug, the stub plans itself); (4) scenery, cliffs, water and ore edges reach it only as `blocked` tiles and the ore plane of the observation, so its plan is exactly as good as the mask, and a window with no chain around the depot chest ends the job as `failed`.  `job_stats.why` records every fall-back to the stub's own plan; **declared** `oracle_skill_stub`, `skill_hash` "oracle": plumbing, not a learned result)
and `CheckpointSkill` (`checkpoint.py`: `Policy.load` of a `PPO.save` checkpoint, the spec fingerprint checked against the level's
`ArenaSpec`; `skill_hash` "ckpt:" and a digest of the file).  No arena-trained checkpoint exists yet (training is paused): the loader is
tested with a randomly initialised network of the right shape (`random_checkpoint`), which is not a skill.  `RealConfig.skill` takes a
factory `job_task -> skill`; the executor's `cfg.job_task` is sent from the level's `TaskSpec` (`task.py`), so the mod holds no list of
entities of its own.

**How the loop is driven, and what it costs.**  The job lives in the game and has a clock; the strategist's steps advance the game.
After every strategist step that ends while a job runs, `RealBackend._read_obs` calls `_drive_jobs`: it reads `macro_jobs` and, while the
job is in `act` and the game has reached the job clock, issues actions.  The clock of an action is the previous action's clock plus
`place_ticks`, so a long strategist step pays for several actions at once (never earlier than the game time that paid for them): a 600-tick
`wait` buys 20 actions, a 120-tick BUILD one or two.  The observation the strategist sees afterwards is read AFTER the skill acted.  The
cost per job of the level-4 cell (4 placements and `done`): 2 bridge calls per action (10), plus one extra `macro_jobs` and one extra
`macro_obs` per strategist step while a job runs; nothing at all when no job runs (the `macro_jobs` poll per step is the variant's anyway).
Measured in a 3 h game with the bill crafted by a wrapper (14.4): 9 jobs, 45 actions, 90 driver calls (exactly 2 per action), 0 rejected, 0 masked
(`job_stats` in the trace meta carries `actions`, `driver_calls`, `rejected`, `masked`); a game without a running job pays no driver call at all (the
20 h games of 14.4 ran no job).

**Arena against job: what is equal and what must differ** (`test_the_job_window_equals_the_arena_built_from_the_same_layout`).  The test
rebuilds the SAME layout in an `ArenaVecEnv` arena of the job's task: the entities of the job window (the depot, the poles), a lone power source
beside a pole, every other entity of the window (the steam engine beside the site) and every blocked tile of the window as a scenery chest (the
arena's own way of blocking a tile); then the whole observation and the whole mask are compared.  Equal: the shapes and dtypes, every plane except
the two below (the inventory planes of the same bill, the time plane, the goal plane, the depot's occupancy and fill, the powered plane), and the
encoding of every action.  The differences, exactly: (1) the planes `fixed` and `st:working` on the frame tiles (the tiles of the window outside
the cell's block): the arena's blocked tiles are scenery entities, the job's are the planner's block boundary with nothing standing on them;
(2) in the mask, the anchors beyond the builder's reach (`build_distance` from where the character stands), which the arena has not (the test
computes them: the job mask equals the arena mask less exactly those anchors).  Not in the test, because the arena has no real counterpart:
(3) the run and time planes are emulated from the actions used (there is no arena evaluation run: the measure window follows `done`);
(4) entities of the factory that lie partly outside the window show only their tiles inside it; (5) ore appears only where the real map has it
under the block (usually none: the depot is the source, the ore plane stays 0); (6) a window with water or cliffs in it blocks those tiles for
the job (the mod writes them to `blocked`), where the arena has its ponds as scenery.  A policy trained only on arenas has seen none of
(1) in this form, (2) and (6): that is what its first real job will test.

**Counters.**  A cell's depot chest and output chest are served by the daemon (`serve_cell`): ore into the depot, products out of the
output chest, fuel into the furnace; those moves are counted in `depot_hauling` (declared real by the variant) and the cell's own
inserters carry the ore into the furnace and the plates out of it.  A cell whose product is at its stock cap is not fed (the depot chest gets no ore; refuelling goes on): `serve_cell` reads the same blocked rule as a flat crafter's `collect` (`products_blocked`), where before it fed the cell whatever the stock and the cell kept crafting into its own output chest past the cap (found by Skytlz, issue 61; game test `test_a_cell_over_its_products_cap_eats_no_ingredients_and_a_cell_under_it_is_fed`).  The cap holds only once the cell's job has ended (`cell.job` is set when the cell is created and cleared when the job finishes, after the measurement window): a cell built while its product is at the cap must make something in that window, or the job reads partial ("the furnace made nothing in the measured window", flow 0, which counts as not connected in the duration table's success share and in the strategist's `_failing`) where it is connected (game test `test_a_job_built_with_its_product_at_the_cap_ends_connected_and_is_held_after_its_window`).  **`real_moves`** (logi-counters/3, docs/LOGI_EVAL.md 5.1) is emitted
once a cell has stood and omitted in a game with none.  It is exact per cell from the furnace, with the API's own fields (`products_finished`,
`is_crafting()`, the input and output inventories) and the recipe prototype's amounts: the ingredients delivered into the furnace are
`(finished crafts + the craft in progress) x the ingredient amount + what still sits in the input slot`; the products taken out are
`finished crafts x the product amount - what still sits in the output slot`.  A cell that is gone keeps its last values (a snapshot per
report), so the counts never fall.  The test compares them with an independent count by the chests (the plates in the output chest plus the
ones the daemon emptied from it; the ore the daemon put into the depot less what lies there), within three items.  Only the inserters move
items into or out of the furnace's slots, so these are the endpoint moves of real entities; the evaluation decides how much of it counts as
real, and it clips the share to what the daemon left: a depot-served item reads daemon 1, real 0 (14.4).

**The record's format.**  `logi-job/3` (`factorio_rl.trace.JOBS_FORMAT_3`): the `/2` record plus `job_type` ("build"), with `window` and
`level` taken from the job task (side of its window, level number), and beyond the format `window_s` (the measure window in game seconds)
and `actions` (the charged actions).  A job still running when the game ends (`write_sidecars`, or the backend closing or resetting the game)
ends with status `timeout` and the reason "the game ended while the job was running": the format has no status for it; its parts stay.

**`builder_busy`** is seconds until the builder is free, estimated with the full step budget of the task (8 actions) for what the running
job has still to act, so it overstates for a job that ends early (the level-4 cell is 4 charged actions: about 120 ticks of the estimate are
never spent); it drops to 0 when the job ends.

**Executor step and pieces.**  `scripts/play.py` writes `executor_step` "R1" (the real backend only: the simulator has no executor) and a piece table (all nine pieces `scripted`; the cell skill is
the scripted oracle, `oracle_skill_stub`, unless a job of the game recorded another `skill_hash`: `trace.scripted_pieces` then writes `cells` as
`learned:<hash>`; `logi_eval` warns when the table and the jobs' hashes disagree) into the trace meta under `--logistics inserters`, where `trace.run_settings` reads them, and nothing
for the default game.  A difference with the design: docs/SCRIPTED_EXECUTOR.md 7.2 names one cell kind (`stone-furnace:iron-plate`) for R1;
the code makes every kind whose machine is the bill's stone furnace a job kind (iron, copper, steel plate and stone brick: four).  The code is
kept, the design is to be corrected.

### 14.4 What an inserters game is today

**Job play is opt-in until a 20 h real job-play game launches.**  Since slice O the scripted strategist can craft the cell's bill and wait for the builder, so that furnace builds run as jobs
(`docs/SCRIPTED_EXECUTOR.md` section 8, O); it does so only with `--job-materials` (`scripts/play.py`, `scripts/eval_real.py`; real backend and `--logistics inserters` only; `ScriptedConfig.job_materials`).
Without the flag an inserters game is the default game's decisions action for action (stored sequences, `tests/test_scripted_jobs.py`), with the variant's vocabulary and fields declared.  The reason:
no 20 h game with job play has launched the rocket yet (below), and the first hour is slower.

Real game, seed 100, enemies on, `--defence --logistics inserters`, `scripts/play.py`, executor step R1.  Every row is one game on a loaded PC (a point result, the real game is not deterministic):

| game | stone-furnace BUILDs | started as jobs | flat fall-backs | refused (builder busy) | jobs connected / partial | technologies | losses | launched |
|---|---|---|---|---|---|---|---|---|
| 1 h, job play (two games) | 28 / 29 | 7 / 8 | 21 / 21 | 0 / 0 | 3 / 4 and 4 / 4 | 12 / 12 | | |
| 3 h, job play | 57 | 33 | 22 | 2 | 21 / 12 | 44 of 62 | | |
| 20 h, job play, earlier round | 44 | 23 | 21 | 0 | 19 / 4 | 56 of 62, 29 of 100 parts | 895 machines | no |
| 20 h, job play, final code | 27 iron, 16 copper, 5 steel, 1 brick | 26 | 23 | 0 (3 other refusals) | 19 / 7 | 56 of 62, 0 of 100 parts | 557 machines, evolution 0.46 | no |
| 20 h, no flag (default decisions), final code | 108 flat builds of stone furnaces | 0 | 108 | 0 | 0 | 56 of 62, 38 of 100 parts | 232 machines, evolution 0.47 | no |

All three 20 h job-play audits are clean (`audit_trace.py`, `logi_eval.py --dry`: scripted executor, step R1, virtual_scope 27/27); the games had 0 invalid steps.

* **3 h comparison, as ranges** (seed 100, one to a few games per side): job play reached 41 to 44 technologies, origin 40 to 47.  The first hour is where they differ: job play 12 technologies and 17 iron
  furnaces, origin 14 to 16 and 44 (the one builder does one job at a time, and the inserters and chests come out of the same iron).  Jobs started were 28 to 43 of about 50 to 65 furnace builds.  Job play is
  therefore not worse at 3 h in technologies, and clearly slower in the first hour.
* **The 20 h result is 0 launches of 2 with job play against 2 of 2 without**, each a single game on a loaded PC (mine and the reviewer's).  The pair I ran for the final code gave no launch on either side
  (job play 0 of 100 rocket parts, the plain game 38 of 100), so a launch of the plain game is not a given either; the evidence is two to four single games per side and says nothing about a rate.
* **The reviewer's observation of the job-play game that did not launch** (a mechanism seen, not a conclusion): a raid between 3.75 h and 4.5 h destroyed every coal drill, coal went to 0, the boilers burned the
  wood, no poles could be made, and from 5.5 h to 11 h the strategist mostly hand-mined stone and wood.  Origin shares the recovery code path, so job play is not shown to have caused it; a slower first
  hour plausibly leaves the base weaker when the raids come.
* **A recovery rule was tried and left out** (rebuild the coal supply and the poles when the coal drills are gone, coal is out and power is down).  It fires in the stored defence game of the default
  decisions, so it cannot keep them identical to origin; it would apply to job play and the plain game alike and stays open (`docs/SCRIPTED_EXECUTOR.md` section 8, O).

The flat fall-backs are the early game (no steam engine yet: the job needs power), the minutes in which the iron for the inserters is taken by magazines and science packs (the bill is then not complete after the 90 s patience), and, late,
a stockpile with no wooden chest.  The wood near the base is NOT gone then (issue 61, 8 games on `master` `a308bc0`, seeds 100 to 800: MINE(wood) yields 33 to 36 wood a time at 0 to 0.12 h and again after every burst of flat builds); the claim waited its 90 s patience for wood that nothing mined (the generic path only blocks on the shortfall, and `_hand_mine` mines the first blocked shortfall of the decision only), then built flat.  Fixed in job play only (`ScriptedStrategist`, `--job-materials`): the chest role of the claim is the bill's one container (`bill_wcols[bill_w_chest]`, the wooden chest at level 4), so a wood shortfall for the chests is mined at once, as under bill v3.  Measured on the stone-furnace BUILDs after the first steam engine (the traces were recorded on `fd07189`, with the old Lua, before the cap fix; the reviewer replayed seed 100 at `fd07189` and it matches `i61b_new_s100` on all 5 447 decisions; real game, scripted strategist, virtual logistics, real builder, enemies off, 14 h cap, seeds 100, 200, 300, 500, 600, 700, one game each, `master` `6ee58a7` against the fix): as jobs 80 to 150 (equal to the mod's `job_stats.started`, one job per BUILD), flat 123 to 53 (equal to the mod's "the bill is not in stock"), of them short of inserters 51 to 52, short of chests only (2 inserters in stock) 72 to 1, with both in stock 0 to 0, and BUILDs refused for a busy builder 3 to 16, counted apart (Skytlz's 8 seeds: jobs 115 to 222, flat 160 to 72, chest-short 66 to 0; the two agree; `_builds/i61/tab2.py`, a local file, not in git).  The wait the strategist spends in the first 3 h of the six games (reviewer's count, `_builds/rv61b/first3h.py`) is 14.55 h on `master` against 13.67 h with the fix; the wood mining adds about 0.04 h.  The flat builds that remain are the inserter-short ones before the first inserter assembler stands, and one chest-short flat build that (b) does not remove (open: a claim that is abandoned without a BUILD leaves its clock `bill_t0[kind]` standing; in a recorded game of seed 100 (`fx_bill_s100.bill.jsonl`) the BUILD at 9 661.5 s was `stone-furnace:copper-plate` with 3 wood and no chest in stock and its clock standing from 5 643.5 s, flat at once; the iron-plate furnace kind also had a clock standing from 5 643.5 s, still standing at 9 724 s: two stale clocks in one game; one game, the cause is confirmed only there and the code is not changed for it).  Real-game flat builds also happen at once when no container can be hand-made: the claim does not wait its patience for a chest that hand crafting cannot make (pinned by `test_real_game_a_chest_that_hand_crafting_cannot_make_is_not_waited_for`).  Launch and machine times are single games and not called (ledger).  **A fix that was built and withdrawn:** a first version also "restarted the claim" after a flat build (a `bill_skip` window in the real game, with a gate on the first steam engine).  Its cause was wrong: the patience does reset, `_build` drops `bill_t0[kind]` when the BUILD is issued, flat builds included (150 of 152 flat builds came 92 to 143 s after the previous BUILD of their kind), so the restart only added a 300 s flat window per kind.  It was built, reviewed (the review's "reverting it kills a test" showed that the test pinned its own behaviour, not that its cause was real), measured on six seeds and then withdrawn by Skytlz; with it merged the game test `test_the_scripted_strategist_under_the_variant_keeps_what_it_reaches_without_it` failed (3 jobs started, at least 4 needed).  The default scripted game and the simulator's bill play are decision for decision the same: the stored sequences of `tests/test_scripted*.py` hold no bill play (their cases are the default, defence, research switch and plain inserters games), so the bill play is pinned by a measurement, not a test: 5 settings x seeds 11, 23, 37, 2 environments, 4 000 decisions (default, plain inserters, `bill` + `remove` + `builder_jobs` without and with `--job-materials`, `builder_jobs` alone), the action sequences hashed on `master` `6ee58a7` and on the fix: 15 of 15 equal (local measurement files, not in git: `_builds/i61/simcmp.py`, `sim_M2.log`, `sim_B.log`).  The 2 refusals of the 3 h game are a job that was reported as finished 0.4 s before the BUILD (`builder_busy` is the mod's estimate and
reads 0 a little early; the real backend does not report `pending_job`: open, see `docs/MACRO_SPEC.md` 10.9).  Steel and electric furnaces are not job kinds.

Before slice O, measured with the scripted strategist (`scripts/play.py --policy scripted --logistics inserters --defence`, seed 100, 20 h cap, the
rocket ends the game), after the fall-back build, the job interface and the true job record:

| game | result | stone furnaces built | as jobs | as flat builds (fall-back) | machines lost |
|---|---|---|---|---|---|
| enemies off | launched at 11.19 h, 56 of 62 technologies, 2919 decisions, 0 invalid | 77 | 0 | 77 | 0 |
| enemies on | launched at 15.82 h, 56 of 62 technologies, 4769 decisions, 0 invalid | 77 | 0 | 77 | 495 |

Both games pass `audit_trace.py` (counters cover the game, every class the variant must declare virtual is declared) and `logi_eval.py --dry`
(its skill reliability section has no job log to read: there was no job).  The fall-back is the whole game: the scripted strategist crafts
neither inserters nor wooden chests, so a cell's bill (2 inserters, 1 stone furnace, 1 wooden chest; level 4 of `micro_levels.py`) is never
in stock and every furnace BUILD is the flat build of the default game, with the flat site and its `pole_need`.  Steel furnaces are not a job
kind (the bill names a stone furnace) and always build flat.  An inserters game is therefore, today, the default game with the variant's
vocabulary, observation fields and scopes declared: no cell was ever built by a game the scripted strategist played **before slice O** (see the top of this section for what it plays now).

**What the strategist would have to craft** for its 77 stone-furnace builds to be jobs: 154 inserters and 77 wooden chests, in addition to
the 77 stone furnaces it already crafts (one bill per furnace; the bill is taken from the stockpile at the start of a job and what the job
does not use returns).  Crafting those is a change of the strategist (slice F's `scripted.py`), not of the executor; the executor refuses
nothing for lack of it, it builds flat.  Where jobs are exercised: `tests/test_skill_job.py` (a cell built through the interface, a failed
job with its true record, the undo, a partial cell kept, an entity destroyed, a flat build that moves the character) and the 1 h regression
game below.

**The fall-back is not a stall.**  The first version of the variant refused a furnace BUILD whose cell could not be built.  The reviewer
found the scripted strategist then built no furnace at all (0 of 62 technologies in a full game); the earlier remark that this stall was the
policy's and not the executor's is withdrawn: it was the executor's, and the fall-back above removes it.  Comparison at 3 h, seed 100,
enemies on, origin 97c110e (the default game) against this branch: origin 40 of 62 technologies and 50 iron furnaces, this branch 40 of 62
and 51 (the reviewer's 42 of 62 with 46 furnaces did not reproduce).  The regression test (`tests/test_skill_job.py`, a 1 h game through
`play.py` with `--job-materials`) asserts at least 9 technologies and 12 iron furnaces, a `refused` field on every BUILD step, the meta flags, at least 4 jobs started and at most 3 busy refusals.  At 1 h on the
code of this branch, measured on seed 100 with enemies and defence: default game 14 technologies and 44 iron furnaces, variant 12 and 44; a second run of
the variant gave 17 and 36 (the real game is not deterministic under load), hence the loose thresholds, which only separate this from the refusing version
(0 of 62).

**The job's real duration** is in every job record (`logi-job/3`): `ticks` (start to end: the walk, the actions and the measure window),
`walk_ticks`, `walk_tiles`, `window_s` and `actions`; `job_stats` in the trace meta adds the driver's counts (`actions`, `driver_calls`,
`rejected`, `masked`, `started`, `blocked`, `flat`, `depots`, `why`).  In the 3 h game with the bill crafted by a wrapper (the scratch script
wraps the scripted strategist: from 0.5 h it crafts 2 inserters and 1 wooden chest whenever the stock is short; seed 100, enemies on):
9 jobs, 8 connected and 1 partial, durations 1425 to 1635 ticks (24 to 27 game seconds) for copper, brick and iron cells and 3135 to 3675
ticks (52 to 61 s) for steel cells, whose window is three crafts (48 s); `logi_eval` reports 35.1 game seconds per job on average.  The
builder was busy for 72 of the game's furnace BUILD refusals (`builder_busy`), which is what a strategist that builds a furnace per decision
meets: it has no notion of the builder (a task for the strategist, not for the executor).  The audit passes (`depot_hauling` and
`oracle_skill_stub` declared, executor step R1).  `real_moves` of the game: copper ore 6370, copper plate 6359, iron ore 1562, iron plate 5238
(steel cells take iron plates in), steel 733, stone 2213, stone brick 1106.  The shares of `logi_eval --dry`: moved by the daemon 0.96, hand
crafted or mined 0.04, real 0.00 (clipped to what the daemon left: every item of a depot-served cell reads daemon share 1).

**If `RealConfig.measure_logistics` is switched on by default** (it is off so that the variant's measured features read zero, as the spec of
the wave-1 variant says), `tests/test_real_macro.py::test_the_logistics_variant_plays_in_the_real_game_with_unmeasured_features` asserts that
`site_dist`, `ore_dist`, `water_dist` and `base_extent` read zero at reset: those four assertions would fail (they are nonzero once measured).
`builder_busy` and `skill_record` read zero at reset either way, and are filled whenever the variant is on.

**Files of other slices touched.**  `scripts/play.py` (slice F): the `refused` field on every BUILD step (null for the simulator), the meta
fields `enemies`, `defence`, `logistics` and `job_stats`.  Slice G's files: none (the counters are `logi-counters/3`; the audit's minimum for
the default variant is already without `depot_hauling`).

## 15. The real builder (slice E3, step R2's builder core; opt-in)

Switched on by `RealConfig(builder=True)` (or a `factorio_rl.exec_builder.BuilderConfig`) under `MacroSpec(logistics=...)`, and by `scripts/play.py --real-builder` with `--job-materials`.  **Off (the default): every line of this section is dead code**; the R1 job of 14.3 runs as before and the default game is unchanged (`cfg.builder = false`; `macro.lua` calls the builder only when `S.builder` is a table).  What it changes, in one sentence: the BUILD of a furnace cell is a job that the character **walks, mines and places in the game**, from a plan that the cell solver and the trip solver made on the real map, instead of a charged walk, a teleport and the stub oracle.

### 15.1 How a BUILD runs

1. `RealBackend._step_one` sees a BUILD of kind K and calls `RealBuilder.prepare` first (no game time passes): `macro_builder_prepare` returns the planner's cell site (the hint), the stockpile's place (where the character stood at the start), the character's position and the stock of the bill's items.
2. `macro_world {x0, y0, w, h <= 128}` (`macro_world.lua`) returns the map window: one class per tile (`. o T R X E # ~ ?` = free, ore, tree, rock, foreign, enemy, cliff, water, unexplored), the trees, the rocks with their boxes and the player's own entities with their boxes.  `exec_world.read_world` makes the `WorldGrid` of it (origin = the window's corner).  Water is `find_tiles_filtered{collision_mask = "player"}`, unexplored is `is_chunk_generated`, boxes come from `LuaEntity.bounding_box`.
3. `plan_cell(kind, site, grid, ..., radius=2, fuel="free", power="network")` lays the cell out around the planner's site (a furnace, two inserters, two chests and the poles that the network needs; the daemon fuels the furnace, `fuel = "free"`), `validate_cell` checks it; `plan_job` plans the walks, the clearing and the placements on the same grid (`GridMetric`) and `validate_plan` checks every walk end and every reach.  Trees are planned around first (`tree_walk = "avoid"`: a tree's tile is blocked for the walk, since a character cannot walk through a tree); only when that finds no way is the solver's designed tree weight used.
4. `macro_builder_plan` hands the steps to the mod (`walk` with its polyline, `mine`, `place` with entity, centre, heading and role, `take`/`give`/`wait`).  A plan that could not be made is handed over as a refusal with its reason.
5. `macro_step BUILD` calls `builder.begin`: it takes the bill from the stockpile, commits the planner's block, reserves the lattice blocks the cell's rectangle reaches and starts the job.  If there is no plan (or the bill is not in stock) the BUILD is the declared flat build of the default game and `job_stats.flat` counts it (the reason is in `job_stats.flat_why`, one per flat build of a job kind: a refused or failed plan, no cell site, no power, a bill not in stock; the reasons sum to `job_stats.flat`); **never the R1 stand-in**.
6. An `on_tick` handler (registered only while a job is in its `exec` phase) runs the steps: a walk steers `walking_state` every tick (8 compass directions) along the polyline; a mine selects the tree or rock and sets `mining_state` until the game removes it (its own mining time and yield); a place asks the game's own rule when the step begins, `LuaControl.can_place_entity` of the character (reach and collision together; `create_entity` ignores reach), waits the step's `place_ticks` (a header parameter, default 30; `BuilderConfig.place_ticks`, `play.py --place-ticks`), then asks the world's `can_place_entity` again (legality) and the character's own `can_place_entity` again (reach: issue 44, E1; the character does not move by itself during the wait, and any move of more than 0.5 tiles in one tick in any phase ends the job, see 15.7) and calls `create_entity`.  `take`, `give` and `wait` cost their ticks only: the stockpile is the character's own inventory (`inventory_bonus`), so nothing moves.
7. The cell's parts join the machine's record (`m.cell = {parts, outs, depot, in_inv}`); from then on the daemon serves it as it serves an R1 cell (input chest filled, output chest emptied), and the job's last window measures its flow as in 14.3.

When a step cannot be done the job ends `failed` with the place and the reason in `fail_reason` and `stuck`.  What the code does then (`skill.finish`): the cell's parts that stand (furnace, inserters, chests) are taken back into stock and removed, the items not yet placed go back to the stockpile, the lattice blocks that only this job reserved are freed; **poles stay standing, wired into the network, and count as spent** (undo of poles is not done: an open item for R2).

### 15.2 What the game said that the solvers did not assume

* **Standing positions.**  **Reach is measured to the nearest point of the entity's collision box, not to its centre** (the review of E3 probed it: a stone furnace at centre distance 10.51 with its nearest box edge at 9.80 is allowed, at box edge 10.80 refused; a 1 x 1 entity at box edge 9.85 allowed, 10.85 refused; `can_reach_entity` shows the same pattern for mining).  The first version of the mod checked the distance to the centre, which is stricter, and needed 16 *adjust* walks in each natural-map game of 10 jobs.  The mod now asks the game's own rule (`LuaControl.can_place_entity`, which applies reach and collision together) and walks a short adjust step only when the game itself refuses a placement the world allows (at most 3 tiles beyond the reach, two per placement); mining uses `can_reach_entity`.  After the change: 0 adjust steps in the natural-map games.  The solver still measures from tile centres and keeps `reach_margin` (0.05) inside the reach, which is stricter than the game; the walk's end tolerance (`tol_end` 0.2) is larger than `reach_margin`, so a walk can end a hair outside what the solver computed (no failures seen under the box rule).
* **Trees are boxes, not tiles.**  A character walking through a tree's tile centre stops (stuck): seen in the planted forests at 0.40 trees per tile.  That a tree's collision box reaches into the neighbouring tile is **not shown**: `tree-01` has a half width of 0.39 and stays inside its tile when planted at the tile centre (natural trees at sub-tile positions were not tested; a first `can_place_entity` refusal next to a tree in the 0.40 run is unexplained, and in the first runs two planted trees could stack on one tile, which is fixed in the measurement script).  The mod therefore (a) mines the tree in the way when a walk stalls for 90 ticks (`unstuck`, up to 4 per walk and 12 per job, real mining time) and (b) mines the trees whose boxes overlap a placement the game refuses (`reactive`, up to 12 per job); both are counted in the record.  The solver's tile weight for trees was a **[designed]** stand-in; since slice trees-as-obstacles the planner uses the boxes and the true positions (section 15.4), and the unstick and reactive mining stay as the executor's safety net (0 of either in the forest games of 15.4).
* **Reach to a tree** from where the solver's walk ended was not always met either (`can_reach_entity` false): the mod walks up to 1.8 tiles of the tree (an adjust step) before it mines.
* **Mining time** is as the E0 probe measured: 66 ticks per tree in every mine step of the runs below (no variance, `mining_state` on `selected`).
* **Placement time.**  `create_entity` is instant; the 30 ticks of a `place` step are the **design** value that the mod waits (`place_ticks`), so the observed placement time equals the design value by construction (30 in every logged place step; the step log keeps the first 60 steps of a job); the game has no placement time of its own for scripted building.  The honest statement: R2's placement cost is **charged**, not measured.
* **The starting area is free.**  In the maps generated with the default settings, the window around the lattice's cells held no tree, rock, water or cliff (0 trees and rocks within 30 tiles of the spawn); so the natural-map runs have no clearing and nothing to walk around, and **the two natural seeds are one data point, not two**.  The forest runs plant trees (`tree-01`) on the cell's block and around it at a density per tile (a test condition, named as such).
* **Direction convention.**  Inserters at the solver's heading (0 picks up from the north, drops to the south: the reviewer's probe of `SOLVER_CELLS.md`) work as planned: every cell of every run smelted (after the last job of each of the five games, every furnace standing had `products_finished` > 0: 10 of 10, 10 of 10, 10 of 10, 10 of 10 and 5 of 5).

### 15.3 Measured (real game, virtual logistics for everything else, scripted strategist for the one-hour games, enemies off)

Furnace-cell jobs (`stone-furnace:iron-plate`), 10 jobs per game, one game per row (`measure_jobs.py` in `_builds/e3`, outside the repository; planting only on free tiles, one tree per tile).  A point result per row, not a rate.  Sums are over the **connected** jobs only (a failed job is not in them).  Mine counts: planned / unstick / reactive.

| setting | jobs connected | planned ticks (walk, place, other, clear) | actual ticks (walk, place, other, clear) | path planned / straight / walked tiles | adjust steps | mines p / u / r |
|---|---|---|---|---|---|---|
| natural map, seed 1234 | 10 of 10 | 2460 (330, 1830, 300, 0) | 2441 (311, 1830, 300, 0) | 47.0 / 44.9 / 46.2 | 0 | 0 / 0 / 0 |
| natural map, seed 77 (the same data point) | 10 of 10 | 2460 | 2441 | 47.0 / 44.9 / 46.2 | 0 | 0 / 0 / 0 |
| forest 0.15, seed 1234 (189 planted) | 10 of 10 | 2676 (318, 1800, 360, 198) | 2648 (290, 1800, 360, 198) | 45.6 / 40.7 / 43.0 | 0 | 3 / 0 / 0 |
| forest 0.25, seed 77 (343 planted) | 10 of 10 | 3207 (591, 1800, 420, 396) | 3167 (551, 1800, 420, 396) | 85.6 / 58.4 / 81.3 | 0 | 6 / 0 / 0 |
| forest 0.40, seed 77 (481 planted) | 9 of 10 | 4477 (1189, 1620, 480, 1188) | 4939 (1164, 1620, 480, 1386) | 174.9 / 76.6 / 172.4 | 0 | 18 / 3 / 0 |

Before the reach fix (centre-distance rule), the natural map: planned 2455 (walk 325), actual 2565 (walk 435), 16 adjust steps, walked 63.0 tiles of a planned 46.1; the 0.25 forest 3217 planned against 3707 actual (6 planned + 2 unstick + 1 reactive mines).  After: 0 adjust steps, walk 311 against 330 planned.

The 0.40 forest (before slice trees-as-obstacles, see 15.4 for the rerun): **the code failed the same way** as the earlier state of the code did (one job of ten failed, `stuck at (11.90, 3.43) for 90 ticks`, the unstick tries used up; the other nine connected); one of the ten plans needed the `weighted` fallback (the avoid plan found no way).  The sums of that row are over the nine connected jobs, so they are not comparable with the other rows.  The walk overruns of the first measurement (13 to 34 % over the plan) came from the adjust walks that the centre reach rule made necessary together with the arrival tolerance 0.2, which exceeds `reach_margin` 0.05; with the game's own reach rule there are none, and the walks run a little faster than planned.  Mining: planned and actual agree for the planned mines (66 ticks each); the extra 198 clear ticks of the 0.40 row are the 3 unstick mines.  The natural runs say nothing about forests or obstacles: the natural window is free.  Issue 15, item `cleared0` (the clearing of a site abandoned because enemies stand on it) is NOT done.  The branch cannot be reached: `refresh_plans` runs in the same tick before `prepare_site`, so the planner already refuses a site with an enemy `character` on it (ten positions tried, `held` stayed 0) and no test fails on the old code.  A change there would also stop crediting an abandoned site's rocks to the job while they stay in the global cleared counter, so the audit's stone allowance (capped by the job log's rocks) could refuse an honest enemy game.  In every game the cell worked afterwards: every furnace standing after the last job of each game had `products_finished` > 0.

Failure causes met: *stuck in a forest* (the character stalls against a tree the plan walked past; the unstick mining copes up to a density of 0.25 and not always at 0.40), *a walk of a 0.5-tile adjust step that never arrived* (the step is given up after 60 ticks and the next step's reach check decides), *the game refuses a pole next to a tree* (mined as a reactive clearing; not seen in the last runs).

One-hour games (seed 1234, `--logistics inserters --job-materials --policy scripted`, instance 95 / 96), run again on the fixed code (reach rule, `place_ticks`, the issue-15 items): **with `--real-builder`** 10 jobs, 9 `connected` and 1 `partial` (job 9: "the furnace made nothing in the measured window", `machine_status` no_ingredients: **ore starvation**, the iron-ore stock was 0 to 3 around t = 1950 s; it is not an effect of moving the window start: the review played the same game at 901a3a8, at d9af3e1 and with `finished0` reverted and got identical games, 549 decisions, job 9 partial each time.  The reach fix made the jobs faster, so the game took another course than the earlier run (549 decisions against 521, which had all 10 connected); the R1 game has the same kind of partial at job 14 on the base), the last a `stone-furnace:steel-plate` cell with a 48.6-tile walk; planned against actual builder ticks 212/210, 310/304, 244/238, 329/326, 313/303, 267/262, 214/211, 294/287, 312/302, 511/491, 0 adjust steps; every job record has `executor: "e3"` and `skill_hash: "solver:e3"`; `audit_trace.py` exit 0, `logi_eval.py --dry` exit 0 (virtual_scope 24 classes, step R1); 17/48 technologies, 1071 research units, skill reliability 0.70 (job_eta > 0.8), 27.9 game s per job.  **Under R1** (same seed, same flags without `--real-builder`): 15 jobs, audit exit 0, eval exit 0; 17/48 technologies, 1019 research units, reliability 0.40, 30.9 game s per job.  Both games were played again on the tree merged with origin/master c9ab902 (pole cap 200, simulator changes) and gave the same numbers, `audit_trace.py` exit 0 and logi_eval.py --dry exit 0 for both.  The games are not the same game after the first job (a job takes different times), so the comparison is one pair of one-hour games: it shows that the audited game still passes and plays alike, not a difference in the factory.

### 15.4 What is physical and what is still virtual

Physical with `--real-builder`: the walk to the cell site (game speed, real obstacles), the clearing of trees and rocks on the cell and in the way (the game's mining time and yield), placing the furnace, the inserters, the chests and the cell's poles (reach, `can_place_entity`).  Still virtual: the stockpile and the take/give (cost ticks only), the daemon feeding and emptying the cell's chests and fuelling the furnace (`depot_hauling`, `fuel`), the planner's lattice and the choice of the site (`planner_site_choice`), every other kind's BUILD (the flat build), the clearing of the flat builds (`free_clearing`), the hand crafting (`hand_craft_from_stockpile`), the character's invulnerability (`character_indestructible`).  **The game therefore stays `executor_step = "R1"` with no scope dropped** (`trace.min_virtual_scope`: an R2 claim needs `free_clearing`, `hand_craft_from_stockpile` and `character_indestructible` dropped, which this slice does not do); the trace meta carries `real_builder` (the settings dict and the planning summary), the record of every such job says `executor: "e3"` and `skill_hash: "solver:e3"`.  A hash that starts `solver:` is a scripted solver, not a learned checkpoint (`trace.is_scripted_skill`): the piece table keeps `cells` scripted and `logi_eval` prints no learned piece for it.

### 15.5 Not done

The inventory limit of 80 slots with real stores, death and respawn, real clearing for the flat builds, and the other cell kinds are R2's remaining parts (SCRIPTED_EXECUTOR.md section 7.2).  The jobs run on the planner's lattice around the spawn; no cell was built 100 tiles out.  Cliffs and water in the window were exercised by the pure grid tests and the unreachable-site game test only, not in a measured game (the map generator keeps the starting area free).  Open for R2, listed in `SCRIPTED_EXECUTOR.md`: the undo of poles (the displacement threshold and the flat builds that teleport the walking character are closed by 15.7); game tests with a cliff, big and huge rocks, water on the route, natural trees, a failure after placements with conservation, save and load in the middle of a job; `macro_world` marking every tile a tree's box covers; the 128-tile window cap; a shared `on_tick` dispatcher; a hand MINE that ran during a builder job.

### 15.6 Tests

`tests/test_exec_builder.py` (8 pure tests, the last: a real-builder game is labelled scripted, not learned; grid from a reply, a cell planned and sent in world coordinates, trees mined first, an impossible cell sent as a refusal, a busy builder left to the mod, the Lua config, the record pass-through); `tests/test_exec_builder_game.py` (10 game tests, instance 94, the last two: every flat build has a counted reason, and a tree planted in the path after the plan stops the character and is mined (a script that moves the character by teleports would not pass); grid equals the game, a planned and executed job with real movement and conservation of items, a second job and a rebuild after a loss, a placement the game refuses, a site that cannot be walked to, `place_ticks` at 0, 30 and 60, the trace meta).  Game tests need the game lock (`.factorio_game.lock`).

### 15.7 Issue 44 (fifth review of the real builder)

* **E1, no other code moves the character during a job.**  While a builder job is in its `exec` phase (`builder.walking(S)`), a flat BUILD of any other kind is refused with the counted reason `blocked: builder_busy: the builder is walking job N (a flat BUILD of X would move the character)` (it counts in `S.blocked` and `job_stats.blocked`, and the backend counts it in `busy_refusals`; **the BUILD is refused, not delayed: it does not happen, and the strategist has to issue it again**; the mask is not changed, so a BUILD that the mask allowed is refused at execution with a counted reason, shown in the trace as the step's `refused`), `heal_poles`, `hook_up_pending` (both place poles) and `relocate_drill` wait for the next period.  Each of these ends in `move_character_away`, a teleport.  With the builder off none of this runs (`S.builder` is nil).  A displacement of the character of more than `displaced` = 0.5 tiles in one tick (the character runs 0.15) ends the job failed, in every phase and not only in a walk (it was 3.0 and walking only); a place step asks the character's `can_place_entity` (reach) again at the moment it places.
  Measured cost with the builder on (one game each, seed 1234, one hour, so point results): the reviewer's pair 2 027 (old) against 1 978 (new) science packs per hour, the builder's own pair 2 066 against 2 032; 5 BUILDs refused with `builder_busy` in the hour (4 by this gate, 1 by the existing job-kind check), decisions 547 against 539.  The next slice (SCRIPTED_EXECUTOR.md 8.2) replaces the refusal with a mask.
* **E2, the well rule.**  `macro_world` returns the centre tile of every crude-oil entity (`wells`); the cell planner's free-tile map (`exec_world.with_wells_blocked`) marks the 3 x 3 footprint of each as foreign ground, so no pole, chest, inserter or machine of a cell stands on a well (issue 30).  The walk planner keeps the original grid.
* **E3, ticks.**  Every tick between the job's begin and the end of its plan is in exactly one phase of `actual`: a step's ticks are added when it ends, when an unstick, side, adjust or reactive step replaces it (a stalled walk of 90 ticks or more was dropped before), and when the job fails inside it; the ticks before the first step count as `other`.  So `sum(actual) == builder_ticks`; this holds for a failed job too (a step that failed inside a walk was dropped whole before: 0 ticks against 400 and 0 against 149 on two failed jobs).
* **E4, errors.**  `RealBuilder.prepare` keeps `NoCell`, `Infeasible` and `Unreachable` as refusals and counts every other exception of the planning side (`PlanInvalid`, `InventoryError`, `NoRoute`, `FluidError`, `NotImplementedError`, a `BridgeError` of the world read) as a planning error (`error=True`, `flat_why` "planning error: ..."), never a traceback in the game loop.  `on_tick` runs outside the bridge's `xpcall`: it is wrapped, a Lua error fails the job with `lua error in the builder: ...`; a plan whose shape is wrong (steps not a list, ticks, positions or waypoints not numbers, bill not a table, ...) is checked in `begin` before the bill is taken and is a flat build with the counted reason `malformed plan: ...` (nothing taken, site not committed), and a `BridgeError` of `macro_builder_prepare` or `macro_builder_plan` is a counted planning error in `prepare`; a walk that moves but gets no nearer to its waypoint for `stall_ticks` is a stall like one that does not move (a character sliding along a tree), so the unstick fires and the handler is unregistered, the server goes on.  Test hook: `BuilderConfig(lua={"fault_tick": N})`.
* **E5.**  The log is kept per env (`RealBuilder.logs[env]`, `reset(env)` at each episode; `summary()` is over the whole game, `summary(env)` of the running episode).  RCON timeouts of the three calls: `macro_builder_prepare` 30 s (reads a few tables, refreshes the plans), `macro_world` 60 s (lists every entity of up to 128 x 128 tiles), `macro_builder_plan` 30 s (stores one table).  The three ops are always registered (`macro_world` is read-only; `macro_builder_prepare` refreshes the plans, `macro_builder_plan` sets `S.builder_plan`: both change state, and refuse when the builder is off).  `exec_builder` imports the solver stack when a `RealBuilder` is made, not on import (the backend imports `BUILDER_HASH` in every real game).
* **E6, min_wells.**  `macro_info` returns the executor's `min_wells`; `play.py` writes it to the trace meta (`meta.min_wells`).  The default moved from 3 to 8 (`DEFAULT_CFG`) and four scripts that build a `RealConfig` without a `--min-wells` option run with 8 silently: `scripts/biter_probe.py`, `scripts/real_bench.py`, `scripts/real_threat.py`, `scripts/slot_survey.py`.

### 15.4 Trees as boxes in the game (slice trees-as-obstacles; planner side in `SOLVER_TRIPS.md` section 11)

The planner treats trees as boxes at their true positions and mines the ones it has to cross; the mod needed no change: `macro_world` reports every tree overlapping the window with its name and position (`find_entities_filtered{area}` returns the entities whose boxes overlap it), `grid_from_reply` marks every tile a box overlaps, and a "tree in the way" mine step is the executor's ordinary mine step (found by name within 0.6 of the true centre, `can_reach_entity` from where the walk ended, the adjust walk as the fallback).  Forest games (instance 94, `_builds/tr/measure_jobs.py`, trees `tree-01` planted at one per free tile with the given density on the cell's block and around it; the 0.15 row seed 1234, the 0.25 and the first 0.40 rows seed 77, the second 0.40 row seed 1234; ticks are sums over the ten jobs, planned / actual; logs `z15`, `z25`, `z40`, `z40b`, `znat` in `_builds/tr`):

| games | connected | planned / actual total | walk | clear | place | mines planned / unstick / reactive | adjust steps |
|---|---|---|---|---|---|---|---|
| natural, seed 1234 | 10 of 10 | 2460 / 2441 | 330 / 311 | 0 | 1830 / 1830 | 0 / 0 / 0 | 0 |
| 0.15 trees | 10 of 10 | 2677 / 2650 | 319 / 292 | 198 / 198 | 1800 / 1800 | 3 / 0 / 0 | 0 |
| 0.25 trees | 10 of 10 | 3185 / 3135 | 569 / 519 | 396 / 396 | 1800 / 1800 | 6 / 0 / 0 | 0 |
| 0.40 trees, seed 77 | 10 of 10 | 4284 / 4223 | 750 / 689 | 1254 / 1254 | 1770 / 1770 | 19 / 0 / 0 | 0 |
| 0.40 trees, seed 1234 | 10 of 10 | 4852 / 4783 | 1156 / 1087 | 1386 / 1386 | 1830 / 1830 | 21 / 0 / 0 | 0 |

Before the slice (rows of section 15.3): 0.15 10 of 10 with 3 / 0 / 0 mines, 0.25 10 of 10 with 6 / 0 / 0, 0.40 9 of 10 with 18 / 3 / 0 and one stuck walk.  The natural row is the same as before to the tick (planned 2460, walk 330, actual 2441, walk 311, no adjust step), and a 300-decision default game and a one-hour R1 game (no real builder) are identical, field by field, to the same games on 6a0682d (`_builds/tr/trdef`, `olddef`, `trr1`, `oldr1`, compared with `_e3review/cmptrace.py`: 0 differing fields in 301 and 533 trace lines).

**The one stuck walk of the 0.40 forest** (seed 77, job 6): not a tree.  (Seed 1234, job 9 also failed in the first run of this slice, at a side step of the mod's own, with the character wedged beside what it had just placed; the same fix ran it clean, I did not look at the entities of that failure, so that cause is likely and not shown.)  The plan stood at (12.5, -11.28) to place the chest that goes at (12.5, -11.5), inside its box; the mod stepped the character aside and the return walk, planned from the standing point, ran through the chest.  The fix is in the planner (it steps off the entity before placing when the entity would cut it off, and the placed entity is a solid box for the walks that follow, docs/SOLVER_TRIPS.md section 11); the 0.40 games above are the rerun.

**A game test with natural trees** (`test_jobs_started_in_a_natural_forest_walk_round_the_trees_and_never_stick`): the starting area is free of trees and the cell planner's site is fixed near the spawn, so the test (seed 100, `map_gen` water 1.0, trees 3.0, starting_area 0.25, found by `_builds/tr/survey2.py` over seeds 5, 17, 77, 100, 1234: a dry 20 x 20 square at x 25, y 15 with 39 natural trees) puts the character at (35, 25) before each of five jobs.  Result `_builds/tr/nf100.txt`: 5 of 5 connected, 481 to 538 tree tiles in the grid, 209 tiles walked against 210 planned, 0 planned mines (the walks go round), 0 unstick, 0 reactive, 0 adjust steps.

Games before and after this slice are different groups in the audit and in `logi_compare` (the trace meta's `real_builder` dict records `tree_walk`: `"avoid"` or `"weighted"` before, `"boxes"` after).

Game tests under the lock: `tests/test_exec_builder_game.py` 11 passed (`_builds/tr/gt3.txt`; the grid-equals-game test now compares the grid with the tiles of the game's own bounding boxes of the natural trees and counts one table row per tree), `tests/test_real_macro.py` 43 passed (`gt2.txt`).

#### 15.4 correction (sixth review of trees-as-obstacles)

The claim "10 of 10 at 0.50" was one seed.  The reviewer's table on three seeds (5, 7, 31, 10 jobs each; head against `master`): 0.25 trees 30 of 30 against 30 of 30; 0.40 trees 30 of 30 with 0 stuck against 25 of 30 with 5 stuck and 4 unstick; 0.50 trees **28 of 30** with 0 stuck against 10 of 30 with 20 stuck and 13 unstick.  The two jobs that failed to connect at 0.50 (seed 7 job 9, seed 31 job 4) were refused by `validate_plan` and built flat: seed 31 was the tree mined twice (a way-mine of a tree that is also a clearing of the job), seed 7 the tree tiles inside the steam engine's tiles that `grid_from_reply` freed (G4); both are fixed and are tests without the game.  The limits of `SOLVER_TRIPS.md` section 11 are larger than that section first stated ((a) and (b) against `master`, (e) superseded by V1); "exact" means the search's own objective over tile centres.  "0 adjust steps": 3 in the 90 head jobs, none of which failed a job. Rerun on the fixed code (a real game, instance 94, `measure_jobs.py`: the real builder with virtual logistics for everything else, a planted forest of `tree-01` on the cell's block and around it, 10 furnace-cell jobs per seed, `solver:e3.1`; seeds 5, 7, 31 at 0.40 and 0.50, 6 games, 60 jobs, plus the natural seed 1234, 10 jobs): 0.40 seeds 5, 7, 31 and 0.50 seeds 5, 7, 31 all 10 of 10 connected (60 of 60), no plan refused by `validate_plan` (no flat fallback), 0 stuck, 0 reactive, 1 unstick and 1 adjust step in the 0.40 seed 5 job 9 (planned 406, actual 604 ticks; connected; the tree involved, tree-01 at (24.5, 30.5), entity id 323, IS in the grid table: the steplog shows an unplanned executor adjust walk of 1.18 tiles before the furnace placement, after which the character stood at the furnace box's edge 0.41 tiles from the tree; cause below), 1 adjust step in 0.40 seed 31; planned and actual totals 4 938 / 4 870 (0.40 seed 7), 5 463 / 5 581 (0.40 seed 5), 4 929 / 4 859 (0.40 seed 31), 6 319 / 6 251 (0.50 seed 7), 6 392 / 6 312 (0.50 seed 5), 5 634 / 5 577 (0.50 seed 31); the natural map seed 1234, 10 of 10, planned 2 442 and actual 2 411 ticks, as before.

Job 9 of seed 5 at 0.40, replayed in a second game of the same seed (same job, planned 406, actual 604, one adjust step, one side step of 1.15 and one of 3.97 tiles, one 66-tick unstick mine): the plan stops for the mine of tree 323 at (-13.5, 8.55) (world coordinates), 2.95 tiles from the tree's centre.  The planner's rule for a tree is the measured yes distance of 3.0 (3.2 is a measured no) less `reach_margin` 0.05, so the plan stands at the edge of the measured reach; `can_reach_entity` refused from where the walk really ended, and the Lua fallback of `macro_builder.lua` walked 1.18 tiles toward the tree (the adjust step), to the footprint of the inserter at (-13.5, 9.5), after which the side steps and the unstick mine followed.  That the plan's stop and the executor's stand differ at the reach edge is shown; why the unstick mine was needed afterwards is not.  Proposed, not applied (the mod and `exec_builder.py` belong to another owner): plan mines at 0.25 inside the measured yes distance (`Params.reach_margin` for mine steps, a planner-side one-line change that moves every plan whose walk ends at the reach), or let the Lua adjust stop at the plan's stand point plus the margin instead of 1.8 tiles from the entity.

### 15.8 Walks, reach and placing (slice fix-executor-walks; seventh review 7-E1 to 7-E3)

**Reach margin (7-E2).**  A plan stop for a mine, take, give or placement used to lie 0.05 inside the measured reach (`Params.reach_margin`, `solvers/data/walk_mine.json`); the mod's walk ends within 0.2 of the stop, so the game's `can_reach_entity` could refuse a mine from where the builder really stood (seed 5 job 9 at 0.40: planned 406 ticks, 604 actual, one adjust walk through an inserter's footprint, one unstick mine).  The margin is now 0.10, **empirical, not derived from geometry**: `tools/apidoc.py` does not say what distance `can_reach_entity` measures; the dump (resource reach 2.7, tree half box 0.4) fits a limit of about 3.1 from the tree's centre, and a stop at 3.0 - 0.10 = 2.90 plus the 0.2 arrival tolerance lands at that limit.  So the number rests on games: real builder, virtual logistics for everything else, a forest planted by `scripts/measure_jobs.py`; the 12 forest games (seeds 5, 7, 31, 11, 23, 47 at 0.40 and 0.50, 10 jobs each, current code) were run at three margins:

| margin | jobs | connected | refused plans | can_reach refusals (adjust) | side steps | unsticks | reactive | planned / actual ticks |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 66 956 / 66 019 |
| 0.15 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 67 487 / 66 548 |
| 0.25 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 65 567 / 64 645 |

**(Superseded by 15.10, 9-E2: the margin is DERIVED from `tol_end` and the game's reach, 0.10 has no spare by one lattice step, and the value is now 0.15.)**  All three are clean, so the smallest, 0.10, is kept (0.25 was the first choice and is not needed).  Beside these 360 jobs, the reviewer's 30 jobs on seeds 13, 61 and 47 at 0.50 and our 150-job table at 0.10 below are clean too: more than 180 clean jobs at 0.10.  The margin is a **preference, not a wall**: when no stand exists within the reach less the margin, `walk_to` tries the margins of `reach_margin_fallback` (0.05) before it raises `Unreachable`.  A single land tile whose nearest point is 2.79 from a tree is unreachable at a margin of 0.25 and is walked to now (`test_the_margin_is_a_preference_a_tight_spot_is_still_walked_to`; an open spot keeps the preferred margin, `test_an_open_spot_uses_the_preferred_margin`).  A fallback stand is the old edge of the reach and can bring the executor's adjust walk back (with the margin reverted to 0.05, seed 5 job 9 and seed 31 job 7 each get one adjust).  Only the planner uses the margin: `validate_plan` checks the true reach.  Tests: `tests/test_exec_walks.py`.

**The planner's step-off.**  The forest table showed one plan refused by `validate_plan` (seed 31, 0.40, job 9: the builder stood in the box of the chest it placed, in a ring of trees and the power plant).  `step_off` chose the nearest free point for the placement it was cut off by, which lay in the box of a LATER chest of the same cell; the step-off for that chest then found no way out and silently did nothing.  It now takes the placements still to come and chooses a point outside their boxes too when one exists (first pass), else outside this one's box only (second pass).  Tests: `test_the_side_step_does_not_stand_beside_the_next_placement` (the map copied from the game; fails on the old `step_off`) and `test_step_off_falls_back_to_this_placements_box_only_when_the_next_one_leaves_no_point` (kills the mutant without the second pass).

**The mod's walks (7-E1, 7-E2).**  `macro_builder.lua` had three walks of its own that were a straight line checked at most at its end: the mine adjust (to 1.8 tiles from the tree), the place adjust (to reach less 0.8) and the side step (to `find_non_colliding_position`, started by `|dx| < hw + 0.25`).  Seed 23 at 0.50 job 1 (with the margin and the old Lua): planned 527 ticks, actual 687, one unstick mine.  All three now choose a point from the game's data and walk to it only along a segment that is clear all the way (a point every 0.15 tiles): the character's collision box and mask (`S.char.prototype`), the collision box and mask of every entity prototype (a belt does not stop it, a chest does), the standing entities, the tiles under the corners of the character's box, and the boxes of the placements the job still has to make (the plan, since those entities are not there yet).  The skip rule: only the boxes of the job's own future placements that contain the start point (the character stands in a later placement's box: 24 of 501 planned mine stands, reviewer's stand7.py) may be crossed on the way out; real entities and tiles are never skipped, and the end point is checked with no skip.  `macro_builder_clear_point` is a read-only test hook that changes nothing in the game.  When no clear point exists the job fails with that reason; it does not walk through the placements.  `builder.begin` calls `skill.log_start` after `S.job = J`, so the real builder's `job_start` is written when the job begins, not `late` at its end (`tests/test_job_log_game.py` asserts it).

**What is and is not the planner's rule, and what is not tested.**  The side-step trigger in the Lua is "the character's point lies inside the placement's collision box enlarged by the character's box"; the planner's `step_off` `cut_off` is stronger (it also tests the tile's inner point and centre and the first two moves), so the mod's test is the weaker one and the planner is expected to have stepped off already.  Water under the box corners stops the character in the Lua test, which is stricter than the game (a corner over water the box does not touch the game's collision with).  Constants of the executor, not game data: the candidate radii 1.8 / 1.4 / 1.0 (mine adjust), reach less 0.8 / 1.6 / 2.4 (place adjust), the step 0.15 of the segment check, the fallback layer set `{player = true}` when the mask cannot be read.  Not tested in the game: job kinds other than the furnace cell, rotated non-square placements, a belt or pipe job.  Skytlz's seed-23 case (758 planned, 1250 actual, three unsticks) was not reproduced on his forest; the seed-23 case above is ours.  Game tests: `tests/test_exec_walks_game.py` (forest jobs of seeds 5 and 31: connected, no unstick, no reactive, no adjust, no side step, no refused plan; and the `macro_builder_clear_point` test hook for the walk out of a later placement's box).

**7-E3 (documented, not fixed here).**  With `MacroSpec(logistics="inserters")`, which `play.py --real-builder` uses, a busy refusal is not masked: while the real builder's job walks, a flat BUILD and a second cell BUILD are still offered, are refused at execution and cost 120 ticks and one decision each.  CRAFT, MINE, RESEARCH and WAIT run during a job (the mod allows them; the character walks 0.148 tiles a tick).  A `builder_jobs` codec mask would hide the two BUILDs, and would also hide MINE, which the mod does allow; the mask belongs in the shared `spec.py` (bill version 4 and the codec), so it is not changed in this slice.

**The forest scripts (`scripts/`).**  `scripts/measure_jobs.py` runs furnace-cell BUILDs of the real builder on one map seed, with a forest planted by the script round each cell site before the job (`--density`: the chance per tile within 3 tiles of the site's rectangle, from `random.Random(seed * 1000 + job)`, none next to the character or where the game refuses a `tree-01`; `--density 0` is the natural map) and writes one JSON line per job (the plan log, the job record, the cell's furnaces after the settle time, the planted trees).  `scripts/jobs_table.py` summarises such files, one row per game: jobs, connected, flat, unstick, reactive, adjust, side steps, planned and accounted ticks, jobs whose phases do not add up to `builder_ticks`, and the jobs that were not clean.  Hold the game lock first.  `python scripts/measure_jobs.py --seed 5 --density 0.40 --out runs/measure/s5d40.jsonl`, then `python scripts/jobs_table.py runs/measure/*.jsonl` (both run from a clean checkout; checked from a fresh worktree).  The forest depends on the game state at that point (the planner's site), so the same seed and density give the same forest only in the same game: the trees of every job are in the line.

**Forest table at the chosen margin 0.10 (10 jobs per row, 150 jobs; seeds 5, 7, 31, 11, 23, 47 at 0.40 and 0.50, natural 1234, 17, 300).**  Before the slice (`e31744e`): 150 of 150 connected; unstick 1, adjust 4, side steps 17 (seed 5 at 0.40, job 9: planned 406 ticks, actual 604).  After: 150 of 150 connected, 0 unstick, 0 reactive, 0 adjust, 0 side steps, no plan refused, accounted ticks equal `builder_ticks` in every job.  Planned / actual ticks per row after: s5 0.40 5468 / 5386, 0.50 6475 / 6396; s7 4948 / 4883, 6326 / 6247; s31 4930 / 4840, 5637 / 5554; s11 5356 / 5281, 6490 / 6406; s23 5203 / 5123, 5573 / 5495; s47 4939 / 4867, 5611 / 5541; natural 2408 / 2388 each.

### 15.9 The real builder beyond the iron cell (slice real-builder-kinds, step 1)

**Which kinds the real builder can build today (inventory).**  `MacroSpec(logistics="inserters", builder_jobs=True, bill=True, remove=True)` has 122 BUILD kinds.  Whether a kind is a job kind of the builder is decided in the mod, not in `exec_builder.py`: `skill.setup` (`macro_skill.lua`) makes a kind a job kind only when it is a crafter whose `ptype` is furnace, its machine is in the vocabulary of the arena level (`cfg.job_level`, default `level-4`: stone-furnace, inserter, wooden-chest, electric-mining-drill, small-electric-pole) with a count of one, and its recipe takes solid ingredients.  Every other kind keeps the flat build (`macro_builder_prepare` answers "not a job kind").  So with the default level the job kinds are the four stone-furnace kinds.  `plan_cell` (checked on an open 60 x 60 grid with a pole in reach, ore under the miners) lays out:

| machine | kinds | `plan_cell` | job kind (level-4) | real builder |
|---|---|---|---|---|
| stone-furnace | 4 (iron-plate, copper-plate, steel-plate, stone-brick) | furnace, 2 inserters, 2 chests, pole line | yes | **works** (table below) |
| steel-furnace, electric-furnace | 4 + 4 | same layout | no (machine not in the level's vocabulary) | not yet: step 2 (the gate) |
| burner / electric mining drill | 4 + 4 | drill + 1 chest, drill needs a direction, must stand on ore | no | not yet: step 2 (gate, ore survey) |
| lab | 1 | lab + inserter + chest | no | not yet: step 2 |
| assembling-machine-1 / -2 | 40 + 44 | machine + 2 to 5 inserters and 2 to 3 chests | no | not yet: step 2 |
| chemical-plant | 10 | 7 with solid recipes plan; 3 fluid-only recipes (cracking, lubricant) NoCell "slice Q" | no | 7 not yet: step 2; 3 not yet: slice Q (fluid solvers) |
| rocket-silo | 1 | 12 inserters, 12 chests, 2 poles | no | not yet: step 2 (last) |
| offshore-pump, boiler, steam-engine, pumpjack, oil-refinery (2 kinds) | 1 + 1 + 1 + 1 + 2 | NoCell "unsupported (fluid solvers, slice Q)" | no | not yet: slice Q (fluid solvers; the steam engine and the pumpjack also need a direction) |

**Furnace kinds, measured.**  `scripts/measure_jobs.py --kind stone-furnace:<recipe>`: the real builder, virtual logistics (the stockpile, the depot daemon, fuel), power by BUILD, the spec's bill and 400 of each ingredient of the recipe (and the recipe's technology: a furnace crafts only a researched recipe, steel needs steel-processing) put into the stock before every job.  10 jobs per row on the natural map (seed 1234), and in a forest planted by the script (seed 5 at 0.40 and seed 23 at 0.50).  Every row: 10 of 10 connected, 0 flat fallbacks, 0 refused plans, 0 unstick, 0 reactive, 0 adjust, 0 side steps, accounted ticks equal `builder_ticks`, and **every furnace standing after the last job worked** (finished a craft or held output after a settle of up to 34 polls):

| kind | natural 1234 planned / actual ticks | forest s5 0.40 | forest s23 0.50 | machines that worked |
|---|---|---|---|---|
| stone-furnace:iron-plate | 2408 / 2388 | 5468 / 5386 | 5573 / 5495 | 30 of 30 |
| stone-furnace:copper-plate | 2408 / 2388 | 5468 / 5386 | 5573 / 5495 | 30 of 30 |
| stone-furnace:stone-brick | 2408 / 2388 | 5468 / 5386 | 5573 / 5495 | 30 of 30 |
| stone-furnace:steel-plate | 2408 / 2388 | 5468 / 4714 | 5573 / 4631 | 30 of 30 |

The plan is the same for the four kinds (the same machine footprint, the same cell); only the recipe differs.  **The steel rows in the forest ran faster than planned (4714 and 4631 actual against 5468 and 5573)** because the `steel-axe` technology (character-mining-speed +1, so `LuaForce.manual_mining_speed_modifier` 1.0 and the speed 1 + 1 times the base) researches itself by trigger once 50 steel plates are crafted, which the steel recipe does, while the planner charged mining at the data file's base speed.  `steel-processing` itself has no mining effect (an earlier version of this section said so; it was wrong).  In a normal game the same happens after the first 50 steel plates.  **Fixed (executor only):** `macro_builder_prepare` returns `mine_mod` (that modifier, read from the force at every prepare), `RealBuilder` plans with `mining_speed = base * (1 + mine_mod)` (`Params.mining_speed` and the trees' `clear_info` ticks), and `validate_plan` is given the same value through `charges_of(params)`; `solvers/trips.py` and `validate.py` needed no edit.  Game test `test_clearing_is_planned_at_the_forces_real_mining_speed` (steel-axe finished through the game by the cheat, steel furnace, forest seed 5 at 0.40, 4 jobs): planned 330 against actual 340 clearing ticks (3.0 %), `mine_mod` 1.0, whole jobs 1685 planned against 1675 actual ticks (0.6 %).  Without the technology a steel furnace made nothing (first measurement: 3 of 3 jobs "partial", 0 of 3 machines worked), which the settle check caught.

**Rocks.**  `tests/test_exec_kinds_game.py::test_a_rock_on_the_site_and_on_the_route`: the character is put 30 tiles east of the site, a rock of the game data (the quickest `kind == "rock"` of `gd.clearables`) is created on the site and one half way along the route (both creations asserted); the plan mines the rock on the site (`clearing.rocks` is exactly 1), the job connects, no unstick, no reactive, the rock on the site is gone, **the rock on the route still stands (asserted: it was walked around, not mined)** and the planned walk is a real walk.  One game (seed 1234).

**Cliffs.**  `tests/test_exec_cliffs_game.py` (map generation with cliffs on, a wall of 17 cliff pieces 4 tiles apart, 64 tiles across the route, 30 tiles from the character): the grid reads the wall (150 cliff tiles), the plan is refused with the planner's reason (asserted: `ok` false, the reason starts with `Unreachable`), the BUILD is the flat build (asserted: the mod's flat count rises by one, no walking job starts), nothing hangs.  A shorter wall (25 pieces 2 tiles apart, 48 tiles) is walked around.  **A capsule is never thrown by the real builder**: `exec_builder` gives a job no `capsule_tiles` and maps the plan's `throw` step to the mod's `wait`; a cliff can only be walked around, or the plan is refused.  Throwing capsules over a cliff is not done (and needs the stock to hold capsules, `MacroSpec(cliffs=True)`).  One game (seed 1234).

**Design of step 2 (the Lua job-kind gate; not started: the audit builder is editing the mod).**
1. *Only for the real-builder path.*  Leave `skill.setup`, `S.job_kinds`, `K.cell_key`, `job_task`, the R1 skill driver and the duration table alone.  `builder.setup` (runs only when `cfg.builder` is a table) builds a second set `S.builder_kinds` from a list Python sends in `cfg.builder.kinds` (the kinds `plan_cell` supports, decided with the cell kit, not by hand).  Every place of `macro.lua` that asks `S.job_kinds[K.name]` (lines 409, 609 to 637, 1323) asks one helper `is_job(S, K)` = `S.job_kinds[K.name] or (S.builder and S.builder_kinds[K.name])`; with the builder off `S.builder` is nil and the helper is the old test, so every builder-off game, the stand-in skill-job path and the duration table are bit-identical.
2. *What each machine needs.*  `K.cell_key` and the cell class: a lattice class per cell footprint (the planner's block grid; the furnace cell's class is `plan.cell_class(S.P)`), one per distinct bounding rectangle of `plan_cell`'s cell (assembler and lab 3 x 3 plus inserters, drill, chemical plant, silo 9 x 9), kept in `K.builder_cell_key` so `K.cell_key` stays untouched; `bill_in_stock` already reads the spec's bill in the real-builder branch (macro.lua line 609), which holds the machine, inserters and chests of every kind (the spec's `kind_bill`), so it needs no change per machine; a **drill** needs the ore survey: `macro_builder_prepare` returns the resource tiles under the kind's resource near the site (the flat build already finds the drill site; reuse it as the hint) and `plan_cell` anchors on ore; the drill needs a direction (blocked on the trips slice for `Placement.direction`; the cell's inserters already carry theirs); the **chemical plant with solid recipes** is an assembler-like cell; the **silo** is the same with a 9 x 9 footprint and 12 inserters, last.
3. *MDP-visible or executor-only.*  The legality of a BUILD of a job kind needs `S.cell_ok` (a cell site) and power (`macro.lua` line 612), where the flat BUILD needs only the items: widening the set changes the BUILD mask of every newly built kind, so it is MDP-visible and an **opt-in with its own fingerprint** (a `JOB_SETTINGS` entry such as `builder_kinds`, off by default; the fingerprint 55897a13be6c does not move when it is off).  Planning, walking, the ore survey, directions and the machine's cell are executor-only.
4. *The test that proves the stand-in path is untouched.*  (a) a recorded default game of 300 decisions on the new commit equal to one on the base commit (`cmptrace`: 0 differing fields); (b) the same with `--job-materials` (the R1 skill-job path, level-4 `job_task`) and no `--real-builder`; (c) a game test that dumps `S.job_kinds` and `K.cell_key` of every kind through `macro_info` with the builder off and with it on, before and after, equal; (d) with the builder on and the opt-in off, a game equal to the base commit's.

### 15.10 Ninth review: the side step, the arrival tolerance, the margin derived (slice fix-executor-ninth)

**9-E1: the side step did not get the character out.**  Two faults of `macro_builder.lua`, both measured in the game by the reviewer (a chest at centre distance 0.546875 from the character is refused, at 0.55078125 allowed: the boxes TOUCH, and positions and boxes lie on the 1/256 lattice): (a) `in_box` called a point on the edge of the enlarged box clear; it is now inclusive (`>= ... - 1e-6`), so a touch is inside; (b) the first ring of side-step candidates lay 0.08 outside the box and a walk ends within `tol_end` (0.2) of its end; the ring is now at `1.5 * tol_end` (0.3, derived from the mod's own `tol_end`, not a second literal), so a walk that stops short is still outside.  (c) The root, in the planner: it did not know the arrival tolerance (6 of 903 planned stands lie within 0.2 of the placement's enlarged box).  `Params.arrival_tol` (steps.py; 0 for a `Params` built by hand) now holds it, `RealBuilder` sets it to the mod's `tol_end` (read from the first prepare), and `step_off` (trips.py) enlarges the box it keeps its stand outside of by it: `arr = float(getattr(getattr(tl, "params", None), "arrival_tol", 0.0))`, `enlarged` takes `- hw - tol - arr` and `+ hw + tol + arr` (the double `getattr`, because a test `Timeline` has no `params`).  The validator does not learn `arrival_tol` (it checks the true geometry only).  The planner fuzz of the ninth review's generator (`_builds/rv7/fuzz9.py`, 400 plans on random worlds with trees, rocks, own machines and placements up to the rocket silo, margin 0.15) against `e2998db`: with `arrival_tol` 0 the statuses and ticks are identical (400 of 400, 451 982 ticks); with 0.2 the statuses are equal (400 ok, 0 refused by `validate_plan`, 0 failed), the planned side steps go from 44 to 53 and the ticks from 451 982 to 451 987.

**What the reviewer's job 4 shows, and what it does not.**  The reviewer's planting is `--area` (below), and on `pm-9` it reproduces his numbers: seed 23 at 0.50 gives job 1 759 planned / 747 actual, job 4 failing with `the game refuses wooden-chest at (10.5, -8.5)`, and seed 47 at 0.50 job 3 673 / 661.  After the fixes job 4 connects (842 planned / 827 actual) **with no side step: the 0.15 margin moved the stand, the Lua did not matter for it**; in the 170-job table below the side step never runs.  The side step is pinned by the forced games, not by the forest tables.

**The new walks run in a test (`tests/test_exec_forced_walks_game.py`).**  In the 360 jobs of the walks table and the reviewer's 170 the adjust and side-step counters are 0, so the three walks of the mod ran in no job.  Each game makes the plan send the character where the walk is needed (the plan is the planner's, validated, with one change made after validation; natural map, seed 1234, character 30 tiles east of the site).  (1) The read-only hook says a point on the edge of a chest's enlarged box is not clear and one lattice step beyond it is, and that a stop point inside a SECOND box the character started in is not clear either (the stop point is checked against every box of the placements to come, `can_stand` without the skip set; only the segment out may cross the boxes the character stands in).  (2) A walk that ends at the first placement's centre (the stone furnace of the cell) gives a side step; the placement is accepted and the job connects.  (3) A mine stop 3.4 tiles from a tree (its box 3.0 away, the reach 2.7: `can_reach_entity` refuses) gives a mine adjust, the tree is mined, the job connects.  (4) A walk that ends 1.2 tiles beyond the build reach gives a place adjust and the job connects.  (5) **The off-centre arrival, the reviewer's stress test:** 16 jobs in one game, a walk of its own from the planned stand to a point 0.12, 0.06, 0 tiles inside the edge of the first placement's enlarged box or 1/256 outside it, on each of the four sides; 12 side steps run and all 16 connect (13 without the rejoin of 9-E5).  **On the code before this fix** (1) and (2) fail (`a point on the edge of the enlarged box (touching) was called clear`; the job fails with `the character stands where the stone-furnace goes and cannot step aside`); (3) and (4) pass before and after (the adjust walks were right; they were never run); (5) fails in 3 of 16 jobs with the stall of 9-E5.  One game each.

**9-E5: a planned walk that starts off its start point.**  A planned `walk` step has a path `via` whose first point is where the PLAN thinks the character stands, and the mod steers straight from where the character really is to that first point.  When the character is somewhere else (after a side step, an adjust, an arrival that missed its stand by up to `tol_end`, or the stress test's detour), the line to the planned start can cross what was placed in between (the furnace it stood beside) and the job fails `stuck at (x, y) for 90 ticks, 0 tiles into a walk`: after the side step the character stands at (-8.90, 4.97), west of the furnace it just placed (box x -8.7 to -7.31), and the next walk heads straight for its first waypoint through that furnace.  **Fix (`init_step` of a walk, only when the character is more than `tol_mid` from the path's first point and the walk is not itself a side step or adjust):** the walk heads for the first point of its path that a clear straight segment from where the character stands reaches (the same `can_stand` / `can_walk` test as the other walks: the own placements still to come, the standing entities, the boxes the character stands in crossed on the way out); when none is reachable straight, with one bend at the nearest point (by the length of both legs) of a ring round the character from which both legs are clear; none: as before.  A walk that starts where the plan says (every job of the tables: the distance is under 0.2) is not touched, so the tables do not change.  The 16-job stress game of `tests/test_exec_forced_walks_game.py`: 16 of 16 connect with 12 side steps, 13 of 16 without the rejoin (3 stalls, the west side).  (Taken out in the third round for a 33 of 40 that was no better than 34 without it, and put back on the review: the 16-job game needs it.)  **The reviewer's 40-job stress set** (`_builds/rv7/perturb9.py`, mode `edge`, seeds 23, 47, 61 and 3 at 0.50, `--area`) is a documented known limit: **33 of 40 connected, 7 stuck**, with or without the rejoin (34 of 40 before it was built); every failure is `stuck at ... for 90 ticks` in a later planned walk, none a refusal of a placement and none a `cannot step aside`.  The cause is open: the stalls are walks whose first point the character cannot reach by one segment or one bend, in a forest of boxes; they need a path from the real position, which is the planner's.  The cheaper complement the reviewer names (choose the side-step candidate on the side of the next planned walk) was not tried: it changes the side-step point every forced game pins.

**The reviewer's forest (`scripts/measure_jobs.py --jitter J --area`).**  `--jitter` moves each planted tree by a uniform offset of up to J tiles in x and y (the default 0 draws nothing, so today's forests and the old table reproduce).  `--area` plants once before the first job a 41 x 41 square of tiles round the first site hint (its first two numbers as the corner reference), each tile with probability `density`, a `tree-01` at the tile centre plus the offset (`--jitter` 0.2 unless given) where the game allows it, from `random.Random(seed * 1000 + int(density * 100))`, and puts the character at hint + (18, 3) before each job.  Abstraction as 15.8: real builder, virtual logistics, 10 jobs a game.  **His 17 games on that planting, margin 0.15, this slice:**

| seed | density | jobs | connected | adjust | side steps | unsticks | reactive | flat | planned / actual ticks |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.25 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 4186 / 4069 |
| 5 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 7007 / 6867 |
| 5 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6965 / 6801 |
| 7 | 0.25 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 3553 / 3504 |
| 7 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5240 / 5106 |
| 7 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6966 / 6765 |
| 31 | 0.25 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 4326 / 4262 |
| 31 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5890 / 5741 |
| 31 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6824 / 6676 |
| 11 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6205 / 6102 |
| 11 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6949 / 6838 |
| 23 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5835 / 5706 |
| 23 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 7405 / 7250 |
| 47 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6648 / 6504 |
| 47 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6622 / 6476 |
| 17 | natural | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 2405 / 2383 |
| 300 | natural | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 2405 / 2383 |
| total | | 170 | 170 | 0 | 0 | 0 | 0 | 0 | |

**Our 15 rows of 15.8 (default planting, margin 0.15, 10 jobs a row):**

| seed | density | jobs | connected | adjust | side steps | unsticks | reactive | flat | planned / actual ticks |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5187 / 5109 |
| 7 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5077 / 5005 |
| 31 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5155 / 5052 |
| 11 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5371 / 5305 |
| 23 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5021 / 4947 |
| 47 | 0.40 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 4964 / 4891 |
| 5 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6434 / 6351 |
| 7 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6367 / 6290 |
| 31 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5547 / 5473 |
| 11 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 6757 / 6672 |
| 23 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5953 / 5868 |
| 47 | 0.50 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 5596 / 5523 |
| 1234 | natural | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 2405 / 2383 |
| 17 | natural | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 2405 / 2383 |
| 300 | natural | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 2405 / 2383 |
| total | | 150 | 150 | 0 | 0 | 0 | 0 | 0 | |

The planned ticks are lower than the 0.10 table (for example seed 5 at 0.40: 5187 / 5109 against 5468 / 5386): a stop 0.05 further from a tree is a shorter walk.  **The start of a plan is judged by the character's box (the root of the `_free_start` finding).**  The first run of the ours table after the merge built 3 jobs of seed 31 at 0.50 flat, `Unreachable: the start (29.85, 23.04) is on blocked ground (tile (29, 23) ...)`: job 6 ended beside a pole, 0.2 inside the pole's tile, and the next plan's start was refused because the planner's start rule (`GridMetric.check_start`) judges by TILE and an own pole fills its whole tile in the grid while its real box is 0.3 wide (the character cannot be inside it, it can only be beside it).  A first answer moved the start of the plan to the nearest walkable tile (`RealBuilder._free_start`); it treated the symptom and is deleted.  **On `e2998db` the same game does not refuse:** `measure_jobs.py --seed 31 --jobs 10 --density 0.5 --instance 94` (ours, the default planting) there builds 10 of 10 (job rows: 364, 240, 311, 210, 872, 611, 316, 949, 623, 1134 planned ticks, all `connected`, none flat); the strictness is the T5 check of the trips slice (PR 52) and was always there; what changed on this branch is where job 6 ends (the 0.15 margin and `arrival_tol` move the stands), which put the character beside the pole.  The fix is in the two start rules, which are separate code:
- *Planner* (`steps.py`, `GridMetric.check_start(a, own_small)`; `trips.own_small_boxes(grid, gd)`): the tiles an own entity of ONE tile that closes to the character (a pole, a chest, an inserter, a pipe: `solid_box`, the data file's collision box and `blocks_character`) fills in the grid get that entity's TRUE box.  A start in such a tile is judged by the character's box (half width 0.2) against that box: touching is fine, overlapping is `Unreachable: the start ... is inside the box of an own entity`.  Water, cliffs, rocks, foreign and enemy ground and machines of several tiles stay blocked as a whole.  The walk from such a start does not step to the middle of its tile (the clamp of `approach` is off there) and, when its first leg would cross the entity's box enlarged by the half width, walks round it by one or two corners of that box (`_round_box`: the shortest way, charged its length; it is part of the polyline the mod walks); none clear: refused.
- *Validator* (`validate.py`, `_Ground`): the same tiles are open ground for walking (`small`, left in `blocked` for placing: nothing may be placed on a pole) and each entity's box is a solid of the ground from the start (`solid`, the mechanism the plan's own placements use).  A start whose box overlaps one is refused (`the job starts at ..., inside the box of the own small-electric-pole`), a walk through a box is refused (`crossings`), and the first walk is no longer excused from a box it starts inside when the box is an own entity's (only trees: they can be walked out of).
Tests (`tests/test_solvers_trips_start_box.py`, no game): six starts beside a pole in its tile plan and validate, with and without trees on the grid; the first walk goes round the pole's box (no point of any segment inside the enlarged box, charged its length); a start inside the box is refused by the planner and by the validator; a plan that starts away from where the character really is is refused (`but stood at`), 3.7 tiles and 0.7 tiles away; water and a machine of several tiles are still refused as blocked ground.  Seed 31 at 0.50 (ours) is 10 of 10 with no job flat again (planned ticks 5547 / 5473, 2 more than the 5545 of the `_free_start` build: the walk round the pole).

**9-E6: the one-hour real-builder game does not always audit (found by the review of the branch at `2bca205`).**  `play.py --backend real --policy scripted --seed 17 --max-hours 1 --real-builder --job-materials --logistics inserters` then `scripts/audit_trace.py` exited 1, the same way on every run: `job record 11 (stone-furnace:iron-plate #12): its content ... is not the record whose hash the mod logged`.  The rejoin and `_free_start` were innocent (the game of the same seed without them fails identically).  The record's `flow` is 0.29339853300733498 in the mod; the hash is of its text with `"%.14g"`, and **the game's own `string.format("%.14g")` printed that double as `0.29339853300734`, Python as `0.29339853300733`** (a debug field in the mod's log held the canonical text and `%.17g` of the flow; the transport was exact).  The game's number printing is not correctly rounded in such a case, and whether a record holds such a number is chance, so about 1 % of honest job records on every branch fail to verify.  A stopgap that kept the record's numbers at 12 digits (`r12`) made it rarer, not impossible (34 of 96 797 probed doubles still differ), and was taken out: the exact fix belongs to the audit's hash rule (branch `fix-audit-eighth`).  `tests/test_exec_joblog_game.py` (the one-hour game, `audit_trace.py` exit 0, job log witnessed) is kept and SKIPPED with that reason, to be un-skipped at integration: a test that is red by chance is not shipped.  The audit that decides is `audit_trace.py`; the earlier note here that `logi_eval.py --dry` passed was not the check.

**9-E2: the margin is derived.**  The game reaches a resource to the nearest point of its collision box up to `reach_resource_distance` 2.7 (probed by the reviewer: yes at 2.699, no at 2.703); the planner stops a `tree-01` 3.0 - 0.4 = 2.6 from its box; the mod's walk ends up to `tol_end` 0.2 short.  So the margin must be at least `tol_end - (2.7 - 2.6) + 1/256` = 0.104 (`RealBuilder.derived_reach_margin`, from the game data for every tree and rock; the rocks have more spare): 0.10 had no spare, by one lattice step.  The next 0.05 step, 0.15, is now the value of `walk_mine.json` (`reach_margin`; its note says DERIVED).  `reach_margin_fallback` stays 0.05 (a preference that gives way to the reach where no stand exists; `validate_plan` checks the true reach).  Test: `test_the_margin_is_derived_from_tol_end_and_the_true_reach`.  The forgery test `test_a_job_clearing_relabelled...` sampled 4 relabelled jobs at 0.15 where it needs 5 (it passed at 0.10): its sample is 800 worlds instead of 200, the bar (30 and 5) is the same.

**9-E3: `own_boxes`.**  It turned a box with `a, b, c, d = b, a, d, c` for an odd direction, right only for a box symmetric about the entity's position.  It now does the quarter turn `(x, y) -> (-y, x)` of the box, as many times as the direction says (0 to 3, the arena's headings), so an off-centre box moves with the entity.  Not run in a game: the planner does not send directions yet, so every placement of the executor has direction 0 today.

**9-E4: not changed here (trips side).**  With the fallback a goal that is `Unreachable` for another reason is searched twice (the margin, then the fallback); a note for the trips agent: remember the first `Unreachable` when the fallback finds no stand either for the same reason.

**Kept.**  The builder-off default game of 300 decisions (scripted policy, seed 1234, instance 96) is identical to the one of `e2998db`: 0 differing fields over 301 trace rows (wall-clock fields left out); the default fingerprint is `55897a13be6c`.  The planner fuzz of the ninth review's generator against `e2998db` (400 plans, seed 77, margin 0.15): with `arrival_tol` 0 the statuses and ticks are identical (400 of 400, 451 982 ticks), with 0.2 the statuses are equal (400 ok, 0 refused, 0 failed) and the ticks 451 987.  Passing on this commit, one game per lock hold: `test_exec_forced_walks_game.py` (5), `test_exec_kinds_game.py` and `test_exec_cliffs_game.py` (11: the 8 furnace games, the rock, the cliff and the steel-axe test), `test_exec_walks_game.py`, `test_job_log_game.py` and `test_exec_builder_game.py` (29); `test_exec_joblog_game.py` skipped (9-E6); pure: `test_exec_builder.py`, `test_exec_walks.py`, `test_solvers_trips_start_box.py` (11) and the four `test_solvers_trips*.py` files (272 in all).  **The stress set: 33 of 40 connected, 7 stuck** (9-E5).

### 15.11 Step 2 for furnaces, assemblers and the lab; the builder released at the last placement (slice 1 of the logistics programme)

Measured 2026-12-11 (issue 64).  It implements the design of 15.9 step 2 for some of the kinds, and two changes that go with it.

**The kinds (`MacroSpec(builder_kinds=True)`, `--builder-kinds`).**  A job setting (`JOB_SETTINGS["builder_kinds"]` 1), needs `logistics`, enters the fingerprint only when set (`inserters` with it: `8da7d4fe134d`; without it `cf2b31eaa26b` and the default `55897a13be6c` do not move).  `exec_builder.builder_kind_names` reads the kinds from the data: the furnaces of every tier, the assembling machines whose recipe moves solid items only, and the lab (93 kinds on `inserters`: 12 furnace kinds, 80 assembler kinds, the lab).  Not the drills (ore survey and a direction), the chemical plant, the silo, nor any kind with a fluid (the cell solver lays no pipe).  The design of 15.9 is followed as written: `builder.setup` builds `S.builder_kinds` from `cfg.builder.kinds`; `is_job(S, K)` replaces `S.job_kinds[K.name]` at the five places of `macro.lua` (cell sites in `refresh_plans`, `use_cell`, `do_build`, the observation's `site_ok` / `pole_need`); each builder kind gets a lattice class of its own per machine footprint (`plan.cell_class(P, "cell:3x3")`, the same shape as the R1 cell: one block, right of the node column) in `K.builder_cell_cls` / `K.builder_cell_key`, so `K.cell_key` and the R1 classes stay as they were.  The R1 stone-furnace kinds stay R1 kinds.  `macro_builder_prepare` answers `centre` for a builder kind and `exec_builder` starts the cell solver from the middle of the block (the solver moves the machine by `radius` 2, as before).  An assembler gets its recipe when it is placed, as in the flat build.

**The bill.**  The spec's bill counts one inserter per solid item and one chest per side; the cell solver gives a cell inserters for the machine's full rate (a basic inserter moves about 0.83 items a second, `solvers/data/rates.json`) and a chest at each.  On an open grid: furnaces and the lab as the spec (2 + 2, the lab 1 + 1); `steel-furnace:stone-brick` and `electric-furnace:stone-brick` 3 + 3; the 80 assembler kinds a median of 6.5 inserters (and as many chests), at most 12 (`assembling-machine-1:iron-gear-wheel` 5 + 5 against the spec's 2 + 2).  The mod's `use_cell` checks the bill it was sent, so `RealBuilder.cell_bills` (the cell solver's bill on an open grid with this builder's settings, poles left out) replaces the spec's bill for the builder kinds in `cfg.builder.bills`, and the strategist claims the same bill (`ScriptedConfig.job_bills`, filled by `scripts/play.py`).  Without that the strategist would claim 2 + 2 and the plan's check (`the plan's bill is not in stock`) would turn most assembler BUILDs flat.

**The lab cell.**  A lab finishes no products, so the window samples whether it works (`entity_status.working` at each daemon run) and its `flow` is the share of samples in which it worked (`ideal` 0, `job_eta` null; the record's `lab_samples` is the number of samples).  The daemon fills the lab cell's chest with the packs of the running research (three units' worth per refill, the cycles it gives a lab it feeds itself) and no longer feeds the lab directly; a research switch does not feed a lab cell either.  A lab cell's packs are not in `real_moves` (`skill.real_parts` gives nothing for it).

**The release (`BuilderConfig(release=True)`, `--builder-release`).**  Opt-in, executor only.  At the job's last placement the job enters its window as before, then leaves `S.job` for `S.measuring`: the builder is free (`builder_busy` drops to 0, `pending_job` is none) and the next job may begin while the window runs.  `skill.advance_measuring` ends the windows (the same `measure_step` as the running job's); `finish` clears `S.job` only for the running job, and its cleanup stops the character only when no other job walks it; `on_destroyed` and `abort` see the measuring jobs too.  The record keeps the two times apart: `builder_ticks` (the builder's part) and, only with release, `window_ticks` and `released`; `ticks` is still begin to end of window.  The records are written in the order the jobs END, which is no longer the order they begin; the mod's job lines are written in the same order, so `modlog_jobs_problems` pairs them as before.

**Issue 61, fix (b).**  Measured here with our opt-in version (`--bill-mine`: in the real game the bill's chest role is the design's chest, so `claim_bill`'s chest branch mines wood at once when the chest's wood is short); on this branch it is PR 67's version, the default under job play, and the opt-in flag is retired.  Fix (a) of the issue is withdrawn: the patience already restarts at every BUILD (`_build` drops `bill_t0[kind]` when it issues one), which the issue missed.

**Tests.**  CPU: `tests/test_builder_kinds.py` (8: the setting and its refusal, the kind list, what the mod is sent with and without the settings, the cell bills, the strategist's job kinds and bill, an assembler BUILD waiting for its cell bill, training refusing the setting); `tests/test_spec.py` and `tests/test_trace.py` updated for the sixth job setting.  Game: `tests/test_builder_kinds_game.py` (instance 94): (c) of the design, and one walked, released cell of an assembler, a steel furnace, an electric furnace and the lab.  The untouched paths (a), (b) and (d) of the design, against the base commit `ded0bec` (seed 100, 300 decisions, scripted policy; compared field by field, wall-clock fields skipped): the default game, `--logistics inserters --job-materials`, and `--job-materials --real-builder` with the setting and the release off: 0 differing fields in 301 trace lines each, and in (d) the job log and the counters equal too.

**The cap.**  A cell is fed only while every product is under its stock cap, as `collect()` holds a flat crafter (PR 67's `products_blocked()` in `serve_cell`, which feeds the cell while its job runs; it replaced this slice's own rule, the same test).  Before that, a cell's ingredients were fed whatever its products' stock: an assembler cell crafted on into its own output chest, which is not stock, and ate what the stock needed.  In the first evaluation (`logi_bk_old`, below) the circuit and red-pack cells of seeds 200 and 700 held iron plate at 3 for 6.4 h, nothing was built, and seed 700 did not launch.  PR 67's rule covers every cell, the plain real builder's stone-furnace cells too.  Game test: a gear cell over its cap eats no iron in two minutes.

**Measured (2026-12-11; `runs/logi_cal/logi_bk2_old_s{100..800}.*`, the old map set, scripted strategist, `--logistics inserters --job-materials --real-builder --builder-kinds --builder-release --bill-mine --hand-window 5 --fair-share`, against `logi_fs` = the same without the three new flags).**

| | `logi_fs` (R1 kinds) | `logi_bk2_old` (slice 1) |
|---|---|---|
| launches | 8/8 | 8/8 |
| game hours, median (range) | 4.28 (4.23-5.02) | 7.38 (7.02-9.15) |
| all 48 techs at, median | 3.69 h | 6.42 h |
| jobs per game | 17-26 | 312-350 |
| flat BUILDs per game | 18-27 | 47-94 |
| builder busy (`builder_ticks` / game time) | 0.5-1.2 % | 17-24 % (1.3-1.7 h) |
| hand-crafting per game | 0.73 h | 1.88 h |
| WAIT_LONG per game | 2.10 h | 3.74 h |
| refusals `builder_busy` per game | 26 | 1314 |
| hours without a research per game | 0.83 | 1.30 |

Job seconds, medians over the eight games (builder = walk + place + clear; the window runs after the release):

| kind | n | builder | walk | place | window | connected |
|---|---|---|---|---|---|---|
| steel furnace | 1240 | 17.4 | 14.1 | 2.5 | 20.3 | 0.97 |
| assembling machine 1 | 1228 | 17.6 | 13.1 | 3.0 | 36.3 | 0.83 |
| lab | 175 | 5.8 | 3.4 | 2.0 | 20.2 | 0.57 |
| stone furnace | 66 | 6.0 | 2.9 | 2.5 | 20.3 | 1.00 |

The gate of the scope (8/8 launches; every included kind the strategist builds in the job log: 28 of 28) is met.  The partial jobs are supply, not building: a lab is partial when the research's packs are short (63 of 64 in the first run: `missing_science_packs`); an assembler when its ingredients are short (111) or when a slow recipe (chemical pack 48 s a craft, advanced circuit 12 s) starts too late in its window to finish one craft (62; the reason still reads "the furnace made nothing", the R1 wording).  The flat BUILDs are the bill (30-52 a game), the power plant before the first steam engine (9), cells that do not fit the 128 x 128 planning window (0-24) and a few unreachable sites.  Inserters: the stock holds 0-16 until hour 5 (each assembler cell takes 6.5 and as many chests; 7.5 k inserters made per game); wood: 58-81 MINE(wood) a game, never short for long.

What the 3.1 extra hours are: the strategist hand-crafts the larger bills (+1.15 h), waits for the one builder (1314 refusals, +1.64 h of WAIT_LONG) and builds more slowly (+0.62 h of BUILD decisions); steel furnaces and assemblers are placed far from the home (14 s of walking against 3 s for a stone furnace).  The first run, before the cap: `logi_bk_old_s*` (7/8, median 8.28 h).

### 15.12 `builder_jobs` in the real game (step 1 of the parallel work on issue 64; local)

`MacroSpec(builder_jobs=True, builder_kinds=True)` played with `--real-builder --builder-release`: the real game plays the job MDP of
`docs/MACRO_SPEC.md` section 10 for BUILD, and the codec owns the legality of a builder kind's BUILD.  REMOVE, CONNECT, `bill`, `cliffs`,
`caps_off` and the duration table stay the simulator's: `play.py` refuses them on the real backend, and `--builder-jobs` there needs
`--builder-kinds`.  The pair is a spec nothing was played under before, so no setting's version moves (fingerprint `aa32dec4d569`).

- **Codec** (`spec.py`).  The busy clause of section 10 (no BUILD, MINE, REMOVE or CONNECT while `builder_busy` > 0), and for the new
  builder kinds "a steam engine stands" (the mod's `use_cell`: a cell's inserters need power).  `builder_kind_flags` reads both sets from
  the data: the builder kinds (furnaces and assemblers whose recipe moves solid items only, and the lab; `exec_builder.builder_kind_names`
  now delegates to it) and among them the entry furnace tier, the four stone-furnace kinds, which keep their flat build before power and
  so have no engine clause (89 kinds have it).
- **Mod.**  The builder's config carries `masked`; the observation then reports a builder kind's `site_ok` and `pole_need` from its cell
  (`S.cell_ok`, `S.cell_need`), with no fall-back to the flat site.  The cell's bill is not a clause: a BUILD short of it is the flat
  build, as before (36-71 a game).  `skill.busy_seconds` reads at least one tick while `S.job` is set (below).
- **Real backend.**  `RawObs.pending_job`: the last BUILD the game accepted while the builder is busy, `PENDING_HOUSEKEEPING` for a job
  no BUILD started, `PENDING_NONE` when it is free (with the release, from the end of the job's walk back on).
- **Strategist.**  Claims the cells' bills under the pair too (`real_jobs`); before, `builder_jobs` turned that off.

**The end of a job.**  The plan's time runs out on the tick of the job's last step, and the job ends at the daemon's next period
(30 ticks).  An observation in between read the builder free while the mod still refused a cell's BUILD (`S.job` set): one refusal in
the first evaluation (`logi_bj_old`, seed 800, 2.73 h).  Under `masked` the builder now reads busy for at least one tick while a job is
set.  Game test: an assembler job stepped one tick at a time across its end (it fails without the floor).  The untouched paths
(default game, `--real-builder` with the R1 kinds, slice 1) replay the merge of `master` (`9f21dab`) field for field, 300 decisions each.

**Measured (2026-12-11; `runs/logi_cal/logi_bj2_old_s{100..800}.*` and, with every input chest filled (below), `logi_bj3_old_s*`;
`--logistics inserters --job-materials --real-builder --builder-kinds --builder-release --bill-mine --builder-jobs`, with the daemon
settings of issue 62 `--hand-window 5 --fair-share` (their PR comes separately), the old map set).**

| | `logi_fs` (R1 kinds) | `logi_bk2_old` (slice 1) | `logi_bj2_old` (step 1) | `logi_bj3_old` (step 1, every input chest) |
|---|---|---|---|---|
| launches | 8/8 | 8/8 | 8/8 | 8/8 |
| game hours, median (range) | 4.28 (4.23-5.02) | 7.38 (7.02-9.15) | 6.02 (4.96-7.74) | 5.17 (4.92-5.55) |
| all 48 techs at, median | 3.69 h | 6.42 h | 5.18 h | 4.42 h |
| BUILD decisions per game | 836 | 2140 | 770 | 734 |
| refused by the game (`builder_busy`), per game | 26 | 1314 | 0 | 0 |
| actions outside the mask | 0 | 0 | 0 | 0 |
| WAIT_LONG / CRAFT per game | 2.10 / 0.73 h | 3.74 / 1.88 h | 2.85 / 1.74 h | 1.79 / 1.63 h |
| jobs / flat BUILDs per game | 17-26 / 18-27 | 312-350 / 47-94 | 287-345 / 48-82 | 290-320 / 52-80 |
| builder busy | 0.5-1.2 % | 17-24 % | 18-29 % | 21-28 % |
| circuit / gear / cable machine at its rate (probe, clean minutes) | 1.00 / 1.00 / 1.00 (flat) | | 0.22 / 0.43 / 0.86 (cells) | 1.00 / 1.00 / 1.00 (cells) |

Seeds 100-700 of `logi_bj2_old` replay the first evaluation exactly; seed 800 parts from it at the old refusal (5.80 h against 5.51 h).

**The cells' rate (the probe).**  `play.py --probe-cells KINDS` (executor `cfg.probe_cells`, `macro_logistics.lua` `logistics.probe`) samples
every machine of those kinds at the start of each daemon run, before anything is served, and writes one line per machine and game minute
to `<trace>.probe.jsonl`: the crafts (`products_finished`) against the full rate, the machine's and its inserters' statuses (input: dropping
into the machine; output: picking from it), what its input chests hold of each ingredient, the free stock, the fair-share ask and
entitlement, and its product's stock against the cap.  Read-only: the traces of the probed games match `logi_bj2_old` field for field.
Counted in the clean minutes (after 1 h, the product under 0.8 of its cap, every input free in the stock for 4 crafts, no low power), the
flat assemblers ran at 1.00 and the cells at 0.22 (electronic circuit), 0.43 (gears), 0.86 (cable), 1.00 (red packs), with the input
chest full and the input inserters waiting for source items 83 % of the time.  The cause: `attach` (`macro_builder.lua`) kept only the
last input chest of a cell in `c.in_inv`, and the daemon filled that one; a cell that carries its machine's full rate has an input chest
per input inserter (6 for a circuit, 3 for gears, 2 for cable), so one basic inserter, about 0.83 items a second, fed the machine:
0.83 / 4 items a circuit = 0.21, / 2 a gear = 0.42, / 1 a cable = 0.83.  Furnace, steel-furnace and lab cells have one input chest and
were not touched; neither is `master`, whose real builder lays out stone-furnace cells only.

The fix: `attach` keeps every input chest (`c.ins`), and `serve_cell` spreads the same buffer (4 x `cyc` crafts) over them (`fair_feed`
too, once the fair shares of issue 62 are in),
each chest topped up to its part, the emptiest first.  A cell with one chest is served as before (the default game and the plain real
builder replay `fb7bd7c` field for field).  Game test: a stocked circuit cell under its cap crafts at 0.8 of its rate or more, and the
probe sees every input chest (without the fix: 1 of 6).  With it the fast cells run at 1.00 in the clean minutes (probe of
`logi_bj3_old`), and the games launch in 5.17 h median.

What is left over `logi_fs` (0.9 h) starts early: the first green-pack assembler stands at 0.51-1.13 h against 0.42 h on every
`logi_fs` map.  In six of the eight games the strategist's first electric iron drill (0.24 h) lifts the iron supply over the rate at
which it hand-mines, and it then spends the scarce iron on hand-crafted green packs before it builds (slice 2 session, `docs/SIM.md` 16.2
on `local/default-calibration`); seeds 500 and 600 do not, and they are the two early ones.  Hand-crafting takes 1.63 h a game against
0.73 h: green packs 0.21 h, and the larger builds the cells ask for (wooden chests +0.16 h, assemblers +0.18 h, steel furnaces +0.16 h).
Against the simulator under the same rules (slice 2, 4.62 h) every phase agrees within 0.1 h but steel to oil (+0.33 h) and silo to launch
(+0.23 h); the simulator needs no cell rate.  The window's flow is no rate measure for slow recipes (a 20 s window holds less than one
craft of a science pack in an assembler 1: those read 0 or 0.33); the working share of a trace is none either (a cell at its cap is not
fed and reads `no_ingredients`).

