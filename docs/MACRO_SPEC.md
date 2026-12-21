# Macro-MDP specification (strategist level)

This is the contract between the three implementations of the strategist-level MDP:

| piece | file | role |
|---|---|---|
| `MacroSpec`, `MacroCodec`, `RawObs` | `factorio_rl/spec.py` | vocabularies, tables, masks, observation encoding, rewards, hand-craft planner (**single source of truth**) |
| `FactorySim` | `factorio_rl/sim/factory_sim.py` | fast vectorised *surrogate* dynamics (torch) |
| bridge mod + `RealBackend` | `mod/factorio_rl_bridge/`, `factorio_rl/envs/real_backend.py` | the *real game* as a backend |

Both backends implement `MacroBackend` (`factorio_rl/envs/macro_vec.py`): `reset(env_ids)`,
`raw() -> RawObs`, `step(actions)`.  `MacroVecEnv` wraps either one and does all encoding,
masking, reward and episode bookkeeping, so the agent cannot tell the backends apart except
through the dynamics.  **The real game is the ground truth**; the simulator approximates it.

All numbers below come from the installed game's prototypes (`GameData`), never from memory.
Build `MacroSpec()` and read its tables (`python -c "from factorio_rl.spec import MacroSpec; print(MacroSpec().summary())"`).
For Factorio 2.1.25 base: 61 items, 116 kinds, 36 hand recipes, 47 technologies, 203 actions.
The observation is 1013 floats: `MacroCodec.encode` (810) plus the action mask (203).

## 1. The abstraction

* **Goal**: launch a rocket (`on_rocket_launched` in a freeplay game = the base game's victory
  condition, see `data/core/lualib/silo-script.lua`).
* **Stockpile**: the factory has one logical inventory holding every item and fluid of the
  vocabulary (`spec.items`).
* **Virtual logistics**: items and fluids move between the stockpile and machines without
  belts, pipes or inserters.  This is the *only* rule of the game that is abstracted away.
  Everything else is real: entities are really placed and cost real items, recipes take
  their real time and ingredients, burner machines need real fuel, electric machines need a
  real, connected and sufficiently supplied electric network, ore patches deplete, research
  needs real science packs in real labs, the rocket needs its 100 real rocket parts.
* **Machines**: every placed machine belongs to exactly one *kind* (`spec.kinds`): a machine
  type dedicated to one recipe (crafters, silo) or one resource (drills, pumpjack), or a
  utility role (offshore pump, boiler, steam engine, lab).  A machine never changes kind.
* **No combat by default**: maps are generated without enemies.  `MacroSpec(defence=True)` is
  the same MDP with enemies in it (section 8).

## 2. Actions

`spec.decode_action(a)` gives `(verb, argument)`.  The **precondition** of every action is
exactly `MacroCodec.action_mask(raw)`; backends may assume they only ever receive valid
actions.  After applying the action the game advances by the action's **duration**.

| action | effect at the moment of the action | duration (ticks) |
|---|---|---|
| `wait`, `wait_long` | nothing | 600, 3600 |
| `mine(target)` | `spec.mine_yield[target]` units of the target (iron-ore, copper-ore, coal, stone: 5; wood: 36) are added to the stockpile, the resource is depleted by the same amount, `produced[target]` grows | 600 |
| `craft(recipe)` | one hand craft is queued exactly like the game's crafting queue: the ingredients leave the stockpile now, missing intermediates are crafted first (`MacroCodec.craft_execute`), the product arrives when the queue reaches it | 30 |
| `build(kind)` | consumes 1 machine item, plus 1 chest for mining drills (first available of `CHEST_PRIORITY`), plus `pole_need[kind]` electric poles (the first type of `POLE_PRIORITY` of which enough are in stock); `machines[kind] += 1` | 120 |
| `research(tech)` | the technology becomes the current research (with `MacroSpec(research_switch=True)` it may replace a running one, section 9) | 30 |
| `launch` | launches the finished rocket; `launched` becomes true | sim: 60; real: until the rocket has left (`on_rocket_launched`), at most 3600 |

Game time is `t = ticks since episode start / 60`.

## 3. Dynamics while time passes

1. **Crafter kinds** run `kind_rate[k]` cycles per machine per second at full speed; a cycle
   consumes `kind_in[k]` and produces `kind_out[k]`.  They are limited by
   (a) ingredients available in the stockpile - shared fairly between competing consumers,
   (b) **output room**: a product only moves to the stockpile while `stock < cap`
       (`MacroCodec.caps(machines)`: `max(cap_base, 120 s x full-speed consumption)`; `cap_base` is 10 000 for a fluid, 1 000 for a
       raw material, 50 for a placeable item, 200 for another solid, and 200 for the electric poles (`CAP_POLE`, since 2026-12-04:
       one build can take a pole line of up to 168 poles to a further oil field, `docs/PPO.md` section 13)); above the cap
       it stays inside the machine, which stalls exactly like a machine with a blocked output.
       A recipe with several products stalls when *any* product is blocked (oil refineries!),
   (c) electricity satisfaction (electric machines), (d) fuel (burner machines).
2. **Mining drills** produce their resource at `kind_rate` while the patch has ore, under the
   same cap / power / fuel limits.  Pumpjacks produce `10 x yield` crude oil per cycle.
3. **Water**: each offshore pump delivers 1200 water/s to the stockpile, up to the cap.
4. **Electricity**: generation capacity is `min(boilers x 1.8 MW, steam engines x 0.9 MW)`
   and needs at least one offshore pump and fuel.  Boilers burn fuel worth exactly the
   electric energy generated.  Demand is the draw of working electric machines plus idle
   drain.  If demand exceeds capacity every electric machine slows down proportionally
   (`power_sat = capacity / demand`).
5. **Fuel**: burner drills, stone/steel furnaces and boilers are fed the first fuel of
   `FUEL_PRIORITY` (coal, solid-fuel, wood) that the stockpile holds.
6. **Research**: labs consume the science packs of the current research,
   `labs x lab_speed x (1 + researched laboratory-speed bonuses) / unit_time` units per second
   at full power, limited by the packs in stock.  When the unit count is reached the
   technology is done and there is no current research.  A running research cannot be
   interrupted (except in the research-switching variant, section 9).  **Trigger technologies**
   (`tech_trigger_item >= 0`) complete by themselves once their prerequisites are done and
   `produced[item] >= count` (e.g. steam-power: 50 iron plates; oil-processing: any crude oil).
7. **Rocket**: the silo turns rocket-part ingredients into `rocket_parts`; at
   `spec.rocket_parts_required` (100) the rocket is ready and the silo stops.
8. **Hand-crafting queue**: FIFO, one craft at a time at crafting speed 1.

## 4. `RawObs` fields

| field | meaning | real game source |
|---|---|---|
| `t` | game seconds since episode start | `game.tick` |
| `stock[I]` | stockpile | character inventory + fluid table |
| `produced[I]`, `consumed[I]` | cumulative production / consumption | `force.get_item_production_statistics` / `get_fluid_production_statistics` (plus anything the game does not count itself, e.g. hand-mined resources if needed) |
| `machines[K]` | machines per kind | executor registry |
| `working[K]` | of those, how many are in status *working* right now (sim: fractional utilisation) | `entity.status` |
| `tech_done[T]`, `research_cur`, `research_frac` | technology state | `force.technologies`, `force.current_research`, `force.research_progress` |
| `tech_progress[T]` | share of each unfinished technology already researched: `research_frac` for the current research, the progress an interrupted one was left with (section 9), else 0 (finished or never started); filled by both backends in every variant | `force.research_progress` (current), `LuaTechnology.saved_progress` (others) |
| `queue_len`, `queue_time` | pending non-intermediate hand crafts; seconds of crafting left | `character.crafting_queue` |
| `power_cap`, `power_demand`, `power_sat` | W, W, 0..1 | electric network statistics of the factory network |
| `ore[5]` | ore left in the ground per `RESOURCES`, whether a drill can reach it or not; crude-oil: sum of well yields (1.0 = 100 %) | resource entities known to the executor |
| `spots_free[5]` | free drill slots (shared by burner and electric drills) / wells without a pumpjack | placement planner |
| `mine_ok[5]` | per `MINE_TARGETS`: something is left to mine by hand | planner |
| `site_ok[K]` | a valid position exists for the next machine of this kind | planner |
| `pole_need[K]` | electric poles the next placement of this kind will consume (0 for non-electric kinds) | planner |
| `rocket_parts`, `rocket_ready`, `launched` | silo progress / rocket waiting / victory | silo entity, `on_rocket_launched` |
| `idle_cause`, `flow_eta`, `site_dist`, `ore_dist`, `water_dist`, `base_extent`, `skill_record`, `builder_busy`, `link_tiles`, `entities_per_pack` | measured features of the logistics variants (section 10); (`skill_record` is `[K, 5]`); both backends carry them in every variant, all zero ("not measured") in wave 1 | none yet (slice E) |

## 5. Episodes

Start: stockpile = `START_ITEMS` (freeplay's `created_items` without the combat gear), no
technology, nothing built.  An episode terminates when `launched`; `MacroVecEnv` truncates it
after `EnvConfig.max_game_seconds` / `max_steps`.
`EnvConfig.time_limit_terminal` and `EnvConfig.step_limit_terminal` make the respective limit a
real end instead (terminated: no value is bootstrapped after it).  The second also appends the
share of the decision budget used, decisions so far / `max_steps`, as the last observation
feature (after the mask bits), so a policy trained with it needs the option and the
`max_steps` of its training wherever it is played (`play.py --step-limit-terminal`).  Both
were tested against the drift of `docs/PPO.md` section 12 and are not part of the recipe.

## 6. Ore, drill slots and what the simulator randomises

A patch does not hand its ore to whoever mines it: a drill mines the ore under its own
*slot*, and a resource offers a finite number of slots (burner and electric drills share them).

* **Real game** (`docs/EXECUTOR.md`): slots lie on the planner's block grid; an electric drill
  (5x5 mining area) reaches its whole slot, a burner drill (2x2) a third of it - the executor
  gathers the rest of the slot's ore under an exhausted burner drill, moves a drill whose slot
  is empty to the next free slot (an electric one only to a slot the pole network already
  supplies) and hands it back to the stockpile when there is none, so `machines[kind]` can
  decrease.  The ore survey covers 384 tiles around the spawn and widens (640, 1024) while a
  resource offers too little.
* **Simulator** (`docs/SIM.md`): per episode it samples, for every solid resource, the number of
  slots and the ore per slot; a drill takes a slot and adds `slot_ore` (electric) or
  `burner_share x slot_ore` (burner) to the *reach* of its kind; a kind mines only its own
  reach and stands idle when that is used up, even while `ore[r]` (everything left in the
  ground, stranded ore included) is large.  This is deliberately stricter than the executor:
  drills do not move on by themselves.
* The simulator also samples the number of oil wells and their yield, the wood within reach,
  and the pole-line length to each resource.  In the simulator `pole_need` is 1 for every
  electric kind built in the district and, for electric drills / pumpjacks, the pole-line
  length of that resource for the first one and 1 afterwards.  In the game the planner's
  lattice makes most district builds cost 0 or 1 pole, the first lab up to 3 and the first
  pumpjack 40-75; steam engines never *require* poles but are wired up from the stockpile as
  soon as it holds the poles (a few, once).
* `produced` contains what the game's production statistics do not count for a character
  without a player: hand-crafted products, hand-mined items and the offshore pump's water are
  added by the executor, which also completes trigger technologies for hand crafts.

The ranges of the randomisation are measured on real maps (`scripts/slot_survey.py`,
`scripts/map_survey.py`, `docs/MAP_SURVEY.md`).

## 7. Known, accepted simulator-vs-game differences

* The simulator is a fluid-flow model (fractional crafts, shared stockpile, sub-stepped);
  the game crafts whole items in individual machines with small internal buffers.
* Reach is pooled per miner kind in the simulator (a new drill "revives" its kind, every slot
  holds the same amount); in the game slots differ (2k-40k ore) and drills move on.
* Oil-well yield decays slowly in the game; the simulator follows the game's measured law since issue 60 (`SimConfig.oil_depletion`,
  on by default; docs/SIM.md section 6), but gives every well of a map the episode's mean starting yield.
* The wells of a real map lie in one to four fields, each with a pole line of its own (6 - 84
  poles to the first, up to 168 to a later one); the simulator's default is one field, and
  `SimConfig.oil_fields` models several (`docs/PPO.md` section 13).  The executor knows only the
  wells of the first search ring that holds `min_wells` of them (8 by default; `--min-wells`; it was 3 until `min_wells` 8 became the default), and of those only
  the wells a line of the executor's pole lattice can reach from the spawn (issue 36: wells across water that the pole lattice cannot cross are not counted in `spots_free` or `ore`).
* Steam engines count as soon as they are built in the simulator; in the game they need a
  supplied tile (see section 6).
* The simulator delivers hand-crafted products at the end of the queue entry; the game also
  returns surplus intermediates then, but counts intermediate crafts in its statistics.

## 8. The defence extension: `MacroSpec(defence=True)`

The peaceful spec is unchanged by it (fingerprint `55897a13be6c`); the defence spec is a
superset with its own fingerprint (`b6eec2a0d3cf`): 69 items, 134 kinds, 61 technologies, 243
actions, observation 952 + mask 243.  Policies are not interchangeable between the two.

* **Items**: `firearm-magazine`, `piercing-rounds-magazine`, `repair-pack`, `gun-turret`,
  `flamethrower-turret`, `stone-wall`, `grenade`, `military-science-pack` (the last three are
  ingredients of the military science chain; walls cannot be placed).
* **Technologies**: `gun-turret`, `military`, `military-2`, `repair-pack`, `stone-wall`,
  `military-science-pack`, `physical-projectile-damage-1..3`, `weapon-shooting-speed-1..3`,
  `flamethrower`, `refined-flammables-1`.  The damage and speed upgrades act on the turrets as
  in the game (`tech_bullet_damage`, `tech_gun_turret_damage`, `tech_bullet_speed`,
  `tech_flame_turret_damage`).
* **Kinds**: assembling-machine kinds for the new recipes, and two kinds with role `turret`:
  `gun-turret` and `flamethrower-turret`.  `BUILD(gun-turret)` names no place, like every
  BUILD: the executor decides where the turret protects most (docs/EXECUTOR.md §11.5).
* **Dynamics**.  Machines emit pollution; nests absorb it, evolve and send attack groups;
  buildings are damaged and destroyed.  A destroyed machine leaves `machines[kind]`, its slot
  is free again, what it held is lost.  Turrets fire while they have ammunition: the executor
  keeps ten magazines of the best type in stock (`AMMO_PRIORITY`: piercing rounds, then
  firearm magazines) in every gun turret and a turret fluid (`TURRET_FLUID_PRIORITY`: light,
  heavy, crude oil) in every flamethrower turret; magazines inside a turret are not part of
  `stock`.  While `REPAIR_ITEM` (repair packs) is in stock, damaged buildings are repaired.
  The agent's character - the stockpile and the hands - cannot be hurt.  A BUILD whose site
  enemies stand on goes to another site; if there is none, nothing happens (the one case in
  which a mask-valid action is not carried out).
* **`RawObs`**: `evolution` (the enemy force's evolution factor, 0..1), `kills` (enemy units
  killed so far), `losses` (machines lost so far; a drill and its chest count once, poles do
  not count).  The codec adds four threat features to the observation: evolution, kill and
  loss rates, and the total losses.
* **Reward**: `machine_lost` (0.1) per machine lost.  Optional `decision` cost per decision
  (default 0; see docs/PPO.md) and, in any variant, `action_cost` per active decision - every
  action but WAIT and WAIT_LONG (default 0; `MacroCodec.action_cost`, added by `MacroVecEnv`,
  which knows the actions; part of the recipe of docs/PPO.md section 12 at 0.002).  Evaluation
  envs leave both out so that returns stay comparable.  `action_cost_final` with
  `action_cost_ramp_start` / `action_cost_ramp_end` moves the cost linearly to another value
  between two fractions of the training (`MacroCodec.set_progress`, called by the trainer;
  tested, not part of the recipe).
* **Real game**: `RealConfig(enemies=True)` - the map generator's default enemy bases,
  pollution, evolution and expansion on.  **Simulator**: `SimConfig.enemies` (default on for
  the defence spec; docs/SIM.md §12).

Differences found during calibration are recorded in `docs/SIM.md` (section 7 and 12) and
`docs/EXECUTOR.md` (sections 6, 7 and 11).

## 9. The research-switching variant: `MacroSpec(research_switch=True)`

Opt-in, combinable with `defence`.  The default (`False`) is the MDP of sections 1-8, unchanged
in fingerprint, mask, observation, reward and backend behaviour.  Vocabularies and actions are
the same; what differs:

* **RESEARCH** is valid iff a lab stands, the technology is available (not done, prerequisites
  done) and it is not the current research - also while another research runs (default: only
  while none runs).  It replaces the current research, as the game's research screen allows at
  any time: the interrupted technology keeps its progress and continues from it when it is
  chosen again.  Science packs already inside labs stay there.
* **`RawObs.tech_progress`** (section 4) carries where every technology was left.  It lies in
  [0, 1]: the real game reports six decimals, so a research within 5e-7 of completion reads 1.0
  while `tech_done` is still false.
* **Observation**: `MacroCodec.encode` appends `tech_progress` (T features) after everything
  else, so its first features are the default encoding.  Peaceful: 857 + mask 203; with
  `defence`: 1013 + mask 243.
* **Reward and statistics**: the progress measure behind `research_units`, `research_value`
  and the research reward is the sum over *all* technologies of weight x (1 if done, else
  `tech_progress`) instead of "finished technologies + the current one's progress".  A switch
  leaves it unchanged, and progress on a technology that is left and resumed is paid once.
* **Fingerprint**: the hashed blob also contains the flag, so the variant has its own
  (`bd71220efd8c` peaceful, `e87ffc8938e4` with defence) and checkpoints of the two variants
  cannot be mixed up.  `to_json()` passes `research_switch` to the bridge mod; `summary()`
  shows `+research-switch`.
* **Backend and codec of one spec**: both variants have the same tensor shapes, so
  `MacroVecEnv` raises `ValueError` when `backend.spec` and `codec.spec` have different
  fingerprints, and `FactorySim` raises for a codec of another spec.
* How the backends switch: `docs/SIM.md` (sections 1, 2) and `docs/EXECUTOR.md` (section 4a).
  The scripted strategist does not know the variant (`docs/SIM.md` section 10).

## 10. The logistics variant: `MacroSpec(logistics="inserters")`

Opt-in, combinable with `defence` and `research_switch`.  The default (`None`) is the MDP of
sections 1-9, unchanged in fingerprint, vocabulary, mask, observation, reward and backend
behaviour.  This is **wave 1 of `docs/LEARNED_LOGISTICS.md`: the variant's plumbing, not its
dynamics.**  What the variant is for - items that move between machines only by inserters,
belts, pipes or robots that the agent placed itself - does not exist yet in either backend.

**Everything that is still virtual stays virtual.**  In a game played under `--logistics` in
wave 1, *all* item and fluid movement is still done by the executor's daemon
(`macro_logistics.lua`), a BUILD places a machine from the stockpile (it takes a flat 120 ticks,
`DUR_BUILD`, unless the spec has `builder_jobs`, which makes it a job of the builder: it returns after
the issue time, 30 ticks, and the job runs on, section 10.1), exhausted drills still move for free
(unless the spec has `remove`), trees and rocks are still cleared for free, and the character is
still the indestructible, never-walking stockpile.  Of the measured features of this section, seven are
filled by the real backend when `RealConfig.measure_logistics` is on (`scripts/play.py` turns it on with
`--logistics`: `idle_cause`, `flow_eta`, `site_dist`, `ore_dist`, `water_dist`, `base_extent`,
`entities_per_pack`), two (`skill_record`, `builder_busy`) by the real backend under any logistics spec
and by the simulator under `builder_jobs`, and `link_tiles` by neither; everywhere else they read zero.  A
simulator game, and a real game without `measure_logistics`, therefore carries no information in them
beyond the default's.  Such a game is a launch under virtual logistics and must be reported as
one (CLAUDE.md); the flag changes the vocabulary, the observation and the reward bonuses, not
what is simulated.

* **Stages.**  `LOGISTICS_STAGES` = inserters, belts, robots, each including the earlier ones.
  **`"inserters"` and, since slice N, `"belts"` can be selected** (`LOGISTICS_SELECTABLE`; the CLIs
  take their choices from it): the constructor refuses `"robots"` with "not available yet", because its wave has not
  landed.  Its vocabulary code stays and is covered by tests through the private
  `MacroSpec(..., _unlanded=True)`.  `"belts"` brought its `CONNECT` actions with it (section 10.5), so its fingerprint
  is not the one the stage had while it was unlanded.  The vocabulary adds only what the rocket's closure does not
  reach, as a short list of item *names* (`LOGISTICS_ITEMS`, the way `DEFENCE_ITEMS` is);
  everything else comes from `GameData`: recipes, ingredients, assembler kinds, hand recipes,
  and the technologies, which are *derived* - those of the game's data that unlock a stage's
  items (any already in the default list add nothing; prerequisites follow from the closure).
  Construction raises `ValueError` when a listed item cannot be made in the installed game.

  | `logistics` | adds items (and what they pull in) | adds technologies | items | kinds | techs | hand | actions | obs |
  |---|---|---|---|---|---|---|---|---|
  | `None` | - | - | 61 | 116 | 47 | 36 | 203 | 810 |
  | `"inserters"` | burner-, long-handed, fast inserter | `fast-inserter` | 64 | 122 | 48 | 39 | 213 | 2141 |
  | `"belts"` | + underground belt, splitter, pipe-to-ground (selectable since slice N; 46 `CONNECT` actions, section 10.5) | none new | 67 | 128 | 48 | 42 | 268 | 2237 |
  | `"robots"` | (not selectable) + roboport, construction and logistic robot, five chests (and `steel-chest`, an ingredient); 47 `CONNECT` actions | `construction-robotics`, `logistic-robotics`, `logistic-system` | 76 | 146 | 51 | 51 | 299 | 2534 |

  The inserter, belt, pipe, chests, small pole, robot frame and `robotics` are in the default
  vocabulary already, with assembler kinds on assembling machines 1 and 2 (checked by
  constructing `MacroSpec()`: 61 items, 116 kinds, 47 technologies, 203 actions).  The new items
  get assembler kinds and hand recipes the same way, so every entity the agent places can be
  its own product (the rule of the variants, section 6 of the design document).  **The new
  assembler kinds make items that nothing places or consumes yet**: nothing in wave 1 can place
  an inserter of the new kinds, a belt, a pipe or a robot, and the robot items have no BUILD
  kind.  With `defence` the numbers add (`"inserters"` + defence: 72 / 140 / 62 / 253, obs 2471).
* **Actions.**  No new verb: the action set is WAIT, WAIT_LONG, MINE, CRAFT, BUILD, RESEARCH,
  LAUNCH over the larger vocabulary.  `REMOVE(kind)` and `CONNECT(item)` of design document
  section 3.4 are **not** in this commit: `CONNECT` is wave 2 (`docs/LEARNED_LOGISTICS.md`); `REMOVE` and
  the bill-of-materials clause of the BUILD mask are assigned by the project manager to a follow-up
  change of slice F's files that goes with the executor slice (slice E), recorded in `docs/LEDGER.md`.  **Without
  the settings of section 10.1 the masks are the default rules**: BUILD does not ask for a bill of connection items, and a busy
  builder masks nothing.  Slice N added `REMOVE`, `CONNECT`, the bill clause and the builder-busy clause as opt-in settings
  (sections 10.1 to 10.7).
* **Reward.**  The reward function is the default's, but the vocabulary is larger, so the
  variant's new items, recipe groups and technologies earn the `first_item` (0.2),
  `first_recipe_built` (0.3) and `tech` (1.0) bonuses.  For `"inserters"`: 3 items, 3 recipe
  groups (an assembler built on the recipe) and 1 technology, at most 2.5 per game.  The
  research term is `research_total x tech_value / total_research_value`, so every added
  technology raises `total_research_value` and scales the research term of every default
  technology down: 466 637.53 (default) -> 466 750.19 (`"inserters"`, +0.02 %) -> 558 828.25
  (`"robots"`, +19.8 %).  **Returns under `--logistics` are not comparable with default
  returns.**  Because the new kinds make items that nothing places or consumes yet, their only
  effect today is these bonuses.  No reward exclusion for the new items is added.
* **New `RawObs` fields** (`LOGISTICS_FIELDS`; shapes with `K` kinds, `I` items; **zero =
  "not measured"**: the default spec, the simulator (but for the two job fields under `builder_jobs`) and the
  real backend without `measure_logistics` read zero, see the paragraph above; none is read by a
  mask, a reward or the default observation):

  | field | meaning | real game source (when slice E reports it) | simulator |
  |---|---|---|---|
  | `idle_cause[K, 4]` | share of the kind's machines idle for each of `IDLE_CAUSES` = no ingredients, output full, no power, no fuel | `LuaEntity.status` per machine | zero until the wave 2 overlay |
  | `flow_eta[I]` | measured flow of the item / what the machine counts could make | production statistics against the flow model | zero |
  | `site_dist[K]` | tiles from the centre of the factory to the nearest free window for the kind | planner survey | zero |
  | `ore_dist[5]`, `water_dist`, `base_extent[2]` | tiles to the nearest ore of each `RESOURCES` entry and to water; bounding box (x, y) of the factory | planner survey, entity registry | zero |
  | `skill_record[K, 5]` | per kind over its last jobs (`SKILL_RECORD`): success share, mean placements, mean items spent, mean ticks, **job count** (so a success share of 0 differs from "no jobs yet") | job log | zero |
  | `builder_busy` | seconds until the builder (the character) is free | job runner | zero |
  | `link_tiles`, `entities_per_pack` | belt and pipe tiles per machine; entities placed per science pack so far | registry | zero |

  The feature "item stocks in depots" of design section 3.4 is stage 2 and has no field yet.
  Zero is also a legitimate measurement of some of these (no machine idle); the field says
  "not measured" only while no backend reports it - which is the whole of wave 1.
* **Observation.**  `MacroCodec.encode` appends `logistics_dim` features after everything else
  (after the threat block with `defence` and `tech_progress` with `research_switch`), so the
  first features keep the layout of the other variants.  Layout: idle shares by cause (4K,
  clamped to 0..1) | flow eta (I, clamped to 0..2) | free-window distance (K) | ore distances (5)
  | water distance | base extent (2) | skill record (5K; the success share clamped to 0..1) |
  builder busy, link tiles, entities per pack.  Distances and counts enter as `log1p(x) / c`.
  `logistics_dim` = 1295 for `"inserters"` (obs 2141); 0 for the default.
* **Fingerprint and layout version.**  The hashed blob also contains `"logistics":
  "<stage>/<LOGISTICS_LAYOUT>"` - only when the flag is set, so a spec without it hashes exactly
  as before: `55897a13be6c` peaceful, `b6eec2a0d3cf` defence, `bd71220efd8c` research switching,
  `e87ffc8938e4` both, all unchanged.  `LOGISTICS_LAYOUT` (now 1) **must be bumped whenever the
  field set, an entry of `IDLE_CAUSES` / `SKILL_RECORD`, or the encoding of a feature changes**,
  also when the feature count stays the same: a checkpoint trained on the old meaning would load
  silently otherwise.  `tests/test_spec.py` pins the version together with the field lists.
  `"inserters"` alone: `cf2b31eaa26b`; with defence `5603e85e514b`; with research switching
  `9b1b2196068d`; with both `41ddec34a675`.  `to_json()` passes the stage name as `logistics`
  to the bridge mod (`null` by default); `summary()` shows `+logistics-inserters`.
* **Guards.**  `MacroVecEnv` and `FactorySim` refuse a backend or codec built from a spec with
  another fingerprint (the guards of section 9, unchanged: they compare fingerprints, so they
  know the new flag without a line of change).  A checkpoint of one variant cannot load under
  another (the policy checks the fingerprint).
* **Backends.**  `FactorySim.raw()` returns the fields as zeros (the skill-outcome overlay of
  `docs/LEARNED_LOGISTICS.md` section 5 is fitted from job logs in wave 2; wave 1 adds no
  dynamics), except `skill_record` and `builder_busy`, which are its own under `builder_jobs`.  `RealBackend.raw()` takes any key named like a field from `self._obs[i]`; slice E
  fills those keys from its own job and counter parsing.  **Of them `RealBackend._builder_fields` produces `builder_busy` and `skill_record` under any logistics spec (executor step R1), and `_measured_features` the seven others when `RealConfig.measure_logistics` is on; `link_tiles` reads zero in the real backend.**  A value of the
  wrong size raises `BridgeError` naming the field and both sizes.  If the observation string
  itself must grow, `_SCALARS` / `_parse` need an owner-assigned change, since slice F owns them;
  they are unchanged here (vector fields such as `[K, 5]` cannot go into `_SCALARS` anyway).  A
  game test (`test_the_logistics_variant_plays_in_the_real_game_with_unmeasured_features`) pins
  that the fields are zeros there and that the mod accepts the variant's vocabulary.
* **CLI.**  `--logistics {inserters,belts}` in `scripts/play.py` and `scripts/eval_real.py`,
  `--logistics {none,inserters,belts}` in `train_macro` (`none` is the default MDP: it does NOT turn a resumed logistics run into a default one, the
  checkpoint's fingerprint differs and the load is refused; the choices are `LOGISTICS_SELECTABLE`, so `belts` appeared with slice N: the simulator
  charges and completes a `CONNECT` only with `builder_jobs`, and the real backend reports no route, so no `CONNECT` is ever legal in the real game).  The job settings of section 10.1 are options of `train_macro` (`--builder-jobs`, `--remove`, `--bill`, `--cliffs`, `--caps-off`, `--duration-table`; `docs/PPO.md` section 5) and, for `--backend sim`, of `scripts/play.py` (issue 46: the trace header then records `spec_flags` and, with `builder_jobs`, the simulator's `job_meta`); `play.py --backend real` refuses them, and so `eval_real.py` has none, until the real backend runs them (the list below).
  The scripted strategist plays the variant (it ignores the new items and features).  `trace.spec_variants` knows every selectable variant (192, with the
  mask-only flags and the timing of section 11), `trace.spec_for_trace` rebuilds a spec with job settings from the header's `spec_flags` (section 10.8), and
  `scripts/audit_trace.py` goes through it.

**Design choices of this slice**, with the rulings recorded:

1. *No `REMOVE` or `CONNECT`, and no mask clauses, in this slice* (accepted; they came later as the opt-in settings of section 10.1: `REMOVE`,
   the bill-of-materials mask and `CONNECT` with `"belts"`).
2. *Only `"inserters"` was selectable in this slice* (ruling of the project manager, then): `"belts"` became selectable with slice N (10.5); `"robots"`
   is not.
3. *Field set and normalisation* are this slice's reading of design section 3.4.
4. *`fast-inserter` is researchable in stage 1* (accepted).
5. *`_SCALARS` and `_parse` are left alone* (accepted): the executor sends none of the fields.
6. *The technologies of a stage are derived from the game's data* (no hand-written list).

### 10.1 The job settings of slice N (docs/SCRIPTED_EXECUTOR.md section 8)

Slice N adds five opt-in keywords of `MacroSpec` and gives the stage `"belts"` its `CONNECT` actions.  They are the spec side of
the scripted executor: the semantics the simulator (slice M) and the real backend (slice E3 onwards) are written against.  **All
are off by default, and a spec without them is the MDP of sections 1 to 10 bit for bit.**  Each enters the fingerprint only when
set, under its own key `"<name>": "v<version>"` (`JOB_SETTINGS`; `"belts"` as `"+connect/<CONNECT_LAYOUT>"` after the stage in the
`"logistics"` key), so BUMP THE VERSION when the meaning of a setting changes (a mask clause, an encoding, a duration, the bill table), also
when no shape changes.  `tests/test_spec.py` pins the versions, the fingerprints and the sizes.

| setting | keyword | fingerprint | what it changes | observation |
|---|---|---|---|---|
| REMOVE (10.2) | `remove=True` (needs `builder_jobs`) | `remove: v1` | adds `REMOVE(kind)` actions | none |
| bill of materials (10.3) | `bill=True` (needs `builder_jobs`) | `bill: v4` | BUILD is legal only when the bill of the cell, less the waiver of 10.3 (a part that cannot be obtained yet; the bootstrap parts of a plate furnace, only while no standing cell makes the plate it lacks; any container fills the chest role), is in stock or hand-craftable | none |
| builder busy (10.4) | `builder_jobs=True` | `builder_jobs: v1` | BUILD, REMOVE and CONNECT return at issue (30 ticks); while the builder is busy BUILD, REMOVE, CONNECT and MINE are masked | + `jobs_dim` (K + K or 0 + C or 0 + 3) |
| belts and CONNECT (10.5) | `logistics="belts"` | `logistics: belts/1+connect/1` | adds `CONNECT(target)` actions and the belt vocabulary | none (the logistics block is the stage's) |
| cliffs (10.6) | `cliffs=True` | `cliffs: v1` | adds the cliff capsule and what it needs | none |
| caps off (10.7) | `caps_off=True` | `caps_off: v1` | `MacroCodec.caps` returns no cap | none |

**The rule of combination (slice O, part 1).**  `MacroSpec(remove=True)` and `MacroSpec(bill=True)` without `builder_jobs=True` raise `ValueError` at
construction: REMOVE and the bill of a BUILD are jobs of the builder, and the simulator already refused them without it, so now both backends see
the same specs.  Nothing else is refused: `logistics="belts"` without `builder_jobs` stays the selectable variant of 10.5 (its CONNECT is never legal
while no route is reported), and `builder_jobs`, `cliffs`, `caps_off` stand alone.  Of the 32 combinations of the five settings, 12 are refused
(`remove` or `bill` without `builder_jobs`), 20 are valid.  The fingerprints of the valid ones are unchanged; the two old pins `remove` alone
(`43d52d3b0f79`, 810) and `bill` alone (`0117318ec593`, 810) were of refused specs and are now pinned with the builder.

Each alone on the default MDP (peaceful; Factorio 2.1.25), all pinned in `tests/test_spec.py` (`remove` and `bill` with `builder_jobs`, which they need):

| spec | fingerprint | items | kinds | techs | hand | actions | observation |
|---|---|---|---|---|---|---|---|
| default | `55897a13be6c` | 61 | 116 | 47 | 36 | 203 | 810 |
| `remove` + `builder_jobs` | `c44ad37ce7cb` | 61 | 116 | 47 | 36 | 319 | 1045 |
| `bill` + `builder_jobs` (bill v5) | `0ed9e29ef045` | 61 | 116 | 47 | 36 | 203 | 929 |
| `builder_jobs` | `ef49674aaae2` | 61 | 116 | 47 | 36 | 203 | 929 |
| `cliffs` | `3cd3ff0eaa05` | 65 | 123 | 51 | 39 | 217 | 862 |
| `caps_off` | `28213734cd7e` | 61 | 116 | 47 | 36 | 203 | 810 |
| `logistics="belts"` | `b2491f05333d` | 67 | 128 | 48 | 42 | 268 | 2237 |

Bill v1 (fingerprint `8821ecb15967` with `builder_jobs`) is retired: it could not be played from the start inventory (10.3, 10.9 item 6) and nothing was trained on it.  Bill v2 (`9d267b85af4b`) is retired too: it had a second dead end (10.3, 10.9 item 8) and nothing was trained on it.  Bill v3 (`1c4b6e11abcc`) is retired as well (fifth review, issue 43): its waiver outlived the cell that makes the plate and its joint choice left the poles out, so legality was not monotone in the stock (10.3); v3 traces and checkpoints are refused as v2's are.  Bill v4 (`7d0531e1be5a`) is retired as well (seventh review, 7-B1): a standing electric cell counted as supplying with no power, and with no iron plates the first iron-plate furnace was never legal again (10.3); v4 checkpoints are refused with a message that names the retired bill version.  The other six rows are unchanged.

The eight fingerprints that existed before (default 55897a13be6c, defence b6eec2a0d3cf, research switch bd71220efd8c, both
e87ffc8938e4; "inserters" cf2b31eaa26b, with defence 5603e85e514b, with research switch 9b1b2196068d, with both 41ddec34a675), their
observation sizes (810, 952, 857, 1013, 2141, 2471, 2189, 2533) and action counts are unchanged and pinned
(`test_the_eight_existing_fingerprints_and_sizes_are_what_they_were`).  Verification of "the default is unchanged", the checks of
`docs/LEARNED_LOGISTICS.md` section 6: (1) the fingerprints above; (2) `encode` and `action_mask` on the stored batches of
`test_the_default_mdp_is_unchanged_bit_for_bit` with the settings off (digests recorded before the change); (3) `PEACEFUL_FINGERPRINT` of
`tests/test_sim.py`; (4) the new `RawObs` fields default to "not reported" and no old constructor call changes (`test_the_new_raw_fields_default_to_not_reported`);
(5) the action ids of the default table are the same in every variant, because the extra actions come after `LAUNCH`.

**Action layout.**  The default table is unchanged: WAIT, WAIT_LONG, MINE (5), CRAFT (`n_hand`), BUILD (`n_kinds`), RESEARCH, LAUNCH
(`A_LAUNCH`).  After it, in this order: `remove_slice` (`n_kinds` ids when `remove`, else empty), `connect_slice`
(`len(connect_items)` ids with `"belts"`, else empty).  Both slices always exist as attributes (empty when off).  `decode_action(a)`
gives `("remove", kind name)` or `("connect", target)`; `encode_action` is its inverse; `describe_action` writes `remove(lab)`.  With
`remove` and `"belts"`, `A_LAUNCH` is unchanged, `remove_slice = [A_LAUNCH + 1, A_LAUNCH + 1 + K)`, `connect_slice` follows it.
`train_macro.macro_action_groups` knows only the default slices; the new ids fall outside its groups (a later part of slice N).

### 10.2 REMOVE(kind): `MacroSpec(remove=True)`

`REMOVE(kind)` picks up the least used idle machine of the kind and takes it apart: the free relocation of exhausted drills is deleted
at stage 1 (`docs/LEARNED_LOGISTICS.md` section 3.4), and a base that can only grow cannot play a long game.  **Mask:** `machines[kind] >= 1`, for
every kind but the rocket silo (a silo is never offered), and, with `builder_jobs`, only while the builder is idle.  The mask reads nothing
that the default `RawObs` lacks.  **Duration:** the issue time, 30 ticks (`DUR_ISSUE`): REMOVE needs `builder_jobs` (the spec refuses it without), so it is always a job of the builder that runs on after the issue (the simulator draws its duration from the job rows of kind `remove`, slice M).  **Effect, for the backends:** the machine
leaves `machines[kind]`, and a share of its bill returns to the stock (`MacroSpec.kind_bill`, section 10.3, which is built in every spec); the
share is a parameter of the backend that measures it (the executor logs `removed` and `items_spent`, `logi-job/2`), not of the spec.  The simulator's
effect is slice M's (`docs/SCRIPTED_EXECUTOR.md` section 6).

### 10.3 The bill of materials: `MacroSpec(bill=True)`

Under `bill`, BUILD(kind) is legal only when the bill of the cell is in stock or can be hand-crafted from the stock, planned by
the codec's hand planner (`MacroCodec.hand_plan`, the planner of CRAFT, called with one more level so that items which no hand recipe
uses, such as a drill, are planned too).  It **replaces** the three stock clauses of the default (the machine item in stock, the
electric poles in stock, a chest in stock for a drill); `site_ok`, the unlock and the one-silo rule stay.  The bill is `MacroSpec.kind_bill [K, I]`,
derived from `GameData` (table built in every spec, so a backend can read it), plus `RawObs.pole_need` small poles (`BILL_ITEMS`
names the four roles: inserter, wooden chest, small electric pole and, for CONNECT, transport belt and pipe).  **A minimum bill, one piece per port, [designed]:**

* the machine item, once;
* crafter and silo kinds: one inserter per solid ingredient and one per solid product (an item of the vocabulary); one depot chest for the ingredients and one for the products, when there are any.  The fuel of a burner crafter has no inserter of its own: it rides in the ingredient chest and on the ingredient inserter (a mixed chest, bill v2; bill v1 added a third inserter);
* lab and turret kinds: one inserter and one chest;
* miner kinds: the chest the drill drops into, no inserter;
* pumpjack, offshore pump, boiler, generator: the machine alone (their fluids go by pipe, the fluid solvers' business, slice Q).

Hand-worked, pinned: `stone-furnace:iron-plate` = 1 stone furnace + 2 inserters + 2 wooden chests; `electric-mining-drill:iron-ore` = the
drill + 1 chest; `lab` = lab + 1 inserter + 1 chest; `offshore-pump` = the pump.  A cell solver may use more inserters than the minimum (a
throughput question, slice J); the mask is the floor.  Only the named items count, except that the chest role is filled by any container item (bill v3, below): a medium pole in stock does not make
a bill complete (open question 1 below).  Construction raises `ValueError` if a bill or CONNECT item is outside the hand planner's levels, or if the game's data does not hold it with the expected prototype type (the inserter, belt and pipe by their own types, the chest a container, the pole an electric pole, `"water"` a fluid), but only for a spec that uses the table (`bill`, `remove`, `"belts"`): the default spec does not depend on these items (it then holds the machine items alone in `kind_bill`).

**What cannot be obtained yet does not count (bill v2).**  A bill that asks for what the player cannot have yet is a deadlock: an inserter needs the technology `electronics`, whose trigger is 10 copper plates produced, which only a furnace makes, so under v1 the first furnace cell could never be built from the start inventory (8 iron plates, 1 wood, a burner drill, a stone furnace) and a game stayed at one drill for ever.  In v2 `MacroCodec.bill_need(stock, tech_done, *, machines, pole_need)` (v4 signature; v2 had `(stock, tech_done, pole_need)`) clips the two parts the design names for a cell's ports, the inserter and the wooden chest (`MacroSpec.bill_waivable`), to what the stock holds while no unlocked hand recipe makes them (`MacroCodec.bill_unobtainable(tech_done) [B, I]`): the requirement is `min(bill, floor(stock))`.  The machine item and the poles are never clipped (the kind's unlock and the site decide those).  From the start stock the first furnace cell therefore asks for the furnace and two wooden chests (4 wood: the player mines it), and is hand-fed until `electronics`; from then on the inserters count in full again and are planned like any hand-craftable part.  Mask (`bill_feasible`), execution (`build_execute`: a waived part that is in stock is taken, one that is not is not charged) and the simulator's REMOVE read this one rule.  A REMOVE returns its share of what the BUILD was charged, whatever the technologies are by then: `MacroCodec.bill_waived(stock, tech_done, kind, *, pole_need, machines)` (v4 signature) is what a BUILD is not charged (the bill less `bill_counts`, bill v3 below), the simulator keeps it per kind for the cells that stand (`FactorySim.unpaid`), and a REMOVE leaves the uncharged parts out of its refund, the uncharged cells of a kind first.  (Until this was done the refund was decided by the technologies at the time of the REMOVE: a cell built before `electronics` and removed after it returned two inserters nobody had paid, 30 cells 60, and a cell charged one inserter returned none before the technology.)  A cell that the enemy destroys takes its uncharged parts with it.  The real executor does not read the spec's bill yet (10.9 item 7); a game in which it builds a cell without inserters is the same game.  The bill stays a floor: the cell solvers' counts (`docs/SOLVER_CELLS.md` section 6) are the next change, `bill: v5`.

**Bill v3: no dead end (third review, issue 6).**  v2's waiver ended when `electronics` completed, and that happens by itself at 10 copper plates; from then on the iron-plate furnace cell asked for 2 inserters (8 iron plates and 3 copper plates), the start holds exactly 8 iron plates and iron plates come only from that cell, so a game that built the copper furnace first and spent one iron plate could never build an iron furnace (`electronics` done, a copper furnace standing, 7 iron plates: no BUILD legal; with 8 it was).  Measured at `b4f37a4` (simulator, `bill` + `builder_jobs`, deterministic map, random masked play, seed 0): 256 random masked games of 3 000 decisions ended with no legal BUILD for their last 500 decisions in 113 envs (44.1 %), at 800 decisions of 64 games iron plates had been made in 51.6 % of the envs, and a search of the states (`dead_items` in `tests/test_bill_v2.py`: no plate cell stands and none can be built even with every raw item the hand can mine unlimited) found a third of 64 envs dead already at decision 50.  **The rule** (v3; v4 below adds two arguments) is one function, `MacroCodec.bill_counts(stock, tech_done) [B, K, W]`, the number of each waivable part (`MacroSpec.bill_wcols`: the inserter and the wooden chest) that a BUILD of each kind is charged; the mask (`bill_need`, `bill_feasible`), `build_execute` and `bill_waived` (the parts a BUILD is NOT charged, which the simulator keeps per kind to leave them out of a REMOVE's refund) all read it.  (1) A part that no unlocked hand recipe makes is charged only as far as the stock holds it (v2, unchanged).  (2) A **bootstrap** cell, one that makes (`kind_out`) a raw material of the part, an item of the part's hand-recipe closure that no hand recipe makes (`MacroSpec.bill_bootstrap [K, W]`, read from the data: the iron-plate and copper-plate furnaces for the inserter, whose circuit, gear and plate are made of those two plates; for the chest role the closure is taken over every container item, so the iron-plate furnaces are bootstrap cells of the chest too, the iron chest being made of iron plates; read from the wooden chest alone no cell would be one, and on a map with 12 wood in reach every random game then ended with no iron plate, found in review), is charged the most that the stock and the hand planner cover together with the rest of its bill, from 0 up to the full count: the cell that starts a supply is built with what there is, as a player hand-feeds a furnace.  **The bootstrap parts of a kind are chosen jointly** (the review of 1c0602a found the ordering bug of choosing them one after the other: the inserter was fixed with the chest still at two crafted wooden chests, infeasible without wood for every inserter count, so a rich policy with no wood and no container paid no inserter at all): every (inserters, chests) up to the caps of (1) is planned in one call (9 candidates for the plate furnaces), and the candidate that charges the most is taken, the most meaning the larger count of the earlier part (the inserter), then of the chests (v3 weighed the parts by the raw units of their hand recipes, an inserter 5.5 and a chest 2, `MacroSpec.bill_wvalue`; over 874 800 enumerated cases the weight never decided anything, the largest feasible count of every part always won, so v4 removed the table).  With every technology done and 50 stone, the stone-furnace iron cell is charged (inserters, chests) (2, 0) with 30 iron and 10 copper plates and no wood, (2, 0) with 500 and 500, (2, 0) with 2 inserters in stock, (2, 1) with 2 wood or with 1 iron chest, (2, 2) with 4 wood, and (1, 2) with 7 iron plates and 4 wood (pinned in `tests/test_bill_v2.py`; `tests/test_spec.py` compares the counts on random stocks with an independent joint choice).  (3) Every other cell is charged in full.  (4) **The chest role** is filled by any item that places a container prototype (`MacroSpec.bill_containers`, read from `GameData`, cheapest hand recipe first: the wooden chest, then the iron chest): the containers in stock count first, and the rest is crafted as the design's wooden chest, which stays the item that a REMOVE returns and the column of `bill_waived`.  (v3 read the stock and the technologies only and added the poles after the choice; that made legality non-monotone in the stock, see Bill v4 below.)  **Why this rule.**  (a) "Waive any part the stock and the planner cannot cover", for every cell: it needs no table, but then a cell is charged what the stock holds whenever the stock is short, so a policy that spends its plates first builds every cell without inserters, and a chest is waived whenever the wood is not yet mined; `bill` would mean "pay what you hold".  (b) "A bare machine always" makes `bill` empty.  (c) "A bootstrap clause" is the chosen one, with (a)'s quantity (what the stock and the planner cover, so that 7 plates pay one inserter, not none) inside it; the clause is derived from the data (the cells that make a plate their ports are made of) and reaches the plate furnaces only, a handful of kinds of the 116.  **What it does not do.**  A bootstrap cell built short of plates stands with fewer inserters than its bill; the simulator does not model the ports, `bill` is a floor, and `REMOVE` then `BUILD` is how a policy could complete it.  The chest role does not pick an iron chest by itself when the wood is short (the stock does not say whether wood can still be mined, and an iron chest costs 8 plates): the policy crafts one, after which the cell is legal.  CRAFT of an iron chest is legal only with at least 8 iron plates per chest, so "the policy crafts one" holds only then: a cell that is not a bootstrap cell of the chest role (the copper-plate furnace, every kind that makes no iron plate) on a map without wood needs 8 plates per chest in stock or crafted, which the iron cell makes; an iron-plate furnace is built with the chests that stock and planner cover, down to none.  A REMOVE of a cell whose chests were iron returns the share of wooden chests (less than was charged).  The machine item and the poles are never waived: a map without stone (no furnace can be made) stays a dead end of the world, not of the bill.  A map without wood is not one (reviewer, 12 wood in reach, 128 random games: no iron plate in any under the first v3, because the plate furnace was charged wooden chests only; fixed by the closure above).  **The low-plate generosity (ended by v4).**  In v3 the charge was what the stock and the planner cover whether or not another cell already made the plate: a policy with few plates built a plate furnace cheaper than its bill even when a cell that makes those plates stood (owner question 9, decided 2026-12-04: waive only while no standing cell makes the missing raw material; 10.3 'Bill v4' below).  Measured with v3 (the chest role included, the bootstrap parts chosen jointly; re-measured after the joint choice), the same games (simulator, random masked policy, deterministic map, virtual logistics, `bill` + `builder_jobs`): 0 of 256 envs without a legal BUILD for their last 500 decisions at 3 000 decisions, seed 0 (0 of 128 with `remove`, 2 000 decisions, seed 0); the state search (the simulator's own reach, closed over the plates) finds no dead state in 128 envs at any 50th decision up to 1 500 with `remove` (seed 0), iron plates in 100 % and copper plates in 100 % of them; on the map with 12 wood in reach (`set_state(ore={"wood": 12})`, the reviewer's attack, 128 envs, 1 000 decisions) no env is dead and iron plates are made in 100 % (seed 1; the first v3: 0 of 128), copper plates in 42.2 % (the copper furnace is not a bootstrap cell of the chest, so a random policy has to craft its iron chests first; 100 % with `remove`, seed 2, whose refunds hand it chests); a map with 12 wood and 40 stone still ends without a copper furnace in 95 % of those envs, which is the measured cost of `bill` on a stone-scarce map and no dead end of the bill (the iron cells take the stone first; 128 envs, 2 000 decisions, seed 1, the table below: copper plates made in 4.7 % of the games with `bill` and 58.6 % in the no-bill control on the same map, a plate cell staying legal while stone lasts).  On the deterministic map before the closure was read from every container: iron plates in 100 % and copper plates in 94.5 % of 128 envs (the others are slow starts: a stone-brick furnace cell drains the hand-mined stone that a stone furnace is made of, until its bricks reach the stock cap; the default game with `builder_jobs` shows the same, iron plates in 61 % of 64 envs at 500 decisions, so it is not the bill's).

**Bill v4: the waiver ends where a cell makes the plate (fifth review, issue 43; owner question 9, decided 2026-12-04).**  Three findings of the fifth review, one slice.  (B1) **Legality was not monotone in the stock**: v3 chose the bootstrap parts without the pole and added the pole afterwards, so `electric-furnace:copper-plate` was legal with 1 copper plate, illegal with 2 and 3, legal with 4, and the iron one was legal with 1, 3 or 5 wood and illegal with 2 or 4 (a plate furnace waived what the stock lacked, and the pole's wood and copper then took what the chosen parts had used).  (B2) **The loophole**: in random masked play (128 envs x 1 500 decisions, seed 0, `bill` + `builder_jobs`) 75.1 % of the 4 427 plate-furnace BUILDs were waived at least partly and the policy paid 32.7 % of their inserters (2 896 of 8 854); of the 2 921 waived by the bootstrap clause, 2 888 (98.9 %) happened while a cell that makes the same plate already stood, and a policy that built plate furnaces only while their inserters were free paid 0 of 1 586 and progressed like the uniform one.  (B3) the value table `bill_wvalue` decided nothing.  **The rule, v4:** `MacroCodec.bill_counts(stock, tech_done, *, machines, pole_need)` (one function, read by the mask, `build_execute` and `bill_waived`, on the same four inputs; `machines` is `RawObs.machines`, the standing machines [B, K], and `pole_need` is the poles the next placement takes).  (1) a part that no unlocked hand recipe makes is charged only as far as the stock holds it (v2, unchanged; `bill_unobtainable` is its named helper); (2) a bootstrap part of a bootstrap kind is waived ONLY WHILE NO STANDING CELL MAKES THE RAW MATERIAL THE PART LACKS (`MacroSpec.bill_supply [K, W, K]`, read from `kind_out`: the raw materials of the part's recipe that this kind makes, and the kinds that make any of them; a copper-plate cell that stands does not end the iron-plate furnace's waiver, any iron-plate cell does, of any of the three furnaces); while the waiver holds, the parts are chosen jointly with the poles in the plan, the larger count of the earlier part first, so that **a BUILD is legal exactly when some choice is covered and, with the standing cells fixed, more stock never makes a legal BUILD illegal**.  Legality is NOT monotone in the standing cells: a supplying cell that appears can turn a legal BUILD illegal (the waiver ends and the bill is charged in full) and never the reverse; in the reviewer's codec-only check of random states 2 115 of 36 864 cases (5.7 %) went from legal to illegal, and in ours 8 087 of 96 000 (six bootstrap kinds, random stocks, technologies and poles) with 0 the other way (a policy that wants the BUILD builds it before the cell stands); (3) everything else is charged in full.  A cell that is lost (REMOVE, or the enemy) makes the waiver return (`tests/test_bill_v2.py`, the mask and the simulator).  **The measurement** (same games, v3 against v4): bootstrap waivers while a same-plate cell stands 2 888 to 0; the uniform policy's plate-furnace BUILDs 4 427 to 1 931, inserters paid 32.7 % to 78.3 %; the policy that builds only while inserters are free 1 586 BUILDs with 1 149 bootstrap waivers while a cell stands to 409 BUILDs with none.  **What v4 does not close (open owner question, 10.9 item 10):** the v2 rule (an inserter that cannot be made yet is not charged) is untouched, so before `electronics` every plate furnace still pays no inserter whatever stands: of the free-only policy's 409 BUILDs under v4, 376 are before `electronics` and 33 are first cells; a policy that starts the first cell of each plate whenever it likes and builds every further plate furnace only AFTER `electronics` (64 envs x 1 000 decisions, seed 0) made 1 763 plate-furnace BUILDs under v3 and paid 25.4 % of their inserters (897 of 3 526; 1 321 of its 1 633 BUILDs with a same-plate cell standing were waived), and makes 566 under v4 and pays 77.4 % (876 of 1 132): every one of its 438 BUILDs with a same-plate cell standing pays both inserters in full, and the 128 that pay none are first cells (117 of them only because the inserter cannot be made yet).  **The enumeration** (`tests/test_bill_v2.py`): for every one of the six bootstrap kinds over 432 small stocks (iron 0 to 8, copper 0 to 6, wood 0 to 5, a pole item 0 or 1) x a pole need of 0, 1 or 2 x no cell, an iron cell or a copper cell standing, one more of any item never turns a legal BUILD illegal (v3: 1 890 violations, v4: 0).  **Not changed:** the bill table, the chest role, the dead end stays gone (256 random games x 3 000 decisions, seed 0: 0 of 256 without a legal BUILD in their last 500 decisions, and the map with 12 wood has no dead env), a REMOVE's refund never mints (`unpaid` is kept per cell as PR 16 has it; the closed-world game with no ore, electronics at decision 100, random cell destruction and `defence` waves, 6 runs of 64 games: inserters and containers never above their start, 0 unpaid left).  **The simulator** passes its own `machines` and `_pole_need()` to `build_execute` and `bill_waived` at the BUILD (docs/SIM.md 14.4: two call lines of `FactorySim._apply_actions`).  **The cost** (B4; 1 024 envs, CPU, `OMP_NUM_THREADS=4`, a shared machine, minimum over alternating rounds): the action mask `action_mask` took 203 ms at the minimum (v3: 181 ms, 1.12x; in the interleaved pairs 1.10x to 1.13x) and 340.6 ms at the median of its quietest round (v3: 249.5 ms), and `build_execute` + `bill_waived` 105.9 ms at the minimum of that round (v3: 125.5 ms) and 156.5 ms at the median (v3: 165.9 ms); over all seven rounds the minimum of `build_execute` + `bill_waived` was 60.3 ms (v3: 125.5 ms), so one BUILD plans its waiver once where v3 planned it twice; the mask pays about 12 % for the pole in the joint choice, which B1 requires.  The machine was shared (other agents at 85 to 100 % load): later rounds read 400 ms to 2.5 s for both versions, so only the minima mean anything.  `bill_counts` keeps its last result (a pure function of its four inputs, compared by value), so `build_execute` and `bill_waived` of one BUILD plan the joint choice once, and the cache never answers another state (tested).  `connect_execute` keeps the clamp of issue 15 (`need.clamp(min=0)`: a negative `connect_need` report is no charge, as `connect_feasible` reads it); it rode in the bill commit of v3 and has its own test, `test_connect_execute_does_not_charge_a_negative_report`.  **The scripted strategist** under v4 (the same 16 games, simulator, virtual logistics, `bill` + `remove` + `builder_jobs`, deterministic stub durations, seeds 1 and 2, 8 envs each, 20 h): 16 of 16 launch, mean launch time 6.449 h (v3: 16 of 16, 6.479 h), 0 iron-chest crafts per game.

**Bill v5: a cell that cannot work does not end the waiver (seventh review, 7-B1).**  v4 counted a standing cell as supplying whatever its state: an electric furnace that stands with no power makes no plate, so with it as the only iron cell and 7 iron plates the first iron-plate furnace was never legal again (the reviewer's case: all technologies, no REMOVE, 32 games x 1 500 random decisions: 0 of 32 had one legal plate-furnace BUILD and no iron was made; v3: 32 of 32), and the only way out, a pole and an engine, needs iron plates.  **The rule, v5:** `bill_counts(stock, tech_done, *, machines, pole_need, power_sat)`: a standing cell supplies only if it can work, that is `machines > 0` and, for a kind whose machine draws electric power (`MacroSpec.bill_electric`, read from the game data's energy source of the kind's machine, not from a list of names), `power_sat > 0` (`RawObs.power_sat`, the satisfaction of the network, fractional: any power at all counts).  A burner cell always counts (an unfuelled burner cell is recovered by hand-mined fuel; an unpowered electric one is not, since power needs plates), and with `power_sat` 0 only the burner plate furnaces are waived (below).  `working` was rejected as the test: it mixes a machine that starves of ingredients and one whose output is full, and either would reopen v4's loophole.  The mask and the simulator read the same `power_sat` at the BUILD (the two call lines of `FactorySim._apply_actions` pass `self.p_sat` beside `self.machines`; `step()` applies the actions before attacks and job completions move anything).  **Legality, stated:** with everything else fixed, more stock never makes a legal BUILD illegal (`tests/test_bill_v2.py`, the enumeration with power 0, 0.5 and 1).  The standing cells and the power are the other inputs: power coming ON (any power above 0 counts as full power) can turn a legal BUILD of a plate furnace illegal (its cell works, so the waiver ends), and power going OFF turns an illegal BUILD of a BURNER plate furnace legal, which is what 7-B1 needs.  **Review fix, same version (v5 was never pushed): while `power_sat` is 0 the electric bootstrap kinds are not waived at all**, only the burner plate furnaces are, since only a burner cell can restart the supply without power (a pole and an engine need plates).  As first built, v5 waived every further electric plate furnace with the power off and no plates: 6 built in a row, each saving 2 inserters and 2 chests (v4 refused all of them); now each is charged in full and refused (`test_power_off_never_waives_an_electric_plate_furnace_six_in_a_row_are_refused`, which a mutant that drops the clause kills).  An electric plate furnace is waived only with power above 0 and no working cell of its plate.  **The flicker, bounded:** a policy that cuts its own power (a REMOVE of a pole or an engine, an attack) gains at most one waived burner plate furnace per plate each time no cell that makes the plate can work: that furnace counts as supplying as soon as it stands, so a second one is charged in full; to be waived again the policy must lose the cell, and what was not charged is recorded per cell (`unpaid`, PR 16), so its REMOVE returns only what was paid.  Measured: the closed-world conservation game of v4 with electric furnace cells added, the power forced to 0 or 1 at random before every decision and cells destroyed at random (6 runs of 64 games, with and without `defence`): inserters and containers never above their start, 0 unpaid left, and the simulator refused none of the masked actions.  **The real backend** fills `RawObs.power_sat` (`mod/factorio_rl_bridge/scripts/macro.lua`): with no live pole it is 1, otherwise the network's `consumption_satisfaction` (fractional).  So with no power the simulator waives (`power_sat` 0) where the real game does not (it reads 1 and the electric cell counts as supplying): the real game is stricter, never looser, so this is not worse than v4.  The real executor does not enforce the bill at all, so nothing in the real game depends on it today.  **Open question for the ledger:** a real-side fix (report 0 for a furnace with no live pole) must not change the default observation of `power_sat`, which every policy trained on the default spec reads.  **The state of the 32 games:** with v5 all 32 have a legal plate-furnace BUILD at some decision and all 32 make iron plates, through a burner furnace.  **Retired:** v4 (`7d0531e1be5a` with `builder_jobs`) like v1 to v3; a checkpoint of one is refused with a message that names the retired bill version (`retired_spec_reason`, in `Policy.from_checkpoint` and `PPO.load`), and a v4 trace header is refused by `spec_for_fingerprint` as 'a retired spec version' (`trace.py` is shared and does not name the bill version).  **How big v4's "5.7 %" was:** the figure of the v4 paragraph (2 115 of 36 864 pairs went from legal to illegal when a supplying cell appeared) depends on the sample: the reviewer's random pairs gave 15.5 %, ours 8.4 %; it counts how often a random state has the cell, not a property of the rule.

**Two measured limits of the random policy (seventh review, 7-B2; not fixed, documented).**  One of 2 944 random games ends with no legal BUILD in its last 500 decisions (ours under v5: 0 of 256 games x 3 000 decisions, with REMOVE and without here), so the dead end of issue 6 is rare, not impossible: a policy-made state of a finite world (the stone and the wood of the map are spent), as on the scarce maps above.  And 35 of 256 games on the map with 12 wood end without one technology for 1 500 decisions: a random policy does not research, and the hand-craft chain to the first lab is long on a map with so little wood.  Neither is a rule of the bill.

**What bill costs a random policy (measured against the no-bill control: a measured cost, not a structural dead end).**  The reviewer's `attack.py`, 128 envs x 2 000 random masked decisions, seed 1, deterministic map, `builder_jobs` with and without `bill` (science is 3 or more technologies done):

| map | iron plates made (bill / control) | copper plates made | science | technologies (mean) |
|---|---|---|---|---|
| 12 wood | 100 % / 100 % | 64.8 % / 99.2 % | 57.0 % / 84.4 % | 2.44 / 3.33 |
| 12 wood + 40 stone | 100 % / 54.7 % | 4.7 % / 58.6 % | 3.1 % / 26.6 % | 1.08 / 1.46 |
| 30 wood, 60 stone, 400 iron ore (tight) | 100 % / 54.7 % | 8.6 % / 60.2 % | 3.1 % / 19.5 % | 1.12 / 1.34 |

On the stone-scarce maps bill's science rate stays far below the control's, and the mechanism is measured (64 envs, 1 000 decisions, seed 1): under bill a random policy builds 6.9 iron-plate furnace cells (8.6 on the tight map) and 0.08 copper-plate cells per env, the control 1.2 and 1.0.  Without wood the copper-plate furnace is not a bootstrap cell of the chest role (copper is in no container's recipe) and its two chests are not in stock, so its BUILD is illegal until the policy crafts iron chests (8 plates each), which a random policy rarely does, while the plate furnace of iron is always legal: the stone of the map, which a furnace is made of, goes into iron cells, and without REMOVE the furnaces so spent cannot be recovered.  So this is a policy-made dead end of a scarce map (the stone is gone, a dead end of the world reached by the choices of the policy), not a structural dead end of the bill: there is always a legal BUILD of a plate cell while the stone lasts, and the iron plates are made in every env.  A later version could waive the chest of the copper-plate furnace as well; that is a new owner question, not part of this slice.

**Status of the bill: `bill: v5`, a floor.**  Burner drills and boilers get no fuel inserter yet; slice J's counts will make the next version (`bill: v6`) with re-pinned tests; v1 to v4 are retired (v1 could not be played from the start inventory, v2 had the dead end of issue 6, v3 had the loophole and the non-monotone legality of the fifth review, v4 counted an unpowered electric cell as supplying; nothing was trained on any).  The clause is (the figures are of v1, before the waiver and the mixed chest) **much stricter** than the default clauses: on 256 envs x 150 steps the reviewer counted 116,808 BUILDs legal under the default only and 10,128 under the bill only.  **The simulator executes `build_execute`** (slice M2, `docs/SIM.md` 14.13): the bill is taken at the start of the job, the hand-craft seconds are added to the job's ticks, and the machine appears at the first sub-step boundary (300 ticks) at or after the job's due tick.

`MacroCodec.connect_execute(stock, tech_done, target, need) -> (ok, consume, gain, seconds)` is the same for one CONNECT (`need` [B, C] = the pieces of each target's mover, as `RawObs.connect_need`; a route is the backend's and is not in it); the simulator calls it.

`MacroCodec.bill_feasible(stock, tech_done, *, machines, pole_need, power_sat) -> [B, K]` is the clause; `MacroCodec.build_execute(stock, tech_done, kind, *, pole_need, machines, power_sat) -> (ok, consume, gain, seconds)`
is the same plan with its flows, as `craft_execute` is for CRAFT: `consume` leaves the stock at the start of the job (stock items used, and the ingredients of
what is crafted), `gain` is the surplus that returns when the crafts finish, `seconds` the hand-craft time.  A backend that takes the bill of a BUILD uses it, so the mask and the
execution cannot disagree.  Cost note: the clause runs the planner on `[B, K, I]`, about three times the width of the CRAFT mask.

### 10.4 The builder: `MacroSpec(builder_jobs=True)`

One builder, the character (decided, `docs/LEARNED_LOGISTICS.md` section 3.3, `docs/SCRIPTED_EXECUTOR.md` section 5).
* **BUILD, REMOVE and CONNECT return at issue.**  Their duration is `DUR_ISSUE` = 30 ticks (the time of a CRAFT), not `DUR_BUILD`; the job runs
beside the strategist for as long as the backend says.  The effect of the job is the backend's: the machine appears when the job ends
(simulator: at the first sub-step boundary at or after `pend_due`, at most 5 s late, `docs/SIM.md` 14.1; real game: when the executor places it).  The bill is taken at the start.
* **The mask.**  While `RawObs.builder_busy > 0`: BUILD, REMOVE, CONNECT and MINE are masked (MINE is the same character).  WAIT, WAIT_LONG, CRAFT, RESEARCH
and LAUNCH go on (that CRAFT may go on while a character without a player walks is `[unverified]`, probe E0).  `builder_busy = 0` gives the mask of the spec without the setting.
* **Observation**, appended after everything else (`MacroCodec._jobs_features`, `jobs_dim` = 2 + K + (K with `remove`) + (C with `"belts"`) + 1): `log1p(builder_busy) / 6`; the busy flag; a one-hot
of the action on the builder over (BUILD kinds, REMOVE kinds, CONNECT targets); a flag for a job that the executor made itself (housekeeping: hauling, refuelling, rebuilding).
The encoding is pinned with the version (`test_the_jobs_features_are_pinned_with_the_setting_version`).  The `builder_busy` of the
logistics block stays as it is.
* **Fields.**  `RawObs.builder_busy` [B] float: seconds until the builder is free (exact when the job begins, falling with game time; 0 when idle).
`RawObs.pending_job` [B] long: the action id (in this spec's table) of the BUILD, REMOVE or CONNECT on the builder, `PENDING_NONE` = -1, or `PENDING_HOUSEKEEPING` = -2.  A backend that does not
report them leaves the defaults (idle, no job) and the setting has no effect beyond the shorter issue time.

### 10.5 Belts and CONNECT: `MacroSpec(logistics="belts")`

The stage adds the underground belt, the splitter and the pipe-to-ground (`LOGISTICS_ITEMS`) and the action `CONNECT(target)`: the job that
extends a line toward the machines most starved of the target (`docs/LEARNED_LOGISTICS.md` section 3.4).  The strategist names no coordinates.

* **Targets** (`spec.connect_items`, derived from `GameData`): every vocabulary item that some machine consumes (recipe ingredients of the crafter and silo kinds, the packs of the labs, the fuel of burner machines and boilers, the ammunition and fluids of turrets), the boilers' water, then `"power"` (the pole run).  46 for "belts" on the default vocabulary, in the order of `spec.items`, `"power"` last.
* **Not yet a target:** steam (no steam fluid target; boilers are fed water, the steam pipe is the fluid solvers' business, slice Q).
* **Mover** (`spec.connect_mover`): a belt for a solid, a pipe for a fluid, a small pole for power (`BILL_ITEMS`).
* **Mask.**  `CONNECT(t)` is legal when the backend reports a route and the pieces of the minimum run are in stock or hand-craftable (the same planner as the bill, `connect_feasible`): `RawObs.connect_ok[t]` and `RawObs.connect_need[t]` pieces of the mover.  Both are inputs
from the backend, like `site_ok` and `pole_need`: a route needs the map, which the codec does not have.  Not reported (the default today) means never legal.  A field of any other size than `C` raises `ValueError`.  With `builder_jobs` also only while the builder is idle.
* **Duration** as BUILD with `builder_jobs` (the issue time, and the job runs on); the simulator completes a CONNECT only then, and without it no backend reports a route.  The effect is the backend's: the real executor builds the run (slices R and E5), the simulator draws from the job rows of kind `connect` (slice M).
* `robots` (still unlanded) includes belts and so carries 47 `CONNECT` actions (its own targets), 299 actions in all.

### 10.6 Cliffs: `MacroSpec(cliffs=True)`

Adds the cliff capsule (`CLIFF_ITEM` = `cliff-explosives`; its recipe, ingredients and technologies come from `GameData`) so that the explosives decision of `docs/SCRIPTED_EXECUTOR.md` section 4.3 exists.  The closure, computed from the data and compared in
`test_cliffs_pulls_the_technology_closure_of_the_capsule_from_the_game_data` (without `defence`):

* items added: `explosives`, `barrel`, `grenade`, `cliff-explosives` (4; 65 items in all);
* technologies added: `explosives`, `cliff-explosives`, `military`, `military-2` (4; 51 in all).  The technology `cliff-explosives` needs `explosives` and `military-2`; `military-2` needs `military`, `steel-processing` and `logistic-science-pack`; `explosives` needs `sulfur-processing` (already in the default).  `military-2` unlocks the `grenade` recipe, the `barrel` recipe is unlocked by `fluid-handling`, which the default spec already has, so the barrel is not a new technology and its item is not in the default vocabulary;
* kinds added: assembling machine 1 and 2 on `barrel`, `grenade` and `cliff-explosives`, and the chemical plant on `explosives` (123 kinds in all; 3 more hand recipes: 39);
* with `defence` the military technologies and the grenade are there already, and the setting adds `explosives`, `barrel`, `cliff-explosives` and the technologies `explosives` and `cliff-explosives`.

The new items and technologies earn the `first_item`, `first_recipe_built` and `tech` bonuses and scale `total_research_value`: returns under `cliffs` are not comparable with the default's, as under `--logistics`.  Nothing in the MDP places the capsule or uses it on a cliff (the throw is the executor's, slice E5; capsules per crossing are `[unverified]`, probe E3); the setting is the vocabulary and the technology path.

### 10.7 Caps off: `MacroSpec(caps_off=True)`

`MacroCodec.caps` returns `CAPS_OFF` = 1e20 (the simulator's own "no cap", `_BIG`: finite, and small enough that its room divisions stay finite in float32) for every item: the stock cap (section 3, rule 1b) is gone, so a later step can claim no virtual physics of the class `stock_caps` (`docs/SCRIPTED_EXECUTOR.md` section 7.2).  Everything else is the default's: the tables, `cap_base` (kept in `to_json`, which carries `caps_off` only when it is set), the masks, the observation.  What it needs from the backends: **the simulator** takes its caps from `codec.caps`, so output never waits for stock room, and its dynamics must then supply the real limit (chests and belts that fill); **the bridge mod** computes its own cap from `cap_base` and `cap_seconds` (`macro.lua`) and must read `caps_off` from the spec JSON; until it does, a real game under `caps_off` still caps, and its header must keep `stock_caps` declared.  The scripted strategist (`baselines/scripted.py`) repeats the cap and ignores the setting.  `craft_cap` (the owner's flag arriving with the merge) does nothing under `caps_off`: there is no cap left to tighten.

### 10.8 What the backends and the executor must supply

| what | name | shape, dtype | read by | filled by (now) |
|---|---|---|---|---|
| seconds until the builder is free | `RawObs.builder_busy` | `[B]` float32 | busy mask, `jobs` features, logistics block | simulator: the job's remaining seconds under `builder_jobs` (zeros otherwise); real: `RealBackend._builder_fields` under a logistics variant |
| action id of the running job (-1 none, -2 housekeeping) | `RawObs.pending_job` | `[B]` int64 | `jobs` features | simulator: filled under `builder_jobs`; real: not reported (-1) |
| a route exists for the CONNECT target | `RawObs.connect_ok` | `[B, C]` bool, `C = len(spec.connect_items)` | CONNECT mask | simulator: a stub of slice M2 under belts; real: not reported (`[B, 0]`: CONNECT is never legal) |
| pieces of the mover that the minimum run takes | `RawObs.connect_need` | `[B, C]` float32 | CONNECT mask | simulator: drawn from the connect row (stub); real: not reported (`[B, 0]`) |
| the electric poles the next placement takes | `RawObs.pole_need` | `[B, K]` float32, as today | bill clause | as today |
| machines per kind | `RawObs.machines` | `[B, K]` float32, as today | REMOVE mask | as today |
| landfill tiles the next placement takes | `RawObs.landfill_need` | `[B, K]` float32; `[B, 0]` when not reported (no placement needs any) | BUILD mask and `landfill_need` features under `landfill` (10.10) | simulator and real backend under `landfill`; not reported otherwise |

Specs (`spec.to_json()` for the mod; every key below only when its setting is set, so the JSON of a spec without them is byte-identical to before): `remove`, `bill`, `builder_jobs`, `cliffs`, `caps_off` (booleans), `connect_items` (list, with belts), and with `bill` `bill_items` and `kind_bill` (per kind, sparse).  Codec entry points for the simulator and the executor:
`build_execute` (the bill's flows), `bill_feasible`, `connect_feasible`, `caps`; tables `spec.kind_bill [K, I]`, `spec.kind_removable [K]`, `spec.connect_mover [C]`, `spec.remove_slice`, `spec.connect_slice`, `spec.decode_action`.  `RawObs` constructors that omit the three new fields still work (they default to "not reported");
`blank_raw` fills them with the shapes of the spec.

What waits for the real backend and the executor: reading `connect_ok`, `connect_need` and `pending_job` in `RealBackend._parse`/`raw()` (`builder_busy` is read), the mod's decoding of the `remove` and `connect` verbs, the bill of the spec taken from the stock by the executor (the real furnace job takes the level-4 inventory today, 10.9 item 7), `caps_off` in `macro.lua`, and with them the settings in the real game from a command line (`train_macro` and `play.py --backend sim` have the flags; `play.py --backend real` refuses them and `eval_real.py` has none).  The settings need no `trace.VARIANT_AXES` rows: the trace header carries them as `spec_flags` (below).

**Traces and resumes.**  The five job settings are not rows of `trace.VARIANT_AXES` (five more booleans would multiply the product of variants by 32).  `record_episode` writes the spec's flags into the trace's `meta["spec_flags"]` only when a job setting is set, and `trace.spec_for_fingerprint(fp, flags=...)` / `trace.spec_for_trace(tr)` rebuild the spec from them and REFUSE a trace whose flags do not give its fingerprint; `trace.JOB_SETTING_FLAGS` is the table the guard test accepts as "recorded in the header, not enumerated".  `belts` is a value of the logistics axis (192 variants with the `craft_ticks` row of section 11: 30 and 120).  `train_macro._base_of_forced` passes the job settings through, so a run with them plus the mask-only flags of section 11 can be resumed from a checkpoint with fewer of those flags.  The scripts that load a trace (`audit_trace.py`, `logi_eval.py`, `logi_compare.py`) call `spec_for_trace(tr)`; a header whose flags do not give its fingerprint is REFUSED (exit status 2), and `logi_compare` also requires the two sets to share `spec_flags`.

### 10.9 Open questions of the settings

1. **One item per role in the bill.**  Wooden chest and small pole only; an iron chest or a medium pole in stock does not complete a bill, and a medium pole is never planned.  Alternatives would multiply the planner's candidates (chest x pole).  Is that acceptable for the variant?  **Known residual of `bill` (the wood stall):** 1 of 16 scripted simulator games (seed 2, env 0) stops at 21 technologies from about 2 h: the map's wood is gone (18 left), the stock holds 1 wooden chest, every cell needs wooden chests, an iron chest does not count, and `bill_unobtainable` looks only at recipe unlocks, so nothing is waived.  **Closed by `bill: v3`:** any container item fills the chest role (10.3), so a policy that holds or crafts an iron chest builds on (`tests/test_bill_v2.py`, the wood-exhaustion test). The scripted strategist is not changed (its claim still asks for wooden chests: item 8).
2. **The minimum bill** (one inserter per port, depot chests) is this slice's reading of "the bill of the cell, entity plus its inserters, poles and chests" with the cell solvers (slice J) not yet there.  Slice J's plan decides the real count; this table is the floor and should be compared with it (version `bill` 5 if it changes; 2 is the waiver and the mixed chest, 3 the bootstrap waiver and the chest role of 10.3, 4 the waiver that ends with a standing cell and the poles in the joint choice).
3. **REMOVE returns what share of the bill** is the backend's measurement; the silo is never offered.
4. **CONNECT's minimum run** (`connect_need`) is a backend input; with an empty report CONNECT is never legal, which is what keeps `--logistics belts` playable today.
5. `caps_off` removes the cap only; whether a game without it is honest also depends on what holds the items back (chests and belts that fill), which is M's and E5's work.
6. **The bill could not be met from the start inventory (found by slice O, simulator, 4 seeds; fixed by `bill: v2`, second review bug 1).**  The start stock is 1 wood, 8 iron plates, 1 burner drill and 1 stone furnace.  Under v1 every BUILD of a furnace kind asked for 3 inserters and 2 wooden chests; the inserter needs the technology `electronics`, whose trigger is 10 copper plates produced, which only a furnace makes: the first furnace could not be built, and a game from the start stock stayed at one burner drill for ever (scripted strategist, 4 seeds, 20 game hours: 1 machine, 0 technologies; the reviewer's 256 random masked games of 3,000 decisions: 0 furnaces, 0 technologies, against 237 furnaces and 15 technologies without the bill).  Decided (the ledger's pick, the owners may overrule): **a part of the bill that cannot be obtained yet does not count** (10.3), so the early furnaces are hand-fed, as a player builds them, and a burner crafter's fuel shares its ingredient inserter and chest (a furnace cell is the furnace, 2 inserters, 2 chests).  Pinned by `tests/test_bill_v2.py`: from the start stock the first furnace cell is legal once the wood for its two chests is mined; the scripted strategist and random masked play (simulator, `bill` + `builder_jobs`) place a furnace and finish a technology.  The more faithful alternative (a burner-inserter bill, which a player can make before electronics) stays open for a later version.
7. **The spec's bill and the real job's differ** (slice O, from the code; since `bill: v2` they differ by one chest): the spec's bill of `stone-furnace:iron-plate` is 1 furnace + 2 inserters + 2 wooden chests (one inserter for the ore and the fuel, one for the plates; a depot chest each for ingredients and products); the real backend's job takes the level task's inventory, 1 stone furnace + 2 inserters + 1 wooden chest (`level-4` of `micro_levels.py`; the depot chest of the cell is the arena's scenery chest, granted by the executor, `macro_skill.lua` `begin`), and falls back to the flat build when it is not in stock.  They agree on the furnace and the inserters and disagree by one chest.  **Blocked, for the executor's owner:** the job should read its materials from `spec.kind_bill` (sent in the spec JSON under `bill`) and build with what the stock holds of a part that cannot be obtained yet, as the codec's bill does; that is a change of the mod's skill job and of `real_backend.py`, not of the spec.  `docs/SCRIPTED_EXECUTOR.md` O says how the strategist bridges it.
8. **The second dead end of the bill (found by the third review, issue 6; fixed by `bill: v3`).**  The state: `electronics` done, a copper-plate furnace standing, fewer than 8 iron plates (the iron plates come only from the iron cell, whose bill asked for 2 inserters, 8 iron plates and 3 copper plates).  Under v2 no BUILD was legal there for ever: 44.1 % of 256 random games, a third of the envs by decision 50.  Fixed by the bootstrap clause and the chest role of 10.3 (`bill: v3`).  Pinned by `tests/test_bill_v2.py`: the codec reproduction (7 iron plates: legal, one inserter charged), the joint choice of the bootstrap parts (the seven stocks above), mask = execution = waived parts on random stocks, the container role, a search for dead states over 32 random games with and without REMOVE and on a map that runs out of wood (none dead), the map with 12 wood in reach (every env makes iron plates, none dead) and the loss of the iron cell after the wood is gone, by REMOVE and as the enemy does it (the cell is legal again).  The search (`dead_items`) takes the simulator's own reach per mine target and closes over the plates: a plate cell that stands or can be built makes its plate, and the hand crafts the containers it can.  **The scripted strategist** stalled in 1 of 16 games under the first v3 (20 game hours, seeds 1 and 2, 8 envs each, simulator, virtual logistics, `bill` + `remove` + `builder_jobs`, deterministic stub durations: seed 1 env 7, 22 technologies, 1 922 decisions; it waited with `mine(wood)` and `craft(iron-chest)` legal and 50 inserters in stock): its claim for the cell's bill asked for wooden chests only and waited for wood that nothing mined.  Its claim now reads the chest role as the codec does (`MacroSpec.bill_containers`: the containers in stock first, cheapest first; else the cheapest container the mask allows at once; a dearer one only when what the cheaper lacks cannot be mined, and while it can the strategist mines it by hand; `ScriptedStrategist` bill lines only, the game without `bill` is decision for decision the same, `tests/test_scripted_jobs.py`).  A first version that crafted an iron chest whenever the wooden chest was not craftable at that moment launched 16 of 16 but bought 349 to 503 iron chests per game (mean 426) and launched 0.52 h later on the 15 games both launched (7.42 against 6.90 h, slower in 13); a second one that only blocked on the wood shortfall left the stall in place (15 of 16).  The present rule, same 16 games (simulator, virtual logistics, `bill` + `remove` + `builder_jobs`, deterministic stub durations, seeds 1 and 2, 8 envs each, 20 h, one run per seed): 16 of 16 launch, mean launch time 6.48 h (6.90 h on the 15 that launched before the change; on those 15 games 0.41 h earlier, later in 5), 0 iron-chest crafts per game.  Pinned by `tests/test_bill_v2.py` (the claim mines the wood while it can be mined, and crafts an iron chest in every env when the map's wood is gone; the patience clock counts every container).
9. **Waive only while no standing cell makes the missing raw material (owner question, decided yes 2026-12-04, done by `bill: v4`, issue 43; v5 counts only a cell that can work, 7-B1).**  See the paragraph 'Bill v4' of 10.3: `bill_counts(stock, tech_done, machines, pole_need)`, the mask, `build_execute` and `bill_waived` read it, the simulator's one call passes `self.machines` and `_pole_need()`, the fingerprint of every bill spec changed (`7d0531e1be5a` with `builder_jobs`), v3 is retired, and the two bill cases of `tests/data/sim_durations_reference.json` were re-recorded.  The simulator's per-kind `unpaid` record is as PR 16 has it.
10. **The pre-electronics waiver (decided 2026-12-05 by the seventh review: keep v4's rule; it stays in v5).**  The reviewer's one-line way to close it later: rule (1) does not cut a plate furnace while a same-plate cell stands.  The question as it was asked:  Under the v2 rule an inserter that no unlocked hand recipe makes (before `electronics`) is charged only as far as the stock holds it, whatever stands, so every plate furnace BUILD before `electronics` pays no inserter: in the games of 10.3 a policy that builds plate furnaces only when their inserters are free still has 409 BUILDs (376 of them before `electronics`) and pays 0 of them.  Measured: a policy that builds a further plate furnace only after `electronics` now pays in full for each of them (438 of 438 BUILDs with a same-plate cell standing, v3: 1 321 of 1 633 waived); only the first cells and the pre-`electronics` BUILDs are free (v4: 386 of the uniform policy's 1 931 BUILDs, 376 of the free-only policy's 409).  v4 does not change the v2 rule.  Options: keep it (the early game is hand-fed, as a player builds it), or charge the inserters of a plate furnace in full once any cell that makes the plate has stood once (needs a record the codec does not have), or give the burner stage its own bill (10.9 item 6, the burner-inserter bill).

### 10.10 Landfill: `MacroSpec(landfill=True)` (issue 36)

A pole line cannot cross water: a pole stands on a lattice node on land.  Wells on land that water cuts off from the spawn are therefore not
known to the executor in the default game (`docs/EXECUTOR.md` section 3).  With this setting the policy bridges the water instead:

* **Vocabulary.**  The item `landfill` (`LANDFILL_ITEM`) with its recipe (50 stone, by hand or in an assembler) and its technology, from
  `GameData`: 1 item, 1 technology, 2 kinds (assembling machine 1 and 2 on `landfill`) and 1 hand recipe more than the default (62 items,
  118 kinds, 48 technologies, 37 hand recipes, 207 actions; fingerprint `0cc0c2370441`, with `defence` `0bc775dcdcbb`).
* **`RawObs.landfill_need [B, K]`**: the landfill tiles the next placement of each kind takes, beside `pole_need`.  A backend that does not
  report it leaves it "not reported" (shape `[B, 0]`, as `connect_ok`), which the codec reads as zeros.
* **Mask.**  A BUILD is legal only when the stock holds `landfill_need` of its kind, as it must hold the poles of `pole_need`.  Nothing else
  of the mask changes.
* **Charge.**  The backend takes the tiles from the stock when it places the line: the simulator in its BUILD, the executor when it lays the
  tiles under the poles.  A line is paid once, with the placement that needs it.
* **Observation.**  `landfill_need / 20`, clamped at 2, per kind, appended after every other block (`obs_dim` grows by `K`; 942 on the
  default MDP).
* **Fingerprint and traces.**  A job setting of `JOB_SETTINGS` (`landfill: v1`), so a trace header records it in `spec_flags`.  The default
  spec, its JSON and its fingerprint are unchanged.
* **Not combined yet.**  `builder_jobs` (and so `remove` and `bill`) and a `logistics` stage are refused with it: a builder job would have
  to return the tiles on a failed draw and a REMOVE its share, and the cells of a stage place their own poles.  `defence`, `research_switch`,
  `cliffs`, `caps_off` and the mask-only flags combine with it.
* **Backends.**  Real: with the setting a lattice node on water is usable at the price of one tile.  A line goes by land when land gives
  one of at most 200 poles (the poles' stock cap) and crosses water otherwise; the survey keeps the default game's wells first and adds
  the wells across water while there is room; the observation string has one more section (`docs/EXECUTOR.md` sections 3 and 5).  Simulator: `SimConfig.oil_fill_share` and `oil_fill_tiles` (`docs/SIM.md` section 5); with their defaults no field
  needs landfill and the setting is vocabulary only, as `cliffs` is.
* **CLI.**  `--landfill` in `train_macro`, `scripts/play.py` (both backends) and `scripts/eval_real.py`.  The scripted strategist makes
  the landfill by hand when a placement needs it.

## 11. Mask-only variants: `force_research`, `force_launch`, `craft_cap`; the timing variant `craft_ticks`

Three opt-in flags of `MacroSpec`, combinable with each other, with `defence` and with
`research_switch`.  Each changes nothing but the mask: vocabularies, actions and reward stay
those of the MDP without it, and the observation keeps its size and layout (with
`EnvConfig.mask_in_obs`, the default, its appended mask bits follow the new mask); without them the MDP of sections 1-10 is unchanged in
fingerprint, mask, observation, reward and backend behaviour.  The masks are computed in
`MacroCodec`, so both backends apply them; the bridge mod needs nothing new (`to_json()`
carries the flags).

* **`force_research`** (`--force-research`): while no research runs and at least one available
  technology has every science pack it needs in stock (at least one of each), the only valid
  actions are the RESEARCH actions of such technologies.  The laboratories are never left idle
  when a research could run; which technology is the policy's choice.  With `research_switch`,
  switching while a research runs stays optional.  Why: in the policies of the default MDP that
  collapsed under the first recipe of `docs/PPO.md`, research stopped at about 37 of 47
  technologies with the packs for the next ones in stock.  The critic rates the state with a
  research running below the idle state just before (late technologies are mostly seen running
  while they are stuck), so every start of a late research gets a negative advantage and its
  probability erodes (`docs/PPO.md` section 12).
* **`force_launch`** (`--force-launch`): while a rocket is ready, LAUNCH is the only valid
  action, also when `force_research` would force a research.  A launch ends the game, its advantage is the reward minus the critic's value of the
  ready rocket, and a critic slightly too high there teaches the policy to wait.
* **`craft_cap`** (`--craft-cap`): a hand craft is valid only while its product is below the
  stock cap at which machines stop producing it (`MacroCodec.caps`).  Tested against the drift
  of `docs/PPO.md` section 12 (policies hand-crafting items the stockpile holds by the hundred);
  it made the policy busier elsewhere and is not part of the recipe.
* **Fingerprints**: the hashed blob contains each flag that is set.  `force_research`:
  `73a7c7d7fb64` peaceful, `86dc2d93fb5d` with `defence`, `cefad6daca3a` with `research_switch`;
  `force_research` + `force_launch` (the recipe): `ef959eda916d` peaceful, `91479358c4a4` with
  `research_switch`, `07ab34453fcf` with `defence`.  `summary()` shows `+force-research`,
  `+craft-cap`, `+force-launch`.
* **`craft_ticks`** (`--craft-ticks N`; not a mask rule): the game ticks a CRAFT decision lasts,
  30 by default.  The craft is queued and runs as before; only the time until the next decision
  changes, in both backends (`MacroSpec.action_duration` is where each takes its durations from).
  With 120, the duration of a BUILD, no decision but a RESEARCH start is shorter than two
  seconds (without `builder_jobs`: with it, BUILD, REMOVE and CONNECT issues last 30 ticks (`DUR_ISSUE`) whatever `craft_ticks` is, the two settings were not designed together and the combination is untrained), so the half-second craft cannot serve as a filler that multiplies the decisions of a
  game (`docs/PPO.md` section 12, finding 7: no run collapses with it, and the games are
  slower).  Vocabularies, mask and observation are unchanged; the timing is another MDP, so any
  value but 30 enters the fingerprint (`d1e413eae47d` for the recipe's flags with 120), and
  `summary()` shows `craft-ticks=120`.  It is not one of the flags a checkpoint may be trained
  on with.  `trace.VARIANT_AXES` has a `craft_ticks` row with the values 30 and 120 (so trace headers, `spec_flags` and `spec_for_trace` round-trip it, and `scripts/audit_trace.py` reads such traces; 192 variants).  `to_json()` carries `craft_ticks` only when it is not 30, so the JSON of every other spec is what it was.
* **Checkpoints**: a policy of the same MDP with fewer of these flags has the same network and
  observation, so `train_macro --resume ... --force-research` (or the others) trains it on with
  more of them (its new checkpoints carry the new fingerprint); any other mismatch is refused.
* The scripted strategist plays these variants: when the mask forces research and its own rule
  declines every offered technology, it takes a valid research instead of WAIT.
