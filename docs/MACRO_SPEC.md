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
       (`MacroCodec.caps(machines)`: `max(cap_base, 120 s x full-speed consumption)`); above the cap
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
* Oil-well yield decays slowly in the game; the simulator uses a constant yield.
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
  envs leave both out so that returns stay comparable.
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
(`macro_logistics.lua`), a BUILD still takes a flat 120 ticks and places a machine from the
stockpile, exhausted drills still move for free, trees and rocks are still cleared for free,
and the character is still the indestructible, never-walking stockpile.  The measured features
of this section are zero in both backends, so the variant's observation carries no information
beyond the default's.  Such a game is a launch under virtual logistics and must be reported as
one (CLAUDE.md); the flag changes the vocabulary, the observation and the reward bonuses, not
what is simulated.

* **Stages.**  `LOGISTICS_STAGES` = inserters, belts, robots, each including the earlier ones.
  **Only `"inserters"` can be selected today** (`LOGISTICS_SELECTABLE`; the CLI offers
  `none|inserters`): the constructor refuses `"belts"` and `"robots"` with "not available yet",
  because their waves have not landed and their fingerprints will change when `CONNECT`
  arrives.  Their vocabulary code stays and is covered by tests through the private
  `MacroSpec(..., _unlanded=True)`.  The vocabulary adds only what the rocket's closure does not
  reach, as a short list of item *names* (`LOGISTICS_ITEMS`, the way `DEFENCE_ITEMS` is);
  everything else comes from `GameData`: recipes, ingredients, assembler kinds, hand recipes,
  and the technologies, which are *derived* - those of the game's data that unlock a stage's
  items (any already in the default list add nothing; prerequisites follow from the closure).
  Construction raises `ValueError` when a listed item cannot be made in the installed game.

  | `logistics` | adds items (and what they pull in) | adds technologies | items | kinds | techs | hand | actions | obs |
  |---|---|---|---|---|---|---|---|---|
  | `None` | - | - | 61 | 116 | 47 | 36 | 203 | 810 |
  | `"inserters"` | burner-, long-handed, fast inserter | `fast-inserter` | 64 | 122 | 48 | 39 | 213 | 2141 |
  | `"belts"` | (not selectable) + underground belt, splitter, pipe-to-ground | none new | 67 | 128 | 48 | 42 | 222 | 2237 |
  | `"robots"` | (not selectable) + roboport, construction and logistic robot, five chests (and `steel-chest`, an ingredient) | `construction-robotics`, `logistic-robotics`, `logistic-system` | 76 | 146 | 51 | 51 | 252 | 2534 |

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
  change of slice F's files that goes with the executor slice (slice E), recorded in `docs/LEDGER.md`.  **Masks are the
  default rules**: BUILD does not yet ask for a bill of connection items, and a busy builder
  masks nothing.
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
* **New `RawObs` fields** (`LOGISTICS_FIELDS`; shapes with `K` kinds, `I` items; **all zero =
  "not measured"** in every spec, the default included, in both backends; none is read by a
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
  dynamics).  `RealBackend.raw()` takes any key named like a field from `self._obs[i]`; slice E
  fills those keys from its own job and counter parsing.  **Today `_parse` never produces those
  keys, so every field reads zero in the real backend until slice E lands.**  A value of the
  wrong size raises `BridgeError` naming the field and both sizes.  If the observation string
  itself must grow, `_SCALARS` / `_parse` need an owner-assigned change, since slice F owns them;
  they are unchanged here (vector fields such as `[K, 5]` cannot go into `_SCALARS` anyway).  A
  game test (`test_the_logistics_variant_plays_in_the_real_game_with_unmeasured_features`) pins
  that the fields are zeros there and that the mod accepts the variant's vocabulary.
* **CLI.**  `--logistics {inserters}` in `scripts/play.py` and `scripts/eval_real.py`,
  `--logistics {none,inserters}` in `train_macro` (`none` returns a resumed run to the
  default).  The scripted strategist plays the variant (it ignores the new items and features),
  but `scripts/audit_trace.py` and `trace.py` know only the four default specs (slice G).

**Design choices of this slice**, with the rulings recorded:

1. *No `REMOVE` or `CONNECT`, and no mask clauses, in this slice* (accepted; `CONNECT` is wave 2,
   `REMOVE` and the bill-of-materials mask follow with slice E, see the Actions bullet).
2. *Only `"inserters"` is selectable* (ruling of the project manager): `"belts"` and `"robots"`
   would invite misreading.
3. *Field set and normalisation* are this slice's reading of design section 3.4.
4. *`fast-inserter` is researchable in stage 1* (accepted).
5. *`_SCALARS` and `_parse` are left alone* (accepted): the executor sends none of the fields.
6. *The technologies of a stage are derived from the game's data* (no hand-written list).

## 11. Mask-only variants: `force_research`, `force_launch`, `craft_cap`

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
* **Checkpoints**: a policy of the same MDP with fewer of these flags has the same network and
  observation, so `train_macro --resume ... --force-research` (or the others) trains it on with
  more of them (its new checkpoints carry the new fingerprint); any other mismatch is refused.
* The scripted strategist plays these variants: when the mask forces research and its own rule
  declines every offered technology, it takes a valid research instead of WAIT.
