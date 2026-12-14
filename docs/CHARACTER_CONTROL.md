# Controlling the character: walking, reach, placing, mining, fighting

Status: scope, written 2026-12-10 on `master` `a308bc0`. It changes no code and decides nothing. It is the companion of
`docs/LOGISTICS_RECONCILIATION.md`: that document says what has to be built and moved for real, and this one says how a learned
agent could do the building, carrying and fighting with its own body, under the game's own rules of movement, reach and combat.
The logistics scope is `docs/LOGISTICS_RECONCILIATION.md`, published beside this file. Code, runs and documents marked *local* below
(the branches `local/scopes` and `local/logistics-overlay`, and the sections `docs/SIM.md` 12.4, `docs/MACRO_SPEC.md` 10.10 and
`docs/EXECUTOR.md` 15.11-15.12 that live there) are on Skytlz's local branches and are not part of `master`.
Labels as there: **[measured]**, **[derived]**, **[designed]**, **[guess]**, **[unverified]**. Game facts come from the 2.1.25 dump,
`tools/apidoc.py`, and the game probes of `tests/test_probes_real.py` (slice E0, `docs/LEDGER.md` 2026-12-02).

Ownership (`CLAUDE.md`): the arena and its levels, skills and the job protocol in the mod are Yunushan's. PPO, the training recipe,
the simulator core and real-game evaluation are Skytlz's. `spec.py` is shared. Section 9 assigns each step.

## 0. Summary

1. **The character is already driven through the game's own controls, by a script.** The real builder (slice E3, `--real-builder`)
   walks the character by setting `walking_state` every tick along a path from the game's pathfinder. It mines trees and rocks with
   `selected` + `mining_state` at the game's own mining time, and it places only where the character's own
   `LuaControl.can_place_entity` allows (reach to the entity's box edge, 10 tiles, plus collision) (`docs/EXECUTOR.md` 15). The game
   probes showed that a character with no player can be steered in closed loop **from Python every 5 ticks**. It walks at the
   prototype's 0.148 tiles per tick, crafts while walking, and leaves a corpse that holds everything it carried. No player can be
   created on a headless server (`docs/LEDGER.md` 2026-12-02). The probes of 2026-12-10/11 (section 9.1) settled the rest. A
   character without a player **shoots** at the gun's own rate and damage. It **picks up** items, **drives** a car, and **wears
   armour** whose equipment works: the exoskeleton, the shield, laser defence, and personal-roboport robots that build, deconstruct
   and **repair**. Its **corpse** is recovered by mining it within reach. It **cannot repair by hand**: `repair_state` works only
   for a character with a player (and only with the repair packs in the player's cursor), so repairs come from robots.
2. **What "PPO controls the character" should mean.** A learned **body policy** acts every 5-10 ticks through the same primitive
   controls a player's inputs map to: walk in one of 8 directions; place an entity at a position within reach; mine the entity under
   the cursor; put into or take from an entity within reach; shoot; craft. The game enforces every rule: movement physics and
   collision, reach, mining time, gun range, cooldown and ammunition. The same interface serves the scripted body that exists today,
   so a learned piece replaces a scripted one by rule 3.7.1 of `docs/LEARNED_LOGISTICS.md`, as every other piece does.
3. **Keep the hierarchy. Do not make one flat policy that controls everything.** At one decision per 5 ticks a 4-hour game is about
   177 000 decisions **[derived]**, against the strategist's 3 000-9 000 today. In the comparable game the only success from raw
   controls needed 70 000 hours of video and 720 GPUs for 9 days (VPT, `docs/RELATED_WORK.md` 2). The strategist keeps deciding what
   and when. A job (BUILD, CONNECT, and a new CLEAR) gives the body a goal of one to three minutes, and the body decides how to move,
   stand, place and fight. That is a horizon of 100-2 000 body steps: an Atari-sized problem, not a whole-game one.
4. **Where learning the body pays, and where it does not.**
   - **Long walks**: the game's pathfinder is optimal on a static map. A learned navigator can at best match it, so it stays scripted
     (Yunushan's decision of 2026-12-02: "character steering uses the game's own pathfinder").
   - **Standing and placing with reach**: where to stand so that a job's placements are all in reach, and in what order. This is
     entangled with what is being built. It is the natural first learned body skill: arena levels 4 and 5 with the character starting
     20-40 tiles away and placements masked by the character's real reach.
   - **Combat**: it is reactive, and the game punishes slow reactions. Biters outrun the character (0.20-0.24 against 0.15 tiles per
     tick). Small worms outrange both the submachine gun and the gun turret (25 against 18). Spitters (range 13-14) can be outranged by
     the submachine gun (18) but not outrun (0.165-0.185 tiles per tick).
     **This is where a learned controller can beat a script.** Nothing in the repo fights with the character today: the executor has
     "no action against nests" (`docs/EXECUTOR.md` 11.7).
5. **Training happens in the real engine, in arenas, like the micro environment.** Each arena gets one character. Every 5 ticks all
   arenas are read, the policy acts, and the server runs 5 ticks. From the micro environment's measurements, **[derived]** about 250
   body steps per second per server at 256 arenas, so about 60 000 agent-steps per second per server, before larger observations and
   enemies are added (**[guess]** until measured). That is enough for 10^7-10^8 steps in hours. A GPU body simulator is an option only
   if this measurement fails.
6. **Combat at the strategist level** is one new verb in an opt-in setting: `CLEAR` (attack the nearest nest group inside the
   pollution cloud). The scripted baseline is **turret creep** (place gun turrets just out of the spawners' reach, load them, advance).
   It does real damage through the game's own turrets. The character's own gun works as well (probe of 2026-12-10) and adds to them.
7. **New things the PPO code needs** (Skytlz's area): factored action heads (walk and hand at the same time: a player walks and
   shoots, walks and builds), an encoder for an egocentric window plus a list of units, and possibly frame stacking. Today's policy has
   one masked categorical head over an MLP (`factorio_rl/agent/distributions.py`, `model.py`).
8. **Order** (section 9): probes, then a unified body interface, then the body arena engine, then B1 walking (a test of the control
   loop), B2 reach placement (the first replacement candidate), combat arenas, CLEAR in the strategist and the threat model, and
   learned replacements judged on real games.

## 1. The body today

### 1.1 The scripted body (real builder, `docs/EXECUTOR.md` 15)

| primitive | how it runs in the game | measured |
|---|---|---|
| walk | the planner's polyline (solver grid, true boxes of trees and own entities), `walking_state` set every tick from an `on_tick` handler in the mod; a stuck detector, then mine what blocks | walks end 2-3 % faster than planned; 150 of 150 forest jobs clean after the reach fix (15.8) |
| reach | the game's own rule: `LuaControl.can_place_entity` (reach to the nearest point of the box, 10 tiles, plus collision) and `can_reach_entity` for mining (resource reach 2.7 to the box) | 0 adjust walks after switching from centre distance to the game's rule (15.2) |
| place | `can_place_entity` of the character, wait `place_ticks` (a charged 30 ticks, **not** game physics), check again, `create_entity`, item taken from the inventory | 30 ticks per placement by construction (15.2) |
| mine | `selected` + `mining_state` until the game removes the entity | tree 66 ticks, big rock 241, ore 121 per unit (E0) |
| craft | `begin_crafting` | continues while walking (E0) |
| take, give | cost ticks only: the stockpile is the character's own inventory (`inventory_bonus`) | n/a |
| repair | impossible by hand: `repair_state` does nothing without a player (E0, `docs/EXECUTOR.md` 11.6; again in probe 5 of 9.1, with the packs in its cursor and the target selected). Personal-roboport robots repair for it (9.1) | n/a |
| shoot | not used by the executor yet. Probed 2026-12-10: `shooting_state` (`shooting_enemies`, or `shooting_selected` with `selected`), written once or every tick | rounds per second exactly 60 / the gun's cooldown; damage as in the dump (section 6.1); the gun's range applied; walking slowed by the gun's `movement_slow_down_factor` |
| die | the character is indestructible (`destructible = false`). A corpse holds main, armour, gun and ammunition inventories and can be recovered by `mine_entity`; nothing respawns by itself (E0) | n/a |

### 1.2 Game facts the body faces **[measured]** in the dump

| | value |
|---|---|
| character | 250 health, heals 0.15 per tick; running speed 0.15 tiles per tick (0.148 measured with `walking_state`); collision box 0.4 x 0.4; reach and build distance 10; resource reach 2.7; mining speed 0.5; 80 inventory slots; item pickup 1, loot pickup 2 |
| guns | pistol: range 15, cooldown 15 ticks, no technology. Submachine gun: range 18, cooldown 6, `military` (10 red). Shotgun: range 15, cooldown 40, `military`. Rocket launcher: range 36, cooldown 60, `rocketry` (needs military science). Flamethrower: range 15 |
| ammunition | firearm magazine 10 rounds x 5 physical; piercing 10 x 8 (`military-2`) |
| damage per second **[derived]** | pistol + firearm 20; submachine gun + firearm 50, + piercing 80 (before resistances and damage research) |
| enemies | small biter 15 hp, 0.20 tiles/tick, 7 physical per bite; medium biter 75 hp, 0.24, 15; big biter 375 hp; small spitter 10 hp, range 13; medium spitter 50 hp, range 14; spawners 350 hp; worms: small 200 hp range 25, medium 500 / 30, big 1 500 / 38, behemoth 3 000 / 48 |
| gun turret | range 18, cooldown 6, up to 10 magazines from an inserter |
| armour | light (no technology), heavy (`heavy-armor`, 30 red), modular with a small equipment grid (`modular-armor`, 100 red+green), power armour (medium grid) |
| equipment | personal roboport (50 red+green+blue), exoskeleton (50 red+green+blue), energy shield (150 red+green+military) |
| car | `automobilism` (100 red+green; prerequisites `logistics-2` and `engine`, both in the default closure) |

What follows from the table **[derived]**:
- A spawner takes 7 seconds of submachine-gun fire with firearm magazines: 70 rounds, 7 magazines.
- The character cannot outrun any biter on foot.
- A small worm outranges both the submachine gun and the gun turret, so it is killed by turrets that it shoots at first (turret
  creep), by tanking its damage with armour, or by rockets from the late game.

## 2. What controlling a real character means

A player's inputs, the Lua control each one maps to, and whether it works for this repo's character, which has no player:

| player input | effect in the game | Lua control | works without a player? |
|---|---|---|---|
| WASD | walk in 8 directions at the character's speed, sliding along trees | `LuaControl.walking_state` | **yes** (E0; closed loop from Python every 5 ticks) |
| click with an item in the cursor | build at the cursor within 10 tiles, item taken from the inventory | `LuaControl.can_place_entity` + `LuaSurface.create_entity` + remove the item | **yes** (E3), but the 30-tick placement time is charged by the executor, not by the game |
| hold right click | mine the selected entity, or the ore under the cursor | `selected` + `mining_state` | **yes**, selected entity within reach (E0) |
| ctrl-click, shift-click | put items into an entity, take them out | `LuaControl.insert`, `remove_item`, entity inventories, `can_reach_entity` | the calls work; the reach check is the executor's to apply (**[designed]**) |
| R | rotate | `LuaEntity.rotate` | yes (API) |
| open an entity's window, set a recipe, filter or schedule | change settings within reach | `set_recipe`, filters, `get_schedule`, ... | the calls work; the reach check is the executor's to apply (**[designed]**) |
| C (craft) | hand-craft queue, runs while walking | `begin_crafting` | **yes** (E0) |
| space / click on an enemy | shoot the nearest enemy, or the selected target, with the selected gun | `LuaControl.shooting_state` (`state`, `position`) | **yes** (probe of 2026-12-10, section 9): both states, written once or every tick |
| F | pick up items from the ground | `picking_state` | **yes** (9.1): within 1 tile, every such item in one tick, also while walking; items flagged as loot are taken within 2 tiles without it |
| repair pack on an entity | repair | `repair_state` | **no** without a player (E0; 9.1). With a player it works only with the target selected and the packs in the cursor (9.1). Robots of a personal roboport repair for a player-less character (9.1) |
| enter a vehicle, drive | car, tank | `LuaControl.riding_state`, `driving` | **yes** (9.1): `driving = true` within 3 tiles; `riding_state` holds when written once |
| armour, equipment | wear armour; equipment in its grid works by itself | armour inventory, `LuaEntity.grid`, `LuaEquipmentGrid.put` | **yes** (9.1): exoskeleton, shield, laser defence and personal roboport all work |
| respawn | a new body at the spawn after a delay | none for a body without a player | **no**: the executor must create a new `character` (designed in `docs/LEARNED_LOGISTICS.md` 2.5). The corpse keeps every item and is recovered by mining it within reach (9.1) |

**The rule this scope proposes** **[designed]**: every body action, scripted or learned, goes through these controls, with the game's
checks where the game has them (movement, `LuaControl.can_place_entity`, `can_reach_entity`, mining, guns) and the executor's checks
where the game leaves them to the GUI (reach for insert, take and settings). What the game does not charge (the time of a click) is
charged by an explicit rule, named in every result (section 7.3). A body action never teleports, never acts beyond reach, and never
takes an item it does not carry.

## 3. Architecture

### 3.1 Four levels

```
STRATEGIST (exists)      what and when: WAIT | MINE | CRAFT | BUILD(kind) | RESEARCH | LAUNCH
     |                   (+ REMOVE, CONNECT, and CLEAR in an opt-in combat setting)
     v  a job with a goal and a budget (1-3 game minutes)
JOB PLANNER (scripted)   what to place and where: cell, row or run layout, a nest target   (logistics scope; learned later)
     v  goal: placements still to make, things to mine, a target to destroy, items to deliver
BODY (scripted now, learned piece by piece)   every 5-10 ticks: walk direction  x  hand action within reach
     v  walking_state, can_place_entity + create_entity, mining_state, insert/take, shooting_state
REAL GAME                physics, reach, mining time, damage, death
```

The body is a new row group in the executor's piece table (`docs/SCRIPTED_EXECUTOR.md` 7.1). Each row is `scripted` or
`learned:<hash>`, and every result prints it:

| piece | scripted today | learned candidate |
|---|---|---|
| `locomotion` (long walks) | `request_path` + steering | none planned (the pathfinder is optimal) |
| `stand_and_place` (where to stand, in what order to place within reach) | trips solver (slice K) + E3 | body policy B2 (section 5) |
| `clearing` | E3 mining of trees and rocks in the way | B3 |
| `hauling` (take, carry 80 slots, deliver) | trips solver, then R3 housekeeping | B4 |
| `combat` | none; turret creep to be written (section 6) | B5-B7 |

### 3.2 Why not one flat policy at the level of controls

* **Horizon.** A 4.1 h game is 885 000 ticks. At one action per 5 ticks that is 177 000 decisions **[derived]**. The strategist's
  credit assignment already struggles at 3 000-9 000 (the drift work of `docs/PPO.md` 12).
* **Throughput.** Body control needs the real engine (the simulator has no geometry), and a whole game in the real engine takes
  minutes. The strategist trains on 10^8 decisions in the simulator. A flat controller would have to train on whole real games.
* **Evidence.** `docs/RELATED_WORK.md` 2: MineRL's top teams all used hierarchy and pruned actions; VPT needed 70 000 h of video;
  Factoriax's flat PPO over a whole map learns to gather and craft but never arranges a working layout.

The hierarchy keeps every existing result (the strategist, its simulator, its checkpoints) and puts the body where its horizon is
short.

### 3.3 One expert per part of the game (Skytlz, 2026-12-10)

Skytlz's direction is a learned expert for each part of the game rather than one PPO that knows everything. The levels of 3.1
already have that shape:

* **The experts** are separate PPO policies. Each has its own observation, action space, reward, training ground and checkpoint:
  the strategist (simulator), one body policy per piece row of 3.1 (body arenas), and the logistics skills of
  `docs/LOGISTICS_RECONCILIATION.md` (micro arena). Each replaces its scripted piece only by rule 3.7.1, so the piece table is the
  list of experts, and every result prints which ones ran.
* **The gate** is the strategist. Its choice of verb (BUILD, CONNECT, CLEAR, ...) starts a job, and the job type names the expert
  that runs it. The gate is learned (it is the strategist's PPO), but it picks one expert at a time, by job type, rather than
  blending several.
* **Why not a soft mixture in one network** (a gating network that weights the experts' outputs, as in MoE layers): the experts'
  action spaces differ (macro verbs, a 21 x 21 reach grid, a router's moves), so their outputs cannot be blended. Their clocks
  differ too (a strategist decision covers 1-3 game minutes, a body step 5-10 ticks). One network would also tie every expert's
  checkpoint to every other's. A learned soft gate is worth trying only inside one part, where the experts share an action space:
  for example a building body and a combat body behind the one body interface, or phase experts inside the strategist
  (**[open]**).

## 4. The body policy

### 4.1 Observation **[designed]**

* **Planes**, egocentric, 48 x 48 tiles centred on the character (a player's screen at default zoom is wider, but 48 covers
  reach plus the approach), one tile per cell. Terrain (water, cliff, unbuildable), trees and rocks, own entities by class, belts and
  pipes with direction, resources, the job's goal (placements still to make as a layout plane, or the target region), and the
  reach mask from `LuaControl.can_place_entity` for the item in hand. These are `planes.lua` planes, re-centred.
* **A unit list**, up to 32 nearest enemy units, spawners and worms within 32 tiles: relative position (sub-tile), velocity, health,
  type, and whether it is attacking. Combat needs sub-tile positions and velocities that a tile plane loses. A small set encoder
  (attention over the list) is the usual remedy.
* **Scalars**: health, ticks since the last damage, ammunition per type in the gun slots, gun cooldown, the hand-craft queue, the
  inventory counts of the job's items, the job's time used and budget, the character's sub-tile offset.

### 4.2 Actions **[designed]**

Two heads per step, because a player does both at once:

| head | choices |
|---|---|
| walk | stop, or one of 8 directions, held for the step's ticks |
| hand | none; place (entity of the job's kit, dx, dy, direction) on the 21 x 21 reach grid, masked by `LuaControl.can_place_entity`; mine (dx, dy), masked by `can_reach_entity`; insert or take (item slot, target) within reach; shoot (nearest enemy, or one entry of the unit list), masked by gun, ammunition and range; done |

The hand head is a flat categorical like the micro environment's `channel x H x W` space. At 21 x 21 with about 12 placement
channels, plus mine, transfer and shoot, it has about 6 000 actions.

**Built (step 3, 2026-12-10, local branch `local/scopes`).** `agent/factored.py` is the factored masked categorical: each head is a
masked categorical of `distributions.py` (unchanged), and the joint log-probability and entropy are the sums over the heads. The
trainer, the rollout buffer and the checkpoints are unchanged as well: the mask is the heads' masks side by side, and the action is
**one integer**, the heads' choices in mixed radix (walk most significant), not two stored actions. `agent/body_model.py`
(`BodyActorCritic`) is the encoder and the heads: a convolution stack at full resolution over the planes, with two coordinate
channels; a set encoder over the unit list (per-unit MLP, mean and max over the valid rows, padding never counts); the scalars; an
MLP trunk for the policy and one for the value. Each head has flat choices read from the trunk, spatial choices read from the
convolution map at the reach-grid cells (biased per channel by the trunk), and pointer choices, one per unit row. `PPO(env, cfg,
model=BodyActorCritic(...))` trains it, and `Policy.load(path, model=BodyActorCritic.from_config)` loads it. `Policy.probs`
refuses it with a clear error, since the heads are not one categorical. Results in 9.2.

Known limits of this first version:

* **The heads are independent given the observation**: the hand cannot depend on the walk chosen in the same step. An
  autoregressive hand head (conditioned on the walk) is the fix, if B2 needs it.
* **The per-head masks cannot express a constraint on the pair**, for example "mine only while standing" or "do not walk into
  the cell placed on". The environment resolves such a pair by its own rule (the toy cancels a move into the cell placed on in the
  same step).
* **A spatial head chooses by what is on the map.** The trunk reaches its logits only as one bias per channel, the same for every
  cell. A walk head built as a spatial head on the 3 x 3 neighbourhood did not learn in the toy (success 0.29, against 0.99 for a
  walk head read from the trunk), because the goal's direction was a scalar. Whatever a spatial choice depends on must be a plane
  (the layout plane for placing is one), or the head needs a per-cell term from the trunk.

### 4.3 Control rate

Every 5 ticks for combat: the submachine gun fires every 6 ticks, and a biter moves 1-1.2 tiles in 5 ticks. Every 10 ticks for
building. The probes showed that closed-loop steering from Python every 5 ticks works under the bridge's paused stepping.

### 4.4 Rewards (no shaping beyond what the game measures)

| skill | reward |
|---|---|
| building (B2-B4) | the job's own outcome, as the arena levels and `logi-job` already measure it: the cell or row works (flow at the sink against the ideal), minus game time and items spent (`docs/LEARNED_LOGISTICS.md` 3.2) |
| combat (B5-B7) | spawners and worms destroyed, minus deaths (a large constant), minus ammunition and turrets lost at their raw-material value (`GameData` weights), minus time |
| walking (B1) | arrival, minus time |

## 5. Training: the body ladder, in the real engine

The arenas are the micro environment's (`docs/MICRO.md` Part II) with one addition: a character per arena, created by
`create_entity{name="character"}`, as the probes do. All arenas of a server share one clock, so a body step is: read every arena's
observation, act, run 5-10 ticks.

**Throughput** **[derived]** from the micro environment's measurements: level 1 ran 13 224 random episodes/s on 4 servers x 256 arenas,
3 600 ticks each, which is about 46 000 ticks/s per server. Two step calls cost 6.7 ms per 256 arenas (`docs/MICRO.md` 6). A body step
is one call plus 5 ticks: about 3.5 ms, or about 280 steps/s per server and 70 000 agent-steps/s per server at 256 arenas. Characters,
biters, a larger window and the unit list will cost more (**[guess]**: 2-5 times). The observation must be sent as deltas: replies over
4 kB cost 41 ms until `TCP_QUICKACK` was re-armed (`docs/MICRO.md` 5). **Measuring this is step 3 of section 9**, and it decides
whether a GPU body simulator is ever needed.

| level | task | baseline (scripted) | gate to enter a real game (rule 3.7.1 entry) |
|---|---|---|---|
| **B1 walk** | reach a goal 10-60 tiles away through trees, rocks, water and own entities, sampled from real map statistics (forest densities 0.15-0.5 as in `scripts/measure_jobs.py`) | `request_path` + steering (E3) | median ticks within 5 % of the baseline, stuck rate no higher. A test of the control loop and the encoder, **not** a replacement candidate |
| **B2 stand and place** | arena levels 4 and 5 (the inserter cell, the powered cell) with the character starting 20-40 tiles away; placements masked by its reach | trips solver + E3 (plan the stands, walk, place) | the level's success rate (90 %), and job ticks no worse than the baseline's |
| **B3 clear and build** | B2 on a forest site | E3 clearing | as B2, plus mining time no worse |
| **B4 haul** | carry a job's bill from store chests to a site within 80 slots; refuel and restock (R3 housekeeping) | trips solver (K) | courier ticks per delivered item no worse |
| **B5 hold a point** | small biters arrive in groups at a structure; pistol or submachine gun, firearm magazines | turrets placed by the battery planner | survival and structure health no worse at no more ammunition |
| **B6 clear a nest** | 1-3 spawners and 0-2 small worms; submachine gun, piercing rounds, 4-8 gun turrets in the inventory | **turret creep** (section 6.2) | spawners destroyed, deaths and items spent no worse |
| **B7 evolution** | B6 with medium biters and spitters (evolution 0.2-0.5): engaging spitters from beyond their range | turret creep | as B6 |

Curriculum tools as in `docs/LEARNED_LOGISTICS.md` 4.2: reverse curriculum from the baseline's trajectory (start close to the goal,
then farther), demonstrations from the scripted body with a KL leash, and procedural arenas. **Combat arenas contain biters.** The
owners decided on 2026-12-02 that the arenas have no biters, for arenas that teach factory building, so a combat family needs their
agreement (owner question Q2).

## 6. Combat in detail

### 6.1 What the game allows (from 1.2)

* **Defending** (B5): biters come to the character, which cannot outrun them. Standing behind turrets and shooting is the whole
  tactic. Turrets do most of it today without the character.
* **Clearing nests** (B6): a biter spawner has 350 hp, heals 0.02 hp per tick and resists physical damage (2 flat, then 15 %).
  A firearm magazine round does 5 - 2 = 3, times 0.85 = 2.55 to it. The probe measured that number: 20 rounds in 120 ticks took
  48.56 hp, against 20 x 2.55 - 120 x 0.02 = 48.6 expected. So a submachine gun (10 rounds per second) kills a spawner in about
  14 s and 15 magazines. With piercing rounds (8 physical, 5.1 a round) it takes about 7 s **[derived]**, and the physical-damage
  research shortens both. All the while, the biters the spawner sends come at the character. Worms (range 25)
  outrange the gun and the turret. Turret creep works because turrets out-damage a small worm while it shoots at them, and because
  they can be placed faster than it kills them. **[unverified]** in this repo: no game was played with the character attacking.
* **Armour changes the fight** (9.1). Power armour mk2 resists physical damage by 10 flat and then 40 %, so a small biter's bite
  (7) does 0.12 to it. The energy shield takes what the armour lets through, and health only takes what the shield cannot. Personal
  laser defence killed three small biters with no action from the character. Heavy armour (6 flat, 30 %) leaves 0.7 a bite:
  the character's healing outlasted five small biters for 2 400 ticks (lowest health 136). Armour is a strategist-level lever
  for combat as much as the gun is.
* **Range, not speed**: every unit in the table is faster than the character on foot (0.165-0.24 against 0.15 tiles per tick), so
  retreating does not shake them off. Shooting slows the character further, by the gun's `movement_slow_down_factor`: 0.7 for the
  submachine gun, 0.2 for the pistol, 0.8 for the rocket launcher, 0 for the shotguns (dump). The probe measured 5.16 tiles in
  120 ticks while firing the submachine gun, against 17.81 without firing (0.29 of the speed; 0.3 predicted).
* **The aim position picks the target**: in the probe, a character firing `shooting_enemies` at a spawner's position put all
  50 of its rounds into the spawner while a biter that the spawner sent bit it for 49 hp. Aimed at its own position, it shot the
  three biters coming at it and killed them with 9 rounds (3 each, 15 hp at 5 a round) before any reached it. An unarmed control
  died to the same three. The body's shoot action therefore names a target (section 4.2) rather than "shoot". Against spitters the character can hold distance: they stop at 13-14 tiles to spit, and the
  submachine gun reaches 18. Against biters it can only hold its ground, behind turrets where possible. The exoskeleton and a car
  change this late.

### 6.2 Scripted baseline: turret creep **[designed]**

1. Target: the nest group nearest to the base inside the pollution cloud (the real backend reads spawners with
   `find_entities_filtered`; the map is charted by radar).
2. Walk, by the pathfinder, to a stand 20-22 tiles from the nearest spawner and outside worm range where possible.
3. Place 4 gun turrets in a square within reach, insert 10 magazines into each, wait while they fire. Shoot with the character's gun
   at what comes, aimed at the nearest unit rather than at a spawner (the aim position picks the target, 6.1).
4. When the nearest structures are dead, pick up the turrets (mine them; their ammunition comes back with them), advance 10 tiles,
   repeat. Retreat to the base when health falls below a threshold or magazines run out.
5. Stop when the group is destroyed, the budget ends, or the character dies (respawn, corpse recovery: `docs/LEARNED_LOGISTICS.md`
   2.5).

Every step uses the body interface, so the damage is the game's own (turrets fire by themselves). Turret creep stays the baseline
even though the character can shoot: four turrets have the submachine gun's cooldown and range (dump) and fire four times as many
rounds, and they do not slow the character down.

### 6.3 The strategist's side **[designed; built locally 2026-12-11]**

**Built locally (2026-12-11, `local/scopes`).** The proposal is issue #66; this is the parallel build, `docs/MACRO_SPEC.md` 10.10 (local). It
differs from the design below in two ways: the turrets are placed by script (the body is held), so the mask has no idle-builder
clause; and CLEAR lasts a fixed game minute (`DUR_CLEAR`) instead of running as a job beside the strategist.
* **Real game.** The scripted job is `macro_clear.lua`; it clears a planted group in a real-game test, and runs in the
  strategist's games by `real_threat.py --clear`.
* **Simulator.** `threat.clear_job` decides a CLEAR from the nests of `SimConfig.nests`.

* **Verb.** `CLEAR`: attack the nearest nest group inside the pollution cloud. It is an opt-in setting (`combat`) with its own
  fingerprint, registered in `spec.JOB_SETTINGS`. The mask requires the bill (at least 4 gun turrets, 40 magazines, or a gun and
  ammunition), a charted nest within a distance, and an idle builder (the body does one job at a time; option ii of
  `docs/LEARNED_LOGISTICS.md` 3.3).
* **Features.** Nests and worms inside the cloud (count, nearest distance), the character's health and armour, death count and the
  respawn timer (already designed), evolution (exists with `defence`).
* **Simulator (Skytlz).** `sim/threat.py` must carry nests as state: count and distance inside the cloud, how much of the pollution
  they absorb, and how the attacks they send scale. **Built 2026-12-11 on `local/scopes`:** nest groups as state
  behind the opt-in `SimConfig.nests` (docs/SIM.md 12.4, local), calibrated the same day on 32 real games with biters (the start groups,
  658 expansions, the nests' intake), and reworked the same day after real CLEAR games: each spawner inside the cloud takes in
  pollution by its distance, each group gathers its own attack groups (1-10 minutes, at most 200 units: the game's settings),
  expansions found groups near and far, and `threat.clear_job` is the hook of a CLEAR. **Checked** against 14 pairs of real games
  with and without CLEAR (scripted strategist, enemies on): after a clear the next attack came 2.0 times later and the attack units
  fell to 0.29 of the control games (medians). Driven by the real games' own pollution the model gives 0.21 of the units, and the next
  attack 4.3 times later (too late). With the simulator's own factory, which pollutes about 1.4 times the real one, the drop stays weak
  (0.78): that is the factory's calibration, not the nests' (docs/SIM.md 12.4, local). The duration table's
  combat row and the death event below are not built. A CLEAR job draws its outcome from a combat row of the duration table: success,
  duration, items spent, deaths. It removes nests on success, and expansion adds them back at the fitted rate. The table is fitted
  from the job log of real CLEAR jobs, scripted first, then learned. The character's death becomes a simulator event (planned as
  item 6 of `docs/LEARNED_LOGISTICS.md` 2.5).

## 7. Placing with reach, in detail

### 7.1 The reach rules (measured in this repo)

* Placement: `LuaControl.can_place_entity` of the character applies reach to the nearest point of the entity's box (10 tiles) and
  collision together. `create_entity` ignores reach, so a body must never call it without that check (`docs/EXECUTOR.md` 15.2).
* Mining: `can_reach_entity`; resources and trees within 2.7 of the box (probed at 2.699 against 2.703).
* GUI actions (insert, take, set a recipe, set a filter) have no game check for a script. The body interface applies
  `can_reach_entity` to them (**[designed]**). Today `take` and `give` cost ticks only, which is the `inventory_bonus` abstraction.

### 7.2 Where to stand

A job of 6-30 placements spread over a cell or a row needs a few stands, each covering the placements within 10 tiles of it, and an
order. This is a covering and ordering problem that the trips solver (slice K) solves today by rule. In B2 the body policy learns it
from the outcome (job ticks and flow), together with the walking between stands. It decides the builder's own work in a job:
in the 112 real-builder jobs of 8 `master` games, stone-furnace cells next to the home, that work was a median 4.6 s (walk 1.6 s,
place 2.5 s) of a 25 s job, most of which was the measurement window (`docs/LOGISTICS_RECONCILIATION.md` 6).
**Corrected 2026-12-11.** With every solid kind a job and the builder released at its last placement (slice 1 of the logistics scope,
8 real games), the builder's own work was a median 17.4-17.6 s for a steel-furnace or an assembler job (walk 13.1-14.1 s, place
2.5-3.0 s) and 5.8-6.0 s for a lab or a stone furnace: 1.3-1.7 h a game for 312-350 jobs **[measured]** (`docs/EXECUTOR.md` 15.11, local, on
`local/logistics-overlay`). The estimate that stood here, about 1.2 h for 900 builds, took the 4.6 s of the stone-furnace jobs for every
job and was too low by about a factor of three: the other kinds stand farther from the home. So walking is most of the builder's work,
and the walk between cells stays with the pathfinder (Q4). B2 is the first body skill because it is small and every job measures it,
not because it saves the most time.

### 7.3 The cost of a click: an action-rate rule instead of `place_ticks`

The game puts no time on a scripted placement. The executor charges 30 ticks per placement (`place_ticks`), a guess. A player is
limited by hand speed: drag-building a belt lays a tile per cursor step. A learned body could place an entity every tick and would
be superhuman. **[designed]**: one explicit **action-rate cap** for hand actions (place, mine start, insert, take, set), the
equivalent of AlphaStar's APM cap. For example, at most one hand action per N ticks, with N reported in every result and bracketed
(6, 15, 30 ticks) until someone measures human play. Walking is not capped: the game limits it. This replaces the `place_ticks`
bracket of owner question Q7 in the logistics scope.

## 8. The learned body inside a real game

* **How it runs.** A BUILD or CLEAR job hands the body its goal. While the job runs, the backend calls the body policy every 5-10
  ticks over RCON. Between jobs the body is idle and the game runs in large steps as today.
* **Speed cost** **[guess]**: one RCON round trip (1-2 ms) per 5 ticks gives 2 500-5 000 ticks/s while a job runs, against
  27 000-100 000 ticks/s today. With the builder busy most of the game, a 4-5 h game takes 5-15 minutes. That is acceptable for
  evaluation, with 8 games in parallel. Long walks stay with the in-Lua steering, which costs no round trips.
* **Records.** Every body job writes the `logi-job` record it writes today, plus the body's own counts: steps, hand actions,
  rejected actions, damage taken, ammunition spent, deaths. The piece table names the body pieces.
* **Back to the strategist.** The job log feeds the duration table (`sim/durations.py`, `scripts/fit_durations.py`). A better body
  means shorter jobs in the table. The strategist is fine-tuned on the refitted table and judged again in real games, the loop of
  `docs/LEARNED_LOGISTICS.md` 5.3. One body version (its hash) is pinned per strategist run, as for skills.

## 9. Order of work, owners and gates

| step | content | gate | owner |
|---|---|---|---|
| **0. probes** | **done 2026-12-10/11** (section 9.1): (1) `shooting_state`, `tests/test_probe_shooting.py`; (2) `picking_state`, (3) car, (4) armour and equipment, (5) repair with a player, (6) death and corpse recovery, `tests/test_probes_character.py`. All on the local branch `local/scopes`. The offline-player half of (5) is blocked (9.1) | each question answered | done |
| **1. body interface** | the E3 primitives as one Lua interface used by scripted and learned bodies: walk, place, mine, transfer, shoot, craft, wait; reach applied to transfers; the action-rate rule | the scripted body's forest table of `docs/EXECUTOR.md` 15.8 is unchanged (150 of 150 clean) | Yunushan (mod and job protocol) |
| **2. body arenas** | a character per arena, egocentric planes with deltas, the unit list, the two heads in the wire format | measured body steps/s at 256 arenas on 4 servers | Yunushan (arena engine) |
| **3. PPO** | **done 2026-12-10 in a toy grid** (9.2): two-head masked categorical with one integer action (`agent/factored.py`), encoder for planes + unit list (`agent/body_model.py`), toy (`agent/body_toy_env.py`), `tests/test_body_policy.py`; on the local branch `local/scopes`. Frame stacking was not needed (9.2). CPU only so far, so no `gpuq` profile | unit tests; B1 learns: both pass in the toy | Skytlz |
| **4. B1, B2** | walking (loop test), stand and place (the first replacement candidate) | entry gates of section 5, then rule 3.7.1 on real games: `stand_and_place` row to `learned` | both |
| **5. combat baseline** | turret creep (section 6.2); `CLEAR` in the opt-in `combat` setting (shared `spec.py`); nests in `sim/threat.py` (**built and calibrated 2026-12-11** behind `SimConfig.nests`, reworked after 14 pairs of real CLEAR games; the whole simulator does not yet reproduce what a clear does, because its factory pollutes about 1.4 times the real one: docs/SIM.md 12.4, local); **local build 2026-12-11** of CLEAR (issue #66: `macro_clear.lua`, `MacroSpec(combat=True)`, `threat.clear_job`; docs/MACRO_SPEC.md 10.10, local) | scripted CLEAR jobs succeed on real maps with enemies; the threat model with nests calibrated on them | Yunushan (executor), Skytlz (simulator), both (spec) |
| **6. B5-B7** | learned combat | rule 3.7.1 against turret creep | both |
| **7. B3, B4** | clearing and hauling | rule 3.7.1 | both |
| optional | cars (probe 3 works: 2.7 times walking speed) as a courier lever; tank | measured courier time | later |

What Skytlz can start without waiting: the two-head distribution and the encoder (step 3) against a toy environment
(`agent/toy_envs.py`), and nests as state in `sim/threat.py` behind a flag. Everything in the mod and the arenas starts with an issue
to Yunushan carrying this scope.

### 9.1 Probe results (2026-12-10 and 2026-12-11)

Files: `tests/test_probe_shooting.py` (probe 1, instance 88; 96 before 2026-12-11) and `tests/test_probes_character.py` (probes 2-6, instances 88 and
89), both on the local branch `local/scopes`. Results are in `runs/probes/shooting.json` and `runs/probes/character.json` of that
worktree. Setup: one map (seed 1234, enemies and cliffs off in the map generator, every enemy created by script). Characters were
created by `create_entity`, so they have no player, except in probe 5. One trial per case; the files were run several times while
they were being written, with the same numbers each time. Items, vehicles, armour and units were chosen by property; the names
below are what was chosen.

| probe | result |
|---|---|
| 1 shooting | Fires through `shooting_state` in both states, written once or every tick: 60 / cooldown rounds per second, damage as in the dump, within the gun's range. Firing slows walking by the gun's `movement_slow_down_factor`. The aim position picks the target (6.1) |
| 2 picking up (`picking_state`, coal) | Takes every item within 1.0 tile (`item_pickup_distance` 1) in the first tick, none at 1.5. 25 of a spilled pile of 40 were taken in tick 1; the 15 left were farther out. Walking with it held took 20 of 20 items on its path and 0 of 20 at 1.5 tiles to the side, at full walking speed. Items flagged as loot are taken within 2.0 tiles (`loot_pickup_distance` 2) without `picking_state` |
| 3 car (`car`, coal) | `driving = true` at 2 tiles enters the car (`enter_vehicle_distance` 3); `driving = false` leaves it, 2.1 tiles away. Held `riding_state` accelerating reaches 0.18 tiles/tick at 30 ticks, 0.34 at 150 and 0.408 at 360 (still rising slowly): 2.7 times walking speed, 117 tiles in 360 ticks. Written once, it holds (the same speeds as when held). Braking from 0.41 stops within 60 ticks (13.7 tiles). Coasting loses about 30 % in 120 ticks. Held left or right at 0.3-0.4 tiles/tick, the car turns a full circle in about 120 ticks (radius about 6-7 tiles **[derived]**) |
| 4 armour (`power-armor-mk2`, 10 x 10 grid) | The grid exists on a player-less character, and all equipment works. A fission reactor powers it. The exoskeleton gives 1.29 times the walking distance (1.3 expected), but only 1.22 times when the personal roboport and battery charge from the same reactor. The shield takes damage after the armour: 40 physical became 18 (10 flat, then 40 %), all absorbed by the shield; 200 became 114, of which the shield took 32 and health 82. Laser defence killed 3 small biters by itself. The personal roboport (10 robots in the main inventory, construction radius 15) built a chest ghost, deconstructed a tree (its wood came back to the inventory) and repaired a chest from 30 % to full with the character's repair packs (71 durability for 140 hp, pack speed 2). A damaged chest 25 tiles away was not repaired. The first robots left about 590 ticks after the work appeared; the cause of that delay was not separated |
| 5 repair with a player | A player exists only in `factorio --test-scenario` (headless, one connected player, no RCON). There, `repair_state` repaired (60 to 200 hp in 120 ticks) only with the target selected and repair packs in the cursor, both through the player and through its character. Without the cursor nothing happened, though the player's walking worked. A player-less character has a cursor stack, but with packs in it and the target selected it still repaired nothing. **Offline player: blocked.** Test mode does not save (`auto_save` and `server_save` wrote nothing), and making a save with a player needs a game client, which needs a display (no Xvfb here) |
| 6 death and corpse | Unarmoured, five small biters killed the character in 347 ticks. The `character-corpse` lay where it died and held everything: main, gun, ammunition and the carried armour. A new character created 5 tiles away mined it with `selected` + `mining_state` in 241 ticks (corpse mining time 2 / mining speed 0.5 = 240 expected). The items went back into their own slots: armour to armour, gun to guns; the magazines went to main, since the chosen gun, a combat shotgun, does not take them. At 14 tiles (reach 10) there was no progress |

What this changes: repairs need robots (personal roboport early, roboports later), so `docs/LOGISTICS_RECONCILIATION.md`'s
"construction robots first" also carries repairs. Robots are logistics work and are not scoped further here
(owner question Q8). The car is a real courier lever (section 9, optional). Death costs a walk back
and 4 s of mining, not the inventory.

### 9.2 Step 3 results (2026-12-10, toy grid, CPU)

The toy (`agent/body_toy_env.py`) is a grid, not the game: one cell per step in 8 directions without cutting corners, trees at a
density of 0.1-0.3 and up to two water rectangles, a 15 x 15 egocentric window, reach 3 (a 7 x 7 hand grid). It tests the heads and
the encoder against an exact optimum (a BFS) before any game time is spent. Model in every row unless stated: four 3 x 3
convolutions of 16 channels, pooled to 5 x 5, trunks of 2 x 128 (163 k parameters); PPO with 256 envs, rollout 32, lr 1e-3, gamma
0.97 per step, entropy 0.01 falling to 0. Evaluated sampled, on 512 episodes of held-out seeds. CPU only: the two slow tests take 100 s (B1) and 137 s (B2-lite) on 4
threads of an otherwise idle 16-core machine. **[measured]**

| run | result |
|---|---|
| B1, goals 4-7 steps away (inside the window), 400 k steps, seeds 0-2 | success 0.990 / 0.990 / 0.994, median steps / BFS 1.00, mean 1.11-1.17, no invalid action; random 0.16-0.20. Slow test `test_b1_walking_learns_to_the_oracle` |
| the same with two convolutions, pooled to 3 x 3 | success 0.979, mean 1.24. The failures inspected (4) oscillate next to a goal behind a thin wall or a blocked diagonal: a 5 x 5 receptive field does not show the gap. Four convolutions (9 x 9) fixed it |
| B1, goals 6-16 steps away (past the window), 1.5 M steps | success 0.990, median 1.06, mean 1.13; random 0.07. The failures skew to the longest paths (78 % of 139 at BFS 13-16 steps); the ones inspected (3) wander in a pocket of trees |
| the same with two convolutions, pooled to 3 x 3 | success 0.957, median 1.09, mean 1.35 |
| B1, walk head spatial on the 3 x 3 neighbourhood | success 0.29: it did not learn (4.2, third limit) |
| B2-lite: a site 6-16 steps away with 3 layout cells, placements masked to the layout, 600 k steps | success 0.986, mean 14.9 steps against the scripted oracle's 13.2 (median 12 against 13), no invalid action; random 0. Slow test `test_b2_lite_stand_and_place_learns` |
| B2-lite, free placement, giving up free, 1.5 M steps (two convolutions) | collapsed to "done" on the first step (return -0.01). An untrained hand places on about 93 % of steps, spends the 5 items on wrong cells within 5 steps and loses about 0.8; giving up costs one step |
| B2-lite, free placement, giving up charged at the value of the targets left, 1 M steps | waited for the time limit instead (return -1.20, 120 steps) |

What this says for the game:

* **B2 should place a given layout**: the layout plane plus a mask to its cells within reach. The body then learns where to stand
  and in which order, and the layout stays the solver's, as the split of 3.3 has it. Learning the layout and the body together
  starts with a hand that wastes the kit, and PPO did not get out of that in the toy.
* **The receptive field must cover the detours.** The game's window is 48 x 48 at one tile per cell; a full-resolution stack deep
  enough for it is costly, so B1 in the game needs downsampling or dilation, with the reach grid kept at full resolution for the
  hand.
* **Frame stacking was not needed**, even with goals past the window (0.990, median 1.06): what limited the far goals was the
  receptive field (0.957 with two convolutions). The failures left skew to the longest paths, which supports keeping long walks
  with the game's pathfinder (Q4) and the learned walk local.

## 10. Owner questions (each with a recommendation)

| | question | recommendation |
|---|---|---|
| Q1 | Should the body be a separate learned policy under the strategist, rather than strategist actions at the level of controls? | Separate (section 3.2). **Skytlz, 2026-12-10**: yes, a learned expert per part of the game (3.3). |
| Q2 | Combat arenas with biters, as an exception to "the small arenas have no biters" (2026-12-02), which was decided for building arenas? | Yes; a separate family, B5-B7. |
| Q3 | An action-rate cap for hand actions instead of `place_ticks`, bracketed in results? | Yes (section 7.3). |
| Q4 | Long walks stay with the game's pathfinder (Yunushan, 2026-12-02), learned movement only local and tactical? | Yes. |
| Q5 | If a player-less character cannot shoot: combat by turret creep only (real damage by turrets), rather than damage applied by script? | Moot: it can shoot (probe of 2026-12-10). Turret creep stays the baseline (6.2). |
| Q6 | `CLEAR` as an opt-in `combat` setting with its own fingerprint? | Yes. |
| Q7 | Reach applied by the executor to insert, take and settings (the GUI actions the game does not check for a script)? | Yes; it goes with the real inventory of R2/R3. |
| Q8 | Who owns the personal roboport: body equipment (this scope) or a logistics tool (the logistics scope)? Not urgent. | A logistics tool. Robots, their jobs and their supply are logistics work (Skytlz's logistics work, 2026-12-11); the body only wears the armour (probe 4) and stays within the construction radius (15 tiles) while the logistics plan needs it. |

## 11. Watching the agent

Nothing in the repo shows a live game. Two ways, both **[unverified]** here:
- **Saves.** `game.server_save(name)` works on a multiplayer server, and the instance runs one (`--start-server`). The executor could
  save every N game minutes, and the saves could be opened in the Steam client, with the bridge mod in a separate mod directory so
  that `~/.factorio` is not touched.
- **Joining live.** The server listens on 127.0.0.1 at the instance's game port. A local client of the same version, with the same
  mods, could join and be switched to a spectator by `LuaPlayer.set_controller` when it joins. To see the agent move, the bridge would
  need a watch mode that runs at `game.speed` 1 instead of batch stepping. A joined player changes the game (it is a player on the
  force), so a watched game is not an evaluation game.

## Sources

* Probes: `tests/test_probes_real.py` and their findings in `docs/LEDGER.md` (2026-12-02, slice E0 rows); the shooting probe
  `tests/test_probe_shooting.py` (2026-12-10, local) and its results `runs/probes/shooting.json`.
* The real builder: `docs/EXECUTOR.md` 15.1-15.10; `mod/factorio_rl_bridge/scripts/macro_builder.lua` (walk, mine).
* Prototype numbers from `factorio_rl/gamedata/cache/data-raw-dump.json` (2.1.25), read 2026-12-10: `character`, `gun`, `ammo`,
  `unit`, `unit-spawner`, worm `turret`s, `ammo-turret.gun-turret`, `armor`, technologies, `car`.
* Lua API (`tools/apidoc.py`): `LuaControl.walking_state`, `mining_state`, `shooting_state`, `repair_state`, `picking_state`,
  `riding_state`, `selected`, `insert`, `can_place_entity`, `character_running_speed_modifier`; `LuaSurface.request_path`;
  `LuaGameScript.server_save`, `speed`; `LuaPlayer.set_controller`.
* `docs/RELATED_WORK.md` section 2 (MineRL, VPT, DreamerV3, AlphaStar, OpenAI Five); `docs/MICRO.md` sections 5, 6 and Part II;
  `docs/LEARNED_LOGISTICS.md` 2.5, 3.2, 3.7.1, 4.2, 5.3; `docs/SCRIPTED_EXECUTOR.md` 4.1, 5, 7.1.

## What was not verified

* An offline player's character (probe 5): no way here to make a save with a player (9.1).
* Why the personal roboport's first robots left only after about 590 ticks.
* Tank, spidertron, the car's gun; driving over rough ground or into trees (the car trials ran on cleared ground).
* Whether the gun's range is measured to the target's centre or to its box edge (the probe fired at a box edge 17 tiles away and
  not at 19.5, with range 18).
* Shotgun, rocket launcher and flamethrower (the probe used the two guns that take the starting ammunition).
* Turret creep against worms in 2.1 (no game was played with the character attacking).
* Every throughput figure for body arenas (derived from the micro environment, not measured with characters).
* The width of a player's screen in tiles at default zoom.
* No game was started for this document except the probes of section 9.1 (one map, seed 1234, one trial per case).
