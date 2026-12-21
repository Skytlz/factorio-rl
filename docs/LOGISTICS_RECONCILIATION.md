# Reconciling the logistics abstraction: scope

Status: scope, written 2026-12-10 on `master` `a308bc0`. It changes no code and decides nothing. This is the copy kept on Skytlz's local
branch `local/logistics-overlay` (434c86d), published with corrections marked **Correction (2026-12-13)**; paths under `runs/` and
`docs/EXECUTOR.md` 15.11-15.12 are on that local branch, not on `master`. It builds on the agreed plan in
`docs/LEARNED_LOGISTICS.md` (stages 0 to 3, the replacement rule 3.7.1) and `docs/SCRIPTED_EXECUTOR.md` (steps R0 to R6, slices). Where
this document and those two differ, they hold until the owners decide otherwise. It adds the pieces they leave open: what replaces the
stockpile, the unit of building, belt upgrades, rails, the circuit network, the route ammunition takes to turrets, and the robot
regime in detail. For each piece it says what the scripted executor does, what the PPO strategist sees and decides, and what the
simulator must model so the strategist can train with it.

Labels as in `docs/LEARNED_LOGISTICS.md`: **[measured]** (a number from a run or from the installed game's files, source named),
**[derived]** (arithmetic on measured numbers), **[designed]** (a proposal of this document), **[guess]**, **[unverified]** (a game
behaviour not checked here). Game facts come from the 2.1.25 dump (`factorio_rl/gamedata/cache/data-raw-dump.json`) and from
`tools/apidoc.py`.

Ownership (`CLAUDE.md`): solvers, skills, the job protocol in the mod, the arena and logistics evaluation belong to Yunushan; PPO, the
training recipe, the simulator core and real-game evaluation on Linux belong to Skytlz; `spec.py`, `docs/MACRO_SPEC.md`, `DESIGN.md`
and `CLAUDE.md` are shared. Most of the executor work below is in Yunushan's area and starts with an issue. Section 9 assigns each
step. **Correction (2026-12-13).** Since the agreement of 2026-12-11 both owners build the same items in parallel and compare them
(issue #77); the owner column of section 9 then names who reviews and has the final say, not who builds.

## 0. Summary

1. **The abstraction, in numbers.** In the 16 real default-settings launch games of the calibration of 2026-12-10 (`--hand-window 5
   --fair-share`, median launch 4.11 h), the daemon made about **2.1 million solid item moves per game**. Over the whole game that
   averages 20-24 iron ore/s, 15-18 copper ore/s, 8-10 coal/s, 22-26 copper cable/s and 556-677 steam/s (about 22 steam engines)
   **[measured]**, counters `logi-counters/3`, `runs/play/real_cal_hwfs_s*.counters.jsonl` (local, the default-calibration work). Every
   one of those moves is virtual. No belt, splitter, underground, pipe, train or robot carries anything in any reported game.
2. **Where `master` stands.** At step R1, with part of R2. One kind of job, the four stone-furnace kinds, is built by a real walking
   builder with real inserters and chests. Every other kind is a flat build, and the daemon feeds all of them. Pure-Python solvers
   exist and are tested on synthetic grids: the router (H), cells (J), trips and clearing (K), fluids (Q) and CONNECT (R). None of
   the belt, pipe or oil planners is called in the real game: the mod has no `connect` or `remove` verb (`docs/LEDGER.md`,
   2026-12-06). The real backend never reports `connect_ok`, so `CONNECT` is never legal there (`docs/MACRO_SPEC.md` 10.8).
   **Reconciling the abstraction is therefore mostly integration work, not new design.** The designed solvers have to run in the
   game, and the simulator has to be fitted to what they do.
3. **What the existing plan leaves open, and what this scope recommends:**
   - **Split the stockpile into two flows** (section 3). The *production flow* (ore to plates to intermediates to packs and rocket
     parts) moves on belts, inserters and pipes. The *construction-supply flow* (buildings, belts, poles, ammunition, repair packs)
     runs from a **mall** of assemblers that output into chests, carried first by the character, then by belts (ammunition), then
     by robots. Today's stockpile mixes the two. The plan needs both, and they reach realism at different steps.
   - **Build in rows, not single cells** (section 4). Today the solvers plan one cell per machine, joined point to point by CONNECT.
     A *row* (machines between a shared input belt and a shared output belt) turns most BUILDs into short "extend the row" jobs. It
     needs one CONNECT per row ingredient, not one per machine, and it gives the simulator a capacity it can model (a belt carries
     15 items/s). The furnace column (arena level 14, still a stub) is the canonical row. Recommended as an owner question.
   - **Keep the strategist non-spatial** (section 7). PPO decides what to build and when, and pays for logistics through job time,
     bills and capacity. The scripted executor decides where things go and how they connect. Learned skills replace scripted pieces
     one at a time by rule 3.7.1. New verbs stay few: `CONNECT(item)` and `REMOVE(kind)` (designed), `OUTPOST(resource)` for rails
     (new), and nothing new for upgrades or circuits.
   - **Stock-driven solver switches** (section 5.3). The strategist decides what gets made; the solver uses the best piece in stock.
     It takes a fast belt over a yellow one when a line is saturated, a long-handed inserter when the geometry needs one, a medium
     pole over a small one. The repo's cliff switch already works this way (explosives in stock make a cliff passable).
   - **Inserters**: the five base types are burner, basic, long-handed, fast and bulk. The stack inserter exists only in Space Age.
     In 2.x every type has 5 filter slots, so no separate filter inserter exists. The cell and row solvers pick a type by the rate
     and reach they need (section 5.1).
   - **Belt upgrades are not needed for the first rocket.** Average iron ore is about 1.6 yellow belts' worth (24/s against 15/s).
     Upgrades come as a solver switch once `logistics-2`, already in the default technology closure, is researched and fast belts are
     in stock. The mechanism is a scripted fast-replace (`create_entity{fast_replace=true, character=...}`) or, with robots,
     `order_upgrade` (section 5.3).
   - **Rails are not needed for the first rocket.** Ore lies within 384-640 tiles on most maps, and oil wells at a median of 427
     tiles (pipes with a pump wherever a segment's extent would pass 320 tiles, `default_pipeline_extent`, section 5.4). Rails are a late, optional step (R7): one shuttle train
     per outpost and no signals at first. `railway` and the `rail` item are already in the default vocabulary because production
     science uses rails (section 5.5).
   - **Robots**: construction robots come first. They make building parallel, which removes the one-builder bottleneck. They make
     repairs and rebuilds real, which nothing else can do for a character without a player (`docs/EXECUTOR.md` 11.6). Logistic
     robots for the mall come second. Requester chests come last: they need `logistic-system`, 500 units with utility packs, almost
     the end of the tree (section 5.6).
   - **The circuit network does not give the policy better signals.** The executor already reads every inventory, belt, fluid level,
     machine status and production count through Lua, for free and with no delay. A circuit network is a sensor the agent would have
     to build and pay for to see what it already sees. Its value is as a **local controller that runs every tick between strategist
     decisions**: oil cracking balance, backup power, keeping an ammunition loop full, stocking the mall. Those controllers should be
     **scripted templates attached to the solvers that need them**, not learned. Learning combinator logic is program synthesis, and
     nothing on the rocket's path needs it. Since 2.0, several old circuit jobs need no wire at all (section 5.7).
   - **Ammunition to turrets**: courier refills first (R3), then an ammunition belt loop with an inserter per turret (R4), then robots
     (R6). Gun turrets take up to 10 magazines from an inserter (`automated_ammo_count` 10) (section 5.8).
4. **The bottleneck that decides everything is the builder's measurement window, not walking, placing or belts.** Real games
   reach about 900 machines at 3 h under the default executor (local, `runs/cal_default/compare_v2_hwfs.txt`). In
   the 112 real-builder jobs of 8 `master` games (`runs/logi_cal/logi_cal_s*.jobs.jsonl`, `--job-materials --real-builder`,
   stone-furnace jobs near spawn), a job took 23-57 s of game time (median 25 s) **[measured]**. The builder's own work was only
   3-9 s of it (median 4.6 s: walking 1.6 s, placing 2.5 s for 5 placements at the guessed `place_ticks` of 30). The other
   20-48 s is the measurement window, in which the builder waits. So 900 builds are about 1.2 h of builder work if the builder is
   released at its last placement, against 6.3 h if it waits out every window **[derived]**. Longer walks (outposts) and R3
   hauling will add to the work. Releasing the builder (section 6, lever 1) comes first; then rows, a measured placement charge
   and, later, construction robots. All of these matter more than how clever the belt router is.
   **Correction (2026-12-13).** The extrapolation is refuted by slice 1 (section 9, 8 real games, 2026-12-11): with every solid kind a
   job and the builder released, the builder's own work was a median 17.4-17.6 s per steel-furnace or assembler job (walk 13.1-14.1 s:
   those cells stand far from the home) and 5.8-6.0 s per lab or stone furnace, so 312-350 jobs took 1.3-1.7 h of builder time a game,
   about three times the 4.6 s a job assumed above. Once released, the window no longer holds the builder; what made those games slower
   was the walking, the one builder, and the hand-crafting of the cells' bills (section 9).
5. **Order** (section 9): finish R2/R3, with every solid kind as a job and the courier hauling. Decide rows against cells. Then R4
   (belts, fluids, the oil controller, ammunition belts), R5, R6a construction robots, R6b logistic robots, and R7 rails last. Each
   step is an opt-in setting, and the default spec does not move. After each step comes the same calibration loop that just closed
   the default game's gaps (real 16/16 against the simulator, 4.11 h against 4.52 h). The PPO strategist is retrained in the
   simulator with the fitted overlay at R3, again at R4, and again at R6.

## 1. The abstraction today

### 1.1 What the daemon does

`mod/factorio_rl_bridge/scripts/macro_logistics.lua` runs every 30 ticks. It moves every product into the stockpile (the
character's inventory, enlarged by 20 000 stacks) and tops up every machine's ingredients and fuel from it. It credits offshore-pump
water to the stockpile, passes steam from boilers to engines, feeds labs and the silo, loads turrets to 10 magazines, and heals
damaged entities at 120 hp/s while repair packs last (`docs/EXECUTOR.md` sections 4 and 11.6). `trace.FLOW_SCOPES` names its 11
movement classes. The other 16 classes of `virtual_scope` name the remaining shortcuts: flat build time, free clearing, free drill
moves, the indestructible character, the inventory bonus, hand mining as bookkeeping, hand crafting from the stockpile, stock caps,
pole healing, the stockpile hub, and the scripted deciders. One more shortcut is in no class yet: **map knowledge**, the executor
seeing the whole generated map (section 3, step MK).

### 1.2 How much it moves

The 16 games of the default calibration's second run (seeds 100-1600, default settings, executor `--hand-window 5 --fair-share`,
enemies off, every game launched at 4.09-4.92 h) **[measured]**:

| flow | per game | averaged over the game | in yellow belts (15 items/s) **[derived]** |
|---|---|---|---|
| all solid ingredient, fuel and pack insertions | 1.97-2.10 M | about 137 items/s | (spread over many short links) |
| iron ore out of drills | 0.36 M | 20.0-24.4 /s | 1.3-1.6 |
| copper ore out of drills | 0.27 M | 15.0-18.3 /s | 1.0-1.2 |
| coal out of drills | 0.15 M | 8.0-9.8 /s | 0.5-0.7 |
| copper cable into machines | 0.38 M | 21.7-26.0 /s | direct insertion in practice |
| crude oil | 1.0 M units | about 67 /s | 1 pipe |
| steam | 9.9 M units | 556-677 /s | 19-23 engines at 30/s each |

These are whole-game averages. The factory is small at first and large at the end, so the peak rate is higher by a factor that was
not measured (**[guess]**: 2 to 3). The conclusion still stands: the rocket economy of this strategist fits in **a few yellow belts per
raw material**. Fast belts, bulk inserters and trains are conveniences for it, not requirements.

### 1.3 Where the executor stands (step table of `docs/SCRIPTED_EXECUTOR.md` 7.2)

| step | what it makes real | state on `master` `a308bc0` |
|---|---|---|
| R1 | one cell kind as a job with real inserters | **done** (`macro_skill.lua`; `--logistics inserters --job-materials`) |
| R2 | real builder: walks a real path, mines trees and rocks with time and yield, 80 slots, can die | **partial**: walking, clearing and placing are real for the four stone-furnace kinds (`--real-builder`, `docs/EXECUTOR.md` 15). Step 2, the Lua gate that admits the other kinds, is designed and not started (15.9). The 80-slot inventory, depot hauling by the character and death are not done, and the trace still reports step R1 with no class dropped (15.4, 15.5). |
| R3 | every solid kind a cell; the courier hauls, refuels, restocks; `REMOVE` | not started (slice E4) |
| R4 | belts, undergrounds, splitters, pipes, routed poles; `CONNECT` executed | the solvers exist in Python (`factorio_rl/solvers/router.py`, `connect.py`, `fluids.py`), not called in the game (slice E5) |
| R5 | real hand mining, character death | not started |
| R6 | robots | not designed beyond `docs/LEARNED_LOGISTICS.md` 2.5 and 4.1 (robot levels R1-R3); the `"robots"` vocabulary exists and cannot be selected |

**Correction (2026-12-13):** since this table, the remaining solid kinds (steel and electric furnaces, the 80 solid assembler kinds, the lab) are builder jobs on the branch `builder-kinds` offered on issue #64 (section 9, slice 1 and step 1); drills, the silo and the fluid kinds are not.

The simulator side: `sim/durations.py` (slice M) draws build durations from a table indexed by kind and machine count, and one
pending-job slot per environment carries the builder, under `builder_jobs`. The table is still a **prior** computed by the trips
solver, because no real job log of R3 or later exists. **Correction (2026-12-13):** a measured table from the slice-2 real job logs
exists locally (`docs/SIM.md` 16, local); it counts a partial job as built. No capacity model exists: the simulator's flows are never limited by
inserters or belts.

## 2. What "reconciled" means

The definition of `docs/LEARNED_LOGISTICS.md` 2.1 stands. Every item and fluid moves only through an entity the game simulates
(inserter, belt, pipe, train, robot, or the character under its real reach, speed and 80 slots). Every entity is placed by the agent
and paid for from its own production. `virtual_scope` lists what is still virtual in every result. On the user's goal of dropping
the PPO into a real game and watching it build a base and launch, two readings matter:

* **Physics reconciled**: no daemon class left (R5 without enemies; R6 with enemies, because only robots can repair). Scripted
  solvers may still decide placements. The piece table prints which ones.
* **Fully learned**: the scripted deciders are replaced by learned pieces as well (rule 3.7.1). This is the end state, not a
  precondition for watching.

The rest of this document is about the first reading. Learned replacement is a parallel track that the first makes possible.

## 3. The principle: two flows instead of one stockpile

The stockpile does two jobs that the real game keeps apart.

| | production flow | construction-supply flow | the character's hand |
|---|---|---|---|
| what moves | ore, plates, intermediates, science packs, rocket parts, fluids | items that are *placed* or *loaded*: machines, belts, inserters, poles, chests, turrets, ammunition, repair packs, fuel for far burners | hand crafts, the bill of the current job, mined wood and stone |
| how much | about 2 M items per game (1.2) | a few thousand items per game: the bills of about 1 000 builds, plus ammunition | tens of stacks at a time |
| real carrier | belts, inserters, direct insertion, pipes; trains for far ore | the character (trips), then belts for ammunition, then construction and logistic robots | the character's 80-slot inventory |
| where it is stored | in flight (belts, machine buffers), at line ends in buffer chests | **mall chests**: assemblers whose output inserter drops into a chest; later storage and passive provider chests | the inventory |
| becomes real at | R3 inside cells, R4 between them | R3 (courier), R4 (ammunition belts), R6 (robots) | R2 |

What follows for the MDP (a shared-file change, owner question Q6). `RawObs.stock` today is "what the stockpile holds". Once
production moves on belts, stock must mean *what the character can take*: its inventory, plus the mall and storage chests, plus the
buffer chests at line ends. Items on belts and inside machines are not stock. The mask of a BUILD stays "the bill is in stock", and
the job's duration carries the trip to fetch it (as `docs/SCRIPTED_EXECUTOR.md` R3 already designs). Hand crafting draws from the
same pool. This is the one place where the reconciliation reaches into `MacroCodec`. Everything else is executor and simulator work.

How each daemon class goes (the "step" column names the step in section 9):

| daemon class (`trace.FLOW_SCOPES`) | realistic replacement | step |
|---|---|---|
| `drill_output` | drills drop onto a belt (two rows of drills facing a belt) or straight into a furnace or chest | R3 (drill into chest or furnace), R4 (drill onto belt) |
| `products` | output inserter to a belt (production) or to a mall chest (construction items); direct insertion into the next machine | R3 inside a cell, R4 between cells |
| `ingredients` | belt or chest, then inserter, then machine | R3 / R4 |
| `fuel` | coal on one lane of the ore belt into furnace rows; a coal belt with inserters for boilers; burner drills feeding each other | R3 by the courier, R4 by belt |
| `boiler_water`, `steam` | offshore pump, pipe, boilers, engines (the solver's block of 1 pump, 20 boilers and 40 engines is a designed cap: the pump's 1 200 water/s would feed 200 boilers, each turning 6 water/s into 60 steam/s for two engines of 30 steam/s, **[measured]** in the game, section 5.4) | R4 |
| `lab_packs` | a belt with two pack types per belt, inserters into a lab row, labs passing packs to the next lab by inserter (**[unverified]** in 2.1) | R4 |
| `silo_parts` | belts of processing units, low density structures and rocket fuel into the silo (100 parts of 10 + 10 + 10, **[measured]**) | R4 |
| `ammunition` | courier refills, then an ammunition belt loop, then requester chests or robot item requests | R3, R4, R6 |
| `repairs` | none ("no repairs" label), then construction robots | R4, R6a |
| `depot_hauling` | an artefact of R1 (depot chests that the daemon fills); gone once rows have belts | R4 |
| *map knowledge* (not a daemon class, and in no class of `virtual_scope` yet) | the executor reads only charted chunks (`LuaForce.is_chunk_charted`); the character charts by exploring; radars chart sectors (see below); the simulator's survey-drawn distances get an "unknown until charted" term | MK (section 9), not started |

**Map knowledge, today and real.**

- **Today** [measured in the code]:
  - `macro_survey.lua` generates rings of 384, 640 and 1 024 tiles around the spawn (`ore_radius`, `ore_radius_more`) and reads ore,
    wells and trees with `find_entities_filtered`.
  - `macro_defence.lua` re-lists the nests within `nest_radius` 700 every 18 000 ticks (5 game minutes).
  - The mod never calls `is_chunk_charted` or `chart`. A player knows only the chunks it has charted.
- **Real:**
  - The executor reads only chunks that `LuaForce.is_chunk_charted` reports (2.1 API, checked with `tools/apidoc.py`).
  - The character charts by walking. Whether a character with no player charts at all is a probe, **[unverified]**.
  - Radars chart too **[measured]** in the dump:
    - 300 kW;
    - a sector scan of 10 MJ reveals chunks up to 14 chunks (448 tiles) away;
    - the 3 nearest chunks are revealed continuously;
    - the `radar` recipe is unlocked by the `radar` technology, which is in the default technology closure of the rocket
      (`"radar" in MacroSpec().techs`).
  - Radar is not a kind of the vocabulary: adding it changes the shared `spec.py`.
- **Simulator:** it has no map. Its survey-drawn distances need an "unknown until charted" term.

## 4. The unit of building: rows rather than single cells

### 4.1 The current solver design and its costs

`solvers/cells.py` plans one cell per machine: the machine, its inserters, a chest per port and poles. `solvers/connect.py` joins a
cell to a source by a routed belt (`docs/SOLVER_CONNECT.md`). The cell's limits are documented in the solver docs. Several cells
sharing one belt or chest, or a producer feeding two consumers, "are not planned" (`docs/SOLVER_CELLS.md` 5, `docs/SOLVER_CONNECT.md`
8). Splitters and lanes are not covered. Poles average 3.1 per cell (85 of them pure relays) on a 200-cell run. With one cell per
machine and about 1 000 machines per game, a run needs about 1 000 CONNECT jobs. Each is a Dijkstra search over a growing map (0.1-0.4 s per mask
call and up to seconds for failing searches, `docs/SOLVER_CONNECT.md` 7), and each walks the builder to a new site. The layout that
results is spaghetti, which also defeats the simulator: it has no geometry, and a capacity model of spaghetti has no simple form.

### 4.2 The proposal **[designed]**

| unit | what it is | built by |
|---|---|---|
| **row** | a line of machines of one kind between an input belt (two lanes, so two ingredients) and an output belt, an inserter on each side of each machine, poles along it. A third ingredient comes from a second belt by long-handed inserter. A chain such as cable to circuit is a *pair row* that uses direct insertion. | `BUILD(kind)` = **extend the row of that kind by one machine** (or start a new row when the row is full or none exists) |
| **mining field** | drills in two rows on both sides of a belt that heads for the smelters | `BUILD(drill kind)` = add a drill pair to the field |
| **furnace column** | a row of furnaces fed by an ore belt with coal on the other lane, plates out on a second belt (24 stone furnaces per lane: 0.3125 plates/s each against 7.5/s per lane **[derived]**) | `BUILD(furnace kind)` |
| **bus** (spine) | the plate belts leaving the furnace columns, running past the row sites | the first CONNECT of each plate, then extended |
| **mall** | rows of assemblers that make construction items, each outputting into its own chest. The chest's bar (`LuaInventory.set_bar`) caps the stock without any wire. | `BUILD(assembler kind of a construction item)` adds a mall slot |
| **blocks** | power (pump, boilers, engines), oil (pumpjacks, pipe, refineries, cracking), the silo, the lab row | fixed solvers of slice Q, and cells for the silo |

Why this fits the MDP:

* **BUILD stays one machine.** No new verb is needed, and the strategist's choice of kind is unchanged. Extending a row is a local job
  of 4-8 placements: the machine, two inserters, a pole, and 3 tiles of each belt. It is about the size of arena levels 4 and 5,
  which are the most likely to be learned first (`docs/MICRO_LEVELS.md`).
* **CONNECT becomes rare and meaningful.** A row needs one feed per ingredient lane, from the bus or from another row's output. The
  strategist's `CONNECT(item)` then means "bring this item to the rows that are starved of it", which is what `docs/MACRO_SPEC.md`
  10.5 already says it means.
* **Capacity has a simple form.** A row's input carries at most 15 items/s (7.5 per lane). A row is full when the ideal demand of its
  machines reaches that. A kind's machines therefore come in rows of known capacity, and the simulator can model that with a few
  tensors (section 7.3).
* **It is how players build.** A human player's early base is a bus with rows. The scripted executor is the baseline that learned
  pieces must beat (rule 3.7.1), so a strong, conventional baseline is worth more than an unusual one.

What it costs: a row solver, a field solver and a column solver (they reuse the router's movers and `cells.py`'s inserter geometry),
and row reservations in the site choice (an area per row that leaves room to grow, with corridors for the bus). The point-to-point
CONNECT of slice R stays for feeds and outposts, and for the kinds that do not fit a row (silo, singletons).

**Owner question Q1** (Yunushan's area): keep the cell design and add sharing to it, or move to rows, fields and columns for the
production kinds and keep cells for singletons. Recommendation: rows, because of the four points above. The evidence to collect
first: the R3 job log under cells (CONNECT count per machine, job seconds per machine, poles per machine) against a row prototype on
the same 8 maps.

## 5. The pieces, one by one

Each piece has four parts. **Script**: what the executor does in the real game. **Strategist**: what PPO sees and decides.
**Simulator**: what `FactorySim` must model. **Learned**: the arena level that could replace the script by rule 3.7.1.

### 5.1 Inserters (all five types)

Game facts **[measured]** in the dump, rates measured in the arena (`docs/MICRO.md` 13.1, chest to chest):

| type | rotation / extension per tick | reach (pickup / drop) | chest-to-chest items/s | power | unlocked by | recipe |
|---|---|---|---|---|---|---|
| burner inserter | 0.013 / 0.035 | 1 / 1.2 | 0.790 | burner, 50 kJ per movement | start | 1 plate + 1 gear |
| inserter | 0.014 / 0.035 | 1 / 1.2 | 0.857 | 5 kJ | `electronics` (trigger) | circuit + gear + plate |
| long-handed | 0.02 / 0.05 | 2 / 2.2 | 1.250 | 5 kJ | `automation` (10 red) | inserter + gear + plate |
| fast | 0.04 / 0.1 | 1 / 1.2 | 2.500 | 7 kJ | `fast-inserter` (30 red) | inserter + 2 circuits + 2 plates |
| bulk | 0.04 / 0.1, picks several items | 1 / 1.2 | not measured | 20 kJ | `bulk-inserter` (150 red+green; needs `logistics-2`, `advanced-circuit`) | fast inserter + 15 gears + 15 circuits + 1 advanced circuit |

Every type has `filter_count` 5. The stack inserter has no recipe in the base game.

**On belts [measured]**, by the inserter belt probes (issue #77, 2026-12-14): items/s into a chest from a full moving yellow belt (both
lanes, and the far lane alone), and from a chest onto a moving belt. Columns are a hand of one (no research) and full research (hand 3,
bulk hand 12). "(belt)" marks a rate the belt set: the inserter took every item that reached it.

| type | hand 1: chest to chest / from belt / far lane only / onto belt | full research: chest to chest / from belt / far lane only / onto belt |
|---|---|---|
| burner inserter | 0.80 / 0.83 / 0.82 / 0.80 | 2.35 / 2.05 / 2.23 / 2.15 |
| inserter | 0.85 / 0.93 / 0.87 / 0.85 | 2.55 / 2.25 / 2.45 / 2.30 |
| long-handed | 1.25 / 1.20 / 1.17 / 1.25 | 3.75 / 3.40 / 3.40 / 3.20 |
| fast | 2.50 / 2.82 / 2.50 / 2.50 | 7.50 / 7.50 / 6.75 / 5.65 |
| bulk | 2.50 / 2.82 / 2.50 / 2.50 | 30.0 / 15.0 (belt) / 7.5 (belt) / 7.00 |

* **From a belt.** With a hand of one, taking from a belt is as fast as chest to chest or a little faster. The long-handed inserter is
  slightly slower. The far lane alone is slower, most of all for the fast inserter. The near lane alone gives the both-lanes rate.
* **Onto a belt.** With a hand of one, it is the chest rate. As the hand grows, dropping onto a belt falls well below the chest rate: the
  fast inserter at a hand of 3 gives 5.65 against 7.50, and the bulk inserter at a hand of 12 gives 7.0 against 30.
* **Hand size.** Rates grow with the hand, but less than in proportion when taking from a belt. At full research one bulk inserter
  empties a whole yellow belt (15/s), or one lane (7.5/s).
* **Moving or standing belt.** No single factor holds. At a hand of 2, a moving belt is 6-9 % slower than a standing one for the
  burner, basic and fast inserters; at hands of 1 and 3 it is within a few per cent, or faster.

* **Script.** The cell and row solvers already choose inserter types from `solvers/data/rates.json` (`docs/SOLVER_CELLS.md` 2). What
  they still need: (a) **sizing**: enough inserters per port for the machine's full rate (one basic inserter caps a gear assembler at
  about 42 %, `docs/LEARNED_LOGISTICS.md` 2.3), or a faster type when it is in stock (the switch of 5.3); (b) long-handed inserters
  for a second belt; (c) filters on an output that holds two products (refinery solid outputs are not a case in the base game;
  mixed-lane pack belts are); (d) a burner inserter that moves fuel fuels itself (**[measured]** by the inserter belt probes: one built
  with an empty fuel slot took coal from the belt it worked and kept moving at 0.83/s). Only a coal belt was probed, so where a burner
  inserter moves anything else, the fuel lane rule must still keep coal within its reach.
* **Strategist.** Sees inserters only as bill items (`MacroCodec` bill, `bill: v5`) and as stock. It decides whether to make fast
  inserters (CRAFT, BUILD an assembler kind of `fast-inserter`), not where they go. Under the `"inserters"` vocabulary that is
  already possible.
* **Simulator.** Port capacity per kind: the full-rate demand of a machine against the rate of the inserters its bill pays for. A
  kind whose bill buys too little inserter rate runs below full speed (`kind_util`, proposed in `docs/SOLVER_CELLS.md` 7).
* **Learned.** Levels 4, 5 and 12a exist (`docs/MICRO_LEVELS.md`). Extending a row (section 4) is the natural first replacement.

### 5.2 Belts, splitters, underground belts

Facts **[measured]**: yellow / fast / express belt speeds 0.03125 / 0.0625 / 0.09375 tiles per tick, which is 15 / 30 / 45 items/s
(yellow measured 15.0 in the arena). Underground `max_distance` 5 / 7 / 9. Splitters run at the same speeds. Belt: 1 plate + 1 gear
for 2. Underground: 10 plates + 5 belts for 2 (`logistics`, 20 red). Splitter: 5 circuits + 5 plates + 4 belts (`logistics`).

**Splitters [measured]**, by the splitter probes (issue #77, 2026-12-14; yellow belts, rates held over the last 30 s of a 60 s window):
* **Throughput.** A splitter passes a full belt with no loss. Both outputs taking: 7.5 + 7.5/s. One output standing: all 15/s on the
  other.
* **Priority.**
  - Output priority sends everything to its side while that side takes.
  - Once that side backs up, the other output gets items within 24 ticks. Once it frees, the overflow stops within 16 ticks.
  - Input priority with the preferred input full starves the other input completely (0/s).
  - Without priority, two full inputs into one output merge 7.5 + 7.5/s.
* **Filter.**
  - The filtered item goes only to the priority side, everything else only to the other side, and neither ever spills.
  - When the filtered side backs up, every lane that carries the filtered item stops, with everything behind it. A lane that carries
    only other items keeps its full 7.5/s.
  - **A belt mixed within its lanes stops completely** once the filtered item reaches the splitter on both lanes: about 14 s after the
    side backed up, in the probe.
* **Merges and lanes.**
  - A splitter compresses lane by lane and never moves an item across lanes.
  - Two half belts on opposite lanes merge into one full belt (15/s). On the same lane they give only 7.5/s.
  - 3 + 10/s spread over both lanes passes all 13/s.
  - The reverse: one full belt splits into two half belts, each lane half full.
* **Lane numbering.**
  - `LuaEntity.get_transport_line(1)` is the **left** lane: north on a belt running east.
  - A splitter facing east calls its north tile `left`.
  - A loader fed slowly puts every item on line 1.

* **Script.** `solvers/router.py` (Dijkstra over tile, heading and layer, with an underground hop) and `solvers/connect.py` (runs,
  merges, power lines; the mask budget; `connect_need`) exist and pass their pure tests. Missing, in order:
  1. **The mod verb** (E5): `connect` and `remove` in `macro.lua`; the plan executed by the builder through the same walk, place and
     clear steps as the furnace job; runs over 128 tiles split at the `macro_world` read limit; the underground belt's `type` (input or
     output) passed to `create_entity` (`docs/LEDGER.md` 2026-12-06). Then `RealBackend` reads `connect_ok` and `connect_need` from the
     mod, and the `"belts"` spec becomes playable in the real game.
  2. **Splitters and lanes** (not covered, `docs/SOLVER_CONNECT.md` 8): splitting one supply into two rows; side-loading for a
     two-ingredient lane pair (ore and coal for a furnace column, two packs per lab belt); merging two producers. A small set of
     lane rules in the row solver covers most of it. Balancers are not needed at this scale.
  3. **Mining fields onto belts** (a field solver; the drill's drop position is in the prototype).
  4. **Belt-flow measurement** in the mod for the strategist's `flow_eta` and the row capacity features: items per minute through a
     belt tile, read with `LuaTransportLine` contents over a window (**[unverified]** API detail).
* **Strategist.** `CONNECT(item)` (46 targets, `docs/MACRO_SPEC.md` 10.5) with its mask from the backend. New features: per item,
  the supply capacity of its lines against the ideal demand of its consumers (the "transport headroom"), and idle-by-cause, which
  exists. With rows, a BUILD whose row is full and has no spare feed shows up in the mask's `site_ok`/`connect_ok` pair.
* **Simulator.** A per-item transport capacity `T_i` (items/s), raised by CONNECT jobs and by rows, that caps the flow of item `i` to
  its consumers in the flow model (section 7.3). Belt transit time is seconds against a game of hours: leave it out at first.
* **Learned.** Levels 7, 8a, 8b and 9 exist. Level 11 (CONNECT over a larger arena) is a stub. The pen action set is the fallback
  (`docs/LEARNED_LOGISTICS.md` 3.6). Long-distance CONNECT is "last or never".

### 5.3 Belt upgrades, and the stock-driven switch

Facts **[measured]**: fast belt = 1 yellow belt + 5 gears; fast underground = 2 undergrounds + 40 gears, for 2; fast splitter =
splitter + 10 gears + 10 circuits; all three come from `logistics-2` (200 red+green). **`logistics-2` is already in the default
technology closure** (it is a prerequisite of `railway`, and production science needs rails). Express items need `logistics-3`
(300 units of red, green, blue and production) and lubricant per piece. Fast-replacing by a character can be scripted:
`LuaSurface.create_entity{..., fast_replace=true, character=<the character>}` (apidoc). With robots, `LuaEntity.order_upgrade` marks
an entity for upgrade (apidoc).

* **Why not needed first.** Section 1.2: iron ore averages about 1.6 yellow belts per game. A second yellow line is as good as an
  upgrade and needs no new technology.
* **Script** **[designed]**: a *stock-driven switch* in the router's price model, the same mechanism as the cliff switch
  (`docs/SCRIPTED_EXECUTOR.md` 4.3). The best tier in stock is the one used for new pieces. An **upgrade housekeeping job** (the
  executor's, as hauling is in section 5 of that document) fast-replaces a line whose measured flow stays above 90 % of capacity
  (**[guess]** threshold) for 10 minutes while its consumers report "no ingredients", when enough pieces of the next tier are in stock.
  The same rule covers inserters (basic to fast) and poles (small to medium).
* **Strategist.** No new verb. It decides whether to make fast belts at all, which needs only the three items in the vocabulary (an
  opt-in setting, `upgrades`, adding `fast-transport-belt`, `fast-underground-belt`, `fast-splitter`, `bulk-inserter` and their
  assembler kinds; the technologies are derived from `GameData` as `LOGISTICS_ITEMS` does today). The benefit reaches it as
  transport headroom and fewer starved machines.
* **Simulator.** `T_i` of a line doubles when it is upgraded. The upgrade job draws from the duration table like any housekeeping job.
* **Learned.** Not a learning target. The switch is a rule.

### 5.4 Pipes, underground pipes, pumps and the fluid blocks

Facts **[measured]**: pipe volume 100; pipe-to-ground reach 10; pump 1 200 units/s (`pumping_speed` 20 per tick), needs `fluid-handling`
(in the default closure); storage tank 25 000; **`default_pipeline_extent` 320**. Measured in the game by the fluid probes (issue #77,
2026-12-14):
* **The extent rule [measured].** A fluid segment whose extent (its bounding box) passes 320 tiles carries nothing, and nothing warns.
  No pump pushes into it and no pump draws from it, even when it is full. A pump splits it, and each part then carries the full flow.
  The length does not count: an L-shaped line of 501 tiles within 251 x 251 carries a pump's 1 200/s.
* **Power [measured].** Offshore pump 1 200/s. A boiler (1.8 MW) turns 6 water/s into 60 steam/s (the dump's heat capacities give the
  same: water 2 kJ, steam 0.2 kJ). A steam engine uses 30 steam/s. So one offshore pump feeds 200 boilers and 400 engines; the solver's
  block of 20 boilers is a designed cap.
* **Throughput [measured].** No limit was found up to one pump's 1 200/s: not from length (to 300 tiles), not from how full the segment
  is (10-100 %). A flow above one pump's rate was not measured.

Oil wells lie at 208 / 427 / 503 tiles (p10 / median / p90, `docs/MAP_SURVEY.md`), so the median oil line needs one pump.

* **Script.** `solvers/fluids.py` (slice Q) plans the power block, refinery and chemical plant ports and the oil field. The probes of
  `docs/SOLVER_FLUIDS.md` 7, items 1-6, have run in our version (issue #77, 2026-12-14). The solver's rules hold in the game: the pump
  rule, steam by adjacency, the pipe-to-ground rules, and pipes on ore. A pipe at a refinery's spare port is harmless (the solver's
  refusal is safe and only costs layouts). Missing on top of that: pumps wherever a segment's extent would pass 320 tiles (the solver's
  `max_run_tiles` does not enforce the rule); the **oil block's controller** (5.7); boiler fuel by belt (coal lane) instead of the
  daemon.
* **Strategist.** No change. Fluids are reached through BUILD of the fluid kinds and `CONNECT(water)` / `CONNECT(<fluid>)`. Steam is
  not a CONNECT target and stays inside the power block (`docs/MACRO_SPEC.md` 10.5).
* **Simulator.** Oil today is a flow model plus caps that stand in for blocking. A refinery whose product backs up stops in the game.
  The simulator models that only through the stock cap. With the controller of 5.7, which keeps a refinery from blocking, the
  simulator's present assumption becomes close to the truth. Without it, the simulator must model blocking. That is one argument for
  the controller.
* **Learned.** F1 (steam power) and F2 (refinery with blocking outputs) are stubs. Not early targets.

### 5.5 Rails and trains

Facts **[measured]**:

| item | value |
|---|---|
| rail entities in 2.1 base | `straight-rail`, `half-diagonal-rail`, `curved-rail-a`, `curved-rail-b`. The rail planner item `rail` places all four. The `elevated-*` rails exist only as dummies without Space Age. |
| `rail` | 1 stone + 1 iron stick + 1 steel for 2; `railway` (75 red+green; prerequisites `logistics-2`, `engine`), **both already in the default vocabulary** |
| locomotive | 20 engines + 10 circuits + 30 steel; 600 kW, burns chemical fuel (coal, solid fuel, rocket fuel); `railway` |
| cargo wagon | 40 slots; `railway`. Fluid wagon 50 000 units; `fluid-wagon` (200 red+green) |
| train stop, rail and chain signals | `automated-rail-transportation` (200 red+green), not in the default vocabulary |
| scripting | `LuaTrain.get_schedule()` returns a `LuaSchedule` (`add_record`); `LuaEntity.trains_limit` on stops; signals take `rail_layer` in `create_entity` |

* **Why not needed for the first rocket.** One belt carries 15 items/s. Iron ore averages 24/s. On 43 of 48 surveyed maps the executor
  finds its slots within 640 tiles (5 widen to 1 024) (local, `runs/slot_survey_r384.json`). A 400-tile belt costs about 600 iron
  plates against about 350 000 in a game **[derived]**. Players launch first rockets without trains.
* **When it is needed.** When the near ore runs out (longer games, a megabase, `DESIGN.md` 10), or when a resource is beyond
  belt-building time. Both arrive after the first rocket.
* **Order (2026-12-13).** Robots come before trains: R7 rails follow the robot steps R6a and R6b. This reverses the owners' 2026-12-03
  decision (4) in `docs/LEDGER.md` ("trains before robots"); Skytlz decided it on 2026-12-13, and under the owners' rule it stands unless
  Yunushan objects.
* **Script** **[designed]**, step R7:
  1. A **rail mover** in the router. 2.x rails have eight directions and curves of fixed shape, so the search state is (node,
     heading) on the 2-tile rail grid, with the four piece types as moves. Restricting the first version to orthogonal straights
     plus one fixed 90-degree turn shape keeps it small. That shape's piece list is measured once in the game, and the solver reads it
     from data, not from a typed table.
  2. An **outpost template**: a mining field into chests, inserters into a cargo wagon, a station at each end, one locomotive
     (fuel loaded by inserter from a chest at the home station).
  3. **One train per line, no signals.** A single train on its own track needs none. Signals and shared lines come only with a
     second train.
  4. A schedule by `LuaSchedule`: load until full, unload until empty.
  5. Placing pieces as ghosts and building them with the character (`LuaEntity.revive` charges nothing, so the executor charges
     the items and time itself) or with robots.
* **Strategist** **[designed]**: one new verb, `OUTPOST(resource)`: "open a remote field of this resource and bring it home by train".
  Its mask needs the bill (rails for the distance, a locomotive, wagons, a stop pair) and a reported route. It is a job of the
  builder (or of robots) whose duration comes from the job log. The observation gains remaining ore per resource near the base, a
  number the real backend can read and the simulator already tracks per slot.
* **Simulator.** An outpost is a capacity `T_i` with a start delay and a draw from the duration table. It is an easy model, which is
  another reason to leave trains until after belts are calibrated.
* **Learned.** Not a learning target before everything else in this document. The arena cannot hold a rail line, and the owners'
  wish ("how to set up train networks", `docs/SCRIPTED_EXECUTOR.md` 1) is a later wave.

### 5.6 Robots and roboports

Facts **[measured]**:

| item | value |
|---|---|
| roboport | 45 steel + 45 gears + 45 advanced circuits; logistics radius 25 (a 50 x 50 area), construction radius 55 (110 x 110); 7 robot and 7 repair-pack slots; 500 kW charging, 50 kW idle |
| construction robot | frame + 2 circuits; 0.06 tiles/tick, payload 1, 3 MJ; `construction-robotics` (100 red+green+blue) |
| logistic robot | frame + 2 advanced circuits; 0.05 tiles/tick, payload 1; `logistic-robotics` (250 red+green+blue) |
| passive provider and storage chests | 48 slots; `construction-robotics` or `logistic-robotics` |
| requester, active provider, buffer chests | 48 slots; **`logistic-system`** (500 red+green+blue+utility), near the end of the tree |
| flying robot frame | already made in every launch game (utility science needs it; about 600 in the seed-1000 game of 1.2) |
| scripting | ghosts by `create_entity{name="entity-ghost", inner_name=...}`; `LuaForce.create_ghost_on_entity_death` (a destroyed entity leaves a ghost that robots rebuild); `LuaEntity.order_upgrade`; logistic requests by `LuaEntity.get_logistic_sections()` and `LuaLogisticSection.set_slot` (which "silently fails if personal logistics are not researched") |

Three regimes, in the order the technologies arrive:

* **R6a, construction robots** (`construction-robotics`, chemical-science stage). **[designed]**
  - *Script.* The executor places the plan of a job as **ghosts**, not entities. A roboport network covering the base builds them from
    the items in its storage and provider chests. The executor's **roboport planner** puts roboports on a lattice of 50-tile pitch, so
    the logistic areas touch, and powers them from the pole network (the pole lattice planner is the model). Building becomes
    parallel: with n robots, a job's placements take about walking-free robot flight time instead of the character's walk.
    `create_ghost_on_entity_death` makes rebuilding after attacks real, and robots repair from the packs in the roboports. **The
    `repairs` class then becomes real.** Nothing else can make it real for a character without a player (`docs/EXECUTOR.md` 11.6).
  - *Strategist.* BUILD of roboports is an ordinary kind. Robots are items it must CRAFT or make in an assembler and that sit in
    roboports. New features: the number of construction robots, the share of the base inside construction coverage, the ghosts
    waiting. The builder-busy mask becomes a queue with several workers (option iii of `docs/LEARNED_LOGISTICS.md` 3.3).
  - *Simulator.* The one pending-job slot per environment becomes k slots, where k grows with robots and coverage. Job durations are
    drawn from a robot row of the duration table. The repair rate is fitted from logs, and loss rebuilding becomes a housekeeping
    draw.
  - *Learned.* Robot level R1 (place roboports so that ghosts get built) of `docs/LEARNED_LOGISTICS.md` 4.1.
* **R6b, logistic robots with passive and storage chests** (`logistic-robotics`, 250 units).
  - *Script.* The mall's output chests become passive provider chests. Construction robots then fetch bills from them directly, so
    the character no longer carries building materials. Personal logistic requests (robots deliver to the character) depend on
    whether a character without a player can hold a personal roboport and logistic sections (**[unverified]**; an E0-style probe settles it). **Correction (2026-12-13):** the personal roboport works on a player-less character, and its robots build, deconstruct and repair (`docs/CHARACTER_CONTROL.md` 9.1, probe 4); logistic sections are still unverified.
    If it cannot, the base's roboport network alone is enough for construction.
  - *Strategist.* No new verb; the courier's busy share falls.
  - *Simulator.* Hand-craft and bill fetches lose their trip time.
* **R6c, requester chests** (`logistic-system`). Requesters feeding machines and turrets. It comes so late (utility packs are a
  prerequisite) that it barely matters for the first rocket. It is listed for completeness and for the ammunition route of 5.8.

### 5.7 The circuit network: does it give the policy better signals?

**Short answer: not as observations; yes as local controllers; scripted, not learned.**

Facts **[measured]**: `circuit-network` (100 red+green, **not** in the default closure) unlocks the arithmetic, decider and constant
combinators, the power switch, the programmable speaker and the display panel. `advanced-combinators` (50 red+green+blue) unlocks
the selector combinator. The red and green wires have **no recipe** in 2.x: wiring is free once a combinator exists. Combinators draw 1 kW and
reach 9 tiles. Scripting: `LuaEntity.get_wire_connector(...)`, `LuaWireConnector.connect_to(...)`, `get_or_create_control_behavior()`;
the inserter and pump control behaviours have `circuit_condition`, `circuit_enable_disable`, and **`connect_to_logistic_network`**
(apidoc).

**As observations, the circuit network adds nothing.** The real backend reads the game state through the Lua API: every machine's
`status`, every inventory, belt contents, fluid levels and production statistics, at no cost and with no delay. A circuit network is
a sensor built from entities the agent must make, place and power, and it can only report a subset of what the API already reports.
The two backends' observations are built from the same `RawObs`, and the simulator has no wires. Reading circuit signals into the
policy would create a channel that exists in only one backend. The strategist's signals should come from what is already measured:
idle by cause, transport headroom, flow against ideal, builder busy, robot coverage. Those are the features of section 7.2.

**As controllers, the circuit network does real work.** The strategist decides every few game seconds to minutes, and some decisions
must be made every tick, inside the factory. The cases that matter on the rocket's path:

| controller | what it does | without it | wires needed? |
|---|---|---|---|
| **oil cracking balance** | pumps into the heavy-to-light and light-to-petroleum cracking plants switch on when the tank of the input oil is above a threshold | a refinery stops when one product backs up (heavy oil unused, light oil full); the factory's plastic and sulfur stop | yes (tank to pump), or `connect_to_logistic_network` once roboports exist |
| **backup steam power** | a power switch or an inserter that fuels backup boilers only when accumulators fall | not on the rocket's path in the default game (steam only) | optional |
| **ammunition loop** | an inserter refills the loop's belt only while the belt's content is below a level, so magazines are not dumped onto the belt | the loop fills and backs up into the mall; harmless if the loop's inserter is the only consumer | no: a belt that backs up is self-limiting |
| **mall stock** | an inserter stops putting items into a mall chest above N | the chest's bar (`LuaInventory.set_bar`) does the same with no wire | no |
| **train limits** | at most n trains head for a stop | `LuaEntity.trains_limit` with no wire in 2.x | no |

**Recommendation** **[designed]**: one controller is needed for the first rocket, the oil cracking balance. Make it a **template the fluid
solver emits** with the oil block: a tank on each cracking input, a pump, a wire and a fixed threshold condition. Add
`circuit-network` and the combinator items to the vocabulary only if a template needs a combinator; the cracking controller needs
none, since a pump reads a tank directly. The template's parameters (thresholds) come from the tank volume (25 000) and the plant's rate,
not from a typed number. Record it in the executor's piece table as a scripted decider (`circuit_templates`). It is not a
`virtual_scope` physics class, because the game runs it.

**Why not learn combinator logic.** Writing a combinator network is writing a program in a small language, with a sparse reward (a
cracking imbalance shows up as a stalled refinery tens of minutes later). It belongs to program synthesis, not to the placement
skills the arena trains. Nothing on the rocket's path needs a program more complex than "pump on when the tank is above x". A learned
alternative exists for the threshold itself: expose it as a parameter of the oil job and let a later skill choose it. That is a
one-number decision, not combinator learning.

### 5.8 Ammunition to turrets (defence)

Facts **[measured]**: gun turret range 18; an inserter fills a turret up to `automated_ammo_count` 10 magazines; the turret's ammo
inventory has 1 slot. Today the daemon keeps every turret at 10 magazines from the stockpile (`docs/EXECUTOR.md` 11.6).

| step | ammunition | repairs | turret placement |
|---|---|---|---|
| R3 | **courier refill**: a housekeeping job walks to the turrets whose magazines fall below 5 and loads them from its inventory (the same mechanism as refuelling, `docs/SCRIPTED_EXECUTOR.md` 5) | "no repairs" label (option B of open question 3 there): damaged stays damaged; destroyed things are rebuilt by rebuild jobs | scripted battery planner (`macro_defence.lua`) |
| R4 | **ammunition belt**: a mall row makes magazines onto a belt that loops past the turret batteries, one inserter per turret. A battery is a cluster of 4-8 turrets near a pollution edge, so the loop is short per cluster: a CONNECT(`firearm-magazine`) per battery, not a perimeter wall | as R3 | the battery planner, now also reserving the loop's tiles |
| R6a | belt as R4; construction robots fill new turrets when their ghosts carry item requests (**[unverified]**: whether a scripted ghost can carry an ammunition request in 2.1) | **construction robots repair** from packs in the roboports; destroyed turrets leave ghosts | as R4 |
| R6c | a requester chest and an inserter per turret, robots keep the chests filled | as R6a | as R4 |

* **Strategist.** Under `--defence` it already decides how much ammunition to make. New features: magazines per turret (minimum and
  mean), the share of turrets below 5, the share of batteries on a loop.
* **Simulator.** `sim/threat.py` assumes every turret always has ammunition while the stock has any. The overlay needs a supply rule.
  At R3 a turret's ammunition is refreshed only by courier visits (a housekeeping draw). At R4 a battery on a loop is supplied while
  the mall makes magazines. This is the re-fit that `docs/LEARNED_LOGISTICS.md` 5.1 already asks for (slice V).

### 5.9 Power poles, briefly

Covered by the existing plan: the lattice A* today, the router's pole mover at R4 (`docs/SCRIPTED_EXECUTOR.md` 3.1). Two additions
from this scope: rows bring their own poles (**[guess]**: one pole per two machines along the row, inside the row template); medium poles take
over from small ones by the stock-driven switch of 5.3 (`electric-energy-distribution-1` is in the default closure).

## 6. Game time and the builder

The one-builder rule (decided 2026-12-01) makes the builder's time the scarce resource, and it decides how a realistic game plays.

| measure | value |
|---|---|
| machines at 3 h, real default game | about 900 **[measured]** |
| real-builder furnace jobs, natural map, builder work only | 2 388 ticks for 10 jobs, so 4 s a job **[measured]**, `docs/EXECUTOR.md` 15.9 (its sums are over the connected jobs, 15.3) |
| the same in forest maps | about 5 400 ticks for 10 jobs, so 9 s a job **[measured]** |
| real-builder jobs in 8 `master` games (112 jobs, `--job-materials --real-builder`, `runs/logi_cal/logi_cal_s*.jobs.jsonl`) | job 23-57 s (median 25 s); builder work 3-9 s (median 4.6 s: walk 1.6 s, place 2.5 s for 5 placements); the rest, 20-48 s, is the measurement window **[measured]** |
| R1 cell jobs in a 3 h game | 24-27 s (iron, copper, brick), 52-61 s (steel; a three-craft measurement window) **[measured]**, 14.4 |
| 900 jobs | 1.2 h of builder work if the builder is released at the last placement; 6.3 h if it waits out every window **[derived]** |

Three levers, in order of size:

1. **Release the builder at the last placement** and measure the cell's flow passively (`docs/SCRIPTED_EXECUTOR.md` 5, an option for
   E3). The window is 20-48 s of a 23-57 s job (48 s for three crafts of steel), by far the largest part. Releasing the builder
   cuts 900 builds from about 6.3 h to 1.2 h. **Correction (2026-12-13):** measured with the release (slice 1, section 9), a job's own
   work was 17-18 s for steel furnaces and assemblers, not 4.6 s, so 900 builds would be about 4 h of builder time **[derived]**; after the
   release, walking is the largest part, and rows and robots matter more than this table says.
2. **Rows** (section 4): a row extension is next to the previous one, so the walk is short and the placements are few.
3. **Construction robots** (R6a): parallel builders.

`place_ticks` (the time charged per placement, 30 ticks) is a **[guess]** (open question 2 of `docs/SCRIPTED_EXECUTOR.md`). A human
places entities much faster when dragging a belt or a row. The guess should be bracketed in results, not trusted.

The strategist will in any case learn to launch with fewer machines than it builds today. The scripted strategist must be
re-tuned to that before its games are a useful baseline: it builds a furnace per decision, and has "no notion of the builder"
(`docs/EXECUTOR.md` 14.4).

**Ticks per second.** Today's real games run at 27 000-100 000 ticks/s on factories of at most 630 machines (`DESIGN.md` 7.4). Belts
and inserters multiply the active entities. **[guess]**: 5 000-20 000 ticks/s, so a 5 h game (1.08 M ticks) takes 1-4 minutes. That is
fine for evaluation and calibration, and too slow to train the strategist, which is why the simulator stays the training ground.

## 7. The PPO side

### 7.1 What stays

The strategist's MDP keeps its shape: discrete actions over kinds and items, a semi-MDP with time-scaled discounting
(`docs/PPO.md`), masks and encoding in `MacroCodec`, one codec for both backends. Every reconciliation step is an opt-in setting with its
own fingerprint (`logistics` stage, `JOB_SETTINGS` entries). The default spec and its fingerprint do not move. The training recipe
(`--force-research --force-launch --max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002`, with the KL anchor if its pull request
merges) carries over. One thing changes: the strategist must be **retrained under each new variant**. A checkpoint trained under
virtual logistics has never paid for a builder second.

### 7.2 What it sees and does

| | exists | to add (this scope) |
|---|---|---|
| verbs | WAIT, WAIT_LONG, MINE, CRAFT, BUILD, RESEARCH, LAUNCH; `REMOVE` (setting), `CONNECT` (belts stage) | `OUTPOST(resource)` (R7); nothing for upgrades, circuits or robots (they are kinds, items and solver switches) |
| features | `builder_busy`, `pending_job`, `skill_record`, `idle_cause`, `flow_eta`, `site_dist`, `ore_dist`, `water_dist`, `base_extent`, `entities_per_pack`, `link_tiles` (zero) | transport headroom per item (supply capacity of its lines against ideal demand); row fill per kind; courier busy share; construction robots, coverage share, ghosts waiting (R6); magazines per turret, share of batteries on a loop (defence); near ore left per resource (R7) |
| stock meaning | the stockpile | what the character can take: inventory + mall, storage and line-end chests (Q6) |

Every new feature must be filled by both backends (the rule of `docs/MACRO_SPEC.md` 10). The real backend reads it from the game, and
the simulator computes it from its own state.

### 7.3 What the simulator must add (Skytlz's area)

All of it vectorised, with no per-environment loop (the `FactorySim` rule):

1. **Durations from the real job log.** `sim/durations.py` exists and is fed a prior. Refit it from R3 and R4 logs:
   `scripts/fit_durations.py`, by kind, by machine count bucket, and by job type (build, connect, haul, refuel, rebuild, upgrade).
2. **Capacity.** Per item, a transport capacity `T_i` in items/s: the sum of its lines' capacities (15 per yellow belt, 30 fast,
   or a pipe's measured throughput), raised by CONNECT and by new rows, and capped by inserter rates per kind (`kind_util`). The flow
   model's per-item supply to consumers is `min(production, T_i)`. A kind's machines beyond their rows' capacity read "no ingredients".
   This is a `[B, I]` tensor and one `minimum` in the flow step.
3. **Two pools.** The stock the character can use (inventory, mall, buffers) and the production in flight. Hand crafts and bills draw
   only from the first. Line-end buffers fill from the second at their chest size. The proportional rationing of the existing flow
   model stays inside the production pool.
4. **Housekeeping occupancy.** Already designed (`docs/SCRIPTED_EXECUTOR.md` 6): arrival rates per machine-hour for haul, refuel,
   rebuild and upgrade, from the log.
5. **Several builders** at R6a: k pending slots, k from robots and coverage.
6. **Defence supply** (5.8) in `sim/threat.py`.
7. **Outposts** (R7): a delayed capacity.

The calibration loop is the one that just worked for the default game: the same 16 maps in the real game and in the simulator, the
scripted strategist on both, and the gaps ranked by how far they move launch time and machine counts. Run it at R3, R4 and R6, and
nothing is trained on a variant before its calibration is inside the real games' spread.

### 7.4 Learned skills

Unchanged in principle (`docs/LEARNED_LOGISTICS.md` 3.7.1, 4): arena levels 1-9 and 12a exist, a learned piece replaces a scripted
one when it wins on LOGI-EVAL, and skill training is deferred behind the scripted executor. With rows, the first candidate becomes
"extend a row by one machine" (4-8 placements, a level 4/5-sized task), which is a better first replacement than a whole cell.

## 8. Risks

1. **The builder bottleneck** (section 6) may make realistic games much slower than today's 4 h, and the scripted strategist
   underperform until it is re-tuned. Lever order as in section 6.
2. **Unverified behaviour of a character without a player**: personal roboport and logistic sections, walking while crafting, death
   and respawn, repairs. Each needs a short game probe (the E0 style of `tests/test_probes_real.py`) before its step is designed in detail.
   **Correction (2026-12-13):** probed since (`docs/CHARACTER_CONTROL.md` 9.1, and E0 on `master`): a player-less character crafts while
   walking; its personal roboport builds, deconstructs and repairs; it dies and leaves a corpse that a new character recovers by mining; it
   cannot repair by hand. Logistic sections are still unverified.
3. **2.x fluids.** A segment whose extent passes 320 tiles carries nothing, and nothing warns, so every long line needs its pumps
   placed by rule (section 5.4, measured). The probes found no throughput limit from fill or length up to one pump's rate.
4. **Layout lock-in.** A row-and-bus executor is a strong baseline that learned pieces must beat. If the owners want learned layout to
   look different, rule 3.7.1 already judges by outcomes, not by agreement with the script, so this does not lock anything in.
5. **Simulator fidelity of capacity.** `T_i` treats all lines of an item as one pool. A starved row next to a saturated one is a
   placement error that the pool hides. It is a known error and must be listed in `docs/SIM.md` 6 when added.
6. **Determinism.** Real games of the recent local calibration work replayed deterministically per seed; the earlier job-play games
   did not under load (`docs/EXECUTOR.md` 14.4). New solvers must not add nondeterminism (no wall-clock budgets in plans that
   execute), or A/B comparisons need many more games.

## 9. Order of work, owners and gates

Every step is an opt-in setting, every result prints its `virtual_scope` and piece table, and the default game stays as it is.

| step | content | gate (measured, on the 16 calibration maps unless said) | owner |
|---|---|---|---|
| **R2 finish** | real-builder step 2 (every kind the cell solver plans is a job kind, `docs/EXECUTOR.md` 15.9); 80-slot inventory; release the builder at the last placement | scripted strategist launches on 16/16 maps under `--real-builder`; job log has every solid kind | Yunushan (executor); Skytlz runs the real-game evaluation |
| **R3** | courier hauling, refuelling, restocking (housekeeping jobs); `REMOVE`; `caps_off` read by the mod; courier ammunition refills (defence) | as above, plus `virtual_scope` without `inventory_bonus`, `hand_craft_from_stockpile`, `free_clearing`; durations table refitted; simulator within the real spread | Yunushan (executor), Skytlz (simulator refit, calibration) |
| **Q1 decision** | rows/fields/columns against cells (section 4) | R3 job log: CONNECT per machine, job seconds per machine, poles per machine | both (issue first; Yunushan's area) |
| **R4** | `connect` and `remove` verbs in the mod; router plans executed; splitters and lanes; mining fields onto belts; furnace columns with coal lanes; power block; fluid probes then oil block with the cracking controller template; pumps wherever a segment's extent would pass 320 tiles; ammunition belts; stock-driven switches | scripted strategist launches under `--logistics belts` with `virtual_scope` = `hand_mining_bookkeeping` (+ `repairs` with defence, unless "no repairs"); simulator capacity model added and calibrated | Yunushan (solvers, mod), Skytlz (capacity model in `FactorySim`, `RawObs` fields via the shared spec) |
| **PPO retrain** | the strategist trained under the R3/R4 variant with the fitted overlay; then real games | a policy that launches on most of the 16 maps; compared with the scripted strategist on the same maps | Skytlz |
| **R5** | real hand mining; character death and respawn | no physics class left without enemies | Yunushan |
| **R6a** | construction robots: ghosts, roboport planner, rebuild by `create_ghost_on_entity_death`, robot repairs; k-builder simulator | `repairs` real; defence games without virtual physics | both |
| **R6b** | logistic robots, provider and storage chests for the mall; personal logistics if the probe allows | courier busy share falls; launch time measured | both |
| **R6c** | requester chests (turrets, machines) | optional for the first rocket | both |
| **R7** | rails: rail mover, outpost template, one train per line, `OUTPOST(resource)` | optional for the first rocket; needed past it | both |
| **MK** | map knowledge (section 3): survey and nest reads limited to charted chunks; charting by the character and by radars (radar as a kind, shared `spec.py`); a `virtual_scope` class for the full-map reads until then; the simulator's "unknown until charted" term. Not started; its place in the order is open | no executor read outside charted chunks (a counter of such reads is 0); the launch rate on the 16 maps against the full-map game | both (the mod's reads and radars: Yunushan's executor area, issue first; the simulator term: Skytlz; radar as a kind: shared) |

**Slice 1 (local, 2026-12-11, `local/logistics-overlay` `90e0794` + `f679a79`; `docs/EXECUTOR.md` 15.11).**  The R2-finish row for the solid kinds:
steel and electric furnaces, the 80 solid assembler kinds and the lab are builder jobs (`MacroSpec(builder_kinds=True)`), the builder is
released at the last placement, the bill's wood is mined (issue 61 fix b).  Measured on the 8 old maps (not the 16 calibration maps):
8/8 launches, every included kind built is in the job log (28), but 7.38 h median against 4.28 h without the new kinds: about 320 jobs a
game keep the one builder busy 17-24 % of the game (1314 refusals a game), and the cell bills (6.5 inserters and chests per assembler)
add 1.15 h of hand-crafting.  The job log for slice 2 (durations refit): `runs/logi_cal/logi_bk2_old_s*.jobs.jsonl` (local).  Next in this
row: the drills, the fluid kinds and the silo (15.9 step 2 for the rest); what shortens the game again is a second builder or robots
(R6a) and a mall for the bills (R6b), not the window, which no longer holds the builder.

**Step 1 of the parallel work on issue 64 (local, 2026-12-11; `docs/EXECUTOR.md` 15.12).**  The real game plays
`MacroSpec(builder_jobs=True, builder_kinds=True)`: the codec's busy clause, "a steam engine stands" for the new builder kinds, the
cell's site in `site_ok`, `pending_job` from the real backend.  8/8 launches on the old maps, no BUILD refused by the game (1314 a
game in slice 1).  A probe of the cells found the daemon filling one input chest of a cell that has one per inserter (circuit cells at
0.22 of their rate); fixed, the games launch in 5.17 h median (6.02 before, 4.28 with the R1 kinds); what is left is the cells' bills
and the one builder.  Next: the drills (step 2); the chemical plants wait for the fluid cells.

What can start now without waiting on anyone, in Skytlz's own area: the capacity tensor `T_i` and the two-pool stock in `FactorySim`
behind a `SimConfig` flag, tested against the existing flow model with all capacities infinite (bit-identical default). The real-game
throughput numbers of section 1.2 give its first sizes. Everything executor-side starts with an issue to Yunushan carrying this
scope's recommendations, as `CLAUDE.md` asks.

## 10. Owner questions (each with a recommendation)

| | question | recommendation |
|---|---|---|
| Q1 | Unit of building: per-machine cells joined by CONNECT, or rows, fields and columns off a bus, with cells only for singletons? | Rows (section 4). Decide on the R3 job log. |
| Q2 | Stock-driven solver switches (belt and inserter tier, pole tier, explosives) as the way tiers enter the game, with no strategist verb? | Yes; it extends the cliff switch that already exists. |
| Q3 | Circuit controllers as scripted templates of the solvers, listed in the piece table and not in `virtual_scope`? | Yes; only the oil cracking controller is needed for the first rocket, and it needs no combinator. |
| Q4 | Trains outside the first rocket's scope (R7 after robots)? | Yes (section 5.5). This reverses the owners' 2026-12-03 decision (4) in `docs/LEDGER.md` ("trains before robots"): Skytlz decided on 2026-12-13 for robots before trains, and under the owners' rule it stands unless Yunushan objects. |
| Q5 | Repairs: "no repairs" until construction robots, rather than declaring `repairs` virtual? | Yes, option B of `docs/SCRIPTED_EXECUTOR.md` open question 3: it makes R5 the first step without virtual physics even with enemies. |
| Q6 | `RawObs.stock` under real logistics = inventory + mall + storage + line-end chests (shared `spec.py`)? | Yes; items on belts and in machines are not stock. |
| Q7 | A `place_ticks` bracket (for example 6, 15 and 30 ticks) in every realistic-game result instead of one guessed value? | Yes; it is the largest unmeasured number in the game time. |

## Sources

* Counters of the default calibration's second run: `runs/play/real_cal_hwfs_s*.counters.jsonl` (local, 16
  games, 2026-12-10), summarised in section 1.2 by a one-off script (sums of `moved.ingredients.inserted`, `lab_packs`, `fuel`;
  `drill_output.removed`; `steam.inserted`; divided by the counter time `t`).
* Prototype numbers: `factorio_rl/gamedata/cache/data-raw-dump.json` (2.1.25), read 2026-12-10: recipes and their unlocking technologies,
  `transport-belt.speed`, `underground-belt.max_distance`, `inserter.*`, `pipe-to-ground` connections, `pump.pumping_speed`,
  `utility-constants.default_pipeline_extent`, `locomotive`, `cargo-wagon`, `fluid-wagon`, `roboport`, robots, `logistic-container`,
  combinators, `ammo-turret.gun-turret`, `boiler`, `generator.steam-engine`, `offshore-pump`, `rocket-silo.rocket_parts_required`,
  `rail-planner.rail`.
* Lua API: `tools/apidoc.py` for `LuaEntity.order_upgrade`, `LuaSurface.create_entity` (`fast_replace`, `character`, `entity-ghost`,
  rail signal variants), `LuaEntity.revive`, `LuaItemStack.build_blueprint`, `LuaTrain.get_schedule`, `LuaSchedule.add_record`,
  `LuaEntity.trains_limit`, `LuaEntity.get_logistic_sections`, `LuaLogisticSection.set_slot`, `LuaEntity.get_wire_connector`,
  `LuaWireConnector.connect_to`, `LuaPumpControlBehavior`, `LuaInserterControlBehavior`, `LuaInventory.set_bar`,
  `LuaForce.create_ghost_on_entity_death`.
* Repo documents cited by section: `docs/LEARNED_LOGISTICS.md`, `docs/SCRIPTED_EXECUTOR.md`, `docs/EXECUTOR.md`,
  `docs/MACRO_SPEC.md`, `docs/SOLVER_CELLS.md`, `docs/SOLVER_CONNECT.md`, `docs/SOLVER_FLUIDS.md`, `docs/MICRO.md`,
  `docs/MICRO_LEVELS.md`, `docs/MAP_SURVEY.md`, `docs/LEDGER.md`, `DESIGN.md`, and Skytlz's local notes of measurements.

## What was not verified

* Every **[unverified]** item above: lab-to-lab pack passing in 2.1; belt-flow reading through
  `LuaTransportLine`; logistic sections on a character without a player (its personal roboport works: `docs/CHARACTER_CONTROL.md` 9.1); ammunition item requests on a
  scripted ghost.
* The peak-to-average ratio of the flows in section 1.2 (only game averages were computed).
* The ticks-per-second figure for a belt-and-inserter base (section 6) is a guess.
* No game was started for this document.
