# Learned logistics: from virtual item movement to real inserters, belts, pipes and robots

Status: design, written 2026-12-01 on `Yunushans_Branch`; reworded 2026-12-02 for the direction change (scripted solvers first, learned skills replace them piece by piece: sections 3.6, 3.7 and 3.7.1, and `docs/SCRIPTED_EXECUTOR.md`).  No code exists for anything in this
document except where a section says "exists".  Every claim carries one of four labels:
**[measured]** (a number from a run or from the installed game's files, with its source),
**[derived]** (arithmetic on measured numbers, the inputs named), **[designed]** (a decision of
this document, not yet tested) or **[guess]** (a number or a belief with no measurement behind
it, which includes every estimate and extrapolation; each has a way to settle it in section 9).

Two decisions of the owner of this branch bind everything below (`docs/LEDGER.md`):

1. **A realistic game first, then the learning** (2026-12-02, Yunushan, accepting the memo of Skytlz).
   Realistic logistics arrive first through scripted solvers in the executor: real belts, inserters and
   pipes, a character that walks and carries a real inventory, no daemon moving items for free.  Learned
   skills then replace scripted pieces one at a time, wherever a skill beats the script on LOGI-EVAL
   (the rule is section 3.7.1).  This replaces the decision of 2026-12-01 "everything is learned, not
   from scripted templates or a scripted router" as the rule for the first realistic stages.
   **Everything learned stays the end goal.**  Scripted pieces are the starting executor and the
   baselines, not scaffolding that must be argued away: each is replaced when a learned piece beats it,
   and not before.
2. **Fidelity before win rate** (2026-12-01).  A game that is one to one with real Factorio and launches
   in 50 % of the games is preferred to an abstracted game that launches in 95 %.  Nothing below
   trades realism for launch rate, and section 7 therefore measures something other than wins.

What the 2026-12-02 rewording changed: this header, the summary, 2.2, 2.3, the defence table of 2.5,
3.1, 3.2, 3.3, 3.6, 3.7 (with the new 3.7.1), the gates (4.2, 8), 5.1, 7.2, the wave plan (8), and risks
and decisions (9).  The new document `docs/SCRIPTED_EXECUTOR.md` inventories the scripted pieces, designs
the scheduler and the duration table, and cuts the next wave.

## 0. Summary

* **What is virtual.**  Four things, all in mod scripts: the daemon that moves items and fluids
  between machines and one stockpile every 30 ticks, the planner that packs machines four to a
  7x7 block with no room for logistics, the character that is the stockpile (never moves, cannot
  die, 20 000 extra inventory stacks), and the free relocation of exhausted drills (section 1).
* **What the micro environment proves.**  A 250 k-parameter convolutional PPO policy learns to
  place a drill and a furnace so that the real game smelts plates (99.5 - 100 % of episodes,
  two seeds, from the plate reward alone) and two such lines (98.6 %, one run).  The
  four-entity chain with an inserter and a chest was learned only with two shaping terms
  (99.5 %, one run); the unshaped run stopped at 250 k episodes, before the shaped run's chain
  caught on (450 k - 540 k, section 4.2).  That is the whole evidence (section 1.2).
* **Recommendation.**  Scripted solvers are the executor first (owner decision of 2026-12-02): a BUILD
  is a *job* that a solver carries out through a fixed interface, and learned skills replace scripted
  pieces one at a time, wherever a skill beats the script on LOGI-EVAL (section 3.7.1).  The learned end
  state is unchanged: goal-conditioned local skill policies on a grid window, acting with primitive
  absolute placements `(entity, x, y, direction)` as in the micro environment, plus a `remove` action
  and short scheduled `run` windows so that a skill can look at measured flow.  The strategist's action
  set keeps `BUILD(kind)`; a BUILD becomes a *job* that places the machine and connects it to existing
  ports.  A second job type, `CONNECT(item)`, extends a belt, pipe or power line from a source port toward
  a starved region, because no local window can own global routing (section 3).  Discovered stamps come
  later as macro-actions; the pen action set for belts and pipes is the fallback after a cheaper remedy
  (game-read planes of unconnected ends) has been tried (section 3.6).
* **Curriculum.**  A ladder of fifteen numbered levels (the existing 1 to 3, the unshaped rerun
  3u, and new levels 4 to 15, among them fuel feed, mining onto a belt and CONNECT) plus two
  fluid levels F1 and F2: eighteen rows, ending in a belt-fed red science block (level 15).  Each has a scripted oracle (the solver that starts as the executor's piece, and the demonstration source) and a random baseline.  Shaping is replaced by reverse curriculum from
  oracle prefixes, hindsight relabelling of the sink, demonstrations with a KL leash and
  auxiliary predictions (section 4).
* **A BUILD job costs game time, and a 20-hour cap has to pay for it.**  About 45 s of game time
  per job against 2 s today (**[guess]**); at most 1 600 jobs fit in 20 hours even if the builder
  never rests (**[derived]**: 72 000 s / 45 s), and learned policies placed 1 400 - 3 500 machines
  under virtual logistics (section 3.3).  Builds run beside the running factory (decided).
* **Decided by the owner on 2026-12-01 and 2026-12-02** (`docs/LEDGER.md`, section 9.2): a learned `CONNECT` and a learned site choice own global layout as the end state (scripted solvers do the first realistic stages and learned pieces replace them, section 3.7.1); the cap is 20 game hours (results also reported at the
  14 h mark); builds run alongside the factory; biters are there from the start, with pollution,
  evolution and expansion as in the game; free power in the arenas until steam is taught; the
  agent makes everything it places; the character's inventory is realistic (from stage 1 is a
  design choice, section 2.3); clearing trees and rocks is not free; hand mining becomes real,
  later; the character as courier is accepted, and it can be killed and respawns; the pen is an acceptable fallback; the camera rule is accepted; the arenas have no biters; fuel is free until the fuel level is trained.  How and when
  each is done is **[designed]**.
* **Wave 1.**  Seven slices (A to G).  Its end-to-end deliverable, reworded 2026-12-02: the arena engine
  and the curriculum levels with scripted references and success rates measured in the game (slices A to
  C), the evaluation (G), the `MacroSpec(logistics="inserters")` variant (F) and the job protocol (E), and
  the level-4 solver (the oracle stub first, a learned checkpoint later) building one BUILD kind inside a
  real macro game under that variant.  The learned part of the original deliverable is a success rate over
  unassisted episodes without shaping terms (at or above floor(ideal) - 1; 90 % for levels 3u, 4 and 5,
  80 % for level 8 band A; round-number gates, section 4.2); it is a learned skill's entry gate in
  section 3.7.1 and waits for skill training, which is deferred behind the scripted executor (ledger, 2026-12-02).
* **Honest risk.**  The biggest unknown is whether absolute placement can learn a belt run of
  10 - 40 tiles from sparse reward.  Since 2026-12-02 it no longer decides whether the first realistic
  game exists (scripted solvers provide it); it decides when a learned piece can replace the scripted
  router.  Level 3, four placements, was not learned without shaping in a run of 250 k episodes; that run
  was too short to call it a failure, and a longer control comes first (section 4.2, section 9 risk 1).
  Factorion states that building from markers alone is still open (section 3.5).

## 1. Where things stand

### 1.1 What is virtual today, file by file

| file | what it does that the real game does not | source |
|---|---|---|
| `mod/factorio_rl_bridge/scripts/macro_logistics.lua` | every 30 ticks (`cfg.period`) moves finished products from each machine to the stockpile while `stock < cap`, tops up ingredients in whole crafts, fuels burner machines, empties drill chests, gives boilers water and passes steam to engines, credits offshore-pump water to the stockpile, feeds labs and the silo | file header; `docs/EXECUTOR.md` section 4 |
| `.../macro_plan.lua` | lattice of pole nodes, pitch 7; a 7x7 block holds four 3x3 machines, nine 2x2 furnaces, six boilers, two steam engines or one refinery; ore blocks have four drill slots dropping into a shared chest row; poles by A* over the lattice.  No tile is reserved for belts, inserters or pipes | file; `docs/EXECUTOR.md` section 5 |
| `.../macro.lua` (`do_build`, `move_drill`, `gather_slot_ore`, `relocate_drill`) | BUILD takes a fixed 120 ticks wherever the site is, takes the machine and any chest and poles from the stockpile, clears trees and rocks for free; an exhausted drill is moved with its chest to a fresh slot at no cost, or picked up into the stockpile; a burner drill's slot ore is gathered under it (ore is moved, not created) | `do_build` lines 501 - 602; `docs/EXECUTOR.md` sections 1 and 5 |
| the character | the stockpile is its inventory, enlarged by `character_inventory_slots_bonus` (`inventory_bonus` = 20 000 stacks, `macro.lua` line 52); it never walks and has no reach limit; it is indestructible in every mode (`destructible = false` is set unconditionally, `macro.lua` line 194) | `docs/EXECUTOR.md` sections 1 and 11.1 |
| `.../macro_defence.lua` and the defence part of `macro_logistics.lua` | turrets are loaded to 10 magazines and flamethrower turrets to 100 units from the stockpile with no transport; all damaged entities regain 60 health per daemon run (120 per second) at once, "as a fleet of construction robots would", while repair packs last; the rate is an assumption | `docs/EXECUTOR.md` section 11.6; `DESIGN.md` section 9 |
| `factorio_rl/spec.py` (`MacroCodec.caps`, `site_ok`, `pole_need`) | stock caps `max(cap_base, 120 s x consumption)` stand in for blocked outputs; `site_ok` and `pole_need` summarise the planner | `docs/MACRO_SPEC.md` sections 3 and 4 |
| `factorio_rl/sim/factory_sim.py` | no geometry at all: a fluid-flow model with ore slots, a sampled pole-line length and a flat 120-tick build; 4096 envs, 180 k - 280 k decisions/s on one RTX 4070 S | `docs/SIM.md` sections 1 - 3, 6; `DESIGN.md` section 7.4 |

The reported launches are under exactly this abstraction: 6 of 8 maps, median 6.0 game hours for
the policy of `DESIGN.md` section 7.2, 7 of 8 and 12.5 h for the scripted strategist.  Those
numbers are **[measured]**, one game per cell, and they are not unassisted wins.  Section 7.2
states the stage-0 row that every later stage is compared with.

### 1.2 What the micro environment proves

`docs/MICRO.md` and `DESIGN.md` section 8.  A 12x12 arena with a random iron patch; the agent
places entities one at a time with `(entity, x, y, direction)`; the real engine mines, drops and
smelts; reward is 0.1 x plates in a 3600-tick window.  Masks are `can_place_entity` results
(compared with a fresh call for more than 270 000 mask bits, no difference).

| level | task | random | scripted oracle | PPO, small convolutional policy | what it rests on |
|---|---|---|---|---|---|
| 1 | drill -> furnace | 0.198 % of 65 536 episodes produce | 14.0 plates, 100 % | 100 % and 99.5 % of 1 024 evaluation episodes, after about 120 k episodes (40 s) | two seeds; the flat MLP reached 47 % and 23.5 % |
| 2 | two lines | 0.845 % one chain, never both | 27.99 plates, 99.95 % | 98.6 % both lines | one run |
| 3 | drill -> furnace -> burner inserter -> wooden chest | 0 of 65 536 | 14 stored, 100 % | 0 % from plates stored alone (250 k episodes, entropy unchanged); 99.5 % with `shaping_ore` 0.3 and `shaping_smelted` 0.25, after 479 k - 549 k episodes | one run each |

Throughput **[measured]**: 13 224 episodes/s random and 7 324 working on 4 servers x 256 arenas;
8 servers give 1.2 - 1.7 x that (`docs/MICRO.md` section 6).  Those figures are for level 1 with
two placements per episode.  There the 3600-tick window is 82 % of the cost and the two `step`
calls together are 10 % (6.7 ms for 256 arenas, both calls, not each).  Longer episodes shift the
cost to the placement calls.  **[guess]** for a 30-placement episode: about 3 000 episodes/s on
four servers.  `docs/MICRO.md` section 5 also shows that replies of more than 4 kB stalled for
41 ms each until `TCP_QUICKACK` was re-armed, so reply size matters (section 3.2).

Caveats that bound what can be claimed: all training results are single runs of 3 - 8 minutes;
only level 1 has a second seed; the arena is 12x12, clean and isolated; every burner entity is
fuelled by the environment; episodes are synchronous with a fixed length; the policy lives in
`scripts/micro_train.py` and not in `factorio_rl/agent`; the wire format limits an arena to 16x16
tiles and a level to 4 095 actions (`docs/MICRO.md` section 10).

### 1.3 What it does not prove

* That a policy can learn anything longer than four placements without shaping.  Level 3 is the
  only data point for a chain, and it needed shaping.
* That anything learned in an arena works on a real map window with water, trees, ore, other
  entities and a power network.
* That a policy can place a *belt*.  The micro environment has no belt, splitter, underground,
  pipe or pole, no way to remove an entity, and no electric power.
* That the strategist can use skills whose outcome varies.  Its MDP assumes `BUILD` works when
  the mask says so.

## 2. Target: what "one to one" means, stage by stage

### 2.1 Definition

A game is one to one with Factorio, for this document, when every item and fluid moves between
two machines, or between a machine and a store, only by an entity that the game simulates (an
inserter, a belt, a pipe, a robot, or the character acting under the game's own reach and speed
limits), and every entity the agent uses was placed by the agent and paid for.  It is measured,
not asserted: section 7 defines the share of item movements done by real entities.  Everything
that is still virtual after a stage is listed in the "still abstracted" row below and must be
printed in the header of every result (CLAUDE.md: a launch under virtual logistics is not an
unassisted win).

**Everything the agent places is its own product** (owner decision of 2026-12-01).  Belts,
inserters, assembling machines, poles and every other placed entity come from the agent's own
production, by hand craft or by an assembler; nothing is granted.  What already holds today: the
audit of `DESIGN.md` section 7.2 fails a game in which anything was held or placed that was not
produced (545 poles placed against 584 produced in an audited launch), and assembler kinds for the
inserter, belt, pipe, both chests and the small and medium pole exist in the default spec
(section 6).  What the variants must add (**[designed]**): kinds and recipes for the items they
place that the default closure lacks (underground belt, splitter, pipe-to-ground, long-handed,
burner and fast inserter, later the robot items).  The micro arenas are the exception, as a
training rig: a level's inventory hands the skill its entities, as every level does today.  In
full games the BUILD and CONNECT masks require the bill of materials in stock and the job's
inventory is taken from stock (sections 3.3 and 3.7); the audit checks full games only.  The reset gives the character `START_ITEMS` (`spec.py`): 8 iron plates, 1 wood, 1 burner mining drill and 1 stone furnace, the game's own freeplay start apart from the pistol and ammunition, so it is not a grant (**[derived]** from the repo's comment on `START_ITEMS`; the freeplay script itself was not read).

### 2.2 The stages

| | stage 0 (today) | stage 1: inserters and chests | stage 2: belts, splitters, undergrounds, pipes | stage 3: logistic and construction robots |
|---|---|---|---|---|
| opt-in name | default spec | `MacroSpec(logistics="inserters")` | `logistics="belts"` | `logistics="robots"` |
| real movement | none | machine <-> adjacent chest, machine -> machine by inserter or direct insertion (inserter reach 1 tile, long-handed 2) | everything between machines of one factory, solid and fluid; water to boilers, steam to engines; ore from drills | movement between provider, storage and requester chests; building ghosts; repairs |
| removed from the abstraction list | - | daemon transfers inside a cell; the free hand-over of drill output; the pole lattice as the only wiring; "exhausted drills move free" | daemon transfers between cells; offshore-pump water credit; steam hand-over; the stockpile as a hub | the character as the only courier and builder; instant repairs and ammunition |
| still abstracted | everything | movement between cells (daemon, now between depot chests and the stockpile, rate-limited by walking); BUILD and hand craft from the character's real 80-slot inventory and a main store of chests | the character's hands (mining, hand crafting, taking from depots, placing outside robot range) | clearing of trees and rocks; hand mining as bookkeeping |
| strategist changes | - | extra items in BUILD cost, new vocabulary, measured-flow features, `REMOVE`, `CONNECT` | space features, builder-busy feature | robot kinds, roboport coverage features |

**Who does the work in each stage** (owner decision of 2026-12-02).  The stages say what is real, not who
makes it real.  Every stage is first played by scripted solvers behind the job interface (inserter
cells, short and long belts, pipes, poles, fuel feed, walking and carrying, clearing; the inventory is
`docs/SCRIPTED_EXECUTOR.md` section 3), so the first game with no virtual class does not wait for a
trained skill; a learned skill replaces a scripted piece when it beats it (section 3.7.1).  The
abstraction list of each stage is therefore the same whichever executor ran; the executor is named in
every result besides.

Why this order, from the game's own data (the dump `data-raw-dump.json`, section 2.6): the
burner inserter, wooden and iron chests and the transport belt need no research; the inserter
needs `electronics` (trigger: craft 10 copper plates); the long-handed inserter needs
`automation` (10 red units); pipe, pipe-to-ground, offshore pump, boiler and steam engine need
`steam-power` (trigger: craft 50 iron plates); splitter and underground belt need `logistics`
(20 red units).  Robots are not at the end of the tree but they are late: `robotics` (75 units
of red, green and chemical) is already in the default spec, because `utility-science-pack`
requires it and uses the flying robot frame.  `construction-robotics` (100 units) and
`logistic-robotics` (250) are optional technologies; passive provider and storage chests come
with them, but the requester, active provider and buffer chests need `logistic-system` (500
units including utility packs), the very end of the tree.  So the stage order is also the order
in which a player gets the tools, and the part of stage 3 that moves items on request (requester
chests) is available only after nearly everything else is researched.

### 2.3 Stage 1: inserters and chests

The character stays the courier between cells (owner decision of 2026-12-01: accepted, as a human plays the early game, with walking and reach enforced): a cell has a *depot* chest, and the daemon moves
items between depot chests and the stockpile, rate-limited by the character's real walking speed
and reach (`running_speed` 0.15 tiles/tick, `build_distance` and `reach_distance` 10 tiles,
**[measured]** in the dump).  This is DESIGN.md rung 2 (the hauler) merged into the owner's
order; it is the honest remainder, not a stand-in for belts.  The fuel of the furnaces and the
filling of depot chests stay with the daemon in stage 1 and are named in `virtual_scope` (the
fuel level of the ladder, level 6, removes the first).  What becomes real: the drill's output
goes by inserter or direct drop into a chest or furnace, plates come out by inserter,
assemblers are fed by inserters from chests or from each other.  What the solver must handle, scripted first and learned later:
inserter pickup and drop tiles (the micro environment already reads them from the game), and the
inserter's real rate.

**The inventory is real** (owner decision of 2026-12-01, `docs/LEDGER.md`); doing it from stage 1, with the stockpile kept as storage chests the character walks to, is **[designed]**.  `inventory_bonus` goes and the character carries the game's 80 slots (`inventory_size` 80, **[measured]** in the dump; stack sizes: iron plate 100, wood 100, stone 50).  "The stockpile" in this section then means the character's inventory plus a main store of chests that the daemon keeps and the character walks to.  A trip carries at most 80 stacks, and a TAKE, a hand craft or a BUILD needs its items in the inventory or in a chest within reach (10 tiles, **[measured]**).  Consequences, all **[designed]** or **[guess]**: a trip of 100 tiles each way takes 2 x 100 / 0.15 = 1 333 ticks, about 22 s (**[derived]**), so hauling is rarely the limit for plates but is for bulky items and mixed loads; the mask's "in stock" means in the inventory or in the nearest store; the stage 1 throughput of a base and the game-time estimates of section 3.3 gain a carrying and walking term that is a **[guess]** until slice E logs real trips; and the simulator's overlay needs a carry capacity and a trips-per-job field (section 5.1).

**[derived]** from prototype data in the dump: an inserter turns at `rotation_speed` 0.014 of a
turn per tick, so a half turn takes 0.5 / 0.014 = 35.7 ticks and a full pick-and-drop cycle about
71 ticks, 60 / 71 = 0.84 items/s chest to chest (extension time ignored).  The wiki's 0.86 items/s
(70 ticks, https://wiki.factorio.com/Inserters) agrees.  The gear recipe takes 2 plates and 0.5 s
(default `energy_required`) and the assembling machine 1 has `crafting_speed` 0.5, so at full
speed it needs 2 plates/s: one inserter caps it at 0.84 / 2 = about 42 %.  This is the kind of
real constraint the virtual daemon hides.  Slice A measures the rate in the game (section 8), so
that nothing downstream rests on the wiki.

### 2.4 Stage 2: belts, splitters, undergrounds and pipes

The stockpile as a hub disappears.  Plates leave the smelters on belts; the character's inventory
holds only what it carries (the game's default size, which it already has from stage 1, section 3.7).  Its access to
building material is by taking from *mall chests* at the end of the factory's belts within its
reach, at the cost of walking (**[designed]**: a TAKE inside BUILD, charged walking time at 0.15
tiles/tick).  Facts the skills face (section 2.6): yellow belt 0.03125 tiles/tick = 1.875
tiles/s, about 15 items/s (wiki); underground belt `max_distance` 5; pipe-to-ground
`max_underground_distance` 10; a pipe holds 100 fluid.  A belt tile costs 1.5 iron plates (1
plate + 1 gear per two belts), a pipe 1 plate, an underground pair 10 plates + 5 belts (7.5 + 10
= 17.5 plates per pair of ends).

How much of that a game needs is a **[guess]** to be replaced by the job log: 3 - 10 belt tiles
per machine.  The machine counts are not 300: the learned policy builds 1 400 - 3 500 machines
and the scripted strategist 500 - 700 (`DESIGN.md` section 7.1), and real games reached 3 500
(section 7.2).  That is 1 500 - 35 000 belts, 2 k - 53 k plates, 1 - 21 % of the 248 k iron ore
of the whole game (`DESIGN.md` section 1).  So the item cost of logistics is small for the
scripted factory and not negligible for the learned one; the larger cost is game time (section
3.3), space and the policy's competence.

Water and steam become real: an offshore pump, pipes to boilers, pipes or direct adjacency from
boilers to engines.  Fluids are the hardest part of the ladder: oil products back up and block
(a refinery stops when any product is blocked, which the daemon hides through the cap rule,
`docs/EXECUTOR.md` section 4).  The wiki notes that the fluid system was reworked in 2.0.7 so
that throughput is proportional to how full a segment is (https://wiki.factorio.com/Pipe), so
flow cannot be modelled by a fixed pipe rate; it is something for the real engine to teach
(section 5).

### 2.5 Stage 3: robots, and the defence mode (biters from the start)

Roboports have `logistics_radius` 25 and `construction_radius` 55 (installed `entities.lua`), a
50x50 and a 110x110 area (https://wiki.factorio.com/Roboport); a construction robot flies at 0.06
tiles/tick (3.6 tiles/s), a logistic robot at 0.05, payload 1 each without research.  The learned
tasks are *where to put roboports and chests* so that ghosts get built and requests get filled,
and *what to place as ghosts*.  A ghost is `create_entity{name="entity-ghost", inner_name=...}`
(`tools/apidoc.py LuaSurface.create_entity`, variant `entity-ghost`), so the skills of stages 1
and 2 run unchanged in "ghost mode" and are executed by robots: the ladder does not start again.

The abstractions of the defence mode, and where each goes:

| abstraction in `--defence` | removed by | how |
|---|---|---|
| the character is indestructible (in every mode, `macro.lua` line 194) and is the stockpile | stage 1 for the stockpile (it becomes storage chests, section 2.3; **[designed]**); for the character, killable with respawn (owner decision of 2026-12-02), from stage 1, built in wave 2 (**[designed]**, paragraph below) | the character is an ordinary entity that can die and respawn, items in the corpse; the stockpile is only depots and mall chests, destroyed with their content (the executor already loses a destroyed chest's items) |
| ammunition reaches every turret at once | stage 2 | turrets are fed by inserters from a belt or chest; in stage 3 by logistic robots, which fill a turret only through requester or buffer chests (`logistic-system`; a rule not verified against the installed game, section 4.1) |
| repairs reach every damaged building at once at 120 hp/s | stage 3 | construction robots repair with repair packs in the roboport (wiki: they "automatically repair all damaged structures" in range); until then the character repairs in reach at a rate that must be measured (`docs/EXECUTOR.md` 11.6: the manual rate was never measured) |
| turrets never move and are placed by the scripted battery planner (`macro_defence.lua`) | stage 2 | turret placement is a job like any other: the scripted battery planner is its first executor and a learned placement replaces it by rule 3.7.1 |
| the pole network is healed from the stockpile | stage 1 | poles are placements by the scripted pole net first (learned later by rule 3.7.1); a destroyed pole is a hole that a repair job must fix |

**Biters from the start** (owner decision of 2026-12-01: the biters are there from the start,
depending on the pollution level, with evolution and migrations, just like in the game).  Every
full game of every stage therefore runs with enemies on: `RealConfig(enemies=True)` (the map
generator's default enemy bases, pollution kept on, so that nests are fed, evolve and expand) and
`MacroSpec(defence=True)` (turret kinds, ammunition, repair packs; `DESIGN.md` section 9,
`docs/EXECUTOR.md` section 11).  This reverses the sequencing of earlier drafts.  How it is built is
**[designed]**:

1. *Variant.*  `logistics=...` and `defence=True` are two opt-in flags that must combine from the
   first stage: `MacroSpec(logistics="inserters", defence=True)` has its own fingerprint (the defence vocabulary changes the hashed blob, and the `logistics` key is added when set),
   the defence spec's vocabulary (69 items, 134 kinds, 61 technologies, 243 actions, `DESIGN.md`
   section 9) plus the stage's kinds, and its own checkpoints.  Slice F owns it and writes the
   combination tests (each flag alone stays bit for bit as it is, including the defence-only spec,
   which has no pinned trajectory, so a stored-batch test stands in; the vocabulary and the key combine; the observation
   grows by the defence's four threat features and the stage's features).  Slice E owns the
   executor side: `macro_defence.lua` and the job protocol share one registry, an entity of a
   running job may be destroyed, and a site that enemies stand on is skipped as today.
2. *What stays virtual in stage 1* and is named in `virtual_scope` and the abstraction header:
   ammunition reaching every turret at once from the main store; repairs reaching every damaged
   building at once at 120 hp/s; the scripted battery planner that places the turrets; the pole
   network healed from the main store until a repair job exists; the indestructible character,
   until the death and respawn of the paragraph below is in.  When each becomes real is
   the table above: poles within stage 1 once a repair job exists, ammunition and turret placement
   in stage 2, repairs in stage 3, the character's death and respawn in stage 1, built in wave 2 (**[designed]**).
3. *The record.*  `DESIGN.md` section 9 measured, under virtual logistics, 3 launches in 14 full
   games of the scripted strategist with defence (1 in 7 with the present executor) and 2 in 48
   games of learned policies.  Real logistics make the strategist build slower and the factory more
   fragile, so the **launch rate will be near zero for a long time** (**[guess]**).  LOGI-EVAL
   therefore cannot rest on launches: section 7.1 adds survival time, machines lost and rebuilt,
   science per hour and evolution at the end, and section 7.2 reports them beside the launch rate.
4. *Arenas.*  The small training arenas have no biters (owner decision of 2026-12-02: they are for
   training the actual creation of the factory, getting better at placing builds and making
   assembly lines), while every full game has biters.  The transfer
   risk this adds (skills that never saw damaged or contested ground) is risk 13 of section 9.1.
5. *Simulator.*  The attack model (`factorio_rl/sim/threat.py`, `docs/SIM.md` section 12) is in the
   loop from stage 1; section 5.1 says what the overlay and its calibration need.

**The character can be killed and respawns, as in the game** (owner decision of 2026-12-02).  The
stage is **[designed]**: from stage 1, built in wave 2, together with the real inventory, because what a death can
lose is what the character carries.  I found no reason in the repo why not: the only places that
make it indestructible are one flag, `destructible = false` (`macro.lua` line 194,
`docs/EXECUTOR.md` section 11.1).

*What the game offers* (checked with `tools/apidoc.py` and the dump): the `character` prototype
names its corpse `character-corpse`, has 250 health and heals 0.15 per tick (**[measured]**);
`respawn_time` has the prototype default of 10 s, which the dump does not override (**[derived]**
from the prototype documentation); `character-corpse` has `time_to_live` 0, which the
documentation calls infinite (**[measured]** in the dump, behaviour not tested); `on_entity_died`
fires for a character entity with its `cause` and `loot`, and `LuaEntity.die` is documented to
make a corpse and raise it, while `on_player_died` and `on_pre_player_died` carry a `player_index`
and so belong to a character that has a player (documentation, not tested).  The repo's character
has no player (`DESIGN.md` section 3), so the game will not respawn it: the executor does.
**Not verified**, because no game was started for this document: that a character without a
player leaves a corpse that holds its inventory, that a second character can pick it up, and how
respawn timing works for a body without a player (`ticks_to_respawn` exists only on `LuaPlayer`).
Slice E's first game test settles these (kill the character with `die`, read the corpse and its
contents); until it passes, the design assumes the conservative case, that everything carried is
lost.

*The design*, all **[designed]**:

1. The executor handles `on_entity_died` for `S.char` (the handler at `macro.lua` line 1230 ignores
   it today, since the character is no machine).  After a delay copied from the prototype (10 s,
   600 ticks) it creates a new `character` at `force.get_spawn_position(surface)` with full
   health and an empty inventory, without the start items and without the freeplay combat gear, and
   re-binds `S.char` and `S.inv`, which `macro_reset` caches (`macro.lua` lines 191 and 195); the
   hand-craft queue is lost with the body.
2. What is lost: the carried items, which are in the corpse if the check above finds one (the new
   body may mine it) and lost otherwise.  The main store and the depot chests are untouched.  Death is switched on only together with the real inventory: under `inventory_bonus` the whole stockpile is the character's inventory, so the character stays indestructible there.  While the character is dead the daemon's transfers use the main store only, never `S.inv`.
3. The strategist sees a dead flag with the ticks to respawn, a death count and the stacks lost, as
   an extension of the builder-busy feature.  BUILD and CONNECT are masked and hand craft stops
   while it is dead.  A job in progress ends with the status `character died`; the entities
   already placed stay, the unplaced items are in the corpse or lost, and the job log records it.
4. `virtual_scope` carries `character_indestructible` until (1) is in and its tests pass.
5. Owner: in wave 1, slice E writes only the game test of death and corpse (`tests/test_skill_job.py`: kill the character with `die`, read the corpse and its contents, and see what becomes of the ingredients of the hand-craft queue); the respawn, the dead-flag features (`RawObs` fields, slice F's file) and the job-failure status are the first item of wave 2, so wave 1's macro games keep the character indestructible and named in `virtual_scope` (**[designed]**).  If the corpse check
   fails and the design needs another approach, that is flagged to the owner.
6. Simulator: not modelled in wave 1, because there is no data on how often a courier or a builder
   dies (**[guess]**: rarely while turrets cover the base, often on far sites).  The overlay and
   `sim/threat.py` get a character-death event in wave 2, fitted from the job logs (rate by
   distance to a nest and by turret cover, respawn time, items lost); until then the abstraction
   header says that the simulator's character is indestructible, a named simulator-to-game gap.
7. The risk is risk 15 of section 9.1.

### 2.6 Game facts the design depends on

Read from the installed game, version 2.1.25 (`data/base/info.json`): the prototype Lua files in
`C:\Program Files (x86)\Steam\steamapps\common\Factorio\data\base\prototypes` and, since the
cache was built, `factorio_rl/gamedata/cache/data-raw-dump.json`, the output of `--dump-data`
that `GameData` parses.  The reviewer checked every prototype row below against both and found
no difference; I re-read from the dump the inserter speeds, belt speed, underground distance,
assembling machine speed, character speed, the gear recipe time, the research triggers and
unlocks, and which recipes start disabled, and they match.  Rows marked *wiki* are not verified
against the installed game.  Nothing here was measured by running the game.

| fact | value | source |
|---|---|---|
| inserter: rotation / extension speed | 0.014 / 0.035; pickup 1 tile, drop 1.2 tiles | `entity/entities.lua` |
| fast inserter | 0.04 / 0.1 | same |
| long-handed inserter | 0.02 / 0.05; pickup 2, drop 2.2 | same |
| burner inserter | 0.013 / 0.035 | same |
| chest-to-chest throughput, normal quality | 0.79 (burner), 0.86 (inserter), 1.25 (long), 2.5 (fast) items/s | *wiki* https://wiki.factorio.com/Inserters |
| transport belt speed | 0.03125 tiles/tick (fast 0.0625, express 0.09375) | `entity/transport-belts.lua` |
| belt throughput | 15 / 30 / 45 items/s | *wiki* https://wiki.factorio.com/Belt_transport_system (speed x density, 8 items per tile) |
| underground belt max distance | 5 in the prototype; the wiki says 4 tiles between ends for yellow | `transport-belts.lua`; *wiki* |
| pipe volume; pipe-to-ground reach | 100; `max_underground_distance` 10 | `entities.lua` |
| roboport radii | logistics 25, construction 55; 500 kW charging, 50 kW idle | `entities.lua` |
| construction / logistic robot | speed 0.06 / 0.05 tiles/tick, 3 MJ / 1.5 MJ, payload 1 | `entity/flying-robots.lua` |
| recipes | inserter: circuit + gear + plate; belt: plate + gear -> 2; splitter: 5 circuits + 5 plates + 4 belts; underground: 10 plates + 5 belts -> 2; pipe: 1 plate; pipe-to-ground: 10 pipes + 5 plates -> 2; roboport: 45 steel + 45 gears + 45 advanced circuits; construction robot: frame + 2 circuits; logistic robot: frame + 2 advanced circuits | `recipe.lua` |
| recipes enabled at the start | burner inserter, wooden and iron chest, transport belt | dump, `enabled` flag of each recipe |
| technologies | `electronics` (trigger: craft 10 copper plates) unlocks inserter, lab, small pole; `steam-power` (trigger: craft 50 iron plates) pipe, pipe-to-ground, offshore pump, boiler, steam engine; `automation` (10 red) long-handed inserter; `logistics` (20 red) underground belt and splitter; `fast-inserter` (30 red); `robotics` (75 red + green + chemical; a prerequisite of `utility-science-pack`, so in the default spec) robot frame; `construction-robotics` (100) roboport, passive provider and storage chests, construction robot; `logistic-robotics` (250) the same chests, roboport, logistic robot; `logistic-system` (500, utility pack a prerequisite) requester, active provider and buffer chests | `technology.lua`; dump |
| assembling machine 1 | `crafting_speed` 0.5, 75 kW, collision box 2.4 (3x3) | `entities.lua` |
| small electric pole | supply distance 2.5 (5x5), wire reach 7.5 | `entities.lua` (matches the planner) |
| character | running 0.15 tiles/tick, build and reach distance 10, mining speed 0.5 | `entities.lua` |
| `electric-energy-interface` | exists; usable as a free power source in micro arenas | `entities.lua`; `create_entity` variants in `tools/apidoc.py` |

## 3. The learning architecture

### 3.1 Four parts, two of them new

```
 STRATEGIST (exists)   WAIT | MINE | CRAFT | BUILD(kind) | RESEARCH | LAUNCH
      |                 + REMOVE(kind) and CONNECT(item) in the logistics variants
      | a job: BUILD(kind) or CONNECT(item), with a budget
      v
  SITE CHOICE (scripted planner, then learned)   anchor of the window: where on the map
      v
  SKILL (scripted solver first, then learned)   policy or solver on a local window, primitive placements
      |   (entity, x, y, direction) | remove | scheduled run windows | done
      |   CONNECT re-centres the window on the growing open end until the target is reached
      v
 REAL GAME   can_place_entity masks, real flow, real power; reward = what the game measured
```

The two-level split follows the pattern of goal-conditioned hierarchical RL
(https://arxiv.org/abs/1805.08296, HIRO: a higher policy proposes goals, a lower one is trained
to reach them).  The strategist keeps deciding what and when.  The skill decides how the machine
is wired in.  The site choice decides where.  `CONNECT` exists because nobody else owns global
routing: the skills are local (a window of 32 tiles), the strategist picks kinds, not tiles, and
the lattice planner reserves no tile for logistics (four 3x3 assemblers fill a 6x6 square of the
7x7 block and leave a one-tile gap).  Under the rule "BUILD is masked unless every ingredient has
a port in reach", once the local sources are used up nothing could ever build the belt from a
smelter column to a new district.  A `CONNECT` job takes a source port (a belt end or chest with
measured flow of the item, or a power pole, or a pipe end) and a target region (where machines
are starved of it) and extends the line, window by window, as a sequence of ordinary local
placements.  It is a skill in its own right, with its own curriculum level (level 11).

How the planner's block packing changes under the variants: the planner stops placing machines
inside a block.  It keeps the lattice only as a *reservation*: it hands the skill an anchor and
an area of blocks, marks the area as claimed so that two jobs do not collide, and leaves every
tile in the area to the skill, including the tiles the old packing spent on 2x2 furnace grids and
four-to-a-block assemblers.  Block packing becomes an oracle layout, measured against.  Poles stay
with the planner as the scripted pole net (section 3.7): inside a window the skill places poles
itself once a learned skill replaces the net (rule 3.7.1), and a power line to a far region is a `CONNECT(power)`.

### 3.2 What a skill is

| part | definition (**[designed]**) |
|---|---|
| goal `g` | `(family, machine entity, recipe or resource, ports)`.  *Ports* are the places the new machine must be connected to: for every ingredient, the set of tiles where the item can be taken (belt tiles that carry it with measured flow, chests that hold it, machine outputs), and for every product the sink tiles.  For `CONNECT`: the source port and the target region.  Goals are planes, not text, so one network serves every kind |
| observation | an `[C, H, W]` window, H = W up to 32, in the micro environment's style: ore, occupancy per entity type, direction planes, the game's own drop and pickup tiles, buildable, water, power coverage; plus planes for belt and pipe contents (which item, measured from the game after a `run`), machine status, goal ports, inventory counts and time left as constant planes.  **Open ends:** one plane marks every belt whose output tile accepts nothing (`LuaEntity.belt_neighbours.outputs` empty) and one every pipe or underground-pipe connection with no neighbour (`fluidbox_neighbours` and `get_fluid_box_neighbours`), read from the game by the mod, not computed by hand-written geometry.  With those planes "extend the open end toward the target" is a local convolutional rule, the first remedy for long runs before any change of action set.  **Target planes:** the target region, and when it lies outside the window its projection onto the window edge plus a constant direction plane toward it |
| action space | `a = channel x H x W + y x W + x` as in `MicroSpec`.  Channels: belt 4 directions, underground entrance and exit 8, splitter 4, inserter 4, long-handed inserter 4, pipe 1, pipe-to-ground 4, pole 1, chest 1, `remove` 1, and one channel per machine orientation (at least 1).  That is at least 33 channels, 34 with one more machine type: 32x32x34 + `done` = 34 817 actions (the scheduled run is not an action); with a drill (4 orientations), a furnace and an assembler about 38 channels, 38 913.  At 24x24 and 34 channels, 19 585.  The present wire format allows 16x16 arenas and 4 095 actions (`docs/MICRO.md` section 10), so it must be lifted (slice A).  A mask of 34 817 bits is about 8.7 kB as hex per arena per step, 2.2 MB per reply at 256 arenas if sent in full; `docs/MICRO.md` section 5 shows that replies over 4 kB cost 41 ms until `TCP_QUICKACK` was re-armed.  So slice A must send deltas of the mask rows (the mod already refreshes only the anchors a placement touches) and measure reply time |
| runs | the arenas of a server share one clock, so a run cannot be chosen per arena: runs are *scheduled steps* of the episode (for instance after placement steps 8 and 16 and at the end), a property of the task, and the policy sees the measured flow after them.  Why: all arenas of a server share one surface and `run_ticks` advances them together, and disabling entities by script would not stop belts, so a per-arena pause is not available.  Costs: the policy cannot choose when to look; partial layouts run during the mid-episode windows (ore spills, items queue at belt ends), so **the reward counts only the flow measured in the final window** (3 600 ticks after the last placement, as today) and mid-episode runs are observation only; each 600-tick mid-episode run adds about 17 % of the final window's ticks to the episode |
| mask | the real `can_place_entity` result per anchor, as today, and "the entity is in the job's inventory"; `remove` valid on tiles the skill itself built |
| termination | `done`, or the placement budget, or the inventory is spent.  A job also has a game-time budget |
| reward | measured by the game after the last step: the flow at the sink (items/min arriving, from `products_finished` of the consumer or the count in the sink chest) as a fraction of the ideal rate for the goal, minus a cost term for what was spent (entities weighted by raw-material cost from `GameData`, the weights of `tech_value`).  For `CONNECT` the reward is the flow of the item at the target consumer once the line is complete, as a fraction of the ideal, minus the same cost term (placements and entities spent) and a small cost per game second; a partial line scores nothing until items arrive.  No shaping term is part of the definition |
| failure | a job that ends with a machine unconnected leaves it in the world; the strategist sees it as an idle machine and may issue a `CONNECT` or `REMOVE` |

### 3.3 How a job hands off, and what it costs in game time

1. The strategist chooses `BUILD(kind)` or `CONNECT(item)`.  The mask is as today plus the stage's
   conditions: the machine item is in stock, enough connection items (inserters, belts, pipes,
   poles) are in stock for a minimum job (the minimum bill of materials, a scaffold taken from
   the oracle's layouts, section 3.7, of items the agent has produced, section 2.2), a site exists, and every ingredient of the kind has a
   port, or a `CONNECT` could create one.
2. The executor (`macro.lua`, a new module `macro_skill.lua`; its scripted solvers behind the same interface are in `docs/SCRIPTED_EXECUTOR.md` section 4) asks the site choice for an anchor
   and encodes the window; the game does not advance while Python computes, and game time passes
   as in step 3.  Python runs the loop `job_obs -> policy -> job_step`
   over RCON, the same wire format as the micro environment, until `done` or a budget ends it.
3. Game time passes: the walking to the anchor (charged to the anchor only; the skill's own
   reach inside a 32-tile window is a gap, section 3.8), a cost per placement
   (**[guess]**: 0.5 s; the game itself imposes none beyond reach and walking), and the run
   windows.  The factory runs during all of it (decided, below): the charged ticks are ticks of the
   running game, issued as the job proceeds (**[designed]**).
4. The result goes to the strategist as the next observation and into a job log (kind, anchor
   distance, placements, items spent, ticks, measured flow after the first full window, status
   of every machine).  The log is the data from which the simulator's skill model is fitted.

**Game time.**  Today a BUILD takes 120 ticks, 2 s (`docs/MACRO_SPEC.md` section 2).  A job of 30
placements at 0.5 s plus three 600-tick runs is 15 s + 30 s = about 45 s, plus walking: **[guess]**
22 times today's.  Against the numbers of `DESIGN.md`: a scripted game has 500 - 700 machines
(about 6 - 9 game hours of building at 45 s each), a learned policy 1 400 - 3 500 (18 - 44 hours),
and real games ran 5 000 - 9 000 decisions with up to 3 500 machines under a cap of 14 game
hours (section 7.2).  The owner has decided that the cap is 20 game hours (the old runs used 14, which stays as a second reporting mark for comparability with `DESIGN.md` section 7.2).  Read against 20 hours: a builder that never rests and never walks does at most 20 x 3 600 / 45 = 1 600 jobs (**[derived]** from the guess of 45 s), against 1 120 at 14 hours; a scripted game's 500 - 700 machines (6 - 9 h of building) fit with 11 - 14 hours left; a learned policy's 1 400 - 3 500 machines (18 - 44 h) do not, except the lowest, which would leave under 3 hours.  What follows (**[guess]**): once trips, clearing, `CONNECT` jobs and failed jobs take their share, a game can afford about 1 000 - 1 300 BUILD jobs in 20 hours, so a strategist trained under the variants has to launch with fewer machines than the 1 400 - 3 500 that learned policies built under virtual logistics, or its jobs have to be cheaper than 45 s; the first games measure which.  The building rate itself is the real game's bottleneck too.  With the real inventory (section 2.3) every job also needs a trip to a store and walking with at most 80 stacks, and on wooded maps real clearing (section 3.7) adds about 1.1 s per tree (**[derived]**), so 45 s per job is a lower bound (**[guess]**) until slice E logs real jobs.  The wall-clock cost per job is small (0.06 ms per RCON call, a 600-tick run 6 - 22 ms at the 27 000 - 100 000 ticks/s that
`DESIGN.md` section 7.4 measured), but those speeds were measured on factories of at most 630
machines and will fall as belts and inserters multiply.

Options, with their consequences:

| option | what it means | MDP | simulator | cap |
|---|---|---|---|---|
| (i) jobs block the strategist | the strategist decides again after the job; the factory runs meanwhile | BUILD has a variable duration known after the job: a semi-MDP, which PPO here already is | the duration is drawn from the outcome table | the 20 h cap binds on the number of jobs; either fewer, cheaper jobs or a longer cap |
| (ii) jobs run beside the strategist (**decided**) | one builder (the character); while it is busy BUILD and CONNECT are masked, other actions go on | a "builder busy until t" feature in the observation; BUILD is masked while busy | a per-env busy timer and a queue, still vectorised | the cap binds on the number of jobs the builder can do, which is the honest limit |
| (iii) jobs overlap | several builders | needs several characters or construction robots | n builders | meaningful from stage 3, where robots build in parallel |

**Decided by the owner (2026-12-01): builds run alongside the factory.**  As the bot builds and
decides, the factory keeps running and producing, so option (ii) holds; the table above is the
record of what was considered.  What follows from it (**[designed]**): one builder, the character;
while a job runs BUILD and CONNECT are masked and the other actions go on; the observation carries
a "builder busy until t" feature; the last window of a job is measured while the factory runs,
never paused; the MDP is a semi-MDP in which a BUILD or CONNECT returns when it starts and its
outcome arrives at the job's end, so the value function must see the busy feature; (iii) arrives
by itself with construction robots in stage 3.  The cap is 20 game hours (above) and LOGI-EVAL also
reports the 14 h mark.  The scheduler that interleaves a job's placements, its charged ticks and
the strategist's steps is an open design item for wave 2 (section 8).  The micro arenas still pause
between placements: that is the training rig only, because the arenas of a server share one clock
and a pause keeps every placement step independent of the others and training deterministic; it
is not how a full game runs.

### 3.4 What the strategist must see and do that it does not today

Today it sees `site_ok` and `pole_need` per kind and `working` counts.  With real logistics the
state that matters is spatial and measured.  New observation features, appended after the default
block exactly as `tech_progress` is for `research_switch` (so the first features stay the default
encoding), all read from the game or the job log, none hand-written:

| feature | why | source |
|---|---|---|
| share of each kind's idle machines by cause: no ingredients, output full, no power, no fuel | tells the strategist whether the problem is supply, transport or power | `LuaEntity.status` per machine |
| measured flow per item through the factory against what the machine counts could make, `eta` per item | the throughput-against-ideal metric of section 7, as an input | production statistics, flow model |
| distance and free room: nearest free window per kind, distance from the factory's centre to the nearest ore and water, bounding box of the base | BUILD now has a travel and space cost | planner survey, entity registry |
| skill record per kind: success share, mean placements, mean items spent, mean ticks of the last N jobs | so the strategist learns to avoid or repeat what the skill does badly | job log |
| builder busy until t (option ii) | the strategist must know it cannot build now | job runner |
| belt and pipe tiles per machine, entities per science pack so far | the cost the strategist's own growth causes | registry |
| item stocks in depots rather than one stockpile (stage 2) | the stockpile no longer exists | depot chests |

Action set.  `BUILD(kind)` keeps its meaning (a job).  Two additions are needed in the variant
spec, both with their own fingerprint: `REMOVE(kind)` (pick up the least-used idle machine of the
kind, returning its items, at a hand cost), because the free relocation of exhausted drills is
deleted at stage 1 and a base that can only grow cannot play a long game; and `CONNECT(item)` (about
one action per item that some machine consumes, plus power and water), the job that extends a
line toward the machines most starved of the item, the starvation read from `status` counts.
Which starved machine and which source port a job takes is a scaffold choice (nearest port with
measured flow), judged by outcome like the anchor (section 3.7).  The strategist does not choose
coordinates: a choice among thousands of tiles would put back the action space that DESIGN.md
section 1 argues against.  A separate repair-link action is not added: `CONNECT` covers it.

### 3.5 The alternatives, compared

**Axis one: how much of the map one policy sees and decides.**

| | A. local goal-conditioned skills, window 24 - 32 | B. one larger spatial policy over the whole base | C. whole-grid one-shot generation (denoising) |
|---|---|---|---|
| idea | strategist picks a kind; a small convolutional policy wires it in a window | a policy (transformer or U-Net) places entities anywhere on the base map; no strategist hand-off for layout | the network outputs every tile of a grid at once and is trained by supervised denoising, then RL fine-tuned |
| fits the repo | extends `MicroVecEnv`, the policy that already works, the strategist unchanged | needs a map-sized environment; the real game runs one map per server at 27 000 - 100 000 ticks/s, 3 - 6 minutes per game today | needs reference layouts to denoise from, which are hand-written generators: scripted templates as training data |
| credit assignment | a job is 5 - 60 placements, reward within the job | one reward per game or per hour: the horizon the project avoided by design | one-shot, but the reward is the simulated throughput of a toy model in the one published example |
| evidence | micro levels 1 - 3 (section 1.2) | none in this project; chip placement at scale is contested (below); https://arxiv.org/abs/2610.05569 (Factoriax): a PPO agent over a whole Factorio-style map learns to gather, craft and place machines but does not arrange them into a working layout | https://github.com/beyarkay/factorion: 15x15, simplified model, 21 k - 76 k factories/s; belt, splitter and underground lessons reach 0.9 - 1.0 of reference throughput; "building from markers alone is unsolved" (README, fetched 2026-12-01) |
| main weakness | cannot plan global topology; needs the site choice and `CONNECT` | sample cost, no existing path from the micro results | the simulator is not the game (DESIGN.md section 7.3); templates in the data |

Factoriax is the most direct evidence in the comparison: a flat policy given the whole map and
the whole tech tree, trained at a billion steps in minutes, still fails at exactly the part this
document is about (arranging machines into a working layout), which is the reason not to give
the strategist a spatial action space.  Factorion's open problem, building from source and sink
markers alone without a reference layout, is the same problem as level 8 without demonstrations
and bears directly on risk 1.

Evidence from chip design for B.  https://arxiv.org/abs/2004.10746 (Mirhoseini et al.) claims
superhuman or comparable placements in under six hours and improvement on unseen blocks as
training covers more of them; an independent assessment, https://arxiv.org/abs/2302.11014 (Cheng,
Kahng et al.), built a stronger simulated-annealing baseline, used a commercial tool as the true
reward, and lists the scalability of the method and its pre-training as unconfirmed.  The lesson
taken: a learned layout policy is worth claiming only against a strong scripted baseline measured
with the true reward, which is why every level of section 4 has an oracle.  I opened the
abstracts only, not the Nature version.

**Axis two: how the policy writes the layout.**

| | I. entity by entity, absolute `(entity, x, y, dir)` | II. egocentric pen (move cursor, place at cursor, turn) for linear structures | III. learned or discovered stamps (multi-entity patterns) |
|---|---|---|---|
| what it is | the micro environment's action space, with open-end planes (3.2) | a belt or pipe run is a short sequence of `forward, left, right, hop, done` | a codebook of sub-layouts mined from successful episodes; the policy chooses a stamp and a place |
| horizon for a 20-tile belt | 20 placements, any order, reward only when the run is complete | 20 pen steps, reward only when complete | 1 - 3 stamp placements |
| risk | sparse reward over long runs; the order of placements is unconstrained | encodes "a belt is a path" in the action set, a prior but not a router | the stamps must come from somewhere: scripted ones are templates; discovered ones need a corpus of successes first |
| evidence | levels 1 - 3, short chains | weak: learned routing with sequential node choice, https://arxiv.org/abs/1803.08475 (Kool et al.), orders nodes for TSP and vehicle routing; it is not drawing a path on a grid with obstacles | related only: https://arxiv.org/abs/2010.11944 (Pertsch et al.) learns a continuous latent skill embedding and a prior over it from offline data; it does not mine discrete stamps, so a stamp codebook is a different method with no source here |

### 3.6 Recommendation

**Scripted solvers first behind the job interface (owner decision of 2026-12-02); for the learned end
state, A with I, with open-end planes; III as a layer once there is a corpus; II as a fallback after the
open-end remedy.**  The executor that carries out a job is scripted at the start and a learned skill takes
over a piece when it beats the script (section 3.7.1).  Reasons for the learned end state, in order of
weight:

1. A is the only option with measured evidence in this project and it keeps the strategist, the
   simulator and every existing checkpoint intact (opt-in variants).
2. I keeps the action space the micro environment already validates against the game
   (`can_place_entity` masks, tested against fresh calls).  A skill that only learned inside a
   cursor abstraction would need that abstraction validated first.
3. B has no path from the evidence (Factoriax fails there), and C would put scripted layouts
   back as training data, against decision 1.
4. III cannot start before skills produce successes.  A codebook mined from them is one way to
   shorten horizons; no source here shows it works, and a scripted stamp library would be a
   template.

Decided by the owner on 2026-12-01 (`docs/LEDGER.md`): global layout and routing belong to a learned `CONNECT` skill called by the strategist, and site choice is learned and judged on LOGI-EVAL outcomes, not on agreement with the scripted planner; the pen is acceptable as a fallback, after the open-end planes have been tried.  Decided on 2026-12-02 (memo of Skytlz, accepted by Yunushan): the first realistic stages are played by scripted solvers behind the same job interface, and the learned `CONNECT`, site choice and skills replace them one piece at a time under the rule of section 3.7.1.  The 2026-12-01 text stays as the end state; what changed is the order, and that a scripted piece is the starting executor and the baseline, with no obligation to be argued away before a learned piece exists.  What the scripted executor contains, what is missing and how the work is cut is in `docs/SCRIPTED_EXECUTOR.md`.

What would make me change my mind, each with the evidence that settles it:

* Try the pen (II) for belts and pipes if, with the reverse curriculum, hindsight sinks,
  demonstrations *and* the open-end planes, level 8 band B (distances 7 to 10) stays below 50 %
  of the oracle's flow after 20 million episodes while level 8 band A passes.  The open-end
  planes are tried first because they cost one extra input plane and keep the validated action
  space; the 20 M figure is a round number, about 36 times the 0.55 M episodes at which the
  shaped level 3 run reached 99 % (549 k, `docs/MICRO.md` section 9), to be revised after the first runs.
* Bring the decision back to the owner (a move toward B, for routing only) only if the job log shows that most failures are global (a good local job placed
  where the factory then has no room), not local, i.e. section 9 risk 3 is borne out and
  `CONNECT` does not fix it.
* Drop the local window size from 32 toward 16 if the 34-channel logit map costs more than the
  placements it saves (measure episodes/s).

### 3.7 Scripted solvers: the starting executor, and the rule that replaces them

Since 2026-12-02 a scripted piece is the starting executor of a job, and also the baseline that a
learned piece is measured against.  Each piece has either a replacement condition (rule 3.7.1) or is a
rule the owner has accepted as permanent (the re-centring rule).  The condition is judged on the outcomes
of LOGI-EVAL (section 7.2), never on agreement with the scripted piece: a learned piece trained to
imitate the planner would lock in its layout template.  The table lists the pieces as they stood on
2026-12-01; `docs/SCRIPTED_EXECUTOR.md` section 3 is the inventory of what exists, what is partial and
what is missing, and it wins where the two differ.  In the column "removed when" read "replaced when" for
every row that is a solver.

| scripted piece | role | removed when |
|---|---|---|
| the lattice planner's site choice (`macro_plan.lua`) | gives the anchor of a job | (owner decision: site choice is learned) a learned anchor head (a coarse-grid policy over buildable cells, trained on the mid-scale environment of wave 3) beats the planner's anchors by rule 3.7.1 on the same maps (real share, `factory_eta`, idle by cause, entities per pack, hours to milestones); the planner's anchors are the baseline to beat, not the target to copy |
| port selection (which source port or starved machine a job takes) | picks the nearest port with measured flow | the port-and-target selection head of wave 3 chooses, judged by outcomes as above |
| the window re-centring rule of `CONNECT` (the window follows the open end) | a camera rule: it moves the view and decides no placement | owner decision of 2026-12-02: accepted as a permanent rule.  It moves the view and chooses no tile and decides no placement; a learned "where to look" is not planned |
| the oracles (BFS belt router, furnace column, battery planner) | the algorithms that the executor's solvers generalise, the references they are tested against, and demonstration sources | never removed from the repo.  Reworded 2026-12-02: the arena oracles never run on a real map; the solvers of `factorio_rl/solvers/` are the policy of a job while no learned skill beats them (rule 3.7.1), and every result names which executor ran, and demonstrations are labelled in every result that uses them.  Correction: no furnace-column oracle exists (level 14 is a stub) and the battery planner is `macro_defence.lua` (`docs/SCRIPTED_EXECUTOR.md` section 3.3) |
| the daemon in the scopes not yet replaced | remaining virtual movement | by stage, section 2.2; the `virtual_scope` flag says which classes still use it and is printed with every result |
| the oracle skill stub in the job protocol (`OracleSkillStub`) | the first executor of a job, and the plumbing test before a checkpoint exists | a learned checkpoint beats it by rule 3.7.1 for that kind of job; until then every run names the executor, `oracle-stub` or `learned:<hash>` |
| pole placement by A* over the lattice | power for the base and trunk lines | scripted first: in macro games the lattice A* of `macro_plan.lua`, then the router's pole mover (slice H, `docs/SCRIPTED_EXECUTOR.md` sections 3 and 4.3); `PoleNet` is the arena oracle only; poles inside a window are replaced from level 5 by rule 3.7.1; trunk power is `CONNECT(power)`; the A* stays an oracle |
| the free `electric-energy-interface` in arenas | power for micro levels | owner decision: free power until the agent is taught steam, and from then real power with poles; removed at level F1 (**[designed]**: F1 is extended so that the skill places the offshore pump, boiler, engines, pipes and the poles that carry the power to a consumer, with fuel by inserter as in level 6; connecting poles is learned earlier, at level 5, under the free source) |
| the environment fuelling burner entities in the training arenas | levels 1 - 3 | the level 6 gate (owner decision of 2026-12-02: in the training arenas fuel is free until the fuel level is trained).  In macro games fuel goes real through scripted refuelling at step R3 of `docs/SCRIPTED_EXECUTOR.md` (**[designed]**); until then `fuel` stays in `virtual_scope` |
| the minimum bill of materials in the BUILD mask, taken from the oracle's layouts | tells the mask when a job may start; the items still have to be in stock and made by the agent (section 2.2), so it grants nothing | after wave 2 it becomes a percentile of items spent by successful learned jobs in the job log; the skill's own budget is the job inventory taken from stock at the start (**[designed]**: the minimum bill times a slack factor, a guess of 2, capped by what is in stock; unspent items return to stock; the reward's cost term charges what is spent, so the budget is a cap and not a target) |
| the indestructible character (`destructible = false`, `macro.lua` line 194) | the character as the stockpile and the courier | stage 1 (**[designed]**), when the death and respawn of section 2.5 is in (wave 2) (owner decision of 2026-12-02: the character can be killed and respawns); named in `virtual_scope` until then |
| the abstractions of `defence` in stage 1: ammunition and repairs reaching everything at once, the battery planner, pole healing from the store | the defence mode of `docs/EXECUTOR.md` section 11 | the table of section 2.5, stage by stage; all are named in `virtual_scope` until then |
| the enlarged character inventory (`inventory_bonus` 20 000 stacks, `macro.lua` line 52) | the stockpile | **stage 1** (**[designed]**; the owner decided only that the inventory is realistic): the inventory is the game's 80 slots from the first stage 1 run, and the stockpile becomes storage chests that the character walks to (section 2.3) |
| `MINE` as bookkeeping on real entities | hand mining | owner decision: hand mining becomes real, at low priority; made real in the scripted executor first, then replaced by a learned mining skill by rule 3.7.1 (**[designed]**) (walk to a patch, mine by hand, return); the dump gives `mining_speed` 0.5 and `reach_resource_distance` 2.7 (**[measured]**), so that the agent knows what to do in the early game |
| free clearing of trees and rocks at the moment of a build | site preparation | owner decision: clearing is not free.  Made real in the scripted executor first (step R2 of `docs/SCRIPTED_EXECUTOR.md`), as a scripted `mine` job that clears the footprint; a learned `mine` step in the skill's action set replaces it by rule 3.7.1; until then the free clearing is counted per job in the job log.  What real clearing costs: the character mines the object by hand within 2.7 tiles (`reach_resource_distance`, **[measured]**; that it applies to trees and rocks is **unverified**); time is the base mining time over the mining speed 0.5 (formula from https://wiki.factorio.com/Mining, not checked in the game), **[derived]**: 0.55 / 0.5 = 1.1 s for `tree-01` and `tree-02` (4 wood each), 4 s for `big-rock` (base time 2, 20 stone), 6 s for `huge-rock` (base time 3, 24 - 50 stone and 24 - 50 coal), 4 s for `big-sand-rock` (19 - 25 stone); the yield goes into the 80-slot inventory (wood stacks to 100, stone to 50) and can fill it.  On wooded maps this adds to the time of BUILD and CONNECT sites (**[guess]**: the number of objects per site is not measured).  In stage 3 deconstruction becomes a robot task |

#### 3.7.1 The replacement rule

A learned skill replaces a scripted piece when it beats the script on LOGI-EVAL.  **[designed]** All
numbers below are round, to be revised after the first measured replacement; each is stated so that a
result can be checked against it.  "Piece" means one row of the table of `docs/SCRIPTED_EXECUTOR.md`
section 7.1 (for example the short-belt router, the pole net, site choice).

1. **Entry gate in the arena.**  The skill reaches the success rate of its level over unassisted
   episodes (`level.success_rate`, `k=None`; success at or above floor(ideal) - 1; 90 % for levels 3u, 4
   and 5, 80 % for 8 band A, section 4.2).  Without it no game comparison is run.
2. **Reliability.**  In the macro game the skill's job reliability (`skill_reliability`: connected and
   `job_eta` above `ETA_OK`, `docs/LOGI_EVAL.md`) has a Wilson lower bound, at 95 %, that is at least the
   scripted executor's point estimate minus 0.02, over at least 200 jobs per executor, on at least 8 maps
   with at least 2 games per executor and map, enemies on.
3. **Cost.**  The cost of a job is its game time, the field `ticks` of `logi-job/2` (`job_eta` is delivered flow over ideal flow,
   not a duration: `docs/LOGI_EVAL.md`).  Jobs of different games cannot be paired.  For each (map, job kind) the median `ticks` is taken
   per executor, the two medians are paired by map, and the interval of the paired difference comes from a bootstrap over games.  Non-inferiority:
   the upper bound of the difference is below 20 % of the script's median.  Entities per pack (`docs/LOGI_EVAL.md`) is not higher than
   the script's by more than its spread over seeds.
4. **Game guard.**  `factory_eta` (10-minute and 1-hour windows) is not below the script's by more than
   the noise floor 0.1; idle by cause, hours to milestones and survival lie within the script's spread
   over the same seeds; the virtual share is not higher; the audit (`scripts/audit_trace.py`) is AUDITED.
5. **Site choice and `CONNECT`** have no job-level reliability that stands alone: they are judged by
   rule 4 plus entities per pack and the idle share caused by a missing port, over the same maps.
6. **Switching.**  The executor keeps a piece table that maps each piece to `scripted` or
   `learned:<hash>`.  A replacement changes one row, so that a result can be attributed, and it is
   reversible: if a later measurement fails rule 2, 3 or 4 the row returns to `scripted`.  The table is
   printed with every result (it is part of "names its abstraction").
7. **A measured win.**  Rules 2 to 4 are non-inferiority tests; a replacement needs a win.  **[designed]** A win is superiority on at least
   one primary measure plus non-inferiority on all the others.  Primary measures: the lower bound of the reliability difference (learned minus
   script, rule 2) is above 0, or the upper bound of the paired `ticks` difference (rule 3) is below 0.  The strategist is fixed for the
   comparison (the scripted strategist, slice O) and both executors play the same seeds and maps.  Three guards against gaming a measure: the
   courier's busy share and the housekeeping ticks are not higher than the script's by more than their spread; `items_spent` per job is not higher;
   the share of failed jobs (status other than `connected`) is not higher.  Note that at 200 jobs the margin 0.02 of rule 2 is close to a
   superiority test when the script's reliability is near 1.  A learned piece that is merely as good stays a candidate.  One game per cell is a
   point result (real games are not repeatable from a seed); the rule therefore asks for counts, and a result that rests on fewer games than
   rule 2 states says so and does not replace anything.

### 3.8 What the game will expose that this design does not yet handle

One line each: how it is caught, or that it is deferred.

* *Coal and fuel logistics.*  Furnaces, boilers and burner drills need fuel on belts or by
  inserter: level 6; until then the daemon fuels them and says so in `virtual_scope`.
* *Mixed items and belt contamination.*  A wrong item on a lane blocks a consumer: caught by the
  idle-by-cause counts and, in levels 10 - 13, by success measures that need a clean lane; the
  skills must learn lane discipline; deferred: filters and sushi belts.
* *Backpressure that appears after ten minutes or more.*  600-tick windows do not see it; every
  evaluation of a belt level adds one long window (36 000 ticks) for a fraction of the episodes,
  and LOGI-EVAL reads `eta` over 10-minute windows of real games.
* *Power and brownouts under the free power source.*  The arena source never browns out; the real
  network does.  Caught in macro games by `power_sat` in the features; deferred until F1.
* *Reach of 10 tiles inside a 32-tile window.*  Walking is charged only to the anchor; a job
  that needs the whole window would need movement.  Caught by a reach mask in the micro env
  (placements beyond 10 tiles from the agent's position are masked once an agent position is
  modelled); deferred to wave 2.
* *The factory is frozen while a skill places (micro arenas only).*  In the micro arenas the game
  advances only in the scheduled runs, which is the training rig: the arenas of a server share one
  clock and a pause between placements keeps training deterministic.  In a full game the factory
  runs while a job places (section 3.3, decided), so a job's partial layout is seen by the running
  factory (ore spills, items queue at belt ends), which an arena sees only in its mid-episode run
  windows.  The scheduler that joins the two is an open design item (section 8).
* *The enlarged inventory.*  A 20 000-stack stockpile hides every inventory limit; the owner has decided that it goes in stage 1 (section 3.7), and the micro env's job inventory then needs real stack limits (80 slots, stack sizes from the game).
* *Ticks per second falling as belts and inserters multiply.*  Measured in slice A on a 24x24
  arena with 30 entities and again in macro games by `RealBackend.ups`; if the rate falls an
  order of magnitude, the real-game calibration of section 5.3 shrinks accordingly.

## 4. Curriculum

### 4.1 The ladder

Every level runs in the real engine, one entity per step as in `MicroVecEnv`, with the success
measure read from the game (a count in a chest, `products_finished`, a measured flow), a scripted
oracle that reads only the observation, and a random baseline of uniformly random valid
placements.  Rows 1 - 3 exist and carry their measured numbers; for the others the oracle and
random scores are **to be measured** by wave 1 slice C, and window, entity and step counts are
**[designed]**.  There are fifteen numbered levels, the rerun 3u and the fluid levels F1 and F2:
eighteen rows.

| lvl | task | success measure (from the game) | oracle | random | builds on |
|---|---|---|---|---|---|
| 1 | burner drill -> furnace | plates in 3600 ticks (14) | exists, 100 % | 0.198 % | - |
| 2 | two lines | plates (28) | exists, 99.95 % | 0.845 % | 1 |
| 3 | drill -> furnace -> burner inserter -> chest | plates stored (14) | exists, 100 % | 0 of 65 536 | 1 |
| 3u | level 3 with no shaping term, trained long enough (section 4.2) | same | same | same | 1, 2 and the techniques of 4.2 |
| 4 | inserter geometry in a powered arena: chest with ore -> electric inserter -> furnace -> electric inserter -> chest, obstacles, random chest position; the arena is covered by a power supply and the furnace is fuelled by the environment; 6 - 8 placements, window 12 | plates stored | DFS as in `ScriptedOracle`, extended | to measure | 3u |
| 5 | powered cell: electric drill, furnace, inserters, chest, poles, and a free power source (`electric-energy-interface`) at the arena edge; 8 - 14 placements, window 16 | plates stored; no power, no plates | DFS plus pole search | to measure | 4 |
| 6 | fuel feed, an inserter-only chain: a coal chest and inserters to a stone furnace and to a boiler within inserter reach (no belt: belts are taught at level 8; the boiler has no water and no steam consumer in this level, so it can be fuelled but never `working`), no environment fuelling, a window longer than the pre-load lasts (at least 6 000 ticks) | share of the window in which the furnace is `working` and the boiler's fuel inventory is not empty (the boiler has no water or steam consumer in this level), and plates produced | scripted feed (a chest and inserters to each; it is scored with the same measure) | to measure | 4 |
| 7 | mining onto a belt: an electric drill drops ore on a belt that runs to a sink inserter and chest | ore per minute arriving against the drill's rate from the prototype | BFS belt path (ORACLE ONLY) | to measure | 5, 8 |
| 8 | belt run: a source inserter puts plates on a belt, the sink is an inserter and a chest at a sampled tile 3 - 10 tiles away.  Band A: 3 - 6 tiles, band B: 7 - 10; 8 - 24 placements, window 16 - 24 | items arriving at the sink chest per minute against the ideal of one inserter | BFS belt path (ORACLE ONLY) | to measure | 4 (band A is trained without level 7) |
| 9 | belt with obstacles: walls and water force turns and a hop; undergrounds; window 24 | items arriving per minute | BFS with underground hops (ORACLE ONLY) | to measure | 8 |
| 10 | merge and split: two sources to one sink (side-loading), one source to two sinks with a splitter; window 24 | the lower of the two flows against the ideal | scripted merge and splitter placement | to measure | 9 |
| 11 | CONNECT / EXTEND: an existing belt, pipe or pole line ends somewhere in a larger arena (up to 64x64, seen through a re-centring 32x32 window); extend it to a target region that holds a starved consumer, with other lines and obstacles in the way | flow at the consumer against the ideal; the number of placements and the line's length against the oracle's | BFS (ORACLE ONLY) | to measure | 9, 10 |
| 12 | assembler on belts: gear assembler fed from an iron belt by an inserter, output by an inserter to a belt or chest; window 24 | gears per minute against the assembler's ideal (the 42 % ceiling of one inserter, section 2.3, is part of the task) | scripted | to measure | 8, 10 |
| 13 | two-input chain: cable assembler -> circuit assembler with iron and copper belts; window 32 | circuits per minute against the ideal for the machine counts | scripted | to measure | 12 |
| 14 | furnace column: an ore belt, 4 - 8 furnaces with inserters on both sides, a plate belt; window 32 | plates per minute, share of furnaces working | scripted column (ORACLE ONLY) | to measure | 10, 12, 6 |
| 15 | red science block: gear assembler, pack assembler, lab(s), fed by belts from plate sources; window 32 | automation packs per minute and lab research units per minute against the ideal | scripted block (ORACLE ONLY) | to measure | 12 - 14 |
| F1 | steam power: the skill places an offshore pump, a boiler (fuelled by inserter from a chest, as in level 6), engines, the pipes (pipe, pipe-to-ground) and the poles that carry the power to a consumer, with no free power source (**[designed]**: this is where the free source of levels 4 - 5 goes); window 24 | electric energy delivered (kW) to a powered consumer | BFS pipe path and a scripted pole path (ORACLE ONLY) | to measure | 5, 6, 9 |
| F2 | a refinery or chemical plant with two products and blocking outputs | product flow, no product backing up for 5 minutes | scripted | to measure | F1 |

Level 15 is the top rung asked for.  A powered block fed by belts is not yet a factory: the power
plant (F1), a smelter column (14), mining with belts (7) and `CONNECT` (11) are parts that wave 2
must join under one anchor.

Scripted first, learned later (2026-12-02): each rung below has a scripted solver in the arena (the oracles of `micro_oracles.py`) and a scripted piece in the executor, and the learned skill that is trained on the rung is a replacement candidate under rule 3.7.1; the mapping of rungs to what is built is in `docs/SCRIPTED_EXECUTOR.md` section 9.  Skill training is deferred behind the scripted executor (ledger, 2026-12-02).

The robot track, for stage 3, starts after level 9: **R1** place roboports so that the ghosts of
a given entity set are all built (success: share of ghosts built in a window, time to build);
**R2** before `logistic-system`: logistic robots serve the character's logistic requests from
provider and storage chests (items delivered to the character per minute); a machine's input
chest or a turret is filled by robots only through requester or buffer chests, which need
`logistic-system`, the last technology, so the requester variant of R2 is a late-game level.  This
rule comes from the reviewer's knowledge of Factorio 2.0; the prototypes do not encode it, so it is
**not verified against the installed game**, and the first slice of the robot track checks it in
the game before R2 is built; **R3** repair: damaged entities, repair packs in a roboport (health
restored per minute).  Oracles: a roboport at every k-th lattice node, provider next to the
producer.

### 4.2 Avoiding the shaping that level 3 needed

What shaping did: `shaping_ore` paid for a drill placed on ore and `shaping_smelted` paid a
fraction of a plate for every plate smelted but not stored (`docs/MICRO.md` section 1).  Without
them the level 3 run gave no stored plate in 250 k episodes and 3 minutes (random: 0 of 65 536);
the shaped run took 0.93 M episodes and 8 minutes, and its chain caught on only between 450 k and
540 k episodes; after the smelting line was learned (about 130 k) it had stored one plate in about 4 000 episodes for 300 k episodes, and it reached 99 % at 549 k (`docs/MICRO.md` section 9).  So the unshaped run stopped *before* the shaped one's chain caught on.  It is not evidence that the task cannot be learned unshaped: it is a run too
short to say.  A longer unshaped control (several million episodes, two seeds, entropy
schedule as the shaped run) goes first, in slice D, before anyone calls level 3 a failure.  The
aim is not zero help but help that comes from the game's own outcome and the structure of the
task, in this order:

| technique | what it does here | evidence for it | risk |
|---|---|---|---|
| **reverse curriculum, demonstration-derived** | an episode starts with the first `n - k` entities of the oracle's layout already placed; the policy places the last `k`; `k` grows with success.  Level 3: first the chest alone, then inserter and chest, then everything | https://arxiv.org/abs/1812.03381 (Salimans and Chen): every episode starts from a state taken from a single demonstration, so the agent starts near the reward and needs far less exploration, on Montezuma's Revenge.  Related, but a different construction: https://arxiv.org/abs/1707.05300 (Florensa et al.) generates start states by random walks back from the goal and needs no demonstration | the oracle fixes the prefix, so the policy's own early placements are learned last; keep at least half the episodes at full `k` to avoid forgetting; prefix layouts must be diverse |
| **hindsight sink goals** | for belt levels the goal contains the sink tile; after the episode, relabel the goal with a sink tile that did receive items and count that as a success | https://arxiv.org/abs/1707.01495 (Andrychowicz et al.): learning from sparse binary rewards without engineered reward; https://arxiv.org/abs/1912.06088 (Ghosh et al., GCSL): relabel the final state as the goal, train by supervised learning on the actions taken | relabelling is off-policy; with PPO it enters as a supervised loss on relabelled successes, a second learner beside PPO; goals must be achievable positions |
| **oracle demonstrations with a KL leash** | pre-train by behaviour cloning on oracle layouts, then PPO with a KL penalty to the frozen clone | `docs/RELATED_WORK.md` section 3: VPT adds a KL term; this project's own clone of the scripted strategist failed in the real game (`docs/PPO.md` section 11, item 4) | the clone is brittle and PPO from it forgot it; here the task is short, local and deterministic, a better fit than whole-game imitation, but unproven |
| **auxiliary predictions** | extra heads trained on the game's own readouts: per-tile "an item passes here in the next window", machine status | https://arxiv.org/abs/1611.05397 (Jaderberg et al., UNREAL): auxiliary tasks sharing a representation speed learning on sparse-reward 3D tasks | adds loss weights to tune; helps representation, does not itself solve exploration |
| **procedural level generation** | the arena generator varies obstacles, sinks, sources and ore; later, levels are chosen by regret | https://arxiv.org/abs/2203.01302 (ACCEL), https://arxiv.org/abs/1901.01753 (POET), https://arxiv.org/abs/2001.09212 (PCGRL) | the hand-written generator is a prior; ACCEL needs a regret estimate, which here costs real-engine episodes |
| **shaping from the game, last** | if all of the above fail, allow terms that are a *measured upstream flow* (plates smelted, items on the belt) paid once per unit | the level 3 result | any such term is an ablation, **labelled "shaped" in every table**, and does not count toward the wave 1 gate |

Honest risk.  If reverse curriculum plus demonstrations do not solve level 3u at several million
episodes, nothing here predicts that a 24-placement belt run will fall to the same tools.  The
test is cheap and goes first (section 8, slices B and D).  Gates (**[designed]**, round numbers to
be revised after the first runs, not derived from data), reworded 2026-12-02 to success rates over
unassisted episodes (`level.success_rate`, `k=None`, as in `docs/MICRO_LEVELS.md`): an episode counts as
a success when its score is at or above floor(ideal) - 1, and the gate is the share of successes,
90 % for levels 3u, 4 and 5 (the shaped level 3 reached 99.5 % and levels 1 and 2 reached 98.6 - 100 %, so 90 % leaves room for an unshaped first run while still being a clear success) and 80 % for level 8 band A, a figure with no data behind it at all (no belt has ever been placed by a learned
policy here).  The gate is a learned skill's entry gate under rule 3.7.1 (section 3.7); it is not a
precondition of the realistic game, which scripted solvers provide.  An older wording, "at least 90 % of
the oracle's stored plates" or "reward >= 0.9 x ideal", is replaced by this one.

## 5. The simulator problem

The strategist pre-trains in `FactorySim`: 4096 envs, no geometry, every BUILD a flat 120 ticks
and a pole count.  Once logistics are real, a BUILD has a cost in items, a duration that depends
on distance and on how much the skill places, a probability of leaving the machine only partly
connected, and an effect on throughput.  The simulator cannot run the skills (they need the real
game), so it needs a *model of their outcomes* and a few physical limits.

### 5.1 What the simulator must model

| quantity | model (**[designed]**) | fitted from |
|---|---|---|
| cost in items and power | per BUILD or CONNECT, a vector of belts, inserters, pipes, poles and chests, drawn from the job log's empirical distribution for the kind and a context bucket (factory size, distance to the nearest source); inserters draw power continuously (prototype energy per movement) | job log |
| throughput limits | a cluster's flow per item is capped by inserter and belt limits (basic inserter about 0.84 items/s derived from the prototype, belt 15 items/s from the wiki), as extra rows in the flow model: a machine kind has input and output *port capacities*, and an item's trunk has a capacity that grows with the BUILD and CONNECT jobs that extend it | prototype numbers; slice A's measurements in the game |
| area | machine count and logistics tiles add to a base area; ore patches and water have finite room; a BUILD whose context bucket has no room is masked by `MacroCodec` through `site_ok` | planner survey, job log |
| time | a job takes the character's walking time (distance / 9 tiles/s) plus the job's placements and runs, with a builder busy timer (section 3.3); a product reaches its consumer after distance / 1.875 tiles/s on a belt; the real inventory adds a carry capacity (80 slots) and trips per job to a store, and real clearing adds mining time per tree or rock on wooded sites, both **[guess]** until fitted | prototypes; job log |
| attack and defence | the attack model (`sim/threat.py`) is in the loop from stage 1 (section 2.5): pollution from the machines the overlay builds, evolution, expansion, attack groups, turret fire, ammunition and repairs.  It was fitted to games under virtual logistics; the overlay needs (**[designed]**) a re-fit of its pollution, absorption and loss parameters on real games with `logistics`, `defence` and enemies on, a loss channel for cheap logistics entities (poles, belts, inserters) and not only machines, and the character's walking time to a repair or a reload | `docs/SIM.md` section 12; job logs of games with enemies |
| efficiency and failure | each job draws `eta` in `[0, 1]` and a success flag from the empirical distribution of its kind and bucket; failure leaves a machine counted but idle | job log |
| idle machines by cause | follows from the above: a machine whose ports are capped or unconnected shows as starved or blocked | flow model |

The executor's measured job durations enter the simulator as data (a table fitted from the job logs, drawn in a vectorised way, one pending slot per env), designed in `docs/SCRIPTED_EXECUTOR.md` section 6; the default path stays unchanged, and the overlay below is the learned-skill outcome part of the same mechanism.

All of it must stay vectorised: the outcome tables are tensors indexed by (kind, bucket), a draw
is `torch.multinomial` over per-bucket weights, no per-env Python loop (CLAUDE.md rule for
`FactorySim`).  The stock-cap rule, which today stands in for blocked outputs, is kept only for
the part of the game still under the daemon (`virtual_scope`).

### 5.2 What is learned only in the real engine

* The skill policies themselves, in the micro environment (13 224 episodes/s random on four
  servers for level 1, section 1.2) and later in real map windows.
* The truth of flow: belt lane behaviour, side-loading, splitter priority, inserter swing times,
  fluid flow, pipe contamination.  These are not put into the simulator as equations; they enter
  as measured outcome tables and as capacity numbers that are checked against the game.
* The site choice, in a mid-scale environment (wave 3).

### 5.3 Keeping the two honest

The repo's own loop (DESIGN.md section 7.3): play real games, find what the simulator forgives,
fix the simulator.  Concretely **[designed]**:

1. *Table calibration test.*  For a set of fixed layouts built by the oracle in the real game
   (a furnace column of 4, 8 and 16 furnaces, a gear assembler on one belt) the flow model with
   the port capacities must give the measured flow within a stated tolerance; a `factorio`-marked
   test, like `test_spec_vs_game.py`.
2. *Distribution check.*  The outcome table of a skill checkpoint is rebuilt from its job log and
   compared with the table in use (kind, bucket, mean cost, success share).  Tables carry the
   skill checkpoint's hash and enter the spec fingerprint through the variant.
3. *Real-game comparison.*  The scripted strategist with oracle skills and the same strategist
   in the simulator with the fitted tables play eight maps; the simulator's game hours to
   milestones, machines idle by cause and entities per science pack must lie inside the spread of
   the real games (seeds 100 - 800, as in section 7.2 of DESIGN.md).  Where they do not, the
   difference is a finding recorded as in `docs/SIM.md` section 6.
4. *Randomisation.*  Costs, durations and `eta` are domain-randomised around the fitted values
   (the existing practice of `SimConfig`), and the cost per placement is varied over a wide range
   because it is a guess.
5. *The default simulator does not change.*  The overlay is active only under the variant; the
   pinned trajectory `PEACEFUL_FINGERPRINT` of `tests/test_sim.py` must stay equal for the default
   spec (there is no pinned defence twin; the nearest check is
   `test_without_enemies_the_defence_spec_plays_the_same_game`).

### 5.4 Where the overlay will be wrong

* *Independent draws miss crowding and shared capacity.*  A draw per (kind, bucket) treats each
  job as independent.  In the game, ten smelters on one belt share its 15 items/s, and a crowded
  area makes the next job harder.  The trunk capacity of 5.1 and a base-area feature carry part
  of this; the rest shows up in 5.3 item 3 and is a known error.
* *The tables are fitted on states the scripted strategist reaches.*  The learned strategist
  will use them on states they were not fitted on (different machine mixes, more machines).  The
  context buckets must be sparse enough that extrapolation is visible: a draw from an empty
  bucket is counted and reported.
* *Each skill update invalidates strategist checkpoints.*  One skill version (its hash) is
  pinned per strategist run, and a strategist checkpoint records it.  Updating a skill means
  refitting the tables and retraining or fine-tuning the strategist.
* *Real-game fine-tuning of the strategist is required, not optional.*  The simulator will
  forgive things (DESIGN.md sections 7.3 and 9 found three each time); the loop of 5.3 is
  expected to run several times before a strategist is trusted.

Whether the simulator is worth keeping is itself a question: a real game with skill jobs is
slower than today's, and 10^8 decisions cannot be played in it.  The strategist therefore keeps
pre-training in the simulator, and real games are for calibration, fine-tuning and evaluation, as
now.

## 6. How it enters the code

The pattern is `defence` and `research_switch` (`factorio_rl/spec.py`): an argument of `MacroSpec`,
a field in `to_json()` for the bridge mod, a clause in `fingerprint` that is added only when the
variant is on, `summary()` showing `+logistics-inserters`, a CLI flag in `train_macro.py`,
`play.py` and `eval_real.py`, and a refusal in `MacroVecEnv` and `FactorySim` when backend and
codec come from different specs.

* **Variant.**  `MacroSpec(logistics=None | "inserters" | "belts" | "robots")`.  Default `None`:
  the fingerprint blob does not contain the key, so `MacroSpec().fingerprint` is unchanged.
  **What the default vocabulary already holds** (checked by constructing `MacroSpec`: fingerprint
  55897a13be6c, 61 items, 116 kinds, 47 technologies, 203 actions): the inserter, the
  transport belt, the pipe, the wooden and iron chests and the small pole are in it, because the
  lab takes four belts, the logistic pack an inserter and a belt, and the pump, boiler, engine
  and silo need pipes; so are the robot frame and `robotics`, which `utility-science-pack`
  needs, together with the technologies `robotics`, `logistics` and `automation`.  Assembler kinds
  already exist on assembling-machine-1 and -2 for the inserter, transport belt, pipe, wooden chest,
  iron chest, and small and medium electric pole.  A stage's variant adds only what the rocket's closure does not reach: the underground
  belt and splitter (`logistics`, a technology that is itself in the default spec), the
  long-handed inserter (`automation`, likewise), the burner inserter and the fast inserter wherever a
  stage uses them, the pipe-to-ground, and later the roboport, the construction and logistic robots and the provider
  and storage chests (and, at the end of the tree, the requester, active provider and buffer
  chests).  They enter as `GameData`-derived additions from a short list of item *names* chosen
  by the design, the way `DEFENCE_ITEMS` is, and so the action count differs and the checkpoints
  are separate by construction.
* **Rule of the variants: everything placed is the agent's own product** (owner decision of
  2026-12-01, section 2.2).  Belts, inserters, assembling machines, poles and every other placed
  entity come from the agent's production, by hand craft or by an assembler; nothing is granted.
  Already true today: the audit of `DESIGN.md` section 7.2 fails a game with anything held or
  placed that was not produced, and assembler kinds for the inserter, belt, pipe, chests and
  small and medium pole exist in the default spec.  The variants add kinds and recipes for what
  they place and the closure lacks.  The micro arenas hand their entities to the skill (the
  training rig); in full games the masks require the bill of materials in stock and the job
  inventory is taken from stock (section 3.7).
* **How "the default is unchanged bit for bit" is verified** (the checks to write, copied from
  what the research-switch change did): (1) `MacroSpec().fingerprint` equals its value on the
  commit before the change; (2) with the flag off, `MacroCodec.encode` and `action_mask` give
  identical tensors on a recorded batch of `RawObs`; (3) the pinned trajectory
  `PEACEFUL_FINGERPRINT` of `tests/test_sim.py` stays equal (it is the only pinned one);
  (4) an old checkpoint loads and plays one simulated game with the same return; (5) new
  `RawObs` fields default to zeros and the `_SCALARS` order in `real_backend.py` only grows at
  the end.

| stage | files touched | stays in `MacroCodec` |
|---|---|---|
| 1, inserters | `factorio_rl/spec.py` (variant, kinds, RawObs fields, appended features, mask conditions); `factorio_rl/sim/factory_sim.py` (RawObs fields as zeros in wave 1, the skill-outcome overlay in wave 2); `factorio_rl/envs/real_backend.py` and `mod/factorio_rl_bridge/scripts/macro.lua` (job protocol), `macro_skill.lua` (new), `macro_logistics.lua` (`virtual_scope`, depot hauling, per-scope counters), `macro_plan.lua` (anchor provider and area reservation); new `factorio_rl/skills/` (runner, policy registry); `factorio_rl/envs/micro_env.py`, `mod/factorio_rl_micro/scripts/micro.lua`, the shared plane encoder (section 8, slice A) and new `micro_levels.py`, `micro_oracles.py` (micro level 6, fuel feed, is a stage 1 skill: built with its oracle in wave 1, trained first in wave 2); `scripts/micro_train.py` and new `scripts/skill_train.py`; `scripts/audit_trace.py`; the three CLIs; `docs/MACRO_SPEC.md` (new section 10), `EXECUTOR.md`, `SIM.md`, `MICRO.md`, `DESIGN.md` section 10 | masks (BUILD and CONNECT conditions: connection items in stock, ports exist, site), observation encoding of the new features, reward (cost terms for logistics items, no new bonus for entities placed), stock caps for the virtual scope, hand-craft planner (inserters and belts are ordinary recipes) |
| 2, belts and pipes | the same files, plus micro levels 7 - 15 and F1 - F2; `macro_logistics.lua` loses the depot hauling and the water and steam rules; `macro_defence.lua` (ammunition by inserter); `docs/EXECUTOR.md` limits | masks and features for depots instead of one stockpile; the stock caps disappear for the real scopes |
| 3, robots | the same, plus roboport and robot kinds in the vocabulary (`construction-robotics` and `logistic-robotics` are optional technologies, as the defence ones are), R1 - R3 | masks (roboport coverage), repair and ammunition features |

What does **not** move into the simulator or the backends: masks, observation encoding, reward,
stock caps and the hand-crafting planner.  The skill's own observation planes are not
`MacroCodec` business: they belong to the skill level (`MicroSpec` and its successor).  One plane
encoder serves the arenas and the real windows: the master is `mod/factorio_rl_micro/scripts/planes.lua`,
owned by slice A, and the copy `mod/factorio_rl_bridge/scripts/planes.lua` is generated from it by
`scripts/sync_planes.py` (also slice A), with a hash test in `tests/test_micro.py` that fails when
they differ (two mods cannot `require` each other).  Slice E only `require`s the copy.

## 7. How "running well" is measured when wins are not the goal

### 7.1 Metrics

All are computed from the game's own counters wherever possible, per run and per 10 game
minutes, and reported with the number of seeds and games they rest on (CLAUDE.md: a single run is
a point, not a rate).

| metric | definition | source |
|---|---|---|
| virtual share of item movement, per item | for every consuming entity (machine ingredients, fuel, boiler water, steam, lab packs, silo parts, ammunition): the amount the daemon inserted into any entity on the item's path (the consumers and the depot chests that feed them) divided by the amount consumed; for every producing entity (machines, drill chests, pumpjacks): the amount the daemon removed from any entity on the item's path (the producers and the depot or output chests that receive from them) divided by the amount produced.  Counting only the consumer or only the producer would score a wave 1 cell, where the daemon fills a depot chest and an inserter feeds the furnace, as fully real.  The real share is one minus these.  Weighted by raw-material cost for a single figure, and always shown per item.  Production statistics alone do not count movement, and `m.moved` counts only what the daemon takes out of machines, drill chests and pumpjacks (`macro_logistics.lua` lines 69, 84, 268, 296), not ingredient feeding, fuel, water, steam, lab packs or ammunition | new per-scope counters in the daemon (slice E); consumption from `products_finished` and recipes, fuel energy, pump output, lab progress |
| throughput against ideal, `eta` | measured packs (and items) per minute / the rate the flow model gives for the same machine counts with perfect logistics, per science pack and for the final products | production statistics; `FactorySim`'s flow model run on the registry |
| idle machines by cause | share of machines per kind in status working, no ingredients, output full, no power, no fuel, over time | `LuaEntity.status` |
| entities and power per science pack | raw-material cost of every entity placed (weights from `GameData`, as `tech_value`) and kWh of electricity, divided by packs produced, for each pack | registry; electric network statistics |
| game hours to milestones | first lab running; first 10 and 60 red packs per minute; `rocket-silo` researched; first rocket part; launch | trace |
| footprint | bounding box, belt and pipe tiles per machine | registry |
| skill reliability | share of jobs that end connected with `eta` above 0.8; mean placements; invalid and removed entities; game time per job | job log |
| launch rate | launches / games, beside all of the above and never alone; expected near zero for a long time with enemies on (section 2.5) | trace |
| survival time | game hours until the factory has no working lab and no working drill, or the cap | trace, `status` |
| machines lost and rebuilt | machines, poles, belts and inserters destroyed by enemies and rebuilt, per game hour | registry; the `losses` threat feature |
| science per hour | packs of each colour produced and research units done per game hour, in 1-hour steps | production statistics |
| evolution at the end and at each milestone | `evolution_factor` when the game ends and when each milestone of the hours row is reached | threat features |
| abstraction header | `logistics`, `virtual_scope`, defence on or off, enemies on or off, and the skill checkpoint's hash | run settings |

### 7.2 The fixed evaluation ("LOGI-EVAL")

Every stage and every skill update runs through the same set, so that numbers are comparable
across stages:

1. **Micro ladder.**  Each level, 1 024 fresh arenas from fixed seeds, the policy sampled (not
   arg-max, as in `docs/PPO.md` section 6), reporting oracle, random, policy and the share of
   episodes with every chain; two training seeds minimum, and the number of episodes to 50, 90
   and 99 % as in `docs/MICRO.md` section 9.
2. **Real games.**  The eight maps of `DESIGN.md` section 7.2 (seeds 100 - 800), `defence` and enemies on (owner decision: biters from the start, section 2.5),
   at most 9 000 decisions and 20 game hours (owner decision), every result also reported at the 14 h
   mark of `DESIGN.md` section 7.2 for comparability; the launch rate is expected near zero, so
   survival time, losses, science per hour and evolution (section 7.1) are reported beside it; an
   enemy-free control on the same maps, reported separately, is the comparison with `DESIGN.md`
   section 7 (**[designed]**), for (a) the scripted strategist
   with the scripted executor (the oracle stub first, then the solvers of `docs/SCRIPTED_EXECUTOR.md`), (b) the same with a learned piece replacing a scripted one (rule 3.7.1; the piece table is printed), (c) the strategist policy trained in
   the simulator with the skill overlay.  Each cell is one game per map; the table says so and
   gives no rate from eight games.  With a 20 hour cap the decision cap (9 000 decisions, `DESIGN.md` section 7.2) may bind before the hour cap, to be checked against the first job logs (**[guess]**).
3. **Audit.**  `scripts/audit_trace.py` extended: production statistics must cover what was
   placed; no item is moved by the daemon in a scope declared real (the daemon logs moved items
   per scope; the audit fails on a nonzero count); the ground-truth ore check as now.
4. **Stage 0 row.**  The first output of wave 1 slice G is this table for the default MDP from
   existing traces and runs: the virtual share is measured from the new daemon counters (it will
   be close to 1 for ingredients and products, with hand crafting the exception), **`eta` is
   measured, not 1**, because the daemon serves long-cycle machines only every second or fourth
   run and the stock caps stall machines (`docs/EXECUTOR.md` section 4); idle machines and
   entities per pack come from the traces, hours to milestones from `runs/eval_real_*.json` where
   those files exist on the machine (`runs/` is not under version control and does not exist on
   this PC; it has to be regenerated).  The row is given with enemies on and off: the traces of
   `DESIGN.md` section 7 are on maps without enemies and those of section 9 with them.

## 8. Wave 1: the first thing that is real, and the waves after it

Status 2026-12-02: wave 1 keeps its slices A to G.  Its learned deliverable (item 1 below) is deferred behind the scripted executor (ledger, 2026-12-02); items 2 and 3 are
carried out with the oracle skill stub as the executor.  The wave plan after wave 1 is rewritten for the scripted-first decision (waves 2 to 4 below
and `docs/SCRIPTED_EXECUTOR.md` sections 7 and 8).

**Deliverable of the wave** (**[designed]** gates, round numbers to be revised after the first
runs; basis in section 4.2; none is measured yet):

1. (Learned track, deferred behind the scripted executor (ledger, 2026-12-02); the gate of a learned skill, rule 3.7.1.)  In the real engine, from the game's outcome alone, with no shaping term and two training seeds
   each, with oracle and random numbers beside them: a success rate over unassisted episodes
   (`level.success_rate`, `k=None`; success at or above floor(ideal) - 1, `docs/MICRO_LEVELS.md`) of at
   least 90 % for levels 3u, 4 and 5 and at least 80 % for level 8 band A (belt run of 3 to 6 tiles).
2. The **level 4** solver (the oracle stub first; a learned checkpoint takes its place when it passes the entry gate of rule 3.7.1) (chest -> inserter -> furnace -> inserter -> chest, powered)
   builds the smelting cell of one BUILD kind (`stone-furnace:iron-plate`) inside a real macro
   game under `MacroSpec(logistics="inserters", defence=True)` with enemies on (biters from the start, section 2.5; **[designed]**) on eight maps; the deliverable is judged on the jobs (share that end connected, `eta`), not on survival or launch.  It is first run with enemies off as an engineering check and then with enemies on, and only the enemies-on run counts as the deliverable, since full games have biters from the start by the owner's decision (**[designed]**).  The anchor is the planner's
   (supplied tiles, so the electric inserters are powered by the lattice's poles), the depot
   chest is filled and the furnace fuelled by the daemon, so fuel and depot filling are named in
   `virtual_scope`.  Slice G's report shows the virtual share per item, `eta`, idle machines by
   cause and the abstraction header.  The character carries the game's own 80 inventory slots, not 20 000 stacks (owner decision, section 3.7), so the daemon's depot hauling is charged real trips.  This is a stage-1 *partial* and is labelled so.
3. The stage 0 row of section 7.2 exists.

If gate 1 fails at level 3u after the long unshaped control, the wave's result is that finding
and the shaped baseline, not a lowered gate.

**Order.**  Slice F first (small; it owns `spec.py`, `factory_sim.py`, and the `_SCALARS` and
parsing part of `real_backend.py`).  Slice A second, its first commit being the interface that B,
C and D code against (a `TaskSpec` dataclass, an entity registry, the widened wire format).  Then
B, C, D, E, G in parallel; E edits the rest of `real_backend.py` only after F's change has landed.
No two slices own the same file.

---

### Slice F: the `logistics` variant of `MacroSpec` (owns `spec.py`, `factory_sim.py`)

*Goal.*  `MacroSpec(logistics=None | "inserters")` as an opt-in variant that combines with `defence=True` from the first stage (section 2.5), with `RawObs` fields for
the measured features of section 3.4, defaulting to zero in both backends.  *Why.*  Every other
slice needs the flag, the fingerprint and the fields; nothing else in the wave edits `spec.py`.
*Files owned.*  `factorio_rl/spec.py`, `factorio_rl/sim/factory_sim.py` (the fields as zeros),
in `factorio_rl/envs/real_backend.py` only `_SCALARS` (line 33), `raw()` and `_parse()` (slice E
owns every other function of that file), `factorio_rl/train_macro.py`, `scripts/play.py`,
`scripts/eval_real.py`, `tests/test_spec.py`, `docs/MACRO_SPEC.md` (new section 10), `DESIGN.md`
section 10 (the rung table and the stage names).  *Done means.*  The default fingerprint, `encode`
and `action_mask` are identical to the commit before (test with a stored batch);
`MacroSpec(logistics="inserters")` has its own fingerprint, `summary()` shows it, `MacroVecEnv`
and `FactorySim` refuse a mismatched backend (tests copied from the research-switch ones); the
variant's vocabulary adds only what the closure lacks (section 6); the new `RawObs` fields exist
in both backends and `_SCALARS` is only appended; CLI flags `--logistics` on the three scripts;
`MacroSpec(logistics="inserters", defence=True)` has its own fingerprint while each flag alone is unchanged (the defence-only spec has no pinned trajectory, so a stored-batch test stands in); `PEACEFUL_FINGERPRINT` unchanged; pure tests run, counts before and after reported.
*Out of scope.*  Any behaviour in the simulator or the game.

### Slice A: micro engine v2 (owns `micro_env.py`, `micro.lua`, the plane encoder)

*Goal.*  Generalise the engine so that levels 4 - 15 can be written as data: an entity registry
read from prototypes (belt, underground, splitter, inserter, long-handed inserter, pipe,
pipe-to-ground, pole, chest, machines); windows up to 32x32 (and 64x64 arenas seen through a
32x32 window for level 11) and up to 65 535 actions (four hex digits per action, 32-bit mask
rows), lifting the 16x16 and 4 095 limits of `docs/MICRO.md` section 10; mask *deltas* instead of
full masks per reply (section 3.2); a `remove` action for entities the agent placed; scheduled
run windows with a flow-measuring observation (belt and pipe contents, machine status, open-end
planes); an electric power source per arena; reward sources `stored`, `smelted`, `produced` and
`flow at sink`; early `done` with padding; the `TaskSpec` interface for B and C; the plane
encoder `planes.lua`, its generated copy for the bridge mod and `scripts/sync_planes.py`.
*Measure in the game, so that nothing rests on the wiki:* chest-to-chest and chest-to-belt rate
of the burner, basic, long-handed and fast inserters, the throughput of a belt per lane, the
longest working underground belt gap, and episodes/s and ticks/s with 30 entities per arena.
Until then these decisions rest on wiki or derived numbers: the 42 % ceiling of one inserter
(derived from the prototype, wiki agrees), the port capacities of the simulator (inserter, belt
15 items/s), the ideal denominators of levels 8 - 15, the underground gap (prototype 5, wiki 4
between ends), the 2.0.7 fluid behaviour and the roboport areas.
*Files owned.*  `factorio_rl/envs/micro_env.py`, `mod/factorio_rl_micro/scripts/micro.lua`,
`mod/factorio_rl_micro/scripts/planes.lua`, `mod/factorio_rl_bridge/scripts/planes.lua`
(generated), `scripts/sync_planes.py`, `scripts/micro_bench.py`, `tests/test_micro.py`,
`docs/MICRO.md`.  *Done means.*  Levels 1 - 3 are bit-identical (all 22 existing tests pass
unchanged; the oracle and the per-level fingerprints are unchanged); new tests in the real game:
the mask equals fresh `can_place_entity` for belts, undergrounds and splitters at every step
(the brute-force check of `test_masks_agree_with_can_place_entity` extended); `remove` restores
the mask; a belt run built by hand carries items at the measured speed; an electric inserter
without poles does nothing and with poles works; determinism for a fixed seed; the hash test of
the two plane encoders; the measured throughput table above.  *Out of scope.*  Level
definitions, oracles, training.

### Slice B: levels and goals (owns `micro_levels.py`)

*Goal.*  Levels 3u, 4, 5, 6, 7, 8 as data on slice A's `TaskSpec` (and 9 - 15, F1 and F2 as
stubs): inventory, arena generator with obstacles and sampled sinks, goal planes, success
measure, and the reverse-curriculum hook (the first `n - k` oracle entities pre-placed, `k`
scheduled).  *Why.*  The ladder of section 4 must exist as code with its success measures
defined by the game.  *Files owned.*  `factorio_rl/envs/micro_levels.py`,
`tests/test_micro_levels.py`, `docs/MICRO_LEVELS.md` (new).  *Done means.*  Each level builds,
its generator is seeded and reproducible, the pre-placed prefix of an oracle layout is valid under
the mask at every `k` (game test), the success measure equals a hand-computed value on a
hand-built layout for every level (as `expected_plates` is exact today), and
`docs/MICRO_LEVELS.md` says what each level measures.  *Out of scope.*  Training; the oracle
itself (slice C).

### Slice C: oracles, baselines and demonstrations (owns `micro_oracles.py`)

*Goal.*  Scripted oracles for levels 4 - 8 (BFS belt path, labelled ORACLE ONLY); a random baseline
measurement for each level; a writer of oracle demonstrations as `(obs, mask, action)` arrays.
*Why.*  The claim "the policy beats a scripted layout" is only worth anything against a measured
scripted layout (section 3.5, chip placement evidence), and the demonstrations feed slice D.
*Files owned.*  `factorio_rl/envs/micro_oracles.py`, `scripts/micro_baselines.py`,
`tests/test_micro_oracles.py`.  *Done means.*  Oracle reaches the level's maximum on 4 096 fresh
episodes of levels 4 - 8 (or reports the share that is unsolvable, with the reason), random
baseline per level with episode counts, a demonstration file with at least 100 000 steps per
level, the ORACLE ONLY label in code and output.  *Out of scope.*  Anything the policy uses at
run time.

### Slice D: the learner (owns `skill_train.py`, `skill_model.py`)

*Goal.*  A goal-conditioned convolutional actor-critic (goal planes through channels or FiLM),
the training loop with reverse curriculum, behaviour-cloning pre-training with a KL leash, a
GCSL-style hindsight loss on relabelled sinks, auxiliary heads, and evaluation in the format of
section 7.2.  **First task: the long unshaped control of level 3** (several million episodes, two
seeds, the entropy schedule of the shaped run, run on the existing level 3 with the unchanged `scripts/micro_train.py`, from a separate worktree or before slice A's change lands, and with its own instance ids: the default is 4 instances per run, so the first seed takes `--first-id 60` (ids 60 - 63) and the second `--first-id 64` (ids 64 - 67), and two seeds at once cannot collide; 30 - 49 belong to the micro env and its tests, and slice A adds the range 60 - 69 to the instance-id ranges in `CLAUDE.md`, one line outside its file list) before any
conclusion about shaping.  *Why.*  This is the learned part; the gate of the wave is its result.
*Files owned.*  `scripts/skill_train.py`, `factorio_rl/agent/skill_model.py`,
`tests/test_skill_train.py`.  `scripts/micro_train.py` stays as it is for reproducibility.
*Done means.*  Tests that need no game (shape, mask obedience, the hindsight relabel on a toy
task, KL leash bounds); the control's curves; then, in the game, the gate numbers of the wave for
levels 3u - 5 and 8 band A with two seeds each, curves stored as in `runs/micro_exp_*`, every
table row saying which of the techniques of section 4.2 it used, any shaping term marked
"shaped".  *Out of scope.*  Changing `PPO` itself.

### Slice E: the job protocol in the real macro game (owns the macro mod modules and the runner)

*Goal.*  `BUILD(kind)` under `logistics="inserters"` becomes a job: `job_begin`, `job_obs`,
`job_step`, `job_end` ops in a new `macro_skill.lua`; a Python runner that loads a skill
checkpoint (or the oracle stub) and drives the loop; the anchor and area reservation from the
planner's site (scaffold); game time charged for walking, placements and runs; the job log; the
daemon's `virtual_scope` flag **and per-scope counters of what the daemon inserts into and
removes from every consuming and producing entity** (ingredient feeding, fuel, water, steam, lab
packs, silo parts, ammunition, repairs), which the metric of section 7.1 needs; and the real inventory of section 2.3 (under `logistics="inserters"` `macro.lua` sets no `inventory_bonus`, the stockpile is held in storage chests that the character walks to, and the trips are charged); and the job protocol under `defence=True` with enemies on (section 2.5), where `macro_defence.lua` and the job registry are shared; and the game test of the character's death and corpse (section 2.5); the respawn itself is wave 2.  *Why.*  It is
the hand-off of section 3.3 and the source of the data for the simulator's skill model.
*Files owned.*  `mod/factorio_rl_bridge/scripts/macro_skill.lua` (new), `macro.lua`,
`macro_defence.lua`, `macro_logistics.lua`, `macro_plan.lua`, `factorio_rl/skills/` (new), `factorio_rl/envs/real_backend.py`
except `_SCALARS`, `raw()` and `_parse()` (slice F), `tests/test_skill_job.py` (new, game tests),
`docs/EXECUTOR.md`.  It only `require`s `planes.lua`, which slice A owns.  *Depends on* slice F's
flag (read with `getattr(spec, "logistics", None)` until F lands); its plane-equality test waits for slice A's `planes.lua`, and it parses job and counter replies in new functions of its own, not in F's `_parse()`.  *Done means.*  With the flag
off every existing test in `tests/test_real_macro.py` passes with identical results (37 tests as
counted by `def test_`, to be re-counted); with the flag on and the oracle stub a smelting cell is
built in the game, its measured flow is logged, and the counters show items moved by the daemon
and by real entities separately per item; the observation planes of the real window equal those
of an arena for the same layout; a job that fails leaves a valid registry; the game time of a
job is logged.  *Out of scope.*  Training; stage 2; the simulator.

### Slice G: metrics, evaluation and the stage 0 row (owns `logi_eval.py`, `audit_trace.py`, `trace.py`)

*Goal.*  The metrics of section 7.1 computed from traces and the game's counters, the fixed
evaluation of section 7.2 as a script, the audit extension, and the stage 0 row for the default
MDP, with the enemies-on metrics of section 7.1 (survival time, losses, science per hour, evolution).  *Why.*  Without it nothing later can be compared, and without a baseline "more real" has no
meaning.  *Files owned.*  `scripts/logi_eval.py` (new), `scripts/audit_trace.py`,
`factorio_rl/trace.py`, `tests/test_trace.py`.  *Done means.*  The script runs on a recorded trace
and reproduces the numbers of `DESIGN.md` section 7.2 for it (hours to launch, machines), prints
the abstraction header, and the audit fails on a seeded fake trace in which the daemon moves
items in a scope declared real; the stage 0 table is produced with its number of games and seeds
stated, and `eta` measured.  *Out of scope.*  Running new training; changing the executor.

### Wave 1 slice table

| slice | owns | goes |
|---|---|---|
| F | `spec.py`, `sim/factory_sim.py`, `real_backend.py` (`_SCALARS`, `raw()`, `_parse()` only), `train_macro.py`, `scripts/play.py`, `scripts/eval_real.py`, `tests/test_spec.py`, `docs/MACRO_SPEC.md`, `DESIGN.md` | first |
| A | `envs/micro_env.py`, `mod/factorio_rl_micro/scripts/micro.lua` and `planes.lua`, `mod/factorio_rl_bridge/scripts/planes.lua` (generated), `scripts/sync_planes.py`, `scripts/micro_bench.py`, `tests/test_micro.py`, `docs/MICRO.md`, and one line in `CLAUDE.md` (instance ids 60 - 69 for slice D's runs) | second; interface first |
| B | `envs/micro_levels.py`, `tests/test_micro_levels.py`, `docs/MICRO_LEVELS.md` | after A's interface |
| C | `envs/micro_oracles.py`, `scripts/micro_baselines.py`, `tests/test_micro_oracles.py` | after A's interface |
| D | `scripts/skill_train.py`, `agent/skill_model.py`, `tests/test_skill_train.py` | control run at once from the unchanged `micro_train.py`, first seed `--first-id 60`, second `--first-id 64`, before A lands or from a separate worktree; the rest after A, B, C |
| E | `macro_skill.lua`, `macro.lua`, `macro_defence.lua`, `macro_logistics.lua`, `macro_plan.lua`, `factorio_rl/skills/`, `real_backend.py` (all but F's parts), `tests/test_skill_job.py`, `docs/EXECUTOR.md` | after F; its plane-equality test after A's `planes.lua` |
| G | `scripts/logi_eval.py`, `scripts/audit_trace.py`, `factorio_rl/trace.py`, `tests/test_trace.py` | any time; the stage 0 row needs E's counters for a full virtual-share figure, and says so until then |

---

**Wave 2: the scripted executor** (rewritten 2026-12-02 for the owner decision; **[designed]**).  The plan,
its slices (H, J, K, M, P, E3, N, O, E4, Q, R, E5, E6), the steps R0 to R6 and the virtual classes still
on at each step are in `docs/SCRIPTED_EXECUTOR.md` sections 7 and 8; this is the summary.

* New scripted solvers (`factorio_rl/solvers/`, slices H, J, K, Q, R) carry out the jobs in the real game.  The arena oracles
  (`micro_oracles.py`) cannot run on a real map: they are the algorithms the solvers generalise and the references they are tested
  against (`docs/SCRIPTED_EXECUTOR.md` sections 3.3 and 4.1).  The solvers do inserter cells, short belts and pipes, the `CONNECT`
  solver on a new router, real walking and an 80-slot inventory with real trips, clearing as a scripted `mine` job, and the world read as data
  (`macro_world`).  Macro poles stay the lattice A* of `macro_plan.lua` until the router's pole mover (slice H) replaces them.
* The first item remains the character's death and respawn (section 2.5), and the scripted battery planner
  of `macro_defence.lua` stays the turret placer.
* The scheduler becomes simpler, not harder: one queue and one courier in the scripted executor
  (`docs/SCRIPTED_EXECUTOR.md` section 5).
* The simulator learns measured job durations as data (a quantile table fitted from the job logs, one
  pending slot per env, a vectorised draw; section 6 of that document); the default path is unchanged.
* The first step with no virtual class is R5 without enemies and R6 with enemies (the virtual class
  `repairs` needs construction robots); under option B of open question 3 (the executor does not repair) it is R5 with enemies too; both readings hold only if slice N's caps-off setting exists, otherwise `stock_caps` stays declared.  Until then each result prints its classes, as in section 2.2.
* Learned skills of levels 6 to 15 and F1 and F2 are no longer the first realistic game's gate.  They are
  replacement candidates for the pieces above: the replacement rule is section 3.7.1, skill training is deferred behind the scripted executor (ledger, 2026-12-02; it needs the long unshaped control of 4.2), except
  the arena-engine gaps of section 4.1 (for example the recipe interface that level 12a needs), which may go ahead now as a slice of their own
  (slice T, a project manager's ruling); the mapping of levels to scripted pieces is `docs/SCRIPTED_EXECUTOR.md` section 9.  The learned anchor head
  on a mid-scale environment stays a candidate against the planner's anchors, which are the baseline to
  beat.

**Wave 3: robots, stamps and the remaining abstractions** (**[designed]**; wave 3 until 2026-12-02, wave 4 from
then to 2026-12-13, wave 3 again since robots come before trains, `docs/LEDGER.md` 2026-12-13).  The robot track R1 - R3 and the `logistics="robots"` variant: roboports and chests,
ghost mode, repair by construction robots in the defence variant (the point where the virtual class
`repairs` can finally go in a game with enemies), ammunition by inserters (robots fill a turret only
through requester or buffer chests, which need `logistic-system`; the first slice of the robot track
checks this rule in the game, since it is not in the installed files); a port-and-target selection head
that replaces the nearest-port rule if it beats it (rule 3.7.1); discovered stamps mined from the job logs
and offered to the skill as macro-actions, compared with entity-by-entity placement on the same levels;
every piece-table row is `scripted` or `learned:<hash>` and the strategist is retrained for the full
variant, with LOGI-EVAL published for all stages side by side.  Hand mining is real from E6 in
the scripted executor and becomes a learned skill only by rule 3.7.1.  Megabase and Space Age stay on the list of `DESIGN.md` section 10.

**Wave 4: trains** (**[designed]**; named only, no design here; wave 3 until 2026-12-13).  Rails, signals and train stops need a
scripted solver of their own and a variant (`logistics="trains"`); a technology list, a router for
curved rails and the train scheduler are open design work, and a solver for them is not in the first
realistic game.  `docs/SCRIPTED_EXECUTOR.md` section 8.3 holds the entry.

### Open design items for wave 2

Recorded for the wave 2 brief, not decided.  Items that assume learned placement comes first (4, 5) apply
to the learned replacement of a scripted piece; items 1 to 3 and 6 to 8 apply to the scripted executor as
well, and `docs/SCRIPTED_EXECUTOR.md` sections 4 to 6 answer parts of them.

1. `CONNECT(item)` has no RawObs feature for `MacroCodec` to compute its mask from, nor has the
   BUILD clause "or a CONNECT could create one": both backends must report, per kind, the starved
   machines (from `status`) and whether a source port with measured flow exists for each missing
   item, and the codec derives the masks from those fields.
2. Area reservation does not yet say the area size per kind, or whether corridors are kept free for
   `CONNECT` lines between districts.
3. The target planes of 3.2 are untested for targets beyond one re-centred window, and the budget
   and game-time accounting of a `CONNECT` that spans several windows is undefined.
4. The re-centring rule is scripted and accepted by the owner as permanent (3.7); its details (how far the window moves per step, what happens at the map edge) are design work.
5. The port-and-target selection head is planned only in wave 3; until then the nearest-port rule
   is the scripted rule, and the baseline of any learned head.
6. The scheduler of section 3.3 (a job's placements and charged ticks interleaved with the
   strategist's steps and the running factory) is designed in outline only; for the scripted executor it
   reduces to one queue and one courier, proposed in `docs/SCRIPTED_EXECUTOR.md` section 5 (whether one courier saturates is
  ruling 1 of section 10.1 there); slice E's first job logs settle the details.
7. Whether a job's entities destroyed by enemies mid-job end the job or let the skill go on, and
   how the job log marks it.
8. The character's death and respawn (section 2.5): the corpse check is slice E work in wave 1; the executor's respawn, the dead-flag features and
   the job-failure status are the first item of wave 2, with the simulator's death event.

## 9. Risks and open questions, ranked

### 9.1 Risks

| # | risk | why it matters | what evidence would settle it |
|---|---|---|---|
| 1 | Absolute placement cannot learn runs of 10 - 40 belts or pipes from sparse reward, and the techniques of 4.2 plus open-end planes do not rescue it | since 2026-12-02 it decides when a learned piece can replace the scripted router (rule 3.7.1), not whether the first realistic game exists; the learned end state of stage 2 rests on it; Factorion lists building from markers alone as open and Factoriax's flat PPO never arranges machines; level 3 was not learned in a 250 k-episode unshaped run, which ended before the shaped run's chain caught on (450 k - 540 k) | the long unshaped control on level 3; level 3u and level 8 curves with and without each technique, two seeds, bands A and B; the pen on the same level |
| 2 | A BUILD job costs about 45 s of game time (**[guess]**, 22 times today's 2 s), so a 20-hour cap affords at most 1 600 jobs (**[derived]**) and about 1 000 - 1 300 after walking, trips and clearing (**[guess]**), against the 1 400 - 3 500 machines that learned policies placed under virtual logistics | fidelity-first may make the real game's rate of construction the bottleneck, which is true to Factorio and breaks the present reward; builds run beside the factory (decided), so the one builder is the limit | slice E's job log: placements and game time per job; whether jobs need three run windows; the machine count at which strategist games end under the 20 h cap |
| 3 | The learned `CONNECT` and site choice (decided, section 9.2) may not manage global layout: local skills cannot route between districts and the planner reserves no room | with BUILD masked unless ports are in reach, growth stops once local sources are used up | level 11 (`CONNECT`); the job log's failures by cause (local, no room, no source); free-room and distance features against failure |
| 4 | Skills trained in clean arenas fail on real map windows (water, trees, ore, power, other entities) | arenas are 12x12 and isolated; the macro map is none of that | the oracle stub and the learned skill on real windows (slice E): share of jobs that end connected against the arena score of the same checkpoint; arenas fed with windows cut from real map dumps |
| 5 | The strategist, already unstable across seeds (`DESIGN.md` section 7.5), gets worse when BUILD is stochastic, slow and expensive, and each skill update invalidates it | a 95 % simulated launch rate may fall to nothing, and the owner has accepted a low launch rate but not no learning | strategist runs with the overlay on at least three seeds; one skill version per run; compare the spread to the default MDP's seeds 1 and 2 |
| 6 | Oil and fluids: blocking products and the 2.0.7 flow rules may make the late game unreachable | 530 k crude oil is part of every launch (`DESIGN.md` section 1) | levels F1 - F2; the oracle's success on them; if the oracle cannot do it, the owner decides whether a stage 2 launch needs oil under the daemon |
| 7 | Results are read as wins while hand mining, the clearing (until it becomes real in stage 2) and the daemon's depot hauling are still abstract in stages 1 and 2 | the label problem CLAUDE.md warns about | the abstraction header in every table; the audit of section 7.2 |
| 8 | Several numbers are guesses: 0.5 s per placement, belts per machine, 3 000 episodes/s, the gates | game hours and the economy depend on them | sweeps in the simulator; slice A's throughput table; revise the gates after the first runs |
| 9 | A skill exploits a quirk (items through a chest chain, unlimited power from the interface) | the free power source is a scaffold | the audit; a finite arena power supply; oracles compared |
| 10 | Real-game speed falls with belts and inserters, measured only to 630 machines | wall-clock for calibration and fine-tuning | ticks/s in slice A's 30-entity arenas and in the first macro games with jobs |
| 11 | Biters from the start (decided) make the launch rate near zero for a long time: `DESIGN.md` section 9 measured 3 launches in 14 scripted games and 2 in 48 games of learned policies under virtual logistics, and real logistics are slower and more fragile (**[guess]**) | with the character as courier and a real inventory, a stage 1 base is attacked while it is still being learned; a metric that waits for launches would see nothing | survival time, machines lost and rebuilt, science per hour and evolution at the end (section 7.1); the decisions of section 9.2 on the character's death and on the arenas |
| 12 | The real inventory and real clearing make stage 1 and stage 2 slower than the estimates of 3.3 | trips with at most 80 stacks, mining of trees and rocks and the 20-hour cap interact; a base may grow slower than any strategist trained on a 45 s job expects (**[guess]**) | slice E's job log: trips, stacks per trip, clearing time per site; the overlay fields of 5.1 fitted from it |
| 13 | Skills trained in arenas without biters (decided, section 9.2: the arenas are for training the creation of the factory) meet damaged and contested ground in full games: destroyed poles, belts cut in two, biters on the site | the skills never saw it, so a good arena score may not survive the first attack | the share of jobs that end connected in games with enemies against games without, for the same checkpoint; damaged-layout windows cut from real games added to the arenas |
| 14 | The attack model `sim/threat.py` was fitted to games under virtual logistics and is now in the loop from stage 1 | a strategist trained in the simulator would learn defence against attacks that real logistics change (more fragile entities, repairs by walking); its 2 launches in 48 games were already under a model corrected three times | the re-fit of section 5.1 on real games with enemies; the simulator-to-game comparison of section 5.3 with enemies on |
| 15 | The character dies (biters at a site, a courier trip, a pole run) and the run loses the carried items, the hand queue and the job in progress | with a real inventory and a courier a death costs real material and builder time, and neither the strategist nor the simulator has seen it (the simulator's character is indestructible until wave 2); the corpse behaviour for a body without a player is unverified | slice E's game test of death and corpse; deaths per game hour, jobs failed by death and items lost per death in the job log |
| 16 | The scripted router (BFS over a world grid) meets real maps: water, trees, rocks, cliffs, ore, other builds and biters on the route, which the arena never had | a router that is perfect in an arena may fail or stall on 15 of 20 sites, and the resulting job log would then be a data point about the router, not about logistics | per-map job reliability and failure cause by status in the first scripted games (`docs/SCRIPTED_EXECUTOR.md` sections 4.3 and 7); the terrain price table is data, so a failing price is a data change |
| 17 | A scripted result is read as a learned one, or a replaced piece as a lasting gain | the label problem CLAUDE.md warns about, now at the executor level; and one game per cell is a point result | the piece table (`scripted` or `learned:<hash>`) printed with every result; rule 3.7.1 asks for counts and a reversible switch |
| 18 | A single courier saturates: one character hauling for hundreds of cells is busy the whole game, and the strategist's builds queue behind it | the simplified scheduler (`docs/SCRIPTED_EXECUTOR.md` section 5) charges the courier its walking time; if its busy share is near full, growth is capped by hauling, not by logistics | the courier's busy share in the first scripted games (ruling 1 of section 10.1 there); if it is high, the belt stage runs earlier |

### 9.2 Questions for the owner

Two kinds of entry follow.  The owner decisions of 2026-12-01 and 2026-12-02 are listed under "Decided".  The scripted-first direction
leaves open questions for the owners, each with a recommendation, in `docs/SCRIPTED_EXECUTOR.md` section 10: whether scripted deciders
count as virtual abstractions in the header, the cost of one placement in game time, whether a scripted repair may count as real, trains
before robots, cliffs in full games, whether a scripted long-distance `CONNECT` may be permanent.  Technical points that are not for the owners
are the project manager's rulings, listed after "Decided".  What remains besides is design work, listed under "Open design items for
wave 2" in section 8.  How and when each decision is carried out is **[designed]** and is written in the sections named.

**Open**

The six questions of `docs/SCRIPTED_EXECUTOR.md` section 10.

**Decided** (2026-12-01 and 2026-12-02)

1. **Global layout and routing: a learned `CONNECT` skill called by the strategist, and a learned
   site choice judged on LOGI-EVAL outcomes, not on agreement with the scripted planner.**
   Considered: (a) the scripted planner keeps layout; (b) learned `CONNECT` plus an anchor head;
   (c) one large spatial policy.  (b) is chosen as the end state; since 2026-12-02 the scripted planner and the scripted router are the starting
   executor, and rule 3.7.1 says when (b)'s learned pieces replace them.  What will show whether it works: level 11 and
   risk 3's failure causes; if `CONNECT` cannot reach the oracle's flow within 2x the oracle's
   placements, the decision comes back to the owner (c, for routing only).
2. **The game-hour cap stays at 20 hours.**  LOGI-EVAL also reports every result at the old 14 h
   mark, for comparability with `DESIGN.md` section 7.2 (section 7.2).  What 20 hours afford is
   in section 3.3 (**[derived]** and **[guess]**).  Considered: a higher cap, a lower launch rate.
3. **The character's inventory is realistic.**  How (**[designed]**): `inventory_bonus` goes in
   stage 1 (section 3.7); the character carries 80 slots and the stockpile becomes storage chests
   (section 2.3).
4. **Hand mining becomes real**, so that the agent knows what to do in the early game; low
   priority, real in the scripted executor at slice E6, step R5 (**[designed]**, section 3.7 and `docs/SCRIPTED_EXECUTOR.md`).  Considered: permanent
   bookkeeping.
5. **Clearing trees and rocks is not free**: the character mines them, with time, reach and yield
   (section 3.7); how (**[designed]**): a scripted `mine` job in the executor (slice E3, step R2); a learned `mine` step replaces it by rule 3.7.1.
   Considered: free clearing through stage 2.
6. **The character as courier in the early stages, with walking and reach enforced, is
   accepted**, as a human plays the early game (rung 2 of `DESIGN.md`; declared in every
   abstraction header).
7. **The pen action set is acceptable as the fallback for belt runs**, still only after the
   open-end planes have been tried (section 3.6).
8. **Biters are there from the start**, depending on the pollution level, with evolution and
   migrations (expansion), as in the game.  How (**[designed]**): every full game runs with
   `defence=True` and enemies on from stage 1; section 2.5 lists what stays virtual and when each
   thing becomes real.  Considered: biters only after belts work (the earlier recommendation).
9. **Builds run alongside the factory**: as the bot builds and decides, the factory keeps running
   and producing.  Option (ii) of section 3.3 (one builder, BUILD and CONNECT masked while it is
   busy); the scheduler is **[designed]** in outline and open in detail (section 8).  Considered:
   jobs that block the strategist, and overlapping builders.
10. **Free power until the agent is taught steam, and from then on real power with connected
    poles.**  Removal point (**[designed]**): level F1, which places pump, boiler, engines, pipes
    and poles (section 4.1 and the 3.7 row); macro poles are the scripted lattice A* first (a learned pole piece replaces it by rule 3.7.1); poles are learned earlier at level 5 under the free
    source.  Macro games already pay for real power and poles; only their water and steam are
    virtual, and those go at stage 2 per the table in section 2.2 (**[designed]**).
11. **The agent makes everything it places, belts and inserters included.**  It needs the
    production for green science anyway, and to use belts and inserters, assembling machines and
    poles in its builds it must make them, by hand craft or with an assembling machine; nothing
    is granted (sections 2.2 and 6).  Considered: requiring assembler production (a mall); the owner allows
    either hand crafting or an assembler.
12. **The camera rule of `CONNECT` is accepted** (2026-12-02): the scripted re-centring, in which
    the window follows the open end of the line, stays as a permanent rule; it moves the view and
    chooses no tile (section 3.7).  Considered: a learned "where to look" head, and no
    re-centring with one `CONNECT` call per window.
13. **The character can be killed and respawns, as in the game** (2026-12-02).  From which stage
    and how are **[designed]**: from stage 1 (wave 2), with the real inventory, in slice E (section 2.5).
    Considered: indestructible through stage 1 (the earlier recommendation), and a respawn that
    costs the inventory with no corpse.
14. **The small training arenas have no biters** (2026-12-02): they are for training the actual
    creation of the factory, getting better at placing builds and making assembly lines; every
    full game has biters (item 8).  The transfer risk this adds is risk 13 of section 9.1.
    Considered: biters in some arenas.
15. **Fuel is free in the training arenas until the fuel level is trained** (2026-12-02): the environment's fuelling of burner entities in
    the arenas stays until the level 6 gate (section 3.7).  The owner's text is about the arenas; in macro games fuel goes real through
    scripted refuelling at step R3 (**[designed]**), and `fuel` stays in `virtual_scope` until then.

16. **A realistic game first, through scripted solvers; learned skills replace scripted pieces one at a time** (2026-12-02, memo of Skytlz,
    accepted by Yunushan).  Everything learned stays the end goal.  How (**[designed]**): the scripted executor and its steps R0 to R6 in
    `docs/SCRIPTED_EXECUTOR.md`; the replacement rule in section 3.7.1 above.  Considered: learned placement first (the decision of
    2026-12-01), which is kept as the end state.  The first learning comes from small pieces in small ideal environments (section 4.1).
**Project manager's rulings** (2026-12-02; not owner decisions)

1. **The gate wording is a success rate over unassisted episodes**: `level.success_rate`, `k=None`, success at or above floor(ideal) - 1
   (`docs/LEDGER.md` row 60, `docs/MICRO_LEVELS.md` item 12).  The numbers 90 % for levels 3u, 4 and 5 and 80 % for 8 band A are the older
   **[designed]** numbers (`docs/MICRO_LEVELS.md`), unchanged; sections 4.2 and 8 use this wording.
2. **The arena-engine gaps may go ahead now** as a slice of their own (slice T of `docs/SCRIPTED_EXECUTOR.md`): for example the recipe
   interface that level 12a "insert into an assembler" needs.  Skill training itself is deferred behind the scripted executor (ledger,
   2026-12-02).
3. **The courier-saturation check and the duration table's place outside the fingerprint** are technical, with rulings in
   `docs/SCRIPTED_EXECUTOR.md` section 10.

## Sources

Every external claim in this document, with where it comes from.  Fetched on 2026-12-01 unless
noted.

| claim | source |
|---|---|
| Factorion: 15x15 grid, Rust simulator 21 k - 76 k factories/s, whole-grid denoising U-Net, rejection-sampling RL, hand-written generators for pretraining, results on belt/splitter/underground lessons, building from markers unsolved | https://github.com/beyarkay/factorion (README, fetched; may change) |
| Factoriax: JAX Factorio-style simulator, 1 B steps in about 8 min on an A100; PPO does not arrange machines into a working layout; curriculum reward from hand-designed achievements | https://arxiv.org/abs/2610.05569 (abstract page) |
| FLE 0.3.0 reports (lab-play 24 tasks, state tracking dominant error, misplacement cascades) | https://tsfm.ai/blog/factorio-learning-environment-agents-world-modeling (a blog dated 2026-08-08; secondary); the paper https://arxiv.org/abs/2503.09617 and the FLE results in `docs/RELATED_WORK.md` were not re-opened.  FLE (an LLM agent through a Python API) is evidence that layout, not tech knowledge, is where agents fail, and is not comparable to the RL setting here |
| FLE repository, version 0.3.0, REPL interface | https://github.com/JackHopkins/factorio-learning-environment (page content; no 2026 release notes visible) |
| Learned chip placement | https://arxiv.org/abs/2004.10746 (abstract of the preprint; the Nature version https://www.nature.com/articles/s41586-021-03544-w was not opened) |
| Assessment of RL for macro placement | https://arxiv.org/abs/2302.11014 (abstract; head-to-head numbers are not in the abstract and are not claimed) |
| Attention model for routing problems (TSP and vehicle routing; weak evidence for drawing belts) | https://arxiv.org/abs/1803.08475 |
| Hierarchical RL with a goal-conditioned lower level | https://arxiv.org/abs/1805.08296 (HIRO; the pattern, not copied) |
| Hindsight experience replay | https://arxiv.org/abs/1707.01495 |
| Goal-conditioned supervised learning | https://arxiv.org/abs/1912.06088 |
| Reverse curriculum from random walks back from a goal | https://arxiv.org/abs/1707.05300 |
| Starting every episode from a state of a single demonstration | https://arxiv.org/abs/1812.03381 (Salimans and Chen; the abstract page does not say how start points move back over training) |
| ACCEL, POET, PCGRL | https://arxiv.org/abs/2203.01302 , https://arxiv.org/abs/1901.01753 , https://arxiv.org/abs/2001.09212 |
| Learned continuous skill priors (related, not a stamp codebook) | https://arxiv.org/abs/2010.11944 |
| The decision of 2026-12-02 (scripted solvers first, learned skills replace them piece by piece) | the memo of Skytlz "logistics direction" (2026-12-02) and Yunushan's acceptance, as quoted in `docs/SCRIPTED_EXECUTOR.md` section 1; not a web source |
| Auxiliary tasks | https://arxiv.org/abs/1611.05397 |
| Inserter throughput table | https://wiki.factorio.com/Inserters |
| Belt throughput and underground distance | https://wiki.factorio.com/Belt_transport_system |
| Fluid system rework in 2.0.7 | https://wiki.factorio.com/Pipe |
| Roboport areas, repair by construction bots | https://wiki.factorio.com/Roboport |
| Factorio Lua API (`create_entity`, `entity-ghost`, `drop_target`, `belt_neighbours`, `fluidbox_neighbours`, `get_transport_line`, `can_place_entity`, `LuaLogisticNetwork`) | `tools/apidoc.py` run against the installed 2.1.25 `doc-html/runtime-api.json` |
| FLE, Factoriax, FactorioGym, Patterson et al., Reid et al. earlier entries | `docs/RELATED_WORK.md` (not re-opened here) |

## What I could not verify

* Game numbers come from the prototype Lua files and the dump JSON (`GameData`'s source), read
  as text and JSON; I did not run `MacroSpec` or start Factorio.  Rows marked *wiki* are not
  verified against 2.1.25.
* The belt, inserter, pipe-flow and robot behaviours are known only from prototypes and the
  wiki; nothing was run.  The 42 % assembler ceiling is arithmetic on prototype numbers and agrees
  with the wiki's throughput.
* The throughput estimate for longer micro episodes (3 000 episodes/s), the 0.5 s per placement
  and the 45 s per job are guesses or extrapolations of numbers in `docs/MICRO.md` and
  `DESIGN.md`.  The speeds of 27 000 - 100 000 ticks/s were measured on factories of at most 630
  machines.
* Checked by constructing MacroSpec (fingerprint 55897a13be6c, 61 items, 116 kinds): the
  vocabulary statements of section 6 are no longer a gap.
* The Nature chip-placement paper and the NeurIPS FLE paper were not opened; only abstracts and
  the repository README as listed.
* `docs/CALIBRATION.md`, which `docs/SIM.md` section 6 names, does not exist in the repo.
* No test was run for this document.  A static count of `def test_` in `tests/` gives 203
  functions in 11 files (`test_micro.py` 22, `test_real_macro.py` 37, `test_sim.py` 61), before
  and after, since only this file was changed.
* The mining-time formula (base time over the mining speed) is from https://wiki.factorio.com/Mining and was not checked in the game; whether `reach_resource_distance` applies to trees and rocks was not checked (the dump gives `big-rock` 20 stone).  The real-clearing costs of section 3.7 are derived from these.
* Added 2026-12-02: the replacement rule's numbers (200 jobs, 8 maps, 2 games, a Wilson bound, 0.02, 20 %) are round and **[designed]**, not derived from data.  Nothing was run for this rewording.  What the scripted executor contains is read from the files named in `docs/SCRIPTED_EXECUTOR.md` section 3 and slice E is read from unmerged branches; its section 11 lists what was not verified.
* The figures taken from `DESIGN.md` section 9 (3 of 14, 1 of 7, 2 of 48 games) were read from that file and not recomputed, and the sizes of the defence spec (69 items, 134 kinds, 61 technologies, 243 actions) are quoted from it; the combined spec `MacroSpec(logistics=..., defence=True)` does not exist yet.
