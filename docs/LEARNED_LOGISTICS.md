# Learned logistics: from virtual item movement to real inserters, belts, pipes and robots

Status: design, written 2026-12-01 on `Yunushans_Branch`.  No code exists for anything in this
document except where a section says "exists".  Every claim carries one of four labels:
**[measured]** (a number from a run or from the installed game's files, with its source),
**[derived]** (arithmetic on measured numbers, the inputs named), **[designed]** (a decision of
this document, not yet tested) or **[guess]** (a number or a belief with no measurement behind
it, which includes every estimate and extrapolation; each has a way to settle it in section 9).

Two decisions of the owner of this branch bind everything below (`docs/LEDGER.md`, 2026-12-01):

1. **Everything is learned.**  No scripted layout templates and no scripted belt router as the
   end state.  A scripted piece is allowed as a baseline or oracle to measure against, as a
   source of demonstrations, or as scaffolding for which this document says how and when it is
   removed (section 3.7).
2. **Fidelity before win rate.**  A game that is one to one with real Factorio and launches in
   50 % of the games is preferred to an abstracted game that launches in 95 %.  Nothing below
   trades realism for launch rate, and section 7 therefore measures something other than wins.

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
* **Recommendation.**  Goal-conditioned local skill policies on a grid window, acting with
  primitive absolute placements `(entity, x, y, direction)` as in the micro environment, plus a
  `remove` action and short scheduled `run` windows so that a skill can look at measured flow.  The
  strategist's action set keeps `BUILD(kind)`; a BUILD becomes a *job* handed to the skill, which
  places the machine and connects it to existing ports.  A second job type, `CONNECT(item)`,
  extends a belt, pipe or power line from a source port toward a starved region, because no
  local window can own global routing (section 3).  Discovered stamps come later as
  macro-actions; the pen action set for belts and pipes is the fallback after a cheaper remedy
  (game-read planes of unconnected ends) has been tried (section 3.6).
* **Curriculum.**  A ladder of fifteen numbered levels (the existing 1 to 3, the unshaped rerun
  3u, and new levels 4 to 15, among them fuel feed, mining onto a belt and CONNECT) plus two
  fluid levels F1 and F2: eighteen rows, ending in a belt-fed red science block (level 15).  Each
  has a scripted oracle and a random baseline.  Shaping is replaced by reverse curriculum from
  oracle prefixes, hindsight relabelling of the sink, demonstrations with a KL leash and
  auxiliary predictions (section 4).
* **A BUILD job costs game time that the strategist's 14-hour cap does not allow.**  About 45 s
  of game time per job against 2 s today, and learned policies place 1 400 - 3 500 machines
  (section 3.3).  The owner has decided
  that the cap is raised (the value is set from the first games with real logistics); whether
  jobs block the strategist or run beside it (recommended) is still open (section 9.2).
* **Decided by the owner on 2026-12-01** (`docs/LEDGER.md`, section 9.2): a learned `CONNECT` and
  a learned site choice own global layout; the game-hour cap is raised; the character's inventory
  is realistic (from stage 1 is a design choice, section 2.3); hand mining becomes real, later; clearing trees and rocks is not
  free; the character as courier is accepted; the pen is an acceptable fallback; biters are in
  scope (when they come in is open).
* **Wave 1.**  Seven slices; its end-to-end deliverable is a learned skill that builds a powered
  inserter-fed smelting cell, then a belt run, in the real engine from the game's own outcome,
  at least 90 % of the oracle's output for the cell and 80 % of the oracle's flow for the belt run
  (band A), without shaping terms (round-number gates, section 8),
  and the level-4 checkpoint building one BUILD kind inside a real macro game under an opt-in
  `MacroSpec(logistics="inserters")`.
* **Honest risk.**  The biggest unknown is whether absolute placement can learn a belt run of
  10 - 40 tiles from sparse reward.  Level 3, four placements, was not learned without shaping
  in a run of 250 k episodes; that run was too short to call it a failure, and a longer control
  comes first (section 4.2, section 9 risk 1).  Factorion states that building from markers alone
  is still open (section 3.5).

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

### 2.2 The stages

| | stage 0 (today) | stage 1: inserters and chests | stage 2: belts, splitters, undergrounds, pipes | stage 3: logistic and construction robots |
|---|---|---|---|---|
| opt-in name | default spec | `MacroSpec(logistics="inserters")` | `logistics="belts"` | `logistics="robots"` |
| real movement | none | machine <-> adjacent chest, machine -> machine by inserter or direct insertion (inserter reach 1 tile, long-handed 2) | everything between machines of one factory, solid and fluid; water to boilers, steam to engines; ore from drills | movement between provider, storage and requester chests; building ghosts; repairs |
| removed from the abstraction list | - | daemon transfers inside a cell; the free hand-over of drill output; the pole lattice as the only wiring; "exhausted drills move free" | daemon transfers between cells; offshore-pump water credit; steam hand-over; the stockpile as a hub | the character as the only courier and builder; instant repairs and ammunition |
| still abstracted | everything | movement between cells (daemon, now between depot chests and the stockpile, rate-limited by walking); BUILD and hand craft from the character's real 80-slot inventory and a main store of chests | the character's hands (mining, hand crafting, taking from depots, placing outside robot range) | clearing of trees and rocks; hand mining as bookkeeping |
| strategist changes | - | extra items in BUILD cost, new vocabulary, measured-flow features, `REMOVE`, `CONNECT` | space features, builder-busy feature (if option (ii)) | robot kinds, roboport coverage features |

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
assemblers are fed by inserters from chests or from each other.  What the skill must discover:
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

### 2.5 Stage 3: robots, and the defence mode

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
| the character is indestructible (in every mode, `macro.lua` line 194) and is the stockpile | stage 2 (stockpile), stage 3 (character) | the character is an ordinary entity that can die and respawn, items in the corpse; the stockpile is only depots and mall chests, destroyed with their content (the executor already loses a destroyed chest's items) |
| ammunition reaches every turret at once | stage 2 | turrets are fed by inserters from a belt or chest; in stage 3 by logistic robots, which fill a turret only through requester or buffer chests (`logistic-system`; a rule not verified against the installed game, section 4.1) |
| repairs reach every damaged building at once at 120 hp/s | stage 3 | construction robots repair with repair packs in the roboport (wiki: they "automatically repair all damaged structures" in range); until then the character repairs in reach at a rate that must be measured (`docs/EXECUTOR.md` 11.6: the manual rate was never measured) |
| turrets never move and are placed by the scripted battery planner | stage 2 | turret placement is a learned skill like any other; the battery planner becomes an oracle |
| the pole network is healed from the stockpile | stage 1 | poles are learned placements; a destroyed pole is a hole that a repair job must fix |

If biters come in only after belts work (open question 4 of section 9.2), stages 1 and 2 are run first without enemies, because the launch rate there is the clean
comparison, and then with `defence`.  The owner has decided that biters are in scope; whether
they come in from stage 1 or only after belts work is open (section 9.2), and the recommendation
is after belts work.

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
 SITE CHOICE (scaffold, then learned)   anchor of the window: where on the map
      v
 SKILL (new, learned)   goal-conditioned policy on a local window, primitive placements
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
with the planner only as scaffolding (section 3.7): inside a window the skill places poles
itself, and a power line to a far region is a `CONNECT(power)`.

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
   poles) are in stock for a minimum job (scaffold: the minimum bill of materials is taken from
   the oracle's layouts, section 3.7), a site exists, and every ingredient of the kind has a
   port, or a `CONNECT` could create one.
2. The executor (`macro.lua`, a new module `macro_skill.lua`) asks the site choice for an anchor,
   freezes the game, and encodes the window.  Python runs the loop `job_obs -> policy -> job_step`
   over RCON, the same wire format as the micro environment, until `done` or a budget ends it.
3. Game time passes: the walking to the anchor (charged to the anchor only; the skill's own
   reach inside a 32-tile window is a gap, section 3.8), a cost per placement
   (**[guess]**: 0.5 s; the game itself imposes none beyond reach and walking), and the run
   windows.
4. The result goes to the strategist as the next observation and into a job log (kind, anchor
   distance, placements, items spent, ticks, measured flow after the first full window, status
   of every machine).  The log is the data from which the simulator's skill model is fitted.

**Game time.**  Today a BUILD takes 120 ticks, 2 s (`docs/MACRO_SPEC.md` section 2).  A job of 30
placements at 0.5 s plus three 600-tick runs is 15 s + 30 s = about 45 s, plus walking: **[guess]**
22 times today's.  Against the numbers of `DESIGN.md`: a scripted game has 500 - 700 machines
(about 6 - 9 game hours of building at 45 s each), a learned policy 1 400 - 3 500 (18 - 44 hours),
and real games ran 5 000 - 9 000 decisions with up to 3 500 machines under a cap of 14 game
hours (section 7.2).  So with jobs of this size a cap of 14 hours binds.  The owner has decided that the cap is raised, so the 6 - 9 h and 18 - 44 h figures are read as the game time that the building alone takes at 45 s a job, not as a verdict against any cap: the first fits in 14 hours, the second does not, and how far the cap rises is for the first games to show (**[guess]**).  The building rate itself is the real game's bottleneck too.  With the real inventory (section 2.3) every job also needs a trip to a store and walking with at most 80 stacks, and on wooded maps real clearing (section 3.7) adds about 1.1 s per tree (**[derived]**), so 45 s per job is a lower bound (**[guess]**) until slice E logs real jobs.  The wall-clock cost per job is small (0.06 ms per RCON call, a 600-tick run 6 - 22 ms at the 27 000 - 100 000 ticks/s that
`DESIGN.md` section 7.4 measured), but those speeds were measured on factories of at most 630
machines and will fall as belts and inserters multiply.

Options, with their consequences:

| option | what it means | MDP | simulator | cap |
|---|---|---|---|---|
| (i) jobs block the strategist | the strategist decides again after the job; the factory runs meanwhile | BUILD has a variable duration known after the job: a semi-MDP, which PPO here already is | the duration is drawn from the outcome table | 14 h binds; either fewer, cheaper jobs or a higher cap |
| (ii) jobs run beside the strategist | one builder (the character); while it is busy BUILD and CONNECT are masked, other actions go on | a "builder busy until t" feature in the observation; BUILD is masked while busy | a per-env busy timer and a queue, still vectorised | the cap binds on the number of jobs the builder can do, which is the honest limit |
| (iii) jobs overlap | several builders | needs several characters or construction robots | n builders | meaningful from stage 3, where robots build in parallel |

Measurement runs while the job's last window is still being watched in option (ii), so the
factory is not paused to measure.  Recommended **[designed]**: (ii) for stages 1 and 2, because
it is the real constraint (a player cannot build two things at once) and keeps the strategist
deciding; (iii) arrives by itself with construction robots; the 14-hour cap is raised (owner
decision; the value is not chosen and is set from the first games with real logistics, and LOGI-EVAL
reports results at the old 14 h mark as well so that the stages stay comparable).  Whether jobs
block or run beside the strategist is still an open question for the owner (section 9.2).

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

**A with I now, with open-end planes; III as a layer once there is a corpus; II as a fallback
after the open-end remedy.**  Reasons, in order of weight:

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

Decided by the owner on 2026-12-01 (`docs/LEDGER.md`): global layout and routing belong to a learned `CONNECT` skill called by the strategist, and site choice is learned and judged on LOGI-EVAL outcomes, not on agreement with the scripted planner; the pen is acceptable as a fallback, after the open-end planes have been tried.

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

### 3.7 Scaffolding: what is scripted, why, and when it goes

A scaffold either has a removal condition or is an open question of section 9.2 with a
recommendation (the re-centring rule).  The condition for anything the planner or an oracle does is judged on the
outcomes of LOGI-EVAL (section 7.2), never on agreement with the scripted piece: a learned piece
trained to imitate the planner would lock in its layout template.

| scripted piece | role | removed when |
|---|---|---|
| the lattice planner's site choice (`macro_plan.lua`) | gives the anchor of a job | (owner decision: site choice is learned) a learned anchor head (a coarse-grid policy over buildable cells, trained on the mid-scale environment of wave 3) has equal or better LOGI-EVAL outcomes (real share, `eta`, idle machines, entities per pack, hours to milestones) on the same maps; the planner's anchors are the baseline to beat, not the target to copy |
| port selection (which source port or starved machine a job takes) | picks the nearest port with measured flow | the port-and-target selection head of wave 3 chooses, judged by outcomes as above |
| the window re-centring rule of `CONNECT` (the window follows the open end) | a camera rule: it moves the view and decides no placement | **open question of section 9.2**: recommended permanent; a learned "where to look" is not planned |
| the oracles (BFS belt router, furnace column, battery planner) | baselines and demonstration sources | never removed from the repo, never used as the policy; demonstrations are labelled in every result that uses them |
| the daemon in the scopes not yet replaced | remaining virtual movement | by stage, section 2.2; the `virtual_scope` flag says which classes still use it and is printed with every result |
| the oracle skill stub in the job protocol | lets the macro plumbing be tested before a checkpoint exists | the checkpoint passes the wave 1 gate; the acceptance run uses the learned one |
| pole placement by A* over the lattice | power for the base and trunk lines | poles inside a window are learned from level 5; trunk power is `CONNECT(power)`; the A* stays an oracle |
| the free `electric-energy-interface` in arenas | power for micro levels | level F1 gate: real power from a learned offshore pump, boiler and engine chain |
| the environment fuelling burner entities in arenas | levels 1 - 3 and the macro furnaces | level 6 (fuel feed) gate; until then fuel stays in `virtual_scope` |
| the minimum bill of materials in the BUILD mask, taken from the oracle's layouts | tells the mask a job may start | after wave 2 it becomes a percentile of items spent by successful learned jobs in the job log |
| the enlarged character inventory (`inventory_bonus` 20 000 stacks, `macro.lua` line 52) | the stockpile | **stage 1** (**[designed]**; the owner decided only that the inventory is realistic): the inventory is the game's 80 slots from the first stage 1 run, and the stockpile becomes storage chests that the character walks to (section 2.3) |
| `MINE` as bookkeeping on real entities | hand mining | owner decision: hand mining becomes real, at low priority; removed in wave 3 or later (**[designed]**), after the stage 2 skills exist, by a learned mining skill (walk to a patch, mine by hand, return); the dump gives `mining_speed` 0.5 and `reach_resource_distance` 2.7 (**[measured]**), so that the agent knows what to do in the early game |
| free clearing of trees and rocks at the moment of a build | site preparation | owner decision: clearing is not free.  Removed in wave 2, when the skill's action set gets a `mine` step and clears what blocks its footprint; until then the free clearing is counted per job in the job log.  What real clearing costs: the character mines the object by hand within 2.7 tiles (`reach_resource_distance`, **[measured]**; that it applies to trees and rocks is **unverified**); time is the base mining time over the mining speed 0.5 (formula from https://wiki.factorio.com/Mining, not checked in the game), **[derived]**: 0.55 / 0.5 = 1.1 s for `tree-01` and `tree-02` (4 wood each), 4 s for `big-rock` (base time 2, 20 stone), 6 s for `huge-rock` (base time 3, 24 - 50 stone and 24 - 50 coal), 4 s for `big-sand-rock` (19 - 25 stone); the yield goes into the 80-slot inventory (wood stacks to 100, stone to 50) and can fill it.  On wooded maps this adds to the time of BUILD and CONNECT sites (**[guess]**: the number of objects per site is not measured).  In stage 3 deconstruction becomes a robot task |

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
* *The factory is frozen while a skill places.*  The game is paused during placements and the
  job's time is charged afterwards, so what happens to the factory during the job is only seen
  in the run windows.  In option (ii) of section 3.3 the factory runs on; the micro env keeps
  the pause.  Deferred.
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
| F1 | pipe run from an offshore pump to a boiler and on to engines; pipe, pipe-to-ground; window 24 | electric energy delivered (kW) to a powered consumer | BFS pipe path (ORACLE ONLY) | to measure | 9 |
| F2 | a refinery or chemical plant with two products and blocking outputs | product flow, no product backing up for 5 minutes | scripted | to measure | F1 |

Level 15 is the top rung asked for.  A powered block fed by belts is not yet a factory: the power
plant (F1), a smelter column (14), mining with belts (7) and `CONNECT` (11) are parts that wave 2
must join under one anchor.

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
be revised after the first runs, not derived from data): 90 % of episodes with the complete chain
for levels 3u and 4, because the shaped level 3 reached 99.5 % and levels 1 and 2 reached 98.6 -
100 %, so 90 % leaves room for an unshaped first run while still being a clear success; 90 % of
the oracle's stored plates for level 5, for the same reason; 80 % of the oracle's flow for level
8 band A, a figure with no data behind it at all (no belt has ever been placed by a learned
policy here).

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
| time | a job takes the character's walking time (distance / 9 tiles/s) plus the job's placements and runs, with a builder busy timer under option (ii) of section 3.3; a product reaches its consumer after distance / 1.875 tiles/s on a belt; the real inventory adds a carry capacity (80 slots) and trips per job to a store, and real clearing adds mining time per tree or rock on wooded sites, both **[guess]** until fitted | prototypes; job log |
| efficiency and failure | each job draws `eta` in `[0, 1]` and a success flag from the empirical distribution of its kind and bucket; failure leaves a machine counted but idle | job log |
| idle machines by cause | follows from the above: a machine whose ports are capped or unconnected shows as starved or blocked | flow model |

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
| launch rate | launches / games, beside all of the above and never alone | trace |
| abstraction header | `logistics`, `virtual_scope`, defence on or off, enemies on or off, and the skill checkpoint's hash | run settings |

### 7.2 The fixed evaluation ("LOGI-EVAL")

Every stage and every skill update runs through the same set, so that numbers are comparable
across stages:

1. **Micro ladder.**  Each level, 1 024 fresh arenas from fixed seeds, the policy sampled (not
   arg-max, as in `docs/PPO.md` section 6), reporting oracle, random, policy and the share of
   episodes with every chain; two training seeds minimum, and the number of episodes to 50, 90
   and 99 % as in `docs/MICRO.md` section 9.
2. **Real games.**  The eight maps of `DESIGN.md` section 7.2 (seeds 100 - 800), enemies off,
   at most 9 000 decisions; the game-hour cap is raised from 14 (owner decision: the value is set from the first games with real logistics) and every result is also reported at the old 14 h mark, so that the stages stay comparable (section 9.2; then
   the same with `defence` and enemies on, reported separately), for (a) the scripted strategist
   with oracle skills, (b) the same with the learned skills, (c) the strategist policy trained in
   the simulator with the skill overlay.  Each cell is one game per map; the table says so and
   gives no rate from eight games.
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
   this PC; it has to be regenerated).

## 8. Wave 1: the first thing that is real and learned end to end

**Deliverable of the wave** (**[designed]** gates, round numbers to be revised after the first
runs; basis in section 4.2; none is measured yet):

1. In the real engine, from the game's outcome alone, with no shaping term and two training seeds
   each, with oracle and random numbers beside them: levels 3u and 4 at least 90 % of episodes
   with the complete chain; level 5 (powered cell) at least 90 % of the oracle's stored plates;
   level 8 band A (belt run of 3 to 6 tiles) at least 80 % of the oracle's flow.
2. The **level 4** checkpoint (chest -> inserter -> furnace -> inserter -> chest, powered)
   builds the smelting cell of one BUILD kind (`stone-furnace:iron-plate`) inside a real macro
   game under `MacroSpec(logistics="inserters")` on eight maps.  The anchor is the planner's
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

*Goal.*  `MacroSpec(logistics=None | "inserters")` as an opt-in variant, with `RawObs` fields for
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
`PEACEFUL_FINGERPRINT` unchanged; pure tests run, counts before and after reported.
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
packs, silo parts, ammunition, repairs), which the metric of section 7.1 needs; and the real inventory of section 2.3 (under `logistics="inserters"` `macro.lua` sets no `inventory_bonus`, the stockpile is held in storage chests that the character walks to, and the trips are charged).  *Why.*  It is
the hand-off of section 3.3 and the source of the data for the simulator's skill model.
*Files owned.*  `mod/factorio_rl_bridge/scripts/macro_skill.lua` (new), `macro.lua`,
`macro_logistics.lua`, `macro_plan.lua`, `factorio_rl/skills/` (new), `factorio_rl/envs/real_backend.py`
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
MDP.  *Why.*  Without it nothing later can be compared, and without a baseline "more real" has no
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
| E | `macro_skill.lua`, `macro.lua`, `macro_logistics.lua`, `macro_plan.lua`, `factorio_rl/skills/`, `real_backend.py` (all but F's parts), `tests/test_skill_job.py`, `docs/EXECUTOR.md` | after F; its plane-equality test after A's `planes.lua` |
| G | `scripts/logi_eval.py`, `scripts/audit_trace.py`, `factorio_rl/trace.py`, `tests/test_trace.py` | any time; the stage 0 row needs E's counters for a full virtual-share figure, and says so until then |

---

**Wave 2** (belts, pipes, space, CONNECT; **[designed]**).  Level 6 (fuel feed, the last skill of stage 1; its gate, 90 % of the oracle's score, a round number like the others, takes the daemon's fuel out of `virtual_scope`) is the first thing trained in wave 2 and is not a wave 1 gate; levels 7 - 15 and F1 - F2 are learned and
measured against their oracles, with the open-end planes in use from level 8 and the pen action
set tried on level 8 band B only if the trigger of section 3.6 fires; `CONNECT(item)` in the
variant spec, the job protocol extended to belts and to `CONNECT` with a re-centring window, with
`eta` and idle-by-cause features, the builder-busy feature if option (ii) of section 3.3 is chosen and the depot logic of
stage 2 (the daemon loses its depot hauling and its water and steam rules); the planner's block
packing replaced by area reservation; real clearing of trees and rocks (a `mine` step in the skill's action set, so the skill clears what blocks its footprint and the time is charged; **[designed]**); the game-hour cap raised to a value set from the first games with real logistics, results also reported at the 14 h mark; the simulator overlay of section 5 fitted from the job logs
of wave 1 and tested against the real-game comparison of section 5.3; the first strategist trained
under `logistics="inserters"` and then `"belts"` in the simulator with the overlay, evaluated by
LOGI-EVAL and then fine-tuned in real games; the learned anchor head on a mid-scale environment
(64x64 windows with several patches, water and obstacles imported from real map dumps) trained
against the planner's anchors as the baseline to beat.

**Wave 3** (robots, stamps, defence; **[designed]**).  The robot track R1 - R3 and the
`logistics="robots"` variant: roboports and chests as learned placements, ghost mode for the
existing skills, repair by construction robots in the defence variant, ammunition by inserters (robots fill
a turret only through requester or buffer chests, which need `logistic-system`; the first slice of the
robot track checks this rule in the game, since it is not in the installed files); a port-and-target
selection head (which source port and which starved machine a job takes: a policy over candidates
read from the game, judged by LOGI-EVAL outcomes) that replaces the nearest-port rule; discovered stamps mined from the job logs of waves 1 - 2 and
offered to the skill as macro-actions, compared with entity-by-entity placement on the same
levels; removal of every scaffold in section 3.7 whose replacement has met its criterion, with
the owner's decision where it has not; the strategist retrained for the full variant and
LOGI-EVAL published for all stages side by side.  Hand mining becomes a learned skill in this wave or later (**[designed]**; owner decision, low priority: walk to a patch, mine, return; the character mines at speed 0.5 with `reach_resource_distance` 2.7, **[measured]** in the dump), and its `MINE` bookkeeping is removed then.  Megabase, trains and Space Age stay on the list
of `DESIGN.md` section 10.

### Open design items for wave 2

Recorded for the wave 2 brief, not decided:

1. `CONNECT(item)` has no RawObs feature for `MacroCodec` to compute its mask from, nor has the
   BUILD clause "or a CONNECT could create one": both backends must report, per kind, the starved
   machines (from `status`) and whether a source port with measured flow exists for each missing
   item, and the codec derives the masks from those fields.
2. Area reservation does not yet say the area size per kind, or whether corridors are kept free for
   `CONNECT` lines between districts.
3. The target planes of 3.2 are untested for targets beyond one re-centred window, and the budget
   and game-time accounting of a `CONNECT` that spans several windows is undefined.
4. The re-centring rule is scripted (3.7) and is an open question for the owner (9.2).
5. The port-and-target selection head is planned only in wave 3; until then the nearest-port rule
   is the scaffold.

## 9. Risks and open questions, ranked

### 9.1 Risks

| # | risk | why it matters | what evidence would settle it |
|---|---|---|---|
| 1 | Absolute placement cannot learn runs of 10 - 40 belts or pipes from sparse reward, and the techniques of 4.2 plus open-end planes do not rescue it | the whole of stage 2 rests on it; Factorion lists building from markers alone as open and Factoriax's flat PPO never arranges machines; level 3 was not learned in a 250 k-episode unshaped run, which ended before the shaped run's chain caught on (450 k - 540 k) | the long unshaped control on level 3; level 3u and level 8 curves with and without each technique, two seeds, bands A and B; the pen on the same level |
| 2 | A BUILD job costs about 45 s of game time (**[guess]**, 22 times today's 2 s) and the learned policy places 1 400 - 3 500 machines, so a 14-hour cap would bind before the factory is built (the owner has decided that the cap is raised; the value is not chosen) | fidelity-first may make the real game's rate of construction the bottleneck, which is true to Factorio and breaks the present reward and cap | slice E's job log: placements and game time per job; whether jobs need three run windows; the three options of 3.3 on the strategist's curve |
| 3 | The learned `CONNECT` and site choice (decided, section 9.2) may not manage global layout: local skills cannot route between districts and the planner reserves no room | with BUILD masked unless ports are in reach, growth stops once local sources are used up | level 11 (`CONNECT`); the job log's failures by cause (local, no room, no source); free-room and distance features against failure |
| 4 | Skills trained in clean arenas fail on real map windows (water, trees, ore, power, other entities) | arenas are 12x12 and isolated; the macro map is none of that | the oracle stub and the learned skill on real windows (slice E): share of jobs that end connected against the arena score of the same checkpoint; arenas fed with windows cut from real map dumps |
| 5 | The strategist, already unstable across seeds (`DESIGN.md` section 7.5), gets worse when BUILD is stochastic, slow and expensive, and each skill update invalidates it | a 95 % simulated launch rate may fall to nothing, and the owner has accepted a low launch rate but not no learning | strategist runs with the overlay on at least three seeds; one skill version per run; compare the spread to the default MDP's seeds 1 and 2 |
| 6 | Oil and fluids: blocking products and the 2.0.7 flow rules may make the late game unreachable | 530 k crude oil is part of every launch (`DESIGN.md` section 1) | levels F1 - F2; the oracle's success on them; if the oracle cannot do it, the owner decides whether a stage 2 launch needs oil under the daemon |
| 7 | Results are read as wins while hand mining, the clearing (until it becomes real in stage 2) and the daemon's depot hauling are still abstract in stages 1 and 2 | the label problem CLAUDE.md warns about | the abstraction header in every table; the audit of section 7.2 |
| 8 | Several numbers are guesses: 0.5 s per placement, belts per machine, 3 000 episodes/s, the gates | game hours and the economy depend on them | sweeps in the simulator; slice A's throughput table; revise the gates after the first runs |
| 9 | A skill exploits a quirk (items through a chest chain, unlimited power from the interface) | the free power source is a scaffold | the audit; a finite arena power supply; oracles compared |
| 10 | Real-game speed falls with belts and inserters, measured only to 630 machines | wall-clock for calibration and fine-tuning | ticks/s in slice A's 30-entity arenas and in the first macro games with jobs |
| 11 | When biters come in (decided: they are in scope): from stage 1, or after belts work | with the character as courier, a stage 1 base under attack mixes two unsolved problems, and the launch-rate comparison is cleanest without enemies | the open question of section 9.2, recommended after belts work; stage 1 without enemies first costs nothing |
| 12 | The real inventory and real clearing make stage 1 and stage 2 slower than the estimates of 3.3 | trips with at most 80 stacks, mining of trees and rocks and the raised cap interact; a base may grow slower than any strategist trained on a 45 s job expects (**[guess]**) | slice E's job log: trips, stacks per trip, clearing time per site; the overlay fields of 5.1 fitted from it |

### 9.2 Questions for the owner

Five questions are still open, each with options and a recommendation, and then the questions the
owner has decided (2026-12-01, recorded in `docs/LEDGER.md`), with the options that were considered
kept short as the record.  The decided answers are carried through sections 3.3, 3.6, 3.7, 5.1, 7.2
and 8 and through risks 2, 3, 7, 11 and 12.

**Open**

1. **Do builds run while the factory and the strategist keep running, or block?**  Options: (i)
   jobs block the strategist; (ii) jobs run beside the strategist with one builder, BUILD and
   CONNECT masked while it is busy; (iii) overlapping jobs, which means more builders and so
   robots; and independently whether placements cost game time at all (recommended: yes).
   **Recommended: (ii)**, revisited once slice E logs real job times, because it is the real
   constraint and keeps the strategist deciding.  The cost to accept: a lower launch rate per game
   hour than today's under any option.
2. **Free power in the training arenas until the fluid levels, and environment fuelling until
   level 6?**  The free `electric-energy-interface` and the environment fuelling of burner
   entities are scaffolds.  **Recommended: yes**, with the free power replaced at level F1 (a
   learned offshore pump, boiler and engine chain), the fuelling replaced at level 6, a finite
   arena supply and the audit of risk 9.
3. **The scripted re-centring rule of `CONNECT`** (the window follows the open end).  Options:
   permanent as a camera rule that decides no placement, or a learned "where to look".
   **Recommended: permanent**; it moves the view and chooses no tile.
4. **When do biters come in?**  They are in scope (decided).  Options: from stage 1, or after
   belts work.  **Recommended: after belts work**, with stage 1 and the first stage 2 levels run
   without enemies first, because the launch-rate comparison is cleanest there and a base under
   attack with the character as courier mixes two unsolved problems.
5. **Should the strategist be required to build the production of belts and inserters (a
   mall)** rather than hand-craft them in bulk?  The default vocabulary already holds the
   inserter, belt, pipe, chests and small pole, and assembler kinds already exist on
   assembling-machine-1 and -2 for the inserter, belt, pipe, both chests and the small and medium
   pole; the variants add the underground belt, splitter, pipe-to-ground, long-handed, burner and
   fast inserter and later the robot items.  **Recommended: yes from stage 2**, because hand
   crafting thousands of belts is its own abstraction (the hand queue is real, one craft at a
   time); in stage 1 hand crafting stays.

**Decided** (2026-12-01)

1. **Global layout and routing: a learned `CONNECT` skill called by the strategist, and a learned
   site choice judged on LOGI-EVAL outcomes, not on agreement with the scripted planner.**
   Considered: (a) the scripted planner keeps layout (violates decision 1 at the layout level);
   (b) learned `CONNECT` plus an anchor head, with the planner as the baseline; (c) one large
   spatial policy.  (b) is chosen.  What will show whether it works: level 11 and risk 3's failure
   causes; if `CONNECT` cannot reach the oracle's flow within 2x the oracle's placements, the
   decision comes back to the owner (c, for routing only).
2. **The game-hour cap is raised from 14 hours** because real logistics make the game harder.
   The new value is not chosen: it is set from the first games with real logistics, and LOGI-EVAL
   reports results at the old 14 h mark as well so that the stages stay comparable (section 7.2).
   Considered: keeping 14 h with a lower launch rate.
3. **The character's inventory is realistic.**  How (**[designed]**): `inventory_bonus` goes in stage 1 (section 3.7);
   the character carries 80 slots and the stockpile becomes storage chests (section 2.3).
4. **Hand mining becomes real**, so that the agent knows what to do in the early game; low
   priority, removed in wave 3 or later (**[designed]**, section 3.7).  Considered: permanent bookkeeping.
5. **Clearing trees and rocks is not free**: the character mines them, with time, reach and yield
   (section 3.7); how (**[designed]**): the skill's action set gets a `mine` step in wave 2.  Considered: free clearing
   through stage 2.
6. **The character as courier in the early stages, with walking and reach enforced, is accepted**,
   as a human plays the early game (rung 2 of `DESIGN.md`; declared in every abstraction header).
7. **The pen action set is acceptable as the fallback for belt runs**, still only after the
   open-end planes have been tried (section 3.6).
8. **Biters are in scope.**  When they come in is open question 4 above.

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
