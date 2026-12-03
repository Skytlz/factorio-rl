# The curriculum levels (wave 1, slice B)

`factorio_rl/envs/micro_levels.py` defines the ladder of `docs/LEARNED_LOGISTICS.md` section 4 as registered levels on the arena engine of
`docs/MICRO.md` Part II.  Each level is a `TaskSpec` (vocabulary, inventory, placement steps, scheduled runs, reward from the game's own
counters) and a seeded procedural generator that returns an `EpisodeBatch` (ore, scenery, water, goal planes, the ideal of the measure).
Importing the module registers the names below; `make_level(name, **kw)` builds one and `ArenaVecEnv` takes it directly.

```python
import factorio_rl.envs.micro_levels                                  # registers the levels
from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv, make_level
env = ArenaVecEnv(make_level("level-8a"), ArenaConfig(instance_ids=(30, 31, 32, 33)))
```

## 1. The ladder as code

| name | task | status | ideal (where it comes from) |
|---|---|---|---|
| `level-3u` | level 3 again, no shaping term | complete | 14 plates: `expected_plates(3600, via_inserter=True)` |
| `level-4` | inserter geometry in a powered arena | complete | 3600 / 192 = 18.75 plates (smelting ticks from the data dump) |
| `level-5` | powered cell: drill, furnace, inserter, chest, poles | complete | 3600 / max(192, 120) = 18.75 plates (smelting and mining ticks from the dump) |
| `level-6` | fuel feed, inserters only; fuel is no longer free | default: **partial, not gate-ready**, plates smelted only; `measure='share'` (opt-in, slice T): **gate-ready**, the share of the window (section 3.4) | 6000 / 192 = 31.25 plates (default); 1.0 (share) |
| `level-7` | mining onto a belt | complete | 3600 / 120 = 30 ore per minute (the drill's rate from the dump) |
| `level-8a`, `level-8b` | belt run, band A (3 - 6 tiles) and band B (7 - 10) | complete | 47.4 items per minute (0.790 items/s, a burner inserter, MICRO.md 13.1; 51.42 before the rig ruling of section 6 item 18) |
| `level-9` | belt run over a barrier of water with an underground hop, bends, walls | complete | 47.4 items per minute |
| `level-12a` | insert into an assembler: chest, inserter, assembling machine making gears, inserter, chest (slice T) | complete, gate-ready (section 3.8) | 25.71 gears per 3600 ticks (dump and the measured inserter rate) |
| `level-10` ... `level-15` except 12a, `level-F1`, `level-F2` | | **stubs**: `make_level` raises `NotImplementedError` with the reason (section 5) | |

The ladder's gates ("90 % of episodes with the complete chain", "80 % of the oracle's flow") are **success rates over episodes**, computed
with `level.success(value)` / `level.success_rate(values)` on episodes played with `k=None` (section 2, "Success and gates"): wave 1 gates are
90 % for 3u, 4 and 5 and 80 % for 8 band A.  They are judged on the oracle and the learner (slices C, D).  What this slice defines is the
number to be judged: the reward of a level is the measure divided by the arena's ideal, so **reward / `scale` is the fraction of the ideal**,
and `scale` is 1.0 everywhere except level 3u.  Because values are whole items, a perfect layout reads 0.96 of the ideal at level 4: do not
gate on `reward >= 0.9 * ideal` per episode.

## 2. Common design

**Reward.**  The game's own outcome in the reward window, `RewardSpec(source, item, scale=1.0)`: plates stored in the agent's chests
(`stored`: levels 3u, 4, 5), plates smelted by furnaces (`smelted`: level 6), items per minute that reached the sink chest (`flow`:
levels 7, 8, 9).  `reward = scale * value / ideal`.  There is no shaping term: `cost_weight` is 0 and `cost` is empty.  The ideal is in the unit of the reward source: `flow` levels (7, 8, 9) give
items per MINUTE and their ideals do not depend on the window (`final_ticks`); `stored` and `smelted` levels (3u, 4, 5, 6) give items per
WINDOW and their ideals scale with it.  Anything that is
added later must be labelled "shaped" and be off by default (docs/LEARNED_LOGISTICS.md 4.2).  The `ideal` is stored per arena in
`EpisodeBatch.ideal`; it is the same in every arena of a level, because the generators vary geometry and not speeds.

**Scheduled runs and the window.**  Game time passes only in the runs and in the window.  Every level has a warm-up run after the
last placement step (300 ticks for the chain levels, 600 for the belt levels, 3000 for level 6) so that the layout is in steady state
when the window opens, and one observation run about two thirds into the episode (levels 5 to 9; not at level 3u, which uses `ghost_revive`, and not at level 4, whose layout is fully visible in the geometry planes) that
refreshes the status, fill and content planes.  The reward counts only the final window (3600 ticks, 6000 for level 6).  A run scheduled at the
last step happens even if every arena said `done` earlier (MICRO.md 12.10).

**Power and fuel.**  Free power until steam is taught (LEDGER, "free power in the training arenas"): an `electric-energy-interface`
with `role="source"` (100 MW) and small poles, as scenery.  Levels 4, 6, 7 use a pole lattice that covers the whole arena; level 5 puts the
source on the arena edge and the agent carries the power with poles; levels 8 and 9 have **no electric network at all**: their two scenery inserters are burner inserters on free fuel (the ruling of section 6 item 18; docs/MICRO.md 13.6).  Fuel for burner machines is free (`free_fuel=True`: 5 coal in every burner entity, sized for the episode by `TaskSpec.fuel_entities`) in every level but 6.  Level 6 sets
`free_fuel=False`; the furnace's pre-load is a layout item.

**Vocabularies and action layouts.**  `STAGE1` (inserter, stone furnace, wooden chest, electric mining drill, small pole) for levels 4, 5
and 6 (the action layout is identical, unused entities have inventory 0); `BELTS` (belt, underground belt, splitter) for levels 8, 9 and,
as the first three entries, 7 (the belt channels have the same indices in 7, 8 and 9).  Level 3u keeps the old level's vocabulary
(burner drill, furnace, burner inserter, wooden chest) and its action layout (without `remove`).

**Scenery that is not in a vocabulary.**  Sources and obstacles are `iron-chest` (the agent's chests are `wooden-chest`, so the
`occ:wooden-chest` plane shows only what the agent built); poles, the free source, inserters of the sink side and the boiler are listed in
`TaskSpec.layout_entities` (the burner inserters of levels 8 and 9 in `fuel_entities`), which sets the arena gap (a small pole reaches 7.5 tiles: gap 9 for levels 4 to 7; 6 for levels 8 and 9 now that no pole stands there, set by the underground belt's reach; 3u as before).  Every scenery entity shows in
the `fixed` plane (`a_register` writes it for every non-agent entity and never for an agent one); scenery whose type is in the vocabulary (the pole lattice of levels 4 and 6, level 6's furnace; level 7's poles are not in its vocabulary, so its lattice shows in `fixed` alone) shows in its `occ:` plane as well (`Enc:static` writes `occ:` for any vocabulary type), scenery outside it (iron chests, the source, burner inserters, the boiler) in `fixed` alone.  An entity the agent built is exactly `occ` AND NOT `fixed`.  So **what the skill must connect to is marked by goal planes** (section 3 lists them per level).

**The generators** build an arena *around* a solution, so every arena is solvable by construction: a canonical layout (source chest,
chain, route) is drawn, rotated and mirrored at random (`_Xf`), shifted at random, and the scenery is added on free tiles.  The solution
is `level.solutions[i]` after `generate` (production order; `Placement` objects, `agent=False`).  It is **not** part of the observation and
**not** an oracle: slice C's oracles must read the observation.  It exists for tests and for the reverse curriculum.

**Reverse curriculum** (LEARNED_LOGISTICS 4.2).  `make_level(name, k=2, full_fraction=0.5)` or `level.set_k(k)` with `k >= 1`: in a share
`1 - full_fraction` of the episodes the first `n - k` entities of the solution are pre-placed with `agent=True` (they use inventory,
are removable and are charged by the cost term), and the policy places the last `k`.  With `full_fraction=0.5` half of the episodes stay
at full length.  The arenas are the same as without the curriculum for the same seed (the curriculum draws its random numbers after the
arenas).  Game tests show that at every `k` the rest of the solution is valid in the mask on the prefixed arena and scores as the full
solution, and (every level) that a `k = 1` prefix with a do-nothing policy scores 0: the last solution entity is always one the measure
depends on (at level 6 the furnace's coal inserter comes last, so a `k = 1` prefix leaves the measured feed to the policy).
* **`k = 0` is refused** (`ValueError`): it pre-places the whole solution, so it means "solved", not "the full task".  The unassisted task
  is `k=None`.  Tests that need the solved arena use `level.set_k(0, test_only_full_solution=True)`.
* **Which batch is which.**  Every `generate` records, per arena, how many solution entities were pre-placed: `level.prefix_len`
  (array, 0 = unassisted), `level.assisted` (any arena assisted) and `level.solutions`; the same three, plus `batch_id`, are set as
  attributes on the returned `EpisodeBatch` and kept in `level.history` (the last 8 batches, oldest first).  **`level.solutions`,
  `level.prefix_len` and `level.assisted` always describe the latest generated batch**, and the automatic reset inside `step` generates the
  next batch as soon as every arena is done: after an episode ends they describe the NEXT batch.  The batch just played is
  `level.history[-2]` (or the attributes of the batch object you held).
* **Success and gates.**  Success measures and gates are computed only on unassisted episodes.  `level.evaluating(batch=None)` raises
  `RuntimeError` (1) while `k` is set, (2) when handed a `batch` with any arena `prefix_len > 0`, and (3) without a batch, when either of the
  last two generated batches was prefix-assisted (the one just played and the one the automatic reset has already queued).  `success(value,
  batch=None)` and `success_rate(values, batch=None)` call it.  **Prefer `success_rate(values, batch=batch)`**: it checks the episodes actually
  scored, however old the batch.  The history check is the fallback and does not know which batch the values came from.  **Recipe for slice D after training with `k`:** `level.set_k(None)`, then call `env.reset()` (it replaces the batch the automatic reset queued under the old `k`), and score only episodes that finished after that reset; prefer `success_rate(values, batch=...)` with the batch (or `level.history` record) the values came from.  To score ONE arena with `batch=`, pass a record that holds that arena's `prefix_len` (for example `types.SimpleNamespace(prefix_len=batch.prefix_len[i:i+1])`), or call `success(value)` without a batch.  The history fallback cannot see values pooled from earlier batches.  With `batch=`, `len(values)` must equal the batch's number of arenas.  *Fallback counter:* without `batch=`, once an assisted batch has ever been generated, `success` and `success_rate` also refuse more values than the **clean count**: the arenas generated (the level sees `generate` calls, not episodes) in unassisted batches after the last assisted batch, minus the most recent batch (which may be the one the automatic reset queued, whose episodes cannot have finished).  The episode-level `assisted` flag in `info["episodes"]` (slice T, section 6 item 17) is the real fix: `level.success_rate_of_episodes(info["episodes"])` scores the episodes themselves and raises if any is assisted (an episode without the key raises KeyError, so an old engine cannot slip through), so the wrong-batch case is caught; the batch-based calls remain for callers that hold a batch.  The prefix is a scaffold: off by default, removed when the schedule reaches the
  full task.  It is never the policy and never an evaluation input.  Episodes of a run that had `k` set (any `assisted` batch) are labelled
  prefix-assisted and are not mixed into an evaluation.
* **Source.**  The generator's own solution (owned by this slice) is the reverse-curriculum source, by the project manager's ruling, instead of
  waiting for slice C's oracle.  Slice C's oracle stays the independent reference that the gates are measured against.

**Success and gates.**  Values are whole items (plates stored or smelted, items counted in a window), so a perfect layout reads 18 of 18.75
at level 4, 19 at level 5, 31 at level 6, 30 at level 7 and 47 or 48 of 47.4 on the belt levels (51 or 52 of 51.42 before the rig ruling) (one run of 24 to 768 arenas shows exactly
these).  `level.success(value)` is true at or above **`floor(ideal) - floor_slack`**: 13 (3u), 17 (4), 17 (5), 30 (6), 29 (7), 46 (8a, 8b, 9; 50 before the rig ruling); one COUNTED item of
slack for the quantisation of the window (`floor_slack`: 1 on the levels that count items per window, and on the `flow` levels 7, 8a, 8b, 9 `max(1, ceil(3600 / final_ticks))`, because a `flow`
value is `count * 3600 / final_ticks` items per minute: 1 at the default 3600 ticks, **3 at `final_ticks=1200`**, where a perfect level-8a layout counts 15 or 16 plates and reads 45 or 48 against
a floor of 44 (it was 46, and about a fifth of perfect episodes failed: review 2)), so a layout that works always passes and one that loses a third of the window does not.  The wave 1 gates (90 % for 3u, 4, 5;
80 % for 8 band A) are success **rates** over episodes: `level.success_rate(values)` with `k=None`.  `level.gate_ready` is `False` at level
6 with the default measure, whose `success_rate` raises (section 3.4); with `measure='share'` it is `True` and the success floor is **0.95** of the window.  docs/LEARNED_LOGISTICS.md is not changed here; its sentence on the gate measure (the per-episode "reward >= 0.9 x
ideal" style test, if it states one) should say "success rate with `level.success`, at or above floor(ideal) - `floor_slack`, `k=None`".

**Generation cost** (this PC, one core, mean of 128 arenas, measured): level 3u 0.00 ms per arena, level 4 0.16, level 5 0.28, level 6 0.23, level 7 0.99, level 8a 0.46, level 8b 0.22, level 9 0.37.  At the engine's 450 - 1500 episodes/s the generators cost well under one core.
## 3. Levels in the order of the ladder

Numbers marked "dump" come from the game's data dump through `entity_info` / `task_numbers`, "MICRO.md 13.1" from the measured
throughputs, and the rest are **[designed]** choices of this slice (section 6).  "Reference" is the hand-written solution of
`tests/test_micro_levels.py`, placed through the engine's own actions; its scores are in section 7.

### 3.1 `level-3u`: level 3 without the shaping terms

*Task.*  Burner drill on ore -> stone furnace on its drop tile -> burner inserter -> wooden chest: the old level 3, on the old ore patches
(`sample_patches`, the same random numbers), a 12 x 12 arena, `ghost_revive` build check (the only level that asks for it, so it stays
comparable with the old environment), four steps, no `remove`, no scheduled run, window 3600 ticks, free fuel, no goal plane.  The
inventory is one of each, in the old order (so the action layout is the old one without remove).
*Measure.*  Plates stored in the agent's chest in the window, `stored` of `iron-plate`.  Ideal 14 = `expected_plates(3600,
via_inserter=True)`: the drill makes one ore per 240 ticks, the furnace needs 192, the burner inserter 39 more.  `scale = 0.1 * 14`, so
the reward is exactly 0.1 per plate, the old `reward_scale`, with `shaping_ore` and `shaping_smelted` absent.
*Builds on* level 1 and 2; the shaping-free control run of slice D uses it.  *Solution* (only when `k` is set or `compute_solutions=True`):
`plan_burner_chain`, the richest drill site first, as in `ScriptedOracle`.

### 3.2 `level-4`: inserter geometry in a powered arena

*Task.*  A scenery iron chest holds 100 iron ore (goal plane 0 marks it).  The agent places an electric inserter that takes from it, a stone
furnace on that inserter's drop tile, a second inserter that takes from the furnace, and a wooden chest on its drop tile.  *Generation.*
12 x 12 arena (the ladder's "window 12"); chest, furnace row, output side (any free side of the furnace, either of its two tiles), rotation
and mirror all random; a pole lattice with spacing 5 and a random phase covers every tile (9 to 16 poles, 2 x 2 free source on a random
free spot); 0 to 4 scenery chests and, in a quarter of the arenas, one or two ponds of 1 to 3 tiles (the `blocked` plane).
*Vocabulary* `STAGE1`; *inventory* 2 inserters, 1 furnace, 1 chest, no poles (the lattice is the power); 8 steps (4 needed; the ladder's
"6 - 8 placements"); runs: 300 ticks after the last step; window 3600; free fuel.  *Measure.*  Plates stored, ideal 3600 / 192 = 18.75 (the
furnace's smelting ticks from the dump; the inserters carry 0.857 items/s, MICRO.md 13.1, and are not the bottleneck).  *Planes.*
`item:iron-ore`, `item:iron-plate`, goal 0.  *Builds on* 3u.

### 3.3 `level-5`: the powered cell

*Task.*  An electric mining drill on an ore patch drops into a stone furnace, an inserter carries the plates into a chest, and small poles
carry the power from a free source on the arena edge (goal plane 0 marks its 2 x 2 tiles) to the drill and the inserter.  *Generation.*
16 x 16 arena; the cell (drill facing east in the canonical frame, furnace on its drop tile, output inserter on any free side, a pole that
covers drill and inserter) is rotated, mirrored and shifted at random; the ore patch is a noisy ellipse (radii 1.4 - 3.0 tiles, richness 0.45
- 1) around the drill's centre with a jitter of 0.8 tiles, with ore guaranteed under the drill's centre tile; the source is on a random
edge position and the carrying chain of poles is checked (at most 6 poles, wire reach 7.4 < 7.5).  No obstacles.  *Inventory* drill,
furnace, inserter, chest, 6 poles; 12 steps; runs 300 ticks after step 8 and 300 after step 12; window 3600; free fuel.  *Measure.*  Plates
stored; no power, no plates.  Ideal 3600 / max(192, 120) = 18.75 (furnace and drill ticks from the dump: the slower machine sets the
rate).  *Builds on* 4.

### 3.4 `level-6`: the fuel feed (partial)

*Task.*  A chest with 200 coal, a stone furnace (pre-loaded with a stack of iron ore and ONE coal, which lasts 2667 ticks) and a boiler
(any of 4 directions; no water, no steam consumer: it can be fuelled, never `working`) stand within inserter reach of the chest on two of its four
sides.  The agent places the inserters that carry coal into the furnace and into the boiler.  `free_fuel=False`: the environment fuels nothing.
12 x 12 arena with the pole lattice, source and 0 to 3 obstacles as in level 4; goal planes 0 (coal chest), 1 (furnace tiles), 2 (boiler
tiles); inventory 3 inserters; 8 steps; runs 300 ticks after step 4 and **3000 ticks after step 8**, which outlast the pre-load (the
generator checks this), then a window of **6000 ticks** (the ladder: "at least 6 000").  One stack of ore (50) lasts the 9300 ticks of the episode
(48.4 plates at the furnace's pace).
*What is measured.*  Plates smelted in the window (`smelted`), ideal 6000 / 192 = 31.25.  An episode without a fuel feed scores 0 because the
pre-loaded coal is gone before the window.
*What is not (default measure).*  The ladder's measure is "the share of the window in which the furnace is working and the boiler's fuel inventory is not
empty".  With the default `measure='smelted'` (unchanged, bit for bit) **a layout that feeds only the furnace scores like one that
feeds both**, and the share of the window is not counted: only whether plates were made.  `Level6.share_of_window` still raises
`NotImplementedError` under that measure.
*The share measure (slice T, opt-in: `Level6(measure='share')`).*  The reward is `RewardSpec("share", None, 1.0, share=(("stone-furnace", "working"), ("boiler", "fuelled")))`
(MICRO.md 12.11): the game samples every 10 ticks of the 6000-tick window and an arena gets a hit in a sample when it has at least one tracked
entity and **all** of them satisfy their condition (the furnace is `working`, the boiler holds fuel).  Value = hits / samples, ideal 1.0,
`gate_ready = True`, `success_floor` **0.95** (a design choice of this slice: the layout works from the first tick of the window when the inserters
are placed in the first steps, so a working layout reads about 1.0 and one that stops feeding either machine falls well below).  The random policy can no longer score
by feeding the furnace alone, because the boiler's condition is in the product.  `Level6.fuel_report(spec, final_obs)` is a diagnostic for evaluation, not a reward: whether the furnace holds coal (the
`item:coal` plane) and whether the boiler is fuelled; the interface has no item plane for boilers, so the boiler's game status stands in
(`no_fuel` reads in the `st:no_power` group, `no_input_fluid` of a fuelled boiler in `st:waiting`; checked in the game).  *Builds on* 4.
*Gate readiness.*  Default measure: **NOT gate-ready** (`Level6.gate_ready = False`; `success_rate` raises).  The measured part is one inserter from the coal chest into
the furnace, mechanically the first inserter of level 4; the new skill, feeding the boiler, is invisible to the reward (a random policy
scores full in 0.72 % of arenas in the earlier review, and only 2 of those 22 also fed the boiler; slice T's larger run: 103 of 16384, none of the 103 fed the boiler).
`measure='share'`: **gate-ready**.  *Measured* (ORACLE ONLY, unassisted, `k=None`, both measures on the same level code, one run, ids 40 to 43, 2048 oracle and 16384 random episodes, seed 1, section 7):
default measure, oracle 31.0 in 2048 of 2048, random 103 of 16384 (0.63 %) score 31, all 103 fed only the furnace; share measure, oracle 1.0 in 2048 of 2048
(success 2048), random 0 of 16384 above 0, do nothing 0 of 1024.  The reward is
not multiplied by anything.  The solution lists the boiler's inserter first and the furnace's last (`k = 1` leaves the measured feed to the policy).  Level 6 is the first
thing trained in wave 2 and is not a wave 1 gate.

### 3.5 `level-7`: mining onto a belt

*Task.*  An iron-ore patch, and a sink (a scenery electric inserter and a sink chest; goal plane 0 marks the belt tile the inserter picks from).
The agent places one electric mining drill on the ore and lays the belt from the drill's drop tile to that tile.  *Generation.*  16 x 16 arena; the
drill (canonical: facing east), the generator's route (a monotone staircase of 3 to 8 steps from the drill's drop tile to the sink tile: 4 to 9 belts; the drill is part of the solution), the sink
side, rotation and mirror are random; ore patch as in level 5; the pole lattice, free source and 0 to 2 obstacles as in level 4.  The generator
rejects an arena in which any drill position with ore in its mining area could drop onto the sink's pickup tile, its inserter or its chest
(otherwise the drill itself would be the belt).  *Vocabulary* the three belt entities, then the drill; *inventory* 1 drill and 14 belts (a drill
at the far side of the patch needs more belts than the generator's route); 16 steps; runs 300 after step 10 and 600 after step 16; window 3600.
*Measure.*  Iron ore per minute that arrived in the sink chest (`flow` of `iron-ore`), ideal `TICKS_PER_MINUTE / drill_ticks()` = 3600 / 120 = 30 per minute whatever the window (owner review: it was `final_ticks / drill_ticks()`, which
equals the flow only at 3600 ticks; with `final_ticks=7200` the ideal was 60 (level 6 cannot be checked this way: it raises at `final_ticks=7200` by an existing guard, one ore stack in the furnace) and could never be reached, now it stays 30; `test_level_7_ideal_is_items_per_minute_whatever_the_window`): the drill's rate (mining
time 1 s, mining speed 0.5 from the dump); the sink inserter takes 51.4 per minute, so the drill is the bottleneck.  *Builds on* 5 and 8.
Power is the lattice (the agent places no pole here).
*What the level really demands.*  The generator's route is only one legal layout: a player may put the drill anywhere legal (ore within the
mining radius, free ground), and a shorter correct layout is a correct layout.  `level.shortest_runs(batch)` returns, per arena, the fewest
belts over ALL legal drill positions (an independent breadth first search from every legal drop tile).  Measured over 1000 arenas (seed 5):
2 belts 22.0 %, 3 belts 28.7 %, 4 belts 25.9 %, 5 belts 14.6 %, 6 belts 5.7 %, 7 belts 2.5 %, 8 belts 0.5 %, 9 belts 0.1 %; mean 3.6 belts
against the generator's mean of 7.9 (4 to 9).  The shortest run is below the generator's route in every arena of that run.  (The Opus review measured
2 belts in 25.5 %, 3 in 28 %, 4 in 26 %: the same shape.)  So level 7 trains "put the drill near the ore and lead its output a short way to the
sink", not a belt run of 3 to 8 tiles; level 8 trains the longer run.  The scenery of this level (lattice, 0 to 2 obstacles) is placed
around the generator's route (section 6, item 13).

### 3.6 `level-8a`, `level-8b`: the belt run

*Task.*  A scenery chest with 400 iron plates and a scenery inserter put plates on the belt tile `P` (goal plane 0); a scenery inserter picks
from the belt tile `T` (goal plane 1) into a sink chest (`role="sink"`).  The agent lays transport belts from `P` to `T`.  *Generation.*  `T` is at
Manhattan distance 3 - 6 (band A) or 7 - 10 (band B) from `P`, found by a random monotone staircase (so the run has between 0 and `distance - 1`
bends); the sink inserter stands on any free side of `T`; rotation, mirror and offset are random.  The two inserters are **burner inserters** on free fuel
(scenery; no pole, no source, no electric network; before the ruling of section 6 item 18 they were electric inserters with a pole and a free source each).
**Obstacles: off**, and now nothing else stands in the arena either (the only entities are the two burner inserters, the source chest and the sink chest), so the
shortest run is the Manhattan distance + 1 in **every** arena.  **The band names the demanded run.**  Definition (code: `shortest_runs`): the *demanded run* of an
arena is the fewest belts of any route from `P` to `T` around everything that stands, minus 1 (the Manhattan distance when nothing is in the way, as here);
runs with real obstacles belong to level 9.  Measured over 2000 arenas (seed 7): band A demanded runs 3: 490, 4: 545, 5: 447, 6: 518;
band B 7: 537, 8: 490, 9: 491, 10: 482 (all inside the band; **no arena is resampled**, the rule of the earlier rig-and-detour version is no longer needed and its
`enforce_band` switch and detour search are removed).  Slack: at most 7 belts of 12 steps at band A (step slack at least 5) and at most 11 belts of 20 at band B (slack at least 9).
Before the rig ruling (electric rigs placed first, a detour round them, arenas outside the band resampled: 10.4 % at A, 5.8 % at B) the figures were different; they no longer apply.  Band A: 16 x 16, 12 steps, runs 300 after step 8 and 600 after step 12; band B: 24 x 24,
20 steps, runs 300 after step 13 and 600 after step 20 (the ladder's "8 - 24 placements, window 16 - 24"); inventory: belts equal to the steps;
undergrounds and splitters are in the vocabulary with inventory 0 (one action layout with level 9); window 3600.  *Measure.*  Plates per
minute in the sink chest (`flow`), ideal = one burner inserter: `60 * min(source inserter, sink inserter)` = 60 * 0.790 = **47.4** per minute (MICRO.md
13.1: 0.790 items/s for the burner inserter, measured equal chest to belt; `ideal_flow("burner-inserter", "burner-inserter")`, the same code path as the old 51.42; the yellow belt's 15 items/s, 7.5 per lane, is never the bottleneck).  The sink inserter saturates the measure, so it
reads 1 as soon as plates arrive without a gap.  *Builds on* 4; band A is trained without level 7.

### 3.7 `level-9`: the belt run over a barrier

*Task.*  As level 8, with a strip of water 1 - 4 tiles wide across the whole arena between source and sink (so there is no way around it:
the only route is one underground pair; the prototype's `max_distance` is 5, so 4 tiles of gap at most, and the generator reads it from the dump),
bends on both sides, and 0 to 3 scenery walls (lines of 2 - 4 chests; the only scenery of the level now, 76 % of the arenas have a wall, 4.6 chest tiles on average).  24 x 24 arena, 32 steps, inventory 32 belts and 4 underground belts
(entrance and exit are two `underground-belt` placements with variants `input` and `output` and the same direction), runs 300 ticks after step 21
and 600 after step 32; window 3600; the same burner source and sink inserters (no electric network), goal planes, measure and ideal as level 8.  *Builds on* 8.
*Hop and shortcut check* (1000 arenas, an independent search with hops, hop cost 8 belts): **the hop cannot be avoided** (0 arenas have a route without an
underground pair: the strip spans the arena in every orientation) and **cannot be shortened** below the strip's width (the pair spans the whole strip; a pair may span up to 4 tiles).
One pair is enough in 999 of 1000 arenas.  The generator's route is a shortest route in 22 % of the arenas and longer than needed in 78 % (it
crosses at a random row `ye`, so it may bend away and back; mean 13.7 pieces against 11.1 for the cheapest route (re-measured after the rig ruling); a search that treats a
hop as two pieces and lets hops over land save belts finds 8.7 on average).  `level.shortest_runs(batch, hop_cost=8)` returns the cheapest
route's pieces.  The scenery walls are placed without looking at the route; if a wall stands on it, the solution is the cheapest route round it with the hop.
*No loop at the end of a detour* (owner review): the last belt of a searched route keeps the heading it arrived with, which can face a tile of the
route itself (the exit of the hop, say), so that items circulate.  `shortest_route` now gives the last belt the first heading that faces no tile of the route
(its own first, then north, east, south, west; inside the arena first).  Before B2 this occurred in 1 of 1200 arenas (seed 103, arena 163); the generation of
B2 produced none in 159 200 arena scans (150 seeds of 1000, then seed 103 with 1200 and seeds 0 to 7 with 1000 again, so 151 200 distinct arenas), so the fix changes no arena of the current generator (levels 3u to 9 hash identically before and after for seeds 0 and 7,
300 arenas each).  `tests/test_micro_levels.py` scans 5 200 arenas with a structural flow check that is independent of the generator and tests a constructed
case that looped before the fix.
### 3.8 `level-12a`: insert into an assembler (slice T)

*Task.*  A scenery chest of 200 iron plates, a free tile for an inserter beside it, then the agent's own 3 x 3 `assembling-machine-1`, an
output inserter and a chest, in a powered 12 x 12 arena (the level 4 geometry: pole lattice, 0 to 4 obstacles, water with probability 0.25).
The machine's recipe is **set by the task** (`TaskSpec.recipes = (("assembling-machine-1", "iron-gear-wheel"),)`), so the agent does not pick it;
`recipe:iron-gear-wheel` shows it over the machine's 9 tiles, which is how a policy sees the machine is a gear assembler.  Inventory:
2 inserters, 1 machine, 1 chest; 8 steps; the common schedule with a 300-tick warm run (`warm_ticks`), then a window of **3600 ticks**.
The machine's top row is drawn so that the first inserter's drop tile lies on one of its rows (`fy = rng.integers(1 - h, 1)`), and the output
inserter and chest are drawn on any free side (`_out_options`); the solution is inserter, machine, inserter, chest.  Goal plane 0: the plate chest.
*What is measured.*  Gear wheels stored in the agent's chest in the window (`stored`, item `iron-gear-wheel`).
*Ideal (from the dump and one measured number, no constant of mine).*  `assembler_ideal` = 60 s x min(machine rate, input inserter / 2, output
inserter): the machine makes 1 gear per 0.5 s / 0.5 crafting speed = 1 gear/s (`assembling-machine-1` crafting_speed 0.5, `iron-gear-wheel` has no
`energy_required` so the default 0.5 s, 2 plates in, 1 gear out); an inserter moves 0.857 items/s (MICRO.md 13.1), so the input side carries 0.857 / 2
= 0.43 gear/s and is the bottleneck: ideal = 60 x 0.4286 = **25.71** gears per window of 3600 ticks.  `success_floor` = floor(25.71) - 1 = **24**.
The recipe is a constructor argument (`recipe`, `machine`); only one-ingredient, one-product recipes are accepted (`ValueError` otherwise), and the
chest must outlast the episode (checked).  *Builds on* 4.
*Gate readiness: gate-ready* (`gate_ready = True`).
*Measured (ORACLE ONLY: the oracle reads the planes and the mask, never `level.solutions`; unassisted, `k=None`; level 12a as shipped; instance ids 40 to 43,
one run, section 7).*  Oracle 2048 of 2048 arenas score 26 (floor 24, ideal 25.71; whole items; the one above the ideal is a constant offset from the items already buffered in the machine and the inserter at the mark,
not a rounding effect: the reviewer's 12000-tick run, a point result, gave 86 gears against an ideal of 85.7 in every arena, i.e. the chest-to-machine rate
is 0.43 gears/s = 0.86 plates/s, the inserter's measured rate), 4 placements each.  Random policy: 0 of 16384 arenas score above 0.  Do nothing: 0 of 1024.

## 4. What slice C (oracles and baselines) must know

* **Read the observation, not `level.solutions`.**  The solutions are the generator's ground truth for tests and the curriculum.
* **Conventions.**  An inserter's direction label is its *pickup* side (an inserter facing west picks from the west and drops to the east);
  `spec.pickup_tile` / `spec.drop_tile` give both tiles.  A drill's direction is the side it drops on.  A belt's direction is where it moves
  items.  The last belt of a finished run reads *open* in `open_belt` (no belt after it): it is the belt that ends at the sink inserter.
  An underground pair is two placements, `variant="input"` and `"output"`, same direction; the exit pushes straight on.
* **Goal planes** (what the skill connects to; scenery shows in `fixed`, and also in `occ:` where its type is in the vocabulary, see section 1: the poles, obstacles and the power rig of levels 4 to 7, and the burner inserters of levels 8 and 9):

| level | goal:0 | goal:1 | goal:2 |
|---|---|---|---|
| 3u | none (no goal plane, as the old level) | | |
| 4 | the ore chest | | |
| 5 | the 2 x 2 free source | | |
| 6 | the coal chest | the furnace's 4 tiles | the boiler's 6 tiles |
| 12a | the iron plate chest | | |
| 7 | the belt tile the sink inserter picks from | | |
| 8a, 8b, 9 | `P`: the tile the source inserter drops on (the belt starts here) | `T`: the tile the sink inserter picks from (the belt ends here) | |

* **Build rules.**  New levels use `build_check="manual"`: a drill only over ore, nothing on an occupied tile; remove-and-place is the
  only way to change a placed entity.  Level 3u uses `ghost_revive` (no scheduled run, so nothing goes stale).
* **Level 4, 6, 7: poles are scenery** (a lattice): the agent places none; **level 5**: the agent places poles; the supply area of a small pole is
  5 x 5 tiles (`supply_area_distance` 2.5), wire reach 7.5 (measure from tile centres), and the source must lie inside a pole's supply area.
* **The ideal is the same in every arena of a level**; the reward is `scale * value / ideal` and `value` is in `info["episodes"][i]["value"]`.
  Count episodes from `info["episodes"]`, not from steps (an episode ends early when every arena has said `done`).
* **Level 6:** with the default measure feeding the furnace alone already scores 1.0; with `measure='share'` the boiler counts (MICRO_LEVELS
  3.4).  `Level6.fuel_report` is the evaluation-side check.
* **Free-run layouts:** `level.solutions[i]` lists, in production order, what a perfect episode places: 4 entities (level 3u), 4 (level 4),
  up to 10 by construction, 5 to 8 observed in 1000 arenas (level 5: cell, a cell pole and up to 5 carrying poles; 1 to 4 poles observed), 2 (level 6), 4 to 9 belts plus a drill (level 7), `distance + 1` belts (8), up to
  30 belts and the underground pair (9).

## 5. Stubs: levels the interface cannot express (wave 1 slice B)

`make_level(name)` raises `NotImplementedError("<name>: <reason>")` and `micro_levels.STUBS` holds the reasons.  Nothing is faked.

| level | missing piece |
|---|---|
| `level-10` merge and split | **the split is expressible now** (slice T: `TaskSpec.n_sinks` per-sink counters and `RewardSpec` source `flow_min`, MICRO.md 12.11) but the level is not designed in docs/SCRIPTED_EXECUTOR.md section 9.  The merge also needs per-source attribution (two sources carry the same item into one sink), and one sink inserter caps the flow at about 51 per minute, so the merge's ideal needs a faster sink or two sink inserters |
| `level-11` CONNECT / EXTEND | an arena up to 64 x 64 seen through a re-centring 32 x 32 window; the engine now has an arena larger than a fixed window (slice T, `TaskSpec.margin`: scenery ground around the window, the agent builds inside the window) but **no action that moves the window**, so the agent cannot reach a target outside it (MICRO.md 12.11) |
| `level-12b` onward, `level-13`, `level-15` assemblers | the recipe interface exists now (slice T: task-set recipe, `recipe:<name>` planes; 12a is built on it) but these levels need several ingredients, a belt feed or an agent that chooses the recipe (no recipe channel or variant in the action space), and are not designed in section 9 |
| `level-14` furnace column | expressible in part (furnaces take no recipe), but it builds on levels 10 and 12 (stubs) and its second measure, the share of furnaces working, is a `RewardSpec` `share` source now (slice T).  It also lacks a training-level belt source: the feeder rig is excluded from training by design, and one chest inserter at 0.857/s cannot feed 4 to 8 furnaces that need 1.25 to 2.5 ore/s |
| `level-F1` steam power | the measure is electric energy delivered (kW) to a consumer; `RewardSpec` has no such source.  (The engine can place the pump, boiler, engines and pipes, and the `powered` plane reads real generators; nothing counts delivered energy.) |
| `level-F2` refinery | fluid recipes and ports (the recipe plane is for assembling machines only) and "no product backing up for 5 minutes", which a share source could count but no condition for a full output exists (the share conditions are `working` and `fuelled`) |

Level 6's measure is implemented in full under `measure='share'` and in part under the default (3.4), not stubbed.

## 6. Design choices of this slice (where the document was not specific)

Each is the most conservative reading; change them here and in the constructor arguments.

1. **Window sizes and steps.**  Level 4: 12 x 12, 8 steps (the ladder says 6 - 8 placements; four are needed).  Level 5: 16 x 16, 12 steps, 6 poles.
   Level 6: 12 x 12, 8 steps, 3 inserters.  Level 7: 16 x 16, 16 steps.  Level 8: 16 x 16 with 12 steps (A) and 24 x 24 with 20 steps (B);
   the ladder gives "8 - 24 placements, window 16 - 24" for both bands together.  Level 9: 24 x 24, 32 steps.  `size` and `placement_steps` are
   constructor arguments (set `size=24` on 8a to train one network over both bands).
2. **"Run length 3 - 6 / 7 - 10 tiles"** is the Manhattan distance between the belt's first tile `P` and last tile `T`; the shortest run has
   `distance + 1` belts.
3. **Warm-up runs.**  Not in the ladder: a run after the last step that settles the layout before the window (300 ticks for chain levels, 600
   for belts, 3000 for level 6, which must outlast the pre-loaded coal).  Without it the window loses the first item's latency (about 6 s on a belt of 10
   tiles: 10 % of a flow window).  They change what the number means, not who gets it: the reference solution reaches the ideal to within one item.
4. **Mid-episode observation runs** (300 ticks, about two thirds in) exist so that status, fill and content planes show something to learn from;
   levels 3u and 4 have none (3u cannot: `ghost_revive`; level 4's layout is fully visible in the geometry planes).
5. **Power.**  A pole lattice (spacing 5, random phase) at levels 4, 6 and 7 so that the agent is not asked to power them (poles are learned at
   level 5); none at levels 8 and 9 (burner inserters, item 18).  The ladder says only "the arena is covered by a power supply".
6. **Scenery chests are `iron-chest`**, the agent's `wooden-chest`, so that the `occ:` plane of the agent's own chest is clean.
7. **Level 5's ideal** is the slower of furnace and drill, 192 ticks per plate; level 4's is the furnace (same number).  The window holds 18.75
   periods, so a perfect layout stores 18 or 19 plates (checked in the game); the reference's mean is within 5 % of the ideal for that reason.
8. **Level 6** takes the plates-smelted measure only (3.4) and a 6000-tick window; its pre-load is one coal and one stack of ore.
9. **Level 7's inventory** has 14 belts and 16 steps; level 9's route is at most 30 pieces long.
10. **The cost term is off** (`cost_weight=0`; when switched on it charges only entities the policy placed, never the reverse-curriculum prefix): no raw-material weights are defined here; the ladder's "minus a cost term" can be switched on by
    passing `RewardSpec` weights from `GameData` in a later change.
11. **The reverse curriculum** puts the solution entities in production order (source side first); `k` counts entities, poles included.
12. **Success is `floor(ideal) - floor_slack`** (section 2; `floor_slack` is 1 except on the flow levels with a window under 3600 ticks): quantised values make "reward >= 0.9 x ideal" per episode fragile (level 4's perfect layout reads 0.960, so 0.9 passes, but
    a threshold at 0.97 would fail every perfect episode); the floor is the same rule on every level and is stated per level.
13. **Hint in the scenery.**  The Opus review found that scenery (power rigs, level 9 walls, obstacles) was never placed on the generator's route, so
    the route could be partly read from where scenery is not.  Levels 8 and 9 were fixed: the scenery is placed first, without looking at the sampled route, and when it
    stands on it the solution is a search result (shortest route round it).  After the rig ruling of item 18 level 8 has no scenery at all and level 9 only its walls, so the point is smaller.
    Levels 4, 6 and 7 are **not** fixed (level 5 draws no scenery: its obstacles are off): their solution is a chain of fixed shape (a few tiles) and `_build_powered` draws the scenery (0 to 4 obstacles, ponds) on tiles
    outside the placed chain; making it independent needs a solvability search per chain, which is left for a later change.  The hint at those levels is small: the chain's
    tiles are free, and nothing else is.
14. **The reverse curriculum is the generator's own solution** (project manager's ruling): accepted as the curriculum source instead of waiting for
    slice C's oracle; scaffolding with the removal condition of section 2.  Slice C's oracle stays the independent reference for gates.
15. **Level 6 is built but not gate-ready** (project manager's ruling, in the ledger); no reward multiplier is applied.
16. **Remaining mild hints, documented limits.**  (a) The sink inserter and its chest are still chosen off the sampled route (they sit beside the
    target tile; a weak hint next to `T`).  (b) Levels 4 to 7 still place their obstacles around the placed chain (item 13).
17. **Resolved in slice T:** an episode-level `assisted` flag in `info["episodes"]` (true when the arena's reverse-curriculum prefix was non-empty; `prefix` holds its length),
    scored by `level.success_rate_of_episodes(episodes)`, which refuses assisted episodes.  The history guard of section 2 stays for batch-based callers.
18. **The fixed rig of levels 8 and 9 is burner** (project manager's ruling, docs/LEDGER.md): the source-side and sink-side inserters are `burner-inserter`
    on the arena's free fuel (`TaskSpec.fuel_entities=("burner-inserter",)`, the same mechanism as level 3u and the demo belt level), with no pole and no
    source in the arena, because every arena with a pole is its own electric network and costs game speed (docs/MICRO.md 13.6: 256 powered arenas run at about 7 000
    ticks/s against about 87 000 with none).  These levels teach laying belts; the inserters are scenery.  **Scaffolding:** the free fuel is allowed by the owner's decision
    "until the fuel level is trained" (the removal condition, as for 3u).  **Numbers:** the ideal comes from the same code path as before, `ideal_flow` over
    `MEASURED_ITEMS_PER_S` (MICRO.md 13.1: burner inserter 0.790 items/s, measured equal chest to belt), no new constant: ideal 51.42 -> 47.4 per minute, success
    threshold floor(ideal) - 1: 50 -> 46, at 8a, 8b and 9.  Arena gap 9 -> 6 (the longest reach is now the underground belt's, `1 + ceil(5)`).  **For the policy:** the vocabulary, the action
    layout and the inventories are unchanged (belts, undergrounds and splitters; the electric inserter and the pole were only ever *layout* entities here, never in the
    agent's vocabulary, so the agent loses and gains no placeable entity).  The observation changes only where the rig was: no `electric-energy-interface`, no pole,
    an empty `powered` plane; the burner inserters are in the `fixed` plane.  The plane count stays 28.  Levels 4, 5, 6, 7 stay electric (level 4's checkpoint is the one the
    executor runs with electric inserters and `burner-inserter` is a different action channel; level 5 teaches poles; level 7's electric drill differs from a burner drill in
    footprint and drop).  Level 8 has no scenery left, so its demanded run is the Manhattan distance in every arena and the band rule of the earlier version
    (resampling, detours) is removed; level 9's walls and water still do their job (the hop cannot be avoided in any of 1000 arenas, 999 use one pair).

## 7. Measurements and tests

Reference solutions are hand-written inside `tests/test_micro_levels.py` and placed through the env's own actions (every action is asserted
valid in the mask).  Score = mean of 24 arenas (3u: 24) in the game, one run on this PC:

| level | reference mean | min | ideal | ratio |
|---|---|---|---|---|
| `level-3u` | 14.0 | 14 | 14 | 1.000 (the old oracle's 14 plates) |
| `level-4` | 18.0 | 18 | 18.75 | 0.960 (quantisation: 18 or 19 plates fit in the window) |
| `level-5` | 19.0 | 19 | 18.75 | 1.013 |
| `level-6` | 31.0 | 31 | 31.25 | 0.992 (plates smelted only) |
| `level-7` | 30.0 | 30 | 30 | 1.000 |
| `level-8a` | 47 to 48 (768 arenas) | 47 | 47.4 | 0.99 to 1.01 (was 51.29 of 51.42 with electric inserters) |
| `level-8b` | 47 to 48 (768 arenas) | 47 | 47.4 | 0.99 to 1.01 (was 51.42 of 51.42) |
| `level-9` | 47 to 48 (768 arenas) | 47 | 47.4 | 0.99 to 1.01 (was 51.54 of 51.42) |

Every level also has: do-nothing scores 0; the half-solutions and tricks listed with each level score 0 (ore or belts that stop short,
a missing sink, ore in the agent's chest); the generator's own solution, as a reverse-curriculum prefix at every `k` tested, is valid under the
mask and scores like the full solution.

**Reference means** for levels 3u to 7 are from the first measurement run; levels 8a, 8b and 9 are re-measured after the rig ruling (768 arenas each, the
generator's own solution as the policy: 0 invalid actions, min value 47, max 48, never 0).  The game tests assert the same thresholds
(every level's do-nothing 0, every level's `k = 1` do-nothing 0).

**Speed** (Opus review, 1 x 256 arenas, the PC at about 94 % load, one pass each; episodes per second with the solution policy / with a random policy), well below the 450 to 1100 expected.
These are the **electric** figures, before the rig ruling of section 6 item 18 (levels 8 and 9 are burner now, see below):

| level | solution policy | random policy |
|---|---|---|
| 3u | 764 / 846 | 631 |
| 4 | 221 / 226 | 179 |
| 5 | 176 / 183 | 135 |
| 6 | 122 / 121 | 97 |
| 7 | 106 / 100 | 74 |
| 8a (electric) | 195 / 149 | 101 |
| 8b (electric) | 108 / 111 | 63 |
| 9 (electric) | 41 / 42 | 29 |

The cause is the game's own electric-network update, a fixed cost per network per tick, and every powered arena is its own network (docs/MICRO.md 13.6).

**Speed after the rig ruling** (this slice, 3 interleaved repetitions of 3 resets, ids 40 to 43, the game lock held, the generator's solution as the
policy, episodes per second; "electric" is the previous generator on the same PC in the same session, so its numbers differ from the review's):

| level | arenas | electric (before) | burner (now) | ratio |
|---|---|---|---|---|
| 8a | 1 x 256 | 144.0 | 393.9 | 2.73 |
| 8b | 1 x 256 | 94.2 | 278.0 | 2.95 |
| 9 | 1 x 256 | 22.5 | 30.1 | 1.34 |
| 8a | 4 x 256 | 263.7 | 640.4 | 2.43 |

Level 9 gains least: its 24 x 24 arena, 32 placement steps and the water strip cost per step independently of the network.  The earlier `shared_source`
experiment (one source and two poles instead of two sources and two poles, +11 % at 8a) is superseded and its option removed.

**Electric rig per arena** (400 arenas, entities of the layout plus the solution; "consumers" are electric machines that draw power):

| level | free sources (`electric-energy-interface`) | small poles | powered consumers | note |
|---|---|---|---|---|
| 3u | 0 | 0 | 0 (burner entities) | |
| 4 | 1 | 9 (lattice, 12 x 12) | 2 inserters | the lattice is the task's "the arena is covered by a power supply" |
| 5 | 1 | 2.3 on average (1 to 4 placed by the agent plus the source's pole) | drill + inserter | the poles are the skill |
| 6 | 1 | 9 (lattice, 12 x 12) | 2 inserters (furnace and boiler feed) | as level 4 |
| 7 | 1 | 16 (lattice, 16 x 16) | drill + sink inserter | as level 4 |
| 8a, 8b | **0** | **0** | **0** (two burner inserters, free fuel) | was 2 sources, 2 poles, 2 electric inserters |
| 9 | **0** | **0** | **0** | as 8 |

**Electric networks per arena** (counted in the game: distinct `electric_network_id` over all poles and sources on the surface, 64 arenas per level, one server):
level 4: 64 after the reset (the lattice and the source) and 64 with the reference solution placed; level 5: 0 after the reset (a lone source is not a network until
a pole joins it) and 64 with the reference solution's poles placed; level 6: 64; level 7: 64 after the reset and 64 with the reference solution (drill and belts)
placed; levels 8 and 9: 0.  **One network per arena at levels 4, 5, 6 and 7**: every pole is joined to the one source, so nothing was changed.

Test counts: pure (`-m "not factorio"`) 215 on origin before this change (the tip I branched from collects 254 including later tests of other slices), 254 after; game (`-m factorio`) 96 on origin before, 96 (this slice's 9 game tests pass; the known flaky attack test in test_real_macro.py failed in the full run and alone, unrelated to this slice) after.
Nothing under `-m "not factorio"` constructs a `FactorioInstance`.  Levels 3u, 4, 5, 6, 7 generate arenas, ideals, goals, blocked planes and solutions identical to
the previous generator for the same seed (a scratch comparison of 200 arenas at seeds 0 and 5, the previous module loaded from git; not a committed test).
### 7.1 Slice T: engine opt-ins, level 6 share measure, level 12a (measurements)

All numbers: ORACLE ONLY (planes and mask, never `level.solutions`) or the uniform random policy, unassisted (`k=None`), arena seed 1, instance ids 40 to 43, one run on a loaded PC (a point result, not a rate over runs).

| level | measure | ideal | success floor | oracle (2048 arenas) | random (16384 arenas) | do nothing (1024) |
|---|---|---|---|---|---|---|
| `level-6` default | plates smelted | 31.25 | 30 (not gate-ready) | 31 in all 2048 | 103 score 31 (0.629 %), all fed the furnace only | 0 in all |
| `level-6` `measure='share'` | share of the window | 1.0 | 0.95 | 1.0 in all 2048 (2048 pass) | 0 score above 0 | 0 in all |
| `level-12a` | gears stored | 25.71 | 24 | 26 in all 2048 (2048 pass), 4 placements | 0 score above 0 | 0 in all |

Level 6 before and after: before, the random policy reached the full score of 31 in 103 of 16384 episodes (feeding the furnace only, the boiler never fed together with it in any of the 103); with the share measure it reaches 0 of 16384 and the oracle (furnace and boiler) 2048 of 2048.  Run time of the three measurements: 139 s, 164 s and 68 s.

**Bit identity of the existing levels** (levels 3u, 4, 5, 6 default, 7, 8a, 8b, 9; seeds 0 and 7; k in None, 1 and 2): sha256 over the ore, layout, blocked, goal, ideal and solutions of every generated batch, over the `TaskSpec` and `ArenaSpec` fingerprints, the plane names and `n_actions`, taken from the previous commit and from this change, are equal in every cell (scratch comparison, not a committed test; the committed tests `test_a_task_that_uses_no_new_feature_keeps_its_spec_and_the_new_features_change_it` and the level 6 share test hold the fingerprint and reward invariants).  In the game, the oracle's and the random policy's episode values (seed 1, 128 arenas, per level) are equal over 96 arrays between the previous code and this change.

Test counts (project venv python, `factorio-rl\.venv`; a first run with the global Python 3.12 and its different torch failed the unrelated simulator fingerprint test `test_peaceful_dynamics_are_unchanged_by_the_attack_model`, which is not this slice's): pure (`-m "not factorio"`) 311 before, 322 passed after (merged with origin/Yunushans_Branch 1c6765a, which adds tests of other slices); game micro set (`tests/test_micro.py tests/test_micro_levels.py tests/test_micro_oracles.py -m factorio`) 57 before, 68 after (11 new, including the two review-fix tests), all 68 passed in one full run (280 s) after all changes, ids 40 to 49.

