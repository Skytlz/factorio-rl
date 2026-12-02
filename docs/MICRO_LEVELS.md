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
| `level-6` | fuel feed, inserters only; fuel is no longer free | **partial, not gate-ready**: plates smelted only (section 3.4) | 6000 / 192 = 31.25 plates |
| `level-7` | mining onto a belt | complete | 3600 / 120 = 30 ore per minute (the drill's rate from the dump) |
| `level-8a`, `level-8b` | belt run, band A (3 - 6 tiles) and band B (7 - 10) | complete | 51.42 items per minute (0.857 items/s, MICRO.md 13.1) |
| `level-9` | belt run over a barrier of water with an underground hop, bends, walls | complete | 51.42 items per minute |
| `level-10` ... `level-15`, `level-F1`, `level-F2` | | **stubs**: `make_level` raises `NotImplementedError` with the reason (section 5) | |

The ladder's gates ("90 % of episodes with the complete chain", "80 % of the oracle's flow") are **success rates over episodes**, computed
with `level.success(value)` / `level.success_rate(values)` on episodes played with `k=None` (section 2, "Success and gates"): wave 1 gates are
90 % for 3u, 4 and 5 and 80 % for 8 band A.  They are judged on the oracle and the learner (slices C, D).  What this slice defines is the
number to be judged: the reward of a level is the measure divided by the arena's ideal, so **reward / `scale` is the fraction of the ideal**,
and `scale` is 1.0 everywhere except level 3u.  Because values are whole items, a perfect layout reads 0.96 of the ideal at level 4: do not
gate on `reward >= 0.9 * ideal` per episode.

## 2. Common design

**Reward.**  The game's own outcome in the reward window, `RewardSpec(source, item, scale=1.0)`: plates stored in the agent's chests
(`stored`: levels 3u, 4, 5), plates smelted by furnaces (`smelted`: level 6), items per minute that reached the sink chest (`flow`:
levels 7, 8, 9).  `reward = scale * value / ideal`.  There is no shaping term: `cost_weight` is 0 and `cost` is empty.  Anything that is
added later must be labelled "shaped" and be off by default (docs/LEARNED_LOGISTICS.md 4.2).  The `ideal` is stored per arena in
`EpisodeBatch.ideal`; it is the same in every arena of a level, because the generators vary geometry and not speeds.

**Scheduled runs and the window.**  Game time passes only in the runs and in the window.  Every level has a warm-up run after the
last placement step (300 ticks for the chain levels, 600 for the belt levels, 3000 for level 6) so that the layout is in steady state
when the window opens, and one observation run about two thirds into the episode (levels 5 to 9; not at level 3u, which uses `ghost_revive`, and not at level 4, whose layout is fully visible in the geometry planes) that
refreshes the status, fill and content planes.  The reward counts only the final window (3600 ticks, 6000 for level 6).  A run scheduled at the
last step happens even if every arena said `done` earlier (MICRO.md 12.10).

**Power and fuel.**  Free power until steam is taught (LEDGER, "free power in the training arenas"): an `electric-energy-interface`
with `role="source"` (100 MW) and small poles, as scenery.  Levels 4, 6, 7 use a pole lattice that covers the whole arena; level 5 puts the
source on the arena edge and the agent carries the power with poles; levels 8 and 9 put a pole and a source beside each of the two scenery
inserters.  Fuel for burner machines is free (`free_fuel=True`: 5 coal in every burner entity) in every level but 6.  Level 6 sets
`free_fuel=False`; the furnace's pre-load is a layout item.

**Vocabularies and action layouts.**  `STAGE1` (inserter, stone furnace, wooden chest, electric mining drill, small pole) for levels 4, 5
and 6 (the action layout is identical, unused entities have inventory 0); `BELTS` (belt, underground belt, splitter) for levels 8, 9 and,
as the first three entries, 7 (the belt channels have the same indices in 7, 8 and 9).  Level 3u keeps the old level's vocabulary
(burner drill, furnace, burner inserter, wooden chest) and its action layout (without `remove`).

**Scenery that is not in a vocabulary.**  Sources and obstacles are `iron-chest` (the agent's chests are `wooden-chest`, so the
`occ:wooden-chest` plane shows only what the agent built); poles, the free source, inserters of the sink side and the boiler are listed in
`TaskSpec.layout_entities`, which sets the arena gap (a small pole reaches 7.5 tiles: gap 9 for every level except 3u).  Scenery shows in
the `fixed` plane only, so **what the skill must connect to is marked by goal planes** (section 3 lists them per level).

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
  scored, however old the batch.  The history check is the fallback and does not know which batch the values came from.  **Recipe for slice D after training with `k`:** `level.set_k(None)`, then call `env.reset()` (it replaces the batch the automatic reset queued under the old `k`), and score only episodes that finished after that reset; prefer `success_rate(values, batch=...)` with the batch (or `level.history` record) the values came from.  The history fallback cannot see values pooled from earlier batches.  With `batch=`, `len(values)` must equal the batch's number of arenas.  *Fallback counter:* without `batch=`, once an assisted batch has ever been generated, `success` and `success_rate` also refuse more values than the **clean count**: the arenas generated (the level sees `generate` calls, not episodes) in unassisted batches after the last assisted batch, minus the most recent batch (which may be the one the automatic reset queued, whose episodes cannot have finished).  The episode-level `assisted` flag in `info["episodes"]` (section 6 item 17, slice A's file) is the real fix; until then a caller who passes the wrong clean batch for assisted values cannot be caught.  The prefix is a scaffold: off by default, removed when the schedule reaches the
  full task.  It is never the policy and never an evaluation input.  Episodes of a run that had `k` set (any `assisted` batch) are labelled
  prefix-assisted and are not mixed into an evaluation.
* **Source.**  The generator's own solution (owned by this slice) is the reverse-curriculum source, by the project manager's ruling, instead of
  waiting for slice C's oracle.  Slice C's oracle stays the independent reference that the gates are measured against.

**Success and gates.**  Values are whole items (plates stored or smelted, items counted in a window), so a perfect layout reads 18 of 18.75
at level 4, 19 at level 5, 31 at level 6, 30 at level 7 and 51 or 52 of 51.42 on the belt levels (one run of 24 to 768 arenas shows exactly
these).  `level.success(value)` is true at or above **`floor(ideal) - 1`**: 13 (3u), 17 (4), 17 (5), 30 (6), 29 (7), 50 (8a, 8b, 9); one item of slack for the
quantisation of the window, so a layout that works always passes and one that loses a third of the window does not.  The wave 1 gates (90 % for 3u, 4, 5;
80 % for 8 band A) are success **rates** over episodes: `level.success_rate(values)` with `k=None`.  `level.gate_ready` is `False` at level
6, whose `success_rate` raises (section 3.4).  docs/LEARNED_LOGISTICS.md is not changed here; its sentence on the gate measure (the per-episode "reward >= 0.9 x
ideal" style test, if it states one) should say "success rate with `level.success`, at or above floor(ideal) - 1, `k=None`".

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
*What is not.*  The ladder's measure is "the share of the window in which the furnace is working and the boiler's fuel inventory is not
empty".  `RewardSpec` has no such source (MICRO.md "Left for later"), so (1) **a layout that feeds only the furnace scores like one that
feeds both**, and (2) the share of the window is not counted: only whether plates were made.  `Level6.share_of_window` is the stub and raises
`NotImplementedError`.  `Level6.fuel_report(spec, final_obs)` is a diagnostic for evaluation, not a reward: whether the furnace holds coal (the
`item:coal` plane) and whether the boiler is fuelled; the interface has no item plane for boilers, so the boiler's game status stands in
(`no_fuel` reads in the `st:no_power` group, `no_input_fluid` of a fuelled boiler in `st:waiting`; checked in the game).  *Builds on* 4.
*Gate readiness: NOT gate-ready* (`Level6.gate_ready = False`; `success_rate` raises).  The measured part is one inserter from the coal chest into
the furnace, mechanically the first inserter of level 4; the new skill, feeding the boiler, is invisible to the reward (a random policy
scores full in 0.72 % of arenas, and only 2 of those 22 also fed the boiler, Opus review).  What would make it ready: a reward source that
covers the boiler (the share-of-window source slice A is to add) or a "boiler fuelled at the end of the window" outcome.  The reward is
not multiplied by anything in the meantime.  The solution lists the boiler's inserter first and the furnace's last (`k = 1` leaves the measured feed to the policy).  Level 6 is the first
thing trained in wave 2 and is not a wave 1 gate.

### 3.5 `level-7`: mining onto a belt

*Task.*  An iron-ore patch, and a sink (a scenery electric inserter and a sink chest; goal plane 0 marks the belt tile the inserter picks from).
The agent places one electric mining drill on the ore and lays the belt from the drill's drop tile to that tile.  *Generation.*  16 x 16 arena; the
drill (canonical: facing east), the generator's route (a monotone staircase of 3 to 8 steps from the drill's drop tile to the sink tile: 4 to 9 belts; the drill is part of the solution), the sink
side, rotation and mirror are random; ore patch as in level 5; the pole lattice, free source and 0 to 2 obstacles as in level 4.  The generator
rejects an arena in which any drill position with ore in its mining area could drop onto the sink's pickup tile, its inserter or its chest
(otherwise the drill itself would be the belt).  *Vocabulary* the three belt entities, then the drill; *inventory* 1 drill and 14 belts (a drill
at the far side of the patch needs more belts than the generator's route); 16 steps; runs 300 after step 10 and 600 after step 16; window 3600.
*Measure.*  Iron ore per minute that arrived in the sink chest (`flow` of `iron-ore`), ideal 3600 / 120 = 30 per minute: the drill's rate (mining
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
bends); the sink inserter stands on any free side of `T`; rotation, mirror and offset are random.  The two inserters are electric, each with a pole
beside it and a free source in the pole's supply area (scenery, placed without looking at the route; the shortest route needs `distance + 1` belts, or more when the scenery stands in the way).
**Obstacles: off** (the only scenery is the power rig), in the sense that the shortest run is the Manhattan distance + 1 in most arenas; runs with real
obstacles belong to level 9.  **The band names the demanded run.**  Definition (code: `Level8._arena`, `shortest_runs`): the *demanded run* of an
arena is the fewest belts of any route from `P` to `T` around everything that stands, minus 1 (so the Manhattan distance when nothing is in
the way).  The rigs are placed first, ignoring the sampled staircase; if one stands on it the solution is the shortest route round it; **an arena
whose demanded run lies outside the band (3 to 6, or 7 to 10) is resampled** (`enforce_band`, on by default).  Measured over 2000 arenas (seed 7):
band A demanded runs 3: 515, 4: 514, 5: 470, 6: 501; band B 7: 474, 8: 454, 9: 526, 10: 546 (all inside the band).  The share resampled is 10.4 %
(A) and 5.8 % (B).  Without the rule the demanded run spanned 3 to 11 (A, 8.6 % beyond 6; the longest arenas had zero step slack) and 7 to 14 (B).
With it: at most 7 belts of 12 steps at band A (step slack at least 5) and at most 11 belts of 20 at band B (slack at least 9).  A remaining
detour (the demanded run above the Manhattan distance) is 2.9 % (A) and 4.2 % (B) of the arenas, always inside the band.  **Bias of the
resampling:** it removes the arenas in which the scenery forced a long detour, so scenery near the straight line between the ends is slightly
rarer: the mean number of rig tiles within 1.5 tiles of the segment `P`-`T` is 3.35 with the rule and 3.68 without it at band A (-9 %), 3.79
against 3.86 at band B (-2 %).  Inventory (12 or 20 belts) covers the longest run.  Band A: 16 x 16, 12 steps, runs 300 after step 8 and 600 after step 12; band B: 24 x 24,
20 steps, runs 300 after step 13 and 600 after step 20 (the ladder's "8 - 24 placements, window 16 - 24"); inventory: belts equal to the steps;
undergrounds and splitters are in the vocabulary with inventory 0 (one action layout with level 9); window 3600.  *Measure.*  Plates per
minute in the sink chest (`flow`), ideal = one inserter: `60 * min(source inserter, sink inserter)` = 60 * 0.857 = **51.42** per minute (MICRO.md
13.1: 0.857 items/s for the basic inserter; the yellow belt's 15 items/s, 7.5 per lane, is never the bottleneck).  The sink inserter saturates the measure, so it
reads 1 as soon as plates arrive without a gap.  *Builds on* 4; band A is trained without level 7.

### 3.7 `level-9`: the belt run over a barrier

*Task.*  As level 8, with a strip of water 1 - 4 tiles wide across the whole arena between source and sink (so there is no way around it:
the only route is one underground pair; the prototype's `max_distance` is 5, so 4 tiles of gap at most, and the generator reads it from the dump),
bends on both sides, and 0 to 3 scenery walls (lines of 2 - 4 chests).  24 x 24 arena, 32 steps, inventory 32 belts and 4 underground belts
(entrance and exit are two `underground-belt` placements with variants `input` and `output` and the same direction), runs 300 ticks after step 21
and 600 after step 32; window 3600; the same source, sink, power rig, goal planes, measure and ideal as level 8.  *Builds on* 8.
*Hop and shortcut check* (1000 arenas, an independent search with hops, hop cost 8 belts): **the hop cannot be avoided** (0 arenas have a route without an
underground pair: the strip spans the arena in every orientation) and **cannot be shortened** below the strip's width (the pair spans the whole strip; a pair may span up to 4 tiles).
One pair is enough in 999 of 1000 arenas.  The generator's route is a shortest route in 40 % of the arenas and longer than needed in 60 % (it
crosses at a random row `ye`, so it may bend away and back; mean 13.4 pieces against 11.5 for the cheapest route; a search that treats a
hop as two pieces and lets hops over land save belts finds 8.7 on average).  `level.shortest_runs(batch, hop_cost=8)` returns the cheapest
route's pieces.  The scenery walls are placed without looking at the route; if a wall stands on it, the solution is the cheapest route round it with the hop.
## 4. What slice C (oracles and baselines) must know

* **Read the observation, not `level.solutions`.**  The solutions are the generator's ground truth for tests and the curriculum.
* **Conventions.**  An inserter's direction label is its *pickup* side (an inserter facing west picks from the west and drops to the east);
  `spec.pickup_tile` / `spec.drop_tile` give both tiles.  A drill's direction is the side it drops on.  A belt's direction is where it moves
  items.  The last belt of a finished run reads *open* in `open_belt` (no belt after it): it is the belt that ends at the sink inserter.
  An underground pair is two placements, `variant="input"` and `"output"`, same direction; the exit pushes straight on.
* **Goal planes** (what the skill connects to; scenery shows only in `fixed`, with the poles, obstacles and the power rig):

| level | goal:0 | goal:1 | goal:2 |
|---|---|---|---|
| 3u | none (no goal plane, as the old level) | | |
| 4 | the ore chest | | |
| 5 | the 2 x 2 free source | | |
| 6 | the coal chest | the furnace's 4 tiles | the boiler's 6 tiles |
| 7 | the belt tile the sink inserter picks from | | |
| 8a, 8b, 9 | `P`: the tile the source inserter drops on (the belt starts here) | `T`: the tile the sink inserter picks from (the belt ends here) | |

* **Build rules.**  New levels use `build_check="manual"`: a drill only over ore, nothing on an occupied tile; remove-and-place is the
  only way to change a placed entity.  Level 3u uses `ghost_revive` (no scheduled run, so nothing goes stale).
* **Level 4, 6, 7: poles are scenery** (a lattice): the agent places none; **level 5**: the agent places poles; the supply area of a small pole is
  5 x 5 tiles (`supply_area_distance` 2.5), wire reach 7.5 (measure from tile centres), and the source must lie inside a pole's supply area.
* **The ideal is the same in every arena of a level**; the reward is `scale * value / ideal` and `value` is in `info["episodes"][i]["value"]`.
  Count episodes from `info["episodes"]`, not from steps (an episode ends early when every arena has said `done`).
* **Level 6:** feeding the furnace alone already scores 1.0; an oracle that also feeds the boiler is scored by the same measure (MICRO_LEVELS
  3.4).  `Level6.fuel_report` is the evaluation-side check.
* **Free-run layouts:** `level.solutions[i]` lists, in production order, what a perfect episode places: 4 entities (level 3u), 4 (level 4),
  up to 10 by construction, 5 to 8 observed in 1000 arenas (level 5: cell, a cell pole and up to 5 carrying poles; 1 to 4 poles observed), 2 (level 6), 4 to 9 belts plus a drill (level 7), `distance + 1` belts (8), up to
  30 belts and the underground pair (9).

## 5. Stubs: levels the interface cannot express (wave 1 slice B)

`make_level(name)` raises `NotImplementedError("<name>: <reason>")` and `micro_levels.STUBS` holds the reasons.  Nothing is faked.

| level | missing piece |
|---|---|
| `level-10` merge and split | the measure is the *lower* of two flows (two sources into one sink, one source into two sinks) but `RewardSpec` `flow` sums all sink chests, so a layout that connects one source, or fills one sink, scores the same as a complete one; per-sink counters are missing.  The merge also needs per-source attribution (two sources carry the same item into one sink), and one sink inserter caps the flow at about 51 per minute, so the merge's ideal needs a faster sink or two sink inserters |
| `level-11` CONNECT / EXTEND | an arena up to 64 x 64 seen through a re-centring 32 x 32 window; the arena engine has arena size = window size (at most 32) (MICRO.md 12.10, "Arenas larger than the window") |
| `level-12`, `level-13`, `level-15` assemblers | no recipe: `Placement` has none, no action carries one and there is no recipe plane, so an assembler cannot be told what to make or be observed making it |
| `level-14` furnace column | expressible in part (furnaces take no recipe), but it builds on levels 10 and 12 (stubs) and its second measure, the share of furnaces working, has no reward source.  It also lacks a training-level belt source: the feeder rig is excluded from training by design, and one chest inserter at 0.857/s cannot feed 4 to 8 furnaces that need 1.25 to 2.5 ore/s |
| `level-F1` steam power | the measure is electric energy delivered (kW) to a consumer; `RewardSpec` has no such source.  (The engine can place the pump, boiler, engines and pipes, and the `powered` plane reads real generators; nothing counts delivered energy.) |
| `level-F2` refinery | no recipe (as above) and "no product backing up for 5 minutes" needs a share-of-window source |

Level 6's measure is implemented in part (3.4), not stubbed.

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
   level 5); local rigs at levels 8 and 9.  The ladder says only "the arena is covered by a power supply".
6. **Scenery chests are `iron-chest`**, the agent's `wooden-chest`, so that the `occ:` plane of the agent's own chest is clean.
7. **Level 5's ideal** is the slower of furnace and drill, 192 ticks per plate; level 4's is the furnace (same number).  The window holds 18.75
   periods, so a perfect layout stores 18 or 19 plates (checked in the game); the reference's mean is within 5 % of the ideal for that reason.
8. **Level 6** takes the plates-smelted measure only (3.4) and a 6000-tick window; its pre-load is one coal and one stack of ore.
9. **Level 7's inventory** has 14 belts and 16 steps; level 9's route is at most 30 pieces long.
10. **The cost term is off** (`cost_weight=0`): no raw-material weights are defined here; the ladder's "minus a cost term" can be switched on by
    passing `RewardSpec` weights from `GameData` in a later change.
11. **The reverse curriculum** puts the solution entities in production order (source side first); `k` counts entities, poles included.
16. **Remaining mild hints, documented limits.**  (a) The sink inserter and its chest are still chosen off the sampled route (they sit beside the
    target tile; a weak hint next to `T`).  (b) Levels 4 to 7 still place their obstacles around the placed chain (item 13).
17. **Requested follow-up for slice A's file:** an episode-level `assisted` flag in `info["episodes"]` (set from the arena's prefix), which would make the
    history guard of section 2 unnecessary; the generator already knows `prefix_len` per arena.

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
| `level-8a` | 51.29 | 51 | 51.42 | 0.998 |
| `level-8b` | 51.42 | 51 | 51.42 | 1.000 |
| `level-9` | 51.54 | 51 | 51.42 | 1.002 |

Every level also has: do-nothing scores 0; the half-solutions and tricks listed with each level score 0 (ore or belts that stop short,
a missing sink, ore in the agent's chest); the generator's own solution, as a reverse-curriculum prefix at every `k` tested, is valid under the
mask and scores like the full solution.

**Reference means** above are from the first measurement run (before the review fixes: scenery independent of the route, level 6 order); the game tests assert the same
thresholds after it (level 9 reference 51 to 52, every level's do-nothing 0, every level's `k = 1` do-nothing 0).

**Speed** (Opus review, 1 x 256 arenas, the PC at about 94 % load, one pass each; episodes per second with the solution policy / with a random policy), well below the 450 to 1100 expected:

| level | solution policy | random policy |
|---|---|---|
| 3u | 764 / 846 | 631 |
| 4 | 221 / 226 | 179 |
| 5 | 176 / 183 | 135 |
| 6 | 122 / 121 | 97 |
| 7 | 106 / 100 | 74 |
| 8a | 195 / 149 | 101 |
| 8b | 108 / 111 | 63 |
| 9 | 41 / 42 | 29 |

(two numbers = two passes.)  The game run is the cost (level 4 about 4000 game ticks/s against about 20000 for 3u), and every slow level has an electric
network; the cause is not isolated and is being investigated in slice A's files.

**Electric rig per arena** (400 arenas, entities of the layout plus the solution; "consumers" are electric machines that draw power):

| level | free sources (`electric-energy-interface`) | small poles | powered consumers | could it use fewer without changing the task? |
|---|---|---|---|---|
| 3u | 0 | 0 | 0 (burner entities) | nothing to remove |
| 4 | 1 | 9 (lattice, 12 x 12) | 2 inserters | no: the lattice is the task's "the arena is covered by a power supply"; fewer poles leave tiles unpowered |
| 5 | 1 | 2.3 on average (1 to 4 placed by the agent plus the source's pole) | drill + inserter | no: the poles are the skill |
| 6 | 1 | 9 (lattice, 12 x 12) | 2 inserters (furnace and boiler feed) | as level 4 |
| 7 | 1 | 16 (lattice, 16 x 16) | drill + sink inserter | as level 4 |
| 8a, 8b | 2 | 2 | 2 inserters (scenery) | yes: one source for both inserters (a second pole joins the first's network); or burner inserters in the fixed rig (no source, no poles), which changes the ideal to 47.4 per minute (0.790 items/s) and what the picture shows, so it was not tried |
| 9 | 2 | 2 | 2 inserters (scenery) | as 8 |

**Speed experiment** (level 8a, `Level8(shared_source=True)`: one free source and its pole for the source-side inserter, a second pole beside the
sink inserter within wire reach of the first; the task, ideal, measure and arenas' geometry are otherwise the same; off by default).  1 x 256 arenas, a do-nothing
episode (4 to 12 steps of `done`, the runs and the window), 3 rounds of 3 resets of 256 interleaved with the unchanged level, the game lock held:
unchanged 133.7, 131.5, 134.3 (mean 133.2 episodes/s); shared source 150.8, 149.7, 142.6 (mean 147.7).  **A gain of 11 %**, from one source and one
pole fewer per arena (2 sources and 2 poles became 1 and 2): the electric network is a cost, but not the main one.  The option is not used by default
because it would change the pictures the networks see (a task detail), and it is left for slice A's investigation to decide.

Test counts: pure (`-m "not factorio"`) 186 before, 213 after (27 new); game (`-m factorio`) 86 before, 95 after (9 new tests, all passed in
one run of the full suite).  Nothing under `-m "not factorio"` constructs a `FactorioInstance`.
