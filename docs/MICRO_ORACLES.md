# Oracles, random baselines and demonstrations of the curriculum levels (wave 1, slice C)

`factorio_rl/envs/micro_oracles.py` holds one **scripted oracle** per complete level of `docs/MICRO_LEVELS.md` (`level-3u`, `-4`, `-5`, `-6`,
`-7`, `-8a`, `-8b`, `-9`), the **official random policy**, a runner that scores either on a level, and a **demonstration recorder**.
`scripts/micro_baselines.py --arena-levels ...` prints and stores the numbers below.

**ORACLE ONLY.**  The oracles are measuring instruments (the independent reference that the gates are measured against) and demonstration
sources (for behaviour cloning with a KL leash, docs/LEARNED_LOGISTICS.md 4.2).  They are never the policy, and nothing in this module, in the numbers
below or in a demonstration file may be presented as something the agent learned.  The label `ORACLE ONLY` is in the module docstring, on every
oracle (`oracle.label`), in the baselines output and in every demonstration shard.

## 1. What an oracle reads

`Oracle(spec)` is built from an `ArenaSpec`, the public task description (vocabulary, inventory counts, planes, geometry from the data dump).  It is
a function `act(obs, mask) -> actions` over the batch, like a policy.  It never receives the level, `level.solutions`, `level.history`,
`level.prefix_len`, the batch, the ideal or the layout.  `tests/test_micro_oracles.py` checks this three ways: the classes' code mentions none of
those names (an AST test), the same actions come out when the level's hidden attributes and the batch's arrays are replaced by traps that raise on
access, and the game tests run every oracle with the level's `solutions`, `history`, `prefix_len` and `assisted` replaced by traps during `act`.

* **Legality** is read from the mask (`mask[channel * H * W + y * W + x]`, which already holds the game's `can_place_entity` answer under the
  task's build rules, the inventory and the lock).  The oracle adds only one rule of its own: two entities of its plan must not share a tile.
  Entities are found by `EntityInfo.kind` of the vocabulary (the one drill, furnace, inserter, chest, pole, belt, underground belt), never by hard-coded
  names; footprints, pickup and drop tiles come from `ArenaSpec`; the pole's supply area and wire reach, the underground belt's maximum distance and the
  drill's mining radius and mining time come from the prototypes (`entity_info`, `entity_reach`, `task_numbers`).
* **Goal planes** name what must be connected (level 4: ore chest; 5: the free source; 6: chest, furnace, boiler; 7: the sink's pickup tile;
  8, 9: `P` and `T`).  Rig, scenery and the electric or burner nature of a fixed inserter are never read: the belt oracles depend only on the two goal planes and on what the
  mask leaves free, so they work with the electric rig and with the burner rig that another agent is moving levels 8a, 8b and 9 to.  Ideals,
  thresholds, vocabulary and plane names are read from the spec or the level object at run time (`level.success`, `level.ideal`).
* **Planning moment.**  The plan of an arena is made at the first step (the `time` plane reads 1.0) from that arena's planes and mask, and is
  played one placement per step, then `done` (the plan is the scripted agent's memory, as a recurrent policy's state would be).  `oracle.reasons[i]`
  holds why an arena got no plan (it then says `done` every step), `oracle.notes[i]` what it could not do (level 6's boiler),
  `oracle.plan_lengths[i]` the number of placements, `oracle.invalid_plan_actions` the number of planned actions the mask forbids (a bug; 0 in every run).
* **Only from an empty arena.**  The reverse curriculum's prefix is not supported: an arena in which the mask offers `remove` (which it does only for
  entities the agent itself placed) is reported "prefix-assisted" and not planned (such an arena resets the oracle's per-plan note and optimality flag before it returns, so it reports nothing of the arena planned just before it: issue 21, T8); so is an arena of a level without a remove channel (3u) in which an `occ:` plane lights a tile that is not `fixed` (`Oracle._agent_built`).  The `occ:` planes alone do not say who built a tile: scenery of a vocabulary type
  (the pole lattice of levels 4, 6 and 7, level 6's furnace) also lights them; agent-built is `occ` AND NOT `fixed` (the mod writes `fixed` for every non-agent entity and never for an agent one), and the remove channel says the same directly (finding 1, section 5).  The oracle is for the unassisted task, which is what the gates measure.

**No hidden state, structurally.**  The oracle has no level object in hand: it is built from an `ArenaSpec` and gets only `obs` and `mask`, so it cannot read hidden state.  The AST test and the trap tests are tripwires that
would catch an accidental use of the names above, but they would miss a level rebuilt from the registry inside the oracle; the guarantee is the constructor's signature and review of the module's imports.

## 2. The oracles, level by level

| level | what the oracle does | placements | optimal? |
|---|---|---|---|
| `level-3u` | burner drill on the richest ore it can stand on (ore summed over the drill's mining area from the `ore` plane), furnace on the drop tile, burner inserter that takes from the furnace, chest on the inserter's drop tile | 4 | yes: all four are needed |
| `level-4` | from the ore chest (goal 0): inserter taking from it, furnace on its drop tile, inserter taking from the furnace, chest on its drop tile; inserter tiles must be powered where the observation shows power | 4 | yes |
| `level-5` | over every legal drill site and direction, furnace on the drop tile, inserter and chest on the furnace, and the fewest small poles that join the free source (goal 0) to the drill and the inserter (`PoleNet`: exact three-terminal search over the prototype's supply area and wire reach), best first by a lower bound on the poles; drill sites with ore for the whole episode (prototype mining time, scheduled runs plus window) come first; poles, chest, inserter, furnace, drill | 4 + poles | yes, among drill sites with enough ore |
| `level-6` | the whole task: one inserter from the coal chest into the furnace and one into the boiler (furnace first); `notes` says so when the boiler cannot be fed by a second inserter.  Unchanged by slice T: under `measure='share'` the same plan scores 1.0 | 2 | yes while both feeds fit; on the one-inserter fallback (boiler not reachable) the plan of that arena is not optimal: `oracle.optimal` is False after a call in which any arena's plan fell back and True again after a call whose plans all are optimal (issue 15: it used to be set False for the life of the object; `_arena_optimal` holds it per arena) |
| `level-12a` | from the plate chest (goal 0): an inserter taking from it, the assembling machine on its drop tile (the machine placement that keeps a free side for the output is searched with `machine_options`, over the mask and the `fixed`/`occ` planes), an inserter taking from the machine, a chest on its drop tile; inserter tiles powered where the observation shows power.  Reads the planes and the mask only: not `level.solutions`, not the recipe (the task sets it; the `recipe:iron-gear-wheel` plane shows it) | 4 | yes: all four are needed |
| `level-7` | over every legal drill site and direction in the mask, the shortest belt run from the drop tile to the sink's pickup tile around everything and around the drill; fewest belts, then most ore; drill, then belts from the drop tile to the sink | 1 + belts | yes, among sites with enough ore |
| `level-8a`, `-8b` | Dijkstra over (tile, heading) from `P` to `T`; the last belt's heading is the arrival heading unless that feeds the run into itself | belts | yes |
| `level-9` | the same search with underground pairs as a move of 2 to `max_distance` tiles (from the prototype), at most `inventory // 2` pairs; `hop_cost=1` (default) minimises placements and so also hops over land where that saves belts, `hop_cost=8` mimics `Level.shortest_runs` (hops only where they save a detour); the run is checked not to stand on one tile twice and no underground may run under another of the same axis | pieces | yes for `hop_cost=1` |

"Optimal" means the fewest placements of any layout that solves the arena under the model the oracle searches (a connected chain of the level's
entities); it is the oracle's own claim, tested against `level.shortest_runs` on synthetic observations (levels 7, 8a, 8b equal in at least 95 % of arenas, never longer; level 9 never longer than the
`hop_cost=8` search), not a proof.  "Merely correct" applies to nothing here, with the caveats of section 5.

## 3. The random policy (official)

`RandomPolicy(spec, seed)`: per arena and step, **uniform over the placement actions the mask allows** (every legal entity, direction and anchor is
one action, equally likely; an action index, not a channel, is what is drawn), **`remove` is never chosen**, and **`done` is chosen only when no
placement is legal** (inventory spent or no free ground).  It therefore places until the steps or the inventory run out.  The arenas of one seed
(`np.random.default_rng(seed)` through `level.generate`) are the same for the oracle and the random policy of a run.

## 4. Baselines

Command (one run, seed 0; oracle episodes seed 1 for both policies):

```
python scripts/micro_baselines.py --arena-levels level-3u level-4 level-5 level-6 level-7 level-8a level-8b level-9 \
    --oracle-arenas 2048 --random-arenas 16384 --arenas 256 --instances 4 --compare --json runs/micro_baselines_arena.json
```

Arena counts: 2 048 oracle and 16 384 random episodes per level (2 and 16 batches of 1 024 arenas), unassisted (`k=None`),
success counted with `level.success(value, batch=batch)` (at or above `floor(ideal) - 1`).  Code: oracle commit 979a467 on `wave1-slice-C`.  **Two measurement states.**  Levels 3u to 7: measured
before the merge of origin/Yunushans_Branch 41d7d9d (4 servers x 256 arenas, ids 30 - 33); their levels are bit for bit unchanged by it.  Levels 8a, 8b and 9: **measured after** that merge
(the fixed rig is burner inserters with free fuel, ideal 47.4, success floor 46, no scenery at level 8; command: `--arena-levels level-8a level-8b level-9 --oracle-arenas 2048 --random-arenas 16384 --arenas 128 --instances 8
--compare`, 8 servers x 128 arenas, ids 30 - 37).  The earlier electric-rig numbers for those three levels (oracle 51.450 / 51.500 / 51.448, success 2048 / 2048 each, random 0 of 16384 each, oracle 5.50 / 9.54 / 9.24 placements) are superseded; the oracle
code was not changed for the new rig, which is the point of reading everything from the goal planes and the mask.  A single run is a point result.  Speeds are **measured on a shared, loaded PC** (other agents' servers and test suites running; the whole loop is timed, level generation, oracle planning and the
game included).

| level | ideal | oracle value (mean; whole run) | oracle success | random success (count) | random values | oracle placements (generator's) | oracle eps/s | random eps/s |
|---|---|---|---|---|---|---|---|---|
| `level-3u` | 14 | 14.000 (14 in all) | 2048 / 2048 | 0 / 16384 (95 % CI up to 0.023 %) | 0 in all | 4.00 (4.00) | 537 | 675 |
| `level-4` | 18.75 | 18.000 (18 in all) | 2048 / 2048 | 0 / 16384 | 0 in all | 4.00 (4.00) | 314 | 306 |
| `level-5` | 18.75 | 19.000 (19 in all) | 2048 / 2048 | 0 / 16384 | 0 in all | 5.34 (6.33) | 63 (planning 26 s of 32 s) | 268 |
| `level-6` | 31.25 | 31.000 (31 in all) | **not gate-ready, none computed** | not computed; 103 of 16384 (0.629 %) score 31 | 0: 16281, 31: 103 | 2.00 (2.00) | 213 | 204 |
| `level-7` | 30 | 30.000 (30 in all) | 2048 / 2048 | 0 / 16384 | 0 in all | 4.64 (8.75); belts 3.64 against `shortest_runs` 3.64 | 107 | 122 |
| `level-8a` | 47.4 | 47.421 (47: 1185, 48: 863) | 2048 / 2048 | 0 / 16384 | 0 in all | 5.50 (5.50); `shortest_runs` 5.50 | 566 | 365 |
| `level-8b` | 47.4 | 47.401 (47: 1226, 48: 822) | 2048 / 2048 | 0 / 16384 | 0 in all | 9.45 (9.45); `shortest_runs` 9.45 | 153 | 160 |
| `level-9` | 47.4 | 47.392 (47: 1245, 48: 803) | 2048 / 2048 | 0 / 16384 | 0 in all | 9.09 (14.02); `shortest_runs` (hop cost 8) 11.31 | 38.5 (planning 23 s of 53 s) | 79 |

Level 6, labelled **not gate-ready**: the oracle feeds the furnace **and** the boiler; the reward is plates smelted (31 of 31.25, in all 2 048) and
`Level6.fuel_report` on the final observation reads furnace fuelled 100.000 % and boiler fuelled 100.000 % (diagnostic).  Of the random policy's 16 384 episodes, `fuel_report` reads furnace fuelled in 0.629 % and boiler fuelled in 0.629 % (equal rates), against 103 full scores (0.629 %).  The reviewer's own measurement (a point result): two random draws of 2 048 arenas (arena seeds 1 and 4444) gave 18 and 11 full scores; every full score had the furnace fuelled and the boiler not, and
the furnace-fed and boiler-fed sets never overlapped.  So the `fuel_report` rates above should not be read as "the same arenas"; the measure cannot see the boiler.

**Invalid actions: 0 in every episode of every run, oracle and random** (the random policy samples from the mask).  **Oracle failures: none** in 2 048 arenas at any level (no
arena was unsolvable, no oracle limitation met, no arena planned with a reason).  Level 9 speed: oracle planning is about 23 s of 53 s (Python Dijkstra over hop states; 11 ms an arena).  Every random policy episode places until the inventory or the steps end (level 7: 15 of 16 steps, 14 belts and the drill).

**Slice T additions (ORACLE ONLY, unassisted, `k=None`, arena seed 1, 2048 oracle episodes and 16384 random episodes per row, one run each on a loaded PC, instance ids 40 to 43, the `meas_new` scratch run: a point result, not a rate over runs).**

| level | ideal | oracle value | oracle success (floor) | random success | random values | do nothing | oracle placements |
|---|---|---|---|---|---|---|---|
| `level-6` default measure (unchanged) | 31.25 | 31.000 (31 in all) | not computed (not gate-ready) | not computed; 103 of 16384 (0.629 %) score 31, all 103 fed the furnace only | 0: 16281, 31: 103 | 0 in 1024 | 2.00 |
| `level-6` `measure='share'` | 1.0 | 1.000 (1.0 in all) | 2048 / 2048 (0.95) | 0 / 16384 | 0 in all | 0 in 1024 | 2.00 |
| `level-12a` | 25.71 | 26.000 (26 in all) | 2048 / 2048 (24) | 0 / 16384 | 0 in all | 0 in 1024 | 4.00 |

Level 6 under the share measure is gate-ready: the random policy that scored full 103 times by feeding the furnace alone scores 0 in all 16384, because
the boiler's fuel is in the product of the sampled conditions (MICRO.md 12.11).  Level 12a's oracle is 26 gears against an ideal of 25.71 (whole items; the one above is a constant offset from items already buffered at the mark, not a rounding effect: the reviewer's 12000-tick run, a point
result, gave 86 against 85.7 in every arena, 0.43 gears/s = 0.86 plates/s).  Invalid actions 0 in every run.  `micro_baselines.py` was not changed (not an owned file); these rows come from a
scratch driver that uses `Level12aOracle`, `Level6Oracle` and `RandomPolicy` as the runner does.

## 5. Findings

**Pending re-measurement (level 9).**  The level 9 generator fix (its reference solutions could contain a belt loop) has merged (slice R2, docs/LEDGER.md 2026-12-02, which records the generator's output as bit-identical for the arenas it already drew).  The generator-side numbers (level 9's 14.02 placements, `shortest_runs` 11.31) and the level 9 row were not re-measured after it; nothing in them is expected to change, but that is the ledger's statement, not a new run.  The oracle-side numbers (values, success, placements, invalid actions) depend only on the goal planes and the mask.

1. **The `occ:` planes show scenery of a vocabulary type**: the pole lattice of levels 4, 6 and 7 and level 6's furnace light `occ:small-electric-pole` / `occ:stone-furnace` at step 0.  This is an error in
   docs/MICRO_LEVELS.md section 3 ("scenery shows only in `fixed`"; another builder is correcting that file), not a loss of information: the mod writes `fixed` for every non-agent entity and never for an agent one, so
   agent-built is exactly `occ` AND NOT `fixed` (the reviewer measured level 4 at step 0: 576 `occ` tiles, all 576 also `fixed`), and the mask's `remove` channel (which the oracle uses) says the same.  A policy that reads `occ:` as "mine" without `fixed` is wrong.
2. **Level 7 trains a shorter task than its generator** (as docs/MICRO_LEVELS.md already measures): the oracle needs 3.64 belts on average against the generator's route of 7.75 belts.  The oracle equals `level.shortest_runs` in belts: 3.64 and 3.64.
3. **At levels 8a and 8b the generator's route is already a shortest route** (5.50 and 9.45 placements after the rig change, equal to the oracle's and `shortest_runs`): the arenas leave no shorter solution.
4. **Level 9**: the oracle needs 9.09 pieces, the generator's solution 14.02 and the `hop_cost=8` search 11.31; the fewest-placement route also hops over land where an underground saves belts (inventory: two pairs).  Use `--hop-cost 8` for demonstrations that hop only where a barrier forces it.
5. **Level 5**: the oracle uses fewer poles than the generator's solution (placements 5.34 against 6.33).
6. **Random policy at level 6** scores full in 0.63 % of arenas (103 of 16 384) by feeding the furnace under the default measure, which cannot see the boiler (section 4); under `measure='share'` (slice T) it scores 0 in all 16 384.
7. **Level 5's ideal 18.75 against whole items**: a perfect layout stores 19 in every episode (success floor 17); level 4's reads 18 (floor 17), as the document says.
8. **Level 6**: with the default measure no `success` is computed anywhere (`success_rate` would raise; the runner leaves `success` empty), only values and `fuel_report`; with `measure='share'` success is computed (floor 0.95) and the oracle passes 2048 of 2048.

## 6. Demonstrations (for slice D)

Through the same env interface the policy uses:

```python
from factorio_rl.envs import micro_oracles as MO
env = ArenaVecEnv(make_level("level-4"), ArenaConfig(instance_ids=(30, 31, 32, 33)))
oracle = MO.make_oracle(env.spec)                      # level-9: MO.make_oracle(env.spec, hop_cost=8) for hops only where forced
rec = MO.collect_demonstrations(env, oracle, "runs/demos/level-4", min_steps=100_000, seed=0)
d = MO.load_demonstrations("runs/demos/level-4")      # obs [S, C*H*W], mask [S, A] bool, action [S], arena, step, episode, ep_* per episode
```

`collect_demonstrations` draws unassisted batches, plays the oracle through `env.reset(batch=...)` / `env.step`, and writes one shard per batch: for every arena, one row
(observation, mask, action) per step **up to and including its first `done`** (the padding after it is dropped); `ep_success` is `level.success` and, by default, only successful episodes are kept
(`only_successful=True`); at level 6 success is -1 (not gate-ready) and all episodes are kept.  Observations are float16 by default (`obs_dtype`), masks packed bits, shards compressed `.npz`, and `meta` holds the
label `ORACLE ONLY`, the level and the spec fingerprint.  The script writes them with `--demos DIR --demo-steps N`.  A level-4 demonstration has 5 rows per episode (four placements, then done).
Demonstrations are a source for behaviour cloning only; every result that uses them must say so.  The generator's solution (the reverse-curriculum scaffold, owned by slice B) is not what these demonstrations contain: they are the oracle's own layouts, often shorter.

## 7. Design choices of this slice (where the documents were not specific)

1. **Fewest placements** is the oracle's objective (not the generator's route, not the shortest wire).  At level 9 `hop_cost=1`; `hop_cost` is a constructor argument.
2. **Ore sufficiency** (levels 5 and 7): a drill site must hold ore for the whole episode (scheduled runs plus window, ticks over the prototype's mining ticks); if no site qualifies the best poor site is used.
3. **The end belt's heading** is the heading the run arrived with, unless that points at a piece of the run itself; any heading works for the measure.
4. **Level 6 oracle is the whole task** (furnace and boiler), per the brief; the measure sees only the furnace.
5. **Random policy**: section 3.  `remove` is never used, so a random policy cannot repair a mistake; that is the baseline's definition, and the oracles never use `remove` either.
6. **Success** is `level.success` on the batch actually scored (`batch=`), `k=None`; level 6 never.
7. **Counting**: the baseline runs whole batches, so an episode count is a multiple of `4 x 256 = 1024` (2 048 and 16 384 here).
8. **Old levels 1 to 3** are untouched: `scripts/micro_baselines.py` without `--arena-levels` is the old script.

## 8. Tests and numbers of the suites

`tests/test_micro_oracles.py`: 27 pure tests collected on 2026-12-03 (parametrized cases counted; the figure 23 below belongs to the first slice and is superseded) (synthetic observations with a pure model of the mask: each oracle's layout is checked by verifiers written in the test file, with 0
planned actions the mask forbids; belt oracles against `level.shortest_runs`; the hidden-state tests; the random policy; demonstration shards) and 9 game tests (instance ids 40 - 46 and 47, 48: every oracle reaches the level's success on 24 arenas with 0 invalid
actions while the level's hidden attributes are traps; a do-nothing policy on the same arenas scores 0; level 6 fed furnace and boiler; demonstrations valid and successful).  Suite counts on this branch (the whole repo): pure `-m "not factorio"` 254 on origin/Yunushans_Branch 334cb25 (the brief's 215 was an older count) and 277 with this slice (23 new); game `-m factorio` 96 before and 105 with this slice (9 new),
one run each; in the game run before the merge 104 passed and `test_an_attack_on_a_defended_factory_is_repelled_from_the_stockpile` failed, and alone it failed once and passed twice in three reruns (the known flaky test, unrelated).  Counts after the merge of 41d7d9d
are in the final report.

**Slice T:** `tests/test_micro_oracles.py` gains 1 pure test (the 12a oracle plans around a 3 x 3 machine; `Level12aOracle` and `machine_options` are also added to the AST guard that bans reading `level.solutions` and the hidden attributes, and 12a to the verifier and the pure level list) and 2 game tests (12a joins the parametrized every-oracle-reaches-success test, id 49; level 6 share measure: the oracle passes, a random policy cannot score without the boiler, ids 47 and 48).  Suite counts for the whole slice: MICRO_LEVELS.md section 7.
