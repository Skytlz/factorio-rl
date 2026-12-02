# The skill-level ("micro") environment: learning to lay out a smelting cell in the real game

The strategist level (`docs/MACRO_SPEC.md`) abstracts spatial layout away: its `BUILD(kind)`
action is carried out by a scripted executor and items move by virtual logistics.  This
environment is the level below.  A policy places individual entities with primitive actions
`(entity type, x, y, direction)` on a small grid **in the real Factorio engine**, and the real
mechanics alone decide what the layout is worth: a burner mining drill mines only if ore lies
under it, hands the ore over only if its drop position lies on a furnace, and the furnace
smelts what really arrives.  Nothing is simulated in Python and there is no virtual logistics.

| piece | file |
|---|---|
| arena host mod (`/rl` ops `setup`, `reset`, `step`, `collect`, `dump`, `mask_check`, `status`) | `mod/factorio_rl_micro/` |
| `MicroSpec`, `MicroConfig`, `MicroVecEnv`, `ScriptedOracle`, `random_valid_actions`, `expected_plates`, `render` | `factorio_rl/envs/micro_env.py` |
| tests against the real game | `tests/test_micro.py` |
| throughput benchmark / oracle and random scores / PPO training / replay of a checkpoint | `scripts/micro_bench.py`, `scripts/micro_baselines.py`, `scripts/micro_train.py`, `scripts/micro_eval.py` |

All numbers in this document were measured on this machine (Ryzen 7800X3D, 16 threads) with
Factorio 2.1.25; the files they come from are named next to them.

## 1. The task

An arena is a 12 x 12 patch of buildable (lab) tiles surrounded by out-of-map tiles.  Every
episode it holds a new random iron-ore patch (a noisy ellipse of 3-26 tiles, 11 on average,
somewhere in the arena, 120-600 ore per tile).  The agent owns a small inventory:

| level | inventory | placement steps | actions | observation |
|---|---|---|---|---|
| 1 | 1 burner mining drill, 1 stone furnace | 2 | 721 | (11, 12, 12) |
| 2 | 2 drills, 2 furnaces | 4 | 721 | (11, 12, 12) |
| 3 | 1 drill, 1 furnace, 1 burner inserter, 1 wooden chest | 4 | 1441 | (16, 12, 12) |

Each step places one entity (or chooses `done`, after which only `done` remains valid).
Every burner machine is fuelled by the environment the moment it is placed (5 coal), so the
task is purely spatial.  The game is frozen (`game.tick_paused`) while the agent places; after
the fixed number of placement steps it runs for the **evaluation window** (`eval_ticks`,
default 3600 ticks = one game minute) and the episode ends.

**Reward** (paid with the last placement step): `reward_scale` (0.1) x the number of iron
plates smelted in the arena during the window (`LuaEntity.products_finished` of the furnaces);
in level 3 only the plates that reached the chest count.  Two shaping terms exist and are
**off by default**: `shaping_ore` pays for a drill placed with ore in its mining area (the
game's own count of resource entities in the drill's mining box) and `shaping_smelted`
(level 3) pays a fraction of a plate for every plate that was smelted but not stored.

### The real mechanics the agent is up against (all verified in the game, see section 8)

* A burner mining drill occupies 2 x 2 tiles and its mining radius is 0.99: it mines **only the
  four tiles it stands on**.  Off ore its status is `no_minable_resources`.
* Its drop position is `vector_to_place_result = (-0.35, -1.3)` rotated with the entity: for a
  drill whose top-left tile is `(x, y)` the drop tile is `(x, y-1)` facing north, `(x+2, y)`
  east, `(x+1, y+2)` south, `(x-1, y+1)` west.  Only a furnace covering exactly that tile
  receives the ore (2 of the 121 furnace anchors).  Without one the drill puts a single ore on
  the ground, mines a second and then waits forever (`waiting_for_space_in_destination`).
* One drill delivers an ore every 240 ticks, a stone furnace needs 192 ticks per plate.  The
  first plate is finished at tick 437, then one every 240 ticks: **14 plates in 3600 ticks**
  per drill -> furnace line (`expected_plates()`; exact for every window length tested).
  Two drills feeding one furnace give 17, two separate lines 28.
* A burner inserter picks up one tile ahead of the way it faces and drops 1.2 tiles behind
  itself; a plate reaches the chest 39 ticks after it was smelted (14 stored in 3600 ticks).

## 2. Observation

`obs` is `[B, C*H*W]` float32; `env.obs_shape = (C, H, W)`; `spec.unflatten(obs)` restores the
planes (`MicroSpec` holds the plane indices):

| planes | content |
|---|---|
| `C_ORE` | ore on the tile / 600 (0 = none) |
| `C_OCC + k` | tile occupied by an entity of inventory type `k` |
| `C_DIR + d` | tile occupied by a directional entity (drill, inserter) facing N / E / S / W |
| `C_DROP` | the drop position the **game** reports for a placed drill / inserter lies on this tile |
| `C_PICK` | (levels with inserters) an inserter's pickup position lies on this tile |
| `C_INV + k` | constant plane: entities of type `k` left / initial count |
| `C_TIME` | constant plane: placement steps left / placement steps |

Occupancy, direction and drop tiles are written from what the game answered about the entity
it created (`LuaEntity.position`, `.direction`, `.drop_position`, `.pickup_position`), not from
what was asked for.  `render(spec, planes)` prints an arena (six of its twelve rows shown):

```
. . . . . . . . . . . .        level 2, the oracle's layout   o ore
. . . . . . . F F . F F                                       ^ drill facing north
. . . . . . . F F o F F                                       F furnace (covers the tile north
. . . . . . . o ^ ^ ^ ^                                         of each drill's left column)
. . . . . . . o ^ ^ ^ ^
. . . . . . . . o o . .
```

## 3. Actions and the action mask

`a = channel * 144 + y * 12 + x`; a channel is an (entity type, direction) pair - four for a
drill or an inserter, one for a furnace or a chest - and `(x, y)` is the tile of the entity's
top-left corner.  The last index is `done`.  `spec.encode_action("burner-mining-drill", x, y, d)`,
`spec.decode_action(a)` and `spec.describe_action(a)` convert.

`mask[b, a]` is true iff the game allows the placement: it is the result of
`surface.can_place_entity{name, position, direction, force, build_check_type = ghost_revive}`
(the API's default check: collisions with tiles and entities), and the entity is still in the
inventory, and the arena is not locked by `done`.  The mod asks the game for every anchor of
every type once at set-up and, after each placement, again for exactly those anchors whose
footprint touches the new entity; `tests/test_micro.py::test_masks_agree_with_can_place_entity`
compares the result with a fresh `can_place_entity` call for *every* action at every step
(> 270 000 mask bits, no difference).  A masked-valid placement that the game refused would
raise.  Invalid actions never reach the game: they are counted (`invalid`) and treated as `done`.

Ore does not collide with buildings, so the mask allows a drill anywhere on free ground: that
a drill belongs on ore is for the agent to learn.  The `manual` build check is deliberately
not offered: it demands ore under a drill, and it also reports "placeable" for a drill on top
of an identical drill facing another way (a player's click would rotate it).  `create_entity`
itself never refuses an overlapping placement - it stacks the entities (observed) - so the mod
builds only where the mask allows it.

## 4. Interface

The same vectorised interface as `MacroVecEnv`, so `factorio_rl.agent.PPO` trains on it unchanged:

```python
from factorio_rl.envs.micro_env import MicroVecEnv, ScriptedOracle, random_valid_actions

with MicroVecEnv(level=1) as env:            # 4 servers x 256 arenas = 1024 envs (MicroConfig defaults)
    obs, mask = env.reset()                  # [1024, 1584] float32, [1024, 721] bool (torch, env.device)
    oracle = ScriptedOracle(env.spec)
    for _ in range(env.placement_steps):
        obs, mask, reward, done, info = env.step(oracle.act(obs, mask))
    print(info["episodes"][0])               # {'env': 0, 'return': 1.4, 'length': 2, 'plates': 14.0, ...}
```

* attributes `num_envs`, `obs_dim`, `obs_shape`, `n_actions`, `device`, `placement_steps`, `spec`;
* `reset(ore_levels=None, seed=None) -> (obs, mask)`; `step(actions) -> (obs, mask, reward, done, info)`;
  `action_seconds(actions)` (ones);
* episodes of all arenas are synchronous and have a fixed length: `done` is true for every env
  on the last placement step, `info["terminated"]` likewise (the observation carries the steps
  left, so the horizon is part of the state), `info["truncated"]` is never true;
* on that step `info["final_obs"]` is the finished layout, `info["episodes"]` has one dict per
  arena (`env, return, length, plates, smelted, stored, placed, drills_on_ore, invalid`), all
  arenas are reset in place and `obs` / `mask` belong to the next episode;
* `info["terms"] = {"plates", "shaping"}`; `env.pop_stats()` returns means over the episodes
  finished since the last call (`micro/plates`, `micro/all` = share with every chain the
  inventory allows, ...) and is meant as `PPO(..., stats_hook=...)`;
* for tests and debugging: `ground_truth()` (the mod reads the arena back from the surface),
  `brute_force_mask()`, `server_status()`, `set_eval_ticks()`, `patch_fn` (custom patches).

Determinism: the patch generator is seeded (`MicroConfig.seed`, `reset(seed=...)`) and the game
is deterministic; the same seed and actions reproduce observations, masks and rewards exactly,
on other servers and whatever the servers did before (tested).

## 5. How the batching works

* **Many arenas on one surface.**  `setup` creates a surface with lab tiles, turns everything
  that is not an arena into `out-of-map` tiles (nothing can be built or dropped there; arenas
  are 4 tiles apart) and keeps per-arena bookkeeping.  A server hosts 256 arenas by default.
* **One RCON call per step and server.**  `step` receives the actions of all arenas as one
  string (3 hex digits each), creates the entities, fuels them, and answers with a 10-byte
  record per arena (what the game built, where, facing which way, its drop / pickup tile, the
  number of resource entities in a drill's mining area) and the updated mask bitmaps.  Replies
  are fixed-width hex strings, decoded with `numpy.frombuffer` (measured: 0.12 us per number
  through `string.format`, 2.3 us through `helpers.table_to_json`).
* **One evaluation window per server.**  After the last placement step `FactorioInstance.run_ticks`
  advances the game by exactly `eval_ticks` for all arenas at once; `collect` returns the plate
  counts; `reset` destroys everything in the arenas and creates the next patches from a string
  of ore levels.  No server restart, about 1 s start-up per server.
* **Several servers in threads.**  One thread per server issues step -> ticks -> collect -> reset;
  RCON I/O and waiting release the GIL.
* **Things that turned out to matter** (measured here; all three are now handled by the
  shared launcher, `FactorioInstance` / `RconClient`, to which `MicroConfig` passes its settings):
  * `update-runner-threads-count=1` in `config.ini` (`single_thread_update`): 130 600 instead of
    9 000 ticks/s on the empty map, and 2 205 instead of 1 303 episodes/s with 1024 working
    arenas - the game's update thread pool only costs on these tiny maps.
  * RCON replies larger than 4 kB stalled for **41 ms** each (Factorio writes them in pieces;
    Nagle on its side, delayed ACK on ours).  Re-arming `TCP_QUICKACK` before every `recv`
    brings them to 0.07-0.3 ms; with 256 arenas per server that alone raised the throughput
    2.7x (random load) / 1.9x (working load).
  * A tick-paused server busy-waits at `60 x game.speed` loops per second: 99 % of a core at
    speed 100 000, 39 % at 1 000, 7 % at 100, while an RCON round trip takes 0.05 / 0.05 /
    0.17 ms.  The speed is therefore raised to `game_speed` only while ticks run and kept at
    `idle_speed` while the agent places or the learner computes.  Measured with the final code
    on a quiet machine (4 x 256 arenas, two runs each): idle speed 100 / 1 000 / none ->
    6 % / 43 % / 100 % of a core per waiting server, 13.6k / 13.5-13.7k / 13.9-14.0k episodes/s
    with random placements and 7.2-7.3k / 7.3k / 7.0-7.3k with working layouts.
    `MicroConfig.idle_speed` therefore defaults to 100 (the launcher's own default is 1 000):
    this env makes only four or five RCON calls per episode batch, so the slower loop costs
    nothing measurable.

## 6. Measured throughput

`scripts/micro_bench.py`, level 1, 3600-tick window, time inside `env.step` only.
*random* = uniformly random valid placements (almost all machines idle: the start of
training); *working* = a correct layout in every arena (every drill and furnace runs for the
whole window: the end of training, the most expensive case for the game).

The table is the sweep in `runs/micro_bench.json`, taken while no other Factorio server ran
(host load average 3-5) and before the shared launcher took over the thread and speed
settings that this env applied itself at the time.  The machine is shared, and the sweeps
repeated with the final code were disturbed by other jobs using 8-14 cores
(`runs/micro_bench_loaded.json`, `runs/micro_bench_loaded2.json`: 12.0k / 5.4k and
10.5k / 3.5k episodes/s for the default configuration; individual cells between 0.27x and
1.1x the table).  The default configuration measured
with the final code in a quiet moment gave 13.5-14.0k random / 7.0-7.3k working episodes/s
(section 5), i.e. the table still holds.

| servers | arenas per server | envs | episodes/s random | episodes/s working | env-steps/s random | env-steps/s working |
|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 1 450 | 1 022 | 2 899 | 2 045 |
| 1 | 256 | 256 | 3 723 | 1 937 | 7 445 | 3 874 |
| 1 | 1024 | 1024 | 6 036 | 2 205 | 12 072 | 4 410 |
| 2 | 256 | 512 | 7 030 | 3 129 | 14 059 | 6 259 |
| 2 | 1024 | 2048 | 11 539 | 4 359 | 23 078 | 8 719 |
| 4 | 64 | 256 | 5 275 | 4 211 | 10 550 | 8 422 |
| **4** | **256** | **1024** | **13 224** | **7 324** | **26 448** | **14 647** |
| 4 | 1024 | 4096 | 20 614 | 8 059 | 41 228 | 16 117 |
| 8 | 256 | 2048 | 16 400 | 12 763 | 32 799 | 25 525 |
| 8 | 1024 | 8192 | 31 602 | 12 994 | 63 204 | 25 987 |

Where the time goes (4 x 256, working): 82 % evaluation window (31 000 ticks/s per server with
512 running machines), 10 % the two `step` calls (6.7 ms for 256 arenas), 6 % `reset`.  A
working arena costs about 0.1 us per tick, so one core tops out near 10 million arena-ticks
per second = 2 700 episodes/s; more arenas per server only amortise the fixed cost per tick.

**Defaults** (`MicroConfig`): 4 servers x 256 arenas = 1024 synchronous envs.  Four servers
scale almost linearly (3.4-3.8x one server); eight give only 1.2-1.7x four and would occupy
every physical core of a machine that other servers share.  256 arenas per server keeps an
episode batch at 80-140 ms; 1024 per server is 10-55 % faster per episode but quadruples the
batch.  A shorter window is the remaining lever (the window is 80 % of the cost).

## 7. Oracle and random scores

`scripts/micro_baselines.py` (`runs/micro_baselines.json`), 4 x 256 arenas, 3600 ticks:

| level | maximum (chains x 14) | oracle: plates per episode | oracle: all chains | random: plates per episode | random: at least one chain | random: drill placements on ore |
|---|---|---|---|---|---|---|
| 1 | 14 | 14.000 (4 096 of 4 096 episodes) | 100 % | 0.028 | 0.198 % of 65 536 | 14 % |
| 2 | 28 | 27.993 (2 episodes with one chain) | 99.95 % | 0.118 | 0.845 % (both chains: 0) | 14 % |
| 3 | 14 (stored) | 14.000 | 100 % | 0.000 | 0 of 65 536 | 14 % |

The **scripted oracle** (`ScriptedOracle`) reads only the observation, searches depth-first
for a sequence of placements that completes as many drill -> furnace (-> inserter -> chest)
chains as the inventory allows, and looks ahead to the end so that a furnace is never put
where it would make the remaining chains impossible.  It proves the maximum and that the
physics work.  In level 2 a patch squeezed into a corner admits a single drill; on 20 000
random patches this happened once (0.005 %), and no two non-overlapping drill positions
touching ore existed there, so one chain is the true optimum.

## 8. Tests

`.venv/bin/python -m pytest tests/test_micro.py -q` (22 tests, about 20 s, servers 40-47;
7 of them need no server):

* the oracle reaches exactly the expected plates on all three levels (14; 28, or 14 on the
  rare patch that admits one drill only; 14 stored);
* only correct layouts produce: a drill off ore, a furnace beside the drop tile, a drill facing
  the wrong way, a drill or a furnace alone, a chest beside the inserter's drop tile all yield 0;
  all four drill directions work;
* the mask equals fresh `can_place_entity` calls for every action at every step, masked-valid
  placements are always built, invalid actions never reach the game;
* the planes equal the game's state read back from the surface (ore amounts, entities,
  directions, drop tiles, fuel) and the prototype geometry equals the game's `drop_position`;
* `reset` gives every arena a new patch and leaves nothing behind; the evaluation window is
  exactly `eval_ticks` game ticks and placing takes none;
* batch consistency: the same layout gives the same reward in every arena and on every
  server, regardless of the order of the placements (28 = two lines, 17 = shared furnace);
* determinism for a fixed seed (same env again, and a second env object on other servers);
* `expected_plates` is exact for windows of 436 / 437 / 675 / 676 / 1000 / 3600 ticks
  (475 / 476 / 714 / 715 / 3600 through the inserter);
* other arena sizes and inventories (8 x 8; 16 x 16 with three drills and three furnaces: 42
  plates; another type order with a spare step): oracle and mask check hold there too;
* shaping terms; random baseline far below the oracle; two PPO updates through the project's
  trainer; the convolutional policy of the training script obeys the mask.

Changing the mask refresh, the hand-over latencies or the fuelling makes the corresponding
tests fail (checked by mutation).

## 9. What a learned policy must discover

1. **Ore matters.**  The mask lets a drill stand anywhere; only 14 % of random drill
   placements reach ore.
2. **A drill has a drop tile that depends on its direction**, and the furnace must cover
   exactly that tile: 2 of 121 anchors.  Random play completes a line in 0.2 % of the episodes.
3. **Credit assignment over the episode**: the only reward arrives after the last step, and
   what the last placement must be depends on the first.
4. **Level 2**: the two lines compete for space - the first furnace must not hide the ore the
   second drill needs, and sharing a furnace (17 plates) is worse than two lines (28).
5. **Level 3**: a four-step chain in which nothing is rewarded until a chest stands on the
   inserter's drop tile.

### PPO in the real game

`scripts/micro_train.py` runs the project's `factorio_rl.agent.PPO` on 4 servers x 256 arenas
(gamma 1, 4 episodes per arena per update, lr 3e-4, entropy bonus 0.01 -> 0.001), reward =
plates only unless stated.  "MLP" is the trainer's default network (3 x 512, 3.05 M parameters,
flat observation); "grid" is a 250 k-parameter fully convolutional actor-critic defined in the
script and passed through the trainer's `model=` argument.  Scores are plates per episode /
share of episodes with every chain; the evaluation column is the trained policy (sampled) on
1 024 fresh patches.  Random and oracle are the rows of section 7.

| level | network | reward | training | episodes until 50 / 90 / 99 % of the episodes had every chain | last update: plates / every chain | evaluation: plates / every chain | oracle |
|---|---|---|---|---|---|---|---|
| 1 | MLP | plates only | 1.16 M episodes, 3 min | 549 k / never / never | 6.82 / 48.7 % | 6.58 / 47.0 % | 14 / 100 % |
| 1 | MLP, second seed | plates only | 1.09 M, 3 min | never | 3.21 / 22.9 % | 3.29 / 23.5 % | 14 / 100 % |
| 1 | MLP | plates + `shaping_ore` 0.3 (entropy bonus 0.03 -> 0.003) | 0.90 M, 3 min | 143 k / never / never | 11.32 / 80.8 % | 11.46 / 81.8 % | 14 / 100 % |
| 1 | grid | plates only | 0.45 M, 3 min | 82 k / 102 k / 119 k | 14.00 / 100 % | 14.00 / 100 % | 14 / 100 % |
| 1 | grid, second seed | plates only | 0.43 M, 3 min | 78 k / 98 k / 119 k | 13.95 / 99.7 % | 13.93 / 99.5 % | 14 / 100 % |
| 2 | MLP | plates only | 1.18 M, 5 min | never | 12.84 / 21.8 % | 12.33 / 20.6 % | 27.99 / 99.95 % |
| 2 | grid | plates only | 0.41 M, 5 min | 94 k / 139 k / never | 27.74 / 98.5 % | 27.75 / 98.6 % | 27.99 / 99.95 % |
| 3 | grid | plates only | 0.25 M, 3 min | never | 0.00 / 0 % | 0.00 / 0 % | 14 / 100 % |
| 3 | grid | plates + `shaping_ore` 0.3 + `shaping_smelted` 0.25 | 0.93 M, 8 min | 479 k / 520 k / 549 k | 13.88 / 99.1 % | 13.93 / 99.5 % | 14 / 100 % |

Random play, for comparison: 0.028 plates (level 1), 0.118 (level 2, never both chains), 0 (level 3).
Every row is a single run (`runs/micro_exp_*/curve.json` and `progress.csv` hold the curves,
the exact commands are in section 11); only level 1 was repeated with a second seed.  The runs were made two at a time on this
machine, so the minutes are pessimistic; the episode counts do not depend on that.  The
arg-max policy scored within 0.1 plates of the sampled one in every run.  Replaying the saved
checkpoints later with `scripts/micro_eval.py` (one server, 1 024 new episodes each) gave
6.66 / 47.6 % (level 1 MLP), 14.00 / 100 % (level 1 grid), 12.38 / 21.2 % (level 2 MLP),
27.73 / 98.3 % (level 2 grid) and 13.93 / 99.5 % (level 3 grid, shaped).

What the curves show:

* **The flat MLP memorises a few layouts instead of the rule.**  With the plates-only reward
  it first converges (after 120 k episodes) to one fixed drill -> furnace pair that produces
  whenever the patch happens to lie under it (20 %).  The final policy (checkpoint replayed
  offline on 4 096 random patches) always puts the *furnace* first, at the fixed tile (5, 4),
  and then picks one of three fixed drill placements that all feed it - (3, 4) facing east,
  (7, 3) facing west, (5, 6) facing north - by where the ore is: a complete line for 49 % of
  the patches.  Its entropy has collapsed to 0.05 and it has stopped improving.  With
  `shaping_ore` it learns a codebook of nine drill sites spread over the arena (drill on ore
  for 81 % of the patches) and scores 82 %.  An MLP has to learn "furnace on the drop marker"
  separately for every anchor.  The outcome also depends on the seed: the second run stayed
  at the single fixed pair (23.5 %).
* **A convolutional policy learns the rule itself**: level 1 is solved (99.4 % after 123 k
  episodes, 40 s of wall-clock time; 100 % and, with the second seed, 99.5 % of 1 024
  evaluation episodes), level 2 reaches both lines in 98.6 % - from the plates-only reward,
  without shaping.
* **Level 3 is not learned from its own reward.**  With stored plates as the only reward
  nothing is ever paid (random play: 0 of 65 536 episodes; PPO after 250 k episodes: 0 plates,
  entropy unchanged at 6.19).  With `shaping_ore` and `shaping_smelted` the convolutional policy
  first learns the smelting line (return 0.65 = the two shaping terms, from 130 k episodes on),
  then spends 300 k episodes placing inserter and chest at random - a stored plate in about one
  of 4 000 episodes - until the chain catches on between 450 k and 540 k episodes; evaluation:
  13.93 of 14 plates, the complete chain in 99.5 % of the episodes.
* **Where PPO stays below the oracle**: the MLP on level 1 (47 % and 23.5 % in two seeds, 82 %
  with shaping) and on level 2 (12.3 of 28 plates; both lines in 21 %), the grid policy on
  level 3 without shaping (0; the MLP was not tried there), and by a small margin the grid
  policy on level 2 (27.75 vs 27.99), on shaped level 3 (13.93 vs 14) and in the second
  level-1 run (13.93 vs 14).  The remaining failures of the grid policies were not analysed.

## 10. Limits and open ends

* Episodes are synchronous and of fixed length; there is no per-arena reset during an episode.
* Level 3 is learned only with the two shaping terms (section 9).  The training results are
  single runs of a few minutes (two seeds for level 1 only); nothing was tuned beyond what
  the table states.
* The convolutional policy lives in `scripts/micro_train.py` (it is handed to the unchanged
  trainer); `factorio_rl/agent` itself only ships the MLP.
* The oracle does not plan a shared furnace when two separate lines are impossible but two
  drills on ore are (17 instead of 14 plates); this did not occur in 20 000 random patches.
* `expected_plates` assumes that no ore tile runs dry: `eval_ticks <= ore_unit * 240`
  (9 600 ticks with the default 40 ore per level); the env refuses longer windows.
* The wire format limits an arena to 16 x 16 tiles (one 16-bit mask row per tile row) and a
  level to 4 095 actions (three hex digits).
* Servers run in their own sessions: if the Python owner is killed with SIGKILL they survive
  (`pgrep -f x64_/factorio`).  The scripts turn SIGTERM into a clean exit.

## 11. Reproducing the numbers

```
.venv/bin/python -m pytest tests/test_micro.py -q                                   # 22 tests
.venv/bin/python scripts/micro_bench.py --arenas 64 256 1024 --instances 1 2 4 8 --min-episodes 8192 --json runs/micro_bench.json
.venv/bin/python scripts/micro_baselines.py --json runs/micro_baselines.json
.venv/bin/python scripts/micro_train.py --minutes 3 --model mlp  --run micro_exp_mlp_default
.venv/bin/python scripts/micro_train.py --minutes 3 --model mlp  --shaping 0.3 --ent-coef 0.03 --ent-coef-final 0.003 --run micro_exp_mlp_b
.venv/bin/python scripts/micro_train.py --minutes 3 --model grid --run micro_exp_grid_a
.venv/bin/python scripts/micro_train.py --minutes 3 --model grid --seed 1 --run micro_exp_grid_seed1   # and --model mlp: micro_exp_mlp_seed1
.venv/bin/python scripts/micro_train.py --minutes 5 --level 2 --model mlp  --run micro_exp_l2_mlp
.venv/bin/python scripts/micro_train.py --minutes 5 --level 2 --model grid --run micro_exp_l2_grid
.venv/bin/python scripts/micro_train.py --minutes 3 --level 3 --model grid --run micro_exp_l3_grid_plain
.venv/bin/python scripts/micro_train.py --minutes 8 --level 3 --model grid --shaping 0.3 --shaping-smelted 0.25 --run micro_exp_l3_grid_shaped
.venv/bin/python scripts/micro_eval.py runs/micro_exp_l2_grid/ckpt_latest.pt --level 2 --show 3    # replay a checkpoint, print layouts
```

All scripts take `--first-id` (default 30; ids 30-49 belong to this component) and stop their
servers on exit, also on SIGTERM.


---

# Part II. The arena engine v2 (wave 1, slice A)

Part I (sections 1 to 11) describes `MicroVecEnv`, the three fixed levels on a 12 x 12 arena.  It is
unchanged: the same ops, the same wire format, the same scores, and `scripts/micro_train.py` and
`scripts/micro_baselines.py` keep running as they are.  Part II adds a second, level-agnostic
interface **beside** it (`ArenaVecEnv`, new ops with the prefix `arena_` in the same mod), because
the old wire format cannot carry arenas above 16 x 16 or more than 4 095 actions without changing
the bytes that the old env sends.  Everything below is the contract for slices B (levels), C
(oracles), D (skill training) and E (the job protocol in the macro mod).  It was committed before
the implementation; later changes are listed in section 12.9.

## 12. Interface (the contract)

### 12.1 Declaring a level

A level is a plain Python object with a `task` and a generator.  Slice B writes levels in
`factorio_rl/envs/micro_levels.py` and registers them; nothing else is needed.

```python
@dataclass(frozen=True)
class Placement:                 # one entity of an episode's starting layout
    entity: str                  # prototype name
    x: int; y: int               # anchor = top-left tile of the entity's footprint in this direction
    direction: int = 0           # 0 N, 1 E, 2 S, 3 W
    variant: str | None = None   # "input" | "output" for underground-belt, else None
    items: tuple[tuple[str, int], ...] = ()   # inserted into the entity's inventory (chests, machines)
    role: str | None = None      # "sink": chest counted by reward source "flow"; "feeder": a belt that is
                                 # topped up with items[0] on both lanes every tick (measurement rig);
                                 # "drain": a belt end whose items are removed and counted every tick (rig);
                                 # "source": an electric-energy-interface, the free power (`watts` in params)
    agent: bool = False          # True: placed as if by the agent (uses inventory, removable, charged by the
                                 # cost term): the reverse-curriculum prefix.  False: fixed scenery
    params: tuple[tuple[str, float], ...] = ()

@dataclass(frozen=True)
class RewardSpec:
    source: str = "stored"       # "stored" | "smelted" | "produced" | "flow"
    item: str | None = None      # item counted by "stored" / "flow" (None: all items)
    scale: float = 0.1           # reward = scale * value / ideal - cost_weight * spent
    cost: tuple[tuple[str, float], ...] = ()  # weight per entity name (raw-material cost, from GameData)
    cost_weight: float = 0.0

@dataclass(frozen=True)
class TaskSpec:
    name: str
    size: int = 24                          # arena side = window side, 4..32
    inventory: tuple[tuple[str, int], ...] = ()  # (entity, count): what the agent may place
    vocabulary: tuple[str, ...] | None = None    # entities that own channels, in order; default = inventory names.
                                            # Levels that share a vocabulary share one action layout.
    placement_steps: int = 8                # steps per episode: place, remove or done (padding after done)
    runs: tuple[tuple[int, int], ...] = ()  # (after_step, ticks): scheduled mid-episode runs, observation only
    final_ticks: int = 3600                 # the reward window, after the last step
    reward: RewardSpec = RewardSpec()
    resource: str = "iron-ore"; ore_unit: int = 40
    items: tuple[str, ...] = ()             # items that get a "content" plane
    fluids: tuple[str, ...] = ()            # fluids that get a "fluid" plane
    goal_planes: int = 0                    # extra planes the level fills (ports, sinks, targets)
    free_fuel: bool = True                  # the environment fuels burner entities (until level 6)
    remove: bool = True                     # the remove channel exists

@dataclass
class EpisodeBatch:              # what a level's generator returns for n arenas
    ore: np.ndarray              # [n, H, W] uint8, 0..15 (amount = level * ore_unit)
    blocked: np.ndarray | None   # [n, H, W] bool, water tiles (nothing can be built)
    layout: list[list[Placement]]# one list per arena
    goal: np.ndarray | None      # [n, goal_planes, H, W] float32
    ideal: np.ndarray | None     # [n] ideal value of the reward measure (default 1)
    inventory: np.ndarray | None # [n, n_types] counts, overriding task.inventory for this episode

class Level(Protocol):
    task: TaskSpec
    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch: ...

register_level(name: str, factory: Callable[..., Level]) -> None
make_level(name: str, **kw) -> Level          # ArenaVecEnv accepts a Level or a registered name
```

Built-in demo levels for tests (not the ladder): `"demo-chest-chain"` (a source chest with plates, the
agent places an inserter and a chest, powered by a free source) and `"demo-belt"` (a source chest and
inserter, the agent lays belts to a sink chest).

### 12.2 The environment

```python
@dataclass
class ArenaConfig:
    instance_ids: tuple[int, ...] = (30, 31, 32, 33); arenas_per_instance: int = 64
    arena_gap: int = 4; seed: int = 0; device: str = "cpu"
    game_speed: float = 100000.0; idle_speed: float | None = 100.0; start_timeout: float = 120.0
    mask_deltas: bool = True     # False: the mod sends the full mask rows every reply (measurement only)

class ArenaVecEnv:               # same shape of interface as MicroVecEnv / MacroVecEnv
    spec: ArenaSpec
    num_envs, obs_dim, obs_shape, n_actions, device, placement_steps
    reset(seed=None, batch=None) -> (obs, mask)           # batch: an EpisodeBatch for all num_envs arenas
    step(actions) -> (obs, mask, reward, done, info)      # obs [N, C*H*W] float32, mask [N, A] bool (torch)
    action_seconds(actions); pop_stats(); close(); context manager
    ground_truth(env_ids=None) -> list[dict]              # the mod reads the arena back from the surface
    brute_force_mask(env_ids=None) -> np.ndarray          # fresh can_place_entity for every action
    server_status() -> list[dict]; wire_bytes -> dict     # reply bytes per op, summed since creation
```

### 12.3 Actions and masks (`ArenaSpec`)

`ArenaSpec(task)` needs no running game.  `a = channel * H * W + y * W + x`.  The **channels** are,
in vocabulary order, for every entity its (variant, direction) pairs - `underground-belt` has 8
(`input` N..W, then `output` N..W), every directional entity has 4 (the data dump decides: a drill, an
inserter, a belt, a splitter, a pipe-to-ground, any entity with a non-square footprint or with fluid
connections on fewer than four sides; the game's `supports_direction` is cross-checked at set-up), the
rest have 1 - then one `remove` channel (if `task.remove`).  The last index is `A_DONE`;
`n_actions = n_channels * H * W + 1`, at most 65 535.

```python
spec.channels      # list[Channel(entity, direction, variant)] ; spec.n_channels ; spec.remove_channel
spec.encode_action(entity, x, y, direction=0, variant=None) -> int
spec.encode_remove(x, y) -> int ; spec.A_DONE
spec.decode_action(a) -> None | ("remove", x, y) | (entity, x, y, direction, variant)
spec.footprint(entity, direction) -> (w, h)       # rotated: a splitter facing east is 1 x 2
spec.tiles(entity, x, y, direction) -> list[(x, y)]
spec.drop_tile(entity, x, y, direction) / spec.pickup_tile(...)    # from the prototype vectors
spec.fingerprint ; spec.summary()
```

`mask[n, a]` is true iff: (placement) the game's `can_place_entity` allows that entity, direction and
anchor now, the arena's inventory holds one of that entity, and the arena is not finished; (remove) the
tile is covered by an entity the agent itself placed (`Placement.agent` included); `done` is always
true.  Invalid actions never reach the game: they count as `done` (`invalid` in the episode summary).

### 12.4 Observation (`obs` is `[N, C*H*W]`, `spec.unflatten` gives `[N, C, H, W]`)

Planes in this order; `spec.plane(name) -> index` (for example `spec.plane("occ:transport-belt")`,
`spec.plane("dir:2")`), `spec.plane_names`.

| plane | content | written when |
|---|---|---|
| `ore` | amount / (15 * ore_unit) | reset |
| `occ:<entity>` per vocabulary entity | tile covered by an entity of that type | placement, remove |
| `dir:0..3` | tile covered by a directional entity facing N / E / S / W | placement, remove |
| `drop`, `pick` | the game's drop / pickup position of a placed drill or inserter lies here | placement, remove |
| `fixed` | tile covered by scenery or a non-removable layout entity | reset |
| `blocked` | water tile | reset |
| `open_belt` | a belt, underground or splitter whose output has no belt to go to (`belt_neighbours.outputs` empty) | placement, remove (the neighbours too), every run |
| `open_pipe` | a pipe with fewer than two neighbours, or a pipe-to-ground connection with no neighbour (`get_fluid_box_pipe_connections`) | same |
| `powered` | tile inside the supply area of a pole whose network holds a power source | same |
| `st:working`, `st:no_power`, `st:waiting`, `st:blocked` | the game's `entity.status` of the entity on the tile, grouped | after every run |
| `fill` | share of a belt tile's lane capacity or of a pipe's volume in use | after every run |
| `item:<name>` per `task.items`, `fluid:<name>` per `task.fluids` | amount of that item (belts: per lane capacity; chests and machines: per stack) or fluid on or in the entity | after every run |
| `goal:0..G-1` | the level's goal planes | reset |
| `inv:<entity>` | constant: remaining / initial count | every step |
| `time`, `run` | constants: steps left / placement steps; scheduled runs left / runs | every step |

### 12.5 Step semantics, scheduled runs and the reward window

One step is one action per arena: place, remove or done.  `done` locks the arena; later steps pad.
After step `s`, if `(s, ticks)` is in `task.runs`, the game runs `ticks` ticks for every arena of the
server (one shared clock) and the dynamic planes are re-read.  When the last step is done (step
`placement_steps`, or every arena is locked, in which case the remaining scheduled runs still happen in
their place) the reward window of `final_ticks` follows.  **Only the window counts for the reward**:
the mod snapshots its counters when the window starts, so mid-episode runs change what the policy sees
and nothing else.  The reward is paid on the last step:

`reward = scale * value / ideal - cost_weight * sum(cost[entity] for entities placed and kept)`

with `value` = items of `item` that arrived in all chests during the window (`stored`), products
finished by furnaces (`smelted`) or by assemblers (`produced`), or items per minute that arrived in the
chests flagged `sink` (`flow`).  `info` holds `terminated`, `truncated`, `final_obs`, `terms`
(`value`, `cost`) and `episodes` (per arena: `env return length value stored smelted produced drained
flow placed removed invalid steps spent`).  Arenas reset in place when the episode ends.

### 12.6 How an oracle places entities

An oracle is a function of `(obs, mask)` returning one action index per arena, exactly like a policy:
it reads planes by name and builds actions with `spec.encode_action`.  It must not call the game.
Demonstration writers (slice C) store `(obs, mask, action)` triples from `env.step`.  The reverse
curriculum (slice B) puts the first `n - k` oracle entities into the layout with `agent=True`: they use
inventory, appear removable, and the episode's `placement_steps` count only the steps that remain.

### 12.7 Wire format between Python and the mod (ops `arena_*`)

Actions: 4 hex digits per arena.  Records: fixed-width hex strings decoded with `numpy.frombuffer`.
Mask: per *mask class* (an entity and rotated footprint; the directions and variants of one entity share
rows unless the entity's placement depends on its direction) and tile row, one 32-bit word, bit `x` =
anchor column `x`.  Replies carry only the rows that changed since the last reply of that arena
(`arena_reset` replies relative to the empty arena's rows, which `arena_setup` returns once):
`record = arena (4 hex) class (2) y (2) row (8)`.  Plane writes: `arena (4) code (2) x (2) y (2)
value (2)`; the plane codes are defined in `planes.lua` (`planes.CODE`) and echoed by `arena_setup`.
Ops: `arena_setup`, `arena_reset`, `arena_step`, `arena_sense`, `arena_mark`, `arena_collect`,
`arena_dump`, `arena_mask_check`, `arena_status`.  Limits: arena side <= 32, 4 hex digits per action
(65 535 actions), 255 mask classes, 65 535 arenas per server.

### 12.8 The plane encoder and the job protocol pieces slice E reuses

`mod/factorio_rl_micro/scripts/planes.lua` is the master; `mod/factorio_rl_bridge/scripts/planes.lua` is
a byte-identical copy written by `scripts/sync_planes.py` (`--check` exits 1 when they differ;
`tests/test_micro.py` has the hash test).  It does not depend on the arena code:

```lua
local planes = require("scripts.planes")
planes.CODE                          -- plane code table (see 12.7)
local enc = planes.new{ types = {name -> 0-based index}, items = {name -> index}, fluids = {name -> index},
                        lane_capacity = 4 }
enc:static(e, ctx, out)    -- occ, dir, drop, pick of one entity.   ctx = {ai = arena id, ox, oy, W, H}
enc:dynamic(e, ctx, out)   -- status, fill, item/fluid contents, open_belt, open_pipe of one entity
enc:open(e, ctx, out)      -- only the two open-end planes (used for the neighbours of a change)
enc:power(entities, ctx, out)  -- the powered plane from the poles and power sources in `entities`
enc:window(surface, area, ctx, out)  -- all of the above for every entity in `area` (slice E's window)
planes.format(out) -> string      -- 12 hex digits per record
```

Slice E's job protocol reuses: the action layout of 12.3 (`ArenaSpec` is plain Python and can be built
from a skill checkpoint's task), `planes.lua` for the real window's observation, and the step semantics
of 12.5 (`place`, `remove`, `done`; a scheduled run after step `s` becomes charged game time).

### 12.9 Changes after this commit

Changes made after the interface commit, all additive. `TaskSpec` gained `fuel_entities` and `fuel_count` so a level can say which entities get free fuel and how much. `Placement.params` understands two keys: `watts` (the power source rig) and `lanes` (the feeder rig, 1 or 2 lanes). The dump gained `paired` for undergrounds, `fluid_neighbours` for pipes and `open_connections` for pipes to ground. Episode dicts carry a `sink` count next to `stored`. `ArenaSpec` accepts any entity name that the data dump knows, not only the ones in a level's vocabulary, for the measurement rigs.

### 12.10 Design choices of this slice

The document was not specific on the following points, and the most conservative reading was taken.

- Arena size equals window size. An arena larger than the window (level 11) is not implemented, and `ArenaSpec` refuses it.
- `supports_direction` from the game cannot be used as a cross-check of the direction count, because it is true even for furnaces. Setup raises only when the data dump says an entity has several directions and the game says it has none.
- Channels of one entity whose rotated footprints are equal share mask rows (a class). The offshore pump is the exception, because its legal shore depends on the direction.
- A pipe is open when it has fewer than two fluidbox neighbours. A pipe to ground is open when any of its connections has no target. A belt, splitter or underground exit is open when `belt_neighbours.outputs` is empty. An underground entrance is open only while it has no paired exit. When an underground piece or pipe to ground is placed or removed, its partner is refreshed in the plane as well.
- `stored` counts chests that were placed by the agent or that carry the role sink. `flow` counts only sink chests, in items per minute.
- Remove is valid on any tile of an agent-placed entity. Scenery cannot be removed.
- If every arena is done before the last scheduled run, the remaining runs still execute in place (fast-forward), so that the clock of all arenas stays equal.
- No power lattice helper was written. Poles are ordinary entities that the oracle places.
- The rig roles feeder and drain exist only for measurements and for the benchmark levels. They are not part of any training level.
- The encoder keeps `lane_capacity` 4 per lane, which the measured density of 8.0 items per tile confirms.
- Status groups are the four plane groups of the `ST` code (see 12.8).

## 13. Measurements of the arena engine (slice A)

All numbers come from the real game (Factorio 2.1.25, headless, one fresh server per repetition) and from the commands below, run from the repository root with the instance ids 36 to 39. The game is deterministic, so repetitions of the throughput rigs agree to the last digit; the spread shown is min and max over three repetitions. The abstraction is the arena rig: a chest filled to the brim on the source side, a free electric source for the electric inserters, a sink or drain on the other side, a warm-up of 1200 ticks and a measured window of 18000 ticks (five minutes of game time).

### 13.1 Throughput of the logistics pieces

Command: `python scripts/micro_bench.py --measure --reps 3 --first-id 36 --json runs/arena_measure.json`, 3 repetitions.

| Piece | Measured (chest to chest) | Chest to belt | Wiki value (LEARNED_LOGISTICS 2.6) |
|---|---|---|---|
| burner inserter | 0.790 items/s | 0.790 | 0.79 |
| inserter | 0.857 items/s | 0.857 | 0.86 |
| long-handed inserter | 1.250 items/s | 1.250 | 1.25 |
| fast inserter | 2.500 items/s | 2.500 | 2.5 |
| yellow belt, both lanes | 15.000 items/s | | 15 |
| yellow belt, one lane | 7.500 items/s | | 7.5 |
| items on a saturated belt tile | 8.0 | | 8 |

The largest underground gap that connects is 4 tiles: gaps 0 to 4 carry 15.0 items/s into the drain and gaps 5 to 8 carry nothing, in all three repetitions. This equals the wiki value and the prototype field `max_distance` (5 tiles from entrance to exit, 4 between them).

Disagreements with section 2.6: none. One caution for later readers: a first run with a 600-tick warm-up gave 14.94 items/s for the belt, because the first items need about 670 ticks to reach the drain and the window then contained a startup transient. The warm-up default is therefore 1200 ticks.

### 13.2 Speed of the engine at 12, 24 and 32 tiles

Command: `python scripts/micro_bench.py --arena-bench --reps 3 --first-id 36 --json runs/arena_bench.json`, 3 repetitions of 6 batches (default), one server, 64 arenas, 30 running entities per arena (three belt lines with a feeder and a drain, so the rig code runs every tick), 4 random placements per episode, 600-tick window. Host load could not be read on Windows (the script prints nan).

| Arena | episodes/s (mean, min..max) | game ticks/s | ms per step | ms per run | ms per reset |
|---|---|---|---|---|---|
| 12x12 | 91.5 (90.7..92.2) | 1103 | 2.8 | 544 | 98 |
| 24x24 | 95.5 (92.3..99.4) | 1132 | 2.3 | 531 | 84 |
| 32x32 | 94.0 (92.7..96.6) | 1135 | 2.1 | 529 | 93 |

The window size does not cost speed: 24x24 and 32x32 are within the spread of 12x12. The cost sits in the running entities and the per-tick rig code, not in the area. For reference, the old engine at level 3 on the same server (3 working entities per arena, 3600-tick window) gives 593 episodes/s and 41 566 game ticks/s. This is not a matched comparison: the new load has ten times more running entities, runs Lua every tick and uses a different window, so the old figure says nothing about a regression. A matched comparison with the same layout was not made.

### 13.3 Reply size per step, with and without mask deltas

Command: `python scripts/micro_bench.py --wire --reps 3 --first-id 36 --json runs/arena_wire.json`, 3 repetitions, 64 arenas, 16 random steps (placements and removals), a vocabulary of 12 entities.

| Arena | actions | mask, deltas (hex chars per arena and step) | mask, full rows | ms per step (rcon) with / without deltas |
|---|---|---|---|---|
| 12x12 | 5473 | 300 | 2496 | 10.6 / 26.5 |
| 24x24 | 21889 | 352 | 4992 | 13.5 / 50.6 |
| 32x32 | 38913 | 356 | 6656 | 14.4 / 59.0 |

Deltas cut the mask part of the reply by a factor of 8 at 12x12 and 19 at 32x32, and the delta size is nearly flat in the window size. Sense records are 55 to 61 characters per arena and step and write records 12.
