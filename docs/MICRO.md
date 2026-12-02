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

`.venv/bin/python -m pytest tests/test_micro.py tests/test_micro_levels.py -q`: `test_micro.py` has 60 tests (21 need no server, 39 start
the game), `test_micro_levels.py` 43 (34 pure, 9 game); the 48 game tests took about 2 min 40 s (160 s measured) on a loaded PC.  They use the servers 40-49 and stay clear of
30-33, the default of `micro_train`, `micro_eval` and `micro_bench` with 4 instances.  The checks of Part I, in the first tests of the file:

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
.venv/bin/python -m pytest tests/test_micro.py -q                                   # 60 tests, 39 of them start the game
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
    agent: bool = False          # True: placed as if by the agent (uses inventory, removable, owned): the reverse-curriculum
                                 # prefix, not charged by the cost term.  Its entity must be in the vocabulary (_validate
                                 # refuses it otherwise: the game records every agent entity, Python names only vocabulary
                                 # types).  False: fixed scenery
    params: tuple[tuple[str, float], ...] = ()
    recipe: str | None = None    # a crafting machine starts with this recipe (12.11); an agent-placed one gets TaskSpec.recipes'

@dataclass(frozen=True)
class RewardSpec:
    source: str = "stored"       # "stored" | "smelted" | "produced" | "flow" | "share" | "flow_min" (the last two: 12.11)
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
    fuel_entities: tuple[str, ...] = ()     # burner entities outside the vocabulary (placed by the layout) that need fuel sized
                                            # (a burner machine only in layout_entities is sized too; a burner inserter counts as 0 W)
    fuel_count: int = 0                     # at least this much fuel in every burner entity (long windows, burner inserters)
    layout_entities: tuple[str, ...] = ()   # scenery and rig entities the layout places outside the vocabulary; with the
                                            # vocabulary and fuel_entities they set the arena gap (12.2)
    build_check: str = "manual"             # "manual" (the player's build rules) or "ghost_revive" (collisions only, 12.3b)
    # opt-in engine features of wave 2 (12.11); the defaults reproduce the engine without them
    recipes: tuple[tuple[str, str], ...] = ()   # (entity, recipe): an agent-placed entity of that name starts with that recipe
    recipe_planes: tuple[str, ...] = ()     # recipes that get a plane `recipe:<name>` (at most 16)
    margin: int = 0                         # the arena is larger than the window by this many tiles on every side
    n_sinks: int = 0                        # per-sink counters: exactly this many `role="sink"` chests per arena
    share_every: int = 10                   # reward source "share": sampling interval in ticks

@dataclass
class EpisodeBatch:              # what a level's generator returns for n arenas; build it with KEYWORDS
    ore: np.ndarray              # [n, H, W] uint8, 0..15 (amount = level * ore_unit)
    layout: list[list[Placement]]# one list per arena
    blocked: np.ndarray | None = None   # [n, H, W] bool, water tiles (nothing can be built)
    goal: np.ndarray | None = None      # [n, goal_planes, H, W] float32
    ideal: np.ndarray | None = None     # [n] ideal value of the reward measure (default 1)
    inventory: np.ndarray | None = None # [n, n_types] counts, overriding task.inventory for this episode
# (the field order above is the code's; ore and layout are positional, everything else is given by keyword)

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
    instance_ids: tuple[int, ...] = (30, 31, 32, 33); arenas_per_instance: int = 256   # 25 to 45 % more episodes/s than 64
    arena_gap: int = 4           # at least this many empty tiles between arenas; the real gap is max(this, ArenaSpec.min_gap)
    arena_gap_override: int | None = None   # test only: exactly this gap, no checks (the leak control test uses it)
    seed: int = 0; device: str = "cpu"
    game_speed: float = 100000.0; idle_speed: float | None = 100.0; start_timeout: float = 120.0
    mask_deltas: bool = True     # False: the mod sends the full mask rows every reply (measurement only)
    final_obs: bool = True       # False: info has no final_obs and the end-of-episode sense is skipped (about +10 % episodes/s)
    lane_capacity: float | None = None      # None: the mod measures it on a fresh belt (4 items per lane and tile)
    rig_every: int = 1           # feeder and drain rigs act every this many ticks (measurement rigs only; 4 is exact, 13.5)
    fuse_calls: bool = True      # False: separate mark / collect / sense calls (measures the saving of 13.5)

class ArenaVecEnv:               # same shape of interface as MicroVecEnv / MacroVecEnv
    spec: ArenaSpec
    num_envs, obs_dim, obs_shape, n_actions, device, placement_steps
    reset(seed=None, batch=None) -> (obs, mask)           # batch: an EpisodeBatch for all num_envs arenas
    step(actions) -> (obs, mask, reward, done, info)      # obs [N, C*H*W] float32, mask [N, A] bool (torch)
    action_seconds(actions); pop_stats(); close(); context manager
    ground_truth(env_ids=None) -> list[dict]              # the mod reads the arena back from the surface
    brute_force_mask(env_ids=None) -> np.ndarray          # fresh can_place_entity for every action
    server_status() -> list[dict]; wire_bytes -> dict     # reply bytes per op, summed since creation
    gap: int                                              # the arena gap actually built
```

**Arena gap.**  Arenas share one surface, separated by out-of-map tiles.  Things that act at a distance
would connect across the border if the gap were short: an underground belt (`max_distance`), a pipe to
ground (`max_underground_distance`), a pole's copper wire (`maximum_wire_distance`) and supply area, an inserter's
and a drill's reach, and the radii of a roboport or a beacon.  `ArenaSpec.reach` reads these fields generically
from the data dump for every entity of the vocabulary, `fuel_entities` and `layout_entities` (the whole prototype is
walked, fluid boxes included, plus the length of the pickup, insert and drop vectors) and
`ArenaSpec.min_gap = 1 + ceil(largest reach)`; `ArenaVecEnv.gap = max(cfg.arena_gap, min_gap)`.  At reset
`ArenaSpec.check_layout` raises for a layout entity whose reach is not below the gap (list it in
`TaskSpec.layout_entities`).  The reach is measured from the entity's centre, so the gap is a little larger than needed.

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
anchor now (under the task's build check, 12.3b), the arena's inventory holds one of that entity, and the arena is not finished; (remove) the
tile is covered by an entity the agent itself placed (`Placement.agent` included); `done` is always
true.  Invalid actions never reach the game: they count as `done` (`invalid` in the episode summary).

### 12.3b The build check (`TaskSpec.build_check`)

`can_place_entity` takes a `build_check_type`, and the two that matter differ.  **`"ghost_revive"`** (the call's default) asks about
collisions with tiles and entities only; it skips the prototype's `tile_buildability_rules` and does not look for resources.  It is
the check of `MicroVecEnv` and levels 1 to 3, which stay exactly as they were; their random baselines ("drills on ore 14 %") reflect it,
and a level that must stay comparable with the old level 3 (the same level through the arena) asks for `build_check="ghost_revive"` explicitly.
**`"manual"`** is the player's check and the **default of the arena** (ruling of the project manager under the owner's decision "fidelity before win rate").
It differs from `ghost_revive` for three of the 25 entities that were compared on an empty 16 x 16 arena with a water strip, as measured by the reviewer of this
slice: the offshore pump (14 anchor-directions against 652: only on the shore facing the water), the electric mining drill (196 against 560) and
the burner mining drill (100 against 660): a drill needs resources in its mining area.  The other 22 (every belt, pipe and pole type included)
are identical, and `test_masks_of_the_other_entities_are_identical_under_both_check_types` checks that on random states.  A pump placed on
land under `ghost_revive` reads "working" in the status planes but pumps nothing (fluid 0, `test_a_pump_on_the_shore_pumps_water_and_a_pump_on_land_does_not`),
so the working-status plane is misleading for it; a pump on the shore fills its pipe (100 water).

What the mod passes: `can_place_entity{name, position, direction, force = "player", build_check_type = manual}`.  `forced` is only read for the ghost
check types and `inner_name` only for ghosts, so no other argument is needed and no character or player is involved; nothing in `manual` demands
anything a script cannot supply.  The rule is now: **legal = `manual` and not `surface.can_fast_replace{name, position, direction, force = "player"}`**
(`can_fast_replace` takes no `build_check_type`; confirmed with `tools/apidoc.py`).  The reason is that `manual` answers "placeable" for every
click that would not build a new entity but change an old one: an inserter or belt on an identical one with another direction (rotate), a wooden chest
over nothing but an iron chest (replace), a burner inserter, stone furnace or small pole by a better one (upgrade), a pipe by a pipe-to-ground.  `create_entity`
does not do that; it stacks a second entity on the first.  `can_fast_replace` is true in exactly those cases (checked in the real game for inserter on inserter,
belt on belt, burner inserter to inserter and to fast inserter, wooden chest to iron chest, stone furnace to steel furnace, pipe to pipe-to-ground, small pole
to medium pole; `test_manual_allows_nothing_that_would_stack_two_entities_and_ignores_items` also runs all 28 x 28 pairs of ladder entities on one tile and
finds no pair that `manual` allows and `can_fast_replace` does not).  An earlier version of the rule asked `ghost_revive` as well, which also removed these cases, but
`ghost_revive` refuses a tile with an item on the ground, so the mask went stale whenever a drill or inserter spilled items during a run (found by
the third review; `test_items_spilled_on_the_ground_do_not_change_the_mask_and_do_not_block_a_build` and
`test_the_mask_equals_the_game_after_every_run_of_a_random_episode_with_ore_water_and_spills` fail on that rule and pass on this one).
The brute-force mask (`arena_mask_check`) asks the same questions, and `create_entity` is only reached through the mask.

**A placement action means "build on free ground".**  Fast-replace, rotate-in-place and upgrade-in-place are not placement actions here.  They are done as
remove plus place, which the action space has (the remove channel, 12.2) and which an executor that calls `create_entity` can do; the cases above are credited to the review.
This is deliberate: a replace action would need its own channel and its own semantics for the items in the old entity, and the executor stacks, not replaces.
**Items on the ground do not block a build under `manual`**, as for a player (the item is picked up or sits under the entity); `ghost_revive` refuses them for the
inserter, chest, pipe, pole, furnace and assembler.  Belts, splitters and undergrounds are allowed by both.

**`ghost_revive` tasks may not have scheduled runs.**  `TaskSpec` raises when `build_check == "ghost_revive"` and `runs` is non-empty.  Items that drills and
inserters drop during a run block placement under that check and nothing re-asks the anchors, so the mask would go stale.  Only the old level 3 and the
kitchen tests use `ghost_revive`; none has a mid-run (`test_a_ghost_revive_task_cannot_have_scheduled_runs`).

What else can change the game's answer over ticks under `manual`, as examined for the third review: ore depletion (handled, below); entities that die or are created
by the game (nothing in the arena takes damage, no enemies, no spawners, no entity is created except by the mod and by drills and inserters dropping *items*, which `manual`
ignores; boilers and engines that run out of fuel stay); items inside the collision box of a big entity not yet placed (a 3 x 3 assembler and furnace over an item
read legal in the real game, as for the 1 x 1 entities); resource entities (they only shrink and vanish, never appear; handled); tiles (the mod changes them only at reset,
and `arena_reset` destroys everything in the arena, items included, before it builds).  Not examined: a mod or script outside this one that adds entities.

The legality of drills and pumps depends on resources and water, which are placed at reset: the base rows (computed on an empty arena) are
re-asked in both directions after water is set, and for drills only at the anchors whose mining area can reach an ore tile (the
radius from the prototype).  Ore can run out during a scheduled run, which turns drill anchors from legal to illegal (it never turns one legal): every
`arena_sense` after a run therefore re-asks the free drill anchors and returns the changed rows with the sense records (`m`), so mask deltas stay exact
(`test_ore_that_runs_out_changes_the_drill_mask_and_the_mask_follows`, `test_mask_deltas_stay_exact_under_manual_with_ore_and_water`).  Water
never changes during an episode.

### 12.4 Observation (`obs` is `[N, C*H*W]`, `spec.unflatten` gives `[N, C, H, W]`)

Planes in this order; `spec.plane(name) -> index` (for example `spec.plane("occ:transport-belt")`,
`spec.plane("dir:2")`), `spec.plane_names`.

| plane | content | written when |
|---|---|---|
| `ore` | amount / (15 * ore_unit) | reset |
| `occ:<entity>` per vocabulary entity | tile covered by an entity of that type | placement, remove |
| `dir:0..3` | tile covered by a directional entity facing N / E / S / W | placement, remove |
| `drop`, `pick` | the game's drop / pickup position of a placed drill or inserter lies here | placement, remove |
| `fixed` | tile covered by scenery or a non-removable layout entity (never by an `agent=True` one); a scenery entity of a vocabulary type is in its `occ:` plane too, so an agent-built entity is `occ` and not `fixed` | reset |
| `blocked` | water tile | reset |
| `open_belt` | a belt, underground or splitter whose output has no belt to go to (`belt_neighbours.outputs` empty) | placement, remove (the neighbours too), every run |
| `open_pipe` | a pipe with fewer than two neighbours, or a pipe-to-ground connection with no neighbour (`get_fluid_box_pipe_connections`) | same |
| `powered` | tile inside the supply area of a pole whose network holds a power source | same |
| `st:working`, `st:no_power`, `st:waiting`, `st:blocked` | the game's `entity.status` of the entity on the tile, grouped | after every run |
| `fill` | share of a belt tile's lane capacity or of a pipe's volume in use | after every run |
| `item:<name>` per `task.items`, `fluid:<name>` per `task.fluids` | amount of that item (belts: per lane capacity; chests and machines: per stack) or fluid on or in the entity | after every run |
| `recipe:<name>` per `task.recipe_planes` (opt-in, 12.11) | tile covered by an assembling machine whose recipe is that one; sits after the fluid planes and before the goal planes | placement (and reset), cleared by remove |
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

`reward = scale * value / ideal - cost_weight * sum(cost[entity] for entities the policy placed and kept)`

(the reverse-curriculum prefix, `agent=True` entities of the layout, is not charged, and removing one of them refunds nothing;
at the default `cost_weight=0` the term is 0 either way)

with `value` = items of `item` that arrived in all chests during the window (`stored`), products
finished by furnaces (`smelted`) or by assemblers (`produced`), or items per minute that arrived in the
chests flagged `sink` (`flow`), or, opt-in (12.11), the share of the window in which every tracked entity met its condition (`share`) or the
lowest per-sink flow (`flow_min`).  `info` holds `terminated`, `truncated`, `final_obs` (absent when
`ArenaConfig.final_obs` is False), `terms`
(`value`, `cost`) and `episodes` (per arena: `env return length value stored smelted produced drained
sink flow placed removed invalid steps spent assisted prefix`, plus `sinks` with `n_sinks` and `share`, `share_samples` with the source `share`).
`assisted` is true when the arena's layout held entities placed `agent=True` (the reverse-curriculum prefix) and `prefix` counts them: the
episode-level flag that makes the history guard of docs/MICRO_LEVELS.md section 2 unnecessary for anyone who reads the episode dicts.  Arenas reset in place when the episode ends.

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
`arena_step` takes `mark` (and `item`): the reward counters are snapshotted at its end, which saves a call when
no scheduled run follows the last placement step; `arena_sense` takes `mark` as well; `arena_collect` takes
`sense` and returns the end planes in `s`.  `arena_setup` takes `gap` and `rig_every` and returns the
measured `lane_capacity`.
Ops: `arena_setup`, `arena_reset`, `arena_step`, `arena_sense`, `arena_mark`, `arena_collect`,
`arena_dump`, `arena_mask_check`, `arena_status`.  Limits: arena side <= 32, 4 hex digits per action
(65 535 actions), 255 mask classes, 65 535 arenas per server.

### 12.8 The plane encoder and the job protocol pieces slice E reuses

`mod/factorio_rl_micro/scripts/planes.lua` is the master; `mod/factorio_rl_bridge/scripts/planes.lua` is
a byte-identical copy written by `scripts/sync_planes.py` (`--check` exits 1 when they differ;
`tests/test_micro.py` has the hash test).  Nothing under `mod/factorio_rl_bridge` requires the copy yet: that is planned, the executor
slice (E) will use it, so the sync only guards code that is not loaded for now.  Edit the master, then run the script.  It does not
depend on the arena code:

```lua
local planes = require("scripts.planes")
planes.CODE                          -- plane code table (see 12.7)
local enc = planes.new{ types = {name -> 0-based index}, items = {name -> index}, fluids = {name -> index},
                        lane_capacity = 4,        -- optional: items per belt lane and tile; the arena setup measures it
                        directional = {name -> true}, fluid_volume = {name -> volume} }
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

Changes made after the interface commit, all additive.  `TaskSpec` gained `fuel_entities`, `fuel_count` and
`layout_entities`.  `Placement.params` understands two keys: `watts` (the power source rig) and `lanes` (the feeder
rig, 1 or 2 lanes).  The dump gained `paired` for undergrounds, `fluid_neighbours` for pipes and `open_connections`
for pipes to ground.  Episode dicts carry a `sink` count next to `stored`.  `ArenaSpec` accepts any entity name that the
data dump knows, not only the ones in a level's vocabulary, for the measurement rigs.

After the first review (all of them measured, section 13):

- **Arena isolation.**  The gap between arenas is sized from the prototypes (12.2); the first version used a constant 4 and an
  underground belt, a pole and a pipe to ground at the shared border of two arenas connected across it.
  `tests/test_micro.py::test_neighbouring_arenas_do_not_connect_across_their_shared_border` probes all three and
  `test_the_leak_is_real_without_the_computed_gap` shows that the same layout does connect with `arena_gap_override=4`.
- **`powered` plane.**  A pole counts as powered when its network can produce: the rig's power source interface at once,
  anything else (steam engine, solar panel, ...) through `LuaEntity.electric_network` ->
  `LuaElectricSubNetwork.parent_network` -> `LuaElectricNetwork.flow_last_tick.maximum_production > 0`, which is the energy per tick
  that the producers could supply at the last network update.  It is 0 for an empty network and for a generator without fuel
  (and also for any network before its first tick: a producer built by the agent shows up at the next scheduled run or at the
  end of the episode, when the dynamic planes are read again).  Test with a real solar panel:
  `test_the_powered_plane_counts_a_real_generator_not_only_the_rig_source`.  A steam engine was not used: it needs a boiler, a pump and water.
- **Footprints.**  `entity_info` takes `tile_width` and `tile_height` from the prototype where the dump has them and falls back to
  the ceiling of the collision box.  The offshore pump is 1 x 1 by its tile size and its box is 1.2 x 1.35.
  The mod reads the collision box of every entity it places and widens the re-asking of `can_place_entity` by the number of tiles
  by which a box sticks out of its footprint (`A.margin`; 1 for the pump, 0 for the rest of the ladder), because a pump placed
  beside an anchor changes the legality of anchors that its footprint does not touch.  After the water tiles of an
  episode are set, the mask rows are re-asked in both directions (the base rows are computed on dry land).  (The first
  version of this item concluded that the game lets a pump stand anywhere on land.  That was wrong: it was the `ghost_revive` check, see 12.3b.)
- **Build check.**  `TaskSpec.build_check`, default `"manual"` (12.3b); `"ghost_revive"` reproduces the old levels.  `reset(batch=...)` now
  validates an explicit batch exactly like a generated one (`ArenaVecEnv._validate`: shapes and the layout reach check).
- **Splitter.**  Each of the two output tiles of a splitter has its own open flag in `open_belt` (the tile is open when no belt stands in
  front of it); `Enc:open_flags(e, ctx)` returns a third value, the per-tile table.
- **Save and load.**  The list of dynamic plane codes lives in `storage.arena` (it is plain data); the encoder object is rebuilt on
  demand.  `test_a_saved_and_reloaded_server_continues_the_episode` stops the server with a save, restarts it, compares the sense
  reply and finishes the episode.
- **`lane_capacity` is measured** at setup (12.10).
- **Speed (13.5).**  `arena_step` takes `mark`, `arena_sense` takes `mark`, `arena_collect` takes `sense` (fewer RCON calls per
  episode), `ArenaConfig.final_obs=False` skips the end-of-episode sense, `rig_every` thins the measurement rigs, and
  `arenas_per_instance` defaults to 256.

### 12.10 Design choices of this slice

The document was not specific on the following points, and the most conservative reading was taken.

- **Arena size equals window size** (by default; `TaskSpec.margin` makes the arena larger, 12.11).  The window is at most 32 x 32 (the 32-bit
  mask rows); a window that MOVES (level 11's re-centring) is not built.
- **`supports_direction` cannot cross-check the direction count.**  The game reports true even for furnaces.  Setup raises only when the data
  dump says an entity has several directions and the game says it has none.  *Hand-written heuristic:* the dump gives no field for
  "rotatable"; `entity_info` calls an entity directional when it has a drop or insert vector, is a belt kind, has a non-square
  footprint, or has fluid-box connections on fewer than four sides.  A new vocabulary entity that this rule gets wrong is caught by the
  setup comparison in one direction only; every entity of the ladder was checked by `test_every_channel_places_removes_and_shows_in_its_plane`.
- **Mask classes.**  Channels of one entity whose rotated footprints are equal share mask rows.  The offshore pump is the exception, because the
  legality of a pump under the `manual` check depends on the direction (it must face the water).
- **Build check.**  The arena defaults to the player's rules (`manual`, 12.3b).  The old levels 1 to 3 and `MicroVecEnv` use `ghost_revive`, so their
  random baselines ("drills on ore 14 %") reflect a check that lets a drill stand anywhere; the oracle scores do not change.  The legal set is `manual` and not
  `can_fast_replace`; placement means "build on free ground", rotate, replace and upgrade are remove plus place, and items on the ground do not block under
  `manual`.  A `ghost_revive` task cannot have scheduled runs (12.3b).
- **Open ends.**  "Open" means *no belt or pipe after*, not "unfinished": the last belt that feeds a sink inserter reads open, and a finished
  line is open at its terminus.  A belt, splitter tile or underground exit is open when no belt stands in front of it
  (`belt_neighbours.outputs`).  An underground entrance is open only until it has its exit (`underground_belt_neighbour`).  A pipe is open when
  it has fewer than two fluidbox neighbours (so a 2 x 2 block of pipes, where every pipe has two neighbours, reads closed everywhere).  A pipe to ground has a
  single flag for "unpaired" and "surface side free": it is open when any of its connections has no target.  When an underground piece
  or a pipe to ground is placed or removed, its partner is refreshed as well.  A splitter has one flag per output tile.
- **Remove destroys the contents.**  Removing an entity destroys it with whatever it holds: a removed chest returns the chest to the inventory and its
  contents vanish.  The executor in a real game must return the contents (slice E).
- **Rewards.**  `stored` counts chests that were placed by the agent or carry the role sink.  `flow` counts only sink chests, per minute.
- **Remove** is valid on any tile of an agent-placed entity.  Scenery cannot be removed.
- **Variable-length episodes.**  If every arena has chosen done before the last placement step, the episode ends at once: the remaining
  scheduled runs still execute in place (fast-forward, so that the clock of all arenas stays equal) and the window follows.  Episodes
  therefore have different lengths: slices B and D must count episodes from the returned `info["episodes"]` (one dict per arena that finished,
  with its own `steps`), not from steps.
- **Fuel.**  `TaskSpec.fuel_entities` and `fuel_count` size the free fuel of burner entities that are not in the vocabulary (a burner
  machine named only in `layout_entities` is counted too).  *Hand-written
  abstraction:* a burner inserter's burner power is forced to 0 in `entity_info` (the fuel count is sized by the machines, a burner
  inserter lives on a few coal for hours).  This is a training-rig abstraction under the owner's decision "free fuel until the fuel level is
  trained": it makes a burner inserter's fuel free, not its work.
- **Power.**  No power-lattice helper was written.  Poles are ordinary entities that the oracle places.
- **Rig roles.**  `feeder` and `drain` exist only for measurements and for the benchmark levels.  They are not part of any training level.
- **`lane_capacity`.**  Setup measures it: it fills a fresh belt of the vocabulary lane by lane with `LuaTransportLine.insert_at` over the
  line length and takes line length divided by the widest gap between accepted items (the first two items at the very back edge may sit
  closer), 4 on this game; `cfg.lane_capacity` overrides it.  The measured density of a saturated belt tile is 8.0 items (two lanes), which confirms it.
  If the vocabulary and the game had no belt at all the code falls back to 4.
- **Status groups** are the four plane groups of the `ST` code (12.8).

### 12.11 Opt-in engine features (wave 2, slice T)

The four gaps of this section's old "Left for later" list.  Every one is a field of `TaskSpec` / `Placement` / `RewardSpec` whose default is the
engine as it was: a task that switches none of them on has the same fingerprint (`ArenaSpec._extras()` is empty and adds nothing to it), the same
`arena_setup` request apart from one more element in each layout record (the recipe, empty), the same planes and the same rewards.  Checked for
levels 3u, 4, 5, 6, 7, 8a, 8b, 9: sha256 of ore, layout, blocked, goal, ideal and solutions at seeds 0 and 7 (300 arenas, also at k = 1 and 2),
the task description, the spec fingerprint, the plane names and `n_actions` are equal on origin/Yunushans_Branch 6026e5f and on this branch;
and the game values of the oracle and of the random policy (docs/MICRO_LEVELS.md section 7).

**Recipes** (the interface of an assembling machine).  `Placement.recipe` sets the recipe of a layout entity (`LuaEntity.set_recipe`) before
it is registered; `TaskSpec.recipes = ((entity, recipe), ...)` gives every AGENT-placed entity of that name (a step, or a reverse-curriculum
prefix entity without its own recipe) that recipe.  The recipe is therefore chosen by the task, not by the agent: "insert into an assembler"
needs only that the machine makes something.  Observed: `TaskSpec.recipe_planes = (recipe, ...)` adds a static plane `recipe:<name>` per
recipe (code `RECIPE + k`, 112 to 127 in `planes.lua`, written by `Enc:static` for an `assembling-machine` whose `get_recipe()` is that
recipe, cleared by remove like the other entity planes); `arena_dump` reports `recipe` per machine.  Recipe names are checked against the
data dump at construction and again against `prototypes.recipe` in the game.  A recipe the machine cannot use is refused, not left silent:
`TaskSpec` rejects (from the dump) a recipe whose categories the machine cannot craft (`iron-plate` is smelting: the game would leave the
machine without a recipe and without a plane) and one that is not enabled at the start (`engine-unit` is set and shown but the machine reports
`recipe_not_researched` and makes nothing); the mod checks `LuaForce.recipes[r].enabled` in `arena_setup` and that `get_recipe()` names the recipe
after `set_recipe` in `a_create` (an error otherwise).  `set_recipe`'s return value (the items it removed) is ignored: recipes are set on fresh,
empty entities.  Tests: `test_a_recipe_is_set_by_the_task_and_shown_in_its_plane`, `test_a_recipe_the_machine_cannot_use_fails_loudly_in_the_game`,
and the two cases in `test_the_new_task_fields_are_off_by_default_and_validated`.

**Share of the window** (`RewardSpec("share", share=((entity, "working" | "fuelled"), ...))`).  While a reward window is open the mod samples
every `TaskSpec.share_every` ticks (default 10; `game.tick % every == 0`, from the tick after the mark to the collect) and counts, per arena,
one sample and, when the arena holds at least one tracked entity and EVERY tracked entity (scenery or built) meets its condition, one hit.
`working`: `LuaEntity.status == defines.entity_status.working`.  `fuelled`: a non-empty fuel inventory or `LuaBurner.remaining_burning_fuel > 0`.
`value = hits / samples` in 0..1 (so the ideal of a level using it is 1.0), `info["episodes"][i]["share"]` and `share_samples` repeat it.
It samples; it does not integrate (a state shorter than `share_every` ticks can be missed).  Test:
`test_the_share_source_counts_the_part_of_the_window_a_machine_was_working` (a furnace with one coal reads the share of the window one coal lasts,
fuel value over power from the dump, to 0.02).

**Per-sink counters** (`TaskSpec.n_sinks = n`).  The layout holds exactly `n` chests with `role="sink"` per arena (checked); `arena_collect`
appends, after its five counters, one counter per sink chest in layout order, and `info["episodes"][i]["sinks"]` lists them (the old `sink` is
their sum).  `RewardSpec("flow_min", item)` pays the LOWEST per-sink flow (items per minute), so a layout that serves one of two sinks scores 0
where `flow` pays for it.  Test: `test_per_sink_counters_report_every_sink_and_flow_min_is_the_lowest`.  Not built: per-SOURCE attribution (which
of two sources fed a sink).

**Arena larger than the window** (`TaskSpec.margin = m`).  The arena is `size + 2m` tiles on a side and the window (the planes, the mask, every action)
is its centre `size x size`.  Layout entities may stand anywhere in the arena: `Placement.x, y` stay window coordinates and may be negative or
beyond `size - 1` down to `-m` and up to `size + m - 1` (checked per tile in `_validate`); agent-placed entities must stand in the window.  What
stands in the margin is in no plane and the agent cannot build there, but the game simulates it: an inserter on the window edge can take from a
chest in the margin, a pole's wire reaches into it.  Ore, water and goal planes are window-sized.  **A multi-tile entity never sticks out of the window**: over the margin's ground the game would accept
an anchor whose footprint leaves the window (the first version allowed all 28 such anchors of a 3 x 3 machine in an 8 x 8 window, and a step on one
crashed in Python), so the base rows in `arena_setup` and the loop in `arena_mask_check` allow an anchor only when `x + w <= W` and `y + h <= H`, as
`a_refresh` already did (with margin 0 those tiles were out of the map, so nothing changes by default).  Test:
`test_a_multi_tile_entity_under_a_margin_is_never_allowed_to_stick_out_of_the_window`.  In the mod `ar.ox, ar.oy` remain the WINDOW
origin (so the plane encoder, which already clips writes to `ctx.W x ctx.H`, the mask and every record are unchanged), the arena pitch is
`size + 2m + gap`, and the base mask rows are asked at the window of arena 0.  Test:
`test_an_arena_larger_than_the_window_holds_scenery_outside_it_and_the_mask_stays_exact` (including the brute-force mask).

**Assisted flag.**  See 12.5: `assisted` and `prefix` in every episode dict, always present.

**Wire format.**  `arena_setup` takes, only when set: `margin`, `recipes` {entity -> recipe}, `recipe_names` (the plane order), `n_sinks`, `share`
(list of [entity, condition]), `share_every`, and answers `margin`; a layout record has an 11th element, the recipe ("" for none); `arena_collect`
answers per arena `smelted produced stored sink drained` (6 hex digits each), then `n_sinks` counters, then, with the source `share`, `hits` and
`samples`; Python reads `5 + n_sinks + 2` fields in that order (`ArenaVecEnv.n_counters`).  `planes.lua` gained the code `RECIPE = 112` and
the encoder option `recipes` (name -> index); the bridge copy is regenerated by `scripts/sync_planes.py`.

### Left for later (what the opt-in features above do not cover)

- **The agent choosing a recipe.**  The recipe is the task's.  A task in which the agent picks one needs a recipe dimension in the action layout
  (a variant of the assembling machine per recipe, as `underground-belt` has `input` / `output`) and its mask rows.
- **Several ingredients, fluid recipes.**  Level 12a is one ingredient, one product; `Level12a` refuses other recipes.
- **A window that moves** (level 11's re-centring 32 x 32 window over an arena of up to 64 x 64): `margin` gives scenery around a FIXED window;
  there is no action that moves the window and no mask for the rest of the arena.
- **Per-source attribution** (level 10's merge) and a reward that counts delivered energy (level F1).
- **A time-integrated share** (the share samples every `share_every` ticks).

## 13. Measurements of the arena engine (slice A)

All numbers come from the real game (Factorio 2.1.25, headless, one fresh server per repetition) and from the commands below, run from the
repository root with the instance ids 36 to 39.  The game is deterministic, so repetitions of the throughput rigs agree to the last digit; the spread
shown is min and max over three repetitions.  The abstraction is the arena rig: a chest filled to the brim on the source side, a free electric source
for the electric inserters, a sink or drain on the other side, a warm-up of 1200 ticks and a measured window of 18000 ticks (five minutes of game
time).  The PC was shared and loaded while the speed figures were taken (they move by 10 to 30 % between passes, see 13.2); the
throughput figures of 13.1 do not depend on load.

### 13.1 Throughput of the logistics pieces

Command: `python scripts/micro_bench.py --measure --reps 3 --first-id 36 --json runs/arena_measure.json`, 3 repetitions (again with `--rig-every 4`, 1
repetition: identical to the last digit, see 13.5).

| Piece | Measured (chest to chest) | Chest to belt | Wiki value (LEARNED_LOGISTICS 2.6) |
|---|---|---|---|
| burner inserter | 0.790 items/s | 0.790 | 0.79 |
| inserter | 0.857 items/s | 0.857 | 0.86 |
| long-handed inserter | 1.250 items/s | 1.250 | 1.25 |
| fast inserter | 2.500 items/s | 2.500 | 2.5 |
| yellow belt, both lanes | 15.000 items/s | | 15 |
| yellow belt, one lane | 7.500 items/s | | 7.5 |
| items on a saturated belt tile | 8.0 | | 8 |

The largest underground gap that connects is 4 tiles: gaps 0 to 4 carry 15.0 items/s into the drain and gaps 5 to 8 carry nothing, in all three
repetitions.  This equals the wiki value and the prototype field `max_distance` (5 tiles from entrance to exit, 4 between them).

Disagreements with section 2.6: none.  One caution for later readers: a first run with a 600-tick warm-up gave 14.94 items/s for the belt, because
the first items need about 670 ticks to reach the drain and the window then contained a startup transient.  The warm-up default is therefore 1200 ticks.

**Inserter cycle time (an empirical fit, not checked against the engine).**  The four measured throughputs are matched by a cycle of two legs of
`ceil(0.5 / rotation_speed) - 1` ticks each, plus nothing else: 76 ticks for the burner inserter, 70 for the basic one, 48 for the long-handed one and
24 for the fast one (items per second = 60 / cycle: 0.789, 0.857, 1.25, 2.5).  This is a fit found by the reviewer of this slice, who checked that it
reproduces all four numbers; it was not checked against the game's source or against more inserter types, and it differs from the design
document's derived 71.4 ticks and 0.84 items/s for the basic inserter (measured: 0.857).  **Chest to belt equal to chest to chest** was measured only for an empty
belt that runs straight on from the inserter into a drain, so it says nothing about an inserter that has to wait for a gap on a busy belt.

### 13.2 Speed of the engine at 12, 24 and 32 tiles, and against the old engine

*First benchmark* (`python scripts/micro_bench.py --arena-bench --reps 3 --first-id 36 --json runs/arena_bench.json`, one server, 64 arenas, 30
running entities per arena = three belt lines with a feeder and a drain, 4 random placements, 600-tick window): 91.5 episodes/s at 12x12 (90.7..92.2),
95.5 at 24x24 (92.3..99.4), 94.0 at 32x32 (92.7..96.6), 1100 game ticks/s in all three, against 593 episodes/s and 41 566 ticks/s for the old level 3.
Arena size costs nothing.  The first version of this section blamed "the running entities and the per-tick rig code" in general and called the
comparison unmatched.  The reviewer's matched measurements show what it is.

**Matched measurements by the reviewer of this slice** (a shared, loaded PC, mostly single runs; 12x12 window, 3600-tick final window unless noted).
Rows are servers x arenas per server; ticks/s are game ticks of one server.

| Layout | Path | Servers x arenas | episodes/s | ticks/s |
|---|---|---|---|---|
| level 3 (4 entities, oracle) | old `MicroVecEnv` | 1 x 64 | 814 / 782 | 55-56k |
| level 3, 4 actions | new arena | 1 x 64 | 728 / 759 (14.0 plates) | 56-58k |
| level 3 at 24x24 | new arena | 1 x 64 | 674 | 53k |
| empty arenas | new arena | 1 x 64 | 1246 | 92k |
| 32 working entities, no rig roles | new arena | 1 x 64 | 253 | 23k |
| 30 belts with feeder and drain rigs | new arena | 1 x 64 | 29.6 (141.8 with a 600-tick window) | about 1700 |
| the same 30 belts without rig roles | new arena | 1 x 64 | 460 | 78k |
| level-8-band-A-like, 600-tick run after step 3 | new arena | 1 x 64 | 358 (462 without the mid-run; 345 at 24x24) | 26k |
| level-8-band-A-like | new arena | 1 x 256 | 445 | |
| level-8-band-A-like | new arena | 4 x 256 | 1477 / 1476 | |
| level 3 | old / new | 1 x 256 | 1304 / 1111 | |
| level 3 | old / new | 4 x 256 | 4469 / 4611 against 3346 / 3437 | |
| 32-entity chains | new arena | 4 x 256 | 592 | |

Conclusion: the 1100 ticks/s of the first benchmark are almost entirely the per-tick Lua of the measurement rigs (`on_tick_rig`), about 13 times
slower than 32 working entities without a rig, and no wave 1 training level uses feeders or drains.  On the same layout the new path equals the old one at 64
arenas and is about 25 % slower at 4 x 256 (per-step Lua and RCON calls, the end-of-episode mark / collect / sense calls, the reset).  A 4-entity level trains
at about 1100 episodes/s per server and 3400 on four, a 10-entity belt level at about 450 and 1480; 20 M episodes cost about 1.6 h per seed at the
level-3 rate and 3.8 h at the belt-level rate.

*Correction (13.6).* These rates hold for levels without an electric network.  An arena with a pole costs the game about 0.22 microseconds per tick for its network
(`electricNetworkUpdate`), so a level with one network per arena runs at 5 000 to 10 000 game ticks/s at 256 arenas instead of 20 000 to 60 000, and its training rate is
three to ten times lower than the figures above; 13.6 has the measurements and the levels' side of the remedy.

**My reruns** (command `python scripts/micro_bench.py --speed --reps 3 --first-id 36`, 3 repetitions, 6 episode batches per repetition, 3 at 4 x 256; the
default is the code after the speed-ups of 13.5; the PC was loaded by other work, so only the ratios inside one pass mean something):

| Layout | Path | Servers x arenas | episodes/s (mean, min..max) | ticks/s |
|---|---|---|---|---|
| level 3 | old `MicroVecEnv` | 1 x 64 | 573 (527..650) | 39 800 |
| level 3, 4 actions (14 plates, 0 invalid) | new arena | 1 x 64 | 623 (541..688) | 47 600 |
| level-8-like (48 plates per minute in the sink, 0 invalid) | new arena | 1 x 64 | 397 (370..439) | 34 300 |
| level 3 | old / new | 1 x 256 | 924 / 769 | 17 600 / 18 500 |
| level 3 | old / new | 4 x 256 | 3229 / 2490 | 16 400 / 16 900 |
| level-8-like | new arena | 4 x 256 | 1453 (1436..1463) | 9 400 |

At 64 arenas the new path is at the old one (623 against 573 here, 728 against 814 for the reviewer: the sign changes with the load); at 256 arenas per server it is
17 % (1 server) to 23 % (4 servers) slower, which agrees with the reviewer's "about 25 %".  The level-8-like figure at 4 x 256 (1453) agrees with the
reviewer's 1477.  Larger servers (256 arenas) are 23 % faster per server than 64 for level 3 (769 against 623 episodes/s).

### 13.3 Reply size per step, with and without mask deltas

Command: `python scripts/micro_bench.py --wire --reps 3 --first-id 36 --json runs/arena_wire.json`, 3 repetitions, 64 arenas, 16 random steps
(placements and removals), a vocabulary of 12 entities.  (The numbers were taken before the review changes; the gap does not change a reply.)

| Arena | actions | mask, deltas (hex chars per arena and step) | mask, full rows | ms per step (rcon) with / without deltas |
|---|---|---|---|---|
| 12x12 | 5473 | 300 | 2496 | 10.6 / 26.5 |
| 24x24 | 21889 | 352 | 4992 | 13.5 / 50.6 |
| 32x32 | 38913 | 356 | 6656 | 14.4 / 59.0 |

Deltas cut the mask part of the reply by a factor of 8 at 12x12 and 19 at 32x32, and the delta size is nearly flat in the window size.  Sense
records are 55 to 61 characters per arena and step and write records 12.

### 13.4 The arena gap and what it costs

Computed from the data dump by `ArenaSpec.min_gap` (12.2): the yellow underground belt reaches 5, a fast one 7 and an express one 9; the small pole's
wire reaches 7.5 (medium 9, big 32, substation 18); the pipe to ground reaches 10; a long-handed inserter 2.2; the electric drill 2.49; a beacon 3; a
roboport 55 (a roboport vocabulary would make the gap 56, which is a reason to give it its own arena size).  So the gap is 1 + ceil(largest reach):

| Vocabulary contains | Gap |
|---|---|
| chests, belts, splitters, inserters, furnaces, drills | 4 (the configured minimum; the largest reach is 2.49) |
| a yellow underground belt | 6 |
| a small electric pole | 9 |
| a pipe to ground | 11 |
| a substation | 19 |

The wave 1 vocabularies need 4 (no underground, pole or pipe to ground), 6 (belt levels with undergrounds), 9 (poles) or 11 (a vocabulary with a pipe to ground).
Cost, level 3 at 1 x 256 arenas, 3 repetitions each, two interleaved passes: gap 4 against gap 11, 1051 against 1007 episodes/s (-4 %) and 785 against 769 (-2 %), start of the
server including the first reset 2.4 against 2.0 s and 2.8 against 2.9 s: within the noise of the machine.  The surface is larger by (W + gap)^2 / (W + 4)^2 (1.4 x
for 12-tile arenas and a gap of 11); `arena_setup` sets one tile per tile of the surface, which is cheap next to the reset of 256 arenas.
No limit on arenas per surface was met (256 arenas with a gap of 11 were built).

### 13.4b What the `manual` check costs

Level 3 through the arena (4 actions, 14 plates, 0 invalid), 1 server x 256 arenas, 3 repetitions per pass, three interleaved passes
(`python scripts/micro_bench.py --speed --speed-rows 2 --reps 3 --first-id 36 --check manual|ghost_revive`):
`ghost_revive` 828, 863 and 737 episodes/s (mean 809), `manual` 648, 606 and 627 (mean 627): **manual is 22 % slower** on a level with a drill
(game ticks/s 19 600, 20 000, 17 600 against 17 900, 17 500, 18 300).  The cost is not "two asks per free anchor": the drill rows are re-asked at each reset (85 to 92 ms per batch against 11 to 16 ms at 1 x 256), and only a
level with a drill pays it.  The reviewer measured the same on the second pass: level 3 at 1 x 256, 675 and 618 episodes/s against 760 and 808 (20 to 25 %); at 4 x 256,
1 838 and 2 052 against 2 520 and 2 510; a belt level without drill or pump, 547 and 540 against 506 and 554, so nothing.  A resource-count prefilter (skip anchors whose
mining area holds no ore) or caching the drill rows per ore patch would recover most of it and is left for later.  The machine was loaded (the pass-to-pass spread is 10 to 15 %).

### 13.6 Why arenas with an electric network are slow per tick (follow-up of the review of the curriculum levels)

The reviewer of the curriculum levels saw 4 000 game ticks/s on the powered levels (4 to 9) against 20 000 to 31 000 on levels with burner machines, at 1 x 256.  This
section finds the cause.  All figures are game ticks per second of one server during the run phase (`env.timing["run"]`), size 12 arenas, one placement step and a
3600-tick window, ids 30 to 49, 3 repetitions each, interleaved by scenario, on the loaded PC (spread given as min..max; the spread between passes is 10 to 30 %,
so only large ratios mean anything).  The script is a scratch file (`.instances/exp.py`, not shipped); the layouts are listed in the table.

**Measurements (ticks/s, mean of 3, min..max).**

| Layout of every arena | 1 x 64 | 1 x 256 |
|---|---|---|
| nothing (gap 4, no poles) | 77 500 (70 600..86 400) | 58 800 (54 000..67 400) |
| nothing, gap 9 (the gap that poles need) | 83 900 (65 700..94 100) | 66 900 (58 000..73 100) |
| one electric-energy-interface (100 MW) and nothing else | 64 000 (46 000..77 800) | 60 600 (54 200..70 400) |
| interface and one pole | 27 000 (22 900..33 300) | 8 950 (8 600..9 200) |
| interface and 3 poles in a chain | 31 400 (29 400..33 900) | 10 200 (8 100..11 500) |
| interface and a lattice of 9 poles | 28 000 (17 200..34 000) | 8 900 (8 000..9 900) |
| interface and a lattice of 16 poles | 26 500 (22 500..29 500) | 7 400 (7 100..7 800) |
| a lattice of 16 poles and **no** source | 23 300 (20 600..25 100) | 9 750 (8 850..10 450) |
| interface, 3 poles, a working electric inserter between two chests | 22 800 (19 100..25 300) | 6 060 (5 840..6 390) |
| interface, 2 poles, an electric mining drill on ore | 19 900 (17 200..23 000) | 5 900 (5 770..6 060) |
| a working burner inserter between two chests, no network | 35 600 (28 500..45 200) | 28 500 (25 700..32 400) |
| interface and the same burner inserter | 51 800 (43 000..65 900) | 23 200 (20 900..26 000) |
| interface buffer 100 kW instead of 100 MW (no pole) | 60 600 | 56 400 |
| interface 10 GW (no pole) | 41 700 (39 700..45 300) | 52 900 (36 500..74 600) |
| solar panel and one pole as the only source | 23 800 (20 200..27 700) | 10 600 (10 200..10 900) |
| interface, lattice of 9, buffer 100 kW | 25 300 | 8 200 (7 600..8 600) |

An interface alone costs nothing (it is not a network until a pole joins it); the first pole costs 85 % of the speed, and the cost does not depend on how many poles
there are (1, 3, 9 or 16), on whether the network has a source at all (16 poles without one: the same), on the interface's buffer or power setting, or on a solar
panel replacing the interface.  A working inserter or drill adds a smaller step (the 6 000 and 5 900 rows), and an inserter that needs no network is cheap
(28 500 at 256 arenas).  The gap of 9 against 4 changed nothing measurable.  What the cost does depend on is the number of networks:

| Arenas with an interface and a pole (of 256; the others empty) | networks | ticks/s (mean of 3) | microseconds per tick |
|---|---|---|---|
| 256 | 256 | 10 150 (8 100..11 900) | 98.6 |
| 64 | 64 | 26 600 (19 200..32 100) | 37.6 |
| 16 | 16 | 38 500 (33 600..44 300) | 26.0 |
| 4 | 4 | 60 800 (29 100..83 900) | 16.4 |
| 1 | 1 | 50 500 (45 800..55 800) | 19.8 |

The line is 15 microseconds plus about 0.33 per network.  The direct test: after the 256 arenas of "interface and pole" (and of "interface and 3 poles") were built, all the
poles were joined into **one** network with long wires (scratch code, `connect_to` without reach check; not shipped, and not allowed: arenas must stay isolated).  Ticks/s
went from 8 900 to 46 800 (23 100..62 100) for one pole and from 8 800 to 45 500 (31 400..56 100) for the chain, 3 repetitions of 3 runs each.

**Where the time is (the game's own timings).**  Section 2 of the task asked whether the cost is in the game or in our Lua.  `LuaProfiler` measures script time only, so
the game's systems were read from the headless binary's `--benchmark` with `--benchmark-verbose all` on a saved state of 256 arenas
(`factorio --benchmark micro.zip --benchmark-ticks 1500 --benchmark-verbose all`, one run per layout, the first 100 ticks dropped, milliseconds per tick):

| Layout (256 arenas) | whole tick | `electricNetworkUpdate` | `entityUpdate` | our script (`scriptUpdate` + `luaGarbageIncremental`) |
|---|---|---|---|---|
| interface only | 0.017 | 0 | 0.0035 | 0.010 |
| interface and one pole | 0.083 | 0.056 | 0.0059 | 0.010 |
| interface and 3 poles | 0.100 | 0.067 | 0.0071 | 0.013 |
| interface, 3 poles, electric inserter | 0.141 | 0.103 | 0.0155 (inserter 0.009) | 0.010 |
| interface, 2 poles, electric drill | 0.152 | 0.107 | 0.0205 (drill 0.0135) | 0.011 |
| burner inserter between chests, no network | 0.030 | 0 | 0.0193 (inserter 0.0145) | 0.008 |

So the cost is the game's electric network update, 0.22 microseconds per network per tick with nothing in it, and 0.14 more per working consumer (the inserter row against the
3-pole row).  Our Lua per tick is 0.010 to 0.013 ms in every layout, with and without a network (the rig `on_tick` returns at once when there are no feeders or drains),
and the arenas' reply size is not in the run phase.  The 256 networks cost 0.056 ms per tick, which is 5 times the tick of an empty arena set.

**Threads (`update-runner-threads-count`, ticks/s at 1 x 256, mean of 3, min..max).**  The repository's setting of 1 is right for 256 arenas with 256 networks too:

| Layout | 1 thread (ours) | 2 | 4 | 8 | game default (one per core, 16) |
|---|---|---|---|---|---|
| nothing, gap 9 | 64 000 | 14 300 | 12 300 | 6 900 | 5 750 |
| burner inserter between chests | 31 300 | 12 200 | 8 500 | 6 100 | 4 800 |
| interface and 3 poles | 8 500 | 5 200 | 4 400 | 3 500 | 3 050 |
| interface, 2 poles, electric drill | 5 800 | 3 800 | 3 300 | 2 570 | 2 450 |

More threads are slower on every layout, electric or not, so the default of `single_thread_update` stays.  This was measured on the arena path only.  The old `MicroVecEnv` uses the
same setting and the same kind of tiny map, and DESIGN.md 7.4 has its own measurement (8 000 to 10 000 against 170 000 ticks/s on a fresh map); the macro backend was not
re-measured here and is not changed.

**Our Lua at reset.**  A powered level also pays at each reset: 0.9 ms per arena for the lattice of 9 against 0.1 for the interface alone (`helpers.create_profiler` around the
phases of `reset_arena`, in the log, per arena in ms; 1024 resets each).  For the lattice of 9: `a_sense` 0.50 (of which the powered plane 0.44 and the dynamic planes 0.06),
`create_entity` 0.10, `a_register` 0.09, the mask refresh of the layout 0.06, clearing the previous episode 0.06, the ore 0.05.  The powered plane formatted a 14-character record
for every covered tile of every pole with `string.format`.  It now writes each record as a prefix per arena and a cached suffix per tile (`TILE_SUFFIX` in `planes.lua`; the
records are the same strings in the same order, `test_the_powered_plane_of_a_pole_lattice_is_the_union_of_the_supply_areas` and the existing powered-plane tests check the content):
the plane costs 0.25 ms instead of 0.44 for the lattice, 0.04 instead of 0.07 for one pole.

| Layout, 256 arenas per server | servers | before: episodes/s (min..max) | after | reset ms per batch before / after |
|---|---|---|---|---|
| interface and lattice of 9 | 1 | 317 (312..322) | 386 (307..465) | 239 / 212 |
| interface and lattice of 9 | 4 | 1089 (1086..1095) | 1228 (1207..1269) | 285 / 217 |
| interface, 3 poles, electric inserter | 1 | 301 (287..315) | 332 (321..348) | 154 / 131 |
| interface, 3 poles, electric inserter | 4 | 1117 (1115..1119) | 1168 (1136..1199) | 173 / 163 |
| interface, 2 poles, electric drill | 1 | 366 (306..447) | 352 (333..370) | 119 / 112 |
| interface, 2 poles, electric drill | 4 | 1091 (1028..1128) | 1198 (1163..1234) | 186 / 137 |

(3 repetitions, old and new planes file swapped between server starts, the same machine state.)  The gain is 5 to 20 % on the powered layouts and inside the noise for the
drill at 1 x 256, so it is a small improvement and not the remedy: the run phase (380 to 630 ms per batch of 256 episodes) is 70 to 85 % of the time of a powered level.

**What cannot be fixed on our side, and what the levels can do.**  No server or mod setting changes the per-network cost (interface settings, source type, pole count and thread
count were all measured above), and joining arenas into shared networks would end the isolation, so the cost stays.  The recommendation for the builder of the levels: use
**one network per arena**, not two (every extra rig with its own pole group adds 0.22 microseconds per tick per arena, about 20 % of a powered level at 256 arenas), join all poles of an arena to the one source,
and keep consumers few; a lattice of poles costs nothing per pole at run time but about 0.05 ms per pole per arena at reset, so use the fewest poles that reach the machines.  A
level that does not teach electricity should use burner machines (3 to 5 times the speed).  Wave 2 can decide whether one shared network over groups of arenas is acceptable
for a level whose total demand is far below the sources' (it is the only measured way to get the speed back: 5 times); it would need its own isolation test, since a pole in one arena would
then share satisfaction with the others.

### 13.5 Speed-ups (each measured)

All on level 3 at 1 x 64 unless noted, 3 repetitions, three passes interleaved, same machine state; the spread between passes is 10 %, so the figures are the
means over passes.

| Change | Before | After | Gain |
|---|---|---|---|
| 256 instead of 64 arenas per server (default) | 623 episodes/s (1 x 64) | 769 (1 x 256) | +23 % per server (reviewer: +25 to 45 %) |
| `mark` in the last `arena_step` / `arena_sense`, end sense in `arena_collect` (`fuse_calls`) | 525 episodes/s (`--no-fuse`) | 569 | +8 % |
| `final_obs=False` (no end-of-episode sense and observation; for trainers that do not read `final_obs`) | 569 | 627 | +10 % |
| `rig_every=4` for the measurement rigs (`--arena-bench`, 30 belts with rigs, 24x24) | 1148 ticks/s | 3989 | 3.5 x |

`rig_every` is a gate in the rig's `on_tick` handler (`game.tick % rig_every`), not `on_nth_tick`, because `on_nth_tick` handlers
must be registered at load time and the setup could not change them; the effect is the same.  With `--rig-every 4` the `--measure`
throughputs are identical to the last digit (15.0000 for the belt, 0.7900, 0.8567, 1.2500 and 2.5000 for the inserters, gap 4 for the underground belt), because
the feeders still fill the belt and the drains still count everything they clear.  The default stays 1, which is what every number of 13.1 used.  The 3600-tick final window was not shortened.
