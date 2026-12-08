# An RL agent that learns to play and beat Factorio — design of the prototype

Target: **Factorio 2.1.25, base game** (Space Age disabled), freeplay.  "Beating the game" is
the base game's own victory condition: the first rocket launch
(`on_rocket_launched` → `game.set_game_state{game_finished=true, player_won=true}` in
`data/core/lualib/silo-script.lua`).

Everything the agent knows about the game is read from the installed game: recipes,
technologies and machine statistics from `factorio --dump-data`, API signatures from the
`runtime-api.json` that ships in `doc-html/` (the offline copy of
<https://lua-api.factorio.com/latest/>).  Nothing about the tech tree is hand-coded.

> Sections 1–5 describe the design.  Sections 6–9 report what was built and measured on this
> machine, and section 10 states plainly what is abstracted and what remains.
>
> **In one paragraph.**  A PPO policy trained for 14 minutes in a simulator generated from the
> game's own data launches the rocket in 95 % of simulated games, and - moved unchanged to
> real, headless Factorio - launched it on 6 of 8 maps in a median of 6.0 game hours, twice as
> fast as a hand-written strategist.  Every machine, recipe, watt and science pack in those
> games is real; what is abstracted is logistics (items move between machines without belts,
> inserters or pipes), and enemies are switched off.  A second, spatial policy learns in the
> real engine to lay out a working drill → furnace cell from primitive placements.

## 1. What beating the game costs

Derived from the game data (`factorio_rl/gamedata`, `factorio_rl/spec.py`):

| quantity | value |
|---|---|
| technologies required for `rocket-silo` (prerequisite closure) | 44, of which 4 are *trigger* technologies (craft 50 iron plates, craft 10 copper plates, craft a lab, mine crude oil) |
| research units / lab-seconds at lab speed 1 | 5 960 units, 224 425 s (≈ 62 lab-hours) |
| science packs | 5 960 automation, 5 785 logistic, 3 350 chemical, 1 600 production, 1 000 utility |
| the rocket | 100 rocket parts = 1 000 processing units + 1 000 low-density structures + 1 000 rocket fuel |
| the silo | 1 000 steel, 1 000 concrete, 200 processing units, 200 electric engine units, 100 pipes |
| raw input for the above (no infrastructure) | ≈ 248 k iron ore, 189 k copper ore, 20 k stone, 19 k coal (+ fuel), ≈ 530 k crude oil |
| crafting work | ≈ 2.3 M machine-seconds at crafting speed 1 (792 k of it smelting iron) |

A competent factory for this is on the order of 300 machines (≈ 60 drills, ≈ 100 furnaces,
≈ 50 assemblers, ≈ 15 chemical plants/refineries, 10–20 labs, 15–25 MW of steam power) and
takes 4–8 hours of game time, i.e. **≈ 1–2 million game ticks**.

### Why a single flat policy is not the right prototype

A player-level action space is roughly *(entity, x, y, direction)* × thousands of tiles plus
walking, crafting and GUI interaction — tens of thousands of legal actions per decision and
10⁵–10⁶ decisions per game, with the first sparse success signal ("science pack consumed")
hundreds of correct, mutually dependent placements away.  No published system has beaten
Factorio that way (see `docs/RELATED_WORK.md`).  The game, however, factors cleanly:

* **What to build and research, in which order and ratio** — an economic planning problem on
  the recipe/technology graph with a horizon of ~10³ decisions.
* **Where and how to lay it out** — a spatial construction problem that is local (a mining
  cell, a smelting column, a science block) and repeats thousands of times.

The prototype attacks both, at different fidelity, and keeps one interface between them.

## 2. Architecture

```
                   ┌──────────────────────────────────────────────────────────────┐
                   │  STRATEGIST  (learned: masked PPO, factorio_rl/agent)        │
                   │  obs: stockpile, production rates, machines per kind,        │
                   │       utilisation, technologies, power, resources  (~1000 f) │
                   │  act: WAIT · MINE(res) · CRAFT(recipe) · BUILD(kind) ·       │
                   │       RESEARCH(tech) · LAUNCH                 (203 discrete) │
                   └───────────────┬──────────────────────────────▲──────────────┘
                     macro action  │       MacroVecEnv + MacroCodec│ RawObs → obs, mask, reward
                                   ▼        (factorio_rl/spec.py)  │  (identical code for both backends)
        ┌──────────────────────────────────────┐   ┌───────────────┴───────────────────────┐
        │ SURROGATE SIMULATOR (factorio_rl/sim)│   │ REAL GAME backend (factorio_rl/envs)   │
        │ vectorised torch flow model generated│   │ N headless Factorio servers, RCON,     │
        │ from the game's prototype data;      │   │ exact tick stepping                    │
        │ 10⁵+ decisions/s on one GPU;         │   │  EXECUTOR (mod/factorio_rl_bridge):    │
        │ domain-randomised maps               │   │  placement planner · virtual logistics │
        │  → pre-training                      │   │  daemon · power · research · rocket    │
        └──────────────────────────────────────┘   │  → ground truth, fine-tuning, eval     │
                                                   └────────────────────────────────────────┘
        ┌───────────────────────────────────────────────────────────────────────────────────┐
        │ SKILL LEVEL (factorio_rl/envs/micro_env.py, mod/factorio_rl_micro)                │
        │ real game, real physics, primitive actions (entity, x, y, direction) on a grid    │
        │ observation; many arenas per server.  Shows that the executor's scripted skills   │
        │ can be replaced by learned ones.                                                  │
        └───────────────────────────────────────────────────────────────────────────────────┘
```

* **Strategist** — the reinforcement-learning agent proper.  It decides everything about the
  economy: what to mine, craft, build and research, when to wait, when to launch.
* **Executor** — turns one macro action into Lua API calls in the real game.  In the
  prototype it is scripted; the skill level shows the path to learning it.
* **Surrogate simulator** — the real game runs ~11 000 ticks/s per core on an empty map, which
  is fast for a game but still minutes per episode.  PPO needs 10⁸-ish decisions, so the
  strategist is pre-trained on a simulator of the *same* MDP that is generated from the game's
  own data and then moved to the real game, which is always the ground truth.
* **One contract** — `MacroSpec`/`MacroCodec`/`RawObs` (`factorio_rl/spec.py`,
  `docs/MACRO_SPEC.md`).  Both backends only produce a `RawObs`; masking, observation
  encoding and reward are one shared implementation, so a policy cannot tell the backends
  apart except through the dynamics.

## 3. Talking to the game (Lua API)

| need | mechanism (all verified on 2.1.25) |
|---|---|
| run the game without a window, many copies | `factorio --start-server save.zip -c <private config.ini> --mod-directory <private>`; one write directory per instance (Factorio locks it); the user's `~/.factorio` is never touched (`factorio_rl/instance.py`) |
| commands in, data out | RCON on 127.0.0.1; one custom console command registered by the mod (`commands.add_command("rl", …)`) takes a JSON request and answers with `rcon.print(helpers.table_to_json(…))` |
| exact, synchronous MDP steps | the server stays frozen (`game.tick_paused = true`, set by the mod when the map is created, so every game starts at tick 0); a step applies the action and sets `game.ticks_to_run = n`; the engine runs exactly `n` ticks at full speed and freezes again.  Measured: ≈ 11 000 ticks/s on an empty map, 0.06 ms per RCON round trip |
| an agent body without a player | `surface.create_entity{name="character"}`; `LuaControl` gives it a crafting queue (`begin_crafting`), `mine_entity`, inventories |
| acting | `LuaSurface.can_place_entity` / `create_entity`, `LuaEntity.set_recipe`, `get_inventory(defines.inventory.…)`, `insert_fluid`, `LuaForce.add_research`, `LuaEntity.launch_rocket` |
| observing | inventories, `LuaForce.technologies` / `current_research` / `research_progress`, `LuaForce.get_item_production_statistics`, `LuaEntity.status`, electric network statistics, resource entities |
| the game's rules as data | `factorio --dump-data` → `data.raw` JSON → `GameData` → `MacroSpec` |
| API reference | `tools/apidoc.py` queries the `runtime-api.json` / `prototype-api.json` shipped with the game |

## 4. The strategist's MDP

Full specification: `docs/MACRO_SPEC.md`.  Summary:

* **Vocabulary, generated**: the backward closure of "launch a rocket" over recipes and
  technologies gives 61 items/fluids, 116 build *kinds* (a machine type dedicated to one recipe
  or resource, e.g. `assembling-machine-2:processing-unit`, `electric-mining-drill:copper-ore`,
  `chemical-plant:heavy-oil-cracking`), 36 hand-craftable recipes and 47 technologies (the 44
  required ones plus three optional ones the agent may discover are worth it:
  `electric-mining-drill`, `research-speed-1/2`).
* **Actions (203)**: `WAIT` 10 s · `WAIT_LONG` 60 s · `MINE(resource)` ×5 · `CRAFT(recipe)` ×36
  (the game's own hand-crafting queue, intermediates included) · `BUILD(kind)` ×116 ·
  `RESEARCH(tech)` ×43 · `LAUNCH`.  Every action has a duration, so this is a semi-MDP: the
  agent decides how to spend game time.
* **Invalid-action masking**: the mask is the exact precondition of each action (item in
  stock, recipe unlocked, a valid site exists, enough poles, research slot free, hand craft
  feasible exactly as the game would decide it …).
* **Research switching** (opt-in, `MacroSpec(research_switch=True)`, `--research-switch`): a
  RESEARCH may replace a running research, as the game allows; the interrupted technology keeps
  its progress, which the observation then shows per technology (`docs/MACRO_SPEC.md` section 9).
  It is a variant with its own fingerprint; section 7.5 has the first policies trained with it.
* **Forced research** (opt-in, `MacroSpec(force_research=True)`, `--force-research`): while no
  research runs and a technology has every science pack it needs in stock, RESEARCH actions are
  the only valid ones; which technology stays the policy's choice.  Without it, policies of the
  default MDP trained long enough stopped starting research at about 37 of 47 technologies
  (`docs/PPO.md` section 12; `docs/MACRO_SPEC.md` section 11).
* **Observation (~1000 floats)**: per item stock and production/consumption rate; per kind
  machine count, utilisation, pole cost, site availability; per technology done / current /
  available; power capacity, demand, satisfaction; fuel; resources left; crafting queue; rocket
  progress; time.
* **Reward**: dense and progress-shaped, every term paid once per unit of progress so nothing
  can be farmed — +1 per technology, 60 spread over all research *weighted by the raw-material
  value of the science packs consumed* (a unit of rocket-silo research is worth ~70x a unit of
  the first automation research), small bonuses for the first production of each item and the
  first use of each recipe and machine type, 0.4 per rocket part, 15 for the silo and
  **+100 for the launch**; a complete win is worth ≈ +300.  The explicit cost of time is tiny
  (1e-4 per game second): urgency comes from discounting in *game time* (a semi-MDP), because
  a large time penalty makes "collect the cheap milestones, then stop" the optimal policy
  for an agent that has never seen a launch.
* **What stays real**: every entity is really placed and paid for; recipes, crafting times,
  fuel, the electric network and its brown-outs, ore depletion, research in labs, the 100
  rocket parts — all real game mechanics.
* **What is abstracted: logistics.**  Items and fluids move between machines and a single
  stockpile without belts, inserters or pipes ("virtual logistics", implemented by a mod
  script).  This is the one rule change of the prototype; section 10 discusses removing it.

## 5. Learning

* **Algorithm**: PPO with invalid-action masking, GAE, truncation-aware bootstrapping,
  discounting by elapsed game time, reward scaling and an entropy schedule
  (`factorio_rl/agent`, `docs/PPO.md`).  Policy/value: MLP with LayerNorm over the flat
  observation, which also contains the action mask.  The first recipe cut training episodes
  after 5 000 decisions and after 45 game minutes without progress ("stall truncation"), so
  that experience concentrated on the frontier of what the agent can do.  Both cut-offs can be
  reached at will and are bootstrapped from the critic, and together with a critic that
  penalises the start of late research and a discount that makes the launch matter little,
  they let three of four runs lose their launches.  The present recipe bounds training
  episodes by 12 game hours and 20 000 decisions without the stall rule, forces research when
  it can run and a ready rocket to be launched, discounts with `gamma` 0.9995 per 10 game
  seconds instead of 0.999 so that the launch is not too far out to matter, and charges a small
  cost for every decision that is not a WAIT (section 7.6, `docs/PPO.md` section 12).
* **Pipeline**: (1) pre-train in the simulator with domain-randomised maps; (2) validate the
  simulator against the real game with a scripted strategist (`docs/SIM.md` sections 5 and 6,
  `docs/PPO.md` section 13);
  (3) run the same policy in the real game through the executor.  Fine-tuning in the real game
  was planned as part of this stage and has not been built.
* **Skill level**: the same PPO code trains a spatial policy in the micro environment
  directly in the real engine (`docs/MICRO.md`).

## 6. What exists

| component | size | verified by |
|---|---|---|
| launcher, RCON, bridge mod, API lookup (`factorio_rl/instance.py`, `rcon.py`, `mod/factorio_rl_bridge/scripts/bridge.lua`, `tools/apidoc.py`) | 1.0 k lines | `tests/test_instance.py`; exact tick stepping at ≈ 170 000 ticks/s on a fresh map |
| game data + MDP contract (`factorio_rl/gamedata`, `spec.py`, `envs/macro_vec.py`) | 2.5 k | every numeric table equals the running game's prototypes (`test_spec_vs_game.py`); the hand-crafting planner equals the game's crafting queue in 216 random trials (`test_handcraft_vs_game.py`) |
| surrogate simulator + scripted strategist (`factorio_rl/sim`, `baselines`) | 4.4 k | 104 tests (`tests/test_sim.py`, `tests/test_scripted.py`); 180 k–280 k env-steps/s at 4096 envs on one RTX 4070 S |
| real-game executor (`mod/factorio_rl_bridge/scripts/macro*.lua`, `envs/real_backend.py`) | 6.9 k | 44 tests in the running game (`tests/test_real_macro.py`); all 116 build kinds work; deterministic; 27 000–100 000 ticks/s |
| PPO (`factorio_rl/agent`, `train_macro.py`) | 2.2 k | 33 tests (`tests/test_ppo.py`) |
| skill-level environment (`mod/factorio_rl_micro`, `envs/micro_env.py`) | 4.3 k | 161 tests, 68 of them in the running game (`tests/test_micro*.py`); 13 000 episodes/s |

Sizes and test counts of this table are those of `master` on 2026-12-07 (the throughput numbers are the original measurements).  The whole
suite then has 1477 tests without the game and 222 in the running game; the solvers, the job protocol, the trace and its audit, which
came later, are described in their own documents under `docs/`.

## 7. Results

All numbers below were measured on this machine (Ryzen 7800X3D, RTX 4070 SUPER) with
Factorio 2.1.25; the files they come from are named.  "Launch" always means the base game's
victory event under the logistics abstraction of section 4 — not an unassisted win.

### 7.1 Learning in the simulator

PPO from scratch, default hyper-parameters, 4096 parallel simulated games, one seed per run
(`runs/sim_slots_v1`, `runs/ppo_smoke_sim`; figure `docs/img/learning_curves.png`).

| simulator | decisions | wall clock | first launch during training | evaluation: launches (256 fresh games, sampled actions) | game time per evaluation game |
|---|---|---|---|---|---|
| pooled ore (first version) | 60 M | 9.8 min | 41 M | 237 / 256 = 92.6 % | 7.7 h |
| drill slots (after calibration, section 7.3) | 120 M | 14.3 min | 76 M | 244 / 256 = 95.3 % | 7.1 h |

The curve has the expected staircase: the trigger technologies within the first million
decisions, 20 technologies by 15 M, all 47 by 40 M, the first rocket parts by 25 M, the first
launch at 76 M, 88 % of training games launching at 120 M.  The scripted strategist launches in
50 of 50 simulated games (median 4.5 game hours), so the learned policy is slower than the
heuristic *in the simulator*.  The 95 % is what seed 1 gives when its schedule ends: with
seed 2 the same recipe learns to launch sooner and has lost it again at 120 M (section 7.5),
and seed 1 itself loses it when trained on with a stretched schedule; section 7.6 has the
recipe that holds.

Two properties of the learned policy matter for deployment: it must be **sampled** (the
arg-max of the same network launches in 2 of 256 games: it locks into repeating a cheap
action; lower sampling temperatures are also worse), and it is **wasteful** (it builds 1 400–
3 500 machines where the heuristic builds 500–700).

### 7.2 The real game

The policy trained in the simulator was moved to the real game unchanged
(`scripts/eval_real.py`, one headless server per game, eight maps, enemies off, at most
9 000 decisions and 14 game hours; `runs/eval_real_*.json`, traces and pictures under
`runs/play/`).

| map seed | learned policy (PPO, simulator only) | scripted strategist |
|---|---|---|
| 100 | no launch (38 rocket parts at the decision cap) | launch, 9.9 h |
| 200 | **launch, 6.4 h** | no launch (95 parts at 14 h) |
| 300 | **launch, 5.5 h** | launch, 10.0 h |
| 400 | **launch, 6.0 h** | launch, 13.9 h |
| 500 | **launch, 6.5 h** | launch, 11.0 h |
| 600 | **launch, 6.0 h** | launch, 12.5 h |
| 700 | **launch, 6.0 h** | launch, 13.9 h |
| 800 | no launch at the cap (33 parts); launch at 9.7 h with a 20 000-decision cap | launch, 13.0 h |
| | **6 / 8, median 6.0 game hours** | 7 / 8, median 12.5 game hours |

* A game takes 3–6 minutes of wall clock (5 000–9 000 decisions, up to 3 500 machines); six
  games ran in parallel.
* Seed 100 was repeated with a 20 000-decision cap and failed again; an earlier policy (trained
  on the pooled-ore simulator) launched on that map at 8.7 h.  One map, one policy sample per
  cell: these are point results, not rates.
* **Audit of the launches** (`scripts/audit_trace.py`, run on two launches of the learned
  policy and three of the scripted one): from the game's own production statistics, no item
  is ever held or placed that was not produced (e.g. 545 poles placed / 584 produced, 241
  electric drills placed / 295 produced), the science packs produced cover the research that
  was completed, and no action was invalid.  The scripted games mine 326 k–346 k iron ore,
  232 k–247 k copper ore and ≈ 0.95 M crude oil, in line with the bill of materials of
  section 1; the learned policy mines 430 k–630 k iron ore.  An executor-independent check on
  one launch of each policy: summing the game's own resource entities before and after the
  episode, 336 132 / 538 191 iron ore left the ground where the agent reports 335 811 /
  537 225 mined (the difference is ore still in drill chests), and likewise for copper, coal
  and stone - nothing the factory used was created from nothing.
* The learned policy is about twice as fast as the scripted strategist in the real game and
  uses 1.5× the iron and 3–5× the machines.

`docs/img/real_factory_scripted_s1234.png` and `docs/img/real_factory_ppo_s300.png` show the
real factories at launch (drawn from the entities on the map; a headless server cannot take
screenshots).

### 7.3 What the first transfer runs taught (simulator ↔ game calibration)

The first policy (pooled-ore simulator) researched 44 of 47 technologies in the real game and
then stalled.  Each cause was found in the trace and fixed on the side that was wrong:

| observation in the real game | cause | fix |
|---|---|---|
| all iron drills idle with 201 k of 332 k ore still in the ground | a drill mines only its own slot, burner drills a third of it, slots are finite; the simulator pooled the ore, so the policy had filled the patch with 47 burner drills | simulator: drill slots, per-slot ore, burner share, measured on 12 real maps (`scripts/slot_survey.py`); executor: exhausted drills move on |
| research never starts; 674 unconnected steam engines | an engine built after the first lab stayed unwired until another electric machine was built | executor wires pending engines from the stockpile (regression test) |
| rocket-silo research stops at 94 % | 339 k iron ore within reach on that map, all of it used | executor widens the ore survey (384 → 640 → 1024 tiles) while a resource is short |

Remaining known differences are listed in `docs/MACRO_SPEC.md` §7 and `docs/SIM.md`; the
largest is that the real executor is now *more* forgiving about ore than the simulator.

### 7.4 Throughput

| | measured |
|---|---|
| fresh freeplay map, exact stepping | ≈ 170 000 ticks/s (2 800× real time) — after setting `update-runner-threads-count=1`; the game's default of one update thread per core gives 8 000–10 000 |
| real factory with 320 / 630 machines | 38 800 / 27 000 ticks/s |
| one real decision through `MacroVecEnv` | 2.4 ms (hand craft, 30 ticks) to 16 ms (10-second wait, 320 machines) |
| new real map (generate, start, survey) | 2.1 s |
| simulator, 4096 envs on the GPU | 180 k–280 k decisions/s including masks, encoding and reward |
| PPO on the simulator | ≈ 145 k decisions/s end to end; 120 M decisions in 14 minutes |

### 7.5 Research switching, and a second seed

The variant of section 4 (`--research-switch`) was trained with the recipe of section 7.1
beside the default MDP, with seeds 1 and 2 each, and the three runs that did not launch at
the end were continued from 120 M to 200 M decisions (`--resume` with `--total-steps 2.0e8`:
learning rate and entropy coefficient then follow the longer schedule, so both rise again at
the resume).  Evaluation as in section 7.1: 256 fresh simulated games, sampled actions, at
most 5 000 decisions (`runs/sim_rswitch*`, `runs/sim_ctrl_default_s*`).

| MDP | seed | training games that launch: first 1 % · peak | evaluation at 120 M | evaluation at 200 M |
|---|---|---|---|---|
| default | 1 | at 91 M · 95 % at 117 M | 244 / 256 = 95.3 % (`sim_slots_v1`) | not continued |
| default | 2 | at 57 M · 52 % at 68 M | 0 / 256, 38 of 47 technologies | 0 / 256, 24 technologies |
| research switching | 1 | at 142 M · 94 % at 193 M | 0 / 256, 47 technologies, 29 rocket parts | 240 / 256 = 93.8 % |
| research switching | 2 | at 55 M · 64 % at 86 M | 0 / 256, 44 technologies | 0 / 256, 25 technologies |

* **Research switching can be learned, and the policy transfers.**  The run of seed 1 at
  200 M (`runs/sim_rswitch_to200M`) launches in 93.8 % of the simulated games; a game takes
  6.5 game hours and 3 520 decisions on average (default MDP, seed 1: 95.3 %, 7.1 h, 2 991).
  In the real game, on the eight maps and with the limits of section 7.2, it launched on 5 of
  8 maps, median 5.6 game hours (`runs/eval_real_rswitch_to200M.json`; the policy of section
  7.2: 6 of 8, 6.0 h).  Maps 100 and 800 fail for both policies, map 500 for this one only; on
  maps 200, 400, 600 and 700 it launched sooner (5.1 – 5.8 h against 6.0 – 6.4 h), on map 300
  later (7.1 h against 5.5 h).  One game per cell, and the table of section 7.2 was measured
  with the executor of 26 Nov, whose survey at the start found other numbers of drill slots
  on maps 300, 500 and 800: on those three the two policies did not start alike.
* **What the policy does with the switch** (the 200 M policy; 256 simulated games with at most
  20 000 decisions): 11.5 switches per game (median 10, between 1 and 51).  In these games
  every switch falls in the first four game hours and every interrupted technology was taken
  up again and finished.  39 % of the switches are undone by the next one; 21 % move the
  laboratories from a technology that lacks a science pack to one whose packs are all in
  stock.  The eight real games have 8 to 97 switches (median 15.5), none after 4.3 game hours.
* **The recipe is not stable, with or without research switching.**  A run repeats exactly:
  the default MDP with seed 1, run again on the code of 30 Nov (`runs/sim_ctrl_default_s1`),
  follows `sim_slots_v1` update for update (checked for this one seed, on this machine), so
  what differs between two runs is the seed and the MDP.  With seed 2 both MDPs learned to
  launch about 35 M decisions *earlier* than the default MDP with seed 1 and peaked at 52 %
  and 64 % of their training games; 20 – 30 M decisions after the peak fewer than 1 % of the
  training games launched.  The policy decides more and more often until an episode is 5 000
  decisions in a few game hours - the drift that section 9 and `docs/PPO.md` section 11
  (item 7) describe for the runs with enemies.  Given 20 000 decisions, the research-switching
  policy of 120 M still launches in 50.4 % of the games, the default one in none.  Continued
  to 200 M both got worse: at the end 82 – 85 % of all decisions are hand crafts, 5 000
  decisions cover 1.3 – 1.6 game hours, and neither launches with 20 000 decisions either.
  The checkpoints the trainer kept as best (`ckpt_best.pt`, saved at 79 M and 85 M) launch in
  55.9 % and 51.6 % of 256 games.  So the 95 % of section 7.1 is seed 1 at the moment its
  schedule ends, not a property of the recipe, and the last checkpoint of a run has to be
  evaluated before it is used.  Why, and the recipe that does not collapse: section 7.6.
* **Whether research switching slows learning is open.**  With seed 1 the research-switching
  run learned the end-game about 50 M decisions later than the default run (1 % of the training
  games at 142 M against 91 M) - and only in the continuation, whose learning rate had been
  raised again, so the two are not like for like; with seed 2 both learned it at the same time
  (55 M against 57 M).  What the variant measurably does to training is early: in the first
  10 M decisions RESEARCH actions are 11 – 14 % of all decisions (default MDP: under 1 %),
  because several of them are valid at every decision once a laboratory stands.
* **The checkpoint at 120 M of seed 1** shows a policy that has not learned the end-game yet
  (three samples of 256 games with at most 20 000 decisions; the analysis was re-measured
  independently).  It launches in 62 – 69 % of them.  It has the rocket silo researched no
  later than the default policy (after 5.1 against 5.5 game hours) and, once the silo stands,
  needs about 8 500 decisions for the 100 rocket parts where the default policy needs 600: it
  goes on building machines (5 000 – 5 250 standing at the end against 900, 5 % of them at
  work) and, with a rocket ready, chooses LAUNCH with a probability of 0.007 per decision
  (default policy: 0.8).  Being able to switch during a game is not what makes it slow: the
  same weights played without the switch launch as often (161 against 159 of 256 games), with
  the rocket-silo research 22 game minutes later.  Whether training with the variant produced
  this behaviour is the open question of the previous point.  In the real game this
  checkpoint had 69 of 100 rocket parts on map 300 when its game ended at the limit of 12
  game hours (8 391 machines; `runs/play/real_rswitch_s300.*`).

### 7.6 The training collapse and the recipe that holds

Three of the four runs of the recipe of section 7.1 lost their launches: seed 2 in both MDPs
(section 7.5; the research-switching run within the 5 000-decision cap of its evaluation), and
the 95 % policy of seed 1 when trained on from 118 M to 160 M with a stretched schedule (0 %).
`docs/PPO.md` section 12 has the diagnosis: continuations of checkpoints from before a collapse
or a decline, each with one or a few settings changed (`runs/scr_*`), and two scripts that
measure what the trainer sees (`scripts/critic_check.py`, `scripts/advantage_check.py`).  Four
effects, four changes:

* **Late research stops being started.**  The critic rates "research running" below
  "laboratories idle" (by 2.3 for research started after 4 game hours; the real return does not
  change), so every start of a late research is penalised and its probability erodes until
  research ends at about 37 of 47 technologies.  The same arithmetic keeps a finished rocket
  waiting.  Change: `--force-research` and `--force-launch` (section 4).  Forced research does
  most of the work: continued with it, the three checkpoints launch in 92 %, 74 % and 57 % of 256
  games given 20 000 decisions, where their controls end at 0 %.
* **The late game drops out of view.**  The 5 000-decision limit and the stall rule end an
  episode at a point that faster play reaches sooner, bootstrapped from a value nothing ever
  corrects.  Change: training episodes bounded by 12 game hours and a decision limit of 20 000,
  no stall rule (2 - 12 points more in the continuations).
* **The launch is too far out to matter.**  `gamma` 0.999 per 10 game seconds halves the value
  every 1.9 game hours: a launch nine hours out with probability one half is worth about 1.8 of
  a start value of about 60, and busy play that speeds up research but costs launches pays.
  Change: `--gamma 0.9995` (half-life 3.9 hours; 77.7 % against 49.6 % for the control in a
  continuation).
* **Nothing pushes back against busy play.**  Policies drift into hand-crafting items the
  stockpile holds by the hundred (stone furnaces at a median stock of 1 534 before each craft),
  a half-second filler that drains the materials the rocket needs.  A cost that every decision
  pays is the same for crafting and for waiting and is removed by the normalisation of the
  advantages; a cost only for active decisions is not.  Change:
  `--reward-cfg action_cost=0.002` (continuations: 75.8 % and 69.9 % against 25.8 % and 36.7 %).
  Blocking the useless crafts instead (`--craft-cap`, tested together with `--force-launch`)
  made the policy busier elsewhere (seed 3: 2.3 %; seed 1: 33.2 % against 36.7 %).  An
  explicit price of game time helped less than the longer discount (68.0 % against 77.7 %); a
  pessimistic critic, a smaller entropy bonus, a larger launch reward and costs on every
  decision did not help.

From scratch, 200 M decisions (`runs/sim_ac_*`, `runs/sim_rswitch_ac_s2`; 256 simulated games,
at most 20 000 decisions and 12 game hours):

| MDP | seed | training games launching: peak · at 200 M | evaluation | decisions per game | game hours |
|---|---|---|---|---|---|
| default | 1 | 93 % · 82 % | **91.4 %** | 6 240 | 9.5 |
| default | 2 | 98 % · 98 % | **97.7 %** | 4 680 | 7.8 |
| default | 3 | 94 % · 90 % | **92.6 %** | 7 380 | 8.2 |
| research switching | 2 | 96 % · 94 % | **96.1 %** | 5 190 | 8.2 |
| default | 4 | 94 % · 93 % | **98.4 %** | 4 890 | 8.4 |
| default | 5 | 77 % · 42 % | **61.7 %** | 10 580 | 10.9 |

(Seeds 4 and 5 with LAUNCH taking precedence over forced research, a one-decision fix.)  Seed 5
drifted: its policy hand-crafts inserters for logistic science packs thousands of times per game
instead of having assemblers make them - each craft useful when made, so the cost per active
decision does not stop it (`docs/PPO.md` section 12).  The drift is reduced, not eliminated.
A sixth run (seed 6) drifted to 28.5 %.  Further changes tried from scratch - GAE lambda 0.99, half
the learning rate, a dearer or a rising action cost, the decision limit as a real end with the
budget in the observation - each changed which runs drift, not that about one in three does
(`docs/PPO.md` section 12, findings 5 - 7).  What a drift runs away with is the half-second
CRAFT decision: a collapsed policy spends 93 % of its decisions on hand crafts nobody needs and
is out of decisions after five game hours.  With CRAFT decisions of two seconds
(`--craft-ticks 120`, `docs/MACRO_SPEC.md` section 11) no run of four collapsed, but the games
are slower (9.6 - 10.4 hours) and 65 - 89 % launch within the 12 hours; it is a variant, not
part of the recipe.

The first four learn to launch and keep it, where the first recipe ended at 0 % with the same seed 2
in the default MDP; without the active-decision cost and forced launch the same seeds end at
68 - 95 % after dips of their training curves (`runs/sim_g9995_*`).  No evaluation game ends
on the 20 000-decision limit (16 % of seed 3's games did without the last two changes); the few
that fail run out of the 12 game hours.  What remains: the number
of decisions per game still creeps up late in training (seed 1: 3 900 at 150 M, 5 800 at
200 M, with its training launches down from 93 % to 82 %, its evaluation at 91.4 %), the games
take 7.8 - 9.5 game hours where `sim_slots_v1` took 7.3 under the same limits, and seeds 1 and 2
learn the end-game later (50 % of the training games at 116 M and 110 M decisions against 102 M
for `sim_slots_v1`; seed 3 at 101 M, research switching at 73 M).

In the real game, the eight maps of section 7.2 with 14 game hours and 20 000 decisions (under
the logistics abstraction; all games pass `scripts/audit_trace.py`): the seed-2 policy of this
recipe launched on 5 of 8 maps, median 6.7 game hours (`runs/eval_real_ac_s2.json`); the
seed-2 policy without the last two changes on 6 of 8, median 7.3 hours
(`runs/eval_real_g9995_s2.json`); the policy of section 7.2 on 6 of 8 with 9 000 decisions
(median 6.0 hours) and also on map 800 when given 20 000.  Map 100 fails for all three; the new
policy launched on map 800 and failed on maps 200 and 500, where it used all 20 000 decisions
in 11.5 and 13.3 game hours and placed about 10 500 machines (in four simulated games the
same policy launched with 1 200 - 1 800).  Both stalled at the last technology, rocket-silo,
for lack of utility science packs (none or three slow assemblers for them), after building
5 400 - 5 600 iron furnaces of which a few dozen worked.  On map 200 the slots of the electric
iron drills ran dry and the drills dropped out of the machine count (31 -> 3 by 8.8 game hours,
ore stock 0), where the simulator keeps them as idle drills (`docs/SIM.md` section 4); the
policy answered the plate shortage with furnaces rather than new miners.  Every action was
valid.  This is a gap between simulator and game, not the training collapse.  One game per
map: the three tables do not differ beyond noise.  **Traced since (`docs/PPO.md` section 13):**
the stall is oil, not iron.  On maps 200 and 500 the next pumpjack needs a pole line of 85 - 113
poles to a further oil field while the stock of poles sits at its cap of 50, so the build stays
masked for hours; on map 100 (and four of sixteen further maps) the executor knows only 3 or 4
wells because its oil search stops at three.  With the search widened to 8 wells and the pole
cap at 200 the same policy launches on all 24 maps tried (the pole cap of 200 is the default since 2026-12-04, issue 18); the simulator can model several oil
fields (`SimConfig.oil_fields`, opt-in).

## 8. Skill level: primitive placement learned in the real engine

`docs/MICRO.md`.  On a 12×12 arena with a random ore patch the agent places a burner mining
drill and a stone furnace with primitive actions *(entity, x, y, direction)*; the reward is
the number of plates the **real game** smelts in the next minute (no virtual logistics, no
shaping).  256 arenas share one server; four servers give 13 000 episodes/s.

| level | task | random | scripted oracle | PPO, flat MLP | PPO, small convolutional policy |
|---|---|---|---|---|---|
| 1 | one drill → furnace line | 0.2 % of episodes produce | 100 % | 47 % / 24 % (two seeds) | **100 % / 99.5 %** after ≈ 120 k episodes (40 s) |
| 2 | two lines | 0 % both | 99.95 % | 21 % | **98.6 %** |
| 3 | drill → furnace → inserter → chest | 0 % | 100 % | — | 0 % from the plate reward alone; 99.5 % with two documented shaping terms |

So a policy can learn, in the real engine and from the game's own outcome, that a drill
belongs on ore and that the furnace must cover the drill's drop tile.  The longer chain of
level 3 needs shaping; that is where a real skill curriculum would start.

## 9. Enemies

**Short answer: it has beaten the game with biters, and it cannot be relied on to.**  The rocket
has been launched in the real game with enemies on by the scripted strategist (3 of 14 games)
and by policies that PPO trained only in the simulator (2 of 48 games of learned policies, on
two different maps, with two different checkpoints).  (The numbers of
this section up to the third checkpoint were re-computed from the recorded games by an
independent reader; its 35 corrections are in the text.)

The results of section 7 are on maps without enemies.  With enemies
(`MacroSpec(defence=True)`, `RealConfig(enemies=True)`: the map generator's default enemy
bases, pollution, evolution and expansion all on) the state on 27 Nov is:

| who plays | simulator | real game, default enemy settings |
|---|---|---|
| scripted strategist, no defence | 0 of 16 (the attack model of that morning) | 0 of 3 five-hour games: the first group (3 - 63 small biters) sets off after 1.0 - 1.3 h and eats the factory (108 - 173 machines) within 8 - 20 minutes |
| scripted strategist with its defence policy | 15 of 16, median 5.3 h, on the attack model of that morning; 6 of 8, median 7.7 h, on today's | **3 launches in 14 full games on 7 maps** (cap 16 game hours): seed 200 after 5.28 h, seed 400 after 15.37 h and 15.35 h.  Two of the three were before an executor change (below); with the present executor the record is 1 of 7.  A fifteenth, diagnostic game also failed |
| PPO trained in the simulator: four checkpoints of one line of runs (docs/PPO.md §11) | 67 % of 128 evaluation games (launches after 8.4 h on average); later checkpoints 81 %, 95 % and 66 % of the last training episodes, each on the attack model of its day | **2 launches in 40 games** on 8 maps (limit 14 game hours): seed 300 after 11.06 h with the first checkpoint (32 games with a limit of 20 000 decisions: 1 launch), seed 200 after 9.15 h with the last one (its 8 games again with 45 000 decisions: 1 launch).  Of the other 38 games 29 ended with 47 - 61 of the 61 technologies and no rocket, 9 with 31 or fewer after the first attacks had taken most of the factory |
| other learned policies | first attack model: 66 %; imitation of the scripted strategist: 64 % | 0 of 4 and 0 of 4 |

The scripted launch on seed 200 passes the audit of section 7.2 including the ground-truth
check (422 799 iron ore left the ground, 422 070 reported mined; copper 265 289 / 265 013; the
check was repaired for this - with pollution on, the game generates new chunks during play,
and their ore must not be counted): 5.28 game hours, 3976 decisions, 15 157 enemies killed, 180
machines lost and rebuilt, 355 gun turrets made (160 standing at the end), 13 167 magazines,
evolution 0.38 at the launch.  Replaying the game gives the same game to the last digit - the
engine is deterministic with enemies too.

*Note, 2026-12-02: on Windows the start tick depends on the wall clock, so real games there were not repeatable from a seed (a rerun of seed 100 diverged at step 65); see the 2026-12-02 row of docs/LEDGER.md on repeatability.*

**What was built for it** (two engineers' work, reviewed and measured in the real game):

* *Contract.*  Gun and flamethrower turret kinds, magazines, repair packs, the military
  technologies and science pack (69 items, 134 kinds, 61 technologies, 243 actions);
  evolution, kill rate and loss rate in the observation; a penalty per machine lost.
* *Executor* (`docs/EXECUTOR.md` §11).  Buildings may die: they are unregistered, their sites
  freed, the pole network healed from the stockpile.  Turrets are placed where they add most
  protection (batteries among the machines; every polluting cluster gets a pair before the
  district gets all it could use; new turrets follow recent losses), kept loaded with the best
  magazines in stock, and everything damaged is repaired while repair packs last.  A BUILD
  whose site enemies stand on goes to the next site.  Two things here belong to the
  logistics abstraction and make the defence easier than a player's: the agent's character -
  the stockpile - is indestructible, and repairs reach every damaged building at once (each
  at a player's rate of 120 health per second, as a fleet of construction robots would),
  as magazines reach every turret.
* *Simulator* (`docs/SIM.md` §12).  Pollution, evolution, a pollution cloud that nests absorb
  beyond what the map takes, attack groups with the spawners' unit mix, turret fire limited by
  rate, duty and ammunition (bullets per kill from the game's damage and resistance data),
  damage, repairs, losses.  First fitted to real games of the scripted strategist (three
  undefended ones, six-hour games with 0 - 60 turrets, controlled waves; `docs/SIM.md` reports
  evolution reproduced to 1e-5 and pollution on the map to 5 - 12 %), then corrected three times
  from the real games of learned policies (below).

**What the measurements say** (`docs/EXECUTOR.md` §11.3 - 11.4):

* Small biters are no problem for gun turrets (0.2 - 0.3 magazines per kill; 8 turrets stop a
  group of 40 at a cost of 0 - 1 machine).  Medium biters (evolution > 0.2) need piercing
  rounds.  Big biters (> 0.5) are beyond gun turrets without damage upgrades: five of them
  cost 15 - 49 of 60 turrets.  So **there is a clock**: a factory that has not launched by
  evolution ≈ 0.4 - 0.5 is slowly taken apart.  The one fast game (5.3 h) is the clean win.
  On seed 300 the scripted strategist lost its silo five times in two games, with 11 to 97
  rocket parts in it, the first time at evolution 0.35 - 0.38 with 136 - 158 turrets standing
  and magazines in stock: there the defence itself was not enough.
* A single batch of turrets never holds: 79 - 94 % of what is lost stands outside the range
  of every turret that is still standing at the end, because the factory outgrows them.  The
  defence has to grow with the factory.
* Whole games are chaotic.  The same strategist on the same seven maps launched on two of
  them before the "BUILD goes to the next site" change and on one after it; the map that was
  won in 5.3 h was lost afterwards because the strategist then hand-mined stone for eleven
  hours (4176 of its 7076 decisions) instead of making poles for a stone drill - a replay
  showed the drill's site needed nine and the stockpile held none.  The scripted strategist
  is a calibration instrument, tuned in the simulator; most of its failures in the real game
  with enemies are starvation spirals (no copper → no circuits → no drills; no magazines →
  overrun).

**The learned policy.**  Getting one took several attempts, each of which failed for a reason
worth knowing (`docs/PPO.md` section 11): an attack model that was too mild; a policy that
decided every 1.2 game seconds, so that no training episode reached the rocket; a stall rule
that mistook slow research for no progress; imitation of the scripted strategist, which did
not survive the real game (its factories never got a boiler) or its own fine-tuning.  What
produced the launch is PPO from scratch on the fitted attack model with a small cost per
decision and episodes of 20 000 decisions.

Its real launch (seed 300, audited like the others, ground-truth check included: 837 471 iron
ore left the ground, 836 909 reported mined) is a different game from the scripted one: 11.06
game hours and 16 552 decisions, **all 61 technologies** - among them the military science
pack, the third level of bullet damage and shooting speed, flamethrowers and refined
flammables, which the scripted strategist never researches - 332 gun turrets made (274 placed,
175 standing at the end) and 378 flamethrower turrets made (only 81 ever placed), 19 801
magazines, 9 952 repair packs, 51 964 enemies killed, 1 556 machines lost and rebuilt, among them
the silo with 55 rocket parts in it; evolution was 0.58 at the launch, past the point where
the scripted defence breaks.

![The learned policy's factory at the launch, with enemies](docs/img/real_factory_ppo_biters_s300.png)

*Seed 300 at the launch: 3375 entities placed by the agent, gun turrets (yellow) and
flamethrower turrets (orange) among the machines and at the ore fields; the picture's own
count gives 406 enemy nests and worms (red) within 600 tiles and 1740 enemy units.*

(The second launch, seed 200: `docs/img/real_factory_ppo_biters_s200.png`.)

Why so few - things the simulator forgave, found one after the other by playing real
games (the loop of section 7.3; details in `docs/PPO.md` §11 and `docs/SIM.md` §12.1):

1. *Repair packs instead of ammunition.*  Simulated repairs undid most of any damage and
   attackers that nobody shot left after ten minutes.  Four factories of the first checkpoint
   met their first attack with 0 - 23 turrets and no magazines, and answered it by
   hand-crafting repair packs (150 - 350 such decisions in the first hour).  In the game
   thirty biters take a building down faster than anything can mend it, and they stay.
2. *Decoys.*  Simulated victims were drawn in proportion to machine counts, so the policies
   kept hundreds of idle drills to take the hits (519 copper drills with 3 at work in one
   game).  Real biters go for what pollutes: they ate the iron drills, and four of the five
   factories of the third checkpoint that reached the limit ended with 0 - 8 iron drills and
   no iron plates.
3. *The first attack comes early.*  The model's first attack was fitted to the scripted
   strategist's small first-hour factory (1.0 - 1.3 h).  The learned policies have 60 - 209
   machines after 20 minutes in 21 of the first 24 games, and their first enemy contact came
   after 18 - 67 minutes (median 29) - in 7 of those games before a single turret stood.

All three are corrected in the attack model, and the correction shows: the checkpoint trained
on the corrected model (`runs/sim_defence_v7`) lost none of its eight real factories to the
first attacks - all eight stood with 52 - 61 technologies, 1800 - 2800 machines and 350 - 800
turrets when the game was stopped.  It did not launch: seven of the eight games ran into the
limit of 20 000 decisions after 5.5 - 12.7 game hours.  Played again with a limit of 45 000
decisions, the same checkpoint launched on seed 200 after 9.15 game hours (audited, ground
truth included: 1 178 859 iron ore left the ground, 1 177 842 reported mined) - and how it did
shows what the correction changed: 66 158 magazines and 2 467 repair packs where the first
launch used 19 801 and 9 952; 2 802 gun turrets made, 1 159 standing at the end; 70 442 enemies
killed, 2 338 machines lost, the silo never; 100 rocket parts in the twelve minutes after the
silo stood.  The other seven games of that series ended without a rocket, three of them on
the 45 000 decisions.  That is the open problem.
A trained policy decides every few game seconds, in the real game somewhat more often than in
the simulator (measured for the two policies that have both evaluations: the defence policy
`sim_defence_v7` `ckpt_best` every 3.3 s in the simulator and 2.7 s in the real game, the recipe
policy `sim_ac_s2` every 6.0 s and 4.2 s; an earlier version of this sentence said "twice as
often"); the limit on decisions is then what ends its games, and in training a
limit that the policy can reach at will, with the value of the cut-off state taken from the
critic, is an invitation to drift there: five times a policy that launched in 51 - 95 % of the
simulated games lost half or more of its launches within 50 - 100 M further decisions
(docs/PPO.md §11, item 7).

**Not done:** walls and attacking nests (the game's own answer to the clock), flamethrower
turrets in the controlled measurements, a stable training recipe, and any claim of
reliability with enemies.

## 10. Scope: what is abstracted, and the road to unassisted play

The prototype answers one question with evidence — *can RL learn the economy of Factorio
well enough to reach the rocket, with every decision carried out in the real game?* — and
builds the scaffolding for the next one, *can RL learn the spatial half too?*

**The one rule that is relaxed: logistics.**  In the strategist's MDP, items and fluids move
between machines without belts, inserters and pipes.  A rocket launched this way is a launch
in the real engine under real recipes, power, research and resource constraints, but it is
**not** an unassisted win and must not be reported as one.  Enemies are off in the main
results and handled by an extension that is not yet reliable (section 9).  Out of scope of
the prototype: modules/beacons, nuclear power, trains, Space Age.  What is on the list beyond
the prototype is entered at the end of this section.

**Why this cut and not another.**  It separates *what/when* (learned here) from
*where/how-to-connect* (the part every published Factorio agent fails at, see
`docs/RELATED_WORK.md`), while keeping every entity, recipe and number real.  The macro
interface does not mention logistics at all, so logistics fidelity can be raised *under* an
unchanged strategist:

| rung | logistics | what changes | status |
|---|---|---|---|
| 1 | virtual (mod script moves items/fluids) | — | **this prototype** |
| 2 | *hauler*: the agent's character physically carries items between machines and depot chests (reach, walking time and inventory size enforced); fluids through real pipes inside pre-designed fluid blocks.  In `docs/LEARNED_LOGISTICS.md` this is merged into stage 1, `MacroSpec(logistics="inserters")`: real inserters and chests inside a cell, the character as courier between cells | executor only; the strategist's `WAIT` becomes "time spent hauling" and the simulator gains a throughput term | designed.  Built so far: the opt-in spec variant `logistics="inserters"`, its vocabulary, fingerprint and measured-feature fields (the real backend fills them when `measure_logistics` is on, the simulator leaves them zero), with no movement dynamics behind them (`docs/MACRO_SPEC.md` section 10); every item still moves by the daemon |
| 3 | belts/inserters or logistic robots laid out by *learned* skills: each `BUILD(kind)` becomes a goal-conditioned skill policy acting with primitive placements on a local grid observation | the executor's scripted placement is replaced skill by skill; skills are trained in the micro environment where "the cell produces" is the reward | first skill demonstrated (section 8).  The stages of `docs/LEARNED_LOGISTICS.md` are variants of the spec: stage 2 `logistics="belts"` (belts, splitters, undergrounds, pipes) and stage 3 `logistics="robots"` (roboports, robots, chests); `"belts"` can be selected since slice N (its `CONNECT` actions, `REMOVE`, the bill and builder-busy mask clauses, `cliffs` and a caps-off setting are opt-in `MacroSpec` settings, `docs/MACRO_SPEC.md` section 10.1 to 10.7), `"robots"` cannot until its wave lands, and none has movement dynamics behind it yet (the simulator charges and completes `CONNECT` and `REMOVE` only with the `builder_jobs` setting, which no command line selects) |
| 4 | full game: enemies (with the logistics stages, `defence` is on from the first stage: `--defence --logistics ...`), default map settings, optionally Space Age | the executor survives losses (unregisters destroyed machines, re-wires poles); build kinds for turrets and their ammunition, military technologies; threat features in the observation; an attack model in the simulator calibrated on real games | built and measured (section 9): first launches with biters by the scripted strategist (3 of 14 real games) and by PPO policies trained in the simulator (2 of 48 games of learned policies); not reliable |

A game played under any `--logistics` flag is, until the executor reports real movement, a game under virtual logistics, and its results say so.  The skill-level environment exists precisely to make rung 3 concrete: it has the same
vectorised interface as the strategist environment, runs in the real engine with real
physics, and the same PPO implementation trains on it.

**Beyond the first rocket: goals on the list, not yet scoped.**  Three goals lie past
everything above.  They are entered here so that they are not lost.  None of them has a
design yet; each gets its own scope when the work reaches it.

| goal | what is meant | what it touches in the present design |
|---|---|---|
| megabase | a factory judged by what it sustains - science packs per minute, long after the launch - and not by reaching the launch | the objective (a rate to hold, where today the launch ends the episode); logistics at scale; and most of what is out of scope today: modules and beacons, trains, nuclear power |
| Space Age | the expansion, which is installed with the game here and switched off in everything reported | the goal itself: there the game is won when a space platform reaches the edge of the solar system (`data/core/lualib/space-finish-script.lua`), not by the first rocket; and the vocabularies, the simulator and the executor, which are all generated for the base game's data |
| achievements | earning as many of the game's own achievements as possible; the base game's data defines 59, the expansion adds more | objectives and restrictions beside the launch: finishing within 15 and within 8 game hours, limits on hand crafting, on what may be built and on what may make power, production rates, all technologies; and the way the agent acts at all - the game disables achievements once a Lua console command has been used, which the launcher does at every start, counts those of a modded game separately, and disables some of them when enemy or pollution settings are easier than the defaults |

## 11. Reproducing

```bash
# checks (the second line starts headless Factorio servers; about 4 minutes)
.venv/bin/python -m pytest -m "not factorio" -q
.venv/bin/python -m pytest -m factorio -q

# train the strategist in the simulator (14 minutes on an RTX 4070 S) and look at the curve
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8 \
    --stall-minutes 45 --final-eval --eval-episodes 256 --eval-mode stochastic --run-name sim_slots_v1 --seed 1
.venv/bin/python scripts/plot_training.py runs/sim_slots_v1

# play it in the simulator, then in the real game (trace, timeline, picture of the factory)
.venv/bin/python scripts/play.py --backend sim  --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt
.venv/bin/python scripts/play.py --backend real --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt --seed 300 --render
.venv/bin/python scripts/play.py --backend real --policy scripted --seed 1234 --render

# eight real maps in parallel, and the audit of a launch
.venv/bin/python scripts/eval_real.py --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt \
    --seeds 100 200 300 400 500 600 700 800 --parallel 6 --tag slots_v1b
.venv/bin/python scripts/audit_trace.py runs/play/real_slots_v1b_s300.jsonl

# the skill-level environment: oracle / random scores and PPO in the real engine
.venv/bin/python scripts/micro_baselines.py
.venv/bin/python scripts/micro_train.py --minutes 3 --model grid

# measurements behind the simulator's randomisation, and the enemy probe of section 9
.venv/bin/python scripts/map_survey.py --seeds 16
.venv/bin/python scripts/slot_survey.py --seeds 12
.venv/bin/python scripts/biter_probe.py --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt --seed 200
```

`runs/` (checkpoints, traces, evaluation tables) is not under version control; the figures
referred to above are copied to `docs/img/`.
