# factorio-rl — a prototype RL agent that learns to play Factorio

A hierarchical reinforcement-learning agent for **Factorio 2.1 (base game)** whose goal is
the game's own victory condition: launching a rocket.  It drives the real game through the
[Lua API](https://lua-api.factorio.com/latest/) (headless server + a small bridge mod over
RCON) and learns with masked PPO.

Read **[DESIGN.md](DESIGN.md)** first: what is learned, what is scripted, what is abstracted
(logistics), what was measured, and what is left.

**Where it stands.**  A PPO policy trained for 14 minutes in a simulator generated from the
game's own data launches the rocket in 95 % of simulated games and, moved unchanged to real
headless Factorio, launched it on 6 of 8 maps (median 6.0 game hours; a hand-written
strategist: 7 of 8, 12.5 hours).  These are launches under a logistics abstraction - items
move between machines without belts, inserters or pipes - not unassisted wins - on maps
without enemies.  A second policy learns in the real engine to place a working drill →
furnace cell from primitive `(entity, x, y, direction)` actions.

**With biters** (default enemy settings; DESIGN.md section 9): a defence extension - turrets,
ammunition and repairs in the MDP, an executor that survives losses, an attack model in the
simulator calibrated on real games - has launched the rocket in the real game, with the
hand-written strategist (3 launches in 14 full games on 7 maps, the fastest after 5.3 game
hours; 1 of 7 with the present executor) and with PPO policies trained only in the simulator
(2 launches in 48 games of six learned policies, five trained by PPO and one by imitation:
after 11.1 and 9.2 game hours, all 61 technologies, 52 000 and 70 000 biters killed, 1 556 and
2 338 machines lost and rebuilt).  It can beat the game with biters; it cannot be relied on to.

| layer | what it is | where |
|---|---|---|
| game data | recipes / technologies / machines extracted from the installed game | `factorio_rl/gamedata` |
| contract | the strategist's MDP: vocabularies, actions, masks, observation, reward | `factorio_rl/spec.py`, `docs/MACRO_SPEC.md` |
| strategist env | one wrapper for both backends | `factorio_rl/envs/macro_vec.py` |
| surrogate simulator | fast vectorised model of the same MDP (pre-training) | `factorio_rl/sim`, `docs/SIM.md` |
| real game backend + executor | headless Factorio, bridge mod, placement planner, virtual logistics | `factorio_rl/envs/real_backend.py`, `mod/factorio_rl_bridge`, `docs/EXECUTOR.md` |
| learning | PPO with invalid-action masking | `factorio_rl/agent`, `docs/PPO.md` |
| scripted baseline | heuristic strategist for validation and calibration | `factorio_rl/baselines` |
| skill level | primitive spatial placement learned in the real engine | `factorio_rl/envs/micro_env.py`, `mod/factorio_rl_micro`, `docs/MICRO.md` |

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch numpy gymnasium matplotlib tensorboard pytest
export FACTORIO_HOME=~/.local/share/Steam/steamapps/common/Factorio   # auto-detected if omitted
```

Factorio is only ever started through `factorio_rl.instance.FactorioInstance`: every server
gets a private write directory under `.instances/`, RCON is bound to 127.0.0.1, and your own
`~/.factorio` (saves, mods, config) is never touched.

## Checks

```bash
.venv/bin/python -m pytest -m "not factorio"        # no game needed
.venv/bin/python -m pytest -m factorio              # starts headless Factorio servers
```

Tests that pin the design to the real game: `tests/test_spec_vs_game.py` (every numeric table
of the MDP equals the running game's prototypes), `tests/test_handcraft_vs_game.py` (the
hand-crafting planner equals the game's crafting queue).

## Train, play, evaluate

```bash
# strategist: train in the simulator, then play the real game with the result
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8 \
    --stall-minutes 45 --final-eval --eval-mode stochastic --run-name sim_slots_v1 --seed 1
.venv/bin/python scripts/plot_training.py runs/sim_slots_v1
.venv/bin/python scripts/play.py --backend sim  --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt
.venv/bin/python scripts/play.py --backend real --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt --seed 300 --render
.venv/bin/python scripts/eval_real.py --policy scripted --seeds 100 200 300 400 --parallel 4 --tag scripted
.venv/bin/python scripts/audit_trace.py runs/play/real_scripted_s100.jsonl     # was everything it owned really produced?

# with enemies (the defence MDP; --enemies switches bases, pollution and expansion on in the real game)
.venv/bin/python scripts/sim_scripted.py --defence --seeds 10                  # scripted defender in the simulator, threat timeline
.venv/bin/python scripts/eval_real.py --policy scripted --defence --enemies --seeds 200 400 --parallel 2 --max-hours 16 --max-steps 16000 --tag biters
.venv/bin/python -m factorio_rl.train_macro --backend sim --defence --num-envs 4096 --total-steps 2.4e8 --max-steps 9000 --run-name sim_defence
.venv/bin/python scripts/real_threat.py --seeds 200 202 204 --hours 5 --no-heal   # what biters do to an undefended factory

# skill level (real engine, primitive placements)
.venv/bin/python scripts/micro_baselines.py
.venv/bin/python scripts/micro_train.py --minutes 3 --model grid
```

Trained policies are stochastic and must be sampled (the default of `play.py`); the arg-max
of the same network gets stuck.

## Tools

```bash
.venv/bin/python tools/apidoc.py LuaSurface.create_entity   # exact API signatures of the installed version
.venv/bin/python scripts/map_survey.py --seeds 16           # what generated maps look like (docs/MAP_SURVEY.md)
.venv/bin/python scripts/slot_survey.py --seeds 12          # drill slots, ore per slot, wells: the simulator's ranges
.venv/bin/python scripts/biter_probe.py --policy scripted   # what happens with enemies on (DESIGN.md section 9)
```

## Documents

`DESIGN.md` (start here) · `docs/MACRO_SPEC.md` (the MDP contract) · `docs/SIM.md` · `docs/EXECUTOR.md` ·
`docs/PPO.md` · `docs/MICRO.md` · `docs/MAP_SURVEY.md` · `docs/RELATED_WORK.md`
