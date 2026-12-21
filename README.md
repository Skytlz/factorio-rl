# factorio-rl — a prototype RL agent that learns to play Factorio

[![CI](https://github.com/Skytlz/factorio-rl/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Skytlz/factorio-rl/actions/workflows/ci.yml)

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

### Windows

Same code, other spelling of the commands (PowerShell). A Steam install of Factorio is found
automatically (`FACTORIO_HOME` still wins); the server needs neither Steam nor an open game.
Mods are linked into each instance with a directory junction (no admin rights or developer mode
needed; a copy is the last resort), and the private write directory is `.instances\`, never
`%APPDATA%\Factorio`. `stop(save=True)` saves through the server's `/server-save` command,
since Factorio does not react to Ctrl-Break.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe numpy gymnasium matplotlib tensorboard pytest
.venv\Scripts\python -m pytest -m "not factorio"
.venv\Scripts\python -m pytest -m factorio
```

## Checks

```bash
.venv/bin/python -m pytest -m "not factorio"        # no game needed
.venv/bin/python -m pytest -m factorio              # starts headless Factorio servers
```

Both run in CI for every pull request and on `master` (`.github/workflows/ci.yml`), on a runner
without a GPU and against the free headless server of the game version pinned there.  Changes
reach `master` through pull requests (CLAUDE.md, "Branches, pull requests and CI").

Tests that pin the design to the real game: `tests/test_spec_vs_game.py` (every numeric table
of the MDP equals the running game's prototypes), `tests/test_handcraft_vs_game.py` (the
hand-crafting planner equals the game's crafting queue).

## Train, play, evaluate

```bash
# strategist: train in the simulator, then play the real game with the result.  The recipe that does not
# collapse (DESIGN.md section 7.6): research and launch forced when they can happen, episodes bounded by game
# time, gamma 0.9995, a small cost per active decision
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 2.0e8 \
    --force-research --force-launch --max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002 \
    --final-eval --eval-episodes 256 --eval-mode stochastic --snapshot-steps 1e7 --run-name sim_main --seed 2
.venv/bin/python scripts/plot_training.py runs/sim_main
.venv/bin/python scripts/select_checkpoint.py runs/sim_main  # evaluate the snapshots, keep the best as ckpt_selected.pt
.venv/bin/python scripts/play.py --backend sim  --policy ckpt:runs/sim_main/ckpt_latest.pt --force-research --force-launch
.venv/bin/python scripts/play.py --backend real --policy ckpt:runs/sim_main/ckpt_latest.pt --force-research --force-launch --seed 300 --render
.venv/bin/python scripts/critic_check.py runs/sim_main        # is the critic right? (docs/PPO.md section 12)
.venv/bin/python scripts/advantage_check.py runs/sim_main     # what does the trainer push the policy towards?
.venv/bin/python scripts/eval_real.py --policy scripted --seeds 100 200 300 400 --parallel 4 --tag scripted
.venv/bin/python scripts/audit_trace.py runs/play/real_scripted_s100.jsonl     # was everything it owned really produced?

# with enemies (the defence MDP; --enemies switches bases, pollution and expansion on in the real game)
.venv/bin/python scripts/sim_scripted.py --defence --seeds 10                  # scripted defender in the simulator, threat timeline
.venv/bin/python scripts/eval_real.py --policy scripted --defence --enemies --seeds 200 400 --parallel 2 --max-hours 16 --max-steps 16000 --tag biters
# training with enemies has no working recipe yet (docs/PPO.md section 11); the command below is the run `sim_defence_v1` of that
# section, which ended every episode on its 9000 decisions and never launched
.venv/bin/python -m factorio_rl.train_macro --backend sim --defence --num-envs 4096 --total-steps 2.4e8 --max-steps 9000 --run-name sim_defence
.venv/bin/python scripts/real_threat.py --seeds 200 202 204 --hours 5 --no-heal   # what biters do to an undefended factory

# the game's map presets on the real backend (factorio_rl/map_presets.py: read from the dump, applied over this project's
# map generator; the trace header records the preset and both settings dicts; refused: the simulator, presets that change prices)
.venv/bin/python scripts/eval_real.py --policy scripted --defence --enemies --map-preset death-world --seeds 200 --tag death
.venv/bin/python scripts/eval_real.py --policy scripted --map-preset rail-world --seeds 200 --tag rail

# research switching (opt-in MDP variant: RESEARCH may replace a running research, which keeps its progress),
# with the same recipe (DESIGN.md sections 7.5 and 7.6)
.venv/bin/python -m factorio_rl.train_macro --backend sim --research-switch --num-envs 4096 --total-steps 2.0e8 \
    --force-research --force-launch --max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002 \
    --final-eval --eval-episodes 256 --eval-mode stochastic --run-name sim_main_rswitch --seed 2
.venv/bin/python scripts/play.py --backend real --policy ckpt:runs/sim_main_rswitch/ckpt_latest.pt --research-switch --force-research --force-launch --seed 300 --render

# the first recipe (DESIGN.md section 7.1; it collapses when trained longer, section 7.6) - with a new run name:
# runs/sim_slots_v1 is the evidence of section 7
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8 \
    --stall-minutes 45 --final-eval --eval-episodes 256 --eval-mode stochastic --run-name sim_first_recipe --seed 1

# skill level (real engine, primitive placements)
.venv/bin/python scripts/micro_baselines.py
.venv/bin/python scripts/micro_train.py --minutes 3 --model grid
```

The executor looks for oil until it knows eight wells (`--min-wells N` on `play.py` and `eval_real.py` sets
another number).  Its earlier default of three left about one real map in five with too little oil for the
trained policies (docs/PPO.md section 13).

Trained policies are stochastic and must be sampled (the default of `play.py`); the arg-max
of the same network gets stuck.

A training run repeats exactly (checked with seed 1), and what comes out depends on the seed.
With the first recipe three of four runs lost their launches: seed 1 gives 95 % at 1.2e8 steps
and lost it when trained on, seed 2 lost it before 1.2e8.  With the recipe above five of seven
runs kept their launches; after 2.0e8 steps they (four seeds, both MDPs) launch in 91 - 98 % of
256 simulated games and decide every 4 - 6 game seconds, while seeds 5 and 6 drifted into
hand-crafting and ended at 62 % and 29 % (DESIGN.md section 7.6).  Adding `--craft-ticks 120`
(a hand-craft decision as long as a build) kept four of four runs from collapsing, at 65 - 89 %
with slower games; a policy trained with it is played with the same option.  Choose the
checkpoint by evaluation: `ckpt_best.pt` follows the training games, which lag the policy, and
in three drifted runs it was once worse and twice better than `ckpt_latest.pt`
(docs/PPO.md section 5).  With `--snapshot-steps 1e7` the trainer keeps the policy every 1e7
steps, and `scripts/select_checkpoint.py` evaluates them and copies the best to
`ckpt_selected.pt`; report its `fresh` score from `select.json`.  A policy must
be played with the flags it was trained with (`--force-research --force-launch`, and
`--research-switch` if used): the checkpoint's fingerprint refuses any other MDP.

`--research-switch` (in `train_macro.py`, stored in `run.json` and inherited on resume;
`play.py`; `eval_real.py`) selects `MacroSpec(research_switch=True)`, a variant with its own
fingerprint that combines with `--defence` and `--force-research` (docs/MACRO_SPEC.md sections
9 and 10).  With the first recipe continued to 2.0e8 steps (`runs/sim_rswitch_to200M`) it
launched in 94 % of simulated games and on 5 of 8 real maps, under the logistics abstraction
(DESIGN.md section 7.5).  The scripted strategist does not know the variant: `play.py` and
`eval_real.py`
refuse `--policy scripted --research-switch`, and `sim_scripted.py` and `warm_start.py` have no
such option, so a policy of the variant can only be trained from scratch.

The job settings of docs/MACRO_SPEC.md section 10.1 are options of `train_macro.py` as well:
`--builder-jobs` (BUILD is a job of the builder with a duration from a table), `--remove`, `--bill`
(both need `--builder-jobs`), `--cliffs`, `--caps-off`, and `--duration-table PATH` (default: the shipped
prior; only with `--builder-jobs`).  Each has its own fingerprint, is stored in `run.json` and inherited on
resume, and a checkpoint of another setting is refused, another duration table is warned about (docs/PPO.md section 5).
A run with `--builder-jobs` is a simulator result with virtual logistics and, without a measured
`--duration-table`, with the prior table, which is a designed guess.

### Evaluating a checkpoint

The two evaluations a checkpoint of the defence MDP gets: 256 sampled games in the simulator,
and the eight real maps with biters.  Run them from the project root; they can run at the same
time, and a trailing `&` puts either one in the background.  Results are written under `NAME`,
and `runs/` is not under version control - so pick a name that has not been used.  Both
commands refuse to start if it has.

```bash
CKPT=runs/sim_defence_v7/ckpt_best.pt    # the checkpoint to evaluate
NAME=v7best                              # names the results; must be new (this one was used on 30 Nov)

# simulator: 256 sampled games (about 8 minutes on the GPU).  --eval-only writes eval.json next to
# the checkpoint and reads the run.json beside it, so the checkpoint gets a directory of its own
mkdir runs/sim_defence_${NAME}_eval && \
cp "$CKPT" "$(dirname "$CKPT")/run.json" runs/sim_defence_${NAME}_eval/ && \
.venv/bin/python -m factorio_rl.train_macro --resume "runs/sim_defence_${NAME}_eval/$(basename "$CKPT")" \
    --eval-only --eval-episodes 256 --eval-mode stochastic > runs/sim_defence_${NAME}_eval/eval.log 2>&1

# real game with biters: eight maps, one headless server each (about 30 minutes); 14 game hours and
# 20 000 decisions are the limits of the eight-map series in DESIGN.md section 9
test ! -e runs/eval_real_defence_${NAME}_enemies.log && \
.venv/bin/python scripts/eval_real.py --policy "ckpt:$CKPT" --defence --enemies \
    --seeds 100 200 300 400 500 600 700 800 --parallel 8 --max-hours 14 --max-steps 20000 \
    --tag defence_${NAME}_enemies > runs/eval_real_defence_${NAME}_enemies.log 2>&1

# progress and results
cat runs/sim_defence_${NAME}_eval/eval.log        # one summary line (launched_rate ...); every game is in eval.json beside it
cat runs/eval_real_defence_${NAME}_enemies.log    # one line per finished game, then the table (also in the .json of the same name)
ls runs/play/real_defence_${NAME}_enemies_s*      # trace, log, picture and counts of each game
```

If most real games stop at the 20 000 decisions without a launch, the same real-game command
with `--max-steps 45000` and another tag (`defence_${NAME}45k_enemies`, in `--tag` and in both
log paths) shows whether the limit was what ended them.  For a checkpoint trained without
`--defence`, leave out `--defence --enemies`; for a checkpoint of the current recipe add
`--force-research --force-launch` (and `--research-switch` if it was trained with it - the
checkpoint refuses another MDP) and keep `--max-steps 20000` (DESIGN.md section 7.6; 9 000 were
the limits of the first recipe, section 7.2).

## Tools

```bash
.venv/bin/python tools/apidoc.py LuaSurface.create_entity   # exact API signatures of the installed version
.venv/bin/python scripts/map_survey.py --seeds 16           # what generated maps look like (docs/MAP_SURVEY.md)
.venv/bin/python scripts/slot_survey.py --seeds 12          # drill slots, ore per slot, wells: the simulator's ranges
.venv/bin/python scripts/oil_wells_measure.py               # how oil wells lose yield in the game, against the simulator (docs/SIM.md 6)
.venv/bin/python scripts/eval_sim_cfg.py runs/A runs/B --toggle oil_depletion   # policies with a SimConfig field off and on
.venv/bin/python scripts/biter_probe.py --policy scripted   # what happens with enemies on (DESIGN.md section 9)
```

## Documents

`DESIGN.md` (start here) · `docs/MACRO_SPEC.md` (the MDP contract) · `docs/SIM.md` · `docs/EXECUTOR.md` ·
`docs/PPO.md` · `docs/MICRO.md` · `docs/MAP_SURVEY.md` · `docs/RELATED_WORK.md`
