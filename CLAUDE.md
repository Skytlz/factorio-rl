# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A hierarchical RL agent (masked PPO) that plays **Factorio 2.1 base game** (Space Age disabled) to
its victory condition, launching a rocket. It drives real headless Factorio over RCON through a
bridge mod, and it pre-trains in a vectorised torch simulator that is generated from the game's
own data. Read `DESIGN.md` first. Each subsystem has a prose doc in `docs/` (`MACRO_SPEC.md` is
the MDP contract, plus `SIM.md`, `EXECUTOR.md`, `PPO.md`, `MICRO.md`; the logistics direction is `LEARNED_LOGISTICS.md` and `SCRIPTED_EXECUTOR.md`: scripted solvers first, learned skills replace them by rule 3.7.1). Keep those docs in sync
when semantics change.

## Commands

Use the project venv explicitly (`.venv/bin/python`; on Windows `.venv\Scripts\python`, see the Windows section of README.md). There is no linter or formatter configured.

```bash
# setup
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch numpy gymnasium matplotlib tensorboard pytest
export FACTORIO_HOME=~/.local/share/Steam/steamapps/common/Factorio   # auto-detected if omitted

# tests
.venv/bin/python -m pytest -m "not factorio"            # pure Python/torch, no game needed
.venv/bin/python -m pytest -m factorio                  # starts headless Factorio servers
.venv/bin/python -m pytest tests/test_sim.py -k furnaces   # single test / subset

# train in the simulator, then play / evaluate
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8 --run-name NAME --seed 1
.venv/bin/python scripts/play.py --backend real --policy ckpt:runs/NAME/ckpt_latest.pt --seed 300
.venv/bin/python scripts/eval_real.py --policy scripted --seeds 100 200 --parallel 2 --tag TAG
.venv/bin/python scripts/audit_trace.py runs/play/<trace>.jsonl

# exact Lua API signatures of the installed game version (use this instead of guessing the API)
.venv/bin/python tools/apidoc.py LuaSurface.create_entity
```

Add `--defence` (MDP with turrets, ammo and repairs) and `--enemies` (biters on in the real game)
for the enemy variant. `--research-switch` (train_macro, play.py, eval_real.py) selects the opt-in
variant in which RESEARCH may replace a running research (`MacroSpec(research_switch=True)`,
docs/MACRO_SPEC.md section 9); the scripted strategist does not support it. `--force-research`
(same scripts) selects the variant in which idle labs must start a research that can run, and
`--force-launch` the one in which a ready rocket must be launched (`MacroSpec(force_research=True,
force_launch=True)`, docs/MACRO_SPEC.md section 11). The first training recipe
collapses when trained long enough; the current one is `--force-research --force-launch
--max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002` without the stall rule
(docs/PPO.md section 12, DESIGN.md section 7.6; `--craft-cap` is a tested, rejected variant;
about one run in three of the recipe still drifts, and `--craft-ticks 120`, a CRAFT decision as
long as a BUILD, trades that collapse for slower games);
`--landfill` (same scripts) selects the variant in which a pole line may cross water on landfill that the BUILD is charged
(`MacroSpec(landfill=True)`, docs/MACRO_SPEC.md section 10.10).
`scripts/critic_check.py` and `scripts/advantage_check.py` diagnose a run. See README.md for the full set of script invocations.

## Branches, pull requests and CI

`master` is the only long-lived branch and changes reach it through pull requests: work on a short
branch cut from `master`, push it, open a pull request, and merge when CI is green.  Do not commit
to `master` directly and do not keep a branch alive across many days of work; unfinished work can
merge behind an opt-in flag as long as the default MDP is unchanged.

CI (`.github/workflows/ci.yml`) runs on every pull request and on `master`, on a GitHub runner
without a GPU: `pytest -m "not factorio"` and `pytest -m factorio`, the second against the free
headless Factorio server of the version pinned in the workflow (`FACTORIO_VERSION`, with its
checksum).  That version is the one the fingerprints pinned in `tests/` belong to; after a game
update, change the workflow and the fingerprints in the same pull request.  The few tests that
need CUDA are skipped there, so run the suite on a GPU machine as well when the simulator or the
scripted strategist changes.  A test must not depend on one machine's floating-point results
(compare digests within a run, do not pin them) or on a Steam install.

## Working together

Two owners work in this repo, Yunushan and Skytlz (agreed on 2026-12-03, `docs/LEDGER.md`). `master` is the one long-lived branch: each slice
branches from `master` and merges back within a day or two through a pull request, with CI green. Unfinished work may land on `master` behind an
opt-in flag as long as the default-game tests stay green.

Ownership (proposed by Skytlz 2026-12-02; accepted by Yunushan 2026-12-05, `docs/LEDGER.md`):

| area | owner |
|---|---|
| solvers, skills, the job protocol in the mod, the micro arena and its levels, logistics evaluation (`logi_eval`, `flow.py`, counters) | Yunushan |
| PPO and the training recipe, the simulator core, real-game evaluation on Linux | Skytlz |
| `factorio_rl/spec.py`, `docs/MACRO_SPEC.md`, `DESIGN.md`, `CLAUDE.md` | shared |

- A change to a shared file needs the other owner's review before it merges. New MDP variants are opt-in flags with a fingerprint part
  only when set, registered where a trace can find them: a row in `trace.VARIANT_AXES`, or for a job setting an entry in `spec.JOB_SETTINGS`
  (a test in `tests/test_trace.py` fails for a `MacroSpec` flag that is in neither); the default spec never changes without both owners agreeing.
- Flags are reversible: an opt-in flag needs no up-front design discussion; changes to the default game and to shared files are discussed first.
- Before working in the other owner's area, open an issue first.
- An owner question comes with a recommendation, and the recommendation stands unless the other owner objects.
- `docs/LEDGER.md` is the one decision log for both owners; communicate through pull requests and issues.

Platform facts both sides rely on:

- The simulator reference tests are exact on integers and tolerant on floats; they pin no byte digests (those changed with the platform and the thread count, issue 14), and new tests must not add any (compare digests within a run) (`docs/LEDGER.md`, 2026-12-03).
- With `defence` on, simulator games are not reproducible game by game across platforms; compare them as statistics only (`docs/LEDGER.md`, 2026-12-03).
- A macro game and a micro game may use the same instance id one after the other, never at the same time: the directory has one owner
  (flock), and the launcher removes the mod links, junctions or marked copies that another mod set left in it, since the game loads every
  mod it finds there and both mods define `/rl` (`tests/test_instance.py` runs both on one id in turn).
- On Windows `factorio_rl/instance.py:_link_mod_windows` links the mods as a symlink if allowed, else a junction, else a marked copy; code that touches the links must handle all three.

## Architecture (the big picture)

**One contract, two backends.** `factorio_rl/spec.py` holds `MacroSpec` (vocabularies and the
action table, generated as the backward closure of "launch a rocket"), `RawObs` (a
backend-agnostic state summary) and `MacroCodec`. `MacroCodec` is the *only* implementation of
action masks, observation encoding, reward shaping, stock caps and the hand-crafting planner.
`factorio_rl/envs/macro_vec.py` (`MacroVecEnv`) wraps any `MacroBackend` that produces a
`RawObs`:
- `factorio_rl/sim/factory_sim.py` (`FactorySim`): a batched torch fluid-flow model with no
  per-env Python loop in `step`/`raw`. Keep it that way. `sim/threat.py` is the biter attack
  model.
- `factorio_rl/envs/real_backend.py` (`RealBackend`): N headless servers, one per env, stepped
  in threads.

Never duplicate masking, reward or encoding logic inside a backend. Put it in `MacroCodec` so the
sim and the real game cannot drift apart. A policy trained in the sim must run unchanged on the
real backend.

**No hand-coded game knowledge.** Recipes, technologies and machine stats come from
`factorio --dump-data`, parsed by `factorio_rl/gamedata/model.py` (`GameData`). The dump is
cached in `factorio_rl/gamedata/cache/` (gitignored); call `GameData.load(refresh=True)` after a
game update. `tests/test_spec_vs_game.py` and `tests/test_handcraft_vs_game.py` check the MDP
tables and the crafting planner against the running game.

**Checkpoints are tied to the spec.** `MacroSpec.fingerprint` hashes the vocabularies, the
action count and the game version, plus each of the flags `research_switch`, `force_research`, `craft_cap` and `force_launch`
that is set, `craft_ticks` when it is not the default, the `logistics` stage and each job setting (`remove`, `bill`, `builder_jobs`, `cliffs`,
`caps_off`, `landfill`, each as its own version `v<n>`, `JOB_SETTINGS`: bump it when the setting's meaning changes) that is set (the default spec's
fingerprint is unchanged by them). PPO checkpoints store it and
refuse to load against a different spec. Changing the vocabularies or the action set (including
`--defence`), the research-switching variant, the logistics stage or a job setting invalidates existing checkpoints; a checkpoint may
be trained on with more of the mask-only flags (`force_research`, `craft_cap`, `force_launch`;
docs/MACRO_SPEC.md section 11). `MacroVecEnv` and `FactorySim`
refuse a backend or codec built from another spec.

**Talking to the game.** Start Factorio only through `factorio_rl.instance.FactorioInstance`.
Each instance gets a private write dir `.instances/instNN` (flock-guarded, one Python owner)
with its mods symlinked from `mod/`. RCON is bound to 127.0.0.1, and the user's `~/.factorio`
is never touched. Stepping is synchronous: the mod keeps `game.tick_paused = true`, a step
applies the action and then sets `game.ticks_to_run = n`, and Python polls until the ticks have
run. Instance-id ranges: 10–29 macro backend (its game tests use 20–23), 30–49 micro env (the scripts default to 30–33, its game tests
use 40–49), 60-69 slice D control runs, 90–97 the other game tests, 99 the data dump.

**The bridge mod** (`mod/factorio_rl_bridge`): `control.lua` loads modules from `scripts/` as
`event_handler` libs. Each RPC op is registered with `bridge.register("op", fn)` and called as
`/rl {"op": ...}`, which returns `{"ok":..,"result"|"error":..}` (Python side:
`FactorioInstance.call(op, **payload)`). The `macro*.lua` files are the scripted **executor**:
the placement planner, the virtual logistics daemon (the one rule change: items move between
machines and a stockpile without belts, inserters or pipes), power, research, rocket and
defence. The observation is a flat string whose leading scalars must stay in the same order as
`_SCALARS` in `real_backend.py`.

**Learning.** `factorio_rl/agent/` holds PPO with invalid-action masking, GAE discounted by
elapsed game time (a semi-MDP), and truncation-aware bootstrapping. `agent/toy_envs.py` provides
fast test environments. The entry point is `factorio_rl/train_macro.py`, and outputs go to
`runs/` (gitignored). `factorio_rl/baselines/scripted.py` is the hand-written strategist, used
as a baseline and for sim calibration.

**Skill level.** `envs/micro_env.py` plus `mod/factorio_rl_micro` form a separate environment
with primitive `(entity, x, y, direction)` placements, trained directly in the real engine.

## Gotchas

- Trained policies must be **sampled** (the default in `play.py`). The arg-max of the same
  network gets stuck repeating a cheap action.
- Reported "launches" happen under the logistics abstraction, not as unassisted wins. Keep
  that distinction in any results you write up.
- Some sim and scripted tests are skipped without CUDA.
