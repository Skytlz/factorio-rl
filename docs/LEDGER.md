# Ledger

Ideas, decisions and open questions for the work on `Yunushans_Branch`, so they are not lost
between sessions.  One dated row per item.  Status: idea, agreed, in progress, in review,
done, dropped.

## Direction

| date | item | status | pointer |
|---|---|---|---|
| 2026-12-01 | Make the game realistic: replace virtual logistics with real inserters, then belts and pipes, then logistic and construction robots. | agreed | DESIGN.md section 10 (rungs 2 - 3) |
| 2026-12-01 | Everything is learned.  Layouts and connections come from learned policies, not from scripted templates or a scripted router. | agreed | docs/MICRO.md is the starting point |
| 2026-12-01 | Fidelity before win rate.  A game that is one to one with real Factorio and launches in 50 % of games is preferred to an abstracted game that launches in 95 %. | agreed | |
| 2026-12-01 | New MDP semantics are opt-in variants with their own fingerprint; the default spec and its checkpoints stay unchanged. | agreed | CLAUDE.md |
| 2026-12-01 | How work is run: Sonnet agents build, Opus agents review, Yunushan and the main assistant set direction. | agreed | skill factorio-rl-agent-team |
| 2026-12-01 | Long-distance layout and routing are learned: a CONNECT skill the strategist calls; learned site choice is judged on how the factory performs, not on agreement with the scripted planner. | agreed | docs/LEARNED_LOGISTICS.md 3.1, 3.4, level 11 |
| 2026-12-01 | The game-hour cap is 20 game hours (was 14), because real logistics make the game harder. | agreed | DESIGN.md 7.2 |
| 2026-12-01 | Character inventory is realistic (today inventory_bonus = 20000, macro.lua line 52). | agreed | docs/LEARNED_LOGISTICS.md 3.7 |
| 2026-12-01 | Hand mining becomes real (the agent should know what to do early on); a small part of the game, so low priority. | agreed, low priority | docs/LEARNED_LOGISTICS.md 3.7 |
| 2026-12-01 | Clearing trees and rocks is not free. | agreed | docs/LEARNED_LOGISTICS.md 3.7 |
| 2026-12-01 | The character is the courier in the early stages, with walking and reach enforced, as a human plays the early game. | agreed | docs/LEARNED_LOGISTICS.md section 9 |
| 2026-12-01 | The pen action for belt runs is an acceptable fallback. | agreed | docs/LEARNED_LOGISTICS.md 3.5 |
| 2026-12-01 | Biters are on from the start in full games, as in the game: default enemy bases, pollution-driven attacks, evolution and expansion. | agreed | DESIGN.md section 9 |
| 2026-12-01 | The agent makes everything it places: belts, inserters, assembling machines, poles, by hand or in an assembling machine.  Nothing is handed to it. | agreed | docs/LEARNED_LOGISTICS.md section 6 |

## Work

| date | item | status | pointer |
|---|---|---|---|
| 2026-12-01 | Wave 0, slice 1: run the code and both test suites on Windows.  151 pure and 62 game tests pass on Windows; Linux paths unchanged by reading and a simulated import, not run on Linux. | done, Opus review passed | commit "Windows: run the launcher and both test suites on Windows" |
| 2026-12-01 | Wave 0, slice 2: design of learned logistics (skills, curriculum, how they sit under the strategist, what the simulator needs, first coding slices). | done: four Opus review passes, all blocking fixes applied | docs/LEARNED_LOGISTICS.md |
| 2026-12-01 | Model changes, agreed.  Strategist: keep PPO and the feed-forward network, fix the training recipe (seed 2 learns to launch and loses it; policies drift to deciding every one to two game seconds) and test every recipe on more than one seed.  Placement skills: a spatial network with a choice per tile, with demonstrations from the oracles beside PPO. | agreed | DESIGN.md 7.5, docs/PPO.md section 11, docs/LEARNED_LOGISTICS.md slice D |
| 2026-12-01 | Model track 1 (exploratory): reproduce seeds 1 and 2 on this PC, diagnose the collapse, try remedies that need no code change, propose the code changes. | in progress | docs/STABILITY_NOTES.md |
| 2026-12-01 | Model track 2: the long unshaped level-3 control run and the skill network (slice D).  Starts when the Windows slice is committed. | agreed | docs/LEARNED_LOGISTICS.md slice D |
| 2026-12-02 | Follow-up: a real game begins at a tick that depends on wall clock (the server runs unpaused until the first command), so games with biters differ from run to run on one seed.  Fix: the bridge mod pauses at a fixed tick.  Changes behaviour on Linux too and shifts earlier replays; needs the owner's approval and a word to Skytlz. | idea, awaiting approval | docs/EXECUTOR.md, DESIGN.md section 9 |
| 2026-12-02 | Follow-up before long parallel runs: servers die with their Python owner (Windows Job object); a save that cannot be confirmed warns or raises; utf-8 on the remaining file reads; scripts/real_bench.py reads /proc. | idea | factorio_rl/instance.py |
| 2026-12-02 | Wave 1, slice F: `MacroSpec(logistics="inserters")` and `--logistics`, opt-in, with its own fingerprints and a versioned observation layout.  Plumbing only: the new observation fields read zero, no action or mask changes, and a `--logistics` game is still a game under virtual logistics.  Default MDP unchanged (an independent two-process comparison found 0 differences in 38 563 compared values); 176 pure and 63 game tests pass on Windows. | done, Opus review passed | commits ba719f0, 9925c75, e85c4ff; docs/MACRO_SPEC.md section 10 |
| 2026-12-02 | Project manager's rulings on slice F: only "inserters" can be selected until the belt and robot waves land; the REMOVE action and the bill-of-materials clause of the BUILD mask are a follow-up change of slice F's files that goes with the executor slice (slice E); growing `_SCALARS` / `_parse` when the executor's observation string grows is part of that same follow-up; the observation size (810 to 2141 with "inserters") is accepted for now; `scripts/audit_trace.py` must learn the variant in slice G (today it falls back to the first default spec). | agreed | docs/MACRO_SPEC.md section 10 |
| 2026-12-02 | Returns under `--logistics` are not comparable with default returns: the new items, recipes and the technology `fast-inserter` earn first-time bonuses (at most 2.5 per game with "inserters"). | note | docs/MACRO_SPEC.md section 10 |
| 2026-12-02 | Model track 1, phase 1 (exploratory, simulator, default MDP, two seeds per recipe): on this PC the README recipe gives 0 of 256 launches with seed 1 and 3 of 256 with seed 2, a different draw from the repo's machine (other OS, GPU and probably torch build), so seed numbers do not carry between machines.  Policies come to decide more often in game time, mostly by dropping WAIT, and the 5 000-decision limit then removes the launches at evaluation.  Neither remedy tried (decision limit 20 000; decision cost 0.01) is reliable on both seeds, and both were tried before in the defence line, where the drift returned.  Nothing here shows a stable recipe. | done, Opus review passed with fixes applied | docs/STABILITY_NOTES.md |
| 2026-12-02 | Model track 1, next (flags only): training repeatability on this PC (a short run made twice); then four seeds with the decision limit out of reach and decision cost 0.01, snapshots evaluated offline on fresh games, every recipe judged under one common limit (20 game hours), launches reported against game hours. | in progress | docs/STABILITY_NOTES.md section 6 |
| 2026-12-02 | To ask Skytlz: progress.csv of his `sim_slots_v1` run (update 1 against ours settles whether the two machines draw differently from the first rollout); whether the attack test is flaky on Linux. | idea | |
| 2026-12-02 | Wave 1, slice A: the training arena for placement skills is general (windows up to 32x32; belts, underground belts, splitters, inserters, pipes, chests, poles, drills, pump; remove and done; open belt and pipe ends read from the game; mask deltas; scheduled runs; save and load).  Levels 1 to 3 and their scores are unchanged.  Measured in the game: inserter 0.857 items/s, burner 0.790, long-handed 1.250, fast 2.500, yellow belt 15.0, underground gap 4 tiles.  Training speed on this PC under load: about 3 400 episodes/s on four servers for a 4-entity level, about 1 450 to 1 480 for a 10-entity belt level.  186 pure and 86 game tests pass on Windows. | done, four Opus review passes | commits 8663f89 to 88c28fd; docs/MICRO.md sections 12 and 13 |
| 2026-12-02 | Project manager's rulings on slice A, under "fidelity before win rate": new arena tasks use the player's build rules (`build_check="manual"`: a pump only on the shore facing water, a drill only over ore), the old levels 1 to 3 keep the looser check so their scores stay comparable; a placement means building on free ground, so rotating, replacing or upgrading in place is remove plus place; arenas are spaced by the longest reach of anything in the vocabulary (two arenas were shown to connect across a 4-tile gap). | agreed | docs/MICRO.md 12.3b, 12.10 |
| 2026-12-02 | Left for a wave 2 follow-up of slice A's files: setting and observing an assembler's recipe (levels 12 to 15, F2); a "share of the window working or fuelled" reward source (level 6, F2); arenas larger than the window (level 11, CONNECT); cheaper drill-mask resets under the player's build rules (20 to 25 % slower on levels with a drill); a mod-level test that no two entities ever share a tile. | idea | docs/MICRO.md 12.10 |

## Open questions

| date | question | status |
|---|---|---|
| 2026-12-01 | Training recipe is unstable across seeds (DESIGN.md section 7.5): seed 2 learns to launch, then loses it. | idea |
| 2026-12-01 | No trained checkpoint is in the repo (runs/ is not under version control); train one here or get one from Skytlz. | idea |
| 2026-12-01 | Builds run beside the factory: while a build is in progress the factory keeps producing and the strategist keeps deciding. | decided |
| 2026-12-01 | Free power in the training arenas until steam power is taught; after that the agent builds its power and connects it with poles. | decided |
| 2026-12-02 | The scripted rule that moves the CONNECT skill's window along a long run is accepted and stays. | decided |
| 2026-12-01 | Biters from the first stage or after belts: from the start (see Direction). | decided |
| 2026-12-01 | Is PPO with the present networks the right model?  Strategist: keep and fix the seed instability.  Skills: a spatial network is needed. | idea |
| 2026-12-02 | The small training arenas have no biters: they are for learning to place builds and make assembly lines.  Every full game has biters. | decided |
| 2026-12-02 | The character can be killed and respawns, as in the game. | decided |
| 2026-12-02 | In the training arenas, fuel for burner machines is free until the fuel level is trained. | decided |
