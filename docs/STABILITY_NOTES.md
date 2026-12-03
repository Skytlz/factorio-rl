# Strategist training stability: exploratory notes

**Note, 2026-12-02 (merge of `fix-training-collapse`).**  `docs/PPO.md` section 12 describes the collapse of the training and a recipe against it (`--force-research --force-launch --max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002`).  The two accounts were measured independently: different recipes, seeds and machines.  This file says that no recipe tried here is stable, with a decision cost of 0.01; section 12 says its recipe holds.  Neither account is rewritten, they are not reconciled, and the owner's recipe has not yet been run on the seeds of this study.

**EXPLORATORY.** Phase 1 of model track 1: reproduce, diagnose, try remedies that need no code change, propose code
changes.  Nothing in the repository was changed except this file.  Every result is under the logistics abstraction
(virtual logistics, default MDP, `--backend sim`, sampled actions) and is a launch in the simulator, not an unassisted
win.  Each recipe was run with two seeds, so every launch rate below is a point result on one run (256 games), not a
rate of the recipe.  Measured numbers carry the run directory they came from (all under `runs/`, gitignored); what is
inferred or guessed is marked as such.  Phase 1b (section 8) repeated a short run, ran four seeds of a combined recipe and re-evaluated all runs under one limit; it changes two statements here (section 8.7).  Phase 1c (section 9) trained the two collapsed seeds again without the stall rule; both collapsed again, which contradicts the stall cut as the cause named in section 8.6.

Summary in four sentences, with the evaluation limits stated.  (1) The two baseline seeds did not give the DESIGN.md 7.5 outcomes
on this PC: seed 1 never launched (0 of 256 at 5 000 decisions; the repo has 244 of 256) and seed 2 ended at 3 of 256 after a
short rise.  This is a different draw on a different machine, not a finding that this PC is worse.  (2) In the baselines the
5 000-decision limit ends most training games (window at 120 M: 100 % in seed 1; in seed 2 87.5 %, with 8.2 % launches and
4.3 % stall), and the game time those 5 000 decisions cover shrinks from 9 - 11 hours to 5 - 8 hours, while a launching game
needs 7 - 10.  With 20 000 decisions allowed and no stall rule, the 120 M baselines launch in 9.4 % (seed 1) and 48.8 % (seed 2)
of 256 games (the reviewer's matched evaluations; my probes with the stall rule on gave 8.4 % and 45.1 % of 512).  (3) Training
with `--max-steps=20000` gave 82.8 % and 52.3 % on seeds 1 and 2, evaluated at 20 000 decisions, against 9.4 % and 48.8 % for the
baselines evaluated the same way: a training effect on seed 1, and on seed 2 a difference within noise (about 4 points), where
the gain is the larger allowance at evaluation.  A cost of 0.01 per decision gave 0.4 % and 93.8 % at 5 000 decisions (the best
checkpoint of seed 1 launches in 77.3 %).  (4) The logged `episode/launched_rate` lags the policy by up to 20 M decisions, so the
peaks quoted for it are not peaks of the policy.

## 1. What was run

Machine: Windows 11, RTX 4080 16 GB (2.4 GB in use by the desktop at idle, 0 - 10 % utilisation before each start),
`.venv` with CPython 3.13 and torch 2.11.0+cu128 as stated in the brief (not re-checked).  Branch
`Yunushans_Branch`; the working tree was clean at the end (the other agents committed during the run), and no tracked file
was touched.  One training process at a time.  Other load on the PC: another agent's test suites (CPU about 70 % at the
start), the owner's unrelated jobs, and my own probes (below) during some runs, so the decisions per second below are
lower than the repo's 145 k/s measured on a GPU to itself and say little about the GPU.

Common command, `.venv\Scripts\python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8
--stall-minutes 45 --final-eval --eval-episodes 256 --eval-mode stochastic --no-tensorboard --run-name NAME --seed S`
plus the recipe flag.  Launcher and helper scripts are in `runs/stab_tools/` (gitignored).

| run directory | recipe flag | seed | training wall clock | whole run with final evaluation | decisions per second (training) |
|---|---|---|---|---|---|
| `runs/stab_base_s1` | none (the README recipe) | 1 | 1 349 s | 1 443 s | 89.0 k |
| `runs/stab_base_s2` | none | 2 | 1 378 s | 1 529 s | 87.1 k |
| `runs/stab_ms20k_s1` | `--max-steps=20000` | 1 | 1 548 s | 2 096 s | 77.6 k |
| `runs/stab_ms20k_s2` | `--max-steps=20000` | 2 | 1 592 s | 2 075 s | 75.4 k |
| `runs/stab_dec01_s1` | `--reward-cfg=decision=0.01` | 1 | 1 445 s | 1 577 s | 83.1 k |
| `runs/stab_dec01_s2` | `--reward-cfg=decision=0.01` | 2 | 1 608 s | 1 768 s | 74.7 k |

Training wall clock is `wall_s` of the last row of `progress.csv`, the whole run is START to END in `runs/<name>.log`,
decisions per second is 1.2e8 divided by the training wall clock.  The slower runs overlapped with my probes and
evaluations; `stab_base_s1` had the PC to itself apart from the other agent's tests.  Peak GPU memory was not measured.
Disk: 1.4 GB under `runs/stab_*` (two baseline runs hold 19 snapshot checkpoints each, 556 MB each).  A tiny smoke run
(`runs/stab_smoke`, 256 envs, 2e5 decisions) confirmed that `train_macro` imports and trains with the simulator on
Windows; nothing outside my files failed.

## 2. Reproduction against DESIGN.md 7.5

| | DESIGN.md 7.5 (RTX 4070 SUPER) | this PC, seed 1 (`stab_base_s1`) | this PC, seed 2 (`stab_base_s2`) |
|---|---|---|---|
| first 1 % of training games launch | seed 1: 91 M, seed 2: 57 M | never (training window peak 0.4 % at 41.7 M) | 83.1 M |
| training window peak | seed 1: 95 % at 117 M, seed 2: 52 % at 68 M | 0.4 % | 16.0 % at 91.2 M |
| window at 120 M | seed 1 about 88 %, seed 2 under 1 % | 0.0 % | 8.2 % |
| final evaluation, 256 games, 5 000 decisions | seed 1: 244 (95.3 %), seed 2: 0 | 0 of 256 (4.57 game hours, 5 000 decisions) | 3 of 256 = 1.2 % (7.33 h) |
| `ckpt_best.pt` evaluated the same way | the seed-2 runs (default and research switching), saved at 79 M and 85 M: 55.9 % and 51.6 % | saved at 65.5 M: 0 of 256 (`eval_best.json`) | saved at 118.0 M: 4 of 256 = 1.6 % |

Sources: DESIGN.md 7.5 and 7.1; `runs/stab_base_s*/progress.csv`, `runs/stab_base_s*.log`,
`runs/stab_base_s*/eval_best.json`, tables in `runs/stab_tools/table_stab_base_s*.txt`.

So seed 1 here does not give the numbers of `sim_slots_v1`, and seed 2 shows the described pattern in outline (the first
launches in the training games at 83 M, a peak, then fewer) with other numbers.  Read this as a different draw, not as this PC
being worse.  Commits: the runs were made while HEAD moved from 0ddae06 to 7718636, and `git diff --stat 0ddae06 7718636` touches
only `factorio_rl/instance.py`, `factorio_rl/paths.py`, `tests/test_instance.py`, `README.md`, `CLAUDE.md` and two docs, so the
training path (agent, simulator, spec, `train_macro.py`) was identical for all six runs; the main tree has since moved to
11341e0, after the runs.  What differs from the repo's machine: the operating system (Linux there), the GPU (RTX 4070 SUPER
against RTX 4080) and very likely the torch and CUDA build (`pyproject.toml` does not pin torch).  Inferred and not tested:
action sampling uses `torch.rand` on a CUDA generator, whose kernel launch grid depends on the GPU, so the same seed should give
different samples from the first rollout.  The repo says a run repeats exactly on its machine; that is compatible with this.
Determinism evidence that exists on this PC: the `ckpt_best.pt` of `stab_dec01_s2` is its final checkpoint, and its two
evaluations in separate processes (the final evaluation inside the run and `--eval-only` afterwards) are identical (return 287.4,
7.903 h, 240 of 256); the reviewer's re-evaluation of the final checkpoint of baseline seed 2 reproduced the record exactly
(return 151.9, 7.328 h, 3 of 256).  Training repeatability on this PC is unverified: a launch of seed 1 that I stopped after
9 updates matched `stab_base_s1` in value loss, entropy and reward in all 9 rows, but its files were deleted and are not
preserved.  What is measured: the recipe has a spread of outcomes between seeds and machines far larger than the 95 % of 7.1.

## 3. Diagnosis

Everything here is for the default MDP with the README recipe; "window" is the logger's mean over the last 512 complete
training episodes (`stat_window`), so it needs `docs/PPO.md` 3.6 in mind: a complete episode takes up to 5 000 decisions,
about 78 updates or 20 M decisions, so the window describes policies up to that much older than the row's step.

### 3.1 What the training logs show

Rows of `runs/stab_tools/table_stab_base_s2.txt` and `table_stab_base_s1.txt` (made by `analyze.py` from `progress.csv`,
every 25th update; `s/dec` is game seconds per decision of the window's episodes; WAIT is WAIT and WAIT_LONG together; the
shares are of the decisions of that update; `limit` (the last column) is 1 - launch - stall, the share of window episodes cut by the decision limit or by the 12-hour game-time limit (at 19 - 40 M the window episodes average 11 - 12 game hours, so there it is mostly the time limit), `stall`
by the stall rule; the rest launched).

| seed | M decisions | window launch | decisions per game | game h per game | s/dec | WAIT | MINE | CRAFT | BUILD | entropy | ent. coef | lr | value loss | expl. var | KL | clip | stall | decision or time limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 6.6 | 0.000 | 670 | 1.83 | 9.82 | .134 | .074 | .238 | .547 | 3.37 | .0100 | 2.9e-4 | 1.8e-3 | .961 | .011 | .158 | 1.00 | .00 |
| 2 | 52.4 | 0.000 | 4618 | 9.87 | 7.69 | .079 | .137 | .407 | .366 | 2.43 | .0070 | 1.8e-4 | 7.6e-4 | 1.000 | .011 | .134 | .21 | .79 |
| 2 | 65.5 | 0.006 | 4468 | 8.63 | 6.95 | .057 | .161 | .470 | .304 | 2.50 | .0060 | 1.5e-4 | 5.5e-4 | 1.000 | .010 | .149 | .35 | .64 |
| 2 | 78.6 | 0.000 | 4877 | 8.43 | 6.22 | .066 | .175 | .450 | .302 | 2.38 | .0050 | 1.2e-4 | 4.8e-4 | .999 | .010 | .134 | .17 | .83 |
| 2 | 85.2 | 0.062 | 4936 | 8.11 | 5.92 | .037 | .220 | .443 | .292 | 2.38 | .0040 | 1.1e-4 | 1.2e-3 | .998 | .011 | .127 | .06 | .88 |
| 2 | 91.8 | 0.143 | 4921 | 7.60 | 5.56 | .037 | .243 | .438 | .272 | 2.43 | .0040 | 9.4e-5 | 1.1e-3 | .997 | .010 | .115 | .05 | .81 |
| 2 | 111.4 | 0.107 | 4929 | 7.41 | 5.41 | .035 | .297 | .448 | .212 | 2.12 | .0030 | 5.0e-5 | 1.8e-3 | .997 | .007 | .061 | .06 | .83 |
| 2 | 120.1 | 0.082 | 4959 | 7.96 | 5.78 | .024 | .336 | .440 | .193 | 1.99 | .0020 | 3.0e-5 | 1.3e-3 | .998 | .006 | .041 | .04 | .88 |
| 1 | 6.6 | 0.000 | 624 | 1.81 | 10.45 | .129 | .086 | .292 | .485 | 3.37 | .0100 | 2.9e-4 | 1.9e-3 | .962 | .010 | .161 | 1.00 | .00 |
| 1 | 39.3 | 0.002 | 3541 | 11.02 | 11.21 | .148 | .111 | .389 | .342 | 2.63 | .0070 | 2.1e-4 | 2.1e-3 | .998 | .014 | .165 | .31 | .68 |
| 1 | 65.5 | 0.000 | 4908 | 8.03 | 5.89 | .060 | .102 | .467 | .360 | 2.22 | .0060 | 1.5e-4 | 2.3e-4 | 1.000 | .011 | .146 | .08 | .92 |
| 1 | 91.8 | 0.000 | 4963 | 6.05 | 4.39 | .039 | .180 | .435 | .337 | 2.06 | .0040 | 9.4e-5 | 1.4e-4 | 1.000 | .010 | .117 | .07 | .93 |
| 1 | 104.9 | 0.000 | 5000 | 5.48 | 3.95 | .018 | .225 | .422 | .327 | 1.68 | .0030 | 6.5e-5 | 1.2e-4 | 1.000 | .007 | .088 | .00 | 1.00 |
| 1 | 120.1 | 0.000 | 5000 | 5.35 | 3.85 | .014 | .263 | .415 | .301 | 1.46 | .0020 | 3.0e-5 | 9.5e-5 | 1.000 | .005 | .049 | .00 | 1.00 |

Durations from `env.action_seconds` (measured): WAIT 10 s, WAIT_LONG 60 s, MINE 10 s, CRAFT 0.5 s, BUILD 2 s, RESEARCH 0.5 s,
LAUNCH 1 s.  What this supports:

* The decision limit (with some 12-hour cuts early on) ends most of the training games.  Over every row of `progress.csv`
  (not only the sampled rows of the table), from 52 M on the decision or time limit ends 55.9 - 89.3 % of the window episodes of
  seed 2 (0.559 at 59.0 M, 0.893 at 99.9 M) and from 65 M on 61.7 - 100 % of those of seed 1 (0.617 at 72.9 M, 1.000 from
  102.0 M).  At 120 M the window of seed 1 has no launch and no stall; that of seed 2 has 8.2 % launches, 4.3 % stall and 87.5 %
  limit (the probe at 120.1 M, section 3.2: 96 % end on the 5 000 decisions, none on game time).
* The policy decides more often in game time: seconds per decision (s/dec, game seconds over decisions of the window's
  episodes) go from 10.44 and 9.82 to 3.85 and 5.78 (seeds 1 and 2), so 5 000 decisions cover 5.4 and 8.0 game hours instead of
  9 - 11.  Exact decomposition: s/dec is the sum over actions of share times duration (FactorySim advances the nominal durations
  above; the logged WAIT share lumps WAIT and WAIT_LONG).  The s/dec of a row is a window ratio and the action shares are of the
  update at that step, so they are not the same moment:

  | seed | step | s/dec (window) | non-WAIT actions, s | WAIT share | s/dec left for WAIT, s | implied mean WAIT duration, s |
  |---|---|---|---|---|---|---|
  | 1 | 6.6 M | 10.44 | 1.98 | .129 | 8.46 | 65 |
  | 1 | 120.1 M | 3.85 | 3.45 | .014 | 0.40 | 30 |
  | 2 | 6.6 M | 9.82 | 1.96 | .134 | 7.86 | 59 |
  | 2 | 120.1 M | 5.78 | 3.97 | .024 | 1.81 | 74 |

  At 6.6 M WAIT carries 7.9 - 8.5 of the 9.8 - 10.4 s and is almost all WAIT_LONG (an implied mean of 59 - 65 s is at the 60 s
  ceiling; the 65 and the 74 above it are the mismatch between window and update).  At 120 M the other actions carry 3.5 - 4.0 s,
  mostly MINE (10 s times 26 - 34 % of the decisions).  So the fall in seconds per decision is the loss of WAIT_LONG, and MINE,
  a 10 s action that grows from 7 - 9 % to 26 - 34 % of the decisions, only takes part of it back.  Hand crafts are 22 - 35 % of
  the decisions up to 8 M (27 % at update 1) and 35 - 52 % (seed 1) and 41 - 47 % (seed 2) from 45 M, not the 82 - 85 % that 7.5
  quotes after the continuation to 200 M; I stopped at 120 M, so that figure was not tested.  (Inferred, not tested: with
  58 - 77 valid actions on average, `policy/valid_actions` in the table files, two WAIT actions are 2.6 - 3.4 % of a uniform
  policy; the late WAIT shares sit at or below that, which looks like nothing keeping WAIT up, not like an active push away from
  it.)
* Within every probed snapshot of seed 2 the games that launch decide less often than the games that hit the limit (s/dec 6.06 against 5.70 at 78.6 M, 5.50 against 4.77 at 91.8 M, 5.60 against 4.50 at 98.3 M, 5.75 against 5.34 at 111.4 M, 5.83 against 5.22 at 120.1 M, section 3.2), and they use 4 750 - 4 830 of the 5 000 decisions, so they finish within 3 - 5 % of the limit.
* The optimiser looks healthy by its own indicators, taken over every row of `progress.csv`.  The update was stopped by the KL
  rule in 1 of 458 updates in each baseline (4, 6, 4 and 8 in ms20k seeds 1, 2 and dec01 seeds 1, 2).  KL is 0.004 - 0.054 over
  all rows of the baselines and 0.004 - 0.017 from 46 M; in the remedy runs it reaches 0.10 (ms20k seed 2) and 0.11 (dec01 seed 2)
  early and is 0.005 - 0.031 from 46 M.  The clip fraction is 0.04 - 0.19 in the baselines (0.04 - 0.23 over all six runs).  From
  46 M explained variance is at least 0.995 in the baselines and at least 0.989 over all six runs, and value loss is up to
  2.45e-3 in the baselines and up to 1.05e-2 in the remedy runs.  So there is no sign of a blow-up at the point where launches
  disappear.  The entropy coefficient and learning rate fall linearly the whole time (0.01 to 0.002, 3e-4 to 3e-5); the drop in
  launches coincides with the later half of those schedules, but a schedule effect was not tested separately.

### 3.2 The logged launch rate is not the policy's launch rate

A snapshot of `ckpt_latest.pt` was copied every 25 updates (6.55 M decisions) into `runs/stab_base_s*/snap/`.  Each was
played by `runs/stab_tools/probe.py`: 1 024 fresh games, first episode of every env, the training settings (stall rule 45
minutes, 5 000 decisions), sampled actions (`probe_s*_*.txt`).

| seed | snapshot | launch | stall rule | decision limit | s/dec (limit games) | V(cut-off state), limit games | window launch at that step |
|---|---|---|---|---|---|---|---|
| 2 | 52.4 M | 0.0 % | 33.7 % | 66.3 % | 6.36 | 6.5 | 0.0 % |
| 2 | 65.5 M | 0.1 % (1) | 20.7 % | 79.2 % | 5.95 | 11.7 | 0.6 % |
| 2 | 78.6 M | 6.3 % (65) | 8.0 % | 85.6 % | 5.70 | 21.4 | 0.0 % |
| 2 | 91.8 M | 1.6 % (16) | 3.4 % | 95.0 % | 4.77 | 34.3 | 14.3 % |
| 2 | 98.3 M | 1.9 % (19) | 2.7 % | 95.4 % | 4.50 | 43.4 | 10.2 % |
| 2 | 111.4 M | 1.9 % (19) | 2.6 % | 95.5 % | 5.34 | 59.8 | 10.7 % |
| 2 | 120.1 M | 0.2 % (2) | 3.6 % | 96.2 % | 5.22 | 56.4 | 8.2 % |
| 1 | 39.3 M | 0.1 % (1) | 36.5 % | 62.9 % (0.5 % time limit) | 7.31 | 6.7 | 0.2 % |
| 1 | 85.2 M | 0.0 % | 3.1 % | 96.9 % | 4.28 | 22.9 | 0.0 % |
| 1 | 104.9 M | 0.0 % | 0.6 % | 99.4 % | 3.83 | 38.1 | 0.0 % |
| 1 | 120.1 M | 0.0 % | 0.0 % | 100 % | 3.31 | 42.5 | 0.0 % |

(`probe_s2_52M` ... `probe_s1_105M`, `probe_s1_final`; V is the critic's value in raw reward units, `Policy.value`, of the
observation after the 5 000th decision.)  Seed 2's launches in fresh games peak between 66 M (0.1 %) and 92 M (1.6 %), at 6.3 %
at 78.6 M, while the window shows 0.0 % at 78.6 M and 14.3 % at 91.8 M: the window follows the policy about 10 - 15 M
decisions late.  The snapshots at 85 M and 105 M of seed 2 were not probed, so the true peak may be higher than 6.3 %; the
window's 16.0 % maximum at 91.2 M is not reproduced by any probe (the snapshot of 91.8 M gives 1.6 %), and at the end the
window says 8.2 % while the probe and the final evaluation say 0.2 % and 1.2 %.  I did not find why the window is that much higher than the fresh-game rate at the end (unexplained; candidates: the lag, and episodes played by a mix of older policies).  I excluded one candidate: a policy replaying the same envs does not do better
in its second and third episodes (`probe3_s2_79M.txt`, snapshot of 78.6 M, 1 024 envs, 16 000 decisions: launch 5.7 %,
5.0 % and 5.9 % in the first, second and third episode of an env), so a reset that leaves something behind is not the
explanation.  The claim in DESIGN.md 7.5 of "52 % of the training games at 68 M" is a window statistic like these and should
be read with this lag in mind.

### 3.3 Does the critic invent value at the cut-off?

This is the mechanism DESIGN.md 7.5 and docs/PPO.md 11 (item 7) suspect: a limit the policy reaches at will, an episode cut
with `V(final_obs)`.  Two measurements.

* V at the cut-off state rises steadily in the table above (seed 2: 6.5, 11.7, 21.4, 34.3, 43.4, 59.8, 56.4; seed 1: 6.7, 22.9,
  38.1, 42.5) while the return the episodes have collected by then stays at 116 - 163.  Part of that is arithmetic and not an
  error: the cut falls earlier in game time (seed 2: 8.8 hours at 52 M, 7.25 at 120 M), and a launch that is 2 hours nearer is
  discounted less (0.999 per 10 s: a factor 2 for 2 hours).
* To see whether it is also optimism, `probe2.py` plays 256 games of the 120 M snapshot of seed 2 without stall rule to the
  12-hour or 20 000-decision limit and compares V after the 5 000th decision with the discounted return the policy then
  actually collects (a lower bound, since the games are cut at 20 000 decisions).  253 games were still running at decision
  5 000.  Mean V = 55.1, mean realised discounted return after the cut = 43.3 (49.4 % of these games launch after it),
  difference 11.8, correlation 0.76 (`probe2_s2_120M.txt`).  The same probe on the snapshot of 78.6 M (the best fresh-game launch rate, 6.3 % at 5 000 decisions): 241 games still running at
  decision 5 000, mean V = 21.8, mean realised discounted return = 47.9 (52.7 % of them launch after the cut), difference -26.1,
  correlation 0.71 (`probe2_s2_79M.txt`).  So at the peak snapshot the critic is pessimistic at the cut, at 120 M it is
  optimistic by about a fifth, and in both the continuation has a launch probability of 49 - 53 %.  The cut value drifted up
  across the run from below the realised value to above it; it did not run away from it.  The limit alone costs the 78.6 M policy
  about 50 points of launch rate (6.3 % at 5 000 decisions, a further 52.7 % of the games that were still running when it
  could go on).

What this does and does not settle.  The trainer bootstraps a cut on decisions from `V(final_obs)`, as for a time limit.  With
bootstrapping on, a limit that is not part of the task is handled correctly: the value of a state should not depend on how many
decisions are left, so no decision counter is needed, and probe2 (V within -26 on 22 and +12 on 55 of the realised continuation)
says the critic does estimate what follows the cut.  The trainer is then in effect optimising the task without a decision limit,
and in that task decisions cost nothing in game time: replacing a WAIT by any useful action is free, and the policy does it.
That explains the WAIT erosion more simply than a hidden clock, and it is what docs/PPO.md 11 item 7 concludes for the defence
line: "a cost of 0.003 per decision is far below the noise of the advantage estimates, and the entropy bonus pulls towards the
uniform policy, in which nearly every valid action is a half-second craft or a two-second build", and "The decision rate wants a
structural answer (hand crafts that take longer, or queue a batch), not a price."  The same item reports `v9` (no bootstrap at
any limit, `--no-bootstrap-truncation`): "the run followed `v8` to the percent", with hand crafts going "from 57 % to 80 % of all
decisions within 25 M steps", so that drift did not need the bootstrap either.  A first version of these notes argued that the
decision limit is a hidden clock that the observation does not show.  The observation has no decision count, but `glob[0]` is
`raw.t / max_seconds` with `max_seconds` = `EnvConfig.obs_time_scale` = 36 000 s (game time over 10 hours, not a fraction of the
12-hour limit), and that a state aliasing at the cut drives the drift is not shown; I withdraw it as an explanation.  A visible
clock would matter only if the cut were terminal.

### 3.4 What the policy can still do with a bigger budget

`probe.py` with 20 000 decisions allowed, stall rule on, 512 games, snapshot of 120 M:

| seed | launch | stall rule | 12-hour limit | decisions per launching game | game hours per launching game | s/dec (all games) |
|---|---|---|---|---|---|---|
| 2 | 231 (45.1 %) | 132 (25.8 %) | 149 (29.1 %) | 6 547 | 9.84 | 5.45 (launch), 5.20 (stall), 4.25 (time limit) |
| 1 | 43 (8.4 %) | 284 (55.5 %) | 95 (18.6 %), 90 (17.6 %) at the 20 000 decisions | 16 144 | 10.25 | 2.30 (launch), 2.69 (stall) |

(`probe20k_s2_120M.txt`, `probe20k_s1_120M.txt`; stall rule on, which the evaluations of the remedies do not have.)  The
coordinator's reviewer ran the matched evaluation (20 000 decisions, no stall rule, the trainer's evaluation seed, 256 games,
policies at 120 M).  I have not seen those runs and quote the figures as passed on to me: baseline seed 1 launches 24 of 256
(9.4 %), the launching games use 15 547 decisions and 10.2 game hours, and of the others 152 end at 20 000 decisions and 80 at the
12-hour limit; baseline seed 2 launches 125 of 256 (48.8 %), the launching games take 9.8 game hours, and all 131 others end at
the 12-hour limit.  So the seed-2 policy has not lost the end game, and the seed-1 policy is too slow, not unable: its WAIT is at
0.0 - 0.01 of its decisions, it decides every 2 - 2.7 game seconds, and in my probe 55 % of its games are cut by the stall rule
(45 game minutes without progress), which the matched evaluation does not apply.  The two seeds are in different places, seed 2
early in a drift and seed 1 further into it; both move in the same direction.

### 3.5 What the evidence supports, and what it does not

Supported by numbers above: the decision limit is what ends the games; game time per decision falls through the run, mostly by
losing WAIT; launches become impossible at the limit once a game needs more than the decisions that fit in 7 - 9 game hours;
the policy can still launch when the limit is lifted (seed 2, 48.8 % in the reviewer's matched evaluation); the optimiser indicators show no instability; the
launch rate in `progress.csv` lags (at 78.6 M the window shows 0.0 % where fresh games give 6.3 %); a reset leak is not the cause.  Not supported: a critic that runs away at
the cut (-26 on 22 at 78.6 M, +12 on 55 at 120 M).  Not tested (the runs stopped at 120 M): the 82 - 85 % hand-craft share of 7.5.  Not established: why WAIT erodes
(entropy bonus toward uniform, no advantage signal for waiting, a limit on decisions that costs nothing in game time are all consistent with the
numbers, none was isolated), and whether the seed-to-seed difference is anything but chance.

## 4. Remedies that need no code change

Two recipes were tried, each on seeds 1 and 2, with the same command as the baseline plus one flag.  Evaluation is the
trainer's final evaluation (256 fresh games, sampled actions, no stall rule, at the decision limit of that run, so the
`--max-steps=20000` runs were evaluated at 20 000 decisions and the others at 5 000), and `ckpt_best.pt` evaluated afterwards
with `--resume runs/NAME/ckpt_best.pt --eval-only --eval-episodes 256 --eval-mode stochastic` (`eval_best.json` in each run
directory; `ckpt_best.pt` is the checkpoint with the best mean return of the window, so it inherits the window's lag).

| recipe | seed | launches of 256 at the end | game hours per game | decisions per game | peak of the training window (at) | window at the end | `ckpt_best.pt` (saved at): launches of 256, hours, decisions |
|---|---|---|---|---|---|---|---|
| baseline | 1 | 0 (0.0 %) | 4.57 | 5 000 | 0.4 % (41.7 M) | 0.0 % | 65.5 M: 0 (0.0 %), 7.02, 5 000 |
| baseline | 2 | 3 (1.2 %) | 7.33 | 4 999 | 16.0 % (91.2 M) | 8.2 % | 118.0 M: 4 (1.6 %), 7.74, 4 994 |
| `--max-steps=20000` | 1 | 212 (82.8 %) | 8.97 | 6 322 | 76.8 % (114.3 M) | 70.1 % | 111.4 M: 218 (85.2 %), 8.40, 6 007 |
| `--max-steps=20000` | 2 | 134 (52.3 %) | 10.77 | 8 811 | 83.4 % (117.2 M) | 80.7 % | 118.0 M: 154 (60.2 %), 10.38, 8 135 |
| `--reward-cfg=decision=0.01` | 1 | 1 (0.4 %) | 6.87 | 4 998 | 83.4 % (98.8 M) | 20.5 % | 98.3 M: 198 (77.3 %), 9.72, 2 921 |
| `--reward-cfg=decision=0.01` | 2 | 240 (93.8 %) | 7.90 | 2 909 | 85.4 % (119.3 M) | 84.2 % | 120.1 M (the last): 240 (93.8 %) |

Sources: `runs/stab_*/eval_log.json`, `eval_best.json`, `progress.csv` and `runs/stab_tools/table_stab_*.txt`.  Hours and
decisions are means over the 256 games, launched or not.  Counts are rates times 256, rounded.

What each did:

* **`--max-steps=20000`** (the decision limit out of reach: with 4 - 5 s per decision 12 game hours are 8 600 - 10 800
  decisions, so the game-time limit binds first).  It helps both seeds a lot (0 and 1.2 % to 82.8 and 52.3 %), and the
  launching games need 6 300 - 8 800 decisions on average, more than the old limit; so the old limit was removing launches the
  policies would have made.  It does not stop the drift: seconds per decision are 4.2 - 5.4 and WAIT is 2.7 - 7.6 % of the
  decisions in these runs (`table_stab_ms20k_s*.txt`), the same range as the baselines; it gives the policy room, not a
  different behaviour.  Cost: the 256-game evaluation took 475 - 541 s instead of 88 - 145 s, and a game that never
  launches runs to 12 hours or 20 000 decisions.  The window launch rate of these runs is higher than the evaluation (81 % at 120 M against 52.3 % evaluated, seed 2).  I first put that down to the window holding mostly short episodes and withdraw it: a window of completed episodes has no count bias towards short ones in steady state.  The gap is unexplained; the candidates are the lag and episodes played by a mix of older policies.
* **`--reward-cfg=decision=0.01`** (0.003 and 0.03 are the values of the defence runs in docs/PPO.md 11; 0.01 is between them
  and was not tuned).  Seconds per decision first rise to 13 - 22 and WAIT to 27 - 30 % of the decisions; the games are
  2 000 - 2 300 decisions long, far from the limit.  Seed 2 launches in 93.8 % of the evaluation games, 7.9 hours and 2 909
  decisions per game (`runs/stab_dec01_s2`; the repo's `sim_slots_v1`: 95.3 %, 7.1 h, 2 991).  Seed 1 reaches a window peak of
  83 % at 98.8 M and a `ckpt_best.pt` that launches in 77.3 %, and then loses it within the last 20 M decisions: seconds per
  decision fall from 13.3 to 7.2, WAIT from 18 % to 5 %, decisions per game rise from 2 486 to 4 028, 45 % of the window's
  games end on the stall rule and the evaluation of the last checkpoint has only 43.6 technologies on average
  (`table_stab_dec01_s1.txt`).  So the cost buys headroom (seed 2 shows the same drift: seconds per decision 17.2 at 78.6 M,
  10.8 at 120 M, decisions per game 2 032 to 2 684) but does not remove it, and in seed 1 it came back before the schedule
  ended.  That ending is a different failure from the baseline's (techs are lost and games stall); cause not examined.
* **Early stopping on the best checkpoint** (the checkpoint the trainer already keeps).  It rescues `decision=0.01` seed 1
  (0.4 % to 77.3 %) and adds 2.4 and 7.9 points to the `--max-steps=20000` runs, and it does nothing for the baselines (seed 1:
  the best is at 65.5 M and does not launch; seed 2: the best is nearly the last).  It worked in dec01 seed 1 because the
  window's best return came at 98 M; with a lag of 10 - 20 M decisions it is a lucky tool, not a guarantee (section 3.2).

History: both remedies were already tried in the defence line, and the drift came back (docs/PPO.md 11).  `v3` (20 000 decisions
plus a cost of 0.003 per decision) had "first launches after 178 M more steps; 51 % at the checkpoint of 609 M ... then down to
1 %".  `v8` (no stall rule) went "66 % -> 0 % within 95 M steps: every episode ends on the 20 000 decisions after 6 game hours".
`v10` (cost 0.03) went to "0 % within 35 M steps: episodes end on the stall rule after 3 - 4.5 game hours".  Two seeds stopped at
120 M show no stability: the good cells are points on a schedule that was still running, and dec01 seed 1 shows the drift
returning within the last 20 M decisions.

Not tried, with the reason: the stall rule (0 - 7 % of the late window episodes end on it in the baselines, so it is not the
binding limit), `--no-bootstrap-truncation` and `--stall-is-terminal` (docs/PPO.md 11 `v6`, `v9`: no effect; section 3.3: the
critic is not far off at the cut), learning-rate or entropy schedules (the diagnosis does not point to them, and every extra
recipe costs two 25-minute runs), seed 3 (the brief asks to report once the baseline and two remedies are in).  The
combination of `--max-steps=20000` with the decision cost was not run either and is the obvious next test.

## 5. What this does and does not show

* Two seeds per recipe, one run each, 256 games per launch rate: a point result.  One standard deviation of a launch rate from
  256 games is about 3 points at 50 % and 0.6 points near 1 %, which is much smaller than the seed-to-seed spread in every row
  (0 and 1.2 %, 82.8 and 52.3 %, 0.4 and 93.8 %).  Three of the four remedy cells are above 50 % at the end and the fourth has a
  checkpoint at 77.3 %; neither baseline is above 2 %.  That suggests both remedies help.  It is not a rate.
* A different machine gives a different draw (section 2: other OS and GPU, very likely another torch build): seed 1 launches in 95.3 % in the repo and 0 % here.
  At n = 2 a remedy cannot be told from luck with confidence, and DESIGN.md 7.5 is likewise a statement about one machine.
* The decision limit explains why launches disappear in these runs (section 3.4: seed 2 launches in 48.8 % of 256 games when it may decide 20 000 times, reviewer's run; 45 % in my probe with the stall rule).  It does not explain why the policy decides faster and faster (section 3.1); that is open.  The runs stopped at
  120 M, so nothing here says what happens at 200 M, where DESIGN.md 7.5 reports 82 - 85 % hand crafts.
* The evaluation limits differ between my recipes (20 000 decisions for `--max-steps=20000`, 5 000 otherwise), so those launch
  rates are not on one scale.  On matched evaluations (20 000 decisions, no stall rule, the reviewer's runs, section 3.4) the
  baselines launch 9.4 % (seed 1) and 48.8 % (seed 2), against 82.8 % and 52.3 % for the `--max-steps=20000` runs.  On seed 1
  that is a training effect.  On seed 2, 48.8 % against 52.3 % is within noise (about 4 points), so there the whole effect is the
  larger allowance at evaluation.
* All of it is the simulator under virtual logistics.  Nothing was run in the real game.

## 6. Proposals for phase 2, ranked

The code changes are opt-in and none changes a default.  The shared check that the default recipe still repeats exactly: run
`--backend sim --num-envs 256 --total-steps 2e6 --seed 1` before and after on this machine and compare every column of
`progress.csv` for all updates, with `tests/test_ppo.py` unchanged.

1. **Choose the checkpoint by evaluation of fresh games, with optional rollback.**  Evidence: dec01 seed 1 ends at 0.4 % and
   its best window checkpoint launches in 77.3 %; the window lags by 10 - 20 M decisions (seed 2 baseline: window 0.0 % where
   fresh games give 6.3 %, window 14.3 % where they give 1.6 %); `--eval-interval` exists but only logs.  The selection itself
   needs no code: save snapshots (my `snap.ps1` copies `ckpt_latest.pt` every 25 updates) and evaluate them offline, as the probe
   scripts do.  Code is only needed for rollback (opt-in `--rollback-after K`: `train_macro.py` callback, `ppo.py` reload of the
   best weights and optimiser, `tests/test_ppo.py` with a toy env whose reward collapses after a point, `docs/PPO.md`; the
   evaluation must use its own env and generator, verified with the repeat check).  Cost: 256 games took 88 - 181 s here.
2. **Log what the trainer cannot show now (opt-in `--log-episode-ends`).**  Per update: episodes ended by launch, stall, decision
   limit and time limit, mean `V(final_obs)` of the truncated ones, the mean age of the window's episodes, and the launch share
   of the episodes that ended in this update alone.  Evidence: I needed four probe scripts to get section 3's numbers, and the
   logged window rate lags.  Files: `ppo.py`, `tests/test_ppo.py`, `docs/PPO.md` section 5; new columns only with the flag,
   because a resumed run with other columns starts a new table.
3. **Train with a game-time limit only (no code).**  `--max-steps` set out of reach, a game-hour limit at the deployment cap.
   Evidence: section 4 (`--max-steps=20000` helped seed 1 clearly) and section 3.3 (the trainer already optimises the task
   without a decision limit, so remove the limit rather than keep a reachable one).  `max_steps` is an `EnvConfig` setting and
   not in the spec fingerprint: all six runs kept `55897a13be6c`.  It removes the decision limit that the policy can reach at
   will; it does not remove the drift (seconds per decision were still 4.2 - 5.4 in the ms20k runs), so the drift can still
   arrive at the game-time limit.
4. **One common evaluation limit for every recipe, matching deployment.**  Evidence: section 5 (the rows are on different
   limits and the baseline at 20 000 decisions launches 48.8 % on seed 2).  The owner's cap is now 20 game hours; DESIGN 7.2
   used 9 000 decisions and 14 game hours; 5 000 decisions is stricter than any real-game cap.  Report launches against game
   hours, not only a rate.  An offline script (`scripts/`), no trainer change.
5. **The structural fixes that docs/PPO.md 11 item 7 already recommends**: hand crafts that take longer or that queue a batch,
   or a minimum game time per decision.  Both are MDP variants (own `MacroSpec` fingerprint, default unchanged) and need the
   owner's approval.  Evidence: here WAIT_LONG is what disappears, and in the defence line a price did not hold it.
6. **Entropy handling.**  The masked entropy bonus pulls towards the uniform policy over the valid actions, about half of which
   are crafts and builds (section 3.1: two WAIT actions are 2.6 - 3.4 % of a uniform policy).  Candidates: an entropy bonus per
   action type, or a lower final coefficient.  Not tested; the diagnosis only says it is consistent with the numbers.
7. **Decision cost with a schedule** (opt-in `RewardConfig` field).  Evidence: 0.01 per decision gave 93.8 % on seed 2 and a
   77.3 % best checkpoint on seed 1, and the drift came back in seed 1 in the last 20 M decisions; the same prior history as
   section 4.  Only if the flag-only combination below still drifts.
8. **A seed population with selection** (a script).  The best of two seeds would have given 1.2 %, 82.8 % and 93.8 % for the
   three recipes; about 25 minutes a member on this PC.  Worth it only if the items above leave a spread.
9. **A visible decision clock (opt-in `MacroSpec` variant)** is demoted: section 3.3 withdraws the hidden-clock explanation.  If it
   is pursued it must pair the clock with a terminal cut, and the cheaper way to remove the hidden clock is item 3, which
   needs no variant.
10. **Not recommended on this evidence: KL-based early stopping of the epochs, value clipping, a separate critic learning rate.**
   The update was stopped by the existing KL rule in 1 of 458 updates in each baseline (4 - 8 in the remedy runs), KL is
   0.004 - 0.017 from 46 M in the baselines (up to 0.031 in the remedy runs, 0.10 - 0.11 early in two of them), explained
   variance from 46 M is at least 0.995 in the baselines and 0.989 over all runs, and value loss is up to 2.45e-3 (baselines)
   and 1.05e-2 (remedy runs); section 3.1.  Nothing in the logs points to the optimiser or the critic as the failing part.

**Recommended next experiment** (flags and offline scripts only): four seeds with `--max-steps` out of reach and
`--reward-cfg decision=0.01`, snapshots evaluated offline every 6.5 M decisions, every recipe including the baselines
evaluated under one common deployment limit, launches reported against game hours.  Two cheap checks first: a short run
(`--num-envs 256 --total-steps 2e6 --seed 1`) made twice on this PC, to test training repeatability, and a comparison of
update 1 of the repo owner's `sim_slots_v1` `progress.csv` with `stab_base_s1` if he can send it (it separates a machine
difference from the first rollout from a difference that grows later).

## 7. Not verified, and what was left behind

* The torch version and the GPU were taken from the brief, not queried again; the decisions per second are not a clean GPU
  measurement (shared PC, my probes ran alongside five of the six runs).
* No whole run was repeated in phase 1 (phase 1b section 8.2 repeated one short run, and it matched bit for bit), so training repeatability at 4096 environments on this PC is unverified; the 9-update duplicate is not preserved (section 2 lists the determinism evidence that exists).
* Test counts: I did not run the test suites (another agent was running them), so there are no before and after counts; no
  tracked file changed.
* `probe.py` evaluates the first episode of every env of a fresh simulator; `probe3_s2_79M.txt` shows that second and third
  episodes behave alike for one snapshot, not for all.
* Unexplained: the gap between the window and the fresh-game launch rate at the end of baseline seed 2 (8.2 % against 0.2 - 1.9 %),
  the collapse of dec01 seed 1 into stalls and lost technologies, and why WAIT erodes.
* Left on disk (gitignored): `runs/stab_*` about 1.4 GB (the two snapshot sets of 556 MB each can be deleted), scripts and
  outputs in `runs/stab_tools/`.  No training or probe process was left running at the time of writing.

## 8. Phase 1b: the combined recipe on four seeds, one common evaluation

**EXPLORATORY.**  Phase 1b of model track 1, flags only.  No tracked file other than this notes file was changed (`git status --short` lists only `docs/STABILITY_NOTES.md`), and all runs
were made at commit `40fef4010123c82a1a9b2ccd5ad645730624b9b1` (`git rev-parse HEAD`, also the first line of each `runs/stab2_*.log`).
Everything is the simulator (`--backend sim`) under virtual logistics, sampled actions, no `--logistics`; a launch is a launch in the
simulator, not an unassisted win.  Each cell is one run per seed, so every number is a point result of one run and 256 fresh games
(one standard deviation of a launch rate from 256 games is about 3 points at 50 %, 1.4 points at 95 % and 0.4 points near 1 %).
Measured numbers carry their source under `runs/` (gitignored); what is inferred is marked as inferred.  Wall-clock figures are noisy,
because another agent ran Factorio servers and CPU benchmarks on this PC during the runs, and I draw no conclusion from speed.

Summary.  (1) Training repeats exactly on this PC at 256 environments and 2e6 decisions (section 8.2).  (2) The combined recipe
(game-time limit only, 20 game hours, decision cost 0.01) did not give a stable result on four seeds: seeds 1 and 2 launch in 77.7 % and
97.7 % of 256 fresh games at 120 M decisions, and seeds 3 and 4 lost the ability to launch before 120 M (0.4 % and 0.0 %).  (3) The
drift is present in all four seeds: in the common evaluation the seconds per decision fall and the WAIT share falls with training in every
seed (section 8.6).  Seed 2 drifts least and still launches best at the end.  The collapse of seed 3 is not the drift alone: a reviewer's probe finds a stall at the production science step with an optimistic bootstrap at the stall cut (section 8.6); seed 4 is untested.  (4) The best checkpoint differs from the last in three of
four seeds (94.1 % against 77.7 %, 91.4 % against 0.4 %, 58.6 % against 0.0 %); in seed 2 the last is higher (97.7 % against 94.9 %, a
difference of 8 games, within noise).  (5) Under the same evaluation the phase 1 runs give the numbers of the summary table (section
8.5); the combined recipe is better than the baselines on seeds 1 and 2 and no difference in reliability to the decision-cost recipe
alone can be claimed from two seeds against four.  What this does and does not show is in section 8.7, including two places where it
changes what phase 1 suggested.

### 8.1 What was run

All commands were started from the repository root (the clone of this repository) with the helper scripts in `runs/stab_tools/` (gitignored:
`launch2.ps1`, `snap.ps1`, `queue2.ps1`, `eval2.py`, `summ2.py`, `summary3.py`, `trtab.py`, `compare_rep.py`).  The runs went one at a
time, with an `nvidia-smi` check (memory under 6 000 MiB and utilisation under 60 %) before each start.

| purpose | command (arguments after `python -m factorio_rl.train_macro`) | runs |
|---|---|---|
| A: repeatability | `--backend sim --num-envs 256 --total-steps 2e6 --stall-minutes 45 --seed 1 --no-tensorboard` | `stab2_rep_a`, `stab2_rep_b` |
| B: combined recipe | `--backend sim --num-envs 4096 --total-steps 1.2e8 --stall-minutes 45 --seed N --no-tensorboard --max-steps=10000000 --max-game-hours=20 --reward-cfg=decision=0.01` | `stab2_comb_s1` to `stab2_comb_s4` (N = 1 to 4) |

The limits set in B, read back from `runs/stab2_comb_s4/run.json` (the four runs have the same settings): `max_steps` 10 000 000, so
the decision limit is out of reach (20 game hours is at most 144 000 decisions of 0.5 s); `max_game_hours` 20.0 (the flag
`--max-game-hours` exists, default 12); `reward_cfg` `{"decision": 0.01}`; `stall_minutes` 45.  The stall rule is on in training
(an episode is ended when 45 game minutes pass without progress, and the trainer treats it as a truncation with a bootstrap, since
`stall_is_terminal` is false) and off in evaluation.  Everything else is the README recipe (4096 environments, 120 061 952 decisions,
rollout 64, 4 epochs, learning rate 3e-4 falling linearly to 10 %, entropy 0.01 falling to 0.002).  Memory at 4096 environments:
`nvidia-smi` showed about 4.2 GB in use during training (about 2.1 GB were in use with none of my runs active), so no limit had to be lowered.  Snapshots of
`ckpt_latest.pt` were copied every 25 updates (6.55 M decisions) into `runs/<run>/snap/` by `snap.ps1`; `ckpt_best.pt` is the trainer's
best window mean return.  Wall time of the four trainings: 1357, 1396, 1396 and 1387 s (`runs/stab2_comb_s*.log`, END lines; noisy).

### 8.2 A: repeatability

`stab2_rep_a` and `stab2_rep_b` (same commit, same arguments) were compared with `compare_rep.py`.  `progress.csv` has 123 updates and 55
columns; the cells that differ outside the timing columns: 0.  The checkpoints have 28 tensors; 0 differ (maximum absolute difference
0.0).  So the runs agree bit for bit.  The repeat at 4096 environments that the brief asked for in case of a difference was therefore not
made.  This is measured at 256 environments and 2e6 decisions, and it is an answer to section 7 of phase 1 ("no whole run was repeated") only for that size: runs at 4096
environments and 120 M decisions were not repeated, so the seed-to-seed spread below is seed spread and not a machine effect only on the
evidence of this small repeat.

### 8.3 C: the common evaluation

`runs/stab_tools/eval2.py` evaluates one checkpoint on 256 fresh games in a simulator built with the trainer's evaluation settings
(`build_env(..., evaluation=True)`), sampled actions, the evaluation seed run seed + 10 000 (as `train_macro.py` uses), a limit of 20 game hours, no stall
rule, and a limit of 20 000 decisions.  Each of the 256 environments contributes its first game.  The 9 000-decision view is read from the
same games: the first 9 000 decisions of a game do not depend on the limit, so a game is a launch at 9 000 when it launched within 9 000
decisions, and a game that is still running at decision 9 000 ends there.  The tables give, for each checkpoint, the share launched by 6, 8, 10, 12, 14, 16 and 20 game
hours, the median launch time of the games that launched, the mean decisions per game, seconds of game time per decision, the shares of
WAIT (WAIT and WAIT_LONG), MINE, CRAFT, BUILD and RESEARCH among decisions, and the share of games ended by launch, by the decision limit
and by the 20-hour game-time limit.  "Ended by decision limit" means a game that had not launched when it reached 20 000 (or 9 000)
decisions before 20 game hours.  The first version of my table script counted games that stopped at exactly 20 000 decisions as game-time
ends; that was corrected before any number below was taken from it.

Checkpoints evaluated: for each combined seed the snapshots at 52.4 M, 78.6 M and 104.9 M decisions, `ckpt_best.pt` and the final
`ckpt_latest.pt` (120.1 M); for the six phase 1 runs the final and the best (`stab_dec01_s2` has the same `global_step` 120 061 952 in
both files, so its best was not evaluated separately).  This is coarser than the brief: it asked for snapshots every 6.5 M from 40 M
and allowed every 13 M if the total passed about four GPU hours.  One evaluation took 4 to 10 minutes of wall clock here (the load of the other agent
dominated), the four trainings took about 93 minutes, and the whole of phase 1b ran from 03:53 to 09:05, about 5.2 hours, over the four-hour guide.  After the first evaluation (9 minutes) I
estimated more than seven hours at every 6.5 M and cut to every 26 M (three snapshots per seed) at once, so the coarser step is my choice and is
below the cut the brief allowed.  The snapshots that were not evaluated are still on disk (section 8.8); the 40 M to 52 M window, where
the launch rate rises, and the 105 M to 120 M window, where seeds 1 and 3 change, are therefore not resolved.

### 8.4 D: results per run, over training

Each combined run: the evaluation table at the 20 000-decision limit (20 game hours, no stall rule), the same checkpoints at the
9 000-decision limit, and the training window.  Source for all evaluation tables: `runs/stab2_eval/<run>__<tag>.json` (tag `s052`, `s079`, `s105` for the snapshots at 52.4, 78.6 and
104.9 M decisions, `best`, `final`); the collected tables are in `runs/stab2_tables.md`.  Source for the training windows: `runs/<run>/progress.csv`.
The training window is the trainer's own statistic over the last 512 episodes with the stall rule on, so it is not comparable with
the evaluation columns; "stalled" is the share of those episodes ended by the stall rule.

**stab2_comb_s1**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 227 (88.7 %) | 0.0 | 33.2 | 84.4 | 87.9 | 88.3 | 88.7 | 88.7 | 8.2 | 2163 | 16.27 | 24.9 | 9.4 | 30.7 | 33.0 | 2.0 | 88.7 / 0.0 / 11.3 |
| s079 | 78.6 | 237 (92.6 %) | 18.0 | 91.0 | 92.2 | 92.6 | 92.6 | 92.6 | 92.6 | 6.6 | 2123 | 12.97 | 19.2 | 14.4 | 30.5 | 33.9 | 2.0 | 92.6 / 0.0 / 7.4 |
| s105 | 104.9 | 231 (90.2 %) | 3.5 | 48.0 | 75.0 | 89.1 | 90.2 | 90.2 | 90.2 | 7.8 | 5325 | 6.24 | 6.0 | 28.8 | 43.4 | 20.9 | 0.8 | 90.2 / 0.4 / 9.4 |
| best | 85.2 | 241 (94.1 %) | 9.8 | 57.0 | 83.2 | 89.1 | 91.0 | 92.6 | 94.1 | 7.6 | 4539 | 6.92 | 8.7 | 18.4 | 41.1 | 30.8 | 0.9 | 94.1 / 0.0 / 5.9 |
| final | 120.1 | 199 (77.7 %) | 1.6 | 40.6 | 64.5 | 75.0 | 77.3 | 77.7 | 77.7 | 7.8 | 8231 | 4.65 | 3.1 | 23.7 | 53.4 | 19.3 | 0.5 | 77.7 / 4.7 / 17.6 |

stab2_comb_s1, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 227 (88.7 %) | 33.2 | 87.9 | 8.2 | 2163 | 16.27 | 24.9 | 88.7 / 0.0 / 11.3 |
| s079 | 78.6 | 237 (92.6 %) | 91.0 | 92.6 | 6.6 | 2123 | 12.97 | 19.2 | 92.6 / 0.0 / 7.4 |
| s105 | 104.9 | 223 (87.1 %) | 48.0 | 87.1 | 7.6 | 5223 | 6.18 | 5.9 | 87.1 / 6.6 / 6.2 |
| best | 85.2 | 232 (90.6 %) | 57.0 | 89.1 | 7.5 | 4454 | 6.92 | 8.7 | 90.6 / 4.7 / 4.7 |
| final | 120.1 | 180 (70.3 %) | 40.2 | 70.3 | 7.6 | 6912 | 4.49 | 2.6 | 70.3 / 26.2 / 3.5 |

Training window of `stab2_comb_s1` (`runs/stab2_comb_s1/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | 0.000 | 1.000 | 0.000 | 2270 | 5.99 | 9.5 | 0.097 | 0.979 | 0.0122 |
| 21.0 | 0.000 | 0.994 | 0.006 | 4505 | 15.06 | 12.0 | 0.293 | 0.997 | 0.0143 |
| 31.5 | 0.010 | 0.674 | 0.316 | 3701 | 16.02 | 15.6 | 0.214 | 0.992 | 0.0115 |
| 41.9 | 0.592 | 0.293 | 0.115 | 3015 | 14.97 | 17.9 | 0.194 | 0.985 | 0.0189 |
| 52.4 | 0.709 | 0.193 | 0.098 | 2421 | 9.87 | 14.7 | 0.246 | 0.995 | 0.0119 |
| 62.9 | 0.912 | 0.078 | 0.010 | 1855 | 7.68 | 14.9 | 0.215 | 0.994 | 0.0109 |
| 73.4 | 0.838 | 0.160 | 0.002 | 1872 | 7.10 | 13.7 | 0.178 | 0.996 | 0.0097 |
| 83.9 | 0.912 | 0.088 | 0.000 | 1983 | 6.26 | 11.4 | 0.161 | 0.998 | 0.0086 |
| 94.4 | 0.395 | 0.605 | 0.000 | 2715 | 5.71 | 7.6 | 0.061 | 0.997 | 0.0089 |
| 104.9 | 0.889 | 0.111 | -0.000 | 3543 | 6.96 | 7.1 | 0.050 | 0.998 | 0.0063 |
| 115.3 | 0.953 | 0.047 | 0.000 | 4287 | 7.26 | 6.1 | 0.037 | 0.998 | 0.0046 |
| 120.1 | 0.912 | 0.088 | 0.000 | 4753 | 7.64 | 5.8 | 0.026 | 0.998 | 0.0055 |

**stab2_comb_s2**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 192 (75.0 %) | 0.0 | 2.7 | 57.4 | 73.4 | 74.6 | 75.0 | 75.0 | 9.4 | 2442 | 17.82 | 27.8 | 9.8 | 22.1 | 38.4 | 1.8 | 75.0 / 0.0 / 25.0 |
| s079 | 78.6 | 236 (92.2 %) | 0.0 | 49.2 | 91.0 | 92.2 | 92.2 | 92.2 | 92.2 | 7.9 | 2007 | 16.04 | 24.2 | 13.1 | 19.3 | 41.2 | 2.1 | 92.2 / 0.0 / 7.8 |
| s105 | 104.9 | 245 (95.7 %) | 15.2 | 81.6 | 94.1 | 95.7 | 95.7 | 95.7 | 95.7 | 6.7 | 2625 | 10.32 | 12.6 | 22.5 | 23.2 | 40.0 | 1.6 | 95.7 / 0.0 / 4.3 |
| best | 91.8 | 243 (94.9 %) | 4.7 | 75.4 | 92.6 | 94.9 | 94.9 | 94.9 | 94.9 | 7.2 | 2360 | 12.15 | 16.9 | 17.2 | 21.0 | 43.0 | 1.8 | 94.9 / 0.0 / 5.1 |
| final | 120.1 | 250 (97.7 %) | 16.8 | 73.0 | 88.3 | 96.9 | 97.7 | 97.7 | 97.7 | 6.8 | 3126 | 8.81 | 8.2 | 31.8 | 24.8 | 33.9 | 1.4 | 97.7 / 0.0 / 2.3 |

stab2_comb_s2, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 192 (75.0 %) | 2.7 | 73.4 | 9.4 | 2442 | 17.82 | 27.8 | 75.0 / 0.0 / 25.0 |
| s079 | 78.6 | 236 (92.2 %) | 49.2 | 92.2 | 7.9 | 2007 | 16.04 | 24.2 | 92.2 / 0.0 / 7.8 |
| s105 | 104.9 | 245 (95.7 %) | 81.6 | 95.7 | 6.7 | 2625 | 10.32 | 12.6 | 95.7 / 0.0 / 4.3 |
| best | 91.8 | 243 (94.9 %) | 75.4 | 94.9 | 7.2 | 2360 | 12.15 | 16.9 | 94.9 / 0.0 / 5.1 |
| final | 120.1 | 250 (97.7 %) | 73.0 | 96.9 | 6.8 | 3126 | 8.81 | 8.2 | 97.7 / 0.0 / 2.3 |

Training window of `stab2_comb_s2` (`runs/stab2_comb_s2/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | 0.000 | 1.000 | 0.000 | 764 | 2.19 | 10.3 | 0.141 | 0.936 | 0.0127 |
| 21.0 | 0.000 | 0.947 | 0.053 | 4426 | 13.39 | 10.9 | 0.253 | 0.995 | 0.0139 |
| 31.5 | 0.000 | 0.920 | 0.080 | 2649 | 15.11 | 20.5 | 0.265 | 0.997 | 0.0131 |
| 41.9 | 0.428 | 0.529 | 0.043 | 2473 | 13.07 | 19.0 | 0.230 | 0.987 | 0.0102 |
| 52.4 | 0.492 | 0.504 | 0.004 | 2072 | 9.68 | 16.8 | 0.238 | 0.993 | 0.0139 |
| 62.9 | 0.645 | 0.318 | 0.037 | 1912 | 9.34 | 17.6 | 0.245 | 0.997 | 0.0107 |
| 73.4 | 0.850 | 0.150 | 0.000 | 2002 | 7.91 | 14.2 | 0.230 | 0.995 | 0.0094 |
| 83.9 | 0.855 | 0.145 | -0.000 | 2008 | 7.68 | 13.8 | 0.197 | 0.995 | 0.0093 |
| 94.4 | 0.863 | 0.137 | 0.000 | 2277 | 7.56 | 11.9 | 0.155 | 0.996 | 0.0081 |
| 104.9 | 0.879 | 0.121 | 0.000 | 2290 | 7.43 | 11.7 | 0.129 | 0.997 | 0.0075 |
| 115.3 | 0.898 | 0.102 | 0.000 | 2714 | 7.54 | 10.0 | 0.089 | 0.998 | 0.0065 |
| 120.1 | 0.891 | 0.109 | 0.000 | 2884 | 7.42 | 9.3 | 0.082 | 0.998 | 0.0047 |

**stab2_comb_s3**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 192 (75.0 %) | 0.0 | 0.8 | 53.9 | 75.0 | 75.0 | 75.0 | 75.0 | 9.6 | 2587 | 16.98 | 26.0 | 10.4 | 22.7 | 39.2 | 1.7 | 75.0 / 0.0 / 25.0 |
| s079 | 78.6 | 213 (83.2 %) | 0.0 | 48.4 | 81.2 | 82.8 | 82.8 | 82.8 | 83.2 | 7.8 | 3201 | 11.21 | 16.4 | 15.0 | 24.6 | 42.7 | 1.3 | 83.2 / 0.0 / 16.8 |
| s105 | 104.9 | 233 (91.0 %) | 2.3 | 55.5 | 83.6 | 90.2 | 90.6 | 90.6 | 91.0 | 7.5 | 3106 | 10.40 | 13.0 | 22.0 | 23.9 | 39.6 | 1.4 | 91.0 / 0.0 / 9.0 |
| best | 85.2 | 234 (91.4 %) | 0.0 | 46.5 | 85.5 | 90.6 | 91.0 | 91.0 | 91.4 | 8.0 | 2842 | 11.64 | 16.8 | 17.3 | 28.6 | 35.7 | 1.5 | 91.4 / 0.0 / 8.6 |
| final | 120.1 | 1 (0.4 %) | 0.0 | 0.0 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 9.7 | 18191 | 3.90 | 0.6 | 25.1 | 29.3 | 44.8 | 0.2 | 0.4 / 19.1 / 80.5 |

stab2_comb_s3, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 192 (75.0 %) | 0.8 | 75.0 | 9.6 | 2587 | 16.98 | 26.0 | 75.0 / 0.0 / 25.0 |
| s079 | 78.6 | 212 (82.8 %) | 48.4 | 82.8 | 7.8 | 3069 | 11.25 | 16.6 | 82.8 / 7.8 / 9.4 |
| s105 | 104.9 | 232 (90.6 %) | 55.5 | 90.2 | 7.5 | 3093 | 10.40 | 13.0 | 90.6 / 1.2 / 8.2 |
| best | 85.2 | 233 (91.0 %) | 46.5 | 90.6 | 8.0 | 2839 | 11.65 | 16.8 | 91.0 / 1.2 / 7.8 |
| final | 120.1 | 0 (0.0 %) | 0.0 | 0.0 | - | 9000 | 2.83 | 0.7 | 0.0 / 100.0 / 0.0 |

Training window of `stab2_comb_s3` (`runs/stab2_comb_s3/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | 0.000 | 1.000 | 0.000 | 835 | 2.08 | 9.0 | 0.132 | 0.948 | 0.1928 |
| 21.0 | 0.000 | 1.000 | 0.000 | 3170 | 6.31 | 7.2 | 0.195 | 0.991 | 0.0135 |
| 31.5 | 0.000 | 0.922 | 0.078 | 4734 | 16.49 | 12.5 | 0.331 | 0.995 | 0.0104 |
| 41.9 | 0.184 | 0.590 | 0.227 | 2927 | 16.35 | 20.1 | 0.317 | 0.986 | 0.0178 |
| 52.4 | 0.447 | 0.381 | 0.172 | 2546 | 12.22 | 17.3 | 0.254 | 0.997 | 0.0125 |
| 62.9 | 0.666 | 0.334 | -0.000 | 1842 | 8.94 | 17.5 | 0.250 | 0.994 | 0.0108 |
| 73.4 | 0.682 | 0.318 | -0.000 | 1838 | 7.80 | 15.3 | 0.236 | 0.996 | 0.0091 |
| 83.9 | 0.859 | 0.141 | 0.000 | 2215 | 7.96 | 12.9 | 0.170 | 0.997 | 0.0100 |
| 94.4 | 0.854 | 0.145 | 0.002 | 2617 | 7.75 | 10.7 | 0.161 | 0.998 | 0.0081 |
| 104.9 | 0.842 | 0.154 | 0.004 | 2645 | 7.75 | 10.6 | 0.115 | 0.998 | 0.0071 |
| 115.3 | 0.070 | 0.924 | 0.006 | 2554 | 4.84 | 6.8 | 0.049 | 0.998 | 0.0061 |
| 120.1 | 0.006 | 0.992 | 0.002 | 2507 | 4.04 | 5.8 | 0.018 | 0.999 | 0.0050 |

**stab2_comb_s4**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 150 (58.6 %) | 0.0 | 2.3 | 53.5 | 58.6 | 58.6 | 58.6 | 58.6 | 9.1 | 3379 | 14.52 | 22.7 | 10.1 | 37.3 | 28.6 | 1.3 | 58.6 / 0.0 / 41.4 |
| s079 | 78.6 | 16 (6.2 %) | 0.0 | 3.9 | 6.2 | 6.2 | 6.2 | 6.2 | 6.2 | 7.8 | 13521 | 5.07 | 5.5 | 15.3 | 43.9 | 35.0 | 0.3 | 6.2 / 8.6 / 85.2 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 19818 | 1.84 | 0.8 | 4.4 | 60.6 | 34.1 | 0.2 | 0.0 / 90.2 / 9.8 |
| best | 52.4 | 150 (58.6 %) | 0.0 | 2.3 | 53.5 | 58.6 | 58.6 | 58.6 | 58.6 | 9.1 | 3379 | 14.52 | 22.7 | 10.1 | 37.3 | 28.6 | 1.3 | 58.6 / 0.0 / 41.4 |
| final | 120.1 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 19903 | 1.67 | 0.4 | 5.0 | 63.1 | 31.3 | 0.2 | 0.0 / 93.4 / 6.6 |

stab2_comb_s4, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 150 (58.6 %) | 2.3 | 58.6 | 9.1 | 3361 | 14.56 | 22.8 | 58.6 / 1.2 / 40.2 |
| s079 | 78.6 | 16 (6.2 %) | 3.9 | 6.2 | 7.8 | 8569 | 3.94 | 3.9 | 6.2 / 86.7 / 7.0 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | - | 9000 | 2.03 | 0.7 | 0.0 / 100.0 / 0.0 |
| best | 52.4 | 150 (58.6 %) | 2.3 | 58.6 | 9.1 | 3361 | 14.56 | 22.8 | 58.6 / 1.2 / 40.2 |
| final | 120.1 | 0 (0.0 %) | 0.0 | 0.0 | - | 9000 | 1.93 | 0.2 | 0.0 / 100.0 / 0.0 |

Training window of `stab2_comb_s4` (`runs/stab2_comb_s4/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | 0.000 | 1.000 | 0.000 | 1143 | 2.54 | 8.0 | 0.089 | 0.950 | 0.0124 |
| 21.0 | 0.000 | 1.000 | 0.000 | 4579 | 10.93 | 8.6 | 0.187 | 0.996 | 0.0143 |
| 31.5 | 0.029 | 0.781 | 0.189 | 4865 | 15.50 | 11.5 | 0.264 | 0.988 | 0.0120 |
| 41.9 | 0.109 | 0.506 | 0.385 | 3874 | 16.82 | 15.6 | 0.210 | 0.995 | 0.0115 |
| 52.4 | 0.570 | 0.426 | 0.004 | 2505 | 10.50 | 15.1 | 0.203 | 0.988 | 0.0128 |
| 62.9 | 0.633 | 0.350 | 0.018 | 2400 | 8.19 | 12.3 | 0.194 | 0.995 | 0.0108 |
| 73.4 | 0.400 | 0.590 | 0.010 | 2551 | 8.62 | 12.2 | 0.120 | 0.996 | 0.0103 |
| 83.9 | 0.148 | 0.852 | 0.000 | 3210 | 5.72 | 6.4 | 0.056 | 0.997 | 0.0085 |
| 94.4 | 0.039 | 0.961 | -0.000 | 3896 | 4.61 | 4.3 | 0.017 | 0.998 | 0.0074 |
| 104.9 | 0.000 | 1.000 | 0.000 | 5409 | 4.34 | 2.9 | 0.022 | 0.999 | 0.0068 |
| 115.3 | 0.000 | 1.000 | 0.000 | 4766 | 3.88 | 2.9 | 0.003 | 1.000 | 0.0049 |
| 120.1 | 0.000 | 1.000 | 0.000 | 4845 | 3.74 | 2.8 | 0.005 | 1.000 | 0.0044 |

### 8.5 Summary across recipes and seeds

Final and best checkpoint of every run under the common evaluation (256 games each; `runs/stab2_eval/`).  The first six recipes are the phase 1 runs
re-evaluated, which were trained with a 12-game-hour limit and a 5 000-decision limit (20 000 for the `stab_ms20k` runs); "M dec" is the global step of the
checkpoint (best checkpoints of `stab_dec01_s2` equal the final one and were not evaluated again).  The 20 000-decision columns are the
ones to compare.  The last two columns give the 9 000-decision view of the same games.

| recipe | run | checkpoint | M dec | launched % (20k) | launched by 6/8/10/12/14/16/20 h % | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision / time % (20k) | launched % (9k) | ended by launch / decision / time % (9k) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (README recipe, 12 h, 5000 dec) | stab_base_s1 | final | 120.1 | 14.8 | 0.0 / 0.4 / 5.1 / 11.7 / 14.8 / 14.8 / 14.8 | 10.8 | 19459 | 2.22 | 0.7 | 14.8 / 83.6 / 1.6 | 0.0 | 0.0 / 100.0 / 0.0 |
| baseline (README recipe, 12 h, 5000 dec) | stab_base_s1 | best | 65.5 | 2.3 | 0.0 / 0.0 / 0.0 / 0.4 / 1.2 / 1.2 / 2.3 | 14.3 | 19787 | 3.01 | 2.8 | 2.3 / 84.0 / 13.7 | 0.0 | 0.0 / 100.0 / 0.0 |
| baseline | stab_base_s2 | final | 120.1 | 60.2 | 0.0 / 3.1 / 28.9 / 53.9 / 58.6 / 59.4 / 60.2 | 10.1 | 11352 | 4.41 | 1.3 | 60.2 / 11.7 / 28.1 | 55.5 | 55.5 / 44.5 / 0.0 |
| baseline | stab_base_s2 | best | 118.0 | 57.4 | 0.0 / 5.5 / 30.9 / 56.2 / 57.0 / 57.4 / 57.4 | 9.8 | 11322 | 4.40 | 1.4 | 57.4 / 14.8 / 27.7 | 57.0 | 57.0 / 43.0 / 0.0 |
| max-steps 20000 | stab_ms20k_s1 | final | 120.1 | 82.0 | 0.0 / 36.3 / 79.3 / 81.6 / 81.6 / 82.0 / 82.0 | 8.1 | 7748 | 4.59 | 4.0 | 82.0 / 15.2 / 2.7 | 81.6 | 81.6 / 18.4 / 0.0 |
| max-steps 20000 | stab_ms20k_s1 | best | 111.4 | 86.3 | 2.0 / 54.3 / 83.2 / 85.2 / 85.2 / 85.9 / 86.3 | 7.6 | 6999 | 4.67 | 4.3 | 86.3 / 11.7 / 2.0 | 82.4 | 82.4 / 17.6 / 0.0 |
| max-steps 20000 | stab_ms20k_s2 | final | 120.1 | 56.6 | 0.0 / 3.1 / 34.0 / 52.3 / 55.9 / 55.9 / 56.6 | 9.6 | 12461 | 3.99 | 2.9 | 56.6 / 28.1 / 15.2 | 50.8 | 50.8 / 49.2 / 0.0 |
| max-steps 20000 | stab_ms20k_s2 | best | 118.0 | 59.8 | 0.0 / 7.8 / 43.8 / 58.2 / 59.4 / 59.4 / 59.8 | 9.3 | 11546 | 4.15 | 3.3 | 59.8 / 21.9 / 18.4 | 56.2 | 56.2 / 43.8 / 0.0 |
| decision 0.01 | stab_dec01_s1 | final | 120.1 | 16.0 | 0.0 / 0.0 / 1.2 / 3.9 / 9.0 / 12.1 / 16.0 | 13.7 | 15497 | 4.38 | 4.3 | 16.0 / 10.9 / 73.0 | 2.3 | 2.3 / 96.9 / 0.8 |
| decision 0.01 | stab_dec01_s1 | best | 98.3 | 79.3 | 0.0 / 10.2 / 59.4 / 78.1 / 78.9 / 79.3 / 79.3 | 9.1 | 3125 | 13.23 | 19.6 | 79.3 / 0.0 / 20.7 | 79.3 | 79.3 / 0.0 / 20.7 |
| decision 0.01 | stab_dec01_s2 | final | 120.1 | 94.1 | 0.8 / 59.4 / 92.6 / 94.1 / 94.1 / 94.1 / 94.1 | 7.7 | 3049 | 9.94 | 12.3 | 94.1 / 0.0 / 5.9 | 94.1 | 94.1 / 0.0 / 5.9 |
| combined | stab2_comb_s1 | final | 120.1 | 77.7 | 1.6 / 40.6 / 64.5 / 75.0 / 77.3 / 77.7 / 77.7 | 7.8 | 8231 | 4.65 | 3.1 | 77.7 / 4.7 / 17.6 | 70.3 | 70.3 / 26.2 / 3.5 |
| combined | stab2_comb_s1 | best | 85.2 | 94.1 | 9.8 / 57.0 / 83.2 / 89.1 / 91.0 / 92.6 / 94.1 | 7.6 | 4539 | 6.92 | 8.7 | 94.1 / 0.0 / 5.9 | 90.6 | 90.6 / 4.7 / 4.7 |
| combined | stab2_comb_s2 | final | 120.1 | 97.7 | 16.8 / 73.0 / 88.3 / 96.9 / 97.7 / 97.7 / 97.7 | 6.8 | 3126 | 8.81 | 8.2 | 97.7 / 0.0 / 2.3 | 97.7 | 97.7 / 0.0 / 2.3 |
| combined | stab2_comb_s2 | best | 91.8 | 94.9 | 4.7 / 75.4 / 92.6 / 94.9 / 94.9 / 94.9 / 94.9 | 7.2 | 2360 | 12.15 | 16.9 | 94.9 / 0.0 / 5.1 | 94.9 | 94.9 / 0.0 / 5.1 |
| combined | stab2_comb_s3 | final | 120.1 | 0.4 | 0.0 / 0.0 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 | 9.7 | 18191 | 3.90 | 0.6 | 0.4 / 19.1 / 80.5 | 0.0 | 0.0 / 100.0 / 0.0 |
| combined | stab2_comb_s3 | best | 85.2 | 91.4 | 0.0 / 46.5 / 85.5 / 90.6 / 91.0 / 91.0 / 91.4 | 8.0 | 2842 | 11.64 | 16.8 | 91.4 / 0.0 / 8.6 | 91.0 | 91.0 / 1.2 / 7.8 |
| combined | stab2_comb_s4 | final | 120.1 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - | 19903 | 1.67 | 0.4 | 0.0 / 93.4 / 6.6 | 0.0 | 0.0 / 100.0 / 0.0 |
| combined | stab2_comb_s4 | best | 52.4 | 58.6 | 0.0 / 2.3 / 53.5 / 58.6 / 58.6 / 58.6 / 58.6 | 9.1 | 3379 | 14.52 | 22.7 | 58.6 / 0.0 / 41.4 | 58.6 | 58.6 / 1.2 / 40.2 |

Against the numbers in sections 3.4 and 4: the re-evaluated baselines launch in 14.8 % and 60.2 % of games here, against 9.4 % and
48.8 % in the reviewer's matched evaluation of phase 1.  The reviewer's settings were a 12-hour game-time limit, 20 000 decisions, evaluation seed = run seed + 10 000, policy seed = run seed, 256 environments, no stall rule.  The 20-hour limit here explains about 3 and 6 points of the gap (the by-12-hours columns, 11.7 % and 53.9 %, against 14.8 % and 60.2 %); the remainder, 11.7 % against 9.4 % and 53.9 % against 48.8 %, is within noise.  Inferred, not measured: the same seeds do not guarantee the same games once any game ends, because `FactorySim` integrates in one of two ways depending on how many environments are still mid-action (all environments with finished ones at dt = 0, or only the running ones gathered, scattered back; `compact_fraction`, 0.25 on cuda, `factorio_rl/sim/factory_sim.py` lines 86 to 89 and 690 to 705), which may change floating-point summation order; I did not test that.  `stab_ms20k` gives 82.0 %
and 56.6 % here against 82.8 % and 52.3 % in section 4; `stab_dec01` finals give 16.0 % and 94.1 % here against 0.4 % and 93.8 %
at 5 000 decisions, and the dec01 seed 1 best 79.3 % against 77.3 %.

One thing the common scale shows that phase 1 did not: the 20 000-decision limit still binds for drifted policies.  The baseline seed 1 final ends 83.6 % of its games at 20 000 decisions without a launch, at 2.22 seconds per decision (about 12 game hours); the combined seed 4 final ends 93.4 % that way at 1.67 seconds per decision.  For those rows `launched %` is a launch within 20 000 decisions, and the decision limit is the same mechanism as in section 3.4 on a larger allowance.

### 8.6 Drift, best against last, failures

Measured, from the tables of section 8.4 (seconds per decision, WAIT share and decisions per game at 52.4, 78.6, 104.9 and 120.1 M):

| seed | s/dec | WAIT % | decisions per game | launched % | best (M dec) | last | verdict |
|---|---|---|---|---|---|---|---|
| 1 | 16.27, 12.97, 6.24, 4.65 | 24.9, 19.2, 6.0, 3.1 | 2163, 2123, 5325, 8231 | 88.7, 92.6, 90.2, 77.7 | 94.1 (85.2) | 77.7 | drifts; last is 16 points below best |
| 2 | 17.82, 16.04, 10.32, 8.81 | 27.8, 24.2, 12.6, 8.2 | 2442, 2007, 2625, 3126 | 75.0, 92.2, 95.7, 97.7 | 94.9 (91.8) | 97.7 | drifts mildly, launches at the end |
| 3 | 16.98, 11.21, 10.40, 3.90 | 26.0, 16.4, 13.0, 0.6 | 2587, 3201, 3106, 18191 | 75.0, 83.2, 91.0, 0.4 | 91.4 (85.2) | 0.4 | fails between 105 and 120 M |
| 4 | 14.52, 5.07, 1.84, 1.67 | 22.7, 5.5, 0.8, 0.4 | 3379, 13521, 19818, 19903 | 58.6, 6.2, 0.0, 0.0 | 58.6 (52.4) | 0.0 | fails between 52 and 79 M |

The combined recipe drifts: in every seed the seconds per decision and the WAIT share fall steadily with training, as in phase 1
(section 3.1), and decisions per game rise.  Removing the decision limit did not remove the drift, which is what phase 1 section 6 item 3 said it would
not do.  In seeds 1 and 2 it is slow enough that the policy still launches at 120 M; in seeds 3 and 4 it ends in a policy that does not launch: seed 3 final
has a mean of 37.4 technologies of 47 and 0.4 rocket parts, seed 4 final 41.1 technologies and 0.0 parts (`runs/stab_tools/techs.py` on `runs/stab2_eval/*__final.json`; they are the end state of the evaluation games, means over 256 games), WAIT is under 1 %, and the games end at the 20 000-decision limit in 93.4 % (seed 4) and 19.1 % (seed 3,
the rest at 20 game hours).  In training the same two runs show the stalled share of the window rising to 0.992 (seed 3, 120.1 M) and
1.000 (seed 4, from 104.9 M) with the launched share at 0.006 and 0.000, after launched shares of 0.842 (seed 3, 104.9 M) and 0.633
(seed 4, 62.9 M) earlier.  Seed 3 went from a window of 0.854 at 94.4 M to 0.070 at 115.3 M; seed 4 fell from 0.633 at 62.9 M to 0.039 at 94.4 M.  The optimiser
indicators stayed healthy through both collapses (over every update from 41.9 M in `runs/stab2_comb_s3/progress.csv` and `runs/stab2_comb_s4/progress.csv`: explained variance at least 0.975 in seed 3 and at least 0.987 in seed 4; approximate KL 0.005 to 0.032 in seed 3 and 0.004 to 0.017 in seed 4).  This is not evidence that the critic is right at the cut state (see below).

Best against last: the trainer's `ckpt_best.pt` (best window mean return, selected on training episodes, not on the evaluation games)
is better than the last checkpoint in seeds 1, 3 and 4 and about equal in seed 2 (94.9 % against 97.7 %, 8 games of 256, within noise).  In seed 4 the best checkpoint is the one at 52.4 M,
which launches in 58.6 % of games; so best-by-window-return found a checkpoint that was good in three of the four seeds and
mediocre in the fourth.  `ckpt_best` is the trainer's choice by the mean return of its training window; it picked baseline seed 1's 2.3 % checkpoint (65.5 M) over a final that launches in 14.8 %, so it is not a selection rule to rely on.  The evaluated snapshots are 26 M apart, so a column called best is the trainer's `ckpt_best`, and the highest of the five evaluated checkpoints of a seed (three snapshots, `ckpt_best`, final) is not the best of the run: it is the best of five, which in seeds 1, 3 and 4 is the `ckpt_best` and in seed 2 the final.  Failure: two of four seeds (3 and 4) fail by 120 M under this recipe.  At 78.6 M seed 4 already launches in only 6.2 %, the other three in 82.8 % or more.

The collapse is a policy that stops making progress (the stall rule ends its training games, the evaluation games run to the decision
limit with technologies missing), and it is not a decision-limit effect of training, because training had no decision limit in reach.
What follows about seed 3 is the reviewer's probe, not my measurement, and I have not rerun it.  The reviewer played 128 fresh games with
`stab2_comb_s3` final (120.1 M), with the training reward (decision cost 0.01 included), the stall rule off, the 20-hour limit, and its
own detection of the point where 45 game minutes pass without progress (the trainer's definition of progress).  All 128 games reach a
45-minute stall, on average at 3.81 game hours.  The critic's value of the stall state is +86.2 on average, while the discounted return
those games actually collect afterwards is -45.3 (no launch, about 15 000 more decisions, about 92 progress steps over the remaining 16
hours).  Every one of the 128 games is missing production science pack, rocket silo and the whole module chain, 125 also flammables
and rocket fuel, and on average 11 of 47 technologies are missing.  The policy has not stopped building or researching (45 % BUILD,
30 % CRAFT, 22 % MINE and 2 % WAIT before the stall, and the same after): it keeps building machines and stops progressing at the
production science step.

The mechanism this supports (inferred from that probe, not tested by an intervention): in training a stalled game is cut and
bootstrapped from the critic's value of the cut state (`stall_is_terminal` is false in `runs/stab2_comb_s3/run.json`), and nothing after
the cut ever corrects that value.  With a decision cost the real continuation of a stuck game is strongly negative, so reaching a stall
at about 4 hours scores far better than playing on: a cut-off the policy can reach at will, plus an optimistic bootstrap.  That is what
docs/PPO.md section 11 item 7 suspected for the decision limit; here it is the stall cut.  The training log shows the signature in seed
3 (`runs/stab2_comb_s3/progress.csv`, columns `episode/return_mean` and `value/mean_raw`, which I read): the window's mean return falls
from 245.0 at 104.9 M to 59.6 at 120.1 M while the critic's mean raw value rises from 68.2 to 71.7.  Explained variance stays high
because the targets agree with the critic's own bootstrap.  The mechanism is supported for seed 3 and untested for seed 4.  Phase 1c (section 9) removed the stall rule for both seeds and both collapsed again, so the stall cut is not necessary for the collapse.  In seed 4 the
end state does not show the signature (return 33.5 to 40.5 and critic value falling from 52.6 at 78.6 M to 37.0 at 120.1 M, so the
critic is close to the returns at the end), although the same direction appears earlier (62.9 to 78.6 M: return 218.3 to 118.6 while the
value rises from 37.4 to 52.6); I have not probed seed 4.  This is a different failure from phase 1's decision-limit loss, which
continued the same decision-rate drift; whether the drift makes the stall easier to reach is not tested.  The 20 000-decision limit
binds on the failed policies at evaluation (93.4 % of seed 4 final games), so "does not launch" there means "does not launch within 20 000 decisions", which for those fast
policies is about 9 game hours (seconds per decision 1.67), and I did not test what a longer allowance would do.

### 8.7 What this does and does not show

* Four seeds of one recipe, one run each: point results.  That two of four seeds fail says the recipe is not reliable on this machine and at this budget.  It is not an estimate of a failure rate (with four seeds, two of
  four is compatible with a rate from about 7 % to 93 %, the 95 % Clopper-Pearson interval).
* It shows that removing the decision limit and charging 0.01 per decision does not stop the drift: WAIT and seconds per decision still fall in every seed.
  It is consistent with phase 1 section 6 items 3 and 7 (the drift can still arrive at the game-time limit; it came back in dec01 seed 1 in
  the last 20 M decisions).
* It changes two statements of phase 1.  First, section 5 reads the three of four remedy cells above 50 % as a hint that both
  remedies help; the combined recipe on four seeds shows that the cells above 50 % hide checkpoints that are not stable, and the final
  checkpoint was the wrong one to judge by in seeds 1, 3 and 4.  Second, section 7 said no whole run was repeated; one small one was (8.2).  The
  explanations in sections 3.2 to 3.5 (decision limit, critic at the cut, lagging window) are not contradicted: the collapses of seeds 3 and 4 happen without
  a reachable decision limit; for seed 3 the reviewer's probe says the critic's value at the stall cut is far above what the game then yields (section 8.6), which is new evidence that the decision limit is not the whole story and that a reachable cut-off with a bootstrap is the issue.  The statement that the critic was healthy was withdrawn: only the optimiser indicators were healthy.
* It does not say why the policy drifts, why seeds 3 and 4 collapse while seeds 1 and 2 do not, or whether the collapse persists past 120 M (a later recovery is not excluded; I stopped at 120 M).
  Seed 4's window launched 0.633 at 62.9 M and 0.000 at 104.9 M, so even a partial recovery is not in the data.
* The evaluation is a first game of 256 fresh environments with one seed per run (run seed + 10 000); two checkpoints that differ by a few
  points are not distinguished.  The re-evaluations of phase 1 runs use a 20-hour limit that those runs were not trained with.
* All of it is the simulator under virtual logistics.  Nothing was run in the real game.

### 8.8 Not verified, and what was left behind

* The intermediate snapshots between the evaluated ones (6.55 M apart) were not evaluated (section 8.3); the exact point where seeds 3 and 4 change is unresolved.
* `stab2_comb_s*` were not repeated; the seed spread cannot be separated from nondeterminism at 4096 environments (8.2 tested 256 environments).
* Nothing of mine is running.  No tracked file other than this notes file changed (`git status --short` lists only `docs/STABILITY_NOTES.md`).
* Disk under `runs/`: 3 722 MB.  By directory (MB): each of `stab2_comb_s1` to `s4`, `stab_base_s1`, `stab_base_s2`: 556; `stab_dec01_s1` 101; `stab2_rep_a`,
  `stab2_rep_b`, `stab_dec01_s2`, `stab_ms20k_s1`, `stab_ms20k_s2`: 51; `stab_smoke` 25; `stab_tools` 4; `stab2_eval` 2.  The `snap/` folders (505 MB each in
  `stab2_comb_s1` and `stab_base_s1`; the other four are the same size, 556 MB per run directory) can be deleted when the intermediate
  snapshots are no longer wanted; that frees about 3 GB.  I did not delete anything.

  Guidance for deleting.  Keep, for every run: `progress.csv`, `run.json`, `config.json`, the `.log` files, `eval*.json`, `ckpt_best.pt` and `ckpt_latest.pt`; all of `runs/stab_tools/` and `runs/stab2_eval/`; `runs/stab2_tables.md`; and the snapshot files that an evaluation or probe names: the twelve in the `ckpt` fields of `runs/stab2_eval/*.json` (`stab2_comb_s1\snap\ckpt_091304`, `091818`, `092300`; `s2\snap\ckpt_100955`, `101520`, `102039`; `s3\snap\ckpt_104752`, `105306`, `105803`; `s4\snap\ckpt_114143`, `114638`, `115135`) and the nine phase 1 probe snapshots (`stab_base_s1\snap\ckpt_045917`, `050748`, `051138`; `stab_base_s2\snap\ckpt_052805`, `053042`, `053300`, `053523`, `053640`, `053858`).  Worth keeping for now: seed 3's snapshots from 105 to 120 M (`stab2_comb_s3\snap\ckpt_105803`, `105916`, `110037`, `110102`, `ckpt_final`) and seed 4's from 52 to 79 M (`stab2_comb_s4\snap\ckpt_114143`, `114256`, `114413`, `114528`, `114638`).  Safe to delete: all other `snap\` files, `stab_smoke`, and the checkpoints in `stab2_rep_a` and `stab2_rep_b` (keep their `progress.csv`).  Nothing has been deleted.

### 8.9 Which checkpoints are fast as well as reliable, and what to take from phase 1b

Read from `runs/stab2_eval/<run>__<tag>.json` (tables of section 8.4).  The reviewer's reading, checked against those files: `stab2_comb_s1`
at 78.6 M launches in 92.6 % of games, 91.0 % by 8 hours, median 6.6 hours; `stab2_comb_s2` at 104.9 M in 95.7 %, 81.6 % by 8 hours;
`stab2_comb_s2` final in 97.7 %, 73.0 % by 8 hours and 96.9 % by 12 hours.  The two mid-training checkpoints still WAIT 19.2 % (s1, 78.6 M)
and 12.6 % (s2, 104.9 M) of the time, which fits the reading that the best policies are mid-training ones that still wait 12 to 24 %; the
s2 final waits 8.2 % and is reliable but slower by 8 hours.  Conclusions: no recipe here can be called stable; choosing a checkpoint by
evaluation on fresh games is the working answer for now; and the lesson that carries to the logistics variant is not to combine a
decision cost with a stall cut-off that the policy can reach and that is bootstrapped.

## 9. Phase 1c: the two collapsed seeds with the stall rule off

**EXPLORATORY.**  Phase 1c of model track 1, flags only, no tracked file changed.  Everything is the simulator (`--backend sim`) under
virtual logistics, the default MDP, sampled actions, no `--logistics`; a launch is a launch in the simulator, not an unassisted win.
Every cell is one run of one seed, so every number is a point result of one run and 256 fresh games (probes: 128 games).  Wall-clock
figures are noisy (other agents share the PC) and carry no conclusion.  The question: section 8.6 reports a reviewer's probe on
`stab2_comb_s3` final and names a mechanism, a stall cut that the policy can reach at will plus an optimistic bootstrap at the cut.
If that is what collapsed seeds 3 and 4, the same two seeds trained without the stall rule should not collapse.

Summary.  Both seeds collapsed again with the stall rule off: `stab3_nostall_s3` launches in 83.6 % of 256 fresh games at its best
checkpoint (85.2 M) and 0.8 % at 120.1 M, `stab3_nostall_s4` in 19.9 % (85.2 M) and 0.4 % (120.1 M).  So the stall cut is not necessary
for the collapse; the explanation of section 8.6 is contradicted as a necessary cause, and it stays as a description of what a collapsed policy
does.  The critic is still far above the realised return at stuck states (for example +47.5 against -75.6 on seed 3 at 120.1 M), so the
overestimate itself does not need the cut.  Why it appears is open.

### 9.1 What was run

`runs/stab_tools/queue3.ps1` with `tasks5.txt` (it waits while any `micro_train` process or other heavy GPU use exists), through
`launch3.ps1`, which is `launch2.ps1` with `--stall-minutes 0`.  Each run's command, read back from the first line of `runs/stab3_nostall_s3.log`
and `runs/stab3_nostall_s4.log`:

`python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 1.2e8 --stall-minutes 0 --run-name stab3_nostall_sN --seed N --no-tensorboard --max-steps=10000000 --max-game-hours=20 --reward-cfg=decision=0.01`

with N = 3 and 4, at commit `5c62cbf890d7561988e7ab557e37cc90f5914c42` (the phase 1b runs were at `40fef4010123c82a1a9b2ccd5ad645730624b9b1`; between the two
commits no file under `factorio_rl/sim`, `factorio_rl/agent`, `factorio_rl/envs/macro_vec.py`, `factorio_rl/spec.py` or `train_macro.py`
changed, by `git diff --name-only`).  The only difference from `stab2_comb_s3` and `stab2_comb_s4` is the stall rule: `run.json` has
`stall_minutes` 0.0.  `train_macro.py` line 133 sets `stall_seconds` only for a non-zero value and `EnvConfig.stall_seconds` defaults to
None (`macro_vec.py` line 47), so the rule is off; `stall_is_terminal` is false in both.  An episode's only ends are therefore a
launch and the 20-game-hour limit (the 10 000 000-decision limit is out of reach).  No smoke run was made (training was paused by the
owner at that point and the queue ran the full runs when it resumed), so I did not check memory beforehand; both runs finished.
Wall time 1407 s and 1698 s (logged mean 95k and 69k decisions per second; noisy).  Snapshots every 25 updates were kept by
`snap.ps1`; evaluation is the phase 1b common evaluation (`eval2.py`: 256 fresh games, sampled actions, evaluation seed = run seed + 10 000,
20 hours, no stall rule, 20 000 decisions, the 9 000 view read off the same games) on the snapshots at 52.4, 78.6 and 104.9 M, `ckpt_best.pt`
(85.2 M in both runs) and the final (120.1 M).  Outputs: `runs/stab2_eval/stab3_nostall_s{3,4}__*.json`.

### 9.2 Results next to phase 1b

Share launched and the limits that ended the games (20 000-decision limit, 20 game hours, 256 games per row, `runs/stab2_eval/<run>__<tag>.json`).
The `stab2_comb` rows are the phase 1b runs of the same seed, repeated from section 8.4.

| seed | run | checkpoint | M dec | launched % (20k) | by 8 / 12 / 20 h % | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision / time % (20k) | launched % (9k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | stab2_comb_s3 | s052 | 52.4 | 75.0 | 0.8 / 75.0 / 75.0 | 9.6 | 2587 | 16.98 | 26.0 | 75.0 / 0.0 / 25.0 | 75.0 |
| 3 | stab2_comb_s3 | s079 | 78.6 | 83.2 | 48.4 / 82.8 / 83.2 | 7.8 | 3201 | 11.21 | 16.4 | 83.2 / 0.0 / 16.8 | 82.8 |
| 3 | stab2_comb_s3 | s105 | 104.9 | 91.0 | 55.5 / 90.2 / 91.0 | 7.5 | 3106 | 10.40 | 13.0 | 91.0 / 0.0 / 9.0 | 90.6 |
| 3 | stab2_comb_s3 | best | 85.2 | 91.4 | 46.5 / 90.6 / 91.4 | 8.0 | 2842 | 11.64 | 16.8 | 91.4 / 0.0 / 8.6 | 91.0 |
| 3 | stab2_comb_s3 | final | 120.1 | 0.4 | 0.0 / 0.4 / 0.4 | 9.7 | 18191 | 3.90 | 0.6 | 0.4 / 19.1 / 80.5 | 0.0 |
| 3 | stab3_nostall_s3 | s052 | 52.4 | 38.3 | 1.2 / 37.9 / 38.3 | 9.5 | 3766 | 15.33 | 23.7 | 38.3 / 0.0 / 61.7 | 38.3 |
| 3 | stab3_nostall_s3 | s079 | 78.6 | 66.4 | 0.0 / 57.4 / 66.4 | 10.8 | 3003 | 16.72 | 25.9 | 66.4 / 0.0 / 33.6 | 66.4 |
| 3 | stab3_nostall_s3 | s105 | 104.9 | 1.6 | 0.0 / 0.0 / 1.6 | 15.1 | 18514 | 2.86 | 3.1 | 1.6 / 67.2 / 31.2 | 0.0 |
| 3 | stab3_nostall_s3 | best | 85.2 | 83.6 | 0.8 / 82.4 / 83.6 | 9.8 | 3098 | 13.34 | 20.2 | 83.6 / 0.0 / 16.4 | 83.6 |
| 3 | stab3_nostall_s3 | final | 120.1 | 0.8 | 0.0 / 0.4 / 0.8 | 11.0 | 19758 | 1.99 | 1.1 | 0.8 / 93.8 / 5.5 | 0.8 |
| 4 | stab2_comb_s4 | s052 | 52.4 | 58.6 | 2.3 / 58.6 / 58.6 | 9.1 | 3379 | 14.52 | 22.7 | 58.6 / 0.0 / 41.4 | 58.6 |
| 4 | stab2_comb_s4 | s079 | 78.6 | 6.2 | 3.9 / 6.2 / 6.2 | 7.8 | 13521 | 5.07 | 5.5 | 6.2 / 8.6 / 85.2 | 6.2 |
| 4 | stab2_comb_s4 | s105 | 104.9 | 0.0 | 0.0 / 0.0 / 0.0 | - | 19818 | 1.84 | 0.8 | 0.0 / 90.2 / 9.8 | 0.0 |
| 4 | stab2_comb_s4 | best | 52.4 | 58.6 | 2.3 / 58.6 / 58.6 | 9.1 | 3379 | 14.52 | 22.7 | 58.6 / 0.0 / 41.4 | 58.6 |
| 4 | stab2_comb_s4 | final | 120.1 | 0.0 | 0.0 / 0.0 / 0.0 | - | 19903 | 1.67 | 0.4 | 0.0 / 93.4 / 6.6 | 0.0 |
| 4 | stab3_nostall_s4 | s052 | 52.4 | 33.6 | 0.0 / 20.7 / 33.6 | 11.6 | 3377 | 18.40 | 28.3 | 33.6 / 0.0 / 66.4 | 33.6 |
| 4 | stab3_nostall_s4 | s079 | 78.6 | 74.2 | 1.6 / 71.9 / 74.2 | 9.4 | 3403 | 12.93 | 19.2 | 74.2 / 0.0 / 25.8 | 74.2 |
| 4 | stab3_nostall_s4 | s105 | 104.9 | 0.0 | 0.0 / 0.0 / 0.0 | - | 19506 | 2.25 | 1.7 | 0.0 / 82.4 / 17.6 | 0.0 |
| 4 | stab3_nostall_s4 | best | 85.2 | 19.9 | 0.4 / 8.6 / 19.9 | 12.4 | 9649 | 6.93 | 8.8 | 19.9 / 0.0 / 80.1 | 11.3 |
| 4 | stab3_nostall_s4 | final | 120.1 | 0.4 | 0.0 / 0.4 / 0.4 | 8.7 | 19799 | 1.99 | 0.7 | 0.4 / 94.1 / 5.5 | 0.4 |

Tables of the new runs in the phase 1b form, then their training windows (`runs/stab3_nostall_s*/progress.csv`):

**stab3_nostall_s3**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 98 (38.3 %) | 0.0 | 1.2 | 26.6 | 37.9 | 38.3 | 38.3 | 38.3 | 9.5 | 3766 | 15.33 | 23.7 | 13.9 | 33.2 | 28.1 | 1.1 | 38.3 / 0.0 / 61.7 |
| s079 | 78.6 | 170 (66.4 %) | 0.0 | 0.0 | 14.5 | 57.4 | 66.0 | 66.4 | 66.4 | 10.8 | 3003 | 16.72 | 25.9 | 12.8 | 34.4 | 25.4 | 1.4 | 66.4 / 0.0 / 33.6 |
| s105 | 104.9 | 4 (1.6 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 1.2 | 1.6 | 15.1 | 18514 | 2.86 | 3.1 | 6.8 | 59.1 | 30.8 | 0.2 | 1.6 / 67.2 / 31.2 |
| best | 85.2 | 214 (83.6 %) | 0.0 | 0.8 | 50.4 | 82.4 | 83.2 | 83.6 | 83.6 | 9.8 | 3098 | 13.34 | 20.2 | 14.8 | 37.3 | 26.3 | 1.4 | 83.6 / 0.0 / 16.4 |
| final | 120.1 | 2 (0.8 %) | 0.0 | 0.0 | 0.4 | 0.4 | 0.8 | 0.8 | 0.8 | 11.0 | 19758 | 1.99 | 1.1 | 8.3 | 74.2 | 16.2 | 0.2 | 0.8 / 93.8 / 5.5 |

stab3_nostall_s3, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 98 (38.3 %) | 1.2 | 37.9 | 9.5 | 3766 | 15.33 | 23.7 | 38.3 / 0.0 / 61.7 |
| s079 | 78.6 | 170 (66.4 %) | 0.0 | 57.4 | 10.8 | 3003 | 16.72 | 25.9 | 66.4 / 0.0 / 33.6 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | - | 8971 | 3.28 | 4.0 | 0.0 / 98.0 / 2.0 |
| best | 85.2 | 214 (83.6 %) | 0.8 | 82.4 | 9.8 | 3098 | 13.34 | 20.2 | 83.6 / 0.0 / 16.4 |
| final | 120.1 | 2 (0.8 %) | 0.0 | 0.4 | 11.0 | 8977 | 3.19 | 1.9 | 0.8 / 99.2 / 0.0 |

Training window of `stab3_nostall_s3` (`runs/stab3_nostall_s3/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.151 | 0.945 | 0.0112 |
| 21.0 | nan | nan | nan | nan | nan | nan | 0.178 | 0.995 | 0.0112 |
| 31.5 | 0.002 | 0.000 | 0.998 | 5533 | 20.00 | 13.0 | 0.295 | 0.987 | 0.0099 |
| 41.9 | 0.070 | 0.000 | 0.930 | 4153 | 19.81 | 17.2 | 0.217 | 0.991 | 0.0139 |
| 52.4 | 0.385 | 0.000 | 0.615 | 3754 | 16.86 | 16.2 | 0.228 | 0.993 | 0.0101 |
| 62.9 | 0.258 | 0.000 | 0.742 | 3342 | 17.49 | 18.8 | 0.290 | 0.997 | 0.0091 |
| 73.4 | 0.516 | 0.000 | 0.484 | 3249 | 15.14 | 16.8 | 0.290 | 0.997 | 0.0094 |
| 83.9 | 0.801 | 0.000 | 0.199 | 2802 | 12.25 | 15.7 | 0.220 | 0.996 | 0.0088 |
| 94.4 | 0.334 | 0.000 | 0.666 | 3696 | 16.51 | 16.1 | 0.145 | 0.999 | 0.0082 |
| 104.9 | 0.695 | 0.000 | 0.305 | 3527 | 12.81 | 13.1 | 0.032 | 0.999 | 0.0068 |
| 115.3 | 0.660 | 0.000 | 0.340 | 4363 | 13.25 | 10.9 | 0.009 | 1.000 | 0.0048 |
| 120.1 | 0.635 | 0.000 | 0.365 | 4662 | 13.55 | 10.5 | 0.007 | 1.000 | 0.0041 |

**stab3_nostall_s4**, limit 20 000 decisions and 20 game hours, no stall rule:

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 86 (33.6 %) | 0.0 | 0.0 | 1.2 | 20.7 | 31.6 | 33.2 | 33.6 | 11.6 | 3377 | 18.40 | 28.3 | 11.2 | 31.1 | 28.2 | 1.3 | 33.6 / 0.0 / 66.4 |
| s079 | 78.6 | 190 (74.2 %) | 0.0 | 1.6 | 54.3 | 71.9 | 74.2 | 74.2 | 74.2 | 9.4 | 3403 | 12.93 | 19.2 | 16.1 | 40.5 | 22.9 | 1.3 | 74.2 / 0.0 / 25.8 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 19506 | 2.25 | 1.7 | 8.0 | 68.0 | 22.1 | 0.2 | 0.0 / 82.4 / 17.6 |
| best | 85.2 | 51 (19.9 %) | 0.0 | 0.4 | 5.5 | 8.6 | 12.1 | 15.6 | 19.9 | 12.4 | 9649 | 6.93 | 8.8 | 19.2 | 48.5 | 23.1 | 0.4 | 19.9 / 0.0 / 80.1 |
| final | 120.1 | 1 (0.4 %) | 0.0 | 0.0 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 8.7 | 19799 | 1.99 | 0.7 | 9.8 | 71.2 | 18.1 | 0.2 | 0.4 / 94.1 / 5.5 |

stab3_nostall_s4, limit 9 000 decisions:

| checkpoint | M decisions | launches of 256 | by 8 h | by 12 h | median launch h | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 86 (33.6 %) | 0.0 | 20.7 | 11.6 | 3377 | 18.40 | 28.3 | 33.6 / 0.0 / 66.4 |
| s079 | 78.6 | 190 (74.2 %) | 1.6 | 71.9 | 9.4 | 3403 | 12.93 | 19.2 | 74.2 / 0.0 / 25.8 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | - | 8997 | 2.90 | 2.6 | 0.0 / 99.6 / 0.4 |
| best | 85.2 | 29 (11.3 %) | 0.4 | 8.6 | 10.2 | 8382 | 6.15 | 7.8 | 11.3 / 70.7 / 18.0 |
| final | 120.1 | 1 (0.4 %) | 0.0 | 0.4 | 8.7 | 8992 | 2.79 | 1.1 | 0.4 / 99.2 / 0.4 |

Training window of `stab3_nostall_s4` (`runs/stab3_nostall_s4/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.180 | 0.961 | 0.0129 |
| 21.0 | nan | nan | nan | nan | nan | nan | 0.185 | 0.997 | 0.0152 |
| 31.5 | 0.000 | 0.000 | 1.000 | 5503 | 20.01 | 13.1 | 0.235 | 0.995 | 0.0129 |
| 41.9 | 0.020 | 0.000 | 0.980 | 4234 | 19.92 | 16.9 | 0.251 | 0.998 | 0.0110 |
| 52.4 | 0.086 | 0.000 | 0.914 | 3590 | 19.53 | 19.6 | 0.286 | 0.996 | 0.0178 |
| 62.9 | 0.428 | 0.000 | 0.572 | 3430 | 16.18 | 17.0 | 0.238 | 0.996 | 0.0101 |
| 73.4 | 0.436 | 0.000 | 0.564 | 3409 | 15.57 | 16.4 | 0.264 | 0.997 | 0.0096 |
| 83.9 | 0.496 | 0.000 | 0.504 | 3412 | 15.08 | 15.9 | 0.189 | 0.996 | 0.0069 |
| 94.4 | 0.213 | 0.000 | 0.787 | 4392 | 18.02 | 14.8 | 0.039 | 0.999 | 0.0065 |
| 104.9 | 0.170 | 0.000 | 0.830 | 5323 | 18.47 | 12.5 | 0.007 | 0.999 | 0.0072 |
| 115.3 | 0.154 | 0.000 | 0.846 | 5709 | 18.62 | 11.7 | 0.004 | 0.999 | 0.0048 |
| 120.1 | 0.145 | 0.000 | 0.855 | 5950 | 18.72 | 11.3 | 0.003 | 0.999 | 0.0048 |

Measured: both runs collapse.  Seed 3 goes from 66.4 % at 78.6 M to 1.6 % at 104.9 M (phase 1b: 91.0 % at 104.9 M to 0.4 % at 120.1 M);
seed 4 from 74.2 % at 78.6 M to 0.0 % at 104.9 M (phase 1b: 58.6 % at 52.4 M to 6.2 % at 78.6 M).  The snapshots are 26 M apart, so the
timing is known to within one such window.  In the collapsed state the policy decides fast and does not wait: at 120.1 M seed 3 plays 19 758
decisions per game at 1.99 seconds each (WAIT 1.1 %, CRAFT 74.2 %) and seed 4 19 799 at 1.99 (WAIT 0.7 %, CRAFT 71.2 %), and 93.8 % and
94.1 % of the games end at the decision limit.  The end state of those evaluation games: a mean of 44.0 technologies and 0.8 rocket parts
(seed 3) and 42.0 and 0.4 (seed 4), against 37.4 and 0.4 and 41.1 and 0.0 for the phase 1b finals (`runs/stab_tools/techs2.py`).  The
best checkpoint is again a poor selector (`ckpt_best`, trainer's choice by window return: 83.6 % on seed 3, 19.9 % on seed 4 against
74.2 % at the 78.6 M snapshot).

The training window does not show the collapse.  At 120.1 M the logged window of seed 3 reads 0.635 launched, 4 662 decisions and 13.55 game
hours per episode, while fresh games give 0.8 % launched (seed 4: 0.145 against 0.4 %).  The reason is probably that without the stall rule
stuck games almost never end during training: the logged `episode/count` (my reading: episodes that ended in that update) is 39 to 137 per update from 47 M to 89 M and falls to 28 (94.4 M), 12 (104.9 M), 4 (115.3 M) and 0 (120.1 M) in seed 3 (seed 4: 34 to 119 from 47 M to 89 M, then 13 at 94.4 M and 0 to 3 after 110 M), so a window
of 512 episodes covers tens of millions of decisions and is made of games that ended early.  Inferred, not tested.  It means the training
log cannot be used to detect this collapse; the fresh-game evaluation can.

### 9.3 The stall-state probe

`runs/stab_tools/probe4.py` repeats the reviewer's probe of section 8.6 (my own implementation): 128 fresh games played with the
training reward (decision cost 0.01 included; this needs `build_env` without `evaluation=True`, which drops the cost), the stall rule off,
20 hours and 20 000 decisions, evaluation seed = run seed + 10 000; at the first moment 45 game minutes pass without progress by the trainer's
definition (`last_progress_t` in `macro_vec.py`) it records V(state) and then the discounted return (gamma 0.999 per 10 s) the same policy
collects until the game ends.  Outputs `runs/stab_tools/probe4_<run>__<tag>.json`, log `runs/stab3_probe.log`.

| run | checkpoint | M dec | games that reach a 45-minute stall | mean stall time (game h) | mean V at the stall | mean discounted return after | share launched after | decisions after | technologies at the end (of 47) | BUILD / CRAFT / MINE / WAIT % before | same after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stab2_comb_s3 | final (phase 1b, probe repeated) | 120.1 | 128 of 128 | 3.87 | +84.2 | -44.4 | 0.000 | 14765 | 37.4 | 44 / 30 / 23 / 2 | 45 / 29 / 25 / 1 |
| stab3_nostall_s3 | s105 | 104.9 | 126 of 128 | 5.95 | +60.0 | -54.4 | 0.024 | 13658 | 44.1 | 29 / 45 / 17 / 8 | 31 / 63 / 4 / 2 |
| stab3_nostall_s3 | final | 120.1 | 126 of 128 | 6.77 | +47.5 | -75.6 | 0.000 | 14243 | 44.0 | 20 / 51 / 25 / 3 | 14 / 83 / 2 / 1 |
| stab3_nostall_s3 | best | 85.2 | 59 of 128 | 6.96 | +78.2 | +67.5 | 0.763 | 1100 | 46.9 | 28 / 40 / 14 / 16 | 26 / 32 / 16 / 27 |
| stab3_nostall_s4 | s105 | 104.9 | 126 of 128 | 6.48 | +56.6 | -72.0 | 0.000 | 12423 | 42.4 | 23 / 59 / 14 / 3 | 22 / 74 / 3 / 1 |
| stab3_nostall_s4 | final | 120.1 | 121 of 128 | 6.68 | +45.2 | -68.8 | 0.000 | 11382 | 43.0 | 18 / 64 / 17 / 1 | 16 / 81 / 2 / 0 |

Measured: the probe on `stab2_comb_s3` final reproduces the reviewer's numbers (128 of 128 games stall, at 3.87 game hours against 3.81;
V +84.2 against +86.2; realised return -44.4 against -45.3; the technologies at the end, 37.4, mean 9.6 missing, are the reviewer's
11 missing of 47; the number of progress steps after the stall differs, 128 against 92, probably because of how I count them).  In
the four collapsed checkpoints without the stall rule, 121 to 126 of 128 games reach a 45-minute stall, later in game time (5.95 to 6.77
hours), the critic's value at that state is +45 to +60 and the realised return afterwards is -54 to -76, with no launch (2.4 % at seed 3,
104.9 M, none elsewhere).  The collapsed state differs from the phase 1b one in kind: after the stall these policies mostly craft (63 to 83 %) and almost
never mine (2 to 4 %), where `stab2_comb_s3` keeps building and mining (45 % BUILD, 25 % MINE), and they end with 42 to 44 technologies
rather than 37.  I did not identify which technologies are missing, so "the same production science stall" is neither confirmed nor excluded;
the counts and the action mix say it is not the same state.  The good checkpoint contrasts: `stab3_nostall_s3` best (85.2 M) reaches a
stall in 59 of 128 games, at 6.96 hours, with V +78.2 against a realised +67.5 and 76 % of those games launching afterwards.

### 9.4 What this does and does not show

* Two seeds, one run each, one evaluation per checkpoint: point results.  Both collapsed, and that is the whole evidence.
* The stall cut is not necessary for the collapse of seeds 3 and 4 (both collapsed again without it).  Whether it makes the collapse
  earlier or faster in phase 1b is not shown: the collapse came earlier in seed 4 with the rule (between 52 and 79 M, against 79 to 105 M
  without) and later in seed 3 (105 to 120 M, against 79 to 105 M), a difference of one 26 M window each way, in opposite directions, from
  single runs.
* The critic's overestimate at stuck states does not need the cut: +45 to +60 against -54 to -76 at four checkpoints trained without it.
  Why it arises is open.  A candidate, inferred and untested: without any cut the stuck games hardly ever end during training (section 9.2), so the
  realised outcome of a stuck game is almost never observed and the critic is corrected only through bootstrapped targets.  Whether the
  20-hour bootstrap plays the role of the stall cut: for these collapsed policies it cannot, by arithmetic, since 120 061 952 decisions over 4 096
  environments are about 29 300 decisions per environment for the whole run and a game at 1.99 seconds per decision needs about 36 000
  decisions to reach 20 hours; so no collapsed game reached the 20-hour cut in training.  (Earlier in training, at 15 to 18 seconds per decision,
  games did reach it: the window shares of section 9.2.)
* The drift (falling seconds per decision and WAIT share) is present again in both runs, so the stall cut is not what drives it either
  (section 8.6); what drives it is still open.
* It does not say whether the collapse persists beyond 120 M, which technologies are missing, or whether other seeds collapse.  The
  snapshots are 26 M apart.  Training was not repeated.
* The phase 1b statement that the mechanism is "supported for seed 3" (8.6) is withdrawn as a cause and kept as the description of the probe:
  stuck states exist, the critic is optimistic there, and the policy walks into them.

## 10. Phase 2: the repo owner's recipe, on four seeds, at 120 M and at his documented 200 M

**EXPLORATORY.**  Two sets of runs of the recipe of `docs/PPO.md` section 12, four seeds each, one run per seed.  Every table below is the
simulator (`--backend sim`) under virtual logistics, the default MDP plus his two forced masks (`--force-research`, `--force-launch`), sampled
actions, 256 fresh games per checkpoint (evaluation seed = run seed + 10 000), 20 000 decisions and 20 game hours, no stall rule, no `--logistics`,
no Factorio game.  A launch is a launch in the simulator by a policy plus those two mask rules, not an unassisted win.  Each cell is one run of
one seed, a point result.  The two sets are kept apart: 10.2 is **Skytlz's recipe truncated to our 120 M schedule (not his documented 200 M
recipe)** and is not a fair test of it, because the learning-rate and entropy schedules depend on `--total-steps` (a 120 M run finishes its decays earlier
than a 200 M run would).  10.4 is **his recipe as documented (200 M decisions)** and is the fair test of it.  Wall-clock figures are noisy (other agents
share the PC) and carry no conclusion.

Each launch share is from 256 games.  The 95 % binomial half-width of one evaluation is about +-6 points at 50 to 60 %, +-5 at 75 to 80 %, +-3.7 at 90 %, +-1.5 at 98 %.  A difference between two evaluations needs about 5 to 8 points to exceed evaluation noise alone; checkpoints of one run share the same 256 maps, so their differences are somewhat less noisy.  Training-run variation is not included.

### 10.1 What was run

Worktree `factorio-rl-stab2`, branch `stability-2`.  Training commit: `150c3bf` (`origin/Yunushans_Branch` at the time) for `stab4_owner_s1` to `s3` and
`stab4_owner200_s1`, and `cfa1682` (the same code plus these notes) for the others; the first line of each `runs/stab4_owner*.log` carries it.  Command,
as in section 12 with nothing else added (no stall rule, no decision cost):

`python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps T --run-name NAME --seed N --no-tensorboard --force-research --force-launch --max-steps 20000 --gamma 0.9995 --reward-cfg action_cost=0.002`

with T = 1.2e8 (`stab4_owner_s1` to `s3`, `s4b`) or 2.0e8 (`stab4_owner200_s1` to `s4`); spec fingerprint `ef959eda916d` (the default MDP is `55897a13be6c`).  Game
time limit: the default 12 hours in training.  Queues: `runs/stab_tools/queue4.ps1` with `tasks6.txt` (120 M), `queue5.ps1` with `tasks7.txt` (200 M, plus the compatibility check),
`watch6.ps1` with `tasks8.txt` (the seed 4 rerun); logs `runs/stab4_queue.log`, `runs/stab5_queue.log`, `runs/stab6_watch.log`.  Evaluator `runs/stab_tools/eval3.py`
(phase 1b's evaluation with the two masks as an argument).  Each run was checked to have reached its schedule: the last row of `runs/<run>/progress.csv` and the END line of
`runs/<run>.log` show 120 061 952 steps for `stab4_owner_s1` to `s3` and `s4b` (update 458) and 200 015 872 steps for `stab4_owner200_s1` to `s4` (update 763).

Evaluation outputs `runs/stab2_eval/<run>__<tag>.json` (tags `s052`, `s079`, `s105`, `s151` for the snapshots at 52.4, 78.6, 104.9 and 150.7 M, `best`, `final`, and
`best__off`, `final__off` for the masks off).  The older runs' files are in the main tree's `runs/stab2_eval/`.

**Abstraction: forced masks.**  While no research runs and a technology has every pack in stock only RESEARCH actions are valid, and while a rocket is ready LAUNCH is the
only valid action.  That is part of the evaluated system, and the earlier phases (1 to 1c) had neither rule.  The masks change nothing but the mask (same observation and actions),
so a checkpoint can also be evaluated with them off (`eval3.py ... off` builds the default MDP and loads the weights without the fingerprint check); those results are in
separate tables (10.3 and 10.5).

**The seed 4 cut.**  The first seed 4 run of the 120 M set (`stab4_owner_s4`) ended at update 212 (55.57 M decisions) with no END line and no traceback, probably stopped by an unrelated process kill on the
machine at about 00:25 (reported to me, not proven); its files (`runs/stab2_eval/stab4_owner_s4__*.json`, all the 52.4 M checkpoint, 10.2 % launched) are not used below.  It was rerun in full as
`stab4_owner_s4b` (same seed and recipe), and the tables use that run.  The two runs are identical up to 55.6 M (all 212 training-window rows of `stab4_owner_s4` equal the first 212 of `stab4_owner_s4b` on the columns I compared, and the 52.4 M evaluations are identical at 10.2 %), consistent with an external stop, not proof.

### 10.2 Set A: his recipe truncated to our 120 M schedule (not his documented 200 M recipe)

Forced research and launch ON.  Launched of 256 games per row.

**stab4_owner_s1**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner_s1__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 21 (8.2 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 1.6 | 8.2 | 17.6 | 13673 | 5.20 | 7.7 | 15.7 | 48.3 | 28.0 | 0.3 | 8.2 / 6.2 / 85.5 |
| s079 | 78.6 | 186 (72.7 %) | 0.0 | 0.0 | 24.2 | 54.3 | 67.2 | 71.5 | 72.7 | 10.7 | 6142 | 7.92 | 12.1 | 15.2 | 47.3 | 24.6 | 0.7 | 72.7 / 2.0 / 25.4 |
| s105 | 104.9 | 202 (78.9 %) | 0.0 | 0.0 | 6.6 | 39.5 | 66.4 | 76.2 | 78.9 | 12.0 | 5680 | 8.75 | 10.6 | 26.7 | 42.6 | 19.3 | 0.8 | 78.9 / 0.8 / 20.3 |
| best | 98.3 | 179 (69.9 %) | 0.0 | 0.0 | 4.3 | 34.8 | 58.2 | 68.0 | 69.9 | 12.0 | 6517 | 8.08 | 10.0 | 26.1 | 42.7 | 20.6 | 0.7 | 69.9 / 0.4 / 29.7 |
| final | 120.1 | 130 (50.8 %) | 0.0 | 0.0 | 12.1 | 41.0 | 48.0 | 48.4 | 50.8 | 10.7 | 11251 | 4.75 | 3.7 | 25.3 | 53.8 | 16.9 | 0.3 | 50.8 / 27.3 / 21.9 |

Training window of `stab4_owner_s1` (`runs/stab4_owner_s1/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.234 | 0.965 | 0.0123 |
| 21.0 | 0.000 | 0.000 | 1.000 | 2672 | 12.01 | 16.2 | 0.236 | 0.997 | 0.0220 |
| 31.5 | 0.000 | 0.000 | 1.000 | 2484 | 12.01 | 17.4 | 0.252 | 0.998 | 0.0132 |
| 41.9 | 0.000 | 0.000 | 1.000 | 3148 | 12.00 | 13.7 | 0.166 | 0.999 | 0.0163 |
| 52.4 | 0.000 | 0.000 | 1.000 | 3901 | 12.00 | 11.1 | 0.142 | 1.000 | 0.0115 |
| 62.9 | 0.000 | 0.000 | 1.000 | 4373 | 12.00 | 9.9 | 0.153 | 1.000 | 0.0105 |
| 73.4 | 0.031 | 0.000 | 0.969 | 4545 | 11.99 | 9.5 | 0.155 | 0.999 | 0.0102 |
| 83.9 | 0.559 | 0.000 | 0.441 | 3929 | 11.29 | 10.3 | 0.115 | 0.998 | 0.0106 |
| 94.4 | 0.752 | 0.000 | 0.248 | 3659 | 10.41 | 10.2 | 0.131 | 0.994 | 0.0109 |
| 104.9 | 0.508 | 0.000 | 0.492 | 4191 | 11.08 | 9.5 | 0.158 | 0.997 | 0.0077 |
| 115.3 | 0.434 | 0.000 | 0.566 | 4570 | 11.39 | 9.0 | 0.094 | 0.998 | 0.0062 |
| 120.1 | 0.568 | 0.000 | 0.432 | 4752 | 11.01 | 8.3 | 0.093 | 0.998 | 0.0046 |

**stab4_owner_s2**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner_s2__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 147 (57.4 %) | 0.0 | 0.0 | 30.5 | 52.0 | 56.2 | 57.4 | 57.4 | 9.9 | 7110 | 7.28 | 10.9 | 18.8 | 33.7 | 36.0 | 0.6 | 57.4 / 0.0 / 42.6 |
| s079 | 78.6 | 212 (82.8 %) | 0.0 | 0.0 | 29.3 | 72.7 | 81.6 | 82.4 | 82.8 | 10.5 | 4513 | 9.80 | 14.3 | 19.1 | 33.5 | 32.1 | 1.0 | 82.8 / 0.0 / 17.2 |
| s105 | 104.9 | 206 (80.5 %) | 0.0 | 4.3 | 52.0 | 75.0 | 78.1 | 79.7 | 80.5 | 9.3 | 8999 | 4.45 | 4.2 | 15.8 | 42.5 | 37.0 | 0.5 | 80.5 / 11.7 / 7.8 |
| best | 72.1 | 205 (80.1 %) | 0.0 | 0.0 | 13.3 | 65.6 | 79.3 | 80.1 | 80.1 | 10.9 | 4902 | 9.39 | 13.4 | 16.5 | 34.1 | 35.0 | 0.9 | 80.1 / 0.4 / 19.5 |
| final | 120.1 | 211 (82.4 %) | 0.0 | 2.7 | 35.9 | 68.4 | 78.5 | 81.2 | 82.4 | 10.3 | 10129 | 4.25 | 4.0 | 20.5 | 38.0 | 37.1 | 0.4 | 82.4 / 7.4 / 10.2 |

Training window of `stab4_owner_s2` (`runs/stab4_owner_s2/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.155 | 0.965 | 0.0136 |
| 21.0 | 0.000 | 0.000 | 1.000 | 3595 | 12.01 | 12.0 | 0.178 | 0.997 | 0.0139 |
| 31.5 | 0.000 | 0.000 | 1.000 | 4408 | 12.00 | 9.8 | 0.161 | 0.997 | 0.0116 |
| 41.9 | 0.000 | 0.000 | 1.000 | 4414 | 12.00 | 9.8 | 0.150 | 0.999 | 0.0120 |
| 52.4 | 0.039 | 0.000 | 0.961 | 4534 | 11.98 | 9.5 | 0.131 | 0.999 | 0.0149 |
| 62.9 | 0.441 | 0.000 | 0.559 | 3773 | 11.17 | 10.7 | 0.164 | 0.998 | 0.0100 |
| 73.4 | 0.756 | 0.000 | 0.244 | 3289 | 10.18 | 11.1 | 0.162 | 0.999 | 0.0098 |
| 83.9 | 0.723 | 0.000 | 0.277 | 3585 | 10.72 | 10.8 | 0.127 | 0.999 | 0.0112 |
| 94.4 | 0.621 | 0.000 | 0.379 | 4337 | 10.67 | 8.9 | 0.083 | 0.999 | 0.0082 |
| 104.9 | 0.729 | 0.000 | 0.271 | 5325 | 10.49 | 7.1 | 0.039 | 0.999 | 0.0067 |
| 115.3 | 0.623 | 0.000 | 0.377 | 6712 | 10.52 | 5.6 | 0.038 | 1.000 | 0.0055 |
| 120.1 | 0.609 | 0.000 | 0.391 | 7258 | 10.52 | 5.2 | 0.028 | 0.999 | 0.0060 |

**stab4_owner_s3**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner_s3__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 165 (64.5 %) | 0.0 | 0.0 | 10.9 | 55.5 | 64.5 | 64.5 | 64.5 | 10.6 | 6217 | 8.15 | 11.9 | 15.2 | 36.0 | 36.3 | 0.7 | 64.5 / 0.0 / 35.5 |
| s079 | 78.6 | 201 (78.5 %) | 0.0 | 0.0 | 1.2 | 35.5 | 64.8 | 75.4 | 78.5 | 12.2 | 5637 | 9.01 | 12.4 | 22.8 | 37.3 | 26.7 | 0.8 | 78.5 / 0.0 / 21.5 |
| s105 | 104.9 | 232 (90.6 %) | 0.0 | 0.0 | 32.4 | 58.2 | 76.2 | 84.4 | 90.6 | 10.8 | 5558 | 8.00 | 8.4 | 31.3 | 32.3 | 27.2 | 0.8 | 90.6 / 0.0 / 9.4 |
| best | 118.0 | 234 (91.4 %) | 0.0 | 2.3 | 42.2 | 67.6 | 82.0 | 88.7 | 91.4 | 10.2 | 7403 | 5.66 | 3.6 | 34.1 | 27.3 | 34.3 | 0.6 | 91.4 / 0.0 / 8.6 |
| final | 120.1 | 235 (91.8 %) | 0.0 | 2.0 | 43.0 | 67.6 | 81.6 | 89.1 | 91.8 | 10.4 | 7645 | 5.46 | 3.7 | 33.8 | 27.6 | 34.4 | 0.6 | 91.8 / 0.0 / 8.2 |

Training window of `stab4_owner_s3` (`runs/stab4_owner_s3/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.149 | 0.969 | 0.0120 |
| 21.0 | 0.000 | 0.000 | 1.000 | 3359 | 12.01 | 12.9 | 0.195 | 0.996 | 0.0175 |
| 31.5 | 0.000 | 0.000 | 1.000 | 2784 | 12.01 | 15.5 | 0.290 | 0.998 | 0.0201 |
| 41.9 | 0.002 | 0.000 | 0.998 | 2909 | 12.00 | 14.9 | 0.191 | 0.999 | 0.0124 |
| 52.4 | 0.268 | 0.000 | 0.732 | 3161 | 11.79 | 13.4 | 0.176 | 0.997 | 0.0129 |
| 62.9 | 0.541 | 0.000 | 0.459 | 3312 | 11.12 | 12.1 | 0.145 | 0.998 | 0.0102 |
| 73.4 | 0.588 | 0.000 | 0.412 | 3522 | 11.11 | 11.4 | 0.194 | 0.998 | 0.0092 |
| 83.9 | 0.428 | 0.000 | 0.572 | 3820 | 11.47 | 10.8 | 0.115 | 0.998 | 0.0083 |
| 94.4 | 0.703 | 0.000 | 0.297 | 4192 | 10.78 | 9.3 | 0.113 | 0.998 | 0.0085 |
| 104.9 | 0.566 | 0.000 | 0.434 | 5021 | 10.92 | 7.8 | 0.084 | 0.998 | 0.0075 |
| 115.3 | 0.705 | 0.000 | 0.295 | 5345 | 10.39 | 7.0 | 0.042 | 0.999 | 0.0066 |
| 120.1 | 0.643 | 0.000 | 0.357 | 5798 | 10.56 | 6.6 | 0.031 | 0.999 | 0.0056 |

**stab4_owner_s4b**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner_s4b__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 26 (10.2 %) | 0.0 | 0.0 | 0.0 | 1.6 | 6.2 | 9.8 | 10.2 | 13.4 | 14263 | 4.86 | 3.9 | 20.8 | 57.4 | 17.6 | 0.3 | 10.2 / 6.6 / 83.2 |
| s079 | 78.6 | 180 (70.3 %) | 0.0 | 0.0 | 0.0 | 9.4 | 46.9 | 66.8 | 70.3 | 13.3 | 7184 | 7.74 | 8.2 | 33.3 | 44.7 | 13.1 | 0.6 | 70.3 / 0.0 / 29.7 |
| s105 | 104.9 | 232 (90.6 %) | 0.0 | 0.0 | 6.2 | 59.8 | 82.4 | 89.1 | 90.6 | 11.4 | 4645 | 9.67 | 11.6 | 32.7 | 40.9 | 13.9 | 0.9 | 90.6 / 0.0 / 9.4 |
| best | 104.9 | 232 (90.6 %) | 0.0 | 0.0 | 6.2 | 59.8 | 82.4 | 89.1 | 90.6 | 11.4 | 4645 | 9.67 | 11.6 | 32.7 | 40.9 | 13.9 | 0.9 | 90.6 / 0.0 / 9.4 |
| final | 120.1 | 232 (90.6 %) | 0.0 | 0.0 | 9.8 | 51.2 | 82.4 | 89.1 | 90.6 | 11.7 | 3925 | 11.61 | 14.2 | 35.4 | 32.0 | 17.3 | 1.1 | 90.6 / 0.0 / 9.4 |

Training window of `stab4_owner_s4b` (`runs/stab4_owner_s4b/progress.csv`, every 40th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 10.5 | nan | nan | nan | nan | nan | nan | 0.200 | 0.964 | 0.0115 |
| 21.0 | 0.000 | 0.000 | 1.000 | 3362 | 12.01 | 12.9 | 0.207 | 0.997 | 0.0349 |
| 31.5 | 0.000 | 0.000 | 1.000 | 3167 | 12.01 | 13.6 | 0.216 | 0.998 | 0.0162 |
| 41.9 | 0.000 | 0.000 | 1.000 | 4096 | 12.00 | 10.6 | 0.134 | 0.999 | 0.0114 |
| 52.4 | 0.002 | 0.000 | 0.998 | 4297 | 12.00 | 10.1 | 0.086 | 0.999 | 0.0104 |
| 62.9 | 0.002 | 0.000 | 0.998 | 5070 | 12.00 | 8.5 | 0.082 | 1.000 | 0.0103 |
| 73.4 | 0.006 | 0.000 | 0.994 | 5521 | 12.00 | 7.8 | 0.098 | 1.000 | 0.0103 |
| 83.9 | 0.111 | 0.000 | 0.889 | 5427 | 11.94 | 7.9 | 0.121 | 0.999 | 0.0099 |
| 94.4 | 0.244 | 0.000 | 0.756 | 4327 | 11.79 | 9.8 | 0.156 | 0.998 | 0.0077 |
| 104.9 | 0.609 | 0.000 | 0.391 | 3807 | 11.29 | 10.7 | 0.128 | 0.997 | 0.0062 |
| 115.3 | 0.586 | 0.000 | 0.414 | 3518 | 11.21 | 11.5 | 0.159 | 0.999 | 0.0049 |
| 120.1 | 0.547 | 0.000 | 0.453 | 3613 | 11.39 | 11.3 | 0.156 | 0.998 | 0.0054 |


### 10.3 Set A with the forced masks off

Forced masks OFF, default MDP (`55897a13be6c`), weights trained under `ef959eda916d`; 256 games per row, same settings.

| run | checkpoint | M decisions | launches of 256 | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|
| stab4_owner_s1 | best off | 98.3 | 0 (0.0 %) | 17606 | 4.05 | 9.2 | 0.0 / 19.9 / 80.1 |
| stab4_owner_s1 | final off | 120.1 | 0 (0.0 %) | 19609 | 3.15 | 7.7 | 0.0 / 75.0 / 25.0 |
| stab4_owner_s2 | best off | 72.1 | 0 (0.0 %) | 18901 | 3.71 | 2.8 | 0.0 / 42.6 / 57.4 |
| stab4_owner_s2 | final off | 120.1 | 0 (0.0 %) | 20000 | 2.49 | 0.4 | 0.0 / 100.0 / 0.0 |
| stab4_owner_s3 | best off | 118.0 | 0 (0.0 %) | 20000 | 2.48 | 0.7 | 0.0 / 100.0 / 0.0 |
| stab4_owner_s3 | final off | 120.1 | 0 (0.0 %) | 20000 | 2.47 | 0.6 | 0.0 / 100.0 / 0.0 |
| stab4_owner_s4b | best off | 104.9 | 0 (0.0 %) | 19048 | 3.72 | 2.0 | 0.0 / 34.4 / 65.6 |
| stab4_owner_s4b | final off | 120.1 | 0 (0.0 %) | 19936 | 3.01 | 1.2 | 0.0 / 93.0 / 7.0 |

Files `runs/stab2_eval/<run>__{best,final}__off.json`; forced masks OFF, 256 games per row (games that reach both limits together, within 0.01 h, are counted as time).


### 10.4 Set B: his recipe as documented, 200 M decisions (the fair test)

Forced research and launch ON.  Launched of 256 games per row.

**stab4_owner200_s1**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner200_s1__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 4 (1.6 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 1.6 | 16.7 | 12290 | 5.84 | 7.0 | 18.5 | 50.8 | 23.4 | 0.3 | 1.6 / 0.0 / 98.4 |
| s079 | 78.6 | 190 (74.2 %) | 0.0 | 0.0 | 16.8 | 49.2 | 67.2 | 73.0 | 74.2 | 11.2 | 6228 | 7.84 | 10.8 | 19.5 | 35.7 | 33.3 | 0.7 | 74.2 / 3.1 / 22.7 |
| s105 | 104.9 | 232 (90.6 %) | 0.0 | 0.0 | 10.2 | 63.7 | 87.1 | 89.8 | 90.6 | 11.2 | 4116 | 10.73 | 16.4 | 21.6 | 39.3 | 21.6 | 1.0 | 90.6 / 0.0 / 9.4 |
| s151 | 150.7 | 248 (96.9 %) | 0.0 | 42.2 | 81.2 | 93.0 | 96.9 | 96.9 | 96.9 | 8.4 | 3728 | 8.61 | 11.6 | 30.5 | 34.1 | 22.6 | 1.2 | 96.9 / 0.0 / 3.1 |
| best | 157.3 | 252 (98.4 %) | 0.4 | 44.5 | 83.6 | 95.7 | 97.7 | 97.7 | 98.4 | 8.3 | 4041 | 7.73 | 9.1 | 32.5 | 35.1 | 22.2 | 1.1 | 98.4 / 0.0 / 1.6 |
| final | 200.0 | 252 (98.4 %) | 3.1 | 43.0 | 78.5 | 95.3 | 97.7 | 98.0 | 98.4 | 8.4 | 5628 | 5.62 | 4.9 | 38.4 | 35.8 | 20.1 | 0.8 | 98.4 / 0.0 / 1.6 |

**stab4_owner200_s2**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner200_s2__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 15935 | 4.49 | 3.6 | 22.1 | 51.3 | 22.8 | 0.3 | 0.0 / 10.2 / 89.8 |
| s079 | 78.6 | 51 (19.9 %) | 0.0 | 0.0 | 0.0 | 2.0 | 6.2 | 13.7 | 19.9 | 15.3 | 16314 | 4.04 | 4.7 | 18.8 | 61.2 | 15.0 | 0.3 | 19.9 / 38.7 / 41.4 |
| s105 | 104.9 | 185 (72.3 %) | 0.0 | 0.0 | 3.9 | 27.7 | 60.2 | 71.5 | 72.3 | 12.5 | 9670 | 5.39 | 8.0 | 23.6 | 51.7 | 16.3 | 0.4 | 72.3 / 8.2 / 19.5 |
| s151 | 150.7 | 251 (98.0 %) | 0.0 | 0.0 | 81.6 | 98.0 | 98.0 | 98.0 | 98.0 | 9.2 | 2783 | 12.36 | 18.7 | 18.5 | 36.9 | 24.3 | 1.5 | 98.0 / 0.4 / 1.6 |
| best | 183.5 | 256 (100.0 %) | 0.8 | 78.5 | 99.2 | 100.0 | 100.0 | 100.0 | 100.0 | 7.0 | 2673 | 9.85 | 14.1 | 17.6 | 35.9 | 30.8 | 1.6 | 100.0 / 0.0 / 0.0 |
| final | 200.0 | 256 (100.0 %) | 3.5 | 68.0 | 93.4 | 100.0 | 100.0 | 100.0 | 100.0 | 7.3 | 4016 | 6.80 | 7.5 | 31.8 | 36.6 | 23.1 | 1.1 | 100.0 / 0.0 / 0.0 |

**stab4_owner200_s3**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner200_s3__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 10704 | 6.73 | 12.8 | 15.0 | 42.9 | 28.9 | 0.4 | 0.0 / 0.0 / 100.0 |
| s079 | 78.6 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 16944 | 4.11 | 4.9 | 14.4 | 58.3 | 22.2 | 0.3 | 0.0 / 37.1 / 62.9 |
| s105 | 104.9 | 0 (0.0 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 19648 | 2.66 | 3.2 | 9.3 | 70.4 | 16.9 | 0.2 | 0.0 / 89.8 / 10.2 |
| s151 | 150.7 | 117 (45.7 %) | 0.0 | 0.0 | 1.6 | 19.5 | 38.7 | 44.9 | 45.7 | 12.3 | 16602 | 2.93 | 3.5 | 19.3 | 62.1 | 14.8 | 0.2 | 45.7 / 51.2 / 3.1 |
| best | 196.6 | 201 (78.5 %) | 0.0 | 0.0 | 1.6 | 12.9 | 44.1 | 65.6 | 78.5 | 13.7 | 15113 | 3.43 | 6.3 | 22.7 | 59.9 | 10.8 | 0.3 | 78.5 / 16.0 / 5.5 |
| final | 200.0 | 196 (76.6 %) | 0.0 | 0.0 | 4.7 | 25.4 | 50.4 | 70.7 | 76.6 | 13.3 | 14621 | 3.27 | 5.9 | 21.3 | 60.3 | 12.3 | 0.3 | 76.6 / 18.4 / 5.1 |

**stab4_owner200_s4**, forced research and launch ON, one run, 256 games per row (`runs/stab2_eval/stab4_owner200_s4__<tag>.json`):

| checkpoint | M decisions | launches of 256 | by 6 h | by 8 h | by 10 h | by 12 h | by 14 h | by 16 h | by 20 h | median launch h | decisions per game | s/dec | WAIT % | MINE % | CRAFT % | BUILD % | RESEARCH % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s052 | 52.4 | 2 (0.8 %) | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.4 | 0.8 | 14.7 | 14296 | 5.02 | 6.0 | 19.2 | 41.8 | 32.6 | 0.3 | 0.8 / 0.8 / 98.4 |
| s079 | 78.6 | 180 (70.3 %) | 0.0 | 0.0 | 30.5 | 54.3 | 65.2 | 69.5 | 70.3 | 10.3 | 8265 | 5.68 | 8.3 | 15.8 | 42.8 | 32.6 | 0.5 | 70.3 / 13.7 / 16.0 |
| s105 | 104.9 | 240 (93.8 %) | 0.0 | 0.0 | 9.0 | 64.1 | 89.8 | 93.0 | 93.8 | 11.4 | 3903 | 11.14 | 17.2 | 11.3 | 44.3 | 26.1 | 1.1 | 93.8 / 0.0 / 6.2 |
| s151 | 150.7 | 254 (99.2 %) | 1.6 | 72.7 | 98.0 | 99.2 | 99.2 | 99.2 | 99.2 | 7.1 | 2624 | 10.32 | 15.0 | 17.3 | 27.1 | 38.9 | 1.6 | 99.2 / 0.4 / 0.4 |
| best | 150.7 | 254 (99.2 %) | 1.6 | 72.7 | 98.0 | 99.2 | 99.2 | 99.2 | 99.2 | 7.1 | 2624 | 10.32 | 15.0 | 17.3 | 27.1 | 38.9 | 1.6 | 99.2 / 0.4 / 0.4 |
| final | 200.0 | 157 (61.3 %) | 0.0 | 24.6 | 38.7 | 48.4 | 57.0 | 61.3 | 61.3 | 8.8 | 14333 | 2.66 | 0.6 | 19.5 | 69.6 | 10.0 | 0.3 | 61.3 / 38.7 / 0.0 |


Training window (`runs/<run>/progress.csv`) of the same runs, as logged by the trainer:

Training window of `stab4_owner200_s1` (`runs/stab4_owner200_s1/progress.csv`, every 100th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 26.2 | 0.000 | 0.000 | 1.000 | 2818 | 12.01 | 15.3 | 0.304 | 0.998 | 0.0146 |
| 52.4 | 0.000 | 0.000 | 1.000 | 3530 | 12.00 | 12.2 | 0.158 | 0.999 | 0.0113 |
| 78.6 | 0.395 | 0.000 | 0.605 | 3376 | 11.56 | 12.3 | 0.143 | 0.997 | 0.0125 |
| 104.9 | 0.488 | 0.000 | 0.512 | 3521 | 11.51 | 11.8 | 0.194 | 0.999 | 0.0133 |
| 131.1 | 0.877 | 0.000 | 0.123 | 3124 | 9.98 | 11.5 | 0.183 | 0.999 | 0.0103 |
| 157.3 | 0.982 | 0.000 | 0.018 | 3194 | 8.21 | 9.2 | 0.103 | 0.999 | 0.0086 |
| 183.5 | 0.961 | 0.000 | 0.039 | 4392 | 8.48 | 6.9 | 0.069 | 0.999 | 0.0077 |
| 200.0 | 0.955 | 0.000 | 0.045 | 4879 | 8.63 | 6.4 | 0.063 | 0.999 | 0.0049 |

Training window of `stab4_owner200_s2` (`runs/stab4_owner200_s2/progress.csv`, every 100th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 26.2 | 0.000 | 0.000 | 1.000 | 2335 | 12.01 | 18.5 | 0.285 | 0.998 | 0.0141 |
| 52.4 | 0.000 | 0.000 | 1.000 | 4959 | 12.00 | 8.7 | 0.077 | 1.000 | 0.0147 |
| 78.6 | 0.000 | 0.000 | 1.000 | 6294 | 12.00 | 6.9 | 0.101 | 1.000 | 0.0103 |
| 104.9 | 0.426 | 0.000 | 0.574 | 6863 | 11.43 | 6.0 | 0.082 | 0.998 | 0.0100 |
| 131.1 | 0.504 | 0.000 | 0.496 | 4832 | 11.39 | 8.5 | 0.153 | 0.998 | 0.0091 |
| 157.3 | 0.947 | 0.000 | 0.053 | 2798 | 9.62 | 12.4 | 0.210 | 0.998 | 0.0070 |
| 183.5 | 0.990 | 0.000 | 0.010 | 2556 | 7.62 | 10.7 | 0.144 | 0.999 | 0.0080 |
| 200.0 | 0.992 | 0.000 | 0.008 | 3167 | 7.44 | 8.5 | 0.079 | 0.999 | 0.0047 |

Training window of `stab4_owner200_s3` (`runs/stab4_owner200_s3/progress.csv`, every 100th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 26.2 | 0.000 | 0.000 | 1.000 | 3672 | 12.01 | 11.8 | 0.243 | 0.998 | 0.0140 |
| 52.4 | 0.000 | 0.000 | 1.000 | 3629 | 12.00 | 11.9 | 0.246 | 0.999 | 0.0119 |
| 78.6 | 0.000 | 0.000 | 1.000 | 5442 | 12.00 | 7.9 | 0.080 | 1.000 | 0.0109 |
| 104.9 | 0.000 | 0.000 | 1.000 | 8953 | 12.00 | 4.8 | 0.038 | 1.000 | 0.0114 |
| 131.1 | 0.002 | 0.000 | 0.998 | 13194 | 12.00 | 3.3 | 0.037 | 1.000 | 0.0089 |
| 157.3 | 0.086 | 0.000 | 0.914 | 14351 | 11.90 | 3.0 | 0.034 | 1.000 | 0.0093 |
| 183.5 | 0.404 | 0.000 | 0.596 | 10769 | 11.48 | 3.8 | 0.031 | 0.998 | 0.0071 |
| 200.0 | 0.537 | 0.000 | 0.463 | 10930 | 11.36 | 3.7 | 0.049 | 0.999 | 0.0048 |

Training window of `stab4_owner200_s4` (`runs/stab4_owner200_s4/progress.csv`, every 100th update and the last; window = last 512 episodes):

| M decisions | launched | stalled | game-time or decision limit | decisions per episode | game hours | s/dec | WAIT share | explained var | approx KL |
|---|---|---|---|---|---|---|---|---|---|
| 26.2 | 0.000 | 0.000 | 1.000 | 2061 | 12.01 | 21.0 | 0.347 | 0.997 | 0.0156 |
| 52.4 | 0.000 | 0.000 | 1.000 | 4612 | 12.00 | 9.4 | 0.076 | 1.000 | 0.0114 |
| 78.6 | 0.123 | 0.000 | 0.877 | 5828 | 11.81 | 7.3 | 0.090 | 0.998 | 0.0106 |
| 104.9 | 0.693 | 0.000 | 0.307 | 3396 | 11.00 | 11.7 | 0.207 | 0.998 | 0.0098 |
| 131.1 | 0.955 | 0.000 | 0.045 | 2583 | 9.14 | 12.7 | 0.190 | 0.999 | 0.0092 |
| 157.3 | 0.986 | 0.000 | 0.014 | 2585 | 7.34 | 10.2 | 0.118 | 0.999 | 0.0086 |
| 183.5 | 0.977 | 0.000 | 0.023 | 4342 | 7.88 | 6.5 | 0.035 | 1.000 | 0.0084 |
| 200.0 | 0.947 | 0.000 | 0.053 | 5917 | 8.59 | 5.2 | 0.015 | 0.999 | 0.0043 |


### 10.5 Set B with the forced masks off

Forced masks OFF, default MDP, same weights and games as 10.4.

| run | checkpoint | M decisions | launches of 256 | decisions per game | s/dec | WAIT % | ended by launch / decision limit / game-time limit % |
|---|---|---|---|---|---|---|---|
| stab4_owner200_s1 | best off | 157.3 | 0 (0.0 %) | 20000 | 1.85 | 0.7 | 0.0 / 100.0 / 0.0 |
| stab4_owner200_s1 | final off | 200.0 | 0 (0.0 %) | 20000 | 1.55 | 0.4 | 0.0 / 100.0 / 0.0 |
| stab4_owner200_s2 | best off | 183.5 | 0 (0.0 %) | 20000 | 2.48 | 0.4 | 0.0 / 100.0 / 0.0 |
| stab4_owner200_s2 | final off | 200.0 | 0 (0.0 %) | 19892 | 2.70 | 0.5 | 0.0 / 92.6 / 7.4 |
| stab4_owner200_s3 | best off | 196.6 | 0 (0.0 %) | 20000 | 1.54 | 1.1 | 0.0 / 100.0 / 0.0 |
| stab4_owner200_s3 | final off | 200.0 | 0 (0.0 %) | 20000 | 1.39 | 0.9 | 0.0 / 100.0 / 0.0 |
| stab4_owner200_s4 | best off | 150.7 | 0 (0.0 %) | 19968 | 1.44 | 0.8 | 0.0 / 98.8 / 1.2 |
| stab4_owner200_s4 | final off | 200.0 | 0 (0.0 %) | 20000 | 1.27 | 0.1 | 0.0 / 100.0 / 0.0 |

Files `runs/stab2_eval/<run>__{best,final}__off.json`; forced masks OFF, 256 games per row (games that reach both limits together, within 0.01 h, are counted as time).


### 10.6 Next to our own recipes, and next to his reported figures

Share launched of 256 games at 20 000 decisions and 20 hours, final / best checkpoint, one run per cell (`runs/stab2_eval/` of the two trees; "-" = not run).  The first five recipes had no
forced masks; the last two columns are with them ON.

| seed | baseline | ms20k | dec01 | comb (1b) | nostall (1c) | owner 120 M, masks ON | owner 200 M, masks ON |
|---|---|---|---|---|---|---|---|
| 1 | 14.8 / 2.3 | 82.0 / 86.3 | 16.0 / 79.3 | 77.7 / 94.1 | - / - | 50.8 / 69.9 | 98.4 / 98.4 |
| 2 | 60.2 / 57.4 | 56.6 / 59.8 | 94.1 / - | 97.7 / 94.9 | - / - | 82.4 / 80.1 | 100.0 / 100.0 |
| 3 | - / - | - / - | - / - | 0.4 / 91.4 | 0.8 / 83.6 | 91.8 / 91.4 | 76.6 / 78.5 |
| 4 | - / - | - / - | - / - | 0.0 / 58.6 | 0.4 / 19.9 | 90.6 / 90.6 | 61.3 / 99.2 |

Cells are final / best checkpoint, percent of 256 games launched.  Owner seed 4 at 120 M is the rerun `stab4_owner_s4b`.


Drop from the highest-launching evaluated checkpoint of a run (any of its snapshots, best or final) to its final checkpoint, in percentage points of 256 games:

| recipe | seed | highest checkpoint (tag, M decisions) | share there | final share | drop (points) |
|---|---|---|---|---|---|
| baseline | 1 | final (120.1) | 14.8 | 14.8 | 0.0 |
| baseline | 2 | final (120.1) | 60.2 | 60.2 | 0.0 |
| ms20k | 1 | best (111.4) | 86.3 | 82.0 | 4.3 |
| ms20k | 2 | best (118.0) | 59.8 | 56.6 | 3.1 |
| dec01 | 1 | best (98.3) | 79.3 | 16.0 | 63.3 |
| dec01 | 2 | final (120.1) | 94.1 | 94.1 | 0.0 |
| comb (1b) | 1 | best (85.2) | 94.1 | 77.7 | 16.4 |
| comb (1b) | 2 | final (120.1) | 97.7 | 97.7 | 0.0 |
| comb (1b) | 3 | best (85.2) | 91.4 | 0.4 | 91.0 |
| comb (1b) | 4 | best (52.4) | 58.6 | 0.0 | 58.6 |
| nostall (1c) | 3 | best (85.2) | 83.6 | 0.8 | 82.8 |
| nostall (1c) | 4 | s079 (78.6) | 74.2 | 0.4 | 73.8 |
| owner 120 M, masks ON | 1 | s105 (104.9) | 78.9 | 50.8 | 28.1 |
| owner 120 M, masks ON | 2 | s079 (78.6) | 82.8 | 82.4 | 0.4 |
| owner 120 M, masks ON | 3 | final (120.1) | 91.8 | 91.8 | 0.0 |
| owner 120 M, masks ON | 4 | best (104.9) | 90.6 | 90.6 | 0.0 |
| owner 200 M, masks ON | 1 | best (157.3) | 98.4 | 98.4 | 0.0 |
| owner 200 M, masks ON | 2 | best (183.5) | 100.0 | 100.0 | 0.0 |
| owner 200 M, masks ON | 3 | best (196.6) | 78.5 | 76.6 | 2.0 |
| owner 200 M, masks ON | 4 | best (150.7) | 99.2 | 61.3 | 37.9 |

Rows exist only for runs with a final evaluation.  The 120 M and 200 M owner runs have snapshots at 52.4, 78.6 and 104.9 M (and 150.7 M at 200 M); the older runs have the snapshots they were evaluated at in phases 1 to 1c.  The highest checkpoint is chosen on these same evaluation games, from 2 to 6 checkpoints depending on the run, so its share is biased up and drops are slightly overstated, more for runs with more evaluated checkpoints (the owner runs).


His reported figures for the same four seeds at 200 M (`docs/PPO.md` section 12, his machine; I did not re-measure them) are 91.4 %, 97.7 %, 92.6 % and 98.4 % launched.  Next to them, our set B final
checkpoints, by 12 game hours and at the 20-hour limit (`runs/stab2_eval/stab4_owner200_sN__final.json`):

| seed | his figure at 200 M (%) | ours, by 12 h (%) | ours, at the 20 h limit (%) |
|---|---|---|---|
| 1 | 91.4 | 95.3 | 98.4 |
| 2 | 97.7 | 100.0 | 100.0 |
| 3 | 92.6 | 25.4 | 76.6 |
| 4 | 98.4 | 48.4 | 61.3 |

One run per seed, 256 games, simulator, virtual logistics, forced masks ON on our side.  The comparison is not like-for-like: the training runs are independent draws even at the same seed (another machine; he reports one seed giving 98.4 % and 46.9 % under two settings that should not have mattered), and his seeds 1 to 3 were trained before LAUNCH was given precedence over forced research while ours all have it (`factorio_rl/spec.py` line 1254).  The evaluation limits are comparable only in the 'by 12 h' column.


### 10.7 What this shows and does not show

Measured, four seeds and one run each.  At 200 M, three of four seeds hold their highest level to the end: seed 1 (98.4 % at its best, 157.3 M, and at 200 M), seed 2 (100.0 % at 183.5 M and at 200 M) and seed 3
(78.5 % at 196.6 M against 76.6 % final; it learns late, with 0 % at 105 M and 45.7 % at 150.7 M).  Seed 4 does not: it was at 99.2 % at 150.7 M and ended at 61.3 %, a drop of 37.9 points, with 38.7 % of its
final games ending at the decision limit and 14 333 decisions per game against 2 624 at the snapshot.  The worst drop from a mid-run snapshot to final is that one.  In the 120 M set the rerun seed 4
holds 90.6 % from 104.9 M to 120.1 M, and seed 1 falls from 78.9 % at 104.9 M to 50.8 % at 120.1 M (27.3 % of its games at the decision limit); seeds 2 and 3 hold.  So in the 4 runs of his recipe as documented and the 4 runs of its 120 M truncation, the two with a late drop are one of four seeds in each set, at different seeds (seed 1 at 120 M, seed 4 at 200 M).  With the same measure (final against the highest evaluated checkpoint) our own recipes were
worse: the combined recipe of phase 1b has seed 3 at 0.4 % from 91.4 % and seed 4 at 0.0 % from 58.6 %, and the phase 1c repeats without the stall rule collapse in both seeds (10.6, drop table).  With
the masks off every checkpoint launches in 0 % of games (all 16 evaluated masks-off checkpoints of 10.3 and 10.5), so the numbers above are for policy plus masks and cannot be read as a policy that launches by itself.

Inferred.  The policies need the forced launch rule for the launch itself and the forced research rule to keep research going; I did not separate the two.  The drift of seed 4 at 200 M and of seed 1 at 120 M looks
like the collapse of our earlier runs in form (more decisions per game, launches at the decision limit) and like the drift section 12 itself describes for his seeds 5 and 6 (decisions per game rising, mostly hand crafts; our seed 4 final is 69.6 % CRAFT, `runs/stab2_eval/stab4_owner200_s4__final.json`), but I did not probe its mechanism here (the stall-state probe of section 9 was not rerun).

Not shown.  Nothing about more than four seeds or more than one run per seed: one drifting seed of four is a count, not a rate, and the stability of the recipe is not established by three holding seeds.
The runs are one machine and one simulator version; the comparison with his figures is not like-for-like: the training runs are independent draws even at the same seed (another machine; he reports one seed giving 98.4 % and 46.9 % under two settings that should not have mattered), and his seeds 1 to 3 were trained before LAUNCH was given precedence over forced research while ours all have it (`factorio_rl/spec.py` line 1254).  The evaluation limits are comparable only in the 'by 12 h' column.  The comparison with
our own recipes confounds the forced masks with the recipe, because those had no masks.  Evaluations are at one checkpoint per tag; the best checkpoint is chosen by the trainer from its training window, not by
these evaluations.

### 10.8 Compatibility check

`stab2_comb_s2` final (phase 1b, 250 of 256 launched, `runs/stab2_eval/stab2_comb_s2__final.json` in the main tree) was evaluated again on the merged simulator with the same seed and script
(`runs/stab2_eval/compat_stab2_comb_s2__final.json`): 250 of 256 launched and all 256 games are identical in decisions, game hours, launch and return (maximum absolute difference of the return 0.0).  The merged simulator reproduces the earlier
default-MDP games exactly for this checkpoint (measured; one checkpoint, one seed).  The merge of `origin/master` (520008f) into this branch came after the runs and was not used for them; the same checkpoint was evaluated again on the merged tree (`runs/stab2_eval/compat2_stab2_comb_s2__final.json`): 250 of 256 launched, 256 of 256 games identical in decisions, game hours and launch, maximum absolute difference of the return 0.0.

### 10.9 The two accounts side by side

Where they agree.  Both accounts find that no recipe is stable on every seed: his comment on issue 1 (2026-12-03) says that about one run in three of the recipe drifts, whatever was changed (`docs/PPO.md` section 12, findings 6 and 7), and reports his `sim_slots_v1` at 95.3 % at about 120 M, and
our runs, with and without his rules, show a late drop in some seeds.  Section 12 of `docs/PPO.md` and these notes also agree that the training-window launch rate is not the same measurement as a fresh-game evaluation.

Where they measured different things.  Section 12 judges by 256-game evaluations at 200 M with a 12-hour limit and reports training curves alongside, warning they are no guide; our tables use fresh games at 20 hours, snapshots at 52 to 151 M, the best and the final checkpoint,
and report the forced masks as part of the system.  His recipe adds two mask rules which our earlier phases did not have, so the earlier collapses (phase 1b seeds 3 and 4, phase 1c) were policies without those rules and the
runs here are policies with them; I did not run his recipe without the masks, nor our combined recipe with them, so which rule is responsible for the difference is not separated.  At his documented 200 M, three of our four seeds are at or above 76 %
and hold, and one drifts; his six runs of the recipe give four at 91.4 to 98.4 % and two that drift (seed 5 61.7 %, seed 6 28.5 %); on seeds 1 to 4 ours give two holding near 100 %, one late learner (seed 3, 76.6 %) and one drift (seed 4).  One drift in four is consistent with his 'about one run in three'; that it fell on seed 4 here and not there is expected if a seed is a draw, as he says.  His comment and section 8.9 agree on choosing the checkpoint by evaluation, and he considers the two accounts reconciled (he suggests pointing to `docs/PPO.md` section 12, findings 6 and 7, instead of the 'not reconciled' note at the top of these notes).  His reported `sim_slots_v1` run (95.3 % at 120.1 M) used the first recipe (default MDP, no forced masks, no action cost, 5 000 decisions, stall rule at 45 minutes), so it is a different recipe from both sets here.  Neither account refutes the other.
