# Strategist training stability: exploratory notes

**EXPLORATORY.** Phase 1 of model track 1: reproduce, diagnose, try remedies that need no code change, propose code
changes.  Nothing in the repository was changed except this file.  Every result is under the logistics abstraction
(virtual logistics, default MDP, `--backend sim`, sampled actions) and is a launch in the simulator, not an unassisted
win.  Each recipe was run with two seeds, so every launch rate below is a point result on one run (256 games), not a
rate of the recipe.  Measured numbers carry the run directory they came from (all under `runs/`, gitignored); what is
inferred or guessed is marked as such.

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
* No whole run was repeated, so training repeatability on this PC is unverified; the 9-update duplicate is not preserved (section 2 lists the determinism evidence that exists).
* Test counts: I did not run the test suites (another agent was running them), so there are no before and after counts; no
  tracked file changed.
* `probe.py` evaluates the first episode of every env of a fresh simulator; `probe3_s2_79M.txt` shows that second and third
  episodes behave alike for one snapshot, not for all.
* Unexplained: the gap between the window and the fresh-game launch rate at the end of baseline seed 2 (8.2 % against 0.2 - 1.9 %),
  the collapse of dec01 seed 1 into stalls and lost technologies, and why WAIT erodes.
* Left on disk (gitignored): `runs/stab_*` about 1.4 GB (the two snapshot sets of 556 MB each can be deleted), scripts and
  outputs in `runs/stab_tools/`.  No training or probe process was left running at the time of writing.