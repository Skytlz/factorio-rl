# PPO agent (strategist level)

Proximal Policy Optimisation with invalid-action masking, written from scratch in PyTorch for
the vectorised macro environment (`factorio_rl/envs/macro_vec.py`).  Acting, storage, advantage
computation and the updates run on the environment's device: with the simulator on the GPU the
observations and batches never leave it (only scalar statistics and episode summaries do).

| file | content |
|---|---|
| `factorio_rl/agent/distributions.py` | masked categorical: log-probabilities, entropy, sampling, arg-max |
| `factorio_rl/agent/model.py` | `ActorCritic` (MLP), `ActorCriticLike` (what a custom network must offer), `Policy` (deployment wrapper) |
| `factorio_rl/agent/rollout.py` | `RolloutBuffer`, `compute_gae` |
| `factorio_rl/agent/normalizers.py` | `ReturnScaler` (reward scaling statistics) |
| `factorio_rl/agent/ppo.py` | `PPOConfig`, `PPO` (trainer), `EpisodeStagger`, `evaluate`, `summarize_episodes` |
| `factorio_rl/agent/logger.py` | `RunLogger` (stdout, `progress.csv`, TensorBoard), `read_progress` |
| `factorio_rl/agent/toy_envs.py` | small vector envs with the same interface, for tests and benchmarks |
| `factorio_rl/train_macro.py` | command line: train / resume / evaluate |
| `scripts/ppo_bench.py`, `scripts/ppo_curve.py` | throughput benchmark; learning curve of a run as a text table |
| `scripts/select_checkpoint.py` | choose a run's checkpoint by evaluation (section 5) |
| `tests/test_ppo.py` | 36 tests, CPU only, about 35 s |

## 1. Quick start

```bash
# train on the simulator (GPU), 4096 envs x 64 decisions per update
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 2e8 --run-name sim_v1
# continue the same run with a larger budget (all other settings are read from runs/sim_v1/run.json)
.venv/bin/python -m factorio_rl.train_macro --resume runs/sim_v1 --total-steps 4e8
# evaluate a checkpoint: 256 episodes with sampled actions and 256 with arg-max actions
.venv/bin/python -m factorio_rl.train_macro --resume runs/sim_v1 --eval-only --eval-episodes 256
# look at the curve
.venv/bin/python scripts/ppo_curve.py runs/sim_v1            # text table
.venv/bin/python scripts/plot_training.py runs/sim_v1        # picture
tensorboard --logdir runs
# choose the checkpoint by evaluation (section 5); --snapshot-steps 1e7 in the training command gives it more than best and latest
.venv/bin/python scripts/select_checkpoint.py runs/sim_v1
# the algorithm without simulator or game (about 20 s on the CPU)
.venv/bin/python -m factorio_rl.train_macro --backend toy-techtree --num-envs 256 --total-steps 1.2e6 \
    --device cpu --hidden-size 128 --num-layers 2 --lr 1e-3 --minibatch-size 4096 --final-eval --run-name toy
```

Every field of `PPOConfig` is a command-line option (`--gamma 0.9995`, `--no-duration-discount`,
`--update-epochs 2` ...); `--env-cfg key=value ...` and `--sim-cfg key=value ...` set fields of
`EnvConfig` and of the simulator's `SimConfig`; `--max-game-hours`, `--max-steps` and
`--stall-minutes` are shortcuts for the episode limits.  `--help` lists everything.

From Python:

```python
from factorio_rl.agent import PPO, PPOConfig, Policy, evaluate, summarize_episodes

trainer = PPO(env, PPOConfig(total_steps=50_000_000), run_dir="runs/x")   # env: MacroVecEnv or a toy env
trainer.learn()                                                           # logs, checkpoints
policy = Policy.load("runs/x/ckpt_latest.pt", device="cpu", spec=spec)    # no training code needed
action = policy.act(obs, mask)            # LongTensor [B] (or [] for a single state); sampled
stats = summarize_episodes(evaluate(eval_env, policy, episodes=64))

trainer = PPO(env, cfg, model=MyConvNet(...), run_dir="runs/y")           # another network (section 3.2)
policy = Policy.load("runs/y/ckpt_latest.pt", model=MyConvNet(...))       # ... needs the module to load
```

## 2. What the trainer expects from an environment

The interface of `MacroVecEnv`; the toy envs implement the same.

* attributes `num_envs`, `obs_dim`, `n_actions`, `device`;
* `reset() -> (obs [B, obs_dim] float32, mask [B, n_actions] bool)`;
* `step(actions [B] long) -> (obs, mask, reward [B], done [B] bool, info)`; finished envs are
  reset automatically, so `obs` / `mask` already belong to the next episode;
* `info["terminated"]`, `info["truncated"]` (`[B]` bool, `done` is their union);
  `info["final_obs"]` (present whenever an env finished: the observation *before* the reset);
  `info["episodes"]` (list of summary dicts: `env`, `return`, `length`, `game_hours`, `launched`,
  `techs`, `rocket_parts`, `research_units`, `invalid`, `stalled`); `info["terms"]`
  (`{name: [B]}` reward decomposition, logged as `reward/<name>`);
* optional `action_seconds(actions) -> [B]` (enables duration-aware discounting),
  `spec.fingerprint` (stored in checkpoints), `ep_len` with `cfg.max_steps` /
  `cfg.max_game_seconds` (used by the reset staggering, section 3.6).

Observations are used as they come (the codec already scales them to about `[0, 2]`); the
trainer does not normalise observations.

## 3. Algorithm

### 3.1 Masked policy

The network outputs one logit per action.  Invalid actions get the logit `-inf` *before* the
softmax, so their probability is exactly 0 and log-probabilities, entropy and KL are those of
the distribution over the valid actions only (`distributions.masked_log_probs`, `entropy`).
The gradient with respect to a masked logit is exactly 0, and a state with a single valid
action contributes no policy gradient.  Sampling uses the Gumbel-max trick on the masked
log-probabilities.  Two guards make "an invalid action is never emitted" unconditional: a row
without any valid action is treated as all-valid instead of producing NaN, and an action
that is not allowed by the mask (possible only if the network produced NaN) is replaced by the
first valid one.  In training on the real macro wrapper the count of invalid actions
(`episode/invalid_mean`) has always been 0.

### 3.2 Network

`ActorCritic(obs_dim, n_actions)`: by default two separate trunks (policy / value) of 3 x 512
units, each layer `Linear -> LayerNorm -> ReLU`; orthogonal initialisation with gain sqrt(2) in
the trunks, 0.01 for the policy head (the initial policy is uniform over the valid actions) and
1 for the value head.  2.2 M parameters for the macro env (1013 inputs, 203 actions).  Separate
trunks keep value gradients out of the policy features; `--no-separate-value-trunk` halves the
cost of an update.

Another network can be trained instead: `PPO(env, cfg, model=my_module)` accepts any
`nn.Module` with the five methods of `ActorCriticLike`

```python
act(obs, mask, deterministic=False, generator=None) -> (action [B], log_prob [B], value [B])
value(obs) -> value [B]
evaluate_actions(obs, mask, actions) -> (log_prob [B], entropy [B], value [B])     # differentiable
scale_value_head(factor)        # multiply all future value predictions by factor, exactly
config_dict() -> dict           # constructor arguments as plain data (stored in checkpoints)
```

It receives observations exactly as the env delivers them (flat `[B, obs_dim]`; a
convolutional network reshapes them itself, as `tests/test_ppo.py::TinyConvAC` does) and should
build its distribution with `agent.distributions` so that masking keeps its guarantees.  The
network fields of `PPOConfig` are ignored in that case.  The module is moved to `env.device`.

### 3.3 Rollouts, termination, truncation, GAE

One update uses `rollout_len` decisions of every env (`[T, B]` tensors preallocated on the
device).  For step `t`: `terminated[t]` means the successor state is terminal (rocket launched,
value 0); `truncated[t]` means the episode was cut by a limit (time, steps, stall) and the
successor is an ordinary state whose value is `V(final_obs)`.  In both cases the next stored
observation belongs to a new episode and is never bootstrapped from.

```
V_next[t] = 0 if terminated[t], V(final_obs[t]) if truncated[t], else V(obs[t+1])
delta[t]  = r[t] + disc[t] * V_next[t] - V(obs[t])
A[t]      = delta[t] + disc[t] * lambda * (1 - done[t]) * A[t+1]
target[t] = A[t] + V(obs[t])
```

`--no-bootstrap-truncation` treats truncations as terminations (value 0), the common but
biased shortcut; with it a critic that should learn `V = 10` learns `3.7` in the test.

How an episode can end, what the learner does with it and where it shows up in the logs:

| end of the episode | env signal | learner | statistics |
|---|---|---|---|
| rocket launched | `terminated` | value 0 after the last step | `episode/launched_rate` |
| game-time or step limit | `truncated` | bootstrap from `V(final_obs)` | the rest: `1 - launched_rate - stalled_rate`; `episode/length_mean` at `max_steps` or `episode/game_hours_mean` at the time limit tells which limit binds |
| stall rule (`--stall-minutes`: no reward other than the time cost for that much game time; off by default) | `truncated`, `info["stalled"]`, `"stalled": True` in the episode summary | exactly like any other truncation: bootstrapped, no extra penalty | `episode/stalled_rate` |
| first-episode budget of the stagger (section 3.6) | `truncated` (forced by the trainer) | bootstrapped | not counted: the summary is dropped |

`episode/*` are means over the last `stat_window` (512) *complete* episodes of the training
envs; `episode/count` is the number that finished in the update.  Evaluation envs are built
without the stall rule, so evaluation episodes run to the launch or to the time / step limit;
their `stalled_rate` is always 0.  The number of truncated or terminated transitions per update
is not logged separately.

### 3.4 Duration-aware discounting (semi-MDP)

Macro actions last between 0.5 s (queue a craft) and 60 s (long wait).  With a fixed discount
per *decision* a policy is rewarded for packing reward into few decisions, not for reaching it
early in game time.  With `duration_discount` (default) the discount of step `t` is

```
disc[t] = gamma ** (action_seconds[t] / tau)          # defaults: gamma = 0.999, tau = 10 s
```

i.e. `gamma` per `tau` seconds of game time (horizon `tau / (1 - gamma)` = 10 000 s = 2.8 game
hours, half-life 1.9 hours), in the returns, in GAE and in the reward-scaling statistics.  The
reward of a decision is credited at the moment of the decision (no discounting inside an
action); for the longest action that neglects at most `1 - 0.999^6` = 0.6 %.  `lambda` stays
per decision unless `lambda_tau` > 0, which applies it per `lambda_tau` game seconds
(`lambda ** (action_seconds / lambda_tau)`, stored per step in `RolloutBuffer.lambdas`): then
the advantage of a decision looks a span of game time ahead that does not shrink when the
policy decides faster.  In section 12 it kept one continuation from collapsing and did worse
than the control in another; it is off by default.  The test `test_duration_aware_discounting_maximises_reward_rate` shows the
difference: an action paying 1 per second against one paying 3 per 20 seconds - the
duration-aware agent collects 200 (the optimum), the per-decision agent 30.

### 3.5 Reward scaling

Rewards are divided by the running standard deviation of the discounted return
(`R <- disc * R + r` per env, reset at episode ends; statistics over all data seen so far), as
in the usual PPO implementations, times `reward_scale`.  The scale is constant within a
rollout and updated after it.  Whenever it changes, the value head is rescaled by the same
factor (`rescale_value_head`) and so are the values stored in the buffer, so the critic's
predictions *in raw reward units* do not move - without this, every change of the scale would
be a small error injected into the critic.  `Policy.value()` returns raw units (the factor
`value_denorm` is stored in the checkpoint).  Rewards are not clipped by default
(`reward_clip`): the launch reward (100) is a legitimate signal.

### 3.6 Staggered resets

All envs start their first episode together.  With a step or game-time limit they would also
be truncated together, again and again: every rollout would contain one phase of the game (all
envs in the first hour, later all in the tenth) and each phase would be trained on once per
episode length - for the macro env once per 78 updates.  `EpisodeStagger` gives every env a
random budget for its *first* episode: the fraction `f ~ U(0, 1]` of the step limit **and** of
the game-time limit, whichever is used up first.  Afterwards the envs keep their phase shift.
The forced truncations are ordinary truncations for the learner (bootstrapped); their episode
summaries are kept out of the statistics, so `episode/*` only describes complete episodes.

Consequence for monitoring: with the default limits the first complete episodes finish after
about `max_steps` decisions per env (5000 decisions = 78 updates = 20 M steps), until then the
`episode/*` columns are empty.  The `live/*` columns (technologies, machines, rocket parts of
the episodes that are currently running) and `reward/*` show progress from the first update.

The mechanism needs the env's step counter: a truncation is forced by setting `env.ep_len` to
`max_steps - 1` right before the step.  It is switched off with `--no-stagger-resets` and does
nothing for envs without limits.  On the toy tech tree it removes most KL early stops and
gives slightly better returns (section 7).

### 3.7 Loss and optimisation

Clipped surrogate (`clip_coef` 0.2) on advantages normalised over the whole batch, value loss
`0.5 * (V - target)^2` (`vf_coef` 0.5; optional PPO-style clipping with `--clip-vloss`), entropy
bonus over the valid actions (`ent_coef` 0.01 annealed linearly to 0.002).  Adam (`lr` 3e-4
annealed linearly to 10 %, `eps` 1e-5), 4 epochs over minibatches of 8192, global gradient-norm
clipping at 0.5.  Before every gradient step the approximate KL divergence to the rollout
policy is measured on the minibatch; if it exceeds `1.5 * target_kl` (0.03) the update stops
(`loss/kl_stop`).  A non-finite loss raises immediately instead of destroying the weights.

## 4. Hyper-parameters (`PPOConfig`)

| field | default | meaning |
|---|---|---|
| `rollout_len` | 64 | decisions per env between updates; batch = `rollout_len * num_envs` |
| `total_steps` | 2e7 | env decisions (summed over envs) after which `learn()` stops; also the length of the schedules |
| `stagger_resets` | True | section 3.6 |
| `gamma`, `tau` | 0.999, 10.0 | discount per `tau` game seconds (per decision without `duration_discount`) |
| `gae_lambda` | 0.95 | GAE lambda, per decision |
| `lambda_tau` | 0 (off) | > 0: `gae_lambda` per this many game seconds instead of per decision (section 3.4) |
| `duration_discount` | True | section 3.4 |
| `bootstrap_truncation` | True | bootstrap from `V(final_obs)` at truncations |
| `norm_reward`, `reward_scale`, `reward_clip` | True, 1.0, 0 (off) | section 3.5 |
| `rescale_value_head` | True | keep value predictions consistent when the reward scale moves |
| `lr`, `lr_schedule`, `lr_end_frac`, `lr_warmup_frac` | 3e-4, linear, 0.1, 0 | `constant`, `linear` or `cosine` |
| `adam_eps` | 1e-5 | |
| `update_epochs`, `minibatch_size` | 4, 8192 | |
| `clip_coef`, `norm_adv` | 0.2, True | |
| `vf_coef`, `clip_vloss`, `vf_clip_coef` | 0.5, False, 0.2 | |
| `value_expectile` | 0.5 | expectile of the return the critic estimates (plain value loss only); below 0.5 a pessimistic critic - tested in section 12, worse |
| `ent_coef`, `ent_coef_final`, `ent_schedule` | 0.01, 0.002, linear | |
| `max_grad_norm` | 0.5 | 0 = off |
| `target_kl` | 0.02 | stop the update at 1.5 x this; 0 = off |
| `hidden_size`, `num_layers`, `activation`, `layer_norm` | 512, 3, relu, True | default network |
| `separate_value_trunk`, `policy_head_gain` | True, 0.01 | |
| `seed`, `stat_window`, `log_interval`, `save_interval` | 0, 512, 1, 25 | episode statistics are means over the last `stat_window` episodes |
| `snapshot_steps` | 0 (off) | keep the policy each time the step counter passes a multiple of this (section 5) |
| `anchor_coef`, `anchor_kl`, `anchor_ref` | 0 (off), forward, none | KL term towards a reference policy, its direction, a checkpoint as the fixed reference (section 14) |
| `anchor_eval_steps`, `anchor_eval_episodes`, `anchor_eval_gate`, `anchor_start`, `anchor_margin` | 0 (off), 256, 0.1, 0.5, 0.03 | `train_macro` picks the reference by evaluation (section 14) |

These defaults are reasoned, verified on the toy tasks, and were used unchanged for the one
training run on the simulator (section 9), where they were sufficient.  They have **not** been
tuned: no sweep, one seed.

## 5. Runs: logs and checkpoints

```
runs/<name>/run.json        resolved settings of the command line (what --resume reads)
runs/<name>/config.json     PPOConfig, network, env description
runs/<name>/progress.csv    one row per update, all scalars
runs/<name>/tb/             TensorBoard event files
runs/<name>/ckpt_latest.pt  written every save_interval updates and at the end (atomic replace)
runs/<name>/ckpt_best.pt    best mean episode return so far (needs at least 20 finished episodes)
runs/<name>/eval_log.json   periodic / final evaluations;  eval.json: the last --eval-only of any of the run's checkpoints
runs/<name>/snapshots/snap_<steps>.pt   with --snapshot-steps N: the policy each time the step counter passes a multiple of N
runs/<name>/ckpt_selected.pt, select.json   scripts/select_checkpoint.py: the checkpoint chosen by evaluation, and every score
```

Columns of `progress.csv` (the stdout line shows the most important ones):

* `steps`, `update`, `fps`, `collect_s`, `update_s`, `wall_s`;
* `episode/return_mean`, `length_mean`, `game_hours_mean`, `launched_rate`, `techs_mean`,
  `techs_max`, `rocket_parts_mean`, `rocket_parts_max`, `research_units_mean`, `invalid_mean`,
  `stalled_rate` - over the last `stat_window` complete episodes - `episode/count` (finished
  in this update), `episode/total`;
* `reward/step_mean` and one `reward/<term>` per reward term (mean per decision),
  `reward/return_std`, `reward/scale`;
* `loss/policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_frac`, `explained_var`,
  `grad_norm`, `kl_stop`, `minibatches`; `opt/lr`, `opt/ent_coef`; `value/mean_raw`;
  `policy/valid_actions` (mean number of valid actions);
* macro env only: `actions/wait|mine|craft|build|research|launch` (share of the decisions) and
  `live/techs_mean`, `live/techs_max`, `live/machines_mean`, `live/rocket_parts_max`,
  `live/game_hours_mean` (state of the running episodes).

A checkpoint is a plain dict (loadable with `torch.load(..., weights_only=True)`): network
weights, network class and constructor arguments, optimiser state, reward-scaling statistics,
`reward_scale` / `value_denorm`, the full `PPOConfig`, the spec fingerprint, counters and the
window of recent episodes.  `PPO.load` restores all of it; the environment state is not part
of a checkpoint, so a resumed run starts fresh episodes.  Resuming with a larger
`--total-steps` moves the learning-rate / entropy schedules back accordingly (they are
functions of `steps / total_steps`).  Because every env starts a new game at the resume, the
next updates see almost only early-game states for tens of millions of decisions;
`--resume-warmup N` (`PPO.warm_up`) first plays N decisions per env without learning, so that
the staggered resets spread the envs over the phases of a game; that takes about as many
decisions as the episode limit (`--max-steps`).  Neither the step counter nor the schedules move
during the warm-up (the reward-scaling statistics do, and the value head follows them).

**Job settings.**  `train_macro` selects the opt-in job settings of `MacroSpec` (docs/MACRO_SPEC.md
section 10.1) with `--builder-jobs`, `--remove`, `--bill`, `--cliffs` and `--caps-off` (each also as
`--no-...`) and the duration table of the builder with `--duration-table PATH` (default: the shipped prior
`factorio_rl/sim/data/duration_prior.json`; an error without `--builder-jobs`).  They change the MDP, so
they are never mask-only: each has its own fingerprint (builder jobs `ef49674aaae2`, with remove
`c44ad37ce7cb`, with bill `0ed9e29ef045` (bill v5); the default stays `55897a13be6c`), they are stored in `run.json`
and inherited on resume, and a checkpoint of another setting is refused like any other spec mismatch.  The
duration table is simulator data and not part of the fingerprint, so a table mismatch is a WARNING and not
a refusal (the repo's `sim/durations.mismatch_warnings`): `run.json` records `FactorySim.job_meta()` under
`job_meta` (the table's hash, label and `pool_successes_from_prior` when it has it, and the `--sim-cfg` job
ranges; only for a run with a table, so the `run.json` of a default run has no new key), and a resume or an
`--eval-only` compares it with the job model in use and prints and warns about every difference.  That is what
lets a policy trained on the prior be evaluated on a measured table (`--eval-only --duration-table PATH`).
One game of such a policy is played and traced by `scripts/play.py --backend sim` with the same options (issue 46;
the header records `spec_flags` and `job_meta`); the real backend does not run the job settings yet, so
`play.py --backend real` refuses them and `eval_real.py` has no such options.  When a checkpoint's fingerprint is
not the one of the options given, `play.py` names the spec options of the `run.json` beside it.
`--landfill` (`MacroSpec(landfill=True)`, `docs/MACRO_SPEC.md` 10.10) is the one job setting both backends run; in the simulator it
changes the dynamics only with fields across water (`--sim-cfg oil_fields=0.08,0.42,0.35,0.15 oil_fill_share=0.06`).

**First runs with the setting (2026-12-07).**  The recipe of section 12 plus `--landfill --sim-cfg oil_fields=0.08,0.42,0.35,0.15
oil_fill_share=0.25` (a field across water four times as often as surveyed, so that a policy meets one in a third of its maps), 200 M
steps, seeds 1 to 3 (`runs/sim_lf_s1` to `s3`).  Final evaluation, 256 sampled simulator games: 97.3 %, 92.6 % and 95.3 % launch
(7.5, 8.5 and 7.8 game hours).  With every further field across water (256 games, `oil_fill_share` 1.0): 95.3 %, 94.9 % and 95.7 %;
a pumpjack needs landfill in 215, 231 and 220 of the games, the policy lays the tiles in 204, 193 and 188 of them and launches in
208, 221 and 214.  Seeds 1 and 3 also hand-craft about 200 to 330 landfill in games that need none (the filler crafts of section 12).
Real game, the four maps with wells across water (seeds 3006, 3012, 3062, 3068), 14 h and 20 000 decisions, one game per map and
policy, virtual logistics: 12 of 12 launch (5.9 to 11.2 game hours; `runs/eval_real_lf_s1.json` to `s3`).  Tiles are laid in six of
the games: by all three policies on seed 3012 (20 or 21 tiles, all 24 wells built), by seed 3 on 3006 (17 tiles, all 22 wells, the
four across water among them) and by seeds 2 and 3 on 3068.  All twelve traces audit with exit 0.  Three runs do not say how often
the recipe drifts with the setting (about one run in three does without it).
`eval.json` of an `--eval-only` carries the same `job_meta`, so every evaluation names the abstraction it was
measured under.  `--duration-table` is stored as an absolute path, and the table is loaded once per run for
the training, periodic-evaluation and final-evaluation envs.  A `run.json` without `job_meta` (a run from before
this key, or one of the outside exploratory driver `runs/gpu_tools/train_jobs.py`, which sets the flag by
monkeypatching) is not compared: one line says that the table cannot be compared, and resuming a driver run
needs `--builder-jobs` once (the driver's `run.json` has no such setting).  When a resume swaps the table, `run.json` also gets `job_meta_history`, a list of `{"from_step", "job_meta"}` (the saved model from step 0, then the new one from the resume step) that later resumes carry on, so a run trained under two tables says so; a run without a swap has no such key.  A resume with nothing left to train (`--total-steps` not beyond the checkpoint) leaves `run.json` as it is, whatever settings or table it names: no step was trained under them (issue 46).  The toy backends have no `MacroSpec` and no simulator, so a job setting or `--duration-table` with one of them is a command-line error.  `--remove` and `--bill`
need `--builder-jobs`; `MacroSpec` refuses the other combinations it cannot build and `train_macro` reports
that as a command-line error.  A run with `--builder-jobs` is a result of the simulator with virtual
logistics, and, unless `--duration-table` names a measured table, of the prior duration table, which is a
designed guess (docs/SIM.md section 14); say so with every number taken from it.  Evaluation results (builder jobs
or not, stochastic evaluation in general) are reproducible per seed AND batch size only: 8 against 16 evaluation
envs give different stochastic results, also in the default MDP, so hold `--eval-envs` fixed when comparing
evaluations.

**Choosing a checkpoint.**  `ckpt_best.pt` follows the mean return of the last `stat_window` training episodes.  The episodes
that end in an update were played by the policies of the game before (about 6 000 decisions per env, some 25 M decisions of
the run), and the return is not the launch rate, so after a drift (section 12) it can hold the policy of the drift as well as
the one of the peak.  The best checkpoints of three drifted runs of section 12, each in 256 simulated games (sampled, the run's
own limits, the evaluation seed of its final evaluation; measured on 2026-12-07):

| run | `ckpt_best.pt` | `ckpt_latest.pt` (200 M) |
|---|---|---|
| `sim_ac_s5` | 27.3 % (157 M) | 62.9 % (its final evaluation: 61.7 %) |
| `sim_rec_s6` | 57.4 % (138 M) | 28.5 % (final evaluation) |
| `sim_slt_s3` | 68.4 % (66 M) | 0.4 % (final evaluation) |

Neither file is the safe choice.  With `--snapshot-steps N` (`PPOConfig.snapshot_steps`, off by default) the trainer keeps
the policy each time its step counter passes a multiple of N: `snapshots/snap_<steps>.pt`, a checkpoint without the optimiser
state and the episode window (8.5 MB for the default network, a third of a checkpoint; 20 of them for 1e7 on a run of 2e8).
`scripts/select_checkpoint.py runs/<name>` plays every snapshot, `ckpt_best.pt` and `ckpt_latest.pt` in `--episodes` (256)
simulated games under the run's settings, as its final evaluation does, and copies the one with the highest launch rate
(`--metric`; ties go to the higher return) to `ckpt_selected.pt`, which `play.py --policy ckpt:...` takes like any checkpoint.
Several candidates share one batch of envs (`--batch`, 8), each in its own slice, so they play different maps and differ by
sampling noise as well (about 3 points of launch rate at 256 games); `--batch 1` puts every candidate on the same maps.  A batch
takes about as long as its longest game: the two checkpoints of `sim_ac_s5` took 216 s together on an RTX 4070 SUPER, 374 s
one after the other (29.7 % and 65.2 %, inside the noise of the table above).  The
best of many noisy scores is too high by its selection, so the winner plays `--fresh-episodes` (256) more games on another seed
(`seed + 20000`); report that number, not its selection score.  `select.json` holds every score.  This does not stop a drift: it
keeps the best policy of a drifted run instead of its last one.

A snapshot can be trained on: `--resume runs/<name>/snapshots/snap_<steps>.pt --run-name NEW` takes the settings from the
`run.json` of the run above it, and Adam starts afresh (a note says so).  Training on from any checkpoint that is older than the
run's `ckpt_latest.pt` (a snapshot, `ckpt_best.pt`, `ckpt_selected.pt`) into that same run is refused, with or without its
`--run-name`: it would overwrite that checkpoint, append the earlier updates to the run's `progress.csv` and leave the
abandoned line's later snapshots in `snapshots/`, where the selection would score them.  A snapshot from before a resume that
added a mask-only flag (`--force-research`, say) is selected under the run's flags, as `--resume` trains on from it; if it wins,
`ckpt_selected.pt` carries the run's spec fingerprint, as `--resume` would store it (its own is kept as `trained_spec_fingerprint`,
also in `select.json`), so `play.py` takes it with the run's flags.

`Policy.load(path, device, spec=...)` rebuilds the default MLP from the checkpoint alone and
refuses a checkpoint trained for a different spec fingerprint (`strict_spec=False` overrides).
A checkpoint of a custom network needs the network: `Policy.load(path, model=MyNet(...))` or
`model=<callable(config_dict) -> module>`.

`Policy` methods: `act(obs, mask, deterministic=False)`, `act_info(...)` (action, log-prob,
value, probabilities, entropy), `probs(obs, mask)`, `value(obs)` (raw reward units).  Inputs
may be tensors or numpy arrays, batched or a single state, on any device.

## 6. Evaluation: sample, do not take the arg-max

`evaluate(env, policy, episodes, deterministic=False)` resets the env and returns the summaries
of exactly `episodes` episodes; every env contributes a fixed quota, so short episodes are not
over-represented.  Evaluation envs never use the stall truncation.

PPO optimises the *stochastic* policy, and that is what should be evaluated and deployed.  The
arg-max of the same network is sometimes slightly better and sometimes far worse, because it
can get caught in a loop: where two actions have similar probability it keeps choosing one
that changes nothing, which the sampled policy leaves within a step or two.  (Diagnosed on the
toy tech tree: 208 consecutive "mine" decisions into a full stockpile, chosen with a
probability of 0.45 - 0.48 each time.)  Measured:

* toy tech tree, 600 k steps, 5 seeds: sampled return 86.9 - 87.3 in every seed (oracle 87.4);
  arg-max 87.3 - 87.4 in three seeds and 9.7 in two (stuck);
* simulator run of section 9, 256 episodes each: the sampled policy launches the rocket in
  92.6 % of the episodes (return 287.1), the arg-max policy in 0.8 % (return 68.0; its episodes
  use up all 5000 decisions within 4.5 game hours and stop at 34 technologies - where exactly
  it loops there was not analysed);
* the same checkpoint sampled at a lower temperature (logits divided by `T`, 256 episodes
  each, `runs/ppo_smoke_sim/recheck_from_file.json`): `T = 0.5` launches in 28.9 % of the
  episodes, `T = 0.25` in 13.3 %.  Sharpening the distribution is not a compromise - this
  policy needs its full randomness.

`train_macro` therefore reports both modes (`--eval-mode both`).  `scripts/play.py` uses the
arg-max unless `--sample` is given; a trained checkpoint should be played with `--sample`.

## 7. Tests and what they establish

`.venv/bin/python -m pytest tests/test_ppo.py -q` - 26 tests, CPU only, no game, 25 - 35 s.

| area | tests | what is checked |
|---|---|---|
| GAE | 3 | a hand-computed example with a continuing, a truncated and a terminated env; variable discounts; random episodes against a slow forward-view reference (float64, 1e-10) |
| masking | 8 | masked probabilities are exactly 0 and sum to 1; 409 600 sampled and arg-max actions never contain an invalid one, also with strongly preferred invalid logits and single-action rows; sampling frequencies match the probabilities (5 sigma); entropy 0 for one valid action and `log k` for `k`; gradients finite and exactly 0 on masked logits; all-invalid rows; even a network that outputs NaN cannot emit a masked action; the initial policy is uniform |
| plumbing | 6 | `Policy` API (numpy / tensors, batch / single state, shape errors); reward-scale statistics against numpy; value-head rescaling keeps raw values; schedules; `evaluate` quotas; rollout storage against the env stream (masks, discounts, final values, stored log-probs) |
| staggering | 1 | first truncations land exactly on the per-env budgets for a step limit and for a game-time limit, later episodes are full length, shortened episodes are not counted |
| value learning | 1 | 8-step episodes with reward 1: the critic learns `(1 - g^(8-k)) / (1 - g)` when they terminate and `1 / (1 - g)` when they are truncated (3 % tolerance; measured error < 0.1 %) |
| learning | 3 | see below |
| integration | 4 | checkpoint round trip (same actions / probabilities / values, resume restores optimiser, statistics and counters, wrong spec or wrong network is refused, checkpoints from before the `model_class` key load); a custom convolutional module through train / save / resume / deploy; the trainer on the real `MacroVecEnv` + `MacroCodec` with stand-in dynamics; the command line (train, resume, evaluate) |

Learning results of the test runs (seed 0, 4 CPU threads):

| task | PPO | reference |
|---|---|---|
| `TechTreeEnv`: 30-technology chain behind masks plus 6 decoys, a mined resource, labs as up-front investment, 10 % research failures, actions of 2 - 60 s, truncation at 400 decisions; 600 k steps, 8 s | return 87.09, goal reached in 100 % of 128 episodes, 238 decisions | scripted oracle 87.40 (216 decisions); random policy 13.70, never reaches the goal |
| `SometimesValidEnv`: the best action is valid half of the time, a jackpot action 10 % of the time; 150 k steps | 0.962 per step sampled, 0.970 arg-max; the learnt preference order jackpot > best > good is checked directly | optimum 0.975; random 0.12 |
| `RateEnv` (section 3.4); 120 k steps | 200 with duration-aware discounting, 30 without | optimum 200 |
| real `MacroVecEnv` wrapper, stand-in dynamics (rocket ready after 100 s, launch wins); 40 k steps | launches in 100 % of the episodes after 3.3 decisions / 129 s (arg-max: 3 decisions / 121 s = optimum) | random: 23 decisions / 209 s, 93 % |

Ablations on the tech tree (5 seeds each, 600 k steps, 128 sampled evaluation episodes;
`/` separates the range over seeds).  One toy task and a short budget: read it as a sanity
check of the components, not as tuning for the real task.

| variant | return (sampled) | goal rate | updates stopped by KL (of 37) | seeds whose arg-max policy got stuck |
|---|---|---|---|---|
| default | 86.94 / 87.33 | 1.00 | 0 | 2 of 5 |
| `--no-stagger-resets` | 86.22 / 87.16 | 0.99 / 1.00 | 4 / 5 | 2 |
| `--no-norm-reward` | 84.22 / 86.44 | 0.95 / 0.99 | 0 | 0 |
| `--no-norm-adv` | 86.33 / 86.52 | 1.00 | 0 / 1 | 2 |
| `--no-layer-norm` | 85.71 / 86.72 | 1.00 | 0 | 5 |
| `--activation tanh` | 86.68 / 87.13 | 1.00 | 0 | 4 |
| `--no-separate-value-trunk` | 86.74 / 87.23 | 1.00 | 0 | 1 |
| `--no-rescale-value-head` | 87.08 / 87.22 | 1.00 | 0 / 1 | 3 |
| `--no-bootstrap-truncation` | 87.05 / 87.35 | 1.00 | 0 | 1 |
| `--no-duration-discount` | 87.18 / 87.34 | 1.00 | 0 / 1 | 0 |
| `--clip-vloss` | 87.11 / 87.21 | 1.00 | 0 / 2 | 0 |
| `--target-kl 0` | identical to the default (the stop never triggered) | | | |

Reward scaling, advantage normalisation, LayerNorm and the staggering help visibly; the other
switches are within seed noise *on this task* - their effect is what the dedicated tests show
(`RateEnv` for the discounting, the constant-reward env for truncation bootstrapping).

## 8. Throughput

`scripts/ppo_bench.py` (dummy env with the macro shapes: 1013 inputs, 203 actions; default
network, 2.2 M parameters; 4096 envs x 64 decisions = 262 144 samples per update, 4 epochs of
minibatches of 8192).  RTX 4070 SUPER shared with a desktop session, 16 CPU threads:

| | rollout (acting + env + storage + GAE) | update (4 epochs) | total | memory |
|---|---|---|---|---|
| cuda | 0.10 s = 2.6 M samples/s | 0.69 s = 379 k samples/s (1.5 M sample passes/s) | 0.79 s = 330 k samples/s | buffer 1.07 GiB, peak 1.43 GiB |
| cpu | 3.6 s = 72 k samples/s | 20.4 s = 12.9 k samples/s | 24.0 s = 10.9 k samples/s | buffer 1.07 GiB |

The update is bound by the GPU's matrix multiplications (5.4 ms per gradient step of 8192
samples through two 3 x 512 trunks).  Alternatives for the gradient step, measured in a
separate micro-benchmark (800 inputs, same 5.4 ms baseline): bfloat16 autocast 4.6 ms,
`torch.compile` 4.8 ms, a shared trunk 2.95 ms; minibatches of 16 384 or 32 768 are slower per
sample (1.34 M and 1.27 M sample passes/s against 1.51 M).  None of them is enabled:
with the simulator in the loop the rollout is the larger part (table below), and autocast would
have to be applied identically while acting and while updating to keep the probability ratios
exact.  The cheap levers, if the update becomes the bottleneck: `--update-epochs 2..3`,
`--no-separate-value-trunk`.

With `--backend sim` the benchmark measures the same quantities with the simulator in the loop
(`.venv/bin/python scripts/ppo_bench.py --devices cuda --backend sim --updates 3`, simulator
state of section 9, GPU otherwise idle):

| | env alone, random valid actions | rollout | update | total | memory |
|---|---|---|---|---|---|
| cuda, `MacroVecEnv` + `FactorySim`, 4096 envs | 328 k steps/s | 1.11 s = 237 k samples/s | 0.70 s = 374 k samples/s | 1.81 s = 145 k samples/s | peak 1.46 GiB |

So in real training about 60 % of the time is the simulator and 40 % the PPO update; acting,
storage and GAE are negligible.  The training run of section 9 logged 147 - 159 k steps/s while
it had the GPU to itself and 55 - 100 k while other jobs were using it.

## 9. The training run on the simulator (smoke test)

One run, made as a smoke test of the whole pipeline with the default hyper-parameters:

```bash
.venv/bin/python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 6e7 \
    --run-name ppo_smoke_sim --final-eval --eval-episodes 256 --seed 0
```

* started 2026-11-26 14:21, with the agent code as it is now (the last change to
  `factorio_rl/agent/` and `train_macro.py` was at 14:13); everything is in
  `runs/ppo_smoke_sim/` (`run.json` holds the command line, `progress.csv` the curve,
  `eval_log.json` the evaluation, two checkpoints);
* simulator state: `factorio_rl/sim/factory_sim.py` of 14:09:26 (40 822 bytes, sha1
  `e69b22d801b78b79e51523811a52583cdbe68910`), `spec.py` sha1 `adff8031...`, `macro_vec.py` sha1
  `fc666bfa...`, spec fingerprint `55897a13be6c`; default `SimConfig` (randomised maps) and
  default `EnvConfig` (12 game hours, 5000 decisions, no stall rule), default `RewardConfig`;
* 229 updates = 60.03 M decisions in 590 s of collecting and updating on a GPU that other jobs
  used during part of the run.

Curve (`scripts/ppo_curve.py runs/ppo_smoke_sim`).  The episode columns are means over the last
512 complete training episodes (sampled actions); the last column describes the episodes that
are running at that moment.  No complete episode exists before update 72 (section 3.6).

| update | decisions | wall-clock | complete episodes | return | decisions per episode | game hours | launch rate | technologies | rocket parts (mean / max) | running: technologies (mean / max) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.26 M | 3 s | 0 | | | | | | | 0.6 / 3 |
| 21 | 5.5 M | 62 s | 0 | | | | | | | 8.1 / 14 |
| 41 | 10.7 M | 120 s | 0 | | | | | | | 17.7 / 32 |
| 60 | 15.7 M | 160 s | 0 | | | | | | | 28.5 / 44 |
| 80 | 21.0 M | 194 s | 153 | 69.1 | 4945 | 9.91 | 0 | 34.3 | 0 / 0 | 31.8 / 46 |
| 100 | 26.2 M | 229 s | 2 005 | 99.8 | 4217 | 10.84 | 0 | 41.9 | 0.1 / 23 | 32.1 / 47 |
| 120 | 31.5 M | 264 s | 4 107 | 121.4 | 3257 | 11.85 | 0 | 45.3 | 0.3 / 40 | 33.6 / 47 |
| 140 | 36.7 M | 314 s | 5 296 | 154.6 | 3094 | 11.95 | 0 | 46.8 | 6.4 / 54 | 39.3 / 47 |
| 160 | 41.9 M | 369 s | 6 155 | 163.3 | 3624 | 11.98 | 0.006 | 46.9 | 21.2 / 100 | 42.2 / 47 |
| 179 | 46.9 M | 428 s | 7 149 | 180.4 | 4232 | 11.93 | 0.080 | 47.0 | 43.8 / 100 | 40.3 / 47 |
| 199 | 52.2 M | 496 s | 8 804 | 201.5 | 4341 | 11.39 | 0.240 | 47.0 | 56.0 / 100 | 36.8 / 47 |
| 209 | 54.8 M | 528 s | 10 064 | 261.6 | 3341 | 10.40 | 0.715 | 47.0 | 87.1 / 100 | 32.6 / 47 |
| 219 | 57.4 M | 560 s | 11 282 | 269.0 | 2912 | 9.41 | 0.771 | 47.0 | 90.8 / 100 | 31.4 / 47 |
| 229 | 60.0 M | 590 s | 12 261 | 284.4 | 2489 | 8.53 | 0.900 | 47.0 | 96.5 / 100 | 33.7 / 47 |

The first launch in a complete training episode appears at update 158 (41.4 M decisions).  One
of the 229 updates was stopped by the KL rule; `episode/invalid_mean` and
`episode/stalled_rate` are 0 throughout.

Final evaluation (`eval_log.json`; 256 fresh episodes per mode in a separate env of 256
simulator instances with another seed, the network as it was after the last update):

| actions | launch rate | return | game hours | decisions | technologies | rocket parts (mean) | invalid actions |
|---|---|---|---|---|---|---|---|
| sampled | 0.9258 (237 of 256) | 287.07 | 7.69 | 2469 | 46.98 | 97.39 | 0 |
| arg-max | 0.0078 (2 of 256) | 67.95 | 4.53 | 4987 | 34.22 | 0.78 | 0 |

The checkpoint file reproduces this: loaded in a fresh process with `Policy.load` and evaluated
on the same simulator state with another seed (256 sampled episodes), `ckpt_latest.pt` launches
in 0.9258 of the episodes again (return 287.2, 7.63 game hours, 2425 decisions; recorded in
`runs/ppo_smoke_sim/recheck_from_file.json`, which is not an output of the training run).  And
`scripts/play.py --backend sim --policy ckpt:runs/ppo_smoke_sim/ckpt_latest.pt --sample --seed 3`
launches after 7.38 game hours and 1844 decisions (return 296.5; trace in
`runs/play/ppo_smoke_sim_sampled_s3.jsonl`).

What this run establishes:

* trainer, command line, logging, checkpoints and `Policy` work with the real `MacroVecEnv` +
  `FactorySim` on the GPU at 4096 envs, from the first update to a loaded checkpoint playing an
  episode in another script;
* in *this simulator state*, PPO with the unchanged defaults learns within 60 M decisions (ten
  minutes) to research all 47 technologies, build the silo and launch the rocket in 93 % of the
  evaluation episodes, without ever choosing an invalid action;
* the policy has to be sampled at temperature 1: its arg-max is useless and sharpened versions
  are much worse (section 6).

What it does not establish:

* anything about the real game - the policy has never seen it, the simulator's fidelity was not
  examined here, and a policy trained in a surrogate may exploit its approximations;
* robustness - one seed, one run, no comparison of hyper-parameters, and the simulator was
  still being developed: when its dynamics change the run has to be repeated;
* convergence or quality of play - the launch rate was still rising when the budget (and with
  it the learning-rate schedule) ended, the 7 % of episodes without a launch were not analysed,
  and the 7.7 game hours were not compared with a scripted or human reference (the scripted
  strategist in `factorio_rl/baselines/` was still being written).

Before that run the trainer had been exercised for 30 M decisions on the previous, unfinished
state of the simulator (its `step()` still referenced an attribute that did not exist yet; the
attribute was supplied on the instance in a scratch script).  That probe is not a result.

## 10. Limitations and open points

* **Deploy the sampled policy** (section 6).  `Policy.act` samples by default; there is no
  temperature parameter.
* **Hyper-parameters are untuned** on the simulator beyond section 12: three of the four runs of
  the recipe of `sim_slots_v1` lost their launches; the recipe of section 12 held in five of six
  runs of 200 M decisions (five seeds, both MDPs), ending at 91 - 98 %; seed 5 drifted to 62 %.
* **Stall truncations are bootstrapped** like time limits: stalling costs the agent only the
  discounting of what comes later.  Treating `info["stalled"]` as a termination did not prevent
  the drift of section 11 (item 7); the recipe of section 12 does without the stall rule.
* **The staggering reaches into the env** (`env.ep_len`, `cfg.max_steps`, `cfg.max_game_seconds`);
  an env that renames them silently loses the staggering (`EpisodeStagger.create` returns `None`).
* **Feed-forward network**: the observation is assumed to be a sufficient state.
* **`gae_lambda` is per decision**, not per second of game time, although decisions last from
  0.5 s to 60 s.
* **The reward-scaling statistics never forget**: late in a long run the scale follows changes
  of the return distribution slowly (the value head is rescaled consistently, so this affects
  the size of the targets, not their correctness).
* **Resuming** restores network, optimiser, statistics and counters, not the environments; the
  columns of `progress.csv` are fixed by its first row (a resumed run with different columns
  starts a new table and keeps the old one as `progress.1.csv`).
* **One device**: env, rollout buffer (1.07 GiB for 4096 x 64 x 1013) and network live on
  `env.device`; training on the CPU is about 30 times slower (section 8).

## 11. Training with enemies: what went wrong, in order

The defence MDP (`--defence`, docs/MACRO_SPEC.md section 8) was trained on 27 Nov with the same
trainer and hyper-parameters.  Each row below failed, or half failed, for a reason that is a
property of the problem, not of that day.  Percentages are shares of launches among the last
512 training episodes unless an evaluation is named; "real" is the real game with enemies on
8 maps, limits 14 game hours and 20 000 decisions.  Which version of the simulator's attack
model a run used is not recorded in the run directory; it follows from the run's start time
and the history at the end of docs/SIM.md.  (An independent reader re-computed the numbers of
rows `v0` - `v6` and `ws` from the logs and traces; where it corrected the first version of this
section, the corrected number stands here.)

| run | what was different | simulator | real game with enemies |
|---|---|---|---|
| `sim_defence_v0` | first attack model (before it was fitted to the turret measurements), episodes of 5000 decisions, 160 M steps | 66 % of 256 evaluation games | 0 of 4; two factories down within 40 minutes, two stuck at 58 and 60 technologies |
| `sim_defence_v1` | fitted attack model, 9000 decisions, 240 M steps | **0 %**: every episode ends at 9000 decisions after 3.05 game hours, 56 of 61 technologies | - |
| `sim_defence_v2` | `v1` + a cost per decision (`--reward-cfg decision=0.003`), 94 M more steps | 0 %, unchanged | - |
| `sim_defence_v3` | `v2` + episodes of 20 000 decisions | first launches after 178 M more steps; 51 % at the checkpoint of 609 M (`ckpt_mid_a.pt`: 67 % of 128 evaluation games without the stall rule, launches after 8.4 h on average); then down to 1 % | that checkpoint: **1 launch in 8 games** (seed 300, 11.06 h) |
| `sim_defence_v4` | from that checkpoint with the stall rule repaired | 81 % at 734 M (the last checkpoint; 88 % in the last log line) | 0 of 8 |
| `sim_defence_v5` | from `v4`, attack model with bounded repairs and attackers that stay | 95 % at 852 M (`ckpt_best`), launches after 6.5 h; 40 - 55 % from 930 M on | best checkpoint: 0 of 8; three factories lost to the first attack, five at the limit with 53 - 61 technologies, four of those without iron |
| `sim_defence_v6` | from the best `v5` checkpoint with `--stall-is-terminal` | 94 - 98 % for 73 M steps, 1 % after 97 M | - |
| `sim_defence_v7` | from the best `v5` checkpoint, attack model with victims by pollution and earlier attacks, learning rate halved | down to 2 % while it re-learned, 75 - 90 % at 970 - 1010 M (`ckpt_1010M.pt`: 66 % of the last 512 episodes, launches after 6.2 h), 0 % at 1108 M | that checkpoint: 0 of 8, **no factory lost**: all eight stand with 52 - 61 technologies and 350 - 800 turrets; seven ended on the 20 000 decisions after 5.5 - 12.7 game hours.  Again with 45 000 decisions: **1 launch in 8** (seed 200, 9.15 h, 21 256 decisions) |
| `sim_defence_v8` | from `ckpt_1010M` without the stall rule, penalty per lost machine 0.02 instead of 0.1 | 66 % → 0 % within 95 M steps: every episode ends on the 20 000 decisions after 6 game hours | - |
| `sim_defence_v9` | as `v8`, and no bootstrap at any limit (`--no-bootstrap-truncation`) | the same curve as `v8` to the percent: 0 % within 95 M steps | - |
| `sim_defence_v10` | from `ckpt_1010M` with the settings of `v7` and a decision cost of 0.03 | 0 % within 35 M steps: episodes end on the stall rule after 3 - 4.5 game hours | - |
| `sim_defence_ws` | `scripts/warm_start.py`: imitation of the scripted strategist (DAgger, 3.07 M labelled states), critic warm-up, PPO with a third of the usual learning rate and entropy bonus | imitation alone: 64 % of 128 games (the mixed games during data collection: 96 %); PPO took it to 96 % after 40 M steps, kept it above 90 % for another 37 M, and lost it all by 185 M | imitation alone: 0 of 4.  Its factories built 190 - 370 labs and no boiler: no power, no research, and - with nothing polluting - no attack either |

1. **A model that is too mild trains a policy that dies** (`v0`).
2. **The decision rate.**  A hand craft takes 30 ticks, a WAIT 600.  Keeping the hands busy
   with one more craft is never quite useless, and under attack a hand-made repair pack is
   worth real reward, so the policy of `v1` decided every 1.2 game seconds: 40 000 decisions
   for a game.  Training episodes were truncated at 9000 decisions, bootstrapped correctly -
   and the last hours of the game, where 155 of the 300 points are, were never visited.
   Longer episodes fix that (`v3`); a cost per decision alone does not (`v2`).  With both, the
   mean episode fell from 11 500 to 7 400 decisions while the share of launches rose from a
   quarter to 88 % - for a while (item 7).
3. **The stall rule compared the wrong sum.**  `MacroVecEnv` ends an episode after 45 game
   minutes without progress, "progress" being a positive sum of the reward terms other than
   time.  With a decision cost of 0.003 and a loss penalty in that sum, the slow research of a
   half-second step no longer counted, and episodes were cut off in the middle of the
   rocket-silo research: 30 - 72 % of the episodes of `v3` ended that way while it was
   launching in 13 - 59 %, and all of them at its end.  Progress is now the sum of the terms
   that reward getting somewhere (`COST_TERMS` are excluded; `tests/test_macro_vec.py`).
4. **Imitation is not a shortcut here.**  The scripted strategist is a planner with memory;
   60 % of its decisions can be predicted from the observation, which is enough to launch in
   the simulator when the strategist takes every other decision, and in 64 % of the games when
   it takes none.  The clone is brittle where it matters: in the real game it never built a
   boiler.  PPO started from it did well for 80 M steps and then lost the launch like every
   other run (item 7); the policy that launched in the real game was trained from scratch.
5. **What the simulator lets a policy get away with, it will do.**  The eight real games of
   the `v3` checkpoint showed one such thing at once: four factories met their first attack
   with 0 - 23 turrets and no magazines, and answered it by hand-crafting repair packs
   (150 - 350 such decisions in the first hour).  In the simulator repairs undid 60 - 95 % of any
   damage while packs lasted and attackers that nobody shot left after ten minutes; in the
   game thirty biters take a building down faster than anything can mend it, and they stay.
   The attack model was corrected (docs/SIM.md section 12.1, `repair_rate`, `chew_dps`,
   `raid_seconds`) and training continued on it (`v5`).  This is the loop of section 7.3 of
   DESIGN.md again: play real games, find what the simulator forgives, fix the simulator.
6. **... and the next thing, and the next.**  Sixteen more real games (`v4`, `v5`) gave no
   launch and two more findings.  *Decoys:* victims were drawn in proportion to machine counts, so
   the policies kept hundreds of idle copper and coal drills (up to 519 of one kind, 1 - 5 at
   work) that absorbed the simulated losses; real biters go for what pollutes, ate the iron
   drills, which were at work, and four of five factories that reached the limit ended with
   0 - 8 iron drills and no iron plates.  *Onset:* the model's first attack was fitted to a
   strategist with 60 - 100 machines in the first hour (1.0 - 1.3 h); the learned policies have
   60 - 209 machines after 20 minutes in 21 of 24 games, and their first contact came after
   18 - 67 minutes (median 29), in 7 games before the first turret stood.  Both are corrected
   (`victim_idle`, `map_absorb`, `cloud_seconds`), and the correction did what it should: the
   `v7` checkpoint lost no factory in eight real games.
7. **The runs are not stable, and the limit on decisions is the reason to suspect.**  Five
   times a policy that launched in 51 - 95 % of the simulated games lost half or more of its
   launches - four times all of them - within 50 - 100 M steps (`v3`, `v5`, `v6`, `v7`, `v8`; `ws` took 120 M), each time
   by deciding more and more often until its episodes ended - on the stall rule after 3.4 -
   5 game hours, or, without that rule, on the 20 000 decisions after 6 (`v8`).  For `v3` the
   broken stall rule explains it.  For the others the suspect is what every one of these
   limits has in common: the policy can reach it at will, and the episode is then cut off
   with the critic's value of the cut-off state as if it were a time limit.  Nothing after
   the cut ever corrects that value, so a policy can drift towards a cut-off that the critic
   likes.  A limit on game time is not reachable at will; a limit on decisions or on
   "progress" is.  Two fixes were tried and did not help: ending stalled episodes without a
   bootstrap (`v6`, `PPOConfig.stall_is_terminal`) and removing the stall rule together with
   most of the loss penalty, which at 0.1 per machine cost 60 - 450 points in the real games
   of `v7` against 155 for the rocket (`v8`).  A third refutes the suspicion as the whole
   story: with no bootstrap at any limit (`v9`) the run followed `v8` to the percent.  In `v9`
   hand crafts went from 57 % to 80 % of all decisions within 25 M steps while ten-second
   mining fell from 13 % to 2 % and WAIT to nothing.  What remains is the plainest
   explanation: a cost of 0.003 per decision is far below the noise of the advantage
   estimates, and the entropy bonus pulls towards the uniform policy, in which nearly every
   valid action is a half-second craft or a two-second build.  A cost ten times as large
   (`v10`) is felt at once - and with the stall rule on, the policy stops making progress
   and lets the episode end.  The decision rate wants a structural answer (hand crafts that
   take longer, or queue a batch), not a price.  Until a recipe is stable, checkpoints
   are picked by hand from the training curve (`ckpt_mid_a.pt`, `ckpt_1010M.pt`) or by
   `ckpt_best.pt`, which is saved whenever the mean return of the last 512 episodes peaks
   but inherits its record from the run it was resumed from.
8. **The real game needs more decisions than the simulator.**  The `v7` checkpoint launches
   after 8 900 decisions and 6.2 game hours in the simulator.  In the real game it used all
   20 000 decisions in 5.5 - 12.7 game hours without a rocket, and with 45 000 allowed it
   launched once in eight games (21 256 decisions, 9.15 h): there it decides about twice as
   often and progresses more slowly.  Why is not yet known.

Both real launches are audited like the others (`scripts/audit_trace.py`, exit status 0).
`runs/play/real_defence_v7b_enemies_s200.jsonl`: 9.15 game hours, 21 256 decisions, all 61
technologies, 70 442 enemies killed, 2 338 machines lost, 2 802 gun turrets made (1 159
standing at the end) and 76 flamethrower turrets, 66 158 magazines, 2 467 repair packs,
evolution 0.59.  The launch of the `v3` checkpoint on seed 300 is audited like the others
(`scripts/audit_trace.py runs/play/real_defence_v3a_enemies_s300.jsonl`): 11.06 game hours,
16 552 decisions, all 61 technologies including the military ones, 51 964 enemies killed,
1 556 machines lost and rebuilt - the silo among them, with 55 rocket parts in it - 332 gun
turrets made (274 placed) and 378 flamethrower turrets (81 placed), evolution 0.58 at the
launch.

## 12. The training collapse: diagnosis and fix

**Note, 2026-12-02 (merge into `Yunushans_Branch`).**  `docs/STABILITY_NOTES.md` was written in parallel on another branch and finds that no recipe it tried is stable, with a decision cost of 0.01.  The two were measured independently: different recipes, seeds and machines.  The recipe of this section has not yet been run on the seeds of that study, so the two accounts are not reconciled and neither refutes the other.

**Symptom.**  Three of the four runs of the recipe of section 9 (`--stall-minutes 45`, 5 000
decisions per episode, `gamma` 0.999 per 10 game seconds) lost their launches.  With seed 2 the
default MDP learned to launch at 57 M decisions, peaked at 52 % of the training games at 68 M
and launched in none of 256 games at 120 M, with or without the 5 000-decision cap of the
evaluation, researching 38 of 47 technologies.  The research-switching MDP with seed 2 peaked
at 64 % at 86 M and launched in none of 256 games within 5 000 decisions at 120 M (50.4 % given
20 000 decisions; 0 % at 30 technologies after a continuation to 200 M).  The 95 % policy of
seed 1 (`sim_slots_v1`), continued from 118 M to 160 M (`runs/scr_hc_ctrl`; the stretched
schedule raises the learning rate 2.9-fold and the entropy coefficient 1.9-fold at the resume),
ends at 0 % as well.  The fourth run, research switching with seed 1, launched in 94 % after a
continuation to 200 M (`runs/sim_rswitch_to200M`, peak at 193 M).  Every collapsed policy of the
default MDP ends in the same state: about 37 of 47 technologies, research no longer started
although the packs for the next technologies are in stock, more and more half-second hand
crafts, training episodes ending on the 5 000-decision limit after about three game hours.

**How it was examined.**  Checkpoints from before a collapse (`ckpt_best.pt` of the seed-2 runs
at 78.6 M and 85.2 M, `sim_slots_v1` at 118 M, and later the best checkpoint of a run with the
first fixes, `runs/sim_fix_s1` at 65.5 M) were continued with one or more settings changed for
35 - 46 M decisions and evaluated in 256 games (`runs/scr_*`, 44 arms); the unchanged control
collapses or declines from each of them.  Two scripts measure what the trainer sees:
`scripts/critic_check.py` compares the critic with the real discounted returns (by game hour,
by action group, at RESEARCH decisions) and `scripts/advantage_check.py` the advantages the
trainer computes, by action group and game phase.  Three effects were found.

**1. Starting a research is penalised.**  At the healthy seed-2 checkpoint the advantage of
RESEARCH actions is -0.20 standard deviations below the batch mean, the most negative of all
groups; the reward at the decision is negligible, the critic's value falls when the research
starts:

| research started in game hours | decisions | critic: value change | real return: change |
|---|---|---|---|
| 0 - 2 | 7 539 | -0.03 | 0.000 |
| 2 - 4 | 2 688 | -0.78 | -0.002 |
| 4 - 12 | 781 | -2.27 | -0.005 |

Starting a research costs nothing in reality, but the critic rates "research running" below
"laboratories idle" - plausibly because a late technology is mostly seen running while it is
stuck.  The gap is charged to the start; the matching gain appears when the research finishes,
hundreds of decisions later.  A late technology is chosen once per game, so its probability
erodes until it is never chosen and research ends at about 37 technologies.  At the end of its
training `sim_slots_v1` shows almost no gap (-0.006); it opens during further training.  The
same arithmetic erodes LAUNCH: a launch ends the game, its advantage is the reward minus the
critic's value of the ready rocket, and that value is slightly too high (-1.31 standard
deviations at a checkpoint that launches in 94 % of its training games), so a finished rocket
waits.  **Fix:** `--force-research` (`MacroSpec(force_research=True)`, `docs/MACRO_SPEC.md`
section 11): while no research runs and a technology has all its packs in stock, only RESEARCH
actions are valid.  Continued with it, the three checkpoints launch in 91.8 %, 73.8 % and
56.6 % of 256 games given 20 000 decisions (`scr_hc_force`, `scr_ds2_force`, `scr_rs2_force`;
their controls 0 %).  `lambda_tau` 10 (lambda per game time) also kept the seed-2 checkpoint
launching (62.9 %, `scr_ds2_lam`), presumably because the advantage of a late research start
then reaches the research progress that follows it; it was not tried further.

**2. Exits that faster play reaches.**  The 5 000-decision limit and the stall rule end an
episode at a point that deciding faster reaches sooner, and both are bootstrapped from the
critic's value of a state that is never followed further; the critic of a collapsed policy
overestimates the real return by 27 (49.7 against 23.0).  **Change:** training episodes bounded
by 12 game hours and a decision limit of 20 000, no stall rule.  In the continuations this
added 2 - 12 points to forced research (93.4 %, 81.3 % and 68.4 %, `scr_*_force_free`; all
evaluated with 20 000 decisions).  It matters more for policies that decide often, which need
more than 5 000 decisions for a game (below).  From scratch, with seed 1 the two changes learn
the end-game sooner than the old recipe (11 % of the training games launching at 37 M against
a first launch at 76 M); with seed 2 later (none by 85 M against 1 % at 57 M).

**3. The discount's horizon.**  With these two changes the runs still declined after their peak
(`runs/sim_fix_*`, stopped at 80 - 85 M): seed 1 from 62 % of the training games at 63 M to
18 % at 80 M, seed 3 from 66 % at 50 M to 33 % at 80 M; seed 2 had not launched by 85 M and
research switching reached 3 %.  The policy decides more and more often - WAIT and MINE give
way to hand crafts; continued from the s1 checkpoint, 15 650 decisions per game at 9.2 game
hours - and launches less.  `gamma` 0.999 per 10 s halves the value every 1.9 game hours.  A
launch about nine hours out with probability one half is then worth 0.5 x 100 x 0.698^9.3,
about 1.8, of a start value of about 60, and seen from the second game hour a launch
probability lower by 0.2 costs 0.2 x 100 x 0.698^7.3, about 1.4 - little against the research
rewards of the hours in between.  The drift is plausibly what the objective asks for, and the
launch goes with it.  Continued from the best checkpoint of `sim_fix_s1` (65.5 M, 55 % of its
training games launching), the latest checkpoint of each arm evaluated with 20 000 decisions:

| change from the control | evaluated at | launches | decisions per game | game hours |
|---|---|---|---|---|
| none (`gamma` 0.999) | 104.9 M | 49.6 % | 15 650 | 9.2 |
| **`gamma` 0.9995** (half-life 3.9 game hours) | 111.4 M | **77.7 %** | 6 010 | 10.0 |
| `gamma` 0.9997 | 104.9 M | 55.9 % | 5 730 | 10.9 |
| `gamma` 0.99999 and a cost of 0.004 per game second | 104.9 M | 68.0 % | 5 740 | 10.8 |
| critic trained to the 0.45 / 0.40 expectile (`value_expectile`) | 111.4 M | 33.6 % / 16.8 % | 16 780 / 18 510 | 8.7 / 9.4 |
| lower entropy bonus (0.001 to 0.0002) | 104.9 M | 32.0 % | 16 260 | 9.5 |
| launch reward 500 / 1 000 | 104.9 M | 55.9 % / 0 % | 7 950 / 8 430 | 10.9 / 12.0 |
| `lambda_tau` 10 | 111.4 M | 38.3 % | 11 220 | 10.9 |

The arms evaluated at 111.4 M had 6.5 M decisions more to drift than the control.  A
pessimistic critic makes it worse, so the drift is not an optimistic critic charging long
actions too much for their time; a longer horizon stops it.  A weaker discount also weakens the
pressure to be fast: with 0.9997 and with an explicit price of time the games take 10.8 - 10.9
hours, and fewer fit into the 12-hour limit.  From scratch, an explicit price of time with
`gamma` 0.99999 was worse (`runs/sim_fixg_*`, stopped at 35 M: no game had ended, hand crafts
55 - 86 % of the decisions): an untrained critic cannot yet tell that a 60-second WAIT and 120
half-second crafts cost the same time, the long action is charged in full at once, and the
early policy crafts busily.  Two further variants were tried from scratch and stopped early;
their options were removed again: the price raised from zero over the first half of training
(`runs/sim_ramp*`, confounded with the 12-hour limit as a real end, see below) and switched on
once the policy researched most of the tree (`runs/sim_sw_*`, `runs/sim_rswitch_sw_s2`; stopped
at 59 - 68 M with mixed results - worse than without the switch for seed 3, better for seed 2
and for research switching).  Making the 12-hour limit a real end
(`--env-cfg time_limit_terminal=True`) slowed learning from scratch badly
(`runs/sim_fixterm_s1`: no launch at 50 M where the same seed launched in half its games at
46 M); the optimistic value of the cut-off seems to draw the early policy towards the late
game.  In the continuation its checkpoint was taken before the limit was first reached, so that
arm measured nothing.  **Change:** `--gamma 0.9995`.

**4. Nothing pushes back against busy play.**  With `gamma` 0.9995 two of four runs still
drifted (below: 11 100 and 14 500 decisions per game at 200 M, about 70 % launches); continued
from the best checkpoints of seeds 3 (111.4 M) and 1 (85.2 M) with the same schedule, the
controls fall to 25.8 % at 150.7 M and 36.7 % at 124.5 M (the checkpoints evaluated).  A
drifted policy spends 62 - 79 % of its decisions on hand crafts, 38 - 63 % on crafts of items
the stockpile already holds at or above the cap: in one simulated game of the seed-3 policy
(thirds of the game) the median stock before a craft was 741 and later 1 534 stone furnaces, 764
wooden chests, 895 poles, 1 438 iron sticks, 2 912 electronic circuits - machines stop at the
stock cap (50 for a placeable item), hand crafts do not.  Blocking them together with forced
launch (`craft_cap` + `force_launch`, `runs/scr_*_cap_launch`, `docs/MACRO_SPEC.md` section 11)
made the policy busier elsewhere: seed 3 2.3 % at 19 550 decisions per game, research back at
39 technologies; seed 1 33.2 % against 36.7 % for the control.  The pressure has no counterweight: a
cost that every decision pays (`decision`) is the same for crafting and for waiting at the
moment of choice, and the normalisation of the advantages per batch removes it.  A cost that
only active decisions pay - every action but WAIT and WAIT_LONG (`RewardConfig.action_cost`) -
separates the two at every step:

| continued from | evaluated at | control | `action_cost` 0.002 | `action_cost` 0.005 |
|---|---|---|---|---|
| seed 3, 111.4 M | 150.7 M | 25.8 %, 12 400 decisions | **75.8 %**, 8 200 | 44.9 %, 8 820 |
| seed 1, 85.2 M | 124.5 M | 36.7 %, 8 370 | **69.9 %**, 7 280 | 69.5 %, 4 750 (at 131.1 M) |

**Changes:** `--reward-cfg action_cost=0.002`, and `--force-launch` (while a rocket is ready,
LAUNCH is the only valid action, so the eroded LAUNCH of finding 1 cannot keep a rocket waiting;
`docs/MACRO_SPEC.md` section 11).

Without forced research, from the first seed-2 checkpoint, these collapsed as the control did
(0 launches at 120 M, 35 - 38 technologies): no stall rule; a cost per decision of 0.003, 0.01
or 0.03 (with or without the stall rule); a decision limit of 30 000; no bootstrap at any limit;
`gamma` 0.9999 or 0.99999 with a cost per game second; a warm-up without learning after the
resume (`--resume-warmup`, section 5).

**The recipe.**  `--force-research --force-launch --max-steps 20000 --gamma 0.9995
--reward-cfg action_cost=0.002`, no stall rule, the other settings of section 9.  From scratch,
on a schedule of 200 M decisions (longer than section 9's 120 M), evaluated in 256 games with at
most 20 000 decisions and 12 game hours (`runs/sim_ac_*`, `runs/sim_rswitch_ac_s2`); for
comparison the same seeds without the last two changes (`runs/sim_g9995_*`,
`runs/sim_rswitch_g9995_s2`):

| run | training games launching: first 1 % · 50 % · peak · at 200 M | evaluation at 200 M | decisions per game | game hours | without `action_cost` and `force_launch` |
|---|---|---|---|---|---|
| seed 1 | 82 M · 116 M · 93 % (179 M) · 82 % | **91.4 %** | 6 240 | 9.5 | 70.7 %, 11 120 decisions |
| seed 2 | 89 M · 110 M · 98 % (198 M) · 98 % | **97.7 %** | 4 680 | 7.8 | 95.3 %, 5 920 |
| seed 3 | 75 M · 101 M · 94 % (197 M) · 90 % | **92.6 %** | 7 380 | 8.2 | 67.6 %, 14 540 |
| seed 2, research switching | 56 M · 73 M · 96 % (197 M) · 94 % | **96.1 %** | 5 190 | 8.2 | 69.5 %, 9 950 |
| seed 4 (after the fix below) | 120 M · 138 M · 94 % (199 M) · 93 % | **98.4 %** | 4 890 | 8.4 | - |
| seed 5 (after the fix below) | 121 M · 139 M · 77 % (155 M) · 42 % | **61.7 %** | 10 580 | 10.9 | - |

Seeds 4 and 5 were trained after LAUNCH was given precedence over forced research (it had lost
LAUNCH for one decision when both could apply).  **Seed 5 drifted**: its training games
launching fell from 77 % at 155 M to 42 % at 200 M while its decisions per game rose to 13 900.
In a simulated game of its last checkpoint (15 140 decisions, launched at 10.8 game hours) 57 -
74 % of the decisions are hand crafts, above all of inserters (6 200 crafts, always at a stock
of 0: each goes straight into logistic science packs).  Unlike the crafts of finding 4 every
one of them is useful at the moment it is made - the policy hand-feeds a chain that assemblers
should run - so the cost per active decision does not stop it.  The drift is reduced, not
eliminated: one of six runs of the recipe shows it.

The first four learn to launch and keep it in evaluation.  Their training curves show no dips like
those of the runs without the active-decision cost (where seed 1 fell to 27 % and seed 3 to
53 % of the training games after their peaks), except a smaller late one of seed 1 (93 % at
179 M, 80 - 82 % at 200 M).  No evaluation game ends on the 20 000-decision limit (16 % of
seed 3's games did without the last two changes); the 2 - 7 % that do not launch run out of
the 12 game hours, and 90 % of the games take at most 6 400 - 10 900 decisions (a repeat
evaluation of the four checkpoints, 256 games each).  The first recipe ended at 0 % with the same seed 2 in the
default MDP.  What remains: the number of decisions per game still creeps up late in training
(seed 1: 3 900 at 150 M, 5 800 at 200 M, while its training launches fell by 11 points; its
evaluation at 200 M still gives 91.4 %), the games take 7.8 - 9.5 game hours where
`sim_slots_v1` took 7.3 under the same limits (`runs/sim_slots_v1_eval20k`), and seeds 1 and 2
learn the end-game later (50 % of the training games at 116 M and 110 M against 102 M for
`sim_slots_v1`; seed 3 at 101 M, research switching at 73 M).  In the real game the seed-2 policy launched on 5 of the 8 maps
under the logistics abstraction (median 6.7 game hours; two maps ended on the 20 000 decisions
with about 10 500 machines, stalled at rocket-silo for want of oil products: their pumpjacks
were blocked by a pole line, section 13).

**5. The critic misjudges actions, and lambda 0.95 lets it decide.**  At its best checkpoint
(157 M) seed 5 still built 6 - 12 inserter assemblers per game, but they stood idle for two
game hours for lack of electronic circuits, which hand crafting makes on the way; by 200 M it
built none.  `scripts/critic_check.py` compares, per action group, the critic's change across a
decision V(s') - V(s) with the change of the real return: for seed 5 at 200 M the critic
understates BUILD by 0.104, research starts by 0.148 and MINE by 0.079 and overstates hand
crafts by 0.068, where the real return changes by at most 0.03; for seed 4 the same errors are
at most 0.061.  `scripts/advantage_check.py` shows BUILD with the most negative advantage of the
ordinary actions (-0.071 standard deviations; seed 4: -0.015).  GAE with lambda 0.95 per
decision looks about 20 decisions ahead - ten game seconds of hand crafts.  Beyond them the
advantage rests on the critic: it is the rewards of those decisions plus a lambda-weighted mean
of the values of the states they pass through, minus V(s).  An error of the critic that the
action leaves in the state for longer than that (a stock it raised, say) enters the action's
advantage almost in full; one that is gone at the next decision enters with weight 1 - lambda,
5 %.  With lambda near 1 the advantage is the real return minus V(s), and no error of a later
value enters.  Continued from seed 5's best checkpoint to 200 M:

| lambda | evaluation at 200 M | decisions per game |
|---|---|---|
| 0.95 (control) | 18.4 % | 16 590 |
| **0.99** | **88.3 %** | 4 940 |
| 0.998 | 48.1 % | 8 680 |
| 0.95 per 10 game seconds (`--lambda-tau 10`) | 74.2 % | 7 010 |

Four new runs from scratch with the recipe and `--gae-lambda 0.99` (`runs/sim_lam99_s*`, 2.0e8
steps, 256 evaluation games each) did worse than the recipe: seed 1 48.8 % (recipe 91.4 %),
seed 3 75.4 % (92.6 %), seed 5 68.0 % (61.7 %), seed 6 4.3 %.  All four peaked at 72 - 95 % of
the training games between 96 M and 177 M and drifted after it, while their decisions per game
rose to 9 300 - 16 300.  So lambda 0.99 rescues a drifted policy but does not keep a policy
from drifting; the recipe keeps lambda 0.95.

**6. From scratch, about one run in three drifts, whatever is changed.**  Each line is the
recipe with one change, trained from scratch for 2.0e8 steps and evaluated in 256 games
(launches, decisions per game, game hours; the recipe's own results: seeds 1 - 4 91.4 - 98.4 %,
seed 5 61.7 %, seed 6 28.5 % with 13 760 decisions and 11.4 hours, `runs/sim_rec_s6`):

| change | runs | seed: evaluation at 200 M |
|---|---|---|
| `--learning-rate 1.5e-4` | `sim_lr15_s*` | 5: 83.2 %, 6 420, 9.1 h · 6: 98.4 %, 7 950, 8.3 h · 1: 7.4 %, 18 860, 10.6 h |
| `action_cost` 0.01 | `sim_ac10_s*` | 5: 77.7 %, 4 880, 9.4 h · 6: 43.8 %, 3 190, 11.3 h |
| `action_cost` 0.005 and learning rate 1.5e-4 | `sim_ac05lr15_s*` | 5: 66.4 %, 7 730, 10.5 h · 6: 75.8 %, 8 170, 10.0 h |
| `action_cost` raised from 0.002 to 0.01 between 25 % and 50 % of the training (`action_cost_final`, `action_cost_ramp_start`, `action_cost_ramp_end`) | `sim_ramp_s*` | 1: 99.2 %, 1 900, 7.7 h · 7: 90.6 %, 3 200, 8.9 h · 5: 64.8 %, 7 880, 9.8 h · 6: 12.1 %, 6 850, 11.9 h |
| the decision limit as a real end, the budget used in the observation (`--env-cfg step_limit_terminal=True`, below) | `sim_slt_s*` | 1: 99.2 %, 5 730, 7.5 h · 3: 0.4 %, 20 000, 4.7 h · 4: 46.9 %, 10 250, 11.2 h · 5: 97.3 %, 4 220, 8.5 h · 6: 82.4 %, 8 680, 9.6 h · 7: 94.9 %, 5 980, 8.4 h |
| the same and the 12-hour limit as a real end (`time_limit_terminal=True`) | `sim_slt_tlt_s*` | 5: 63.7 %, 9 400, 10.6 h · 6: 0 %, 20 000, 6.5 h |

Two ways to fail show: games that run out of decisions long before the 12 hours (20 000
decisions after 4.7 - 8.4 game hours), and games with few decisions that are too slow for the 12
hours (a dear action cost removes the first and leaves the second).  The seed decides little:
the decision limit as a real end took seeds 5 and 6 from 61.7 % and 28.5 % to 97.3 % and 82.4 %
and seeds 3 and 4 from 92.6 % and 98.4 % to 0.4 % and 46.9 %.  A change has to be judged on
many runs; two prove nothing here.  The curve of the training games is no guide either: it
counts the games that end, lags the policy by a game's length times the number of envs, and
read 64 % for the run that evaluated at 0.4 %.  Section 14 bounds the drift with a KL anchor towards a reference chosen by evaluation
(eight seeds: one drift against three, a no-harm result from scratch; continued from a drifted peak it clearly helps).

The decision limit as a real end was the fix a reading of the code suggested.  Both limits are
truncations: the return of a cut game is bootstrapped from the critic (section 3.3), and the
number of decisions taken is not in the observation, so a game that runs out of decisions costs
the policy nothing it can see.  With `EnvConfig.step_limit_terminal` the limit terminates the
episode (value 0 after it) and the share of the budget used is one more observation feature;
the staggered first episodes are then cut through `MacroVecEnv.truncate_next`.  It does not
stop the drift (table), so the cause is not that the limit is invisible.

**7. The half-second craft is what a drift runs away with.**  The seed-3 policy that ends every
game on the decision limit (`runs/sim_slt_s3`, 256 simulated games of its last checkpoint)
spends 93 % of its decisions on hand crafts - 36 % on `craft(stone-furnace)`, then poles,
pipes, chests - where the 99 % policy of seed 1 passes the time with MINE (28 % of its
decisions `mine(iron-ore)`).  It decides 4 600 times per game hour against 700, and it is slower in
game time as well: 25 technologies at hour 2 against 36 for seed 1 and 37 for its own best
checkpoint.  So busy play is not what the objective asks for.  Nor does the trainer push
against it: at that checkpoint `scripts/advantage_check.py` gives hand crafts an advantage of
+0.001 standard deviations relative to the batch and MINE -0.022.  Between a craft nobody needs
and ten seconds of mining the estimate is flat, and a policy may wander along a flat direction.
What makes this one fatal is the arithmetic of durations: when a share q of the decisions takes
half a second and the rest ten, a game takes about 1 / (1 - q) decisions per ten seconds - 5 at
q = 0.8, 14 at q = 0.93 - so a modest shift of the policy multiplies the decisions per game.

`MacroSpec(craft_ticks=120)` (`--craft-ticks 120`, `docs/MACRO_SPEC.md` section 11) makes a
CRAFT decision last two seconds, as long as a BUILD; the craft runs in the queue as before.  No
decision but the few RESEARCH starts is then shorter than two seconds, and 20 000 decisions
cannot be spent in less than 11.1 game hours.  The recipe with it, and with `--craft-cap` as
well, from scratch:

| run | training games launching: first 1 % · 50 % · peak · at 200 M | evaluation at 200 M | decisions per game | game hours |
|---|---|---|---|---|
| `sim_ct120_s3` | 55 M · 63 M · 78 % (198 M) · 76 % | 84.0 % | 5 740 | 9.8 |
| `sim_ct120_s4` | 53 M · 82 M · 84 % (156 M) · 64 % | 64.8 % | 7 580 | 10.4 |
| `sim_ct120_s5` | 67 M · 77 M · 89 % (158 M) · 85 % | 79.3 % | 5 600 | 9.6 |
| `sim_ct120_s6` | 56 M · 64 M · 83 % (190 M) · 69 % | 88.7 % | 6 360 | 9.7 |
| `sim_ct120cap_s3`, `_s4`, `_s5` (with `--craft-cap`) | peaks 4 %, 0 %, 15 % | 0 %, 0 %, 2.3 % | 11 280 - 14 870 | 12.0 |

With two-second crafts no run collapses and none passes 90 %.  The filler crafts are gone - the
last checkpoints of seeds 3 and 4 pass the time with MINE (about half and a third of their
decisions), 500 - 700 decisions per game hour - and the launch is learned earlier (half of the
training games launching at 63 - 82 M; the recipe: 101 - 139 M).  But the games are
slower, 9.6 - 10.4 hours against 7.5 - 8.5 for the recipe's good runs, and every failure is a
game that runs out of the 12 hours.  The start is nearly as fast as before (21 - 24
technologies in the second game hour against 24 - 26 with half-second crafts); the policies
fall behind between hours 2 and 5 (42 - 44 technologies in the fifth hour against 45), and seed
4 drifts again at the end, into building (about 600 steel furnaces for iron per game, its
training games launching down from 84 % to 64 %) - the same wandering along a flat direction,
without the multiplier.  With `--craft-cap` on top the policy never learns
to launch: it places stone furnaces instead (46 % of the decisions of `sim_ct120cap_s3`), which
empties the stock below the cap for the next craft.

**Where this leaves the recipe.**  Unchanged: of six runs four reach 91 - 98 % and two drift.
`--craft-ticks 120` exchanges the collapse for slower games (65 - 89 % in four runs) and is a
variant, not part of the recipe.  `step_limit_terminal` and the cost schedule are options that
were tested and are not part of it either.  What the search has not found is the force that
moves a policy along the flat directions; lambda, the learning rate, the cost and the limits
each change which runs drift, not whether a run in three does.

## 13. The real game: why maps failed, and what it took

Everything here is the real game under the logistics abstraction (virtual logistics, enemies off,
at most 14 game hours and 20 000 decisions, one game per map and policy).  The policy is the
seed-2 policy of the recipe of section 12 (`runs/sim_ac_s2`) unless another is named.

**The failures are not the training collapse and not dry drills.**  On `master` after the merge
(`5b242da`) the policy again launches on 5 of the 8 standard maps, the same three failing
(`runs/eval_real_baseline_1203_ac_s2.json`), and on 12 of 16 maps that nothing had used before
(seeds 7000 - 7030, `runs/eval_real_heldout_1203_ac_s2.json`).  All seven failed games stall on
oil: the late science packs and the rocket parts starve while iron plates pile up (68 000 -
122 000 in stock at the end), and the policy answers with more machines (8 000 - 12 000 against
about 2 000 in a game that launches).  The earlier account (iron drills that run dry and leave
the machine count, `DESIGN.md` section 7.6) is not what these traces show.  Two causes:

* **Too few wells are known (5 of the 7).**  The executor widens its oil search ring by ring and
  stopped at the first ring with `min_wells` = 3 wells (the executor's default then; it is 8 now).  Maps 100, 7016, 7020, 7022 and 7024 then
  have 3 or 4 wells, the policy builds a pumpjack on each and has none left, and the yield of a
  well decays in the game (map 100: 147 000 crude oil per hour early, 53 000 at the end; the
  simulator then kept the yield constant; `SimConfig.oil_depletion` models the decay and is the default since issue 60, `docs/SIM.md` section 6).  Told to look until it knows 8 wells, the executor finds 13
  - 24 on the same maps, the next field 38 - 93 poles away.
* **The next pumpjack needs a pole line the stock never holds (2 of the 7).**  The wells of a map
  lie in several fields.  On map 200 the first field has one well and the next pumpjack needs
  113 small poles; on map 500 the third needs 85.  Machines stop making an item at its stock cap,
  50 for a pole, so `BUILD(pumpjack)` stays masked: map 200 has one pumpjack from hour 1 to hour
  9.2 with 15 wells free and 471 pumpjack items crafted and waiting.  In the simulator every
  pumpjack after the first costs one pole, and the observation clamps `pole_need` at 40, so the
  policy has never met a second line.

**The survey** (`scripts/pole_survey.py`, 48 fresh maps, seeds 3000 - 3094; 30 electric drills
per ore placed before the pumpjacks, as a factory has them by then; `runs/pole_survey.json`):

| quantity | p10 / median / p90 |
|---|---|
| wells known to the executor (measured at `min_wells` 3) | 4 / 8 / 21 (10 of 48 maps have 4 or fewer) |
| oil fields per map | 1 on 17 maps, 2 on 22, 3 on 8, 4 on 1 |
| wells of the first field | 1 / 4 / 10 (fewer than 3 on 14 maps) |
| pole line to the first field | 6 / 27 / 70, at most 84 |
| pole line to a later field | 27 / 47 / 105, at most 168 |
| poles of a pumpjack inside a field | 1.6 on average |
| later drill placements on an ore that need a new line | 67 of about 5 600 |

**What was tried.**

* *Oil fields in the simulator* (`SimConfig.oil_fields`, opt-in; `docs/SIM.md` section 4): the
  wells of an episode are split among 1 - 4 fields with the surveyed probabilities and the first
  pumpjack of each field takes that field's line.  Four runs of the recipe from scratch with
  `--sim-cfg "oil_fields=(0.35,0.46,0.17,0.02)"` (`runs/sim_oilf_s*`) launch in 93.0, 85.2, 97.7
  and 96.9 % of 256 simulated games; the old policy scores 92.6 % in that simulator (97.3 % with
  one field), so the simulator reproduces the failure less often than the game shows it.
  That mix was surveyed with `min_wells` 3.  With 8, the executor's default now, the same 48
  maps have 1 / 2 / 3 / 4 / 6 fields on 4 / 20 / 17 / 6 / 1 maps, and `SURVEYED_OIL_FIELDS` is
  (0.08, 0.42, 0.35, 0.15) since issue 37 (`runs/pole_survey_master_0d8dd60.json`).  The poles
  for all pumpjacks of a map are then 86 / 161 / 259 in the simulator (p10 / median / p90)
  against 57 / 148 / 270 on the maps; with the earlier mix 54 / 114 / 200.  Stored policies
  launch about as often on either mix, in 256 simulated games each (`runs/oilmix_eval/`; the
  simulator's maps have 8 to 24 wells now):

  | policy | trained with | one field | earlier mix | mix of issue 37 |
  |---|---|---|---|---|
  | recipe, seed 1 | one field | 94.5 % | 93.0 % | 91.4 % |
  | recipe, seed 2 | one field | 97.3 % | 94.9 % | 95.3 % |
  | oil fields, seed 1 | earlier mix | 96.1 % | 92.2 % | 91.4 % |
  | oil fields, seed 2 | earlier mix | not run | 86.7 % | 84.0 % |
  | oil fields, seed 3 | earlier mix | 98.4 % | 97.3 % | 97.3 % |
  | oil fields, seed 4 | earlier mix | not run | 97.3 % | 96.5 % |

  The mean change from the earlier mix to the new one is -0.9 points (-2.7 to +0.4), inside
  what 256 games resolve.  Nothing was trained with the new mix.
* *A wider oil search* (`--min-wells 8` on `play.py` and `eval_real.py`; the executor's
  `min_wells`, 3 by default then, 8 since issue 18).
* *A stock cap of 200 for electric poles* (an experiment: `cap_base` of the pole items raised for
  the run; it is a change to the default game and is not part of this code).

| policy | oil search | pole cap | standard 8 | held-out 16 | all 24 | median hours of a launch |
|---|---|---|---|---|---|---|
| recipe, seed 2 | 3 wells (default) | 50 | 5 | 12 | 17 | 6.4 |
| recipe, seed 2 | 8 wells | 50 | 6 | 16 | 22 | 7.1 |
| oil fields, seed 3 | 8 wells | 50 | 7 | 15 | 22 | 7.3 |
| recipe, seed 2 | 8 wells | 200 | 8 | 16 | **24** | 6.6 |
| oil fields, seed 3 | 8 wells | 200 | 8 | 16 | **24** | 7.6 |

(`runs/eval_real_wells8_1203_*.json`, `runs/eval_real_polecap_1203_*.json`.)  The wider search
fixes every oil-poor map and changes no other game.  The policy trained with oil fields launches
on map 200, where it saves poles for three hours and then builds eight pumpjacks, but fails on
maps 500 and 7000 with two pumpjacks and about 50 poles: it learned to save for a later line in
some games only.  With the pole cap at 200 both policies have 9 - 11 pumpjacks within two hours
on every map that failed, and launch on all 24.  The old checkpoint needs no retraining.

So the failures were two rules of the abstraction, not the policy.  Raising the pole cap and
making the wider search the default are changes to the default game (the cap is `spec.py`, and
the simulator's reference games change with it); they were proposed separately (issue 18) and agreed by both owners on 2026-12-04: `CAP_POLE = 200` in
`spec.py` (no part of a fingerprint, so checkpoints load as before), and `min_wells` 8 in the executor.  24 of 24 is one
checkpoint per policy on 24 maps: it says these two causes are gone, not that every map launches.

## 14. The KL anchor

Section 12 leaves one run in three of the recipe drifting after its peak.  The drift is not a jump: in
`progress.csv` the KL of every update to its rollout policy (`loss/approx_kl`) is the same in healthy and drifted runs
(median 0.009, 0.003 - 0.033; after 40 M decisions one KL early stop in `sim_slt_s3` and one in `kl_ctrl_s8`), while a drifted policy walks over some 400 such updates from 31 % to 86 %
hand crafts and from 10 % to 0.2 % WAIT (`sim_slt_s3`, 60 M to 160 M).  The clipped surrogate bounds each step, not where the
steps lead, and finding 7 says the advantages along that walk are flat.  The anchor is a bound on where they lead: a KL term
towards a reference policy in the policy loss,

```
loss = PPO loss + anchor_coef * mean over the batch of KL(reference || policy)      (anchor_kl "forward"; "reverse": KL(policy || reference))
```

over the valid actions of each state (`distributions.kl`).  The forward direction is the cross-entropy to the reference: it charges
an action the reference takes for losing its probability, which is how the drifts of section 12 look (WAIT, late RESEARCH,
seed 5's inserter assemblers); the reverse direction charges almost nothing for dropping an action.  With advantages normalised
to unit spread, a KL-regularised policy settles near log(policy / reference) = A / `anchor_coef`, so a coefficient of 0.1 lets a
flat-direction nudge of 0.02 standard deviations move a probability by about a fifth of itself and a real advantage of 0.5
through.  It costs one forward pass of the reference per minibatch.

**Which reference.**  A reference that follows the policy (a lagged copy, an average of its weights) slows every movement by the
same factor, good and bad: it bounds speed, not destination.  (That is a reason, not a result: the slower policy of section 12
finding 6, `--lr 1.5e-4`, moved only about 15 % less per update - median `loss/approx_kl` 0.007 against 0.008, summed over 100 M
to 200 M 2.6 - 2.8 nats against 3.0 - 3.3 for the recipe - so a lagged reference is untested, not rejected.)  So the reference
is fixed and moves only when an evaluation says the policy is better:

* `--anchor-ref CKPT`: the policy of that checkpoint, fixed (a continuation from a snapshot names it again; snapshots do not carry
  the reference).
* `--anchor-eval-steps N`: every N decisions (with the snapshots, `--snapshot-steps N`, these are the same policies) the policy
  plays `--anchor-eval-episodes` (256) simulated games on fixed maps (seed + 30 000, the same maps every time, so scores compare
  without the noise of different maps).  The first policy that launches in `--anchor-start` (0.5) of them becomes the reference;
  after that a policy replaces it when it launches in `--anchor-margin` (3 points, the noise of 256 games) more than the reference
  did.  The evaluations start once the training games launch in `--anchor-eval-gate` (0.1) of their games.  With both options the
  given reference is scored once on the same maps before the first comparison.

The reference and its scores are stored in the checkpoints (`anchor`), so a resume keeps it; `anchor_log.json` lists every
evaluation (`taken` when the policy became the reference).  Whenever a reference exists, `progress.csv` carries a drift meter
measured before each update on states of the batch: `anchor/kl_fwd`, `anchor/kl_rev` and the share of each action group under
the policy and the reference (`anchor/p_craft`, `anchor/ref_craft`, ...), also with `--anchor-coef 0`, where training is
unchanged (the meter draws no random numbers; `tests/test_anchor.py`).  An anchor evaluation takes about as long as its longest
game (2 - 4 minutes on the RTX 4070 SUPER), so evaluating every 1e7 decisions adds about half an hour to a run of 2e8.

`scripts/drift_kl.py RUN A B` measures how far a policy moved between two checkpoints (both KLs on the states each of them
visits, by action group and game hour), and `scripts/anchor_report.py RUN...` puts a set of runs side by side: final evaluation,
peak by `scripts/select_checkpoint.py` on fresh games, the drop between them, the references.

### Results (2026-12-08 / 09)

Simulator results under the logistics abstraction, all with the recipe, 2.0e8 steps and a final evaluation of 256 sampled games
(`runs/kl_*`; the peak and the drop are those of `scripts/anchor_report.py`: the best policy by `select_checkpoint.py` on fresh
games against the final evaluation, a drop of more than 10 points counts as a drift).

**Step 0: how far a drift goes.**  `drift_kl.py` between the peak and the last checkpoint of the old drifted runs: `sim_rec_s6`
(138 M to 200 M) KL(peak || last) 2.4 and KL(last || peak) 1.8 nats; `sim_ac_s5` (157 M to 200 M) 1.9 and 1.5; `sim_slt_s3` (66 M
to 200 M) 3.9 and 2.4 on the peak's states and 7.0 and 3.5 on the last's, where the peak policy would build in 68 % and hand
craft in 24 % of the decisions and the last builds in 6 % and hand crafts in 90 % (`runs/kl_step0/`).  The KL between the two checkpoints is about the sum of the per-update KLs
between them (`loss/approx_kl` summed: 1.65 nats for `sim_rec_s6`, 1.05 for `sim_ac_s5`, 4.21 for `sim_slt_s3`).  That is what a
random walk of ordinary steps accumulates; steps that kept one direction would add up to far more, since the KL grows with the
square of the displacement.  A drift is not a steady push but a wandering that ends somewhere bad, and a healthy run wanders as
much (below).

**Step 1: eight controls** (`runs/kl_ctrl_s1..8`, the recipe unchanged, seeds 1 - 8):

| seed | end | peak (fresh games) | drop | decisions | game hours |
|---|---|---|---|---|---|
| 1 | 44.5 % | 55.5 % at 80 M | 10.9 (drift) | 12 192 | 11.3 |
| 2 | 85.2 % | 93.0 % at 170 M | 7.8 | 8 440 | 8.9 |
| 3 | 96.1 % | 94.5 % at 200 M | -1.6 | 5 538 | 7.7 |
| 4 | 30.9 % | 51.6 % at 144 M | 20.7 (drift) | 14 094 | 11.6 |
| 5 | 95.7 % | 95.3 % at 180 M | -0.4 | 5 986 | 8.7 |
| 6 | 56.6 % | 53.5 % at 180 M | -3.1 | 10 892 | 10.6 |
| 7 | 39.1 % | 57.0 % at 60 M | 18.0 (drift) | 9 773 | 11.5 |
| 8 | 7.0 % | 6.2 % at 190 M | -0.8 | 10 598 | 12.0 |

Three drift, three are healthy and two learn late: seed 6 never reaches half of its training games, seed 8 has researched
everything by 60 M and launches only from 185 M.  Median end 50.6 %, median 10.95 game hours.

The drop compares a peak on one set of maps (seed + 20 000) with an end on another (seed + 10 000).  On one set, the selection's own
scores of every snapshot, the drops are 12.1, 14.1, 23.0 and 19.5 points for seeds 1, 2, 4 and 7: by that measure four controls
drift, seed 2 among them.  The scores also swing: after 100 M two snapshots 10 M apart differ by 4.4 - 19.3 points on average
(seed 8, which hardly launches, 1.0; at most 37 points), on the same 256 maps (the noise of 256 games is about 3 points).  Where a run
stands at 200 M is in part the phase of a swing.

On the code of section 12 the recipe reached 91 - 98 % in four runs of six (median 92 %); here, on `master` of 2026-12-08, three
of eight reach 85 % or more (median 50.6 %).  With these numbers the difference is not significant (Mann-Whitney, two-sided
p = 0.23), and a seed carries nothing from one code version to the next: seeds 1, 4 and 5 gave 91.4, 98.4 and 61.7 % then and
44.5, 30.9 and 95.7 % now.  The two sets are not reconciled.

**Step 2: the coefficient, from the peaks of the drifted controls.**  Each drifted control continued from its peak (seed 4 from
`ckpt_best.pt` at 144 M, seed 7 from its 60 M snapshot, seed 1 from its 80 M one) to 2.0e8, anchored to that checkpoint
(`--anchor-ref`, fixed), four times (`runs/kl_scr_sS_bB`; a continuation keeps the run's seed, so the final evaluation plays the
control's maps):

| source (peak) | `anchor_coef` 0 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|
| seed 4 (51.6 %) | 44.9 % | 91.0 % | 88.7 % | 80.5 % |
| seed 7 (57.0 %) | 52.3 % | 80.9 % | 76.6 % | 70.7 % |
| seed 1 (55.5 %) | 69.1 % | 82.0 % | 63.3 % | 64.1 % |
| mean | 55.4 % | 84.6 % | 76.2 % | 71.7 % |

Without the anchor the policy walks away from the peak again (the meter: KL(reference || policy) median 1.3 and 1.9 nats, at most
2.2 and 5.6, seeds 4 and 7); with 0.03 it stays within 0.19 - 0.23 nats (median, at most 0.40) and ends 13 - 46 points above
the unanchored arm and 24 - 39 points above the reference it is tied to.  A stronger anchor gains less, and on seed 1 0.1 and
0.3 end below no anchor.  The sources were chosen because their controls ended low, and the unanchored arms themselves
ended 13 - 25 points above those controls (69.1 % against 44.5 %, 44.9 % against 30.9 %, 52.3 % against 39.1 %): a continuation
from a peak, with new games, is a new draw.  Gains over the controls or over the reference mix the anchor with that; the clean
comparison is within a source, against the unanchored arm.  The rule fixed before step 2 (the coefficient of 0.03, 0.1, 0.3 with the best mean, ties to the
smaller, `runs/kl_step3_beta.json`) chose 0.03.

**Step 3: from scratch, with the ratchet** (`runs/kl_anc_s1..8`: the recipe and `--anchor-coef 0.03 --anchor-eval-steps 1e7`,
the defaults otherwise, the same seeds as the controls).  Until the first reference an anchored run is its control (the
evaluations draw none of the training's random numbers; both reach half of their training games at the same step), so each
pair differs by the anchor only:

| seed | control end | anchored end | anchored peak | drop | decisions | game hours | references taken at (score on the anchor's maps) |
|---|---|---|---|---|---|---|---|
| 1 | 44.5 % | 63.3 % | 65.6 % at 150 M | 2.3 | 5 831 | 10.7 | 90 M (52 %), 130 M (63 %) |
| 2 | 85.2 % | 93.8 % | 87.9 % at 180 M | -5.9 | 3 707 | 8.3 | 90, 100, 170 M (69, 86, 90 %) |
| 3 | 96.1 % | 98.4 % | 95.3 % at 197 M | -3.1 | 4 206 | 7.7 | 100, 110, 120, 140 M (67 - 94 %) |
| 4 | 30.9 % | 30.9 % | 51.6 % at 144 M | 20.7 (drift) | 14 094 | 11.6 | none |
| 5 | 95.7 % | 94.1 % | 92.6 % at 170 M | -1.6 | 5 249 | 8.9 | 120, 130, 160, 170 M (59 - 94 %) |
| 6 | 56.6 % | 58.6 % | 60.9 % at 200 M | 2.3 | 9 896 | 10.7 | 180, 190, 200 M (50 - 59 %) |
| 7 | 39.1 % | 84.0 % | 82.4 % at 200 M | -1.6 | 4 058 | 9.3 | 60, 80, 130, 160, 180 M (58 - 85 %) |
| 8 | 7.0 % | 7.0 % | 6.2 % at 190 M | -0.8 | 10 598 | 12.0 | none |

Against the criterion fixed before the runs:

| criterion | controls | anchored | |
|---|---|---|---|
| at most 1 of 8 drops more than 10 points from its peak | 3 | 1 | met |
| median end not more than 3 points below the controls | 50.6 % | 73.6 % | met |
| median game hours not more than 0.5 h above | 10.95 h | 10.00 h | met |
| half of the training games launch not much later | | the same step (seed 7: 69 M against 71 M; seed 6: 197 M, the control never) | met |

What it shows.  From scratch the anchor does no harm; a gain is not established.  None of the runs whose anchor took a
reference drifted, but the two drifted controls it seems to rescue are weak evidence: seed 7 took its first reference at 60 M,
the very policy step 2 started from, so it largely repeats step 2's seed-7 arm (84.0 % against 80.9 %); and for seed 1 step 2's
unanchored continuation from the same peak ended at 69.1 %, above the anchored run's 63.3 %.  Seed 6's anchor acted only from
180 M on.  One drift in eight against three is p = 0.28 (Fisher, one-sided).  The anchor holds a selection by evaluation, so
its fair comparator is the control plus `select_checkpoint.py`: over the six pairs with a reference the anchored end is 7.2
points above the control's selected checkpoint (+7.8, +0.8, +3.9, -1.2, +5.1, +27.0 for seeds 1, 2, 3, 5, 6, 7) and the anchored
run's own selected checkpoint 6.0 points above it, most of it seed 7.  The criterion was a no-harm test: its drift count asks
mostly whether a reference was taken, its median is a bound from below.  What the anchor measurably does is damp the swings:
after 100 M two snapshots 10 M apart differ by 2.7 - 7.7 points on average (seeds 1, 2, 3, 5 and 7, all anchored by 120 M),
against 4.4 - 19.3 for the controls.  The decisions per game fall with it (median 5 540 against 10 190).  The one drift left, seed 4, is the control again: its policy never launched in
half of the anchor's games (44, 16, 37, 34, 45, 20, 2, 12, 31 % from 120 M to 200 M), so `anchor_start` never let a reference in;
seed 8 never got near it.  The anchor protects a peak only once the peak reaches `anchor_start` on the anchor's maps, and a run
that swings below it is not protected.

How far the policies move late (`drift_kl.py` as in step 0, `runs/kl_step0/kl_*`; KL(early || late) and KL(late || early),
first on the early policy's states, then on the late one's).  The healthy control of seed 3 moved from 140 M to 200 M as far as
the drifted runs of step 0 did: 2.0 and 2.0 nats (3.3 and 2.5), its WAIT going from 8 % to 0 % of the decisions (20 % to 2 % on
the late states) at 96 % launches.  Its anchored twin moved 0.3 and 0.4 (0.3 and 0.3) and kept WAIT at 6 - 8 %.  Seed 7 from its
60 M peak to 200 M: the control 3.7 and 2.3 (6.3 and 3.1), WAIT 12 % to 0 % and hand crafts 44 % to 61 %; the anchored run,
through five references, 1.1 and 1.0 (1.6 and 1.3), WAIT 12 % to 6 %.  So the size of a movement does not tell a drift from a
healthy run (a healthy control moves as much, in a direction that costs it nothing, and erodes WAIT as well); the anchor slows
all of it, to a few tenths of a nat between two references, and what is left is the movement its evaluations accepted.  The
per-update steps are the same size with and without it (`loss/approx_kl` summed from 140 M to 200 M: 1.62 nats for the seed-3
control, 1.45 for its twin; seed 7 from 60 M: 4.59 and 4.23): the control's steps add up like a random walk's, the anchored
run's keep returning towards the reference.

The training games against the frozen policy (`runs/kl_gap/s4_180.json`, script `runs/kl_jobs/gap_test.py`).  In a drift the
launch rate of the training games runs far above what the policy launches when it is frozen: seed 4 at 180 M reads 61 % in
`progress.csv` (about 8 400 decisions per game) while its 180 M snapshot launches in 2 % of the anchor's games (15 900 decisions),
and no snapshot from 120 M on, the span its training games were played over, reached more than 45 %.  It is not a difference
between training and evaluation games: the frozen 180 M policy played by the trainer's own rollout code (`PPO.collect`, the
training env with its staggered first games, no update; 1 024 envs, 40 000 decisions each) launches in 3.4 % of 1 285 games once
the envs are spread, at 15 700 decisions per game.  (Right after the start, when only short games have ended, the window of 512
games read 75 %, 42 % and 8.5 % at 10 000, 15 000 and 20 000 decisions per env: the reason for `--resume-warmup`.)  Nor does an
old early game with a new late game beat both: on the anchor's maps the 150 M policy launches in 33.6 %, the 180 M one in 1.6 %,
the 150 M one for the first four game hours and then the 180 M one in 35.5 %, the reverse in 4.3 %.  The game is lost in its
first four hours, and the 180 M policy plays the rest as well as the 150 M one.

A training game, though, is played by some 120 - 250 successive policies, one per update, and played that way the snapshots do
much better than alone (`runs/kl_gap/s*_mixture.json`, `runs/kl_jobs/mixture_test*.py`; each run's anchor maps, 256 games per
arm).  "Cycle" changes the acting policy every 64 decisions, one rollout, among the five snapshots of 140 - 180 M; "in order"
plays each game with 140 M, then 150 M and so on, 3 200 decisions each, as a training game meets ever newer policies:

| run | snapshots alone: mean (best) | cycle | in order | training games, 140 - 180 M |
|---|---|---|---|---|
| seed 4, drifting | 28 % (45 %) | 44.9 % | 53.1 % | 55 % |
| seed 7, drifting | 27 % (34 %) | 41.4 % | 34.0 % | 41 % |
| seed 2, healthy | 84 % (92 %) | 91.0 % | 82.0 % | 77 % |

In the two drifting spans the training games launch 14 - 27 points more than the snapshots do on average, and the snapshots
played together come most or all of the way; which arm does best differs between the runs, and neither beats the best single
snapshot by more than about two standard errors.  In the healthy span the training games are a little below the snapshots.
(Single points of the training curve swing: seeds 4 and 7 read 61 % and 60 % at 180 M, against 55 % and 41 % over 140 - 180 M.)
So the training games measure the sequence of policies, not the policy: a policy that keeps one failure all game long (seed 4 at
180 M: 2 % frozen) sits in a training whose games launch in 55 - 60 %, and the advantages PPO computes come from those games.
That a drift is invisible to the learner, and that what holds it is an evaluation of frozen policies (the selection of section
12, the anchor's ratchet) rather than any change of reward, critic or lambda, would both follow.  Section 12 finding 6 calls
this gap a lag; it is not one.

**Fewer policies per game** (`runs/kl_fe_s4`, `_s7`, `_s1`, `runs/kl_jobs/fe.sh`).  The step-2 sources continued to 2.0e8 without
the anchor but with 512 envs and rollouts of 512 decisions instead of 4 096 and 64: the same batch of 262 144 decisions and the same
minibatches, but a game is played by some 10 - 30 policies instead of 120 - 250:

| source (peak) | `anchor_coef` 0 | 0.03 | 512 x 512, no anchor |
|---|---|---|---|
| seed 4 (51.6 %) | 44.9 % (15 230 decisions) | 91.0 % (5 010) | 89.1 % (4 780) |
| seed 7 (57.0 %) | 52.3 % (12 960) | 80.9 % (3 480) | 84.4 % (6 700) |
| seed 1 (55.5 %) | 69.1 % (9 140) | 82.0 % (4 440) | 77.7 % (6 880) |
| mean | 55.4 % | 84.6 % | 83.7 % |

As far as three continuations go, fewer policies per game hold a drifting run about as well as the anchor, without evaluations
in the loop.  The policy moves as much per update as in the recipe (`loss/approx_kl` median 0.007 - 0.009, summed 1.5 - 4.6
nats), its entropy falls as in the controls (1.3 - 1.8 at 200 M; the anchored arms 2.2 - 2.5), and its training games agree with
its final evaluation (the last 40 updates 93, 82 and 76 % against 89.1, 84.4 and 77.7 %).  So neither a smaller step nor a wider
distribution is what holds it; what changed is the number of policies a game is played by.  Each arm is one run, and the
unanchored arms are single draws too (the spread of repeated draws is not measured).  It costs speed: 512 envs train at about
46 000 decisions per second against about 135 000 (a continuation of 140 M took 51 minutes).

**Pre-registered, 2026-12-10, before any run: fewer policies per game from scratch.**

* Runs: the recipe with `--num-envs 512 --rollout-len 512`, seeds 1 - 12, 2.0e8 steps, snapshots every 1e7, a final evaluation
  of 256 sampled games, then `scripts/select_checkpoint.py` (`runs/kl_fe0_s1..12`, `runs/kl_jobs/fe0.sh`).  Controls: the recipe
  unchanged, seeds 1 - 12 (`runs/kl_ctrl_s1..8` above and new `runs/kl_ctrl_s9..12`, `runs/kl_jobs/ctrl.sh`).  The same code and
  maps for all: branch `kl-anchor` on `master` a308bc0.  The runs are not paired, since the env count changes a run from its
  first step.
* Main measure: the median of the twelve 512 x 512 runs' final evaluations, against the median of the twelve controls' checkpoints
  selected by `select_checkpoint.py` (their scores on fresh games): the new recipe as it ends against the old one as selection
  deploys it.  Better if that median is higher and a one-sided Mann-Whitney test gives p < 0.05; no worse if it is at most 3
  points lower; worse otherwise.
* Second measure: the number of runs in each arm whose launch rate falls by more than 10 points from the selected checkpoint to
  the last, both re-scored on one fresh set of 256 maps (the run's seed + 30 000, a fresh env for each, so the same maps;
  `runs/kl_jobs/rescore.py`, results in `runs/kl_rescore/`).  Reported with a one-sided Fisher test; it decides nothing alone.
* Also reported, deciding nothing: the selected checkpoints of the two arms against each other, decisions per game, game hours,
  the gap between the training games and the final evaluation, wall-clock time.

**Result, 2026-12-12: worse.**  Launch rates in the simulator on 256 sampled games each (`runs/kl_fe0_s1..12`,
`runs/kl_ctrl_s1..12`, `runs/kl_rescore/`; the numbers below by `runs/kl_jobs/fe0_result.py`).  "Final" is the evaluation at
2.0e8, "selected" the checkpoint `select_checkpoint.py` picks, scored on its fresh games, and "drop" the fall from the selected
checkpoint to the last one on the re-scoring maps:

| seed | 512 x 512: final | selected (step) | drop | recipe: selected (step) | final | drop |
|---|---|---|---|---|---|---|
| 1 | 82.8 % | 91.0 % (144 M) | 3.5 | 55.5 % (80 M) | 44.5 % | 7.4 |
| 2 | 0.0 % | 91.0 % (52 M) | 93.0 | 93.0 % (170 M) | 85.2 % | 11.3 |
| 3 | 66.4 % | 79.3 % (180 M) | 10.2 | 94.5 % (200 M) | 96.1 % | 0.0 |
| 4 | 0.0 % | 74.6 % (50 M) | 81.2 | 51.6 % (144 M) | 30.9 % | 19.5 |
| 5 | 0.0 % | 98.0 % (100 M) | 97.7 | 95.3 % (180 M) | 95.7 % | 3.1 |
| 6 | 63.3 % | 86.3 % (150 M) | 26.6 | 53.5 % (180 M) | 56.6 % | -1.2 |
| 7 | 0.0 % | 78.1 % (46 M) | 79.7 | 57.0 % (60 M) | 39.1 % | 17.6 |
| 8 | 31.6 % | 39.8 % (50 M) | 4.7 | 6.2 % (190 M) | 7.0 % | 2.0 |
| 9 | 8.2 % | 82.0 % (80 M) | 73.0 | 85.5 % (200 M) | 85.5 % | 0.0 |
| 10 | 100.0 % | 99.2 % (200 M) | 0.0 | 42.2 % (50 M) | 0.0 % | 39.1 |
| 11 | 0.0 % | 79.7 % (70 M) | 86.7 | 67.2 % (50 M) | 17.2 % | 55.9 |
| 12 | 73.8 % | 79.7 % (200 M) | 0.0 | 89.1 % (200 M) | 89.5 % | 0.0 |
| median | 19.9 % | 80.9 % (90 M) | | 62.1 % (175 M) | 50.6 % | |

Main measure: the median final evaluation of the 512 x 512 runs, 19.9 %, is 42.2 points below the median of the controls'
selected checkpoints, 62.1 % (one-sided Mann-Whitney for higher: U = 40, p = 0.97).  By the rule set before the runs, worse.  Five
of the twelve end at 0 % and one at 8.2 %, each with games that run into the 20 000-decision limit in 3.4 - 8.8 game hours: the
hand-craft drift of section 12.  Second measure: 8 of the 12 runs fall by more than 10 points from the selected checkpoint to the
last, against 5 of the 12 controls (one-sided Fisher for fewer in the new arm: p = 0.95; for more: p = 0.21); six of the eight
fall by 73 - 98 points, the largest fall of a control is 56.

Also reported, deciding nothing.  The selected checkpoints of the new arm are better than the controls' (median 80.9 % against
62.1 %, Mann-Whitney p = 0.12), launch in fewer decisions (median 4 373 against 5 887 per game) and in shorter games (9.3 against
10.4 game hours), and are found earlier (median 90 M against 175 M): the 512 x 512 runs learn the launch sooner and higher, and
then lose it more often and more completely than the recipe.  Their training games agree with their final evaluations (the last
40 updates minus the final evaluation: within 1 point in eight runs, at most +19 and -20; the drifted runs read 0 - 7 % in their
training games too), so here the drift is visible to the learner and happens anyway.  The reading above, that a drift survives
because the training games are played by 120 - 250 policies and hide it, is therefore not what keeps a run from recovering; at
most it is one of the things that hide it.  Training took 70 - 110 minutes per run against 21 - 34 for the controls, plus 11 - 41
minutes of checkpoint selection in either arm (the 512 x 512 runs and controls 9 - 12 under the same CPU load).

Why the continuations held and the runs from scratch do not is not tested.  The continuations started at 140 M, where the
learning rate is down to 37 % of its start and the entropy bonus to 0.0044; the runs from scratch drift after peaks at 46 -
100 M, where the learning rate is still 55 - 80 % of its start.  And a batch of 512 x 512 decisions comes from 512 games where
the recipe's comes from 4 096.  Either could explain it.  The recipe is unchanged, and checkpoint selection (section 12) stays
the defence against the drift.

What it does not show.  One run per seed, eight seeds.  The six anchored policies keep a wider distribution (entropy at 200 M 1.8 -
2.7 against 1.2 - 1.7 for the controls): the forward KL charges every action the reference still takes, so part of the gain may
be what a larger entropy bonus would buy; that control is not run.  The real game is not tried.  The evaluations cost 2 - 3
minutes each, 25 - 40 minutes in a run of 2.0e8 (an anchored run took 47 minutes to 1 h 33 with the checkpoint selection, a
control 37 - 50 minutes).  Open: a start that does not wait for 50 % (a lower `anchor_start`, or the best policy so far once
the training games launch), which would have covered seed 4.
