# LOGI-EVAL: the fixed evaluation, its metrics and the records the executor must emit

Slice G of wave 1 of `docs/LEARNED_LOGISTICS.md` (sections 7 and 8).  Code: `scripts/logi_eval.py` (the evaluation and the
table), `factorio_rl/flow.py` (the flow reference, shared with the executor's `flow_eta`), `factorio_rl/trace.py` (traces, spec
lookup, record parsers, the minimum `virtual_scope`), `scripts/audit_trace.py` (the audit).  Tests: `tests/test_logi_eval.py`,
`tests/test_trace.py`, `tests/test_audit_p2.py` (the conservation checks, `real_moves` against the job log, the final-report marker: section 5.1).

Wave 2, slice P of `docs/SCRIPTED_EXECUTOR.md` section 8, adds: the header of a scripted-executor game (the 27 classes in three groups and the
piece table, section 2), the executor step as an explicit field and the **minimum `virtual_scope` per step** (section 6.1), `logi-job/3` (section 5.2),
the real terminal snapshot of a trace (section 5.4) and the **replacement test** `scripts/logi_compare.py` (section 9; tests `tests/test_logi_compare.py`).

Every result is one game on one map: a **point result**.  Every row carries its abstraction header, so that it cannot be read
as an unassisted win (CLAUDE.md).  Where the data of today cannot give a metric the table prints **"not measured"**, and a
milestone the game never reached prints **"not reached"**; a zero is never printed for a value that was not measured.

## 0. Four quantities, four names

| name | what | where |
|---|---|---|
| `factory_eta` | the factory's research output (or rocket parts) over what its machine counts could do with perfect movement of items; one number per game and window length | LOGI-EVAL (section 3) |
| `job_eta` | the flow one BUILD job's cell achieves over its ideal flow, per job | the job record (section 5.2) |
| `flow_eta` | the same ratio per item, a feature the strategist sees | `RawObs.flow_eta` (`spec.py`), filled by the executor from `factorio_rl/flow.py` |
| `mix_eta` | the first figure of this slice, kept so quoted numbers stay traceable: per pack, packs made over the most of THAT pack the machine counts could make, each pack on its own.  Machine mix against use; **not** a logistics figure | LOGI-EVAL (section 3) |

`factorio_rl/flow.py` is the one place that computes the reference (a linear program over the spec's kind tables), so `flow_eta`
and `factory_eta` are measured against the same ideal.  It uses `MacroSpec` tables only (`kind_in`, `kind_out`, `kind_rate`,
`lab_speed`, `tech_packs`, `tech_time`, all from `GameData`) and nothing of `MacroCodec`.

## 1. Running it

```
# the table from traces that exist already (starts no game; the tests use it)
python scripts/logi_eval.py --dry runs/play/real_*.jsonl
# the fixed set in the real game: maps 100..800, enemies on (defence MDP) and the enemy-free control
python scripts/logi_eval.py --policy scripted --enemies both --tag scripted
# a small sample, two maps (the stage 0 row of section 7)
python scripts/logi_eval.py --policy scripted --seeds 100 200 --enemies both --tag stage0
```

**The game lock.**  Several agents share one game install; `../.factorio_game.lock` (next to the worktrees) is the cooperative
lock.  **It is outside the repository on purpose**: the one game install of this machine is shared by every worktree and every agent,
so they must all find the same file, which a path inside one checkout could not give.  `--lock-file PATH` moves it and
`--lock-file ''` runs without one (a lone checkout on its own machine); the option's help text says the same.  Run mode takes it **per game**, not for the whole set, so other agents can interleave: it creates the file exclusively
(`os.O_EXCL`), waits and retries every 30 s while someone else holds it, and **refreshes the file's modification time every
5 minutes while the game runs** (a thread; released in a `finally`).  Convention for every holder: a lock whose modification
time is older than 45 minutes is stale and may be taken.  A game is killed after `--wall-limit-min` minutes (default 40, below
the staleness limit), and **the process tree of `play.py` is killed before the lock is released**, so no `factorio.exe` outlives the lock
(`kill_tree`).  Method: the exact `Popen` handle of `play.py`; on Windows `taskkill /PID <that pid> /T /F`.  On POSIX a `killpg`
of play.py's session is **not enough**: `FactorioInstance.start` starts the server with `start_new_session=True`, so the server is in
a session of its own and survives it (found in review, 2026-12-02), and a SIGKILL of play.py skips its own cleanup.  So POSIX
`kill_tree` (1) lists the descendants of play.py through the parent links with `ps` while play.py is alive, whatever their session,
(2) sends SIGTERM to play.py's session and waits `KILL_GRACE_S` (10 s), then (3) SIGKILLs what is left: play.py's session and the process group of every listed descendant that still has the group it
had when listed (a vanished or reused pid is skipped).  **`play.py` has no SIGTERM handler today**, so it dies at once without closing
its instance, the grace period is unused and the server is always SIGKILLed; the grace only helps if `play.py` later handles the signal and
closes its instance.  No change to `instance.py` is needed.  **The POSIX path was written on Windows and
has not been run**; `tests/test_logi_eval.py` starts the test's grandchild in its own session on POSIX, as the server is, and
checks that it dies, but that test only runs on a POSIX machine (the process-table walk is tested from a canned `ps` listing on every
platform).  The Windows kill cannot hit a process we did not start: `/T` follows parent links from our own live child only
(the game server is `play.py`'s child, `factorio_rl/instance.py`), and the parent is alive when we call it, so its PID cannot have
been reused (the earlier objection to `taskkill /T` in the launcher was about a parent that had already gone).  There is no kill by
image name, so another agent's `factorio.exe` is never touched; `tests/test_logi_eval.py` checks this with a real process tree and an
unrelated process that must keep running.  The method is recorded as `tree_kill` in `X.logi.json`.  A holder that cannot refresh the lock (a shell running the game suite, say) must keep each locked command
under 45 minutes.

`--dry` flags (a `WARNING` line under the table) a trace that has no `X.logi.json` (how the game was run is not recorded) or whose
`X.logi.json` records a `play.py` exit other than 0 (the trace may not be of a finished game).

Run mode starts `scripts/play.py --backend real` for each cell, writes `X.logi.json` (settings: commit, command, enemies, caps,
wall time) and `X.audit.txt` (the output of `audit_trace.py`) next to each trace `X.jsonl`, then prints the table and writes
`runs/logi_eval_<tag>.json`.  `play.py` writes its trace only when the episode ends, so a file at the trace path proves nothing about
this game.  **Before each game the trace and its sidecars (`.logi.json`, `.audit.txt`, `.counters.jsonl`, `.jobs.jsonl`, `.counts.json`)
of an earlier run with the same tag are deleted, and only a game that exited 0 and wrote a trace is scored.**  Every other cell
(a crash, the wall limit, exit 0 without a trace) is printed as `missing cell: <name> (<why>)`, listed again under the table, and makes
the exit status 2: a set with a hole is not a finished set.  `--logistics inserters` plays the variant; `--max-steps 20000` selects the other decision cap.
`--executor-step R0..R6`, `--piece NAME=scripted|learned:<hash>` (repeated) and `--no-repairs` do not change how a game is played (`play.py` does not
know them): they LABEL the run, writing `executor_step`, `pieces` and `no_repairs` into `X.logi.json`, which the header and the audit read back (sections 2 and 6.1).  There is
no `--caps-off`: the caps-off setting belongs to the spec and is read from it (`spec.caps_off`, once `spec.py` has one; today it has none, so it is always off), never from an
operator flag.  `no_repairs` is an **operator label** until the executor writes it itself; the header prints it as such whenever it is used, and prints "caps off" whenever the spec has it.
Traces are read with `trace.spec_for_trace`: the spec is the variant of the fingerprint or, for a game with a job setting (`remove`, `bill`, `builder_jobs`, `cliffs`, `caps_off`), the spec rebuilt from the flags in the trace header (`meta["spec_flags"]`), which must give the fingerprint.

Exit status of `logi_eval.py`: 0; 2 when any trace was refused (an unknown fingerprint, flags that do not give the fingerprint, a malformed trace or sidecar) or any cell is
missing (above), which the table lists.  Exit status of `audit_trace.py` (the worst over its traces wins, in the order 2, 1, 3, 4, 0; **4** = passed, but under the version 1 rules (section 5.5), `--allow-v1` makes it 0): 1 a finding (an item beyond what was
produced, a daemon move in a real scope, a missing minimum class, counters that do not cover the game, counters that hide the daemon's moves: section 5.1); 2 not auditable (unknown
fingerprint, unreadable counters, a malformed final-report marker or jobs file); **3 UNAUDITED**: a logistics-variant trace without counters, or a trace of ANY variant whose counters file is empty
(no line but blanks), or a game whose final-report marker exists (section 5.1: the evidence is incomplete, nothing is claimed wrong), which is not a pass.  `logi_eval.py` gives an empty file the same verdict (`unaudited` in the table's header, not a
refusal; one shared reader, `factorio_rl.trace.counters_state`); a file with unreadable lines, or bytes that are not UTF-8, is refused (2) by both.

**The fixed set** (`DESIGN.md` 7.2): map seeds 100 - 800; at most 20 game hours (owner decision), every result also read at the
14 h mark; at most 9 000 decisions (`DESIGN.md` 7.2) or 20 000 (`DESIGN.md` 9), both options, and each row prints its caps and
**which limit ended its game** (`launch`, `hour cap`, `decision cap`, `stall`, `other`); enemies on from the start with `defence`
and an enemy-free control on the same maps.  One game per cell; no rate is printed from eight games.  The micro ladder belongs to
slice D's scripts and is not run here.

## 2. How to read the table

One block per abstraction header (variant and its **spec fingerprint**, enemies, backend, **caps**, `virtual_scope`, policy, skill
checkpoint; games that differ in any of these are in different blocks), one row per game: `launch`; `h end`; `ended by`;
`@14h tech/mach/parts` (`*` = the game ended before 14 h); `end tech/mach`; `surv h` (`+` = alive at the end); `lost` machines;
`sci/h pk` best hour; `evol`; `f_eta 10min` and `f_eta 1h` (research phase; `^` = above 1.05); `virt share`; `return`.  Below it
the detail per game, per-pack values labelled as per-pack.

* **Every group header ends with `AUDIT <status> (rules vN)`** (N = the snapshot version whose rules were applied, section 5.4; a version 1 game says so and is weaker evidence): `AUDITED` (counters present and every audit passed: `audit_trace.py`), `FAILED`
  (problems listed in the header), `UNAUDITED` (a logistics variant with no counters, or any variant with an empty counters file, or a game with a final-report marker or one stamped `final_report_forced` without counters: nothing, or not the whole game, was checked, so an unaudited result cannot
  be quoted as audited), `NOT APPLICABLE` (the default variant has no counters to check).  Unreadable records put the trace in the
  REFUSED list instead.  The status is part of the grouping key.
* **Returns of different variants are not comparable** (`docs/MACRO_SPEC.md` section 10); the table notes it.
* The `virtual_scope` of a game is the list the executor reports (section 5.1).  Until slice E reports one, the header says
  `assumed: every class` (all 27 classes of `VIRTUAL_SCOPE_ALL`), true by `docs/MACRO_SPEC.md` section 10.
* **A scripted-executor game** (its `X.logi.json`, or the trace's `meta`, has `executor_step` or `pieces`) prints, in the group header and in the detail
  block: **`EXECUTOR scripted executor, step R3`** (with `with learned pieces [...]` when any piece is `learned:<hash>`; `PIECE TABLE NOT RECORDED` when a step is
  given without its table: a result that does not print the table is not a result), the **piece table** (`cells`, `short_belts`, `long_connect`, `poles`, `fuel_feed`,
  `site_choice`, `trips`, `clearing`, `turret_placement`, each `scripted` or `learned:<hash>`; a piece not recorded prints `not recorded`), and the declared
  `virtual_scope` **in three groups** (docs/SCRIPTED_EXECUTOR.md section 7.1, `factorio_rl.trace.PHYSICS_CLASSES`, `DECIDER_CLASSES`, `ACCEPTED_RULE_CLASSES`, a
  partition of the 27 classes that a test keeps): *physics classes* (21: the game would do it differently), *scripted deciders* (5: a script chooses, the game
  runs what was chosen) and *the accepted rule* (1: `character_only_courier`).  The line "a launch here is NOT an unassisted win" is replaced by "a launch
  here is a result of the scripted executor ...": a game run by scripts is never labelled unassisted.  Games with different steps or piece tables are in
  different blocks.  **A game with neither field prints exactly what it printed before** (the four stage 0 traces give byte-identical output; the group lines
  also appear for any game with executor counters, which have a declared list to split).
* `enemies` is **read, never inferred** (evolution rises with time alone, so it says nothing about whether biters were on): from the
  settings file of a run (`X.logi.json`), else from the trace's own `meta["enemies"]`, else `unknown`; a simulator trace reads `simulator`.
  `play.py` does not record the setting in the trace today (see section 8).
* **How to read `factory_eta`.**  It is the headline efficiency figure and must always be shown **with its rocket-part phase and with
  idle-by-cause**, because it only sees the chain that limits research.  It is **not** a measure of how real the logistics are (that is
  the virtual share).  In stage 1 it can fall for reasons that are logistics (inserter throughput, machines left unconnected by failed
  jobs, depot hauling) and for reasons that are not (brownouts, missing fuel, research-switch gaps), so read it beside the idle causes.
  With one game per cell, and games that do not repeat from a seed (section 7), **differences under about 0.1 between rows mean nothing**.
* A value above 1.05 of any eta is printed with `^` and "above ideal: supply outside the machine model, or packs already loaded into the labs
  from the previous window" and is **never capped**.  The second cause is the reviewer's diagnosis of the two largest single windows
  (seed 100 enemies on at 3.0 h, 1.327; seed 100 enemies off at 0.33 h, 1.319): research consumed 48 to 67 packs that were neither
  made in the window nor drawn from the stockpile, because they were already in the labs.  The buffers inside machines are bounded, so
  this cancels over a game and does not affect the game-level figure.

## 3. The metrics: where each number comes from

Windows: **10 game minutes** (`docs/LEARNED_LOGISTICS.md` sections 3.8 and 7.1 ask for 10-minute windows) as the primary view
and **1 hour** as the second; `mix_eta`, science per hour and the hourly lists use 1 hour.

| metric | definition used here | source | today |
|---|---|---|---|
| share of item movement: **daemon / hand / unattributed / real** | per item the through-flow `T` = consumed + produced (the game's statistics) is split in three parts that sum to `T`: **daemon-moved** `min(T, daemon_inserted + daemon_removed)` (capped at 1; ratios above 1.05 are listed); **hand-crafted or mined** (the character's craft products and ingredients and MINE yields up to the report, from the trace, `flow.hand_flows`: the abstractions hand_craft_from_stockpile and hand_mining_bookkeeping, not logistics); **unattributed** (the rest: buffer timing, clearing wood, whatever the counters do not explain; **an upper bound on real movement, never printed as "real"**).  **Real** is printed only from positive evidence: the optional `real_moves` of the counters (items a real inserter, belt or pipe moved); without it real is "not measured".  One figure per part weighted by raw-material value times through-flow | `X.counters.jsonl`, `path` block (5.1) | waits for slice E ("not measured") |
| `factory_eta` | per window: research units made over units the machine counts could do with perfect movement.  Reference (`flow.research_rate`): maximise the research rate of the technologies that ran in the window (their pack ratios and unit times, time-weighted), each kind at most at full speed, no item consumed faster than it is made plus the **free supply** (stock drawn down over the window, products of the window's hand crafts **net of their ingredients**, yield of its MINE actions); labs (`lab_speed`, count, times `1 +` the **research-speed bonus** of the finished technologies, time-weighted over the window, additive as in `FactorySim`) are the other limit.  No stock cap, no daemon service period, no fuel or electricity.  Windows with research running less than half the time are skipped (counted).  Once the last technology is done, windows with a silo are scored on **rocket parts** (a separate figure).  Summed over windows: measured / ideal.  `lab_bound` counts windows where the labs, not the pack supply, set the reference; windows whose ideal is 0 are counted (`dropped: ideal 0`) and printed | trace: `machines`, `stock`, actions, `research`, `research_frac` (and `tech_progress` of a research-switch trace: every unfinished technology counts with its own progress), `rocket_parts`; the spec | **measured** |
| `mix_eta` | section 0; 1-hour windows in which the running research needs the pack, up to the last research completed; weighted by raw-material value | trace | measured; per-pack values from one game are noise |
| idle machines by cause | time-weighted share of all machines idle for each cause (working, no ingredients, output full, no power, no fuel) | `RawObs.idle_cause`, `logistics` block | by cause: waits for slice E.  Measured: the time-weighted working share |
| entities and power per science pack | raw-material value of the machines standing at the end and of every valid BUILD, over packs made; kWh = integral of electric demand, over packs | trace; `X.counts.json` when `play.py --render` wrote it | measured for machines |
| game hours to milestones | first lab; first 10 and 60 red packs per minute (over 10 game minutes); `rocket-silo` researched; first rocket part; launch | trace | measured |
| footprint | bounding box, belt and pipe tiles per machine, time-weighted | `RawObs.base_extent`, `link_tiles` | waits for slice E |
| skill reliability | share of jobs `connected` with `job_eta` > 0.8 (jobs without one count as not reliable, counted apart); mean placements; invalid and removed; game time per job | `X.jobs.jsonl` (5.2) | waits for slice E |
| builds refused, by reason | BUILD steps the executor refused (builder busy, bill short, enemies on the site, ...), counted per reason | trace: the optional `refused` key of a BUILD step (section 5.4) | "not measured" until a trace has the key |
| launch rate | launched / games, always with `n` | trace | measured |
| survival time | game hours until no lab and no drill works **for the rest of the game, a dead stretch of at least 10 game minutes** (shorter ones count as alive); `+` = alive at the end | trace: `working` | measured |
| machines lost and rebuilt | lost: `RawObs.losses`, per game hour.  Rebuilt and other classes: the counters' `entities` block | trace; counters | lost: measured; rest waits for slice E |
| science per hour | packs per colour per game hour, research units per hour | `produced`; completion times | measured |
| evolution | at the end and at each milestone | trace | measured; **not zero without enemies** (below) |
| abstraction header | variant, spec fingerprint, `logistics`, `virtual_scope`, defence, enemies, checkpoint hash, caps, what ended the game | spec, settings, counters | `virtual_scope` assumed all until slice E reports it |

**Evolution without enemies.**  An enemy-free map is not evolution-free: the time factor still raises the evolution factor.  The two
enemy-free stage 0 games read 0.13 (10.22 h) and 0.17 (14.08 h).  The game dump's map settings give `time_factor` = 4e-06 per game second.  With
`E = k t / (1 + k t)` (k = 4e-06: 0.1282 at 10.22 h, 0.1685 at 14.08 h) both values are reproduced.  The `(1 - E)^2` scaling behind that
formula comes from the wiki and **was not checked in the game**; the formula is a derivation that matches two data points, not a
reading of the game.  The numbers matter only as the baseline of the enemies-on rows.

**What `factory_eta` is, and is not.**  It is a capacity reference: what these machine counts could do if items moved perfectly,
with the window's free supply added and the labs' research-speed bonus included.  It is not an upper bound in a strict sense, so a
single window above 1 is possible and means supply outside the model: clearing yields of trees and rocks (not in the trace), items
the production statistics count that no machine made, and packs already loaded into the labs from the previous window (timing: a window starts and ends mid-craft and mid-research).  Such values
are flagged, never capped.

## 4. Design choices of this slice (the document was not specific)

1. *Pooled daemon share, three parts.*  Consumer and producer sides are pooled per item (a daemon that fills a depot chest while an
   inserter empties the furnace scores 0.5, not 1 or 0).  The first version printed `real = 1 - virtual`; in a default game, where
   everything is teleported, that printed "virtual 0.99 / real 0.01", and the 1 % was hand crafts, MINE yields, clearing wood and buffer
   timing, not logistics.  Now the through-flow is split into daemon-moved, hand-crafted or mined (from the trace, one shared accounting) and
   **unattributed**, which is an upper bound on real movement and never called real.
2. *The reference is a joint linear program, not the simulator* (`factorio_rl/flow.py`).  The first version maximised each pack on its
   own (`mix_eta`) and so mostly measured the strategist's machine mix; the project manager's ruling replaced it by the joint
   reference.  The simplex (own, Bland's rule) was checked against scipy's HiGHS on 500 random problems (largest relative
   difference 2.1 x 10^-15) and on all 1 033 problems of the four stage 0 games (3.7 x 10^-9), and against brute-force vertex
   enumeration in `tests/test_logi_eval.py` (40 random cases).  scipy was used only in a scratch directory; the code does not depend on it.
3. *Free supply.*  What the machines did not make is added to the supply so hand-made packs, hand-crafted intermediates and mined ore
   do not read as production above the machine model.  Hand crafts count net of their ingredients (the ingredients are already in the
   stock drawdown; adding the products alone double counted them and lowered eta).  **The intermediates a craft makes are counted, and
   they come from the stock first.**  The game's production statistics count the gears, circuits and cables the executor crafts for a
   hand-built drill (`docs/MACRO_SPEC.md` section 7), and the executor crafts only what the inventory lacks.  Two figures follow from the one
   hand-crafting planner (`MacroCodec.hand_plan`, called and not copied):
   * **Net flows (`flow.hand_net`, used by `free_supply`): exact up to snapshot timing.**  Every snapshot of the trace carries the stock, so
     each craft is planned on the stock before its decision (the `after` stock of the step before it, `start` for the first) and its net is
     products + surplus intermediates - what left the stock.  Intermediates taken from the stock, and intermediates crafted and used, net
     to zero; only the plates they cost and the surplus (the 4th cable of two crafts) remain.  A drill built from 5 gears, 3 circuits and
     10 plates in stock leaves no free gears, circuits or cables (`tests/test_logi_eval.py`).  The timing: machines and the daemon add to the
     stock between two decisions, which the planner does not see.
   * **Gross `H` (`flow.hand_flows`, used by the audit's lower bound and the `hand` share): an upper bound.**  The audit needs what
     was made, not what changed in the stock, and its sound side is the large one, so every intermediate is counted as if the inventory held
     none (one `craft(electric-mining-drill)` = the drill plus 5 gears, 3 circuits and 10 cables made, and 5 gears, 3 circuits, 9 cables, 23
     iron plates and 5 copper plates consumed).  The lower bound `(S - H) * 0.5 - 100` only gets weaker, so an honest trace cannot
     fail on it; the upper bound `path.produced <= 1.1 S + 100` does not use `H`.  The `hand` share of the item movement is, for the same
     reason, a little high where stock supplied intermediates (the `unattributed` share, an upper bound on real movement, a little low).  The cost: a factory starved by its own stock
   draw-down looks well.  The reviewer's check (free supply removed: 1.03 and 1.12; free supply raises the ideal by a median of 1 to 9 %)
   says the measure is not circular.
3b. *The lab bonus* is the sum of the `laboratory-speed` modifiers of the finished technologies (`spec.tech_lab_speed`), added as
   `1 + bonus` to the lab capacity, which is how `FactorySim` combines them.  Per window the bonus is time-weighted over the snapshots
   inside it (a technology finished mid-window counts for the rest of it).
4. *Entities per pack* counts machines (and chests and poles when `.counts.json` exists), per pack of any colour.
5. *Survival* is the start of the last dead stretch of at least 10 game minutes.
6. *Launch at a mark*: a launch before the 14 h mark counts as launched at it; a mark never reached prints "not reached".
7. *`job_eta` range 0 to 2.*  `docs/LEARNED_LOGISTICS.md` section 5.1 gives [0, 1].  Both are right for their object: the simulator's
   draw is clamped to [0, 1]; the **measured** ratio of flow to ideal flow can exceed 1 (the ideal is a model), so the record allows 0 to 2
   and `RawObs.flow_eta` is clamped to 0..2 in the encoding.
8. *`anchor_dist`* is the straight-line distance in tiles from the character's position at the job's start to the anchor tile: the
   character is the courier and the builder, and its walking time to the site is what the distance costs.
9. *Run mode takes the lock per game* and keeps it fresh (section 1).
10. *Record formats* (section 5) are this slice's reading of "job log" and "per-scope counters"; slice E may add optional fields,
    not rename or drop required ones.
11. *The audit refuses* an unknown fingerprint (exit 2) instead of falling back to a default spec, and refuses unreadable counters
    (exit 2); a missing counters file of a logistics trace and an empty counters file of any trace are printed as **unaudited**, not as a pass.

## 5. Records slice E must emit (counters version 3, jobs version 2; earlier counters versions have no reader)

Both are JSON lines next to the trace `X.jsonl`.  `factorio_rl.trace.load_counters(path, names)` and `load_jobs(path, items, kinds)`
validate them (and the names against the game data for counters, the spec's items and kinds for jobs) and raise `ValueError` naming the line and the field.  Every count is a finite
JSON **number** (not a string), never negative.

### 5.1 `X.counters.jsonl`: what the daemon moved (cumulative; at least one line every 10 game minutes and one at the end)

```json
{"format": "logi-counters/3", "t": 3600.0,
 "virtual_scope": ["ingredients", "products", "fuel", "flat_build_time", "..."],
 "moved": {"ingredients": {"inserted": {"iron-plate": 1234.0}, "removed": {}},
           "products": {"inserted": {}, "removed": {"iron-gear-wheel": 600.0}}},
 "path": {"iron-plate": {"consumed": 1500.0, "daemon_inserted": 1234.0, "produced": 1600.0, "daemon_removed": 900.0}},
 "entities": {"lost": {"machines": 12, "poles": 40, "belts": 0, "inserters": 3, "turrets": 5},
              "rebuilt": {"machines": 10, "poles": 38, "belts": 0, "inserters": 3, "turrets": 4}},
 "other_moves": {"mine": {"iron-ore": 40.0}, "pickup": {}, "ore_moved": {}, "cheat": {}},
 "placed": 212.0, "cleared": {"trees": 31.0, "rocks": 2.0},
 "real_moves": {"iron-plate": 800.0}}
```

`/3` replaces `/2`.  What changed: (1) **`moved_unlisted` is gone**: fluids and every other name of the game data (`spec.gd.items`: steam is
one, with water and crude oil) are names of `moved` and `path` like any item; (2) `other_moves`, `placed` and `cleared` are required and
validated; (3) `real_moves` is a new optional key; (4) **an unknown key is refused** (nothing in a line is accepted and ignored).
Why steam was missing: the spec's item list is built from the items the build kinds' recipes need (`MacroSpec` `need_items`), and no
recipe has steam in it; the game data has it (`gd.items["steam"].is_fluid`).  Adding it to `spec.items` would change the item vocabulary
and so every fingerprint (`docs/MACRO_SPEC.md` section 10), so **no change to `spec.py` is needed or wanted**: the format validates
against the game data.  A name in `moved` or `path` that the spec has no item for (steam) is kept and audited like any other, and is left
out of the spec-based figures (the statistics cover the spec's items only).

* `t`: game seconds since the reset, non-decreasing.  The file is never empty.
* `virtual_scope`: **the same list on every line**.  Names come from `FLOW_SCOPES` (`ingredients`, `products`, `drill_output`, `fuel`,
  `boiler_water`, `steam`, `lab_packs`, `silo_parts`, `ammunition`, `repairs`, `depot_hauling`) and `ABSTRACTIONS` (`flat_build_time`,
  `free_clearing`, `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`,
  `hand_craft_from_stockpile`, `stock_caps`, `battery_planner`, `pole_healing`, `pole_lattice_wiring`, `planner_site_choice`,
  `port_selection`, `oracle_skill_stub`, `stockpile_hub`, `character_only_courier`).  `pole_lattice_wiring` also covers the A*
  trunk poles over the lattice: it is the same abstraction (poles placed free of the cell's own wiring).  An unknown name is an error.
* `moved[scope]`: items or fluids the **daemon** inserted into or removed from entities, per scope.  A scope not in `virtual_scope` must stay
  zero; **the audit fails on any positive count** (status 1; `any(float(v) > 0)`).
* `path[item]`: `consumed`, `daemon_inserted` (into any entity on the item's path: consumers **and the depot chests that feed
  them**), `produced`, `daemon_removed` (from producers **and output or depot chests**).  **Checked:** for every item the sum over
  scopes of `moved[...].inserted[item]` equals `daemon_inserted`, and of `removed` equals `daemon_removed`.
* `other_moves`: script moves that belong to no flow scope, per key and item (cumulative).  The keys, and the abstraction each is an
  instance of (`factorio_rl.trace.OTHER_MOVES`; **the audit fails on a positive count whose abstraction is not declared** in `virtual_scope`):

  | key | what | abstraction that must be declared |
  |---|---|---|
  | `mine` | hand mining yield | `hand_mining_bookkeeping` |
  | `pickup` | the machine item and chest items an exhausted drill returns to the stockpile when no fresh slot exists | `free_drill_moves` |
  | `ore_moved` | ore relocated under a burner drill (amounts conserved) | `free_drill_moves` |
  | `drill_moved` | a drill and its chest re-created on a fresh slot at no cost (`move_drill`) | `free_drill_moves` |
  | `cheat` | the test-only `macro_cheat` op | **none: a positive count always fails the audit of a real game** |

  The mapping is confirmed by the executor's builder (and read from its section 14.1 and `derive_virtual`).  A new key is a format change.
  **Every count in `other_moves`, `cheat` included, is cumulative and never negative**: a removal is counted as a positive count of its own,
  never subtracted (version 3 refuses a falling or negative count).
* `placed`: entities placed so far (a number).  `cleared`: `{trees, rocks}` cleared so far.  A positive `cleared` **requires `free_clearing`
  declared** (clearing has no real cost yet); drop that rule when it does.
* `real_moves` (optional): per item, the count a **real entity** (inserter, belt, pipe) moved.  It is the only positive evidence of real
  movement the format can carry; without it the table prints real as "not measured".  **Bound, checked by the audit per item and report:**
  `real_moves[item] <= 1.10 x (consumed + produced) + 100`: a real entity cannot move more than the item's through-flow.  `real_moves`
  counts **the items a real entity (inserter, belt or pipe) takes out of a producer or delivers into a consumer: at most one move per unit
  produced and one per unit consumed**.  Intermediate hops (chest to chest, belt segment to segment) are not counted, so `real_moves` cannot
  exceed the through-flow.  A depot-served cell is consistent with this: the swing out of the depot chest into the consumer and the swing
  out of the producer into the output chest are exactly the endpoint moves, and they are the same items the daemon filled and emptied, so
  an honest `real_moves` can equal the through-flow although the daemon moved all of it.  **The evaluation, not the emitter, decides how
  much of it counts as real**: the reported real share is clipped to what the daemon and the character left (`virtual_share` does this), so a
  depot-served item reads daemon share 1 and real 0, and nobody can read inserter swings from a daemon-filled chest as real logistics.
  Cheap emitters count the endpoint swings of inserters per item or the items a
  belt or pipe delivers into a consumer; until one exists the executor omits the key.

  **Backed by cells (second review, bug 2).**  The through-flow bound alone let a game with no real entity report the whole flow as `real_moves`
  and its daemon moves as zero (a default game: virtual 0.0, hand 0.2, real 0.8).  `trace.audit_real_moves` now needs the **job log**
  (`X.jobs.jsonl`, an independent record of what was built): a positive `real_moves` at report time `t` needs a cell (a build or rebuild job that
  placed something, did not end `failed`, and began by `t`); a game without a job log or without cells (every default game) has no real
  moves.  Per item the count is at most 1.10 x what those cells could physically have taken in and put out by `t` (per cell
  `kind_rate x (t - t_start) + 1` crafts, each `kind_in` in and `kind_out` out: the spec's own numbers) + 100 per cell and per item that the cell handles.  **A `connect` job adds no
  capacity and is no mover:** belts carry what the cells at their ends make and take, so the cells' figures bound them too (the third review's
  forgery, one `connect` job in an otherwise empty job log, used to switch every bound off because belts had no capacity figure).  On the 24 genuine
  games the busiest items reach 0.6 to 0.81 of that capacity (steel and stone 0.2 to 0.6), so the bound is loose by a quarter to a factor of five,
  not tight.  What it cannot see: a cell's real moves up to its capacity are credited as reported (a forger may hide
  a cell's worth of daemon moves, never more); a log forged together with the counters; the kind of entity that moved the items (a cell's depot-served
  swings are real entity moves, section 5.3 item 11).
  **A limit to revisit in the slice that wires `CONNECT`.**  The cap is pooled over the job log's cells and every genuine cell so far moves its items between
  its own depot chests.  Once belts carry items between cells and non-cell machines (flat builds, drills), genuine `real_moves` will be **refused**, not merely
  capped: endpoint moves at a machine that is no cell are not covered by the cells' capacity, and an item taken out at one cell and delivered at another counts
  twice (it exceeds 1.10 x the cells' output as soon as the cells run above about 0.55 of their capacity; genuine cells run at 0.6 to 0.81).  The rule must change
  in that slice (per-cell `real_moves` from the mod, or a capacity that counts non-cell machines too).
* **Cumulative, checked:** no `path`, `moved`, `entities`, `other_moves`, `placed`, `cleared` or `real_moves` counter falls between lines.
  Unknown names are rejected.
* **Coverage of the game, checked by the audit** (`factorio_rl.trace.audit_coverage`, not by the parser, because it needs the trace):
  every `t` lies inside the game (`0 <= t <= the trace's end`); the first report is at most 600 s from the start, consecutive reports at
  most 600 s apart, the last at most 600 s before the end of the trace (1 s for a trace stamped `final_report_forced`: see the final-report bullet below).
  A single report at t = 10 s for a one-hour game fails.
* **The final report of a game, and the marker.**  `RealBackend` takes a last report when a game ends (`episode_counters` for a game still on,
  `_close_game_records` for one that ended) and, in a logistics game, aborts the running job so that it gets a record (status `timeout`).  When either
  fails it writes a marker, `X.final_report_missing.json` = `{"what", "error", "last_report_t", "game_t"}` (`what` is "final counters report", "job
  abort" or both), and `job_stats["final_report_missing"]` (the error text) in the trace's meta.  The audit reads both (`trace.load_final_report_marker`):
  **the counters do not cover the game, so the status is never `audited`**: `audit_trace.py` exits 3 (UNAUDITED: the evidence is incomplete, nothing
  is claimed wrong: the same class as a missing counters file; a finding elsewhere still gives 1) and prints the marker's fields, `logi_eval.py` prints
  `AUDIT UNAUDITED` with them (and does not use the counters' `real_moves` for the real share).  A marker from the meta alone (the sidecar missing) counts
  the same.  A malformed marker (not JSON, other keys, wrong types) is refused (exit 2).  If `what` contains "job abort" (or the marker comes from the meta,
  which cannot say), the **job statistics are incomplete**: the running job's record may be missing from the job log; `audit_trace.py` prints
  `job statistics: INCOMPLETE`, and `logi_eval.py` marks the skill-reliability figures `incomplete` with a note and a warning.  Independently of the
  marker: a trace of this version carries `final_report_forced` in its meta (`scripts/play.py`, real backend) and for it the last counters report must
  lie within 1 s of the end of the game (`FINAL_REPORT_GAP_S`, not 600 s): a final report lost without a marker, or a file cut afterwards, is caught.  Older
  traces have no such field and keep the 600 s rule (the field is the version gate: a counters line carries no version of the backend).
  A game stamped `final_report_forced` with **no counters file at all** is `UNAUDITED` in every variant (`audit_trace.py` exit 3, `logi_eval`
  `AUDIT UNAUDITED`): the real backend always writes counters, so their absence is lost evidence, not "nothing to audit".  `logi_eval` reads the field the
  same way (the trace's meta, the settings file over it) and refuses a value that is not a boolean, as `audit_trace.py` does.
  **A marker beats the forced flag.**  A game with a `final_report_missing` marker is `UNAUDITED` (exit 3) even when it is stamped `final_report_forced`: the marker explains the missing report,
  so the one-second rule is not applied; a finding elsewhere still gives exit 1.  The stamp and the settings file may not disagree: `final_report_forced` in the settings file and in the
  trace's meta both present and different is refused (`trace.resolve_forced`, exit 2 in `audit_trace.py`, an error line in `logi_eval.py`); either alone decides.  `RealBackend.write_sidecars`
  for a game that is still running no longer raises when the last report or the job abort fails: it writes the marker, sets `job_stats["final_report_missing"]` and writes the counters it has, so
  `play.py` can still save the trace.  `play.py` deletes the sidecars of an earlier game of the same `--name` before it starts (`trace.SIDECAR_SUFFIXES`: a stale marker or counters file would
  otherwise be read as this game's).  `logi_eval.kill_tree` also looks for a leftover Factorio server, but only when `play.py` did not exit cleanly (the wall limit, an error, a nonzero exit; after a clean exit our own server is closed, so any match would be
  someone else's).  A process is stopped only if ALL of this holds, and a process with a field that cannot be read is left alone: its parent process id is the pid of the `play.py` this run started (Windows keeps `ParentProcessId`
  after the parent dies; on POSIX an orphan is re-parented, so there the parent link proves nothing and the lock of the instance directory is the proof instead, see the end of this item); its executable is the Factorio binary this checkout launches
  (`paths.factorio_binary()`, `FACTORIO_HOME`, resolved paths compared, never a name); its command line has `--start-server` and this checkout's absolute `<INSTANCES_DIR>/instNN` path; it was created at or after the start of
  this game; and, where the table still holds a process with `play.py`'s pid, that process started at or after the game's start and not after the server (a reused pid).  The ports never match, and another agent's
  command that merely quotes these strings (another image) or a second run on the same directory (another parent) is not touched.  **So a server left by a `play.py` that died may survive when its parentage cannot be
  proven (the safe side).**  Find it by hand: the process whose command line has `--start-server ...\.instances\instNN\...` (`Get-CimInstance Win32_Process | Where CommandLine -like '*--start-server*inst94*'` on Windows,
  `pgrep -af -- --start-server` on POSIX), check that its image is the Factorio binary and that nobody else is using the instance, then stop that one pid.
  **Measured on the PC (review): under a venv launcher (`.venv\Scripts\python.exe` on Windows runs the real interpreter as a child) `proc.pid` is the launcher, `play.py` runs in its child and the
  Factorio server's parent is that child, so the parent check never matches and the leftover search stops nothing on such a setup.  That is the safe side and is accepted.**
  **POSIX (issue 26, measured on Linux with a real headless server).**  The search runs after `play.py` is dead, and by then its server has another parent, so the parent rule found nothing: a `play.py` that exited
  with an error or was killed left its server up, and the next game on that instance found its ports busy.  `kill_leftover_servers` now also takes the lock of the instance directory
  (`.instances/instNN/.pylock`, which `FactorioInstance` holds for as long as a Python process owns the directory, and which the server never holds).  With the lock in hand nobody owns the directory, and a
  process of this checkout's Factorio binary with `--start-server` and this `instNN` path that started inside this game's window is stopped (the parent and the reused-pid rules are left out; the others hold).
  The lock is kept until it is stopped.  If the lock is taken, a concurrent run owns the directory and nothing is touched.  Windows is unchanged.  A process table that cannot be read (`ps` or PowerShell
  missing or timing out) is said in `kill_tree`'s result and no longer raises out of `run_set`.  `taskkill /T` on a `play.py` that is still alive
  stops its whole tree as before, so only the case of a dead `play.py` is left to the hand: close that server yourself, as above.  Possible hardening, not done: skip a pid that appears twice in the process table.
* **What ties the daemon counters to reality.**  The check that `moved` sums to `path.daemon_inserted` and `daemon_removed` is a
  **consistency** check of the record with itself: it proves nothing when the emitter defines `daemon_*` as that sum (the executor does).
  What does tie the counters to reality: the **game-side tolerance bands** below (`path.produced` and `path.consumed` against the trace's
  own statistics), one **non-circular bound** (per non-fluid item and report, `daemon_removed <= 1.10 x the game's produced + daemon_inserted
  + 100`: the daemon can only take out of entities what they made or what was put in; a bound on inserts, `daemon_inserted <= consumed + what
  machines hold`, is not possible because depot chests are filled ahead of use), and the executor's **game test on a known layout**
  (section 5.3), which is the only defence against a move counted in the wrong scope.
* **Conservation: the daemon's moves cannot be hidden** (`audit_coverage`, per report and non-fluid item; second and third review, bug 2).  The audit
  tells "the daemon moved nothing" from "its moves were not counted" with quantities the daemon does not write.  Four rules, each on its own record and
  each refused by its own forged trace (`tests/test_audit_p2.py`):
  (1) *consumed needs movers*: `path.consumed <= 1.10 x (daemon_inserted + C) + H + 100`, where `H` is what the character's hand crafts consumed (the trace,
  an upper bound) and `C` what the real cells could have delivered: `min(real_moves[item], the capacity of the job log's cells)` (above).  A machine
  consumes only what something put into it; the movers are the daemon (counted), real cells (capped by the job log) and the hand.  A depot-served cell
  reads daemon-inserted AND real, which is why `C` only adds.
  (2) *removed needs the output slots*: for an item machines make, `daemon_removed >= 0.95 x (path.produced - H' - R - held) - 100`, with `H'` the
  character's hand-made and mined output, `R` the cells' real take-out and `held` what the machines can still hold in their output slots: the most
  machines of each kind that make the item in any snapshot up to the report (the trace's `machines`) x the item's stack size (`GameData`).  A trace without
  machine counts is held to 0.75 x (`path.produced - H' - R`) - 100 instead.  The old rule, a fixed quarter of what was made, passed counters whose removals
  were scaled by 0.3.
  (3) (version 1 traces only; version 2 has rule (5)) *production implies consumption*: through the recipes (the spec's `kind_in` / `kind_out`; the kind that needs the least ingredient when several make an
  item) the machines' products, `path.produced - H'`, need `want` of each ingredient; `path.consumed >= 0.90 x want / 1.10 - 100` (10 % allowed for
  productivity).  This closes "lower consumption and the inserts together": the first rule demands inserts only for the consumption that is reported, and now
  the consumption cannot fall below the production.  Fluids are left out (pipes move them; their statistics are flows).
  (4) the production floor, below: `path.produced >= 0.98 x (the game's statistic - H') - 100` (it was 0.5, then 0.9).
  (5) *consumption against the game's own statistic* (counters of a trace stamped `snapshot_version` 2, whose snapshots carry `consumed`: the game's cumulative
  consumption statistic, burnt fuel, hand crafts and fluid flow included): `path.consumed >= 0.98 x stat - 100`, and `<= 1.10 x stat + 100` when the snapshots on
  both sides of the report are known.  It **replaces** rule (3), whose recipe arithmetic left fuel and fluids unbounded.  A trace stamped 2 whose snapshots lack
  `consumed` is a finding; a stamp that is not an integer from 1 to 2 is refused (exit 2).  A trace with no stamp (every game recorded before this change) is version 1:
  no `consumed`, rule (3) as before.  The limit: a forger who deletes the stamp and the `consumed` keys together gets the version 1 rules; the stamp is the only gate.
  (6) *fluids*: the first version of this rule used fixed shares (`path.consumed <= daemon_inserted / 0.45 + H + 100`, `daemon_removed >= 0.60 x (path.produced - H') - 100`).  **They are gone** (fourth review, A1: the
  genuine seed-7026 game's acid was put in at 0.40 and taken out at 0.50, so no fixed share fits every game); a fluid is bound by the balance (7), the pair cap and, since the fifth review, the floors of 5.7.
  (7) *the fluid balance*, next to the shares (version 2, and the trace has machine counts): `|(path.produced - daemon_removed) - (path.consumed - daemon_inserted)| <= V + 100`, `V` the total
  volume of the fluid boxes of the machines standing (the game data's `fluid_boxes` x the machine counts of the snapshots).  What machines made and the daemon did not take out is what machines consumed without the
  daemon, so the two differences agree up to what the boxes hold.  In the genuine games the two differences agree to within about 1 % (lubricant 9389 against 9336, sulfuric acid 6974 against 6854 and 9395 against 9290, light oil 3660 against 3600), and the
  worst gap over the 31 genuine counters files is 7 % of `V` (water and crude oil), so the rule has room.  It does not stop a forger from lowering both counts together by the same amount; it stops the shares from being met by one count alone.
  *Per item, per cell.*  The credit a job-log cell gives is only for the items its kind handles: the 100 of slack and the capacity are counted per item the cell takes in or
  puts out (`_RealCapacity.at_items`), not 100 per cell on every item.  *Rocks:* clearing a rock gives items no machine made, but `cleared.rocks` is believed only up to the rocks the
  job log's `clearing.rocks` records show (the mod credits no rock in the real game: free clearing); rule (2) subtracts those x the largest yield per rock of the item in the game
  data (`GameData.clearables`: huge rock 37 stone and 37 coal, big rock 20 stone, big sand rock 22 stone).  A claim of 100 000 rocks no longer lowers the floor of every item.  **Limit:** flat BUILDs (default games) also clear rocks, and a game without a job log gets no rock allowance at all; the loose part is
  covered by the slack (`0.95` and the 100 items, and the output slots): the genuine games cleared at most 9 rocks in 20 h (at most 9 x 37 = 333 stone or coal), which the slack of a long game absorbs, but a rock-dense
  short game with no job log could show a false finding on stone or coal.  None of the genuine traces audited does.
  *The last report of a stale trace* (the report is after the last known snapshot, so the statistics cannot be compared) is no longer a pass: the conservation and removal rules and the
  statistic floors run against the last known snapshot, with the last decision's hand flows as an allowance; only the upper bounds against the statistics are skipped.  When the
  trace has no snapshot after the report the statistics themselves cannot be read for it: that is stated, not hidden.  **Not pinned:** the hand-craft allowance of the last decision has no test that fails without it (the fixture's hand-crafting decisions are under the 100 items of absolute slack); the test only shows that
  a genuine blind report with hand crafts passes.  Also from the job log: a job done by the oracle stub (`skill_hash` "oracle") requires `oracle_skill_stub` declared (`audit_skill_stub`); the reverse (the
  stub declared although jobs ran a learned hash, which the mod's `derive_virtual` does for any kind with a job skill) over-declares and `logi_eval` warns.
  **Where the numbers come from.**  On the 24 genuine games (slice O and E traces, up to 20 game hours) the largest value each rule tolerates is: removed, a
  factor of 0.97 to 1.22 of (made - held) (the audit demands 0.95: the genuine worst is 0.972); consumed, exactly the recipes' figure (the audit demands 0.82 of it); produced,
  exactly the statistic less `H'` (the audit demands 0.98).  The sampling allowances `1.10` and `100` are the production check's own: the statistics are
  sampled at decision boundaries and a decision can last minutes; the 24 games need 0.2 % and 1 item, so both are about fifty times wider than the data,
  and they are the room the residual below lives in (tightening them to 1.02 and 10 would shrink it; not re-measured at the 0.98 floor).
  **What the checks cannot see, measured.**  The method: a forger sets every count (`daemon_inserted`, `daemon_removed`, `consumed`, `produced`, `real_moves`) to the smallest value the
  rules allow (`tests/forger_p3.py`; "master rules" are the rules before this change: slack on every item, rocks believed as claimed, the recipe floor, fluids and fuel unbounded).  The
  hidden share is value weighted as `virtual_share` weighs it.  Simulator traces (one game each; the games end at the launch, 4.6 h, so "full" is not 12 h):

  | trace | forger | inserts hidden | removals hidden | reported virtual (honest 1.0) |
  |---|---|---|---|---|
  | default, full game (4.62 h) | master rules | 43 % | 39 % | 0.727 |
  | default, full game (4.62 h) | these rules | 19 % | 28 % | 0.796 |
  | default, 0.6 h | master rules | 78 % | 63 % | 0.437 |
  | default, 0.6 h | these rules | 40 % | 55 % | 0.587 |
  | `inserters`, 8 furnace cells, full (4.63 h) | master rules | 54 % | 48 % | 0.605 (real 0.11) |
  | `inserters`, 8 furnace cells, full (4.63 h) | these rules | 20 % | 29 % | 0.783 (real 0.01) |
  | `inserters`, 8 furnace cells, 0.6 h | master rules | 99 % | 87 % | 0.108 (real 0.63) |
  | `inserters`, 8 furnace cells, 0.6 h | these rules | 55 % | 65 % | 0.448 (real 0.21) |

  Real traces, one game each.  The first two were recorded before `consumed` existed (version 1: the recipe floor, with the rock and per-item cell fixes); the others are version 2 games
  (`scripts/play.py` scripted: two fresh 1 h games, `inserters --job-materials` and the default, and two 8 h games of the reviewer's).  "Master rules" forgeries pass `audit_trace.py` of master (exit 0 for each of
  them); these rules refuse every one of them (exit 1), and accept the "these rules" forgery (exit 0):

  | trace | genuine virtual | master rules: inserts / removals hidden, virtual | these rules: inserts / removals hidden, virtual |
  |---|---|---|---|
  | `p2r3_jobs` (v1, 1.21 h, inserters, 14 jobs) | 0.961 | 93 % / 82 %, 0.167 (real 0.55) | 63 % / 53 %, 0.543 (real 0.21) |
  | `sliceO_1h_b` (v1, 1.0 h, inserters, 8 jobs) | 0.747 | 100 % / 84 %, 0.153 (real 0.47) | 99 % / 67 %, 0.322 (real 0.37) |
  | `p3_ins_1h` (v2, 1.01 h, inserters, 9 jobs) | 0.944 | 93 % / 77 %, 0.210 (real 0.42) | 35 % / 54 %, 0.592 (real 0.11) |
  | `p3_def_1h` (v2, 1.0 h, default) | 0.946 | 60 % / 54 %, 0.582 | 25 % / 44 %, 0.697 |
  | `p3rev_ins_8h` (v2, 8.01 h, inserters, 26 jobs) | 0.984 | 64 % / 56 %, 0.481 (real 0.31) | 25 % / 30 %, 0.753 (real 0.08) |
  | `p3rev_def_8h` (v2, 8.0 h, default) | 0.986 | 40 % / 33 %, 0.765 | 18 % / 22 %, 0.830 |

  So the hole is **narrowed, not closed**.  A version 2 trace can still under-report, by length: in the 8 h real games 18 to 25 % of the daemon's inserts and 22 to 30 % of its removals; in the 1 h real
  games 25 to 35 % and 44 to 54 %; in the 0.6 h simulator games 40 to 55 % and 55 to 65 %.  A version 1 trace (recorded before `consumed`) hides nearly all inserts (99 to 100 % on `sliceO_1h_b`).  The removal margin
  0.95 (it was 0.90) moved the removals by 1 to 3 points: what remains is the output slots (a bound, not a measure), the 10 % and 100 sampling slack, the hand-craft allowance `H` (an upper bound: the intermediates are
  counted as if no stock held them), the cells' physical capacity (about the whole flow of a short game), and fluids held only to the shares and the balance.  Not seen at all: a daemon move counted in the wrong scope, hidden
  removals of items no machine makes, a log forged together with the counters, a deleted version stamp, and anything the mod would have to report (measured output-slot contents, per-cell `real_moves`, the entity kind
  that moved each item, pipe moves; section 8).  **Consequence for `logi_compare`:** under-counting lowers a game's virtual share, so its guard (the learned executor's virtual share is not higher than the script's)
  favours an executor that under-counts.  Honest against forged-to-the-limit virtual share differs by about 0.17 to 0.25 between full or 8 h games and 0.25 to 0.35 between 1 h games (0.4 to 0.55 on the 0.6 h simulator
  games).  **A gap in virtual share below about 0.25 between full or 8 h games, or below about 0.4 between 1 h games, is not evidence of anything**; a version 1 game is not comparable at all (`logi_compare` gives no verdict).
* **Agreement with the trace's own production statistics, checked per report and per item** against the snapshots on both sides of the
  report's `t` (the statistics are sampled at decision boundaries).  The game's statistic counts everything made anywhere, **including
  what the character hand crafted and mined, and items no machine makes** (wood from clearing), so the rule takes those out first.
  Let `S` be the statistic, `H` the character's hand-crafted products, **the intermediates crafted for them included** (hand-built
  drills and assemblers put hundreds of gears and circuits into `S` before any gear assembler exists; counted as if no stock held them, an
  upper bound, so `H` is never too small: section 4, item 3), and MINE yields in the trace's decisions up to the report (gross,
  the accounting of `factorio_rl.flow.free_supply`, one implementation shared with `factory_eta`).  Tolerance:
  `path.produced` at most **10 %** (+100 items) above `S`; at least **50 %** (-100 items) of **`S - H`**, and this lower bound is **not applied
  to items no machine kind produces** (wood and other clearing yields); `path.consumed` at most start inventory + `S` + 10 % (+100); for
  science packs `path.consumed` at least **90 %** (-100) of what the technologies finished by then needed (the labs consume them).
  Why: the cells must account for most of what the machines can make and may not exceed the game's total; the 10 % and 100 items absorb
  sampling, the 50 % absorbs what the accounting misses.  The first version compared the cells with `S` alone and failed honest
  counters built from all four stage 0 traces (wood from clearing, small poles and automation packs made by hand): that was the
  reviewer's finding.  The tolerances are deliberately loose: they stop invented counters (consumed = 0 everywhere; an empty `path` for
  a game that made iron plates; a count above what the game produced), not honest ones.  Tighten them when real counters exist.
* `entities`: cumulative `lost` and `rebuilt` counts by class (`machines`, `poles`, `belts`, `inserters`, `turrets`, `other`).

### 5.2 `X.jobs.jsonl`: one line per finished job

```json
{"format": "logi-job/2", "job": 17, "kind": "stone-furnace:iron-plate", "t_start": 5400.0, "t_end": 5441.5, "ticks": 2490,
 "anchor": [120, -45], "anchor_dist": 83.5, "store_dist": 140.0, "machines_at_start": 212, "walk_ticks": 600, "walk_tiles": 90.0, "trips": 2,
 "placements": 12, "removed": 1, "invalid": 0, "items_spent": {"inserter": 2, "small-electric-pole": 1},
 "clearing": {"trees": 2, "rocks": 0}, "skill_hash": "oracle", "window": 14, "level": 4,
 "status": "connected", "fail_reason": null, "job_eta": 0.91, "flow": 0.78, "ideal": 0.86,
 "machine_status": {"working": 1}}
```

All keys except `machine_status` are required.  The parser checks: every numeric field is a finite number (not a string), counts and
distances are >= 0, `anchor` is two numbers, `clearing` is `{trees, rocks}` with numeric counts, `items_spent` maps spec item names to
numeric counts, `window` and `level` are numbers, `t_end >= t_start`, `kind` is one of the spec's kind names, `skill_hash` is a string.  `anchor`: tile `[x, y]`.  `anchor_dist`: tiles from the character's position at the
job's start to the anchor (design choice 8), always defined.  `machines_at_start`: machines registered when the job began.
`store_dist`: the straight-line distance in tiles from the job's anchor tile to the **store the job's items were carried from**
(the stockpile or depot chest the character took `items_spent` out of; `0` when nothing was carried).  `walk_ticks`, `walk_tiles`,
`trips`: the courier part; one trip is one carry from the store to the anchor and back, so a job's `walk_tiles` is at least about
`2 * store_dist * trips` plus the approach (`anchor_dist`): a diagnostic, not validated, which makes a far store visible as walking cost.  `clearing`: trees and rocks cleared for the job.  `skill_hash`: hash of the
skill checkpoint or `"oracle"`.  `window`: side of the job's window in tiles; `level`: micro level.  `status`: `connected`,
`partial`, `failed`, `entity_destroyed`, `character_died`, `timeout`.  `fail_reason`: a string, `null` exactly when the status is
`connected`.  `flow`, `ideal`: raw measured and ideal flow in items per game second; `job_eta` = `flow / ideal`, 0 to 2, `null`
when no full window was measured.

**`logi-job/3`** (emitted by `factorio_rl.skills.jobs.job_record`; `load_jobs` reads it and still reads `/2`.  Python stamps both format tags itself, the mod does not send them, so a tag cannot detect a mod and a Python that disagree about a record: the field checks do): the `/2` record plus the
required `job_type`, one of `build`, `connect`, `remove`, `haul`, `refuel`, `rebuild`.  A `/2` record may carry `job_type` too.  The replacement test (section 9)
needs it to separate the housekeeping (`haul`, `refuel`, `rebuild`; `factorio_rl.trace.HOUSEKEEPING_TYPES`; restocking a depot is a `haul`) from the jobs whose reliability and cost it compares.
The builder's busy share is defined from the log (**[designed]**, PM ruling): the sum of ALL job `ticks` / the game's ticks.  Without `job_type` the housekeeping ticks are "not measured"
(the busy share needs no type).

### 5.3 For the executor slice (slice E): the contract

The list is final.  The executor emits:

1. `logi-counters/3` and `logi-job/2` exactly as above (nothing merged emits version 2, but the executor's stage 1 branch does and must change).
   Required fields may not be dropped or renamed; the only optional counters key is `real_moves`; **no other top-level key** (an unknown
   key is refused).
2. **Steam and every fluid by name** in `moved` and `path`; `moved_unlisted` is dropped.
3. `other_moves` limited to `mine`, `pickup`, `ore_moved`, `drill_moved`, `cheat`, **all cumulative and non-negative** (a removal is a positive
   count, never a subtraction).  A positive count needs its abstraction declared; a positive `cheat` always fails.
4. `placed` and `cleared` required; a positive `cleared` requires `free_clearing` declared.
5. Counters cumulative, at least one report every 10 game minutes and one at the end; `virtual_scope` constant through a game.
6. **The abstraction flags derived from the mod's state, not from a hand-written list** (the audit cannot see them, below): for example
   `inventory_bonus` from the character's actual inventory bonus, `flat_build_time` from whether BUILD charges game time.  Do not declare a
   class the variant cannot have (section 6: `depot_hauling` in a default game).
7. Every daemon move counted in its **true scope**, with a game test on a known layout that checks the counters (an ingredient feed must
   land in `ingredients`).
8. Jobs carry `store_dist` (5.2).
9. The `refused` key (`null` or a reason) on **every** BUILD step (5.4).
10. `enemies`, `defence` and `logistics` in the trace `meta` (`play.py`).
11. `real_moves` only from real entity counts (inserter, belt or pipe), the items it takes out of a producer or delivers into a consumer (at most one move per
    unit produced and one per unit consumed; no intermediate hops; the endpoint swings of a depot-served cell are exactly these), within the bound of 5.1 (the item's through-flow); the evaluation clips it to what the daemon and the character left.
12. The reference for `job_eta` and `flow_eta` is `factorio_rl/flow.py` (`research_rate`, `ideal_rates`, `rocket_part_rate`, `lab_bonus_of`):
    do not write a second one.  The three names are `factory_eta` (LOGI-EVAL), `job_eta` (the job record) and `flow_eta` (the per-item
    `RawObs` feature).

**What the audit cannot see.**  It checks that the records agree with each other and with the trace, not that a move was labelled with its
true scope: an ingredient feed relabelled into a class the variant can have and the game declares passes.  Abstractions without a counter (`inventory_bonus` and the like) can
only be declared, so a game that lies about them is not caught.  A class the game declares virtual is not audited for its own moves
(that is what declaring it means), except the classes the variant cannot have at all, which are audited as real whatever is declared
(section 6).  Everything else is the executor's responsibility (items 6 and 7).

### 5.4 In the trace itself

`factorio_rl.trace.snapshot` records the ten `RawObs` fields of the variant under `"logistics"` when the spec has `logistics` set
(nowhere else, so default traces are unchanged), nonzero entries only: **an empty block means "not measured"**.  The table's note on the variant's features follows what the trace
contains: "a logistics block in N snapshots" or "no logistics block: not measured".

A BUILD step may carry the optional key **`refused`**: `null` when the BUILD was accepted, else the reason (a short string: builder busy,
bill short, enemies on the site, ...).  A trace with the key on some BUILD steps but not all is flagged: the table prints a WARNING and the figure is "not measured" (the steps
without it would otherwise count as accepted).  Once the executor writes it, it writes it on **every** BUILD step, so zero refusals differ from
"not recorded"; `logi_eval` reads it from `trace.steps[i]["refused"]` and prints "builds refused, by reason" (table column and detail
line), and prints "not measured" for a trace whose BUILD steps do not have the key.

The **last snapshot of a trace** is the real final state of the episode since slice P: `record_episode` takes it in `MacroVecEnv`'s `on_episode_end` hook, before
the env resets, and marks the step `"final": true`.  The earlier recorder (and any env without the hook) wrote the previous snapshot with only `t`,
`launched` and `rocket_parts` patched, so every counter that grew in the last decision was too low in it: a real 1.5 h game showed crude oil 981.5 at
t = 5387 and at t = 5447 while the pumpjack made about 764 more in the last long wait, and the audit reported "path.produced 1745 exceeds the game's
statistics 981.5" on honest counters.  `factorio_rl.trace.terminal_is_stale(trace)` is true for such a trace (episode ended, last step not marked).  The
audit does **not** compare counters against a stale terminal snapshot: reports inside the last decision skip the upper bounds against the game's statistics
(`path.produced`, `path.consumed`, `daemon_removed`), keep the lower bounds (against the last known snapshot) and the coverage rule (the true end time is
still the end), and an in-range report is checked as before.  `audit_trace.py` prints a note for such a trace.  `scripts/logi_eval.py` is unchanged in what it
reads (`steps[:-1]` stay the complete snapshots), so no published figure moves.  **A trace recorded by the old code stays stale; re-record to get a final
snapshot.**  What this does not detect: counters inflated inside the last decision of such an old stale trace (the upper bounds are the ones skipped there).  Callers: `scripts/play.py` installs its own `env.on_episode_end` before `record_episode`; the recorder chains it (its hook still runs, once) and puts
it back afterwards, so no change to `play.py`, the backends or the vec env was needed.

**`snapshot_version` and `consumed`.**  Every snapshot carries `consumed`: the game's cumulative consumption statistic per item (fuel burnt, hand crafts and fluid flow included), the number
the production statistic already had next to it.  `record_episode` stamps `meta["snapshot_version"] = 2`; a trace without the stamp is version 1, has no `consumed`, and is audited under the rules
it was recorded for (rule (3) of section 5.1).  The stamp is written by Python only; the mod's Lua has no version tag.  `audit_trace.py` refuses a stamp that is not an integer from 1 to 2 (exit 2) and **prints the rule set it applied** (`audit rule set: snapshot version N`); `logi_eval` carries it in the group header (`AUDIT <status> (rules vN)`), in the
group key and in each game's detail line; `logi_compare` gives NO VERDICT, with a message, when the two sets differ in version or either is version 1.
A header whose `spec_flags` are missing is matched to a spec by a search over `craft_ticks` alone (1 to 600, `trace._craft_ticks_only`; the audit prints a note) and refused if none reproduces
the fingerprint; `{"craft_ticks": Infinity}` in a header is refused (exit 2) like any other bad value. 
### 5.5 The fourth review's audit fixes (audit revision 2)

A version 2 trace written by this code carries `meta["audit_revision"] = 2` beside `snapshot_version = 2`; `audit_trace.py` and `logi_eval.py` print both ("rules v2, revision 2").
Findings A1 to A7, A9 and A10 of the fourth review, each with the forged trace that the earlier audit passed and this one refuses (`tests/test_audit_a4.py`; the mutation check of
each rule, done by hand by removing the rule and running its test, is in the pull request).

* **A1 fluids.** The fixed shares (the water and steam thresholds) are gone for version 2. A fluid is bound by the **balance** `|(P - R) - (C - I)| <= V + 100` (P produced,
  R removed by the daemon, C consumed, I inserted by the daemon, V the fluid boxes of the machines that stand) and by a **derivable cap**: what the machines that make the fluid and
  the machines that use it could pass on directly in the game's time (`trace._direct_cap`, rate x count x time). What only the balance leaves a forger: any fluid flow that
  stays inside V + 100 of the balance and below the pair cap, in a game whose machines are many; this is the hole the residual table counts as the "fluid" part. The synthetic
  test is the reviewer's acid numbers.
* **A2 statistics.** `audit_statistics` checks the version 2 `produced` and `consumed` statistics: finite, non-negative, non-decreasing from snapshot to snapshot (0.25 of rounding
  slack), consumption at most the start stock plus production, items the counters mention present. The recipe floor (what machines of the standing kinds must have consumed
  to make what was produced) stays as the second bound. A table missing or malformed in a version 2 trace is a finding (exit 1) or a refusal (exit 2), never a pass.
* **A3 job log and trace.** `audit_jobs_vs_trace`: the n-th cell of a kind needs n valid `build` decisions of that kind in the trace (decision time at most the job's `t_start` plus 1 s;
  the cell-capacity rule stays on `t_start`, not `t_end`, because a genuine job moves items before it ends); the machines that cover it; the technology it needs unlocked (a simulator trace records none and skips this; a real game with a job log whose snapshots carry no `techs` key at all is **UNAUDITED** (`audit_trace.py` exit 3, `logi_eval` status unaudited: missing evidence, not a finding; `trace.jobs_evidence_missing`). The key is tested for being PRESENT, not non-empty: before the first research the list is empty and that is fine); the
  parts it spent within the cumulative `items_spent` bound; a `rebuild` needs a build decision of its kind. **What a forger who forges the action record too can still do:** the
  decisions, the job log and the counters can be forged together, since the action record is the trace's own and nothing outside it signs it. The audit then agrees with itself.
* **A4 allowances are cumulative.** The removal and hand allowances are taken over the whole game, per item, not per report. Re-measured on genuine version 2 games and the simulator's
  (a forger at the rules' minimum; inserts and removals hidden; virtual share the audit would report):

  | trace | hours | genuine virtual | inserts hidden | removals hidden | forged virtual | gap |
  |---|---|---|---|---|---|---|
  | `p3_def_1h` | 1.0 | 0.946 | 20 % | 44 % | 0.724 | 0.22 |
  | `p3_ins_1h` | 1.01 | 0.944 | 30 % | 54 % | 0.618 | 0.33 |
  | `e3_r1` | 1.01 | 0.947 | 37 % | 60 % | 0.550 | 0.40 |
  | `p3rev_def_8h` | 8.0 | 0.986 | 14 % | 25 % | 0.831 | 0.15 |
  | `p3rev_ins_8h` | 8.01 | 0.984 | 21 % | 32 % | 0.755 | 0.23 |
  | simulator, 1 h | 1.0 | 1.000 | 18 % | 38 % | 0.763 | 0.24 |
  | simulator, 5 h and 10 h (the games are 4.6 h long) | 4.6 | 1.000 | 16 % | 31 % | 0.794 | 0.21 |

  **Unmeasured beyond 8 h.** The longest genuine version 2 game measured is 8.01 h. The co-owner's 10.8 h game under master's rules reached a gap of 0.32, above the 0.30 that the longer classes use, so the 0.30 beyond 6 h is a guess for games longer than 8 h: `logi_compare` prints `UNMEASURED LENGTH CLASS` next to the threshold when a game is longer than `trace.MEASURED_MAX_HOURS` (8.1 h), and no verdict on such games is to be called guarded until a game of 10 h or more is measured. The 1 h threshold 0.45 sits only 0.05 above the measured maximum 0.40.
  The residual **grows with the game's shortness**: it is largest in 1 h games (0.22 to 0.40) because the cells' physical capacity is about the whole flow of a short game, and
  smallest at 8 h (0.15 to 0.23). `trace.RESIDUAL_VIRTUAL_SHARE` states it per length class (to 1.5 h: 0.45, to 6 h: 0.30, longer: 0.30; the table does not shrink after 6 h until
  games of 10 h and more are measured). Constants kept after a sweep over all 37 genuine traces: `CONSERVATION_UPPER` 0.03 (consumption may exceed deliveries by 3 %, it was the
  productivity allowance of 10 %: consumption has no productivity bonus), `REMOVED_MARGIN` 0.95.
* **A5 a blind last report.** A last report whose time is past the last statistic snapshot is no longer free of upper bounds: `produced` may exceed the last snapshot's by at most what the
  standing machines could make in the blind time (`kind_rate @ kind_out` x dt), the hand's last craft and the clearing yields. It is bounded, not refused, because the genuine games
  end this way (the final report of a game that dies mid-decision); a blind report with a larger production than that is a finding.
* **A6 a version 1 audit.** A trace with no `snapshot_version` is audited under the version 1 rules and gets its own outcome: `audit_trace.py` exit **4** (passed under the version 1
  rules, which hide nearly all inserts) unless `--allow-v1` is given (then 0); `logi_eval` prints `AUDITED UNDER VERSION 1 RULES (WEAKER)`, never plain `AUDITED`. A trace that carries
  `audit_revision` but no `snapshot_version` had its stamp deleted: refused (exit 2). The order of exit codes is now 2, 1, 3, 4, 0.
* **A7 the compare guard.** `logi_compare` uses `residual_virtual_share(game hours)` as the virtual-share guard per game-length class, prints the threshold, the audit revision
  and the snapshot version it applied, and refuses games recorded under an older audit revision: the header's `audit_revision` is the one the trace's own meta carries (`trace.trace_audit_revision`; absent: 1), not the reader's constant, so a game recorded before this review cannot pass as current. The ledger's decision is applied: `--min-jobs 800`, `--margin 0.05`.
* **A9** `scripts/play.py` moves the old trace and its sidecars aside together (`trace.move_aside`, into `replaced/X.<UTC time>/`) instead of deleting the sidecars and leaving the trace. The files are renamed, never copied: a sidecar another process holds open fails the move with an error that names the file, everything already moved goes back, and the game does not start (`play.py` exits, `logi_eval` skips that cell and says NOT RUN). `logi_eval`'s run mode uses the same function in place of unlinking.
* **A10** the message for a game with a final-report marker says the marker marks the counters as not covering the game (it used to say they cover it); a `NaN` or infinity in `produced`, `consumed` or a counter is exit 2 (REFUSED), not a traceback.

* **The real builder is part of a game's identity.** A trace whose meta has `real_builder` (true, or from the builder's next commit a dict of its settings: place_ticks, tree_walk, margin, radius,
  reach_margin, facts_hash, tolerances) ran with the real builder; a trace without the field is the R1 stand-in (`trace.real_builder_setting`: absent or false is `None`). `logi_eval` prints it in the group
  header (`builder stand-in (no real builder)` or `builder REAL BUILDER (place_ticks=4, ...)`) and it is part of the grouping key: games with and without the builder, or with other settings, are never one group.
  `logi_compare` gives NO VERDICT when its two sets differ in the setting (or one set mixes them), with a message, unless the comparison is explicitly the builder against the stand-in (`--builder-vs-standin`,
  `Rule.builder_vs_standin`; the flag with no difference is a mistake and also gives no verdict). The audit (`audit_jobs_vs_trace`) checks the records agree: if the meta says the builder ran, every completed
  build job record must carry `executor: "e3"`, and a job record that says `"e3"` in a trace whose meta does not is a finding. The job-record reader keeps unknown fields (only a non-string `executor` is refused). A `real_builder` that is neither a boolean nor a dict (0, "yes") is refused (exit 2, an error line in `logi_eval`), never read as the real builder.

What the mod could not yet report is described in section 5.6, which closes most of it; the rest (the flow through each pipe pair, the action record outside the trace) is listed there as open.

### 5.6 Snapshot version 3: evidence the mod measures, and the mod's own log

The version 2 audit could only **bound** what machines hold and what cells move. The bridge mod now **measures** it (the evidence), and, so that the measurement does not depend on the code that writes the trace, keeps
**its own chained log** of the game. Label of the whole: **"consistent with the mod's unsigned log"** (short form: **log-consistent**; the first version of this slice said "verified", which claimed more than two agreeing files can).

**What the audit guards against.** Version 3 guards against a counting bug or a misreport in the Python side (the executor, the recorder, the counters writer): the mod measures by another code path and logs
what it was asked to run. It does **not** guard against a person who edits the trace, the counters and the mod's log together and recomputes the chain, or who runs a modified mod: the chain has **no secret** (anyone can recompute a SHA-256), and
nothing signs the file. Where the evidence is not log-consistent (below), version 3 is nothing more than version 2 with a few extra numbers.

**What the log rests on.** "Log-consistent" says that two files agree and nothing more. The 0.25 threshold below holds only under three assumptions:

1. no code in the recording process edits `script-output` or the sidecars (the executor, the policy, the recorder and `scripts/play.py` are one Python process, which can open any file in the instance folder);
2. the same Python process that runs the executor collects the log (`RealBackend._read_modlog`) and writes the sidecar copy (`X.modlog.jsonl`), so the copy is exactly as trustworthy as that process;
3. the chain has no secret: anyone can recompute it, so it catches an accident and a misreporting executor, not an author who rewrites the log and its chain.

Column A below is a forger who may rewrite the trace and the counters but cannot touch the log, that is, one **outside** the recorder's process. The rule that follows: **where the learned side's code runs inside the recorder's process** (any comparison under the replacement rule in which a learned policy's own wrapper code runs in `play.py`: a checkpoint's policy and skill are Python in the same process and could open the log file), **the version 2 table applies, however consistent the log is, unless the log is collected by a separate process.** Implementation: `residual_virtual_share(hours, version, log_consistent, out_of_process)` takes the 0.25 table only for a version 3 game that is log-consistent AND recorded as `modlog_out_of_process`; `logi_eval` writes the field from its `modlog_out_of_process` argument, `logi_compare` reads it per game, and a comparison with one game that lacks either takes the version 2 table for both sets. **Nothing sets it today, so every comparison uses the version 2 table (0.45 / 0.30 / 0.30)**; the measured 0.25 column stays here for the day something does. What would switch it on: an audit that reads `script-output/macro_log.jsonl` from the instance folder itself, in a process the recorder never starts and before the recorder touches it, or a key the executor never sees (the mod signing its lines with a secret that is not in the recorder's process or in the repository; neither exists, and the second needs the mod started by something other than the recorder).

**The evidence.** The mod's RCON op `macro_evidence` (`mod/factorio_rl_bridge/scripts/macro.lua`; a separate op, not a field of the compact `observe` string; it assigns nothing, so the counters cannot depend on whether it was called) returns a table tagged
`lua_version` (**4**; the reader also knows 2 and 3, each with its own rules, 5.7 and 5.8; the mod bumps it whenever the table changes, and the reader refuses a version it does not know, with a message: `check_trace_numbers`; the early development format 1 is refused the same way). The fields:

| field of `evidence` | what the mod measured | how the version 3 audit uses it |
|---|---|---|
| `held` | items in the output slots of every crafter and in the chests of the miners | the removal floor's `held` is the **measurement** (the larger of the evidence of the snapshot at or before and the snapshot at or after the report; pinned by `test_the_rules_use_the_evidence_of_the_snapshots_around_the_report`), never more than the version 2 stack bound |
| `held_fluid` | the fluid in every machine's fluid boxes (`get_fluid_contents` of crafters, boilers, engines, offshore pumps). **Not** fluid in pipes, storage tanks or fluid wagons: the game has no machine record for them, so a layout with pipes (CONNECT, the real builder's pipe cells) can hold fluid the balance does not see. A limit to revisit with them | the volume `V` of the fluid balance `|(P - R) - (C - I)| <= V + 100` is the measurement |
| `real` | what the cells' own movers moved, cumulative per item (the number the counters report as `real_moves`), assigned nothing (`skill.real_split`) | counters whose `real_moves` exceed it are a finding, and the credit the cells can claim is capped by it |
| `real_in`, `real_out` | the same split in what the cells delivered INTO machines and what they took OUT; a cell that is gone is banked in and out apart (`S.real_banked_in/out`, `skill.bank_real`), a cell that is dead but not yet banked keeps its last split, so `real == real_in + real_out` always | `cr_in` and `cr_out` are each capped by their own side (version 2 credited the whole count to both) |

**Recording it is opt-in.** `RealConfig.record_log` (default False; `scripts/play.py` sets it) makes `RealBackend.raw()` ask for the evidence and `macro_reset` start the mod's log. Training and every untraced use pay for neither: zero extra bridge calls. A trace of a game
without it (or of the simulator) is version 2 and audits exactly as before. `record_episode` stamps `snapshot_version` 3 when the START snapshot has evidence; it looks at that snapshot only, and the audit catches the rest (a stamp of 3 with a later snapshot without evidence is a finding, `rules_version` falls back to 2).

**The mod's log** (`scripts/macro_log.lua`, `helpers.write_file` in append mode to `script-output/macro_log.jsonl` inside the repo's instance folder, never `%APPDATA%`). The API has no hash function: the mod computes SHA-256 itself with `bit32` (the audit recomputes it with `hashlib`, so a mistake in the
Lua shows at once). Every line is `<hash> <json>` with hash = SHA-256 of the previous hash and this line's json (64 zeros before the first), so a line cannot be dropped, inserted or changed without breaking the lines after it. Lines: `start` (format 2: format 1 is still read), `action` (one per
`macro_step`: the verb and argument the mod was asked to run, its tick and game time), `evidence` (one per `macro_evidence` call), `op` and `console` (what ran outside the protocol, next paragraph). Lines are written in blocks of 64 and when the Python side asks (`macro_log_flush`, before it reads the file at the end of a game:
`RealBackend._read_modlog`, at the close of each game and at every `write_sidecars`): one `write_file` costs about 3 ms, 30 % of an 8 h game when every line was written at once. `X.modlog.jsonl` is a sidecar (`SIDECAR_SUFFIXES`: `move_aside` carries it with the others).

**What runs outside the protocol** (`op` and `console` lines). Every op of the mod's table (`bridge.register`) and how it was judged:

| op | judged | in the log |
|---|---|---|
| `macro_cheat` | state-changing: puts items and fluids into the stockpile, researches technologies | `op` line before it acts: the items, the number of technologies, `all_techs` |
| `macro_test_kill_cell` | state-changing: destroys a cell's machine | `op` line before it acts; **refused unless `macro_reset` was given `test_ops`** (`RealConfig.test_ops`, default False; `scripts/play.py` never sets it; `tests/real_loss_game.py` sets it at reset) |
| `macro_profile` | state-changing: runs the logistics daemon `n` times and replans | `op` line before it acts |
| `macro_reset`, `macro_step`, `macro_jobs`, `macro_job_step`, `macro_builder_prepare`, `macro_builder_plan` | the executor's protocol, not a cheat | `macro_step` has its own `action` line; the job protocol is audited by `X.jobs.jsonl` (a caller that drives `macro_job_step` by hand acts as the skill: not covered by this mechanism) |
| `ping`, `info`, `macro_obs`, `macro_info`, `macro_counters`, `macro_evidence`, `macro_log_flush`, `macro_logi`, `macro_threat`, `macro_world`, `macro_job_obs`, `macro_ground_ore` | read-only (bookkeeping the counters do not depend on) | nothing (`macro_evidence` writes its evidence line) |

`trace.audit_modlog` refuses a game whose log contains an `op` line; the finding names the op, its game time and its tick. Tests that legitimately use `macro_cheat` (`tests/test_real_macro.py`, `test_exec_builder_game.py`, `test_issue15_mod.py`) build their backend without `record_log`: the mod keeps no log for them and no audit reads one, so nothing refuses them (`tests/test_modlog_game.py` shows the log and the refusal in a game that does record).

**Console commands.** The engine's event `on_console_command` (`tools/apidoc.py`: fields `command`, `parameters`, `player_index`, `tick`) fires for commands sent over RCON (checked in a running game, `tests/test_modlog_game.py`: `/sc rcon.print(game.tick)` gives a `console` line with `command` `sc`, the first 200 characters of the code and a `null` player). The handler writes a line for every command except the bridge's own `/rl`, and the audit refuses the game, naming the command and the tick. What the bridge itself sends is `/rl` only, plus startup `/sc` lines before `macro_reset` (the log starts at `macro_reset`, so they are not in it); the one read of the audit's own that used a `/sc` (`play.py`'s count of the ore in the ground, twice a game) is now the read-only mod op `macro_ground_ore`, so a `play.py` game has no console line (checked: a genuine 0.4 h recorded game has none). **Noisy case, left as is: `play.py --render`** (the render's world dump is a `/sc` at the end of the game): such a game is refused by the audit and its evidence is not log-consistent. Take the picture from a separate run. Limits: a console command run before `macro_reset` or after the log was read is not in the log; a command typed on the server's own console is a command like any other, but nothing here sees what a *script* (not a command) does to `script-output`.

**What `trace.audit_modlog` checks** (`audit_trace.py` and `logi_eval` read the sidecar): the chain; the format; that the mod ran exactly the trace's decisions (count, order, verb and argument, and the game time each began at within 1 s of the decision before; an invalid action is the WAIT the env substituted); and that
every snapshot's evidence is **the block the mod logged at that snapshot's own time** (within 1 s; the blocks are looked up in the order they were logged and must themselves be in time order, so a block taken from another time, the last block or the largest one everywhere, or neighbours swapped, is refused even though the mod did log it); and that the log has **no `op` or `console` line** (above). A version 3 trace **without** the log, or whose log disagrees, is **not log-consistent**: its rules still apply (they only ever tighten), but its residual threshold is the version 2 table (`residual_virtual_share(hours, version, log_consistent, out_of_process)`),
and `audit_trace.py` and the `logi_eval` header say "NOT LOG-CONSISTENT". `logi_compare` carries `evidence_log_consistent` and `modlog_out_of_process` per game and never mixes snapshot versions.

**Three residuals** (a forger at the rules' minimum, `tests/forger_p3.py`; fresh version 3 real games with the log, scripted strategist, `--logistics inserters --job-materials` unless noted; the "version 2" column is the comparable version 2 game of 5.5):

| trace | hours | genuine virtual | A. forger with the genuine evidence (= the forger who cannot touch the mod's log): inserts / removals hidden, forged virtual, **gap** | B. forger who rewrites the evidence to the version 2 bounds, no log: **gap** | version 2 gap |
|---|---|---|---|---|---|
| `mf7_def_1h` (default, no logistics) | 1.0 | 0.946 | 20 % / 23 %, 0.845, **0.101** | 0.211 | 0.22 |
| `mf7_ins_1h_a` | 1.01 | 0.944 | 26 % / 29 %, 0.776, **0.168** | 0.317 | 0.33 |
| `mf7_ins_1h_b` (seed 3, instance 31) | 1.0 | 0.944 | 27 % / 30 %, 0.765, **0.178** | 0.336 | 0.33 |
| `mf7_rb_1h` (real builder) | 1.0 | 0.939 | 28 % / 31 %, 0.755, **0.184** | 0.345 | 0.40 (`e3_r1`) |
| `mf7_def_300` (300 decisions, default) | 0.42 | 0.808 | 45 % / 49 %, 0.628, **0.179** | 0.382 | not measured |
| `mf8_8h_A1` (8 h) | 8.0 | 0.977 | 26 % / 25 %, 0.779, **0.198** | 0.293 | 0.23 |

A is the third residual the review asked for. The forger who may rewrite the trace and the counters but not the mod's log must leave the evidence as the mod logged it (the audit compares them) and the decisions as the mod ran them, so he is column A. Column B is the
reviewer's forger (`forger_p3.inflate_evidence`, evidence at the version 2 bounds): against it version 3 passes with no problem (`test_forged_evidence_passes_the_counters_audit_alone_but_not_the_mod_log` states it) and its gap is the version 2 one; with the log it is refused ("the evidence in the trace is not what
the mod logged at that time"). **The threshold rests on column A**, and only for log-consistent evidence **collected out of process** ("What the log rests on"): `RESIDUAL_VIRTUAL_SHARE_V3` is **0.25 in every length class** (the worst measured gap, 0.198, plus 0.05); version 2 games, version 3 games that are not log-consistent, and **every version 3 game today** (nothing sets `modlog_out_of_process`) keep 0.45 / 0.30 / 0.30. The unmeasured-length rule is
unchanged (`MEASURED_MAX_HOURS` 8.1; the longest version 3 game with a log measured for the residual is 8.0 h; a 13.5 h game was played for the cost only).

**`REMOVED_MARGIN_V3` = 0.98** (version 2: 0.95). The first version of this slice used 0.99; the headroom was 0.5 % to 1 %: the genuine games pass up to 1.00, the 8 h game (`mf8_8h_A1`) fails at 1.005 and the default 1 h game and the 8 h game fail at 1.01 (six distinct genuine games, one of them with two
lost cells), so 0.99 had room for one hair of difference between games, and a false refusal of a genuine game costs more than 1 % of a forger's hidden removals. 0.98 keeps 2 %. What would justify going back to 0.99: genuine version 3 games of 8 h and more, on other maps and with enemies, the
real builder and CONNECT, all passing at 1.00 with at least 1 % to spare; until then 0.98.

**Cost** (same seed, the 8 h scripted game with inserters and job materials, 3 460 decisions, same mod; wall clock of the whole `play.py` run, the machine is shared): recorded (evidence and log) 153 s and 153 s; the control with no log and no evidence 135 s and 142 s: **+10 %**. The bridge time of the new calls: `macro_evidence`
3 462 calls, 7.7 s (2.2 ms each, 5 % of the game), `macro_step` 0.65 to 0.83 ms against 0.28 to 0.30 ms without the log (+1.3 to 1.9 s). The largest game played (13.5 h, the rocket launched, 5 893 decisions): 274 s, `macro_evidence` 15.0 s (5.5 %), `macro_step` 3.9 s. An untraced game
(`record_log` False) makes none of these calls: its cost is zero, and the counters and job log it writes are byte-identical to the previous code's.

**Identity.** The counters and the job log of the 8 h game are byte-identical to those of the same game under the previous code (`base_ins_8h_a`), with and without the log; a 300-decision default game is identical to the previous code's in every field of every record except `meta.snapshot_version` (3, was 2) and the `evidence`
blocks. A game that **loses cells** (one destroyed with the engine's destroy event, so that the mod banks it, one destroyed without it, so that it is dead but not yet banked, `tests/real_loss_game.py`) writes the same counters and job log with and without the evidence call, and its audit passes: the evidence is a read.

**Not done, and why.** (3) Fluid flow per pipe or between machine pairs: the Factorio API (`tools/apidoc.py`) has no flow statistic for a pipe or a segment, only contents, capacity and neighbours; the pair cap `trace._direct_cap` stays a derived bound. The log is
not signed: see "What the audit guards against".

### 5.7 The fifth review's audit fixes (issue 40; audit revision 2 stays, the rules below apply to every game)

**A1: fluids can no longer be hidden together.**  The balance of (7) held when a forger lowered `daemon_inserted` and `daemon_removed` of a fluid by the same amount, and the pair cap never binds (what the
machines COULD pass is many times what they made), so the oil chain could be hidden whole at exit 0 (the co-owner's seed-7026 12 h game: 626 600 crude oil, 428 170 petroleum gas, 188 680 light oil, 80 550 heavy
oil, 25 030 sulfuric acid, 12 315 lubricant).  Two new bounds, both from the game's own statistics, work **on every snapshot version**:

* the inserts of a fluid are at least `share x (the consumption statistic of the snapshot at or before the report)`, and the removals of a fluid that machines make at least `share x (the production statistic
  - what their boxes hold)` (`audit_coverage`, `FLUID_FLOOR_UNMEASURED` = 0.25).  No pipe is built by the executor, so a fluid a machine consumed arrived in its box by a counted move unless an adjacent
  maker passed it on; the share is below every genuine game we hold: over the 89 counters files the lowest are lubricant 0.487 / 0.668, light oil 0.772 / 0.815 and sulfuric acid 0.779 / 0.82 (the seed-7026
  game's 0.40 / 0.50 is not in this corpus: **run the audit on it**), and 0.25 leaves their margin.  A forger at the floor still hides 75 % of each fluid's moves (table below); what that does to the virtual
  share is the residual of 5.1, re-measured here.  Crude oil is held to the **full** floor (0.98): only pumpjacks make it, they stand at the wells, nothing there uses it (`pumpjack_only_fluids`), so no direct
  pass exists.
* **Evidence `lua_version` 3 records the fluid segments** (`links` in `macro_evidence`: per fluid, the segments, from `get_fluid_segment_id` of each fluid box with a filter, split by `production_type`, that
  would join a machine making the fluid to a machine using it).  **The audit does not use them yet** (`FLUID_LINKS_TRUSTED` = False).  A live probe on instance 30 (probe scripts in the pull request notes) found that
  pipes have segment ids (adjacent pipes share one, a far pipe has another, and storage tanks have their own), but `has_fluid_segment` / `get_fluid_segment_id` give **no segment for the fluid boxes of a chemical
  plant or a refinery**, with a ring of pipes around the plant or without, so a machine-to-machine join cannot be seen this way and an empty `links` would refuse a game whose machines passed a fluid on directly.
  The code that would use them (`fluid_link_cum`: the full 0.98 floor less what the joined segments could pass, and the pair check from the links) is written and tested with the switch on; it goes on when a
  game shows a join (for instance through `neighbours` of the machines).  The reader knows **lua versions 2 and 3, each with its own rules**: the 18 log-consistent games recorded by the mod of lua 2 still
  audit.  **What the executor needs the day it builds pipes (CONNECT with pipes):** the daemon's counters would then move less than the statistics (the pipe carries the rest); the 0.25 floor tolerates
  75 % of that, a larger share needs the executor to report what its pipes carried as a real fluid move (the "should report real fluid moves" follow-up of section 8) and the audit to credit it; the game has no
  flow statistic for a pipe, so that report is a count of what entered and left the machines at the pipe's ends (the mod's `real_in` / `real_out` for fluids), not a measurement of the pipe.

Hidden fluid moves of the forger who lowers every side together (`tests/forger_p3.py`, `forge(..., new_floors=False)`), by genuine oil game: before = the audit of master (exit 0 on all), after = this slice
(refused on all); and what the forger at the new floors still hides (the fresh game `a5_oil`, lua 3, 8 h, played with the final mod: exit 0, the all-hiding forger refused, the forger at 0.25 passes):

| game | hours | all sides hidden: crude / gas / light / heavy / acid / lubricant (items) | audit before -> after | at the floor (hidden): crude / gas / light / heavy / acid / lubricant |
|---|---|---|---|---|
| `p3rev_def_8h` (v2) | 8.0 | 1 544 401 / 1 242 405 / 660 902 / 269 750 / 74 739 / 36 441 | 0 -> 1 | 125 618 / 964 329 / 527 729 / 234 111 / 65 502 / 32 004 |
| `p3rev_ins_8h` (v2) | 8.01 | 1 460 838 / 1 235 326 / 696 001 / 291 292 / 74 134 / 36 561 | 0 -> 1 | 117 559 / 957 222 / 552 351 / 242 811 / 64 976 / 32 109 |
| `mf8_8h_A1` (v3, lua 2) | 8.0 | 668 810 / 451 729 / 194 123 / 85 711 / 4 059 / 12 199 | 0 -> 1 | 14 165 / 340 449 / 146 202 / 64 535 / 3 481 / 9 545 |
| `mf8_20h_A` (v3, lua 2) | 13.48 | 2 080 561 / 1 598 608 / 800 191 / 337 047 / 65 239 / 30 679 | 0 -> 1 | 43 250 / 1 215 910 / 616 480 / 253 097 / 49 384 / 23 413 |

(`mf7_8h_A1` is the same game as `mf8_8h_A1`.  The genuine games all pass at both: exit 0.  Crude oil at the floor: the full floor of the pumpjack-only rule leaves 1 % to 10 % of it.  The 12 h seed-7026
game is not on this PC; the games above are the genuine oil games we hold.)

**A2: machine counts of every snapshot.**  `audit_snapshot_counts` (in `audit_counters`) checks EVERY snapshot, not the last: a kind stands at most as often as the trace has valid BUILD decisions of it by then, and
`stock + machines placed + the consumption statistic <= start + produced` per item, solids only, with **one unit** of slack (`SNAPSHOT_PLACED_SLACK` 1.001).  The slack is not a round number: over the genuine
games `stock + placed + consumed - (start + produced)` is exactly 1.0 at most, in 14 to 103 snapshots per game, for crafted and built items, around craft and build decisions: the production statistic is sampled at
a step boundary and the craft that made the unit has ended in the game but is not in the sampled flow yet (one craft in flight).  One snapshot with `machines` = 1e6 is refused (it gave every allowance of the
removal floor the largest count); five of every item added to the stock is refused (the first version of this slice allowed 5 and accepted it).  With the mod's log the decisions are the mod's own record
(`audit_modlog`), which ties the counts to what the mod ran; the BUILD validity is the trace's.

**A3: what the job log can be trusted for.**  `X.jobs.jsonl` is written by the Python process that also writes the trace and the counters, so on its own it witnesses nothing: a job log with one cell per
valid BUILD of a simulator trace credited the cells' capacity and `real_moves` and lowered the virtual share from 0.937 to 0.106 with no edit to the trace.  Now: (1) the mod's log (format 2) has a `job_start`
and a `job` line (kind, status, `t_start`, `t_end`) for every skill job, written from `macro_skill.lua` (`finish` and the job start; the job log itself is byte-identical, checked below); `audit_modlog` refuses a job
record the mod did not log, and `trace.jobs_witness` says "witnessed" only for a REAL game whose log agrees; (2) a **simulator** trace gets no cell credit from its job log (`audit_counters`: the cells are
passed as no job log to the coverage and the `real_moves` rules), so claimed real moves are refused; an honest simulator game claims none; (3) a real game without job lines (format 1, or no log) is
"job log not independently witnessed" (`audit_trace.py` prints it) and keeps its credit, covered by the residual; (4) `logi_eval` carries `jobs_witnessed` and `job_credit_unwitnessed` (the audit passes only on the
cells of an unwitnessed job log), and `logi_compare` then reports the **virtual share as not measured**, which blocks a win: an unwitnessed job log can never lower the virtual share below what the counters alone support.

**A4: the version is decided by content.**  `check_content_stamp` (`check_trace_numbers`): a trace whose snapshots carry `consumed` but whose header has no `snapshot_version` of at least 2, or carry the mod's
evidence but no stamp of 3, is refused (exit 2) with the message that the stamp was removed; `rules_version` (the version printed) was already decided by content.

**A5: the virtual-share guard of `logi_compare` can fail.**  The limit was `script + residual`; with shares of 0.85 to 0.98 and a residual of 0.25 that is above 1, so the guard could never fail.  (The first restatement,
the half of the headroom, was a number chosen to be reachable and is replaced: 5.8, fix 6: a non-inferiority check with the measured spread between seeds.)

**A6: the residual at the longest game.**  Measured after these rules, with the three forgers of the reviews (mine at the rules' minimum; the reviewer's `inflate_evidence`; column C, the evidence swapped
for a block the mod logged):

| game | hours | genuine virtual | mine: gap | evidence at the bounds: gap | column C: gap |
|---|---|---|---|---|---|
| `mf7_def_1h` | 1.0 | 0.946 | 0.101 | 0.211 | refused by the log (4 findings) |
| `mf7_ins_1h_a` | 1.01 | 0.944 | 0.168 | 0.317 | refused by the log (4 findings) |
| `mf7_rb_1h` | 1.0 | 0.939 | 0.184 | 0.345 | refused by the log (4 findings) |
| `mf7_def_300` | 0.42 | 0.808 | 0.179 | 0.382 | refused by the log (4 findings) |
| `mf8_8h_A1` | 8.0 | 0.977 | 0.171 (was 0.198) | 0.269 (was 0.293) | refused by the log (4 findings) |
| `mf8_20h_A` | 13.48 | 0.981 | 0.148 | 0.218 | refused by the log (4 findings) |

`MEASURED_MAX_HOURS_V3` = 13.5 (`trace.measured_max_hours(version)`): version 3 games are measured to 13.48 h; version 1 and 2 stay at 8.1 (the co-owner's 10.8 h version 2 game, 0.32 under master's rules, is not
on this PC).  There is no 20 h version 3 game: `mf8_20h_A` ended at 13.48 h with the rocket launched.

**A7.**  A `ground_ore` of the header with a NaN, infinity or text value is refused (exit 2), not a traceback.  `move_aside` carries the picture (`X.png`) and the game's log (`X.log`) with the other sidecars.
`play.py --render` dumps the world through the mod's read-only op `macro_world_dump` (it used to be a `/sc`, a console line in the mod's log, which refused every render game).  The stale lines of (6) above are
replaced.

### 5.8 The review of the fifth-review fixes (issue 40, fixes 1 to 7; audit revision 2 stays)

**Fix 1: the slack of the per-snapshot rule is the craft in flight.**  A genuine game (inserters, job materials, enemies, defence) holds 2 small electric poles in stock right after `craft(small-electric-pole)`, before the
production statistic counts them (that recipe yields 2); the first version allowed 1.001 and refused it.  `audit_snapshot_counts` now allows, per item, the products of the LAST decision's hand craft (`flow._craft_totals`,
intermediates included: a stock-free upper bound) and at least the old one unit.  All 112 traces on this PC (every worktree's `runs/play`, the reviewers' folders) pass; five of every item added to the stock, and 2.6 after a
2-yield craft, are refused.

**Fix 2: the job log is witnessed whole (mod log format 3).**  The job line carries `rh`, the SHA-256 the mod computes (`mlog.sha256`) of the record's canonical text (`canon_job` in `macro_skill.lua`: the fields the
python side copies unchanged from the mod's raw record, every number printed `%.14g`, a fixed order, `items_spent` sorted by name); `trace.job_canon` builds the same text from the `X.jobs.jsonl` record.  The `skill_hash`
is not the mod's to know (the executor assigns it), so the real backend tells the mod (`macro_job_skills`, called when it takes the finished jobs) and the mod logs a `job_skill` line; the audit compares it with the record.
`job_eta` must be `flow / ideal` (clipped to 2) of the record's own flow, and `ideal` one of the reference rates of the kind's products (the python side's reference, which the mod does not compute).  Altering `skill_hash`,
`items_spent` x50, `placements` x3, or `job_eta` 1.5 on a witnessed game is refused (a forged-record test each); the jobs file stays byte-identical to master's (checked: the 1 h `--render --job-materials` game has the same
SHA-256 as the same game on e995dd6).  What it rests on: the mod's log is unsigned; a forger who rewrites the log and recomputes its chain defeats it (5.6).  A log of format 2 witnesses kind, status and times only.

**Fix 3: the fluids are measured where they can be (evidence `lua_version` 4).**  The reviewer measured on every genuine oil game that each fluid's honest share is 1.000; direct passing happens only where a producer is
placed next to a consumer whose fluid connections join (the co-owner's seed-7026 game: acid 0.40 / 0.50), so no statistics-only rule tighter than a flat share exists.  `macro_evidence` therefore reports, per fluid, `direct`:
for every machine C whose INPUT box of fluid F meets a machine's OUTPUT box of F (`LuaEntity.get_fluid_box_neighbours(i)` gives the neighbour entity and its box index; `get_fluid_filter` the fluid and
`get_fluid_box_prototype(i).production_type` the side; for a crafting machine the prototype is an ARRAY, so its first element is read), `(C.products_finished + 1) x` the amount of F in the ingredients of `C.get_recipe()` (the +1: a
craft in progress has taken its ingredients), summed once per consumer.  `direct_unmeasured` lists the fluids with a pipe, a tank, a pump or a consumer without a recipe (a boiler) in the way (they could carry F anywhere).
The audit (`fluid_direct_cum`: the largest `direct` over the snapshots, per fluid, at the snapshot before the report) then requires `inserted >= 0.98 x (consumed - direct) - 100` and
`removed >= 0.98 x (produced - direct - held) - 100`; a trace without it (snapshot version 2, evidence `lua_version` 2 or 3, or a fluid listed as unmeasured) keeps the 0.25 floor, and for those the **audit output** says
"up to 75 % of each oil-chain fluid (...) can be hidden under these rules" (`fluid_hiding_note`, printed by `audit_trace.py`).  The mod's number is only as strong as the mod's log: the trace's `direct` must equal the block the mod
logged (`audit_modlog`), so a log-consistent game gets the measured rule; a forger who edits `direct` in the trace is refused by the log (tested), one who edits both and recomputes the chain is not (5.6).
A consumer lost and rebuilt starts `products_finished` again; the audit takes the largest value.  `FLUID_LINKS_TRUSTED` stays False: the segment ids of 5.7 are no use for machines.

Verified live (instance 30, `tests/test_direct_scan_real.py`, probe in the notes): two chemical plants placed by script, an acid maker directly north of a battery maker, report `direct` = `{sulfuric-acid: 20}`
(0 crafts finished + 1 in progress, 20 acid a battery); a lone maker reports nothing; a maker with a pipe on its output box reports `direct_unmeasured` = `[sulfuric-acid]`.  A genuine oil game with no joined
machines (`f3_oil`, 8 h, instance 31): `direct` is 0 for every fluid, the audit exits 0, and the share of each fluid's moves that the forger at the floors hides is **2.0 to 3.4 %** (was 73.5 to 75.2 % of heavy oil, light
oil, petroleum gas and water, 43 % of lubricant and 25 % of acid under the 0.25 floor, same game, measured rule switched off; crude oil 2 % at both):

| game (8 h, lua 4, no joined machines) | crude | gas | light | heavy | acid | lubricant | water |
|---|---|---|---|---|---|---|---|
| all sides hidden together (the forger of the review): hidden share, audit | 0.955 -> refused | 0.975 | 0.997 | 0.999 | 0.287 | 0.553 | 0.908 |
| at the 0.25 floor (unmeasured rule) | 0.020 | 0.735 | 0.751 | 0.752 | 0.246 | 0.432 | 0.739 |
| at the measured floors (this fix) | 0.020 | 0.020 | 0.021 | 0.022 | 0.034 | 0.029 | 0.022 |

Games recorded by the earlier mods (`a5_oil` lua 3, the 18 log-consistent games of lua 2, snapshot version 2) keep the 0.25 floor and the table of 5.7.  A joined case in a REAL game is not in our corpus (the flat
builder never places a producer next to a consumer); the rule for it is tested with `direct` given (`test_fix3_a_joined_pair_lets_the_honest_game_pass_with_a_share_below_one`: honest game with 0.40 / 0.50 passes, a forger who
hides 95 % of the flow with only 70 % of it explained is refused).  **The seed-7026 game is not on this PC**: run `scripts/audit_trace.py` on it (it must exit 0, with the shares of acid above the 0.25 floor), then the forger of
`tests/forger_p3.py` at the floors.

**Fix 4: a version 3 game cannot be audited as version 2.**  A trace that audits as version 2 (its evidence deleted, its stamp set to 2) beside a mod log that has evidence lines is a finding
(`modlog_downgrade`), not a quiet downgrade.  A stamp finding prints the STAMP's version (`audit_trace.py`: "snapshot version 3 (stamped; the content is of version 2: a finding)"), not the content's.

**Fix 5: tests for three rules that no test pinned** (evidence half of the content-stamp check; crude oil at the full floor; the fluid removal floor): `test_fix5_*`; each fails with its rule taken out
(mutation list in the pull request notes).

**Fix 6: what the virtual-share guard of `logi_compare` is for.**  It is a **non-inferiority check**, nothing more.  A forger lowers the LEARNED side's virtual share (it hides virtual moves in the counters), so a guard that
says "the learned share may not exceed the script's" cannot catch forgery; it catches an honest regression (a piece that leans on more virtual moves than the script).  The tolerance is therefore the honest spread of the
share between seeds, not the audit's residual: `max(spread_k x std of the script's per-game shares, VIRTUAL_SPREAD_FLOOR)` with the floor by length class, measured over the genuine audited games of this PC counted by DISTINCT SEEDS (replays of one seed are one game): std of the virtual share 0.0029 over 3 seeds (0, 3, 100) at 8 h with inserters and job materials (range 0.007); 0.029 over 6 seeds at 1 h with inserters and job materials; 0.0036 over 4 seeds (0, 17, 5, 1234) at 1 h with the real builder; 0.0009 over 2 seeds of the default variant at 1 h.  The floor is 0.05 up to 1.5 h and 0.01 beyond, so the 8 h figure (three times 0.003) rests on THREE seeds only: it is a measured spread of three games, not an established bound, and the first set with more seeds should re-measure it (`_builds/a5review/spread.py` style: group by variant and length, one row per seed).  The residual is printed
beside the row and a lower learned share is never support.  The `s + (1 - s)/2` limit of 5.7 is gone (it was a number chosen to be reachable).  A record without `game_hours` has no floor.

**Fix 7: `play.py --render --job-materials`.**  The game exited 1 on "iron-chest 10 placed, 0 produced" (also on e995dd6).  The cause is ours: the job protocol grants, at every job, a depot chest of the level's scenery
type (`iron-chest`, `micro_levels.SCENERY_CHEST`; docs/EXECUTOR.md 14.3), which stands in the cell and shows in the render's entity count (`X.counts.json`) with nothing producing it.  `audit_trace.py` allows one such chest per
job record (a game with 10 jobs: 10), no more (tested: 13 chests with 10 jobs, or any with no job log, still exceed).  `render.py` (the co-owner's file): the unused `_DUMP` string is removed.

**Corpus, identity, residual.**  Re-audit of the 98 traces of this PC (the 95 of 5.7 and 3 new games): baseline 41 unchanged ({0: 6, 1: 1, 2: 4, 4: 30}); of the others, `a5_idj` (the iron-chest finding) now exits 0; the
exits 1 are `fix_r` (a console command in its mod log) and `t5cdefm` (its trace is not on this PC); the five `lua_version 1` development games are refused as before.  The default game's 300 decisions are identical to
the earlier slice's (`f_idd` against `a5_idd`: 300 of 300 steps equal; `a5_idd` was compared with a game on e995dd6 in the slice's identity check).  Residual of the virtual share, re-measured with the three forgers
(mine at the rules' minimum; `inflate_evidence` bounds and big; column C), the fluids hidden to the floors and not hidden:

| game | fluids hidden | honest virtual share | share left by the forger at the floors | gap | fluid inserts / removals hidden | gap, evidence bounds | gap, evidence big |
|---|---|---|---|---|---|---|---|
| f3_oil | no | 0.977 | 0.819 | 0.157 | 0.021 / 0.018 | 0.252 | 0.252 |
| f3_oil | yes | 0.977 | 0.819 | 0.157 | 0.021 / 0.021 | 0.259 | 0.259 |
| mf7_def_1h | no | 0.946 | 0.845 | 0.101 | - / 0.045 | 0.211 | 0.211 |
| mf7_def_1h | yes | 0.946 | 0.845 | 0.101 | - / 0.045 | 0.211 | 0.211 |
| mf7_ins_1h_a | no | 0.944 | 0.776 | 0.168 | - / - | 0.317 | 0.317 |
| mf7_ins_1h_a | yes | 0.944 | 0.776 | 0.168 | - / - | 0.317 | 0.317 |
| mf8_20h_A | no | 0.981 | 0.857 | 0.125 | 0.021 / 0.020 | 0.191 | 0.191 |
| mf8_20h_A | yes | 0.981 | 0.834 | 0.148 | 0.393 / 0.389 | 0.218 | 0.218 |
| mf8_8h_A1 | no | 0.977 | 0.819 | 0.157 | 0.021 / 0.018 | 0.252 | 0.252 |
| mf8_8h_A1 | yes | 0.977 | 0.805 | 0.171 | 0.351 / 0.331 | 0.269 | 0.269 |


### 5.9 The confirmation review of the fixes of 5.8 (issue 40)

**A real-builder game audits.**  The real builder starts its jobs in `macro_builder.lua`, which writes no `job_start` line, so a game with `--real-builder` was refused ("the mod's log has the end of
job #1 but not its start").  `macro_skill.lua`'s `finish` (the one place every job ends, builder or not) now writes the `job_start` line with the end when the job's start was not logged (`J.start_logged`);
`macro_builder.lua` is untouched.  The line's time is the end's (the file's `t_start` is in the job line, which the audit compares).  Game test: `tests/test_job_log_game.py` (a real-builder job has one
start, one end and one skill line, in that order, and the job log is witnessed).

**A consumer lost and rebuilt.**  Superseded by 5.10 (the first fix, `bank_direct` and an audit rule that added up restarts, was refused by the second confirmation: the mod's number now never falls).

**The job record hash (log format 4).**  The hash input gains `machine_status` (sorted `name:%.14g`, or `-`).  `window` and `level` are not the mod's to know (the executor assigns them from the job task, like
`skill_hash`), so the executor reports them in the `job_skill` line and the audit compares the record with it.  A log of format 3 stays readable with its weaker label ("format 3: the hash covers the record's
counts, walk, clearing, flow and window_s, NOT machine_status; the skill_hash is asserted by the executor, window and level are not covered").  Not covered at all in any format: the real builder's extra fields
(`planned`, `actual`, `counts`, `steplog`, `builder_ticks`, ... of docs/EXECUTOR.md section 15) and `product`; they are the python side's copy and a forger can change them (they feed no credit of the audit).
The anchor is the `[x, y]` pair of the record (both numbers are in the hash).

**What "witnessed" means for the skill.**  `skill_hash`, `window` and `level` are ASSERTED BY THE EXECUTOR (the `job_skill` line the executor's process asked the mod to write); the mod does not measure
them.  The audit prints "job log: witnessed by the mod's own log: ...; the skill_hash, window and level are ASSERTED BY THE EXECUTOR (job_skill line), not measured by the mod".

**The note for the co-owner: what `real_backend.py` changed.**  `_poll_jobs` now collects `{job, hash, window, level}` for the jobs it takes and calls `inst.call("macro_job_skills", skills=told)` once (4 lines
in `_poll_jobs`); nothing else of `real_backend.py` changed, the default game's decisions are identical (300 of 300 steps).

### 5.10 The second confirmation review of the fixes (issue 40)

**The measured direct passing needs a log that agrees with the trace.**  `direct` of the evidence loosens the fluid floors ONLY when the evidence is log-consistent (`audit_counters` takes the
mod's log: it exists, its chain is intact and `audit_modlog` finds nothing).  Otherwise (seventh review, 5.11: this superseded the flat floor of 0.25) master's fluid rules hold, with no floor, and the audit's output says the fluids are unmeasured (it said "the evidence is NOT log-consistent ... up to 75 % of
each oil-chain fluid ... can be hidden", `fluid_hiding_note`).  The number used is never more than the fluid's consumption (and, for the removals, never more than what was produced).  The reviewer's
forger (`direct` raised to the consumption, the mod log deleted) hid 90 to 99.9 % of every fluid except crude oil with exit 0; it now meets the flat floor and is refused beside a log that agrees with the trace (without one: master's rules, 5.11).

**`direct` is monotone in the mod (evidence `lua_version` 5, mod log format 5).**  Each consumer's highest value, `(products_finished + 1) x` the recipe's amount of the fluid, is kept in `S.direct_peak`
(bookkeeping that nothing in the game reads: `peak` while a scan sees the join, and `note_direct` from `lose_machine` just before ANY crafting machine is lost, which brings up to date the peaks of its
own and of every consumer on its output boxes).  `macro_evidence` reports the sum over every consumer that was ever joined, so the number never falls through the loss of a consumer, the loss of its
maker, or a rebuild (a machine built in a lost one's place is another consumer with a count of its own).  The reviewer's live sequence 220, 220, 220, 440, 220, 640 is now monotone and ends at the
same bound, 640 (`tests/test_direct_scan_real.py`, a pair registered in the mod's state and killed with `die()`, so the mod's own `lose_machine` runs for the consumer and for the maker).  The audit's
restart-accumulation rule is gone: the audit takes the running maximum and REFUSES a fall (`fluid_direct_falls`, with or without a log), which also closes the sawtooth that piled up to about 350 times the
consumption.  Evidence of `lua_version` 4 (and 2, 3) keeps the flat floor.  What is not covered: a consumer or maker destroyed so that its entity is invalid when `lose_machine` runs (no scan can see
it), and machines outside the mod's registry (script-made test plants): the peaks of those are kept only while a scan sees them.

**A log cannot be relabelled to an older format.**  A job line with `rh` under a log format below 3 is refused, and evidence of `lua_version` L needs a log format of at least `MODLOG_MIN_FORMAT[L]`
(4 for 4, 5 for 5).  The reviewer's forgery (a format 4 log labelled 2, the `job_skill` lines dropped, re-chained, `items_spent` and `placements` edited) is refused.

**The start line.**  For a skill job the start must be of the job's kind and written at or before the job's start (and the end).  The real builder starts its jobs in `macro_builder.lua`, which writes no
start; `macro_skill.lua`'s `finish` writes one with the end, marked `late`, and the audit accepts a `late` start only for a record whose `executor` is the real builder's (`e3`) and says so in its output:
"N job starts were logged at the end of the job (the real builder's): not evidence of when it started".  A start written when the job begins needs one line in `macro_builder.lua`, right after
`S.job = J` (line 585): `skill.log_start(S, J)` (`macro_skill.lua` provides it and writes the same line `start_job` writes); it is not applied here because the file belongs to the real-builder branch.  With it,
the real builder's starts are timely and the `late` allowance is unused.

**Measured.**  Fresh games with the final mod (log format 5, evidence 5): the 8 h oil game (`f5_oil`, seed 0) audits exit 0 with no joined machine (`direct` 0, the forger at the measured floors hides
2 %); the reviewer's forger (`direct7.py`: `direct` forged up to the consumption) is refused with the log intact, and with no log passes under master's rules (5.11), passes only with the log re-chained to match (the limit
below), and the sawtooth is refused in all three cases.  A fresh `--real-builder` 1 h game (`f5_rb`, seed 17) audits exit 0 and says "14 job starts were logged at the end of the job".  The default game's 300
decisions are identical to the earlier ones (`f5_idd` against `a5_idd`: 300 of 300 steps).  Corpus: of the 101 traces, the 96 that were audited before keep their exit codes; five of this branch's own
games moved from 0 to 1 and say why: `f3_oil`, `f3_oil2`, `f2_idj` and `f_idd` were recorded by an intermediate mod (log format 3 or 4 holding evidence of `lua_version` 4: the new format rule), and `f4_rb`
holds a real-builder start written at the end by the mod before the `late` mark (the new start rule).  Mutants: ten of the audit's new rules (trust, fall, lua 4, rh format, evidence format, start kind, start
time, late flag, note, restart sum) and two of the mod's (no `note_direct` in `lose_machine`; no maker side in `note_direct`) are each caught by a test; "peaks overwritten" is an equivalent mutant (an entity's
`products_finished` never falls).  The cap at the consumption (`pass_lo = min(direct, consumed)`) changes the printed bound only: the floors are monotone in it.

**A known limit, stated plainly.**  The mod's log is unsigned and read by the recorder's own process.  A forger who rewrites the whole log (the evidence lines, the actions, the job lines), re-chains it
consistently with the forged trace and the forged job log still passes every rule above: the log witnesses an executor that misreports, not someone who edits both files.  Closing that needs the log
collected out of process (a later slice).  Measured: `_builds/a5review/direct7.py` with the log "re-chained to match" still exits 0; with the log intact or deleted it is refused.

### 5.11 The seventh review (issue 40): the per-snapshot rule and the fluid rules without a log; audit revision 2 stays

The reviewer's acceptance test is that every stored trace keeps the exit code `master` gives it.  Two rules of the pull request broke that for genuine games.

**7-A1: the slack of `audit_snapshot_counts`, rule 2.**  The game's production statistic lags the stock by the craft that ended after the sample's tick.  The old slack allowed one unit (or the last decision's hand craft).  A craft yields what its recipe yields (copper cable, belt, small pole, rail, iron stick: 2; production and utility science packs: 3), and a sampled policy orders such crafts one or two decisions before a snapshot, so the unit in the stock is not the last decision's: the co-owner's trained-policy games were refused (131 of 293 traces; all 24 of his real-map evaluation games went from 0 to 1).  Now the allowance is `snapshot_lag_allowance`: the **largest yield of any recipe of the item** (`item_max_yield`, from the game data: no hand-coded number; 1 for an item no recipe makes), never less than `SNAPSHOT_PLACED_SLACK` (1.001) or the last decision's own hand craft (`fly`, intermediates included).  It does not depend on which decision ordered the craft, nor on the number of machines: the character crafts one recipe at a time and the lag is ONE craft in flight.  Measured on two fresh games of a sampled checkpoint (`m7_pol3`, `m7_pol5`: 3 001 snapshots each; `base_s4`, `--force-research --force-launch`, 3 000 decisions, 2.8 h): the excess over start + production is 1.0 or 2.0 units in 195 snapshots, **never more than the largest yield of the item**, including items with two or more makers standing (inserter, science packs: 1.0; belt and cable: 2.0, where the recipe yields 2); the old audit refuses both (`the snapshot after decision 249 has 6 transport-belt ... give 4`, `... 244 copper-cable ... give 242`), the new one passes both (exit 0).  What a forger can hide per snapshot is therefore **one craft's yield of each item (1, 2 or 3 units)**, a constant that does not grow with the game; `test_7a1_a_craft_ordered_one_or_two_decisions_before_the_snapshot_is_genuine` refuses one unit more than the item's largest yield (cable 3.0 over, a production pack 3.5 over), and accepts the reviewer's case (`craft(copper-cable)`, `craft(wooden-chest)`, snapshot).  Not pinned: that two machines never end a craft of the item in the same tick; no game of the corpus shows an excess above one yield of the item with several makers standing (inserters and science packs with two or more), but the corpus has no 20 h game of a sampled policy.

**7-A2: the fluid floors apply only beside log-consistent evidence.**  `FLUID_FLOOR_UNMEASURED` (0.25) refused the genuine game whose machines passed acid on directly (policy `oilf_s3`, seed 7026: acid insert share 0.19 to 0.24) when the trace had no log-consistent evidence, and `master` exits 0 on it.  The rule of this pull request is now: **a trace without log-consistent evidence is audited with master's fluid rules and nothing more** (the balance of what machines made and consumed within the volume the game data gives their fluid boxes, and the machine-pair cap; no floor on `daemon_inserted` or `daemon_removed`, no pumpjack-only refusal, no `held_fluid` volume), and the output says so: `fluids: the fluids (...) are UNMEASURED in this trace (...)`.  With log-consistent evidence (a mod log whose chain is intact and which `audit_modlog` finds nothing in) the measured floors stay as they were (`FLUID_FLOOR` 0.98 beside `direct` of lua_version 5, `FLUID_FLOOR_UNMEASURED` for a fluid the mod could not measure or evidence of lua_version 4).  Every trace recorded before the pull request (snapshot version 2, no evidence) is in the first case, so its fluid verdict is `master`'s by construction.
- **7-A3 and the decision that closes most of it.**  A version 3 trace (the mod's evidence is in its snapshots, so the game was recorded with the mod's log on: `record_log` off records no evidence) whose log is MISSING is a finding (`audit_counters`: "the trace is of snapshot version 3 ... but the log of the game (X.modlog.jsonl) is missing"), and so is one whose log disagrees (`audit_modlog`, as before): deleting the log no longer reaches the fluid rules of master (the reviewer hid 90 to 99.9 % of each fluid that way with exit 0).  A header that says `record_log` false beside evidence in the snapshots is a finding too (`record_log` is not written into the header today: `play.py` always records the log, so version 3 content is the record that it was on; a hunk is proposed to the co-owner for writing it).  What stays open: a forger who ALSO strips the evidence and lowers the stamp to 2, which is a genuine version 2 trace to every rule (master accepts the same file; when the mod's log is beside it, `modlog_downgrade` refuses it).  Version 2 and older traces are untouched (master parity): fluids under master's rules, with the note.  `audit_trace.py` prints the note, `logi_eval` carries it in the group heading and per-game block (`... FLUIDS UNMEASURED`, `fluids: ...`, header `fluid_note`, part of the grouping key), and `logi_compare` refuses a comparison that mixes games with and without the note (floor problem "games with and without a fluid note are mixed").
- **The daemon period** (item 3).  The per-snapshot allowance is ONE craft because hand-craft products reach the production statistic when the logistics daemon runs (`macro.lua`, `period`, 30 ticks) and the fastest hand recipe takes 30 ticks, so at most one craft ends between two daemon runs.  `meta.daemon_period` is RESERVED: the recorder writes no such field today (a `play.py` hunk is proposed: `tr.meta["daemon_period"] = backend.info()["period"]`, beside `min_wells`), so a trace without it keeps one craft and any value other than 30 is a finding (a forged larger value would widen every allowance); there is no widening for a longer period until the recorder writes it and the rule is made for it.
- **What a forger hides with the log intact**, corrected: "about 2 to 3 %" is the share of each oil fluid hidden by the forger at the measured floors on **our scripted games** (`f3_oil`, `f5_oil`: 2.0 to 3.4 %, where no machine is joined); for a fluid that machines pass on directly (the reviewer's joined acid) it is up to about **10 %** (9.9 % in his game: the floor is 0.98 of what the measured `direct` leaves).  The standard deviation of that share between games is 0.010 to 0.027 over five batches of 24 (his measurement).
- **7-A7**: a string or a missing key in `meta.ground_ore` is refused in `audit_trace.py` (exit 2, "meta.ground_ore is not a table of finite numbers for iron-ore, copper-ore, coal and stone, start and end"), where it was a traceback; so is `ground_ore` that is not a table.
- **7-A9**: the three game test files (`test_modlog_game.py`, `test_job_log_game.py`, `test_direct_scan_real.py`) run on instance ids 22, 23 and 21 (the macro tests' range 20 to 23), not 30 (the micro scripts').
- **7-A8** (`play.py` always sets `record_log=True`): proposed, not applied (the file is co-owned): a `--no-record-log` switch, `ap.add_argument("--no-record-log", action="store_true", help="real backend: do not record the mod's evidence and chained log (the trace audits as master's: fluids unmeasured)")` and `record_log=not getattr(a, "no_record_log", False)` in the `RealConfig` of `make_backend`.

**The acceptance test, run on this PC** (`_builds/a5/m7`): every real-game trace of the corpus (162 files: this PC's `_builds`, the reviewers' folders; the main repository's and `factorio-rl-gpu`'s `runs/` hold checkpoints only, no trace) audited with `master` 0d8dd60 (a scratch worktree) and with this branch: **157 of 162 have the same exit code** (master: 141 findings, 15 refused, 5 pass, 1 unaudited).  The five that differ: three are games recorded with this pull request's mod (snapshot version 3: master REFUSES them, exit 2, "snapshot_version must be 1 to 2": unavoidable, no master trace is of version 3), and two (`pics_scripted_s1234_1h`, `_8h`: genuine job games with depot chests) go from 1 to 0, because master counts the job protocol's iron chests as "owned beyond start + produced" (`iron-chest 15/0`) and the pull request's rule grants them (a false positive of master that this pull request closed, not touched here).  Two fresh games of the sampled checkpoint recorded with `master`'s own code and mod (`m7m_pol3`, `m7m_pol5`): master exit 0, this branch exit 0 (with the note that the fluids are unmeasured), the head of the seventh review (`e6df86d`) exit 1 on both.

### 5.12 The eighth review (issue 50): fluid lost with a machine, log format 6; audit revision 2 stays

**8-A1: fluid inside a machine that biters destroy.**  With log-consistent evidence the fluid balance of a game (`path.produced - daemon_removed` against `path.consumed - daemon_inserted`) was held to the fluid the mod measured in the machines' boxes at the report (`held_fluid`).  A machine that biters destroy takes its fluid with it: it is neither consumed nor held, so a genuine game with enemies was refused (scripted seed 100, `--enemies --defence`, 9 000 decisions: "water: path.produced - daemon_removed = -0.001 but path.consumed - daemon_inserted = -1637.9 ... within the 1466.1 that their fluid boxes hold").  The same happens when a skill job removes, undoes or picks up a machine.  Fix, in the mod: `unregister` (the one way a machine leaves the registry: `lose_machine` for enemies, the job's REMOVE, `undo`, the drill pick-up) calls `skill.note_fluid_loss` while the entity is valid, which adds `get_fluid_contents()` of the machine to the cumulative `S.lost_fluid` (per fluid); a machine whose entity is already invalid is counted in `S.lost_blind` (per kind).  Evidence `lua_version` 6 carries both tables (7 adds `lost_items`, below), the log is format 7.  The audit adds `lost_fluid` of the fluid to what the boxes hold (`lost_allow`, in both the balance and the removal floor), bounded FROM THE TRACE ALONE, per kind (opus review of the slice, finding 1): the machines of a kind that can have left by a snapshot are `start + valid BUILD decisions up to it - the machines standing in it` (`kinds_left`), and each held at most the fluid boxes of its kind from the game data, so a forger who raises `lost_fluid` and re-chains the log gets at most that sum (seed 100: 247 100 for EACH fluid, 440 500 summed over all fluids with the per-fluid caps of 5.14, where the first cap, `entities lost x the largest box`, gave 1.61 million per fluid against 32 000 measured).  The REMOVE and failed-job terms of the first cap are gone: play.py makes no REMOVE decisions and a failed job is a furnace cell with no fluid.  A `lost_blind` kind allows one machine's boxes per machine (never more than the machines of the kind that left), a figure that falls from one snapshot to the next is a finding (`lost_fluid_falls`), and the tables are validated like the others.
**Evidence older than the lost fluid (finding 2).**  A biter game recorded with the mod of master (`fea751c`: evidence `lua_version` 5, no `lost_fluid`) was refused with the 8-A1 finding on both trees.  For evidence below `lua_version` 6 the audit uses the co-owner's audit-only rule: the measured `held_fluid` bounds the balance only up to the first snapshot at which the machine count of the mod's LOGGED evidence line (`machines`, a line of the hash-chained log) falls, and from it on, one more term: the boxes of the machines that can have left (`lost_allow`, section 5.14: this replaced master's volume of every machine that stood, `held_fluid_ok`, which was far too wide).  The first loss is not read from the snapshot field `losses` (confirmation review, finding 1): that field is not in the log, and a forger who wrote one early loss into it moved the whole game to master's volume and hid 2 to 5 % of every fluid (the reviewer's `v5fake` trace of `r8_oil3` gains nothing now; test `test_8a1_without_lost_fluid_in_the_evidence_the_held_fluid_stops_at_the_first_loss`).  A log whose evidence lines carry no `machines` is no witness, and the boxes of the machines that can have left are allowed from the start.  A loss in the same interval as a build (the count does not fall) keeps the measured bound: that can only refuse an honest game, never excuse a forged one.  The scripted seed 100 game recorded with `fea751c` exits 0 on this tree (it exits 1 on `fea751c`).  **Corrected by the tenth review (10-A1):** "no worse off than on master" was the rule of `0d8dd60`, not of the master these traces were recorded on (`e74ec1b`, which bounded every old-evidence game by `min(volume, held_fluid)` all game long); after the first logged fall the volume of every machine that ever stood (129 100 of each fluid on the reviewer's game against a measured 25 to 2 815) let a forger lower `daemon_removed` by 11 to 100 % per fluid.  Section 5.14.
**Inputs lost inside a machine (confirmation review, item 4).**  No rule caps `daemon_inserted` against `consumed` plus what machines hold (section 5.1: depot chests are filled ahead of use, so such a bound is impossible), so the ingredients and fuel of a furnace or assembler that biters destroy, which leave inserted above consumed, are not refused as items; `test_8a5_no_rule_caps_inserted_items_against_consumed_so_lost_inputs_need_no_evidence` puts 5 000 plates more into the ingredients with machines gone.  The fluid inputs are in the fluid balance, and `lost_fluid` (every box of the machine, inputs included) covers them.  The reviewer's sampled-policy biter games (1 494 and 1 250 losses) exit 0.
**Mutants K8 and K9 (confirmation review).**  `test_8a5_lost_items_never_fall_and_must_agree_with_the_mods_log` fails when the fall check of `lost_items` is removed (K8) and when `lost_items` is left out of the evidence block that is compared with the log (K9).
**The same failure for solids (finding 3, evidence 7).**  The ore inside a drill that biters destroy is neither held nor removed: the copper-ore removal floor failed at t=3058 s for the sampled-policy game `base_s1` seed 11 `--enemies` (498 losses), on master and on every earlier tree.  The mod notes, in `unregister`, the items of the machine's output slots or chest (what `held` counts while it stands) in `lost_items` (evidence `lua_version` 7, log format 7); the audit adds them to the output slots the floor allows (`lost_items_allow`), at most one stack of the item per machine of a kind that makes it that can have left (`kinds_left` again).  Evidence of `lua_version` 6 and older does not carry them: such a game is refused as before (master refuses it too, so there is no parity to keep); re-record it with the mod of this tree.
What the fix covers and what it does not: boiler, offshore pump, steam engine, chemical plant, refinery, assembling machines with fluid boxes and the drills' own fluid box are registered machines, and the live test `test_8a1_the_fluid_of_a_machine_that_dies_or_is_removed_is_counted_as_lost` (`die` and `remove` of a boiler, an offshore pump and a steam engine) shows the lost water and steam in the evidence.  Every fluid is counted (the table is per fluid; seed 100's evidence at the end: water 5 189, steam 18 805, crude oil 5 516, petroleum gas 1 380, light oil 610, sulfuric acid 315, heavy oil 105, lubricant 10).  A REMOVE does not give the fluid back to the stockpile (a fluid has no item): it is lost like the machine's.  Pipes, tanks and pumps are not registered machines: their fluid was never in `held_fluid`, so nothing is owed for them when they die.
Acceptance (instance 31, scripted seed 100 and seed 101, `--enemies --defence`, 9 000 decisions; one lock for each game): the game recorded with this tree (700 entities lost in seed 100) exits 0; the game recorded with master's code (`fea751c`) exits 1 on master and on this tree (seed 100: the refusal above; its evidence is `lua_version` 5, nothing to add); seed 101 (51 entities lost, none held fluid: `lost_fluid` empty) recorded with this tree exits 0, as its master recording does on both trees.  Master's own audit refuses both traces recorded with this tree with exit 2 (snapshot version 3 evidence of `lua_version` 6: master cannot read it, as for every version 3 trace).  Corpus: 179 game traces with a counters file (the reviewer's selection: `_builds`, every `factorio-rl*` worktree; 311 of the 316 exit-1 files of the first comparison were no games), exit codes of `fea751c` against this tree: 171 equal (exit 0: 103; exit 1: 17; exit 2: 21, old evidence formats both trees refuse; exit 4: 30, old traces without the final-report rule); 8 are version 6 or 7 evidence that master cannot read (exit 2 there): 7 exit 0 here, 1 exits 1 here (`g10_pol_b1_11`, a sampled-policy game recorded with the evidence of `lua_version` 6, 7.15 game hours: copper ore left with drills that biters destroyed and `lost_items` did not exist yet, so the removal floor of t=3058 s refuses it as it refused it on every tree that can read it; re-record it); fea751c-recorded biter games going 1 to 0: none in this corpus (they are the instance-31 games of the acceptance above, which have no counters file here); any other difference: none.

**8-A2.**  `fluid_hiding_note` said "the evidence is NOT log-consistent" for a trace whose evidence IS log-consistent and whose fluid is unmeasured (the mod listed it in `direct_unmeasured`).  It now says why: the mod listed the fluids as unmeasured (a pipe, a tank or a pump, or a machine without a recipe, in the way).

**8-A3.**  The ledger row of the seventh review said the allowance "widens with a recorded `meta.daemon_period`": it never does (any value but 30 is a finding, one craft stays the allowance); the row and the test (`test_item3_the_allowance_never_widens_and_a_recorded_daemon_period_other_than_30_is_a_finding`) say so now.  `HAND_CRAFT_MIN_TICKS` is gone: `hand_craft_min_ticks(spec)` is the time of the fastest recipe in `spec.hand` (the character's crafting categories, no fluid), 30 ticks, from the game data; `DAEMON_PERIOD_TICKS` = 30 is the mod's period.  The allowance of an item is the largest yield of a recipe the CHARACTER can craft (`hand_max_yield`): sulfur, plastic, concrete and the oil products are made by machines only, so a craft in flight of them is one unit, not 2 or 10.  This follows the reviewer's measurement over 2.6 million snapshots (the excess over the statistic is at most one hand craft's yield, never a machine's) and the 301 traces here keep their exit codes.

Acceptance of the review (instance 31, one lock per game, recorded with this tree): `base_s1` seed 11 `--enemies` (6 000 decisions, 498 entities lost; the reviewer's game, which `fea751c` and every earlier tree refuse) exits 0; `base_s2` seed 21 `--enemies` (969 entities lost, 11 102 water and 30 132 steam lost with machines) exits 0; scripted seed 100 `--enemies --defence` (9 000 decisions, 700 lost) exits 0.  Corpus (the first comparison of 301 files was meaningless, it counted every jsonl): 179 game traces with a counters file (the reviewer's selection: `_builds`, every `factorio-rl*` worktree; 311 of the 316 exit-1 files of the first comparison were no games), exit codes of `fea751c` against this tree: 171 equal (exit 0: 103; exit 1: 17; exit 2: 21, old evidence formats both trees refuse; exit 4: 30, old traces without the final-report rule); 8 are version 6 or 7 evidence that master cannot read (exit 2 there): 7 exit 0 here, 1 exits 1 here (`g10_pol_b1_11`, a sampled-policy game recorded with the evidence of `lua_version` 6, 7.15 game hours: copper ore left with drills that biters destroyed and `lost_items` did not exist yet, so the removal floor of t=3058 s refuses it as it refused it on every tree that can read it; re-record it); fea751c-recorded biter games going 1 to 0: none in this corpus (they are the instance-31 games of the acceptance above, which have no counters file here); any other difference: none.  The hand-yield allowance (`hand_max_yield`) is never exceeded by the excess of stock + standing + consumed over the statistic in 146 corpus traces (2 old traces do not load).
**`logi_eval` run mode on Windows.**  `play.py` moved the earlier game of its name aside with its sidecars, the `.log` that `logi_eval` holds open as play.py's stdout included, so the rename failed ("exit 1, 3 s wall").  `logi_eval` now sets `FRL_LOG_HELD` for the play.py it starts, and play.py then leaves the `.log` alone (`move_aside(..., skip=(".log",))`; `logi_eval` moves the old one aside itself, before it opens the new); a direct `play.py` run is unchanged.  `audit_trace.py` also passes `final=True` to `audit_modlog` for its evidence line, as the audit does.
**8-A4.**  `logi_eval` gives the job log to `evidence_log_consistent` as `audit_counters` gives it to `audit_modlog`, so the verdict line and the audit say the same.

**7-A8.**  `scripts/play.py --no-record-log` (two lines: the argument and `record_log=not no_record_log`).  The header says `record_log: false` only when the log is off, so the bytes of a default trace do not change; the `meta.daemon_period` hunk is NOT applied (it would add a key to every default trace).  A trace recorded with it is of snapshot version 2 (no evidence, master's rules, the unmeasured fluid note).

**7-A4 / 7-A5 (log format 6).**  The job hash `rh` covers the record's `executor` (`"e3"` for the real builder): an edited executor no longer matches.  `job_type` is stamped by the python side (every record of the mod is a build: `skills/jobs.py`), so for a log of format 6 a job record whose `job_type` is not `build` is refused, which stops a file edited to `rebuild` to dodge the BUILD-decision rule.  The mod ends a finished game's log with an `end` line that counts the lines before it (`macro_log_flush` with `final`, from `RealBackend` when the game closes): a log of format 6 with no end line is refused by the counters audit (a consistent prefix, or a log whose last lines were dropped), and an end line that is not last or miscounts is refused whenever the log is read.  A game in progress has none yet (`audit_modlog(..., final=False)`).  Logs of format 5 and older are unchanged.  7-A6 is not attempted.

### 5.13 The record hash is exact (log format 8); audit revision 2 stays

**The defect.**  The mod hashed a text in which every number is printed by the game's `string.format("%.14g")`, and python re-rendered the record with `"%.14g"` to compare.  The game's printing is not correctly rounded: over every `a / b` with a <= 240 and b <= 409 (96 797 non-whole doubles) its `%.14g` differs from python's on 164 values (1/179 prints `0.005586592178771` where the correct text is `0.0055865921787709`), through the JSON path of the record on 190 (0.2 %), and `table_to_json` does not round-trip 10 445 of them.  With about five non-whole numbers in a record, about 1 % of honest job records failed with "its content ... is not the record whose hash the mod logged": an honest job game was refused by chance (a seed 17 real-builder game: flow 0.29339853300733498, game `...34`, python `...33`).  Master and every branch before this one have it; the executor branch's `r12` (non-whole numbers kept at 12 digits) still differed on 34 of 96 797.

**The fix: log the text, compare the numbers (log format 8).**  The job line carries `rc`, the exact canonical text the mod built, and `rh`, the SHA-256 of that text.  Python (`job_text_problem`, `modlog_jobs_problems`) checks `sha256(rc) == rh`, splits `rc` into its 26 fields and compares them with the record: words (kind, status, fail_reason, executor, item and machine-status names) must be equal, every number must lie within `JOB_TEXT_TOL` = 1e-9 of the logged number (relative to max(1, |logged|)).  No float is re-rendered, so there is nothing to disagree about.  The alternative (scaled integers) would change the record format the mod writes and every reader of it; the text is added to a line of a log that has a line per job, about 300 bytes.  Why 1e-9: the record went through the game's JSON printer (15 digits or more) and the text has 14, so honest differences are below 1e-13; a forged value hides behind the tolerance only if it changes a number by less than 1e-9 of itself (a flow of 0.5 by 5e-10, a time of 5 000 s by 5e-6 s, any count by under 1e-9).  The forger properties are as before: each of the 30 fields that the text holds, altered in the record, is refused (`test_9_the_hash_covers_a_text_the_mod_logs_and_every_field_of_it_is_checked_against_the_record`); a text that is not the one `rh` hashes, a format 8 line without `rc`, and a log relabelled to format 7 or older that has `rc` on its job lines are refused (`modlog_format_problems`).  Rewriting the whole log (text, hash and chain) stays what it was: the log is unsigned (5.6).

**Older formats.**  Logs of formats 3 to 7 verify under their own rule (python re-renders `job_canon`) and have the chance refusal, at about 1 % of honest job records; formats up to 7 are not made exact.  A trace of such a log that was refused for that reason alone has to be played again with the mod of this tree.  The count on this PC (every `*.modlog.jsonl` with a `*.jobs.jsonl` beside it, the hash of each record against the job line): 23 job games with a log of format 3 or higher, 340 job records, 5 records fail the hash and nothing else (1.5 %), in 5 games (4 distinct games of the builder worktree, one a replaced copy): about one honest job game in six was refused by chance.

**Proof.**  `tests/test_canon_probe_real.py` (live): the probe op `macro_canon_probe` builds job records from a / b in the game (a = 1..12, b = 1..409, non-whole: about 4 500 doubles), returns the text, its hash and the record as the game's JSON printer writes it; result: 4 873 records, 0 text mismatches, 0 hash mismatches between the game's SHA-256 and `hashlib`, while the old re-rendering (`job_canon`) differs from the game's text on 77 of the same records (1.6 %).  A seed 17 real-builder game (`--real-builder --job-materials --logistics inserters`, 1 h, 572 decisions) recorded with this tree audits with exit 0, its job log "witnessed ... format 8" (the game is not the same game as the reviewer's: the builder's timing differs from run to run, so the failing flow 0.29339853300733498 was not met again; the probe is the proof).  The 179 corpus traces of 5.12 keep their exit codes on this tree (0 differ).
### 5.14 The tenth review (issues 40 and 50): the old-evidence allowance, the per-fluid cap, the job log; log format 9; audit revision 2 stays

**10-A1 (high, a regression against `e74ec1b`).**  For evidence older than `lua_version` 6 the audit used, from the first logged fall of the machine count on, the game data's volume of every machine that ever stood (`held_fluid_ok` returned False): 129 100 of each fluid on the reviewer's game (scripted, seed 300, 3 000 decisions, no biters, recorded with `e74ec1b`'s mod; the fall is a drill pick-up at t = 11 846 s) against a measured `held_fluid` of 25 to 2 815.  With only the counters file edited, `daemon_removed` could be lowered by 11 % (crude oil) to 100 % (heavy oil, lubricant, sulfuric acid) on that game; `e74ec1b` accepts 0 to 2 %.  Our earlier measurement covered the insertion side only (2 to 5 %).  The fix: the measured `held_fluid` bounds the balance and the removal floor for the whole game, as on `e74ec1b`; from the first logged fall on (`first_machine_fall`) the boxes of the machines that can have left are added (`lost_allow`: `kinds_left` x the boxes of the kinds that can hold the fluid), and `held_fluid_ok` is gone.  Reproduced first, on a game recorded here with `e74ec1b`'s mod (`_builds/a5/t10/e74/runs/play/t10_s300.jsonl`, 3 000 decisions, 5.47 h; the log's machine count falls at t = 11 846.5, 12 590 and 18 192): the forger lowers `daemon_removed` (and the moved scopes with it) of one fluid from the first fall on, by a share of its final total, and the largest share each tree accepts is found by bisection.  Result, share of the final total (removal / insertion): master `c63f29e` accepts crude oil 11.3 % / 0.6 %, water 4.5 % / 0.6 %, petroleum gas 33.4 % / 0.4 %, light oil 71.3 % / 0.4 %, heavy oil 100 % / 0.4 %, lubricant 100 % / 2.0 %, sulfuric acid 100 % / 1.0 %; `e74ec1b` accepts 0 to 0.6 % / 0 to 2.0 % (lubricant 0.6 %, sulfuric acid 0.4 % on the removal side, the rest 0); this tree accepts exactly the same figures for a forger who starts at the first fall (a forger who starts late in a game with many losses has the allowance that has built up by then: 5.16).  The head's largest forgeries (each fluid at the share `c63f29e` accepts, 4.5 % to 99 %) and a crude oil lowering of 40 000 (about 10 %) exit 0 on `c63f29e` and exit 1 on `e74ec1b` and here (the reviewer's 33.5 % of crude oil is his game's figure; ours is 11.3 %).  The honest seed 300 game exits 0 on all three trees; so does the honest evidence-5 biter game (scripted seed 100 recorded with `fea751c`: exit 0 here and on `c63f29e`, exit 1 on `e74ec1b`, which has the 8-A1 refusal).  What a forger can still gain on old evidence is what the machines that left could have held (one box of each, from the trace's own build counts) at the time he starts: the "at most 0.5 %" and "exactly the same figures" above hold for a forger from the first fall only, and with many losses the allowance built up by then is large (5.16, 11-A3).  It is NOT "the same as with evidence 6": there the gain needs a re-chained log (`lost_fluid` is in the hash-chained evidence).

**10-A3 (per fluid).**  The cap of the fluid that left with machines was one number every fluid could claim (247 000 for each of 8 fluids in issue 50's game against 31 930 lost in all).  `kind_fluids(spec)` gives the fluids a kind's boxes can hold (the fluids of its recipes in `kind_in` / `kind_out`, and the filters of its boxes: the water of a boiler, the steam of an engine, which the spec tables leave out; a drill or an assembler on a recipe without fluids holds none), and `fluid_cap` sums, for one fluid, the boxes of the machines that left of the kinds that can hold it; `lost_blind` counts the same way.  The sentence "for all fluids together" of 5.12 described the old cap.

**10-A2 (the end line, the job log).**  The `end` line counts the lines before it and is the log's last; it is not a signature.  The chain has no secret, so a forger who cuts a game (trace, counters, jobs and log alike) and appends one line with the right count and one SHA-256 gets a log that reads as complete: 7-A5 closes a careless cut, not a forged one, and a real defence needs a key the recorder's process does not hold (open, as the log's other limits in 5.6).  What is closed: the job-log check now refuses FEWER job records than the log has job lines (the fifth review allowed it as "a job that ended after the last collection"; no honest game of the 27 job games on this PC has fewer, and the final collection reads such a job).  The `end` rule is tested on the path `audit_trace.py` takes (`audit_counters` reads the log as a finished game's), `lost_blind` dropped or uncapped, the version gates of the three lost tables and the first-fall details have a test each that dies (mutants M1 to M11 in the ledger row).

**`undo` and `lost_items`.**  `undo` called `unregister` (which notes the items in the machine's output slots as lost with it) before `take_back` returned them to the stockpile by a counted move, so a slot that came back could be counted twice.  The parts are now emptied first, then unregistered, then taken back.  Checked in a game (`test_undo_returns_what_the_parts_held_counts_the_moves_and_the_record_is_true` asserts that `lost_items` holds none of the ore the chests gave back): it holds before and after the change, because a cell the job just built has nothing in the registered machine's output slots; the order is what makes it exact.

**10-A4 (log format 9).**  The real builder's own fields of a job record (`planned`, `actual`, `counts`, `steplog`, `builder_ticks`, `return_walk_ticks`, `walk_straight_tiles`, `stuck`, `steps_done`, `steps_planned`, `side_steps`, `adjust_steps`, `unstuck`, `unstuck_log`, `reactive`, `stuck_near`, `adjust_timeouts`) are known when the record is hashed (`skill.hooks.record` has put them in), so they are in the logged text from format 9: the last field of `rc` is the game's own JSON of those fields (`-` for a record without them), which python parses and compares with the record (words equal, numbers within `JOB_TEXT_TOL`, tables key for key, an empty list equal to an empty table).  Each of the 17 fields ALTERED is refused (`test_10a4_...`); a field added to a record whose log holds none, a number 1e-7 off and an infinity are refused by `test_11_a7_...`; a dropped field is not tested field by field.  Formats 8 and older do not cover them (`jobs_table.py` reports from them): said in the audit's job-log line for a log below 9.
### 5.15 The eleventh review (issue 40): the per-kind machine counts are checked against the log; evidence 8, log format 10; audit revision 2 stays

**Item 1 (the unwitnessed per-kind counts).**  (Corrected in 5.16: the per-kind counts of evidence 8 are logged, but a snapshot without a `machines` table escaped the sum rule; and the evidence-5 opening described below is now refused.)  `kinds_left` (the machines of each kind that can have left the game) reads the snapshot's `machines` per kind, which is the trace's own and not in the log.  The reviewer zeroed the kinds that hold fluid from the first logged fall on (counters-only otherwise, trace and log untouched) and the tenth review's rule let through 3.5 % to 10 % of the removal of heavy oil, light oil, lubricant and acid on the reviewer's recorded game g14_e74_500.  Two changes.  (a) For every snapshot whose evidence matches a log line, the sum of its per-kind counts must equal the registry's machine count the mod LOGGED on that line (`machines`, a line of the hash-chained log); a snapshot whose kinds add up to something else is a finding (`_kinds_sum_problem`, called from `audit_modlog`).  The reviewer's zeroed-kinds forger is refused on the tip of this branch (0 %, against 10 % on the tenth review's tip); the counters-only forger is as before and equal to `e74ec1b` on both games (g14_e74_500: 0 to 0.5 %, the biter game g14_e74_bit200: 0 to 3.5 % of the insertion of lubricant, the same figures on `e74ec1b`).  (b) New games witness the counts: evidence `lua_version` 8 (the mod's `macro_evidence`) carries `kinds`, the machines of each kind that stand, log format 10 (`MODLOG_MIN_FORMAT[8] = 10`); the audit requires the snapshot's per-kind counts to equal them and a log line of evidence 8 without `kinds` is a finding.

**What stays open for evidence 5.**  Superseded by 5.16: a game that lost machines and was recorded with a mod older than `lua_version` 6 is refused.  (The text that stood here, "we accept this opening" and "evidence 8 has neither problem", is withdrawn: evidence 8 did have the problem of 11-A2.)

**Item 2 (mutant N4).**  `kind_fluids` without the box filters passed every test: `test_11_2_kind_fluids_includes_the_filters_of_the_boxes` asserts that a boiler holds water and steam and a steam engine steam (the filters of their boxes: no recipe table says it) and that the offshore pump holds water (through `kind_out`: its box has no filter in the 2.1 data; an earlier sentence here said the filter).  The mutant dies on the boiler.  Eleventh review, 11-A1: a flamethrower turret (a box of 100, no filter, no recipe) holds the spec's turret fluids (`TURRET_FLUID_PRIORITY`: light, heavy and crude oil) in `kind_fluids`; without that the cap of the oil that left with two turrets was 0 and an honest defence game (`sim_defence_v7`, seed 400) was refused.  `lost_blind` reads the same table.

**Item 3 (`undo` order).**  The live test of the order (`undo` empties the parts before it unregisters) needs a job that FAILS while its machine is registered and holds output.  The scripted job of the test fixture (four placements, then output pushed into a furnace, then `A_DONE`) ends `connected`, not `failed`, so the failed-cell path is not reached; the test was removed and the order stays UNTESTED in a game.  What holds: `test_undo_returns_what_the_parts_held_counts_the_moves_and_the_record_is_true` (a failed cell without machines).  A test for the registered-machine case needs the job runner to fail a cell after a placement; not done.

### 5.16 The eleventh review, part 2 (issues 40 and 54): evidence 5 with losses is refused, the machines table is required, the drill's one item; audit revision 2 stays

**11-A3 (decision of the maintainers): evidence older than `lua_version` 6 in a game that lost machines is refused.**  The allowance for what leaves with machines that were destroyed is, for such evidence, the boxes of the machines that can have left, and it builds up with the game.  The reviewer's numbers, share of the final `daemon_removed` of a fluid that the tenth review's tip accepted on the evidence-5 recording of issue 50's game (700 losses): counters file alone from a late start 3.7 % (water) to 26.8 % (light oil); with the per-kind counts moved too up to 44.5 % (heavy oil); on a game of 5 728 losses 99.99 % of the water, petroleum gas and crude oil at the last report.  This is not "0.5 % without a trace edit" (5.14, 5.15 withdrawn).  A new game recorded with `e74ec1b`'s mod has a genuine log, so the opening is not limited to stored traces.  The rule (`audit_coverage`, `old_loss`): for every snapshot of evidence older than 6, the machines the mod's LOG counts (`machines` of the evidence line) are compared with those the decisions leave (start + valid BUILD decisions - valid REMOVE decisions up to the snapshot); fewer machines in the log than the decisions leave is a loss no decision explains, and the game is refused with a message that names the first snapshot and says what to do (record it again with the current mod, or `--allow-old-evidence-losses`).  The rule applies to a game with enemies, which since 5.17 means the spec is the defence spec (the fingerprint) or the header says `enemies`; for a game of the default spec it rests on the header's word.  A game without enemies loses machines to failed jobs (the undo mines them) and keeps its exit code on this check (the corpus showed 29 of 30 machines on a no-enemies oil game, `f5_oil`).  The header is the executor's word, and for the default spec the rule below is what limits it (for the defence spec the fingerprint settles it, 5.17): with `enemies` and `defence` both false (a forger's edit: the reviewer's `m8m_bit100` with the header flipped exited 0 and a counters-only forger hid 3.7 to 31.6 % of each fluid's removal, crude oil 50 127, water 78 784, heavy oil 55 000, light oil 93 066, lubricant 2 200, petroleum gas 74 424, sulfuric acid 5 845) the machines that left count, for evidence older than 6, only from the kinds that can leave a game without enemies: a mining drill picked up by `relocate_drill` (macro.lua: no ore left in reach and no free slot) and the machine of a job cell a failed job undoes (a crafter that holds no fluid: the cells are furnaces only, `macro_skill.lua` line 140; the code's eligible set, every crafter without fluid, is wider than the real one, but only the fluid allowance reads it and that is 0 either way).  The set is derived from the spec (`role == miner`, or `role == crafter` with no fluid in its recipes or boxes), not from names (`leaves_without_enemies` in `audit_coverage`).  None of these holds a fluid, so the fluid allowance of such a game is 0.  What that does NOT do (13-A1, corrected): a game that really lost fluid machines to enemies does not simply fail the balance.  A forger who lowers two counters together (`path.produced` and `daemon_removed`, or `daemon_inserted` and `daemon_removed`) keeps the balance and hides what the other rules allow an honest evidence-8 game, 1.3 to 2.4 % of a fluid's removal on the reviewer's measure, against 2.0 to 2.7 % for evidence 8; 5.17 says what the audit does now.  The items of pick-ups and undos need no allowance beyond the one in 11-A6 (the output slots stay counted through `mach_max`); the items of machines that were KILLED are not covered by that (13-A2): 5.17.  `test_11_a3_a_header_that_says_no_enemies_gains_nothing_on_old_evidence`.  `audit_trace.py --allow-old-evidence-losses` (off by default) audits such a game as before and prints the opening on a separate line before the `executor step` line (it is not part of the verdict line): upper bounds, per fluid and for the solids, of what can have left with the lost machines at the end of the game (5.17).  Evidence 6 and later measure the loss (`lost_fluid`, `lost_blind`, `lost_items`) and are not affected.

**11-A2 (high, a forgery that passed on every tree): a snapshot without `machines`.**  `have_machines` was true only if every snapshot had the table, and when it was not the fluid balance, the removal floor and the solids' slot rule were switched off for the whole game; the sum rule skipped the snapshot.  Deleting the table of one snapshot hid 90 % of the removal of every fluid, exit 0 (in process: 100 % of the heavy oil, acid and crude oil; solids 24.8 % of the plates).  A version 3 snapshot without the table is now a finding (the recorder writes it in every snapshot).  The statement that evidence 8 closes the per-kind opening held only for a trace the forger did not edit.

**11-A4: `_deep_close` and the infinity.**  The tolerance of a builder field was scaled by the record's own value, so `-Infinity` passed (every record's `builder_ticks`, `side_steps`, `adjust_steps`, `unstuck` and `actual.*` set to it: exit 0, "covered (format 9)").  It is scaled by the logged value now and a non-finite number is never close.  For finite numbers the two scalings agree except at the last bit (the reviewer found 3 pairs in 2 million, e.g. 4.794113549 against 4.794113554): the change matters only through the finiteness check.

**11-A6 / issue 54: the coal removal floor and the full drills.**  Found in a game, not guessed: a live probe (14 electric drills on coal, the stockpile, the game's production statistic and the mod's `held`, read in the same pause) showed `start + produced - consumed - stock - held` at 1 while the chests filled and at 16 once they were full (`held` = 14 x 50, the chests of the mod hold 50 items), flat from then on for 600 game seconds.  A drill whose output chest is full keeps the one item it has mined: the statistic counted it when it was mined, the chest has no room, and the API shows it nowhere (no inventory, no property).  The reviewer's game: 266 coal drills, chests of about 49 items each, 255 unaccounted: one item per drill.  The removal floor now allows one item per drill of a kind that makes the item (`drill_pending`: `mach_max` of the miner kinds, that is the MOST drills of the kind that stood in any snapshot, not the number standing then: a drill that was picked up or destroyed keeps its count, as in the output-slot rule beside it).  The constant is measured in the game: 14 electric drills held 14 extra items, 10 burner drills 10 extra (iron ore and stone), and the API shows the held item nowhere (only `bonus_mining_progress`, a fraction).  With mining productivity a drill can hold more (15 for 14 drills with productivity 1 and 2 cheated in): the spec's tech list has no mining productivity technology today, and a trace that names one is a finding (`prod_techs`), not audited by this rule.  Pumpjacks are not drills of this rule (`role == miner` only): their crude oil goes through `held_fluid`.  What it lets a forger hide: at most that many items of the removal in all (300 for 300 drills), a constant and not a share that grows with the game; `test_11_a6_...` refuses a gap of a thousand beside it.  Pinned in a game by `test_a_drill_with_a_full_chest_holds_one_item_outside_the_counted_slots`.

**11-A7: the weakened checks named by the review that now have a test:** the sum rule in the last snapshot only; the per-kind comparison in both directions; evidence 6 measured and not old; a log of format 9 read; a builder field added to a record whose log holds none; a number 1e-7 off and the infinities in the builder fields; a snapshot without the machines table; the evidence-5 refusal and its flag.

### 5.17 The thirteenth review (issue 40): the spec carries `defence`, the machine total bounds the allowance, solids under the flag, only fluid machines refuse

**13-A1 (medium): the header flip.**  Issue 50's evidence-5 trace with `meta.enemies` and `meta.defence` false and `path.produced` lowered as a running maximum by 0.003 to 0.63 % per fluid (or `daemon_inserted` lowered for the five fluids other than crude oil) exited 0 and hid 1.33 to 2.38 % of a fluid's removal (the reviewer's table, crude 1.33 to light 2.38).  Two changes.  (1) `defence` is the spec's: `enemies_hdr = spec.defence or meta.enemies`, so a game recorded with the defence spec is a game with enemies whatever its header says, and a header that contradicts the spec its fingerprint names is a finding (`header_spec_problems`: every constructor flag of the spec, the rows of `VARIANT_AXES` and the job settings, and `spec_flags`, compared with the spec's own attributes, nothing typed in).  (2) `enemies` is carried by no fingerprint, and the mod's log has no line that witnesses it for evidence older than 6 (the log of `m8m_bit100` holds `start`, `action` and `evidence` lines: `held`, `real`, `direct`, `machines` and the like; nothing shows enemy presence, deaths or the map's setting).  A new logged field is no honest answer either: the flag only matters for evidence older than 6, which no new recording has (evidence 6 and later measure the loss), so a witness added to the mod now would witness nothing the rule reads.  What holds, plainly: for a game of the DEFAULT spec (no turrets) recorded with a mod older than evidence 6, whose header says no enemies, nothing in the trace or the log contradicts it, and a forger who writes `enemies: false` gets the no-enemies rule of 5.16 (a fluid allowance of 0) and the 1.3 to 2.4 % that the balance's other terms leave.  For the defence spec the refusal cannot be avoided by the header.  It can be avoided without any header edit (reviewer's G3): moving, in each snapshot, the gone fluid machines onto drills and solid crafters with the total kept, then lowering produced, exits 0 on the head and hides crude oil 1.28, heavy oil 1.97, light oil 2.34, lubricant 2.34, petroleum gas 1.81, sulfuric acid 1.53 and water 1.78 % of a fluid's removal (13-A3 below: the gate reads the trace's own per-kind counts, which evidence below 8 does not witness).  The reviewer's measured result for the default spec with the header flipped (game rv13_old200, mod of `e74ec1b`, evidence 5, seed 200, `--enemies`, 4 787 decisions): exit 0 needs water insertion lowered by 2.9 %, petroleum gas insertion by 1.4 %, crude production by 1.1 %, coal and copper-ore removal raised by 2.2 % and 3.6 %; the hideable shares of removal are crude 0.91, heavy 3.19, light 2.47, petroleum gas 1.91 and water 2.03 %, against 2.00 to 2.50 % on the honest evidence-8 game `b2def`.  Steam hit the 8 % search cap on every game including honest evidence 8 (this predates the branch; open for the owner).  Open: nothing in an evidence-5 log ties the fingerprint to the game, so a defence game in which no turret was researched or built could be relabelled default.

**13-A2 (low): solids of destroyed drills.**  An honest evidence-5 game with enemies whose drills die was refused on solids, also with the flag (`lost_items_allow` gave 0 below evidence 7; seed 200, copper ore at t = 12 432 s: produced 92 005, removed 74 138, floor 75 895, after 60 copper drills died).  Under `--allow-old-evidence-losses`, in a game with enemies, `lost_items_allow` now allows one stack per machine of a kind that makes the item that left, no more machines than the log's total says (`unexplained`: the machines the decisions leave minus the machines the log counts, at most the machines that left with no decision), and the note prints it per item.  What a forger gains from it: only under the flag, and only the TOTAL over all items is bounded, by the machines the log counts as gone times one stack: the per-kind split is unwitnessed, so all of the log's unexplained machines (d = 610 on rv13_old200) can be put on the makers of ONE item (iron plate 61 000 against the honest 12 500); without the flag nothing is allowed and the game fails on solids as on master.

**13-A3 (low): over-refusal.**  A game whose only machine-count falls are drills picked up by `relocate_drill` (or furnaces a failed job undid) was refused for fluid that those machines do not hold.  The refusal now needs a snapshot at which the log's total falls below what the decisions leave AND the trace's own per-kind counts show a machine of a kind that holds a fluid gone (`kind_fluids`).  A forger who moves the counts onto kinds that hold no fluid avoids the refusal and gets a fluid allowance of 0 from it.  The gate no longer opens on `meta.defence`: see 13-A1.

**13-A4 (low): the printed allowance.**  It followed the trace's per-kind counts, which evidence below 8 does not witness (the counts moved: crude 77 400, heavy 79 800, light 124 200, water 103 600 against an honest 59 300 for heavy oil).  The allowance (and the printed number) is now also bounded by the log's machine total: no more machines left than `unexplained` says, each with the largest box that holds the fluid.  The note says UPPER BOUNDS.  The bound does not bind on the reviewer's game `m8m_bit100`: the unexplained total is d = 719 machines times the largest box, 2 300, which is 1.65 million per fluid; a counts-moved forger prints crude 77 400, heavy 75 400, light 124 200 and water 103 600 on the head with the flag.  It matters under the opt-in flag only.

**13-A5 (low): tests.**  Added: the machines-table check on later snapshots than the first three, an invalid REMOVE that explains no machine, the format gate of `audit_modlog` (V3: the format-9 test now goes through it, format 11 is refused), the header flags, the machine-total bound, the solids under the flag, and the drill-only fall.  The mutants S9, L3, F5, F6, J4, J8, J10 to J14 and E2 are named in the reviewer's list, but their definitions are not in `review11.md` (it holds no mutant table); they are not reproduced here: the definitions were searched for in every review file and public comment and not found, and are to be asked of the owner.

**13-A6 (low): comments.**  The comments of `audit_coverage` (the first-fall rule, the enemies line) and the docstring of `audit_trace.py` say what the code does now; the flag's output is a separate line, not the verdict.

**11-A1, the turret cap (pull request 53).**  A turret kind with a fluid box holds up to three fluids (`TURRET_FLUID_PRIORITY`) and the cap per lost turret is 100 per fluid, up to 200 more than one fluid's box.  For evidence 6 and later the cap only limits numbers the mod measured (`lost_fluid`, `lost_blind`, in the hash-chained log), so the slack cannot be used by a trace edit; for the turrets whose fluid the mod could not read (`lost_blind`, per kind, not per fluid) the allowance of each fluid a turret can hold is that turret's box, up to three times what it really held.  The log does not say which fluid a turret held, so the cap is not tightened; it is documented here.

## 6. The minimum `virtual_scope` per variant

A game must declare at least these classes virtual (`factorio_rl.trace.min_virtual_scope`; the audit fails a trace whose counters
declare fewer), because the stage design leaves them abstract whatever the executor does.  The function lives in `trace.py` only
because `spec.py` is not slice G's: **it belongs beside the spec's variant constants; moving it is a follow-up for slice F's
files.**  Declaring more is always allowed.  `research_switch` changes nothing.

| variant | must be virtual |
|---|---|
| default, no defence (20) | flow: all except `ammunition`, `repairs`, `depot_hauling` (8); `flat_build_time`, `free_clearing`, `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`, `hand_craft_from_stockpile`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `stockpile_hub`, `character_only_courier` |
| default + defence (24) | the above, plus `ammunition`, `repairs`, `battery_planner`, `pole_healing` |
| `logistics="inserters"` (16) | flow: `depot_hauling`, `fuel`, `boiler_water`, `steam`, `lab_packs`, `silo_parts`; `free_clearing`, `hand_mining_bookkeeping`, `character_indestructible`, `hand_craft_from_stockpile`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `port_selection`, `stockpile_hub`, `character_only_courier` |
| `inserters` + defence (20) | the above, plus `ammunition`, `repairs`, `battery_planner`, `pole_healing` |

**`depot_hauling` is not in the default minimum** (the ruling after the executor review): a default game has no depot, its count is 0, and
requiring it made the executor declare it, which blinded the scope rule to an ingredient feed mislabelled as `depot_hauling`.  It stays in
the `inserters` minimum.  Checked the same way, entry by entry: nothing else in a minimum has a count that can only ever be zero.  Within
the flow scopes, `ammunition` and `repairs` (with defence) and `silo_parts` can be zero in one game but not by construction; the
abstractions have no counter at all (they are declared, not counted), so "zero" does not apply to them.  What the minimum cannot do alone: a
class declared virtual is not audited for its own moves, so the audit also has **`cannot_occur(spec)`**: classes a variant cannot have are
audited as real whatever the game declares (a declaration alone is not an error; any move in such a scope fails).  The sets: default
variant `depot_hauling`, `port_selection`, `oracle_skill_stub`; any variant without `defence` also `ammunition`, `repairs`,
`battery_planner`, `pole_healing`; the inserters variant (with defence) has none.  Only the flow scopes can show a count (the others are
flags), so in effect the rule closes `depot_hauling` in a default game and `ammunition` and `repairs` without defence.  Checked against
`docs/LEARNED_LOGISTICS.md` section 2 and the executor's `derive_virtual` (each class has its own condition: a depot, a depot service, a job
kind, a turret): no class is wrong for a variant.  A class that cannot occur is also not in the variant's minimum, which is consistent.

Sources (`docs/LEARNED_LOGISTICS.md`): see the docstring of `min_virtual_scope` for the row-by-row list (sections 2.2 stage columns,
2.5 table rows 2 to 5, 3.7, 5.1).  Summary: the default's flow scopes are the daemon's by section 1.1; its abstractions are the
3.7 rows; with defence rows 2 (ammunition), 3 (repairs), 4 (battery planner), 5 (pole healing) of the 2.5 table.  For `inserters`,
stage 1 removes `ingredients`, `products`, `drill_output`, `flat_build_time`, `free_drill_moves`, `inventory_bonus`, so they are not
required; `oracle_skill_stub` is not required either (a game using the stub should declare it, which the audit cannot know).
Lab and silo feeding have no row of their own and are mapped only through the stage 2 "everything between machines" cell.

**Rows that could not be mapped to a class:** the oracles (BFS router, furnace column: baselines, not abstractions of a game), the
window re-centring rule (a camera rule), the minimum bill-of-materials mask (grants nothing), the two arena rows (free power and
free fuel: arenas only).

### 6.1 The minimum per executor step (wave 2)

`min_virtual_scope(spec, step=None, *, caps_off=False, no_repairs=False, skill_checkpoint=None)`: with no step the rule above, keyed on the spec alone, so **every existing trace audits
exactly as before**.  A game's step is the explicit field `executor_step` (`R0` to `R6`, docs/SCRIPTED_EXECUTOR.md section 7.2) of its `X.logi.json` (which wins) or
of the trace's `meta`; `audit_trace.py`, `logi_eval.py` and `audit_counters(spec, tr, counters, step)` pass it on.  The default when the field is absent is *no step*,
not R0.  The table is that of section 7.2 (the classes the step still leaves to the daemon or the script), as implemented; a game that declares more passes, fewer
fails (`defence` stands for "with enemies"):

| step | must be virtual without `defence` | `defence` adds |
|---|---|---|
| none, `R0`, `R1` | the table above (default spec: R0 or none; `logistics`: R1 or none) | as above |
| `R2` (13) | `depot_hauling`, `fuel`, `boiler_water`, `steam`, `lab_packs`, `silo_parts`, `hand_mining_bookkeeping`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `port_selection`, `stockpile_hub`, `character_only_courier` (R1 without `free_clearing`, `hand_craft_from_stockpile`, `character_indestructible`) | `ammunition`, `repairs`, `battery_planner`, `pole_healing` |
| `R3` (13) | `fuel`, `boiler_water`, `steam`, `ingredients`, `products`, `drill_output`, `flat_build_time`, `hand_mining_bookkeeping`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `port_selection`, `character_only_courier` | the same four |
| `R4` (5) | `hand_mining_bookkeeping`, `stock_caps` (not with `caps_off`), `planner_site_choice`, `port_selection`, `character_only_courier` | `repairs`, `battery_planner` |
| `R5` (4) | `stock_caps` (not with `caps_off`), `planner_site_choice`, `port_selection`, `character_only_courier` | `battery_planner`, `repairs` (not with `no_repairs`) |
| `R6` (3) | `planner_site_choice`, `port_selection`, `stock_caps` (not with `caps_off`) | `battery_planner` |

Points the table decides: `oracle_skill_stub` is added to the minimum of R1 to R6 when the run's settings say `skill_checkpoint` is `"none"` (the game then uses the stub; the audit knows it from the settings) and is in no minimum otherwise; the classes of
section 7.2's R1 row that hold only "for every kind not built by a job" (`ingredients`, `products`, `drill_output`, `flat_build_time`, `free_drill_moves`,
`inventory_bonus`) are not required at R1 or R2, as today, and R3 requires four of them (the fluid kinds stay flat jobs there); `character_only_courier` holds
through R5 and is dropped at R6, while R6 keeps `stock_caps` unless the spec's caps are off.  `caps_off` is read from the spec (`spec.caps_off`); `min_virtual_scope(..., caps_off=True)` raises `ValueError` while the spec
has no caps-off setting that is on, so an operator flag cannot relax the audit.  `no_repairs` is an operator label (a keyword and a settings key) until the executor writes it.
A step that does not fit the spec (`R1` or later with the default MDP, `R0` with a logistics variant, a name outside `R0` to `R6`) is an error: `audit_trace.py`
refuses the trace (exit 2) rather than guess.  `cannot_occur` is unchanged.

## 7. Stage 0 row

The present virtual-logistics game measured with the new metrics.  **A small sample, not the fixed set of eight maps: 4 games, 2
seeds (100 and 200), 1 game per cell, point results.**  `--policy scripted`, caps 20 game hours and 9 000 decisions (neither bound:
all four games ended by launch), the real game on Windows, game code of base commit `8634bec` (this slice changes neither the
executor nor `play.py`).  The slice commit is the head of `wave1-slice-G`.

```
python scripts/logi_eval.py --policy scripted --seeds 100 200 --enemies both --max-hours 20 --max-steps 9000 --tag stage0
python scripts/logi_eval.py --dry runs/play/<the four traces>.jsonl      # the table again, from the traces
```

Abstraction header, all four rows: **stage 0, default executor: all item and fluid movement is the daemon's (`virtual_scope` assumed
all 27 classes: no counters exist), BUILD takes a flat 120 ticks, the character is the indestructible stockpile.  A launch here is
not an unassisted win.**  Enemies on = `RealConfig(enemies=True)` with `MacroSpec(defence=True)`.

| game | launch | game h | machines at end | evolution | alive at end | wall clock |
|---|---|---|---|---|---|---|
| seed 100, enemies on | yes | 15.99 | 532 | 0.46 | yes | 567 s |
| seed 200, enemies on | yes | 6.76 | 804 | 0.41 | yes | 413 s |
| seed 100, enemies off | yes | 10.22 | 390 | 0.13 | yes | 148 s |
| seed 200, enemies off | yes | 14.08 | 623 | 0.17 | yes | 207 s |

Efficiency figures (section 3), after the lab research-speed bonus entered the reference.  `factory_eta` is the joint reference; `mix_eta`
is the old independent-maximum figure (unchanged: it does not use the labs).  Windows: research windows scored (labs binding; research idle,
skipped; ideal 0, dropped).

| game | `factory_eta` research, 10 min (windows; lab-bound; skipped; dropped) | research, 1 h | rocket parts, 10 min | rocket parts, 1 h | `mix_eta` (1 h) |
|---|---|---|---|---|---|
| seed 100, enemies on | 0.985 (41; 1; 13; 1) | 1.034 | 0.454 (40 windows) | 0.550 | 0.635 |
| seed 200, enemies on | 0.871 (28; 2; 2; 1) | 0.937 | 0.576 (9) | not reached | 0.533 |
| seed 100, enemies off | 0.936 (37; 0; 5; 0) | 0.867 | 0.780 (19) | 0.799 | 0.701 |
| seed 200, enemies off | 0.927 (63; 0; 16; 0) | 0.915 | 0.895 (5) | 0.820 | 0.571 |

*Re-run, 2026-12-02* (`--dry` on the four traces, after `free_supply` was changed to plan each hand craft on the stock the trace carries and the
intermediates of hand crafts were counted): every figure of the table above is reproduced to the digits printed (windows, lab-bound,
skipped and dropped counts included).  The stock-free count of the first version of that change had moved some by up to 0.001.

Before the bonus the research figures were 1.047 / 0.957 / 0.988 / 0.959 (10 min) and 1.062 / 1.017 / 0.888 / 0.928 (1 h), in the same
order, with the labs binding in 5 to 11 windows per game.  With the bonus the labs bind in 0 to 2 windows per game, the few windows
still lab-bound read 0.79 to 0.98 (they read 1.13 to 1.46 before), and **no game-level figure is above 1.05** (the largest is 1.034).  The
hand-craft correction (products net of ingredients) is in the same change; I did not separate the two effects.

**Single windows above 1.05 remain**: 6 of 37, 9 of 63, 10 of 41 and 3 of 28 ten-minute research windows (largest 1.32, 1.24, 1.33 and
1.12), and some windows well below 1 (under 0.5: 4, 3, 0 and 5).  They are flagged, not capped.  I did not diagnose them window by window;
the likely sources are the ones the model leaves out (clearing yields, items the statistics count that no machine made) and window timing
(research progress is read at window edges, mid-craft), which cancel over many windows and over a game, as the 1-hour and game-level figures show.

Reading it: the research phase is at 0.87 to 1.03 of the reference, so at stage 0 the daemon's stock caps and service periods hold research back
little; the rocket-part phase is lower (0.45 to 0.90): the silo is fed by the daemon and its parts are made slower than its cycles allow.  The
`mix_eta` values (0.53 to 0.70) mostly measure the strategist's over-built machine mix, and its per-pack values are noise (seed 200 off:
production 2.62; seed 100 off: utility 1.0).  All four traces audit with exit 0 (`AUDIT NOT APPLICABLE`: the default variant has no counters);
survival is "alive at the end" in all four.  Differences of under 0.1 between rows mean nothing (section 2).

**Real by construction versus measured.**  The virtual share is 1 for every class by construction of the default MDP; it is printed "not
measured" (not 1.0) because the counters of section 5.1 do not exist yet.  **Measured:** `factory_eta`, `mix_eta`, milestones, science
per hour, survival, machines lost, evolution, working share.  **Not measured:** virtual and real share, idle by cause, footprint,
skill reliability, rebuilt entities.

**Against `DESIGN.md` 7.2 and 9.**  Enemies off, seed 100: launch at 9.9 h there, 10.2 to 10.5 h here (two games, below).  Enemies off, seed
200: no launch within 14 h with 95 rocket parts there; here 91 parts at 14 h and a launch at 14.08 h.  Enemies on, seed 200: 5.28 h and
3 976 decisions there, 6.76 h and 4 750 decisions here: a different game, since the executor has changed since DESIGN section 9.

**Real games are NOT repeatable from a seed on this machine.**  The reviewer (Opus) reran seed 100 with enemies off, same command and
commit.  Both games launched and they differ: launch at 10.49 h against 10.22 h, 2 220 decisions against 2 258, 376 machines against 390,
`rocket-silo` researched at 7.25 h against 6.91 h, overall `mix_eta` 0.69 against 0.70, per-pack utility 0.75 against 1.00 and production
0.91 against 0.75.  The traces first differ at step 65 (t = 301 s) in `produced`.  This is the ledger's wall-clock start-tick follow-up:
the same map and decisions give another game, **with or without enemies**.  `DESIGN.md` section 9's "deterministic with enemies too"
does **not** hold here.  Consequently each row is one draw from a distribution nobody has sampled; **per-pack eta from a single game
is noise**; differences between rows, and between these rows and `DESIGN.md`, are not significant.

## 8. Follow-ups outside this slice's files

* `scripts/eval_real.py` line 53 hardcodes `.venv/bin/python`, which does not exist on Windows or in a worktree, so it cannot run
  there.  The fix (slice F's file, not edited here) is `py = sys.executable`.  `logi_eval.py` calls `play.py` with `sys.executable`.
* `min_virtual_scope` and the class lists move beside the spec's variant constants in `spec.py`.
* The wall-clock start tick (ledger follow-up) decides whether a row of this table can be reproduced; until fixed every row is one draw.
* Relax `lab_packs` and `silo_parts` in the stage 1 minimum `virtual_scope` once the executor makes lab and silo feeding real (they are
  required virtual today because stage 2 is where the design removes them).
* `kill_tree` also looks for a leftover server of this run (section 5.1: not after a clean exit; parent = this run's play.py, the Factorio binary, this checkout's write-data path and the game's start in the match; never the ports; what cannot be proven is left running).  On POSIX the proof is the lock of the instance directory, not the parent (section 5.1, issue 26; run on Linux against a real headless server).
* **The mod should report the contents of the machines' output slots**, measured and summed over the machine records, in the counters: the removal rule's `held` term (section 5.1, rule (2)) is a bound (stack size x
  machines that make the item), and a measured figure would replace it, which is what remains of the removal residual of short games.  Specified here, not implemented.
* **A mod bug to fix**: in the steam loop `remove_fluid` takes `r.amount` while `insert_fluid` may insert less, and the difference is counted as removed but never inserted.  Reported, not fixed (the mod's Lua is not this slice's file).
* **The mod should report real fluid moves** (what pipes carry into and out of machines) in the counters, and a `consumed` per entity kind: the fluid shares of section 5.1 (0.45 and 0.60) are
  loose only because no counter sees the pipes.  Specified here, not implemented (the mod's Lua is not this slice's file).
* The executor slice's game test on a known layout is the only defence against mislabelled scopes (an ingredient feed counted as
  `depot_hauling` passes the audit).
* The audit's tolerances (section 5.1) are loose by design; tighten them when real counters exist.
* **`scripts/play.py` (slice F's file) should write the run's settings into the trace's `meta`**: `"enemies": a.enemies`, `"defence"`,
  `"logistics"`, next to the `policy`, `seed` and `max_hours` it writes at line 168.  Until it does, a trace played outside `logi_eval` run
  mode (which writes `X.logi.json`) has `enemies` = `unknown`.
* **The executor** should write the `refused` key on every BUILD step (section 5.4), and emit `real_moves` once inserter or belt counts exist;
  until then "builds refused" and the real share print "not measured".
* A buffer-capacity bound on `daemon_inserted`: `daemon_inserted - consumed` is bounded by what machines and depot chests can hold (needs
  the number of buffers and their capacity per item in the counters or the spec).
* Whether `ore_moved` (ore relocated under burner drills) deserves an abstraction of its own instead of `free_drill_moves`.
* Move `min_virtual_scope` and `cannot_occur` beside the spec's variant constants (slice F's files).
* **No change to `spec.py` is needed** for fluids (the format validates against the game data).  If the project wants steam in the spec's
  item vocabulary anyway, it is a spec change that moves every fingerprint (`docs/MACRO_SPEC.md` section 10).

﻿## 9. The replacement test (`scripts/logi_compare.py`)

The rule of `docs/LEARNED_LOGISTICS.md` section 3.7.1 (rules 2, 3, 4, 5 and 7) as a tool, run on **two sets of games** of the same maps and seeds, the same fixed strategist,
enemies on, whose executors differ in one row of the piece table.  Nothing here starts a game.  `python scripts/logi_compare.py --piece trips --script
<traces> --learned <traces>`; every number of the rule is a parameter of `Rule` and a flag (`--min-jobs 800 --min-maps 8 --min-games 2 --margin 0.05 --wilson-margin 0.02
--cost-margin 0.20 --eta-floor 0.1 --spent-tol 1.05 --failed-tol 0.02 --job-eta-floor 0.05 --spread-k 1 --conf 0.95 --boots 2000 --seed 0 --enemies on`); all are **[designed]**
guesses.  Exit status 0 win, 1 no win, 3 no verdict, 2 a trace refused.

**What a gap in virtual share is worth here.**  The virtual share of each game is read from audited counters that can still under-report (section 5.1, "What the checks cannot see, measured"):
the forged-to-the-limit share is 0.17 to 0.25 below the honest one on full or 8 h version 2 games and 0.25 to 0.35 below on 1 h games.  A learned-minus-script gap in virtual share below about 0.25 (full or 8 h games) or
about 0.4 (1 h games) is not evidence that the learned executor moved less through the daemon; sets that differ in `snapshot_version`, or contain a version 1 game, get no verdict.

**What it computes.**  *Reliability* (rule 2): the share of jobs `connected` with `job_eta` > 0.8 over each executor's pooled jobs (housekeeping jobs not counted), with
the Wilson interval of each, and the learned-minus-script difference with a percentile interval from a **two-stage bootstrap**: the maps are drawn with replacement (the same
draw for both executors, so the pairing by map stays), then, inside each drawn map, the games of each executor.  **Non-inferiority [designed, PM ruling]** is: the lower bound of
that difference above `-margin` (0.05).  The earlier form (the learned Wilson lower bound at or above the script's point estimate minus 0.02) is printed as a secondary figure and
decides nothing.  *Cost* (rule 3): per (map, job kind) the median `ticks` of each executor, paired by map; the statistic is the mean over the pairs of (learned median minus
script median), its interval from the same bootstrap.  **A (map, kind) cell the script has and the learned set lacks, or has fewer than `min_jobs_per_cell` jobs in, is a failure**
(a piece that never logs the hard kind is not compared on it); a cell only the learned set has is left out and counted.  Housekeeping is `haul` (restocking a depot is one),
`refuel` and `rebuild`.

*Guards* (rules 3, 4 and 7), each measured, or the win is blocked (non-inferiority cannot be claimed on what was not measured).  Against the script's per-game values the learned mean
may be worse by at most `spread_k` standard deviations of the script's per-game values: the builder busy share (all job ticks over game ticks), housekeeping ticks per game,
idle by cause, entities per pack, hours to each milestone (the learned games must also reach it at least as often) and survival hours (spread on the low side).  Pooled:
`items_spent` per job at most 1.05 times the script's; the share of failed jobs and the share of refused builds at most 0.02 above the script's (**[designed]**; a strict 'not
higher' blocked a clearly better piece on Poisson noise alone); the mean `job_eta` of connected jobs not lower by more than 0.05.  Also `factory_eta` (10 minute and 1 hour windows)
not below the script's by more than 0.1, the virtual share not higher, every game `AUDITED`.  The reviewer's two counter-examples are tests: a learned piece that logs only the
easy kind (set A) and one with job_eta 0.81 against 0.93 and factory_eta 0.09 lower (set B) are `NO WIN`.
**How it decides.**  `NO VERDICT` first, whatever the numbers say, when the games do not meet the rule's floor: fewer than 200 jobs for an executor, fewer than 8 maps in common,
fewer than 2 games per map, enemies not on, a strategist not fixed and recorded, a piece table not recorded or not shared within a set, the executors differing in more than the one
piece, or **the two sets not sharing the spec fingerprint, its `spec_flags` (the job settings of `docs/MACRO_SPEC.md` section 10, from the trace header), `executor_step`, `caps_off` and `no_repairs`** (`load_for_compare` carries them from each game's header).  The figures are
still printed, labelled as resting on too little.  Otherwise **`WIN`** needs: non-inferior reliability; the upper bound of the paired ticks difference below 20 % of the script's median;
every guard ok and measured; and superiority on at least one primary measure (the reliability difference lower bound above 0, or the ticks difference upper bound below 0).
**Rule 5** (`site_choice`, `long_connect`) has no job-level reliability that stands alone: they are judged without it and without the cost test, by the guards plus superiority in
entities per pack (more than one spread lower than the script's; **[designed]** reading of "entities per pack").  `NO WIN` otherwise; a piece non-inferior everywhere and superior
nowhere is "a candidate" and replaces nothing.

**Which rule items are checked.**  Checked: rule 2 (counts, non-inferiority, bootstrap), rule 3 (paired cost with the missing-cell failure), rule 4's guards above, rule 5 (as
described), rule 7's `items_spent` and failed-job tolerances.  **Unchecked: rule 1, the arena entry gate**, which needs the checkpoint record (nothing writes it yet).  Until the executor
writes the step into the counters line, a logistics game with counters but no step is shown as "step not recorded, audited under the R1 rule"; **it becomes a failure once the
executor writes the step there.**

**Worked example** (synthetic job logs, `tests/test_logi_compare.py`, seed 0, 2000 replicates): 8 maps x 2 games per executor, 15 jobs per game, enemies on, the `trips` piece
`scripted` against `learned:ab12cd`.  Script 0.808 (Wilson 0.754 to 0.853), learned 0.971 (Wilson 0.941 to 0.986); difference +0.162, 95 % interval +0.117 to +0.213; non-inferior
yes; paired ticks difference -457.2 over 16 pairs, script median 2747.0, interval -488.0 to -425.2, limit 549.4; every guard ok; **VERDICT: WIN**.  With `items_spent` 9 against 4:
**NO WIN, guard 'items_spent per job' fails**; with 4 maps: **NO VERDICT**.  These are synthetic, made-up inputs, not measurements.

**What it rests on.**  Every printed result names the games, maps and jobs of each set; a win is a statement about those games under that executor and strategist, with real games
not repeatable from a seed (section 7).  The bootstrap draws are seeded, so a rerun gives the same interval.  The `logi-job/3` emitter (`skills/jobs.py`), `executor_step`, `pieces` and `caps_off` in `spec.py` exist now; `skill_checkpoint` is read from the run settings but `play.py` does not write it yet; per-game figures from a real log wait for real games.