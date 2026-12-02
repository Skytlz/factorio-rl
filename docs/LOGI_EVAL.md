# LOGI-EVAL: the fixed evaluation, its metrics and the records the executor must emit

Slice G of wave 1 of `docs/LEARNED_LOGISTICS.md` (sections 7 and 8).  Code: `scripts/logi_eval.py` (the evaluation and the
table), `factorio_rl/flow.py` (the flow reference, shared with the executor's `flow_eta`), `factorio_rl/trace.py` (traces, spec
lookup, record parsers, the minimum `virtual_scope`), `scripts/audit_trace.py` (the audit).  Tests: `tests/test_logi_eval.py`,
`tests/test_trace.py`.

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
lock.  Run mode takes it **per game**, not for the whole set, so other agents can interleave: it creates the file exclusively
(`os.O_EXCL`), waits and retries every 30 s while someone else holds it, and **refreshes the file's modification time every
5 minutes while the game runs** (a thread; released in a `finally`).  Convention for every holder: a lock whose modification
time is older than 45 minutes is stale and may be taken.  A game is killed after `--wall-limit-min` minutes (default 40, below
the staleness limit).  A holder that cannot refresh the lock (a shell running the game suite, say) must keep each locked command
under 45 minutes.

Run mode starts `scripts/play.py --backend real` for each cell, writes `X.logi.json` (settings: commit, command, enemies, caps,
wall time) and `X.audit.txt` (the output of `audit_trace.py`) next to each trace `X.jsonl`, then prints the table and writes
`runs/logi_eval_<tag>.json`.  `--logistics inserters` plays the variant; `--max-steps 20000` selects the other decision cap.
Exit status: 0; 2 when any trace was refused (an unknown fingerprint, a malformed trace or sidecar), which the table lists.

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

* **Returns of different variants are not comparable** (`docs/MACRO_SPEC.md` section 10); the table notes it.
* The `virtual_scope` of a game is the list the executor reports (section 5.1).  Until slice E reports one, the header says
  `assumed: every class` (all 27 classes of `VIRTUAL_SCOPE_ALL`), true by `docs/MACRO_SPEC.md` section 10.
* `enemies` comes from the settings file of a run (`X.logi.json`); a trace without one reads `inferred` or `unknown`; a
  simulator trace reads `simulator`.
* A value above 1.05 of any eta is printed with `^` and "above ideal: supply outside the machine model" and is **never capped**.

## 3. The metrics: where each number comes from

Windows: **10 game minutes** (`docs/LEARNED_LOGISTICS.md` sections 3.8 and 7.1 ask for 10-minute windows) as the primary view
and **1 hour** as the second; `mix_eta`, science per hour and the hourly lists use 1 hour.

| metric | definition used here | source | today |
|---|---|---|---|
| virtual share of item movement, per item | per item: of what was consumed, the share the daemon inserted into any entity on the item's path; of what was produced, the share the daemon removed; pooled `(inserted + removed) / (consumed + produced)`, capped at 1 (raw ratios above 1.05 are listed); one figure weighted by raw-material value times throughput; real share = 1 - virtual | `X.counters.jsonl`, `path` block (5.1) | waits for slice E ("not measured") |
| `factory_eta` | per window: research units made over units the machine counts could do with perfect movement.  Reference (`flow.research_rate`): maximise the research rate of the technologies that ran in the window (their pack ratios and unit times, time-weighted), each kind at most at full speed, no item consumed faster than it is made plus the **free supply** (stock drawn down over the window, products of the window's hand crafts, yield of its MINE actions); labs (`lab_speed`, count) are the other limit.  No stock cap, no daemon service period, no fuel or electricity.  Windows with research running less than half the time are skipped (counted).  Once the last technology is done, windows with a silo are scored on **rocket parts** (a separate figure).  Summed over windows: measured / ideal.  `lab_bound` counts windows where the labs, not the pack supply, set the reference | trace: `machines`, `stock`, actions, `research`, `research_frac`, `rocket_parts`; the spec | **measured** |
| `mix_eta` | section 0; 1-hour windows in which the running research needs the pack, up to the last research completed; weighted by raw-material value | trace | measured; per-pack values from one game are noise |
| idle machines by cause | time-weighted share of all machines idle for each cause (working, no ingredients, output full, no power, no fuel) | `RawObs.idle_cause`, `logistics` block | by cause: waits for slice E.  Measured: the time-weighted working share |
| entities and power per science pack | raw-material value of the machines standing at the end and of every valid BUILD, over packs made; kWh = integral of electric demand, over packs | trace; `X.counts.json` when `play.py --render` wrote it | measured for machines |
| game hours to milestones | first lab; first 10 and 60 red packs per minute (over 10 game minutes); `rocket-silo` researched; first rocket part; launch | trace | measured |
| footprint | bounding box, belt and pipe tiles per machine, time-weighted | `RawObs.base_extent`, `link_tiles` | waits for slice E |
| skill reliability | share of jobs `connected` with `job_eta` > 0.8 (jobs without one count as not reliable, counted apart); mean placements; invalid and removed; game time per job | `X.jobs.jsonl` (5.2) | waits for slice E |
| launch rate | launched / games, always with `n` | trace | measured |
| survival time | game hours until no lab and no drill works **for the rest of the game, a dead stretch of at least 10 game minutes** (shorter ones count as alive); `+` = alive at the end | trace: `working` | measured |
| machines lost and rebuilt | lost: `RawObs.losses`, per game hour.  Rebuilt and other classes: the counters' `entities` block | trace; counters | lost: measured; rest waits for slice E |
| science per hour | packs per colour per game hour, research units per hour | `produced`; completion times | measured |
| evolution | at the end and at each milestone | trace | measured; **not zero without enemies** (below) |
| abstraction header | variant, spec fingerprint, `logistics`, `virtual_scope`, defence, enemies, checkpoint hash, caps, what ended the game | spec, settings, counters | `virtual_scope` assumed all until slice E reports it |

**Evolution without enemies.**  An enemy-free map is not evolution-free: the time factor still raises the evolution factor.  The two
enemy-free stage 0 games read 0.13 (10.22 h) and 0.17 (14.08 h).  `E = k t / (1 + k t)` with `k` of about 4.0 to 4.1 x 10^-6 per game
second reproduces both.  This is **derived** from the game's time factor; it was not read from the game here.  The numbers matter
only as the baseline of the enemies-on rows.

**What `factory_eta` is, and is not.**  It is a capacity reference: what these machine counts could do if items moved perfectly,
with the window's free supply added.  It is not an upper bound in a strict sense, so a value above 1 is possible and means supply
outside the model: clearing yields of trees and rocks (not in the trace), lab research-speed bonuses (not modelled), and items the
production statistics count that no machine made.  Such windows are flagged, never capped.

## 4. Design choices of this slice (the document was not specific)

1. *Pooled virtual share.*  Consumer and producer sides are kept per item; the single figure pools them, so a daemon that fills a
   depot chest while an inserter empties the furnace scores 0.5, not 1 or 0.
2. *The reference is a joint linear program, not the simulator* (`factorio_rl/flow.py`).  The first version maximised each pack on its
   own (`mix_eta`) and so mostly measured the strategist's machine mix; the project manager's ruling replaced it by the joint
   reference.  The simplex (own, Bland's rule) was checked against scipy's HiGHS on 500 random problems (largest relative
   difference 2.1 x 10^-15) and on all 1 033 problems of the four stage 0 games (3.7 x 10^-9), and against brute-force vertex
   enumeration in `tests/test_logi_eval.py` (40 random cases).  scipy was used only in a scratch directory; the code does not depend on it.
3. *Free supply.*  What the machines did not make is added to the supply so hand-made packs, hand-crafted intermediates and mined ore
   do not read as production above the machine model.  The cost: a factory starved by its own stock draw-down looks well.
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
    (exit 2); a missing or empty counters file of a logistics trace is printed as **unaudited**, not as a pass.

## 5. Records slice E must emit (version 2; version 1 was never emitted and has no reader)

Both are JSON lines next to the trace `X.jsonl`.  `factorio_rl.trace.load_counters(path, items)` and `load_jobs(path, items)`
validate them (and the item names against the spec) and raise `ValueError` naming the line and the field.  Every count is a finite
JSON **number** (not a string), never negative.

### 5.1 `X.counters.jsonl`: what the daemon moved (cumulative; at least one line every 10 game minutes and one at the end)

```json
{"format": "logi-counters/2", "t": 3600.0,
 "virtual_scope": ["ingredients", "products", "fuel", "flat_build_time", "..."],
 "moved": {"ingredients": {"inserted": {"iron-plate": 1234.0}, "removed": {}},
           "products": {"inserted": {}, "removed": {"iron-gear-wheel": 600.0}}},
 "path": {"iron-plate": {"consumed": 1500.0, "daemon_inserted": 1234.0, "produced": 1600.0, "daemon_removed": 900.0}},
 "entities": {"lost": {"machines": 12, "poles": 40, "belts": 0, "inserters": 3, "turrets": 5},
              "rebuilt": {"machines": 10, "poles": 38, "belts": 0, "inserters": 3, "turrets": 4}}}
```

* `t`: game seconds since the reset, non-decreasing.  The file is never empty.
* `virtual_scope`: **the same list on every line**.  Names come from `FLOW_SCOPES` (`ingredients`, `products`, `drill_output`, `fuel`,
  `boiler_water`, `steam`, `lab_packs`, `silo_parts`, `ammunition`, `repairs`, `depot_hauling`) and `ABSTRACTIONS` (`flat_build_time`,
  `free_clearing`, `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`,
  `hand_craft_from_stockpile`, `stock_caps`, `battery_planner`, `pole_healing`, `pole_lattice_wiring`, `planner_site_choice`,
  `port_selection`, `oracle_skill_stub`, `stockpile_hub`, `character_only_courier`).  `pole_lattice_wiring` also covers the A*
  trunk poles over the lattice: it is the same abstraction (poles placed free of the cell's own wiring).  An unknown name is an error.
* `moved[scope]`: items the **daemon** inserted into or removed from entities, per scope.  A scope not in `virtual_scope` must stay
  zero; **the audit fails on any positive count** (status 1; `any(float(v) > 0)`).
* `path[item]`: `consumed`, `daemon_inserted` (into any entity on the item's path: consumers **and the depot chests that feed
  them**), `produced`, `daemon_removed` (from producers **and output or depot chests**).  **Checked:** for every item the sum over
  scopes of `moved[...].inserted[item]` equals `daemon_inserted`, and of `removed` equals `daemon_removed`.
* **Cumulative, checked:** no `path`, `moved` or `entities` counter falls between lines.  Unknown item names are rejected.
* `entities`: cumulative `lost` and `rebuilt` counts by class (`machines`, `poles`, `belts`, `inserters`, `turrets`, `other`).

### 5.2 `X.jobs.jsonl`: one line per finished job

```json
{"format": "logi-job/2", "job": 17, "kind": "stone-furnace:iron-plate", "t_start": 5400.0, "t_end": 5441.5, "ticks": 2490,
 "anchor": [120, -45], "anchor_dist": 83.5, "machines_at_start": 212, "walk_ticks": 600, "walk_tiles": 90.0, "trips": 2,
 "placements": 12, "removed": 1, "invalid": 0, "items_spent": {"inserter": 2, "small-electric-pole": 1},
 "clearing": {"trees": 2, "rocks": 0}, "skill_hash": "oracle", "window": 14, "level": 4,
 "status": "connected", "fail_reason": null, "job_eta": 0.91, "flow": 0.78, "ideal": 0.86,
 "machine_status": {"working": 1}}
```

All keys except `machine_status` are required.  `anchor`: tile `[x, y]`.  `anchor_dist`: tiles from the character's position at the
job's start to the anchor (design choice 8), always defined.  `machines_at_start`: machines registered when the job began.
`walk_ticks`, `walk_tiles`, `trips`: the courier part.  `clearing`: trees and rocks cleared for the job.  `skill_hash`: hash of the
skill checkpoint or `"oracle"`.  `window`: side of the job's window in tiles; `level`: micro level.  `status`: `connected`,
`partial`, `failed`, `entity_destroyed`, `character_died`, `timeout`.  `fail_reason`: a string, `null` exactly when the status is
`connected`.  `flow`, `ideal`: raw measured and ideal flow in items per game second; `job_eta` = `flow / ideal`, 0 to 2, `null`
when no full window was measured.

### 5.3 In the trace itself

`factorio_rl.trace.snapshot` records the ten `RawObs` fields of the variant under `"logistics"` when the spec has `logistics` set
(nowhere else, so default traces are unchanged), nonzero entries only: **an empty block means "not measured"**.

## 6. The minimum `virtual_scope` per variant

A game must declare at least these classes virtual (`factorio_rl.trace.min_virtual_scope`; the audit fails a trace whose counters
declare fewer), because the stage design leaves them abstract whatever the executor does.  The function lives in `trace.py` only
because `spec.py` is not slice G's: **it belongs beside the spec's variant constants; moving it is a follow-up for slice F's
files.**  Declaring more is always allowed.  `research_switch` changes nothing.

| variant | must be virtual |
|---|---|
| default, no defence (21) | flow: all except `ammunition`, `repairs` (9); `flat_build_time`, `free_clearing`, `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`, `hand_craft_from_stockpile`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `stockpile_hub`, `character_only_courier` |
| default + defence (25) | the above, plus `ammunition`, `repairs`, `battery_planner`, `pole_healing` |
| `logistics="inserters"` (16) | flow: `depot_hauling`, `fuel`, `boiler_water`, `steam`, `lab_packs`, `silo_parts`; `free_clearing`, `hand_mining_bookkeeping`, `character_indestructible`, `hand_craft_from_stockpile`, `stock_caps`, `pole_lattice_wiring`, `planner_site_choice`, `port_selection`, `stockpile_hub`, `character_only_courier` |
| `inserters` + defence (20) | the above, plus `ammunition`, `repairs`, `battery_planner`, `pole_healing` |

Sources (`docs/LEARNED_LOGISTICS.md`): see the docstring of `min_virtual_scope` for the row-by-row list (sections 2.2 stage columns,
2.5 table rows 2 to 5, 3.7, 5.1).  Summary: the default's flow scopes are the daemon's by section 1.1; its abstractions are the
3.7 rows; with defence rows 2 (ammunition), 3 (repairs), 4 (battery planner), 5 (pole healing) of the 2.5 table.  For `inserters`,
stage 1 removes `ingredients`, `products`, `drill_output`, `flat_build_time`, `free_drill_moves`, `inventory_bonus`, so they are not
required; `oracle_skill_stub` is not required either (a game using the stub should declare it, which the audit cannot know).
Lab and silo feeding have no row of their own and are mapped only through the stage 2 "everything between machines" cell.

**Rows that could not be mapped to a class:** the oracles (BFS router, furnace column: baselines, not abstractions of a game), the
window re-centring rule (a camera rule), the minimum bill-of-materials mask (grants nothing), the two arena rows (free power and
free fuel: arenas only).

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

Efficiency figures (section 3).  `factory_eta` is the joint reference; `mix_eta` is the old independent-maximum figure.

| game | `factory_eta` research, 10 min (windows; lab-bound) | research, 1 h | rocket parts, 10 min | rocket parts, 1 h | `mix_eta` overall (1 h) |
|---|---|---|---|---|---|
| seed 100, enemies on | 1.047 (41; 7) above ideal | 1.062 (7 windows) above ideal | 0.454 | 0.549 | 0.635 |
| seed 200, enemies on | 0.957 (28; 11) | 1.017 | 0.575 | not reached | 0.533 |
| seed 100, enemies off | 0.988 (37; 5) | 0.888 | 0.780 | 0.798 | 0.701 |
| seed 200, enemies off | 0.959 (63; 6) | 0.928 | 0.895 | 0.811 | 0.571 |

Reading it: with the joint reference the research output of these factories is 0.89 to 1.06 of what their machines could do, and the
labs are binding in only 5 to 11 windows per game, so the figure is not just the lab cap.  Values near and slightly above 1 are
consistent with the unmodelled supply (section 3).  The rocket-part phase is lower (0.45 to 0.90).  The `mix_eta` values (0.53 to
0.70) mostly measure the strategist's over-built machine mix, and its per-pack values are noise (seed 200 off: production 2.62;
seed 100 off: utility 1.0).  All four traces audit with exit 0; survival is "alive at the end" in all four.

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
* Lab research-speed bonuses are not in `flow.research_rate`; adding them would remove one source of `factory_eta` above 1.
