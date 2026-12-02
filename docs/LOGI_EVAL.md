# LOGI-EVAL: the fixed evaluation, its metrics and the records the executor must emit

Slice G of wave 1 of `docs/LEARNED_LOGISTICS.md` (sections 7 and 8).  Code: `scripts/logi_eval.py` (the evaluation and the
table), `factorio_rl/trace.py` (traces, spec lookup, record parsers), `scripts/audit_trace.py` (the audit).  Tests:
`tests/test_logi_eval.py`, `tests/test_trace.py`.

Every result is one game on one map: a **point result**.  Every row carries its abstraction header, so that it cannot be read
as an unassisted win (CLAUDE.md).  Where the data of today cannot give a metric the table prints **"not measured"**; a zero
is never printed for a value that was not measured.

## 1. Running it

```
# the table from traces that exist already (starts no game; the tests use it)
python scripts/logi_eval.py --dry runs/play/real_*.jsonl
# the fixed set in the real game: maps 100..800, enemies on (defence MDP) and the enemy-free control
python scripts/logi_eval.py --policy scripted --enemies both --tag scripted
# a small sample, two maps (the stage 0 row of section 6)
python scripts/logi_eval.py --policy scripted --seeds 100 200 --enemies both --tag stage0
```

Run mode takes the cooperative game lock `../.factorio_game.lock` for the whole run (create-exclusive; waits and retries every
30 s; a lock older than 45 minutes is stale and is taken, and the settings file says so), starts `scripts/play.py --backend
real` for each cell, writes `X.logi.json` (settings: commit, command, enemies, caps, wall time, lock) and `X.audit.txt` (the
output of `audit_trace.py`) next to each trace `X.jsonl`, then prints the table and writes `runs/logi_eval_<tag>.json`.
`--logistics inserters` plays the variant; `--max-steps 20000` selects the other decision cap.

**The fixed set** (section 7.2 of the design document): maps seeds 100 - 800 (`DESIGN.md` 7.2); at most 20 game hours (owner
decision), every result also read at the 14 h mark; at most 9 000 decisions (`DESIGN.md` 7.2) or 20 000 (`DESIGN.md` 9) - both
are options and each row says **which limit ended its game** (`launch`, `hour cap`, `decision cap`, `stall`, `other`); enemies on
from the start with `defence` (`play.py --enemies --defence`, the scripted defender for `--policy scripted`) and an enemy-free
control on the same maps (the default MDP, comparable with `DESIGN.md` 7.2).  One game per cell; no rate is printed from eight
games.  The micro ladder and its 1 024-arena evaluation (item 1 of section 7.2) belong to slice D's scripts and are not run here.

## 2. How to read the table

One block per abstraction header (variant, enemies, backend, `virtual_scope`, policy, skill checkpoint), one row per game:
`launch` yes/no; `h end`; `ended by`; `@14h tech/mach/parts` (the game's state at the 14 h mark; `*` = the game ended before it);
`end tech/mach`; `surv h` (`+` = still alive at the end); `lost` machines; `sci/h pk` best hour in packs of every colour;
`evol`; `eta`; `virt share`; `return`.  Below it the detail per game: hours to each milestone, state at the 14 h mark, the 20 h mark
and the end, per-hour science, entities and power per pack, working share and idle causes, footprint, eta per pack, virtual
share, skill reliability.

* **Returns of different variants are not comparable** (`docs/MACRO_SPEC.md` section 10: the logistics variant adds
  first-time bonuses and rescales the research term).  The table groups by variant and prints a note when it holds more than one.
* The `virtual_scope` of a game is the list the executor reports (section 5.1).  Until slice E reports one, the header says
  `assumed: every class` (all 22 classes of `VIRTUAL_SCOPE_ALL`), which is true by `docs/MACRO_SPEC.md` section 10: all
  movement is the daemon's, also under `--logistics`.
* `enemies` comes from the settings file of a run (`X.logi.json`).  A trace without one reads `inferred` (evolution, kills or losses
  seen) or `unknown`; a simulator trace reads `simulator`.

## 3. The metrics: where each number comes from

| metric (section 7.1) | definition used here | source | today |
|---|---|---|---|
| virtual share of item movement, per item | per item: of what was consumed, the share the daemon inserted into any entity on the item's path; of what was produced, the share the daemon removed; **pooled** `(inserted + removed) / (consumed + produced)`; capped at 1 (items with a raw ratio above 1.05 are listed); one figure weighted by raw-material value times throughput; real share = 1 - virtual | executor counters `X.counters.jsonl`, `path` block (5.1) | **waits for slice E** ("not measured") |
| `eta` | packs of a colour made / packs the machine counts could make with perfect logistics, in 1-hour windows; a window counts for a pack only if the running research needs that pack (a pack nothing consumes stalls at the stock cap) and only up to the last research completed; summed over windows; one figure weighted by raw-material value.  "Perfect logistics" is a flow model over the spec's kind tables (`ideal_rates`: cycles per second, items in and out per cycle, a linear program: each kind at most at full speed, no item consumed more than produced, no stock cap, no service period; hand crafting, fuel and electricity not in it).  Counts are the time-weighted mean over the window | trace: `machines`, `produced`, `research`; the spec | **measured** (also at stage 0: the real game has caps and service periods, so it is below 1 by measurement, not 1 by construction) |
| idle machines by cause | working, no ingredients, output full, no power, no fuel, per kind over time | `RawObs.idle_cause` in the trace's `logistics` block | by cause: **waits for slice E**.  Measured today: the **working share** (time-weighted `working / machines` over crafters, miners, pumpjacks, labs, silos), from the game's `LuaEntity.status` |
| entities and power per science pack | raw-material value (`MacroSpec.item_value`) of the machines standing at the end, and of every valid BUILD in the trace, divided by science packs of every colour made; kWh = integral of the electric demand over game time, divided by packs | trace: `machines`, build actions, `power_demand_mw`; `X.counts.json` (chests and poles) when `play.py --render` wrote it | **measured** for machines (chests, poles, belts, inserters only with `.counts.json`; a per-colour split is not defined by factory-level data) |
| game hours to milestones | first lab working; first 10 and 60 red packs per minute (over 10 game minutes); `rocket-silo` researched; first rocket part; launch | trace | **measured** |
| footprint | bounding box, belt and pipe tiles per machine | `RawObs.base_extent`, `link_tiles` in the `logistics` block | **waits for slice E** (the trace has no positions) |
| skill reliability | share of jobs ending `connected` with `eta` > 0.8 (jobs without an eta count as not reliable, counted apart); mean placements; invalid and removed entities; game time per job | `X.jobs.jsonl` (5.2) | **waits for slice E** |
| launch rate | launched / games, always with `n` | trace | **measured**, a count of one game per cell |
| survival time | game hours until no lab and no drill is working for the rest of the game (the first dead step after the last live one); `+` = alive at the end (censored) | trace: `working` | **measured** |
| machines lost and rebuilt | machines lost: `RawObs.losses` (cumulative), per game hour.  Rebuilt, and poles, belts and inserters lost: not in the trace | trace; the executor's registry | lost: **measured**; rebuilt and other entities: **waits for slice E** |
| science per hour | packs of each colour per game hour (1-hour steps), and research units finished per hour | production statistics (`produced`); technology completion times | **measured** |
| evolution at the end and at each milestone | `evolution` at the end and at the step each milestone was reached | trace | **measured** (zero without enemies, which is true there) |
| abstraction header | variant, `logistics`, `virtual_scope`, defence, enemies, skill checkpoint hash, caps, what ended the game | spec fingerprint, settings file, counters | variant, defence, caps, ended-by: measured; `virtual_scope`: assumed all until slice E reports it |

Real by construction at stage 0 versus measured: **`eta` is measured** (section 7.2 item 4: not 1 by construction); the virtual
share is "all virtual" only *by construction of the default MDP* until the counters exist, and is printed as "not measured", not
as 1.0; idle causes, footprint, job reliability are not available.

## 4. Design choices of this slice (the document was not specific)

1. *Pooled virtual share.*  The document defines the consumer and producer sides separately; the single figure per item pools
   them, so that a daemon that fills a depot chest while an inserter empties the furnace scores 0.5, not 1 or 0.  Both sides are
   kept per item in the JSON.
2. *eta needs a perfect-logistics reference without the simulator.*  A linear program over the kind tables replaces running
   `FactorySim`, whose stock caps (the thing `eta` is meant to expose) and lab consumption would be in the reference.  It is a
   capacity bound: an upper bound, so `eta` is conservative.  Windows where a pack is not demanded are left out.
3. *Entities per pack* counts machines (and chests and poles when `.counts.json` exists); belts, inserters and pipes do not
   exist in a stage 0 trace.  A per-colour split would need a path attribution the trace lacks, so the figure is per pack of any
   colour.
4. *Survival* is the start of the last dead stretch, not the first dead moment (a rebuilt factory has survived).
5. *Launch at a mark*: a launch before the 14 h mark counts as launched at it; a mark the game never reached is shown as
   "game ended before this mark" and not as a measurement.
6. *Record formats* (section 5) are this slice's reading of "job log" and "per-scope counters"; slice E may add fields, not rename.
7. *The audit refuses* a fingerprint it does not know (exit status 2) instead of falling back to the first default spec.
8. *Run mode owns the game lock* for the whole run, so a locked run is as short as its cell list.

## 5. Records slice E must emit

Both are JSON lines next to the trace `X.jsonl` that `play.py` writes (the runner of slice E writes them; `play.py` is not
changed by this slice).  `factorio_rl.trace.load_counters` and `load_jobs` validate them and raise `ValueError` on anything else.

### 5.1 `X.counters.jsonl`: what the daemon moved (cumulative; one line per report, at least one every 10 game minutes and one at the end)

```json
{"format": "logi-counters/1", "t": 3600.0,
 "virtual_scope": ["ingredients", "products", "fuel", "flat_build_time", "..."],
 "moved": {"ingredients": {"inserted": {"iron-plate": 1234.0}, "removed": {}},
           "products": {"inserted": {}, "removed": {"iron-gear-wheel": 600.0}}},
 "path": {"iron-plate": {"consumed": 1500.0, "daemon_inserted": 1234.0, "produced": 1600.0, "daemon_removed": 900.0}}}
```

* `t`: game seconds since the reset, non-decreasing.
* `virtual_scope`: the classes this game still does with the daemon or with an abstraction.  Names come from
  `factorio_rl.trace.FLOW_SCOPES` (item flows: `ingredients`, `products`, `drill_output`, `fuel`, `boiler_water`, `steam`,
  `lab_packs`, `silo_parts`, `ammunition`, `repairs`, `depot_hauling`) and `ABSTRACTIONS` (named, not counted: `flat_build_time`,
  `free_clearing`, `free_drill_moves`, `character_indestructible`, `inventory_bonus`, `hand_mining_bookkeeping`,
  `hand_craft_from_stockpile`, `stock_caps`, `battery_planner`, `pole_healing`, `pole_lattice_wiring`).  An unknown name is an error.
* `moved[scope]`: items the **daemon** inserted into (`inserted`) or removed from (`removed`) entities, by item, in that scope.
  A scope that is not in `virtual_scope` must stay zero; **the audit fails otherwise** (`audit_trace.py`, exit status 1).
* `path[item]`: for each item, all four counters: `consumed` (consumed by consuming entities), `daemon_inserted` (inserted by
  the daemon into any entity on the item's path: consumers **and the depot chests that feed them**), `produced`,
  `daemon_removed` (removed by the daemon from any entity on the path: producers **and the output or depot chests that receive
  from them**).  All four cumulative and non-negative.

### 5.2 `X.jobs.jsonl`: one line per finished job

```json
{"format": "logi-job/1", "job": 17, "kind": "stone-furnace:iron-plate", "t_start": 5400.0, "t_end": 5441.5, "ticks": 2490,
 "anchor": [120, -45], "anchor_dist": 83.5, "placements": 12, "removed": 1, "invalid": 0, "items_spent": {"inserter": 2, "small-electric-pole": 1},
 "status": "connected", "eta": 0.91, "machine_status": {"working": 1}, "walk_ticks": 600, "clearing": {"trees": 2, "rocks": 0}}
```

Required: `job`, `kind`, `t_start`, `t_end` (game seconds), `ticks` (game ticks charged), `placements`, `removed`, `invalid`,
`items_spent`, `status` (`connected`, `partial`, `failed`, `entity_destroyed`, `character_died`, `timeout`), `eta` (measured flow
after the first full window against the ideal, 0 to 2; `null` when no full window was measured).  The others (anchor, distance,
machine status, walking, clearing) are optional and kept for the fit of wave 2.

### 5.3 In the trace itself

`factorio_rl.trace.snapshot` records the ten `RawObs` fields of the variant (`LOGISTICS_FIELDS`) under `"logistics"` when the spec
has `logistics` set (and nowhere else, so default traces are unchanged), nonzero entries only: **an empty block means "not
measured"**.  `RealBackend.raw()` takes them from the observation once slice E fills them; no change to `play.py` is needed.

## 6. Stage 0 row

See section 7 below for the run that was made (commands, commit, seeds, caveats); it is filled in from the real games of this slice.
