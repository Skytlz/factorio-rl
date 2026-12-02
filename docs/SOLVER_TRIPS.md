# Trips, inventory, clearing and step durations (slice K of the scripted executor)

Status: interface committed first (wave 2, branch `wave2-slice-K`); the planner, the clearing steps, the tests and the numbers follow in the later commits of this slice.  Labels as in
`docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/{steps,trips,clearing}.py`, data
`factorio_rl/solvers/data/walk_mine.json`, tests `tests/test_solvers_trips.py`.  Pure Python; nothing here runs or needs the game.  Nothing in `factorio_rl/spec.py`, the
simulator, the router files or the arena code changed.

## 1. Interface (what the simulator slice and the executor slices call)

```python
from factorio_rl.solvers.steps import Params, Step, GridMetric, StraightMetric, Infeasible, Unreachable, step_ticks, load_facts
from factorio_rl.solvers.trips import (JobSpec, Stop, Placement, Store, JobPlan, TripPlan, Inventory, plan_job, duration)
```

* `JobSpec(kind, stops, home, start, stores, handcraft, return_home)`: what a job does.  `kind` is one of `build connect remove haul refuel rebuild`.  A `Stop` is a
  tile with `placements`, `give` (items put into a chest or machine there), `take` (items picked up there), `clearings` (trees and rocks) and `capsule_tiles` (cliff tiles).
  `JobSpec.build(site, placements)` and `JobSpec.from_counts(kind, site, bill)` build the common one-site job.
* `duration(job, gd, *, params=None, metric=None, codec=None, grid=None) -> int`: the job's length in game ticks.  `plan_job(...)` returns the `JobPlan` behind it:
  `steps` (each a `Step` with its kind, start tick, length and what it moves), `trips` (`TripPlan`: load, stops, peak slots), `ticks`, and `log_fields()` (the numbers of `logi-job/2`).
* `Params.load(gd)`: every number a step time needs, read from the data file and `GameData`.