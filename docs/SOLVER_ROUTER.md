# World grid, router and cost model (slice H of the scripted executor)

Status: interface committed first (wave 2, branch `wave2-slice-H`), implementation and tests in the same slice.  Labels as in
`docs/SCRIPTED_EXECUTOR.md`: **[measured]**, **[derived]**, **[designed]**, **[guess]**, **[unverified]**.  Code: `factorio_rl/solvers/{grid,costs,router}.py`,
tests `tests/test_solvers_router.py`.  Pure Python; nothing here runs, reads or needs the game.  Nothing in `factorio_rl/spec.py`, the
simulator or the arena code changed.

## 1. Interface (what slices J, K, Q, R call)

```python
from factorio_rl.solvers import (WorldGrid, Terrain, Own, Mover, CostModel, Stock, NoRoute, Piece, Clearing, Route,
                                 find_route, find_pole_line, validate_route, raw_values)
```

* `WorldGrid(terrain, own=None, own_dir=None, own_fluid=None, proto=None, entity_id=None, gap=None, names=(), origin=(0, 0))`: arrays
  `[H, W]`, tile `(x, y)` is `array[y, x]`.  `terrain` holds `Terrain` (FREE, WATER, CLIFF, TREE, ROCK, ORE, FOREIGN, ENEMY, UNEXPLORED), `own` holds
  `Own` (NONE, BELT, UNDERGROUND, PIPE, PIPE_UG, POLE, OTHER) with the heading in `own_dir` (0 N, 1 E, 2 S, 3 W, the arena's) and the fluid network
  in `own_fluid`; `proto` indexes `names` (the tree, rock or own entity on the tile); `entity_id` groups the tiles of one big rock.  Helpers:
  `WorldGrid.empty(w, h)`, `WorldGrid.from_text(rows)` (ASCII art for tests), `copy()`, `fed_mask()`, `with_route(route, fluid=1)` (the grid after the route
  is built: use it for the next route so that routes never cross), `to_world(tile)`.
* `Mover.belt(gd, belt="transport-belt", underground="")`, `Mover.pipe(gd)`, `Mover.pole(gd, pole)`: profiles read from `GameData`
  (underground reach, wire reach, supply area).
* `CostModel.from_gamedata(gd, lam=1.0, credit_yield=1.0, ore_penalty=3.0, value_overrides=None)` and `CostModel.unit(gd)` (every piece costs 1, trees, rocks and ore
  are walls: the model of `BeltOracle` at `hop_cost=1`).
* `find_route(grid, mover, src, dst, *, costs, stock=None, end_heading=None, banned=(), max_hops=None, fluid=1) -> Route`: belts and pipes.
* `find_pole_line(grid, mover, sources, targets, *, costs, stock=None, banned=()) -> Route`: poles.
* `Route(kind, pieces, cost, needs, clearings, capsules, builder_seconds, source)`; `Route.placements(grid=None)` gives the arena encoding
  `(entity, x, y, direction, variant)`; `Piece(entity, x, y, direction, role)` with role `input` / `output` for an underground pair.
* `NoRoute(code, reason)`, codes `blocked_endpoint`, `no_path`, `stock`, `conflict`.
* `stock`: a mapping item -> count.  Items not listed are unlimited, except the cliff explosive, which counts 0 unless listed.