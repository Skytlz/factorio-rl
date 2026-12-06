"""Furnace-cell jobs of the real builder on one map seed, with or without a planted forest (docs/EXECUTOR.md 15.8).

    python scripts/measure_jobs.py --seed 5 --jobs 10 --density 0.40 --instance 94 --out runs/measure/s5d40.jsonl

Abstraction: the real builder (``RealConfig(builder=BuilderConfig())``, ``logistics="inserters"``) with virtual logistics for everything else; the
game gets the power plant by BUILD and a bill of one cell (a furnace, two inserters, two chests) before every job.  The forest is PLANTED by this
script: before job ``j`` it asks the mod for the planner's cell site (``macro_builder_prepare``) and plants a ``tree-01`` on each tile within 3 tiles
of the site's rectangle with probability ``density`` (a tree is not planted next to the character, on a tree or where the game refuses it), drawing
from ``random.Random(seed * 1000 + j)``.  The same seed and density give the same forest only if the game state at that point is the same (the
planner's site depends on what the game has built), so every line of the output carries the planted trees (``trees``): a table made with another
script can be compared tree by tree.

``--jitter J`` moves each planted tree by a uniform offset of up to J tiles in x and y (0: tile centres, the default).  ``--area`` plants the forest the way the
ninth review did: ONE planting before the first job, a 41 x 41 square of tiles round the first site hint, each tile with probability ``density``, a ``tree-01`` at
the tile centre plus the offset (``--jitter`` 0.2 unless given), from ``random.Random(seed * 1000 + int(density * 100))``, where the game allows it; the character is
put at hint + (18, 3) before each job, so it walks into the forest every time.  Both default to off: today's planting and its table are unchanged.

One JSON line per job: the builder's log entry (window, cell, planned, why), the job record (planned and actual ticks per phase, status, reason,
``unstuck``, ``reactive``, ``adjust_steps``), the cell's furnaces ``settle`` game seconds after it was built and the job statistics.  The caller holds
the game lock (``.factorio_game.lock`` beside the repository when several people share the machine).  Summary of such files: ``scripts/jobs_table.py``.
"""
from __future__ import annotations

import argparse
import sys
import json
import random
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.exec_builder import BuilderConfig
from factorio_rl.spec import MacroSpec

KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 60, "coal": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400}


def cell_items(spec, kind: str) -> dict:
    """The bill of ``kind`` (the spec's, machine + inserters + chests) and 400 of each ingredient of its recipe (the game data's): what a job of the kind needs
    in the stock, and what the virtual depot daemon hands to the cell."""
    k = next(k for k in spec.kinds if k.name == kind)
    row = spec.kind_bill[k.index]
    items = {spec.items[i]: float(row[i]) for i in range(len(row)) if row[i] > 0}
    for ing in spec.gd.recipes[k.recipe].ingredients:
        items[ing] = items.get(ing, 0.0) + 400.0
    return items
_PLANT = ("local s = game.surfaces.nauvis; local p = {{{x}, {y}}}; "
          "if s.count_entities_filtered{{area = {{{{{x0}, {y0}}}, {{{x1}, {y1}}}}}, type = 'tree'}} == 0 and "
          "s.can_place_entity{{name = 'tree-01', position = p}} and s.create_entity{{name = 'tree-01', position = p}} then rcon.print(1) else rcon.print(0) end")


_FURNACES = ('local r = {} for _, e in pairs(game.surfaces[1].find_entities_filtered{name = "stone-furnace", force = "player"}) do '
             'r[#r + 1] = {e.position.x, e.position.y, e.products_finished, (e.get_output_inventory().is_empty() and 0 or 1)} end '
             'rcon.print(helpers.table_to_json(r))')


def plant_forest(inst, seed: int, job: int, density: float, kind: str = KIND, jitter: float = 0.0) -> list:
    """Plant the forest of job ``job`` round the planner's cell site; -> the positions planted."""
    rng = random.Random(seed * 1000 + job)
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    planted: list = []
    if not h.get("ok"):
        return planted
    x0, y0, x1, y1 = h["hint"]
    cx, cy = h["char"]
    for y in range(y0 - 3, y1 + 4):
        for x in range(x0 - 3, x1 + 4):
            if rng.random() < density and abs(x + 0.5 - cx) + abs(y + 0.5 - cy) > 3:
                dx, dy = (rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)) if jitter > 0 else (0.0, 0.0)   # no draw without jitter: the old forests are unchanged
                n = inst.lua(_PLANT.format(x=x + 0.5 + dx, y=y + 0.5 + dy, x0=x, y0=y, x1=x + 1, y1=y + 1))
                if int(n or 0):
                    planted.append([x + 0.5 + dx, y + 0.5 + dy])
    return planted


_PLANT_AREA = ("local s = game.surfaces.nauvis; local p = {{{x}, {y}}}; "
               "if s.can_place_entity{{name = 'tree-01', position = p}} and s.create_entity{{name = 'tree-01', position = p}} then rcon.print(1) else rcon.print(0) end")


def plant_area(inst, seed: int, density: float, kind: str = KIND, jitter: float = 0.2, half: int = 20) -> tuple:
    """The ninth review's planting: a (2 * half + 1) square of tiles round the first site hint, each with probability ``density``, a tree at the tile centre plus the
    offset; -> (the hint, the positions planted)."""
    rng = random.Random(seed * 1000 + int(density * 100))
    h = inst.call("macro_builder_prepare", kind=kind, items=[])
    if not h.get("ok"):
        return None, []
    hx, hy = int(h["hint"][0]), int(h["hint"][1])
    planted: list = []
    for y in range(hy - half, hy + half + 1):
        for x in range(hx - half, hx + half + 1):
            if rng.random() < density:
                px, py = x + 0.5 + rng.uniform(-jitter, jitter), y + 0.5 + rng.uniform(-jitter, jitter)
                if int(inst.lua(_PLANT_AREA.format(x=px, y=py)) or 0):
                    planted.append([px, py])
    return (hx, hy), planted


def run(seed: int, jobs: int = 10, density: float = 0.0, instance: int = 94, out: str | None = None, teleport: str = "", kind: str = KIND, extra_techs: tuple = (), jitter: float | None = None, area: bool = False) -> list:
    """Run ``jobs`` BUILDs of one furnace cell on map ``seed`` (a forest of ``density`` planted round each site); -> one dict per job (the jsonl lines)."""
    path = Path(out) if out else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    lines: list = []
    spec = MacroSpec(logistics="inserters")
    be = RealBackend(spec, 1, instance_ids=[instance], seed=seed, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig()))
    try:
        be.reset()
        tech = spec.gd.unlocking_tech(next(k for k in spec.kinds if k.name == kind).recipe)      # a furnace crafts only a recipe that is researched (steel: steel-processing)
        be.cheat(0, techs=POWER_TECHS + ([tech] if tech and tech not in POWER_TECHS else []) + list(extra_techs), items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        area_hint, area_trees = None, []
        if jitter is None:
            jitter = 0.2 if area else 0.0
        for j in range(jobs):
            be.cheat(0, items=cell_items(spec, kind))
            seen, nlog, t0 = len(be.job_records[0]), len(be._builder.log), time.time()
            if area and density > 0:
                if j == 0:
                    area_hint, area_trees = plant_area(inst, seed, density, kind, jitter)
                trees = area_trees if j == 0 else []
                if area_hint is not None:
                    teleport = f"{area_hint[0] + 18},{area_hint[1] + 3}"
            else:
                trees = plant_forest(inst, seed, j, density, kind, jitter) if density > 0 else []
            if teleport:
                tx, ty = (float(v) for v in teleport.split(","))
                inst.lua("local s = game.surfaces.nauvis; local c = s.find_entities_filtered{name = 'character'}[1]; "
                         f"c.teleport(s.find_non_colliding_position('character', {{{tx}, {ty}}}, 20, 0.5))")
            be.do(0, "build", kind)
            log = be._builder.log[nlog] if len(be._builder.log) > nlog else {"ok": None, "why": "no BUILD was prepared"}
            rec = None
            for _ in range(150):
                if len(be.job_records[0]) > seen:
                    rec = be.job_records[0][-1]
                    break
                be.do(0, "wait_long")
            settle = []
            if rec is not None:
                for _ in range(4):
                    be.do(0, "wait_long")
                for extra in range(31):      # a slow recipe (steel: 16 s a craft) needs longer than the settle: wait until every furnace worked, at most 30 polls more
                    settle = json.loads(inst.lua(_FURNACES))
                    if extra == 30 or all(f[2] > 0 or f[3] > 0 for f in settle):
                        break
                    be.do(0, "wait_long")
            line = {"kind": kind, "seed": seed, "density": density, "job": j, "planted": len(trees), "trees": trees, "wall_s": round(time.time() - t0, 1),
                    "t": float(be.raw().t[0]), "plan": {k: v for k, v in log.items() if k != "lua_plan"}, "record": rec, "furnaces": settle,
                    "job_stats": be.job_stats[0]}
            lines.append(line)
            if path is not None:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(line, default=str) + "\n")
            print(seed, j, log.get("ok"), "ERROR" if log.get("error") else "", (rec or {}).get("status"), (rec or {}).get("fail_reason"), flush=True)
    finally:
        be.close()
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--density", type=float, default=0.0, help="trees planted per tile round the cell site (0: the natural map)")
    ap.add_argument("--instance", type=int, default=94)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default=KIND, help="the BUILD kind (a furnace cell of the spec: stone-furnace:iron-plate, copper-plate, steel-plate, stone-brick)")
    ap.add_argument("--jitter", type=float, default=None, help="each planted tree is moved by a uniform offset of up to this many tiles in x and y (0, or 0.2 with --area)")
    ap.add_argument("--area", action="store_true", help="the ninth review's planting: once, a 41 x 41 square round the first site hint, the character at hint + (18, 3) before each job")
    ap.add_argument("--teleport", default="", help="X,Y: put the character there before each job")
    a = ap.parse_args()
    run(a.seed, a.jobs, a.density, a.instance, a.out, a.teleport, a.kind, jitter=a.jitter, area=a.area)


if __name__ == "__main__":
    main()
