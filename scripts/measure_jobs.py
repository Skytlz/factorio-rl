"""Furnace-cell jobs of the real builder on one map seed, with or without a planted forest (docs/EXECUTOR.md 15.8).

    python scripts/measure_jobs.py --seed 5 --jobs 10 --density 0.40 --instance 94 --out runs/measure/s5d40.jsonl

Abstraction: the real builder (``RealConfig(builder=BuilderConfig())``, ``logistics="inserters"``) with virtual logistics for everything else; the
game gets the power plant by BUILD and a bill of one cell (a furnace, two inserters, two chests) before every job.  The forest is PLANTED by this
script: before job ``j`` it asks the mod for the planner's cell site (``macro_builder_prepare``) and plants a ``tree-01`` on each tile within 3 tiles
of the site's rectangle with probability ``density`` (a tree is not planted next to the character, on a tree or where the game refuses it), drawing
from ``random.Random(seed * 1000 + j)``.  The same seed and density give the same forest only if the game state at that point is the same (the
planner's site depends on what the game has built), so every line of the output carries the planted trees (``trees``): a table made with another
script can be compared tree by tree.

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
_PLANT = ("local s = game.surfaces.nauvis; local p = {{{x}, {y}}}; "
          "if s.count_entities_filtered{{area = {{{{{x0}, {y0}}}, {{{x1}, {y1}}}}}, type = 'tree'}} == 0 and "
          "s.can_place_entity{{name = 'tree-01', position = p}} and s.create_entity{{name = 'tree-01', position = p}} then rcon.print(1) else rcon.print(0) end")


def plant_forest(inst, seed: int, job: int, density: float) -> list:
    """Plant the forest of job ``job`` round the planner's cell site; -> the positions planted."""
    rng = random.Random(seed * 1000 + job)
    h = inst.call("macro_builder_prepare", kind=KIND, items=[])
    planted: list = []
    if not h.get("ok"):
        return planted
    x0, y0, x1, y1 = h["hint"]
    cx, cy = h["char"]
    for y in range(y0 - 3, y1 + 4):
        for x in range(x0 - 3, x1 + 4):
            if rng.random() < density and abs(x + 0.5 - cx) + abs(y + 0.5 - cy) > 3:
                n = inst.lua(_PLANT.format(x=x + 0.5, y=y + 0.5, x0=x, y0=y, x1=x + 1, y1=y + 1))
                if int(n or 0):
                    planted.append([x + 0.5, y + 0.5])
    return planted


def run(seed: int, jobs: int = 10, density: float = 0.0, instance: int = 94, out: str | None = None, teleport: str = "") -> list:
    """Run ``jobs`` BUILDs of one furnace cell on map ``seed`` (a forest of ``density`` planted round each site); -> one dict per job (the jsonl lines)."""
    path = Path(out) if out else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    lines: list = []
    spec = MacroSpec(logistics="inserters")
    be = RealBackend(spec, 1, instance_ids=[instance], seed=seed, cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig()))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for k in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", k)
        inst = be.instances[0]
        for j in range(jobs):
            be.cheat(0, items=CELL_ITEMS)
            seen, nlog, t0 = len(be.job_records[0]), len(be._builder.log), time.time()
            trees = plant_forest(inst, seed, j, density) if density > 0 else []
            if teleport:
                tx, ty = (float(v) for v in teleport.split(","))
                inst.lua("local s = game.surfaces.nauvis; local c = s.find_entities_filtered{name = 'character'}[1]; "
                         f"c.teleport(s.find_non_colliding_position('character', {{{tx}, {ty}}}, 20, 0.5))")
            be.do(0, "build", KIND)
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
                settle = json.loads(inst.lua('local r = {} for _, e in pairs(game.surfaces[1].find_entities_filtered{name = "stone-furnace", force = "player"}) do '
                                             'r[#r + 1] = {e.position.x, e.position.y, e.products_finished, e.get_output_inventory().get_item_count("iron-plate")} end '
                                             'rcon.print(helpers.table_to_json(r))'))
            line = {"seed": seed, "density": density, "job": j, "planted": len(trees), "trees": trees, "wall_s": round(time.time() - t0, 1),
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
    ap.add_argument("--teleport", default="", help="X,Y: put the character there before each job")
    a = ap.parse_args()
    run(a.seed, a.jobs, a.density, a.instance, a.out, a.teleport)


if __name__ == "__main__":
    main()
