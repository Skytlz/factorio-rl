#!/usr/bin/env python3
"""Survey freshly generated freeplay maps: what does the world around the spawn look like?

For a number of seeds this generates the default map (enemies and cliffs off, like the
training maps), forces chunk generation in a radius around the spawn and measures, per
resource, the patches that exist: distance from spawn, ore amount, tile count (≈ drill
positions), plus oil wells and their yields, the nearest water and the number of trees.

The numbers ground the simulator's domain randomisation (docs/SIM.md, SimConfig) and the
executor's choice of how much map to generate.

    .venv/bin/python scripts/map_survey.py --seeds 16 --radius 12 --out runs/map_survey.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.instance import FactorioInstance, map_gen_settings  # noqa: E402

CELL = 8  # tiles per coarse cell used to cluster ore tiles into patches

LUA = r"""
local R = %d
local s = game.surfaces.nauvis
local spawn = game.forces.player.get_spawn_position(s)
s.request_to_generate_chunks(spawn, R)
s.force_generate_chunk_requests()
local area = {{spawn.x - R * 32, spawn.y - R * 32}, {spawn.x + R * 32, spawn.y + R * 32}}
local out = {spawn = {spawn.x, spawn.y}, res = {}, wells = {}}
local CELL = %d
for _, name in ipairs({"iron-ore", "copper-ore", "coal", "stone", "uranium-ore"}) do
  local cells = {}
  for _, e in ipairs(s.find_entities_filtered{area = area, type = "resource", name = name}) do
    local cx, cy = math.floor((e.position.x - spawn.x) / CELL), math.floor((e.position.y - spawn.y) / CELL)
    local key = cx .. "," .. cy
    local c = cells[key]
    if not c then c = {cx, cy, 0, 0}; cells[key] = c end
    c[3] = c[3] + 1
    c[4] = c[4] + e.amount
  end
  local list = {}
  for _, c in pairs(cells) do list[#list + 1] = c end
  out.res[name] = list
end
local normal = prototypes.entity["crude-oil"].normal_resource_amount
for _, e in ipairs(s.find_entities_filtered{area = area, type = "resource", name = "crude-oil"}) do
  out.wells[#out.wells + 1] = {e.position.x - spawn.x, e.position.y - spawn.y, e.amount / normal}
end
out.trees = s.count_entities_filtered{area = area, type = "tree"}
out.trees_near = s.count_entities_filtered{position = spawn, radius = 60, type = "tree"}
-- nearest water tile (coarse ring search)
local best
for r = 4, R * 32, 4 do
  local found = s.find_tiles_filtered{position = spawn, radius = r, collision_mask = "water_tile", limit = 1}
  if #found > 0 then best = r; break end
end
out.water_dist = best
rcon.print(helpers.table_to_json(out))
"""


def cluster(cells: list[list[float]]) -> list[dict]:
    """Connected components (8-neighbourhood, one-cell gaps allowed) of coarse ore cells."""
    by = {(int(c[0]), int(c[1])): c for c in cells}
    seen, patches = set(), []
    for key in by:
        if key in seen:
            continue
        q, comp = deque([key]), []
        seen.add(key)
        while q:
            x, y = q.popleft()
            comp.append(by[(x, y)])
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    n = (x + dx, y + dy)
                    if n in by and n not in seen:
                        seen.add(n)
                        q.append(n)
        tiles = sum(c[2] for c in comp)
        amount = sum(c[3] for c in comp)
        cx = sum((c[0] + 0.5) * CELL * c[2] for c in comp) / tiles
        cy = sum((c[1] + 0.5) * CELL * c[2] for c in comp) / tiles
        near = min(math.hypot((c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL) for c in comp)
        patches.append({"tiles": int(tiles), "amount": int(amount), "center_dist": math.hypot(cx, cy), "edge_dist": near})
    return sorted(patches, key=lambda p: p["edge_dist"])


def survey_seed(instance_id: int, seed: int, radius: int, richness: float) -> dict:
    with FactorioInstance(instance_id=instance_id, mods=()) as inst:
        save = inst.create_map("survey", seed=seed, map_gen_settings=map_gen_settings(resource_richness=richness))
        inst.start(save)
        raw = json.loads(inst.lua(LUA % (radius, CELL), timeout=600))
    res = {name: cluster(cells) for name, cells in raw["res"].items()}
    wells = sorted(({"dist": math.hypot(w[0], w[1]), "yield": w[2]} for w in raw["wells"]), key=lambda w: w["dist"])
    return {"seed": seed, "patches": res, "wells": wells, "trees": raw["trees"], "trees_near": raw["trees_near"],
            "water_dist": raw["water_dist"]}


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--radius", type=int, default=12, help="chunks (32 tiles) around the spawn")
    ap.add_argument("--richness", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--instance-base", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("runs/map_survey.json"))
    a = ap.parse_args()

    seeds = [a.first_seed + i for i in range(a.seeds)]
    results = []
    with ThreadPoolExecutor(a.workers) as pool:
        # run in waves so that two jobs never share an instance id at the same time
        for i in range(0, len(seeds), a.workers):
            wave = seeds[i:i + a.workers]
            futs = [pool.submit(survey_seed, a.instance_base + j, s, a.radius, a.richness) for j, s in enumerate(wave)]
            results += [f.result() for f in futs]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"radius_chunks": a.radius, "richness": a.richness, "maps": results}, indent=1))

    print(f"{len(results)} maps, radius {a.radius} chunks ({a.radius * 32} tiles), richness x{a.richness}")
    print(f"{'resource':12s} {'first patch: dist':>18s} {'amount (k)':>22s} {'tiles':>18s} {'all patches in radius: n':>26s} {'amount (k)':>20s}")
    for name in ("iron-ore", "copper-ore", "coal", "stone"):
        first = [m["patches"][name][0] for m in results if m["patches"][name]]
        d = [p["edge_dist"] for p in first]
        am = [p["amount"] / 1e3 for p in first]
        ti = [p["tiles"] for p in first]
        n = [len(m["patches"][name]) for m in results]
        tot = [sum(p["amount"] for p in m["patches"][name]) / 1e3 for m in results]
        f3 = lambda xs: f"{q(xs, .1):.0f}/{statistics.median(xs):.0f}/{q(xs, .9):.0f}"
        print(f"{name:12s} {f3(d):>18s} {f3(am):>22s} {f3(ti):>18s} {f3(n):>26s} {f3(tot):>20s}")
    wd = [m["wells"][0]["dist"] for m in results if m["wells"]]
    nw = [len(m["wells"]) for m in results]
    near = [sum(1 for w in m["wells"] if w["dist"] <= m["wells"][0]["dist"] + 40) for m in results if m["wells"]]
    ys = [w["yield"] for m in results for w in m["wells"]]
    field_yield = [sum(w["yield"] for w in m["wells"] if w["dist"] <= m["wells"][0]["dist"] + 40) for m in results if m["wells"]]
    print(f"crude-oil: maps with wells {len(wd)}/{len(results)}; nearest well dist p10/med/p90 = {q(wd, .1):.0f}/{statistics.median(wd) if wd else float('nan'):.0f}/{q(wd, .9):.0f}; "
          f"wells in radius med {statistics.median(nw):.0f}; wells in the nearest field med {statistics.median(near) if near else 0:.0f}; "
          f"yield per well p10/med/p90 = {q(ys, .1):.2f}/{statistics.median(ys) if ys else float('nan'):.2f}/{q(ys, .9):.2f}; "
          f"summed yield of nearest field med {statistics.median(field_yield) if field_yield else 0:.1f}")
    water = [m["water_dist"] for m in results if m["water_dist"]]
    print(f"water: nearest p10/med/p90 = {q(water, .1):.0f}/{statistics.median(water):.0f}/{q(water, .9):.0f} tiles ({len(water)}/{len(results)} maps); "
          f"trees within 60 tiles med {statistics.median([m['trees_near'] for m in results]):.0f}")


if __name__ == "__main__":
    main()
