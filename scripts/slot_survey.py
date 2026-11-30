#!/usr/bin/env python3
"""Measure, on real maps, the quantities the surrogate simulator has to randomise.

For each seed the real executor surveys a fresh map (as it does at every episode start) and
this script records what the strategist will face there: how many drill slots each resource
offers, how much ore lies under a slot's mining area for an electric (5x5 tiles) and a burner
(2x2 tiles) drill, how many oil wells are known and what they yield, and how many electric
poles the first placement on each resource costs.  The result grounds ``SimConfig``.

    .venv/bin/python scripts/slot_survey.py --seeds 12 --ore-radius 256 --out runs/slot_survey_r256.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.real_backend import RealBackend, RealConfig  # noqa: E402
from factorio_rl.spec import RESOURCES, MacroSpec  # noqa: E402

LUA = r"""
local S = storage.macro
local P = S.P
local out = {slots = {}, wells = {}}
for res, list in pairs(P.ore) do
  local a, b, d, dead2, dead3 = {}, {}, {}, 0, 0
  for _, rec in ipairs(list) do
    a[#a + 1] = rec.amt; b[#b + 1] = rec.amtb; d[#d + 1] = math.floor(rec.d)
    if rec.dead2 then dead2 = dead2 + 1 end
    if rec.dead3 then dead3 = dead3 + 1 end
  end
  out.slots[res] = {amt = a, amtb = b, d = d, dead2 = dead2, dead3 = dead3}
end
local normal = prototypes.entity["crude-oil"].normal_resource_amount
for _, w in ipairs(P.wells) do
  if w.e.valid then
    local dx, dy = w.e.position.x - S.origin.x, w.e.position.y - S.origin.y
    out.wells[#out.wells + 1] = {math.floor(math.sqrt(dx * dx + dy * dy)), w.e.amount / normal}
  end
end
rcon.print(helpers.table_to_json(out))
"""


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def f3(xs, fmt="{:.0f}"):
    return "/".join(fmt.format(v) for v in (q(xs, 0.1), statistics.median(xs) if xs else float("nan"), q(xs, 0.9)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=2000)
    ap.add_argument("--ore-radius", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--instance-base", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = MacroSpec()
    kinds = {k.name: k.index for k in spec.kinds}
    maps = []
    done = 0
    while done < a.seeds:
        n = min(a.workers, a.seeds - done)
        backend = RealBackend(spec, n, instance_ids=[a.instance_base + i for i in range(n)],
                              seed=a.first_seed + 2 * done, cfg=RealConfig(executor={"ore_radius": a.ore_radius}))
        try:
            backend.reset(None)
            raw = backend.raw()
            for i in range(n):
                # "/sc __mod__ code" runs the code in that mod's Lua state (its `storage`)
                info = json.loads(backend.instances[i].command("/sc __factorio_rl_bridge__ " + LUA, timeout=120))
                rec = {"seed": a.first_seed + 2 * (done + i), "reset_info": backend.reset_info[i], "slots": info["slots"],
                       "wells": info["wells"],
                       "ore": {r: float(raw.ore[i, j]) for j, r in enumerate(RESOURCES)},
                       "spots_free": {r: int(raw.spots_free[i, j]) for j, r in enumerate(RESOURCES)},
                       "pole_need": {name: float(raw.pole_need[i, idx]) for name, idx in kinds.items()
                                     if name.startswith(("electric-mining-drill", "pumpjack")) or name in ("lab", "assembling-machine-1:iron-gear-wheel")}}
                maps.append(rec)
        finally:
            backend.close()
        done += n
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"ore_radius": a.ore_radius, "maps": maps}, indent=1))

    print(f"{len(maps)} maps, ore radius {a.ore_radius} tiles  (p10/median/p90 over maps)")
    print(f"{'resource':11s} {'slots':>12s} {'ore total k':>14s} {'ore/slot k':>12s} {'elec 5x5 k (per slot)':>22s} {'burner 2x2 k':>14s} {'burner/elec-share':>18s} {'first-drill poles':>18s}")
    for res in RESOURCES[:4]:
        slots = [len(m["slots"].get(res, {}).get("amt", [])) for m in maps]
        tot = [m["ore"][res] / 1e3 for m in maps]
        per = [m["ore"][res] / max(1, len(m["slots"].get(res, {}).get("amt", []))) / 1e3 for m in maps]
        amt = [statistics.mean(m["slots"][res]["amt"]) / 1e3 for m in maps if m["slots"].get(res, {}).get("amt")]
        amtb = [statistics.mean(m["slots"][res]["amtb"]) / 1e3 for m in maps if m["slots"].get(res, {}).get("amtb")]
        share = [statistics.mean(m["slots"][res]["amtb"]) / max(1.0, m["ore"][res] / max(1, len(m["slots"][res]["amt"])))
                 for m in maps if m["slots"].get(res, {}).get("amtb")]
        poles = [m["pole_need"][f"electric-mining-drill:{res}"] for m in maps]
        print(f"{res:11s} {f3(slots):>12s} {f3(tot):>14s} {f3(per, '{:.1f}'):>12s} {f3(amt, '{:.1f}'):>22s} {f3(amtb, '{:.2f}'):>14s} {f3(share, '{:.2f}'):>18s} {f3(poles):>18s}")
    wells = [len(m["wells"]) for m in maps]
    ysum = [sum(w[1] for w in m["wells"]) for m in maps]
    ymean = [statistics.mean(w[1] for w in m["wells"]) for m in maps if m["wells"]]
    dist = [min(w[0] for w in m["wells"]) for m in maps if m["wells"]]
    pj = [m["pole_need"]["pumpjack:crude-oil"] for m in maps]
    print(f"crude-oil: wells {f3(wells)}; mean yield per well {f3(ymean, '{:.2f}')}; summed yield {f3(ysum, '{:.1f}')}; "
          f"nearest well {f3(dist)} tiles; first-pumpjack poles {f3(pj)}")
    lab = [m["pole_need"]["lab"] for m in maps]
    print(f"poles for the first lab (no network yet): {f3(lab)}; trees listed: {f3([m['reset_info'].get('trees', 0) for m in maps])}")
    print("reset_info keys:", sorted(maps[0]["reset_info"].keys()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
