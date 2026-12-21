#!/usr/bin/env python3
"""Measure, on real maps, how many electric poles each SUCCESSIVE placement on a resource costs.

``scripts/slot_survey.py`` records the poles of the first placement on each resource, and the simulator gives every later
one a single pole.  On real maps the wells of a game lie in several fields: after the wells of the nearest field the next
pumpjack needs a new pole line, as long as the first or longer.  A policy trained in the simulator has never seen that,
and its real games stop at one or two pumpjacks (docs/PPO.md section 13).

For each seed the real executor surveys a fresh map, every technology and a stock of machines and poles are granted, a
small powered base is built (offshore pump, boiler, steam engine, laboratory), and then the placements are made one after
the other while the executor's own ``pole_need`` of the next one is recorded.  Two games per map:

* ``oil``: pumpjacks only, from the small base (the longest lines: nothing else has carried the network outwards);
* ``drills``: ``--drills`` electric drills on each ore first, as a factory has them by the time oil is researched, then
  the pumpjacks; the drills' own sequences are recorded too.

    .venv/bin/python scripts/pole_survey.py --seeds 32 --workers 8 --out runs/pole_survey.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.real_backend import RealBackend, RealConfig  # noqa: E402
from factorio_rl.spec import RESOURCES, MacroCodec, MacroSpec  # noqa: E402

WELLS_LUA = r"""
local S = storage.macro
local out = {}
local normal = prototypes.entity["crude-oil"].normal_resource_amount
for _, w in ipairs(S.P.wells) do
  if w.e.valid then
    out[#out + 1] = {math.floor(w.e.position.x - S.origin.x), math.floor(w.e.position.y - S.origin.y), w.e.amount / normal, w.used and 1 or 0}
  end
end
rcon.print(helpers.table_to_json(out))
"""
BASE = ("offshore-pump", "boiler", "steam-engine", "lab")
STOCK = {"offshore-pump": 2, "boiler": 4, "steam-engine": 8, "lab": 2, "coal": 2000, "small-electric-pole": 20000, "wooden-chest": 2000,
         "pumpjack": 200, "electric-mining-drill": 2000}
ORES = RESOURCES[:4]


def sequence(be: RealBackend, codec: MacroCodec, kind: str, limit: int, live: list[bool]) -> list[list[dict]]:
    """Place ``kind`` in every live env until no site is left (or ``limit`` placements); -> per env, one record per placement."""
    spec = be.spec
    k, act = spec.kind_index[kind], spec.encode_action("build", kind)
    pole = spec.item_index["small-electric-pole"]
    out: list[list[dict]] = [[] for _ in range(be.num_envs)]
    going = list(live)
    while any(going):
        raw = be.raw()
        mask = codec.action_mask(raw)
        actions = torch.full((be.num_envs,), spec.A_WAIT, dtype=torch.long)
        for i in range(be.num_envs):
            going[i] = going[i] and bool(mask[i, act]) and len(out[i]) < limit
            if going[i]:
                actions[i] = act
        if not any(going):
            break
        before = raw.stock[:, pole].clone()
        rej = list(be.rejected_actions)
        be.step(actions)
        after = be.raw()
        for i in range(be.num_envs):
            if going[i]:
                ok = be.rejected_actions[i] == rej[i]
                out[i].append({"need": int(raw.pole_need[i, k]), "used": int(before[i] - after.stock[i, pole]), "ok": ok,
                               "t": float(after.t[i])})
                going[i] = ok
    return out


def game(spec: MacroSpec, codec: MacroCodec, seeds: list[int], inst: list[int], ore_radius: int, drills: int, limit: int,
         executor: dict | None = None) -> list[dict]:
    """One game on each of ``seeds``: the base, ``drills`` electric drills per ore (0: none), then every pumpjack."""
    n = len(seeds)
    assert seeds == [seeds[0] + 2 * i for i in range(n)], "the envs of one backend play the maps seed, seed + 2, ..."
    be = RealBackend(spec, n, instance_ids=inst[:n], seed=seeds[0], cfg=RealConfig(reseed=False, executor={"ore_radius": ore_radius, **(executor or {})}))
    recs = []
    try:
        be.reset(None)
        assert list(be.map_seeds) == seeds
        live = [True] * n
        for i in range(n):
            be.cheat(i, items=STOCK, all_techs=True)
        for kind in BASE:
            raw = be.raw()
            mask = codec.action_mask(raw)
            act = spec.encode_action("build", kind)
            actions = torch.full((n,), spec.A_WAIT, dtype=torch.long)
            for i in range(n):
                live[i] = live[i] and bool(mask[i, act])
                if live[i]:
                    actions[i] = act
            be.step(actions)
        ore_seq = {}
        if drills:
            for res in ORES:
                ore_seq[res] = sequence(be, codec, f"electric-mining-drill:{res}", drills, live)
        raw = be.raw()
        machines = raw.machines.sum(1).tolist()
        oil = sequence(be, codec, "pumpjack:crude-oil", limit, live)
        for i in range(n):
            wells = json.loads(be.instances[i].command("/sc __factorio_rl_bridge__ " + WELLS_LUA, timeout=120))
            recs.append({"seed": seeds[i], "base_ok": live[i], "machines_before_oil": machines[i], "oil": oil[i],
                         "ores": {res: ore_seq[res][i] for res in ore_seq}, "wells": wells,
                         "spots_free_end": {r: int(be.raw().spots_free[i, j]) for j, r in enumerate(RESOURCES)},
                         "rejected": be.last_reject[i]})
    finally:
        be.close()
    return recs


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def f3(xs):
    return "/".join(f"{v:.0f}" for v in (q(xs, 0.1), statistics.median(xs), q(xs, 0.9))) if xs else "-"


def fields(seq: list[dict], long: int) -> list[int]:
    """Sizes of the runs of placements between two long lines (a need of at least ``long`` poles opens a new field)."""
    sizes: list[int] = []
    for r in seq:
        if r["need"] >= long or not sizes:
            sizes.append(0)
        sizes[-1] += 1
    return sizes


def report(maps: list[dict], long: int) -> None:
    for mode in ("oil", "drills"):
        rows = [m[mode] for m in maps if m.get(mode) and m[mode]["oil"]]
        if not rows:
            continue
        n_pj = [len(r["oil"]) for r in rows]
        first = [r["oil"][0]["need"] for r in rows]
        later = [x["need"] for r in rows for x in r["oil"][1:]]
        jumps = [x["need"] for r in rows for x in r["oil"][1:] if x["need"] >= long]
        fsz = [s for r in rows for s in fields(r["oil"], long)]
        nfields = [len(fields(r["oil"], long)) for r in rows]
        total = [sum(x["need"] for x in r["oil"]) for r in rows]
        print(f"== pumpjacks, game '{mode}' ({len(rows)} maps; p10/median/p90)")
        print(f"   pumpjacks placed {f3(n_pj)}; poles of the first {f3(first)}; of the later ones {f3(later)}")
        print(f"   later placements that need at least {long} poles: {len(jumps)} of {len(later)} ({len(jumps) / max(1, len(later)):.0%}), their need {f3(jumps)}")
        print(f"   fields per map {f3(nfields)}; pumpjacks per field {f3(fsz)}; poles for all pumpjacks of a map {f3(total)}")
        # the numbers SimConfig.oil_fields and oil_field_line are set from (docs/SIM.md section 4, issue 37)
        inside = [x for x in later if x < long]
        print(f"   maps by number of fields: {', '.join(f'{k}: {nfields.count(k)}' for k in sorted(set(nfields)))}; pumpjacks of the first field "
              f"{f3([fields(r['oil'], long)[0] for r in rows])}; a pumpjack inside a field {sum(inside) / max(1, len(inside)):.1f} poles on average")
        for k in (1, 2, 3, 4, 6, 8, 12):
            col = [r["oil"][k - 1]["need"] for r in rows if len(r["oil"]) >= k]
            if col:
                print(f"   pumpjack {k:2d}: need {f3(col)} (max {max(col)}, {sum(c >= long for c in col)} of {len(col)} maps at least {long})")
    rows = [m["drills"] for m in maps if m.get("drills")]
    for res in ORES:
        seqs = [r["ores"][res] for r in rows if r["ores"].get(res)]
        if not seqs:
            continue
        later = [x["need"] for s in seqs for x in s[1:]]
        jumps = [x for x in later if x >= long]
        print(f"== electric drills on {res} ({len(seqs)} maps): placed {f3([len(s) for s in seqs])}; first {f3([s[0]['need'] for s in seqs])}; "
              f"later {f3(later)} (max {max(later) if later else 0}); later ones needing at least {long}: {len(jumps)} of {len(later)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--seed-list", type=int, nargs="*", default=None, help="these map seeds instead of --seeds from --first-seed")
    ap.add_argument("--ore-radius", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--instance-base", type=int, default=10)
    ap.add_argument("--drills", type=int, default=30, help="electric drills per ore placed before the pumpjacks in the 'drills' game")
    ap.add_argument("--limit", type=int, default=64, help="at most this many pumpjacks per map")
    ap.add_argument("--min-wells", type=int, default=None,
                    help="the executor's min_wells: it widens its oil search until it knows this many wells (default: the executor's own, 8)")
    ap.add_argument("--long", type=int, default=20, help="a need of at least this many poles counts as a new pole line")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None, help="print the tables of a stored survey and stop")
    a = ap.parse_args()
    if a.report:
        report(json.loads(a.report.read_text())["maps"], a.long)
        return 0

    spec = MacroSpec()
    codec = MacroCodec(spec, "cpu")
    executor = {"min_wells": a.min_wells} if a.min_wells else None
    seeds = a.seed_list or [a.first_seed + 2 * i for i in range(a.seeds)]
    inst = [a.instance_base + i for i in range(a.workers)]
    maps = []
    step = 1 if a.seed_list else a.workers  # a list of seeds is played one map at a time (a backend's envs are seed, seed + 2, ...)
    for lo in range(0, len(seeds), step):
        chunk = seeds[lo:lo + step]
        oil = game(spec, codec, chunk, inst, a.ore_radius, 0, a.limit, executor)
        dr = game(spec, codec, chunk, inst, a.ore_radius, a.drills, a.limit, executor)
        for s, x, y in zip(chunk, oil, dr):
            maps.append({"seed": s, "oil": x, "drills": y})
        print(f"{len(maps)} of {len(seeds)} maps", flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps({"ore_radius": a.ore_radius, "drills": a.drills, "limit": a.limit, "executor": executor, "maps": maps}, indent=1))
    report(maps, a.long)
    return 0


if __name__ == "__main__":
    sys.exit(main())
