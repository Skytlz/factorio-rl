#!/usr/bin/env python3
"""Play the surrogate simulator with the scripted strategist and print what happened.

One episode per seed (each seed = one randomised map), all through ``MacroVecEnv`` so that the
strategist only ever sees ``RawObs`` + the action mask.  For the first ``--timeline`` seeds a
readable timeline is printed: technology completions, the first production of every item, the
machine park every half hour, the launch.  A summary table over all seeds follows.

    .venv/bin/python scripts/sim_scripted.py                      # 10 randomised maps
    .venv/bin/python scripts/sim_scripted.py --seeds 3 --timeline 3 --actions
    .venv/bin/python scripts/sim_scripted.py --deterministic --seeds 1
    # with enemies (MacroSpec(defence=True)): adds the threat timeline (pollution, evolution, attack groups, turrets,
    # kills, losses); --no-enemies plays the same maps peacefully, --no-defend switches the strategist's defence off,
    # --sim-cfg sets calibration parameters of the attack model by name
    .venv/bin/python scripts/sim_scripted.py --defence --seeds 10
    .venv/bin/python scripts/sim_scripted.py --defence --seeds 10 --no-enemies
    .venv/bin/python scripts/sim_scripted.py --defence --deterministic --seeds 1 --sim-cfg map_absorb=300 "turret_cover=(2,3)"
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.baselines import ScriptedConfig, ScriptedStrategist  # noqa: E402
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.sim import FactorySim, SimConfig  # noqa: E402
from factorio_rl.spec import RESOURCES, MacroCodec, MacroSpec  # noqa: E402


def hms(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Recorder:
    """Per-env timeline, filled from the RawObs after every step."""

    def __init__(self, spec: MacroSpec, snapshot_seconds: float):
        self.spec, self.every = spec, snapshot_seconds
        self.first_item: dict[str, float] = {}
        self.first_kind: dict[str, float] = {}
        self.tech: dict[str, float] = {}
        self.snapshots: list[dict] = []
        self.verbs: Counter = Counter()
        self.log: list[str] = []
        self.steps = 0
        self.machines_total = 0
        self.result: dict | None = None
        self._next = 0.0
        self.sim: FactorySim | None = None  # set by run(): the enemy side is read from the simulator
        self.turret_kinds = {int(k) for k in getattr(spec, "turret_kinds", [])}
        self.turrets_built = 0
        self.last: dict = {}  # the threat side at the last observation of the episode

    def action(self, t: float, a: int, why: str, keep_log: bool) -> None:
        verb, arg = self.spec.decode_action(a)
        self.verbs[verb] += 1
        self.steps += 1
        self.turrets_built += int(a - self.spec.build_slice.start in self.turret_kinds)
        if keep_log:
            self.log.append(f"{hms(t):>8s}  {self.spec.describe_action(a):48s} {why}")

    def observe(self, raw, e: int) -> None:
        spec = self.spec
        t = float(raw.t[e])
        produced = raw.produced[e].cpu().numpy()
        for i in np.nonzero(produced > 0)[0]:
            self.first_item.setdefault(spec.items[i], t)
        machines = raw.machines[e].cpu().numpy()
        self.machines_total = int(machines.sum())
        if self.turret_kinds:
            ammo = [int(i) for i in spec.ammo_idx]
            self.last = {"evolution": float(raw.evolution[e]), "kills": float(raw.kills[e]), "losses": float(raw.losses[e]),
                         "turrets": float(sum(machines[k] for k in self.turret_kinds)),
                         "magazines_used": float(raw.consumed[e, ammo].sum()),
                         "repair_packs_used": float(raw.consumed[e, spec.repair_idx]) if spec.repair_idx >= 0 else 0.0}
        for k in np.nonzero(machines > 0)[0]:
            self.first_kind.setdefault(spec.kinds[k].name, t)
        for ti in np.nonzero(raw.tech_done[e].cpu().numpy())[0]:
            self.tech.setdefault(spec.techs[ti], t)
        while t >= self._next:
            self.snapshots.append(self.snapshot(raw, e, machines))
            self._next += self.every

    def snapshot(self, raw, e: int, machines: np.ndarray) -> dict:
        spec = self.spec
        by_type = Counter()
        for k in np.nonzero(machines)[0]:
            by_type[spec.kinds[k].machine] += int(machines[k])
        threat = {}
        if self.sim is not None and self.sim.threat is not None:
            st = self.sim.threat.stats()
            threat = {k: float(st[k][e]) for k in ("pollution_per_min", "emitted", "cloud", "nest_absorbed", "waves", "last_wave", "attackers")}
            threat["held"] = float(st["held"][e].sum())
        return {"t": float(raw.t[e]), "threat": {**threat, **self.last}, "machines": dict(by_type), "total": int(machines.sum()),
                "working": float(raw.working[e].sum()), "techs": int(raw.tech_done[e].sum()),
                "power_mw": float(raw.power_cap[e]) / 1e6, "demand_mw": float(raw.power_demand[e]) / 1e6,
                "sat": float(raw.power_sat[e]), "rocket_parts": float(raw.rocket_parts[e]),
                "science": {p.replace("-science-pack", ""): float(raw.consumed[e, spec.item_index[p]]) for p in spec.science_packs}}


def print_timeline(spec: MacroSpec, sim: FactorySim, seed: int, e: int, rec: Recorder, map_info: dict, show_actions: bool) -> None:
    print(f"\n================ seed {seed} ================")
    print("map: " + ", ".join(f"{k} {v}" for k, v in map_info.items()))
    if show_actions:
        print("-- actions")
        print("\n".join(rec.log))
    print("-- technologies (game time of completion)")
    for name, t in sorted(rec.tech.items(), key=lambda kv: kv[1]):
        print(f"  {hms(t):>8s}  {name}")
    missing = [t for t in spec.techs if t not in rec.tech]
    if missing:
        print(f"  never: {', '.join(missing)}")
    print("-- first production of every item")
    line = []
    for name, t in sorted(rec.first_item.items(), key=lambda kv: kv[1]):
        line.append(f"{hms(t)} {name}")
    for i in range(0, len(line), 4):
        print("  " + "   ".join(f"{x:38s}" for x in line[i:i + 4]).rstrip())
    never = [n for n in spec.items if n not in rec.first_item]
    if never:
        print(f"  never produced: {', '.join(never)}")
    print("-- machine park over time")
    types = [m for m in spec.mtype_names if any(m in s["machines"] for s in rec.snapshots)]
    short = {"burner-mining-drill": "b.drill", "electric-mining-drill": "e.drill", "pumpjack": "pumpjk", "offshore-pump": "pump",
             "steam-engine": "engine", "stone-furnace": "st.furn", "steel-furnace": "sl.furn", "electric-furnace": "el.furn",
             "assembling-machine-1": "asm1", "assembling-machine-2": "asm2", "chemical-plant": "chem", "oil-refinery": "refin",
             "rocket-silo": "silo"}
    print("      time  " + " ".join(f"{short.get(m, m)[:7]:>7s}" for m in types) + "   total  busy  techs  MW cap/dem   sat  parts  packs consumed (" + "/".join(
        p.replace("-science-pack", "")[:4] for p in spec.science_packs) + ")")
    for s in rec.snapshots:
        print(f"  {hms(s['t']):>8s}  " + " ".join(f"{s['machines'].get(m, 0):7d}" for m in types)
              + f"  {s['total']:6d} {s['working']:5.0f} {s['techs']:6d}  {s['power_mw']:5.1f}/{s['demand_mw']:5.1f}  {s['sat']:4.2f}  {s['rocket_parts']:5.1f}  "
              + "/".join(f"{s['science'][p.replace('-science-pack', '')]:.0f}" for p in spec.science_packs))
    if any(s["threat"] for s in rec.snapshots):
        print("-- threat (pollution per minute now / emitted so far; attack groups: number, pollution worth of the last one, of the attackers "
              "at the factory now; magazines in the turrets / used)")
        print("      time  poll/min   emitted  evolution  groups  last  present   kills  losses  turrets  mags in/used  repairs")
        for s in rec.snapshots:
            x = s["threat"]
            g = lambda k: x.get(k, 0.0)
            print(f"  {hms(s['t']):>8s}  {g('pollution_per_min'):8.0f} {g('emitted'):9.0f}  {g('evolution'):9.3f}  {g('waves'):6.0f} {g('last_wave'):5.0f}  "
                  f"{g('attackers'):7.1f}  {g('kills'):6.0f}  {g('losses'):6.0f}  {g('turrets'):7.0f}  {g('held'):5.0f}/{g('magazines_used'):<6.0f}  {g('repair_packs_used'):6.0f}")
    r = rec.result or {}
    print(f"-- result: {'LAUNCHED' if r.get('launched') else 'no launch'} after {hms(r.get('game_hours', 0) * 3600)} game time, {rec.steps} decisions "
          f"({', '.join(f'{v} {k}' for k, v in rec.verbs.most_common())}), return {r.get('return', float('nan')):.1f}")


def run(spec: MacroSpec, seeds: list[int], sim_cfg: SimConfig, cfg: ScriptedConfig, device: str, max_hours: float, max_steps: int,
        snapshot_minutes: float = 30.0, keep_log: bool = False, progress: bool = False):
    """One episode per seed.  -> (recorders, map descriptions, the simulators)."""
    n = len(seeds)
    codec = MacroCodec(spec, device)
    # one simulator per seed (so that every seed is one reproducible map), stepped as one batch each
    sims = [FactorySim(spec, 1, device, sim_cfg, seed=s, codec=codec) for s in seeds]
    envs = [MacroVecEnv(sim, codec, EnvConfig(max_game_seconds=max_hours * 3600.0, max_steps=max_steps)) for sim in sims]
    agent = ScriptedStrategist(spec, cfg)
    recs = [Recorder(spec, snapshot_minutes * 60.0) for _ in seeds]
    maps = []
    t0 = time.time()
    for i, (env, rec, sim) in enumerate(zip(envs, recs, sims)):
        rec.sim = sim
        agent.reset()
        obs, mask = env.reset()
        raw = env.raw  # the map of this episode (every reset draws a new one)
        maps.append({name: (f"{float(raw.ore[0, r]) / 1e3:.0f}k ore/{int(raw.spots_free[0, r])} spots/{int(sim.pole_len[0, r])} poles"
                            if name != "crude-oil" else
                            f"{int(raw.spots_free[0, r])} wells x {float(sim.oil_yield[0]):.2f} = {float(raw.ore[0, r]):.1f} yield/{int(sim.pole_len[0, r])} poles")
                     for r, name in enumerate(RESOURCES)})
        rec.observe(env.raw, 0)
        while rec.result is None:
            a = agent.act(env.raw, mask)
            rec.action(float(env.raw.t[0]), int(a[0]), agent.reason(0), keep_log)
            before = env.raw
            obs, mask, reward, done, info = env.step(a)
            if bool(done[0]):
                rec.result = info["episodes"][0]
                # the env has been reset already; the last state of the episode is in the simulator no more,
                # but everything the timeline needs was observed one step earlier or is in the summary
                if rec.result["launched"]:
                    rec.tech.setdefault("(rocket launched)", rec.result["game_hours"] * 3600.0)
            else:
                rec.observe(env.raw, 0)
        if progress:
            r = rec.result
            print(f"  seed {seeds[i]}: {'launched' if r['launched'] else 'NO LAUNCH'} at {hms(r['game_hours'] * 3600)} after {rec.steps} decisions "
                  f"({time.time() - t0:.0f} s wall)", flush=True)
    return recs, maps, sims


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seeds", type=int, default=10, help="number of maps (seeds first-seed .. first-seed + n - 1)")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--timeline", type=int, default=1, help="print the full timeline of this many seeds")
    p.add_argument("--actions", action="store_true", help="include every decision in the timeline")
    p.add_argument("--deterministic", action="store_true", help="the median map of SimConfig.deterministic()")
    p.add_argument("--max-hours", type=float, default=12.0, help="episode limit in game hours (EnvConfig default: 12)")
    p.add_argument("--max-steps", type=int, default=None, help="episode limit in decisions (default: 5000 as in EnvConfig; 12000 with --defence)")
    p.add_argument("--defence", action="store_true", help="MacroSpec(defence=True): enemies, turrets, ammunition; adds the threat timeline")
    p.add_argument("--no-enemies", action="store_true", help="--defence without the attack model (SimConfig.enemies=False): the same maps, peaceful")
    p.add_argument("--no-defend", action="store_true", help="--defence with the strategist's defence policy switched off (ScriptedConfig.defend=False)")
    p.add_argument("--sim-cfg", nargs="*", default=[], metavar="KEY=VALUE", help="SimConfig fields, e.g. calibration parameters of the attack model")
    p.add_argument("--snapshot-minutes", type=float, default=30.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None, help="write the per-seed results to this file")
    args = p.parse_args()

    spec = MacroSpec(defence=args.defence)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    if args.max_steps is None:
        args.max_steps = 12000 if args.defence else 5000
    over = {k.strip().replace("-", "_"): ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in args.sim_cfg)}
    if args.no_enemies:
        over["enemies"] = False
    sim_cfg = SimConfig.deterministic(**over) if args.deterministic else SimConfig(**over)
    enemies = args.defence and sim_cfg.enemies
    print(f"{spec.summary()}\nscripted strategist on {'the deterministic map' if args.deterministic else 'randomised maps'}"
          f"{' with enemies' if enemies else ''}{' (not defending)' if args.defence and args.no_defend else ''}, "
          f"limits: {args.max_hours:g} game hours, {args.max_steps} decisions")
    recs, maps, _ = run(spec, seeds, sim_cfg, ScriptedConfig(defend=not args.no_defend), args.device, args.max_hours, args.max_steps,
                        args.snapshot_minutes, keep_log=args.actions, progress=True)
    for i in range(min(args.timeline, len(seeds))):
        print_timeline(spec, None, seeds[i], 0, recs[i], maps[i], args.actions)

    print("\n================ summary ================")
    print(f"{'seed':>4s} {'launched':>8s} {'game time':>9s} {'decisions':>9s} {'techs':>5s} {'parts':>6s} {'machines':>8s}   map (iron | copper | coal | stone | oil)")
    rows = []
    for seed, rec, mp in zip(seeds, recs, maps):
        r = rec.result
        rows.append({"seed": seed, "launched": bool(r["launched"]), "game_hours": r["game_hours"], "decisions": rec.steps,
                     "techs": r["techs"], "rocket_parts": r["rocket_parts"], "machines": rec.machines_total, "map": mp,
                     "return": r["return"], "verbs": dict(rec.verbs), "tech_times": rec.tech,
                     "turrets_built": rec.turrets_built, **rec.last})
        print(f"{seed:4d} {'yes' if r['launched'] else 'NO':>8s} {hms(r['game_hours'] * 3600):>9s} {rec.steps:9d} {r['techs']:5d} {r['rocket_parts']:6.1f} "
              f"{rec.machines_total:8d}   " + " | ".join(mp[n].split('/')[0] for n in RESOURCES))
    won = [r for r in rows if r["launched"]]
    print(f"\nlaunched: {len(won)} of {len(rows)}")
    if won:
        h = np.array([r["game_hours"] for r in won])
        d = np.array([r["decisions"] for r in won])
        q = lambda x, p: float(np.percentile(x, p))
        print(f"game time of the launch (h): min {h.min():.2f}  p10 {q(h, 10):.2f}  median {np.median(h):.2f}  mean {h.mean():.2f}  p90 {q(h, 90):.2f}  max {h.max():.2f}")
        print(f"decisions until the launch:  min {d.min()}  p10 {q(d, 10):.0f}  median {int(np.median(d))}  mean {d.mean():.0f}  p90 {q(d, 90):.0f}  max {d.max()}")
    if args.defence:
        med = lambda k: float(np.median([r.get(k, 0.0) for r in rows]))
        print(f"defence (median over all seeds): machines lost {med('losses'):.0f}, enemies killed {med('kills'):.0f}, turrets built "
              f"{med('turrets_built'):.0f} (standing at the end {med('turrets'):.0f}), magazines used {med('magazines_used'):.0f}, "
              f"repair packs used {med('repair_packs_used'):.0f}, evolution at the end {med('evolution'):.2f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
