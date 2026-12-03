#!/usr/bin/env python3
"""Reference scores of the skill-level ("micro") environment in the real game.

For every level: the scripted oracle (the maximum a layout can achieve, and proof that the
real mechanics work) and the uniformly random valid-action policy (the floor a learner
starts from).

    .venv/bin/python scripts/micro_baselines.py                          # levels 1-3
    .venv/bin/python scripts/micro_baselines.py --levels 1 --episodes 16384 --json runs/micro_baselines.json

The curriculum levels of the arena engine (docs/MICRO_ORACLES.md): ORACLE ONLY scripted oracle and the official random policy per level,
success counted with ``level.success`` (at or above floor(ideal) - 1), unassisted episodes only:

    .venv/bin/python scripts/micro_baselines.py --arena-levels level-3u level-4 level-5 level-7 level-8a level-8b level-9 \\
        --oracle-arenas 2048 --random-arenas 16384 --json runs/micro_baselines_arena.json

Uses Factorio instance ids 30.. (one per server).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs import micro_oracles as MO  # noqa: E402
from factorio_rl.envs.micro_oracles import wilson  # noqa: E402
from factorio_rl.envs.micro_env import (  # noqa: E402
    MicroConfig, MicroVecEnv, ScriptedOracle, exit_on_sigterm, expected_plates, random_valid_actions, run_policy, summarize,
)


def _pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:8.4%} (95% CI {lo:.4%} to {hi:.4%})"


def _dist(values: np.ndarray) -> dict:
    u, c = np.unique(values, return_counts=True)
    return {str(float(k)): int(v) for k, v in zip(u, c)}


def run_arena_level(name: str, args) -> list[dict]:
    """ORACLE ONLY oracle and the random policy of one curriculum level; success is ``level.success`` (floor(ideal) - 1), k=None."""
    import factorio_rl.envs.micro_levels  # noqa: F401  (registers the levels)
    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv, make_level
    kw = {"compute_solutions": True} if name == "level-3u" else {}
    level = make_level(name, **kw)
    ids = tuple(range(args.first_id, args.first_id + args.instances))
    out = []
    with ArenaVecEnv(level, ArenaConfig(instance_ids=ids, arenas_per_instance=args.arenas, seed=args.seed)) as env:
        spec = env.spec
        gate = getattr(level, "gate_ready", True)
        print(f"\n{spec.summary()}\n  {MO.ORACLE_ONLY}\n  ideal {level.ideal:.3f}"
              + (f", success at or above {level.success_floor}" if gate else ", NOT gate-ready (reward cannot see the boiler): no success rate"))
        okw = {"hop_cost": args.hop_cost} if name == "level-9" else {}
        policies = {"oracle": (MO.make_oracle(spec, **okw), args.oracle_arenas), "random": (MO.RandomPolicy(spec, seed=args.seed + 1), args.random_arenas)}
        for pname, (act, n) in policies.items():
            rec = None
            if pname == "oracle" and args.demos:
                rec = MO.DemoRecorder(spec, Path(args.demos) / name)
            res = MO.run_batches(env, act, n, seed=args.seed + 1, compare=args.compare and pname == "oracle", recorder=rec)
            if rec is not None:
                while rec.steps_written < args.demo_steps:
                    MO.run_batches(env, act, env.num_envs, seed=args.seed + 1000 + rec.shards, recorder=rec)
            v, N = res["value"], res["n"]
            s = {"kind": "arena", "level": name, "policy": pname, "label": MO.ORACLE_ONLY if pname == "oracle" else "random policy",
                 "episodes": N, "value_mean": float(v.mean()), "value_min": float(v.min()), "value_max": float(v.max()),
                 "ideal": float(level.ideal), "invalid_mean": float(res["invalid"].mean()), "invalid_total": int(res["invalid"].sum()),
                 "placed_mean": float(res["placed"].mean()), "removed_mean": float(res["removed"].mean()), "seconds": res["seconds"],
                 "plan_seconds": res["plan_seconds"], "episodes_per_s": N / res["seconds"], "value_distribution": _dist(v),
                 "success_floor": level.success_floor if gate else None, "gate_ready": gate, "batches": res["rounds"], "seed": args.seed + 1,
                 "arenas_per_batch": env.num_envs}
            if res["success"] is not None:
                k = int(res["success"].sum())
                s["success"], s["success_rate"] = k, k / N
                s["success_ci95"] = list(wilson(k, N))
            if pname == "random":
                s["definition"] = MO.RandomPolicy.__doc__.split("\n\n")[0]
            if res["fuel"] is not None:
                s["furnace_fuelled_rate"], s["boiler_fuelled_rate"] = float(res["fuel"][:, 0].mean()), float(res["fuel"][:, 1].mean())
            if res["plan_len"] is not None:
                s["plan_len_mean"] = float(res["plan_len"].mean())
                bad = [(i, res["reasons"][i], float(v[i])) for i in range(N) if res["reasons"][i] or (res["success"] is not None and not res["success"][i])]
                s["failures"] = [{"arena": i, "reason": why, "value": val} for i, why, val in bad[:200]]
                s["failures_total"] = len(bad)
                s["notes"] = sorted({x for x in res["notes"] if x})
            if res["gen_len"] is not None:
                s["generator_len_mean"] = float(res["gen_len"].mean())
                if res["shortest"].min() >= 0:
                    s["shortest_run_mean"] = float(res["shortest"].mean())
            succ = f"success {_pct(s['success'], N)}" if "success" in s else "success n/a (not gate-ready)"
            print(f"  {pname:6s}: value mean {v.mean():7.3f} (min {v.min():.0f}, max {v.max():.0f}, ideal {level.ideal:.2f}) | {succ} | invalid actions "
                  f"{s['invalid_total']} | placed {s['placed_mean']:.2f}/episode | {N} episodes in {res['seconds']:.1f} s "
                  f"({s['episodes_per_s']:.1f} episodes/s, oracle planning {res['plan_seconds']:.1f} s)")
            print(f"          values: {s['value_distribution']}")
            if "furnace_fuelled_rate" in s:
                print(f"          fuel_report (diagnostic, NOT a gate): furnace fuelled {s['furnace_fuelled_rate']:.3%}, boiler fuelled {s['boiler_fuelled_rate']:.3%}")
            if "failures_total" in s:
                print(f"          oracle failures: {s['failures_total']}" + "".join(f"\n            arena {f['arena']}: value {f['value']:.0f}, {f['reason'] or 'planned, but the level did not succeed'}" for f in s["failures"][:20]))
                if s["notes"]:
                    print(f"          notes: {s['notes']}")
            if "generator_len_mean" in s:
                print(f"          placements: oracle {s['plan_len_mean']:.2f} | generator's solution {s['generator_len_mean']:.2f}"
                      + (f" | level.shortest_runs {s['shortest_run_mean']:.2f}" + (" (belts only: the drill is one more placement)" if name == "level-7" else "") if "shortest_run_mean" in s else ""))
            if rec is not None:
                print(f"          demonstrations: {rec.steps_written} steps, {rec.episodes_written} episodes in {rec.shards} shards under {Path(args.demos) / name}")
            out.append(s)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--levels", type=int, nargs="+", default=None, help="old levels 1-3 (default 1 2 3 unless --arena-levels is given)")
    p.add_argument("--arena-levels", nargs="+", default=[], help="curriculum levels by name, e.g. level-4 level-8a (ORACLE ONLY oracle + random)")
    p.add_argument("--oracle-arenas", type=int, default=2048, help="arena levels: oracle episodes per level (whole batches)")
    p.add_argument("--random-arenas", type=int, default=16384, help="arena levels: random-policy episodes per level (whole batches)")
    p.add_argument("--hop-cost", type=int, default=1, help="level 9 oracle: cost of an underground hop (1: fewest placements)")
    p.add_argument("--compare", action="store_true", help="arena levels: also the generator's solution length and level.shortest_runs per arena")
    p.add_argument("--demos", default=None, help="arena levels: write oracle demonstrations to DIR/<level>/ (ORACLE ONLY)")
    p.add_argument("--demo-steps", type=int, default=100000)
    p.add_argument("--episodes", type=int, default=4096, help="oracle episodes per level")
    p.add_argument("--random-episodes", type=int, default=65536, help="random-policy episodes per level (successes are rare)")
    p.add_argument("--arenas", type=int, default=256, help="arenas per server")
    p.add_argument("--instances", type=int, default=4)
    p.add_argument("--first-id", type=int, default=30)
    p.add_argument("--eval-ticks", type=int, default=3600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None)
    args = p.parse_args()
    exit_on_sigterm()
    results = []
    for name in args.arena_levels:
        results += run_arena_level(name, args)
    for level in (args.levels if args.levels is not None else ([] if args.arena_levels else [1, 2, 3])):
        cfg = MicroConfig(level=level, arenas_per_instance=args.arenas, eval_ticks=args.eval_ticks, seed=args.seed,
                          instance_ids=tuple(range(args.first_id, args.first_id + args.instances)))
        with MicroVecEnv(cfg) as env:
            spec = env.spec
            chain = expected_plates(cfg.eval_ticks, via_inserter=env.reward_source == "stored")
            full = chain * env.max_chains
            print(f"\n{spec.summary()}\n  one complete chain yields {chain} plates in {cfg.eval_ticks} ticks; "
                  f"the inventory allows {env.max_chains} chain(s) = {full} plates")
            gen = torch.Generator().manual_seed(args.seed)
            policies = {
                "oracle": (ScriptedOracle(spec).act, args.episodes),
                "random": (lambda obs, mask: random_valid_actions(mask, gen), args.random_episodes),
            }
            for name, (act, n) in policies.items():
                t0 = time.perf_counter()
                eps = run_policy(env, act, n, seed=args.seed + 1)
                s = summarize(eps, full=full)
                plates = np.array([e["plates"] for e in eps])
                s.update(level=level, policy=name, eval_ticks=cfg.eval_ticks, chain_plates=chain, full_plates=full,
                         one_chain_rate=float((plates >= chain).mean()), seconds=time.perf_counter() - t0,
                         histogram={str(int(k)): int(v) for k, v in zip(*np.unique(plates, return_counts=True))})
                results.append(s)
                print(f"  {name:6s}: {s['plates_mean']:7.3f} plates/episode (return {s['return_mean']:.4f}), max {s['plates_max']:.0f}, "
                      f"min {s['plates_min']:.0f} | all chains {s['full_rate']:8.3%} | >= 1 chain {s['one_chain_rate']:8.3%} | "
                      f"any plate {s['any_rate']:8.3%} | drills on ore {s['drills_on_ore_mean']:.3f} | placed {s['placed_mean']:.2f} "
                      f"| {s['episodes']} episodes in {s['seconds']:.1f} s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
