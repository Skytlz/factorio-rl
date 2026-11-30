#!/usr/bin/env python3
"""Reference scores of the skill-level ("micro") environment in the real game.

For every level: the scripted oracle (the maximum a layout can achieve, and proof that the
real mechanics work) and the uniformly random valid-action policy (the floor a learner
starts from).

    .venv/bin/python scripts/micro_baselines.py                          # levels 1-3
    .venv/bin/python scripts/micro_baselines.py --levels 1 --episodes 16384 --json runs/micro_baselines.json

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
from factorio_rl.envs.micro_env import (  # noqa: E402
    MicroConfig, MicroVecEnv, ScriptedOracle, exit_on_sigterm, expected_plates, random_valid_actions, run_policy, summarize,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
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
    for level in args.levels:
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
