#!/usr/bin/env python3
"""Throughput of the skill-level ("micro") environment on real Factorio servers.

Measures episodes/s and env-steps/s (time spent inside ``MicroVecEnv.step`` only - the policy
is not timed) versus the number of arenas per server and the number of servers, for two loads:

* ``random``  - uniformly random valid placements: almost every arena ends up with idle
  machines (the regime at the start of training);
* ``working`` - every arena gets a correct layout (the scripted oracle's actions for one
  fixed ore patch, replicated): every drill and furnace runs for the whole evaluation window
  (the regime at the end of training, the most expensive one for the game).

    .venv/bin/python scripts/micro_bench.py                          # default sweep
    .venv/bin/python scripts/micro_bench.py --arenas 256 --instances 4 --loads working
    .venv/bin/python scripts/micro_bench.py --level 2 --eval-ticks 1200 --json runs/micro_bench.json

Uses Factorio instance ids 30.. (one per server).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.micro_env import (  # noqa: E402
    MicroConfig, MicroVecEnv, ScriptedOracle, exit_on_sigterm, random_valid_actions, sample_patches,
)


def bench(level: int, arenas: int, instances: int, load: str, batches: int, eval_ticks: int, first_id: int,
          single_thread_update: bool = True) -> dict:
    cfg = MicroConfig(level=level, arenas_per_instance=arenas, instance_ids=tuple(range(first_id, first_id + instances)),
                      eval_ticks=eval_ticks, seed=0, single_thread_update=single_thread_update)
    t0 = time.perf_counter()
    with MicroVecEnv(cfg) as env:
        startup = time.perf_counter() - t0
        spec, N = env.spec, env.num_envs
        gen = torch.Generator().manual_seed(0)
        if load == "working":
            # one fixed patch everywhere, so that the oracle has to be asked only once per step
            patch = sample_patches(np.random.default_rng(3), 1, spec.size, cfg.patch_radius)[0]
            env.patch_fn = lambda rng, n: np.broadcast_to(patch, (n, spec.H, spec.W))
            oracle = ScriptedOracle(spec)
            policy = lambda obs, mask: oracle.act(obs[:1], mask[:1]).expand(N).clone()
        elif load == "random":
            policy = lambda obs, mask: random_valid_actions(mask, gen)
        else:
            raise ValueError(load)

        obs, mask = env.reset()
        plates: list[float] = []

        def run(n_batches: int) -> None:
            nonlocal obs, mask
            done = 0
            while done < n_batches:
                obs, mask, _, _, info = env.step(policy(obs, mask))
                if info["episodes"]:
                    done += 1
                    plates.extend(e["plates"] for e in info["episodes"])

        run(1)  # warm-up: lets the servers' UPS estimates settle on this load
        plates.clear()
        for k in env.timing:
            env.timing[k] = 0.0
        cpu0, t0 = os.times(), time.perf_counter()
        run(batches)
        total_wall = time.perf_counter() - t0
        cpu1 = os.times()
        tm = dict(env.timing)
        episodes = batches * N
        steps = episodes * env.placement_steps
        return {
            "level": level, "arenas_per_instance": arenas, "instances": instances, "num_envs": N, "load": load,
            "eval_ticks": eval_ticks, "placement_steps": env.placement_steps, "batches": batches,
            "episodes": episodes, "env_seconds": tm["wall"],
            "episodes_per_s": episodes / tm["wall"], "steps_per_s": steps / tm["wall"],
            "eval_ups": eval_ticks * batches / tm["eval"] if tm["eval"] > 0 else float("nan"),
            "arena_ticks_per_s": eval_ticks * episodes / tm["wall"],
            "frac_eval": tm["eval"] / tm["wall"], "frac_step_rcon": tm["step_rcon"] / tm["wall"],
            "frac_reset": tm["reset_rcon"] / tm["wall"], "frac_collect": tm["collect"] / tm["wall"],
            "ms_step_rcon": 1e3 * tm["step_rcon"] / (batches * env.placement_steps),
            "ms_reset": 1e3 * tm["reset_rcon"] / batches, "ms_eval": 1e3 * tm["eval"] / batches,
            "policy_seconds": total_wall - tm["wall"],
            "python_cpu_s": (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system),
            "plates_mean": float(np.mean(plates)), "startup_s": startup,
            "loadavg_1m": os.getloadavg()[0],
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--arenas", type=int, nargs="+", default=[64, 256, 1024], help="arenas per server")
    p.add_argument("--instances", type=int, nargs="+", default=[1, 2, 4], help="number of servers")
    p.add_argument("--loads", nargs="+", default=["random", "working"], choices=["random", "working"])
    p.add_argument("--eval-ticks", type=int, default=3600)
    p.add_argument("--min-episodes", type=int, default=4096, help="measure at least this many episodes per configuration")
    p.add_argument("--min-batches", type=int, default=4)
    p.add_argument("--first-id", type=int, default=30, help="first Factorio instance id (30-49 are reserved for micro)")
    p.add_argument("--multi-thread-update", action="store_true", help="leave the game's update thread pool at its default")
    p.add_argument("--json", default=None, help="write the results to this file")
    args = p.parse_args()
    exit_on_sigterm()
    torch.set_num_threads(1)  # the policy is not what is measured; keep its idle worker threads off the servers' cores
    results = []
    print(f"level {args.level}, evaluation window {args.eval_ticks} ticks; host load average {os.getloadavg()[0]:.1f}")
    print(f"{'load':8} {'inst':>4} {'arenas':>6} {'envs':>6} | {'episodes/s':>10} {'steps/s':>9} {'eval UPS':>9} | "
          f"{'eval':>5} {'step':>5} {'reset':>5} | {'ms/step':>7} {'ms/reset':>8} {'ms/eval':>8} | plates")
    for load in args.loads:
        for instances in args.instances:
            for arenas in args.arenas:
                n = arenas * instances
                batches = max(args.min_batches, -(-args.min_episodes // n))
                r = bench(args.level, arenas, instances, load, batches, args.eval_ticks, args.first_id,
                          single_thread_update=not args.multi_thread_update)
                results.append(r)
                print(f"{load:8} {instances:4d} {arenas:6d} {n:6d} | {r['episodes_per_s']:10.0f} {r['steps_per_s']:9.0f} {r['eval_ups']:9.0f} | "
                      f"{r['frac_eval']:5.0%} {r['frac_step_rcon']:5.0%} {r['frac_reset']:5.0%} | {r['ms_step_rcon']:7.2f} {r['ms_reset']:8.2f} "
                      f"{r['ms_eval']:8.1f} | {r['plates_mean']:.2f}", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
