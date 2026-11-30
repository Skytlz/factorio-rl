#!/usr/bin/env python3
"""Throughput of the surrogate simulator: env-steps per second.

For every (device, num_envs) pair two numbers are measured with uniformly random *valid* actions:

  (a) sim   - ``FactorySim.step`` + ``FactorySim.raw`` alone (the mask that picks the actions and
              the sampling are not timed);
  (b) full  - the whole ``MacroVecEnv.step`` (simulator + mask + observation encoding + reward +
              episode bookkeeping + auto-reset), again without the action sampling; "loop" adds
              the sampling (``torch.multinomial`` on the device).

Two scenarios: ``start`` (episodes from the freeplay start; a random policy stays in the early
game) and ``rich`` (mid-game factories of ~100 machines with most technologies; every action type
occurs).  ``--profile`` prints where the time of one configuration goes.

    .venv/bin/python scripts/sim_bench.py                       # the full table
    .venv/bin/python scripts/sim_bench.py --devices cuda --envs 4096 --profile
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.sim import FactorySim, SimConfig  # noqa: E402
from factorio_rl.spec import MacroCodec, MacroSpec  # noqa: E402


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def rich_state(sim: FactorySim, seed: int = 0) -> None:
    """Mid-game factories: most technologies, a few machines of most kinds, stock of everything."""
    spec, B, dev = sim.spec, sim.num_envs, sim.device
    g = torch.Generator().manual_seed(seed)
    sim.tech_done[:] = (torch.rand(B, spec.n_techs, generator=g) < 0.9).to(dev)
    m = torch.floor(torch.rand(B, spec.n_kinds, generator=g) * 3.0)
    m[:, torch.as_tensor(spec.silo_kinds)] = 0.0
    sim.machines[:] = m.to(dev)
    sim.refill_reach()  # every drill stands on a fresh slot
    sim.stock[:] = torch.floor(torch.rand(B, spec.n_items, generator=g) * 80.0).to(dev)
    sim.stock[:, spec.item_index["coal"]] = 300.0


def make_env(spec: MacroSpec, device: torch.device, n: int, scenario: str, seed: int = 0):
    codec = MacroCodec(spec, device)
    sim = FactorySim(spec, n, device, SimConfig(), seed=seed, codec=codec)
    # the rich scenario never resets (a reset would fall back to the start state)
    cfg = EnvConfig() if scenario == "start" else EnvConfig(max_steps=10**9, max_game_seconds=1e12)
    env = MacroVecEnv(sim, codec, cfg)
    obs, mask = env.reset()
    if scenario == "rich":
        rich_state(sim, seed)
        env._raw = sim.raw()
        env._state = codec.init_state(env._raw)
        obs, mask = env._observe()
    return env, sim, codec, mask


def sample(mask: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return torch.multinomial(mask.float(), 1, generator=gen)[:, 0]


def bench(spec: MacroSpec, device: torch.device, n: int, scenario: str, steps: int, warmup: int) -> dict:
    gen = torch.Generator(device=device).manual_seed(0)
    # ---- (b) full MacroVecEnv.step
    env, sim, codec, mask = make_env(spec, device, n, scenario)
    for _ in range(warmup):
        _, mask, _, _, _ = env.step(sample(mask, gen))
    sync(device)
    t_step = 0.0
    t0 = time.perf_counter()
    wait_long = 0
    for _ in range(steps):
        a = sample(mask, gen)
        sync(device)
        t1 = time.perf_counter()
        _, mask, _, _, _ = env.step(a)
        sync(device)
        t_step += time.perf_counter() - t1
        wait_long += int((a == spec.A_WAIT_LONG).sum())
    t_loop = time.perf_counter() - t0
    assert int(sim.invalid_count.sum()) == 0
    # ---- (a) FactorySim.step + raw alone, on a fresh copy of the same scenario
    env, sim, codec, mask = make_env(spec, device, n, scenario)
    raw = sim.raw()
    for _ in range(warmup):
        sim.step(sample(codec.action_mask(raw), gen))
        raw = sim.raw()
    sync(device)
    t_sim = 0.0
    for _ in range(steps):
        a = sample(codec.action_mask(raw), gen)
        sync(device)
        t1 = time.perf_counter()
        sim.step(a)
        raw = sim.raw()
        sync(device)
        t_sim += time.perf_counter() - t1
    return {"device": device.type, "num_envs": n, "scenario": scenario, "steps": steps,
            "sim_sps": n * steps / t_sim, "full_sps": n * steps / t_step, "loop_sps": n * steps / t_loop,
            "sim_ms": 1e3 * t_sim / steps, "full_ms": 1e3 * t_step / steps, "wait_long_share": wait_long / (n * steps)}


def profile(spec: MacroSpec, device: torch.device, n: int, scenario: str, steps: int, warmup: int) -> None:
    """Wall time per phase of one vector step (synchronising after every phase, which adds a little)."""
    gen = torch.Generator(device=device).manual_seed(0)
    env, sim, codec, mask = make_env(spec, device, n, scenario)
    for _ in range(warmup):
        _, mask, _, _, _ = env.step(sample(mask, gen))
    acc: dict[str, float] = {}

    def timed(name, fn, *args):
        sync(device)
        t = time.perf_counter()
        out = fn(*args)
        sync(device)
        acc[name] = acc.get(name, 0.0) + time.perf_counter() - t
        return out

    raw = sim.raw()
    state = codec.init_state(raw)
    for _ in range(steps):
        mask = timed("codec.action_mask", codec.action_mask, raw)
        a = timed("sample actions", sample, mask, gen)
        timed("sim: apply actions", sim._apply_actions, a)
        timed("sim: step constants", sim._prepare, a)
        timed("sim: sub-steps", sim._advance, a)
        timed("sim: bookkeeping", sim._finish, a)
        raw = timed("sim: raw()", sim.raw)
        _, state, _ = timed("codec.step_state", codec.step_state, state, raw)
        timed("codec.encode", codec.encode, raw, state)
    total = sum(acc.values())
    print(f"profile  {device.type}  num_envs={n}  scenario={scenario}  ({steps} steps, {1e3 * total / steps:.2f} ms per vector step)")
    for name, t in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"  {name:22s} {1e3 * t / steps:7.3f} ms  {100 * t / total:5.1f} %")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--devices", nargs="*", default=["cpu", "cuda"])
    p.add_argument("--envs", nargs="*", type=int, default=[256, 1024, 4096])
    p.add_argument("--scenarios", nargs="*", default=["start", "rich"], choices=["start", "rich"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--profile", action="store_true", help="print a per-phase breakdown instead of the table")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--json", default=None, help="also write the results to this file")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    spec = MacroSpec()
    print(f"{spec.summary()}\ntorch {torch.__version__}, {torch.get_num_threads()} cpu threads"
          + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ", no cuda"))
    rows = []
    for dev_name in args.devices:
        if dev_name == "cuda" and not torch.cuda.is_available():
            print("cuda not available, skipped")
            continue
        device = torch.device(dev_name)
        for scenario in args.scenarios:
            for n in args.envs:
                if args.profile:
                    profile(spec, device, n, scenario, args.steps, args.warmup)
                    continue
                r = bench(spec, device, n, scenario, args.steps, args.warmup)
                rows.append(r)
                print(f"{r['device']:5s} {scenario:5s} envs={n:5d}  sim+raw {r['sim_sps']:10,.0f} steps/s ({r['sim_ms']:6.2f} ms)   "
                      f"full env {r['full_sps']:10,.0f} steps/s ({r['full_ms']:6.2f} ms)   with sampling {r['loop_sps']:10,.0f} steps/s   "
                      f"wait_long {100 * r['wait_long_share']:.1f} %", flush=True)
    if args.json and rows:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    if device.type == "cuda" and torch.cuda.is_available():
        print(f"peak GPU memory allocated by this process: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
