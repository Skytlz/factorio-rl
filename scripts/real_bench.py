#!/usr/bin/env python3
"""Throughput of the real-game macro backend.

    .venv/bin/python scripts/real_bench.py [--quick] [--units 0 1 3 8] [--envs 1 2 4 8] [--threads 1 0]

Measures, on headless Factorio servers driven through ``RealBackend`` (fresh processes):

1. reset: map generation, server start, the executor's map survey;
2. game speed (ticks per wall-clock second), the logistics daemon's share, the cost of an
   observation and of one decision (30-tick CRAFT and 600-tick WAIT steps through
   ``MacroVecEnv``) for factories of growing size.  The factories are built with BUILD
   actions from machines handed over by the test-only cheat; they mine, smelt, assemble
   science packs and research, so most machines are really working;
3. the same for different numbers of Factorio update threads (``--threads``; 0 = the game's
   default, i.e. one per core);
4. scaling with the number of parallel games;
5. what an idle (tick-paused) server costs.

The numbers go into docs/EXECUTOR.md; the raw results into runs/real_bench.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.envs.real_backend import RealBackend, RealConfig  # noqa: E402
from factorio_rl.spec import MacroCodec, MacroSpec  # noqa: E402

# One "unit" of a mid-game factory: mining, smelting, intermediates, science, research.
UNIT = [
    ("electric-mining-drill:iron-ore", 3), ("electric-mining-drill:copper-ore", 2), ("electric-mining-drill:coal", 1),
    ("electric-mining-drill:stone", 1), ("electric-furnace:iron-plate", 3), ("electric-furnace:copper-plate", 2),
    ("electric-furnace:steel-plate", 1), ("electric-furnace:stone-brick", 1),
    ("assembling-machine-2:iron-gear-wheel", 2), ("assembling-machine-2:copper-cable", 2),
    ("assembling-machine-2:electronic-circuit", 2), ("assembling-machine-2:automation-science-pack", 3),
    ("assembling-machine-2:inserter", 1), ("assembling-machine-2:transport-belt", 1),
    ("assembling-machine-2:logistic-science-pack", 3), ("assembling-machine-2:pipe", 1), ("lab", 3),
]
UNIT_MACHINES = sum(n for _, n in UNIT)
UNIT_POWER_W = 7 * 90e3 + 7 * 186e3 + 15 * 155e3 + 3 * 60e3
# technologies (automation + logistic science only) that the labs of the benchmark research
RESEARCH = ["logistics-2", "concrete", "solar-energy", "railway", "electric-energy-distribution-1", "research-speed-1",
            "research-speed-2", "electric-energy-accumulators"]


def keep_researching(backend: RealBackend, codec: MacroCodec, env: int) -> None:
    raw = backend.raw()
    if int(raw.research_cur[env]) >= 0:
        return
    mask = codec.action_mask(raw)
    for t in RESEARCH:
        if bool(mask[env, backend.spec.encode_action("research", t)]):
            backend.do(env, "research", t)
            return


def build_factory(backend: RealBackend, codec: MacroCodec, env: int, units: int) -> None:
    """Hand over the machines of ``units`` factory units and place them with BUILD actions."""
    spec = backend.spec
    n_engines = max(2, int(units * UNIT_POWER_W / 0.9e6) + 2)
    n_boilers = (n_engines + 1) // 2
    items: dict[str, float] = {"offshore-pump": 1, "boiler": n_boilers, "steam-engine": n_engines, "small-electric-pole": 400 + 40 * units,
                              "wooden-chest": 7 * units, "coal": 3000, "iron-plate": 200, "copper-plate": 200, "stone": 200}
    for kind, n in UNIT:
        m = spec.kinds[spec.kind_index[kind]].machine
        items[m] = items.get(m, 0) + n * units
    backend.cheat(env, items=items, techs=[t for t in spec.techs if t not in RESEARCH + ["rocket-silo"]])
    order = [("offshore-pump", 1), ("boiler", n_boilers), ("steam-engine", n_engines)] + [(k, n * units) for k, n in UNIT]
    for kind, n in order:
        for _ in range(n):
            backend.do(env, "build", kind)
    if backend.rejected_actions[env]:
        raise RuntimeError(f"executor refused a build: {backend.last_reject[env]}")
    keep_researching(backend, codec, env)


def profile(backend: RealBackend, env: int = 0) -> dict:
    """Milliseconds of one daemon run / one observation, measured by the game's own profiler."""
    raw = backend.instances[env].command('/rl {"op":"macro_profile","n":30}')
    nums = [float(x) for x in re.findall(r"Duration: ([0-9.]+)ms", raw)]
    return {"daemon_ms": nums[0], "obs_replan_ms": nums[1], "obs_ms": nums[2]}


def cpu_seconds(pid: int) -> float:
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return (int(parts[11]) + int(parts[12])) / os.sysconf("SC_CLK_TCK")


def bench_reset(spec, ids, seeds) -> dict:
    out = []
    backend = RealBackend(spec, 1, instance_ids=ids[:1], seed=seeds[0])
    try:
        for s in seeds:
            inst = backend.instances[0]
            t0 = time.perf_counter()
            inst.stop()
            save = inst.create_map("macro", seed=s, map_gen_settings=backend._map_gen, map_settings=backend._map_settings)
            t1 = time.perf_counter()
            inst.start(save)
            t2 = time.perf_counter()
            info = inst.call("macro_reset", timeout=600, spec=backend._spec_json, cfg={})
            t3 = time.perf_counter()
            out.append({"seed": s, "create_map_s": t1 - t0, "start_s": t2 - t1, "survey_s": t3 - t2, "total_s": t3 - t0,
                        "chunk_radius": info["generated_chunk_radius"], "wells": info["wells"], "nearest_well": info.get("nearest_well")})
            print(f"  seed {s}: create {t1 - t0:.2f}s + start {t2 - t1:.2f}s + survey {t3 - t2:.2f}s = {t3 - t0:.2f}s "
                  f"(generated {info['generated_chunk_radius']} chunks, nearest well {info.get('nearest_well') or float('nan'):.0f} tiles)")
    finally:
        backend.close()
    return {"resets": out, "mean_total_s": sum(r["total_s"] for r in out) / len(out)}


def bench_factory(spec, codec, ids, seed, units: int, minutes: int, threads: int | None, steps: int) -> dict:
    backend = RealBackend(spec, 1, instance_ids=ids[:1], seed=seed, cfg=RealConfig(reseed=False, update_threads=threads))
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    try:
        env.reset()
        if units:
            build_factory(backend, codec, 0, units)
        for _ in range(3):
            backend.do(0, "wait_long")
            keep_researching(backend, codec, 0)
        # game speed: whole minutes of WAIT_LONG (wall clock, and CPU time of the server process:
        # the latter does not suffer from other jobs on the machine)
        pid = backend.instances[0].proc.pid
        t0, c0 = time.perf_counter(), cpu_seconds(pid)
        working = 0.0
        for _ in range(minutes):
            backend.do(0, "wait_long")
            working += float(backend.raw().working[0].sum()) / minutes
            keep_researching(backend, codec, 0)
        dt, cpu = time.perf_counter() - t0, cpu_seconds(pid) - c0
        ups = minutes * 3600 / dt
        ups_cpu = minutes * 3600 / max(cpu, 1e-9)
        raw = backend.raw()
        machines = float(raw.machines[0].sum())
        prof = profile(backend)
        info = backend.info(0)
        # one observation as Python sees it: RCON round trip + parsing
        t1 = time.perf_counter()
        for _ in range(100):
            backend._read_obs(0, 0)
        obs_py = (time.perf_counter() - t1) / 100
        # decisions through the whole stack (wrapper + codec + backend).  The 30-tick action is a
        # hand craft that no machine of the factory competes with (wooden chests from wood).
        backend.cheat(0, items={"wood": 4 * steps + 100})
        env.step(torch.tensor([spec.A_WAIT]))
        craft = torch.tensor([spec.encode_action("craft", "wooden-chest")])
        wait = torch.tensor([spec.A_WAIT])

        def timed_crafts(step) -> list[float]:
            """Wall time of `steps` CRAFT decisions (an untimed WAIT whenever the queue fills up:
            a craft takes a tick longer than the step that queues it)."""
            times = []
            for _ in range(steps):
                if int(backend.raw().queue_len[0]) >= 5:
                    step(wait)
                t = time.perf_counter()
                step(craft)
                times.append(time.perf_counter() - t)
            return sorted(times)

        times = timed_crafts(env.step)
        craft_ms, craft_median_ms = 1e3 * sum(times) / steps, 1e3 * times[steps // 2]
        craft_backend_ms = 1e3 * sum(timed_crafts(backend.step)) / steps
        env.step(wait)
        t3 = time.perf_counter()
        for _ in range(max(10, steps // 5)):
            env.step(wait)
        wait_ms = 1e3 * (time.perf_counter() - t3) / max(10, steps // 5)
        if backend.rejected_actions[0] or int(env.ep_invalid[0]):
            raise RuntimeError(f"benchmark actions were refused: {backend.last_reject[0]} / masked: {int(env.ep_invalid[0])}")
        res = {"units": units, "update_threads": threads, "machines": machines, "working": working, "poles": info["poles"],
               "ups": ups, "ups_per_cpu_second": ups_cpu, "ms_per_tick": 1e3 / ups, "daemon_ms_per_run": prof["daemon_ms"],
               "daemon_period": info["period"],
               "daemon_share": prof["daemon_ms"] / info["period"] / (1e3 / ups), "obs_lua_ms": prof["obs_ms"],
               "obs_replan_lua_ms": prof["obs_replan_ms"], "obs_python_ms": 1e3 * obs_py, "craft_step_ms": craft_ms,
               "craft_step_median_ms": craft_median_ms, "craft_backend_step_ms": craft_backend_ms, "wait_step_ms": wait_ms, "power_demand_mw": float(raw.power_demand[0]) / 1e6, "power_sat": float(raw.power_sat[0])}
        print(f"  threads={threads or 'default'}: {machines:4.0f} machines ({working:5.1f} working, {info['poles']} poles, "
              f"{res['power_demand_mw']:.1f} MW): {ups:7.0f} ticks/s = {ups / 60:5.0f}x real time ({ups_cpu:7.0f} per CPU-second) | "
              f"daemon {prof['daemon_ms']:.3f} ms/run "
              f"({100 * res['daemon_share']:.0f}% of the tick time) | obs {prof['obs_ms']:.3f} ms in Lua "
              f"({prof['obs_replan_ms']:.3f} with re-planning), {1e3 * obs_py:.3f} ms from Python | "
              f"CRAFT step {craft_ms:.2f} ms ({1e3 / craft_ms:.0f}/s; backend alone {craft_backend_ms:.2f} ms), "
              f"WAIT step {wait_ms:.2f} ms ({1e3 / wait_ms:.0f}/s)")
        return res
    finally:
        env.close()


def bench_parallel(spec, codec, ids, seed, env_counts, units: int, minutes: int) -> list[dict]:
    out = []
    for n in env_counts:
        backend = RealBackend(spec, n, instance_ids=ids[:n], seed=seed, cfg=RealConfig(reseed=False))
        try:
            backend.map_seed = lambda env, episode: seed  # every game on the same map: identical load
            t0 = time.perf_counter()
            backend.reset()
            t_reset = time.perf_counter() - t0
            for e in range(n):
                build_factory(backend, codec, e, units)
            wait = torch.full((n,), spec.A_WAIT_LONG)
            backend.step(wait)
            t0 = time.perf_counter()
            for _ in range(minutes):
                backend.step(wait)
            dt = time.perf_counter() - t0
            total = n * minutes * 3600 / dt
            machines = float(backend.raw().machines[0].sum())
            res = {"envs": n, "machines": machines, "ticks_per_s_total": total, "ticks_per_s_per_env": total / n, "reset_s": t_reset}
            out.append(res)
            print(f"  {n} games x {machines:.0f} machines: {total:8.0f} ticks/s in total, {total / n:7.0f} per game; "
                  f"parallel reset {t_reset:.1f}s")
        finally:
            backend.close()
    return out


def bench_idle(spec, ids, seed) -> dict:
    backend = RealBackend(spec, 1, instance_ids=ids[:1], seed=seed)
    try:
        backend.reset()
        inst = backend.instances[0]
        pid = inst.proc.pid
        res = {}
        for speed in (inst.idle_speed or 1000.0, inst.game_speed, 1.0):
            inst.lua(f"game.speed = {speed}")
            time.sleep(0.3)
            c0, t0 = cpu_seconds(pid), time.perf_counter()
            time.sleep(2.0)
            cpu = (cpu_seconds(pid) - c0) / (time.perf_counter() - t0)
            t1 = time.perf_counter()
            for _ in range(20):
                inst.lua("rcon.print(1)")
            rt = (time.perf_counter() - t1) / 20
            res[f"speed_{speed:g}"] = {"cpu_cores": cpu, "rcon_roundtrip_ms": 1e3 * rt}
            print(f"  paused server at game.speed={speed:g}: {100 * cpu:.0f}% of a core, RCON round trip {1e3 * rt:.3f} ms")
        return res
    finally:
        backend.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance-base", type=int, default=13, help="first Factorio instance id to use")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--envs", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--units", type=int, nargs="*", default=[0, 1, 3, 8])
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 0], help="update threads to compare (0 = game default)")
    ap.add_argument("--parallel-units", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="shorter measurements")
    ap.add_argument("--out", type=Path, default=Path("runs/real_bench.json"))
    a = ap.parse_args()

    spec = MacroSpec()
    codec = MacroCodec(spec)
    torch.set_num_threads(1)  # the codec works on one env here; more threads only add overhead
    ids = [a.instance_base + i for i in range(max(a.envs + [1]))]
    minutes = 3 if a.quick else 10
    results: dict = {"unit_machines": UNIT_MACHINES, "cpu_count": os.cpu_count(), "loadavg_start": os.getloadavg()}
    print("1. reset (new map)")
    results["reset"] = bench_reset(spec, ids, [a.seed] if a.quick else [a.seed, a.seed + 2, a.seed + 4, a.seed + 6])
    print(f"2./3. game speed, daemon, observation and decision cost by factory size ({minutes} game minutes each)")
    results["factories"] = []
    for units in a.units:
        for threads in a.threads:
            results["factories"].append(bench_factory(spec, codec, ids, a.seed, units, minutes, threads or None, 60 if a.quick else 200))
    if a.envs:
        print("4. parallel games")
        results["parallel"] = bench_parallel(spec, codec, ids, a.seed, a.envs, a.parallel_units, minutes)
    print("5. idle server")
    results["idle"] = bench_idle(spec, ids, a.seed)
    results["loadavg_end"] = os.getloadavg()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1))
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
