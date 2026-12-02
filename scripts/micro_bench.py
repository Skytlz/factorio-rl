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
            "loadavg_1m": _loadavg(),
        }


# ====================================================================================================
# Arena engine v2 (docs/MICRO.md Part II, section 13): measurements in the real game.
#     python scripts/micro_bench.py --measure --reps 3 --json runs/arena_measure.json
#     python scripts/micro_bench.py --arena-bench --reps 3 --json runs/arena_bench.json
#     python scripts/micro_bench.py --wire --reps 3 --json runs/arena_wire.json
# ====================================================================================================
def _loadavg() -> float:
    try:
        load = os.getloadavg()
        return load[0]
    except (AttributeError, OSError):  # no load average on Windows
        return float("nan")


class _RigLevel:
    """Fixed layouts, one per arena (``layout(i)``), an empty ore field; for measurements."""

    def __init__(self, task, layout):
        self.task, self._layout = task, layout

    def generate(self, rng, n):
        from factorio_rl.envs.micro_env import EpisodeBatch

        S = self.task.size
        return EpisodeBatch(ore=np.zeros((n, S, S), np.uint8), layout=[list(self._layout(i)) for i in range(n)])


def _probe(env, warm: int, ticks: int):
    """The reward window by hand on server 0: warm-up run, mark, ``ticks`` ticks, collect.  -> [N, 5] counters
    (smelted, produced, stored, sink, drained)."""
    inst = env._instances[0]
    if warm:
        inst.run_ticks(warm)
    inst.call("arena_mark", item="iron-plate")
    inst.run_ticks(ticks)
    col = inst.call("arena_collect", timeout=300.0)
    p = col["p"]
    return np.array([[int(p[i:i + 6], 16) for i in range(j, j + 30, 6)] for j in range(0, len(p), 30)], np.int64)


def _rig_task(name: str, size: int = 24, **kw):
    from factorio_rl.envs.micro_env import RewardSpec, TaskSpec

    kw.setdefault("layout_entities", ("small-electric-pole", "underground-belt", "electric-energy-interface"))
    return TaskSpec(name=name, size=size, vocabulary=("wooden-chest",), inventory=(), placement_steps=1,
                    reward=RewardSpec("flow", "iron-plate", 1.0), items=("iron-plate",), **kw)


INSERTERS = ("burner-inserter", "inserter", "long-handed-inserter", "fast-inserter")


def _inserter_rig(spec, name: str, target: str, y: int = 8, x: int = 8):
    """Source chest, inserter, then a sink chest or three belts and a drain.  Positions come from the prototype
    vectors (``ArenaSpec.pickup_tile`` / ``drop_tile``): the inserter faces west, so it carries items eastward."""
    from factorio_rl.envs.micro_env import Placement

    d = 3
    pick, drop = spec.pickup_tile(name, x, y, d), spec.drop_tile(name, x, y, d)
    lay = [Placement("wooden-chest", pick[0], pick[1], items=(("iron-plate", 1600),)), Placement(name, x, y, d)]
    if name not in ("burner-inserter",):
        lay += [Placement("small-electric-pole", x, y + 1), Placement("electric-energy-interface", x, y + 2, role="source")]
    if target == "chest":
        lay.append(Placement("wooden-chest", drop[0], drop[1], role="sink"))
    else:
        lay += [Placement("transport-belt", drop[0] + k, drop[1], 1) for k in range(3)]
        lay.append(Placement("transport-belt", drop[0] + 3, drop[1], 1, role="drain"))
    return lay


def measure_main(args) -> None:
    """Throughput of the entities of the ladder, measured in the game: inserters (chest to chest and chest to
    belt), a yellow belt per lane, the density of a saturated belt, and the longest underground gap that connects."""
    from factorio_rl.envs.micro_env import (ArenaConfig, ArenaSpec, ArenaVecEnv, Placement, TaskSpec, RewardSpec, entity_info)

    window, warm = args.window, 1200
    results: dict = {"window_ticks": window, "warmup_ticks": warm, "reps": args.reps, "inserters": {}, "belt": {}, "underground": {}}
    spec0 = ArenaSpec(_rig_task("probe"))
    spec0.info.update(entity_info(list(INSERTERS) + ["wooden-chest", "small-electric-pole"]))
    # one arena per probe, in one level
    probes: list = []
    for name in INSERTERS:
        for target in ("chest", "belt"):
            probes.append(("inserter", name, target))
    probes += [("belt", "both lanes", 2), ("belt", "one lane", 1), ("belt", "density", 0)]
    gaps = list(range(0, 9))
    probes += [("underground", g, None) for g in gaps]
    belt_len = 20

    def layout(i):
        kind, a, b = probes[i]
        if kind == "inserter":
            return _inserter_rig(spec0, a, b)
        y = 8
        if kind == "belt":
            lay = [Placement("transport-belt", 0, y, 1, role="feeder", items=(("iron-plate", 1),), params=(("lanes", b or 2),))]
            lay += [Placement("transport-belt", 1 + k, y, 1) for k in range(belt_len)]
            if b:
                lay.append(Placement("transport-belt", 1 + belt_len, y, 1, role="drain"))
            return lay
        g = a  # underground: feeder, two belts, entrance, gap tiles, exit, two belts, drain
        lay = [Placement("transport-belt", 0, y, 1, role="feeder", items=(("iron-plate", 1),))]
        lay += [Placement("transport-belt", 1 + k, y, 1) for k in range(2)]
        lay.append(Placement("underground-belt", 3, y, 1, variant="input"))
        lay.append(Placement("underground-belt", 3 + g + 1, y, 1, variant="output"))
        lay += [Placement("transport-belt", 4 + g + 1 + k, y, 1) for k in range(2)]
        lay.append(Placement("transport-belt", 6 + g + 1, y, 1, role="drain"))
        return lay

    n = len(probes)
    task = _rig_task("measure", 24, final_ticks=window, runs=(), fuel_count=40)
    per_rep: list = []
    for rep in range(args.reps):
        cfg = ArenaConfig(instance_ids=(args.first_id,), arenas_per_instance=n, seed=rep, rig_every=args.rig_every)
        with ArenaVecEnv(_RigLevel(task, layout), cfg) as env:
            env.reset(seed=rep)
            cnt = _probe(env, warm, window)
            truth = None
            # density and connectivity from the game's own readout, after the window
            truth = env.ground_truth()
            per_rep.append((cnt, truth))
    secs = window / 60.0
    for i, (kind, a, b) in enumerate(probes):
        vals = []
        extra = []
        for cnt, truth in per_rep:
            if kind == "inserter":
                vals.append((cnt[i, 3] if b == "chest" else cnt[i, 4]) / secs)
            elif kind == "belt":
                if b:
                    vals.append(cnt[i, 4] / secs)
                else:
                    belts = [e for e in truth[i]["entities"] if e["type"] == "transport-belt" and e.get("on_belt") is not None]
                    mid = sorted(belts, key=lambda e: e["x"])[5:belt_len - 3]
                    vals.append(float(np.mean([e["on_belt"] for e in mid])))
            else:
                ents = {(e["type"], e.get("variant")): e for e in truth[i]["entities"]}
                ent = ents[("underground-belt", "input")]
                ex = ents[("underground-belt", "output")]
                linked = bool(ent.get("paired")) and bool(ex.get("paired"))
                vals.append(cnt[i, 4] / secs)
                extra.append(bool(linked))
        row = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "values": [float(v) for v in vals]}
        if kind == "inserter":
            results["inserters"].setdefault(a, {})[b] = row
        elif kind == "belt":
            results["belt"][a] = row
        else:
            row["linked"] = extra
            results["underground"][str(a)] = row
    print(f"window {window} ticks after a {warm}-tick warm-up; {args.reps} repetition(s), each on a fresh server")
    print("items/s per inserter (a full chest at the source, a free power source for the electric ones):")
    for name in INSERTERS:
        r = results["inserters"][name]
        print(f"  {name:22} chest->chest {r['chest']['mean']:.4f} (min {r['chest']['min']:.4f} max {r['chest']['max']:.4f})   "
              f"chest->belt {r['belt']['mean']:.4f} (min {r['belt']['min']:.4f} max {r['belt']['max']:.4f})")
    for k, r in results["belt"].items():
        unit = "items on a tile" if k == "density" else "items/s"
        print(f"  yellow belt, {k:11} {r['mean']:.4f} {unit} (min {r['min']:.4f} max {r['max']:.4f})")
    for g, r in results["underground"].items():
        print(f"  underground gap {g} tiles: linked={r['linked']} arriving {r['mean']:.3f} items/s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1))
        print(f"wrote {args.json}")


def _bench30_level(size: int):
    """30 running entities per arena: three belt lines of ten (a feeder, eight belts, a drain) plus a few chests
    for the agent to place; the arena stays busy for the whole window."""
    from factorio_rl.envs.micro_env import Placement, RewardSpec, TaskSpec

    task = TaskSpec(name=f"bench30-{size}", size=size, vocabulary=("wooden-chest",), inventory=(("wooden-chest", 4),), placement_steps=4,
                    final_ticks=600, reward=RewardSpec("flow", "iron-plate", 1.0), items=("iron-plate",))

    def layout(i):
        lay = []
        for y in (2, 5, 8):
            lay.append(Placement("transport-belt", 0, y, 1, role="feeder", items=(("iron-plate", 1),)))
            lay += [Placement("transport-belt", 1 + k, y, 1) for k in range(8)]
            lay.append(Placement("transport-belt", 9, y, 1, role="drain"))
        return lay
    return _RigLevel(task, layout)


def arena_bench_main(args) -> None:
    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv, MicroConfig, MicroVecEnv, ScriptedOracle, random_valid_actions

    out = {"reps": args.reps, "arenas": args.arenas_per_server, "rows": {}}
    n = args.arenas_per_server
    print(f"{n} arenas on one server, 30 running entities each (three belt lines), 4 random placements, 600-tick window; host load {_loadavg():.1f}")
    print(f"{'arena':>10} | {'episodes/s':>10} {'game ticks/s':>13} {'ms step':>8} {'ms run':>8} {'ms reset':>9}  (mean over reps, min..max of episodes/s)")
    for size in (12, 24, 32):
        eps_s, ups, msstep, msrun, msreset = [], [], [], [], []
        for rep in range(args.reps):
            cfg = ArenaConfig(instance_ids=(args.first_id,), arenas_per_instance=n, seed=rep, rig_every=args.rig_every)
            with ArenaVecEnv(_bench30_level(size), cfg) as env:
                gen = torch.Generator().manual_seed(rep)
                obs, mask = env.reset(seed=rep)
                for _ in range(env.placement_steps):  # warm-up episode
                    obs, mask, *_ = env.step(random_valid_actions(mask, gen))
                for k in env.timing:
                    env.timing[k] = 0.0
                t0 = time.perf_counter()
                batches = args.batches
                for _ in range(batches * env.placement_steps):
                    obs, mask, *_ = env.step(random_valid_actions(mask, gen))
                wall = time.perf_counter() - t0
                tm = env.timing
                eps_s.append(batches * env.num_envs / tm["wall"])
                ups.append(batches * env.task.final_ticks / tm["run"])
                msstep.append(1e3 * tm["step_rcon"] / (batches * env.placement_steps))
                msrun.append(1e3 * tm["run"] / batches)
                msreset.append(1e3 * tm["reset_rcon"] / batches)
        out["rows"][f"arena-{size}"] = {"episodes_per_s": eps_s, "game_ticks_per_s": ups, "ms_step": msstep, "ms_run": msrun, "ms_reset": msreset}
        print(f"{size:>7}x{size:<2} | {np.mean(eps_s):10.1f} {np.mean(ups):13.0f} {np.mean(msstep):8.1f} {np.mean(msrun):8.1f} {np.mean(msreset):9.1f}   "
              f"({min(eps_s):.1f}..{max(eps_s):.1f})", flush=True)
    # the old env on a working layout, for reference (level 3: 4 entities per arena)
    eps_s, ups = [], []
    for rep in range(args.reps):
        cfg = MicroConfig(level=3, arenas_per_instance=n, instance_ids=(args.first_id,), seed=rep)
        with MicroVecEnv(cfg) as env:
            patch = np.zeros((12, 12), np.uint8)
            patch[4:6, 4:6] = 10
            env.patch_fn = lambda rng, m: np.broadcast_to(patch, (m, 12, 12))
            oracle = ScriptedOracle(env.spec)
            obs, mask = env.reset(seed=rep)
            policy = lambda o, m: oracle.act(o[:1], m[:1]).expand(env.num_envs).clone()  # noqa: E731
            for _ in range(env.placement_steps):
                obs, mask, *_ = env.step(policy(obs, mask))
            for k in env.timing:
                env.timing[k] = 0.0
            for _ in range(args.batches * env.placement_steps):
                obs, mask, *_ = env.step(policy(obs, mask))
            tm = env.timing
            eps_s.append(args.batches * env.num_envs / tm["wall"])
            ups.append(args.batches * env.cfg.eval_ticks / tm["eval"])
    out["rows"]["old-level3-12"] = {"episodes_per_s": eps_s, "game_ticks_per_s": ups}
    print(f"{'old L3 12x12':>10} | {np.mean(eps_s):10.1f} {np.mean(ups):13.0f}   (MicroVecEnv level 3, 3 working entities, 3600-tick window)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")


def wire_main(args) -> None:
    """Reply bytes per arena and step with and without mask deltas, on random episodes of the kitchen-sink vocabulary."""
    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv, TaskSpec, random_valid_actions

    names = ("transport-belt", "underground-belt", "splitter", "inserter", "long-handed-inserter", "pipe", "pipe-to-ground",
             "small-electric-pole", "wooden-chest", "electric-mining-drill", "stone-furnace", "assembling-machine-1")
    out: dict = {}
    n, steps = args.arenas_per_server, 16
    print(f"{n} arenas, {steps} random steps (placements and removals), kitchen-sink vocabulary of {len(names)} entities")
    print(f"{'arena':>8} {'actions':>8} | {'mask bytes/arena/step':>22} {'sense':>7} {'records':>8} | {'ms/step rcon':>12}")
    for size in (12, 24, 32):
        task = TaskSpec(name=f"wire-{size}", size=size, inventory=tuple((nm, 6) for nm in names), placement_steps=steps, final_ticks=60)
        for deltas in (True, False):
            rows = []
            for rep in range(args.reps):
                cfg = ArenaConfig(instance_ids=(args.first_id,), arenas_per_instance=n, seed=rep, mask_deltas=deltas)
                with ArenaVecEnv(_RigLevel(task, lambda i: []), cfg) as env:
                    obs, mask = env.reset(seed=rep)
                    gen = torch.Generator().manual_seed(rep)
                    base = dict(env.wire_bytes)
                    t_rcon = env.timing["step_rcon"]
                    for _ in range(steps - 1):
                        m = mask.clone()
                        m[:, env.spec.A_DONE] = ~m[:, :-1].any(1)
                        obs, mask, *_ = env.step(random_valid_actions(m, gen))
                    d = {k: (env.wire_bytes[k] - base[k]) / (n * (steps - 1)) for k in ("mask", "sense", "records")}
                    d["ms_step"] = 1e3 * (env.timing["step_rcon"] - t_rcon) / (steps - 1)
                    d["n_actions"] = env.n_actions
                    rows.append(d)
            mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            # hex digits on the wire: two per byte of payload
            out[f"{size}-{'delta' if deltas else 'full'}"] = {"mean": mean, "rows": rows}
            print(f"{size:>5}x{size:<2} {mean['n_actions']:8.0f} | {mean['mask']:22.0f} {mean['sense']:7.0f} {mean['records']:8.0f} | {mean['ms_step']:12.2f}   "
                  f"{'mask deltas' if deltas else 'full rows'} (hex characters per arena and step)", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")



# ---------------------------------------------------------------------------------------------- matched layouts
def _l3_level(size: int = 12, check: str = "manual"):
    """Level 3 (a burner drill on a 2 x 2 ore patch, a furnace on its drop tile, a burner inserter, a chest) through the
    arena path; the same 4 entities, the same patch and the same 3600-tick window as ``MicroVecEnv`` level 3."""
    from factorio_rl.envs.micro_env import EpisodeBatch, RewardSpec, TaskSpec

    task = TaskSpec(name="l3-new", size=size, inventory=(("burner-mining-drill", 1), ("stone-furnace", 1), ("burner-inserter", 1), ("wooden-chest", 1)),
                    placement_steps=4, final_ticks=3600, reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",),
                    build_check=check)

    class L3:
        def __init__(self):
            self.task = task

        def generate(self, rng, n):
            ore = np.zeros((n, size, size), np.uint8)
            ore[:, 4:6, 4:6] = 10
            return EpisodeBatch(ore=ore, layout=[[] for _ in range(n)])
    return L3()


def _l3_actions(spec):
    """The oracle's four placements for ``_l3_level``, computed from the prototypes' hand-over vectors."""
    d = 1  # the drill faces east
    drill = (4, 4)
    drop = spec.drop_tile("burner-mining-drill", drill[0], drill[1], d)
    furnace = (drop[0], drop[1] - 1 if drop[1] > drill[1] else drop[1])
    ins = (furnace[0] + 2, furnace[1])
    chest = spec.drop_tile("burner-inserter", ins[0], ins[1], 3)
    return [spec.encode_action("burner-mining-drill", drill[0], drill[1], d), spec.encode_action("stone-furnace", furnace[0], furnace[1]),
            spec.encode_action("burner-inserter", ins[0], ins[1], 3), spec.encode_action("wooden-chest", chest[0], chest[1])]


def _l8_level(size: int = 12, length: int = 6):
    """A level-8-band-A-like belt level: source chest, burner inserter, ``length`` agent belts, burner inserter, sink chest;
    a 600-tick run after step 3, a 3600-tick window.  No feeder or drain rig."""
    from factorio_rl.envs.micro_env import EpisodeBatch, Placement, RewardSpec, TaskSpec

    task = TaskSpec(name="l8-like", size=size, inventory=(("transport-belt", length),), placement_steps=length, runs=((3, 600),),
                    final_ticks=3600, reward=RewardSpec("flow", "iron-plate", 0.1), items=("iron-plate",), fuel_entities=("burner-inserter",),
                    fuel_count=10)
    y = size // 2
    lay = [Placement("wooden-chest", 0, y, items=(("iron-plate", 800),)), Placement("burner-inserter", 1, y, direction=3),
           Placement("burner-inserter", 2 + length, y, direction=3), Placement("wooden-chest", 3 + length, y, role="sink")]

    class L8:
        def __init__(self):
            self.task = task

        def generate(self, rng, n):
            return EpisodeBatch(ore=np.zeros((n, size, size), np.uint8), layout=[list(lay) for _ in range(n)])
    return L8(), [None]


def _speed_arena(level, servers: int, n: int, batches: int, rep: int, first_id: int, actions_fn, **cfg_kw):
    from factorio_rl.envs.micro_env import ArenaConfig, ArenaVecEnv

    cfg = ArenaConfig(instance_ids=tuple(range(first_id, first_id + servers)), arenas_per_instance=n, seed=rep, **cfg_kw)
    t_start = time.perf_counter()
    with ArenaVecEnv(level, cfg) as env:
        acts = actions_fn(env.spec)
        env.reset(seed=rep)
        start_s = time.perf_counter() - t_start

        last = {}

        def episode():
            for t in range(env.placement_steps):
                a = acts[t] if t < len(acts) else env.spec.A_DONE
                info = env.step(torch.full((env.num_envs,), int(a)))[4]
            last["eps"] = info["episodes"]
        episode()  # warm-up
        for k in env.timing:
            env.timing[k] = 0.0
        t0 = time.perf_counter()
        for _ in range(batches):
            episode()
        tm = env.timing
        return {"episodes_per_s": batches * env.num_envs / tm["wall"],
                "ticks_per_s": batches * (env.task.final_ticks + sum(t for _, t in env.task.runs)) / tm["run"],
                "ms_step": 1e3 * tm["step_rcon"] / (batches * env.placement_steps), "ms_run": 1e3 * tm["run"] / batches,
                "ms_reset": 1e3 * tm["reset_rcon"] / batches, "wall": time.perf_counter() - t0,
                "start_s": start_s, "gap": env.gap, "stored": last["eps"][0]["stored"], "sink": last["eps"][0]["sink"], "invalid": last["eps"][0]["invalid"]}


def _speed_old_l3(servers: int, n: int, batches: int, rep: int, first_id: int):
    from factorio_rl.envs.micro_env import MicroConfig, MicroVecEnv, ScriptedOracle

    cfg = MicroConfig(level=3, arenas_per_instance=n, instance_ids=tuple(range(first_id, first_id + servers)), seed=rep)
    with MicroVecEnv(cfg) as env:
        patch = np.zeros((12, 12), np.uint8)
        patch[4:6, 4:6] = 10
        env.patch_fn = lambda rng, m: np.broadcast_to(patch, (m, 12, 12))
        oracle = ScriptedOracle(env.spec)
        obs, mask = env.reset(seed=rep)
        policy = lambda o, m: oracle.act(o[:1], m[:1]).expand(env.num_envs).clone()  # noqa: E731
        for _ in range(env.placement_steps):
            obs, mask, *_ = env.step(policy(obs, mask))
        for k in env.timing:
            env.timing[k] = 0.0
        for _ in range(batches * env.placement_steps):
            obs, mask, *_ = env.step(policy(obs, mask))
        tm = env.timing
        return {"episodes_per_s": batches * env.num_envs / tm["wall"], "ticks_per_s": batches * env.cfg.eval_ticks / tm["eval"]}


def _l8_actions(spec):
    y = spec.H // 2
    return [spec.encode_action("transport-belt", 2 + k, y, 1) for k in range(len(spec.counts) and int(spec.counts[0]))]


def _variant(args) -> dict:
    kw = {}
    if args.no_final_obs:
        kw["final_obs"] = False
    if args.no_fuse:
        kw["fuse_calls"] = False
    if args.gap:
        kw["arena_gap"] = args.gap
    return kw


def speed_main(args) -> None:
    """Matched layouts old against new: level 3 through MicroVecEnv and through the arena path, and a level-8-like belt level."""
    rows = [("old level 3", "old", 1, 64), ("new level 3", "l3", 1, 64), ("new level 3", "l3", 1, 256), ("new level 3", "l3", 4, 256),
            ("old level 3", "old", 1, 256), ("old level 3", "old", 4, 256),
            ("new belt level (8-like)", "l8", 1, 64), ("new belt level (8-like)", "l8", 4, 256)]
    if args.speed_rows:
        rows = [r for i, r in enumerate(rows) if i in args.speed_rows]
    out = {"reps": args.reps, "rows": []}
    print(f"{'level':>24} {'servers':>7} {'arenas':>6} | {'episodes/s':>10} {'game ticks/s':>13}  (mean of {args.reps}, min..max)  host load {_loadavg():.1f}")
    for label, kind, servers, n in rows:
        eps, tps, vals = [], [], []
        batches = args.batches if servers * n <= 512 else max(2, args.batches // 2)
        for rep in range(args.reps):
            if kind == "old":
                r = _speed_old_l3(servers, n, batches, rep, args.first_id)
            elif kind == "l3":
                lvl = _l3_level(check=args.check)
                r = _speed_arena(lvl, servers, n, batches, rep, args.first_id, _l3_actions, rig_every=args.rig_every, **_variant(args))
            else:
                lvl, _ = _l8_level()
                r = _speed_arena(lvl, servers, n, batches, rep, args.first_id, _l8_actions, rig_every=args.rig_every, **_variant(args))
            eps.append(r["episodes_per_s"])
            tps.append(r["ticks_per_s"])
            vals.append((r.get("stored"), r.get("sink"), r.get("invalid"), r.get("gap"), round(r.get("start_s", 0.0), 1)))
        out["rows"].append({"level": label, "servers": servers, "arenas": n, "episodes_per_s": eps, "ticks_per_s": tps, "stored_sink_invalid": vals})
        print(f"{label:>24} {servers:>7} {n:>6} | {np.mean(eps):10.1f} {np.mean(tps):13.0f}  ({min(eps):.1f}..{max(eps):.1f})  stored/sink/invalid/gap/start_s {vals[0]}", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")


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
    p.add_argument("--measure", action="store_true", help="arena engine v2: throughput of inserters, belts, underground gap")
    p.add_argument("--arena-bench", action="store_true", help="arena engine v2: episodes/s and ticks/s at 12, 24 and 32 tiles")
    p.add_argument("--wire", action="store_true", help="arena engine v2: reply bytes per step with and without mask deltas")
    p.add_argument("--reps", type=int, default=3, help="repetitions (fresh servers) of a measurement")
    p.add_argument("--window", type=int, default=18000, help="--measure: ticks of the measured window")
    p.add_argument("--batches", type=int, default=6, help="--arena-bench: episode batches per repetition")
    p.add_argument("--arenas-per-server", type=int, default=64, help="--arena-bench / --wire")
    p.add_argument("--speed", action="store_true", help="arena engine v2: old against new on matched layouts (level 3, a belt level)")
    p.add_argument("--speed-rows", type=int, nargs="+", default=None, help="--speed: only these rows (0-based)")
    p.add_argument("--rig-every", type=int, default=1, help="measurement rigs (feeder, drain) act every this many ticks")
    p.add_argument("--no-final-obs", action="store_true", help="--speed: ArenaConfig(final_obs=False)")
    p.add_argument("--no-fuse", action="store_true", help="--speed: ArenaConfig(fuse_calls=False): the separate mark / collect / sense calls")
    p.add_argument("--gap", type=int, default=0, help="--speed: ArenaConfig(arena_gap=...) (at least; the real gap is max with the prototype reach)")
    p.add_argument("--check", choices=("manual", "ghost_revive"), default="manual", help="--speed: build check of the level-3 layout through the arena")
    args = p.parse_args()
    if args.speed:
        exit_on_sigterm()
        torch.set_num_threads(1)
        speed_main(args)
        return
    if args.measure or args.arena_bench or args.wire:
        exit_on_sigterm()
        torch.set_num_threads(1)
        (measure_main if args.measure else arena_bench_main if args.arena_bench else wire_main)(args)
        return
    exit_on_sigterm()
    torch.set_num_threads(1)  # the policy is not what is measured; keep its idle worker threads off the servers' cores
    results = []
    print(f"level {args.level}, evaluation window {args.eval_ticks} ticks; host load average {_loadavg():.1f}")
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
