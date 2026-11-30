#!/usr/bin/env python3
"""Late game in the REAL game, fast-forwarded: oil, chemistry, the silo and the rocket launch.

    .venv/bin/python scripts/real_rocket.py [--instance 11] [--seed 1234] [--render]

Playing five hours of game to reach the rocket is the strategist's job.  This script checks
the executor's part of the late game in a few minutes: the technologies and the *items* are
handed to the agent with the test-only ``macro_cheat`` op, everything else is real -
every machine is placed by a BUILD action (sites, the pole line to the oil field, pole
costs), crude oil is pumped, refined and cracked by the engine, the silo crafts its 100 rocket
parts from real ingredients on real electricity, LAUNCH launches the rocket and the game
reports victory (`on_rocket_launched`), which ends the ``MacroVecEnv`` episode.

Exit code 0 only if the rocket was launched and the executor refused no valid action.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.envs.real_backend import RealBackend  # noqa: E402
from factorio_rl.spec import MacroCodec, MacroSpec  # noqa: E402
from factorio_rl.trace import snapshot  # noqa: E402

GIVEN = {
    "small-electric-pole": 400, "wooden-chest": 20, "coal": 3000, "offshore-pump": 1, "boiler": 10, "steam-engine": 20,
    "pumpjack": 5, "oil-refinery": 2, "chemical-plant": 10, "assembling-machine-2": 4, "electric-mining-drill": 6,
    "electric-furnace": 2, "rocket-silo": 1, "lab": 1, "iron-plate": 400, "copper-plate": 400, "steel-plate": 100,
    "solid-fuel": 50,
}
POWER = [("offshore-pump", 1), ("boiler", 10), ("steam-engine", 20)]
OIL = [
    ("pumpjack:crude-oil", 5), ("oil-refinery:advanced-oil-processing", 2), ("chemical-plant:heavy-oil-cracking", 1),
    ("chemical-plant:light-oil-cracking", 1), ("chemical-plant:plastic-bar", 1), ("chemical-plant:sulfur", 1),
    ("chemical-plant:sulfuric-acid", 1), ("chemical-plant:lubricant", 1), ("chemical-plant:solid-fuel-from-light-oil", 1),
    ("chemical-plant:battery", 1), ("assembling-machine-2:rocket-fuel", 1), ("electric-mining-drill:coal", 2),
    ("electric-mining-drill:iron-ore", 2), ("electric-mining-drill:copper-ore", 2), ("electric-furnace:iron-plate", 1),
    ("electric-furnace:copper-plate", 1),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", type=int, default=11)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--oil-minutes", type=float, default=6.0, help="game minutes the oil chain runs before the silo is built")
    ap.add_argument("--render", action="store_true", help="save a picture of the factory to runs/real_rocket.png")
    a = ap.parse_args()

    spec = MacroSpec()
    codec = MacroCodec(spec)
    backend = RealBackend(spec, 1, instance_ids=[a.instance], seed=a.seed)
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    t0 = time.time()
    ix, kx = spec.item_index, spec.kind_index
    state = {"ret": 0.0, "steps": 0, "terms": {}}

    def step(verb: str, arg: str | None = None):
        a_ = spec.encode_action(verb, arg)
        if not bool(env.mask[0, a_]):
            raise RuntimeError(f"{spec.describe_action(a_)} is masked out; state {snapshot(spec, env.raw)}")
        obs, mask, r, done, info = env.step(torch.tensor([a_]))
        state["ret"] += float(r[0])
        state["steps"] += 1
        for k, v in info["terms"].items():
            state["terms"][k] = state["terms"].get(k, 0.0) + float(v[0])
        return done, info

    def stamp() -> str:
        t = float(env.raw.t[0])
        return f"[{int(t // 60):3d}:{int(t % 60):02d}]"

    def on_end(ids, episodes) -> None:
        # called by MacroVecEnv before it resets the finished game: keep what the old game says
        state["final"] = backend.info(0)
        if a.render:
            from factorio_rl.render import dump_world, render_world

            state["picture"] = render_world(dump_world(backend.instances[0], radius=420), "runs/real_rocket.png")

    env.on_episode_end = on_end
    try:
        env.reset()
        survey = backend.reset_info[0]
        print(f"map seed {backend.map_seeds[0]}: nearest well {survey['nearest_well']:.0f} tiles away, {survey['wells']} wells, "
              f"generated {survey['generated_chunk_radius']} chunks")
        # every technology except the one the game grants for pumping the first crude oil
        backend.cheat(0, items=GIVEN, techs=[t for t in spec.techs if t != "oil-processing"])
        step("wait")  # the wrapper sees the new stockpile after the next step

        poles0 = float(env.raw.stock[0, ix["small-electric-pole"]])
        for kind, n in POWER:
            for _ in range(n):
                step("build", kind)
        print(f"{stamp()} power plant placed: cap {float(env.raw.power_cap[0]) / 1e6:.1f} MW "
              f"(engines waiting for a pole: {backend.info(0)['pending']})")
        for kind, n in OIL:
            for j in range(n):
                need = int(env.raw.pole_need[0, kx[kind]])
                before = float(env.raw.stock[0, ix["small-electric-pole"]])
                step("build", kind)
                used = before - float(env.raw.stock[0, ix["small-electric-pole"]])
                if need != used:
                    raise RuntimeError(f"{kind}: pole_need said {need}, the build consumed {used}")
                if need > 1:
                    print(f"{stamp()} build({kind}) used {need} poles")
        used_total = poles0 - float(env.raw.stock[0, ix["small-electric-pole"]])
        print(f"{stamp()} oil field, refinery, chemistry and electric drills placed with {used_total:.0f} poles; "
              f"cap {float(env.raw.power_cap[0]) / 1e6:.1f} MW, pending {backend.info(0)['pending']}")
        for _ in range(int(a.oil_minutes)):
            step("wait_long")
        s = snapshot(spec, env.raw)
        fluids = ("crude-oil", "heavy-oil", "light-oil", "petroleum-gas", "sulfuric-acid", "lubricant")
        print(f"{stamp()} after {a.oil_minutes:.0f} min of oil: produced",
              {k: s["produced"].get(k, 0.0) for k in fluids + ("plastic-bar", "sulfur", "solid-fuel", "rocket-fuel", "battery")})
        print(f"        stock {dict((k, s['stock'].get(k, 0.0)) for k in fluids)}")
        print(f"        power demand {s['power_demand_mw']} / cap {s['power_cap_mw']} MW, sat {s['power_sat']}; "
              f"oil-processing researched by the trigger: {'oil-processing' in s['techs']}")
        missing = [k for k in ("crude-oil", "petroleum-gas", "light-oil", "heavy-oil", "plastic-bar", "sulfur", "sulfuric-acid",
                               "lubricant", "solid-fuel", "rocket-fuel") if s["produced"].get(k, 0.0) <= 0]
        if missing:
            raise RuntimeError(f"the oil chain produced no {missing}; working: {s['working']}")

        # the silo and the rocket
        step("build", "rocket-silo:rocket-part")
        backend.cheat(0, items={"processing-unit": 1000, "low-density-structure": 1000, "rocket-fuel": 1000})
        step("wait")
        print(f"{stamp()} silo placed; 1000 processing units, low-density structures and rocket fuel handed over")
        last = -1
        while not bool(env.raw.rocket_ready[0]):
            step("wait")
            parts = int(env.raw.rocket_parts[0])
            if parts // 25 != last // 25:
                print(f"{stamp()} rocket parts {parts}")
            last = parts
            if float(env.raw.t[0]) > 3 * 3600:
                raise RuntimeError(f"no rocket after 3 h; state {snapshot(spec, env.raw)}")
        left = {k: float(env.raw.stock[0, ix[k]]) for k in ("processing-unit", "low-density-structure", "rocket-fuel")}
        print(f"{stamp()} rocket ready; ingredients left in the stockpile: {left}")
        t_before = float(env.raw.t[0])
        done, info = step("launch")
        ep = info["episodes"][0] if info["episodes"] else None
        ex = state.get("final", {})
        print(f"         launch: done={bool(done[0])} terminated={bool(info['terminated'][0])} episode={ep}")
        print(f"         the game says: finished_but_continuing={ex.get('finished_but_continuing')}, rocket launched at tick "
              f"{ex.get('launch_tick')} ({(ex.get('t', 0.0) - t_before):.1f} s after the LAUNCH action)")
        if "picture" in state:
            print(f"         picture: {state['picture']}")
        print(f"reward terms: { {k: round(v, 2) for k, v in state['terms'].items() if abs(v) > 1e-9} }")
        print(f"executor: rejected actions {backend.rejected_actions[0]} {backend.last_reject[0]!r}; wall {time.time() - t0:.1f}s, "
              f"{backend.total_ticks / max(backend.total_step_seconds, 1e-9):.0f} ticks/s incl. RCON")
        ok = bool(done[0]) and ep is not None and ep["launched"] and backend.rejected_actions[0] == 0
        print("ROCKET LAUNCHED" if ok else "FAILED")
        return 0 if ok else 1
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
