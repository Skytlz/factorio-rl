#!/usr/bin/env python3
"""Play a hand-written opening in the REAL game through the macro executor.

    .venv/bin/python scripts/real_smoke.py [--instance 10] [--seed 1234] [--until research]

The script is a fixed build order (no learning, no cheats): mine by hand, smelt, craft, set up
a burner-drill / furnace economy, steam power, a lab, and research the first technologies.
Every action goes through ``MacroVecEnv`` exactly like a policy's actions would; an action
whose precondition (the action mask) is not met yet is preceded by WAITs.  It prints what
the real game reports after every phase and fails loudly if the executor ever refuses an
action that the mask allowed.

Use it to see the executor work end to end, and as a template for scripted experiments.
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


class Driver:
    """Runs named actions on env 0 of a MacroVecEnv, waiting for their preconditions."""

    def __init__(self, env: MacroVecEnv, verbose: bool = True):
        self.env, self.spec, self.verbose = env, env.spec, verbose
        self.obs, self.mask = env.reset()
        self.steps = 0
        self.ret = 0.0
        self.done = False
        self.terms: dict[str, float] = {}
        self.log: list[tuple[float, str]] = []

    @property
    def raw(self):
        return self.env.raw

    def stock(self, item: str) -> float:
        return float(self.raw.stock[0, self.spec.item_index[item]])

    def machines(self, kind: str) -> int:
        return int(self.raw.machines[0, self.spec.kind_index[kind]])

    def tech(self, name: str) -> bool:
        return bool(self.raw.tech_done[0, self.spec.techs.index(name)])

    def valid(self, verb: str, arg: str | None = None) -> bool:
        return bool(self.mask[0, self.spec.encode_action(verb, arg)])

    def _step(self, a: int) -> None:
        actions = torch.full((self.env.num_envs,), self.spec.A_WAIT, dtype=torch.long)
        actions[0] = a
        self.obs, self.mask, r, done, info = self.env.step(actions)
        self.steps += 1
        self.ret += float(r[0])
        for k, v in info["terms"].items():
            self.terms[k] = self.terms.get(k, 0.0) + float(v[0])
        self.done = self.done or bool(done[0])

    def wait(self, n: int = 1, long: bool = False) -> None:
        for _ in range(n):
            self._step(self.spec.A_WAIT_LONG if long else self.spec.A_WAIT)

    def do(self, verb: str, arg: str | None = None, n: int = 1, max_wait: int = 400) -> None:
        """Take the action ``n`` times; WAIT (10 s each) while it is masked out."""
        a = self.spec.encode_action(verb, arg)
        for _ in range(n):
            waited = 0
            while not bool(self.mask[0, a]):
                if waited >= max_wait:
                    raise RuntimeError(f"{self.spec.describe_action(a)} did not become valid within {max_wait} waits; "
                                       f"state: {snapshot(self.spec, self.raw)}")
                self.wait()
                waited += 1
            self._step(a)
            self.log.append((float(self.raw.t[0]), self.spec.describe_action(a)))

    def until(self, cond, what: str, max_wait: int = 600, long: bool = False) -> None:
        waited = 0
        while not cond():
            if waited >= max_wait:
                raise RuntimeError(f"timeout waiting for {what}; state: {snapshot(self.spec, self.raw)}")
            self.wait(long=long)
            waited += 1

    def report(self, title: str) -> None:
        if not self.verbose:
            return
        s = snapshot(self.spec, self.raw)
        t = s["t"]
        print(f"\n--- {title}  [game {int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}, {self.steps} decisions, return {self.ret:.2f}]")
        print("  stock    ", {k: v for k, v in s["stock"].items()})
        print("  machines ", s["machines"], " working ", s["working"])
        print("  produced ", s["produced"])
        print("  techs    ", s["techs"], " research ", s["research"], s["research_frac"])
        print(f"  power     cap {s['power_cap_mw']} MW  demand {s['power_demand_mw']} MW  sat {s['power_sat']}")


def craft_all(d: Driver, item: str, n: int) -> None:
    """Queue ``n`` hand crafts of ``item`` and wait until they have been delivered."""
    have = d.stock(item)
    per = float(d.spec.hand_out[d.spec.hand_index[item], d.spec.item_index[item]])
    crafts = -(-n // int(per))
    for _ in range(crafts):
        d.do("craft", item)
    d.until(lambda: d.stock(item) >= have + n or int(d.raw.queue_len[0]) == 0, f"{n} x {item}")


def poles_for(d: Driver, kind: str) -> None:
    """Hand-craft the small electric poles the next placement of ``kind`` needs (wood: mine it)."""
    k = d.spec.kind_index[kind]
    while d.stock("small-electric-pole") < int(d.raw.pole_need[0, k]):
        if d.stock("wood") < 1:
            d.do("mine", "wood")
        craft_all(d, "small-electric-pole", 2)


def opening(d: Driver, until: str) -> None:
    """Burner economy -> steam power -> lab -> first researches."""
    # wood for a chest (the drill drops into it), then the first drill and furnace
    d.do("mine", "wood")
    craft_all(d, "wooden-chest", 1)
    d.do("build", "burner-mining-drill:iron-ore")
    d.do("build", "stone-furnace:iron-plate")
    d.do("mine", "coal", 2)
    d.report("first drill and furnace placed")
    # stone for more furnaces; copper by hand
    d.do("mine", "stone", 4)
    craft_all(d, "stone-furnace", 2)
    d.do("build", "stone-furnace:copper-plate")
    d.do("mine", "copper-ore", 6)
    d.do("mine", "coal", 2)
    d.until(lambda: d.tech("electronics"), "electronics (10 copper plates)")
    d.report("copper smelted by hand-fed furnace; electronics done")
    # a second and third iron drill, a coal drill and a copper drill
    for kind in ("burner-mining-drill:iron-ore", "burner-mining-drill:coal", "burner-mining-drill:copper-ore", "burner-mining-drill:iron-ore"):
        d.until(lambda: d.stock("iron-plate") >= 9, "9 iron plates", max_wait=200)
        d.do("mine", "stone")
        craft_all(d, "burner-mining-drill", 1)
        craft_all(d, "wooden-chest", 1)
        d.do("build", kind)
    d.do("mine", "stone", 2)
    craft_all(d, "stone-furnace", 2)
    d.do("build", "stone-furnace:iron-plate")
    d.do("build", "stone-furnace:iron-plate")
    d.until(lambda: d.tech("steam-power"), "steam-power (50 iron plates)")
    d.report("burner economy running; steam-power done")
    if until == "burner":
        return
    # steam power
    d.until(lambda: d.stock("iron-plate") >= 60, "60 iron plates", max_wait=300)
    craft_all(d, "offshore-pump", 1)
    craft_all(d, "boiler", 1)
    craft_all(d, "steam-engine", 1)
    d.do("build", "offshore-pump")
    d.do("build", "boiler")
    d.do("build", "steam-engine")
    d.report("offshore pump, boiler, steam engine placed (not wired yet)")
    # a lab needs poles: copper cable + wood
    d.until(lambda: d.stock("copper-plate") >= 20 and d.stock("iron-plate") >= 40, "plates for the lab", max_wait=400)
    craft_all(d, "lab", 1)
    print(f"\nthe lab's placement needs {int(d.raw.pole_need[0, d.spec.kind_index['lab']])} small electric poles")
    poles_for(d, "lab")
    d.do("build", "lab")
    d.until(lambda: d.tech("automation-science-pack"), "automation-science-pack (craft a lab)")
    d.report("lab placed and wired")
    if until == "lab":
        return
    # red science by hand, research automation
    d.until(lambda: d.stock("copper-plate") >= 10 and d.stock("iron-plate") >= 10, "plates for science", max_wait=300)
    craft_all(d, "automation-science-pack", 10)
    d.do("research", "automation")
    d.until(lambda: d.tech("automation"), "automation researched", max_wait=200)
    d.report("automation researched (10 packs, 1 lab)")
    if until == "research":
        return
    # two assemblers (gears, science packs) take over from the hands
    for kind in ("assembling-machine-1:iron-gear-wheel", "assembling-machine-1:automation-science-pack"):
        d.until(lambda: d.stock("iron-plate") >= 30 and d.stock("copper-plate") >= 6, "plates for an assembler", max_wait=300)
        craft_all(d, "assembling-machine-1", 1)
        poles_for(d, kind)
        d.do("build", kind)
    d.do("research", "logistic-science-pack")
    d.wait(6, long=True)
    d.report("assemblers make gears and automation science packs; logistic-science-pack research under way")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--until", choices=("burner", "lab", "research", "assembler"), default="assembler")
    ap.add_argument("--render", action="store_true", help="save a picture of the factory to runs/real_smoke.png")
    a = ap.parse_args()

    spec = MacroSpec()
    codec = MacroCodec(spec)
    backend = RealBackend(spec, 1, instance_ids=[a.instance], seed=a.seed)
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    t0 = time.time()
    try:
        d = Driver(env)
        print(f"map seed {backend.map_seeds[0]}: survey {backend.reset_info[0]}")
        d.report("start")
        opening(d, a.until)
        info = backend.info(0, entities=True)
        unconnected = [e for e in info["entities"] if e.get("connected") is False]
        print(f"\nexecutor: {info['machines']} serviced machines, {info['poles']} poles (+{info['extra_poles']} off-lattice), "
              f"pending {info['pending']}, rejected actions {info['rejects']} {info['last_reject']!r}, daemon runs {info['runs']}")
        print(f"electric entities not connected to a powered network: {unconnected}")
        print(f"reward terms: { {k: round(v, 3) for k, v in d.terms.items() if abs(v) > 1e-9} }")
        print(f"wall {time.time() - t0:.1f}s for {float(d.raw.t[0]) / 60:.1f} game minutes "
              f"({backend.total_ticks / max(backend.total_step_seconds, 1e-9):.0f} ticks/s incl. RCON)")
        if a.render:
            from factorio_rl.render import dump_world, render_world

            print("picture:", render_world(dump_world(backend.instances[0], radius=120), "runs/real_smoke.png"))
        if info["rejects"]:
            print("FAILED: the executor rejected actions that the mask allowed")
            return 1
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
