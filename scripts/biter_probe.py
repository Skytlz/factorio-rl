#!/usr/bin/env python3
"""What do the biters do to the agent's factory?  Play a policy on a map WITH enemies and log
the threat side of the game next to the usual progress numbers.

    .venv/bin/python scripts/biter_probe.py --policy ckpt:runs/x/ckpt_latest.pt --seed 200 --max-hours 6

Every ``--every`` decisions it records: entities the player force owns and has lost, enemy
evolution, pollution, the number of enemy spawners/units near the base and the distance to the
nearest spawner.  Output: runs/play/<name>.threat.json and a summary table.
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
from factorio_rl.envs.real_backend import RealBackend, RealConfig  # noqa: E402
from factorio_rl.spec import MacroCodec, MacroSpec  # noqa: E402

PROBE = r"""
local s = game.surfaces.nauvis
local f = game.forces.player
local c = f.get_spawn_position(s)
local R = %d
local area = {{c.x - R, c.y - R}, {c.x + R, c.y + R}}
local lost, killed = 0, 0
local ks = f.get_kill_count_statistics(s)
for _, n in pairs(ks.output_counts) do lost = lost + n end
for _, n in pairs(ks.input_counts) do killed = killed + n end
local spawners = s.find_entities_filtered{area = area, type = "unit-spawner", force = "enemy"}
local nearest = nil
for _, e in ipairs(spawners) do
  local d = math.sqrt((e.position.x - c.x) ^ 2 + (e.position.y - c.y) ^ 2)
  if not nearest or d < nearest then nearest = d end
end
rcon.print(helpers.table_to_json({
  owned = s.count_entities_filtered{area = area, force = f} - 1,
  lost = lost, killed = killed,
  evolution = game.forces.enemy.get_evolution_factor(s),
  pollution = s.get_total_pollution(),
  spawners = #spawners,
  units = s.count_entities_filtered{area = area, type = "unit", force = "enemy"},
  nearest_spawner = nearest,
  turrets = s.count_entities_filtered{area = area, force = f, type = {"ammo-turret", "electric-turret", "fluid-turret"}},
}))
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--instance", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--radius", type=int, default=700)
    ap.add_argument("--no-enemies", action="store_true", help="control run on the same seed without enemies")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    spec = MacroSpec()
    codec = MacroCodec(spec, "cpu")
    backend = RealBackend(spec, 1, instance_ids=[a.instance], seed=a.seed,
                          cfg=RealConfig(map_gen={"enemies": not a.no_enemies},
                                         executor={"ore_radius": 448, "disable_pollution": False}))  # the executor disables pollution by default
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=a.max_hours * 3600.0, max_steps=a.max_steps))
    if a.policy == "scripted":
        from factorio_rl.baselines.scripted import ScriptedStrategist

        strat = ScriptedStrategist(spec)
        act = lambda raw, mask, obs: strat.act(raw, mask)
    elif a.policy.startswith("ckpt:"):
        from factorio_rl.agent.model import Policy

        pol = Policy.load(a.policy[5:], device="cpu", spec=spec, seed=a.seed)
        act = lambda raw, mask, obs: pol.act(obs, mask, deterministic=False)
    else:
        raise SystemExit("policy must be 'scripted' or ckpt:<path>")
    name = a.name or f"biters_{'off' if a.no_enemies else 'on'}_{a.policy.split(':')[0]}_s{a.seed}"
    rows = []
    t0 = time.time()
    try:
        obs, mask = env.reset()
        inst = backend.instances[0]
        for i in range(a.max_steps):
            if i % a.every == 0:
                raw = env.raw
                p = json.loads(inst.lua(PROBE % a.radius, timeout=120))
                p.update(step=i, hours=float(raw.t[0]) / 3600.0, techs=int(raw.tech_done[0].sum()),
                         machines=int(raw.machines[0].sum()), working=float(raw.working[0].sum()))
                rows.append(p)
                near = p["nearest_spawner"]
                print(f"step {i:5d}  {p['hours']:5.2f} h  techs {p['techs']:2d}  machines {p['machines']:4d} (working {p['working']:5.0f})  "
                      f"owned {p['owned']:4d}  LOST {p['lost']:4d}  killed {p['killed']:4d}  evolution {p['evolution']:.3f}  "
                      f"pollution {p['pollution']:9.0f}  spawners {p['spawners']:3d} (nearest {near if near is None else round(near)})  units {p['units']:3d}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            obs, mask, reward, done, info = env.step(act(env.raw, mask, obs))
            if bool(done[0]):
                print("episode ended:", info["episodes"][0])
                break
    finally:
        env.close()
    out = Path("runs/play") / f"{name}.threat.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
