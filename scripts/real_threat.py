#!/usr/bin/env python3
"""What do the enemies do to a factory in the REAL game, and what do gun turrets change?

Measurements for the simulator's attack model (docs/EXECUTOR.md, "Defence").  Every run plays
the scripted strategist on a map with enemies (default enemy settings, pollution on) and samples
the enemy side of the game through the executor's ``macro_threat`` op:

    # no defence: pollution, evolution, first attack, waves, what they destroy
    .venv/bin/python scripts/real_threat.py --seeds 200 202 204 --hours 5
    # the same games with N gun turrets handed over after --give-at minutes and placed by the
    # executor's policy (BUILD(gun-turret) actions), loaded with one kind of ammunition
    .venv/bin/python scripts/real_threat.py --seeds 200 --turrets 0 8 24 60 --ammo firearm-magazine piercing-rounds-magazine

    # controlled waves: after --give-at minutes of normal play all enemies are removed, the
    # turrets are placed, and attack groups of growing size are sent against the factory (one
    # game per turret count, ammunition and unit type)
    .venv/bin/python scripts/real_threat.py --waves --seeds 200 --give-at 50 --turrets 0 8 24 60 --ammo firearm-magazine piercing-rounds-magazine

    # the strategist's own defence instead (it makes turrets and magazines itself)
    .venv/bin/python scripts/real_threat.py --defend --seeds 200 202 204 --hours 6

By default the strategist plays its peaceful policy (ScriptedConfig(defend=False)): turrets,
magazines and (optionally) repair packs come from the test-only cheat op and are placed with
BUILD actions; and the script adds one reflex the strategist lacks: while the pole network has
holes and no pole is in stock, it crafts poles (--no-heal switches that off).  Everything else is
played legitimately.  Runs are independent processes (one Factorio server each).  Results: a
table per run and runs/real_threat.json with the time series, every attack group and every loss.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ATTACK, BUILD_BASE = 5, 7  # defines.command.attack_area / build_base of a unit group


def strategist(spec, defend: bool):
    """The scripted strategist; without its own defence unless `defend`."""
    from factorio_rl.baselines.scripted import ScriptedConfig, ScriptedStrategist

    cfg = ScriptedConfig()
    if hasattr(cfg, "defend"):
        cfg.defend = bool(defend)
    elif defend:
        raise SystemExit("this ScriptedStrategist has no defence of its own")
    return ScriptedStrategist(spec, cfg)


def heal_reflex(spec, backend, raw, mask):
    """Poles for a broken network: the executor puts destroyed poles back as soon as the stockpile
    holds one, but the scripted strategist only makes poles when a placement needs them.
    -> an action index or None."""
    if backend.info(0)["broken_poles"] <= 0 or float(raw.stock[0, spec.pole_idx].sum()) >= 1:
        return None
    ix = spec.item_index
    a = spec.encode_action("craft", "small-electric-pole")
    if bool(mask[0, a]):
        return a
    if float(raw.stock[0, ix["wood"]]) < 1:
        a = spec.encode_action("mine", "wood")
    elif float(raw.stock[0, ix["copper-cable"]]) < 1:
        a = spec.encode_action("craft", "copper-cable")
    else:
        return None
    return a if bool(mask[0, a]) else None


def play(job: dict) -> dict:
    """One game: -> time series, attack groups, losses, summary."""
    import torch

    from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    from factorio_rl.spec import MacroCodec, MacroSpec

    torch.set_num_threads(1)
    seed, hours, n_turrets, ammo = job["seed"], job["hours"], job["turrets"], job["ammo"]
    spec = MacroSpec(defence=True)
    codec = MacroCodec(spec)
    backend = RealBackend(spec, 1, instance_ids=[job["instance"]], seed=seed,
                          cfg=RealConfig(enemies=True, reseed=False, executor={"threat_log": True}))
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e12, max_steps=10**9))
    strat = strategist(spec, job["defend"])
    ix = spec.item_index
    rows, groups, lost = [], [], []
    given = {"turrets": 0, "ammo": 0, "placed": 0, "pole_reflex": 0}
    t0 = time.time()
    try:
        obs, mask = env.reset()
        first = backend.threat(0)
        survey = backend.reset_info[0]
        next_sample, steps = 0.0, 0
        a_turret, k_turret = spec.encode_action("build", "gun-turret"), spec.kind_index["gun-turret"]
        rounds = max(1, job["rounds"])
        per_round = [n_turrets // rounds + (1 if k < n_turrets % rounds else 0) for k in range(rounds)]
        rounds_done = 0 if n_turrets else rounds
        while True:
            raw = env.raw
            t = float(raw.t[0])
            if rounds_done < rounds and t >= (job["give_at"] + rounds_done * job["round_every"]) * 60.0:
                n_now = per_round[rounds_done]
                rounds_done += 1
                items = {"gun-turret": n_now, ammo: n_now * job["mags"]}
                if job["repair"] and rounds_done == 1:
                    items["repair-pack"] = job["repair"]
                backend.cheat(0, items=items)
                given["turrets"] += n_now
                given["ammo"] += n_now * job["mags"]
                obs, mask, _, _, _ = env.step(torch.tensor([spec.A_WAIT]))
                for _ in range(int(env.raw.stock[0, ix["gun-turret"]])):  # (also what found no place last time)
                    if not bool(env.mask[0, a_turret]):
                        break
                    before = int(env.raw.machines[0, k_turret])
                    obs, mask, _, _, _ = env.step(torch.tensor([a_turret]))
                    given["placed"] += int(env.raw.machines[0, k_turret]) - before
                continue
            if t >= next_sample:
                next_sample += job["sample"] * 60.0
                th = backend.threat(0, since_group=len(groups), since_lost=len(lost))
                groups += th["groups"]
                lost += th["lost"]
                rows.append({
                    "t": t, "techs": int(raw.tech_done[0].sum()), "machines": int(raw.machines[0].sum()),
                    "working": float(raw.working[0].sum()), "emitted": th["emitted"], "absorbed": th["absorbed"],
                    "pollution": th["pollution"], "evolution": th["evolution"], "spawners": th["spawners"],
                    "nearest_spawner": th["nearest_spawner"], "units": th["units"], "kills": float(raw.kills[0]),
                    "losses": float(raw.losses[0]), "poles_lost": th["poles_lost"], "poles_healed": th["poles_healed"],
                    "turrets": float(raw.machines[0, spec.kind_index["gun-turret"]]),
                    "ammo_stock": float(raw.stock[0, ix[ammo]]), "repair_stock": float(raw.stock[0, ix["repair-pack"]]),
                    "rocket_parts": float(raw.rocket_parts[0]),
                })
                last = th
            if t >= hours * 3600.0:
                break
            action = heal_reflex(spec, backend, raw, mask) if job["heal"] else None
            if action is None:
                action = strat.act(raw, mask)
            else:
                action = torch.tensor([action])
                given["pole_reflex"] += 1
            obs, mask, _, done, info = env.step(action)
            steps += 1
            if bool(done[0]):
                rows.append({"t": info["episodes"][0]["game_hours"] * 3600.0, "launched": True})
                break
        final = last
        info = backend.info(0, entities=True) if not rows[-1].get("launched") else {}
    finally:
        env.close()
    out = {"job": job, "rows": rows, "groups": groups, "lost": lost, "given": given, "steps": steps, "wall_s": time.time() - t0,
           "start": {"spawners": first["spawners"], "nearest_spawner": first["nearest_spawner"], "worms": first["worms"],
                     "units": first["units"], "wells": survey["wells"], "nearest_well": survey.get("nearest_well")},
           "final": {k: final[k] for k in ("kills", "deaths", "lost_by_kind", "hits", "hit_count", "hit_by", "emitted_by", "absorbed_by")},
           "rejected": backend.rejected_actions[0], "blocked": backend.blocked_actions[0],
           "turret_ammo_left": info.get("turret_ammo"), "launched": bool(rows[-1].get("launched")),
           "turrets_at": [[e["x"], e["y"]] for e in info.get("entities") or [] if e["kind"] == "gun-turret"]}
    out["summary"] = summarise(out)
    return out


WAVES = {"small-biter": (5, 10, 20, 40, 80, 160), "medium-biter": (5, 10, 20, 40, 80), "big-biter": (5, 10, 20, 40),
         "small-spitter": (10, 20, 40), "medium-spitter": (10, 20, 40)}

SPAWN = ("local s = game.surfaces.nauvis local g = s.create_unit_group{position = {%f, %f}, force = 'enemy'} "
         "for i = 1, %d do local p = s.find_non_colliding_position('%s', {%f + (i %% 8) * 2, %f + math.floor(i / 8) * 2}, 40, 0.5) "
         "g.add_member(s.create_entity{name = '%s', position = p, force = 'enemy'}) end "
         "g.set_command{type = defines.command.attack_area, destination = {%f, %f}, radius = 30, "
         "distraction = defines.distraction.by_anything} g.start_moving() rcon.print(#g.members)")
CLEAR = ("local s = game.surfaces.nauvis local n = 0 for _, e in pairs(s.find_entities_filtered{force = 'enemy'}) do "
         "if e.valid then e.destroy() n = n + 1 end end game.map_settings.enemy_expansion.enabled = false rcon.print(n)")
ALIVE = "rcon.print(game.surfaces.nauvis.count_entities_filtered{force = 'enemy', type = 'unit', position = {%f, %f}, radius = %f})"


def play_waves(job: dict) -> dict:
    """A factory grown by the scripted strategist, N turrets placed by the executor, then attack
    groups of one unit type and growing size, alternately from the side of the nearest nest and
    from the opposite side.  Every wave gets three game minutes; what is left of it is removed."""
    import math

    import torch

    from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    from factorio_rl.spec import MacroCodec, MacroSpec

    torch.set_num_threads(1)
    seed, n_turrets, ammo, unit = job["seed"], job["turrets"], job["ammo"], job["unit"]
    spec = MacroSpec(defence=True)
    codec = MacroCodec(spec)
    backend = RealBackend(spec, 1, instance_ids=[job["instance"]], seed=seed,
                          cfg=RealConfig(enemies=True, reseed=False, executor={"threat_log": True}))
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e12, max_steps=10**9))
    strat = strategist(spec, False)
    ix, k_turret = spec.item_index, spec.kind_index["gun-turret"]
    wait = torch.tensor([spec.A_WAIT])
    t0 = time.time()
    rows = []
    try:
        obs, mask = env.reset()
        while float(env.raw.t[0]) < job["give_at"] * 60.0:
            obs, mask, _, _, _ = env.step(strat.act(env.raw, mask))
        inst = backend.instances[0]
        th = backend.threat(0)
        removed = int(inst.lua(CLEAR, timeout=120))  # no natural attacks from here on
        ents = backend.info(0, entities=True)["entities"]
        cx = sum(e["x"] for e in ents) / len(ents)
        cy = sum(e["y"] for e in ents) / len(ents)
        radius = max(math.hypot(e["x"] - cx, e["y"] - cy) for e in ents)
        if n_turrets:
            items = {"gun-turret": n_turrets, ammo: n_turrets * job["mags"]}
            if job["repair"]:
                items["repair-pack"] = job["repair"]
            backend.cheat(0, items=items)
            env.step(wait)
            a_turret = torch.tensor([spec.encode_action("build", "gun-turret")])
            for _ in range(n_turrets):
                if not bool(env.mask[0, a_turret[0]]):
                    break
                env.step(a_turret)
        env.step(wait)
        placed = int(env.raw.machines[0, k_turret])
        machines0 = int(env.raw.machines[0].sum()) - placed
        # where the nearest nest was: waves come alternately from there and from the other side
        nest = th.get("nearest_spawner_at") or {"x": 1.0, "y": 0.0}
        ang = math.atan2(nest["y"] - cy, nest["x"] - cx)
        alive = ALIVE % (cx, cy, radius + 150)
        for k, n in enumerate(WAVES[unit]):
            before = env.raw
            ammo0 = float(before.stock[0, ix[ammo]]) + backend.info(0)["turret_ammo"]
            side = ang + (math.pi if k % 2 else 0.0)
            sx, sy = cx + (radius + 60) * math.cos(side), cy + (radius + 60) * math.sin(side)
            assert int(inst.lua(SPAWN % (sx, sy, n, unit, sx, sy, unit, cx, cy))) == n
            seconds = 0
            while seconds < 180:  # three game minutes per wave
                env.step(wait)
                seconds += 10
                if int(inst.lua(alive)) == 0:
                    break
            after = env.raw
            survivors = int(inst.lua(alive))
            ammo1 = float(after.stock[0, ix[ammo]]) + backend.info(0)["turret_ammo"]
            rows.append({"unit": unit, "n": n, "kills": float(after.kills[0] - before.kills[0]),
                         "machines_lost": float(after.losses[0] - before.losses[0]) - float(before.machines[0, k_turret] - after.machines[0, k_turret]),
                         "turrets_lost": float(before.machines[0, k_turret] - after.machines[0, k_turret]),
                         "magazines": ammo0 - ammo1, "seconds": seconds, "survivors": survivors,
                         "machines_left": int(after.machines[0].sum() - after.machines[0, k_turret]), "turrets_left": int(after.machines[0, k_turret])})
            if survivors:
                inst.lua("for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{force = 'enemy', type = 'unit'}) do e.destroy() end")
            if rows[-1]["machines_left"] < 0.3 * machines0:
                break  # the factory is gone
    finally:
        env.close()
    return {"job": job, "waves": rows, "machines": machines0, "turrets_placed": placed, "radius": radius, "enemies_removed": removed,
            "nearest_spawner": th["nearest_spawner"], "wall_s": time.time() - t0}


def report_waves(run: dict) -> None:
    j = run["job"]
    print(f"\n=== seed {j['seed']}: waves of {j['unit']}s against {run['machines']} machines (within {run['radius']:.0f} tiles) defended by "
          f"{run['turrets_placed']} gun turrets" + (f" with {j['ammo']}" if j["turrets"] else "") + f" - {run['wall_s']:.0f} s wall ===")
    print(f"  {'wave':>5} {'killed':>6} {'machines lost':>13} {'turrets lost':>12} {'magazines':>9} {'mag/kill':>8} {'seconds':>7} {'left: machines / turrets':>24}")
    for w in run["waves"]:
        mk = f"{w['magazines'] / w['kills']:.2f}" if w["kills"] else "-"
        print(f"  {w['n']:5d} {w['kills']:6.0f} {w['machines_lost']:13.0f} {w['turrets_lost']:12.0f} {w['magazines']:9.0f} {mk:>8} "
              f"{w['seconds']:7.0f} {w['machines_left']:13d} / {w['turrets_left']}")


def summarise(run: dict) -> dict:
    rows = [r for r in run["rows"] if "machines" in r]
    attacks = [g for g in run["groups"] if g.get("command") == ATTACK]
    settlers = [g for g in run["groups"] if g.get("command") == BUILD_BASE]
    lost = run["lost"]
    hours = max(1, int(rows[-1]["t"] // 3600) + (1 if rows[-1]["t"] % 3600 > 60 else 0))
    per_hour = []
    for h in range(hours):
        lo, hi = h * 3600.0, (h + 1) * 3600.0
        a = [g for g in attacks if lo <= g["tick"] / 60 < hi]
        units = Counter()
        for g in a:
            units.update(g["units"])
        r0 = max((r for r in rows if r["t"] <= lo + 1), key=lambda r: r["t"], default=rows[0])
        r1 = max((r for r in rows if r["t"] <= hi + 1), key=lambda r: r["t"], default=rows[-1])
        per_hour.append({
            "hour": h + 1, "pollution_per_min": (r1["emitted"] - r0["emitted"]) / max((r1["t"] - r0["t"]) / 60.0, 1e-9),
            "evolution_end": r1["evolution"], "attack_groups": len(a), "attack_units": sum(g["n"] for g in a),
            "largest_group": max((g["n"] for g in a), default=0), "unit_types": dict(units),
            "machines_lost": sum(1 for x in lost if lo <= x["tick"] / 60 < hi), "kills": r1["kills"] - r0["kills"],
            "machines_end": r1["machines"], "working_end": r1["working"], "settler_groups": sum(1 for g in settlers if lo <= g["tick"] / 60 < hi),
        })
    kinds = Counter(x["kind"].split(":")[0] for x in lost)
    killers = Counter(x.get("by") or "?" for x in lost)
    machines_lost = [x for x in lost if x["kind"] != "gun-turret"]
    turrets_at = run.get("turrets_at") or []
    covered = sum(1 for x in machines_lost if any((x["x"] - tx) ** 2 + (x["y"] - ty) ** 2 <= 18 ** 2 for tx, ty in turrets_at))
    near_spawn = sum(1 for x in machines_lost if x["x"] ** 2 + x["y"] ** 2 <= 60 ** 2)

    def loss_time(k: int):  # game hour of the k-th machine lost
        return machines_lost[k - 1]["tick"] / 216000.0 if len(machines_lost) >= k else None
    total_kills = rows[-1]["kills"]
    ammo_used = None
    if run["given"]["ammo"]:
        ammo_used = run["given"]["ammo"] - rows[-1]["ammo_stock"] - (run.get("turret_ammo_left") or 0)
    return {
        "first_attack_group_h": attacks[0]["tick"] / 216000.0 if attacks else None,
        "first_loss_h": lost[0]["tick"] / 216000.0 if lost else None,
        "attack_groups": len(attacks), "attack_units": sum(g["n"] for g in attacks),
        "mean_group": sum(g["n"] for g in attacks) / len(attacks) if attacks else 0.0,
        "largest_group": max((g["n"] for g in attacks), default=0), "settler_groups": len(settlers),
        "machines_lost": len(lost), "lost_by_machine": dict(kinds.most_common()), "lost_to": dict(killers.most_common()),
        "loss_1_h": loss_time(1), "loss_10_h": loss_time(10), "loss_50_h": loss_time(50),
        "lost_in_turret_range": covered, "lost_within_60_of_spawn": near_spawn, "machines_lost_not_turrets": len(machines_lost),
        "working_end": rows[-1]["working"],
        "kills": total_kills, "ammo_used": ammo_used, "ammo_per_kill": (ammo_used / total_kills) if ammo_used and total_kills else None,
        "turrets_end": rows[-1]["turrets"], "machines_end": rows[-1]["machines"], "techs_end": rows[-1]["techs"],
        "evolution_end": rows[-1]["evolution"], "per_hour": per_hour,
    }


def report(run: dict) -> None:
    j, s = run["job"], run["summary"]
    st = run["start"]
    title = f"seed {j['seed']}: {j['turrets']} gun turrets" + (f" with {j['ammo']} (handed over at {j['give_at']} min, {run['given']['placed']} placed)" if j["turrets"] else "")
    if j.get("defend"):
        title += f" + the strategist's own defence ({s['turrets_end']:.0f} turrets standing at the end)"
    print(f"\n=== {title} - {j['hours']} game hours, {run['steps']} decisions, {run['wall_s']:.0f} s wall ===")
    print(f"  map: {st['spawners']} enemy spawners within 1000 tiles, the nearest {st['nearest_spawner']:.0f} tiles away; {st['units']} units, {st['worms']} worms")
    fa, fl = s["first_attack_group_h"], s["first_loss_h"]
    print(f"  first attack group sets off at {fa:.2f} h" if fa is not None else "  no attack group", end="")
    print(f"; first machine lost at {fl:.2f} h" if fl is not None else "; no machine lost")
    print(f"  {s['attack_groups']} attack groups, {s['attack_units']} units (mean {s['mean_group']:.1f}, largest {s['largest_group']}); "
          f"{s['settler_groups']} expansion parties; kills {s['kills']:.0f}; machines lost {s['machines_lost']} {s['lost_by_machine']}")
    if s["ammo_used"] is not None:
        apk = f"{s['ammo_per_kill']:.2f}" if s["ammo_per_kill"] else "-"
        print(f"  magazines used {s['ammo_used']:.0f} ({apk} per kill); turrets left {s['turrets_end']:.0f} of {run['given']['placed']}")

    def hh(v):
        return f"{v:.2f} h" if v is not None else "never"
    n = s["machines_lost_not_turrets"]
    print(f"  1st / 10th / 50th machine lost at {hh(s['loss_1_h'])} / {hh(s['loss_10_h'])} / {hh(s['loss_50_h'])}; of {n} machines lost "
          f"{s['lost_in_turret_range']} stood within 18 tiles of a turret, {s['lost_within_60_of_spawn']} within 60 tiles of the spawn; "
          f"at the end {s['techs_end']} technologies, {s['machines_end']} machines, {s['working_end']:.0f} working")
    print(f"  {'hour':>4} {'pollution/min':>13} {'evolution':>9} {'groups':>6} {'units':>5} {'largest':>7} {'kills':>6} {'lost':>5} {'machines':>8} {'working':>7}  unit types")
    for h in s["per_hour"]:
        print(f"  {h['hour']:4d} {h['pollution_per_min']:13.0f} {h['evolution_end']:9.4f} {h['attack_groups']:6d} {h['attack_units']:5d} {h['largest_group']:7d} "
              f"{h['kills']:6.0f} {h['machines_lost']:5d} {h['machines_end']:8d} {h['working_end']:7.0f}  {h['unit_types']}")
    hits = run["final"]["hits"]
    if hits:
        total = sum(hits.values())
        top = sorted(hits.items(), key=lambda kv: -kv[1])[:8]
        print("  damage taken by entity:", ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in top))
    if run["rejected"] or run["blocked"]:
        print(f"  executor: {run['rejected']} refused actions, {run['blocked']} builds blocked by enemy units on the site")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[200, 202, 204])
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--turrets", type=int, nargs="*", default=[0], help="gun turrets handed over (one run per value)")
    ap.add_argument("--ammo", nargs="*", default=["firearm-magazine"], help="magazine type(s) the turrets get (one run per type)")
    ap.add_argument("--mags", type=int, default=100, help="magazines handed over per turret")
    ap.add_argument("--repair", type=int, default=0, help="repair packs handed over with the turrets")
    ap.add_argument("--give-at", type=float, default=30.0, help="game minute at which the turrets are handed over and placed")
    ap.add_argument("--rounds", type=int, default=1, help="hand the turrets over in this many equal instalments ...")
    ap.add_argument("--round-every", type=float, default=30.0, help="... this many game minutes apart")
    ap.add_argument("--sample", type=float, default=5.0, help="game minutes between two samples")
    ap.add_argument("--waves", action="store_true", help="controlled waves against a factory of --give-at minutes (see above)")
    ap.add_argument("--units", nargs="*", default=["small-biter", "medium-biter", "big-biter"], help="--waves: unit types (one game each)")
    ap.add_argument("--no-heal", action="store_true", help="without the reflex that crafts poles for a broken network")
    ap.add_argument("--defend", action="store_true", help="let the strategist build its own defence (ScriptedConfig.defend)")
    ap.add_argument("--instance-base", type=int, default=13)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("runs/real_threat.json"))
    a = ap.parse_args()

    jobs = []
    for seed in a.seeds:
        for n in a.turrets:
            for ammo in (a.ammo if n else a.ammo[:1]):
                for unit in (a.units if a.waves else [None]):
                    jobs.append({"seed": seed, "hours": a.hours, "turrets": n, "ammo": ammo, "mags": a.mags, "repair": a.repair,
                                 "give_at": a.give_at, "sample": a.sample, "unit": unit, "heal": not a.no_heal,
                                 "rounds": a.rounds, "round_every": a.round_every, "defend": a.defend})
    for k, j in enumerate(jobs):
        j["instance"] = a.instance_base + k % max(1, min(a.workers, 16))
    results = []
    workers = max(1, min(a.workers, len(jobs)))
    for start in range(0, len(jobs), workers):  # batches: an instance id is used by one job at a time
        batch = jobs[start:start + workers]
        with ProcessPoolExecutor(len(batch)) as pool:
            for run in pool.map(play_waves if a.waves else play, batch):
                results.append(run)
                (report_waves if a.waves else report)(run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1))
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
