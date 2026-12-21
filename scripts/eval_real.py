#!/usr/bin/env python3
"""Evaluate a policy on several REAL maps (one headless Factorio server per episode, in parallel).

    .venv/bin/python scripts/eval_real.py --policy ckpt:runs/sim_slots_v1/ckpt_latest.pt --seeds 100 200 300 400 \
        --parallel 4 --tag slots_v1
    .venv/bin/python scripts/eval_real.py --policy scripted --first-seed 1000 --n 8 --parallel 4 --tag scripted

Every episode is one `scripts/play.py --backend real` process (trace, log and picture under
runs/play/); this script only schedules them and tabulates the outcomes into
runs/eval_real_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from factorio_rl.spec import LOGISTICS_SELECTABLE  # noqa: E402
from factorio_rl.trace import Trace  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--instance-base", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=14.0)
    ap.add_argument("--max-steps", type=int, default=9000)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--enemies", action="store_true")
    ap.add_argument("--map-preset", default=None, metavar="NAME", help="play.py --map-preset (one of the game's map presets)")
    ap.add_argument("--defence", action="store_true", help="the defence MDP (policies trained with --defence)")
    ap.add_argument("--research-switch", action="store_true",
                    help="the MDP with research switching (policies trained with --research-switch; not for --policy scripted)")
    ap.add_argument("--logistics", choices=LOGISTICS_SELECTABLE, default=None,
                    help="the logistics MDP (policies trained with --logistics); the abstraction header of the result is "
                         "still 'virtual logistics' until the executor of slice E reports real movement")
    ap.add_argument("--force-research", action="store_true",
                    help="the MDP in which idle laboratories must start a research that can run (policies trained with "
                         "--force-research)")
    ap.add_argument("--craft-cap", action="store_true", help="MacroSpec(craft_cap=True) (policies trained with --craft-cap)")
    ap.add_argument("--force-launch", action="store_true", help="MacroSpec(force_launch=True) (policies trained with --force-launch)")
    ap.add_argument("--landfill", action="store_true", help="MacroSpec(landfill=True) (policies trained with --landfill)")
    ap.add_argument("--job-materials", action="store_true",
                    help="--policy scripted with --logistics inserters: the strategist crafts a furnace cell's bill so that furnace BUILDs run as jobs (opt-in; docs/EXECUTOR.md 14.4)")
    ap.add_argument("--hand-window", type=float, default=0.0, metavar="SECONDS",
                    help="passed to play.py: the executor holds products back from machines this long, for hand crafts (0, the default: not at all)")
    ap.add_argument("--fair-share", action="store_true",
                    help="passed to play.py: the executor shares a short ingredient among the machines in proportion to what each draws at full speed")
    ap.add_argument("--bill-idle-patience", action="store_true",
                    help="passed to play.py (with --job-materials): the strategist's bill patience counts from the builder's last busy decision (docs/SCRIPTED_EXECUTOR.md section 8)")
    ap.add_argument("--min-wells", type=int, default=0,
                    help="the executor widens its oil search until it knows this many wells (0: its default, 8)")
    ap.add_argument("--craft-ticks", type=int, default=None, metavar="TICKS",
                    help="MacroSpec(craft_ticks=TICKS) (policies trained with --craft-ticks)")
    ap.add_argument("--step-limit-terminal", action="store_true",
                    help="EnvConfig(step_limit_terminal=True) (policies trained with --env-cfg step_limit_terminal=True; "
                         "give the --max-steps of their training)")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    if a.craft_ticks is not None and a.craft_ticks < 1:  # as train_macro.py: 0 is not a way to say "the default"
        ap.error(f"--craft-ticks must be at least 1, got {a.craft_ticks} (leave the option out for the default)")
    if a.job_materials and not (a.logistics == "inserters" and a.policy == "scripted"):
        ap.error("--job-materials needs --logistics inserters and --policy scripted")
    if a.bill_idle_patience and not a.job_materials:
        ap.error("--bill-idle-patience needs --job-materials")
    if a.research_switch and a.policy == "scripted":  # play.py refuses it (see there); say so before a game is started
        ap.error("--policy scripted cannot be evaluated with --research-switch: the scripted strategist would replace the "
                 "running research at almost every decision.  Its baseline is the evaluation without --research-switch.")

    seeds = a.seeds if a.seeds else [a.first_seed + 2 * i for i in range(a.n)]  # seeds 2n and 2n+1 are the same map
    py = sys.executable  # the interpreter that runs this script (not a hardcoded .venv/bin/python, which does not exist on Windows)
    pending = list(seeds)
    running: dict[int, tuple[subprocess.Popen, int, float]] = {}
    free = list(range(a.instance_base, a.instance_base + a.parallel))
    walls: dict[int, float] = {}
    t0 = time.time()
    (ROOT / "runs" / "play").mkdir(parents=True, exist_ok=True)  # each game's .log goes here; a fresh checkout or worktree has no runs/
    while pending or running:
        while pending and free:
            seed, inst = pending.pop(0), free.pop(0)
            name = f"real_{a.tag}_s{seed}"
            cmd = [py, str(ROOT / "scripts" / "play.py"), "--backend", "real", "--policy", a.policy, "--instance", str(inst),
                   "--seed", str(seed), "--max-hours", str(a.max_hours), "--max-steps", str(a.max_steps), "--quiet", "--name", name]
            if not a.no_render:
                cmd.append("--render")
            if a.enemies:
                cmd.append("--enemies")
            if a.map_preset:
                cmd.extend(["--map-preset", a.map_preset])
            if a.defence:
                cmd.append("--defence")
            if a.research_switch:
                cmd.append("--research-switch")
            if a.logistics:
                cmd.extend(["--logistics", a.logistics])
            if a.force_research:
                cmd.append("--force-research")
            if a.craft_cap:
                cmd.append("--craft-cap")
            if a.force_launch:
                cmd.append("--force-launch")
            if a.landfill:
                cmd.append("--landfill")
            if a.job_materials:
                cmd.append("--job-materials")
            if a.bill_idle_patience:
                cmd.append("--bill-idle-patience")
            if a.step_limit_terminal:
                cmd.append("--step-limit-terminal")
            if a.craft_ticks is not None:
                cmd += ["--craft-ticks", str(a.craft_ticks)]
            if a.min_wells:
                cmd += ["--min-wells", str(a.min_wells)]
            if a.hand_window:
                cmd += ["--hand-window", str(a.hand_window)]
            if a.fair_share:
                cmd += ["--fair-share"]
            log = open(ROOT / "runs" / "play" / f"{name}.log", "w")
            running[seed] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), inst, time.time())
        time.sleep(1.0)
        for seed, (proc, inst, started) in list(running.items()):
            if proc.poll() is not None:
                walls[seed] = time.time() - started
                free.append(inst)
                del running[seed]
                print(f"  seed {seed} finished ({walls[seed]:.0f}s, exit {proc.returncode}); {len(pending)} pending, {len(running)} running", flush=True)

    rows = []
    for seed in seeds:
        path = ROOT / "runs" / "play" / f"real_{a.tag}_s{seed}.jsonl"
        if not path.exists():
            rows.append({"seed": seed, "error": "no trace (see the .log)"})
            continue
        tr = Trace.load(path)
        end = tr.steps[-1]["after"]
        last_full = tr.steps[-2]["after"] if len(tr.steps) > 1 else end
        rows.append({
            "seed": seed, "launched": bool(end["launched"]), "game_hours": end["t"] / 3600.0, "decisions": len(tr.steps),
            "techs": len(end["techs"]), "rocket_parts": end["rocket_parts"], "return": tr.total_reward(),
            "machines": int(sum(last_full["machines"].values())), "invalid": sum(1 for s in tr.steps if not s["valid"]),
            "iron_ore_mined": last_full["produced"].get("iron-ore", 0.0), "wall_s": walls.get(seed),
            "start_slots": tr.start.get("spots_free"),
            # with enemies: what the defence cost and what it held
            "evolution": last_full.get("evolution", 0.0), "kills": last_full.get("kills", 0.0), "losses": last_full.get("losses", 0.0),
            "turrets": int(sum(n for k, n in last_full["machines"].items() if k in ("gun-turret", "flamethrower-turret"))),
            "magazines": last_full["produced"].get("firearm-magazine", 0.0) + last_full["produced"].get("piercing-rounds-magazine", 0.0),
        })
    out = ROOT / "runs" / f"eval_real_{a.tag}.json"
    out.write_text(json.dumps({"policy": a.policy, "enemies": a.enemies, "map_preset": a.map_preset, "max_hours": a.max_hours, "max_steps": a.max_steps,
                                **{k: getattr(a, k) for k in ("defence", "research_switch", "logistics", "force_research", "craft_cap", "force_launch",
                                                       "step_limit_terminal", "craft_ticks", "min_wells")},
                                **({"landfill": True} if a.landfill else {}),
                                "episodes": rows}, indent=1))

    print(f"\n{a.policy} on {len(seeds)} real maps  ({time.time() - t0:.0f}s wall, {a.parallel} servers in parallel)")
    war = "  evol  kills  lost turrets" if a.enemies else ""
    print(f"{'seed':>6s} {'launched':>9s} {'game h':>7s} {'decisions':>10s} {'techs':>6s} {'parts':>6s} {'machines':>9s} {'return':>8s} {'wall s':>7s}{war}")
    for r in rows:
        if "error" in r:
            print(f"{r['seed']:6d}  {r['error']}")
            continue
        print(f"{r['seed']:6d} {str(r['launched']):>9s} {r['game_hours']:7.2f} {r['decisions']:10d} {r['techs']:6d} {r['rocket_parts']:6.0f} "
              f"{r['machines']:9d} {r['return']:8.1f} {r['wall_s'] or 0:7.0f}"
              + (f"  {r['evolution']:.2f} {r['kills']:6.0f} {r['losses']:5.0f} {r['turrets']:7d}" if a.enemies else ""))
    ok = [r for r in rows if r.get("launched")]
    print(f"\nlaunched {len(ok)}/{len(rows)}" + (f"; game hours of the launches: median {statistics.median(r['game_hours'] for r in ok):.2f}, "
          f"min {min(r['game_hours'] for r in ok):.2f}, max {max(r['game_hours'] for r in ok):.2f}" if ok else ""))
    print(f"summary: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
