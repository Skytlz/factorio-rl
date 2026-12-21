"""Paired evaluation of trained policies in two simulator configurations: the same policies on the same maps, a SimConfig field off and on.

    .venv/bin/python scripts/eval_sim_cfg.py runs/sim_ac_s1 runs/sim_ac_s2 --toggle oil_depletion
    .venv/bin/python scripts/eval_sim_cfg.py runs/sim_ac_s1 runs/sim_ac_s2 --toggle oil_depletion --sim-cfg "{'oil_wells': (4, 4)}"

Every run plays ``--games`` simulated games under its own ``run.json`` settings (the runs must share them), with the field ``False`` and
then ``True``, on the same env seed; ``--sim-cfg`` sets more SimConfig fields for both.  Prints the launch rate, game hours, decisions,
techs and return per run and writes them to ``--out``.  The table of docs/SIM.md section 6 (oil wells) came from this script.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (each with run.json and the checkpoint)")
    ap.add_argument("--toggle", required=True, help="the boolean SimConfig field to play off and on")
    ap.add_argument("--sim-cfg", default="{}", help="more SimConfig fields for both sides, a Python dict literal")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--ckpt", default="ckpt_latest.pt")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="JSON file for the results (default: none)")
    a = ap.parse_args(argv)

    import torch
    from select_checkpoint import evaluate_batch

    from factorio_rl.train_macro import _duration_table

    runs = [Path(r) for r in a.runs]
    sets = [json.loads((r / "run.json").read_text())["settings"] for r in runs]
    if any(s != sets[0] for s in sets):
        raise SystemExit("the runs were trained with different settings; evaluate them separately")
    extra = ast.literal_eval(a.sim_cfg)
    torch.set_float32_matmul_precision("high")
    res = {"toggle": a.toggle, "sim_cfg": extra, "games": a.games, "seed": a.seed}
    for on in (False, True):
        st = {**sets[0], "sim_cfg": {**(sets[0].get("sim_cfg") or {}), **extra, a.toggle: on}}
        t0 = time.time()
        out, _ = evaluate_batch(st, [r / a.ckpt for r in runs], a.games, torch.device(a.device), a.seed, _duration_table(st))
        res[str(on)] = {r.name: s for r, s in zip(runs, out)}
        for r, s in zip(runs, out):
            if isinstance(s, str):
                print(f"{a.toggle}={on!s:5} {r.name:12s} {s}", flush=True)
                continue
            print(f"{a.toggle}={on!s:5} {r.name:12s} launched {100 * s['launched_rate']:5.1f} %  hours {s['game_hours_mean']:5.2f}  "
                  f"decisions {s['length_mean']:6.0f}  techs {s['techs_mean']:5.1f}  return {s['return_mean']:7.2f}", flush=True)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
