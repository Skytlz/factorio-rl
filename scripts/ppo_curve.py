#!/usr/bin/env python3
"""Print the learning curve of a PPO run (runs/<name>/progress.csv) as a text table.

    .venv/bin/python scripts/ppo_curve.py runs/sim_v1                 # about 20 evenly spaced updates
    .venv/bin/python scripts/ppo_curve.py runs/sim_v1 --rows 40 --cols steps episode/techs_mean loss/entropy
    .venv/bin/python scripts/ppo_curve.py runs/sim_v1 --list          # the available columns

(``scripts/plot_training.py`` draws the same file as a picture.)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.agent.logger import read_progress  # noqa: E402

DEFAULT_COLS = ("update", "steps", "wall_s", "fps", "episode/return_mean", "episode/length_mean", "episode/game_hours_mean",
                "episode/launched_rate", "episode/techs_mean", "episode/techs_max", "episode/rocket_parts_max",
                "episode/total", "reward/step_mean", "loss/entropy", "loss/approx_kl", "loss/explained_var")
SHORT = {"episode/return_mean": "ep_ret", "episode/length_mean": "ep_len", "episode/game_hours_mean": "ep_hrs",
         "episode/launched_rate": "win", "episode/techs_mean": "techs", "episode/techs_max": "techs_max",
         "episode/rocket_parts_max": "parts_max", "episode/total": "episodes", "reward/step_mean": "r/step",
         "loss/entropy": "entropy", "loss/approx_kl": "kl", "loss/explained_var": "expl_var", "wall_s": "wall_s"}


def fmt(key: str, v: float) -> str:
    if not math.isfinite(v):
        return "-"
    if key in ("update", "steps", "episode/total", "episode/count", "fps", "wall_s") or v == int(v) and abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run directory (contains progress.csv)")
    ap.add_argument("--rows", type=int, default=20, help="number of evenly spaced updates to print (0 = all)")
    ap.add_argument("--cols", nargs="*", default=None, help="columns to print (default: the main statistics)")
    ap.add_argument("--list", action="store_true", help="list the available columns and exit")
    a = ap.parse_args()
    rows = read_progress(a.run)
    if not rows:
        print(f"{a.run}/progress.csv has no rows")
        return 1
    if a.list:
        print("\n".join(rows[0]))
        return 0
    cols = [c for c in (a.cols or DEFAULT_COLS) if c in rows[0]]
    n = len(rows)
    keep = range(n) if a.rows <= 0 or n <= a.rows else sorted({round(i * (n - 1) / (a.rows - 1)) for i in range(a.rows)})
    table = [[SHORT.get(c, c) for c in cols]] + [[fmt(c, rows[i][c]) for c in cols] for i in keep]
    width = [max(len(r[j]) for r in table) for j in range(len(cols))]
    for r in table:
        print("  ".join(x.rjust(w) for x, w in zip(r, width)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
