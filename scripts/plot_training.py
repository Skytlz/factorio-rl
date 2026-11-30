#!/usr/bin/env python3
"""Plot the learning curves of one or more PPO runs (runs/<name>/progress.csv).

    .venv/bin/python scripts/plot_training.py runs/sim_v1 [runs/sim_v2 ...] --out runs/sim_v1/curves.png
    .venv/bin/python scripts/plot_training.py runs/sim_v1 --x wall     # hours of wall-clock on the x axis
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

PANELS = [
    ("episode/return_mean", "episode return (mean of recent episodes)"),
    ("episode/techs_mean", "technologies researched per episode (mean; dashed: max)"),
    ("episode/launched_rate", "fraction of episodes that launch the rocket"),
    ("episode/game_hours_mean", "game hours per episode"),
    ("episode/rocket_parts_max", "rocket parts (max over recent episodes)"),
    ("episode/length_mean", "decisions per episode"),
    ("loss/entropy", "policy entropy (nats, over valid actions)"),
    ("loss/explained_var", "value function explained variance"),
    ("fps", "environment steps per second"),
]


def read(run: Path) -> list[dict[str, float]]:
    rows = []
    with open(run / "progress.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", None) else math.nan) for k, v in r.items()})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--x", choices=("steps", "wall"), default="steps")
    ap.add_argument("--labels", nargs="*", default=None)
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(r, read(r)) for r in a.runs]
    labels = a.labels or [r.name for r in a.runs]
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), dpi=120)
    for ax, (key, title) in zip(axes.flat, PANELS):
        for (run, rows), label in zip(data, labels):
            if not rows or key not in rows[0]:
                continue
            xs = [r["steps"] / 1e6 if a.x == "steps" else r["wall_s"] / 3600.0 for r in rows]
            ys = [r[key] for r in rows]
            (line,) = ax.plot(xs, ys, lw=1.4, label=label)
            if key == "episode/techs_mean" and "episode/techs_max" in rows[0]:
                ax.plot(xs, [r["episode/techs_max"] for r in rows], lw=0.9, ls="--", color=line.get_color())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("environment steps (millions)" if a.x == "steps" else "wall-clock hours", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    out = a.out or (a.runs[0] / "curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
