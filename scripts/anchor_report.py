"""Peak against end of a set of runs: did they drift?  (docs/PPO.md section 14)

    .venv/bin/python scripts/anchor_report.py runs/kl_ctrl_s1 runs/kl_ctrl_s2 ... [--json out.json]

Per run: the final evaluation of train_macro (``--final-eval``, eval_log.json), the run's best policy by evaluation and its score on fresh
games (scripts/select_checkpoint.py, select.json), the drop from that peak to the end, decisions and game hours per game at the end,
the step at which the training games first launched in half of the games, and the references of the anchor (anchor_log.json).  A run
counts as drifted when its end launches in ``--drift`` (10 points) fewer games than its peak.  Simulator results under the logistics
abstraction.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

NAN = float("nan")


def _final(run: Path) -> dict:
    p = run / "eval_log.json"
    if not p.exists():
        return {}
    entries = [e for e in json.loads(p.read_text()) if "stochastic" in e]
    return entries[-1]["stochastic"] if entries else {}


def _first_half(run: Path) -> tuple[float, float]:
    """(first step with training launches >= 50 %, the highest training launch rate)."""
    first, peak = NAN, 0.0
    p = run / "progress.csv"
    if not p.exists():
        return first, NAN
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            try:
                r = float(row.get("episode/launched_rate") or "nan")
            except ValueError:
                continue
            if math.isfinite(r):
                peak = max(peak, r)
                if r >= 0.5 and not math.isfinite(first):
                    first = float(row["steps"])
    return first, peak


def report(run: Path, drift: float) -> dict:
    out: dict = {"run": run.name}
    fin = _final(run)
    out.update(final=fin.get("launched_rate", NAN), final_decisions=fin.get("length_mean", NAN), final_hours=fin.get("game_hours_mean", NAN),
               final_return=fin.get("return_mean", NAN))
    sel_p = run / "select.json"
    if sel_p.exists():
        sel = json.loads(sel_p.read_text())
        s = sel["selected"]
        out.update(peak_step=s["global_step"], peak_selection=s["selection"].get("launched_rate", NAN),
                   peak_fresh=(s.get("fresh") or {}).get("launched_rate", NAN))
        latest = [c for c in sel["candidates"] if any(f.endswith("ckpt_latest.pt") for f in c["files"])]
        out["latest_selection"] = latest[0].get("launched_rate", NAN) if latest else NAN
        curve = [(c["global_step"], c.get("launched_rate", NAN)) for c in sel["candidates"] if "launched_rate" in c]
        out["curve"] = curve
    else:
        out.update(peak_step=NAN, peak_selection=NAN, peak_fresh=NAN, latest_selection=NAN, curve=[])
    out["drop"] = out["peak_fresh"] - out["final"] if math.isfinite(out.get("peak_fresh", NAN)) else NAN
    out["drifted"] = bool(math.isfinite(out["drop"]) and out["drop"] > drift)
    out["train_half_step"], out["train_peak"] = _first_half(run)
    alog = run / "anchor_log.json"
    if alog.exists():
        log = json.loads(alog.read_text())
        out["anchor_evals"] = len(log)
        out["anchor_refs"] = [e["steps"] for e in log if e.get("taken")]
    return out


def fmt(x, pct=False, digits=0) -> str:
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        return "-"
    return f"{100 * x:.1f} %" if pct else f"{x:,.{digits}f}"


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--drift", type=float, default=0.10, help="a drop from the peak larger than this counts as a drift")
    ap.add_argument("--json", default=None, help="write the rows as JSON")
    a = ap.parse_args(argv)
    rows = [report(Path(r), a.drift) for r in a.runs]
    print("| run | end (final eval) | decisions | game hours | peak (fresh games) at | drop | train 50 % at | references |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        refs = r.get("anchor_refs")
        print(f"| {r['run']} | {fmt(r['final'], True)} | {fmt(r['final_decisions'])} | {fmt(r['final_hours'], digits=1)} | "
              f"{fmt(r['peak_fresh'], True)} at {fmt(r['peak_step'] / 1e6 if math.isfinite(r['peak_step']) else NAN)} M | "
              f"{fmt(r['drop'], True)}{' (drift)' if r['drifted'] else ''} | "
              f"{fmt(r['train_half_step'] / 1e6 if math.isfinite(r['train_half_step']) else NAN)} M | "
              f"{', '.join(f'{s / 1e6:.0f} M' for s in refs) if refs else '-'} |")
    fin = [r["final"] for r in rows if math.isfinite(r["final"])]
    hrs = [r["final_hours"] for r in rows if math.isfinite(r["final_hours"])]
    if fin:
        print(f"\n{len(rows)} runs: median end {100 * statistics.median(fin):.1f} %, mean {100 * statistics.mean(fin):.1f} %, "
              f"drifted {sum(r['drifted'] for r in rows)}, median game hours {statistics.median(hrs):.2f}" if hrs else "")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    main()
