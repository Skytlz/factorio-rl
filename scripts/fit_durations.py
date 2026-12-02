#!/usr/bin/env python3
"""Fit the simulator's job-duration table from the executor's job logs, or write the stub prior (slice M).

    .venv/bin/python scripts/fit_durations.py runs/a.jobs.jsonl runs/b.jobs.jsonl --out tables/measured.json \
        --buckets 6 --min-jobs 30 --executor-commit abc1234 --param place_ticks=120 --machine-hours 840
    .venv/bin/python scripts/fit_durations.py --prior                  # rewrite factorio_rl/sim/data/duration_prior.json
    .venv/bin/python scripts/fit_durations.py --check tables/measured.json   # verify a table file (hash, shape), print its header

The job files are ``logi-job/2`` (``factorio_rl.trace.load_jobs``); a record may carry ``job_type`` (build, connect, remove, haul, refuel,
rebuild; absent = build).  ``--machine-hours`` is the machine-hours of the games behind the logs: without it the housekeeping
arrival rates stay unknown and the simulator draws no housekeeping.  The table is data: its hash goes into checkpoint metadata
and result headers (``FactorySim.job_meta()``), not into the spec fingerprint.  See docs/SIM.md section 14.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.sim.durations import PRIOR_FILE, DEFAULT_MIN_JOBS, DurationTable, build_prior, fit_table  # noqa: E402
from factorio_rl.trace import load_jobs  # noqa: E402


def _params(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", nargs="*", help="X.jobs.jsonl files (logi-job/2)")
    p.add_argument("--out", help="table file to write")
    p.add_argument("--prior", action="store_true", help="write the stub prior (designed guesses, no logs) instead of fitting")
    p.add_argument("--check", metavar="FILE", help="verify a table file and print its header")
    p.add_argument("--buckets", type=int, default=6, help="machine-count buckets (quantiles of the pooled log)")
    p.add_argument("--min-jobs", type=int, default=DEFAULT_MIN_JOBS, help="a bucket with fewer jobs borrows from its nearest populated one")
    p.add_argument("--machine-hours", type=float, default=None, help="exposure behind the logs, for the housekeeping arrival rates")
    p.add_argument("--executor-commit", default="unknown")
    p.add_argument("--param", action="append", default=[], metavar="K=V", help="executor parameters of the games (place_ticks, lambda, ...)")
    p.add_argument("--pieces", default=None, help="the executor's piece table (the header of docs/LOGI_EVAL.md), as given")
    a = p.parse_args(argv)
    if a.check:
        t = DurationTable.load(a.check)  # raises on a wrong hash
        print(json.dumps({"hash": t.hash, "label": t.label, "buckets": t.n_buckets, "rows": sorted(t.rows), "header": t.header}, indent=1))
        return 0
    if a.prior:
        from factorio_rl.gamedata import GameData
        t = build_prior(GameData.load().character["running_speed"])
        out = a.out or PRIOR_FILE
    else:
        if not a.jobs or not a.out:
            p.error("fitting needs job files and --out (or use --prior / --check)")
        recs, h = [], hashlib.sha256()
        for path in a.jobs:
            recs += load_jobs(path)
            h.update(Path(path).read_bytes())
        t = fit_table(recs, n_buckets=a.buckets, min_jobs=a.min_jobs, machine_hours=a.machine_hours,
                      header={"kind": "measured", "jobs_hash": h.hexdigest()[:12], "n_jobs": len(recs), "files": [Path(x).name for x in a.jobs],
                              "executor_commit": a.executor_commit, "executor_params": _params(a.param), "pieces": a.pieces})
        out = a.out
    print(f"{t.label} table {t.save(out)} -> {out}  ({t.n_buckets} buckets, rows: {', '.join(sorted(t.rows))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())