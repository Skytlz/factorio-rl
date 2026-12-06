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
from factorio_rl.sim.durations import PRIOR_FILE, DEFAULT_MIN_JOBS, DEFAULT_MIN_FAIL, BoundDurations, DurationError, DurationTable, build_prior, fit_table, select_executor  # noqa: E402
from factorio_rl.spec import MacroSpec  # noqa: E402
from factorio_rl.trace import load_jobs  # noqa: E402

SPECS = {  # the job specs a table is meant for (the bound tables of docs/SIM.md section 14)
    "inserters": dict(logistics="inserters", builder_jobs=True),
    "full": dict(logistics="inserters", remove=True, bill=True, builder_jobs=True),
    "belts": dict(logistics="belts", remove=True, bill=True, builder_jobs=True),
}


def bind_report(t: DurationTable, names: list[str]) -> list[str]:
    """Bind ``t`` to each named spec and return the lines of what it borrows, per quantity.  Raises ``DurationError`` with what training would
    meet: a table that cannot be bound is not written."""
    gd = MacroSpec().gd
    out = []
    for n in names:
        rep = BoundDurations(t, MacroSpec(gd, **SPECS[n]), "cpu").report
        out.append(f"  [{n}] cells borrowed per quantity {rep['borrowed']} (union {rep['borrowed_buckets']}); rows wholly from the pool: "
                   f"{ {q: v for q, v in rep['row_fallbacks_by'].items() if v} or 'none'}; class rows missing {rep['class_rows_missing']}; "
                   f"unused rows {rep['unused_rows'] or 'none'}"
                   + (f"; POOL SUCCESS DURATIONS FROM THE PRIOR {rep['prior_successes']}" if rep["prior_successes"] else ""))
    return out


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
    p.add_argument("--min-fail", type=int, default=DEFAULT_MIN_FAIL, help="a bucket with fewer failures reads its failure durations from the nearest bucket of its row with this many")
    p.add_argument("--machine-hours", type=float, default=None, help="exposure behind the logs, for the housekeeping arrival rates")
    p.add_argument("--prior-successes", action="store_true",
                   help="degraded mode: where the pooled row has no bucket of --min-jobs jobs that connected (an early log), read the pool's success "
                        "durations from the shipped prior (named in the table's header, reported, counted as borrowed); without it such a table is refused")
    p.add_argument("--specs", nargs="+", choices=sorted(SPECS), default=sorted(SPECS), help="job specs the table is bound to before it is written")
    p.add_argument("--executor", default=None, help="fit the records of this executor only (the ``executor`` field of a job record, absent = "
                   "'standin'); without it a log that holds more than one value is an error: their durations are not pooled")
    p.add_argument("--executor-commit", default="unknown")
    p.add_argument("--param", action="append", default=[], metavar="K=V", help="executor parameters of the games (place_ticks, lambda, ...)")
    p.add_argument("--pieces", default=None, help="the executor's piece table (the header of docs/LOGI_EVAL.md), as given")
    a = p.parse_args(argv)
    if a.check:
        try:
            t = DurationTable.load(a.check)  # a wrong hash, an unknown format, a malformed table: refused with the reason, exit 2
        except (DurationError, OSError, ValueError) as e:
            print(f"REFUSED, not a table: {e}", file=sys.stderr)
            return 2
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
        try:
            for path in a.jobs:
                recs += load_jobs(path)
                h.update(Path(path).read_bytes())
        except (DurationError, OSError, ValueError) as e:
            print(f"REFUSED, no table written: {e}", file=sys.stderr)
            return 2
        try:
            recs, executor = select_executor(recs, a.executor)
        except DurationError as e:
            print(f"REFUSED, no table written: {e}", file=sys.stderr)
            return 2
        print(f"fitting {len(recs)} jobs of executor {executor!r}")
        try:  # a log that cannot be fitted (no jobs, a malformed record, no usable pool) is refused with its reason, not a traceback
            t = fit_table(recs, n_buckets=a.buckets, min_jobs=a.min_jobs, min_fail=a.min_fail, machine_hours=a.machine_hours, prior_successes=a.prior_successes,
                          header={"kind": "measured", "jobs_hash": h.hexdigest()[:12], "n_jobs": len(recs), "files": [Path(x).name for x in a.jobs],
                                  "executor": executor, "executor_commit": a.executor_commit, "executor_params": _params(a.param), "pieces": a.pieces})
        except DurationError as e:
            print(f"REFUSED, no table written: {e}", file=sys.stderr)
            return 2
        out = a.out
        try:  # what training would refuse is refused here, with its reason, and no file is written
            lines = bind_report(t, a.specs)
        except DurationError as e:
            print(f"REFUSED, no table written: {e}" + ("" if a.prior_successes else "\n  (an early log: --prior-successes reads the pool's success "
                                                         "durations from the shipped prior)"), file=sys.stderr)
            return 2
        if t.header.get("game_end_aborts"):
            print(f"{t.header['game_end_aborts']} job(s) cut by the end of the game, fitted as right-censored observations (Aalen-Johansen), not as failures")
        print("binds to " + ", ".join(a.specs) + ":\n" + "\n".join(lines))
    print(f"{t.label} table {t.save(out)} -> {out}  ({t.n_buckets} buckets, rows: {', '.join(sorted(t.rows))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())