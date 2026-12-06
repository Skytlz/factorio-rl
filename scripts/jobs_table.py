"""Summary of the files of ``scripts/measure_jobs.py`` (docs/EXECUTOR.md 15.8): one row per file.

    python scripts/jobs_table.py runs/measure/*.jsonl

Per file: jobs, connected, builds not planned (flat), unstick, reactive, adjust steps (the walks that a refused ``can_reach_entity`` or
``can_place_entity`` caused: one per can_reach refusal), side steps (walks off a tile that a placement closes), planned and builder ticks, jobs whose accounted ticks differ from ``builder_ticks``, and the jobs that were not clean
(a failure, an unstick or a reactive mining), named.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def row(path: Path) -> str:
    jobs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    flat = [j for j in jobs if j["plan"].get("ok") is not True]
    why = collections.Counter(str(j["plan"].get("why", ""))[:70] for j in flat)
    recs = [(j["job"], j["record"] or {}) for j in jobs]
    conn = sum(1 for _, r in recs if r.get("status") == "connected")
    unst = sum(int(r.get("unstuck") or 0) for _, r in recs)
    reac = sum(int(r.get("reactive") or 0) for _, r in recs)
    adj = sum(int(r.get("adjust_steps") or 0) for _, r in recs)
    side = sum(int(r.get("side_steps") or 0) for _, r in recs)
    planned = sum(int((r.get("planned") or {}).get("ticks") or 0) for _, r in recs)
    actual = sum(int(r.get("builder_ticks") or 0) for _, r in recs)
    off = [i for i, r in recs if r.get("actual") is not None and sum(r["actual"].values()) != r.get("builder_ticks")]
    dirty = [(i, r.get("status"), r.get("unstuck") or 0, r.get("reactive") or 0, (r.get("planned") or {}).get("ticks"), r.get("builder_ticks"))
             for i, r in recs if r.get("status") != "connected" or r.get("unstuck") or r.get("reactive")]
    fur = jobs[-1].get("furnaces") or []
    worked = sum(1 for f in fur if f[2] > 0 or f[3] > 0)    # furnaces that made something (products finished or plates in the output) after the last job
    return (f"{path.stem}: {len(jobs)} jobs, connected {conn}, flat {len(flat)} {dict(why)}, unstick {unst}, reactive {reac}, adjust {adj}, side {side}, worked {worked}/{len(fur)}, "
            f"planned {planned}, actual {actual}, accounted != builder_ticks in {off}, not clean (job, status, unstick, reactive, planned, actual) {dirty}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    for f in ap.parse_args().files:
        print(row(Path(f)))


if __name__ == "__main__":
    main()
