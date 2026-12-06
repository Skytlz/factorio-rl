#!/usr/bin/env python3
"""LOGI-EVAL: the one fixed evaluation every stage of docs/LEARNED_LOGISTICS.md is run through (section 7).

    # build the table from traces that exist already (no game is started)
    python scripts/logi_eval.py --dry runs/play/real_*.jsonl
    # play the fixed set in the real game: seeds 100..800, enemies on with the defence MDP, and the enemy-free control
    python scripts/logi_eval.py --policy scripted --enemies both --tag scripted
    # a small sample (stage 0 row of wave 1): two maps
    python scripts/logi_eval.py --policy scripted --seeds 100 200 --enemies both --tag stage0

What is fixed: the maps (``STANDARD_SEEDS``, DESIGN.md section 7.2), the caps (20 game hours, every result also read at the
14 h mark; 9 000 decisions, or 20 000 with ``--max-steps 20000``: both are options and every row says which limit ended its
game), enemies on with ``defence`` (biters from the start, section 2.5) and an enemy-free control.  Each cell is ONE game; a
row is a point result and the table gives no rate from it.

Every row carries its abstraction header (variant, enemies, ``virtual_scope``, caps) so it cannot be read as an unassisted win.
A metric the data of today cannot give prints "not measured" and never a zero.  docs/LOGI_EVAL.md says, per metric, where the
number comes from, what is measured today, what waits for the executor (slice E), and defines the records slice E must emit
(``X.counters.jsonl``, ``X.jobs.jsonl``; parsed by ``factorio_rl.trace``).

Run mode takes the cooperative game lock ``../.factorio_game.lock`` (several agents share one game install) for each game, and
refreshes its modification time every 5 minutes while the game runs: other holders treat a lock untouched for 45 minutes as stale.
The lock file is deliberately OUTSIDE the repository (the directory above the checkout, shared by every worktree of this machine);
``--lock-file`` moves it, ``--lock-file ''`` runs without one.

Only a game that exits 0 is scored.  Before each game its trace and sidecars of an earlier run with the same tag are deleted; a cell
without a result (crash, wall limit, no trace) is printed as ``missing cell`` and makes the exit status 2.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from factorio_rl.flow import free_supply, hand_flows, ideal_rates, lab_bonus_of, rocket_part_rate, research_rate  # noqa: E402
from factorio_rl.spec import LOGISTICS_SELECTABLE, MINE_TARGETS, MacroSpec  # noqa: E402
from factorio_rl.spec import IDLE_CAUSES  # noqa: E402
from factorio_rl.trace import (fluid_hiding_note, jobs_witness, is_scripted_skill, AUDIT_REVISION, check_stamp, check_trace_numbers, rules_version, evidence_log_consistent, ACCEPTED_RULE_CLASSES, DECIDER_CLASSES, EXECUTOR_PIECES, EXECUTOR_STEPS, PHYSICS_CLASSES, VIRTUAL_SCOPE_ALL, Trace,  # noqa: E402
                               UnknownFingerprint, audit_counters, builder_label, jobs_evidence_missing, move_aside, trace_audit_revision, check_pieces, real_builder_setting, check_step, counters_state, describe_variant, executor_info,
                               SIDECAR_SUFFIXES, load_counters, load_final_report_marker, load_jobs, marker_hides_jobs, marker_text, resolve_forced,
                               scope_groups, sidecar_path, spec_for_trace)

STANDARD_SEEDS = tuple(range(100, 900, 100))  # the eight maps of DESIGN.md section 7.2
CAP_HOURS = 20.0  # owner decision of 2026-12-01
MARK_HOURS = 14.0  # the cap of DESIGN.md section 7.2, still reported
DECISION_CAPS = (9000, 20000)  # DESIGN.md section 7.2 and section 9: both are options
NOT_MEASURED = "not measured"
ETA_OK = 0.8  # a job counts as reliable when it ends connected with eta above this (section 7.1)
RED = "automation-science-pack"
SURVIVAL_DEAD_S = 600.0  # a dead stretch counts only when it lasts this long (stock caps plus finished research can stall labs and drills)
ABOVE_IDEAL = 1.05
REFRESH_S = 300.0  # the game lock's mtime is touched this often while a game runs
LOCK_NAME = ".factorio_game.lock"
LOCK_STALE_MIN = 45
WALL_LIMIT_MIN = 40.0  # below the lock's staleness limit
KILL_GRACE_S = 10.0  # POSIX: how long play.py gets to close its instance after SIGTERM before everything left is SIGKILLed
SIDECARS = SIDECAR_SUFFIXES  # next to a trace X.jsonl; deleted before a game (here and in scripts/play.py)


# ------------------------------------------------------------------------------------------------ one trace
def _roles(spec: MacroSpec, *roles: str) -> list[str]:
    return [k.name for k in spec.kinds if k.role in roles]


def _at(T: np.ndarray, t: float) -> int:
    """Index of the last step with time <= t (-1 when none)."""
    return int(np.searchsorted(T, t, side="right")) - 1


def _hours(x: float | None) -> float | None:
    return None if x is None else round(x / 3600.0, 3)


def ended_by(tr: Trace, settings: dict) -> str:
    end, n = tr.steps[-1]["after"], len(tr.steps)
    max_h = settings.get("max_hours") or tr.meta.get("max_hours")
    max_s = settings.get("max_steps")
    if end["launched"]:
        return "launch"
    if (tr.episode or {}).get("stalled"):
        return "stall"
    if max_h and end["t"] >= float(max_h) * 3600.0 - 1.0:
        return f"hour cap ({float(max_h):g} h)"
    if max_s and n >= int(max_s):
        return f"decision cap ({int(max_s)})"
    if not max_s and n in DECISION_CAPS:
        return f"decision cap ({n}, assumed from the count)"
    return "other (the trace ends without a cap or a launch)"


def milestones(spec: MacroSpec, full: list[dict], T: np.ndarray, tech_times: dict[str, float], final: dict) -> dict:
    """Game time (s, None if never) of: first lab running, 10 and 60 red packs per minute (over 10 game minutes), rocket-silo
    researched, first rocket part, launch."""
    labs = _roles(spec, "lab")
    out: dict = {"first_lab_running": None, "red_10_per_min": None, "red_60_per_min": None, "rocket_silo_researched": tech_times.get("rocket-silo"),
                 "first_rocket_part": None, "launch": final["t"] if final["launched"] else None}
    for a in full:
        if out["first_lab_running"] is None and sum(a["working"].get(k, 0.0) for k in labs) > 0:
            out["first_lab_running"] = a["t"]
        if out["first_rocket_part"] is None and a["rocket_parts"] > 0:
            out["first_rocket_part"] = a["t"]
    red = np.array([a["produced"].get(RED, 0.0) for a in full])
    for i in range(len(full)):
        j = _at(T[: i + 1], T[i] - 600.0)
        if j < 0:
            continue
        rate = (red[i] - red[j]) / ((T[i] - T[j]) / 60.0)
        for thr, key in ((10, "red_10_per_min"), (60, "red_60_per_min")):
            if out[key] is None and rate >= thr:
                out[key] = float(T[i])
    if out["first_rocket_part"] is None and final["rocket_parts"] > 0:
        out["first_rocket_part"] = final["t"]
    return out


def _alive(spec: MacroSpec, a: dict) -> bool:
    return sum(a["working"].get(k, 0.0) for k in _roles(spec, "lab", "miner")) > 0


def mix_eta(spec: MacroSpec, full: list[dict], T: np.ndarray, last_research_t: float | None) -> dict:
    """``mix_eta`` (the first figure of this slice, kept so that numbers quoted from it stay traceable): per science pack, the
    packs made / the most of THAT pack the machine counts could make if each pack were maximised on its own
    (``flow.ideal_rates``), in 1-hour windows.  It says how the machine mix compares with the use made of it, not how well items
    move: research takes packs in fixed ratios, so the packs cannot all be at their independent maximum at once.  A window counts
    for a pack only when the running research needs it, and only up to the last research completed.  Counts are the
    time-weighted mean over the window."""
    packs = list(spec.science_packs)
    pidx = [spec.item_index[p] for p in packs]
    horizon = T[-1] if last_research_t is None else min(T[-1], last_research_t)
    n_win = int(horizon // 3600)
    K = spec.n_kinds
    kidx = {k.name: k.index for k in spec.kinds}
    tech_i = {t: i for i, t in enumerate(spec.techs)}
    num = {p: 0.0 for p in packs}
    den = {p: 0.0 for p in packs}
    series: list[dict] = []
    for w in range(n_win):
        lo, hi = w * 3600.0, (w + 1) * 3600.0
        inside = [i for i in range(len(full)) if lo <= T[i] < hi]
        if not inside:
            continue
        # time-weighted counts: a step's counts hold until the next step
        cnt, wt = np.zeros(K), 0.0
        for i in inside:
            dt = (T[i + 1] if i + 1 < len(T) else hi) - T[i]
            dt = max(0.0, min(dt, hi - T[i]))
            for k, v in full[i]["machines"].items():
                cnt[kidx[k]] += v * dt
            wt += dt
        if wt <= 0:
            continue
        cnt /= wt
        i0, i1 = _at(T, lo), _at(T, hi)
        made = {p: full[i1]["produced"].get(p, 0.0) - (full[i0]["produced"].get(p, 0.0) if i0 >= 0 else 0.0) for p in packs}
        needed = set()
        for i in inside:
            r = full[i].get("research")
            if r in tech_i:
                needed |= {p for p in packs if spec.tech_packs[tech_i[r], spec.item_index[p]] > 0}
        ideal = ideal_rates(spec, cnt, [p for p in packs if p in needed])
        row = {"hour": w, "needed": sorted(needed), "made": {}, "ideal": {}}
        for p in packs:
            if p in needed and ideal[p] > 0:
                num[p] += made[p]
                den[p] += ideal[p] * 3600.0
                row["made"][p], row["ideal"][p] = round(made[p], 1), round(ideal[p] * 3600.0, 1)
        series.append(row)
    per = {p: (num[p] / den[p] if den[p] > 0 else None) for p in packs}
    val = {p: float(spec.item_value[spec.item_index[p]]) for p in packs}
    tn = sum(val[p] * num[p] for p in packs if den[p] > 0)
    td = sum(val[p] * den[p] for p in packs if den[p] > 0)
    return {"per_pack": per, "overall": (tn / td if td > 0 else None), "windows": series,
            "basis": "per pack: packs made / the most of that one pack the machine counts could make (each pack maximised on its own), "
                     "1-hour windows in which the running research needs the pack, up to the last research completed; weighted by "
                     "raw-material value.  Machine mix against use; NOT a logistics figure"}


def _units(spec: MacroSpec, a: dict, tech_i: dict) -> float:
    """Research units done by the snapshot ``a``: finished technologies plus the running one's progress.  A research-switch trace
    carries ``tech_progress`` (where every unfinished technology was left, the running one included: docs/MACRO_SPEC.md section 9);
    then every technology counts with its own progress, as ``MacroCodec.research_units`` does, and ``research_frac`` is not added again."""
    done = set(a["techs"])
    u = sum(float(spec.tech_cost[tech_i[t]]) for t in done)
    if "tech_progress" in a:
        return u + sum(float(f) * float(spec.tech_cost[tech_i[t]]) for t, f in a["tech_progress"].items() if t in tech_i and t not in done)
    r = a.get("research")
    if r in tech_i:
        u += a.get("research_frac", 0.0) * float(spec.tech_cost[tech_i[r]])
    return u


def factory_eta(spec: MacroSpec, tr: Trace, full: list[dict], T: np.ndarray, window_s: float, last_research_t: float | None) -> dict:
    """``factory_eta``: the factory's research output (units per window) / what the machine counts could do with perfect
    movement of items (``flow.research_rate``), per window of ``window_s`` game seconds.

    The reference maximises the research rate of the technologies that ran in the window (their pack ratios, time-weighted),
    with the labs as the other limit, and adds to the supply what the machines did not make: the stock drawn down over the
    window, the products of the window's hand crafts and the yield of its MINE actions.  Tree and rock clearing yields are not in
    the trace, so the figure can exceed 1: a value above 1.05 is "above ideal: supply outside the machine model, or packs already loaded into the labs from the previous window" and is never
    capped.  The labs' research-speed bonus (the technologies finished, time-weighted over the window) multiplies their capacity.  Windows in which research ran for less than half the
    time are skipped (counted); once the last technology is done, windows with a silo are scored on rocket parts instead
    (``parts``, a separate figure)."""
    tech_i = {t: i for i, t in enumerate(spec.techs)}
    kidx = {k.name: k.index for k in spec.kinds}
    silos = [k.index for k in spec.kinds if k.role == "silo"]
    n_win = int(T[-1] // window_s)
    out = {"research": {"measured": 0.0, "ideal": 0.0, "windows": 0, "skipped_idle": 0, "dropped_ideal0": 0},
           "parts": {"measured": 0.0, "ideal": 0.0, "windows": 0, "dropped_ideal0": 0}, "series": []}
    for w in range(n_win):
        lo, hi = w * window_s, (w + 1) * window_s
        inside = [i for i in range(len(full)) if lo <= T[i] < hi]
        if not inside:
            continue
        cnt, wt, tw, bonus = np.zeros(spec.n_kinds), 0.0, {}, 0.0
        for i in inside:
            dt = max(0.0, min((T[i + 1] if i + 1 < len(T) else hi) - T[i], hi - T[i]))
            for k, v in full[i]["machines"].items():
                cnt[kidx[k]] += v * dt
            wt += dt
            bonus += lab_bonus_of(spec, full[i]["techs"]) * dt
            r = full[i].get("research")
            if r in tech_i and spec.tech_time[tech_i[r]] > 0:
                tw[r] = tw.get(r, 0.0) + dt
        if wt <= 0:
            continue
        cnt /= wt
        bonus /= wt  # the labs' research-speed bonus, time-weighted over the window (additive, as FactorySim)
        i0, i1 = _at(T, lo), _at(T, hi)
        a0, a1 = (full[i0] if i0 >= 0 else tr.start), full[i1]
        before = [(tr.steps[i - 1]["after"] if i > 0 else tr.start).get("stock", {}) for i in inside]  # the stock each craft was queued on
        free = free_supply(spec, [tr.steps[i] for i in inside], a0, a1, window_s, before)
        researching = last_research_t is None or hi <= last_research_t + window_s
        if sum(tw.values()) >= 0.5 * window_s and researching:
            tot = sum(tw.values())
            ppu = sum(spec.tech_packs[tech_i[t]] * (v / tot) for t, v in tw.items())
            ut = sum(float(spec.tech_time[tech_i[t]]) * (v / tot) for t, v in tw.items())
            ideal = research_rate(spec, cnt, ppu, ut, free, lab_bonus=bonus) * window_s
            lab_cap = float(sum(cnt[k] * sp for k, sp in zip(spec.lab_kinds, spec.lab_speed))) * (1.0 + bonus) / max(ut, 1e-9) * window_s
            lab_bound = bool(ideal >= lab_cap * (1 - 1e-6))  # the labs, not the supply of packs, set the reference
            measured = _units(spec, a1, tech_i) - _units(spec, a0, tech_i)
            kind = "research"
        elif last_research_t is not None and lo >= last_research_t and any(cnt[k] > 0 for k in silos):
            ideal = rocket_part_rate(spec, cnt, free) * window_s
            measured = a1["rocket_parts"] - a0["rocket_parts"]
            kind, lab_bound = "parts", False
        else:
            out["research"]["skipped_idle"] += 1
            continue
        if ideal <= 0:
            out[kind]["dropped_ideal0"] += 1  # counted and printed, not silently dropped
            continue
        out[kind]["measured"] += measured
        out[kind]["ideal"] += ideal
        out[kind]["windows"] += 1
        out[kind]["lab_bound_windows"] = out[kind].get("lab_bound_windows", 0) + int(lab_bound)
        out["series"].append({"t_h": round(lo / 3600.0, 3), "kind": kind, "lab_bound": lab_bound, "measured": round(measured, 2), "ideal": round(ideal, 2), "eta": round(measured / ideal, 3)})
    for kind in ("research", "parts"):
        d = out[kind]
        d["eta"] = d["measured"] / d["ideal"] if d["ideal"] > 0 else None
        d["above_ideal"] = bool(d["eta"] is not None and d["eta"] > ABOVE_IDEAL)
    out["window_s"] = window_s
    out["basis"] = ("research units made / units the machine counts could do with perfect movement, packs in the ratios of the running "
                    "technologies, labs (with the research-speed bonus of the finished technologies) as the other limit, free supply = stock drawn down + "
                    "hand-crafted output net of its ingredients + mined output; "
                    f"windows of {window_s / 60:g} game minutes")
    return out


_JOBS_STATE_CACHE: dict = {}


def _jobs_state(spec, tr, counters, counters_file, ex, jobs, final_forced, marker, modlog, caps_off, audit_status_fn):
    """(witnessed, credit_unwitnessed): is the game's job log witnessed by the mod's log (``trace.jobs_witness``), and, when it is not, does the audit of the counters pass
    ONLY because of the cells that job log lists (the same audit without the job log fails)?  Such a game's virtual share rests on an unwitnessed job log: ``logi_compare``
    does not let it count (fifth review, A3).  A game without a job log, or whose audit does not pass, has no credit to doubt."""
    key = id(tr)
    if key in _JOBS_STATE_CACHE:
        return _JOBS_STATE_CACHE[key]
    witnessed = jobs_witness(tr, jobs, modlog, spec)[0]
    credit = False
    if jobs and not witnessed and counters:
        with_jobs = audit_status_fn(spec, tr, counters, counters_file, ex["executor_step"], jobs=jobs, final_forced=final_forced, marker=marker, modlog=modlog,
                                    caps_off=ex["caps_off"], no_repairs=ex["no_repairs"], skill_checkpoint=ex["skill_checkpoint"])
        if with_jobs["status"] == "audited":
            without = audit_status_fn(spec, tr, counters, counters_file, ex["executor_step"], jobs=None, final_forced=final_forced, marker=marker, modlog=modlog,
                                      caps_off=ex["caps_off"], no_repairs=ex["no_repairs"], skill_checkpoint=ex["skill_checkpoint"])
            credit = without["status"] == "failed" and any(("real_moves" in x or "real cells" in x or "cells" in x) for x in without.get("problems", []))
    _JOBS_STATE_CACHE.clear()
    _JOBS_STATE_CACHE[key] = (witnessed, credit)
    return witnessed, credit


def virtual_share(spec: MacroSpec, counters: list[dict], t_max: float | None = None, tr: Trace | None = None) -> dict:
    """Section 7.1, first row, from the daemon's counters (the last report with t <= t_max).  Per item the through-flow ``T`` =
    consumed + produced (the game's statistics) is split into three parts that sum to ``T``:

    * ``virtual``: moved by the daemon, ``min(T, daemon_inserted + daemon_removed)`` (also the pooled consumer-and-producer share of
      the first version: a depot filled ahead of use is capped at 1 and the item listed in ``over``);
    * ``hand``: made or used by the character outside every machine and daemon move - the products and ingredients of its hand crafts
      and its MINE yields up to the report, from the trace (``factorio_rl.flow.hand_flows``, the accounting ``factory_eta`` uses);
      it is the abstractions hand_craft_from_stockpile and hand_mining_bookkeeping, not logistics;
    * ``unattributed``: the rest (buffer timing, clearing wood, anything the counters do not explain).  It is an UPPER BOUND on real
      movement and is never called real.

    These shares are only as good as the counters.  ``evaluate_trace`` drops ``real`` (and says so in ``real_evidence``) when the audit of the
    counters did not pass (``audit_status`` is not ``audited``): the audit now checks that ``real_moves`` is backed by cells and that the daemon's
    moves are not hidden (docs/LOGI_EVAL.md section 5.1), and a ``real`` figure read from counters that failed that is not shown.

    ``real`` needs positive evidence: only the optional ``real_moves`` of the counters (items a real entity moved: an inserter, a belt, a
    pipe) can give it; without that key it is None ("not measured").  With it, ``unattributed`` is what is left after taking the real
    moves out too.  Shares are value weighted (raw-material value times through-flow) over the spec's items; names the spec has no item
    for (steam) are not in the figure."""
    recs = [r for r in counters if t_max is None or r["t"] <= t_max]
    if not recs:
        return {"value": None, "reason": "no counter report before the mark"}
    rec = recs[-1]
    hp, hc = hand_flows(spec, [s for s in tr.steps if s["after"]["t"] <= rec["t"]]) if tr is not None else ({}, {})
    has_real = "real_moves" in rec
    items: dict = {}
    over = []
    for it, d in rec["path"].items():
        cons, ins, prod, rem = (float(d[k]) for k in ("consumed", "daemon_inserted", "produced", "daemon_removed"))
        ratio_in = ins / cons if cons > 0 else None
        ratio_out = rem / prod if prod > 0 else None
        thru = cons + prod
        pooled = (ins + rem) / thru if thru > 0 else None
        if any(x is not None and x > 1.05 for x in (ratio_in, ratio_out, pooled)):
            over.append(it)
        row = {"consumed": cons, "produced": prod, "inserted_share": None if ratio_in is None else min(1.0, ratio_in),
               "removed_share": None if ratio_out is None else min(1.0, ratio_out)}
        if thru > 0:
            dmn = min(thru, ins + rem)
            hnd = min(thru - dmn, hp.get(it, 0.0) + hc.get(it, 0.0))
            rl = min(thru - dmn - hnd, float(rec["real_moves"].get(it, 0.0))) if has_real else None
            un = thru - dmn - hnd - (rl or 0.0)
            row.update({"virtual": dmn / thru, "hand": hnd / thru, "unattributed": un / thru, "real": None if rl is None else rl / thru})
        else:
            row.update({"virtual": None, "hand": None, "unattributed": None, "real": None})
        items[it] = row
    tot = {k: 0.0 for k in ("virtual", "hand", "unattributed", "real")}
    den = 0.0
    for it, r in items.items():
        if r["virtual"] is None or it not in spec.item_index:
            continue
        w = float(spec.item_value[spec.item_index[it]]) * (r["consumed"] + r["produced"])
        den += w
        for k in tot:
            tot[k] += w * (r[k] or 0.0)
    agg = {k: (tot[k] / den if den > 0 else None) for k in tot}
    if not has_real:
        agg["real"] = None
    return {"t": rec["t"], "items": items, **agg, "over": over, "virtual_scope": rec["virtual_scope"],
            "real_evidence": "real_moves of the counters" if has_real else NOT_MEASURED,
            "basis": "share of through-flow (consumed + produced): moved by the daemon / hand-crafted or mined (trace) / unattributed (an upper bound on "
                     "real movement); 'real' only from the counters' real_moves, else not measured"}


JOBS_INCOMPLETE_NOTE = ("INCOMPLETE: the game's job abort at the end failed (docs/EXECUTOR.md 14.1), so the record of the job that was running when the game "
                        "ended may be missing from the job log; these figures are not those of all the jobs of the game")


def skill_reliability(jobs: list[dict], incomplete: bool = False) -> dict:
    """Section 7.1: share of jobs that end connected with ``job_eta`` above ``ETA_OK``; mean placements; invalid and removed
    entities; game time per job.  Jobs without a measured job_eta count as not reliable and are counted apart.  ``incomplete``: the game's
    final-report marker says the running job's record may be missing (``marker_hides_jobs``): the figures carry ``incomplete`` and the note, and are
    never presented as the statistics of every job."""
    n = len(jobs)
    if n == 0:
        return {"value": None, "reason": "no job log" + (" (and the job abort at the end of the game failed: the log may be missing its last job)" if incomplete else "")}
    ok = sum(1 for j in jobs if j["status"] == "connected" and j["job_eta"] is not None and j["job_eta"] > ETA_OK)
    return {**({"incomplete": True, "note": JOBS_INCOMPLETE_NOTE} if incomplete else {}), "jobs": n, "reliable_share": ok / n, "no_job_eta": sum(1 for j in jobs if j["job_eta"] is None),
            "mean_placements": sum(j["placements"] for j in jobs) / n,
            "mean_invalid": sum(j["invalid"] for j in jobs) / n, "mean_removed": sum(j["removed"] for j in jobs) / n,
            "mean_game_s_per_job": sum(j["ticks"] for j in jobs) / n / 60.0,
            "by_status": {s: sum(1 for j in jobs if j["status"] == s) for s in sorted({j["status"] for j in jobs})}}


def audit_status(spec: MacroSpec, tr: Trace, counters: list[dict] | None, counters_file: str = "missing", step: str | None = None, *,
                 jobs: list[dict] | None = None, final_forced: bool = False, marker: dict | None = None, **kw) -> dict:
    """The audit of the counters the way ``scripts/audit_trace.py`` does it: ``audited`` (counters present, no problem),
    ``failed`` (problems listed), ``unaudited`` (a logistics variant without counters, or any variant with an EMPTY counters file
    (``counters_file``: "missing", "empty" or "present"): nothing was checked, so no claim of realism can be quoted as audited;
    the same verdict as ``audit_trace.py``) or ``not applicable`` (the default variant, which has no counters to check).  ``refused``
    (unreadable records) is a ValueError at load time and puts the trace in the REFUSED list instead.  ``step`` (the executor step the game ran at,
    None: the old minimum keyed on the spec) and ``no_repairs`` and ``skill_checkpoint`` go to ``audit_counters`` (``caps_off`` too, which it refuses).
    ``jobs`` and ``final_forced`` go to it as well (the cells that back ``real_moves`` and the conservation checks; the 1 s rule for the last report).
    ``marker`` (``trace.load_final_report_marker``): the game's final counters report or job abort failed, so the counters do not cover the game: the
    status is never ``audited`` (``unaudited`` when nothing else is wrong, ``failed`` when a finding is also there) and the marker's fields are in
    ``problems``, the same verdict as ``audit_trace.py`` (exit 3)."""
    note = [marker_text(marker)] if marker else []
    if counters:
        problems = audit_counters(spec, tr, counters, step, jobs=jobs, final_forced=final_forced, final_marked=bool(marker), **kw)
        if problems:
            return {"status": "failed", "problems": problems + note}
        lacking = jobs_evidence_missing(tr, jobs)
        if marker or lacking:  # the evidence is incomplete (a missing final report, or the job log has nothing to be checked against): nothing is claimed wrong
            return {"status": "unaudited", "problems": note + lacking}
        return {"status": "audited", "problems": []}
    if spec.logistics or counters_file == "empty" or marker or final_forced:  # a backend that forces a final report always writes counters: a game of it without any is unaudited too
        return {"status": "unaudited", "problems": [f"the counters file is {'empty' if counters_file == 'empty' else 'missing'}"
                                                    + (" (this game's backend always writes counters)" if final_forced and not spec.logistics else "")] + note}
    return {"status": "not applicable", "problems": []}


STEP_NOT_RECORDED = "step not recorded, audited under the R1 rule (it becomes a failure once the executor writes the step into the counters line)"


def executor_label(ex: dict, caps_off: bool = False) -> str | None:
    """How the header names the executor: a game run by scripts is the SCRIPTED EXECUTOR (never 'unassisted'); None when the run recorded neither a step
    nor a piece table (an old trace: its header stays as it was)."""
    if ex["executor_step"] is None and ex["pieces"] is None and not caps_off and not ex["no_repairs"]:
        return None
    step = f"step {ex['executor_step']}" if ex["executor_step"] else "step not recorded"
    flags = (", caps off" if caps_off else "") + (", no repairs (operator label)" if ex["no_repairs"] else "")
    if ex["pieces"] is None:
        return f"scripted executor, {step}{flags}, PIECE TABLE NOT RECORDED (a result that does not print it is not a result)"
    learned = sorted(k for k, v in ex["pieces"].items() if v != "scripted")
    return f"scripted executor, {step}{flags}" + (f" with learned pieces {learned}" if learned else ", every recorded piece scripted")


def piece_line(pieces: dict | None) -> str:
    """The piece table of the header: every piece of ``EXECUTOR_PIECES``, ``scripted`` or ``learned:<hash>``, or 'not recorded'."""
    if pieces is None:
        return "piece table: not recorded"
    return "piece table: " + ", ".join(f"{p} {pieces.get(p, 'not recorded')}" for p in EXECUTOR_PIECES)


def groups_text(h: dict) -> list[str]:
    """The declared ``virtual_scope`` in the three groups of docs/SCRIPTED_EXECUTOR.md section 7.1 (physics, deciders, the accepted rule)."""
    g = h["scope_groups"]
    return [f"  virtual_scope in groups: physics classes (the game would do it differently) {len(g['physics'])} of {len(PHYSICS_CLASSES)}: {', '.join(g['physics']) or 'none'}",
            f"    scripted deciders (a script chooses, the game runs it) {len(g['deciders'])} of {len(DECIDER_CLASSES)}: {', '.join(g['deciders']) or 'none'}",
            f"    the accepted rule (the character is the courier) {len(g['accepted_rule'])} of {len(ACCEPTED_RULE_CLASSES)}: {', '.join(g['accepted_rule']) or 'none'}"]


def evaluate_trace(tr: Trace, spec: MacroSpec | None = None, *, settings: dict | None = None, counters: list[dict] | None = None,
                   jobs: list[dict] | None = None, counts: dict | None = None, with_eta: bool = True, counters_file: str = "missing",
                   marker: dict | None = None, final_forced: bool | None = None, modlog: str | None = None, modlog_out_of_process: bool = False) -> dict:
    """All metrics of section 7.1 that the data allows, for one game.  Values that cannot be computed are the string
    "not measured" (or None inside a structure that says why), never zero.  ``marker``: the game's final-report marker (``load_final_report_marker``;
    ``load_game`` reads it): the audit is then never ``audited`` and the job statistics are flagged incomplete when the marker says the job abort
    failed.  ``final_forced`` (None: read from ``settings`` over the trace's meta, ``final_report_forced``): the last report must be within 1 s of the end."""
    check_trace_numbers(tr)  # NaN, Infinity, negative numbers in a snapshot: a ValueError, so the game is REFUSED (never a traceback below)
    spec = spec or spec_for_trace(tr)
    settings = dict(settings or {})
    steps = tr.steps
    full = [s["after"] for s in (steps[:-1] if len(steps) > 1 else steps)]  # the last snapshot of a finished episode is reconstructed
    final = steps[-1]["after"]
    T = np.array([a["t"] for a in full], np.float64)
    end_t = final["t"]
    tt = tr.tech_times()
    ms = milestones(spec, full, T, tt, final)
    last = full[-1]

    # ---- header
    # enemies are READ, never inferred: evolution rises with time alone, so it says nothing about whether biters were on
    if "enemies" in settings:
        enemies, enemies_src = ("on" if settings["enemies"] else "off"), "run settings (X.logi.json)"
    elif tr.backend == "sim":
        enemies, enemies_src = "simulator", "backend"
    elif "enemies" in tr.meta:
        enemies, enemies_src = ("on" if tr.meta["enemies"] else "off"), "trace meta"
    else:
        enemies, enemies_src = "unknown", "not recorded: neither X.logi.json nor the trace says"
    ex = executor_info({**tr.meta, **settings})
    if final_forced is None:
        final_forced = check_stamp(tr, resolve_forced(tr.meta, settings))  # a real-game trace stamped final_report_forced with no snapshot_version is REFUSED; a non-boolean, or a settings file that contradicts the trace's own stamp, is a ValueError (REFUSED), as in audit_trace.py
    caps_off = bool(getattr(spec, "caps_off", False))  # the setting is the SPEC's (slice N); no operator flag can say it
    step_note = (STEP_NOT_RECORDED if counters and spec.logistics and ex["executor_step"] is None else None)
    if counters:
        scope, scope_src = list(counters[-1]["virtual_scope"]), "executor counters"
    else:
        scope, scope_src = list(VIRTUAL_SCOPE_ALL), "assumed: every class (no executor counters; docs/MACRO_SPEC.md section 10)"
    header = {
        "variant": describe_variant(spec), "fingerprint": spec.fingerprint, "spec_flags": dict(tr.meta.get("spec_flags") or {}), "logistics": spec.logistics, "defence": spec.defence,
        "research_switch": spec.research_switch,
        "force_research": spec.force_research, "force_launch": spec.force_launch, "craft_cap": spec.craft_cap, "backend": tr.backend, "policy": tr.meta.get("policy"), "seed": tr.meta.get("seed"),
        "enemies": enemies, "enemies_source": enemies_src, "virtual_scope": scope, "virtual_scope_source": scope_src,
        "skill_checkpoint": settings.get("skill_checkpoint", "none"),
        "real_builder": real_builder_setting(tr.meta), "builder_label": builder_label(real_builder_setting(tr.meta)),  # absent in the meta = the R1 stand-in
        "caps": {"hours": settings.get("max_hours") or tr.meta.get("max_hours"), "decisions": settings.get("max_steps")},
        "ended_by": ended_by(tr, settings), "decisions": len(steps), "game_hours": _hours(end_t),
        "logistics_features": ("its measured features are in the trace (a logistics block in %d snapshots)" % sum(1 for a in full if a.get("logistics"))
                               if any(a.get("logistics") for a in full) else
                               "the trace has no logistics block: its features were not measured (the executor fills them when RealConfig.measure_logistics is on)"),
        "point_result": "one game; not a rate",
        "rules_version": rules_version(tr),
        "jobs_witnessed": _jobs_state(spec, tr, counters, counters_file, ex, jobs, final_forced, marker, modlog, caps_off, audit_status)[0],  # A3: the job log is the mod's own record (log format 2)
        "job_credit_unwitnessed": _jobs_state(spec, tr, counters, counters_file, ex, jobs, final_forced, marker, modlog, caps_off, audit_status)[1],  # A3: the audit passes only because of cells an unwitnessed job log lists
        "evidence_log_consistent": evidence_log_consistent(spec, tr, modlog, jobs),  # version 3: the mod's unsigned log of the game exists and agrees with the trace
        "fluid_note": (fluid_hiding_note(spec, tr, bool(evidence_log_consistent(spec, tr, modlog, jobs))) if counters else None),  # seventh review, 7-A2/7-A3: what the fluid rules leave open; a game with it is never reported as plainly audited
        "modlog_out_of_process": bool(modlog_out_of_process),  # the log was collected by a process other than the recorder's: nothing sets it today (docs/LOGI_EVAL.md 5.6); without it the version 2 residual thresholds apply
        "audit_revision": trace_audit_revision(tr),  # the revision the trace was RECORDED under (absent: 1), not the reader's constant
        "audit": audit_status(spec, tr, counters, counters_file, ex["executor_step"], jobs=jobs, final_forced=final_forced, marker=marker, modlog=modlog,
                              caps_off=ex["caps_off"], no_repairs=ex["no_repairs"], skill_checkpoint=ex["skill_checkpoint"]),
        "final_report_missing": marker_text(marker) if marker else None, "jobs_incomplete": marker_hides_jobs(marker),
        "executor_step": ex["executor_step"], "pieces": ex["pieces"], "executor_label": executor_label(ex, caps_off), "scope_groups": scope_groups(scope),
        "show_groups": bool(counters) or executor_label(ex, caps_off) is not None, "caps_off": caps_off, "no_repairs": ex["no_repairs"],
        "step_note": step_note,
    }

    # ---- outcome at the marks
    def view(h: float | None) -> dict:
        t = end_t if h is None else h * 3600.0
        reached = h is None or end_t >= t - 1.0
        i = _at(T, t)
        a = full[i] if i >= 0 else tr.start
        return {"mark_h": h, "reached": bool(reached), "launched": bool(final["launched"] and end_t <= t + 1.0),
                "t_h": _hours(a["t"]), "techs": len(a["techs"]), "machines": int(sum(a["machines"].values())),
                "rocket_parts": a["rocket_parts"], "evolution": a.get("evolution", 0.0), "kills": a.get("kills", 0.0),
                "losses": a.get("losses", 0.0), "rocket_silo_researched": bool("rocket-silo" in a["techs"])}
    marks = {"14h": view(MARK_HOURS), "20h": view(CAP_HOURS), "end": view(None)}
    marks["end"]["machines"] = int(sum(last["machines"].values()))  # as scripts/eval_real.py: from the last complete snapshot

    # ---- survival, losses
    alive = [_alive(spec, a) for a in full]
    if not any(alive):
        survival, censored = 0.0, False
    else:
        j = max(i for i, x in enumerate(alive) if x)
        dead_from = float(T[j + 1]) if j + 1 < len(T) else end_t
        if end_t - dead_from >= SURVIVAL_DEAD_S:  # a dead stretch of at least 10 game minutes up to the end
            survival, censored = dead_from, False
        else:
            survival, censored = end_t, True
    hrs = max(end_t / 3600.0, 1e-9)
    losses = float(last.get("losses", 0.0))

    # ---- science per hour, research units per hour
    n_hours = int(end_t // 3600)
    per_hour: dict[str, list[float]] = {}
    for p in spec.science_packs:
        marks_p = [(full[i]["produced"].get(p, 0.0) if (i := _at(T, h * 3600.0)) >= 0 else 0.0) for h in range(n_hours + 1)]
        per_hour[p] = [round(marks_p[h + 1] - marks_p[h], 1) for h in range(n_hours)]
    total_per_hour = [round(sum(v[h] for v in per_hour.values()), 1) for h in range(n_hours)]
    tech_i = {t: i for i, t in enumerate(spec.techs)}
    units_per_hour = [0.0] * max(n_hours + 1, 1)
    for t, when in tt.items():
        h = int(when // 3600)
        if h < len(units_per_hour):
            units_per_hour[h] += float(spec.tech_cost[tech_i[t]])
    last_research_t = max(tt.values()) if tt else None

    # ---- entities and power per pack
    packs_made = sum(last["produced"].get(p, 0.0) for p in spec.science_packs)
    kind_value = {k.name: float(spec.item_value[spec.kind_item[k.index]]) for k in spec.kinds}
    standing_value = sum(n * kind_value[k] for k, n in last["machines"].items())
    built: dict[str, int] = {}
    for s in steps:
        if s["action"].startswith("build(") and s.get("valid", True):
            kind = s["action"][6:-1]
            built[kind] = built.get(kind, 0) + 1
    built_value = sum(n * kind_value[k] for k, n in built.items() if k in kind_value)
    extra_value = 0.0
    if counts:
        extra_value = sum(float(spec.item_value[spec.item_index[e]]) * n for e, n in counts.items() if e in spec.item_index)
    kwh = 0.0
    for i in range(len(full)):
        dt = (T[i + 1] if i + 1 < len(T) else end_t) - T[i]
        kwh += full[i]["power_demand_mw"] * 1000.0 * max(dt, 0.0) / 3600.0
    entities = {
        "packs_made": packs_made, "machines_standing": int(sum(last["machines"].values())), "machines_built": int(sum(built.values())),
        "standing_value_per_pack": standing_value / packs_made if packs_made > 0 else None,
        "standing_with_chests_poles_per_pack": (standing_value + extra_value) / packs_made if packs_made > 0 and counts else None,
        "built_value_per_pack": built_value / packs_made if packs_made > 0 else None,
        "kwh_per_pack": kwh / packs_made if packs_made > 0 else None, "kwh_total": kwh,
        "basis": "raw-material value (MacroSpec.item_value) of the machines standing at the end, and of every valid BUILD; chests and poles only in "
                 "standing_with_chests_poles (from .counts.json, when play.py --render wrote it); per science pack of every colour; electricity is the demand",
    }

    # ---- builds refused, by reason: read from the optional ``refused`` key of a BUILD step (null when accepted, else the reason: builder busy,
    # bill short, enemies on the site ...).  The key is present on EVERY build step once the executor writes it, so zero refusals are
    # distinguishable from "not recorded"; until then the figure is not measured, never zero.
    builds = [s for s in steps if s["action"].startswith("build(")]
    warnings: list[str] = []
    if step_note:
        warnings.append("note: " + step_note)
    if marker:
        warnings.append("FINAL REPORT MISSING: " + marker_text(marker) + ("; the job statistics are INCOMPLETE" if marker_hides_jobs(marker) else ""))
    # the skill identity the jobs themselves record (``skill_hash``) against what the run's piece table and the declared scope say
    if jobs:
        learned = sorted({j["skill_hash"] for j in jobs if not is_scripted_skill(j["skill_hash"])})
        cells_piece = (ex["pieces"] or {}).get("cells")
        if learned and cells_piece == "scripted":
            warnings.append(f"the piece table says `cells` is scripted but the jobs ran skill hash(es) {learned}: the table is wrong, read the jobs' hashes")
        if not learned and cells_piece is not None and cells_piece != "scripted":
            warnings.append(f"the piece table says `cells` is {cells_piece} but every job ran the oracle stub")
        if learned and counters and "oracle_skill_stub" in counters[-1]["virtual_scope"]:
            warnings.append(f"oracle_skill_stub is declared but jobs ran skill hash(es) {learned}: the mod's derive_virtual declares the stub whenever a kind has a job skill "
                            f"(docs/EXECUTOR.md 14.2), a learned one included; over-declaring claims less realism, not more")
    n_key = sum(1 for s in builds if "refused" in s)
    if 0 < n_key < len(builds):
        # the key is written on every BUILD step or on none: a trace with it on some steps would count the rest as accepted
        warnings.append(f"`refused` appears on {n_key} of {len(builds)} BUILD steps: the builds-refused figure is not measured (the steps without the key are not known to be accepted)")
        refused_builds = NOT_MEASURED
    elif builds and n_key == len(builds):
        by: dict[str, int] = {}
        for s in builds:
            if s.get("refused"):
                by[str(s["refused"])] = by.get(str(s["refused"]), 0) + 1
        refused_builds = {"builds": len(builds), "refused": sum(by.values()), "by_reason": by}
    else:
        refused_builds = NOT_MEASURED

    # ---- working share (measured today) and idle causes (executor)
    work_kinds = _roles(spec, "crafter", "miner", "pumpjack", "lab", "silo")
    num = den = 0.0
    for i in range(len(full)):
        dt = max(0.0, (T[i + 1] if i + 1 < len(T) else end_t) - T[i])
        m = sum(full[i]["machines"].get(k, 0.0) for k in work_kinds)
        w = sum(full[i]["working"].get(k, 0.0) for k in work_kinds)
        num, den = num + w * dt, den + m * dt
    idle_t: dict[str, float] = {}
    idle_w = {c: 0.0 for c in IDLE_CAUSES}
    ext = {"x": 0.0, "y": 0.0}
    ext_w = link = link_w = 0.0
    for i in range(len(full)):
        blk = full[i].get("logistics") or {}
        dt = max(0.0, (T[i + 1] if i + 1 < len(T) else end_t) - T[i])
        if "idle_cause" in blk:
            tot = sum(full[i]["machines"].get(k, 0.0) for k in blk["idle_cause"]) or 0.0
            allm = sum(full[i]["machines"].values()) or 1.0
            for kname, causes in blk["idle_cause"].items():
                for c, v in causes.items():
                    idle_w[c] = idle_w.get(c, 0.0) + v * full[i]["machines"].get(kname, 0.0) / allm * dt
            idle_t["seconds"] = idle_t.get("seconds", 0.0) + dt
        if "base_extent" in blk:
            ext["x"] += blk["base_extent"][0] * dt
            ext["y"] += blk["base_extent"][1] * dt
            ext_w += dt
        if "link_tiles" in blk:
            link += blk["link_tiles"] * dt
            link_w += dt
    idle = {"working_share": num / den if den > 0 else None,
            "by_cause": ({c: v / idle_t["seconds"] for c, v in idle_w.items()} if idle_t.get("seconds", 0) > 0 else NOT_MEASURED),
            "basis": "time-weighted mean over the game of the share of ALL machines idle for each cause (machines of kinds that reported)"}
    footprint = {"base_extent": [ext["x"] / ext_w, ext["y"] / ext_w] if ext_w > 0 else NOT_MEASURED,
                 "link_tiles_per_machine": link / link_w if link_w > 0 else NOT_MEASURED, "basis": "time-weighted mean over the game"}

    if with_eta and len(full) > 1:
        factory = {"w600": factory_eta(spec, tr, full, T, 600.0, last_research_t), "w3600": factory_eta(spec, tr, full, T, 3600.0, last_research_t)}
        mix = mix_eta(spec, full, T, last_research_t)
    else:
        factory = mix = NOT_MEASURED
    share = virtual_share(spec, counters, None, tr) if counters else NOT_MEASURED
    share_marks = {k: virtual_share(spec, counters, h * 3600.0, tr) for k, h in (("14h", MARK_HOURS), ("20h", CAP_HOURS))} if counters else NOT_MEASURED
    if counters and header["audit"]["status"] != "audited":  # real_moves of counters that did not pass the audit is not evidence of anything
        for s in [share] + (list(share_marks.values()) if not isinstance(share_marks, str) else []):
            if isinstance(s, dict) and "items" in s:
                s["real"] = None
                s["real_evidence"] = f"not used: the audit of the counters is {header['audit']['status']}"
    evo_at = {name: _hours(t) for name, t in ms.items()}
    evolution = {"end": last.get("evolution", 0.0)}
    for name, t in ms.items():
        if t is not None:
            i = _at(T, t)
            evolution[name] = (full[i] if i >= 0 else tr.start).get("evolution", 0.0)

    return {
        "header": header, "marks": marks, "milestones_h": evo_at,
        "launch_rate": {"launched": int(bool(final["launched"])), "games": 1},
        "survival": {"hours": _hours(survival), "censored_at_end": censored},
        "losses": {"machines_lost": losses, "per_game_hour": losses / hrs,
                   "entities": counters[-1]["entities"] if counters else NOT_MEASURED,
                   "rebuilt": counters[-1]["entities"]["rebuilt"] if counters else NOT_MEASURED,
                   "note": "the trace counts machines lost (RawObs.losses); poles, belts, inserters, turrets and rebuilds are in the executor's counters"},
        "science_per_hour": {"per_pack": per_hour, "total": total_per_hour, "research_units": units_per_hour},
        "evolution": evolution, "entities_and_power": entities, "idle_machines": idle, "footprint": footprint,
        "builds_refused": refused_builds, "warnings": warnings, "factory_eta": factory, "mix_eta": mix, "virtual_share": share, "virtual_share_at_marks": share_marks,
        "skill_reliability": (skill_reliability(jobs, marker_hides_jobs(marker)) if jobs else
                              {"value": NOT_MEASURED, "reason": "no job log (slice E)" + ("; the job abort at the end of the game failed: the log may be missing its last job" if marker_hides_jobs(marker) else "")}),
        "return": {"value": tr.total_reward(), "note": "comparable only inside one variant: MACRO_SPEC section 10"},
        "wall_s": settings.get("wall_s"),
    }


# ------------------------------------------------------------------------------------------------ files and table
def load_game(path: Path) -> dict:
    """A trace and every sidecar that is next to it, evaluated."""
    tr = Trace.load(path)
    spec = spec_for_trace(tr)
    lpath = sidecar_path(path, ".logi.json")
    settings = json.loads(lpath.read_text()) if lpath.exists() else {}
    cpath, jpath, kpath = (sidecar_path(path, s) for s in (".counters.jsonl", ".jobs.jsonl", ".counts.json"))
    state = counters_state(cpath)  # an EMPTY file is not unreadable: it is unaudited, as in audit_trace.py (load_counters would raise)
    res = evaluate_trace(tr, spec, settings=settings, counters=load_counters(cpath, spec.gd.items) if state == "present" else None, counters_file=state,
                         jobs=load_jobs(jpath, spec.items, spec.kind_index) if jpath.exists() else None, counts=json.loads(kpath.read_text()) if kpath.exists() else None,
                         marker=load_final_report_marker(path, tr),
                         modlog=sidecar_path(path, ".modlog.jsonl").read_text(encoding="utf-8") if sidecar_path(path, ".modlog.jsonl").exists() else None)  # a malformed marker is a ValueError: the trace is REFUSED, as in audit_trace.py
    res["trace"] = str(path)
    if not lpath.exists():
        res["warnings"].append(f"no {lpath.name}: how the game was run (enemies, caps, exit status) is not recorded, so a game that did not finish cannot be told from one that did")
    elif settings.get("exit", 0) != 0:
        res["warnings"].append(f"{lpath.name} records exit {settings['exit']!r} for play.py: this trace may not be of a finished game (run mode scores only exit 0)")
    return res


def _f(x, spec="{:.2f}", none=NOT_MEASURED):
    return none if x is None else (x if isinstance(x, str) else spec.format(x))


def _eta_cell(d) -> str:
    """A factory_eta figure for the table: "not measured" or the value, with '^' above 1.05 (never capped)."""
    if isinstance(d, str) or d is None or d.get("eta") is None:
        return NOT_MEASURED
    return f"{d['eta']:.2f}" + ("^" if d["eta"] > ABOVE_IDEAL else "")


def _caps_text(h: dict) -> str:
    c = h["caps"]
    hours = f"{float(c['hours']):g} h" if c.get("hours") else "hours not recorded"
    steps = f"{c['decisions']} decisions" if c.get("decisions") else "decisions not recorded (9000 or 20000)"
    return f"{hours} / {steps}"


def audit_word(h: dict) -> str:
    """The audit's verdict as the tables print it.  A game audited under the version-1 rules (no consumption statistic: fuel and fluids unbounded) is never called plainly
    AUDITED (fourth review, A6): 'AUDITED UNDER VERSION 1 RULES (WEAKER)'."""
    word = h["audit"]["status"].upper()
    return "AUDITED UNDER VERSION 1 RULES (WEAKER)" if h["audit"]["status"] == "audited" and h.get("rules_version", 1) < 2 else word


def format_results(results: list[dict], refused: list[str] | None = None) -> str:
    """The results table: one row per game, grouped by abstraction header, then the per-game detail."""
    lines = ["LOGI-EVAL results.  Every row is ONE game (a point result, not a rate).  'not measured' = the data does not exist yet; "
             "'not reached' = the game never got there.", ""]
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        h = r["header"]
        groups.setdefault((h["variant"], h["fingerprint"], str(h["enemies"]), h["backend"], tuple(h["virtual_scope"]),
                           h["caps"]["hours"], h["caps"]["decisions"], h["audit"]["status"], h["rules_version"], h["executor_step"],
                           json.dumps(h["pieces"], sort_keys=True), h["executor_label"], h["step_note"], json.dumps(h["real_builder"], sort_keys=True), bool(h.get("fluid_note"))), []).append(r)
    for key, rows in groups.items():
        h0 = rows[0]["header"]
        lines.append(f"== variant {h0['variant']} (spec {h0['fingerprint']}), enemies {h0['enemies']}, backend {h0['backend']}, caps {_caps_text(h0)}, "
                     f"virtual_scope {len(h0['virtual_scope'])}/{len(VIRTUAL_SCOPE_ALL)} classes ({h0['virtual_scope_source']}), "
                     f"policy {h0['policy']}, skill checkpoint {h0['skill_checkpoint']}, builder {h0['builder_label']}, "
                     + (f"EXECUTOR {h0['executor_label']}; {piece_line(h0['pieces'])}, " if h0["executor_label"] else "")
                     + (f"{h0['step_note']}, " if h0["step_note"] else "")
                     + f"AUDIT {audit_word(h0)} (rules v{h0['rules_version']}, audit revision {h0.get('audit_revision')}{', the recipe floor: fuel and fluids unbounded' if h0['rules_version'] < 2 else ''}{(', evidence consistent with the mod\'s unsigned log' + ('' if h0.get('modlog_out_of_process') else ' (collected in the recorder\'s process): version 2 residual thresholds')) if h0.get('evidence_log_consistent') else (', evidence NOT log-consistent (no agreeing mod log): version 2 residual thresholds' if h0['rules_version'] >= 3 else '')})"
                     + (" FLUIDS UNMEASURED (the fluid rules of master only, no floor on the daemon's moves: see the per-game note)" if h0.get("fluid_note") else "")
                     + (f" ({'; '.join(h0['audit']['problems'])})" if h0["audit"]["problems"] else ""))
        lines.append(f"{'seed':>5} {'launch':>6} {'h end':>6} {'ended by':<26} {'@14h tech/mach/parts':>21} {'end tech/mach':>14} {'surv h':>7} "
                     f"{'lost':>5} {'sci/h pk':>8} {'evol':>5} {'f_eta 10min':>12} {'f_eta 1h':>12} {'virt share':>12} {'builds refused':>14} {'return':>8}")
        for r in rows:
            h, m = r["header"], r["marks"]
            m14 = m["14h"]
            at14 = f"{m14['techs']}/{m14['machines']}/{m14['rocket_parts']:.0f}" + ("" if m14["reached"] else "*")
            sci = max(r["science_per_hour"]["total"], default=0.0)
            vs = r["virtual_share"]
            vs_s = NOT_MEASURED if isinstance(vs, str) or vs.get("virtual") is None else f"{vs['virtual']:.2f}"
            fe = r["factory_eta"]
            br = r["builds_refused"]
            br_s = NOT_MEASURED if isinstance(br, str) else f"{br['refused']}/{br['builds']}"
            e10, e1h = (NOT_MEASURED, NOT_MEASURED) if isinstance(fe, str) else (_eta_cell(fe["w600"]["research"]), _eta_cell(fe["w3600"]["research"]))
            lines.append(f"{_f(h['seed'], '{}'):>5} {'yes' if r['launch_rate']['launched'] else 'no':>6} {h['game_hours']:6.2f} {h['ended_by'][:26]:<26} {at14:>21} "
                         f"{m['end']['techs']:>7}/{m['end']['machines']:<6} {_f(r['survival']['hours']):>6}{'+' if r['survival']['censored_at_end'] else ' '} "
                         f"{r['losses']['machines_lost']:5.0f} {sci:8.0f} {r['evolution']['end']:5.2f} {e10:>12} {e1h:>12} {vs_s:>12} {br_s:>14} {r['return']['value']:8.1f}")
        for r in rows:
            for w in r.get("warnings", []):
                lines.append(f"   WARNING [{Path(r['trace']).name}]: {w}")
        n = len(rows)
        lines.append(f"   launched {sum(r['launch_rate']['launched'] for r in rows)} of {n} game(s) (n={n}, one game per map: a count, not a rate); "
                     f"'*' = the game ended before the 14 h mark; 'surv h +' = alive at the end; sci/h pk = best hour, packs of every colour; "
                     f"f_eta = factory_eta, research units made / perfect-movement reference, '^' = above ideal: supply outside the machine model, or packs already loaded into the labs from the previous window "
                     f"(never capped)")
        lines.append("")
    if len({k[0] for k in groups}) > 1:
        lines += ["NOTE: returns of different variants are not comparable (docs/MACRO_SPEC.md section 10); compare within a group only.", ""]
    if refused:
        lines += ["REFUSED (not in the table, exit status 2):"] + [f"  {x}" for x in refused] + [""]
    lines.append("---- details per game")
    for r in results:
        h = r["header"]
        lines.append(f"\n[{Path(r['trace']).name}] seed {h['seed']} {h['variant']} (spec {h['fingerprint']}) enemies={h['enemies']} ({h['enemies_source']}) "
                     f"backend={h['backend']} policy={h['policy']}  caps {_caps_text(h)}  decisions {h['decisions']}  game {h['game_hours']} h  ended by: {h['ended_by']}")
        lines.append(f"  abstraction: virtual_scope {len(h['virtual_scope'])}/{len(VIRTUAL_SCOPE_ALL)} classes [{h['virtual_scope_source']}]; audit {audit_word(h).lower()} (rules v{h['rules_version']}, audit revision {h.get('audit_revision')}); "
                     + (f"a launch here is a result of the {h['executor_label']}, with the classes below still virtual"
                        if h["executor_label"] else "a launch here is NOT an unassisted win")
                     + ("" if h["logistics"] is None else f"; variant logistics={h['logistics']}, {h['logistics_features']}"))
        if h.get("fluid_note"):
            lines.append("  fluids: " + h["fluid_note"])
        if h["executor_label"]:
            lines.append(f"  executor: {h['executor_label']}; {piece_line(h['pieces'])}")
        if h["show_groups"]:
            lines += groups_text(h)
        ms = r["milestones_h"]
        lines.append("  hours to: " + ", ".join(f"{k.replace('_', ' ')} {_f(v, none='not reached')}" for k, v in ms.items()))
        for k in ("14h", "20h", "end"):
            m = r["marks"][k]
            lines.append(f"  at {k}: " + (f"launched={m['launched']} techs {m['techs']} machines {m['machines']} parts {m['rocket_parts']:.0f} silo researched {m['rocket_silo_researched']} "
                                          f"evolution {m['evolution']:.2f} lost {m['losses']:.0f}" if m["reached"] else "not reached (the game ended before this mark)"))
        lines.append(f"  survival {r['survival']['hours']} h{' (alive at the end)' if r['survival']['censored_at_end'] else ''}; machines lost {r['losses']['machines_lost']:.0f} "
                     f"({r['losses']['per_game_hour']:.1f}/h); rebuilt {r['losses']['rebuilt']}; evolution at end {r['evolution']['end']:.2f}")
        sp = r["science_per_hour"]
        lines.append("  science per hour (all colours): " + (" ".join(f"{x:.0f}" for x in sp["total"]) or "none (under one game hour)") + "; research units per hour: " + " ".join(f"{x:.0f}" for x in sp["research_units"]))
        e = r["entities_and_power"]
        lines.append(f"  entities and power per pack: packs {e['packs_made']:.0f}, machines standing {e['machines_standing']} built {e['machines_built']}, "
                     f"value/pack of machines standing {_f(e['standing_value_per_pack'])} (with chests and poles {_f(e['standing_with_chests_poles_per_pack'], none='no .counts.json')}), "
                     f"of machines built {_f(e['built_value_per_pack'])}, kWh/pack {_f(e['kwh_per_pack'])}")
        i = r["idle_machines"]
        lines.append(f"  working share of machines {_f(i['working_share'])}; idle by cause: {i['by_cause'] if isinstance(i['by_cause'], str) else {c: round(v, 3) for c, v in i['by_cause'].items()}}; "
                     f"footprint {r['footprint']['base_extent']}, link tiles/machine {r['footprint']['link_tiles_per_machine']}")
        fe, mx = r["factory_eta"], r["mix_eta"]
        if isinstance(fe, str):
            lines.append(f"  factory_eta: {fe}")
        else:
            for tag, w in (("10 min", fe["w600"]), ("1 h", fe["w3600"])):
                rs, pt = w["research"], w["parts"]
                lines.append(f"  factory_eta, {tag} windows: research {_eta_cell(rs)} over {rs['windows']} windows ({rs.get('lab_bound_windows', 0)} with the labs as the binding limit, "
                             f"{rs['skipped_idle']} skipped: research idle, {rs['dropped_ideal0']} dropped: ideal 0), "
                             f"rocket parts {_eta_cell(pt) if pt['windows'] else 'not reached (no window after the last research)'}"
                             + (f" ({pt['dropped_ideal0']} dropped: ideal 0)" if pt["dropped_ideal0"] else "")
                             + ("; ABOVE IDEAL: supply outside the machine model, or packs already loaded into the labs from the previous window" if rs["above_ideal"] or pt["above_ideal"] else ""))
            lines.append("  mix_eta (machine mix against use, each pack maximised on its own, 1 h windows; one game's per-pack values are noise): overall "
                         + _f(mx["overall"]) + "; per pack " + ", ".join(f"{p.replace('-science-pack', '')} {_f(v, none='not measured')}" + ("^ above ideal: supply outside the machine model, or packs already loaded into the labs from the previous window" if v is not None and v > ABOVE_IDEAL else "")
                                                                         for p, v in mx["per_pack"].items()))
        br = r["builds_refused"]
        lines.append("  builds refused, by reason: " + (f"{NOT_MEASURED} (no `refused` field on the BUILD steps of the trace: the executor writes it)" if isinstance(br, str) else
                                                          f"{br['refused']} of {br['builds']}" + (f" {br['by_reason']}" if br["by_reason"] else "")))
        vs = r["virtual_share"]
        if isinstance(vs, str):
            lines.append(f"  share of item movement by the daemon / by hand / unattributed: {vs} (needs the executor's counters, slice E); real share: {NOT_MEASURED}")
        else:
            lines.append(f"  share of item through-flow (value weighted): moved by the daemon {_f(vs['virtual'])}; hand-crafted or mined {_f(vs['hand'])} "
                         f"(abstractions, not logistics); unattributed {_f(vs['unattributed'])} (an upper bound on real movement, never called real); "
                         f"real {_f(vs['real'])}" + (" (no per-entity move counts in the counters: real_moves)" if vs["real"] is None else "")
                         + (f"; counters above 1.05 for {vs['over']}" if vs["over"] else ""))
        sk = r["skill_reliability"]
        lines.append("  skill reliability: " + (f"{sk.get('reason', NOT_MEASURED)}" if "value" in sk else
                                              f"{sk['jobs']} jobs, {sk['reliable_share']:.2f} connected with job_eta > {ETA_OK}, mean placements {sk['mean_placements']:.1f}, "
                                              f"invalid {sk['mean_invalid']:.2f}, removed {sk['mean_removed']:.2f}, {sk['mean_game_s_per_job']:.1f} game s/job"
                                              + (f"   [{sk['note']}]" if sk.get("incomplete") else "")))
        if h.get("final_report_missing"):
            lines.append(f"  FINAL REPORT MISSING: {h['final_report_missing']}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ run mode
def acquire_lock(path: Path, who: str, *, poll_s: float = 30.0, stale_min: float = LOCK_STALE_MIN, log=print) -> dict:
    """Create ``path`` exclusively (the cooperative game lock); wait while another holder has it; take a lock older than
    ``stale_min`` minutes and say so.  Returns {"stale_taken": bool, "waited_s": float}."""
    t0, stale = time.time(), False
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = (time.time() - path.stat().st_mtime) / 60.0
            except FileNotFoundError:
                continue
            if age > stale_min:
                log(f"lock {path} is {age:.0f} min old: stale; taking it")
                stale = True
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            log(f"lock {path} is held ({age:.0f} min old); waiting {poll_s:.0f} s")
            time.sleep(poll_s)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(f"{who} {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        return {"stale_taken": stale, "waited_s": time.time() - t0}


class LockKeeper:
    """Holds the game lock for one game and touches its mtime every ``REFRESH_S`` seconds, so that another agent reading
    "older than 45 minutes" never takes a lock that a live game holds."""

    def __init__(self, path: Path, who: str, refresh_s: float = REFRESH_S, log=print):
        self.path, self.who, self.refresh_s, self.log = path, who, refresh_s, log
        self.info: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "LockKeeper":
        self.info = acquire_lock(self.path, self.who, log=self.log)

        def run():
            while not self._stop.wait(self.refresh_s):
                try:
                    os.utime(self.path)
                except OSError:
                    pass
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        release_lock(self.path)


def release_lock(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _posix_descendants(root_pid: int, table: str | None = None) -> dict[int, int]:
    """{pid: process group} of every process below ``root_pid`` (children, their children, ...), from ``ps -e -o pid=,ppid=,pgid=``
    (``table``: that output, for the tests).  The parent links are followed whatever session or group a process is in: the Factorio
    server is in a session of its own (``FactorioInstance.start`` uses ``start_new_session=True``), which a killpg of play.py's
    session does not reach."""
    if table is None:
        table = subprocess.run(["ps", "-e", "-o", "pid=,ppid=,pgid="], capture_output=True, text=True, timeout=20).stdout
    kids: dict[int, list[tuple[int, int]]] = {}
    for line in table.splitlines():
        f = line.split()
        if len(f) == 3:
            kids.setdefault(int(f[1]), []).append((int(f[0]), int(f[2])))
    found: dict[int, int] = {}
    todo = [root_pid]
    while todo:
        for pid, pgid in kids.get(todo.pop(), []):
            if pid not in found:
                found[pid] = pgid
                todo.append(pid)
    return found


def _kill_posix(proc: subprocess.Popen, grace_s: float) -> str:
    """The POSIX half of :func:`kill_tree`.  NOT EXERCISED ON WINDOWS (the test of it runs on POSIX only).

    1. Snapshot the descendants of play.py while it is alive (afterwards they are re-parented to init and cannot be found).
    2. SIGTERM to play.py's session, then wait ``grace_s``.  play.py has NO SIGTERM handler today, so it dies at once, closes nothing, and
       the grace period is unused: the server is always SIGKILLed in step 3.  The grace only helps if play.py later handles the
       signal and closes its instance.
    3. SIGKILL what is left: play.py's session, and every snapshot process (its whole process group when that is not ours, else the
       process alone) that is still in the group it had at the snapshot, which also covers the server's own session.  A pid that
       has gone, or whose group changed (a reused pid), is skipped."""
    import signal
    try:
        below = _posix_descendants(proc.pid)
    except (OSError, subprocess.SubprocessError, ValueError):
        below = {}  # no ps: play.py's own session is all we can reach
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    ours = os.getpgrp()
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    for pid, pgid in below.items():
        try:
            if os.getpgid(pid) != pgid:
                continue
            if pgid != ours:
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return "SIGTERM to play.py's session, then SIGKILL (killpg) of what was left: play.py's session and the groups of its descendants (the server's own session)"


def _process_table() -> str:
    """One line per running process, tab separated: ``pid, parent pid, start (epoch seconds), executable path, command line``.  A field that cannot be read is
    left empty (Windows: the CIM process table, which keeps ``ParentProcessId`` after the parent has died; POSIX: ``ps`` and ``/proc/<pid>/exe``)."""
    if os.name == "nt":
        return subprocess.run(["powershell", "-NoProfile", "-Command",
                               "Get-CimInstance Win32_Process | ForEach-Object { $s = ''; if ($_.CreationDate) { $s = ([DateTimeOffset]$_.CreationDate).ToUnixTimeSeconds() }; "
                               "\"$($_.ProcessId)`t$($_.ParentProcessId)`t$s`t$($_.ExecutablePath)`t$($_.CommandLine)\" }"],
                              capture_output=True, text=True, timeout=90).stdout
    now = time.time()
    out = subprocess.run(["ps", "-e", "-o", "pid=,ppid=,etimes=,args="], capture_output=True, text=True, timeout=20).stdout
    lines = []
    for line in out.splitlines():
        f = line.strip().split(None, 3)
        if len(f) == 4 and f[0].isdigit() and f[1].isdigit() and f[2].isdigit():
            try:
                exe = os.readlink(f"/proc/{f[0]}/exe")
            except OSError:
                exe = ""
            lines.append(f"{f[0]}\t{f[1]}\t{now - int(f[2]):.0f}\t{exe}\t{f[3]}")
    return "\n".join(lines)


START_TOLERANCE_S = 1.0  # the process table's start times are whole seconds: a process that started in the same second as ``since`` may read up to a second early


def server_pids(instance_id: int, play_pid: int, since: float, table: str | None = None, write_dir: Path | str | None = None,
                binary: Path | str | None = None, orphans: bool = False) -> list[int]:
    """The pids of the Factorio server that THIS run's ``play.py`` (pid ``play_pid``, started at or after ``since``, epoch seconds) left behind for instance
    ``instance_id``.  A process is one only if ALL of these hold, and a process whose field cannot be read is NOT touched:
    (1) its parent process id is ``play_pid`` (Windows keeps it after the parent has died; on POSIX an orphan is re-parented, so there a server whose parent is no
    longer ``play_pid`` is not proven ours and is left alone); (2) its executable image is the Factorio binary this checkout launches (``paths.factorio_binary()``,
    ``FACTORIO_HOME``; resolved paths compared, never a name alone); (3) its command line has ``--start-server`` and this checkout's absolute
    ``<INSTANCES_DIR>/instNN`` write-data path (with a separator after it: inst09 is not inst094); (4) it was created at or after ``since``; and, against the reuse of
    ``play_pid``, (5) when the table still has a process of that pid, it started at or after ``since`` and not after the candidate.  The ports never match.
    ``orphans=True`` leaves (1) and (5) out, for a caller that has another proof that nobody owns the server: ``kill_leftover_servers`` holds the lock of
    the instance directory while it asks (issue 26: on POSIX the parent link is gone as soon as ``play.py`` is, which is when this search runs).
    ``table``: the lines of ``_process_table`` (the tests)."""
    from factorio_rl import paths as _paths

    wd = Path(write_dir) if write_dir is not None else Path(_paths.INSTANCES_DIR) / f"inst{int(instance_id):02d}"
    try:
        exe_ref = os.path.normcase(os.path.realpath(binary if binary is not None else _paths.factorio_binary()))
    except (FileNotFoundError, OSError):
        return []  # the binary this checkout launches cannot be resolved: nothing is provably ours
    norm = lambda s: os.path.normcase(str(s)).replace("/", os.sep)
    mine = norm(os.path.abspath(wd)) + os.sep
    if table is None:
        table = _process_table()
    rows: dict[int, tuple] = {}
    for line in table.splitlines():
        f = line.split("\t", 4)
        if len(f) != 5 or not f[0].strip().isdigit():
            continue
        try:
            start = float(f[2]) if f[2].strip() else None
            ppid = int(f[1]) if f[1].strip() else None
        except ValueError:
            continue
        rows[int(f[0])] = (ppid, start, f[3].strip(), f[4])
    play = rows.get(int(play_pid))
    out = []
    for pid, (ppid, start, exe, cmd) in rows.items():
        if ppid is None or start is None or not exe or not cmd:
            continue  # a field that cannot be read: not touched
        if start < since - START_TOLERANCE_S or (not orphans and ppid != int(play_pid)):
            continue
        if os.path.normcase(os.path.realpath(exe)) != exe_ref:
            continue
        if "--start-server" not in cmd or mine not in norm(cmd):
            continue
        if not orphans and play is not None and (play[1] is None or play[1] < since - START_TOLERANCE_S or play[1] > start + START_TOLERANCE_S):
            continue  # the pid of play.py was reused by another process: its children are not ours
        out.append(pid)
    return out


def _instance_lock(instance_id: int):
    """The lock of this checkout's instance directory (``FactorioInstance.prepare`` holds it for as long as a Python process owns the directory), taken
    without waiting: the open file to release it with, or None when a process holds it or the directory does not exist.  The server never holds it (the
    launcher does not pass the file on), so with the lock in hand a server that runs on this directory has no owner left."""
    from factorio_rl import instance as _instance, paths as _paths

    lock = Path(_paths.INSTANCES_DIR) / f"inst{int(instance_id):02d}" / ".pylock"
    if not lock.exists():
        return None
    f = open(lock, "a")  # (append: never truncate a file that another process may hold)
    try:
        _instance._lock_file(f)
    except OSError:
        f.close()
        return None
    return f


def kill_leftover_servers(instance_id: int, play_pid: int, since: float, table: str | None = None) -> list[int]:
    """Stop the server of ``instance_id`` that this run's ``play.py`` (``play_pid``) started and left running (``server_pids``: only what can be proven ours).
    Returns the pids it signalled.

    POSIX: an orphaned server has lost its parent link by the time this runs (it is re-parented when ``play.py`` dies), so the parent rule of ``server_pids``
    finds nothing there.  The proof used instead: this process takes the lock of the instance directory.  If it gets it, no Python process owns the directory,
    and a server of this checkout's binary that runs on it and started inside this game's window is a leftover of this game; the lock is held until it is
    stopped, so no other run can start one in between.  If the lock is taken (a concurrent run owns the directory), nothing is touched."""
    import signal

    def stop(pids):
        for pid in pids:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=60)
            else:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    pids = server_pids(instance_id, play_pid, since, table)
    stop(pids)
    if os.name != "nt":
        from factorio_rl import instance as _instance

        held = _instance_lock(instance_id)
        if held is not None:
            try:
                more = [p for p in server_pids(instance_id, play_pid, since, table, orphans=True) if p not in pids]
                stop(more)
                pids = pids + more
            finally:
                _instance._unlock_file(held)
                held.close()
    return pids

def kill_tree(proc: subprocess.Popen, grace_s: float = KILL_GRACE_S, instance_id: int | None = None, since: float | None = None) -> str:
    """Stop the process ``proc`` (the Popen handle of ``play.py``) and everything below it, so that no ``factorio.exe`` it started
    outlives the game lock.  Returns the method used ("already exited" when there was nothing to do).

    Windows: ``taskkill /PID <proc.pid> /T /F``.  ``/T`` walks the parent links of processes that exist NOW, starting at our own
    child: it can only reach descendants of the process we spawned (the game server is ``play.py``'s child:
    ``factorio_rl/instance.py``), and because the parent is alive when we call it, its PID cannot have been reused (the earlier
    objection to ``taskkill /T`` in the launcher was about a parent that had already exited).  No image-name kill, so a
    ``factorio.exe`` of another agent is never touched.

    POSIX (:func:`_kill_posix`, not run on Windows): ``play.py`` is started in a session of its own, but the Factorio server it
    starts is in ANOTHER session (``start_new_session=True`` in ``FactorioInstance.start``), so a killpg of play.py's session leaves
    the server running.  So the descendants are listed through the parent links first, ``play.py`` gets SIGTERM and ``grace_s`` seconds
    (unused today: play.py has no SIGTERM handler, so the server is SIGKILLed), and what is still alive is then killed, each
    descendant's own process group included."""
    clean = proc.poll() == 0  # a clean exit closed its own server: any match would be someone else's
    if proc.poll() is not None:
        method = "already exited"
    else:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=60)
            method = "taskkill /PID <play.py pid> /T /F (the live parent's tree)"
        else:
            method = _kill_posix(proc, grace_s)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    if instance_id is not None and since is not None and not clean:  # play.py did not exit cleanly (wall limit, error, nonzero exit) and may have left its server behind (its parent is gone: nothing to walk)
        try:
            left = kill_leftover_servers(instance_id, proc.pid, since)
        except (subprocess.SubprocessError, OSError) as e:  # the process table could not be read (a timeout, no ps or PowerShell): say so, do not hide the game's own result
            left = []
            method += f"; the search for a leftover server of instance {instance_id} failed ({type(e).__name__}: {e}): check by hand"
        if left:
            method += f"; stopped {len(left)} leftover server(s) of instance {instance_id} (pid {', '.join(map(str, left))}) that play.py left running"
    return method


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def play_cmd(a: argparse.Namespace, seed: int, enemies: bool, name: str, instance: int) -> list[str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "play.py"), "--backend", "real", "--policy", a.policy, "--instance", str(instance),
           "--seed", str(seed), "--max-hours", str(a.max_hours), "--max-steps", str(a.max_steps), "--quiet", "--name", name]
    if not a.no_render:
        cmd.append("--render")
    if enemies:
        cmd += ["--enemies", "--defence"]  # biters from the start, with the defence MDP and the scripted defender
    if a.logistics:
        cmd += ["--logistics", a.logistics]
    for flag in ("force_research", "force_launch", "craft_cap"):  # the mask-only MDPs of docs/MACRO_SPEC.md section 11 (a policy trained with them)
        if getattr(a, flag, False):  # a caller that built its own Namespace need not know them
            cmd.append("--" + flag.replace("_", "-"))
    return cmd


def executor_settings(a: argparse.Namespace) -> dict:
    """The ``executor_step``, ``pieces`` and ``no_repairs`` (an operator label: there is no ``--caps-off``, the setting belongs to the spec) the operator declared for the games of this run (only the ones given), validated.
    play.py does not know them: they LABEL the run (the executor that plays is what the run's command started), and the audit's minimum follows the label."""
    out: dict = {}
    g = lambda name, default=None: getattr(a, name, default)  # a caller that built its own Namespace (tests, other scripts) need not know the options
    if g("executor_step"):
        out["executor_step"] = check_step(g("executor_step"))
    if g("piece"):
        try:
            out["pieces"] = check_pieces(dict(p.split("=", 1) for p in g("piece")))
        except ValueError as e:  # also a piece given without '=' ('dict update sequence element')
            raise ValueError(f"--piece NAME=VALUE: {e}") from e
    if g("no_repairs"):
        out["no_repairs"] = True
    return out


def run_set(a: argparse.Namespace, missing: list[str] | None = None) -> list[Path]:
    """Play every cell, one game at a time; the lock is taken per game (and kept fresh while it runs), so a long set never holds
    the install longer than one game and other agents can interleave.

    ``play.py`` writes its trace only when the episode ends, so a trace file proves nothing about THIS game: before each game the
    trace and sidecars of an earlier run with the same tag are deleted, and only a cell whose game exited 0 and wrote a trace is
    scored.  Every other cell is printed as ``missing cell: <name> (<why>)`` and appended to ``missing`` when given."""
    seeds = a.seeds or list(STANDARD_SEEDS)
    cells = [(s, e) for e in {"off": [False], "on": [True], "both": [True, False]}[a.enemies] for s in seeds]
    (ROOT / "runs" / "play").mkdir(parents=True, exist_ok=True)
    lock = Path(a.lock_file) if a.lock_file else None
    paths = []
    for seed, enemies in cells:
        name = f"logi_{a.tag}_{'on' if enemies else 'off'}_s{seed}"
        cmd = play_cmd(a, seed, enemies, name, a.instance)
        path = ROOT / "runs" / "play" / f"{name}.jsonl"
        try:
            move_aside(path)  # nothing of an earlier game may be mistaken for this one: the trace and its sidecars move together to runs/play/replaced/ (fourth review A9)
        except OSError as e:
            print(f"[{time.strftime('%H:%M:%S')}] {name}: NOT RUN: {e}", flush=True)
            if missing is not None:
                missing.append(f"{name}: not run: {e}")  # a hole in the set: the exit status is 2
            continue
        keeper = LockKeeper(lock, f"slice G logi_eval {name}") if lock else None
        if keeper:
            keeper.__enter__()
        try:
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(cmd[1:])}", flush=True)
            t0 = time.time()
            killed = "not needed"
            with open(ROOT / "runs" / "play" / f"{name}.log", "w") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name != "nt"), env={**os.environ, "FRL_LOG_HELD": "1"})  # (play.py then leaves this open X.log where it is)
                try:
                    code = proc.wait(timeout=a.wall_limit_min * 60)
                except subprocess.TimeoutExpired:
                    code = "wall limit"
                finally:
                    # whatever ended the wait (the wall limit, Ctrl-C, an error): the whole tree of play.py goes before the lock is released
                    killed = kill_tree(proc, instance_id=a.instance, since=t0)
            wall = time.time() - t0
        finally:
            if keeper:
                keeper.__exit__(None, None, None)
        print(f"    exit {code}, {wall:.0f} s wall", flush=True)
        if code != 0 or not path.exists():
            why = f"exit {code}" if code != 0 else "exit 0 but no trace"
            if code != 0 and path.exists():
                why += ", a trace was left behind and is not scored"
            print(f"missing cell: {name} ({why}; log runs/play/{name}.log)", flush=True)
            if missing is not None:
                missing.append(f"{name}: {why}")
            continue
        settings = {"tag": a.tag, "commit": git_commit(), "command": cmd, "enemies": enemies, "defence": enemies, "logistics": a.logistics,
                    **{f: bool(getattr(a, f, False)) for f in ("force_research", "force_launch", "craft_cap")},
                    "policy": a.policy, "seed": seed, "max_hours": a.max_hours, "max_steps": a.max_steps, "instance": a.instance,
                    "wall_s": round(wall, 1), "exit": code, "tree_kill": killed, "skill_checkpoint": "none", "lock": keeper.info if keeper else {}}
        settings.update(executor_settings(a))  # the step and piece table of the run: what the header and the audit read back (default: nothing added)
        if a.skill_checkpoint:
            import hashlib
            settings["skill_checkpoint"] = hashlib.sha1(Path(a.skill_checkpoint).read_bytes()).hexdigest()[:12]
        sidecar_path(path, ".logi.json").write_text(json.dumps(settings, indent=1))
        audit = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_trace.py"), str(path)], cwd=ROOT, capture_output=True, text=True)
        sidecar_path(path, ".audit.txt").write_text(f"exit {audit.returncode}\n{audit.stdout}{audit.stderr}")
        paths.append(path)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="*", help="with --dry: trace files (globs allowed)")
    ap.add_argument("--dry", action="store_true", help="build the table from existing traces; start no game")
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help=f"default: the standard eight {list(STANDARD_SEEDS)}")
    ap.add_argument("--enemies", choices=("on", "off", "both"), default="both", help="'both': enemies on with defence, and the enemy-free control")
    ap.add_argument("--max-hours", type=float, default=CAP_HOURS)
    ap.add_argument("--max-steps", type=int, default=DECISION_CAPS[0], help=f"decision cap: one of {DECISION_CAPS} (both are in use: DESIGN.md 7.2 and 9)")
    ap.add_argument("--logistics", choices=LOGISTICS_SELECTABLE, default=None, help="play the logistics variant of this stage (as play.py and eval_real.py)")
    ap.add_argument("--force-research", action="store_true", help="play the MDP with force_research (a policy trained with the owner's recipe, docs/PPO.md section 12)")
    ap.add_argument("--force-launch", action="store_true", help="play the MDP with force_launch (as play.py and eval_real.py)")
    ap.add_argument("--craft-cap", action="store_true", help="play the MDP with craft_cap (as play.py and eval_real.py)")
    ap.add_argument("--executor-step", choices=EXECUTOR_STEPS, default=None,
                    help="label the games with the executor step they run at (docs/SCRIPTED_EXECUTOR.md section 7.2); the audit's minimum virtual_scope follows it")
    ap.add_argument("--piece", action="append", default=[], metavar="NAME=VALUE",
                    help=f"the executor's piece table, repeated: NAME is one of {EXECUTOR_PIECES}, VALUE 'scripted' or 'learned:<hash>'")
    ap.add_argument("--no-repairs", action="store_true", help="the executor does not repair (R5 with enemies then need not declare repairs; the game is labelled 'no repairs')")
    ap.add_argument("--instance", type=int, default=10, help="Factorio instance id (macro runs use 10 - 29)")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--skill-checkpoint", default=None)
    ap.add_argument("--wall-limit-min", type=float, default=WALL_LIMIT_MIN, help="kill a game after this long (below the lock's 45 minute staleness limit)")
    ap.add_argument("--lock-file", default=str(ROOT.parent / LOCK_NAME),
                    help=f"the cooperative game lock ('' to run without).  The default is {LOCK_NAME} in the directory ABOVE the checkout, "
                         "outside the repository on purpose: every agent and worktree of this machine that shares the one game install must "
                         "find the same file; a lone checkout can ignore it or pass --lock-file ''")
    ap.add_argument("--out", default=None, help="json of the results (default runs/logi_eval_<tag>.json)")
    a = ap.parse_args()
    try:
        executor_settings(a)
    except ValueError as e:
        ap.error(str(e))
    missing: list[str] = []
    if a.dry:
        paths = [Path(p) for pat in a.traces for p in (sorted(glob.glob(pat)) or [pat])]
        if not paths:
            ap.error("--dry needs trace files")
    else:
        paths = run_set(a, missing)
    results, refused = [], []
    for p in paths:
        try:
            results.append(load_game(p))
        except (UnknownFingerprint, ValueError, OSError) as e:  # an unknown spec, a malformed sidecar or trace
            refused.append(f"{Path(p).name}: {e}")
            print(f"{p}: REFUSED: {e}", file=sys.stderr)
    if not results:
        for m in missing:
            print(f"missing cell: {m}", file=sys.stderr)
        return 2
    print(format_results(results, refused))
    if missing:
        print("\nMISSING CELLS (no result: not in the table, exit status 2):\n" + "\n".join(f"  {m}" for m in missing))
    out = Path(a.out) if a.out else ROOT / "runs" / f"logi_eval_{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"commit": git_commit(), "results": results}, indent=1, default=float))
    print(f"\njson: {out}")
    return 2 if refused or missing else 0


if __name__ == "__main__":
    sys.exit(main())
