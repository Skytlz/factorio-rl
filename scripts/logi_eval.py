#!/usr/bin/env python3
"""LOGI-EVAL: the one fixed evaluation every stage of docs/LEARNED_LOGISTICS.md is run through (section 7).

    # build the table from traces that exist already (no game is started)
    .venv/bin/python scripts/logi_eval.py --dry runs/play/real_*.jsonl
    # play the fixed set in the real game: seeds 100..800, enemies on with the defence MDP, and the enemy-free control
    .venv/bin/python scripts/logi_eval.py --policy scripted --enemies both --tag scripted
    # a small sample (stage 0 row of wave 1): two maps
    .venv/bin/python scripts/logi_eval.py --policy scripted --seeds 100 200 --enemies both --tag stage0

What is fixed: the maps (``STANDARD_SEEDS``, DESIGN.md section 7.2), the caps (20 game hours, every result also read at the
14 h mark; 9 000 decisions, or 20 000 with ``--max-steps 20000``: both are options and every row says which limit ended its
game), enemies on with ``defence`` (biters from the start, section 2.5) and an enemy-free control.  Each cell is ONE game; a
row is a point result and the table gives no rate from it.

Every row carries its abstraction header (variant, enemies, ``virtual_scope``, caps) so it cannot be read as an unassisted win.
A metric the data of today cannot give prints "not measured" and never a zero.  docs/LOGI_EVAL.md says, per metric, where the
number comes from, what is measured today, what waits for the executor (slice E), and defines the records slice E must emit
(``X.counters.jsonl``, ``X.jobs.jsonl``; parsed by ``factorio_rl.trace``).

Run mode takes the cooperative game lock ``../.factorio_game.lock`` (several agents share one game install) for the whole run.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from factorio_rl.spec import MacroSpec  # noqa: E402
from factorio_rl.trace import (VIRTUAL_SCOPE_ALL, Trace, UnknownFingerprint, describe_variant,  # noqa: E402
                               load_counters, load_jobs, sidecar_path, spec_for_fingerprint)

STANDARD_SEEDS = tuple(range(100, 900, 100))  # the eight maps of DESIGN.md section 7.2
CAP_HOURS = 20.0  # owner decision of 2026-12-01
MARK_HOURS = 14.0  # the cap of DESIGN.md section 7.2, still reported
DECISION_CAPS = (9000, 20000)  # DESIGN.md section 7.2 and section 9: both are options
NOT_MEASURED = "not measured"
ETA_OK = 0.8  # a job counts as reliable when it ends connected with eta above this (section 7.1)
RED = "automation-science-pack"
LOCK_NAME = ".factorio_game.lock"
LOCK_STALE_MIN = 45


# ------------------------------------------------------------------------------------------------ the flow model
def _lp_max(c: np.ndarray, M: np.ndarray, u: np.ndarray, tol: float = 1e-9, max_iter: int = 50000) -> float:
    """max c.x  s.t.  M x <= 0, 0 <= x <= u  (tableau simplex with Bland's rule: the right-hand side of M is zero, so
    the problem is degenerate and the cheaper pivot rules can cycle).  Returns the optimum (0 when nothing can run)."""
    m, n = M.shape
    T = np.zeros((m + n + 1, n + m + n + 1))
    T[:m, :n] = M
    T[:m, n:n + m] = np.eye(m)
    T[m:m + n, :n] = np.eye(n)
    T[m:m + n, n + m:n + m + n] = np.eye(n)
    T[m:m + n, -1] = u
    T[-1, :n] = -c
    basis = list(range(n, n + m + n))
    for _ in range(max_iter):
        cand = np.nonzero(T[-1, :-1] < -tol)[0]
        if len(cand) == 0:
            return float(T[-1, -1])
        j = int(cand[0])
        col = T[:-1, j]
        pos = col > tol
        if not pos.any():
            return float("inf")
        ratios = np.full(m + n, np.inf)
        ratios[pos] = T[:-1, -1][pos] / col[pos]
        ties = np.nonzero(ratios <= ratios.min() + 1e-12)[0]
        r = int(min(ties, key=lambda i: basis[i]))
        T[r] /= T[r, j]
        for i in np.nonzero(np.abs(T[:, j]) > 0)[0]:
            if i != r:
                T[i] -= T[i, j] * T[r]
        basis[r] = j
    raise RuntimeError("simplex did not converge")


def ideal_rates(spec: MacroSpec, machines: np.ndarray, items: list[str]) -> dict[str, float]:
    """The most of each item (per game second) that machine counts ``machines`` [K] could make if every item moved
    perfectly: a flow model over the spec's kind tables (cycles per second, items in and out per cycle), each kind at full
    speed at most, no item consumed more than produced.  Hand crafting, fuel and electricity are not in it, and no stock cap
    or service period (docs/LOGI_EVAL.md section 3, ``eta``)."""
    ub = np.asarray(machines, np.float64) * spec.kind_rate
    ks = np.nonzero(ub > 0)[0]
    if len(ks) == 0:
        return {i: 0.0 for i in items}
    A = (spec.kind_out.astype(np.float64) - spec.kind_in.astype(np.float64)).T[:, ks]  # [I, Ka]: net items per cycle
    out = {}
    for it in items:
        out[it] = max(0.0, _lp_max(A[spec.item_index[it]], -A, ub[ks]))
    return out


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


def eta_by_pack(spec: MacroSpec, full: list[dict], T: np.ndarray, last_research_t: float | None) -> dict:
    """``eta`` per science pack: the packs made / what the machine counts could make with perfect logistics
    (:func:`ideal_rates`), in 1-hour windows.  A window counts for a pack only when the running research needs that pack
    (a pack nothing consumes stalls at the stock cap and says nothing about logistics), and only up to the last research
    completed.  Counts are the time-weighted mean over the window."""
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
            "basis": "packs made / packs the machine counts could make with perfect logistics, over 1-hour windows in which the "
                     "running research needs the pack, up to the last research completed; weighted by raw-material value"}


def virtual_share(spec: MacroSpec, counters: list[dict], t_max: float | None = None) -> dict:
    """Section 7.1, first row, from the daemon's counters (the last report with t <= t_max): per item the share of what was
    consumed that the daemon inserted, of what was produced that the daemon removed, and both pooled; one figure weighted by
    raw-material value.  ``real`` is one minus the pooled share.  Shares are capped at 1 (a daemon that fills depot chests
    ahead of use inserts more than was consumed so far); ``over`` lists the items where the raw ratio exceeded 1.05."""
    recs = [r for r in counters if t_max is None or r["t"] <= t_max]
    if not recs:
        return {"value": None, "reason": "no counter report before the mark"}
    rec = recs[-1]
    items: dict = {}
    over = []
    for it, d in rec["path"].items():
        cons, ins, prod, rem = (float(d[k]) for k in ("consumed", "daemon_inserted", "produced", "daemon_removed"))
        ratio_in = ins / cons if cons > 0 else None
        ratio_out = rem / prod if prod > 0 else None
        pooled = (ins + rem) / (cons + prod) if cons + prod > 0 else None
        if any(x is not None and x > 1.05 for x in (ratio_in, ratio_out, pooled)):
            over.append(it)
        items[it] = {"consumed": cons, "produced": prod, "inserted_share": None if ratio_in is None else min(1.0, ratio_in),
                     "removed_share": None if ratio_out is None else min(1.0, ratio_out),
                     "virtual": None if pooled is None else min(1.0, pooled), "real": None if pooled is None else 1.0 - min(1.0, pooled)}
    num = den = 0.0
    for it, d in items.items():
        if d["virtual"] is None or it not in spec.item_index:
            continue
        w = float(spec.item_value[spec.item_index[it]]) * (d["consumed"] + d["produced"])
        num, den = num + w * d["virtual"], den + w
    virt = num / den if den > 0 else None
    return {"t": rec["t"], "items": items, "virtual": virt, "real": None if virt is None else 1.0 - virt, "over": over,
            "virtual_scope": rec["virtual_scope"]}


def skill_reliability(jobs: list[dict]) -> dict:
    """Section 7.1: share of jobs that end connected with eta above ``ETA_OK``; mean placements; invalid and removed
    entities; game time per job.  Jobs without a measured eta count as not reliable and are counted apart."""
    n = len(jobs)
    if n == 0:
        return {"value": None, "reason": "no job log"}
    ok = sum(1 for j in jobs if j["status"] == "connected" and j["eta"] is not None and j["eta"] > ETA_OK)
    return {"jobs": n, "reliable_share": ok / n, "no_eta": sum(1 for j in jobs if j["eta"] is None),
            "mean_placements": sum(j["placements"] for j in jobs) / n,
            "mean_invalid": sum(j["invalid"] for j in jobs) / n, "mean_removed": sum(j["removed"] for j in jobs) / n,
            "mean_game_s_per_job": sum(j["ticks"] for j in jobs) / n / 60.0,
            "by_status": {s: sum(1 for j in jobs if j["status"] == s) for s in sorted({j["status"] for j in jobs})}}


def evaluate_trace(tr: Trace, spec: MacroSpec | None = None, *, settings: dict | None = None, counters: list[dict] | None = None,
                   jobs: list[dict] | None = None, counts: dict | None = None, with_eta: bool = True) -> dict:
    """All metrics of section 7.1 that the data allows, for one game.  Values that cannot be computed are the string
    "not measured" (or None inside a structure that says why), never zero."""
    spec = spec or spec_for_fingerprint(tr.spec_fingerprint)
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
    seen_enemy = any(a.get("evolution", 0) > 0 or a.get("kills", 0) > 0 or a.get("losses", 0) > 0 for a in full)
    if "enemies" in settings:
        enemies, enemies_src = ("on" if settings["enemies"] else "off"), "run settings"
    elif tr.backend == "sim":
        enemies, enemies_src = "simulator", "backend"
    else:
        enemies, enemies_src = ("on" if seen_enemy else "unknown (none seen)"), "inferred from evolution, kills, losses"
    if counters:
        scope, scope_src = list(counters[-1]["virtual_scope"]), "executor counters"
    else:
        scope, scope_src = list(VIRTUAL_SCOPE_ALL), "assumed: every class (no executor counters; docs/MACRO_SPEC.md section 10)"
    header = {
        "variant": describe_variant(spec), "fingerprint": spec.fingerprint, "logistics": spec.logistics, "defence": spec.defence,
        "research_switch": spec.research_switch, "backend": tr.backend, "policy": tr.meta.get("policy"), "seed": tr.meta.get("seed"),
        "enemies": enemies, "enemies_source": enemies_src, "virtual_scope": scope, "virtual_scope_source": scope_src,
        "skill_checkpoint": settings.get("skill_checkpoint", "none"),
        "caps": {"hours": settings.get("max_hours") or tr.meta.get("max_hours"), "decisions": settings.get("max_steps")},
        "ended_by": ended_by(tr, settings), "decisions": len(steps), "game_hours": _hours(end_t),
        "point_result": "one game; not a rate",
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
    elif alive[-1]:
        survival, censored = end_t, True
    else:
        j = max(i for i, x in enumerate(alive) if x)
        survival, censored = float(T[j + 1]) if j + 1 < len(T) else float(T[j]), False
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

    # ---- working share (measured today) and idle causes (executor)
    work_kinds = _roles(spec, "crafter", "miner", "pumpjack", "lab", "silo")
    num = den = 0.0
    for i in range(len(full)):
        dt = max(0.0, (T[i + 1] if i + 1 < len(T) else end_t) - T[i])
        m = sum(full[i]["machines"].get(k, 0.0) for k in work_kinds)
        w = sum(full[i]["working"].get(k, 0.0) for k in work_kinds)
        num, den = num + w * dt, den + m * dt
    block = next((a["logistics"] for a in reversed(full) if a.get("logistics")), None)
    idle = {"working_share": num / den if den > 0 else None,
            "by_cause": block["idle_cause"] if block and "idle_cause" in block else NOT_MEASURED}
    footprint = {"base_extent": block["base_extent"] if block and "base_extent" in block else NOT_MEASURED,
                 "link_tiles_per_machine": block["link_tiles"] if block and "link_tiles" in block else NOT_MEASURED}

    eta = eta_by_pack(spec, full, T, last_research_t) if with_eta and len(full) > 1 else NOT_MEASURED
    share = virtual_share(spec, counters, None) if counters else NOT_MEASURED
    share_marks = {k: virtual_share(spec, counters, h * 3600.0) for k, h in (("14h", MARK_HOURS), ("20h", CAP_HOURS))} if counters else NOT_MEASURED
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
        "losses": {"machines_lost": losses, "per_game_hour": losses / hrs, "rebuilt": NOT_MEASURED,
                   "note": "the trace counts machines lost (RawObs.losses); poles, belts, inserters and rebuilds are in the executor's registry"},
        "science_per_hour": {"per_pack": per_hour, "total": total_per_hour, "research_units": units_per_hour},
        "evolution": evolution, "entities_and_power": entities, "idle_machines": idle, "footprint": footprint,
        "eta": eta, "virtual_share": share, "virtual_share_at_marks": share_marks,
        "skill_reliability": skill_reliability(jobs) if jobs else {"value": NOT_MEASURED, "reason": "no job log (slice E)"},
        "return": {"value": tr.total_reward(), "note": "comparable only inside one variant: MACRO_SPEC section 10"},
        "wall_s": settings.get("wall_s"),
    }


# ------------------------------------------------------------------------------------------------ files and table
def load_game(path: Path) -> dict:
    """A trace and every sidecar that is next to it, evaluated."""
    tr = Trace.load(path)
    settings = json.loads(sidecar_path(path, ".logi.json").read_text()) if sidecar_path(path, ".logi.json").exists() else {}
    cpath, jpath, kpath = (sidecar_path(path, s) for s in (".counters.jsonl", ".jobs.jsonl", ".counts.json"))
    res = evaluate_trace(tr, settings=settings, counters=load_counters(cpath) if cpath.exists() else None,
                         jobs=load_jobs(jpath) if jpath.exists() else None, counts=json.loads(kpath.read_text()) if kpath.exists() else None)
    res["trace"] = str(path)
    return res


def _f(x, spec="{:.2f}", none="-"):
    return none if x is None else (x if isinstance(x, str) else spec.format(x))


def format_results(results: list[dict]) -> str:
    """The results table: one row per game, grouped by abstraction header, then the per-game detail."""
    lines = ["LOGI-EVAL results.  Every row is ONE game (a point result, not a rate).  'not measured' = the data does not exist yet.", ""]
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        h = r["header"]
        groups.setdefault((h["variant"], str(h["enemies"]), h["backend"]), []).append(r)
    for (variant, enemies, backend), rows in groups.items():
        h0 = rows[0]["header"]
        nscope = len(h0["virtual_scope"])
        lines.append(f"== variant {variant}, enemies {enemies}, backend {backend}, virtual_scope {nscope}/{len(VIRTUAL_SCOPE_ALL)} classes "
                     f"({h0['virtual_scope_source']}), policy {h0['policy']}, skill checkpoint {h0['skill_checkpoint']}")
        lines.append(f"{'seed':>5} {'launch':>6} {'h end':>6} {'ended by':<26} {'@14h tech/mach/parts':>21} {'end tech/mach':>14} {'surv h':>7} "
                     f"{'lost':>5} {'sci/h pk':>8} {'evol':>5} {'eta':>5} {'virt share':>10} {'return':>8}")
        for r in rows:
            h, m = r["header"], r["marks"]
            m14 = m["14h"]
            at14 = f"{m14['techs']}/{m14['machines']}/{m14['rocket_parts']:.0f}" + ("" if m14["reached"] else "*")
            sci = max(r["science_per_hour"]["total"], default=0.0)
            vs = r["virtual_share"]
            vs_s = NOT_MEASURED if isinstance(vs, str) or vs.get("virtual") is None else f"{vs['virtual']:.2f}"
            eta = r["eta"]
            eta_s = NOT_MEASURED if isinstance(eta, str) or eta["overall"] is None else f"{eta['overall']:.2f}"
            lines.append(f"{_f(h['seed'], '{}'):>5} {'yes' if r['launch_rate']['launched'] else 'no':>6} {h['game_hours']:6.2f} {h['ended_by'][:26]:<26} {at14:>21} "
                         f"{m['end']['techs']:>7}/{m['end']['machines']:<6} {_f(r['survival']['hours']):>6}{'+' if r['survival']['censored_at_end'] else ' '} "
                         f"{r['losses']['machines_lost']:5.0f} {sci:8.0f} {r['evolution']['end']:5.2f} {eta_s:>5} {vs_s:>10} {r['return']['value']:8.1f}")
        n = len(rows)
        lines.append(f"   launched {sum(r['launch_rate']['launched'] for r in rows)} of {n} game(s) (n={n}, one game per map: a count, not a rate); "
                     f"'*' = the game ended before the 14 h mark; 'surv h +' = still alive at the end; sci/h pk = best hour, packs of every colour; "
                     f"eta and virt share: see the details")
        lines.append("")
    if len(groups) > 1 and len({k[0] for k in groups}) > 1:
        lines += ["NOTE: returns of different variants are not comparable (docs/MACRO_SPEC.md section 10); compare within a group only.", ""]
    lines.append("---- details per game")
    for r in results:
        h = r["header"]
        lines.append(f"\n[{Path(r['trace']).name}] seed {h['seed']} {h['variant']} enemies={h['enemies']} ({h['enemies_source']}) backend={h['backend']} "
                     f"policy={h['policy']}  decisions {h['decisions']}  game {h['game_hours']} h  ended by: {h['ended_by']}")
        lines.append(f"  abstraction: virtual_scope {len(h['virtual_scope'])}/{len(VIRTUAL_SCOPE_ALL)} classes [{h['virtual_scope_source']}]; "
                     "a launch here is NOT an unassisted win" + ("" if h["logistics"] is None else f"; variant logistics={h['logistics']}, whose features read zero until the executor reports them"))
        ms = r["milestones_h"]
        lines.append("  hours to: " + ", ".join(f"{k.replace('_', ' ')} {_f(v)}" for k, v in ms.items()))
        for k in ("14h", "20h", "end"):
            m = r["marks"][k]
            lines.append(f"  at {k}: " + (f"launched={m['launched']} techs {m['techs']} machines {m['machines']} parts {m['rocket_parts']:.0f} silo researched {m['rocket_silo_researched']} "
                                          f"evolution {m['evolution']:.2f} lost {m['losses']:.0f}" if m["reached"] else "the game ended before this mark"))
        lines.append(f"  survival {r['survival']['hours']} h{' (alive at the end)' if r['survival']['censored_at_end'] else ''}; machines lost {r['losses']['machines_lost']:.0f} "
                     f"({r['losses']['per_game_hour']:.1f}/h); rebuilt {r['losses']['rebuilt']}; evolution at end {r['evolution']['end']:.2f}")
        sp = r["science_per_hour"]
        lines.append("  science per hour (all colours): " + (" ".join(f"{x:.0f}" for x in sp["total"]) or "-") + "; research units per hour: " + " ".join(f"{x:.0f}" for x in sp["research_units"]))
        e = r["entities_and_power"]
        lines.append(f"  entities and power per pack: packs {e['packs_made']:.0f}, machines standing {e['machines_standing']} built {e['machines_built']}, "
                     f"value/pack of machines standing {_f(e['standing_value_per_pack'])} (with chests and poles {_f(e['standing_with_chests_poles_per_pack'], none='no .counts.json')}), "
                     f"of machines built {_f(e['built_value_per_pack'])}, kWh/pack {_f(e['kwh_per_pack'])}")
        i = r["idle_machines"]
        lines.append(f"  working share of machines {_f(i['working_share'])}; idle by cause: {i['by_cause'] if isinstance(i['by_cause'], str) else 'see json'}; "
                     f"footprint {r['footprint']['base_extent']}, link tiles/machine {r['footprint']['link_tiles_per_machine']}")
        et = r["eta"]
        if isinstance(et, str):
            lines.append(f"  eta: {et}")
        else:
            lines.append("  eta (packs made / perfect-logistics capacity; windows with the pack demanded): overall " + _f(et["overall"]) + "; "
                         + ", ".join(f"{p.replace('-science-pack', '')} {_f(v)}" for p, v in et["per_pack"].items()))
        vs = r["virtual_share"]
        if isinstance(vs, str):
            lines.append(f"  virtual share of item movement: {vs} (needs the executor's counters, slice E); real share: {NOT_MEASURED}")
        else:
            lines.append(f"  virtual share (value weighted) {_f(vs['virtual'])}, real {_f(vs['real'])}" + (f"; counters above 1.05 for {vs['over']}" if vs["over"] else ""))
        sk = r["skill_reliability"]
        lines.append("  skill reliability: " + (f"{sk.get('reason', NOT_MEASURED)}" if "value" in sk else
                                              f"{sk['jobs']} jobs, {sk['reliable_share']:.2f} connected with eta > {ETA_OK}, mean placements {sk['mean_placements']:.1f}, "
                                              f"invalid {sk['mean_invalid']:.2f}, removed {sk['mean_removed']:.2f}, {sk['mean_game_s_per_job']:.1f} game s/job"))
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


def release_lock(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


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
    return cmd


def run_set(a: argparse.Namespace) -> list[Path]:
    seeds = a.seeds or list(STANDARD_SEEDS)
    cells = [(s, e) for e in {"off": [False], "on": [True], "both": [True, False]}[a.enemies] for s in seeds]
    (ROOT / "runs" / "play").mkdir(parents=True, exist_ok=True)
    lock = Path(a.lock_file) if a.lock_file else None
    info = {"stale_taken": False, "waited_s": 0.0}
    if lock:
        info = acquire_lock(lock, f"slice G logi_eval {a.tag}")
    paths = []
    try:
        for seed, enemies in cells:
            name = f"logi_{a.tag}_{'on' if enemies else 'off'}_s{seed}"
            cmd = play_cmd(a, seed, enemies, name, a.instance)
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(cmd[1:])}", flush=True)
            t0 = time.time()
            with open(ROOT / "runs" / "play" / f"{name}.log", "w") as log:
                try:
                    proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=a.wall_limit_min * 60)
                    code = proc.returncode
                except subprocess.TimeoutExpired:
                    code = "wall limit"
            wall = time.time() - t0
            path = ROOT / "runs" / "play" / f"{name}.jsonl"
            print(f"    exit {code}, {wall:.0f} s wall", flush=True)
            if not path.exists():
                continue
            settings = {"tag": a.tag, "commit": git_commit(), "command": cmd, "enemies": enemies, "defence": enemies, "logistics": a.logistics,
                        "policy": a.policy, "seed": seed, "max_hours": a.max_hours, "max_steps": a.max_steps, "instance": a.instance,
                        "wall_s": round(wall, 1), "exit": code, "skill_checkpoint": "none", "lock": info}
            if a.skill_checkpoint:
                import hashlib
                settings["skill_checkpoint"] = hashlib.sha1(Path(a.skill_checkpoint).read_bytes()).hexdigest()[:12]
            sidecar_path(path, ".logi.json").write_text(json.dumps(settings, indent=1))
            audit = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_trace.py"), str(path)], cwd=ROOT, capture_output=True, text=True)
            sidecar_path(path, ".audit.txt").write_text(f"exit {audit.returncode}\n{audit.stdout}{audit.stderr}")
            paths.append(path)
    finally:
        if lock:
            release_lock(lock)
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
    ap.add_argument("--logistics", choices=("inserters",), default=None)
    ap.add_argument("--instance", type=int, default=10, help="Factorio instance id (macro runs use 10 - 29)")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--skill-checkpoint", default=None)
    ap.add_argument("--wall-limit-min", type=float, default=45.0)
    ap.add_argument("--lock-file", default=str(ROOT.parent / LOCK_NAME), help="the cooperative game lock ('' to run without)")
    ap.add_argument("--out", default=None, help="json of the results (default runs/logi_eval_<tag>.json)")
    a = ap.parse_args()
    if a.dry:
        paths = [Path(p) for pat in a.traces for p in (sorted(glob.glob(pat)) or [pat])]
        if not paths:
            ap.error("--dry needs trace files")
    else:
        paths = run_set(a)
    results = []
    for p in paths:
        try:
            results.append(load_game(p))
        except UnknownFingerprint as e:
            print(f"{p}: REFUSED: {e}", file=sys.stderr)
    if not results:
        return 2
    print(format_results(results))
    out = Path(a.out) if a.out else ROOT / "runs" / f"logi_eval_{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"commit": git_commit(), "results": results}, indent=1, default=float))
    print(f"\njson: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
