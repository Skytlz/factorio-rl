#!/usr/bin/env python3
"""LOGI-COMPARE: the replacement test of docs/LEARNED_LOGISTICS.md section 3.7.1 (rules 2 to 4 and 7) on two sets of games.

    python scripts/logi_compare.py --piece site_choice \
        --script runs/play/scripted_*.jsonl --learned runs/play/learned_*.jsonl

Two sets of games of the SAME maps and seeds, the same fixed strategist, enemies on, whose executors differ in ONE row of the piece table
(``--piece``): the script's set has that piece ``scripted``, the learned set ``learned:<hash>``.  Nothing here starts a game; the traces
and their sidecars (``X.logi.json``, ``X.jobs.jsonl``, ``X.counters.jsonl``) are read as ``scripts/logi_eval.py`` reads them.

It prints WIN, NO WIN (with the reason of every failed condition) or NO VERDICT (the games do not satisfy the rule's floor, so no verdict is
given); exit status 0, 1, 3, and 2 when a trace is refused.  Every figure says what it rests on: games, maps, seeds, jobs.  The rule's numbers
(800 jobs, 8 maps, 2 games, margin 0.05, 20 %, the noise floor 0.1) are [designed] guesses, parameters of ``Rule`` and flags of this script.
The statistics are in docs/LOGI_EVAL.md section 9.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from factorio_rl.trace import (AUDIT_REVISION, HOUSEKEEPING_TYPES, MEASURED_MAX_HOURS, measured_max_hours, Trace, UnknownFingerprint, load_jobs, residual_virtual_share, sidecar_path,  # noqa: E402
                               spec_for_trace)
from logi_eval import ETA_OK, NOT_MEASURED, load_game  # noqa: E402

TICKS_PER_S = 60.0
JOB_LEVEL_EXEMPT = ("site_choice", "long_connect")  # rule 5: no job-level reliability that stands alone; judged by the guards plus entities per pack


@dataclass(frozen=True)
class Rule:
    """The numbers of rule 3.7.1; every one is a [designed] guess, to be revised after the first measured replacement."""
    min_jobs: int = 800          # rule 2: jobs per executor (the ledger decision of 2026-12-03: about 800, with the margin 0.05 below)
    min_maps: int = 8            # rule 2: maps
    min_games: int = 2           # rule 2: games per executor and map
    margin: float = 0.05         # rule 2 [ruling of the project manager, designed]: the lower bound of the bootstrapped reliability difference must be above minus this
    wilson_margin: float = 0.02  # the rule's earlier form, printed as a secondary figure only: learned Wilson lower bound against the script's point estimate minus this
    spent_tol: float = 1.05      # items_spent per job: the learned figure may be at most this multiple of the script's (designed: Poisson noise blocked a strict guard)
    failed_tol: float = 0.02     # share of failed jobs, and of refused builds: at most this much above the script's (designed)
    job_eta_floor: float = 0.05  # mean job_eta of connected jobs: not lower than the script's by more than this (designed)
    cost_margin: float = 0.20    # rule 3: the upper bound of the paired ticks difference must lie below this share of the script's median
    eta_floor: float = 0.1       # rule 4: factory_eta may not fall below the script's by more than the noise floor
    spread_k: float = 1.0        # rule 7: 'by more than their spread' = this many standard deviations of the script's per-game values
    conf: float = 0.95           # two-sided level of the Wilson and bootstrap intervals
    boots: int = 2000            # bootstrap replicates over games
    seed: int = 0                # the bootstrap is seeded: a rerun gives the same interval
    enemies: str = "on"          # rule 2: enemies on
    min_jobs_per_cell: int = 1   # a (map, job kind) cell with fewer jobs in one executor is left out of the paired cost (counted)
    builder_vs_standin: bool = False  # the comparison IS the real builder against the R1 stand-in (--builder-vs-standin): only then may the two sets differ in ``real_builder``


# ------------------------------------------------------------------------------------------------ the game record
# A game is a dict (``load_for_compare`` builds it from files, the tests build it by hand):
#   name, map (the map seed), enemies ("on"/"off"), policy (the strategist; one value for all games), pieces ({piece: scripted | learned:<hash>} or None),
#   jobs (the validated records of X.jobs.jsonl), game_ticks, factory_eta ({"w600": x, "w3600": y}, None = not measured),
#   idle ({cause: time-weighted share} or None), virtual_share (float or None), audit ("audited", "failed", ...), jobs_incomplete (True when the game's
#   final-report marker says the job abort at its end failed: the job log may lack the running job; missing counts as False).
def load_for_compare(path: str | Path) -> dict:
    """One game from its trace and sidecars, through ``logi_eval.load_game`` (the same numbers as the results table)."""
    path = Path(path)
    r = load_game(path)
    tr = Trace.load(path)
    spec = spec_for_trace(tr)
    jp = sidecar_path(path, ".jobs.jsonl")
    h = r["header"]
    fe = r["factory_eta"]
    idle = r["idle_machines"]["by_cause"]
    vs = r["virtual_share"]
    ep, sv, br = r["entities_and_power"], r["survival"], r["builds_refused"]
    return {"name": path.name, "map": h["seed"], "enemies": h["enemies"], "policy": h["policy"], "pieces": h.get("pieces"),
            "fingerprint": h["fingerprint"], "spec_flags": h.get("spec_flags") or {}, "executor_step": h.get("executor_step"), "caps_off": bool(h.get("caps_off")), "no_repairs": bool(h.get("no_repairs")),
            "entities_per_pack": ep["standing_value_per_pack"], "milestones": dict(r["milestones_h"]), "survival_h": sv["hours"],
            "builds_refused": None if isinstance(br, str) else {"builds": br["builds"], "refused": br["refused"]},
            "jobs": load_jobs(jp, spec.items, spec.kind_index) if jp.exists() else [], "game_ticks": float(tr.steps[-1]["after"]["t"]) * TICKS_PER_S, "game_hours": float(tr.steps[-1]["after"]["t"]) / 3600.0,
            "factory_eta": None if isinstance(fe, str) else {k: fe[k]["research"].get("eta") for k in ("w600", "w3600")},
            "idle": None if isinstance(idle, str) else dict(idle), "virtual_share": None if isinstance(vs, str) else vs.get("virtual"),
            "real_builder": h.get("real_builder"), "audit": h["audit"]["status"], "rules_version": h.get("rules_version", 1), "evidence_log_consistent": bool(h.get("evidence_log_consistent")), "jobs_witnessed": bool(h.get("jobs_witnessed")), "job_credit_unwitnessed": bool(h.get("job_credit_unwitnessed")), "modlog_out_of_process": bool(h.get("modlog_out_of_process")), "audit_revision": h.get("audit_revision"), "jobs_incomplete": bool(h.get("jobs_incomplete")), "fluid_note": bool(h.get("fluid_note"))}


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: float, n: float, conf: float = 0.95) -> tuple[float, float] | None:
    """Wilson score interval of k successes in n trials (None when n = 0)."""
    if n <= 0:
        return None
    z = NormalDist().inv_cdf((1 + conf) / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, float(c - h)), min(1.0, float(c + h))


def _jobs(g: dict) -> list[dict]:
    """The jobs the reliability and the cost are about: everything but the courier's housekeeping (haul, refuel), which has its own guards."""
    return [j for j in g["jobs"] if j.get("job_type") not in HOUSEKEEPING_TYPES]


def reliable(j: dict) -> bool:
    return j["status"] == "connected" and j["job_eta"] is not None and j["job_eta"] > ETA_OK


def _by_map(games: list[dict]) -> dict:
    out: dict = {}
    for g in games:
        out.setdefault(g["map"], []).append(g)
    return out


def _interval(xs: np.ndarray, conf: float) -> tuple[float, float]:
    a = (1 - conf) / 2
    return float(np.quantile(xs, a)), float(np.quantile(xs, 1 - a))


def _blocks(script: list[dict], learned: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """The maps both sets played, as blocks (script games on the map, learned games on the map): the pairing by map."""
    ms, ml = _by_map(script), _by_map(learned)
    return [(ms[m], ml[m]) for m in sorted(ms.keys() & ml.keys(), key=str)]


def _draw(rng, blocks: list) -> list:
    """One two-stage bootstrap sample over GAMES: the maps are drawn with replacement (the same draw for both executors, so the pairing by map stays), then,
    inside each drawn map, the games of each executor with replacement.  Resampling games inside a fixed set of maps would leave out the variation between maps;
    it would also give no spread at all with one game per map."""
    out = []
    for i in rng.integers(0, len(blocks), len(blocks)):
        s, l = blocks[i]
        out.append(([s[j] for j in rng.integers(0, len(s), len(s))], [l[j] for j in rng.integers(0, len(l), len(l))]))
    return out


def reliability_difference(script: list[dict], learned: list[dict], rule: Rule) -> dict:
    """Rule 2 and the first primary measure of rule 7: reliable share (connected and ``job_eta`` > ETA_OK) of each executor over its pooled jobs, the Wilson
    interval of each (jobs treated as independent, as the rule says), and the learned-minus-script difference with a percentile interval from the two-stage
    bootstrap over games (``_draw``)."""
    def pool(gs):
        js = [j for g in gs for j in _jobs(g)]
        return sum(reliable(j) for j in js), len(js)
    ks, ns = pool(script)
    kl, nl = pool(learned)
    blocks = _blocks(script, learned)
    if ns == 0 or nl == 0 or not blocks:
        return {"value": None, "reason": "no jobs in one of the sets, or no map in common"}
    rng = np.random.default_rng(rule.seed)
    diffs = []
    for _ in range(rule.boots):
        draw = _draw(rng, blocks)
        a, b = pool([g for s, _ in draw for g in s]), pool([g for _, l in draw for g in l])
        if a[1] and b[1]:
            diffs.append(b[0] / b[1] - a[0] / a[1])
    if not diffs:
        return {"value": None, "reason": "no bootstrap sample had jobs on both sides"}
    lo, hi = _interval(np.array(diffs), rule.conf)
    return {"script": ks / ns, "script_wilson": wilson(ks, ns, rule.conf), "script_jobs": ns, "learned": kl / nl,
            "learned_wilson": wilson(kl, nl, rule.conf), "learned_jobs": nl, "diff": kl / nl - ks / ns, "diff_ci": (lo, hi),
            "noninferior": bool(lo > -rule.margin),  # the rule's form since the ruling: the lower bound of the difference above minus the margin
            "wilson_form_ok": bool(wilson(kl, nl, rule.conf)[0] >= ks / ns - rule.wilson_margin)}  # the earlier form, secondary


def _cells(games: list[dict]) -> dict:
    """{kind: array of ticks} of the games of ONE map, pooled."""
    out: dict = {}
    for g in games:
        for j in _jobs(g):
            out.setdefault(j["kind"], []).append(j["ticks"])
    return {k: np.array(v, float) for k, v in out.items()}


def _paired(blocks: list, rule: Rule) -> tuple[float, float, int, int, int] | None:
    """Per (map, job kind) the median ``ticks`` of each executor, paired by map; -> mean difference (learned - script), the script's mean median, the
    number of pairs, the number of cells left out because the SCRIPT lacks them (a kind only the learned executor built, or too thin) and, last,
    ``missing``: cells the script has (``min_jobs_per_cell`` jobs or more) that the learned set lacks or has too few jobs in.  A missing cell is a FAILURE of
    the replacement (a learned piece that never logs the hard kind), not a silent drop: ``compare_sets`` fails it."""
    d, base, dropped, missing = [], [], 0, 0
    for sg, lg in blocks:
        cs, cl = _cells(sg), _cells(lg)
        for k in cs.keys() | cl.keys():
            a, b = cs.get(k), cl.get(k)
            if a is not None and len(a) >= rule.min_jobs_per_cell and (b is None or len(b) < rule.min_jobs_per_cell):
                missing += 1
                continue
            if a is None or b is None or len(a) < rule.min_jobs_per_cell or len(b) < rule.min_jobs_per_cell:
                dropped += 1
                continue
            d.append(float(np.median(b) - np.median(a)))
            base.append(float(np.median(a)))
    if not d:
        return None
    return float(np.mean(d)), float(np.mean(base)), len(d), dropped, missing


def cost_difference(script: list[dict], learned: list[dict], rule: Rule) -> dict:
    """Rule 3 and the second primary measure of rule 7.  The cost of a job is its game time, ``ticks``.  Jobs of different games cannot be paired, so: per
    (map, job kind) the median ``ticks`` of each executor (over all its games on that map), the two medians paired by map, the statistic is the MEAN over the
    pairs of (learned median - script median), and its interval comes from the two-stage bootstrap over games (``_draw``).  Non-inferiority: its upper bound is
    below ``cost_margin`` times the script's median ticks (the mean of the script's medians over the same pairs)."""
    blocks = _blocks(script, learned)
    point = _paired(blocks, rule)
    if point is None:
        return {"value": None, "reason": "no (map, job kind) cell with jobs from both executors"}
    rng = np.random.default_rng(rule.seed + 1)
    diffs = []
    for _ in range(rule.boots):
        r = _paired(_draw(rng, blocks), rule)
        if r is not None:
            diffs.append(r[0])
    lo, hi = _interval(np.array(diffs), rule.conf)
    return {"diff_ticks": point[0], "script_median_ticks": point[1], "pairs": point[2], "cells_left_out": point[3], "cells_missing_learned": point[4],
            "script_cells": point[2] + point[4], "diff_ci": (lo, hi),
            "limit_ticks": rule.cost_margin * point[1], "relative_diff": point[0] / point[1] if point[1] > 0 else None}


# ------------------------------------------------------------------------------------------------ guards
def _mean(xs):
    return float(np.mean(xs))


def _std(xs):
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def _vals(games: list[dict], f) -> list[float] | None:
    out = [f(g) for g in games]
    return None if any(v is None for v in out) else [float(v) for v in out]


def _hk_ticks(g: dict):
    if not g["jobs"] or any("job_type" not in j for j in g["jobs"]):
        return None  # logi-job/2: the log does not say which jobs are the courier's housekeeping
    return sum(j["ticks"] for j in g["jobs"] if j["job_type"] in HOUSEKEEPING_TYPES)


def _busy(g: dict):
    """The builder's busy share: the ticks of ALL jobs over the game's ticks (the courier is also the builder; consistent with ``builder_busy``)."""
    if not g["jobs"] or not g.get("game_ticks"):
        return None
    return sum(j["ticks"] for j in g["jobs"]) / g["game_ticks"]


def _pooled(games: list[dict], f) -> float | None:
    js = [j for g in games for j in _jobs(g)]
    return None if not js else sum(f(j) for j in js) / len(js)


def _job_eta(games: list[dict]):
    xs = [j["job_eta"] for g in games for j in _jobs(g) if j["status"] == "connected" and j["job_eta"] is not None]
    return float(np.mean(xs)) if xs else None


def _refused(games: list[dict]):
    if any(g.get("builds_refused") is None for g in games):
        return None
    b = sum(g["builds_refused"]["builds"] for g in games)
    return sum(g["builds_refused"]["refused"] for g in games) / b if b else None


# What the virtual-share guard is for (review of issue 40, fix 6).  A forger lowers the LEARNED side's virtual share (it hides virtual moves in the counters), so a guard that says "the learned
# share may not be higher than the script's" can never catch a forgery: it catches an honest regression (a piece that leans on more virtual moves than the script), and nothing more.  Its
# tolerance is therefore the HONEST spread of the share between games of one length class, not the audit's residual (the residual is the room a forger has; it is printed beside the row and a
# lower learned share is never support).  Measured over the genuine audited games on this PC (scripts, 52 games): std of the share 0.0020 (range 0.007) over 11 games of 8 h with inserters,
# 0.028 (range 0.143) over 24 games of 1 h with inserters, 0.048 over 15 games of 1 h of the default variant; the floor is used when the script's games are fewer than the spread needs
# (one game has no spread): the larger of that floor and ``spread_k`` standard deviations of the script's own games.
VIRTUAL_SPREAD_FLOOR = ((1.5, 0.05), (8.5, 0.01), (float("inf"), 0.01))  # (longest game in the sets, hours) -> the least spread


def virtual_spread(games: list[dict], script_values: list[float], spread_k: float) -> float:
    """The tolerance of the virtual-share guard: ``spread_k`` standard deviations of the script's per-game shares, at least the measured spread of the length class (``VIRTUAL_SPREAD_FLOOR``).
    A game record without ``game_hours`` has no length class: no floor (zero slack beyond the script's own spread, as before)."""
    hs = [g.get("game_hours") for g in games]
    floor = 0.0 if not hs or any(h is None for h in hs) else next(f for lim, f in VIRTUAL_SPREAD_FLOOR if max(hs) <= lim)
    return max(spread_k * _std(script_values), floor)


def residual_of(games: list[dict]) -> float:
    """The residual of the audit's virtual share for these games: the largest of the length classes of ``trace.residual_virtual_share`` over the games (the gap in virtual
    share that a forger at the audit's minimum can open grows or shrinks with length: docs/LOGI_EVAL.md 5.1).  A game record without ``game_hours`` has no length class:
    zero slack, the old rule."""
    hs = [g.get("game_hours") for g in games]
    return 0.0 if any(h is None for h in hs) or not hs else max(residual_virtual_share(h, g.get("rules_version", 1), bool(g.get("evidence_log_consistent")), bool(g.get("modlog_out_of_process"))) for h, g in zip(hs, games))


def guards(script: list[dict], learned: list[dict], rule: Rule) -> list[dict]:
    """The guards of rules 3, 4 and 7.  Each row: the two figures, the limit the learned figure must stay inside, ``ok`` (True, False, or None when a figure
    is not measured: that counts as a failure, because non-inferiority cannot be claimed on what was not measured).  **Spread** = ``spread_k`` standard
    deviations of the script's per-game values.

    * builder busy share (all job ticks over game ticks), housekeeping ticks per game (haul, refuel, rebuild), idle by cause, entities per pack (rule 3),
      per game: the learned mean may exceed the script's by at most the spread;
    * hours to each milestone (rule 4): the learned games must reach it at least as often, and the mean hours of those that did may exceed the script's by
      at most the spread; survival hours (rule 4): the learned mean may fall short of the script's by at most the spread;
    * ``items_spent`` per job (all items counted alike): at most ``spent_tol`` times the script's; the share of failed jobs and the share of refused builds:
      at most ``failed_tol`` above the script's (both [designed]; a strict 'not higher' blocked a clearly better piece on Poisson noise);
    * mean ``job_eta`` of connected jobs: not lower than the script's by more than ``job_eta_floor`` (designed);
    * ``factory_eta`` (research, 10 minute and 1 hour windows): not below the script's by more than ``eta_floor``; the virtual share: not higher by more than the spread between seeds (``virtual_spread``; non-inferiority only: a forger lowers the learned share, which no one-sided guard can see);
      the audit: AUDITED for every game of both sets.  The virtual share is compared with the audit's RESIDUAL (``residual_of``): a difference smaller than the residual of
      games of that length is printed as "within the audit's residual: no evidence" and neither blocks nor supports a win; one larger fails the guard.  Where the
      residual is so large that ``script + residual`` reaches 1 (a limit no share can exceed, so the guard could never fail on a game of 0.85 to 0.98) the limit is
      the script's share plus half of the headroom it leaves (fifth review, A5); a lower learned share is never support by itself (it is not counted in ``sup``)."""
    rows = []

    def add(name, sv, lv, mode, tol=0.0):
        if sv is None or lv is None:
            rows.append({"name": name, "script": None, "learned": None, "limit": None, "ok": None, "mode": mode})
            return
        s, l = (_mean(sv) if isinstance(sv, list) else sv), (_mean(lv) if isinstance(lv, list) else lv)
        note = None
        if mode == "spread":
            lim = s + rule.spread_k * _std(sv)
            ok = l <= lim + 1e-12
        elif mode == "spread_low":
            lim = s - rule.spread_k * _std(sv)
            ok = l >= lim - 1e-12
        elif mode == "residual":  # non-inferiority on a figure the audit can only bound from one side: the learned share may exceed the script's by the honest spread (fix 6)
            lim = s + tol
            ok = l <= lim + 1e-12
            if abs(l - s) <= tol + 1e-12 and tol > 0 and ok:
                note = (f"learned {l:.3f} against the script's {s:.3f} (difference {l - s:+.3f}) is within the spread between seeds of {tol:.3f} for games of this length (docs/LOGI_EVAL.md 5.7): "
                        "no evidence either way")
        elif mode == "floor":
            lim = s - tol
            ok = l >= lim - 1e-12
        elif mode == "ratio":
            lim = s * tol
            ok = l <= lim + 1e-12
        else:  # "upper": at most tol above
            lim = s + tol
            ok = l <= lim + 1e-12
        rows.append({"name": name, "script": s, "learned": l, "limit": lim, "ok": bool(ok), "mode": mode, **({"note": note} if note else {})})

    add("builder busy share", _vals(script, _busy), _vals(learned, _busy), "spread")
    add("housekeeping ticks per game", _vals(script, _hk_ticks), _vals(learned, _hk_ticks), "spread")
    spent = lambda j: sum(float(v) for v in j["items_spent"].values())
    add("items_spent per job", _pooled(script, spent), _pooled(learned, spent), "ratio", rule.spent_tol)
    failed = lambda j: j["status"] != "connected"
    add("share of failed jobs", _pooled(script, failed), _pooled(learned, failed), "upper", rule.failed_tol)
    add("share of refused builds", _refused(script), _refused(learned), "upper", rule.failed_tol)
    add("mean job_eta of connected jobs", _job_eta(script), _job_eta(learned), "floor", rule.job_eta_floor)
    add("entities per pack", _vals(script, lambda g: g.get("entities_per_pack")), _vals(learned, lambda g: g.get("entities_per_pack")), "spread")
    for key, label in (("w600", "factory_eta, 10 min windows"), ("w3600", "factory_eta, 1 h windows")):
        f = lambda g, key=key: None if g["factory_eta"] is None else g["factory_eta"].get(key)
        add(label, _vals(script, f), _vals(learned, f), "floor", rule.eta_floor)
    if any(g["idle"] is None for g in script + learned):
        add("idle by cause", None, None, "spread")
    else:
        for c in sorted(set.intersection(*(set(g["idle"]) for g in script + learned))):
            f = lambda g, c=c: g["idle"].get(c)
            add(f"idle by cause: {c}", _vals(script, f), _vals(learned, f), "spread")
    add("survival hours", _vals(script, lambda g: g.get("survival_h")), _vals(learned, lambda g: g.get("survival_h")), "spread_low")
    names = [set((g.get("milestones") or {}).keys()) for g in script + learned]
    if not all(names):
        add("hours to milestones", None, None, "spread")
    else:
        for m in sorted(set.intersection(*names)):
            hs = [[g["milestones"][m] for g in gs if g["milestones"][m] is not None] for gs in (script, learned)]
            rs, rl = len(hs[0]) / len(script), len(hs[1]) / len(learned)
            ok = rl >= rs - 1e-12
            lim = None
            if hs[0] and hs[1]:
                lim = _mean(hs[0]) + rule.spread_k * _std(hs[0])
                ok = ok and _mean(hs[1]) <= lim + 1e-12
            rows.append({"name": f"hours to {m}", "script": _mean(hs[0]) if hs[0] else None, "learned": _mean(hs[1]) if hs[1] else None, "limit": lim, "ok": bool(ok),
                         "mode": "milestone", "note": f"reached in {len(hs[1])} of {len(learned)} learned games against {len(hs[0])} of {len(script)} script games"})
    if any(g.get("job_credit_unwitnessed") for g in script + learned):  # fifth review, A3: the audit of such a game passes only on the cells of an unwitnessed job log, so its virtual share is not what the counters alone support
        add("virtual share", None, None, "residual")
    else:
        vs_s = _vals(script, lambda g: g["virtual_share"])
        add("virtual share", vs_s, _vals(learned, lambda g: g["virtual_share"]), "residual", virtual_spread(script + learned, vs_s, rule.spread_k) if vs_s else 0.0)
    bad = [g["name"] for g in script + learned if g["audit"] != "audited"]
    rows.append({"name": "audit", "script": None, "learned": None, "limit": "AUDITED", "ok": not bad, "mode": "audit",
                 "note": f"not AUDITED: {bad}" if bad else "every game AUDITED"})
    return rows

# ------------------------------------------------------------------------------------------------ the test
def floor_problems(script: list[dict], learned: list[dict], piece: str, rule: Rule) -> list[str]:
    """What the rule asks for before it gives a verdict (rule 2's counts, enemies on, a fixed strategist, one row of the piece table changed, the same spec
    and executor step and settings).  A non-empty list means NO VERDICT: the games cannot say."""
    out: list[str] = []
    if not script or not learned:
        return ["one of the two sets has no game"]
    for label, gs in (("script", script), ("learned", learned)):
        n = sum(len(_jobs(g)) for g in gs)
        if n < rule.min_jobs:
            out.append(f"not enough jobs: {n} jobs for the {label} executor, the rule asks for at least {rule.min_jobs}")
    ms, ml = _by_map(script), _by_map(learned)
    if set(ms) != set(ml):
        out.append(f"the two sets are not on the same maps (script {sorted(map(str, ms))}, learned {sorted(map(str, ml))})")
    maps = set(ms) & set(ml)
    if len(maps) < rule.min_maps:
        out.append(f"not enough maps: {len(maps)} maps in both sets, the rule asks for at least {rule.min_maps}")
    for label, by in (("script", ms), ("learned", ml)):
        thin = sorted(str(m) for m, gs in by.items() if len(gs) < rule.min_games)
        if thin:
            out.append(f"not enough games: maps {thin} have fewer than {rule.min_games} games for the {label} executor")
    inc = [g["name"] for g in script + learned if g.get("jobs_incomplete")]
    if inc:
        out.append(f"the job statistics of {inc} are incomplete (the job abort at the end of the game failed: its final-report marker names it)")
    revs = {label: sorted({str(g.get("audit_revision")) for g in gs}) for label, gs in (("script", script), ("learned", learned))}
    if revs["script"] != revs["learned"] or any(len(v) != 1 for v in revs.values()):
        out.append(f"the audit revisions differ or are mixed (script {revs['script']}, learned {revs['learned']}): the two sets were not audited by the same rules")
    older = sorted(g["name"] for g in script + learned if (g.get("audit_revision") or 1) < AUDIT_REVISION)  # the revision the trace was RECORDED under (its own stamp; absent: 1)
    if older:
        out.append(f"games recorded under an older audit revision than the current {AUDIT_REVISION}: {older} (record them again with the current code)")
    noted = sorted(g["name"] for g in script + learned if g.get("fluid_note"))  # seventh review: fluids held to master's rules (no log that agrees) are not compared with measured fluids
    if noted and len(noted) != len(script + learned):
        out.append(f"games with and without a fluid note are mixed: {noted} have their fluids UNMEASURED (no log-consistent evidence), the others are measured; the two kinds were not audited by the same fluid rules, "
                   "so no comparison group may hold both (record them all with the log)")
    vers = {label: sorted({g.get("rules_version", 1) for g in gs}) for label, gs in (("script", script), ("learned", learned))}
    if vers["script"] != vers["learned"] or any(v not in ([2], [3]) for v in vers.values()):
        out.append(f"the audit rule sets differ or are weak (snapshot versions: script {vers['script']}, learned {vers['learned']}): a version 1 game has no consumption statistic, so its virtual share can hide far more "
                   "(docs/LOGI_EVAL.md 5.1); record both sets with the current code")
    off = [g["name"] for g in script + learned if g["enemies"] != rule.enemies]
    if off:
        out.append(f"enemies are not '{rule.enemies}' in {off}")
    pols = {g["policy"] for g in script + learned}
    if len(pols) != 1 or None in pols:
        out.append(f"the strategist is not fixed and recorded: policies {sorted(map(str, pols))}")
    for field in ("fingerprint", "spec_flags", "executor_step", "caps_off", "no_repairs"):  # one game, one abstraction: both sets under the same spec, step and settings
        vals = {json.dumps(g.get(field)) for g in script + learned}
        if len(vals) != 1:
            out.append(f"the games do not share {field}: {sorted(vals)} (the sets are not comparable)")
    builds = {label: sorted({json.dumps(g.get("real_builder"), sort_keys=True) for g in gs}) for label, gs in (("script", script), ("learned", learned))}  # absent = the R1 stand-in
    if any(len(v) != 1 for v in builds.values()):
        out.append(f"the games of one set differ in the real builder setting (script {builds['script']}, learned {builds['learned']}): a real-builder game and a stand-in game are never one set")
    elif builds["script"] != builds["learned"] and not rule.builder_vs_standin:
        out.append(f"the two sets ran with different real builder settings (script {builds['script']}, learned {builds['learned']}; null = the R1 stand-in): a difference that comes from the builder is not "
                   "the piece's; if the comparison IS the builder against the stand-in, say so with --builder-vs-standin")
    elif builds["script"] == builds["learned"] and rule.builder_vs_standin:
        out.append(f"--builder-vs-standin was given but both sets ran with the same builder setting ({builds['script']})")
    tables = {label: {json.dumps(g.get("pieces"), sort_keys=True) for g in gs} for label, gs in (("script", script), ("learned", learned))}
    if any(g.get("pieces") is None for g in script + learned):
        out.append("the piece table is not recorded for every game (a result that does not print it is not a result)")
    elif any(len(t) != 1 for t in tables.values()):
        out.append("the games of one executor do not share one piece table: " + ", ".join(label for label, t in tables.items() if len(t) != 1))
    else:
        ts, tl = script[0]["pieces"], learned[0]["pieces"]
        if piece not in ts or piece not in tl:
            out.append(f"piece {piece!r} is not in the games' piece tables")
        else:
            if ts[piece] != "scripted":
                out.append(f"in the script's games the piece {piece!r} is {ts[piece]!r}, not 'scripted'")
            if not str(tl[piece]).startswith("learned:"):
                out.append(f"in the learned games the piece {piece!r} is {tl[piece]!r}, not 'learned:<hash>'")
            other = sorted(k for k in set(ts) | set(tl) if k != piece and ts.get(k) != tl.get(k))
            if other:
                out.append(f"the executors differ in more than one piece ({[piece] + other}): the result cannot be attributed")
    return out

def compare_sets(script: list[dict], learned: list[dict], piece: str, rule: Rule | None = None) -> dict:
    """The replacement test.  -> {"verdict": "win" | "no win" | "no verdict", "reasons": [...], figures...}.

    * ``no verdict``: ``floor_problems`` is not empty.  The figures are still computed and printed, labelled as resting on too little.
    * the conditions of a WIN (rule 7): (a) reliability non-inferior: the lower bound of the bootstrapped reliability difference (learned minus script) is above
      minus ``margin`` (0.05; the earlier Wilson form is printed as a secondary figure); (b) cost non-inferior: the upper bound of the paired ticks difference is
      below ``cost_margin`` of the script's median, and **no (map, job kind) cell the script has is missing in the learned set** (a learned piece that never logs the
      hard kind fails); (c) every guard holds and none is unmeasured (``guards``); and (d) superiority on at least one primary measure: the lower bound of the
      reliability difference is above 0, or the upper bound of the ticks difference is below 0.
    * **rule 5**: ``site_choice`` and ``long_connect`` have no job-level reliability that stands alone.  For them (a), (b) and the primary measures are not used;
      the guards are, and the superiority is on **entities per pack** (the learned mean below the script's by more than one spread), the measure rule 5 names.
    * ``no win`` otherwise, with one reason per failed condition; a learned piece that is non-inferior everywhere but superior nowhere is 'a candidate'."""
    rule = rule or Rule()
    floor = floor_problems(script, learned, piece, rule)
    empty = {"value": None, "reason": "a set is empty"}
    rel = reliability_difference(script, learned, rule) if script and learned else empty
    cost = cost_difference(script, learned, rule) if script and learned else empty
    gd = guards(script, learned, rule) if script and learned else []
    exempt = piece in JOB_LEVEL_EXEMPT
    fails: list[str] = []
    sup: list[str] = []
    if exempt:
        ent = next((r for r in gd if r["name"] == "entities per pack" and r["ok"] is not None), None)
        if ent is not None and ent["learned"] < ent["script"] - (ent["limit"] - ent["script"]):
            sup.append(f"entities per pack {ent['learned']:.4g} against the script's {ent['script']:.4g}, more than one spread lower (rule 5)")
    elif rel.get("value", 1) is None:
        fails.append(f"reliability not measured: {rel['reason']}")
    else:
        if not rel["noninferior"]:
            fails.append(f"reliability: the lower bound of the difference {rel['diff_ci'][0]:+.3f} is not above -{rule.margin:g}")
        if rel["diff_ci"][0] > 0:
            sup.append(f"reliability difference {rel['diff']:+.3f}, lower bound {rel['diff_ci'][0]:+.3f} above 0")
    if not exempt:
        if cost.get("value", 1) is None:
            fails.append(f"cost not measured: {cost['reason']}")
        else:
            if cost["diff_ci"][1] >= cost["limit_ticks"]:
                fails.append(f"cost: the upper bound of the paired ticks difference {cost['diff_ci'][1]:+.0f} is not below {rule.cost_margin:.0%} of the script's median "
                             f"({cost['limit_ticks']:.0f} ticks)")
            if cost["diff_ci"][1] < 0:
                sup.append(f"paired ticks difference {cost['diff_ticks']:+.0f}, upper bound {cost['diff_ci'][1]:+.0f} below 0")
            if cost["cells_missing_learned"]:
                fails.append(f"cost: the learned set has no or too few jobs in {cost['cells_missing_learned']} of {cost['script_cells']} (map, job kind) cells the script has "
                             "(a piece that never logs the hard kind is not compared on it)")
    for r in gd:
        if r["ok"] is None:
            fails.append(f"guard '{r['name']}' not measured (non-inferiority cannot be claimed on what was not measured)")
        elif not r["ok"]:
            fails.append(f"guard '{r['name']}' fails: " + (r.get("note") or f"learned {r['learned']:.4g} against the limit {r['limit']:.4g} (script {r['script']:.4g})"))
    if floor:
        verdict, reasons = "no verdict", floor
    elif fails:
        verdict, reasons = "no win", fails
    elif not sup:
        why = ("entities per pack is not more than one spread lower (rule 5: no job-level measure)" if exempt else
               f"the reliability difference lower bound {rel['diff_ci'][0]:+.3f} is not above 0 and the ticks difference upper bound {cost['diff_ci'][1]:+.0f} is not below 0")
        verdict, reasons = "no win", [f"non-inferior on every measure but superior on none (a candidate: {why})"]
    else:
        verdict, reasons = "win", sup
    return {"verdict": verdict, "reasons": reasons, "piece": piece, "rule": asdict(rule), "reliability": rel, "cost": cost, "guards": gd, "rule5": exempt,
            "audit_rules": {"snapshot_versions": {label: sorted({g.get("rules_version", 1) for g in gs}) for label, gs in (("script", script), ("learned", learned))},
                            "audit_revision": AUDIT_REVISION, "virtual_share_residual": residual_of(script + learned) if script and learned else None,
                            "unmeasured_length": any((g.get("game_hours") or 0.0) > measured_max_hours(g.get("rules_version", 1)) for g in script + learned),
                            "measured_max_hours": min([measured_max_hours(g.get("rules_version", 1)) for g in script + learned] or [MEASURED_MAX_HOURS])},
            "floor_problems": floor, "rests_on": {label: {"games": len(gs), "maps": sorted(str(m) for m in {g["map"] for g in gs}),
                                                         "jobs": sum(len(_jobs(g)) for g in gs), "game_names": [g["name"] for g in gs]}
                                                  for label, gs in (("script", script), ("learned", learned))}}

def format_compare(res: dict) -> str:
    r, c, rule = res["reliability"], res["cost"], res["rule"]
    L = [f"REPLACEMENT TEST of piece {res['piece']!r} (docs/LEARNED_LOGISTICS.md 3.7.1; the rule's numbers are [designed] guesses)", ""]
    for label in ("script", "learned"):
        x = res["rests_on"][label]
        L.append(f"  {label}: {x['games']} games on {len(x['maps'])} maps {x['maps']}, {x['jobs']} jobs (housekeeping jobs not counted)")
    L.append("")
    if res["floor_problems"]:
        L.append("  The figures below rest on too little for a verdict: " + "; ".join(res["floor_problems"]))
    if res.get("rule5"):
        L.append(f"  Rule 5: {res['piece']} has no job-level reliability that stands alone: the job figures below are printed, not used; the guards and entities per pack decide.")
    if r.get("value", 1) is None:
        L.append(f"  reliability (connected, job_eta > {ETA_OK}): {NOT_MEASURED} ({r['reason']})")
    else:
        L.append(f"  reliability (connected, job_eta > {ETA_OK}): script {r['script']:.3f} (Wilson {r['script_wilson'][0]:.3f} to {r['script_wilson'][1]:.3f}, {r['script_jobs']} jobs), "
                 f"learned {r['learned']:.3f} (Wilson {r['learned_wilson'][0]:.3f} to {r['learned_wilson'][1]:.3f}, {r['learned_jobs']} jobs); difference {r['diff']:+.3f}, "
                 f"{rule['conf']:.0%} interval {r['diff_ci'][0]:+.3f} to {r['diff_ci'][1]:+.3f} (two-stage bootstrap over maps and games, {rule['boots']} replicates, seed {rule['seed']})")
        L.append(f"    non-inferior (lower bound above -{rule['margin']:g}): {'yes' if r['noninferior'] else 'NO'}; secondary, the earlier form (learned Wilson lower bound "
                 f"{r['learned_wilson'][0]:.3f} against the script's {r['script']:.3f} minus {rule['wilson_margin']:g}): {'yes' if r['wilson_form_ok'] else 'no'}")
    if c.get("value", 1) is None:
        L.append(f"  job ticks: {NOT_MEASURED} ({c['reason']})")
    else:
        L.append(f"  job ticks, paired difference of the medians per (map, job kind), learned minus script: {c['diff_ticks']:+.1f} ticks over {c['pairs']} pairs "
                 f"({c['cells_left_out']} cells left out, {c['cells_missing_learned']} of the script's {c['script_cells']} cells missing in the learned set), "
                 f"script median {c['script_median_ticks']:.1f}; {rule['conf']:.0%} interval {c['diff_ci'][0]:+.1f} to {c['diff_ci'][1]:+.1f}; "
                 f"limit {rule['cost_margin']:.0%} of the script's median = {c['limit_ticks']:.1f}")
    ar = res.get("audit_rules")
    if ar:
        L.append(f"  audit rules: snapshot versions script {ar['snapshot_versions']['script']}, learned {ar['snapshot_versions']['learned']}; audit revision {ar['audit_revision']}; "
                 f"residual of the virtual share for games of this length: {ar['virtual_share_residual']:.2f} (a difference below it is no evidence; docs/LOGI_EVAL.md 5.1)"
                 + (f"  UNMEASURED LENGTH CLASS: a game is longer than {ar['measured_max_hours']:g} h, the longest the residual was measured on; the threshold is a guess there, not a guard" if ar.get("unmeasured_length") else ""))
    L.append("  guards:")
    for g in res["guards"]:
        if g["ok"] is None:
            L.append(f"    {g['name']}: {NOT_MEASURED}")
        elif g["mode"] in ("audit", "milestone"):
            figs = "" if g["mode"] == "audit" else f"script {_f(g['script'])}, learned {_f(g['learned'])}, limit {_f(g['limit'])}; "
            L.append(f"    {g['name']}: {figs}{g['note']}: {'ok' if g['ok'] else 'FAILS'}")
        else:
            L.append(f"    {g['name']}: script {g['script']:.4g}, learned {g['learned']:.4g}, limit {g['limit']:.4g}: {'ok' if g['ok'] else 'FAILS'}" + (f" ({g['note']})" if g.get("note") else ""))
    L += ["", f"  VERDICT: {res['verdict'].upper()}"] + [f"    {x}" for x in res["reasons"]]
    return "\n".join(L)


def _f(x):
    return "none" if x is None else f"{x:.4g}"

def _expand(pats: list[str]) -> list[Path]:
    return [Path(p) for pat in pats for p in (sorted(glob.glob(pat)) or [pat])]


def main() -> int:
    d = Rule()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--piece", required=True, help="the one row of the piece table that differs between the sets")
    ap.add_argument("--script", nargs="+", required=True, help="traces (globs allowed) of the games with the piece scripted")
    ap.add_argument("--learned", nargs="+", required=True, help="traces of the games with the piece learned")
    for f in ("min_jobs", "min_maps", "min_games", "boots", "seed", "min_jobs_per_cell"):
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(d, f))
    for f in ("margin", "wilson_margin", "spent_tol", "failed_tol", "job_eta_floor", "cost_margin", "eta_floor", "spread_k", "conf"):
        ap.add_argument("--" + f.replace("_", "-"), type=float, default=getattr(d, f))
    ap.add_argument("--enemies", default=d.enemies)
    ap.add_argument("--builder-vs-standin", action="store_true", help="the comparison is explicitly the real builder against the R1 stand-in: the sets may differ in the builder setting")
    ap.add_argument("--json", default=None, help="write the result as json")
    a = ap.parse_args()
    rule = Rule(**{f: getattr(a, f) for f in asdict(d)})
    sets, refused = {}, []
    for label in ("script", "learned"):
        sets[label] = []
        for p in _expand(getattr(a, label)):
            try:
                sets[label].append(load_for_compare(p))
            except (UnknownFingerprint, ValueError, OSError) as e:
                refused.append(f"{p.name}: {e}")
    if refused:
        print("REFUSED (no verdict from a set with a hole):\n" + "\n".join(f"  {x}" for x in refused), file=sys.stderr)
        return 2
    res = compare_sets(sets["script"], sets["learned"], a.piece, rule)
    print(format_compare(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))
    return {"win": 0, "no win": 1, "no verdict": 3}[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())