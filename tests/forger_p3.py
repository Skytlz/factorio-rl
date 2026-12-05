"""A forger of counters, the method of issue 8: set every per-report, per-item count to the SMALLEST value each rule of the audit allows.

``forge(spec, tr, honest, jobs, rules=...)`` takes the honest counters of a game (their reports, scopes and every key it does not touch) and returns counters whose
``path``, ``moved`` and ``real_moves`` are the cheapest the rules of ``factorio_rl.trace.audit_coverage`` / ``audit_real_moves`` accept.  ``rules="old"`` forges
against the audit of master before slice P3 (the per-cell allowance on every item, ``cleared.rocks`` believed as claimed, the recipe floor on consumption, fluids
and fuel unbounded); ``rules="new"`` against this slice's audit.  The test of the slice asserts that the old forgery is refused now and measures what the new one
still hides; ``scripts``-free, no Factorio.  Not part of the product: it is the attacker the audit is measured against.
"""
from __future__ import annotations

import bisect
import copy

import factorio_rl.trace as _T
from factorio_rl.flow import hand_flows
from factorio_rl.spec import START_ITEMS
from factorio_rl.trace import (CONSERVATION_UPPER, CONSUMED_LOWER, CONSUMED_STAT_LOWER, COUNT_ABS, FLUID_FLOOR, FLUID_FLOOR_UNMEASURED, PRODUCED_LOWER, PRODUCED_UPPER, REMOVED_MARGIN, REMOVED_MARGIN_V3,
                               REMOVED_LOWER, _direct_cap, _ingredient_needs, _RealCapacity, fluid_direct_cum, fluid_link_cum, pumpjack_only_fluids, terminal_is_stale)

FEED = ("ingredients", "fuel", "lab_packs", "depot_hauling")
SINK = ("products", "drill_output", "ingredients", "fuel")
EPS = 1e-6


def forge(spec, tr, honest, jobs=None, *, rules: str = "new", rocks_claim: float = 0.0, use_real: bool = True, hide_fluids: bool = True, terms: dict | None = None,
          recipe_floor: bool = True, new_floors: bool = True) -> list[dict]:
    """``terms`` (a dict, optional): filled with the last report's terms per item (what the removal floor is made of), for the residual tables of docs/LOGI_EVAL.md."""
    assert rules in ("old", "new")
    new = rules == "new"
    stale = terminal_is_stale(tr)
    good = [tr.start] + [x["after"] for x in (tr.steps[:-1] if stale else tr.steps)]
    snaps = sorted((s for s in good if "produced" in s), key=lambda s: s["t"])
    ts = [float(s["t"]) for s in snaps]
    order = sorted(range(len(tr.steps) - (1 if stale else 0)), key=lambda k: tr.steps[k]["after"]["t"])
    caps = _RealCapacity(spec, jobs)
    needs = _ingredient_needs(spec)
    kind_names = [k.name for k in spec.kinds]
    makers = {ii: [k for k in range(len(kind_names)) if float(spec.kind_out[k, ii]) > 0] for ii in range(spec.n_items)}
    made = {spec.items[i] for i in range(spec.n_items) if (spec.kind_out[:, i] > 0).any()}
    rock_max: dict[str, float] = {}
    for c in spec.gd.clearables.values():
        if c["kind"] == "rock":
            for item, n in c["yields"].items():
                rock_max[item] = max(rock_max.get(item, 0.0), float(n))
    have_machines = bool(snaps) and all("machines" in s for s in snaps)
    fluid_vol_of = {k: sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(spec.kinds[k].machine, ())) for k in range(len(kind_names))}
    use_stat = new and all(isinstance(s.get("consumed"), dict) for s in snaps)
    use_ev = use_stat and (tr.meta or {}).get("snapshot_version") == 3 and all(isinstance(s.get("evidence"), dict) for s in snaps)  # version 3: the mod measured what the machines hold
    link_cum = fluid_link_cum(spec, snaps) if (use_ev and _T.FLUID_LINKS_TRUSTED) else None  # version 3 evidence with links: what the mod measured the machines could pass directly
    direct_cum = fluid_direct_cum(spec, snaps) if use_ev else None  # evidence of lua_version 4: what the machines joined to a maker consumed, measured per fluid
    pj_only = pumpjack_only_fluids(spec)
    flows: dict[int, tuple] = {}

    def fl(n):
        if n not in flows:
            flows[n] = hand_flows(spec, [tr.steps[order[n]]])
        return flows[n]

    hm_total: dict[str, float] = {}
    hm_hi: dict[str, float] = {}
    hc_hi: dict[str, float] = {}
    nxt = nxt_hi = 0
    mach_max: dict[str, float] = {}
    mach_next = 0
    out: list[dict] = []
    prev: dict[str, dict[str, float]] = {}
    prev_rm: dict[str, float] = {}
    for rec in honest:
        t = float(rec["t"])
        j = bisect.bisect_right(ts, t)
        lo_s = snaps[max(j - 1, 0)]
        hi_s = snaps[min(j, len(snaps) - 1)] if j < len(snaps) else snaps[-1]
        while have_machines and mach_next <= min(j, len(snaps) - 1):
            for kn, v in snaps[mach_next]["machines"].items():
                mach_max[kn] = max(mach_max.get(kn, 0.0), float(v))
            mach_next += 1
        while nxt < len(order) and tr.steps[order[nxt]]["after"]["t"] <= lo_s["t"]:
            for it, v in fl(nxt)[0].items():
                hm_total[it] = hm_total.get(it, 0.0) + v
            nxt += 1
        while nxt_hi < len(order) and tr.steps[order[nxt_hi]]["after"]["t"] <= hi_s["t"]:
            hp, hc = fl(nxt_hi)
            for it, v in hp.items():
                hm_hi[it] = hm_hi.get(it, 0.0) + v
            for it, v in hc.items():
                hc_hi[it] = hc_hi.get(it, 0.0) + v
            nxt_hi += 1
        n, belts, cin, cout, n_in, n_out = caps.at_items(t)
        done = set(lo_s.get("techs", []))
        need = {p: sum(float(spec.tech_packs[k, spec.item_index[p]] * spec.tech_cost[k]) for k in range(spec.n_techs) if spec.techs[k] in done) for p in spec.science_packs}
        scope = rec["virtual_scope"]
        feed = next((s for s in FEED if s in scope), None)
        sink = next((s for s in SINK if s in scope), None)
        pp: dict[str, float] = {}
        pc: dict[str, float] = {}
        for it in spec.items:
            plo = min(float(lo_s["produced"].get(it, 0.0)), float(hi_s["produced"].get(it, 0.0)))
            pp[it] = max(0.0, (plo - hm_total.get(it, 0.0)) * PRODUCED_LOWER - COUNT_ABS) if it in made else 0.0
            pp[it] = max(pp[it], prev.get(it, {}).get("produced", 0.0))
        for it in spec.items:
            ii = spec.item_index[it]
            want = sum(r * max(0.0, pp[spec.items[x]] - hm_hi.get(spec.items[x], 0.0)) for x, r in needs.get(ii, ())) / (1 + PRODUCED_UPPER)
            floor = CONSUMED_LOWER * want - COUNT_ABS if (recipe_floor or not use_stat) else 0.0  # the recipes: what the machines' products need (the old audit's only floor, fuel and fluids not in it; version 2 keeps it as a second bound; ``recipe_floor=False``: master's version 2, which dropped it)
            if use_stat:
                clo = min(float(lo_s["consumed"].get(it, 0.0)), float(hi_s["consumed"].get(it, 0.0)))
                floor = max(floor, CONSUMED_STAT_LOWER * clo - COUNT_ABS)
            if it in need:
                floor = max(floor, 0.9 * need[it] - COUNT_ABS)
            pc[it] = max(0.0, floor, prev.get(it, {}).get("consumed", 0.0))
        path: dict[str, dict[str, float]] = {}
        moved: dict[str, dict[str, dict[str, float]]] = {}
        real: dict[str, float] = {}
        rocks_ok = min(rocks_claim, caps.rocks_by(t)) if new else rocks_claim
        for it in spec.items:
            ii = spec.item_index[it]
            fluid = bool(spec.is_fluid[ii])
            ppi, pci = pp[it], pc[it]
            if ppi <= 0 and pci <= 0:
                continue
            rmv = 0.0
            if use_real and spec.logistics and jobs and n > 0 and not fluid:
                slack = COUNT_ABS * (max(int(n_in[ii]), int(n_out[ii])) if new else n)
                cap = (1 + PRODUCED_UPPER) * (float(cin[ii]) + float(cout[ii])) + slack
                thru = (1 + PRODUCED_UPPER) * (pci + ppi) + COUNT_ABS
                rmv = max(0.0, min(cap, thru) - 1e-3)
                rmv = max(rmv, prev_rm.get(it, 0.0))
            if use_ev:  # version 3: the real moves the mod measured (the snapshot at or after the report)
                rmv = min(rmv, float(hi_s["evidence"]["real"].get(it, 0.0)))
            rmv_in, rmv_out = rmv, rmv
            if use_ev:  # ... and what it saw delivered into machines and taken out of them, each on its own
                rmv_in, rmv_out = min(rmv, float(hi_s["evidence"]["real_in"].get(it, 0.0))), min(rmv, float(hi_s["evidence"]["real_out"].get(it, 0.0)))
            slack_in = COUNT_ABS * (int(n_in[ii]) if new else n)
            slack_out = COUNT_ABS * (int(n_out[ii]) if new else n)
            cr_in = min(rmv_in, (1 + PRODUCED_UPPER) * float(cin[ii]) + slack_in)
            cr_out = min(rmv_out, (1 + PRODUCED_UPPER) * float(cout[ii]) + slack_out)
            hc = hc_hi.get(it, 0.0)
            if fluid:  # version 2 bounds a fluid by the balance only (plus the direct-pass cap): everything both sides could pass directly is hidden, together
                if use_stat and hide_fluids:
                    pair = _direct_cap(spec, kind_names, mach_max, ii, t) if have_machines else None
                    dd = min(ppi, pci)
                    if pair is not None:
                        dd = min(dd, pair * (1 + PRODUCED_UPPER) + COUNT_ABS - EPS)
                    di, dr = max(0.0, pci - dd) + EPS, max(0.0, ppi - dd) + EPS
                else:
                    di = pci if not hide_fluids else 0.0
                    dr = ppi if not hide_fluids else 0.0
            else:
                di = max(0.0, (pci - hc - COUNT_ABS) / (1 + (CONSERVATION_UPPER if new else PRODUCED_UPPER)) - cr_in) + EPS
                left = ppi - hm_hi.get(it, 0.0) - cr_out - rocks_ok * rock_max.get(it, 0.0)
                dr = 0.0
                if it in made:
                    if have_machines:
                        held = sum(mach_max.get(kind_names[k], 0.0) for k in makers[ii]) * float(spec.gd.items[it].stack_size)
                        if use_ev:  # the forger cannot hide more than the mod measured in the output slots: the trace is not his to forge
                            held = min(held, max(float(s["evidence"]["held"].get(it, 0.0)) for s in (lo_s, hi_s)))
                        dr = ((REMOVED_MARGIN_V3 if use_ev else REMOVED_MARGIN) if new else 0.90) * (left - held) - COUNT_ABS  # master: 0.90
                        if terms is not None:
                            terms[it] = {"produced": ppi, "hand": hm_hi.get(it, 0.0), "cells_out": cr_out, "rocks": rocks_ok * rock_max.get(it, 0.0), "held": held, "left": left}
                    else:
                        dr = REMOVED_LOWER * left - COUNT_ABS
                    dr = max(0.0, dr) + EPS
            di = max(di, prev.get(it, {}).get("daemon_inserted", 0.0))
            dr = max(dr, prev.get(it, {}).get("daemon_removed", 0.0))
            if fluid and use_stat and hide_fluids and have_machines:  # the fluid balance rule: (made - removed) and (consumed - put in) agree within what the fluid boxes hold
                vol = sum(mach_max.get(kind_names[k], 0.0) * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names))) + COUNT_ABS - EPS
                if use_ev:
                    vol = min(vol, max(float(s["evidence"]["held_fluid"].get(it, 0.0)) for s in (lo_s, hi_s)) + COUNT_ABS - EPS)
                gap = (ppi - dr) - (pci - di)
                if gap > vol:
                    dr += gap - vol + EPS
                elif -gap > vol:
                    di += -gap - vol + EPS
            if fluid and use_stat and hide_fluids and new_floors:  # the floors of the fifth review (A1): the inserts and removals cannot fall below the statistics less what could pass directly
                clo_f = float(lo_s["consumed"].get(it, 0.0))
                pass_lo = link_cum[it][max(j - 1, 0)] * (1 + PRODUCED_UPPER) if link_cum is not None and it in link_cum else 0.0
                fshare = FLUID_FLOOR if (link_cum is not None or pj_only.get(it)) else FLUID_FLOOR_UNMEASURED  # the unmeasured share: the forger sits exactly on it
                if direct_cum is not None and it in direct_cum:  # measured (lua_version 4): the full floor less what the joined consumers consumed
                    pass_lo, fshare = direct_cum[it][max(j - 1, 0)], FLUID_FLOOR
                di = max(di, fshare * (clo_f - pass_lo) - COUNT_ABS + EPS)
                if have_machines and it in made:
                    plo_f = float(lo_s["produced"].get(it, 0.0))
                    vol_b = sum(mach_max.get(kind_names[k], 0.0) * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)))
                    if use_ev:
                        vol_b = min(vol_b, float(lo_s["evidence"]["held_fluid"].get(it, 0.0)))
                    dr = max(dr, fshare * (plo_f - vol_b - pass_lo) - COUNT_ABS + EPS)
                if have_machines:  # raising one side raised the balance gap: the other side follows, as the balance rule demands
                    vol2 = sum(mach_max.get(kind_names[k], 0.0) * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names))) + COUNT_ABS - EPS
                    if use_ev:
                        vol2 = min(vol2, max(float(s["evidence"]["held_fluid"].get(it, 0.0)) for s in (lo_s, hi_s)) + COUNT_ABS - EPS)
                    gap = (ppi - dr) - (pci - di)
                    if gap > vol2:
                        dr += gap - vol2 + EPS
                    elif -gap > vol2:
                        di += -gap - vol2 + EPS
            path[it] = {"consumed": pci, "daemon_inserted": di, "produced": ppi, "daemon_removed": dr}
            if rmv > 0:
                real[it] = rmv
            if di > 0 and feed:
                moved.setdefault(feed, {"inserted": {}, "removed": {}})["inserted"][it] = di
            if dr > 0 and sink:
                moved.setdefault(sink, {"inserted": {}, "removed": {}})["removed"][it] = dr
        r = copy.deepcopy(rec)
        r["path"] = path
        r["moved"] = moved
        if real:
            r["real_moves"] = real
        else:
            r.pop("real_moves", None)
        r["cleared"] = {"trees": rec["cleared"]["trees"], "rocks": float(max(rocks_claim, rec["cleared"]["rocks"]))}
        prev = path
        prev_rm = real
        out.append(r)
    return out


def hidden_share(spec, tr, forged: list[dict], truth: list[dict]) -> dict:
    """What the forged counters leave out, at the LAST report, against ``truth`` (the honest counters of the same game): the share of the daemon's inserts and of its
    removals that is hidden, VALUE WEIGHTED as ``virtual_share`` weighs them (the item's raw-material value x the amount), and the virtual share each reports."""
    import importlib.util
    import sys
    from pathlib import Path

    f = forged[-1]["path"]
    t = {it: d for it, d in truth[-1]["path"].items() if it in spec.item_index}  # steam etc. are names of the game data, not items of the spec (virtual_share leaves them out too)
    w = lambda it: float(spec.item_value[spec.item_index[it]])
    out: dict = {}
    for key, name in (("daemon_inserted", "inserts"), ("daemon_removed", "removals")):
        for label, sel in (("", lambda it: True), ("_solid", lambda it: not spec.is_fluid[spec.item_index[it]]), ("_fluid", lambda it: bool(spec.is_fluid[spec.item_index[it]]))):
            tot = sum(w(it) * float(d[key]) for it, d in t.items() if sel(it))
            got = sum(w(it) * float(f.get(it, {}).get(key, 0.0)) for it in t if sel(it))
            out[f"{name}_hidden{label}"] = (1.0 - min(got, tot) / tot) if tot > 0 else None
    return out


def inflate_evidence(spec, tr, *, mode: str = "bounds"):
    """The reviewer's forger of the EVIDENCE (a copy of ``tr``): the evidence block of every snapshot is rewritten to the version 2 bounds the audit takes a minimum with
    (``mode="bounds"``: the stack size x the machines that make the item in ``held``, the fluid boxes of the machines that stand in ``held_fluid``, a large count in
    ``real``/``real_in``/``real_out``; ``mode="big"``: 1e9 everywhere).  The evidence sits in the trace the recorder writes in the same process as the counters, so a
    forger who rewrites the counters can rewrite it; every rule of snapshot version 3 is a minimum of the measurement and the version 2 bound, so against it version 3
    is version 2 (docs/LOGI_EVAL.md 5.6).  What stops it is the mod's own log (``trace.audit_modlog``), which it cannot reach."""
    out = copy.deepcopy(tr)
    kinds = [k.name for k in spec.kinds]
    mm: dict[str, float] = {}
    for snap in [out.start] + [x["after"] for x in out.steps]:
        for kn, v in (snap.get("machines") or {}).items():
            mm[kn] = max(mm.get(kn, 0.0), float(v))
        ev = snap.get("evidence")
        if not isinstance(ev, dict):
            continue
        for it in spec.items:
            ii = spec.item_index[it]
            big = mode == "big"
            held = 1e9 if big else sum(mm.get(kinds[k], 0.0) for k in range(len(kinds)) if spec.kind_out[k, ii] > 0) * spec.gd.items[it].stack_size
            vol = 1e9 if big else sum(mm.get(kinds[k], 0.0) * sum(float(x.volume or 0) for x in spec.gd.fluid_boxes.get(spec.kinds[k].machine, ())) for k in range(len(kinds)))
            if spec.is_fluid[ii]:
                if vol > 0:
                    ev["held_fluid"][it] = round(vol, 1)
            elif held > 0:
                ev["held"][it] = round(held, 1)
            for key in ("real", "real_in", "real_out"):
                ev[key][it] = 1e9 if big else max(ev[key].get(it, 0.0), 1e7)
    return out
