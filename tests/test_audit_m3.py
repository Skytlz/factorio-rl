"""Snapshot version 3: the mod measures what the machines hold (docs/LOGI_EVAL.md 5.6).  Pure: synthetic traces from the simulator, no Factorio.

Every rule here has a forged trace that the version 2 rules pass and the version 3 rules refuse (the forger of tests/forger_p3.py at the rules' minimum), and the mutation
of each rule is killed by its test (the mutation checks are in the pull request)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factorio_rl.trace as T
from factorio_rl.trace import audit_counters, audit_coverage, check_trace_numbers, rules_version
from forger_p3 import forge, inflate_evidence
from test_audit_a4 import _snaps, _with_pair
from test_audit_p3 import dflt  # noqa: F401  (fixture)
from test_trace import _honest


def _v3(tr, held=None, fluid=None, real=None, real_in=None, real_out=None):
    """The trace as the version 3 recorder writes it: every snapshot carries the mod's measurement (here: the same contents all game long)."""
    out = copy.deepcopy(tr)
    for s in _snaps(out):
        s["evidence"] = {"lua_version": T.EVIDENCE_LUA_VERSION, "t": s["t"], "held": dict(held or {}), "held_fluid": dict(fluid or {}), "real": dict(real or {}), "real_in": dict((real if real_in is None else real_in) or {}), "real_out": dict((real if real_out is None else real_out) or {})}
    out.meta["snapshot_version"] = 3
    return out


def test_a_genuine_version_3_game_passes_and_says_version_3(dflt):
    spec, tr = dflt
    v3 = _v3(tr)
    assert rules_version(v3) == 3 and rules_version(tr) == 2  # the evidence without the stamp, or the stamp without the evidence, is not version 3
    assert audit_counters(spec, v3, _honest(v3, spec)) == []
    stamp_only = copy.deepcopy(v3)
    for s in _snaps(stamp_only):
        s.pop("evidence")
    assert rules_version(stamp_only) == 2
    evidence_only = copy.deepcopy(v3)
    evidence_only.meta["snapshot_version"] = 2
    assert rules_version(evidence_only) == 2


def test_the_measured_output_slots_replace_the_stack_bound_in_the_removal_floor(dflt):
    spec, tr = dflt
    honest = _honest(tr, spec)
    forged = forge(spec, tr, honest, None, rules="new")  # the cheapest removals the version 2 rules accept: all but the stack bound stays hidden
    assert audit_counters(spec, tr, forged) == []  # version 2 passes it
    v3 = _v3(tr)  # but the mod measured empty output slots all game long
    probs = audit_counters(spec, v3, forged)
    assert any("daemon removed only" in p for p in probs), probs
    # a game whose slots really held that much cannot exist beyond the stack bound; the honest version 3 forger (the cheapest removals the version 3 rules accept) passes its own rules
    assert audit_counters(spec, v3, forge(spec, v3, honest, None, rules="new")) == []


def test_the_measured_fluid_boxes_replace_the_volume_bound_in_the_balance(dflt):
    spec, tr = dflt
    tr = _with_pair(tr, spec)  # 50 machines of each kind that makes or uses water: the volume bound alone is 665 400, which hides any mismatch
    honest = _honest(tr, spec)
    lie = copy.deepcopy(honest)
    for r in lie:
        d = r["path"]["water"]
        d["daemon_inserted"], d["daemon_removed"] = 0.0, 0.5 * d["produced"]  # made-minus-removed and consumed-minus-inserted do not agree
    assert not any("fluid boxes hold" in p for p in audit_counters(spec, tr, lie))  # version 2: inside the volume bound
    probs = audit_counters(spec, _v3(tr), lie)  # the mod measured empty fluid boxes
    assert any("water" in p and "fluid boxes hold" in p for p in probs), probs


def test_a_version_3_stamp_needs_the_evidence_in_every_snapshot(dflt):
    spec, tr = dflt
    v3 = _v3(tr)
    good = _honest(v3, spec)
    cut = copy.deepcopy(v3)
    cut.steps[3]["after"].pop("evidence")
    assert any("snapshot_version 3" in p and "no evidence" in p for p in audit_counters(spec, cut, good))
    old = copy.deepcopy(v3)
    old.steps[3]["after"]["evidence"]["lua_version"] = 0  # a format this reader does not know
    with pytest.raises(ValueError, match="lua_version 0"):  # refused, not compared (the mod's other format is not audited with these rules)
        audit_counters(spec, old, good)


def test_evidence_with_a_nan_a_negative_or_no_table_is_refused_not_compared(dflt):
    spec, tr = dflt
    for mutate in (lambda e: e["held"].update({"iron-plate": float("nan")}), lambda e: e["held"].update({"iron-plate": -1.0}),
                   lambda e: e.update({"held_fluid": None}), lambda e: e.update({"lua_version": "1"})):
        bad = _v3(tr)
        mutate(bad.steps[len(bad.steps) // 2]["after"]["evidence"])
        with pytest.raises(ValueError, match="evidence"):
            check_trace_numbers(bad)


def test_real_moves_beyond_what_the_mod_measured_are_refused(dflt):
    """The counters file says the cells moved plates; version 2 takes the word, version 3 has the mod's own cumulative count."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    lie = copy.deepcopy(honest)
    for rec in lie:
        rec["real_moves"] = {"iron-plate": 5000.0}
    v2 = audit_counters(spec, tr, lie)
    v3 = audit_counters(spec, _v3(tr), lie)
    assert not any("real_moves" in p and "measured" in p for p in v2)
    assert any("real_moves 5000" in p and "measured" in p for p in v3), v3
    assert not any("measured" in p and "real_moves" in p for p in audit_counters(spec, _v3(tr, real={"iron-plate": 5000.0}), lie))


def test_version_3_demands_98_percent_of_the_removals_not_95(dflt):
    """A forgery 5 items under version 3's floor (98 % of what the machines made, less the 100 of slack): version 2's 95 % floor lets it through, version 3's does not."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    cut = copy.deepcopy(honest)
    n_cut = 0
    for rec in cut:
        for it, d in rec["path"].items():
            if d.get("daemon_removed", 0.0) > 1000.0 and not spec.is_fluid[spec.item_index[it]]:
                d["daemon_removed"] = 0.98 * d["daemon_removed"] - T.COUNT_ABS - 5.0  # 5 items under the version 3 floor, above the version 2 one
                n_cut += 1
    assert n_cut
    v2 = audit_counters(spec, tr, cut)
    v3 = audit_counters(spec, _v3(tr), cut)
    assert not any("daemon removed only" in p for p in v2), v2
    assert any("daemon removed only" in p for p in v3), v3


def test_the_version_3_residual_table_is_for_verified_evidence_only():
    assert T.residual_virtual_share(1.0) == 0.45 and T.residual_virtual_share(8.0) == 0.30
    assert T.residual_virtual_share(1.0, 3) == 0.45 and T.residual_virtual_share(8.0, 3, False) == 0.30  # unverified evidence: the version 2 table
    assert T.residual_virtual_share(1.0, 3, True) == T.RESIDUAL_VIRTUAL_SHARE_V3[0][1] and T.residual_virtual_share(1.0, 2, True) == 0.45


def test_what_the_cells_delivered_and_what_they_took_out_are_measured_apart():
    """Version 2 credits the cells' whole real_moves to both sides; version 3 credits each side with what the mod measured on that side."""
    import tempfile
    from pathlib import Path
    from test_audit_a4 import _cells_of, _flow, _logi, _short_trace
    spec = _logi()
    tr, _ = _short_trace(Path(tempfile.mkdtemp()), spec, hours=0.6)
    forged = _flow(_honest(tr, spec), hide=True)  # the daemon's moves hidden behind real_moves
    jobs = _cells_of(tr, spec)
    big = {it: 1e9 for it in spec.items}
    assert audit_coverage(spec, tr, forged, jobs=jobs) == []  # version 2 takes it
    assert audit_coverage(spec, _v3(tr, real=big), forged, jobs=jobs) == []  # the cells measured as moving everything both ways: the same
    out_0 = audit_coverage(spec, _v3(tr, real=big, real_out={}), forged, jobs=jobs)
    in_0 = audit_coverage(spec, _v3(tr, real=big, real_in={}), forged, jobs=jobs)
    assert any("daemon removed only" in p for p in out_0), out_0
    assert any("daemon put in" in p for p in in_0), in_0


# ---------------------------------------------------------------------------------------------- the mod's own log (item 2 of the review)
def _chain(recs):
    """The mod's log text for records (what scripts/macro_log.lua writes): ``<sha256 hex> <json>`` lines, each hash over the previous hash and the json."""
    import hashlib
    import json

    prev, out = "0" * 64, []
    for r in recs:
        body = json.dumps(r, separators=(",", ":"))
        prev = hashlib.sha256((prev + body).encode()).hexdigest()
        out.append(f"{prev} {body}")
    return "\n".join(out) + "\n"


def _modlog_records(spec, tr):
    """What the mod would have logged for this trace: a start line, the evidence of the start snapshot, then for every decision the action it ran and the evidence after it."""
    back = {spec.describe_action(a): spec.decode_action(a) for a in range(spec.n_actions)}
    recs = [{"k": "start", "v": T.MODLOG_FORMAT, "tick": 0, "t": 0}]
    snaps = [tr.start] + [s["after"] for s in tr.steps]
    ends = [float(s["t"]) for s in snaps]
    recs.append({"k": "evidence", **tr.start["evidence"], "tick": 0})
    for i, st in enumerate(tr.steps):
        verb, arg = back[st["action"] if st.get("valid", True) else spec.describe_action(spec.A_WAIT)]
        recs.append({"k": "action", "v": verb, "arg": arg, "ok": True, "t": ends[i], "tick": int(ends[i] * 60)})
        recs.append({"k": "evidence", **st["after"]["evidence"], "tick": int(ends[i + 1] * 60)})
    return recs


def _logged(spec, tr, **kw):
    v3 = _v3(tr, **kw)
    return v3, _chain(_modlog_records(spec, v3))


def test_a_trace_that_agrees_with_the_mod_log_is_verified(dflt):
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    assert T.audit_modlog(spec, v3, log) == [] and T.evidence_verified(spec, v3, log)
    assert audit_counters(spec, v3, _honest(v3, spec), modlog=log) == []
    assert not T.evidence_verified(spec, v3, None)  # version 3 without the log: unverified evidence
    assert T.residual_virtual_share(1.0, 3, True) == T.RESIDUAL_VIRTUAL_SHARE_V3[0][1]
    assert T.residual_virtual_share(1.0, 3, False) == T.residual_virtual_share(1.0, 2) == 0.45  # unverified: the version 2 table
    assert T.residual_virtual_share(8.0, 3, False) == 0.30


def test_the_mod_log_refuses_a_dropped_changed_or_inserted_line(dflt):
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    lines = log.splitlines()
    for bad in (lines[:5] + lines[6:], lines[:5] + [lines[5].replace('"t":', '"t":1')] + lines[6:], lines[:5] + [lines[4]] + lines[5:]):
        probs = T.audit_modlog(spec, v3, "\n".join(bad) + "\n")
        assert probs and "broken at line" in probs[0], probs
    assert any("actions but the trace has" in p for p in T.audit_modlog(spec, v3, "\n".join(lines[:-2]) + "\n"))


def test_an_executor_that_misreports_its_decisions_is_caught_by_the_mod_log(dflt):
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    lie = copy.deepcopy(v3)
    other = next(spec.describe_action(a) for a in range(spec.n_actions) if spec.describe_action(a) != lie.steps[3]["action"] and lie.steps[3].get("valid", True))
    lie.steps[3]["action"] = other  # the trace says another action than the mod ran (the log is the mod's and chained correctly)
    assert any("decision 3: the trace says" in p for p in T.audit_modlog(spec, lie, log))
    late = copy.deepcopy(v3)
    late.steps[4]["after"]["t"] = late.steps[4]["after"]["t"] + 500.0
    assert any("decision 5" in p and "began" in p for p in T.audit_modlog(spec, late, log))


def test_forged_evidence_passes_the_counters_audit_alone_but_not_the_mod_log(dflt):
    """The reviewer's forger: the evidence rewritten to the version 2 bounds.  Without the mod's log the version 3 audit passes it with no problem (every
    rule is a minimum of the measurement and the version 2 bound): that is the result.  The mod's log, which that forger cannot reach, refuses it."""
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    honest = _honest(v3, spec)
    fev = inflate_evidence(spec, v3)
    forged = forge(spec, fev, honest, None, rules="new")
    assert audit_counters(spec, fev, forged) == []  # passes today without the log
    assert not T.evidence_verified(spec, fev, None)  # ... and is unverified: the version 2 thresholds apply to it
    assert any("evidence in the trace" in p for p in T.audit_modlog(spec, fev, log))  # with the log: refused
    assert any("evidence in the trace" in p for p in audit_counters(spec, fev, forged, modlog=log))
    # the forgery hides as much as version 2 let it: the gap is the version 2 one, not the genuine evidence's
    import importlib.util

    s = importlib.util.spec_from_file_location("le_m3", Path(__file__).resolve().parents[1] / "scripts" / "logi_eval.py")
    le = importlib.util.module_from_spec(s)
    sys.modules["le_m3"] = le
    s.loader.exec_module(le)
    genuine_forged = forge(spec, v3, honest, None, rules="new")
    gap_genuine = le.virtual_share(spec, honest, None, v3)["virtual"] - le.virtual_share(spec, genuine_forged, None, v3)["virtual"]
    gap_forged = le.virtual_share(spec, honest, None, fev)["virtual"] - le.virtual_share(spec, forged, None, fev)["virtual"]
    assert gap_forged > gap_genuine + 0.01, (gap_forged, gap_genuine)


def test_a_log_or_evidence_of_a_format_the_reader_does_not_know_is_refused(dflt):
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    future = copy.deepcopy(v3)
    for s in _snaps(future):
        s["evidence"]["lua_version"] = T.EVIDENCE_LUA_VERSION + 1
    with pytest.raises(ValueError, match="knows only the format of lua_version"):
        check_trace_numbers(future)
    old = copy.deepcopy(v3)
    old.start["evidence"]["lua_version"] = 1  # the early development format
    with pytest.raises(ValueError, match="lua_version 1"):
        check_trace_numbers(old)
    recs = _modlog_records(spec, v3)
    recs[0]["v"] = T.MODLOG_FORMAT + 1
    assert any("format" in p for p in T.audit_modlog(spec, v3, _chain(recs)))
    recs = _modlog_records(spec, v3)
    recs[1]["lua_version"] = T.EVIDENCE_LUA_VERSION + 1
    assert any("lua_version" in p for p in T.audit_modlog(spec, v3, _chain(recs)))


def test_the_rules_use_the_evidence_of_the_snapshots_around_the_report(dflt):
    """Which snapshots' evidence the removal floor reads: the one at or before and the one at or after the report, not the start snapshot (a mutation that read the
    start snapshot survived before this test)."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    held = {it: 1e6 for it in spec.items if not spec.is_fluid[spec.item_index[it]]}
    full = _v3(tr, held=held)  # the mod measured full slots all game long: the forged removals at the version 3 minimum for it
    forged = forge(spec, full, honest, None, rules="new")
    assert audit_counters(spec, full, forged) == []
    no_start = copy.deepcopy(full)
    no_start.start["evidence"]["held"] = {}  # the start snapshot says empty: the reports are later, the rule does not read it
    assert audit_counters(spec, no_start, forged) == []
    only_start = copy.deepcopy(full)
    for s in _snaps(only_start)[1:]:
        s["evidence"]["held"] = {}  # empty slots around every report: the forged removals are refused, whatever the start snapshot says
    assert any("daemon removed only" in p for p in audit_counters(spec, only_start, forged))


def test_an_untraced_backend_makes_no_evidence_call_and_a_recording_one_makes_one_per_env():
    """Item 8: training and other untraced use pay nothing; ``RealConfig.record_log`` (play.py sets it) turns the evidence on."""
    import types

    from factorio_rl.envs.real_backend import RealBackend, RealConfig

    calls = []

    class Inst:
        def call(self, op, **kw):
            calls.append(op)
            return {"lua_version": T.EVIDENCE_LUA_VERSION}

    be = RealBackend.__new__(RealBackend)
    be.instances = [Inst(), Inst()]
    be._raw_obs = lambda: types.SimpleNamespace()
    be.cfg = RealConfig()
    r = be.raw()
    assert calls == [] and getattr(r, "evidence", None) is None and RealConfig().record_log is False
    be.cfg = RealConfig(record_log=True)
    r = be.raw()
    assert calls == ["macro_evidence", "macro_evidence"] and len(r.evidence) == 2
