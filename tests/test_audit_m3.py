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
from forger_p3 import forge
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
    assert any("no evidence" in p for p in audit_counters(spec, old, good))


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


def test_version_3_demands_99_percent_of_the_removals_not_95(dflt):
    """3 % of what the machines left is unaccounted: version 2's 95 % floor lets it through, version 3's 99 % (the slots are measured) does not."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    cut = copy.deepcopy(honest)
    n_cut = 0
    for rec in cut:
        for it, d in rec["path"].items():
            if d.get("daemon_removed", 0.0) > 1000.0 and not spec.is_fluid[spec.item_index[it]]:
                d["daemon_removed"] *= 0.97
                n_cut += 1
    assert n_cut
    v2 = audit_counters(spec, tr, cut)
    v3 = audit_counters(spec, _v3(tr), cut)
    assert not any("daemon removed only" in p for p in v2), v2
    assert any("daemon removed only" in p for p in v3), v3


def test_the_version_3_residual_is_its_own_measured_table():
    assert T.residual_virtual_share(1.0) == 0.45 and T.residual_virtual_share(1.0, 3) == 0.25
    assert T.residual_virtual_share(8.0) == 0.30 and T.residual_virtual_share(8.0, 3) == 0.25 and T.residual_virtual_share(8.0, 2) == 0.30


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
