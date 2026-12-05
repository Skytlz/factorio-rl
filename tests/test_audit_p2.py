"""Slice P2: the audit of the counters cannot be fooled by counters that hide the daemon, and it reads the final-report marker.

Review 2, bug 2: the old audit accepted honest-looking counters with every daemon move set to 0 and ``real_moves`` carrying the flow.  Every forged trace
below is one the old audit (the checks before this slice) accepted and the new one refuses; the genuine ones still pass.  Pure: no Factorio.
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import factorio_rl.trace as T

from factorio_rl.spec import MacroSpec
from factorio_rl.trace import (EXECUTOR_PIECES, UnknownFingerprint, audit_abstractions, audit_cannot_occur, audit_counters, audit_coverage, audit_real_moves,
                               audit_scopes, audit_skill_stub, load_final_report_marker, marker_hides_jobs, scripted_pieces, sidecar_path,
                               spec_for_fingerprint)

from test_trace import _audit_main, _honest, _job, _short_trace, _v1, _write

_spec = importlib.util.spec_from_file_location("logi_eval_p2", Path(__file__).resolve().parent.parent / "scripts" / "logi_eval.py")
le = importlib.util.module_from_spec(_spec)
sys.modules["logi_eval_p2"] = le
_spec.loader.exec_module(le)

FLOW = ("iron-plate", "iron-ore")
MARKER = {"what": "final counters report", "error": "FactorioError: the game's virtual_scope changed", "last_report_t": 600.0, "game_t": 1000.0}


def _logi():
    return MacroSpec(MacroSpec().gd, logistics="inserters")


@pytest.fixture(autouse=True)
def _synthetic_machine_counts(monkeypatch):
    """These tests edit ``machines`` of the snapshots freely (a cell kind standing from the start, a machine count without BUILD decisions): the per-snapshot machine rule of
    the fifth review (A2, ``audit_snapshot_counts``; tested in ``test_audit_a5.py``) is switched off here so that each test still checks the rule it is about."""
    monkeypatch.setattr(T, "audit_snapshot_counts", lambda *a, **k: [])


@pytest.fixture(scope="module")
def dflt():
    import tempfile
    spec = MacroSpec()
    tr, _ = _short_trace(Path(tempfile.mkdtemp()), spec, hours=0.6)
    return spec, tr


@pytest.fixture(scope="module")
def logi():
    import tempfile
    spec = _logi()
    tr, _ = _short_trace(Path(tempfile.mkdtemp()), spec, hours=0.6)
    tr.backend = "real"  # a cell-credit test needs a game whose job log can count (fifth review, A3: a simulator trace's job log is no witness of a cell; test_audit_a5.py)
    return spec, tr


def _game(tmp_path, tr, counters=None, jobs=None, name="t.jsonl"):
    """A copy of the trace and its sidecars on disk; returns (trace, path)."""
    tr = copy.deepcopy(tr)
    path = tmp_path / name
    tr.save(path)
    if counters is not None:
        _write(sidecar_path(path, ".counters.jsonl"), counters)
    if jobs is not None:
        _write(sidecar_path(path, ".jobs.jsonl"), jobs)
    return tr, path


def _cell(t_start=100.0, **kw):
    kw.setdefault("items_spent", {})  # the simulator researches nothing: a job log that spends inserters needs the technology that unlocks them (audit_jobs_vs_trace, fourth review A3)
    return _job(t_start=t_start, t_end=t_start + 40.0, **kw)


def _flow(good, hide=False):
    """``good`` with a plate and ore flow of a daemon-fed factory (consumed 90 % of what was produced, the daemon puts in and takes out every item) or,
    with ``hide``, the SAME game with every daemon move reported as 0 and ``real_moves`` carrying the whole through-flow (the review's forgery)."""
    out = copy.deepcopy(good)
    for r in out:
        for it in FLOW:
            p = r["path"].setdefault(it, {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0})
            p["consumed"] = max(p["consumed"], 0.9 * p["produced"])  # (the honest counters' recipe consumption of the item is kept)
            ins, rem = (0.0, 0.0) if hide else (p["consumed"], p["produced"])
            p["daemon_inserted"], p["daemon_removed"] = ins, rem
            r["moved"].setdefault("ingredients", {"inserted": {}, "removed": {}})["inserted"][it] = ins
            r["moved"].setdefault("products", {"inserted": {}, "removed": {}})["removed"][it] = rem
            if hide:
                r.setdefault("real_moves", {})[it] = p["consumed"] + p["produced"]
    return out


# ------------------------------------------------------------------------------------------------ bug 2: the daemon's moves cannot be hidden
def test_a_default_game_that_hides_the_daemon_and_reports_real_moves_is_refused(dflt, tmp_path, capsys):
    """The review's repro: honest counters with every daemon move 0 and real_moves = consumed + produced.  The old checks (scope, abstraction, class, coverage
    against the statistics) all pass it; a game without cells has no real moves, and what machines consumed was put in by someone."""
    spec, tr = dflt
    honest = _flow(_honest(tr, spec))
    assert audit_counters(spec, tr, honest) == []  # the same game with its daemon moves counted passes
    forged = _flow(_honest(tr, spec), hide=True)
    assert audit_scopes(forged) == [] and audit_abstractions(forged) == [] and audit_cannot_occur(spec, forged) == []  # what the old audit looked at
    problems = audit_counters(spec, tr, forged)
    assert any("no cell or connection had been built" in p and "a default game has none" in p for p in problems)
    assert any("hidden" in p and "path.consumed" in p for p in problems), problems
    # without the real_moves the zeros alone are refused too: machines consumed what no counted mover moved
    no_real = [{k: v for k, v in r.items() if k != "real_moves"} for r in forged]
    assert any("path.consumed" in p and "hidden" in p for p in audit_counters(spec, tr, no_real))
    # and hiding only the removals (the daemon took the plates out of the machines, the counters say it did not) is refused as well
    rem_hidden = copy.deepcopy(honest)
    for r in rem_hidden:
        r["path"]["iron-plate"]["daemon_removed"] = 0.0
        r["moved"]["products"]["removed"]["iron-plate"] = 0.0
    assert any("daemon removed only" in p for p in audit_counters(spec, tr, rem_hidden))
    # the same through the script
    tr2, path = _game(tmp_path, tr, honest)
    assert _audit_main(path) == 0
    capsys.readouterr()
    _write(sidecar_path(path, ".counters.jsonl"), forged)
    assert _audit_main(path) == 1
    out = capsys.readouterr().out
    assert "no cell or connection" in out and "hidden" in out
    # and the table does not print the real share of counters that failed the audit
    res = le.evaluate_trace(tr, spec, counters=forged, counters_file="present", with_eta=False)
    assert res["header"]["audit"]["status"] == "failed"
    vs = res["virtual_share"]
    assert vs["real"] is None and "not used" in vs["real_evidence"]


def test_a_logistics_game_that_reports_the_depot_fill_as_zero_is_refused_beyond_what_its_cells_could_move(logi):
    spec, tr = logi
    jobs = [_cell(100.0)]  # one cell: a stone furnace smelting iron plates from t = 100 s
    honest = _flow(_honest(tr, spec))
    assert audit_counters(spec, tr, honest, jobs=jobs) == []
    forged = _flow(_honest(tr, spec), hide=True)
    problems = audit_counters(spec, tr, forged, jobs=jobs)
    assert any("could have moved" in p for p in problems), problems  # real_moves 10x what one furnace can do
    assert any("path.consumed" in p and "hidden" in p for p in problems)
    # no job log at all: any real_moves is unbacked
    assert any("no job log" in p for p in audit_counters(spec, tr, forged, jobs=None))


def test_what_the_conservation_checks_still_cannot_see_is_a_cells_worth_of_hidden_moves(logi):
    """The documented limit (docs/LOGI_EVAL.md 5.1): a forger may hide what the job log's cells could physically have moved, never more."""
    from factorio_rl.trace import _RealCapacity
    spec, tr = logi
    jobs = [_cell(100.0)]
    caps = _RealCapacity(spec, jobs)
    ii = spec.item_index["iron-ore"]
    part = _flow(_honest(tr, spec))
    for r in part:
        n, belts, cin, cout = caps.at(r["t"])
        hidden = min(0.9 * float(cin[ii]), 0.5 * r["path"]["iron-ore"]["consumed"])
        r["path"]["iron-ore"]["daemon_inserted"] -= hidden
        r["moved"]["ingredients"]["inserted"]["iron-ore"] -= hidden
        r["real_moves"] = {"iron-ore": hidden}
    assert audit_counters(spec, tr, part, jobs=jobs) == []  # accepted: nothing independent says the cell was fed by the daemon
    more = copy.deepcopy(part)
    for r in more:
        hidden = r["real_moves"]["iron-ore"]
        r["path"]["iron-ore"]["daemon_inserted"] = 0.0
        r["moved"]["ingredients"]["inserted"]["iron-ore"] = 0.0
        r["real_moves"] = {"iron-ore": r["path"]["iron-ore"]["consumed"]}
    assert audit_counters(spec, tr, more, jobs=jobs)  # more than the cell can move: refused


def test_real_moves_need_cells_in_the_job_log_and_stay_within_what_they_could_move():
    spec = _logi()
    rec = lambda t, **rm: {"t": t, "real_moves": rm}
    # one stone furnace from t = 100 s: by t = 1000 s at most 282.5 crafts of 1 ore -> 1 plate; the bound is 1.10 x 282.5 + 100 = 410.75 per item
    assert audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 400.0})], [_cell(100.0)]) == []
    assert any("exceeds the 410" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 500.0})], [_cell(100.0)]))
    assert audit_real_moves(spec, [rec(1000.0)], []) == []  # nothing real reported: nothing to back
    assert audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 0.0})], None) == []
    assert any("no job log" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 1.0})], None))
    assert any("no cell had been built" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 1.0})], []))
    assert any("no cell had been built" in p for p in audit_real_moves(spec, [rec(50.0, **{"iron-ore": 1.0})], [_cell(100.0)]))  # the cell began later
    assert any("no cell had been built" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 1.0})], [_cell(100.0, status="failed")]))  # undone
    assert any("no cell had been built" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 1.0})], [_cell(100.0, placements=0)]))
    # an item no cell handles (steam, copper plates from an iron cell) has no capacity
    assert any("copper-plate" in p for p in audit_real_moves(spec, [rec(1000.0, **{"copper-plate": 300.0})], [_cell(100.0)]))
    # a connect job is no mover of its own (belts carry what cells make and take) and adds no capacity: alone it backs nothing, beside a cell the
    # cell's figures still bound everything; a /3 housekeeping job (haul) is not a cell
    belts = _cell(100.0, format="logi-job/3", job_type="connect")
    assert any("no cell had been built" in p and "connect job" in p for p in audit_real_moves(spec, [rec(1000.0, **{"copper-plate": 9000.0})], [belts]))
    assert any("exceeds the 410" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 500.0})], [_cell(100.0), belts]))
    assert audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 400.0})], [_cell(100.0), belts]) == []
    assert any("no cell" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 1.0})], [_cell(100.0, format="logi-job/3", job_type="haul")]))
    assert audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 400.0})], [_cell(100.0, format="logi-job/3", job_type="rebuild")]) == []
    # the default game has no job path at all
    assert any("a default game has none" in p for p in audit_real_moves(MacroSpec(), [rec(1000.0, **{"iron-ore": 1.0})], []))


def test_a_job_done_by_the_oracle_stub_requires_the_stub_declared_and_the_reverse_only_warns(logi):
    spec, tr = logi
    scope = [c for c in le.VIRTUAL_SCOPE_ALL if c != "oracle_skill_stub"]
    assert any("oracle stub" in p for p in audit_skill_stub([{"virtual_scope": scope}], [_cell()]))
    assert audit_skill_stub([{"virtual_scope": list(le.VIRTUAL_SCOPE_ALL)}], [_cell()]) == []
    assert audit_skill_stub([{"virtual_scope": scope}], [_cell(skill_hash="ab12cd")]) == []  # a learned skill needs no stub
    assert audit_skill_stub([{"virtual_scope": scope}], None) == []
    # the over-declaration (derive_virtual declares the stub for a learned skill too) is a warning of the table, never a failure
    res = le.evaluate_trace(tr, spec, counters=_honest(tr, spec), jobs=[_cell(skill_hash="ab12cd")], counters_file="present", with_eta=False)
    assert any("oracle_skill_stub is declared but jobs ran" in w for w in res["warnings"])
    assert res["header"]["audit"]["status"] == "audited"


def test_the_piece_table_follows_the_skill_the_jobs_recorded(logi):
    assert scripted_pieces() == scripted_pieces([]) == scripted_pieces([{"skill_hash": "oracle"}]) == {p: "scripted" for p in EXECUTOR_PIECES}
    got = scripted_pieces([{"skill_hash": "oracle"}, {"skill_hash": "ab12"}, {"skill_hash": "cd34"}])
    assert got["cells"] == "learned:ab12+cd34" and all(v == "scripted" for k, v in got.items() if k != "cells")
    spec, tr = logi
    for pieces, job_hash, expect in ((scripted_pieces(), "ab12cd", "the piece table says `cells` is scripted"),
                                     (scripted_pieces([{"skill_hash": "ab12cd"}]), "oracle", "every job ran the oracle stub")):
        res = le.evaluate_trace(tr, spec, settings={"executor_step": "R1", "pieces": pieces}, jobs=[_cell(skill_hash=job_hash)], with_eta=False)
        assert any(expect in w for w in res["warnings"]), res["warnings"]
    ok = le.evaluate_trace(tr, spec, settings={"executor_step": "R1", "pieces": scripted_pieces()}, jobs=[_cell()], with_eta=False)
    assert not any("piece table" in w for w in ok["warnings"])


# ------------------------------------------------------------------------------------------------ the final report
def test_a_game_with_a_final_report_marker_is_unaudited_with_its_fields_printed(dflt, tmp_path, capsys):
    spec, tr = dflt
    good = _honest(tr, spec)
    tr2, path = _game(tmp_path, tr, good)
    assert _audit_main(path) == 0
    capsys.readouterr()
    mp = sidecar_path(path, ".final_report_missing.json")
    mp.write_text(json.dumps(MARKER, indent=1) + "\n")
    assert _audit_main(path) == 3  # evidence incomplete: not a pass, nothing claimed wrong
    out = capsys.readouterr().out
    assert "FINAL REPORT MISSING" in out and "UNAUDITED" in out and "600.0" in out and "1000.0" in out and "virtual_scope changed" in out and "final counters report" in out
    assert "INCOMPLETE" not in out  # the job abort did not fail: the job statistics are whole
    mp.write_text(json.dumps({**MARKER, "what": "final counters report, job abort"}))
    assert _audit_main(path) == 3 and "job statistics: INCOMPLETE" in capsys.readouterr().out
    mp.write_text(json.dumps({**MARKER, "what": "job abort", "last_report_t": None, "game_t": None}))
    assert _audit_main(path) == 3 and "job statistics: INCOMPLETE" in capsys.readouterr().out
    # a finding in the same game still wins (exit 1 over 3), and the marker is still printed
    _write(sidecar_path(path, ".counters.jsonl"), _flow(good, hide=True))
    assert _audit_main(path) == 1 and "FINAL REPORT MISSING" in capsys.readouterr().out
    # no counters file at all: a game that has a marker had counters; the default variant is no longer "nothing to audit"
    sidecar_path(path, ".counters.jsonl").unlink()
    assert _audit_main(path) == 3


def test_a_marker_in_the_trace_meta_alone_counts_and_cannot_say_which_step_failed(dflt, tmp_path, capsys):
    spec, tr = dflt
    tr2, path = _game(tmp_path, tr, _honest(tr, spec))
    tr2.meta["job_stats"] = {"started": 3, "final_report_missing": "RuntimeError: the server is gone"}
    tr2.save(path)
    assert not sidecar_path(path, ".final_report_missing.json").exists()
    m = load_final_report_marker(path, tr2)
    assert m["what"] is None and "server is gone" in m["error"] and marker_hides_jobs(m)
    assert _audit_main(path) == 3
    out = capsys.readouterr().out
    assert "FINAL REPORT MISSING" in out and "server is gone" in out and "job statistics: INCOMPLETE" in out and "does not say which step failed" in out
    assert load_final_report_marker(path, tr) is None
    assert not marker_hides_jobs(None) and not marker_hides_jobs({**MARKER, "sources": []})


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", json.dumps({"what": "x"}), json.dumps({**MARKER, "what": 3}), json.dumps({**MARKER, "last_report_t": "soon"}),
                                 json.dumps({**MARKER, "extra": 1}), json.dumps({**MARKER, "error": ""}), json.dumps({**MARKER, "game_t": -5})])
def test_a_malformed_marker_is_refused_with_exit_2(dflt, tmp_path, capsys, bad):
    spec, tr = dflt
    tr2, path = _game(tmp_path, tr, _honest(tr, spec))
    sidecar_path(path, ".final_report_missing.json").write_text(bad)
    with pytest.raises(ValueError):
        load_final_report_marker(path, tr2)
    assert _audit_main(path) == 2
    assert "REFUSED" in capsys.readouterr().err
    sidecar_path(path, ".final_report_missing.json").unlink()
    tr2.meta["job_stats"] = {"final_report_missing": ""}  # an empty error text in the meta is malformed as well
    tr2.save(path)
    assert _audit_main(path) == 2
    capsys.readouterr()


def test_a_final_report_lost_without_a_marker_is_caught_within_one_second_for_traces_of_this_version(dflt, tmp_path, capsys):
    spec, tr = dflt
    good = _honest(tr, spec)
    cut = good[:-1]  # the final report is gone: the last one is a few minutes before the end, inside the old 600 s allowance
    end = tr.steps[-1]["after"]["t"]
    assert 1.0 < end - cut[-1]["t"] < 600.0
    assert audit_coverage(spec, tr, cut) == []  # an older trace: the 600 s rule, as before
    assert any("final report is missing" in p for p in audit_coverage(spec, tr, cut, final_forced=True))
    assert audit_coverage(spec, tr, good, final_forced=True) == []  # the genuine file ends within 1 s of the end
    # through the script: the trace meta is the version gate
    tr2, path = _game(tmp_path, tr, cut)
    assert _audit_main(path) == 0
    capsys.readouterr()
    tr2.meta["final_report_forced"] = True
    tr2.save(path)
    assert _audit_main(path) == 1 and "final report is missing" in capsys.readouterr().out
    _write(sidecar_path(path, ".counters.jsonl"), good)
    assert _audit_main(path) == 0
    capsys.readouterr()
    sidecar_path(path, ".logi.json").write_text(json.dumps({"final_report_forced": "yes"}))  # not a boolean: refused
    assert _audit_main(path) == 2
    capsys.readouterr()


def test_logi_eval_gives_the_same_verdict_and_never_presents_incomplete_job_statistics_as_complete(logi, tmp_path):
    spec, tr = logi
    good = _honest(tr, spec)
    jobs = [_cell(100.0)]
    marker = {**MARKER, "sources": ["x.final_report_missing.json"]}
    ok = le.audit_status(spec, tr, good, "present", jobs=jobs)
    assert ok == {"status": "audited", "problems": []}
    st = le.audit_status(spec, tr, good, "present", jobs=jobs, marker=marker)
    assert st["status"] == "unaudited" and "FAILED" in st["problems"][0] and "600.0" in st["problems"][0]
    assert le.audit_status(spec, tr, _flow(good, hide=True), "present", jobs=jobs, marker=marker)["status"] == "failed"
    assert le.audit_status(MacroSpec(), tr, None, "missing", marker=marker)["status"] == "unaudited"  # default variant: the marker alone says there were counters
    # the table
    res = le.evaluate_trace(tr, spec, counters=good, jobs=jobs, counters_file="present", with_eta=False, marker={**marker, "what": "job abort"})
    assert res["header"]["audit"]["status"] == "unaudited" and res["header"]["jobs_incomplete"] is True
    sk = res["skill_reliability"]
    assert sk["incomplete"] is True and "INCOMPLETE" in sk["note"] and sk["jobs"] == 1
    text = le.format_results([{**res, "trace": "x.jsonl"}])
    assert "AUDIT UNAUDITED" in text and "FINAL REPORT MISSING" in text and "INCOMPLETE" in text
    whole = le.evaluate_trace(tr, spec, counters=good, jobs=jobs, counters_file="present", with_eta=False, marker={**marker, "what": "final counters report"})
    assert "incomplete" not in whole["skill_reliability"] and whole["header"]["jobs_incomplete"] is False and whole["header"]["audit"]["status"] == "unaudited"
    # through the files: load_game reads the sidecar and a malformed one refuses the game
    tr2, path = _game(tmp_path, tr, good, jobs)
    sidecar_path(path, ".final_report_missing.json").write_text(json.dumps({**MARKER, "what": "job abort"}))
    got = le.load_game(path)
    assert got["header"]["audit"]["status"] == "unaudited" and got["skill_reliability"]["incomplete"] is True
    assert ".final_report_missing.json" in le.SIDECARS  # a rerun deletes a stale marker
    sidecar_path(path, ".final_report_missing.json").write_text("{")
    with pytest.raises(ValueError):
        le.load_game(path)


# ------------------------------------------------------------------------------------------------ nit: a malformed header
def test_malformed_spec_flags_in_a_header_are_refused_not_a_traceback(dflt, tmp_path, capsys):
    spec, tr = dflt
    for flags in (["remove"], "remove", {"logistics": "nonsense"}, {"remove": [1]}):
        with pytest.raises(UnknownFingerprint):
            spec_for_fingerprint(tr.spec_fingerprint, None, flags)
        tr2, path = _game(tmp_path, tr)
        tr2.meta["spec_flags"] = flags
        tr2.save(path)
        assert _audit_main(path) == 2
        assert "REFUSED" in capsys.readouterr().err


def test_the_replacement_test_gives_no_verdict_on_games_whose_job_statistics_are_incomplete():
    from test_logi_compare import RULE, _sets, lc
    s, l = _sets()
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] != "no verdict"
    l[0]["jobs_incomplete"] = True  # its final-report marker names the job abort: the running job's record may be missing
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no verdict" and any("incomplete" in x and l[0]["name"] in x for x in res["reasons"])
    s2, l2 = _sets()
    l2[0]["audit"] = "unaudited"  # and the marker alone already fails the audit row
    assert any(r["name"] == "audit" and not r["ok"] for r in lc.compare_sets(s2, l2, "trips", RULE)["guards"])


# ------------------------------------------------------------------------------------------------ review 3 of slice P2: the hidden-daemon bounds, tightened
def _scaled(good, spec, *, prod=1.0, cons=1.0, ins=1.0, rem=1.0):
    '''``good`` with the counts of every item but the science packs scaled: ``path.produced`` by ``prod``, ``path.consumed`` by ``cons``, what the daemon put in
    by ``cons * ins`` and what it took out by ``rem`` (the moved tables follow).  The review's forgeries are such scalings of genuine counters.'''
    out = copy.deepcopy(good)
    for r in out:
        for it, d in r["path"].items():
            if it in spec.science_packs or spec.is_fluid[spec.item_index[it]]:  # (fluids have their own shares since slice P3, test_audit_p3.py)
                continue
            d["produced"] *= prod
            d["consumed"] *= cons
            d["daemon_inserted"] *= cons * ins
            d["daemon_removed"] *= rem
            for sc in r["moved"].values():
                if it in sc["inserted"]:
                    sc["inserted"][it] *= cons * ins
                if it in sc["removed"]:
                    sc["removed"][it] *= rem
    return out


def test_removals_scaled_down_are_refused_beyond_what_the_output_slots_can_hold(dflt, monkeypatch):
    import factorio_rl.trace as trace_mod
    spec, tr = dflt
    good = _honest(tr, spec)
    assert audit_counters(spec, tr, good) == []
    forged = _scaled(good, spec, rem=0.3)  # the review's forgery: every removal x 0.3, which the old bound (a quarter of what was made) accepted
    last = forged[-1]["path"]["iron-plate"]
    assert last["daemon_removed"] >= 0.25 * last["produced"] - 100
    monkeypatch.setattr(trace_mod, "REMOVED_MARGIN", 0.0)  # the old bound alone: nothing else in the audit looks at removals
    assert audit_coverage(spec, tr, forged) == []
    monkeypatch.undo()
    probs = audit_coverage(spec, tr, forged)
    assert any("daemon removed only" in p and "output slots hold" in p for p in probs), probs
    # what the slots can hold is not demanded: the furnaces of the game (21 x a stack of 100) still stand full of plates, and the audit cannot see it
    slots = copy.deepcopy(good)
    snaps = [tr.start] + [x["after"] for x in tr.steps]
    for r in slots:
        furnaces = max(s["machines"].get("stone-furnace:iron-plate", 0.0) for s in snaps if s["t"] <= r["t"])
        d = r["path"]["iron-plate"]
        cut = min(d["daemon_removed"], 0.9 * furnaces * spec.gd.items["iron-plate"].stack_size)
        d["daemon_removed"] -= cut
        r["moved"]["products"]["removed"]["iron-plate"] -= cut
    assert audit_coverage(spec, tr, slots) == []
    # and a trace without machine counts is held to the fraction instead (75 %)
    bare = copy.deepcopy(tr)
    for s in [bare.start] + [x["after"] for x in bare.steps]:
        s.pop("machines")
    assert audit_coverage(spec, bare, good) == []
    probs = audit_coverage(spec, bare, _scaled(good, spec, rem=0.5))
    assert any("daemon removed only" in p and "no machine counts" in p for p in probs), probs
    assert audit_coverage(spec, bare, _scaled(good, spec, rem=0.8)) == []


def test_the_yield_of_cleared_rocks_is_not_demanded_back_from_the_daemon(dflt):
    spec, tr = dflt
    good = _honest(tr, spec)
    rock = max(c["yields"].get("coal", 0.0) for c in spec.gd.clearables.values() if c["kind"] == "rock")
    assert rock > 0
    forged = copy.deepcopy(good)  # the daemon took out 40 % of the coal: the rest came from rocks, if enough rocks were cleared
    for r in forged:
        cut = 0.6 * r["path"]["coal"]["daemon_removed"]
        r["path"]["coal"]["daemon_removed"] -= cut
        for sc in r["moved"].values():
            if "coal" in sc["removed"]:
                sc["removed"]["coal"] -= cut
    assert any("daemon removed only" in p for p in audit_coverage(spec, tr, forged))  # no rock was cleared
    # since slice P3 a rock is believed only when the job log shows it cleared: the job records' ``clearing`` (test_audit_p3.py)
    jobs = [_cell(100.0, clearing={"trees": 0, "rocks": 40})]
    for r in forged:
        r["cleared"] = {"trees": 0.0, "rocks": 40.0}  # 40 rocks x 37 coal each (the best rock of the game data) cover what the daemon did not take
    assert not any("coal: path.produced" in p for p in audit_coverage(spec, tr, forged, jobs=jobs))
    assert any("coal: path.produced" in p and "daemon removed only" in p for p in audit_coverage(spec, tr, forged))  # the claim alone is not believed
    for r in forged:
        r["cleared"] = {"trees": 0.0, "rocks": 5.0}  # five rocks cannot
    assert any("coal: path.produced" in p and "daemon removed only" in p for p in audit_coverage(spec, tr, forged, jobs=jobs))


def test_production_that_consumed_nothing_is_refused_so_consumption_and_inserts_cannot_be_zeroed(dflt, monkeypatch):
    import factorio_rl.trace as trace_mod
    spec, tr = dflt
    tr = _v1(tr)  # the recipe floor is the rule of version-1 traces; version 2 has the statistic's floor (test_audit_p3.py)
    good = _honest(tr, spec)
    nothing = _scaled(good, spec, cons=0.0)  # the review's forgery: no consumption and no inserts for every item but the packs (labs consume those)
    monkeypatch.setattr(trace_mod, "CONSUMED_LOWER", 0.0)
    assert audit_counters(spec, tr, nothing) == []  # the old audit: nothing contradicts a factory that made gears from nothing
    monkeypatch.undo()
    probs = audit_counters(spec, tr, nothing)
    assert any("production that consumed nothing" in p for p in probs), probs
    # the recipes: iron plates made from ore (1 for 1), gears from plates (2 for 1)
    assert any("iron-ore: path.consumed 0 but the machines made" in p for p in probs)


def test_the_strongest_forgery_that_still_passes_hides_only_a_fraction_and_each_axis_alone_is_refused(dflt):
    '''The documented residual (docs/LOGI_EVAL.md 5.1): production at 99 % (the floor is 98 %), consumption at the recipes' lower bound (90 % of it, less 10 % for
    productivity), the inserts at what that consumption demands, the removals at 90 % of what the slots do not hold.  Each axis one step further is refused.'''
    spec, tr = dflt
    tr = _v1(tr)  # the residual of the traces of version 1; version 2 holds consumption to the statistic (docs/LOGI_EVAL.md 5.1, test_audit_p3.py)
    good = _honest(tr, spec)
    best = dict(prod=0.99, cons=0.83, ins=0.97, rem=0.90)  # ins 0.97: consumption may exceed what the daemon put in by 3 % since the fourth review (A4; it was the productivity allowance of 10 %, ins 0.92)
    assert audit_counters(spec, tr, _scaled(good, spec, **best)) == []
    for axis, worse in (("prod", 0.90), ("cons", 0.60), ("ins", 0.60), ("rem", 0.30)):
        probs = audit_counters(spec, tr, _scaled(good, spec, **{**best, axis: worse}))
        assert probs, axis
    hidden = {"produced": 1 - best["prod"], "consumed": 1 - best["prod"] * 0 - best["cons"], "inserted": 1 - best["cons"] * best["ins"], "removed": 1 - best["rem"]}
    assert 0.0 < hidden["inserted"] < 0.35 and hidden["removed"] < 0.2  # what can be hidden: a third of the inserts, a sixth of the removals at most


def test_one_connect_job_no_longer_disables_the_bounds_and_a_belt_adds_no_capacity(logi):
    spec, tr = logi
    forged = _flow(_honest(tr, spec), hide=True)
    belt = _cell(100.0, format="logi-job/3", job_type="connect")
    probs = audit_counters(spec, tr, forged, jobs=[belt])  # the review's forgery: the only job is a connect job (the old audit credited the whole real_moves)
    assert any("no cell had been built" in p and "connect job" in p for p in probs), probs
    assert any("path.consumed" in p and "hidden" in p for p in probs)
    probs = audit_counters(spec, tr, forged, jobs=[_cell(100.0), belt])  # beside a cell the cell's capacity still bounds real_moves and the credit
    assert any("could have moved" in p for p in probs) and any("path.consumed" in p and "hidden" in p for p in probs)
    assert audit_counters(spec, tr, _flow(_honest(tr, spec)), jobs=[_cell(100.0), belt]) == []
    res = le.evaluate_trace(tr, spec, counters=forged, jobs=[belt], counters_file="present", with_eta=False)
    assert res["header"]["audit"]["status"] == "failed" and res["virtual_share"]["real"] is None


def test_logi_eval_reads_final_report_forced_from_the_meta_and_refuses_a_non_boolean(logi, tmp_path):
    spec, tr = logi
    good = _honest(tr, spec)
    cut = good[:-1]  # the final report is gone
    jobs = [_cell(100.0)]
    meta = copy.deepcopy(tr)
    ev = lambda t, **kw: le.evaluate_trace(t, spec, counters=kw.pop("counters", cut), jobs=jobs, counters_file="present", with_eta=False, **kw)
    assert ev(meta)["header"]["audit"]["status"] == "audited"  # an older trace: the 600 s rule
    meta.meta["final_report_forced"] = True
    res = ev(meta)
    assert res["header"]["audit"]["status"] == "failed" and any("final report is missing" in p for p in res["header"]["audit"]["problems"])
    assert ev(meta, counters=good)["header"]["audit"]["status"] == "audited"
    with pytest.raises(ValueError, match="stamped it"):  # a settings file cannot switch off what the trace's own stamp says (slice P3; it used to win)
        ev(meta, settings={"final_report_forced": False})
    assert ev(meta, settings={"final_report_forced": True})["header"]["audit"]["status"] == "failed"
    for bad in ("yes", 1, None):
        meta.meta["final_report_forced"] = bad
        with pytest.raises(ValueError, match="final_report_forced"):
            ev(meta)
    meta.meta["final_report_forced"] = True
    with pytest.raises(ValueError, match="final_report_forced"):
        ev(meta, settings={"final_report_forced": "no"})
    tr2, path = _game(tmp_path, tr, good, jobs)
    tr2.meta["final_report_forced"] = "yes"
    tr2.save(path)
    with pytest.raises(ValueError):
        le.load_game(path)  # the game is REFUSED in the table, as audit_trace.py exits 2


def test_a_game_that_forces_a_final_report_and_has_no_counters_is_unaudited_in_every_variant(dflt, tmp_path, capsys):
    spec, tr = dflt
    tr2, path = _game(tmp_path, tr)
    assert _audit_main(path) == 0  # an older default trace: nothing to audit
    capsys.readouterr()
    tr2.meta["final_report_forced"] = True  # the real backend always writes counters
    tr2.save(path)
    assert _audit_main(path) == 3
    out = capsys.readouterr().out
    assert "UNAUDITED" in out and "always writes counters" in out
    assert le.audit_status(spec, tr2, None, "missing")["status"] == "not applicable"
    assert le.audit_status(spec, tr2, None, "missing", final_forced=True)["status"] == "unaudited"
    assert le.evaluate_trace(tr2, spec, counters_file="missing", with_eta=False)["header"]["audit"]["status"] == "unaudited"
    assert le.evaluate_trace(tr, spec, counters_file="missing", with_eta=False)["header"]["audit"]["status"] == "not applicable"
