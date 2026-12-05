"""Issue 23 (the fourth review's audit findings A1 to A7, A9, A10): honest fluids, checked statistics, the job log tied to the trace.

Every forged trace here is one that the audit of master (``acbae1d``) accepted and that is refused now; a rule's old behaviour is re-created by patching out the one
function that changed, so each test fails when its fix is taken out (the mutation runs are listed in the pull request).  Pure: no Factorio.
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import factorio_rl.trace as T
from factorio_rl.spec import START_ITEMS, MacroSpec
from factorio_rl.trace import (AUDIT_REVISION, Trace, audit_counters, audit_coverage, audit_jobs_vs_trace, audit_statistics, check_stamp, check_trace_numbers, move_aside,
                               rules_version, sidecar_path, terminal_is_stale)

from forger_p3 import forge, hidden_share
from test_audit_p2 import MARKER, _cell, _flow, _game, _logi
from test_audit_p3 import _with_water_use
from test_trace import _audit_main, _honest, _job, _short_trace, _v1, _write

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("logi_eval_a4", ROOT / "scripts" / "logi_eval.py")
le = importlib.util.module_from_spec(_spec)
sys.modules["logi_eval_a4"] = le
_spec.loader.exec_module(le)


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


def _snaps(tr):
    return [tr.start] + [s["after"] for s in tr.steps]


def _empty_consumed(tr, keep=()):
    """The trace with its ``consumed`` tables emptied (``keep``: the items whose entries stay: the science packs, whose consumption the finished research pins)."""
    out = copy.deepcopy(tr)
    for s in _snaps(out):
        s["consumed"] = {k: v for k, v in s["consumed"].items() if k in keep}
    return out


# ------------------------------------------------------------------------------------------------ A1: an honest game with a fluid passed on directly
def _with_pair(tr, spec, item="water"):
    """The trace with the machines that make and use ``item`` standing from the start (a game whose acid is passed on directly has them): the pair cap needs both."""
    out = _with_water_use(tr)
    ii = spec.item_index[item]
    for k in spec.kinds:
        if float(spec.kind_out[k.index, ii]) > 0 or float(spec.kind_in[k.index, ii]) > 0:
            out.start["machines"][k.name] = 50.0
    return out


def _acid_like(honest, share_in=0.40):
    """The review's genuine game (sulfuric acid: the daemon put in 0.40 of what was consumed and took out 0.50 of what was made, the balance holding), as counters of the
    water of the test trace: ``daemon_inserted`` = share_in x consumed, ``daemon_removed`` the rest of what was made (what machines passed on directly is consumed - inserted)."""
    part = copy.deepcopy(honest)
    for r in part:
        d = r["path"]["water"]
        d["daemon_inserted"] = share_in * d["consumed"]
        d["daemon_removed"] = d["produced"] - (d["consumed"] - d["daemon_inserted"])
    return part


def test_a1_an_honest_game_whose_fluid_is_passed_on_directly_is_not_refused(dflt):
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest) == []
    part = _acid_like(honest)
    d = part[-1]["path"]["water"]
    assert d["daemon_inserted"] / d["consumed"] == pytest.approx(0.40) and 0.40 < d["daemon_removed"] / d["produced"] < 0.5  # his numbers: 0.40 and 0.50
    assert audit_counters(spec, tr, part) == []
    assert audit_counters(spec, tr, _acid_like(honest, 0.30)) == []  # no fixed share: 0.30 is as good as 0.82 while the balance holds


def test_a1_the_balance_still_binds_and_the_machine_pairs_cap_the_direct_flow(dflt, monkeypatch):
    spec, tr = dflt
    tr = _with_water_use(tr)  # few machines: the fluid boxes hold little, the balance binds
    honest = _honest(tr, spec)
    lie = copy.deepcopy(honest)
    for r in lie:
        d = r["path"]["water"]
        d["daemon_inserted"], d["daemon_removed"] = 0.0, 0.5 * d["produced"]  # what was passed on directly (made - removed) is not what was consumed without the daemon
    assert any("water" in p and "agree" in p for p in audit_counters(spec, tr, lie))
    # the cap: with machine kinds that make and use the fluid, the directly passed amount cannot exceed what the pairs could carry
    tr = _with_pair(tr, spec)
    honest = _honest(tr, spec)
    part = _acid_like(honest)
    assert audit_counters(spec, tr, part) == []
    monkeypatch.setattr(T, "_direct_cap", lambda *a, **k: -1e12)  # far below what any machines hold
    assert any("water" in p and "passed on directly between machines" in p for p in audit_counters(spec, tr, part))
    monkeypatch.undo()
    kn = ["pump", "boiler"]
    sp = SimpleNamespace(kind_out=np.array([[0.0, 2.0], [0.0, 0.0]]), kind_in=np.array([[0.0, 0.0], [0.0, 1.0]]), kind_rate=np.array([0.5, 0.25]))
    assert T._direct_cap(sp, kn, {"pump": 4.0, "boiler": 10.0}, 1, 100.0) == min(4.0 * 0.5 * 2.0 * 100.0, 10.0 * 0.25 * 1.0 * 100.0)
    assert T._direct_cap(sp, kn, {"pump": 4.0}, 0, 100.0) is None  # item 0: no maker, no user: the pair cannot be named


def test_a1_with_the_balance_alone_a_forger_hides_a_fluids_inserts_and_removals_together(dflt, monkeypatch):
    """What the fourth review's rule left (docs/LOGI_EVAL.md 5.1): nothing but the balance and the pair cap bound a fluid, so a forger passes it 'directly' and hides both sides.
    The fifth review's floors (``FLUID_FLOOR_UNMEASURED``) close it beside evidence that a log agrees with (seventh review, 7-A2: without one the fluid rules are master's, and the forgery passes
    again, with the note that the fluids are unmeasured); with them off (master) the forgery passes again."""
    from test_audit_m3 import _v3
    spec, tr = dflt
    tr = _v3(_with_pair(tr, spec))
    honest = _honest(tr, spec)
    forged = forge(spec, tr, honest, None, rules="new", new_floors=False)
    assert audit_counters(spec, tr, forged, direct_trusted=False) == [], "no log that agrees: master's fluid rules"
    monkeypatch.setattr(T, "FLUID_FLOOR_UNMEASURED", 0.0)
    assert audit_counters(spec, tr, forged, direct_trusted=True) == []
    monkeypatch.undo()
    assert any("water" in p and "hidden" in p for p in audit_counters(spec, tr, forged, direct_trusted=True))
    w = forged[-1]["path"]["water"]
    assert w["daemon_inserted"] + w["daemon_removed"] < 0.10 * (w["consumed"] + w["produced"])  # both sides hidden: (water has no raw-material value, so hidden_share cannot weigh it)


# ------------------------------------------------------------------------------------------------ A2: the statistics are checked
def test_a2_emptied_consumed_tables_with_counters_forged_to_them_are_refused(dflt, monkeypatch):
    """The review's forgery: the stamp kept, every ``consumed`` table emptied, the counters forged at the smallest value the emptied statistic allows (the floor of master: 0.98 x 0,
    no recipe floor in version 2).  Master's audit says exit 0 ('rules v2, AUDITED'); the pull request's table runs it through both trees."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    empty = _empty_consumed(tr, spec.science_packs)
    forged = forge(spec, empty, honest, None, rules="new", recipe_floor=False)
    probs = audit_counters(spec, empty, forged)
    assert any("consumption statistic" in p and "need" in p for p in probs), probs  # the statistic is inconsistent with its own production statistic
    # with only the counters' recipe floor left (version 2 keeps it as a second bound) the same file is refused as well
    monkeypatch.setattr(T, "audit_statistics", lambda *a, **k: [])
    assert any("production that consumed nothing" in p for p in audit_counters(spec, empty, forged))
    monkeypatch.undo()
    # the whole file: audit_trace says exit 1
    import tempfile
    _, path = _game(Path(tempfile.mkdtemp()), empty, forged)
    assert _audit_main(path) == 1


def test_a2_the_recipe_floor_is_a_second_bound_in_version_2(dflt, monkeypatch):
    spec, tr = dflt
    honest = _honest(tr, spec)
    low_tr = _empty_consumed(tr, spec.science_packs)  # a consumption statistic lowered to what the forger reports (the packs are kept: the finished research needs them)
    low = copy.deepcopy(honest)
    for r in low:
        for it, d in r["path"].items():
            if it not in spec.science_packs:
                d["consumed"], d["daemon_inserted"] = 0.0, 0.0
        for sc in r["moved"].values():
            sc["inserted"] = {k: v for k, v in sc["inserted"].items() if k in spec.science_packs}
    monkeypatch.setattr(T, "audit_statistics", lambda *a, **k: [])  # the statistic's own checks off: only the counters' bounds are left
    assert any("production that consumed nothing" in p for p in audit_counters(spec, low_tr, low))


def test_a2_nan_infinity_and_negative_numbers_are_refused_not_compared(dflt, tmp_path, capsys):
    spec, tr = dflt
    honest = _honest(tr, spec)
    for table, item, bad in (("consumed", "iron-plate", float("nan")), ("produced", "iron-plate", float("nan")), ("consumed", "coal", float("inf")), ("stock", "iron-plate", -1.0)):
        broken = copy.deepcopy(tr)
        broken.steps[len(broken.steps) // 2]["after"][table][item] = bad
        with pytest.raises(ValueError, match=f"{table}"):
            check_trace_numbers(broken)
        with pytest.raises(ValueError):
            audit_coverage(spec, broken, honest)
        _, path = _game(tmp_path, broken, honest, name=f"{table}_{item}.jsonl")
        assert _audit_main(path) == 2  # REFUSED (and no traceback: the NaN of ``produced`` used to end in one)
        assert "REFUSED" in capsys.readouterr().err
    nan_t = copy.deepcopy(tr)
    nan_t.start["t"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        check_trace_numbers(nan_t)


def test_a2_statistics_must_not_fall_and_consumption_needs_production(dflt):
    spec, tr = dflt
    snaps = [tr.start] + [s["after"] for s in tr.steps]
    ok = [s for s in snaps]
    assert audit_statistics(spec, tr, sorted(ok, key=lambda s: s["t"])) == []
    fall = copy.deepcopy(tr)
    k = len(fall.steps) - 3
    fall.steps[k]["after"]["produced"]["iron-plate"] = 0.0  # a cumulative statistic that falls back
    assert any("production statistic of iron-plate falls" in p for p in audit_statistics(spec, fall, [fall.start] + [s["after"] for s in fall.steps]))
    fall = copy.deepcopy(tr)
    fall.steps[k]["after"]["consumed"]["iron-plate"] = 0.0
    assert any("consumption statistic of iron-plate falls" in p for p in audit_statistics(spec, fall, [fall.start] + [s["after"] for s in fall.steps]))
    over = copy.deepcopy(tr)
    for s in [over.start] + [x["after"] for x in over.steps]:
        s["consumed"]["iron-plate"] = s["produced"].get("iron-plate", 0.0) * 3 + 10000.0
    assert any("consumption without production" in p for p in audit_statistics(spec, over, [over.start] + [s["after"] for s in over.steps]))
    cut = copy.deepcopy(tr)
    cut.steps[3]["after"].pop("produced")
    assert any("no produced table" in p for p in audit_coverage(spec, cut, _honest(tr, spec)))
    # the counters' items must be in the statistics
    gone = copy.deepcopy(tr)
    for s in _snaps(gone):
        s["produced"].pop("iron-plate", None)
    assert any("iron-plate" in p and "production statistic" in p for p in audit_coverage(spec, gone, _honest(tr, spec)))


# ------------------------------------------------------------------------------------------------ A3: the job log is tied to the trace
def _cells_of(tr, spec, **kw):
    """The job log an honest executor would have written: one cell job per valid BUILD decision of a cell kind, begun a second after the decision."""
    jobs, pre, n = [], float(tr.start["t"]), 0
    for s in sorted(tr.steps, key=lambda s: s["after"]["t"]):
        act = s["action"]
        if s.get("valid", True) and act.startswith("build(") and act[6:-1] in spec.kind_index:
            n += 1
            jobs.append(_job(job=n, kind=act[6:-1], t_start=pre + 1.0, t_end=pre + 40.0, items_spent={}))
        pre = float(s["after"]["t"])
    return jobs


def test_a3_a_log_that_follows_the_trace_passes(logi):
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    assert len(jobs) >= 3
    assert audit_jobs_vs_trace(spec, tr, jobs) == []
    assert audit_counters(spec, tr, _honest(tr, spec), jobs=jobs) == []


def test_a3_a_job_log_forged_with_the_counters_is_refused(logi, monkeypatch):
    spec, tr = logi
    last = tr.steps[-1]["after"]["machines"]
    forged_jobs, n = [], 0
    for kind, cnt in last.items():  # the review: one cell per machine of the last snapshot, begun at t = 1
        if kind in spec.kind_index:
            for _ in range(int(cnt)):
                n += 1
                forged_jobs.append(_cell(1.0, job=n, kind=kind, items_spent={}))
    assert n >= 3
    honest = _honest(tr, spec)
    forged = forge(spec, tr, honest, forged_jobs, rules="new")
    monkeypatch.setattr(T, "audit_jobs_vs_trace", lambda *a, **k: [])  # master: nothing compares the log with the trace
    assert audit_counters(spec, tr, forged, jobs=forged_jobs) == []
    forged_share = le.virtual_share(spec, forged, None, tr)["virtual"]
    monkeypatch.undo()
    assert forged_share < le.virtual_share(spec, honest, None, tr)["virtual"] - 0.1  # and the virtual share collapses
    probs = audit_counters(spec, tr, forged, jobs=forged_jobs)
    assert any("no decision of the policy asked for" in p for p in probs), probs


def test_a3_cells_of_a_kind_the_game_never_built_are_refused(logi):
    spec, tr = logi
    stood = {kn for s in _snaps(tr) for kn in s["machines"]}
    never = next(k.name for k in spec.kinds if k.name not in stood)
    jobs = [_cell(1000.0 + k, job=k + 1, kind=never, items_spent={}) for k in range(20)]  # 20 rocket-silo cells of the review, in a game with no silo
    probs = audit_jobs_vs_trace(spec, tr, jobs)
    assert any("no decision of the policy asked for" in p for p in probs) and any("never show more than 0 machines" in p for p in probs), probs
    assert audit_jobs_vs_trace(spec, tr, [{**j, "status": "failed"} for j in jobs]) == []  # a failed job is undone: no cell


def test_a3_a_cell_cannot_begin_before_its_technology_or_spend_parts_never_made(logi):
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    first = jobs[0]
    gd = spec.gd
    done = set(next(s for s in sorted(_snaps(tr), key=lambda s: s["t"]) if s["t"] >= first["t_start"]).get("techs", []))
    late = next(r.name for r in gd.recipes.values() if not r.enabled and r.name in spec.item_index and r.name not in START_ITEMS
                and not any(r.name in gd.techs[x].unlocks for x in done if x in gd.techs) and any(r.name in t.unlocks for t in gd.techs.values()))
    bad = [{**first, "items_spent": {late: 1}}] + jobs[1:]
    assert any("began at t=" in p and late in p for p in audit_jobs_vs_trace(spec, tr, bad))
    rich = [{**first, "items_spent": {"iron-plate": 10 ** 7}}] + jobs[1:]
    assert any("parts that were never made" in p and "iron-plate" in p for p in audit_jobs_vs_trace(spec, tr, rich))
    assert audit_jobs_vs_trace(spec, tr, jobs) == []


def test_a3_the_reader_of_the_job_log_ignores_fields_it_does_not_know(logi, tmp_path):
    from factorio_rl.trace import load_jobs
    spec, tr = logi
    jobs = [{**j, "actual_ticks_by_phase": {"walk": 100, "place": 40}, "future_field": [1, 2]} for j in _cells_of(tr, spec)]
    _write(tmp_path / "j.jsonl", jobs)
    got = load_jobs(tmp_path / "j.jsonl", spec.items, spec.kind_index)
    assert audit_jobs_vs_trace(spec, tr, got) == [] and got[0]["future_field"] == [1, 2]


# ------------------------------------------------------------------------------------------------ A4: what the removal rule allows is a capacity, charged once
def test_a4_the_hidden_removals_are_the_capacity_and_a_share_of_the_flow_not_a_sum_over_reports(dflt):
    spec, tr = dflt
    honest = _honest(tr, spec)
    terms = {}
    forged = forge(spec, tr, honest, None, rules="new", terms=terms)
    assert audit_counters(spec, tr, forged) == []
    last = forged[-1]["path"]
    for it, t in terms.items():
        hidden = last[it]["produced"] - last[it]["daemon_removed"]
        assert hidden <= t["held"] + (1 - T.REMOVED_MARGIN) * (t["left"] - t["held"]) + t["hand"] + T.COUNT_ABS + 1.0, it  # capacity once + the margin on the flow + the hand
    # and with more reports (every 30 s instead of 300 s) the forger hides no more of any item
    dense = _honest(tr, spec, step=30.0)
    terms2 = {}
    forged2 = forge(spec, tr, dense, None, rules="new", terms=terms2)
    assert audit_counters(spec, tr, forged2) == []
    for it in terms:
        h1 = last[it]["produced"] - last[it]["daemon_removed"]
        h2 = forged2[-1]["path"][it]["produced"] - forged2[-1]["path"][it]["daemon_removed"]
        assert h2 <= h1 + 1.0, it


# ------------------------------------------------------------------------------------------------ A5: a blind last report is bounded
def _stale(tr):
    out = copy.deepcopy(tr)
    out.steps[-1].pop("final", None)
    out.episode = out.episode or {"launched": False}
    assert terminal_is_stale(out)
    return out


def test_a5_a_blind_last_report_cannot_claim_more_than_the_rates_allow(dflt):
    spec, tr = dflt
    st = _stale(tr)
    honest = _honest(st, spec)
    assert audit_counters(spec, st, honest) == []  # a genuine game without its final snapshot still passes
    last_known = max(float(s["t"]) for s in [st.start] + [x["after"] for x in st.steps[:-1]])
    assert honest[-1]["t"] > last_known  # the last report lies inside the last decision: it is blind
    for item, field in (("wood", "produced"), ("iron-plate", "produced"), ("coal", "consumed"), ("iron-ore", "daemon_removed")):
        lie = copy.deepcopy(honest)
        d = lie[-1]["path"].setdefault(item, {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0})
        d[field] = 1e12
        probs = audit_counters(spec, st, lie)
        assert probs and item in probs[0], (item, field, probs)
    vs = le.virtual_share(spec, [{**honest[-1], "path": {**honest[-1]["path"], "wood": {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 1e12, "daemon_removed": 0.0}}}], None, st)
    assert vs["virtual"] < 0.05  # what the forgery did before: virtual share 0.000, exit 0


# ------------------------------------------------------------------------------------------------ A6: the downgrade
def test_a6_a_version_1_pass_is_not_a_plain_pass_and_a_deleted_stamp_is_refused(dflt, tmp_path, capsys):
    spec, tr = dflt
    old = _v1(tr)
    good = _honest(old, spec)
    _, path = _game(tmp_path, old, good, name="v1.jsonl")
    assert _audit_main(path) == 4
    out = capsys.readouterr().out
    assert "audited under version 1 rules (weaker)" in out and "exit 4" in out
    assert _audit_main(path, "--allow-v1") == 0 and "audited under version 1 rules (weaker)" in capsys.readouterr().out
    # a version-1 FINDING is still a finding, not a 4
    bad = copy.deepcopy(good)
    for r in bad:
        r["path"]["iron-plate"].update(daemon_inserted=0.0)
        for sc in r["moved"].values():
            sc["inserted"].pop("iron-plate", None)
    _, path2 = _game(tmp_path, old, bad, name="v1bad.jsonl")
    assert _audit_main(path2, "--allow-v1") == 1
    capsys.readouterr()
    # the downgrade: the stamp deleted and the consumed keys deleted. The recorder stamps audit_revision with it: that header is REFUSED
    down = copy.deepcopy(tr)
    assert down.meta["audit_revision"] == AUDIT_REVISION
    down.meta.pop("snapshot_version")
    for s in _snaps(down):
        s.pop("consumed", None)
    _, path3 = _game(tmp_path, down, good, name="down.jsonl")
    assert _audit_main(path3) == 2 and "stamp was removed" in capsys.readouterr().err
    with pytest.raises(ValueError, match="stamp was removed"):
        check_stamp(down)
    # deleting both stamps leaves a version-1 audit, which never exits 0 and never says plainly AUDITED
    down.meta.pop("audit_revision")
    _, path4 = _game(tmp_path, down, good, name="down2.jsonl")
    assert _audit_main(path4) == 4 and rules_version(down) == 1


def test_a6_logi_eval_never_labels_a_version_1_game_plainly_audited(dflt):
    spec, tr = dflt
    old = _v1(tr)
    good = _honest(old, spec)
    r1 = {**le.evaluate_trace(old, spec, counters=good, counters_file="present"), "trace": "v1.jsonl"}
    h = r1["header"]
    assert h["audit"]["status"] == "audited" and h["rules_version"] == 1 and h["audit_revision"] == 1  # the revision its own header carries: _v1 has no stamp
    text = le.format_results([r1])
    assert "AUDITED UNDER VERSION 1 RULES (WEAKER)" in text and "AUDIT AUDITED (" not in text
    h2 = {**le.evaluate_trace(tr, spec, counters=_honest(tr, spec), counters_file="present"), "trace": "v2.jsonl"}
    assert "AUDIT AUDITED (rules v2" in le.format_results([h2])


# ------------------------------------------------------------------------------------------------ A9: an earlier game of the same name moves aside, trace and sidecars together
def test_a9_move_aside_takes_the_old_trace_with_its_sidecars(tmp_path):
    runs = tmp_path / "runs" / "play"
    runs.mkdir(parents=True)
    (runs / "old.jsonl").write_text("{}\n")
    for suf in T.SIDECAR_SUFFIXES:
        (runs / f"old{suf}").write_text("{}\n")
    (runs / "other.jsonl").write_text("{}\n")
    moved = move_aside(runs / "old.jsonl", stamp="T1")
    assert len(moved) == 1 + len(T.SIDECAR_SUFFIXES)
    assert sorted(p.name for p in runs.iterdir()) == ["other.jsonl", "replaced"]  # nothing of the old game is left next to where the new one is written
    assert (runs / "replaced" / "old.T1" / "old.jsonl").exists() and (runs / "replaced" / "old.T1" / "old.counters.jsonl").exists()
    assert move_aside(runs / "old.jsonl") == []  # no earlier game: nothing to do
    (runs / "old.jsonl").write_text("{}\n")
    assert len(move_aside(runs / "old.jsonl", stamp="T1")) == 1 and (runs / "replaced" / "old.T1-1" / "old.jsonl").exists()  # the same second: a new folder


# ------------------------------------------------------------------------------------------------ A10: a marked game does not say the counters cover the game
def test_a10_a_marked_game_does_not_print_that_the_counters_cover_the_game(dflt, tmp_path, capsys):
    spec, tr = dflt
    honest = _honest(tr, spec)
    _, path = _game(tmp_path, tr, honest, name="m.jsonl")
    sidecar_path(path, ".final_report_missing.json").write_text(json.dumps(MARKER))
    assert _audit_main(path) == 3
    out = capsys.readouterr().out
    assert "UNAUDITED" in out and "and the counters cover the game" not in out and "final-report marker says its counters do not cover the game" in out
    _, path2 = _game(tmp_path, tr, honest, name="n.jsonl")
    assert _audit_main(path2) == 0 and "and the counters cover the game" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ A7: the virtual-share guard knows the residual; the job floor
def _lc_sets(script_v, learned_v, hours=8.0, **kw):
    from test_logi_compare import _sets
    s, l = _sets({"vshare": script_v, "p_ok": 0.80, "jobs_per_game": 60, **kw.get("s", {})}, {"vshare": learned_v, "p_ok": 0.97, "ticks": 2000.0, "jobs_per_game": 60, **kw.get("l", {})})
    for g in s + l:
        g["game_hours"], g["audit_revision"] = hours, AUDIT_REVISION
    return s, l


def test_a7_a_small_gap_in_virtual_share_is_no_evidence_and_a_large_one_still_fails():
    from test_logi_compare import RULE, lc
    rule = lc.Rule(boots=400)  # the rule's own floor of 800 jobs: the sets have 960 jobs each
    s, l = _lc_sets(0.60, 0.61)  # a 0.01 gap: master's zero-slack guard flipped WIN to NO WIN here
    res = lc.compare_sets(s, l, "trips", rule)
    assert res["verdict"] == "win", res["reasons"]
    g = next(x for x in res["guards"] if x["name"] == "virtual share")
    assert g["ok"] and "within the spread between seeds" in g["note"] and "no evidence either way" in g["note"]
    assert res["audit_rules"]["virtual_share_residual"] == T.residual_virtual_share(8.0) == 0.30 and res["audit_rules"]["audit_revision"] == AUDIT_REVISION
    text = lc.format_compare(res)
    assert "residual of the virtual share for games of this length: 0.30" in text and "snapshot versions script [2], learned [2]" in text and "residual" in text
    s, l = _lc_sets(0.60, 0.60 + 0.31)  # more than the residual: clearly more virtual
    res = lc.compare_sets(s, l, "trips", rule)
    assert res["verdict"] == "no win" and any("virtual share" in x for x in res["reasons"])
    s, l = _lc_sets(0.60, 0.40)  # less virtual: fine, as before (and nothing is claimed beyond the residual)
    assert lc.compare_sets(s, l, "trips", rule)["verdict"] == "win"
    # the residual is by game length: a 1 h game has the larger one; a record without game_hours keeps zero slack
    assert T.residual_virtual_share(1.0) == 0.45 and T.residual_virtual_share(4.6) == 0.30 and T.residual_virtual_share(20.0) == 0.30
    s, l = _lc_sets(0.60, 0.61, hours=1.0)
    assert lc.compare_sets(s, l, "trips", rule)["audit_rules"]["virtual_share_residual"] == 0.45
    for g in s + l:
        g.pop("game_hours")
    assert lc.compare_sets(s, l, "trips", rule)["audit_rules"]["virtual_share_residual"] == 0.0
    assert lc.compare_sets(s, l, "trips", rule)["verdict"] == "no win"


def test_a7_the_floor_is_800_jobs_and_audit_revisions_must_match():
    from test_logi_compare import _sets, lc
    assert lc.Rule().min_jobs == 800 and lc.Rule().margin == 0.05
    s, l = _sets({"p_ok": 0.80}, {"p_ok": 0.97})  # 240 jobs each
    res = lc.compare_sets(s, l, "trips", lc.Rule(boots=400))
    assert res["verdict"] == "no verdict" and any("at least 800" in x for x in res["floor_problems"])
    s, l = _lc_sets(0.60, 0.60)
    for g in l:
        g["audit_revision"] = AUDIT_REVISION - 1
    res = lc.compare_sets(s, l, "trips", lc.Rule(boots=400))
    assert res["verdict"] == "no verdict" and any("audit revisions differ" in x for x in res["floor_problems"])


def test_a3_a_rebuild_needs_a_build_decision_of_its_kind(logi):
    spec, tr = logi
    stood = {kn for s in _snaps(tr) for kn in s["machines"]}
    never = next(k.name for k in spec.kinds if k.name not in stood)
    rebuild = _cell(1000.0, job=1, kind=never, items_spent={}, job_type="rebuild", format="logi-job/3")
    assert any("a rebuild of" in p and never in p for p in audit_jobs_vs_trace(spec, tr, [rebuild]))
    kind = next(j["kind"] for j in _cells_of(tr, spec))
    ok = _cell(float(tr.steps[-1]["after"]["t"]) - 100.0, job=1, kind=kind, items_spent={}, job_type="rebuild", format="logi-job/3")
    assert not any("a rebuild of" in p for p in audit_jobs_vs_trace(spec, tr, [ok]))


# ------------------------------------------------------------------------------------------------ A4: the sampling slack on consumption is 3 %, not the productivity allowance of 10 %
def test_a4_consumption_cannot_exceed_what_was_delivered_by_more_than_the_sampling_slack(dflt):
    spec, tr = dflt
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest) == []
    big = 1.0e5  # the 100 items of absolute slack must not hide the ratio
    lie = copy.deepcopy(honest)  # inserts at 1/1.07 of the consumption: master's 10 % allowed it
    for r in lie:
        d = r["path"]["iron-plate"]
        d["consumed"] = big
        d["daemon_inserted"] = d["consumed"] / 1.07
        r["moved"].setdefault("ingredients", {"inserted": {}, "removed": {}})["inserted"]["iron-plate"] = d["daemon_inserted"]
    assert any("iron-plate: path.consumed" in p and "machines consumed what no counted mover delivered" in p for p in audit_counters(spec, tr, lie))
    ok = copy.deepcopy(honest)  # the sampling slack that remains (3 %) is still there
    for r in ok:
        d = r["path"]["iron-plate"]
        d["consumed"] = big
        d["daemon_inserted"] = d["consumed"] / 1.02
        r["moved"].setdefault("ingredients", {"inserted": {}, "removed": {}})["inserted"]["iron-plate"] = d["daemon_inserted"]
    assert not any("iron-plate: path.consumed" in p and "no counted mover delivered" in p for p in audit_counters(spec, tr, ok))


def test_a2_an_item_the_counters_mention_must_be_in_the_statistics(dflt):
    spec, tr = dflt
    honest = _honest(tr, spec)
    assert not any("no snapshot of the trace has it" in p for p in audit_statistics(spec, tr, _snaps(tr), honest))
    gone = copy.deepcopy(tr)
    for s in _snaps(gone):
        s["produced"].pop("iron-plate", None)
        s["consumed"].pop("iron-plate", None)
    probs = audit_statistics(spec, gone, _snaps(gone), honest)
    assert any("counters' paths mention iron-plate" in p and "its production statistic" in p for p in probs)
    assert any("counters' paths mention iron-plate" in p and "its consumption statistic" in p for p in probs)


def test_a4_removals_hidden_beyond_the_capacity_and_the_margin_are_refused_at_any_report_spacing(dflt):
    spec, tr = dflt
    for step in (300.0, 30.0):  # the allowance is taken once over the game, so denser reports give a forger nothing
        honest = _honest(tr, spec, step=step)
        assert audit_counters(spec, tr, honest) == []
        lie = copy.deepcopy(honest)
        for r in lie:
            r["path"]["iron-plate"]["daemon_removed"] *= 0.5
            r["moved"].setdefault("ingredients", {"inserted": {}, "removed": {}})["removed"]["iron-plate"] = r["path"]["iron-plate"]["daemon_removed"]
        assert any("iron-plate: path.produced" in p and "daemon removed only" in p for p in audit_counters(spec, tr, lie)), step


# ------------------------------------------------------------------------------------------------ the real builder is part of a game's identity (manager's addition)
def test_builder_setting_absent_is_the_stand_in_and_a_dict_is_canonical():
    assert T.real_builder_setting({}) is None and T.real_builder_setting({"real_builder": False}) is None
    assert T.real_builder_setting({"real_builder": True}) is True
    a = T.real_builder_setting({"real_builder": {"place_ticks": 4, "margin": 1}})
    assert a == T.real_builder_setting({"real_builder": {"margin": 1, "place_ticks": 4}}) and a["place_ticks"] == 4
    assert "stand-in" in T.builder_label(None) and "REAL BUILDER" in T.builder_label(True) and "place_ticks=4" in T.builder_label(a)


def test_audit_meta_and_job_records_must_agree_on_the_real_builder(logi):
    spec, tr = logi
    plain = _cell(100.0, format="logi-job/3", job_type="build")
    e3 = _cell(100.0, format="logi-job/3", job_type="build", executor="e3")
    def says(meta_builder, job):
        t = copy.deepcopy(tr)
        if meta_builder is not None:
            t.meta["real_builder"] = meta_builder
        return [p for p in audit_jobs_vs_trace(spec, t, [job]) if "executor" in p]
    assert says(None, plain) == [] and says(True, e3) == [] and says({"place_ticks": 4}, e3) == []  # agreeing games (and every old trace) pass
    assert any("says the real builder ran" in p for p in says(True, plain))  # the meta claims the builder, the job record does not
    assert any("'e3'" in p and "does not say" in p for p in says(None, e3))  # the job record claims the builder, the meta does not
    # a failed job and a non-build job do not need it; unknown fields are tolerated by the reader
    failed = _cell(100.0, format="logi-job/3", job_type="build", status="failed", placements=0)
    assert says(True, failed) == []


def test_logi_eval_names_the_builder_and_never_groups_games_that_differ_in_it(dflt):
    spec, tr = dflt
    def res(builder, name):
        t = copy.deepcopy(tr)
        if builder is not None:
            t.meta["real_builder"] = builder
        return {**le.evaluate_trace(t, spec, counters=_honest(t, spec), counters_file="present"), "trace": name}
    a, b, c, d = res(None, "a"), res(True, "b"), res({"place_ticks": 4}, "c"), res({"place_ticks": 6}, "d")
    assert a["header"]["real_builder"] is None and "stand-in" in a["header"]["builder_label"]
    text = le.format_results([a, b, c, d])
    assert text.count("== variant") == 4  # four builder settings, four groups
    assert "builder stand-in (no real builder)" in text and "builder REAL BUILDER (place_ticks=4)" in text and "builder REAL BUILDER (place_ticks=6)" in text
    assert le.format_results([a, {**a, "trace": "a2"}]).count("== variant") == 1  # the same setting still groups


def test_logi_compare_gives_no_verdict_when_the_sets_differ_in_the_builder_unless_it_is_the_comparison():
    from test_logi_compare import lc
    rule = lc.Rule(boots=400)
    s, l = _lc_sets(0.60, 0.61)
    assert lc.compare_sets(s, l, "trips", rule)["verdict"] == "win"  # no builder in either set: nothing changes
    l2 = [{**g, "real_builder": {"place_ticks": 4}} for g in l]
    res = lc.compare_sets(s, l2, "trips", rule)
    assert res["verdict"] == "no verdict" and any("real builder" in r and "--builder-vs-standin" in r for r in res["reasons"])
    assert lc.compare_sets(s, l2, "trips", lc.Rule(boots=400, builder_vs_standin=True))["verdict"] == "win"  # explicitly the builder against the stand-in
    assert lc.compare_sets(s, l, "trips", lc.Rule(boots=400, builder_vs_standin=True))["verdict"] == "no verdict"  # the flag with no difference is a mistake
    mixed = l2[:1] + l[1:]  # one set mixing the builder and the stand-in is never a set
    assert lc.compare_sets(s, mixed, "trips", lc.Rule(boots=400, builder_vs_standin=True))["verdict"] == "no verdict"


# ------------------------------------------------------------------------------------------------ the Opus review's fixes
def _real_with_jobs(tr, techs_key):
    out = copy.deepcopy(tr)
    out.backend = "real"
    for s in _snaps(out):
        if techs_key:
            s["techs"] = list(s.get("techs") or [])
        else:
            s.pop("techs", None)
    return out


def test_a_real_game_whose_snapshots_have_no_techs_key_is_unaudited_not_a_finding(logi):
    spec, tr = logi
    job = _cell(100.0, format="logi-job/3", job_type="build", items_spent={})
    lacking = _real_with_jobs(tr, techs_key=False)
    assert T.jobs_evidence_missing(lacking, [job]) and not any("technolog" in p for p in audit_jobs_vs_trace(spec, lacking, [job]))  # missing evidence, not a finding
    st = le.audit_status(spec, lacking, _honest(tr, spec), "present", jobs=[job])
    assert st["status"] == "unaudited" and any("techs" in p for p in st["problems"])
    present = _real_with_jobs(tr, techs_key=True)  # the key with an empty list before the first research is fine
    for s in _snaps(present):
        s["techs"] = []
    assert T.jobs_evidence_missing(present, [job]) == []
    assert T.jobs_evidence_missing(tr, [job]) == []  # a simulator trace: not asked
    assert T.jobs_evidence_missing(lacking, []) == [] and T.jobs_evidence_missing(lacking, None) == []  # no job log: nothing to check


def test_the_machine_pair_cap_is_enforced_at_its_edge(dflt, monkeypatch):
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    honest = _honest(tr, spec)
    part = _acid_like(honest)
    passed = max(r["path"]["water"]["produced"] - r["path"]["water"]["daemon_removed"] for r in part)
    monkeypatch.setattr(spec.gd, "fluid_boxes", {})  # no fluid boxes: their volume (665 400 for 50 machines of each kind) would hide the cap; the bound is then cap x (1 + PRODUCED_UPPER) + COUNT_ABS
    vol = 0.0
    c_under = (passed - vol - T.COUNT_ABS) / (1 + T.PRODUCED_UPPER) + 1.0  # the bound is cap x (1 + PRODUCED_UPPER) + volume + COUNT_ABS: one item above the flow
    monkeypatch.setattr(T, "_direct_cap", lambda *a, **k: c_under)
    assert not any("passed on directly between machines" in p for p in audit_counters(spec, tr, part))  # just under: passes
    monkeypatch.setattr(T, "_direct_cap", lambda *a, **k: c_under - 3.0)
    assert any("passed on directly between machines" in p for p in audit_counters(spec, tr, part))  # just over: refused (a cap 100 times looser passes this)


def test_the_cells_removal_credit_is_capped_by_what_the_cells_could_take_out(logi):
    spec, tr = logi
    forged = _flow(_honest(tr, spec), hide=True)  # the daemon's removals hidden behind real_moves that no cell could have made
    probs = audit_coverage(spec, tr, forged, jobs=[_cell(100.0)])
    assert any("daemon removed only" in p and "real cells could have taken out" in p for p in probs), probs


def test_the_audit_revision_of_a_game_is_the_one_its_trace_was_recorded_under(dflt):
    spec, tr = dflt
    assert T.trace_audit_revision(tr) == AUDIT_REVISION
    old = copy.deepcopy(tr)
    old.meta.pop("audit_revision")
    assert T.trace_audit_revision(old) == 1  # absent: revision 1
    assert le.evaluate_trace(tr, spec, counters=_honest(tr, spec), counters_file="present")["header"]["audit_revision"] == AUDIT_REVISION
    assert le.evaluate_trace(old, spec, counters=_honest(old, spec), counters_file="present")["header"]["audit_revision"] == 1  # (it was the reader's constant: a check that could not fail)
    bad = copy.deepcopy(tr)
    bad.meta["audit_revision"] = "2"
    with pytest.raises(ValueError):
        check_trace_numbers(bad)
    from test_logi_compare import lc
    s, l = _lc_sets(0.60, 0.60)
    for g in l:
        g["audit_revision"] = 1  # a game recorded before the fourth review
    res = lc.compare_sets(s, l, "trips", lc.Rule(boots=400))
    assert res["verdict"] == "no verdict" and any("older audit revision" in x for x in res["floor_problems"])
    s, l = _lc_sets(0.60, 0.60)
    for g in s + l:
        g["audit_revision"] = None  # no stamp at all: revision 1 too
    assert any("older audit revision" in x for x in lc.compare_sets(s, l, "trips", lc.Rule(boots=400))["floor_problems"])


@pytest.mark.parametrize("value", [0, 1, "yes", "false", [], 2.5])
def test_a_real_builder_value_that_is_neither_boolean_nor_dict_is_refused(dflt, tmp_path, capsys, value):
    spec, tr = dflt
    with pytest.raises(ValueError, match="real_builder"):
        T.real_builder_setting({"real_builder": value})
    bad = copy.deepcopy(tr)
    bad.meta["real_builder"] = value
    with pytest.raises(ValueError, match="real_builder"):
        check_trace_numbers(bad)
    _, path = _game(tmp_path, bad, _honest(tr, spec))
    assert _audit_main(path) == 2 and "real_builder" in capsys.readouterr().err
    assert T.real_builder_setting({"real_builder": True}) is True and T.real_builder_setting({"real_builder": {}}) is True


def test_logi_compare_marks_a_length_class_the_residual_was_never_measured_on():
    from test_logi_compare import lc
    rule = lc.Rule(boots=400)
    s, l = _lc_sets(0.60, 0.61, hours=8.0)
    res = lc.compare_sets(s, l, "trips", rule)
    assert not res["audit_rules"]["unmeasured_length"] and "UNMEASURED LENGTH CLASS" not in lc.format_compare(res)
    s, l = _lc_sets(0.60, 0.61, hours=10.8)
    res = lc.compare_sets(s, l, "trips", rule)
    assert res["audit_rules"]["unmeasured_length"] and "UNMEASURED LENGTH CLASS" in lc.format_compare(res)


def test_move_aside_collision_missing_sidecars_and_a_file_held_open(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    trace = runs / "g.jsonl"
    def make(*sufs):
        trace.write_text("t\n")
        for s in sufs:
            T.sidecar_path(trace, s).write_text("s\n")
    make(".counters.jsonl")  # only some sidecars exist: the missing ones are no error
    moved = move_aside(trace, stamp="X")
    assert {p.name for p in moved} == {"g.jsonl", "g.counters.jsonl"} and not trace.exists()
    assert sorted(p.name for p in (runs / "replaced" / "g.X").iterdir()) == ["g.counters.jsonl", "g.jsonl"]
    make(".jobs.jsonl")  # the same stamp again: a new directory, nothing overwritten
    move_aside(trace, stamp="X")
    assert (runs / "replaced" / "g.X-1" / "g.jobs.jsonl").exists() and (runs / "replaced" / "g.X" / "g.jsonl").exists()
    assert move_aside(trace, stamp="X") == []  # nothing there: nothing moved
    make(".counters.jsonl", ".jobs.jsonl")  # a sidecar another process holds open: nothing may be half moved
    real_replace = T.os.replace
    def locked(src, dst):
        if str(src).endswith(".jobs.jsonl"):
            raise PermissionError(13, "in use")
        return real_replace(src, dst)
    monkeypatch.setattr(T.os, "replace", locked)
    with pytest.raises(OSError, match=r"g\.jobs\.jsonl"):
        move_aside(trace, stamp="Y")
    monkeypatch.undo()
    assert trace.exists() and T.sidecar_path(trace, ".counters.jsonl").exists() and T.sidecar_path(trace, ".jobs.jsonl").exists()  # everything is still where it was
    assert not (runs / "replaced" / "g.Y").exists()


def test_a_cell_whose_earlier_game_cannot_be_moved_aside_is_missing_and_no_game_starts(tmp_path, monkeypatch):
    args = SimpleNamespace(seeds=[100, 200], enemies="off", lock_file=None, tag="t", instance=0)
    monkeypatch.setattr(le, "ROOT", tmp_path)
    monkeypatch.setattr(le, "play_cmd", lambda *a, **k: ["play"])
    def locked(path):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(le, "move_aside", locked)
    def no_game(*a, **k):
        raise AssertionError("a game was started over an earlier one")
    monkeypatch.setattr(le.subprocess, "Popen", no_game)
    missing = []
    assert le.run_set(args, missing) == []
    assert [m.split(":")[0] for m in missing] == ["logi_t_off_s100", "logi_t_off_s200"] and all("not run" in m for m in missing)


def test_audit_trace_exits_3_for_a_real_game_with_a_job_log_and_no_techs_key(logi, tmp_path, capsys):
    spec, tr = logi
    counters = _honest(tr, spec)
    job = _cell(100.0, format="logi-job/3", job_type="build", items_spent={})
    def run(with_key):
        t = copy.deepcopy(tr)
        t.backend = "real"
        for s in _snaps(t):
            if with_key:
                s["techs"] = list(s.get("techs") or [])
            else:
                s.pop("techs", None)
        _, path = _game(tmp_path, t, counters, [job], name=f"k{int(with_key)}.jsonl")
        code = _audit_main(path)
        return code, capsys.readouterr().out
    code, out = run(False)
    assert code == 3 and "UNAUDITED" in out and "techs" in out
    code, out = run(True)
    assert code != 3 and "no `techs`" not in out
