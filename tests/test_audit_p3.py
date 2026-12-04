"""Slice P3: the consumption statistic in the trace, the three holes of issue 8, and the final-report outcomes of issue 13.

Every forged trace below is one that the audit of master before this slice (``b4f37a4``/``520008f``) accepted and that is refused now.  ``tests/forger_p3.py`` is the
attacker of issue 8 (every count at the smallest value each rule allows); a forgery "of the old rules" is one built for them.  The old behaviour of a rule is
re-created by patching the one function that changed, so that each test fails when its fix is taken out.  Pure: no Factorio.
"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import factorio_rl.trace as T

from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec
from factorio_rl.trace import (SIDECAR_SUFFIXES, SNAPSHOT_VERSION, Trace, UnknownFingerprint, _craft_ticks_only, _RealCapacity, audit_coverage, audit_counters, terminal_is_stale,
                               audit_real_moves, final_report_is_forced, resolve_forced, sidecar_path, snapshot, spec_for_fingerprint)

from forger_p3 import forge, hidden_share
from test_audit_p2 import MARKER, _cell, _game, _logi
from test_trace import _audit_main, _honest, _short_trace, _v1, _write

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("logi_eval_p3", ROOT / "scripts" / "logi_eval.py")
le = importlib.util.module_from_spec(_spec)
sys.modules["logi_eval_p3"] = le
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


def _zero(recs, item, field):
    """``recs`` with the daemon's ``field`` ("daemon_inserted" or "daemon_removed") of ``item`` hidden everywhere, in ``path`` and in the moved tables (a file the loader accepts)."""
    out = copy.deepcopy(recs)
    for r in out:
        r["path"][item][field] = 0.0
        for sc in r["moved"].values():
            sc["inserted" if field == "daemon_inserted" else "removed"].pop(item, None)
    return out


def _cells8():
    """Eight furnace cells of iron plates, each of the kind ``stone-furnace:iron-plate`` (the cells of the review's table)."""
    return [_cell(120.0 + 5.0 * k, job=k + 1) for k in range(8)]


# ------------------------------------------------------------------------------------------------ the trace records consumption
def test_the_snapshot_records_the_consumption_statistic_and_the_trace_says_so(dflt):
    spec, tr = dflt
    assert SNAPSHOT_VERSION == 3 and tr.meta["snapshot_version"] == 2  # the simulator has no evidence from the mod: version 2
    last = tr.steps[-1]["after"]
    assert isinstance(last["consumed"], dict) and last["consumed"].get("iron-plate", 0.0) > 0
    assert all("consumed" in s for s in [tr.start] + [x["after"] for x in tr.steps])
    # the consumption of fuel is in it (the boilers burn coal): a thing no recipe implies (the simulator has no consumed flow of water; the real game has)
    assert last["consumed"].get("coal", 0.0) > 0
    # nothing else of the snapshot changed: the key is read from RawObs like ``produced``
    raw = copy.deepcopy(__import__("factorio_rl.spec", fromlist=["MacroCodec"]).MacroCodec(spec).blank_raw(1))
    before = snapshot(spec, raw)
    raw.consumed[0, spec.item_index["coal"]] = 12.34
    after = snapshot(spec, raw)
    assert after["consumed"] == {"coal": 12.3} and {k: v for k, v in after.items() if k != "consumed"} == {k: v for k, v in before.items() if k != "consumed"}


def test_a_trace_of_version_1_loads_and_audits_under_its_old_rules(dflt, tmp_path, capsys):
    spec, tr = dflt
    old = _v1(tr)
    good = _honest(old, spec)  # an old executor's counters: consumption as the recipes imply it
    assert audit_counters(spec, old, good) == []
    tr2, path = _game(tmp_path, old, good)
    assert "consumed" not in json.dumps(tr2.start) and _audit_main(path) == 4  # passed under the version 1 rules (fourth review A6: exit 4, never 0)
    capsys.readouterr()
    assert Trace.load(path).meta.get("snapshot_version") is None
    # a stamp of 2 whose snapshots lack consumed is a finding, not a downgrade; a stamp that is not 1, 2 or 3 is refused
    cut = copy.deepcopy(tr)
    cut.steps[3]["after"].pop("consumed")
    assert any("snapshot_version 2" in p and "no consumed" in p for p in audit_coverage(spec, cut, _honest(old, spec)))
    for bad in (4, 0, "2", True, None, 2.0):
        broken = copy.deepcopy(tr)
        broken.meta["snapshot_version"] = bad
        with pytest.raises(ValueError, match="snapshot_version"):
            audit_coverage(spec, broken, good)
    tr2.meta["snapshot_version"] = 7
    tr2.save(path)
    assert _audit_main(path) == 2 and "snapshot_version" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ hole 3: fuel and fluids, and the floor on consumption
def test_a_forger_that_sets_every_count_to_the_old_minimum_is_refused_by_the_consumption_floor(dflt, monkeypatch):
    """The review's forger on a default 0.6 h game: the old audit accepts it (the trace without ``consumed`` is audited under the old rules), the new one does not."""
    spec, tr = dflt
    old = _v1(tr)
    honest = _honest(old, spec)
    forged = forge(spec, old, honest, None, rules="old")
    import factorio_rl.trace as _T
    monkeypatch.setattr(_T, "REMOVED_MARGIN", 0.90)  # the master forger sets the removals at the margin master allowed
    monkeypatch.setattr(_T, "CONSERVATION_UPPER", 0.10)  # and the inserts at the 10 % that master allowed consumption over them (3 % since the fourth review)
    assert audit_counters(spec, old, forged) == []  # the old audit: nothing contradicts it
    monkeypatch.undo()
    honest2 = _honest(tr, spec)
    forged2 = forge(spec, tr, honest2, None, rules="old")
    probs = audit_counters(spec, tr, forged2)
    assert any("consumption statistics" in p and "burnt fuel and fluids" in p for p in probs), probs
    # the consumption of fuel: burnt coal reported as 0 (the review: 86 871 burnt coal)
    for item in ("coal",):
        lie = copy.deepcopy(honest2)
        for r in lie:
            r["path"][item].update(consumed=0.0, daemon_inserted=0.0)
            for sc in r["moved"].values():
                sc["inserted"].pop(item, None)
        assert any(f"{item}: path.consumed" in p and "consumption statistics" in p for p in audit_counters(spec, tr, lie)), item
        assert audit_counters(spec, _v1(tr), lie) == []  # the old rules never looked at the fuel, and a fluid was unbounded
    # more than the game consumed is refused too
    inflated = copy.deepcopy(honest2)
    inflated[-1]["path"]["iron-plate"]["consumed"] *= 3
    inflated[-1]["path"]["iron-plate"]["daemon_inserted"] *= 3
    assert any("exceeds the game's consumption statistics" in p for p in audit_counters(spec, tr, inflated))


def test_the_new_forgery_passes_and_each_axis_one_step_further_is_refused(dflt):
    """The documented residual of the new rules (docs/LOGI_EVAL.md 5.1): the strongest forgery that still passes, and that every count a little lower is refused."""
    spec, tr = dflt
    honest = _honest(tr, spec)
    best = forge(spec, tr, honest, None, rules="new")
    assert audit_counters(spec, tr, best) == []
    for key, factor in (("consumed", 0.9), ("produced", 0.9), ("daemon_inserted", 0.6), ("daemon_removed", 0.3)):
        worse = copy.deepcopy(best)
        for r in worse:
            for it, d in r["path"].items():
                if it in spec.science_packs:
                    continue
                d[key] *= factor
        assert audit_counters(spec, tr, worse), key
    old = forge(spec, tr, honest, None, rules="old")
    new_hidden, old_hidden = hidden_share(spec, tr, best, honest), hidden_share(spec, tr, old, honest)
    assert new_hidden["inserts_hidden"] < old_hidden["inserts_hidden"] - 0.1  # the consumption floor takes more than a tenth of the value of the inserts back


def _with_water_use(tr):
    """The trace with a consumption statistic of water (the real game's boilers and pumps have one; the simulator's water is a production-only stock): 90 % of
    what was produced, cumulative like the statistic."""
    out = copy.deepcopy(tr)
    for s in [out.start] + [x["after"] for x in out.steps]:
        s["consumed"]["water"] = round(0.9 * float(s["produced"].get("water", 0.0)), 1)
    return out


def test_fluids_are_bound_from_snapshot_version_2_on(dflt, monkeypatch):
    spec, tr = dflt
    tr = _with_water_use(tr)
    monkeypatch.setattr(__import__("factorio_rl.trace", fromlist=["x"]), "_direct_cap", lambda *a, **k: None)  # the machine-pair cap has its own tests (tests/test_audit_a4.py); this one is about the balance
    assert tr.steps[-1]["after"]["consumed"]["water"] > 0
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest) == []
    for key, what in (("daemon_inserted", "put in only"), ("daemon_removed", "removed only")):
        lie = copy.deepcopy(honest)
        for r in lie:
            r["path"]["water"][key] = 0.0
            for sc in r["moved"].values():
                sc["inserted" if key == "daemon_inserted" else "removed"].pop("water", None)
        assert any("water" in p and "fluid boxes hold" in p for p in audit_counters(spec, tr, lie)), key  # the fixed shares are gone (A1): the balance refuses it
        assert audit_counters(spec, _v1(tr), lie) == []  # the old rules: fluids unbounded
    # (the consumption floor reaches fluids too: the statistic's water cannot be reported as 0)
    zero = copy.deepcopy(honest)
    for r in zero:
        r["path"]["water"]["consumed"] = 0.0
    assert any("water: path.consumed" in p and "consumption statistics" in p for p in audit_counters(spec, tr, zero))
    # the width of the rule: the shares and the balance go together (here 60 % of the consumption counted and the rest passed on directly is fine, 30 % is not; the genuine games show at least 49 %, docs/LOGI_EVAL.md 5.1)
    part = copy.deepcopy(honest)
    for r in part:
        d = r["path"]["water"]
        d["daemon_inserted"] = 0.60 * d["consumed"]
        d["daemon_removed"] = d["produced"] - (d["consumed"] - d["daemon_inserted"])  # the balance rule: what was made and not taken out is what was consumed without the daemon
    assert audit_counters(spec, tr, part) == []
    for r in part:
        r["path"]["water"]["daemon_inserted"] = 0.30 * r["path"]["water"]["consumed"]
    assert any("water" in p and "fluid boxes hold" in p for p in audit_counters(spec, tr, part))


# ------------------------------------------------------------------------------------------------ hole 1: the allowance goes with the items the cells handle
def test_real_moves_of_an_item_no_cell_handles_are_refused_and_were_not_before(logi, monkeypatch):
    spec, tr = logi
    cells = _cells8()
    rec = lambda t, **rm: {"t": t, "real_moves": rm}
    # the review: with 8 iron-plate furnace cells a real_moves of 792 for circuits, gears, cable and both science packs passed (1.10 x 0 + 100 x 8 = 800)
    odd = {it: 792.0 for it in ("electronic-circuit", "iron-gear-wheel", "copper-cable", "automation-science-pack", "logistic-science-pack")}
    assert any("electronic-circuit" in p and "could have moved" in p for p in audit_real_moves(spec, [rec(1000.0, **odd)], cells))
    # what a cell does handle keeps its allowance: one furnace by t = 1000 s makes at most 1.10 x 282.5 + 100 (per cell that handles the item)
    assert audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 400.0})], [_cell(100.0)]) == []
    assert any("exceeds the 410" in p for p in audit_real_moves(spec, [rec(1000.0, **{"iron-ore": 500.0})], [_cell(100.0)]))
    # the old allowance, re-created: the slack of every cell for every item
    real_at = _RealCapacity.at_items

    def old_at(self, t):
        n, belts, cin, cout, n_in, n_out = real_at(self, t)
        return n, belts, cin, cout, n_in * 0 + n, n_out * 0 + n

    monkeypatch.setattr(_RealCapacity, "at_items", old_at)
    assert audit_real_moves(spec, [rec(1000.0, **odd)], cells) == []
    monkeypatch.undo()
    # the whole forger: the old forgery of an `inserters` game with 8 cells is refused for what it credits to cells that do not handle it
    old = _v1(tr)
    honest = _honest(old, spec)
    forged = forge(spec, old, honest, cells, rules="old")
    assert any(r.get("real_moves", {}).get("iron-gear-wheel", 0.0) > 0 for r in forged)
    probs = audit_counters(spec, old, forged, jobs=cells)
    assert any("could have moved" in p for p in probs), probs
    import factorio_rl.trace as _T
    monkeypatch.setattr(_T, "REMOVED_MARGIN", 0.90)
    monkeypatch.setattr(_T, "CONSERVATION_UPPER", 0.10)
    monkeypatch.setattr(_RealCapacity, "at_items", old_at)
    assert [p for p in audit_counters(spec, old, forged, jobs=cells) if "in the job log began at" not in p] == []  # (the synthetic cells have no BUILD decisions: the job-log rule, test_audit_a4.py) with the old allowance (and the old removal margin) the same file passes
    monkeypatch.undo()


def test_the_conservation_credit_of_real_moves_is_per_item_too(logi):
    """The credit side: a cell that makes plates is no credit for the plates that gear assemblers consume."""
    spec, tr = logi
    cells = _cells8()
    honest = _honest(tr, spec)
    item = max((it for it in honest[-1]["path"] if all(it in r["path"] for r in honest) and it not in ("iron-plate", "iron-ore", "copper-ore", "copper-plate", "steel-plate", "stone", "stone-brick", "coal")),
               key=lambda it: honest[-1]["path"][it]["consumed"])
    assert honest[-1]["path"][item]["consumed"] > 50
    forged = copy.deepcopy(honest)
    for r in forged:  # the item was "moved by real entities": real_moves at what the old rule credited (100 per cell), the daemon's inserts of it removed
        d = r["path"][item]
        hide = min(d["consumed"], 790.0)
        d["daemon_inserted"] = max(0.0, d["daemon_inserted"] - hide)
        for sc in r["moved"].values():
            if item in sc["inserted"]:
                sc["inserted"][item] = d["daemon_inserted"]
        r["real_moves"] = {item: hide}
    probs = audit_counters(spec, tr, forged, jobs=cells)
    assert any(item in p for p in probs), probs


# ------------------------------------------------------------------------------------------------ hole 2: cleared.rocks
def test_cleared_rocks_are_believed_only_up_to_the_rocks_the_job_log_shows(dflt, monkeypatch):
    spec, tr = dflt
    honest = _honest(tr, spec)
    rock = max(c["yields"].get("coal", 0.0) for c in spec.gd.clearables.values() if c["kind"] == "rock")
    assert rock > 0
    lie = copy.deepcopy(honest)
    for r in lie:  # the daemon "took out" none of the coal and stone: the rocks of a 100 000 rock claim gave it
        r["cleared"] = {"trees": 0.0, "rocks": 100_000.0}
        for it in ("coal", "stone"):
            if it in r["path"]:
                for sc in r["moved"].values():
                    sc["removed"].pop(it, None)
                r["path"][it]["daemon_removed"] = 0.0
    assert any("coal" in p and "daemon removed only" in p for p in audit_counters(spec, tr, lie)), audit_counters(spec, tr, lie)
    # the old rule: the claim lowers the floor of every item by the best rock
    monkeypatch.setattr(_RealCapacity, "rocks_by", lambda self, t: 1e18)
    assert audit_counters(spec, tr, lie) == []
    monkeypatch.undo()
    # rocks that the job log shows are believed, exactly that many: a job with clearing.rocks = 3 lowers the floor by 3 x the best rock
    spec2 = _logi()
    cell = _cell(100.0, clearing={"trees": 0, "rocks": 3})
    assert _RealCapacity(spec2, [cell]).rocks_by(50.0) == 0.0 and _RealCapacity(spec2, [cell]).rocks_by(100.0) == 3.0
    assert _RealCapacity(spec2, [cell, _cell(900.0, clearing={"trees": 2, "rocks": 4}, status="failed")]).rocks_by(1000.0) == 7.0  # a failed job cleared its site too


# ------------------------------------------------------------------------------------------------ the last report is checked even when blind
def test_a_blind_last_report_is_held_to_the_conservation_and_the_floors(dflt, tmp_path):
    spec, tr = dflt
    stale = copy.deepcopy(tr)
    stale.steps[-1].pop("final", None)  # recorded before the final snapshot was taken: the last decision's statistics are unknown
    stale.episode = stale.episode or {"steps": len(stale.steps)}
    honest = _honest(stale, spec)
    assert audit_coverage(spec, stale, honest) == []
    last_known = max(s["after"]["t"] for s in stale.steps[:-1])
    blind = [r for r in honest if r["t"] > last_known + 1e-6]
    assert blind, "the last report must lie inside the last decision"
    for key, why in (("daemon_inserted", "hidden"), ("daemon_removed", "daemon removed only")):
        lie = copy.deepcopy(honest)
        d = lie[-1]["path"]["iron-plate"]
        d[key] = 0.0
        probs = audit_coverage(spec, stale, lie)
        assert any(why in p for p in probs), (key, probs)  # a blind report skipped every conservation rule before
        assert lie[-1]["t"] > last_known
    # the floor against the statistics known so far (cumulative, so it holds): consumption lowered to nothing in the last report
    low = copy.deepcopy(honest)
    for it, d in low[-1]["path"].items():
        if it not in spec.science_packs:
            d["consumed"] = 0.0
    assert any("consumption statistics" in p for p in audit_coverage(spec, stale, low))
    # no false alarm: the hand crafts of the last decision are an allowance (its action is known)
    assert audit_coverage(spec, stale, honest) == []


def test_a_genuine_blind_last_report_with_hand_crafts_in_its_last_decision_passes(dflt):
    """The honest counters of a game whose LAST decision hand-crafted items, audited against a trace whose final snapshot was not recorded (the last
    snapshot repeats the step before): the report is blind, the crafts are in the statistics but in no snapshot, and the audit must allow them.  Over every
    hand-crafting decision of the fixture it passes.  It does NOT show that the allowance is needed (see the note at the end)."""
    import factorio_rl.flow as _flow

    spec, tr = dflt
    real = _flow.hand_flows
    ks = [i for i in range(3, len(tr.steps) - 1) if sum(real(spec, [tr.steps[i]])[1].values()) > 0 and sum(real(spec, [tr.steps[i]])[0].values()) > 0]
    assert ks, "the fixture trace has no hand-crafting decision"
    for k in ks:
        true = copy.deepcopy(tr)
        true.steps = true.steps[: k + 1]
        true.steps[-1]["final"] = True
        true.episode = true.episode or {"steps": len(true.steps)}
        honest = _honest(true, spec)  # what an honest executor reports for the game that really ended at step k
        # a real daemon never carries what the character's hand crafts used up (they come out of its own inventory): the last decision's hand consumption is in the
        # statistic and in path.consumed, but not in daemon_inserted
        if len(honest) < 2:
            continue
        last, before = honest[-1], honest[-2]
        for it, v in real(spec, [true.steps[-1]])[1].items():
            d = last["path"].get(it)
            if not d:
                continue
            cut = min(v, d["daemon_inserted"] - before["path"].get(it, {}).get("daemon_inserted", 0.0))
            d["daemon_inserted"] -= max(cut, 0.0)
            for name, sc in last["moved"].items():
                if cut > 0 and sc["inserted"].get(it):
                    take = min(cut, sc["inserted"][it] - before["moved"].get(name, {}).get("inserted", {}).get(it, 0.0))
                    sc["inserted"][it] -= max(take, 0.0)
                    cut -= max(take, 0.0)
        stale = copy.deepcopy(true)
        stale.steps[-1].pop("final")
        t_end = stale.steps[-1]["after"]["t"]
        stale.steps[-1]["after"] = {**copy.deepcopy(stale.steps[-2]["after"]), "t": t_end}
        assert terminal_is_stale(stale) and honest[-1]["t"] > stale.steps[-2]["after"]["t"]
        assert audit_coverage(spec, stale, honest) == [], (k, audit_coverage(spec, stale, honest))
    # NOT pinned: no hand-crafting decision of the fixture (0.6 h simulator game) uses more than the 100 items of absolute slack, so the same report also
    # passes without the allowance; a game with a large hand-crafting decision at its end would be needed (docs/LOGI_EVAL.md 5.1 says the allowance is unpinned).


def test_the_trace_stamp_of_the_forced_report_cannot_be_switched_off_by_a_settings_file(dflt, tmp_path, capsys):
    spec, tr = dflt
    good = _honest(tr, spec)
    cut = good[:-1]
    tr2, path = _game(tmp_path, tr, cut)
    tr2.meta["final_report_forced"] = True
    tr2.save(path)
    sidecar_path(path, ".logi.json").write_text(json.dumps({"final_report_forced": False}))
    assert _audit_main(path) == 2  # the conflict is refused (it used to switch the one-second rule off and pass)
    assert "final_report_forced" in capsys.readouterr().err
    with pytest.raises(ValueError, match="stamped it"):
        final_report_is_forced(path, tr2)
    with pytest.raises(ValueError, match="stamped it"):
        le.evaluate_trace(tr2, spec, settings={"final_report_forced": False}, counters=cut, counters_file="present", with_eta=False)
    sidecar_path(path, ".logi.json").write_text(json.dumps({"final_report_forced": True}))  # the same value is no conflict
    assert _audit_main(path) == 1
    capsys.readouterr()
    # either alone decides; a non-boolean is refused in both
    assert resolve_forced({}, {}) is False and resolve_forced({"final_report_forced": True}, {}) is True and resolve_forced({}, {"final_report_forced": True}) is True
    with pytest.raises(ValueError):
        resolve_forced({"final_report_forced": "yes"}, {})
    with pytest.raises(ValueError):
        resolve_forced({}, {"final_report_forced": 1})


def _fake_backend(spec, recs):
    be = RealBackend.__new__(RealBackend)
    be.spec = spec
    be.num_envs = 1
    be._job_running = [True]
    be.counter_archive = [[]]
    be._counters = [list(recs)]
    be.job_records = [[]]
    be.job_archive = [[]]
    be.final_report_archive = [[]]
    be.modlog_archive = [[]]
    be.cfg = RealConfig()  # record_log off: no mod log to collect
    be.job_stats = [{"started": 2}]
    be._obs = [{"t": 1234.0}]
    return be


def test_write_sidecars_of_a_running_game_whose_report_fails_writes_the_marker_and_returns(dflt, tmp_path):
    spec, tr = dflt
    spec = _logi()
    good = _honest(tr, MacroSpec())
    recs = good[:3]
    be = _fake_backend(spec, recs)

    def boom(*a, **k):
        raise RuntimeError("the server is gone")

    be._poll_jobs = boom
    be.counters_report = boom
    out = be.write_sidecars(tmp_path / "g.jsonl")
    assert out["counters"] is not None and len(Path(out["counters"]).read_text().splitlines()) == 3  # the lines already taken are written
    marker = json.loads(Path(out["final_report_missing"]).read_text())
    assert marker["what"] == "job abort, final counters report" and "the server is gone" in marker["error"]
    assert marker["last_report_t"] == recs[-1]["t"] and marker["game_t"] == 1234.0
    assert "the server is gone" in be.job_stats[0]["final_report_missing"]  # play.py copies job_stats into the trace's meta
    # and the audit reads that marker: UNAUDITED
    path = tmp_path / "g.jsonl"
    tr2 = copy.deepcopy(tr)
    tr2.save(path)
    assert load_marker(path, tr2)["what"] == marker["what"]
    # a game whose report works writes no marker; a finished game's failure is not swallowed (a bad episode is a bug, not a marker)
    ok = _fake_backend(spec, recs)
    ok._poll_jobs = lambda env, abort=False: None
    ok.counters_report = lambda env, force=False: None
    out = ok.write_sidecars(tmp_path / "h.jsonl")
    assert "final_report_missing" not in out and not sidecar_path(tmp_path / "h.jsonl", ".final_report_missing.json").exists()
    with pytest.raises(IndexError):
        ok.write_sidecars(tmp_path / "i.jsonl", episode=3)


def test_write_sidecars_of_a_finished_game_leaves_the_running_games_job_alone_and_makes_the_directory(dflt, tmp_path):
    """Issue 26 (A11): the files of game 0 are asked for while a job of game 1 runs.  Game 0's records were closed when it ended, so
    nothing of the live game is aborted or reported; and a trace directory that does not exist yet is made."""
    spec, tr = dflt
    recs = _honest(tr, MacroSpec())[:3]
    be = _fake_backend(_logi(), [])
    be.counter_archive, be.job_archive, be.final_report_archive = [[list(recs)]], [[[]]], [[None]]
    called = []
    be._poll_jobs = lambda env, abort=False: called.append("poll")
    be.counters_report = lambda env, force=False: called.append("report")
    out = be.write_sidecars(tmp_path / "new" / "dir" / "g.jsonl", episode=0)
    assert called == [] and be._job_running == [True]
    assert len(Path(out["counters"]).read_text().splitlines()) == 3 and "final_report_missing" not in out
    out = be.write_sidecars(tmp_path / "new" / "dir" / "h.jsonl", episode=1)  # the game in progress: its running job is aborted
    assert called == ["poll"] and out["counters"] is None


def load_marker(path, tr):
    from factorio_rl.trace import load_final_report_marker
    return load_final_report_marker(path, tr)


def test_play_py_deletes_the_sidecars_of_an_earlier_game_of_the_same_name_and_stamps_pieces_only_for_the_real_backend(tmp_path):
    runs = tmp_path / "runs" / "play"
    runs.mkdir(parents=True)
    for suf in SIDECAR_SUFFIXES:
        (runs / f"p3x{suf}").write_text("{}\n")
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "play.py"), "--backend", "sim", "--policy", "scripted", "--logistics", "inserters", "--max-hours", "0.05",
                        "--max-steps", "60", "--name", "p3x", "--quiet"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "removed the files of an earlier game of this name" in r.stdout
    assert (runs / "p3x.jsonl").exists()
    assert [p.name for p in runs.iterdir() if p.name != "p3x.jsonl"] == ["replaced"]  # the earlier game moved aside as a whole (fourth review A9): no sidecar is left beside the new trace
    moved = [q.name for d in (runs / "replaced").iterdir() for q in d.iterdir()]
    assert all(any(m == f"p3x{suf}" for m in moved) for suf in SIDECAR_SUFFIXES)
    tr = Trace.load(runs / "p3x.jsonl")
    assert "pieces" not in tr.meta and "executor_step" not in tr.meta and tr.meta["snapshot_version"] == 2 and "final_report_forced" not in tr.meta


def test_kill_tree_looks_only_for_this_runs_own_orphaned_server(monkeypatch, tmp_path):
    from factorio_rl import paths as _paths

    mine, other = tmp_path / "main" / ".instances", tmp_path / "other" / ".instances"
    monkeypatch.setattr(_paths, "INSTANCES_DIR", mine)
    exe = tmp_path / "factorio" / "bin" / "factorio.exe"
    monkeypatch.setattr(_paths, "factorio_binary", lambda home=None: exe)

    def cmd(base, i, flag="--start-server"):
        wd = base / f"inst{i:02d}"
        return f"{exe} -c {wd}/config.ini --mod-directory {wd}/mods {flag} {wd}/saves/s.zip --server-settings {wd}/server-settings.json --bind 127.0.0.1 --port {34300 + i} --rcon-bind 127.0.0.1:{27300 + i}"

    def row(pid, ppid, start, image, command):
        f = lambda x: "" if x is None else str(x)
        return f"{pid}\t{f(ppid)}\t{f(start)}\t{f(image)}\t{f(command)}"

    t0, PLAY = 1000.0, 500
    ours = row(101, PLAY, t0 + 5, exe, cmd(mine, 94))
    table = "\n".join([
        ours,                                                                   # this run's own orphaned server: found (play.py itself is gone from the table)
        row(102, PLAY, t0 + 5, exe, cmd(other, 94)),                            # another worktree's directory, same ports
        row(103, PLAY, t0 - 50, exe, cmd(mine, 94)),                            # started before this game
        row(104, PLAY, t0 + 5, exe, cmd(mine, 95)),                             # another id
        row(105, PLAY, t0 + 5, exe, cmd(mine, 94, "--start-xx")),               # not a server start
        row(106, PLAY, t0 + 5, tmp_path / "python.exe", f"python play.py {cmd(mine, 94)}"),  # not the Factorio binary, but quotes the same strings
        row(107, 4242, t0 + 5, exe, cmd(mine, 94)),                             # the same directory, a server whose parent is another process (a concurrent run)
        row(108, None, t0 + 5, exe, cmd(mine, 94)),                             # parent id unreadable
        row(109, PLAY, None, exe, cmd(mine, 94)),                               # creation time unreadable
        row(110, PLAY, t0 + 5, None, cmd(mine, 94)),                            # image unreadable
        row(111, PLAY, t0 + 5, exe, None),                                      # command line unreadable
        row(112, PLAY, t0 + 5, exe, f"{exe} --port 34394 --rcon-bind 127.0.0.1:27394"),  # ports alone never match
        "junk",
    ])
    assert le.server_pids(94, PLAY, t0, table) == [101]
    assert le.server_pids(94, PLAY, t0 + 10, table) == []  # the game began after them all
    assert le.server_pids(94, 4242, t0, table) == [107] and le.server_pids(94, 999, t0, table) == []  # only the children of THIS run's play.py
    assert le.server_pids(95, PLAY, t0, table) == [104] and le.server_pids(96, PLAY, t0, table) == []
    assert le.server_pids(94, PLAY, t0, table.replace("inst94", "inst940")) == [] and le.server_pids(9, PLAY, t0, table) == []  # the path is matched with its separator
    # the pid of play.py reused by another process that started after the server: its children are not ours; one that is unreadable is not touched either
    assert le.server_pids(94, PLAY, t0, table + "\n" + row(PLAY, 1, t0 + 60, tmp_path / "x.exe", "x")) == []
    assert le.server_pids(94, PLAY, t0, table + "\n" + row(PLAY, 1, None, tmp_path / "x.exe", "x")) == []
    assert le.server_pids(94, PLAY, t0, table + "\n" + row(PLAY, 1, t0 + 1, tmp_path / "play.exe", "play")) == [101]  # play.py still in the table, started before its server
    monkeypatch.setattr(_paths, "factorio_binary", lambda home=None: (_ for _ in ()).throw(FileNotFoundError("no binary")))
    assert le.server_pids(94, PLAY, t0, table) == []  # the binary this checkout launches is unknown: nothing is provably ours
    monkeypatch.setattr(_paths, "factorio_binary", lambda home=None: exe)
    calls = []
    monkeypatch.setattr(le, "kill_leftover_servers", lambda i, pid, since: calls.append((i, pid, since)) or [101])
    bad = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    bad.wait()
    method = le.kill_tree(bad, instance_id=94, since=t0)  # play.py died before the wall limit
    assert calls == [(94, bad.pid, t0)] and "leftover server" in method and "101" in method
    assert le.kill_tree(bad) == "already exited" and len(calls) == 1  # no instance given: as before
    clean = subprocess.Popen([sys.executable, "-c", "pass"])
    clean.wait()
    assert le.kill_tree(clean, instance_id=94, since=t0) == "already exited" and len(calls) == 1  # a clean exit closed its own server: no search at all
    monkeypatch.setattr(le, "kill_leftover_servers", lambda i, pid, since: [])
    assert le.kill_tree(bad, instance_id=94, since=t0) == "already exited"

# ------------------------------------------------------------------------------------------------ issue 15: the smaller items of the traces and scripts
def test_a_header_without_spec_flags_of_a_craft_ticks_outside_the_table_is_audited(tmp_path, capsys):
    spec = MacroSpec(craft_ticks=60)
    tr, path = _short_trace(tmp_path, spec, hours=0.1)
    assert tr.meta["spec_flags"] == {"craft_ticks": 60}
    with pytest.raises(UnknownFingerprint):  # the flags are checked against the fingerprint, as before
        spec_for_fingerprint(spec.fingerprint, None, {"craft_ticks": 61})
    lines = path.read_text().splitlines()
    head = json.loads(lines[0])
    del head["meta"]["spec_flags"]  # a trace of before the merge: no flags in the header
    path.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")
    got = spec_for_fingerprint(spec.fingerprint)
    assert got.craft_ticks == 60 and got.fingerprint == spec.fingerprint and _craft_ticks_only(spec.fingerprint).craft_ticks == 60
    assert _audit_main(path) == 0
    out = capsys.readouterr().out
    assert "craft_ticks=60" in out and "found by search" in out
    # the same with a flag besides (defence) and a fingerprint that no timing gives
    both = MacroSpec(craft_ticks=45, defence=True)
    assert spec_for_fingerprint(both.fingerprint).craft_ticks == 45 and spec_for_fingerprint(both.fingerprint).defence
    with pytest.raises(UnknownFingerprint):
        spec_for_fingerprint("deadbeef0000")
    assert _craft_ticks_only("deadbeef0000") is None


def test_an_infinite_craft_ticks_in_a_header_is_refused_not_a_traceback(tmp_path, capsys):
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.05)
    for bad in ("Infinity", "-Infinity", "NaN"):
        lines = path.read_text().splitlines()
        head = json.loads(lines[0])
        head["meta"]["spec_flags"] = {"craft_ticks": float(bad.lower().replace("infinity", "inf"))}
        path.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")  # json.dumps writes Infinity / NaN, which json.loads reads back
        with pytest.raises(UnknownFingerprint):
            spec_for_fingerprint(tr.spec_fingerprint, None, {"craft_ticks": float(bad.lower().replace("infinity", "inf"))})
        assert _audit_main(path) == 2
        assert "REFUSED" in capsys.readouterr().err


def test_the_audit_says_which_rule_set_it_applied_and_the_eval_header_carries_it(dflt, tmp_path, capsys):
    spec, tr = dflt
    from factorio_rl.trace import rules_version

    good = _honest(tr, spec)
    tr2, path = _game(tmp_path, tr, good)
    assert _audit_main(path) == 0 and "audit rule set: snapshot version 2" in capsys.readouterr().out
    h = le.load_game(path)["header"]
    assert h["rules_version"] == 2
    old = _v1(tr)
    tr1, path1 = _game(tmp_path, old, _honest(old, spec), name="v1.jsonl")
    assert rules_version(tr1) == 1 and _audit_main(path1) == 4 and "audit rule set: snapshot version 1" in capsys.readouterr().out
    h1 = le.load_game(path1)["header"]
    assert h1["rules_version"] == 1
    assert "rules v1, audit revision 1, the recipe floor" in le.format_results([le.load_game(path1)]) and "rules v2" in le.format_results([le.load_game(path)])


def test_the_fluid_balance_rule_refuses_made_but_not_removed_and_consumed_but_not_inserted_that_do_not_match(dflt, monkeypatch):
    """(made - removed) and (consumed - put in) are the same fluid, the part machines pass on directly: they agree within the fluid boxes' volume (+100)."""
    spec, tr = dflt
    tr = _with_water_use(tr)
    monkeypatch.setattr(__import__("factorio_rl.trace", fromlist=["x"]), "_direct_cap", lambda *a, **k: None)  # the machine-pair cap has its own tests (tests/test_audit_a4.py); this one is about the balance
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest) == []
    ok = copy.deepcopy(honest)
    for r in ok:  # 40 % passed on directly: well inside the shares, and balanced
        d = r["path"]["water"]
        d["daemon_inserted"] = d["consumed"] - 0.4 * d["produced"]
        d["daemon_removed"] = 0.6 * d["produced"]
    assert audit_counters(spec, tr, ok) == []
    bad = copy.deepcopy(ok)
    for r in bad:  # the same shares, but the removals say 60 % was taken out while the inserts say 50 % was passed on directly
        d = r["path"]["water"]
        d["daemon_inserted"] = d["consumed"] - 0.5 * d["produced"]
    probs = audit_counters(spec, tr, bad)
    assert any("water" in p and "fluid boxes hold" in p for p in probs), probs
    assert audit_counters(spec, _v1(tr), bad) == []  # version 1: fluids unbounded


def test_the_removal_margin_is_95_percent_and_a_forgery_between_90_and_95_is_refused(dflt, monkeypatch):
    import forger_p3
    import factorio_rl.trace as _T

    assert _T.REMOVED_MARGIN == 0.95  # the genuine worst slack is 0.972 (docs/LOGI_EVAL.md 5.1)
    spec, tr = dflt
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, forge(spec, tr, honest, None, rules="new")) == []  # the cheapest forgery the margin allows
    monkeypatch.setattr(forger_p3, "REMOVED_MARGIN", 0.92)
    between = forge(spec, tr, honest, None, rules="new")
    assert any("daemon removed only" in p for p in audit_counters(spec, tr, between)), "a forgery at 0.92 of the bound passed: the margin is below 0.95"


def test_play_py_refuses_a_name_with_a_path_separator_or_dots(tmp_path):
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT)}
    for bad in ("../x", "a/b", "a\\b", "..", "x..y", "c:x"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "play.py"), "--backend", "sim", "--name", bad, "--quiet"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and "plain file name" in r.stderr, (bad, r.returncode, r.stderr[-300:])
    assert not (tmp_path / "runs").exists()  # nothing was created or deleted