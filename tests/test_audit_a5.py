"""Issue 40 (the fifth review's audit findings A1 to A7).  Every forged trace here is one that the audit of master (``e995dd6``) accepted and that is refused now.  Pure:
no Factorio.  Where a rule's old behaviour can be re-created by one switch it is (the test says which), so each test fails when its fix is taken out."""
import copy
import sys
from pathlib import Path

import pytest

import factorio_rl.trace as T
from factorio_rl.trace import audit_counters, audit_snapshot_counts, check_trace_numbers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forger_p3 import forge  # noqa: E402
from test_audit_a4 import _cells_of, _snaps, dflt, logi  # noqa: E402,F401  (fixtures)
from test_audit_m3 import _chain, _modlog_records, _v3  # noqa: E402
from test_trace import _honest  # noqa: E402


@pytest.fixture(autouse=True)
def _fluid_tests_edit_machine_counts(request, monkeypatch):
    """The A1 tests put machines into a trace without BUILD decisions (``_with_pair``): the per-snapshot rule of A2 is off for them, on for every other test of this file."""
    if request.node.name.startswith("test_a1"):
        monkeypatch.setattr(T, "audit_snapshot_counts", lambda *a, **k: [])


def _as(tr, backend):
    out = copy.deepcopy(tr)
    out.backend = backend
    return out


# ------------------------------------------------------------------------------------------------ A2: every snapshot
def test_a2_one_edited_snapshot_with_a_million_machines_is_refused(dflt):
    spec, tr = dflt
    assert audit_snapshot_counts(spec, tr) == []
    forged = copy.deepcopy(tr)
    kind = next(iter(_snaps(forged)[-1]["machines"]))
    _snaps(forged)[3]["machines"][kind] = 1e6  # one early snapshot: every allowance took the largest count over the snapshots, only the last was checked
    probs = audit_counters(spec, forged, _honest(forged, spec))
    assert any("valid BUILD decisions" in p for p in probs), probs


def test_a2_five_of_every_item_added_to_the_stock_is_refused(dflt):
    spec, tr = dflt
    forged = copy.deepcopy(tr)
    for s in _snaps(forged)[2:]:
        s["stock"] = {k: float(v) + 5.0 for k, v in s["stock"].items()}
    assert any("production statistic" in p for p in audit_snapshot_counts(spec, forged)), "the slack is one unit in flight, not five"
    one = copy.deepcopy(tr)
    for s in _snaps(one)[2:]:
        s["stock"] = {k: float(v) + 0.5 for k, v in s["stock"].items()}
    assert audit_snapshot_counts(spec, one) == []  # a craft in flight (under one unit) is the genuine games' only excess


# ------------------------------------------------------------------------------------------------ A4: stamp and content
def test_a4_deleted_stamps_with_version_2_content_are_refused_with_a_message(dflt):
    spec, tr = dflt
    forged = copy.deepcopy(tr)
    forged.meta.pop("snapshot_version", None)
    forged.meta.pop("audit_revision", None)
    with pytest.raises(ValueError, match="stamp"):
        check_trace_numbers(forged)
    v3 = _v3(tr)
    v3.meta.pop("snapshot_version", None)
    with pytest.raises(ValueError, match="stamp"):
        check_trace_numbers(v3)


# ------------------------------------------------------------------------------------------------ A3: the job log is witnessed or it is not
def test_a3_a_simulator_trace_with_a_job_log_gets_no_cell_credit(logi):
    spec, tr = logi
    jobs = _cells_of(tr, spec)  # one cell per valid BUILD of the trace: nothing in the trace was edited
    honest = _honest(tr, spec)
    forged = forge(spec, tr, honest, jobs, rules="new")
    real, sim = _as(tr, "real"), _as(tr, "sim")
    assert audit_counters(spec, real, forged, jobs=jobs) == []  # the game of before: passes, and a real game without job lines keeps this credit
    probs = audit_counters(spec, sim, forged, jobs=jobs)
    assert probs and any("real" in p for p in probs), probs
    assert not T.jobs_witness(sim, jobs, None)[0]
    assert audit_counters(spec, sim, honest, jobs=jobs) == []  # an honest simulator game claims no real move: not refused


def _with_job_lines(spec, tr, jobs, v=2, mutate=None):
    v3 = _v3(_as(tr, "real"))
    recs = _modlog_records(spec, v3)
    recs[0]["v"] = v
    if v >= 2:
        for j in jobs:
            recs.append({"k": "job_start", "job": j["job"], "kind": j["kind"], "t": j["t_start"], "tick": int(j["t_start"] * 60)})
            recs.append({"k": "job", "job": j["job"], "kind": j["kind"], "status": j["status"], "t_start": j["t_start"], "t_end": j["t_end"], "t": j["t_end"], "tick": int(j["t_end"] * 60)})
    if mutate:
        mutate(recs)
    return v3, _chain(recs)


def test_a3_the_mods_job_lines_witness_the_job_log_and_a_different_log_is_refused(logi):
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    v3, log = _with_job_lines(spec, tr, jobs)
    assert T.audit_modlog(spec, v3, log, jobs) == [] and T.jobs_witness(v3, jobs, log)[0]
    # a job the mod never logged, a changed kind, a changed status
    extra = jobs + [{**jobs[0], "job": 999}]
    assert any("never logged" in p for p in T.audit_modlog(spec, v3, log, extra)) and not T.jobs_witness(v3, extra, log)[0]
    other = [{**jobs[0], "kind": "lab" if jobs[0]["kind"] != "lab" else "boiler"}] + jobs[1:]
    assert any("is not what the mod logged" in p for p in T.audit_modlog(spec, v3, log, other))
    failed = [{**jobs[0], "status": "failed"}] + jobs[1:]
    assert T.audit_modlog(spec, v3, log, failed)
    # fewer records than lines is a job that ended after the last collection: allowed
    assert T.audit_modlog(spec, v3, log, jobs[:-1]) == []
    # the counters audit refuses the forged file when the log is given
    assert any("never logged" in p for p in audit_counters(spec, v3, _honest(v3, spec), jobs=extra, modlog=log))


def test_a3_a_log_of_format_1_or_none_leaves_the_job_log_unwitnessed_but_not_refused(logi):
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    v3, old = _with_job_lines(spec, tr, jobs, v=1)
    assert T.audit_modlog(spec, v3, old, jobs) == []  # a game of before format 2 audits as it did
    assert not T.jobs_witness(v3, jobs, old)[0] and not T.jobs_witness(v3, jobs, None)[0]


def test_a3_an_unwitnessed_job_credit_does_not_let_the_virtual_share_count_in_logi_compare():
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec_ = importlib.util.spec_from_file_location("logi_compare_a5", root / "scripts" / "logi_compare.py")
    lc = importlib.util.module_from_spec(spec_)
    sys.modules["logi_compare_a5"] = lc
    spec_.loader.exec_module(lc)
    from test_logi_compare import RULE, _sets
    better = {"p_ok": 0.97, "ticks": 2000.0}
    s, l = _sets({"p_ok": 0.80}, better)
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] == "win"
    for g in l:
        g["job_credit_unwitnessed"] = True
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and any("virtual share" in x and "not measured" in x for x in res["reasons"]), res["reasons"]


# ------------------------------------------------------------------------------------------------ A1: the fluids
def _fluid_trace(dflt, *, v3=False, links=None):
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    return spec, (_v3(tr, links=links) if v3 else tr)


def _share(forged, item="water"):
    w = forged[-1]["path"][item]
    return (w["daemon_inserted"] + w["daemon_removed"]) / (w["consumed"] + w["produced"])


def test_a1_the_old_forger_that_hides_every_move_of_a_fluid_is_refused_on_statistics_alone(dflt, monkeypatch):
    """Version 2 (no measured links): the co-owner's forgery on his seed-7026 game lowered ``daemon_inserted`` and ``daemon_removed`` of every oil-chain fluid together; the balance
    held and the pair cap never bound.  Now the floors refuse it from the game's own consumption and production statistics."""
    spec, tr = _fluid_trace(dflt)
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest) == []
    hidden = forge(spec, tr, honest, None, rules="new", new_floors=False)
    assert _share(hidden) < 0.10  # both sides hidden
    monkeypatch.setattr(T, "FLUID_FLOOR_UNMEASURED", 0.0)  # master: no floor
    assert audit_counters(spec, tr, hidden) == []
    monkeypatch.undo()
    probs = audit_counters(spec, tr, hidden)
    assert any("water" in p and "hidden" in p for p in probs), probs


def test_a1_a_forger_at_the_unmeasured_floor_passes_and_is_left_to_the_residual(dflt):
    spec, tr = _fluid_trace(dflt)
    honest = _honest(tr, spec)
    at_floor = forge(spec, tr, honest, None, rules="new")  # the floors of the new rules, exactly
    assert audit_counters(spec, tr, at_floor) == []
    assert 0.10 < _share(at_floor) < 0.60  # it still has to leave about a quarter of the fluid's moves in the counters (less the boxes and COUNT_ABS)


def test_a1_genuine_games_that_pass_a_fluid_on_directly_are_not_refused(dflt):
    from test_audit_a4 import _acid_like
    spec, tr = _fluid_trace(dflt)
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, _acid_like(honest, 0.40)) == []  # the genuine seed-7026 game: 0.40 inserted and 0.50 removed
    assert audit_counters(spec, tr, _acid_like(honest, 0.30)) == []
    assert any("water" in p and "hidden" in p for p in audit_counters(spec, tr, _acid_like(honest, 0.05)))


def test_a1_version_3_with_measured_links_holds_the_full_floor_and_credits_the_segments(dflt, monkeypatch):
    monkeypatch.setattr(T, "FLUID_LINKS_TRUSTED", True)  # off in the audit until a live game shows a join of machine fluid boxes (see the constant)
    from test_audit_a4 import _acid_like
    spec, tr = dflt
    ii = spec.item_index["water"]
    mk = next(k.name for k in spec.kinds if float(spec.kind_out[k.index, ii]) > 0)
    us = next(k.name for k in spec.kinds if float(spec.kind_in[k.index, ii]) > 0)
    _, none = _fluid_trace(dflt, v3=True, links={})  # the mod measured NO segment that joins a maker of water to a user
    honest = _honest(none, spec)
    assert audit_counters(spec, none, honest) == []
    hidden = forge(spec, none, honest, None, rules="new", new_floors=False)
    assert any("water" in p for p in audit_counters(spec, none, hidden))
    at_floor = forge(spec, none, honest, None, rules="new")
    assert audit_counters(spec, none, at_floor) == [] and _share(at_floor) > 0.9  # 0.98 of the consumption and of the production (less the boxes) stays in the counters
    _, joined = _fluid_trace(dflt, v3=True, links={"water": [{"m": {mk: 50.0}, "u": {us: 50.0}}]})  # a segment joins 50 makers to 50 users: direct passing is possible
    assert audit_counters(spec, joined, _acid_like(_honest(joined, spec), 0.40)) == []
    assert audit_counters(spec, none, _acid_like(honest, 0.40))  # but with no segment measured, passing 0.60 of the flow directly is refused


def test_a1_a_fluid_that_only_pumpjacks_make_is_held_to_the_full_floor():
    from factorio_rl.spec import MacroSpec
    pj = T.pumpjack_only_fluids(MacroSpec())
    assert pj.get("crude-oil") is True and not pj.get("water") and not pj.get("sulfuric-acid")


# ------------------------------------------------------------------------------------------------ A7: NaN in the header, the picture and the log move with the game
def test_a7_a_non_finite_ground_ore_in_the_header_is_refused_not_a_traceback(dflt, tmp_path, capsys):
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = dflt
    honest = _honest(tr, spec)
    ores = ("iron-ore", "copper-ore", "coal", "stone")
    for n, bad in enumerate((float("nan"), float("inf"), "lots")):
        t = copy.deepcopy(tr)
        t.meta["ground_ore"] = {"start": {r: 1000.0 for r in ores}, "end": {r: (bad if r == "coal" else 900.0) for r in ores}}
        _, path = _game(tmp_path, t, honest, name=f"nan_{n}.jsonl")
        assert _audit_main(path) == 2
        assert "REFUSED" in capsys.readouterr().out


def test_a7_move_aside_carries_the_picture_and_the_games_log(tmp_path):
    runs = tmp_path / "runs" / "play"
    runs.mkdir(parents=True)
    for name in ("old.jsonl", "old.png", "old.log"):
        (runs / name).write_text("x")
    moved = T.move_aside(runs / "old.jsonl", stamp="T9")
    assert {m.name for m in moved} == {"old.jsonl", "old.png", "old.log"} and sorted(p.name for p in runs.iterdir()) == ["replaced"]


def test_a1_games_of_lua_version_2_already_played_still_audit_under_their_own_rules(dflt):
    """The 18 log-consistent games were recorded by a mod that knew no ``links``: the reader knows lua versions 2 and 3, each with its own rules."""
    spec, tr = dflt
    from test_audit_a4 import _with_pair
    tr = _with_pair(tr, spec)
    v2 = _v3(tr, lua_version=2)
    assert "links" not in v2.start["evidence"] and T.rules_version(v2) == 3
    log = _chain(_modlog_records(spec, v2))
    honest = _honest(v2, spec)
    assert T.audit_modlog(spec, v2, log) == [] and audit_counters(spec, v2, honest, modlog=log) == []
    assert T.fluid_link_cum(spec, [v2.start] + [s["after"] for s in v2.steps]) is None  # no links measured: the unmeasured floor, not the measured one
    hidden = forge(spec, v2, honest, None, rules="new", new_floors=False)
    assert any("water" in p and "hidden" in p for p in audit_counters(spec, v2, hidden, modlog=log))
    check_trace_numbers(v2)  # a lua 2 trace is not refused by the number checks


def _stock_over(spec, tr, item, extra, action):
    """The last snapshot with ``extra`` more ``item`` in stock than start + production allow, and ``action`` as the last decision."""
    from factorio_rl.spec import START_ITEMS
    out = copy.deepcopy(tr)
    last, snap = out.steps[-1], _snaps(out)[-1]
    last["action"], last["valid"] = action, True
    placed = sum(float(v) for k, v in snap["machines"].items() if k.split(":")[0] == item)
    got = float(START_ITEMS.get(item, 0)) + float(snap["produced"].get(item, 0.0))
    snap["stock"][item] = got - placed - float(snap["consumed"].get(item, 0.0)) + extra
    return out


def test_a2_the_slack_is_the_yield_of_the_craft_in_flight_not_one_unit(dflt):
    """Review of issue 40, finding 1: a craft that yields 2 (copper-cable, small-electric-pole) leaves 2 units in stock before the statistic counts them."""
    spec, tr = dflt
    item = "copper-cable"
    assert spec.gd.recipes[item].products[item] == 2
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 1.9, "craft(copper-cable)")) == [], "a 2-yield craft in flight is genuine"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 1.9, "wait(60)")), "...but only when the last decision is that craft"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 2.6, "craft(copper-cable)")), "two units and a half are more than the craft in flight"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 5.0, "craft(copper-cable)")), "+5 stays refused"
