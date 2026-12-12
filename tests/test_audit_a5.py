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
    if request.node.name.startswith(("test_a1", "test_fix3", "test_fix5", "test_c2", "test_d1", "test_d2", "test_d5", "test_7a3", "test_n7", "test_item4", "test_8a1", "test_8a2", "test_7a4", "test_7a5", "test_8a5", "test_8a4", "test_16", "test_8d")):
        monkeypatch.setattr(T, "audit_snapshot_counts", lambda *a, **k: [])


def _audit(spec, tr, counters, **kw):
    """``audit_counters`` with the mod's log of the trace beside it: the evidence is then log-consistent, which is what lets the measured direct passing loosen the fluid floors."""
    from test_audit_m3 import _chain, _modlog_records
    return audit_counters(spec, tr, counters, modlog=_chain(_modlog_records(spec, tr)), **kw)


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
    recs = [r for r in _modlog_records(spec, v3) if r["k"] != "end"]  # (the end line goes last, below, for a log of format 6 only)
    recs[0]["v"] = v
    if v >= 2:
        for j in jobs:
            recs.append({"k": "job_start", "job": j["job"], "kind": j["kind"], "t": j["t_start"], "tick": int(j["t_start"] * 60)})
            recs.append({"k": "job", "job": j["job"], "kind": j["kind"], "status": j["status"], "t_start": j["t_start"], "t_end": j["t_end"], "t": j["t_end"], "tick": int(j["t_end"] * 60)})
    if mutate:
        mutate(recs)
    if v >= 6:
        recs.append({"k": "end", "n": len(recs), "tick": 0})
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
    # fewer records than lines: a dropped record (tenth review, 10-A2; fifth review allowed it as "a job that ended after the last collection": the final collection reads it)
    assert any("dropped" in p for p in T.audit_modlog(spec, v3, log, jobs[:-1])) and not T.jobs_witness(v3, jobs[:-1], log)[0]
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
def _floors(spec, tr, counters, **kw):
    """The audit as it runs beside a log that agrees with the trace (seventh review, 7-A2: the floors this pull request added apply only then; without one the fluid rules are master's)."""
    return audit_counters(spec, tr, counters, direct_trusted=True, **kw)


def _fluid_trace(dflt, *, v3=False, links=None, v4=False, direct=None, unmeasured=None):
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    if v4:
        return spec, _v3(tr, lua_version=5, direct=direct, unmeasured=unmeasured)
    return spec, (_v3(tr, links=links) if v3 else tr)


def _share(forged, item="water"):
    w = forged[-1]["path"][item]
    return (w["daemon_inserted"] + w["daemon_removed"]) / (w["consumed"] + w["produced"])


def test_a1_the_old_forger_that_hides_every_move_of_a_fluid_is_refused_on_statistics_alone(dflt, monkeypatch):
    """Version 2 (no measured links): the co-owner's forgery on his seed-7026 game lowered ``daemon_inserted`` and ``daemon_removed`` of every oil-chain fluid together; the balance
    held and the pair cap never bound.  Now the floors refuse it from the game's own consumption and production statistics."""
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=["water"])  # evidence of lua_version 5; the mod could not measure water (a pipe in the way): the unmeasured floor of 0.25
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest, direct_trusted=False) == []
    hidden = forge(spec, tr, honest, None, rules="new", new_floors=False)
    assert _share(hidden) < 0.10  # both sides hidden
    assert audit_counters(spec, tr, hidden, direct_trusted=False) == [], "no log that agrees with the trace: master's fluid rules (the balance and the pair cap), no floor (seventh review, 7-A2)"
    monkeypatch.setattr(T, "FLUID_FLOOR_UNMEASURED", 0.0)  # master: no floor
    assert _floors(spec, tr, hidden) == []
    monkeypatch.setattr(T, "FLUID_FLOOR_UNMEASURED", 0.25)
    probs = _floors(spec, tr, hidden)
    assert any("water" in p and "hidden" in p for p in probs), probs


def test_a1_a_forger_at_the_unmeasured_floor_passes_and_is_left_to_the_residual(dflt):
    spec, tr = _fluid_trace(dflt)
    honest = _honest(tr, spec)
    at_floor = forge(spec, tr, honest, None, rules="new")  # the floors of the new rules, exactly
    assert audit_counters(spec, tr, at_floor) == []
    assert 0.10 < _share(at_floor) < 0.60  # it still has to leave about a quarter of the fluid's moves in the counters (less the boxes and COUNT_ABS)


def test_a1_genuine_games_that_pass_a_fluid_on_directly_are_not_refused(dflt):
    from test_audit_a4 import _acid_like
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=["water"])
    honest = _honest(tr, spec)
    assert _floors(spec, tr, _acid_like(honest, 0.40)) == []  # the genuine seed-7026 game: 0.40 inserted and 0.50 removed
    assert _floors(spec, tr, _acid_like(honest, 0.30)) == []
    assert any("water" in p and "hidden" in p for p in _floors(spec, tr, _acid_like(honest, 0.05)))
    for share in (0.40, 0.30, 0.19, 0.05):  # seventh review, 7-A2 (policy oilf_s3, seed 7026: acid insert share 0.19 to 0.24): without a log that agrees, master's exit code, whatever the share
        assert audit_counters(spec, tr, _acid_like(honest, share), direct_trusted=False) == [], share


def test_a1_version_3_with_measured_links_holds_the_full_floor_and_credits_the_segments(dflt, monkeypatch):
    monkeypatch.setattr(T, "FLUID_LINKS_TRUSTED", True)  # off in the audit until a live game shows a join of machine fluid boxes (see the constant)
    from test_audit_a4 import _acid_like
    spec, tr = dflt
    ii = spec.item_index["water"]
    mk = next(k.name for k in spec.kinds if float(spec.kind_out[k.index, ii]) > 0)
    us = next(k.name for k in spec.kinds if float(spec.kind_in[k.index, ii]) > 0)
    _, none = _fluid_trace(dflt, v3=True, links={})  # the mod measured NO segment that joins a maker of water to a user
    honest = _honest(none, spec)
    assert _floors(spec, none, honest) == []
    hidden = forge(spec, none, honest, None, rules="new", new_floors=False)
    assert any("water" in p for p in _floors(spec, none, hidden))
    at_floor = forge(spec, none, honest, None, rules="new")
    assert _floors(spec, none, at_floor) == [] and _share(at_floor) > 0.9  # 0.98 of the consumption and of the production (less the boxes) stays in the counters
    _, joined = _fluid_trace(dflt, v3=True, links={"water": [{"m": {mk: 50.0}, "u": {us: 50.0}}]})  # a segment joins 50 makers to 50 users: direct passing is possible
    assert _floors(spec, joined, _acid_like(_honest(joined, spec), 0.40)) == []
    assert _floors(spec, none, _acid_like(honest, 0.40))  # but with no segment measured, passing 0.60 of the flow directly is refused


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


def test_a7_a_string_or_a_missing_key_in_ground_ore_is_refused_not_a_traceback(dflt, tmp_path, capsys):
    """Seventh review, 7-A7: ``ground_ore`` as text, ``start`` as text, an ore missing from one of the two tables."""
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = dflt
    honest = _honest(tr, spec)
    ores = ("iron-ore", "copper-ore", "coal", "stone")
    ok = {r: 900.0 for r in ores}
    for n, bad in enumerate(("lots of it", {"start": "lots", "end": ok}, {"start": ok, "end": {r: 1.0 for r in ores[:3]}}, {"start": {r: 1.0 for r in ores[1:]}, "end": ok}, ["start", "end"])):
        t = copy.deepcopy(tr)
        t.meta["ground_ore"] = bad
        _, path = _game(tmp_path, t, honest, name=f"shape_{n}.jsonl")
        assert _audit_main(path) == 2, bad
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
    """Review of issue 40, finding 1: a craft that yields 2 (copper-cable, small-electric-pole) leaves 2 units in stock before the statistic counts them.  Seventh review, 7-A1: and it does
    so whatever the last decision is (the craft may have been ordered one or two decisions earlier), up to the largest yield of a recipe of the item."""
    spec, tr = dflt
    item = "copper-cable"
    assert spec.gd.recipes[item].products[item] == 2 and T.item_max_yield(spec, item) == 2.0
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 1.9, "craft(copper-cable)")) == [], "a 2-yield craft in flight is genuine"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 1.9, "wait(60)")) == [], "...whatever the last decision is: the craft may have been ordered earlier"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 2.6, "craft(copper-cable)")), "two units and a half are more than the craft in flight"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, item, 5.0, "craft(copper-cable)")), "+5 stays refused"


def _two_decisions_before(spec, tr, item, extra, first, second):
    """The last snapshot has ``extra`` more ``item`` than start + production; the decision before the last is ``first``, the last is ``second`` (the reviewer's seed-200 case)."""
    out = _stock_over(spec, tr, item, extra, second)
    out.steps[-2]["action"], out.steps[-2]["valid"] = first, True
    return out


def test_7a1_a_craft_ordered_one_or_two_decisions_before_the_snapshot_is_genuine(dflt):
    """Seventh review, 7-A1 (131 of 293 stored traces refused): ``craft(copper-cable)`` at decision 17, ``craft(wooden-chest)`` at 18: after 18 the stock holds 2 cable and the statistic shows them
    at 19.  The slack is the largest yield of a recipe of the item, from the game data; a forger adding a unit more than that is refused."""
    spec, tr = dflt
    cable = "copper-cable"
    assert audit_snapshot_counts(spec, _two_decisions_before(spec, tr, cable, 2.0, "craft(copper-cable)", "craft(wooden-chest)")) == []
    assert audit_snapshot_counts(spec, _two_decisions_before(spec, tr, cable, 2.0, "wait(60)", "wait(60)")) == [], "any decisions: it is the game's lag, not the trace's hand"
    assert audit_snapshot_counts(spec, _two_decisions_before(spec, tr, cable, 3.0, "craft(copper-cable)", "craft(wooden-chest)")), "one unit more than the yield: refused"
    for it in spec.items:  # the allowance of every item is its largest recipe yield (at least the one unit), from the game data; one unit more is refused
        if spec.gd.items[it].is_fluid:
            continue
        y = T.hand_max_yield(spec, it)
        assert y == max([1.0] + [float(spec.gd.recipes[r].products[it]) for r in spec.hand if it in spec.gd.recipes[r].products])
        allowed = T.snapshot_lag_allowance(spec, it)
        assert allowed == y + 0.001 or allowed == T.SNAPSHOT_PLACED_SLACK, (it, allowed)
    assert T.item_max_yield(spec, "copper-cable") == T.item_max_yield(spec, "rail") == T.item_max_yield(spec, "iron-stick") == 2.0
    assert T.item_max_yield(spec, "production-science-pack") == T.hand_max_yield(spec, "production-science-pack") == 3.0  # the reviewer's 6 traces with an excess of 3 (the character crafts it)
    assert T.hand_craft_min_ticks(spec) == 30.0  # read from the game data, not written
    for it in ("sulfur", "plastic-bar", "concrete"):  # machines only (a fluid in the recipe, or a machine category): the craft in flight is one unit
        if it in spec.item_index:
            assert T.hand_max_yield(spec, it) == 1.0 and T.item_max_yield(spec, it) >= 1.0, it
    ps = "production-science-pack"
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, ps, 2.9, "wait(60)")) == []
    assert audit_snapshot_counts(spec, _stock_over(spec, tr, ps, 3.5, "wait(60)")), "yield + 1 beyond the slack is refused: the forger at the new slack hides at most one craft"


# ------------------------------------------------------------------------------------------------ review of issue 40, fix 2: the whole job record is witnessed (log format 3)
def _full_jobs(spec):
    """Two complete job records (``logi-job/3``, made by ``job_record`` from a raw record as the mod writes it) of a kind that makes something."""
    from factorio_rl.skills.jobs import job_record
    k = next(k for k in spec.kinds if any(float(spec.kind_out[k.index, i]) > 0 for i in range(spec.n_items)))
    item = next(spec.items[i] for i in range(spec.n_items) if float(spec.kind_out[k.index, i]) > 0)
    out = []
    for n in (1, 2):
        raw = dict(job=n, kind=k.name, t_start=10.0 * n, t_end=10.0 * n + 31.5, ticks=1890, anchor=[1.0, 2.0], anchor_dist=3.5, store_dist=0.0, machines_at_start=2, walk_ticks=50,
                   walk_tiles=5.5, trips=0, placements=4, removed=0, invalid=0, items_spent={"iron-plate": 4.0, "copper-plate": 1.0}, clearing={"trees": 0, "rocks": 0},
                   status="connected", fail_reason=None, flow=0.25, window_s=20.0, product=item, actions=4)
        out.append(job_record(spec, raw, "oracle"))
    return out


def _log3(spec, tr, jobs, skills=None, v=3):
    """The mod's log of format 3 for ``jobs``: job_start, job (with rh) and job_skill lines, exactly as macro_skill.lua writes them."""
    import hashlib
    v3 = _v3(_as(tr, "real"))
    recs = _modlog_records(spec, v3)
    recs[0]["v"] = v
    for j in jobs:
        recs.append({"k": "job_start", "job": j["job"], "kind": j["kind"], "t": j["t_start"], "tick": int(j["t_start"] * 60)})
        recs.append({"k": "job", "job": j["job"], "kind": j["kind"], "status": j["status"], "t_start": j["t_start"], "t_end": j["t_end"],
                     "rh": hashlib.sha256(T.job_canon(j, machine_status=v >= 4).encode("utf-8")).hexdigest(), "t": j["t_end"], "tick": int(j["t_end"] * 60)})
        sk = {"k": "job_skill", "job": j["job"], "skill_hash": (skills or {}).get(j["job"], j["skill_hash"]), "t": j["t_end"], "tick": int(j["t_end"] * 60)}
        if v >= 4:
            sk.update(window=j["window"], level=j["level"])
        recs.append(sk)
    return v3, _chain(recs)


def test_fix2_every_edit_of_a_job_record_that_the_credit_rests_on_is_refused(logi):
    spec, tr = logi
    jobs = _full_jobs(spec)
    v3, log = _log3(spec, tr, jobs)
    assert T.modlog_jobs_problems(T.parse_modlog(log)[0], jobs, spec) == [] and T.jobs_witness(v3, jobs, log, spec)[0]
    edits = {
        "skill_hash": lambda j: {**j, "skill_hash": "learned-abc"},  # the piece identity logi_compare rests on
        "items_spent x50": lambda j: {**j, "items_spent": {k: v * 50 for k, v in j["items_spent"].items()}},
        "placements x3": lambda j: {**j, "placements": j["placements"] * 3},
        "job_eta 1.5": lambda j: {**j, "job_eta": 1.5},
        "flow": lambda j: {**j, "flow": 0.5},
        "trips": lambda j: {**j, "trips": 9},
    }
    for what, edit in edits.items():
        forged = [edit(jobs[0])] + jobs[1:]
        assert T.modlog_jobs_problems(T.parse_modlog(log)[0], forged, spec), what
        assert not T.jobs_witness(v3, forged, log, spec)[0], what
        assert any("job record 0" in p for p in T.audit_modlog(spec, v3, log, forged)), what
    # a forger that recomputes nothing but picks another product's reference rate
    assert T.modlog_jobs_problems(T.parse_modlog(log)[0], [{**jobs[0], "ideal": 0.999, "job_eta": 0.25 / 0.999}] + jobs[1:], spec)


def _builder_fields(j):
    """A real-builder record's own fields (what ``macro_builder.lua`` puts into the record beyond the format), made up."""
    return {**j, "executor": "e3", "planned": {"walk": 120, "place": 30, "walk_straight_tiles": 4.5}, "actual": {"walk": 118, "place": 31, "other": 4}, "counts": {"walk": 2, "place": 3},
            "steplog": [[1, "walk", 120, 118, "walk"], [2, "place", 30, 31, "place"]], "builder_ticks": 1700, "return_walk_ticks": 40, "walk_straight_tiles": 4.5, "stuck": "stuck at (1, 2)", "steps_done": 5,
            "steps_planned": 6, "side_steps": 1, "adjust_steps": 2, "unstuck": 1, "unstuck_log": [[1.5, 2.5, "tree", 1.0, 2.0]], "reactive": 1, "stuck_near": [["tree", "tree", 1.25, 2.5]], "adjust_timeouts": 1}


def _log8(spec, tr, jobs, text=None, v=8):
    """The mod's log of format 8: the job line carries ``rc``, the canonical text the mod built, and ``rh``, its hash (``text`` replaces the text of a job, as the game prints it)."""
    import hashlib
    import json
    v3, log = _log3(spec, tr, jobs, v=6)
    recs = T.parse_modlog(log)[0]
    recs[0]["v"] = v
    for r in recs:
        if r.get("k") == "job":
            j_ = next(j for j in jobs if j["job"] == r["job"])
            ext_ = ("|" + (json.dumps({k: j_[k] for k in T.JOB_EXT_KEYS if j_.get(k) is not None}) if any(j_.get(k) is not None for k in T.JOB_EXT_KEYS) else "-")) if v >= 9 else ""
            rc = (text or {}).get(r["job"]) or T.job_canon(j_, machine_status=True, executor=True) + ext_
            r["rc"], r["rh"] = rc, hashlib.sha256(rc.encode("utf-8")).hexdigest()
    return v3, _chain(recs)


def test_9_the_hash_covers_a_text_the_mod_logs_and_every_field_of_it_is_checked_against_the_record(logi):
    """Log format 8: python never re-renders a float.  The 30 fields of the record that the text holds (kind, status, fail_reason, executor, the numbers, the items and the machine status by name and
    value) are each altered in the record in turn: every alteration is refused, and the noise of the game's JSON (1e-13 of a number) is not."""
    spec, tr = logi
    jobs = [dict(j, executor="e3", machine_status={"working": 0.5, "idle": 0.25}, fail_reason=None, clearing={"trees": 2, "rocks": 1}) for j in _full_jobs(spec)]
    v3, log = _log8(spec, tr, jobs)
    recs = T.parse_modlog(log)[0]
    assert T.modlog_jobs_problems(recs, jobs, spec) == [] and T.jobs_witness(v3, jobs, log, spec)[0]
    text = next(r["rc"] for r in recs if r.get("k") == "job" and r["job"] == jobs[0]["job"])
    assert T.job_text_problem(jobs[0], text) is None
    num = lambda k: (lambda j: {**j, k: float(j[k]) + 0.001})  # noqa: E731  (far above the tolerance, far below MODLOG_JOB_TOL_S for the times)
    edits = {
        "kind": lambda j: {**j, "kind": "stone-furnace" if j["kind"] != "stone-furnace" else "boiler"}, "status": lambda j: {**j, "status": "failed"},
        "fail_reason": lambda j: {**j, "fail_reason": "walked into a lake"}, "executor": lambda j: {**j, "executor": "e1"},
        "job": lambda j: {**j, "job": j["job"] + 1}, "anchor0": lambda j: {**j, "anchor": [j["anchor"][0] + 0.5, j["anchor"][1]]}, "anchor1": lambda j: {**j, "anchor": [j["anchor"][0], j["anchor"][1] + 0.5]},
        "items_spent value": lambda j: {**j, "items_spent": {k: v * 50 for k, v in j["items_spent"].items()}}, "items_spent key": lambda j: {**j, "items_spent": {**j["items_spent"], "coal": 1.0}},
        "items_spent dropped": lambda j: {**j, "items_spent": {}}, "clearing.trees": lambda j: {**j, "clearing": {**j["clearing"], "trees": 9}},
        "clearing.rocks": lambda j: {**j, "clearing": {**j["clearing"], "rocks": 9}}, "flow": lambda j: {**j, "flow": 0.5}, "flow dropped": lambda j: {**j, "flow": None},
        "window_s": lambda j: {**j, "window_s": 99.0}, "actions": lambda j: {**j, "actions": 9}, "machine_status value": lambda j: {**j, "machine_status": {"working": 0.9, "idle": 0.25}},
        "machine_status key": lambda j: {**j, "machine_status": {"working": 0.5, "idle": 0.25, "blocked": 0.0}}, "machine_status dropped": lambda j: {**j, "machine_status": {}},
        "t_start": num("t_start"), "t_end": num("t_end"),
        **{k: num(k) for k in ("ticks", "anchor_dist", "store_dist", "machines_at_start", "walk_ticks", "walk_tiles", "trips", "placements", "removed", "invalid")},
    }
    assert len(edits) >= 30, len(edits)
    for what, edit in edits.items():
        forged = [edit(jobs[0])] + jobs[1:]
        assert T.job_text_problem(forged[0], text), what
        assert any("job record 0" in p for p in T.modlog_jobs_problems(recs, forged, spec)), what
    noisy = {**jobs[0], **{k: float(jobs[0][k]) * (1 + 1e-13) for k in ("t_start", "t_end", "anchor_dist", "walk_tiles")}, "flow": jobs[0]["flow"] * (1 - 1e-13), "items_spent": {k: v * (1 + 1e-13) for k, v in jobs[0]["items_spent"].items()}}
    assert T.job_text_problem(noisy, text) is None, "the game's JSON differs from its text by about 1e-14: not a finding"
    assert T.job_text_problem({**jobs[0], "flow": jobs[0]["flow"] * (1 + 1e-7)}, text), "a number 1e-7 off is refused: the tolerance lets through changes under 1e-9 of the number"


def test_10a4_the_real_builders_own_fields_are_in_the_hash_from_format_9(logi):
    """Tenth review, 10-A4: ``planned``, ``actual``, ``steplog``, ``side_steps`` ... were in no hash (any value passed, and the jobs table reports from them).  Format 9 puts them into the logged text as the game's
    JSON; the record must equal it (numbers within the tolerance, tables key for key)."""
    spec, tr = logi
    jobs = [_builder_fields(j) for j in _full_jobs(spec)]
    v3, log = _log8(spec, tr, jobs, v=9)
    recs = T.parse_modlog(log)[0]
    assert recs[0]["v"] == 9 and T.modlog_jobs_problems(recs, jobs, spec) == []
    text = next(r["rc"] for r in recs if r.get("k") == "job" and r["job"] == jobs[0]["job"])
    assert T.job_text_problem(jobs[0], text, ext=True) is None
    edits = {
        "planned": lambda j: {**j, "planned": {**j["planned"], "walk": 60}}, "actual": lambda j: {**j, "actual": {**j["actual"], "walk": 10}}, "counts": lambda j: {**j, "counts": {"walk": 9}},
        "steplog": lambda j: {**j, "steplog": j["steplog"][:1]}, "steplog value": lambda j: {**j, "steplog": [[1, "walk", 120, 1, "walk"], j["steplog"][1]]}, "builder_ticks": lambda j: {**j, "builder_ticks": 100},
        "return_walk_ticks": lambda j: {**j, "return_walk_ticks": 0}, "walk_straight_tiles": lambda j: {**j, "walk_straight_tiles": 0.5}, "stuck": lambda j: {**j, "stuck": "not stuck"},
        "steps_done": lambda j: {**j, "steps_done": 6}, "steps_planned": lambda j: {**j, "steps_planned": 3}, "side_steps": lambda j: {**j, "side_steps": 0}, "adjust_steps": lambda j: {**j, "adjust_steps": 0},
        "unstuck": lambda j: {**j, "unstuck": 0}, "unstuck_log": lambda j: {**j, "unstuck_log": []}, "reactive": lambda j: {**j, "reactive": 9}, "stuck_near": lambda j: {**j, "stuck_near": []},
        "adjust_timeouts": lambda j: {**j, "adjust_timeouts": 9}, "a field added": lambda j: {k: v for k, v in j.items() if k != "reactive"}, "a field dropped": lambda j: {**j, "stuck": None},
    }
    assert set(edits) >= {k for k in T.JOB_EXT_KEYS if k != "steplog"}
    for what, edit in edits.items():
        forged = [edit(jobs[0])] + jobs[1:]
        assert T.job_text_problem(forged[0], text, ext=True), what
        assert any("job record 0" in p for p in T.modlog_jobs_problems(recs, forged, spec)), what
    noisy = {**jobs[0], "planned": {**jobs[0]["planned"], "walk_straight_tiles": 4.5 * (1 + 1e-13)}, "actual": {}, "counts": {}}
    plain = _builder_fields(jobs[0])
    assert T.job_text_problem({**plain, "planned": noisy["planned"]}, text, ext=True) is None, "noise of the game's JSON is not a finding"
    stripped = copy.deepcopy(recs)
    for r in stripped:
        if r.get("k") == "job":
            r["rc"] = r["rc"].rsplit("|", 1)[0]  # a text of format 8 under the label of format 9
    assert T.modlog_jobs_problems(stripped, jobs, spec)

def test_9_a_text_the_game_prints_otherwise_than_python_does_is_no_chance_refusal_of_an_honest_record(logi):
    """The game's ``%.14g`` of 1/179 is 0.005586592178771 where python's is 0.0055865921787709.  Format 7 hashes a text python re-renders, so an honest record with that number is refused (the chance
    refusal, about 1 % of honest job records); format 8 hashes and logs the game's own text and the same record verifies."""
    import hashlib
    spec, tr = logi
    jobs = [dict(j, flow=1 / 179, job_eta=None, ideal=None) for j in _full_jobs(spec)]
    game_text = T.job_canon(jobs[0], machine_status=True, executor=True).replace("0.0055865921787709", "0.005586592178771")
    assert "0.005586592178771" in game_text, game_text
    v3, log8 = _log8(spec, tr, jobs, text={jobs[0]["job"]: game_text})
    assert T.modlog_jobs_problems(T.parse_modlog(log8)[0], jobs, spec) == [], "format 8: the record equals the text within the tolerance"
    recs7 = T.parse_modlog(log8)[0]
    recs7[0]["v"] = 7
    for r in recs7:
        if r.get("k") == "job":
            r.pop("rc")
            r["rh"] = hashlib.sha256(game_text.encode("utf-8")).hexdigest() if r["job"] == jobs[0]["job"] else r["rh"]
    probs = T.modlog_jobs_problems(recs7, jobs, spec)
    assert any("hash the mod logged" in p and "1 %" in p for p in probs), "format 7 still has the chance refusal, and says so"


def test_9_the_text_is_part_of_the_format_a_log_cannot_be_relabelled_around(logi):
    spec, tr = logi
    jobs = _full_jobs(spec)
    v3, log = _log8(spec, tr, jobs)
    recs = T.parse_modlog(log)[0]
    assert T.modlog_format_problems(recs) == []
    old = copy.deepcopy(recs)
    old[0]["v"] = 7  # relabelled to the format that re-renders: the lines carry rc
    assert any("relabelled" in p and "rc" in p for p in T.modlog_format_problems(old))
    stripped = copy.deepcopy(recs)
    for r in stripped:
        r.pop("rc", None)
    assert any("no rc" in p for p in T.modlog_format_problems(stripped)) and T.modlog_jobs_problems(stripped, jobs, spec)
    wrong = copy.deepcopy(recs)
    for r in wrong:
        if r.get("k") == "job":
            r["rc"] = r["rc"].replace("|connected|", "|failed|") if "|connected|" in r["rc"] else r["rc"] + "x"
    assert any("no text whose hash" in p for p in T.modlog_jobs_problems(wrong, jobs, spec)), "rc is not the text rh hashes"

def test_fix2_a_log_of_format_2_still_witnesses_kind_status_and_times_only(logi):
    spec, tr = logi
    jobs = _full_jobs(spec)
    v3, log = _with_job_lines(spec, tr, jobs, v=2)
    assert T.jobs_witness(v3, [{**jobs[0], "placements": 99}] + jobs[1:], log, spec)[0]  # the earlier format cannot see it: said so in the audit's output


# ------------------------------------------------------------------------------------------------ review of issue 40, fix 3: the measured direct passing (evidence lua_version 4)
def _consumed_last(tr, item="water"):
    return float(_snaps(tr)[-1]["consumed"].get(item, 0.0))


def test_fix3_with_no_machine_joined_the_full_floor_holds_and_the_forger_hides_almost_nothing(dflt):
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])  # the mod found no consumer joined to a maker: direct_max 0
    honest = _honest(tr, spec)
    assert _audit(spec, tr, honest) == []  # an honest game with no joined machines has share 1.000
    hidden = forge(spec, tr, honest, None, rules="new", new_floors=False)
    assert any("water" in p and "hidden" in p for p in _audit(spec, tr, hidden))
    at_floor = forge(spec, tr, honest, None, rules="new")  # the forger at the measured floors
    assert _audit(spec, tr, at_floor) == [] and _share(at_floor) > 0.9, _share(at_floor)  # it hides about 2 %, not 75 %
    _, v2 = _fluid_trace(dflt)
    assert _share(forge(spec, v2, _honest(v2, spec), None, rules="new")) < 0.60  # without the measurement: the 0.25 floor


def test_fix3_a_joined_pair_lets_the_honest_game_pass_with_a_share_below_one(dflt):
    from test_audit_a4 import _acid_like
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    honest = _honest(tr, spec)
    part = _acid_like(honest, 0.40)  # 0.60 of what was consumed passed on directly between joined machines
    assert _audit(spec, tr, part), "no consumer joined: passing 0.60 of the flow directly is refused"
    _, joined = _fluid_trace(dflt, v4=True, direct={"water": 0.70 * _consumed_last(tr)}, unmeasured=[])  # the mod measured the joined consumers took 70 % of the consumption
    assert _audit(spec, joined, _acid_like(_honest(joined, spec), 0.40)) == []
    # ... but not more than they took: a forger who hides 95 % of the flow has only 70 % to explain it with
    assert _audit(spec, joined, _acid_like(_honest(joined, spec), 0.05))
    # a fluid the mod could not measure (a pipe in the way) is held to the unmeasured floor of the old rules
    _, pipe = _fluid_trace(dflt, v4=True, direct={}, unmeasured=["water"])
    assert _audit(spec, pipe, _acid_like(_honest(pipe, spec), 0.40)) == []
    assert _audit(spec, pipe, _acid_like(_honest(pipe, spec), 0.05))


def test_fix3_the_audit_says_what_is_left_open_when_the_fluids_are_not_measured(dflt):
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    assert T.fluid_hiding_note(spec, tr) is None
    _, old = _fluid_trace(dflt, v3=True)
    note = T.fluid_hiding_note(spec, old)
    assert note and "up to 75 % of each oil-chain fluid" in note and "water" in note
    _, piped = _fluid_trace(dflt, v4=True, direct={}, unmeasured=["water"])
    assert "water" in (T.fluid_hiding_note(spec, piped) or "")


def test_fix3_a_forged_direct_figure_is_not_what_the_mod_logged(dflt):
    from test_audit_m3 import _logged
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    v4, log = _logged(spec, tr, lua_version=4, direct={}, unmeasured=[])
    assert T.audit_modlog(spec, v4, log) == []
    forged = copy.deepcopy(v4)
    for s in _snaps(forged):
        s["evidence"]["direct"] = {"water": 1e9}  # a forger explains any hidden flow by joined machines
    assert any("not what the mod logged" in p for p in T.audit_modlog(spec, forged, log))


# ------------------------------------------------------------------------------------------------ review of issue 40, fix 4: a version 3 game cannot be downgraded to version 2
def test_fix4_evidence_removed_and_stamp_lowered_is_refused_when_the_mods_log_shows_the_evidence(dflt):
    from test_audit_m3 import _logged
    spec, tr = dflt
    v3, log = _logged(spec, tr)
    forged = copy.deepcopy(v3)
    for s in _snaps(forged):
        s.pop("evidence", None)
    forged.meta["snapshot_version"] = 2
    assert T.rules_version(forged) == 2
    assert audit_counters(spec, forged, _honest(forged, spec)) == []  # alone: a genuine version 2 trace (no log to show the evidence)
    probs = audit_counters(spec, forged, _honest(forged, spec), modlog=log)
    assert any("evidence lines" in p and "stamp 2" in p for p in probs), probs
    # a genuine version 2 game beside a log that has no evidence line (the mod's log of format 1 with the actions only) is not refused
    only_actions = _chain([r for r in _modlog_records(spec, v3) if r.get("k") != "evidence"])
    assert audit_counters(spec, forged, _honest(forged, spec), modlog=only_actions) == []


def test_fix4_a_stamp_finding_names_the_stamp_not_the_content(dflt, tmp_path, capsys):
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = dflt
    t = copy.deepcopy(tr)
    t.meta["snapshot_version"] = 3  # the stamp says 3, the content is version 2 (no evidence)
    _, path = _game(tmp_path, t, _honest(t, spec), name="stamp3.jsonl")
    assert _audit_main(path) == 1
    out = capsys.readouterr().out
    assert "snapshot version 3 (stamped" in out and "content is of version 2" in out, out


# ------------------------------------------------------------------------------------------------ review of issue 40, fix 5: the three floors that no test pinned
def _hide_in_last_report(spec, tr, honest, *, ins=None, rem=None, idx=-1):
    """The report ``idx`` (the last) with ``daemon_inserted`` and/or ``daemon_removed`` of water lowered by ``ins`` / ``rem`` (a share of what was consumed / made); the others stay."""
    lie = copy.deepcopy(honest)
    d = lie[idx]["path"]["water"]
    if ins is not None:
        d["daemon_inserted"] = max(0.0, d["daemon_inserted"] - ins * d["consumed"])
    if rem is not None:
        d["daemon_removed"] = max(0.0, d["daemon_removed"] - rem * d["produced"])
    for sc in lie[idx]["moved"].values():
        sc["inserted"].pop("water", None)
        sc["removed"].pop("water", None)
    return lie


def _boxes_fill_at_the_end(tr, water=1e9, after=None):
    """Evidence whose fluid boxes hold nothing until time ``after`` (default: the last snapshot) and a great deal after it: a report between the two snapshots around ``after`` has the
    balance tolerate a large gap (it takes the larger of both snapshots' boxes) while the floors read the snapshot BEFORE the report (the smaller)."""
    out = _v3(tr)
    for s in _snaps(out):
        s["evidence"]["held_fluid"] = {"water": water} if (after is not None and s["t"] > after) or (after is None and s is _snaps(out)[-1]) else {}
    return out


def test_fix5_the_removal_floor_refuses_a_daemon_that_took_out_too_little(dflt):
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    base = _with_pair(tr, spec)
    t_rep = _honest(base, spec)[-2]["t"]
    tr = _boxes_fill_at_the_end(base, after=t_rep)
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, honest, direct_trusted=False) == []
    lie = _hide_in_last_report(spec, tr, honest, rem=0.9, idx=-2)  # 90 % of what was made not taken out (the unmeasured floor is 25 %): the balance (boxes full at the end) allows it, the removal floor does not
    assert any("took out only" in p for p in _floors(spec, tr, lie)), _floors(spec, tr, lie)
    assert not any("took out only" in p for p in audit_counters(spec, tr, lie, direct_trusted=False)), "no log that agrees: master's fluid rules, no floor"


def test_fix5_a_fluid_that_only_pumpjacks_make_is_held_to_the_full_floor_not_the_unmeasured_one(dflt, monkeypatch):
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _boxes_fill_at_the_end(_with_pair(tr, spec))
    honest = _honest(tr, spec)
    lie = _hide_in_last_report(spec, tr, honest, ins=0.5, rem=0.5)  # half of both hidden together: above the unmeasured floor of 0.25
    assert not any("put in only" in p for p in _floors(spec, tr, lie))
    monkeypatch.setattr(T, "pumpjack_only_fluids", lambda sp: {"water": True})  # the same fluid, if only pumpjacks made it (crude oil)
    assert any("put in only" in p for p in _floors(spec, tr, lie)), _floors(spec, tr, lie)
    assert not any("put in only" in p for p in audit_counters(spec, tr, lie)), "no log that agrees: master's fluid rules, no floor"


def test_fix5_evidence_under_a_stamp_of_2_is_refused_even_with_no_other_change(dflt):
    spec, tr = dflt
    v3 = _v3(tr)
    forged = copy.deepcopy(v3)
    forged.meta["snapshot_version"] = 2
    with pytest.raises(ValueError, match="evidence"):
        T.check_content_stamp(forged)
    forged.meta.pop("snapshot_version")
    with pytest.raises(ValueError, match="evidence"):
        T.check_content_stamp(forged)
    T.check_content_stamp(v3)  # the genuine one passes


# ------------------------------------------------------------------------------------------------ review of issue 40, fix 7: the job protocol's free depot chests
def test_fix7_the_depot_chests_the_job_protocol_grants_are_not_an_excess(logi, tmp_path, capsys):
    """A --render --job-materials game exited 1 on 'iron-chest 10 placed, 0 produced': the executor grants a chest of the level's scenery type at every job (docs/EXECUTOR.md 14.3) and
    the render's entity count has them.  The allowance is one chest per job record, no more."""
    import json
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    n = len(jobs)
    assert n >= 1
    for with_jobs, count, want_excess in ((True, n, False), (True, n + 3, True), (False, n, True)):
        _, path = _game(tmp_path, tr, _honest(tr, spec), jobs=jobs if with_jobs else None, name=f"d{with_jobs}{count}.jsonl")
        path.with_suffix(".counts.json").write_text(json.dumps({"iron-chest": count}))
        _audit_main(path)
        out = capsys.readouterr().out
        line = next(ln for ln in out.splitlines() if "items owned or placed beyond start + produced" in ln)
        assert ("iron-chest" in line.split("produced:")[1].split("(the")[0]) == want_excess, (with_jobs, count, line)


# ------------------------------------------------------------------------------------------------ confirmation review of issue 40
def test_c1_the_real_builder_job_line_without_a_start_is_refused_and_a_complete_log_is_witnessed(logi):
    """The mod's log of a real-builder game (format 4) holds job_start, job and job_skill for every job (macro_skill.lua writes the start with the end when the builder began the job itself)."""
    spec, tr = logi
    jobs = _full_jobs(spec)
    v4, log = _log3(spec, tr, jobs, v=4)
    assert T.jobs_witness(v4, jobs, log, spec)[0]
    recs = [r for r in T.parse_modlog(log)[0] if not (r["k"] == "job_start" and r["job"] == 1)]  # what the builder path wrote before the fix: job lines, no start
    assert any("not its start" in p for p in T.modlog_jobs_problems(recs, jobs, spec))


def test_c3_machine_status_window_and_level_are_covered_from_format_4_and_a_format_3_log_stays_readable(logi):
    spec, tr = logi
    jobs = [{**j, "machine_status": {"working": 0.6, "no_ingredients": 0.4}} for j in _full_jobs(spec)]
    v4, log4 = _log3(spec, tr, jobs, v=4)
    assert T.jobs_witness(v4, jobs, log4, spec)[0]
    edits = {
        "machine_status": lambda j: {**j, "machine_status": {"working": 1.0}},
        "machine_status removed": lambda j: {k: v for k, v in j.items() if k != "machine_status"},
        "window": lambda j: {**j, "window": 99},  # asserted by the executor: the job_skill line carries it
        "level": lambda j: {**j, "level": 7},
    }
    for what, edit in edits.items():
        forged = [edit(jobs[0])] + jobs[1:]
        assert T.modlog_jobs_problems(T.parse_modlog(log4)[0], forged, spec), what
    v3, log3 = _log3(spec, tr, jobs, v=3)  # an older log: readable, with its weaker label (machine_status, window and level are not covered)
    assert T.jobs_witness(v3, jobs, log3, spec)[0]
    assert T.jobs_witness(v3, [{**jobs[0], "machine_status": {"working": 1.0}, "window": 99}] + jobs[1:], log3, spec)[0]
    ok, why = T.jobs_witness(v4, jobs, log4, spec)
    assert "ASSERTED BY THE EXECUTOR" in why and "skill_hash" in why
    assert "NOT machine_status" in T.jobs_witness(v3, jobs, log3, spec)[1]


def _direct_rebuilt(joined, spec, frac=0.7):
    """``joined`` with the water ``direct`` of its snapshots as the mod (lua_version 5) reports it after a consumer was lost and rebuilt at the half: the lost one's peak stays and the new one's count adds to it (monotone)."""
    snaps = [joined.start] + [x["after"] for x in joined.steps]
    cons = [float(s["consumed"].get("water", 0.0)) for s in snaps]
    t = copy.deepcopy(joined)
    for n, sn in enumerate([t.start] + [x["after"] for x in t.steps]):
        if isinstance(sn.get("evidence"), dict):
            sn["evidence"]["direct"] = {"water": v} if (v := round(frac * cons[n], 1)) else {}
    return t


def test_c2_a_consumer_destroyed_and_rebuilt_passes_when_the_mods_number_keeps_its_peak_and_a_fall_is_refused(dflt):
    from test_audit_a4 import _acid_like
    _, joined = _fluid_trace(dflt, v4=True, direct={"water": 1.0}, unmeasured=[])
    spec = dflt[0]
    t = _direct_rebuilt(joined, spec)  # monotone: what the mod now reports through a rebuild
    assert _audit(spec, t, _acid_like(_honest(t, spec), 0.40)) == []  # honest: 70 % passed directly before AND after the rebuild
    assert _audit(spec, t, _acid_like(_honest(t, spec), 0.05))  # a forger hiding 95 % is refused
    # the same with a FALL (the old restart): refused, not added up
    snaps = [t.start] + [x["after"] for x in t.steps]
    k = len(snaps) // 2
    fall = copy.deepcopy(t)
    for n, sn in enumerate([fall.start] + [x["after"] for x in fall.steps]):
        if n >= k:
            sn["evidence"]["direct"] = {"water": round(0.7 * (float(sn["consumed"].get("water", 0.0)) - float(snaps[k]["consumed"].get("water", 0.0))), 1)}
    assert any("falls from" in p for p in _audit(spec, fall, _acid_like(_honest(fall, spec), 0.40)))
    seq = ([0, 10, 25, 4, 9, 30] + [30] * len(snaps))[:len(snaps)]
    fake = [{**sn, "evidence": {**sn["evidence"], "direct": {"water": v}}} for sn, v in zip(snaps, seq)]
    assert T.fluid_direct_falls(spec, fake)
    assert T.fluid_direct_cum(spec, fake)["water"][:6] == [0, 10, 25, 25, 25, 30]  # the running maximum


# ------------------------------------------------------------------------------------------------ confirmation review 2 of issue 40
def _forged_direct_trace(dflt, kind="mono"):
    spec, tr0 = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    t = copy.deepcopy(tr0)
    for n, sn in enumerate(_snaps(t)):
        c = float(sn["consumed"].get("water", 0.0))
        sn["evidence"]["direct"] = {"water": v} if (v := round(c if kind == "mono" else (0.5 * c if n % 2 == 0 else 0.0), 1)) else {}
    return spec, tr0, t


def test_d1_a_forged_direct_loosens_the_floor_only_beside_a_log_that_agrees_with_it(dflt):
    from test_audit_m3 import _chain, _modlog_records
    spec, tr0, t = _forged_direct_trace(dflt)
    hid = forge(spec, t, _honest(t, spec), None, rules="new")  # the forger takes the forged direct for the floor: hides almost every move of the fluid
    assert _share(hid) < 0.2, _share(hid)
    assert audit_counters(spec, t, hid, direct_trusted=False) == [], "no mod log: master's fluid rules (the balance and the pair cap) and the note that the fluids are unmeasured, no flat floor (seventh review, 7-A2)"
    genuine_log = _chain(_modlog_records(spec, tr0))
    probs = audit_counters(spec, t, hid, modlog=genuine_log)
    assert any("not what the mod logged" in p for p in probs), probs  # the genuine log disagrees: refused by the log (the evidence is then not trusted, so no floor speaks)
    assert _audit(spec, t, hid) == []  # a log rewritten, re-chained and consistent with the forged trace passes: the log is unsigned (docs/LOGI_EVAL.md 5.9)


def test_d1_the_cap_at_the_consumption_holds_whatever_direct_says(dflt):
    spec, _, t = _forged_direct_trace(dflt)
    for sn in _snaps(t):
        sn["evidence"]["direct"] = {"water": 1e12}  # a number far above everything consumed
    honest = _honest(t, spec)
    assert audit_counters(spec, t, honest, direct_trusted=True) == []  # capped at the consumption: the floor is 0 at most, never negative (and a huge number is not an error)
    assert T.fluid_direct_cum(spec, _snaps(t))["water"][-1] == 1e12  # (the number itself is not clipped: the audit caps what it uses)


def test_d2_a_saw_tooth_direct_is_refused_with_or_without_the_log(dflt):
    spec, _, t = _forged_direct_trace(dflt, "saw")
    hid = forge(spec, t, _honest(t, spec), None, rules="new")
    assert any("falls from" in p for p in audit_counters(spec, t, hid))
    assert any("falls from" in p for p in _audit(spec, t, hid))


def test_d3_a_log_relabelled_to_an_older_format_is_refused(logi):
    spec, tr = logi
    jobs = _full_jobs(spec)
    v4, log4 = _log3(spec, tr, jobs, v=4)
    recs = [dict(r) for r in T.parse_modlog(log4)[0]]
    recs[0]["v"] = 2
    recs = [r for r in recs if r.get("k") != "job_skill"]  # relabelled 2, the skill lines dropped, re-chained
    forged = [{**jobs[0], "items_spent": {"iron-plate": 400.0}, "placements": 40}] + jobs[1:]
    log2 = _chain(recs)
    assert any("relabelled" in p for p in T.modlog_jobs_problems(T.parse_modlog(log2)[0], forged, spec))
    assert not T.jobs_witness(v4, forged, log2, spec)[0]
    assert not T.jobs_witness(v4, jobs, log2, spec)[0]  # even the genuine records: a format 2 log has no hash
    # evidence of a newer lua_version than the log's format allows
    recs3 = [dict(r) for r in _modlog_records(spec, _v3(_as(tr, "real"), lua_version=5, direct={}, unmeasured=[]))]
    recs3[0]["v"] = 3
    assert any("relabelled" in p for p in T.modlog_format_problems(recs3))
    recs3[0]["v"] = 5
    assert T.modlog_format_problems(recs3) == []


def test_d4_the_start_line_must_match_the_job_and_come_first_for_a_skill_job(logi):
    spec, tr = logi
    jobs = _full_jobs(spec)
    v4, log = _log3(spec, tr, jobs, v=4)
    recs = [dict(r) for r in T.parse_modlog(log)[0]]
    assert T.modlog_jobs_problems(recs, jobs, spec) == []
    wrong = [dict(r, kind="lab") if (r["k"] == "job_start" and r["job"] == 1) else r for r in recs]
    assert any("starts job #1 as" in p for p in T.modlog_jobs_problems(wrong, jobs, spec))
    after = [dict(r, t=r["t"] + 100.0) if (r["k"] == "job_start" and r["job"] == 1) else r for r in recs]  # written after the job's own start
    assert any("after the job's start" in p for p in T.modlog_jobs_problems(after, jobs, spec))
    late = [dict(r, t=jobs[0]["t_end"], late=True) if (r["k"] == "job_start" and r["job"] == 1) else r for r in recs]
    assert T.modlog_jobs_problems(late, jobs, spec), "a late start of a skill job (no real builder) is refused"
    eb = [{**j, "executor": "e3"} for j in jobs]  # the real builder's: written at the end, said so
    assert T.modlog_jobs_problems(late, eb, spec) == [] and T.modlog_late_starts(late) == 1
    v4b, logb = _log3(spec, tr, eb, v=4)
    recsb = [dict(r, t=eb[0]["t_end"], late=True) if (r["k"] == "job_start" and r["job"] == 1) else r for r in T.parse_modlog(logb)[0]]
    ok2, why = T.jobs_witness(v4b, eb, _chain(recsb), spec)
    assert ok2 and "logged at the end of the job" in why and "not evidence of when it started" in why, why


def test_d5_evidence_of_lua_version_4_keeps_the_flat_floor_and_the_note_says_when_the_log_is_missing(dflt):
    from test_audit_a4 import _acid_like
    spec, v5 = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    for sn in _snaps(v5):
        sn["evidence"]["direct"] = {"water": v} if (v := round(0.95 * float(sn["consumed"].get("water", 0.0)), 1)) else {}
    hid = _acid_like(_honest(v5, spec), 0.10)  # the daemon moved 10 %: 95 % could have passed directly, the mod measured it (lua_version 5)
    assert _audit(spec, v5, hid) == []
    v4 = copy.deepcopy(v5)
    for sn in _snaps(v4):
        sn["evidence"]["lua_version"] = 4  # the same numbers from an older mod (its count restarted with a rebuilt consumer): not used, the flat floor of 0.25 holds
    assert _audit(spec, v4, hid), "lua_version 4 evidence does not loosen the floor"
    assert "up to 75 %" in (T.fluid_hiding_note(spec, v4) or "")
    note = T.fluid_hiding_note(spec, v5, False)  # the same trace of lua_version 5 without a log that agrees with it: unmeasured, master's rules
    assert note and "UNMEASURED" in note and "no mod log that agrees" in note and "master" in note, note
    assert T.fluid_hiding_note(spec, v5, True) is None


def test_d1_audit_trace_prints_the_log_consistency_of_the_fluid_evidence(dflt, tmp_path, capsys):
    """The script's own path (it called ``audit_modlog`` without importing it: a NameError the unit tests did not reach)."""
    from test_audit_m3 import _chain, _modlog_records
    from test_audit_p2 import _game
    from test_trace import _audit_main
    from factorio_rl.trace import sidecar_path
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    _, path = _game(tmp_path, tr, _honest(tr, spec))
    sidecar_path(path, ".modlog.jsonl").write_text(_chain(_modlog_records(spec, tr)), encoding="utf-8")
    _audit_main(path)
    out = capsys.readouterr().out
    assert "consistent with the mod's unsigned log" in out and "up to 75 %" not in out, out
    sidecar_path(path, ".modlog.jsonl").unlink()
    _audit_main(path)
    out = capsys.readouterr().out
    assert "NOT LOG-CONSISTENT" in out and "UNMEASURED" in out and "up to 75 %" not in out, out

# ------------------------------------------------------------------------------------------------ seventh review, 7-A2/7-A3: an unmeasured game is never reported as plainly audited
def test_7a3_logi_eval_carries_the_fluid_note_in_its_verdict_line(dflt):
    from test_audit_a4 import le
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    good = _honest(tr, spec)
    log = _chain(_modlog_records(spec, tr))
    measured = {**le.evaluate_trace(tr, spec, counters=good, counters_file="present", modlog=log), "trace": "a.jsonl"}
    assert measured["header"]["fluid_note"] is None and "FLUIDS UNMEASURED" not in le.format_results([measured])
    spec2, tr2 = _fluid_trace(dflt)  # recorded with the log off: no evidence, version 2 (a version 3 trace without its log is a finding, not this)
    bare = {**le.evaluate_trace(tr2, spec2, counters=_honest(tr2, spec2), counters_file="present"), "trace": "b.jsonl"}  # the audit passes under master's fluid rules
    h = bare["header"]
    assert h["audit"]["status"] == "audited" and h["fluid_note"] and "UNMEASURED" in h["fluid_note"]
    text = le.format_results([bare])
    assert "FLUIDS UNMEASURED" in text and "  fluids: the fluids (" in text, text
    assert le.format_results([measured, bare]).count("== variant") == 2, "the note is part of the grouping key: an unmeasured game never sits in a measured block"

# ------------------------------------------------------------------------------------------------ review of fix-audit-seventh (items 1 to 4)
def test_n7_an_evidence_less_trace_gets_masters_verdict_on_the_pumpjack_only_fluid(dflt, monkeypatch):
    """The pumpjack-only refusal ("but only pumpjacks make it") is a rule of this pull request: it applies beside log-consistent evidence only.  A trace without evidence, or
    without a log that agrees, has master's verdict: the same findings whether or not the fluid is a pumpjack-only one."""
    spec, tr2 = _fluid_trace(dflt)
    lie2 = _hide_in_last_report(spec, tr2, _honest(tr2, spec), rem=0.9)
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    lie = _hide_in_last_report(spec, tr, _honest(tr, spec), rem=0.9)
    big = copy.deepcopy(lie)  # crude oil hidden past the boxes' volume (665 400 for the 50 pairs of the fixture): the refusal would fire if it were not gated
    big[-1]["path"]["water"]["produced"], big[-1]["path"]["water"]["daemon_removed"] = 5e6, 0.0
    lie = big
    plain = {"v2": audit_counters(spec, tr2, lie2), "v3": audit_counters(spec, tr, lie, direct_trusted=False)}
    monkeypatch.setattr(T, "pumpjack_only_fluids", lambda sp: {"water": True})  # the same fluid, if only pumpjacks made it (crude oil)
    assert audit_counters(spec, tr2, lie2) == plain["v2"] and audit_counters(spec, tr, lie, direct_trusted=False) == plain["v3"]
    assert not any("only pumpjacks make it" in p for p in plain["v2"] + plain["v3"])
    assert any("only pumpjacks make it" in p for p in _floors(spec, tr, lie)), "beside log-consistent evidence the refusal holds"


def test_item3_the_allowance_never_widens_and_a_recorded_daemon_period_other_than_30_is_a_finding(dflt):
    spec, tr = dflt
    item = "copper-cable"  # yield 2

    def with_period(extra, period):
        out = _stock_over(spec, tr, item, extra, "wait(60)")
        if period is not None:
            out.meta["daemon_period"] = period
        return out
    assert audit_snapshot_counts(spec, with_period(3.9, None))  # no field: one craft (2 units)
    assert audit_snapshot_counts(spec, with_period(3.9, 30))
    assert audit_snapshot_counts(spec, with_period(3.9, 10)), "a faster daemon does not widen it"
    assert audit_snapshot_counts(spec, with_period(1.5, 30)) == [] and audit_snapshot_counts(spec, with_period(1.5, None)) == []  # 30 and absent pass
    for bad in ("fast", -3, 0, True, float("nan"), 300, 60, 10, 31):  # the recorder writes none today: anything but 30 is a finding, and never widens
        probs = audit_snapshot_counts(spec, with_period(0.0, bad))
        assert any("daemon_period" in p for p in probs), (bad, probs)
        assert audit_snapshot_counts(spec, with_period(3.9, bad)), "no widening"


def test_item2_logi_compare_refuses_to_mix_games_with_and_without_a_fluid_note():
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec_ = importlib.util.spec_from_file_location("logi_compare_a5b", root / "scripts" / "logi_compare.py")
    lc = importlib.util.module_from_spec(spec_)
    sys.modules["logi_compare_a5b"] = lc
    spec_.loader.exec_module(lc)
    from test_logi_compare import RULE, _sets
    s, l = _sets({"p_ok": 0.80}, {"p_ok": 0.97, "ticks": 2000.0})
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] == "win"
    for g in s + l:
        g["fluid_note"] = True  # all unmeasured: one kind, comparable
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] == "win"
    l[0]["fluid_note"] = False
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no verdict" and any("fluid note" in x for x in res["floor_problems"]), res


def test_item4_a_version_3_trace_with_its_log_deleted_is_a_finding_not_the_lenient_path(dflt, tmp_path, capsys):
    from test_audit_p2 import _game
    from test_trace import _audit_main
    from factorio_rl.trace import sidecar_path
    spec, tr0, t = _forged_direct_trace(dflt)  # the reviewer's forgery: ``direct`` raised to the consumption, the log deleted
    hid = forge(spec, t, _honest(t, spec), None, rules="new")
    assert _share(hid) < 0.2
    probs = audit_counters(spec, t, hid)
    assert any("version 3" in p and "log of the game" in p and "missing" in p for p in probs), probs
    _, path = _game(tmp_path, t, hid, name="deleted.jsonl")
    assert _audit_main(path) == 1 and "missing" in capsys.readouterr().out
    t.meta["record_log"] = False  # the header claims no log was recorded, the snapshots carry the mod's evidence: contradiction, not a way out
    assert any("record_log was off" in p for p in audit_counters(spec, t, hid))
    # a version 3 trace WITH its log that agrees has no such finding
    assert not any("log of the game" in p for p in _audit(spec, tr0, _honest(tr0, spec)))


def test_item4_a_trace_recorded_with_the_log_off_is_version_2_and_keeps_masters_exit_with_the_note(dflt, tmp_path, capsys):
    """No evidence is recorded with the log off: the trace is of version 2 (master parity), the acid-like share 0.19 passes, and the output says the fluids are unmeasured."""
    from test_audit_a4 import _acid_like
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = _fluid_trace(dflt)
    assert T.rules_version(tr) == 2
    honest = _honest(tr, spec)
    assert audit_counters(spec, tr, _acid_like(honest, 0.19)) == []  # the genuine seed-7026 game's lowest acid share: master's exit code (0)
    _, path = _game(tmp_path, tr, honest)
    assert _audit_main(path) == 0
    out = capsys.readouterr().out
    assert "UNMEASURED" in out and "recorded without the mod evidence" in out, out


# ------------------------------------------------------------------------------------------------ eighth review, 8-A1: fluid lost with a machine
def _lost_trace(dflt, lost=None, blind=None, gone=0, lua=7, losses=None, items=None, enemies=True):
    """A trace whose snapshots after the start show ``gone`` machines fewer of every kind that stood at the start (and no BUILD decision: so ``gone`` machines of each kind left the game)."""
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _v3(_with_pair(tr, spec), lua_version=lua, direct={}, unmeasured=[], lost=lost, blind=blind)
    tr.meta = dict(tr.meta or {}, enemies=bool(enemies))  # the header's word; the audit does not rest on it for evidence older than 6 (review of d2e24d0, fix 1)
    for s in _snaps(tr):
        s["losses"] = float(gone if losses is None else losses)
        if s is not tr.start:
            s["machines"] = {k: max(0.0, float(v) - gone) for k, v in tr.start["machines"].items()}
            if items is not None and lua >= 7:
                s["evidence"]["lost_items"] = dict(items)
    return spec, tr


def _water_boxes(spec, tr):
    """The volume of the fluid boxes of one machine of every kind that uses or makes water (the most one lost machine of each kind can have held)."""
    kinds_with_start = {k for k, v in tr.start["machines"].items() if v > 0}
    return sum(sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(k.machine, ())) for k in spec.kinds if k.name in kinds_with_start)


def _gap_lie(spec, tr, frac=0.5):
    """The counters of a game in which fluid vanished with machines: made minus removed does not agree with consumed minus inserted."""
    lie = _honest(tr, spec)
    for r in lie:
        d = r["path"]["water"]
        d["daemon_inserted"], d["daemon_removed"] = 0.0, frac * d["produced"]
    last = lie[-1]["path"]["water"]
    return lie, abs((last["produced"] - last["daemon_removed"]) - (last["consumed"] - last["daemon_inserted"]))


def _balance(probs):
    return [p for p in probs if "fluid boxes hold" in p and "water" in p]


def test_8a1_fluid_lost_with_destroyed_machines_is_in_the_balance_and_only_up_to_the_bound(dflt):
    spec, tr = _lost_trace(dflt)
    lie, gap = _gap_lie(spec, tr)
    per = _water_boxes(spec, tr)
    gone = int(gap / per) + 2  # machines of each water kind that left: their boxes could have held more than the gap
    assert gap > 100 and _balance(_audit(spec, tr, lie)), "no lost fluid recorded: the gap is refused (the old behaviour)"
    spec, tr = _lost_trace(dflt, lost={"water": gap + 1.0}, gone=gone)  # the mod measured that this much water went with the machines biters destroyed
    assert _balance(_audit(spec, tr, lie)) == []
    spec, tr = _lost_trace(dflt, lost={"water": gap / 2}, gone=gone)
    assert _balance(_audit(spec, tr, lie)), "less than the gap: refused"
    spec, tr = _lost_trace(dflt, lost={"water": gap + 1.0}, gone=0)  # no machine left: the forged figure has nothing to come from
    assert _balance(_audit(spec, tr, lie)), "bounded by the boxes of the machines that left"
    spec, tr = _lost_trace(dflt, lost={"water": gap + 1.0}, gone=gone)
    for s in _snaps(tr)[:-2]:
        s["evidence"]["lost_fluid"] = {"water": gap + 10.0}
    assert any("lost_fluid falls" in p for p in _audit(spec, tr, lie)), "cumulative: it never falls"


def test_8a1_the_cap_is_the_boxes_of_the_machines_that_left_and_not_a_multiple_of_it(dflt):
    """Opus review of the eighth slice, finding 1 (and the mutant that took the cap times ten): a forger who claims MORE than the boxes of the machines that left can have held gets the cap, not the claim."""
    spec, tr = _lost_trace(dflt)
    per = _water_boxes(spec, tr)
    lie = _honest(tr, spec)
    for r in lie:  # water made and not consumed, taken out or put in: a gap of three times the boxes of one machine of each kind
        d = r["path"]["water"]
        d["produced"], d["consumed"], d["daemon_inserted"], d["daemon_removed"] = 3.0 * per, 0.0, 0.0, 0.0
    gap = 3.0 * per
    spec, tr = _lost_trace(dflt, lost={"water": 10 * per}, gone=1)  # one machine of each kind left: the claim of ten times what it could hold
    assert _balance(_audit(spec, tr, lie)), "capped at what the machines that left could hold: the claim of ten times that is no help"
    spec, tr = _lost_trace(dflt, lost={"water": gap + 1.0}, gone=4)
    assert _balance(_audit(spec, tr, lie)) == [], "a cap above the gap lets the genuine figure through"


def test_8a1_the_removal_floor_counts_the_fluid_that_left_with_machines(dflt):
    """Mutant L2 of the review: the lost fluid was left out of the removal floor (``vol_b``).  The daemon took out too little of what machines made, and the fluid that machines made and lost explains it."""
    from test_audit_a4 import _with_pair
    spec, base = dflt
    base = _with_pair(base, spec)
    t_rep = _honest(base, spec)[-2]["t"]
    per = _water_boxes(spec, base)

    def trace(lost, gone):
        out = _v3(base, lua_version=7, direct={}, unmeasured=[], lost=lost)
        for s in _snaps(out):
            s["losses"] = float(gone)
            s["machines"] = {k: max(0.0, float(v) - (gone if s["t"] > 0 else 0)) for k, v in out.start["machines"].items()}
            s["evidence"]["held_fluid"] = {"water": 1e9} if s["t"] > t_rep else {}  # (the balance tolerates the gap: the removal floor reads the snapshot BEFORE the report)
        return out
    plain = trace(None, 0)
    lie = _hide_in_last_report(spec, plain, _honest(plain, spec), rem=0.9, idx=-2)
    assert any("took out only" in p for p in _floors(spec, plain, lie))
    produced = float(_snaps(plain)[-2]["produced"].get("water", 0.0))
    gone = int(produced / per) + 2
    with_loss = trace({"water": produced}, gone)  # the boxes that left held what the daemon did not take out
    assert not any("took out only" in p for p in _floors(spec, with_loss, lie)), _floors(spec, with_loss, lie)


def _log_counts(tr, counts=None):
    """What the mod's log says of the machine count at every snapshot (the evidence line's ``machines``, by its game time): ``counts`` maps a snapshot index to a number, the start's total otherwise."""
    base = float(sum(tr.start["machines"].values()))
    return {round(float(s["evidence"].get("t", s["t"])), 2): float((counts or {}).get(i, base)) for i, s in enumerate(_snaps(tr)) if isinstance(s.get("evidence"), dict)}


def test_8a1_without_lost_fluid_in_the_evidence_the_measured_boxes_hold_until_the_logged_fall_and_the_boxes_that_left_after_it(dflt):
    """Opus review finding 2, the confirmation review's finding 1 and the tenth review's 10-A1: a biter game recorded with the mod of master (evidence lua_version 5, no lost_fluid) is not refused for fluid that
    left with a machine.  The measured ``held_fluid`` bounds the balance as before; from the first snapshot at which the LOGGED machine count falls, the boxes of the machines that can have left
    (``kinds_left`` x the boxes of the kinds that can hold the fluid) are added to it: not the game data's volume of every machine that ever stood (129 100 of each fluid on the reviewer's game against a
    measured 25 to 2 815).  The snapshot field ``losses`` (not in the log) moves nothing."""
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    lie, gap = _gap_lie(spec, tr)
    per = _water_boxes(spec, tr)
    n = len(_snaps(tr))
    flat = _log_counts(tr)
    assert _balance(_floors(spec, tr, lie, log_machines=flat)), "no loss in the log: the measured (empty) boxes bound the balance, the gap is refused"
    for s in _snaps(tr):  # a forger writes losses into the snapshots: the log still says nothing was lost
        s["losses"] = 3.0 if s["t"] > 0 else 0.0
    assert _balance(_floors(spec, tr, lie, log_machines=flat)), "a faked ``losses`` gains nothing: the log's machine count did not fall"
    gone = int(gap / per) + 2  # machines of each water kind that left: their boxes could have held more than the gap
    spec, tr = _lost_trace(dflt, lua=5, gone=gone)
    total = float(sum(tr.start["machines"].values()))
    def nb(i):  # the machines built by snapshot i (the logged count holds them; the snapshots of this synthetic trace do not move with them)
        ht = float(_snaps(tr)[i]["t"]) + 1e-6
        return sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
    nk = sum(1 for v in tr.start["machines"].values() if v > 0)  # the trace's snapshots show `gone` fewer of EVERY kind: the logged count falls by `gone` per kind
    fall = _log_counts(tr, {i: total + nb(i) - gone * nk for i in range(1, n)})
    assert _balance(_floors(spec, tr, lie, log_machines=fall)) == [], "after the logged fall, with machines gone: the boxes of the machines that left are allowed"
    assert _balance(_floors(spec, tr, lie, log_machines=_log_counts(tr))), "machines gone in the trace but no fall in the log: nothing is allowed"
    big = copy.deepcopy(lie)
    for r in big:  # a gap of 30 000 beside boxes of 13 200 for one machine of each kind (50 stood: the game data's volume of all of them is 660 000)
        r["path"]["water"]["consumed"] += 30000.0
    spec, tr = _lost_trace(dflt, lua=5, gone=1)
    fall1 = _log_counts(tr, {i: total + nb(i) - nk for i in range(1, n)})
    assert _balance(_floors(spec, tr, big, log_machines=fall1)), "one machine fell: its boxes are all that is allowed, not the volume of every machine that ever stood (10-A1)"
    spec, tr = _lost_trace(dflt, lua=5, gone=4)
    assert _balance(_floors(spec, tr, big, log_machines=_log_counts(tr, {i: total + nb(i) - 4 * nk for i in range(1, n)}))) == [], "four machines fell: their boxes cover the gap"
    assert _balance(_floors(spec, tr, lie, log_machines={})) == [], "a log without machine counts is no witness: the boxes of the machines that left hold from the start"
    spec, tr = _lost_trace(dflt, lua=5, gone=gone)
    old = copy.deepcopy(tr)
    for s in _snaps(old):
        s["evidence"]["lost_fluid"] = {"water": 1e12}  # a lua_version 5 mod never wrote it: ignored
    assert _balance(_floors(spec, old, lie, log_machines=_log_counts(old))), "ignored, so no machine fell in the log: refused"

def test_11_a3_a_header_that_says_no_enemies_gains_nothing_on_old_evidence(dflt, monkeypatch):
    """Review of d2e24d0, fix 1: the refusal of evidence older than 6 in a game with losses rests on the header's ``enemies`` / ``defence``; a forger who writes both false must gain nothing.  The machines that
    left then count only from the kinds that can leave a game without enemies (a drill picked up by ``relocate_drill``, the machine of a job cell a failed job undoes: a crafter that holds no fluid), none of which
    holds a fluid: the allowance of fluid is 0 and the gap the lost machines were to explain is refused, with or without ``allow_old_losses``.  The same trace with the header that says enemies is accepted
    with the opt-in (the old rule) and refused without it."""
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    lie, gap = _gap_lie(spec, tr)
    gone = int(gap / _water_boxes(spec, tr)) + 2
    for enemies in (True, False):
        spec, tr = _lost_trace(dflt, lua=5, gone=gone, enemies=enemies)
        n = len(_snaps(tr))
        total = float(sum(tr.start["machines"].values()))
        nk = sum(1 for v in tr.start["machines"].values() if v > 0)
        def nb(i, tr=tr):
            ht = float(_snaps(tr)[i]["t"]) + 1e-6
            return sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
        fall = _log_counts(tr, {i: total + nb(i) - gone * nk for i in range(1, n)})
        for opt in (False, True):
            probs = _floors(spec, tr, lie, log_machines=fall, allow_old_losses=opt, notes=[])
            if enemies:
                assert (not opt) == any("lost machines" in p for p in probs), probs
                assert _balance(probs) == [], probs
            else:
                assert _balance(probs), "the header says no enemies: the machines that left held no fluid, the gap is refused (opt-in or not)"
    spec, tr = _lost_trace(dflt, lua=5, gone=gone, enemies=False)  # defence alone is enough: the old-evidence refusal fires and the old allowance holds with the opt-in
    monkeypatch.setattr(spec, "defence", True)  # 13-A1: defence is the SPEC's (its fingerprint), whatever the header says
    tr.meta = dict(tr.meta, enemies=False, defence=False)
    n = len(_snaps(tr))
    total = float(sum(tr.start['machines'].values()))
    nk = sum(1 for v in tr.start['machines'].values() if v > 0)
    fall = _log_counts(tr, {i: total - gone * nk + sum(1 for st in tr.steps if st.get('valid', True) and str(st['action']).startswith('build(') and float(st['after']['t']) <= float(_snaps(tr)[i]['t']) + 1e-6) for i in range(1, n)})
    assert any('lost machines' in p for p in _floors(spec, tr, lie, log_machines=fall, notes=[]))
    assert _balance(_floors(spec, tr, lie, log_machines=fall, allow_old_losses=True, notes=[])) == [], 'a defence spec: a game with enemies, whatever the header says'
    assert any('the header says defence=False but the spec' in p for p in _floors(spec, tr, lie, log_machines=fall, notes=[])), 'and the header that contradicts the spec is a finding'

def test_11_fix2_the_weakened_checks_of_the_review_of_d2e24d0(dflt, logi, tmp_path, capsys, monkeypatch):
    """Review of d2e24d0, fix 2: mutants that survived.  M6 the tolerance of a builder field scaled by the record's value; M7 the valid REMOVE not subtracted in the 11-A3 rule; M10 the loss threshold of that rule
    loosened from 0.5 to 3.5 machines; M13 the drill allowance three times as large; M9 the miner-role filter of that allowance dropped; M11 / M12 the command line's flag ignored and the note never printed."""
    # M6: a finite number that is far from the logged one is refused, whatever its own size (the tolerance scales by the logged 1 700, not by 1e30)
    spec_l, tr_l = logi
    plain = _full_jobs(spec_l)
    _, log = _log8(spec_l, tr_l, [_builder_fields(j) for j in plain], v=9)
    recs = T.parse_modlog(log)[0]
    text = next(r["rc"] for r in recs if r.get("k") == "job" and r["job"] == plain[0]["job"])
    assert T.job_text_problem({**_builder_fields(plain[0]), "builder_ticks": 1e30}, text, ext=True), "1e30 against a logged number of the order of 1 700"
    assert not T._deep_close(1e30, 1700.0) and not T._deep_close(1700.0, 1e30)
    # M7 and M10: the 11-A3 rule
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    tr.meta = dict(tr.meta or {}, enemies=True)
    n = len(_snaps(tr))
    total = float(sum(tr.start["machines"].values()))
    kind = next(k for k, v in tr.start["machines"].items() if v > 0)
    lie, gap = _gap_lie(spec, tr)
    def lost_msgs(log_counts):
        return [p for p in _floors(spec, tr, lie, log_machines=log_counts) if "lost machines" in p]
    def nb(i):
        ht = float(_snaps(tr)[i]["t"]) + 1e-6
        return sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
    assert lost_msgs(_log_counts(tr, {i: total + nb(i) for i in range(1, n)})) == [], "the log counts what the decisions leave"
    assert lost_msgs(_log_counts(tr, {i: total + nb(i) - 1 for i in range(1, n)})), "ONE machine fewer in the log than the decisions leave is a loss (threshold 0.5, not 3.5)"
    removed = copy.deepcopy(tr)
    for st in removed.steps[2:]:
        st["action"], st["valid"] = f"remove({kind})", True  # three valid REMOVE decisions of a kind that stood at the start from the second step on
    def rm(i):
        ht = float(_snaps(removed)[i]["t"]) + 1e-6
        return sum(1 for st in removed.steps if str(st["action"]).startswith("remove(") and float(st["after"]["t"]) <= ht)
    def nb2(i):
        ht = float(_snaps(removed)[i]["t"]) + 1e-6
        return sum(1 for st in removed.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
    ok = _log_counts(removed, {i: total + nb2(i) - rm(i) for i in range(1, n)})
    assert max(rm(i) for i in range(1, n)) >= 3
    assert [p for p in _floors(spec, removed, lie, log_machines=ok) if "lost machines" in p] == [], "machines that left by valid REMOVE decisions are no loss (M7)"
    # M13 and M9: one item per standing drill of a kind that makes the item, and no allowance for a crafter
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    def game(item, maker, produced, n=300):
        ii = spec.item_index[item]
        tr2 = _v3(tr, lua_version=7, direct={}, unmeasured=[])
        held = n * float(spec.gd.items[item].stack_size)
        for s in _snaps(tr2):
            s["machines"] = {**s.get("machines", {}), maker: float(n)}
            s["losses"] = 0.0
            s["evidence"]["held"] = {item: held}
            if s is not tr2.start:
                s["produced"] = {**s["produced"], item: held + produced}
        lie2 = _honest(tr2, spec)
        for r in lie2:
            d = r["path"][item]
            d["produced"], d["daemon_removed"] = held + produced, 50.0
        return [p for p in _floors(spec, tr2, lie2) if item in p and "daemon removed only" in p]
    ore = "iron-ore"
    miner = next(k.name for k in spec.kinds if k.role == "miner" and float(spec.kind_out[k.index, spec.item_index[ore]]) > 0)
    assert game(ore, miner, 300) == [] and game(ore, miner, 600), "one item per drill (300), not two (M13)"
    plate = "iron-plate"
    crafter = next(k.name for k in spec.kinds if k.role == "crafter" and float(spec.kind_out[k.index, spec.item_index[plate]]) > 0)
    assert game(plate, crafter, 300), "a crafter that makes the item has no allowance: the one-item rule is for drills (M9)"
    # M11 / M12: the command line passes the flag on and prints the notes (the audit itself is replaced by a recorder: the script's own path is what is tried)
    from test_audit_p2 import _game
    from test_trace import _audit_main
    spec, tr = _fluid_trace(dflt, v4=True, direct={}, unmeasured=[])
    _, path = _game(tmp_path, tr, _honest(tr, spec))
    seen = []
    real = T.audit_counters
    def recorder(*a, allow_old_losses=False, notes=None, **kw):
        seen.append(allow_old_losses)
        if notes is not None and allow_old_losses:
            notes.append("OLD EVIDENCE WITH LOSSES (opt-in): a note")
        return real(*a, allow_old_losses=allow_old_losses, notes=notes, **kw)
    monkeypatch.setattr(T, "audit_counters", recorder)
    _audit_main(path)
    assert seen == [False] and "OLD EVIDENCE WITH LOSSES" not in capsys.readouterr().out
    _audit_main(path, "--allow-old-evidence-losses")
    assert seen == [False, True] and "OLD EVIDENCE WITH LOSSES (opt-in): a note" in capsys.readouterr().out


def test_11_a6_a_game_that_researched_mining_productivity_is_not_audited_by_the_one_item_rule(dflt):
    """Review of d2e24d0: with mining productivity a full drill holds more than the one item measured (15 for 14 drills with productivity 1 and 2 cheated in); the spec's tech list has no such technology today,
    and the rule must not be applied silently if a trace names one: it is a finding."""
    spec, tr = _lost_trace(dflt, lua=7, gone=0)
    assert not any("mining-productivity" in p for p in _floors(spec, tr, _honest(tr, spec), log_machines=_log_counts(tr)))
    tr2 = copy.deepcopy(tr)
    _snaps(tr2)[-1]["techs"] = list(_snaps(tr2)[-1].get("techs") or []) + ["mining-productivity-1"]
    assert any("mining-productivity-1" in p for p in _floors(spec, tr2, _honest(tr2, spec), log_machines=_log_counts(tr2)))


def test_13_a1_a_header_that_contradicts_its_spec_is_a_finding(dflt, monkeypatch):
    """Thirteenth review, 13-A1: the forged trace kept the defence spec's fingerprint and wrote ``defence: false`` in its header.  Every header flag that the spec also carries (the rows of VARIANT_AXES and the job
    settings, and ``spec_flags``) is compared with the spec the fingerprint names; ``enemies`` is carried by no fingerprint and is not compared."""
    spec, tr = dflt
    assert T.header_spec_problems(spec, tr) == []
    for flag, bad in (("defence", True), ("logistics", "inserters"), ("research_switch", True)):
        tr2 = copy.deepcopy(tr)
        tr2.meta = dict(tr2.meta or {}, **{flag: bad})
        assert any(f"the header says {flag}=" in p for p in T.header_spec_problems(spec, tr2)), flag
    tr3 = copy.deepcopy(tr)
    tr3.meta = dict(tr3.meta or {}, spec_flags={"defence": True})
    assert any("spec_flags" in p for p in T.header_spec_problems(spec, tr3))
    tr4 = copy.deepcopy(tr)
    tr4.meta = dict(tr4.meta or {}, enemies=True)
    assert T.header_spec_problems(spec, tr4) == [], "enemies is no flag of the spec"
    monkeypatch.setattr(spec, "defence", True)  # the spec the fingerprint names has defence: a header that says false is the forgery
    tr5 = copy.deepcopy(tr)
    tr5.meta = dict(tr5.meta or {}, defence=False)
    assert any("defence=False" in p for p in T.header_spec_problems(spec, tr5))


def _old_game(dflt, *, lost_kinds, lost, items=False, enemies=True, defence=False, monkeypatch=None):
    """An evidence 5 game: ``lost`` machines of each kind in ``lost_kinds`` are gone from every snapshot after the start; the log counts them gone (the total falls by ``len(lost_kinds) * lost``).  Returns
    (spec, trace, log_machines)."""
    spec, tr = _lost_trace(dflt, lua=5, gone=0, enemies=enemies)
    if monkeypatch is not None and defence:
        monkeypatch.setattr(spec, "defence", True)
    for s in _snaps(tr)[1:]:
        for k in lost_kinds:
            s["machines"][k] = max(0.0, float(s["machines"].get(k, 0.0)) - lost)
    total = float(sum(tr.start["machines"].values()))
    def nb(i):
        ht = float(_snaps(tr)[i]["t"]) + 1e-6
        return sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
    n = len(_snaps(tr))
    return spec, tr, _log_counts(tr, {i: total + nb(i) - lost * len(lost_kinds) for i in range(1, n)})


def _follow_builds(tr):
    """The synthetic snapshots of the fixtures do not move with the BUILD decisions; here every snapshot's machines are the start's plus the valid builds of each kind by then (nothing is gone)."""
    for s in _snaps(tr)[1:]:
        ht = float(s["t"]) + 1e-6
        s["machines"] = {k: float(v) + sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]) == f"build({k})" and float(st["after"]["t"]) <= ht) for k, v in tr.start["machines"].items()}
        for st in tr.steps:
            a_ = str(st["action"])
            if a_.startswith("build(") and a_[6:-1] not in s["machines"] and float(st["after"]["t"]) <= ht:
                s["machines"][a_[6:-1]] = float(sum(1 for st2 in tr.steps if str(st2["action"]) == a_ and float(st2["after"]["t"]) <= ht))


def test_13_a3_machines_that_hold_no_fluid_do_not_refuse_a_game_of_old_evidence(dflt):
    """13-A3: an evidence 5 game whose only machine-count falls are drills (picked up by ``relocate_drill``) was refused for fluid that drills do not hold.  Only the fall of a machine that holds a fluid refuses the
    game; the same fall of a kind with a fluid box does."""
    spec, tr = dflt
    drill = next(k.name for k in spec.kinds if k.role == "miner")
    fluid_kind = next(k.name for k in spec.kinds if T.kind_fluids(spec)[k.index])
    for kind, refused in ((drill, False), (fluid_kind, True)):
        spec, tr = _lost_trace(dflt, lua=5, gone=0)
        tr.meta = dict(tr.meta or {}, enemies=True)
        tr.start["machines"][kind] = float(tr.start["machines"].get(kind, 0.0)) + 5.0
        _follow_builds(tr)
        n = len(_snaps(tr))
        total = float(sum(tr.start["machines"].values()))
        nbk = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= float(_snaps(tr)[i]["t"]) + 1e-6)
        for s in _snaps(tr)[1:]:
            s["machines"][kind] = float(s["machines"][kind]) - 3.0
        log = _log_counts(tr, {i: total + nbk(i) - 3 for i in range(1, n)})
        lie, _gap = _gap_lie(spec, tr)
        probs = _floors(spec, tr, lie, log_machines=log)
        assert any("lost machines" in p for p in probs) == refused, (kind, refused, [p[:120] for p in probs if "lost" in p])


def test_13_a2_solids_of_destroyed_drills_are_allowed_under_the_flag_up_to_one_stack_per_machine_the_log_counts(dflt):
    """13-A2: an evidence 5 game with enemies whose drills died was refused on solids with the flag too (``lost_items_allow`` gave 0 below evidence 7).  Under the flag, in a game with enemies, a stack per machine
    that left, no more machines than the log's total says; without the flag nothing."""
    from test_audit_a4 import _with_pair
    spec, tr0 = dflt
    tr0 = _with_pair(tr0, spec)
    item = "iron-ore"
    ii = spec.item_index[item]
    maker = next(k.name for k in spec.kinds if k.role == "miner" and float(spec.kind_out[k.index, ii]) > 0)
    n, lost = 300, 100
    per = float(spec.gd.items[item].stack_size)

    def game(extra, enemies=True, flag=True, log_lost=lost):
        tr = _v3(tr0, lua_version=5, direct={}, unmeasured=[])
        tr.meta = dict(tr.meta or {}, enemies=enemies)
        held = (n - lost) * per
        for k, s in enumerate(_snaps(tr)):
            s["machines"] = {**s.get("machines", {}), maker: float(n if s is tr.start else n - lost)}
            s["losses"] = 0.0
            s["evidence"]["held"] = {item: held if s is not tr.start else n * per}
            if s is not tr.start:
                s["produced"] = {**s["produced"], item: held + (n - lost) + extra}
        total = float(sum(tr.start["machines"].values()))
        ht = lambda i: float(_snaps(tr)[i]["t"]) + 1e-6
        nbs = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht(i))
        log = _log_counts(tr, {i: total + nbs(i) - log_lost for i in range(1, len(_snaps(tr)))})
        lie = _honest(tr, spec)
        for r in lie:
            d = r["path"][item]
            d["produced"], d["daemon_removed"] = held + (n - lost) + extra, 50.0
        return [p for p in _floors(spec, tr, lie, log_machines=log, allow_old_losses=flag, notes=[]) if item in p and "daemon removed only" in p]
    assert game(lost * per) == [], "the stacks of the destroyed drills: allowed under the flag"
    assert game(lost * per + 1000), "more than one stack per machine that left (and the drills' one item each): refused"
    assert game(lost * per, flag=False), "without the flag: nothing is allowed below evidence 7"
    assert game(lost * per, enemies=False), "a game without enemies (default spec, the header says so): no solids allowance even with the flag (X10)"
    assert game(lost * per, log_lost=1), "the log's total says one machine left, not a hundred: the stacks of one"


def test_13_a4_the_allowance_of_old_evidence_is_bounded_by_the_machine_total_the_log_witnesses(dflt):
    """13-A4: the allowance followed the trace's per-kind counts, which evidence below 8 does not witness: a forger who moves counts onto the kinds with the largest boxes raised it.  The log's machine total is
    witnessed: no more machines than (the decisions leave) minus (the log counts) can have left, each with the largest box that holds the fluid.  The printed allowance is the same upper bound."""
    spec, tr = _lost_trace(dflt, lua=5, gone=3)
    tr.meta = dict(tr.meta or {}, enemies=True)
    n = len(_snaps(tr))
    total = float(sum(tr.start["machines"].values()))
    nb = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= float(_snaps(tr)[i]["t"]) + 1e-6)
    k0 = next(i for i in range(2, n) if nb(i) == nb(i - 1))  # a snapshot with no build since the one before: the logged count FALLS there
    one = _log_counts(tr, {i: total + nb(i) - (1 if i >= k0 else 0) for i in range(1, n)})  # the log says ONE machine left; the trace's own counts say three of every kind
    kf = T.kind_fluids(spec)
    maxvol = max(sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(k.machine, ())) for k in spec.kinds if "water" in kf[k.index])
    lie, gap = _gap_lie(spec, tr)
    big = copy.deepcopy(lie)
    for r in big:
        r["path"]["water"]["consumed"] += 1.5 * maxvol
    probs = _floors(spec, tr, big, log_machines=one, allow_old_losses=True, notes=[])
    assert _balance(probs), "one machine left by the log's total: at most the largest box of one machine, not three of every kind's"
    three = _log_counts(tr, {i: total + nb(i) - (3 * sum(1 for v in tr.start["machines"].values() if v > 0) if i >= k0 else 0) for i in range(1, n)})
    assert _balance(_floors(spec, tr, big, log_machines=three, allow_old_losses=True, notes=[])) == [], "the log counts them all gone: the boxes cover the gap"
    notes: list = []
    _floors(spec, tr, lie, log_machines=one, allow_old_losses=True, notes=notes)
    assert notes and "UPPER BOUNDS" in notes[0] and "solids" in notes[0], notes
    import re
    mm = re.search(r"water ([\d,]+)", notes[0]); assert mm, notes[0]; got = float(mm.group(1).replace(",", ""))
    assert got <= maxvol + 1.0, (got, maxvol, "the printed allowance of water is at most the largest box of ONE machine: the log says one machine left")


def test_13_x14_valid_removes_are_subtracted_in_the_unexplained_machine_count(dflt):
    """Review of 96bdf13, X14: ``unexplained`` is (the machines the decisions leave) minus (the machines the log counts); the valid REMOVE decisions are part of what the decisions leave.  Three valid REMOVEs and
    ONE machine lost: the bound of the printed allowance is one machine's box, not four."""
    spec, tr = _lost_trace(dflt, lua=5, gone=3)
    tr.meta = dict(tr.meta or {}, enemies=True)
    n = len(_snaps(tr))
    total = float(sum(tr.start["machines"].values()))
    kind = next(k.name for k in spec.kinds if T.kind_fluids(spec)[k.index] and tr.start["machines"].get(k.name, 0) > 0)
    for st in tr.steps[2:5]:
        st["action"], st["valid"] = f"remove({kind})", True
    ht = lambda i: float(_snaps(tr)[i]["t"]) + 1e-6
    nb = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht(i))
    rm = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("remove(") and float(st["after"]["t"]) <= ht(i))
    k1 = next(i for i in range(1, n) if rm(i) == 3) + 1
    log = _log_counts(tr, {i: total + nb(i) - rm(i) - (1 if i >= k1 else 0) for i in range(1, n)})
    kf = T.kind_fluids(spec)
    maxvol = max(sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(k.machine, ())) for k in spec.kinds if "water" in kf[k.index])
    lie, _gap = _gap_lie(spec, tr)
    notes: list = []
    _floors(spec, tr, lie, log_machines=log, allow_old_losses=True, notes=notes)
    import re
    assert notes, "one machine is gone that no decision removed"
    mm = re.search(r"water ([\d,]+)", notes[0]); assert mm, notes[0]
    assert float(mm.group(1).replace(",", "")) <= maxvol + 1.0, (notes[0][:400], maxvol)


def test_13_a5_the_machines_table_is_needed_in_every_snapshot_and_an_invalid_remove_leaves_no_machine(dflt):
    """13-A5: two mutants of the eleventh round survived the whole set: the machines-table check applied to the first three snapshots only, and a REMOVE that was not valid counted as a machine that left."""
    spec, tr = _lost_trace(dflt, lua=7, gone=0)
    lie, _gap = _gap_lie(spec, tr)
    for idx in (5, len(_snaps(tr)) - 1):
        cut = copy.deepcopy(tr)
        del _snaps(cut)[idx]["machines"]
        assert any("no machines table" in p for p in _floors(spec, cut, lie, log_machines=_log_counts(cut))), idx
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    tr.meta = dict(tr.meta or {}, enemies=True)
    _follow_builds(tr)
    n = len(_snaps(tr))
    total = float(sum(tr.start["machines"].values()))
    kind = next(k.name for k in spec.kinds if T.kind_fluids(spec)[k.index] and tr.start["machines"].get(k.name, 0) > 0)
    for st in tr.steps[2:]:
        st["action"], st["valid"] = f"remove({kind})", False  # INVALID removes: the game did not run them, they explain no machine
    t4 = float(tr.steps[4]["after"]["t"])
    for s in _snaps(tr):
        if float(s["t"]) >= t4:
            s["machines"][kind] = float(s["machines"][kind]) - 3.0
    nb = lambda i: sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= float(_snaps(tr)[i]["t"]) + 1e-6)
    short = _log_counts(tr, {i: total + nb(i) - (3 if float(_snaps(tr)[i]["t"]) >= t4 else 0) for i in range(1, n)})
    lie, _gap = _gap_lie(spec, tr)
    assert [p for p in _floors(spec, tr, lie, log_machines=short) if "lost machines" in p], "three machines left the game, the three removes were not valid: a loss no decision explains"


def test_13_a5_the_format_9_log_goes_through_the_format_gate_of_audit_modlog(logi):
    """13-A5, V3: the format-9 test called ``modlog_jobs_problems`` and never the format gate of ``audit_modlog``: a gate that refused format 9 (or accepted any) went unnoticed."""
    spec, tr = logi
    plain = _full_jobs(spec)
    v3, log9 = _log8(spec, tr, plain, v=9)
    assert not [p for p in T.audit_modlog(spec, v3, log9, plain) if "format" in p], "format 9 is known"
    _, log11 = _log8(spec, tr, plain, v=11)
    assert any("format" in p and "11" in p for p in T.audit_modlog(spec, v3, log11, plain)), "format 11 is not"


def test_8a5_the_items_that_left_with_a_machine_are_added_to_the_output_slots_up_to_the_stack(dflt):
    """Opus review, finding 3: ore inside a drill that biters destroy is neither held nor removed.  The mod's ``lost_items`` (evidence 7) is added to the held items; the cap is one stack per machine of a
    kind that makes the item that left, from the trace alone."""
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    item = next(it for it in spec.items if not spec.gd.items[it].is_fluid and (spec.kind_out[:, spec.item_index[it]] > 0).any() and it in ("iron-plate", "copper-plate", "iron-gear-wheel"))
    ii = spec.item_index[item]
    makers = [k.name for k in spec.kinds if float(spec.kind_out[k.index, ii]) > 0]
    # the first machine counts of the makers are 0 in the fixture: stand them at 5 from the start, and have all 5 leave
    tr2 = _v3(tr, lua_version=7, direct={}, unmeasured=[])
    stack = float(spec.gd.items[item].stack_size)
    for s in _snaps(tr2):
        s["machines"] = {**s.get("machines", {}), **{k: (5.0 if s is tr2.start else 0.0) for k in makers}}
        s["losses"] = 0.0 if s is tr2.start else 5.0
    honest = _honest(tr2, spec)
    last = _snaps(tr2)[-1]
    # (every report: the daemon removed nothing of what the 5 machines made)
    lie = copy.deepcopy(honest)
    gap = 0.9 * min(float(last["produced"].get(item, 0.0)), stack * 5 * len(makers))
    for r in lie:
        d = r["path"][item]
        d["daemon_removed"] = max(0.0, d["produced"] - gap)
    assert gap > 100
    bad = [p for p in _floors(spec, tr2, lie) if item in p and "daemon removed only" in p]
    for s in _snaps(tr2):
        s["evidence"]["lost_items"] = {item: gap}
    ok = [p for p in _floors(spec, tr2, lie) if item in p and "daemon removed only" in p]
    assert bad and not ok, (bad, ok)
    for s in _snaps(tr2):
        s["evidence"]["lost_items"] = {item: gap * 100}  # more than the machines that left can hold: one of each maker left, not five
        if s is not tr2.start:
            s["machines"] = {**s["machines"], **{k: 4.0 for k in makers}}
    huge = [p for p in _floors(spec, tr2, lie) if item in p and "daemon removed only" in p]
    assert huge, "capped at one stack per machine that left: a claim of a hundred times the gap does not hide it"


def test_8a5_lost_items_never_fall_and_must_agree_with_the_mods_log(dflt):
    """Confirmation review, mutants K8 and K9.  K8: ``lost_items`` is cumulative like ``lost_fluid``: a fall between snapshots is refused (a forger who adds slack at the last snapshot only, or lowers it after,
    is not told apart from a restart).  K9: the table is part of what the snapshot's evidence is compared with in the log: a snapshot that claims items the log does not (or the reverse) is refused."""
    spec, tr = _lost_trace(dflt, gone=1, items={"iron-plate": 50.0})
    assert not any("lost_items" in p for p in _audit(spec, tr, _honest(tr, spec)))
    fall = copy.deepcopy(tr)
    for s in _snaps(fall)[:-2]:
        s["evidence"]["lost_items"] = {"iron-plate": 80.0}
    assert any("lost_items falls" in p for p in T.audit_counters(spec, fall, _honest(fall, spec), direct_trusted=True)), "K8: a fall of lost_items between snapshots is refused"
    from test_audit_m3 import _chain, _modlog_records
    log = _chain(_modlog_records(spec, tr))
    assert not T.audit_modlog(spec, tr, log, None, True), T.audit_modlog(spec, tr, log, None, True)
    for edit in ({"iron-plate": 5000.0}, {}):
        forged = copy.deepcopy(tr)
        for s in _snaps(forged)[1:]:
            s["evidence"]["lost_items"] = dict(edit)
        probs = T.audit_modlog(spec, forged, log, None, True)
        assert probs, f"K9: lost_items {edit} in the snapshots against the log's is refused"

def test_8a5_no_rule_caps_inserted_items_against_consumed_so_lost_inputs_need_no_evidence(dflt):
    """Confirmation review, item 4.  Ingredients and fuel inside a machine that biters destroy leave ``daemon_inserted`` above ``consumed``.  No rule bounds an insert by the consumption plus what the machines
    hold (docs/LOGI_EVAL.md 5.1: depot chests are filled ahead of use, so such a bound is impossible), so a game with a loaded furnace or assembler lost is not refused for it; the fluid inputs are in the
    fluid balance, which the lost_fluid of the machine's boxes (inputs included) covers.  The test puts 5 000 plates more into the ingredients than the machines consumed, machines gone."""
    spec, tr = _lost_trace(dflt, gone=2)
    honest = _honest(tr, spec)
    extra = copy.deepcopy(honest)
    for r in extra:
        r["path"]["iron-plate"]["daemon_inserted"] += 5000.0
        r["moved"]["ingredients"]["inserted"]["iron-plate"] = r["moved"]["ingredients"]["inserted"].get("iron-plate", 0.0) + 5000.0
    probs = _floors(spec, tr, extra)
    assert not [p for p in probs if "iron-plate" in p and ("put in" in p or "inserted" in p)], probs

def test_10_the_first_fall_of_the_logged_machine_count(dflt):
    """Tenth review, the low item: the three details of ``first_machine_fall`` each die: the FIRST fall counts (a later one does not move it), a fall is below the count before it (a rise is not one, a count that stays is not one), and a snapshot the log has no line for is skipped; a log without machine counts is no witness (0.0), no log at all no fall (inf)."""
    spec, tr = dflt
    snaps = [{"t": float(t), "evidence": {"t": float(t)}} for t in (0, 10, 20, 30, 40, 50)]
    at = lambda counts: {float(t): c for t, c in zip((0, 10, 20, 30, 40, 50), counts)}  # noqa: E731
    f = T.first_machine_fall
    assert f(snaps, at([10, 10, 10, 10, 10, 10])) == float("inf"), "no fall"
    assert f(snaps, at([10, 12, 12, 12, 12, 12])) == float("inf"), "a rise is no fall"
    assert f(snaps, at([10, 10, 12, 11, 10, 9])) == 30.0, "the FIRST fall, not the last"
    assert f(snaps, at([10, 12, 10, 12, 12, 12])) == 20.0, "a fall below the highest count so far"
    assert f(snaps, at([10, 12, 12, 12, 12, 11])) == 50.0
    assert f(snaps, {t: c for t, c in at([10, 10, 9, 9, 9, 9]).items() if t != 10.0}) == 20.0, "a snapshot with no line in the log is skipped, not read as zero"
    assert f(snaps, {}) == 0.0 and f(snaps, None) == float("inf")
    shuffled = list(reversed(snaps))
    assert f(shuffled, at([10, 10, 9, 9, 9, 9])) == 20.0, "in time order, whatever the order of the list"


def test_10_the_end_line_is_demanded_on_the_path_the_audit_script_takes(dflt):
    """Tenth review, the low item: ``audit_counters`` (what ``scripts/audit_trace.py`` calls) reads the log as a FINISHED game's: a log of format 6 or later without its ``end`` line is refused there (it is a prefix
    of a longer log, or its last lines were dropped); with the line it is not.  (The line itself can be forged with one SHA-256, the chain has no secret: 7-A5 closes a careless cut only, docs/LOGI_EVAL.md 5.12.)"""
    spec, tr = dflt
    v3 = _v3(tr, lua_version=7, direct={}, unmeasured=[])
    recs = _modlog_records(spec, v3)
    assert recs[-1]["k"] == "end"
    ok = audit_counters(spec, v3, _honest(v3, spec), modlog=_chain(recs))
    assert not any("end line" in p for p in ok), ok
    cut = audit_counters(spec, v3, _honest(v3, spec), modlog=_chain(recs[:-1]))
    assert any("no end line" in p for p in cut), cut


def test_10_lost_blind_is_counted_per_kind_up_to_the_machines_that_left_and_only_for_kinds_that_can_hold_the_fluid(dflt):
    """Tenth review, the low item and 10-A3: ``lost_blind`` (machines whose fluid could not be read, per kind) allows the boxes of THAT many machines of the kind, at most the machines that left, and only for a fluid
    the kind''s boxes can hold.  Dropped: refused.  Counted as the machines that left (the number ignored): refused.  Claimed for a kind that holds no water: refused."""
    kn = "chemical-plant:sulfuric-acid"  # its boxes hold water and sulfuric acid
    other = "oil-refinery:basic-oil-processing"  # crude oil and petroleum gas: no water
    spec, tr0 = _lost_trace(dflt, gone=2)
    k = spec.kind_index[kn]
    vol = sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(spec.kinds[k].machine, ()))
    assert "water" in T.kind_fluids(spec)[k] and "water" not in T.kind_fluids(spec)[spec.kind_index[other]] and "crude-oil" in T.kind_fluids(spec)[spec.kind_index[other]]
    assert vol > 0

    def refused(blind, gap):
        spec_, tr = _lost_trace(dflt, blind=blind, gone=2)
        lie = _honest(tr, spec_)
        for r in lie:
            r["path"]["water"]["consumed"] += gap
        return bool(_balance(_floors(spec_, tr, lie)))
    assert refused({}, 0.5 * vol), "blind dropped: refused"
    assert not refused({kn: 1}, 0.5 * vol), "one machine unreadable: its boxes explain half of them"
    assert refused({kn: 1}, 1.5 * vol), "ONE machine unreadable: not two machines of boxes (the count is used)"
    assert not refused({kn: 100}, 1.5 * vol), "a count above the machines that left is cut to the two that left, whose boxes explain 1.5"
    assert refused({kn: 100}, 2.5 * vol), "a count above the machines that left is cut to the two that left: 2.5 boxes are more than they held"
    assert refused({other: 2}, 0.5 * vol), "a kind that holds no water does not explain water that left"
    # the same per fluid: the battery plant (5 of them stood at the start and left) holds sulfuric acid and no water; only the kinds that hold water add their boxes to the cap of water
    bat = "chemical-plant:battery"
    kb = spec.kind_index[bat]
    assert "water" not in T.kind_fluids(spec)[kb]
    volb = sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(spec.kinds[kb].machine, ()))

    def refused_bat(lost, blind, gap):
        spec_, tr = _lost_trace(dflt, lost=lost, blind=blind, gone=2)
        for s in _snaps(tr):
            s["machines"] = {**s["machines"], bat: 5.0 if s is tr.start else 0.0}
        lie = _honest(tr, spec_)
        for r in lie:
            r["path"]["water"]["consumed"] += gap
        return bool(_balance(_floors(spec_, tr, lie)))
    water_cap = sum(2.0 * sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(kd.machine, ())) for kd in spec.kinds if "water" in T.kind_fluids(spec)[kd.index] and tr0.start["machines"].get(kd.name, 0.0) > 0)
    assert not refused_bat({"water": 1e12}, {}, water_cap - 1.0), "the claim is allowed up to the boxes of the water kinds that left"
    assert refused_bat({"water": 1e12}, {}, water_cap + 0.5 * volb), "the cap of water is per fluid: the battery plants that left cannot have held water, their boxes are not added"
    assert refused_bat({}, {bat: 5}, 0.5 * volb), "a blind battery plant (no water in its boxes) does not explain water"
    assert not refused_bat({}, {kn: 2}, 0.5 * vol)

def test_10_the_version_gates_of_the_lost_tables(dflt):
    """Tenth review, the low item: ``lost_items`` is read from lua_version 7 only, ``lost_fluid`` and ``lost_blind`` from 6: a table that an older mod never wrote is no allowance."""
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    item = next(it for it in spec.items if not spec.gd.items[it].is_fluid and (spec.kind_out[:, spec.item_index[it]] > 0).any() and it in ("iron-plate", "copper-plate", "iron-gear-wheel"))
    makers = [kd.name for kd in spec.kinds if float(spec.kind_out[kd.index, spec.item_index[item]]) > 0]
    stack = float(spec.gd.items[item].stack_size)

    def refused(lua):
        tr2 = _v3(tr, lua_version=max(lua, 6), direct={}, unmeasured=[])
        for s in _snaps(tr2):
            s["machines"] = {**s.get("machines", {}), **{kn: (5.0 if s is tr2.start else 0.0) for kn in makers}}
            s["losses"] = 0.0 if s is tr2.start else 5.0
            s["evidence"]["lua_version"] = lua
            s["evidence"]["lost_items"] = {item: 0.9 * min(float(_snaps(tr2)[-1]["produced"].get(item, 0.0)), stack * 5 * len(makers))}
        honest = _honest(tr2, spec)
        lie = copy.deepcopy(honest)
        gap = 0.9 * min(float(_snaps(tr2)[-1]["produced"].get(item, 0.0)), stack * 5 * len(makers))
        for r in lie:
            r["path"][item]["daemon_removed"] = max(0.0, r["path"][item]["produced"] - gap)
        return any(item in p and "daemon removed only" in p for p in _floors(spec, tr2, lie))
    assert refused(6), "lost_items of evidence 6 is no allowance"
    assert not refused(7), "lost_items of evidence 7 is"

def test_8a1_the_lost_fluid_tables_are_validated(dflt):
    spec, tr = _lost_trace(dflt, lost={"water": 1.0})
    check_trace_numbers(tr)
    for bad in (-1.0, float("nan"), True):
        forged = copy.deepcopy(tr)
        _snaps(forged)[2]["evidence"]["lost_fluid"] = {"water": bad}
        with pytest.raises(ValueError, match="lost_fluid"):
            check_trace_numbers(forged)
    forged = copy.deepcopy(tr)
    _snaps(forged)[2]["evidence"].pop("lost_blind")
    with pytest.raises(ValueError, match="lost_blind"):
        check_trace_numbers(forged)

# ------------------------------------------------------------------------------------------------ seventh review 7-A4 / 7-A5 and eighth review 8-A2 (log format 6)
def _tail_logged(spec, tr):
    from test_audit_m3 import _chain, _modlog_records
    v3 = _v3(tr, lua_version=6)
    return v3, _modlog_records(spec, v3)


def test_7a5_a_log_of_format_6_must_end_with_its_end_line_and_a_prefix_is_refused(dflt):
    spec, tr = dflt
    v3, recs = _tail_logged(spec, tr)
    assert recs[-1]["k"] == "end" and recs[-1]["n"] == len(recs) - 1
    assert T.audit_modlog(spec, v3, _chain(recs), None, True) == []
    no_end = recs[:-1]
    assert any("no end line" in p for p in T.audit_modlog(spec, v3, _chain(no_end), None, True))
    assert not any("end line" in p for p in T.audit_modlog(spec, v3, _chain(no_end), None, False)), "a game in progress has none yet"
    wrong = recs[:-1] + [{**recs[-1], "n": recs[-1]["n"] - 1}]
    assert any("end line" in p for p in T.audit_modlog(spec, v3, _chain(wrong), None, False))
    twice = recs + [recs[-1]]
    assert any("end line" in p for p in T.audit_modlog(spec, v3, _chain(twice), None, False))
    old = [{**recs[0], "v": 5}] + [r for r in recs[1:] if r["k"] != "end"]
    assert not any("end line" in p for p in T.audit_modlog(spec, v3, _chain(old), None, True)), "a log of format 5 has no end line and keeps its exit code"


def test_7a4_the_executor_is_part_of_the_hash_and_a_job_type_other_than_build_is_refused(logi):
    import hashlib
    spec, tr = logi
    jobs = [dict(j, executor="e3", job_type="build", flow=None, job_eta=None, ideal=None) for j in _cells_of(tr, spec)]

    def log_for(js, ver=6):
        v3 = _v3(_as(tr, "real"), lua_version=6)
        recs = [r for r in _modlog_records(spec, v3) if r["k"] != "end"]
        recs[0]["v"] = ver
        for j in js:
            recs.append({"k": "job_start", "job": j["job"], "kind": j["kind"], "t": j["t_start"], "tick": int(j["t_start"] * 60)})
            recs.append({"k": "job", "job": j["job"], "kind": j["kind"], "status": j["status"], "t_start": j["t_start"], "t_end": j["t_end"], "t": j["t_end"], "tick": int(j["t_end"] * 60),
                         "rh": hashlib.sha256(T.job_canon(j, executor=ver >= 6).encode()).hexdigest()})
            recs.append({"k": "job_skill", "job": j["job"], "skill_hash": j["skill_hash"], "window": j["window"], "level": j["level"], "t": j["t_end"], "tick": 0})
        recs.append({"k": "end", "n": len(recs), "tick": 0})
        return v3, _chain(recs)
    v3, log = log_for(jobs)
    assert T.audit_modlog(spec, v3, log, jobs, True) == []
    edited = [dict(jobs[0], executor="e1")] + jobs[1:]  # the executor of a record edited after the game
    assert any("hash" in p for p in T.audit_modlog(spec, v3, log, edited, True))
    other = [dict(jobs[0], job_type="rebuild")] + jobs[1:]
    v3b, log_b = log_for(other)
    assert any("job_type" in p for p in T.audit_modlog(spec, v3b, log_b, other, True))


def test_8a2_a_log_consistent_trace_with_an_unmeasured_fluid_is_not_called_log_inconsistent(dflt):
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    v6 = _v3(_with_pair(tr, spec), lua_version=6, direct={}, unmeasured=["water"])
    note = T.fluid_hiding_note(spec, v6, True)
    assert note is not None and "NOT log-consistent" not in note and "unmeasured" in note, note
    v5 = _v3(_with_pair(tr, spec), lua_version=5, direct={}, unmeasured=[])
    note5 = T.fluid_hiding_note(spec, v5, False)
    assert note5 is not None and "log" in note5 and "NOT log-consistent" not in note5


def test_16_play_py_says_in_the_header_that_the_log_was_off_and_only_then(tmp_path, monkeypatch):
    """Mutant L16 of the review: ``--no-record-log`` writes ``record_log: false`` in the header, a default game writes no such key (its bytes do not change)."""
    import json
    import runpy

    root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(tmp_path)

    def play(*extra):
        monkeypatch.setattr(sys, "argv", ["play.py", "--backend", "sim", "--policy", "scripted", "--max-steps", "6", "--seed", "1", "--quiet", "--name", "t" + str(len(extra)), *extra])
        with pytest.raises(SystemExit) as e:
            runpy.run_path(str(root / "scripts" / "play.py"), run_name="__main__")
        assert e.value.code in (0, None)
        out = tmp_path / "runs" / "play" / ("t" + str(len(extra)) + ".jsonl")
        return json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    off = play("--no-record-log")
    on = play()
    meta = lambda h: h.get("meta", h)
    assert meta(off).get("record_log") is False
    assert "record_log" not in meta(on)


def test_8a4_the_job_log_goes_to_evidence_log_consistent_in_the_audit_and_in_logi_eval(logi):
    """Mutant L15 of the review: ``evidence_log_consistent`` and ``logi_eval`` give the job log to ``audit_modlog`` as ``audit_counters`` does, so the three say the same."""
    import importlib.util
    spec, tr = logi
    jobs = _cells_of(tr, spec)
    v3, log = _with_job_lines(spec, tr, jobs)
    extra = jobs + [{**jobs[0], "job": 999}]  # a job the mod never logged
    assert T.evidence_log_consistent(spec, v3, log, jobs) and T.evidence_log_consistent(spec, v3, log)
    assert not T.evidence_log_consistent(spec, v3, log, extra)
    root = Path(__file__).resolve().parent.parent
    sp = importlib.util.spec_from_file_location("logi_eval_a8", root / "scripts" / "logi_eval.py")
    le = importlib.util.module_from_spec(sp)
    sys.modules["logi_eval_a8"] = le
    sp.loader.exec_module(le)
    src = (root / "scripts" / "logi_eval.py").read_text(encoding="utf-8")
    assert src.count("evidence_log_consistent(spec, tr, modlog, jobs)") == 2, "both calls in logi_eval pass the job log"

def test_8d_move_aside_leaves_the_suffixes_it_is_told_to_skip(tmp_path):
    """Review of the eighth slice, item 5: play.py started by logi_eval must not move aside the ``.log`` that logi_eval holds open (a rename of an open file fails on Windows)."""
    for suf in ("", ".counters.jsonl", ".log"):
        (tmp_path / f"x.jsonl{suf}" if suf == "" else tmp_path / ("x" + suf)).write_text("old")
    moved = T.move_aside(tmp_path / "x.jsonl", skip=(".log",))
    assert any(q.name == "x.counters.jsonl" for q in moved) and not any(q.name == "x.log" for q in moved)
    assert (tmp_path / "x.log").exists()
    src = (Path(__file__).resolve().parent.parent / "scripts" / "play.py").read_text(encoding="utf-8")
    assert "FRL_LOG_HELD" in src and "FRL_LOG_HELD" in (Path(__file__).resolve().parent.parent / "scripts" / "logi_eval.py").read_text(encoding="utf-8")


def _logged_with_counts(spec, tr, lua=5, fix=None):
    """The log of ``tr`` as the mod writes it from format 5: every evidence line carries the registry's ``machines`` (and, from evidence 8, the machines per kind in ``kinds``)."""
    from test_audit_m3 import _chain, _modlog_records
    recs = _modlog_records(spec, tr)
    snaps = _snaps(tr)
    it = iter(snaps)
    for r in recs:
        if r.get("k") == "evidence":
            s = next(it)
            r["machines"] = float(sum(s["machines"].values()))
            if lua >= 8:
                r["kinds"] = {k: float(v) for k, v in s["machines"].items()}
            if fix:
                fix(r, s)
    return _chain(recs)


def test_11_1_the_machines_per_kind_of_a_snapshot_add_up_to_the_count_the_mod_logged(dflt):
    """Eleventh review, item 1: the per-kind machine counts of a snapshot are the trace's own; ``kinds_left`` reads them to size what left the game.  Their sum is a line of the hash-chained log (``machines``): a snapshot whose
    kinds are zeroed or moved so that they add up to something else is a finding."""
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    log = _logged_with_counts(spec, tr, 5)
    assert T.audit_modlog(spec, tr, log) == []
    forged = copy.deepcopy(tr)
    for s in _snaps(forged)[1:]:
        s["machines"] = {k: 0.0 for k in s["machines"]}  # the forger's trick: every kind gone, so that every box "left"
    assert any("add up to" in p for p in T.audit_modlog(spec, forged, log)), "zeroed kinds do not add up to the logged count"
    moved = copy.deepcopy(tr)
    for s in _snaps(moved)[1:]:  # a sum-preserving shuffle is not seen by the sum check: for evidence older than 8 it can move what left to the kinds with the largest boxes, up to what the logged sum allows (LOGI_EVAL 5.15); from evidence 8 the kinds are logged
        ks = list(s["machines"])
        s["machines"][ks[0]], s["machines"][ks[1]] = s["machines"][ks[1]], s["machines"][ks[0]]
    assert T.audit_modlog(spec, moved, log) == []


def test_11_2_kind_fluids_includes_the_filters_of_the_boxes(dflt):
    """Mutant N4 of the eleventh review: ``kind_fluids`` without the box filters left a boiler without water and an engine without steam (neither is in the recipe tables)."""
    spec, _ = dflt
    kf = T.kind_fluids(spec)
    by = {}
    for k, kd in enumerate(spec.kinds):
        by.setdefault(kd.machine, set()).update(kf[k])
    assert {"water", "steam"} <= by.get("boiler", {"water", "steam"}) and by.get("steam-engine", {"steam"}) == {"steam"} and by.get("offshore-pump", {"water"}) == {"water"}
    assert any("water" in v for v in kf.values())


def test_11_1_evidence_8_witnesses_the_machines_per_kind(dflt):
    """From evidence 8 the log holds the machines per kind: a snapshot whose kinds differ from them (even with the same sum) is a finding, and a log line without ``kinds`` is too."""
    spec, tr = _lost_trace(dflt, lua=8, gone=0)
    log = _logged_with_counts(spec, tr, 8)
    assert T.audit_modlog(spec, tr, log) == []
    moved = copy.deepcopy(tr)
    for s in _snaps(moved)[1:]:
        ks = [k for k in s["machines"] if s["machines"][k] > 0]
        s["machines"][ks[0]] -= 1.0
        s["machines"][ks[1]] += 1.0
    assert any("per kind are not what the mod logged" in p for p in T.audit_modlog(spec, moved, log)), "the sum is the same, the kinds are not"
    bare = _logged_with_counts(spec, tr, 8, fix=lambda r, s: r.pop("kinds"))
    assert any("per kind are not what the mod logged" in p for p in T.audit_modlog(spec, tr, bare))


def test_11_1_a_small_sum_difference_and_a_format_9_label_on_evidence_8_are_refused(dflt):
    """Mutants S2 (a sum tolerance of 10) and S6 (evidence 8 under a log labelled format 9) of the confirmation review."""
    from test_audit_m3 import _modlog_records
    spec, tr = _lost_trace(dflt, lua=5, gone=0)
    log = _logged_with_counts(spec, tr, 5)
    off = copy.deepcopy(tr)
    for s in _snaps(off)[1:]:
        k = next(k for k, v in s["machines"].items() if v > 0)
        s["machines"][k] += 3.0  # three machines more than the log says: far inside a tolerance of 10, outside the count
    assert any("add up to" in p for p in T.audit_modlog(spec, off, log))
    spec, tr8 = _lost_trace(dflt, lua=8, gone=0)
    recs = _modlog_records(spec, tr8)
    assert T.modlog_format_problems(recs) == []
    recs[0]["v"] = 9
    assert any("relabelled" in p for p in T.modlog_format_problems(recs))


def test_11_a1_a_flamethrower_turret_holds_the_spec_s_turret_fluids():
    """Eleventh review, 11-A1: the daemon fills a flamethrower turret (a box of 100, no filter, no recipe) with light, heavy or crude oil; ``kind_fluids`` gave it none, so the cap of the oil that left with
    two turrets was 0 and an honest defence game was refused.  The fluids come from the spec's turret fluids; a gun turret (no fluid box) holds none."""
    from factorio_rl.spec import MacroSpec as _MS
    spec = _MS(defence=True)
    kf = T.kind_fluids(spec)
    by = {kd.machine: kf[k] for k, kd in enumerate(spec.kinds)}
    assert by["flamethrower-turret"] == {"light-oil", "heavy-oil", "crude-oil"}, by["flamethrower-turret"]
    assert by["gun-turret"] == set()


@pytest.fixture(scope="module")
def ddef():
    import tempfile
    from factorio_rl.spec import MacroSpec as _MS
    from test_audit_a4 import _short_trace
    spec = _MS(defence=True)
    tr, _ = _short_trace(Path(tempfile.mkdtemp()), spec, hours=0.6)
    return spec, tr


def _turret_game(ddef, standing, lost_oil, lua=7):
    """A defence trace with 4 flamethrower turrets at the start, ``standing`` of them after it; the daemon put 100 light oil into each (counters: daemon_inserted 400) and the mod noted ``lost_oil`` as gone with the turrets that left."""
    spec, tr = ddef
    _, tr = _lost_trace((spec, tr), lua=lua, lost={"light-oil": lost_oil} if lost_oil else None, gone=0)
    name = next(k.name for k in spec.kinds if k.machine == "flamethrower-turret")
    for s in _snaps(tr):
        s["machines"] = dict(s["machines"])
        s["machines"][name] = 4.0 if s is tr.start else float(standing)
        if s is not tr.start:
            s["evidence"]["held_fluid"] = dict(s["evidence"].get("held_fluid") or {}, **{"light-oil": 100.0 * standing})
    counters = _honest(tr, spec)
    for r in counters:
        r["path"]["light-oil"] = dict(r["path"]["water"], produced=0.0, consumed=0.0, daemon_removed=0.0, daemon_inserted=400.0)
    return spec, tr, counters


def _oil(probs):
    return [p for p in probs if "fluid boxes hold" in p and "light-oil" in p]


def test_11_a1_two_or_three_lost_flamethrower_turrets_with_their_oil_are_accepted(ddef):
    """11-A1, the reviewer's case: 4 turrets, 100 light oil in each, 2 or 3 lost and no other holder of the oil: accepted (the cap was 0)."""
    for standing in (2, 1):
        spec, tr, c = _turret_game(ddef, standing, 100.0 * (4 - standing))
        assert _oil(_floors(spec, tr, c, log_machines=_log_counts(tr, {i: 10.0 for i in range(1, len(_snaps(tr)))}))) == [], standing


def test_11_a6_a_full_drill_holds_one_item_outside_the_counted_slots(dflt):
    """Issue 54 / 11-A6: 300 drills, every chest full (the mod's 50 items), the game's statistic 300 above the chests: the removal floor must allow one item per standing drill (``drill_pending``); a gap of
    a thousand is still refused (the allowance is a constant, one item per drill, not a share)."""
    from test_audit_a4 import _with_pair
    spec, tr = dflt
    tr = _with_pair(tr, spec)
    item = "iron-ore"
    ii = spec.item_index[item]
    maker = next(k.name for k in spec.kinds if k.role == "miner" and float(spec.kind_out[k.index, ii]) > 0)
    n, per = 300, float(spec.gd.items[item].stack_size)
    held = n * per

    def game(produced):
        tr2 = _v3(tr, lua_version=7, direct={}, unmeasured=[])
        for s in _snaps(tr2):
            s["machines"] = {**s.get("machines", {}), maker: float(n)}
            s["losses"] = 0.0
            s["evidence"]["held"] = {item: held}
            if s is not tr2.start:
                s["produced"] = {**s["produced"], item: produced}
        lie = _honest(tr2, spec)
        for r in lie:
            d = r["path"][item]
            d["produced"], d["daemon_removed"] = produced, 50.0
        return [p for p in _floors(spec, tr2, lie) if item in p and "daemon removed only" in p]
    assert game(held + n) == [], "one item per drill: the statistic is 300 above the chests, the daemon took out 50"
    assert game(held + 1000 + n), "a gap of a thousand beyond one item per drill is refused"


def test_11_a7_the_sum_rule_holds_in_every_snapshot_and_the_kinds_are_compared_both_ways(dflt):
    """Eleventh review, 11-A7: weakened checks that no test noticed: the sum rule applied to the first snapshots only, and the per-kind comparison in one direction only."""
    spec, tr = _lost_trace(dflt, lua=8, gone=0)
    log = _logged_with_counts(spec, tr, 8)
    assert T.audit_modlog(spec, tr, log) == []
    late = copy.deepcopy(tr)
    last = _snaps(late)[-1]
    k = next(k for k, v in last["machines"].items() if v > 0)
    last["machines"][k] += 7.0  # only the LAST snapshot's counts are altered
    probs = T.audit_modlog(spec, late, log)
    assert any("add up to" in p and f"snapshot {len(_snaps(late)) - 1} " in p for p in probs), probs
    gone = copy.deepcopy(tr)
    for s in _snaps(gone)[1:]:
        del s["machines"][next(k for k, v in s["machines"].items() if v > 0)]  # a kind the log counts is missing from the snapshot: only the reverse direction sees it
    assert any("per kind are not what the mod logged" in p for p in T.audit_modlog(spec, gone, log))
    extra = copy.deepcopy(tr)
    for s in _snaps(extra)[1:]:
        s["machines"] = {**s["machines"], "a-kind-the-log-never-counted": 1.0}
    assert any("per kind are not what the mod logged" in p for p in T.audit_modlog(spec, extra, log))


def test_11_a7_evidence_6_is_measured_and_not_old(dflt):
    """11-A7: a mutant that treated evidence 6 as older than the fluid measurement passed every test.  With ``lost_fluid`` in the evidence the claim holds without a fall in the log (the mod measured it);
    the same game as evidence 5 is refused (nothing says how much left)."""
    spec, tr = _lost_trace(dflt, lua=6, gone=0)
    lie, gap = _gap_lie(spec, tr)
    per = _water_boxes(spec, tr)
    gone = int(gap / per) + 2
    spec, tr6 = _lost_trace(dflt, lost={"water": gap + 1.0}, gone=gone, lua=6)
    flat = _log_counts(tr6)
    assert _balance(_floors(spec, tr6, lie, log_machines=flat)) == [], "measured (evidence 6): no fall in the log is needed"
    spec, tr5 = _lost_trace(dflt, gone=gone, lua=5)
    assert _balance(_floors(spec, tr5, lie, log_machines=flat)), "evidence 5 without a fall in the log: nothing is allowed"


def test_11_a7_format_9_logs_are_read_and_the_builder_fields_are_closed_both_ways(logi):
    """11-A7: no test had a format-9 log; a builder field added to a record that the log does not hold was never tried; the builder numbers are held to the tolerance of the logged value (11-A4: a number or an
    infinity that is not the logged one is refused, the tolerance scales by the logged number)."""
    spec, tr = logi
    plain = _full_jobs(spec)
    _, log = _log8(spec, tr, plain, v=9)
    recs = T.parse_modlog(log)[0]
    assert recs[0]["v"] == 9 and T.modlog_jobs_problems(recs, plain, spec) == []
    jobs = [_builder_fields(j) for j in plain]
    _, log2 = _log8(spec, tr, jobs, v=9)
    recs2 = T.parse_modlog(log2)[0]
    text = next(r["rc"] for r in recs2 if r.get("k") == "job" and r["job"] == jobs[0]["job"])
    plain_text = next(r["rc"] for r in recs if r.get("k") == "job" and r["job"] == plain[0]["job"])
    assert T.job_text_problem(plain[0], plain_text, ext=True) is None
    assert T.job_text_problem({**plain[0], "side_steps": 1}, plain_text, ext=True), "a builder field the log does not hold: refused"
    for what, v in (("-Infinity", float("-inf")), ("Infinity", float("inf")), ("NaN", float("nan"))):
        assert T.job_text_problem({**jobs[0], "builder_ticks": v}, text, ext=True), what
        assert T.job_text_problem({**jobs[0], "actual": {**jobs[0]["actual"], "walk": v}}, text, ext=True), what
    assert T.job_text_problem({**jobs[0], "builder_ticks": 1700 * (1 + 1e-7)}, text, ext=True), "1e-7 of the logged number is not noise"
    assert T.job_text_problem({**jobs[0], "builder_ticks": 1700 * (1 + 1e-13)}, text, ext=True) is None
    assert not T._deep_close(float("-inf"), 5.0) and not T._deep_close(5.0, float("inf")) and T._deep_close(5.0, 5.0)


def test_11_a2_a_version_3_snapshot_without_a_machines_table_is_a_finding(dflt):
    """Eleventh review, 11-A2: a snapshot without ``machines`` was not checked by the sum rule and switched off (``have_machines``) the fluid balance, the removal floor and the slot rule of the whole game
    (90 % of every fluid's removal hidden, exit 0).  The recorder writes the table in every snapshot: a version 3 trace without it in one is a finding."""
    spec, tr = _lost_trace(dflt, lua=7, gone=0)
    lie, gap = _gap_lie(spec, tr)
    assert _balance(_floors(spec, tr, lie, log_machines=_log_counts(tr))), "the gap is refused with the tables in place"
    cut = copy.deepcopy(tr)
    del _snaps(cut)[2]["machines"]
    probs = _floors(spec, cut, lie, log_machines=_log_counts(cut))
    assert any("no machines table" in p for p in probs), probs


def test_11_a3_evidence_older_than_6_in_a_game_that_lost_machines_is_refused_unless_asked(dflt):
    """Eleventh review, 11-A3 (the maintainers' decision): evidence 5 does not measure what left with machines that were lost; the allowance grows with the game.  A game whose log counts fewer machines than
    its decisions leave is refused; with ``allow_old_losses`` it is audited as before and the allowance per fluid is in ``notes``; a game without losses, one whose machines left by REMOVE decisions and
    one of evidence 6 or later keep their verdict."""
    spec, tr = _lost_trace(dflt, lua=5, gone=3)
    tr.meta = dict(tr.meta or {}, enemies=True)
    n = len(_snaps(tr))
    total = float(sum(tr.start["machines"].values()))

    def nb(i):
        ht = float(_snaps(tr)[i]["t"]) + 1e-6
        return sum(1 for st in tr.steps if st.get("valid", True) and str(st["action"]).startswith("build(") and float(st["after"]["t"]) <= ht)
    nk = sum(1 for v in tr.start["machines"].values() if v > 0)
    fall = _log_counts(tr, {i: (total if i == 1 else total + nb(i)) - 3 * nk for i in range(1, n)})
    lie, gap = _gap_lie(spec, tr)
    probs = _floors(spec, tr, lie, log_machines=fall)
    assert any("lost machines" in p and "lua_version 5" in p for p in probs), probs
    notes: list = []
    probs = _floors(spec, tr, lie, log_machines=fall, allow_old_losses=True, notes=notes)
    assert not any("lost machines" in p for p in probs) and notes and "OLD EVIDENCE WITH LOSSES" in notes[0] and "water" in notes[0], (probs, notes)
    assert not any("lost machines" in p for p in _floors(spec, tr, lie, log_machines=_log_counts(tr, {i: total + nb(i) for i in range(1, n)}))), "no fall in the log: no loss, the verdict is as before"
    tr.meta = dict(tr.meta, enemies=False)
    assert not any("lost machines" in p for p in _floors(spec, tr, lie, log_machines=fall)), "a game without enemies (its machines left by failed jobs) keeps its verdict"
    spec, tr6 = _lost_trace(dflt, lua=6, gone=3)
    tr6.meta = dict(tr6.meta or {}, enemies=True)
    assert not any("lost machines" in p for p in _floors(spec, tr6, lie, log_machines=fall)), "evidence 6 measures what left"
