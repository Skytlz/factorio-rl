"""Trace recording / persistence / comparison, on the fake backend."""
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.spec import MacroCodec, MacroSpec
from factorio_rl.trace import Trace, compare, record_episode

from test_macro_vec import FakeBackend


def test_record_save_load_compare(tmp_path):
    codec = MacroCodec(MacroSpec())
    spec = codec.spec

    def policy(raw, mask, obs):
        a = torch.full((raw.batch,), spec.A_WAIT_LONG)
        return torch.where(mask[:, spec.A_LAUNCH], torch.full_like(a, spec.A_LAUNCH), a)

    env = MacroVecEnv(FakeBackend(codec, 1), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    tr = record_episode(env, policy, backend_name="fake", meta={"seed": 1})
    assert tr.actions == ["wait_long", "wait_long", "launch"]
    assert tr.episode["launched"] and tr.steps[-1]["after"]["launched"]
    assert tr.steps[-1]["after"]["t"] == 121.0
    assert abs(tr.total_reward() - tr.episode["return"]) < 1e-5
    assert "ROCKET LAUNCHED after 3 decisions" in tr.timeline()
    assert tr.start["stock"] == {"wood": 1.0, "iron-plate": 8.0, "burner-mining-drill": 1.0, "stone-furnace": 1.0}
    p = tmp_path / "t.jsonl"
    tr.save(p)
    back = Trace.load(p)
    assert back.actions == tr.actions and back.episode == tr.episode and back.meta == {"seed": 1, "snapshot_version": 2, "audit_revision": 2}
    c = compare(tr, back)
    assert c["launched"] == (True, True) and c["end_t"] == (121.0, 121.0) and c["techs"] == []
    ts, vs = back.series("stock", "iron-plate")
    assert ts[0] == 60.0 and vs[0] == 8.0


def test_snapshot_shows_where_technologies_were_left_only_with_research_switching():
    from factorio_rl.trace import snapshot

    plain = MacroSpec()
    switch = MacroSpec(plain.gd, research_switch=True)
    raw = MacroCodec(switch).blank_raw(1)
    a, b = switch.techs.index("automation"), switch.techs.index("logistics")
    raw.research_cur[0], raw.research_frac[0] = a, 0.25
    raw.tech_progress[0, a], raw.tech_progress[0, b] = 0.25, 0.4
    snap = snapshot(switch, raw)
    assert snap["research"] == "automation" and snap["research_frac"] == 0.25
    assert snap["tech_progress"] == {"automation": 0.25, "logistics": 0.4}
    assert set(snap) - set(snapshot(plain, raw)) == {"tech_progress"}  # the traces of the default MDP are what they were


# ---------------------------------------------------------------- slice G: the logistics variant in traces and in the audit
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402

from factorio_rl.sim.factory_sim import FactorySim  # noqa: E402
from factorio_rl.trace import (ABSTRACTIONS, COUNTERS_FORMAT, FLOW_SCOPES, JOBS_FORMAT, VIRTUAL_SCOPE_ALL, UnknownFingerprint,  # noqa: E402
                               audit_abstractions, audit_coverage, audit_scopes, audit_virtual_scope, min_virtual_scope,
                               describe_variant, load_counters, load_jobs, sidecar_path, snapshot, spec_for_fingerprint,
                               spec_variants)

# docs/MACRO_SPEC.md section 10 pins them: the four default fingerprints and the four of "inserters" (all mask-only flags off)
KNOWN = {
    ("default", False, False): "55897a13be6c", ("default", False, True): "bd71220efd8c",
    ("default", True, False): "b6eec2a0d3cf", ("default", True, True): "e87ffc8938e4",
    ("inserters", False, False): "cf2b31eaa26b", ("inserters", False, True): "9b1b2196068d",
    ("inserters", True, False): "5603e85e514b", ("inserters", True, True): "41ddec34a675",
}

# (force_research, force_launch, craft_cap) of the default MDP: the fingerprints of the owner's branch fix-training-collapse
MASK_ONLY_KNOWN = {
    (False, False, True): "9f4029cb7d56", (False, True, False): "c210ba397381", (False, True, True): "8275e14aa3d5",
    (True, False, False): "73a7c7d7fb64", (True, False, True): "184659751ae0", (True, True, False): "ef959eda916d",
    (True, True, True): "1e22caa82d31",
}


def _audit_main(*paths):
    spec = importlib.util.spec_from_file_location("audit_trace_under_test", Path(__file__).resolve().parent.parent / "scripts" / "audit_trace.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = sys.argv
    sys.argv = ["audit_trace.py", *map(str, paths)]
    try:
        return mod.main()
    finally:
        sys.argv = old


def _short_trace(tmp_path, spec, hours=0.5, name="t.jsonl"):
    from factorio_rl.baselines.scripted import ScriptedStrategist
    from factorio_rl.sim.durations import DurationTable

    codec = MacroCodec(spec)
    table = DurationTable.load() if spec.builder_jobs else None  # the job path needs its table (slice M2)
    env = MacroVecEnv(FactorySim(spec, 1, "cpu", None, seed=0, duration_table=table), codec, EnvConfig(max_game_seconds=hours * 3600.0, max_steps=10**6))
    strat = ScriptedStrategist(spec)
    tr = record_episode(env, lambda raw, mask, obs: strat.act(raw, mask), backend_name="sim", meta={"policy": "scripted", "seed": 0, "max_hours": hours})
    path = tmp_path / name
    tr.save(path)
    return tr, path


def test_every_variant_has_its_fingerprint_and_is_found_by_it():
    variants = spec_variants()
    # 12 (logistics: default, inserters, belts; x defence x research_switch) times the 8 combinations of the three mask-only flags of docs/MACRO_SPEC.md section 11 times the 2 craft_ticks values (30, 120) = 192
    assert len(variants) == 192 and set(KNOWN.values()) <= set(variants)
    # the owner's branch computes these (default MDP, no defence, no research switch) for force_research / force_launch / craft_cap;
    # compared on a git archive of his commit when the branches were merged
    for (fr, fl, cc), fp in MASK_ONLY_KNOWN.items():
        sp = spec_for_fingerprint(fp)
        assert (sp.force_research, sp.force_launch, sp.craft_cap) == (fr, fl, cc) and sp.fingerprint == fp
        assert sp.logistics is None and not sp.defence and not sp.research_switch
    assert describe_variant(spec_for_fingerprint("ef959eda916d")) == "force-research+force-launch"
    for (stage, defence, switch), fp in KNOWN.items():
        sp = spec_for_fingerprint(fp)
        assert sp.fingerprint == fp and sp.defence == defence and sp.research_switch == switch
        assert sp.logistics == (None if stage == "default" else stage)
    assert describe_variant(spec_for_fingerprint("5603e85e514b")) == "logistics-inserters+defence"
    assert describe_variant(spec_for_fingerprint("55897a13be6c")) == "default"


def test_an_unknown_fingerprint_is_refused_not_decoded_under_another_vocabulary(tmp_path, capsys):
    with pytest.raises(UnknownFingerprint, match="deadbeef0000"):
        spec_for_fingerprint("deadbeef0000")
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.1)
    tr.spec_fingerprint = "deadbeef0000"
    tr.save(path)
    assert _audit_main(path) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "55897a13be6c" in err and "41ddec34a675" in err  # it names what it does know


def test_a_header_without_a_spec_fingerprint_is_refused_with_exit_2_not_a_crash(tmp_path, capsys):
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.1)
    lines = path.read_text().splitlines()
    head = json.loads(lines[0])
    assert "spec_fingerprint" in head
    del head["spec_fingerprint"]
    path.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")
    assert _audit_main(path) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_audit_picks_the_spec_by_fingerprint_among_all_variants(tmp_path, capsys):
    """Before slice G a trace of any other variant was audited under the first default spec."""
    for stage, defence, switch in [(None, True, False), ("inserters", False, False), ("inserters", True, False)]:
        spec = MacroSpec(spec_variants()["55897a13be6c"].gd, defence=defence, logistics=stage)
        tr, path = _short_trace(tmp_path, spec, hours=0.3, name=f"{stage}_{defence}.jsonl")
        assert tr.spec_fingerprint == spec.fingerprint
        assert _audit_main(path) == (3 if stage else 0)  # a logistics trace without counters is UNAUDITED (3); a default one has nothing to audit
        out = capsys.readouterr().out
        assert path.name in out and "items owned or placed beyond start + produced: none" in out
        if stage:
            assert "daemon scopes: UNAUDITED" in out
        else:
            assert "daemon scopes" not in out  # the audit of an old trace prints what it printed before


def test_snapshot_records_the_ten_logistics_fields_only_with_the_variant():
    plain, ins = MacroSpec(), MacroSpec(MacroSpec().gd, logistics="inserters")
    raw = MacroCodec(ins).blank_raw(1)
    assert "logistics" not in snapshot(plain, MacroCodec(plain).blank_raw(1))  # the default MDP's traces are what they were
    assert snapshot(ins, raw)["logistics"] == {}  # all zero: "not measured", an empty block
    k = ins.kind_index["stone-furnace:iron-plate"]
    raw.idle_cause[0, k, 1] = 0.25
    raw.flow_eta[0, ins.item_index["iron-plate"]] = 0.8
    raw.site_dist[0, k] = 12.0
    raw.ore_dist[0, 0] = 30.0
    raw.water_dist[0] = 44.0
    raw.base_extent[0] = torch.tensor([60.0, 40.0])
    raw.skill_record[0, k, 4] = 3.0
    raw.builder_busy[0], raw.link_tiles[0], raw.entities_per_pack[0] = 5.0, 2.5, 0.07
    block = snapshot(ins, raw)["logistics"]
    assert set(block) == {"idle_cause", "flow_eta", "site_dist", "ore_dist", "skill_record", "water_dist", "base_extent", "builder_busy",
                          "link_tiles", "entities_per_pack"}  # the ten fields of LOGISTICS_FIELDS
    assert block["idle_cause"] == {"stone-furnace:iron-plate": {"output-full": 0.25}} and block["base_extent"] == [60.0, 40.0]
    assert block["skill_record"] == {"stone-furnace:iron-plate": {"jobs": 3.0}}
    json.dumps(block)


def _counters(t, moved, virtual_scope=VIRTUAL_SCOPE_ALL, lost=None):
    """A valid version 3 counters record: ``moved`` = {scope: (inserted, removed)} of iron-plate, with ``path`` consistent."""
    mv = {sc: {"inserted": {"iron-plate": float(i)}, "removed": {"iron-plate": float(r)}} for sc, (i, r) in moved.items()}
    ins = sum(i for i, _ in moved.values())
    rem = sum(r for _, r in moved.values())
    return {"format": COUNTERS_FORMAT, "t": t, "virtual_scope": list(virtual_scope), "moved": mv,
            "path": {"iron-plate": {"consumed": 2 * ins + 1.0, "daemon_inserted": float(ins), "produced": 2 * rem + 1.0, "daemon_removed": float(rem)}},
            "entities": {"lost": dict(lost or {}), "rebuilt": {}}, "other_moves": {}, "placed": 0.0, "cleared": {"trees": 0.0, "rocks": 0.0}}


def _honest(tr, spec, virtual_scope=VIRTUAL_SCOPE_ALL, moved=None, step=300.0):
    """Counters that cover the trace and agree with its production statistics, built the way an honest executor's would be: a report
    every ``step`` s up to the end of the game, ``path.produced`` = the game's counter MINUS what the character made (the trace's own
    hand-crafted products and MINE yields up to then: no cell made them), ``path.consumed`` = the packs the finished research needed (labs consume them), and the
    daemon moves ``moved`` = {scope: (inserted, removed)} of iron-plate (cumulative: the same in every report)."""
    from factorio_rl.spec import START_ITEMS
    from factorio_rl.trace import _ingredient_needs
    snaps = [tr.start] + [s["after"] for s in tr.steps]
    end = max(s["t"] for s in snaps)
    recs, t = [], step
    made = {spec.items[i] for i in range(spec.n_items) if (spec.kind_out[:, i] > 0).any()}  # items some machine kind makes
    seen_c: dict[str, float] = {}  # the same for the consumption statistic
    seen: dict[str, float] = {}  # counters are cumulative: hand_and_mined counts the intermediates as if no stock held any (an upper bound), so the
    #                              difference can dip where the real game crafted fewer; an honest executor's counters never fall
    while True:
        tt = min(t, end)
        s = max((x for x in snaps if x["t"] <= tt), key=lambda x: x["t"])
        need = {p: sum(float(spec.tech_packs[k, spec.item_index[p]] * spec.tech_cost[k]) for k in range(spec.n_techs) if spec.techs[k] in set(s["techs"]))
                for p in spec.science_packs}
        r = _counters(tt, moved or {}, virtual_scope)
        ins = sum(i for i, _ in (moved or {}).values())
        rem = sum(x for _, x in (moved or {}).values())
        from factorio_rl.flow import hand_and_mined
        hm = hand_and_mined(spec, [x for x in tr.steps if x["after"]["t"] <= s["t"]])
        path = {it: {"consumed": need.get(it, 0.0), "daemon_inserted": 0.0, "produced": max(0.0, float(v) - hm.get(it, 0.0)), "daemon_removed": 0.0}
                for it, v in s["produced"].items()}
        for it, d in path.items():
            d["produced"] = seen[it] = max(d["produced"], seen.get(it, 0.0))
        # the labs' packs were put in by the daemon (what an honest executor reports: lab_packs, or any flow scope the game declares virtual)
        feed = next((sc for sc in ("lab_packs", "ingredients", "fuel", "depot_hauling") if sc in virtual_scope), None)
        for it, d in path.items():
            if d["consumed"] > 0 and it in spec.science_packs and feed:
                d["daemon_inserted"] = d["consumed"]
                r["moved"].setdefault(feed, {"inserted": {}, "removed": {}})["inserted"][it] = d["consumed"]
        # and took out what the machines made (an honest executor's daemon_removed; the iron plates follow ``moved`` when it is given)
        sink = next((sc for sc in ("products", "drill_output", "ingredients", "fuel") if sc in virtual_scope), None)
        for it, d in path.items():
            if sink and d["produced"] > 0 and it in made and not spec.is_fluid[spec.item_index[it]]:
                have = float(rem) if (moved and it == "iron-plate") else 0.0  # what ``moved`` already took out of the plates
                extra = max(0.0, d["produced"] - have)  # the rest of what the machines made, taken out in the sink scope
                d["daemon_removed"] = have + extra
                tab = r["moved"].setdefault(sink, {"inserted": {}, "removed": {}})["removed"]
                tab[it] = tab.get(it, 0.0) + extra
        ip = path.setdefault("iron-plate", {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0})
        if moved:
            ip["daemon_inserted"], ip["daemon_removed"] = float(ins), max(float(rem), ip["daemon_removed"])
        # production implies consumption (slice P2): the machines' products need their ingredients through the recipes, and the daemon put them in
        feed2 = next((sc for sc in ("ingredients", "fuel", "lab_packs", "depot_hauling") if sc in virtual_scope), None)
        if feed2:
            for y, xs in _ingredient_needs(spec).items():
                want = sum(rr * path.get(spec.items[x], {}).get("produced", 0.0) for x, rr in xs)
                want = min(want, START_ITEMS.get(spec.items[y], 0) + float(s["produced"].get(spec.items[y], 0.0)))  # an artificial statistic may not allow it all
                if want <= 0:
                    continue
                d = path.setdefault(spec.items[y], {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0})
                d["consumed"] = max(d["consumed"], want)
                extra = d["consumed"] - d["daemon_inserted"]
                if extra > 0:
                    d["daemon_inserted"] += extra
                    tab = r["moved"].setdefault(feed2, {"inserted": {}, "removed": {}})["inserted"]
                    tab[spec.items[y]] = tab.get(spec.items[y], 0.0) + extra
        # snapshot version 2 (slice P3): an honest executor reports the game's OWN consumption statistic for every item (burnt fuel, the hand's crafts and the
        # fluids' flow included: what the real counters are, the same lines of the mod) and counted what it moved: the daemon put in what machines took (the
        # hand's own use is more than that: the audit takes it out as an allowance, and an over-count is never refused), and took the fluids out
        for it, v in (s.get("consumed") or {}).items():
            d = path.setdefault(it, {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0})
            d["consumed"] = seen_c[it] = max(d["consumed"], float(v), seen_c.get(it, 0.0))
            extra = d["consumed"] - d["daemon_inserted"]
            where = feed if (it in spec.science_packs and feed) else feed2  # a pack's inserts stay in the scope that carries them (cumulative per scope)
            if where and extra > 0:
                d["daemon_inserted"] += extra
                tab = r["moved"].setdefault(where, {"inserted": {}, "removed": {}})["inserted"]
                tab[it] = tab.get(it, 0.0) + extra
        for it, d in path.items():
            if spec.is_fluid[spec.item_index[it]] and sink and d["produced"] > d["daemon_removed"]:
                extra = d["produced"] - d["daemon_removed"]
                d["daemon_removed"] += extra
                tab = r["moved"].setdefault(sink, {"inserted": {}, "removed": {}})["removed"]
                tab[it] = tab.get(it, 0.0) + extra
        r["path"] = path
        recs.append(r)
        if tt >= end:
            return recs
        t += step


def _write(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def _v1(tr):
    """The trace as it was recorded before slice P3: no ``consumed`` in any snapshot, no ``snapshot_version`` (audited under the old rules)."""
    import copy
    out = copy.deepcopy(tr)
    out.meta.pop("snapshot_version", None)
    out.meta.pop("audit_revision", None)
    for s in [out.start] + [x["after"] for x in out.steps]:
        s.pop("consumed", None)
    return out


ITEMS = MacroSpec().gd.items  # the game's items AND fluids: steam is a name


def _job(**kw):
    base = {"format": JOBS_FORMAT, "job": 1, "kind": "stone-furnace:iron-plate", "t_start": 0.0, "t_end": 40.0, "ticks": 2400, "placements": 9,
            "removed": 0, "invalid": 1, "items_spent": {"inserter": 2}, "status": "connected", "job_eta": 0.9, "anchor": [12, -3],
            "anchor_dist": 14.5, "store_dist": 30.0, "machines_at_start": 30, "walk_ticks": 600, "walk_tiles": 90.0, "trips": 2, "clearing": {"trees": 1, "rocks": 0},
            "skill_hash": "oracle", "window": 14, "level": 4, "fail_reason": None, "flow": 0.8, "ideal": 0.9}
    return {**base, **kw}


def test_counters_are_parsed_and_each_kind_of_malformed_record_is_refused(tmp_path):
    good = [_counters(100.0, {"ingredients": (5, 0)}), _counters(200.0, {"ingredients": (9, 0), "products": (0, 4)})]
    _write(tmp_path / "c.jsonl", good)
    assert [r["t"] for r in load_counters(tmp_path / "c.jsonl", ITEMS)] == [100.0, 200.0]
    bad_path = {**good[0]["path"]["iron-plate"]}
    mutations = [  # (the records, what the error says)
        ([{**good[0], "format": "logi-counters/1"}], "format"),
        ([{**good[0], "virtual_scope": ["no_such_class"]}], "unknown classes"),
        ([{**good[0], "moved": {"no_such_scope": {"inserted": {}, "removed": {}}}}], "not a flow scope"),
        ([{**good[0], "path": {"iron-plate": {"consumed": 1.0}}}], "needs exactly the keys"),
        ([{**good[0], "entities": {"lost": {}}}], "entities needs"),
        # negative counts that cancel: +7 and -7 in two scopes leave the total at zero but each is refused
        ([{**good[0], "moved": {"ingredients": {"inserted": {"iron-plate": 7.0}, "removed": {}}, "fuel": {"inserted": {"iron-plate": -7.0}, "removed": {}}},
           "path": {"iron-plate": {"consumed": 1.0, "daemon_inserted": 0.0, "produced": 1.0, "daemon_removed": 0.0}}}], "below 0"),
        ([{**good[0], "moved": {"ingredients": {"inserted": {"iron-plate": "7"}, "removed": {}}}}], "not a finite number"),
        ([{**good[0], "path": {"iron-plate": {**bad_path, "consumed": "many"}}}], "not a finite number"),
        ([{**good[0], "moved": {"ingredients": {"inserted": {"no-such-item": 5.0}, "removed": {}}}}], "unknown item"),
        ([{**good[0], "path": {"iron-plate": {**bad_path, "daemon_inserted": 99.0}}}], "sum to"),  # moved against path
        ([good[0], {**good[1], "virtual_scope": good[1]["virtual_scope"][:-3]}], "virtual_scope changes"),  # shrinks mid-game
        ([good[1], good[0]], "falls"),  # t and the counters fall
        ([good[0], {**good[1], "moved": {"ingredients": {"inserted": {"iron-plate": 3.0}, "removed": {}}},
                    "path": {"iron-plate": {"consumed": 7.0, "daemon_inserted": 3.0, "produced": 1.0, "daemon_removed": 0.0}}}], "falls"),  # moved falls, t does not
    ]
    for recs, why in mutations:
        _write(tmp_path / "bad.jsonl", recs)
        with pytest.raises(ValueError, match=why):
            load_counters(tmp_path / "bad.jsonl", ITEMS)
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_counters(tmp_path / "empty.jsonl")
    (tmp_path / "bad.jsonl").write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="JSON object"):
        load_counters(tmp_path / "bad.jsonl")


def test_cancelling_negative_counts_cannot_hide_a_daemon_move_from_the_audit():
    """Before the fix the totals were summed: +7 and -7 gave zero and passed."""
    rec = _counters(10.0, {"fuel": (7, 0)}, [s for s in VIRTUAL_SCOPE_ALL if s != "ingredients"])
    rec["moved"]["ingredients"] = {"inserted": {"iron-plate": 7.0}, "removed": {}}
    assert audit_scopes([rec])  # any positive count in an undeclared scope fails
    rec["moved"]["ingredients"] = {"inserted": {"iron-plate": 7.0, "copper-plate": -7.0}, "removed": {}}
    assert audit_scopes([rec])


def test_jobs_are_parsed_and_malformed_records_are_refused(tmp_path):
    _write(tmp_path / "j.jsonl", [_job(), _job(status="failed", fail_reason="timeout waiting for power", job_eta=None, flow=None, ideal=None)])
    assert [j["status"] for j in load_jobs(tmp_path / "j.jsonl", ITEMS)] == ["connected", "failed"]
    kinds = MacroSpec().kind_index
    assert load_jobs(tmp_path / "j.jsonl", ITEMS, kinds)
    for kw, why in [({"anchor": ["a", 3]}, "anchor x"), ({"clearing": {"trees": "1", "rocks": 0}}, "clearing trees"), ({"window": "big"}, "window"),
                    ({"kind": "no-such-kind"}, "not one of the spec's kinds"), ({"t_start": 50.0}, "before t_start"),
                    ({"items_spent": {"inserter": "2"}}, "items_spent"), ({"store_dist": "far"}, "store_dist"), ({"store_dist": -1.0}, "below 0"),
                    ({"status": "ok"}, "status"), ({"job_eta": 7}, "job_eta"), ({"anchor": [1]}, "anchor"), ({"fail_reason": "x"}, "fail_reason"),
                    ({"status": "failed", "fail_reason": None}, "fail_reason"), ({"clearing": {"trees": 1}}, "clearing"), ({"skill_hash": 5}, "skill_hash"),
                    ({"trips": "two"}, "not a finite number"), ({"items_spent": {"no-such": 1}}, "unknown items"), ({"format": "logi-job/1"}, "format")]:
        _write(tmp_path / "j.jsonl", [_job(**kw)])
        with pytest.raises(ValueError, match=why):
            load_jobs(tmp_path / "j.jsonl", ITEMS, kinds)
    for gone in ("walk_tiles", "store_dist"):
        _write(tmp_path / "j.jsonl", [{k: v for k, v in _job().items() if k != gone}])
        with pytest.raises(ValueError, match="missing"):
            load_jobs(tmp_path / "j.jsonl")
    assert sidecar_path("runs/play/x.jsonl", ".counters.jsonl").name == "x.counters.jsonl"


def test_the_audit_fails_on_a_seeded_trace_where_the_daemon_moves_items_in_a_real_scope(tmp_path, capsys):
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    tr, path = _short_trace(tmp_path, spec, hours=0.3)
    cp = sidecar_path(path, ".counters.jsonl")
    declared = [s for s in VIRTUAL_SCOPE_ALL if s != "ingredients"]  # ingredient feeding is declared REAL ... (the stage may declare it real)
    assert "ingredients" not in min_virtual_scope(spec)
    _write(cp, _honest(tr, spec, declared, {"fuel": (4, 0)}))
    assert _audit_main(path) == 0  # ... and the daemon did not touch it: clean
    assert "no item moved in a real scope" in capsys.readouterr().out
    _write(cp, _honest(tr, spec, declared, {"fuel": (4, 0), "ingredients": (7, 0)}))
    assert _audit_main(path) == 1
    assert "scope 'ingredients', which is declared real" in capsys.readouterr().out


def test_unreadable_counters_are_refused_with_status_2_and_a_missing_or_empty_file_is_unaudited(tmp_path, capsys):
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    tr, path = _short_trace(tmp_path, spec, hours=0.3)
    cp = sidecar_path(path, ".counters.jsonl")
    assert _audit_main(path) == 3  # its own status: not a pass, not a finding, not a refusal
    out = capsys.readouterr().out
    assert "UNAUDITED" in out and "missing" in out  # printed as unaudited, not as a pass
    cp.write_text("")
    assert _audit_main(path) == 3
    out = capsys.readouterr().out
    assert "UNAUDITED" in out and "empty" in out
    _write(cp, [{**_counters(1.0, {"fuel": (1, 0)}), "moved": {"fuel": {"inserted": {"iron-plate": -1.0}, "removed": {}}}}])
    assert _audit_main(path) == 2
    assert "daemon scopes: REFUSED" in capsys.readouterr().out
    cp.write_text("not json\n")
    assert _audit_main(path) == 2


def test_counters_must_cover_the_game_and_agree_with_its_production_statistics(tmp_path, capsys):
    """The dishonest traces the review got through: one report at t = 10 s for a long game, consumed = 0 everywhere, an empty path."""
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    tr, path = _short_trace(tmp_path, spec, hours=0.6)
    cp = sidecar_path(path, ".counters.jsonl")
    good = _honest(tr, spec)
    assert audit_coverage(spec, tr, good) == []
    assert tr.steps[-1]["after"]["t"] > 1500  # long enough for the checks below to mean something
    end = good[-1]["t"]
    cases = {
        "a single report at t = 10 s": ([_counters(10.0, {})], "do not cover the game|no report between"),
        "the last report far from the end": ([r for r in good if r["t"] <= end - 700.0], "do not cover the game"),
        "a gap of more than 600 s": ([r for r in good if not 400.0 < r["t"] < 1000.0], "no report between"),
        "a report after the end of the game": (good + [{**good[-1], "t": end + 5000.0}], "after the end of the game"),
    }
    for name, (recs, why) in cases.items():
        import re
        assert any(re.search(why, p) for p in audit_coverage(spec, tr, recs)), name
    for s in (tr.steps[-1]["after"], tr.steps[-2]["after"]):
        s["techs"] = list(spec.techs[:8])  # research finished by the end: the labs must have consumed its packs
    consumed0 = [{**r, "path": {it: {**d, "consumed": 0.0} if it in spec.science_packs else d for it, d in r["path"].items()}} for r in good]
    assert any("finished research needed" in p or "consumption statistics" in p for p in audit_coverage(spec, tr, consumed0))  # the packs consumed = 0 everywhere
    consumed_none = [{**r, "path": {it: {**d, "consumed": 0.0} for it, d in r["path"].items()}} for r in good]
    assert audit_coverage(spec, tr, consumed_none)  # nothing consumed at all: refused (first by the recipes' lower bound: production that consumed nothing)
    empty = [{**r, "path": {}} for r in good]
    assert any("below 98% of what the game's production" in p for p in audit_coverage(spec, tr, empty))  # empty moved and path
    inflated = [{**r, "path": {it: {**d, "produced": d["produced"] * 3 + 500.0} for it, d in r["path"].items()}} for r in good]
    assert any("exceeds the game's production" in p for p in audit_coverage(spec, tr, inflated))
    over = [{**r, "path": {**r["path"], "iron-plate": {**r["path"]["iron-plate"], "consumed": 1e9}}} for r in good]
    assert any("exceeds start + produced" in p for p in audit_coverage(spec, tr, over))
    # the same through the script: exit status 1 with the problem printed
    _write(cp, [_counters(10.0, {})])
    assert _audit_main(path) == 1
    assert "do not cover the game" in capsys.readouterr().out
    _write(cp, good)
    assert _audit_main(path) == 0
    assert "counters cover the game" in capsys.readouterr().out


def test_honest_counters_pass_when_the_character_made_items_and_clearing_yields_are_not_made_by_machines(tmp_path):
    """The lower bound compares the cells with the statistic MINUS the character's hand crafts and mining, and skips items no machine makes."""
    from factorio_rl.flow import hand_and_mined
    spec = MacroSpec()
    tr, path = _short_trace(tmp_path, spec, hours=0.6)
    assert hand_and_mined(spec, tr.steps)  # the scripted game does hand craft or mine early on: the case that failed the first version
    assert audit_coverage(spec, tr, _honest(tr, spec)) == []
    # wood comes from clearing: the statistic counts it, no cell makes it, the honest path says 0
    for s in [tr.start] + [x["after"] for x in tr.steps]:
        s["produced"]["wood"] = s["produced"].get("wood", 0.0) + 5000.0
    honest = _honest(tr, spec)
    for r in honest:
        r["path"]["wood"] = {"consumed": 0.0, "daemon_inserted": 0.0, "produced": 0.0, "daemon_removed": 0.0}
    assert audit_coverage(spec, tr, honest) == []
    # but the same shortfall on an item the machines do make is a finding
    for r in honest:
        r["path"]["iron-plate"] = {**r["path"]["iron-plate"], "produced": 0.0}
    for s in [tr.start] + [x["after"] for x in tr.steps]:
        s["produced"]["iron-plate"] = s["produced"].get("iron-plate", 0.0) + 5000.0
    assert any("iron-plate" in p and "leave to the machines" in p for p in audit_coverage(spec, tr, honest))


def test_fluids_are_names_of_the_format_and_nothing_in_a_counters_line_is_ignored(tmp_path):
    """logi-counters/3: steam (a fluid of the game data that the spec has no item for) is a listed name; moved_unlisted is gone; no unknown key."""
    spec = MacroSpec()
    assert "steam" not in spec.item_index and "steam" in spec.gd.items and spec.gd.items["steam"].is_fluid  # why the executor could not name it
    assert COUNTERS_FORMAT == "logi-counters/3"
    rec = _counters(100.0, {})
    rec["moved"]["steam"] = {"inserted": {"steam": 5.0}, "removed": {}}
    rec["path"]["steam"] = {"consumed": 0.0, "daemon_inserted": 5.0, "produced": 0.0, "daemon_removed": 0.0}
    rec["path"]["iron-plate"] = {"consumed": 1.0, "daemon_inserted": 0.0, "produced": 1.0, "daemon_removed": 0.0}
    _write(tmp_path / "c.jsonl", [rec])
    assert load_counters(tmp_path / "c.jsonl", ITEMS)[0]["path"]["steam"]["daemon_inserted"] == 5.0
    with pytest.raises(ValueError, match="unknown item"):
        load_counters(tmp_path / "c.jsonl", spec.items)  # the spec's own item list does not have it: callers pass the game data's names
    for mut, why in [({"moved_unlisted": {"steam": {"inserted": {"steam": 5.0}, "removed": {}}}}, "moved_unlisted"), ({"surprise": 1}, "unknown keys"),
                     ({"other_moves": {"teleport": {}}}, "other_moves must map"), ({"other_moves": {"mine": {"iron-ore": "9"}}}, "not a finite number"),
                     ({"other_moves": {"mine": {"no-such": 1.0}}}, "unknown item"), ({"other_moves": {"cheat": {"iron-plate": -2.0}}}, "below 0"),
                     ({"other_moves": {"drill_moved": {"iron-plate": -2.0}}}, "below 0"), ({"placed": "3"}, "placed"), ({"placed": -1.0}, "below 0"),
                     ({"cleared": {"trees": 1.0}}, "cleared must be"), ({"cleared": {"trees": 1.0, "rocks": "x"}}, "cleared"),
                     ({"real_moves": []}, "real_moves must map"), ({"real_moves": {"iron-plate": -1.0}}, "below 0")]:
        _write(tmp_path / "bad.jsonl", [{**rec, **mut}])
        with pytest.raises(ValueError, match=why):
            load_counters(tmp_path / "bad.jsonl", ITEMS)
    for key in ("other_moves", "placed", "cleared"):  # required now: a line that leaves them out says nothing about them
        _write(tmp_path / "bad.jsonl", [{k: v for k, v in rec.items() if k != key}])
        with pytest.raises(ValueError, match="missing"):
            load_counters(tmp_path / "bad.jsonl", ITEMS)
    # the new counters are cumulative too
    a = {**rec, "other_moves": {"mine": {"iron-ore": 9.0}}, "placed": 4.0, "cleared": {"trees": 3.0, "rocks": 1.0}, "real_moves": {"iron-plate": 2.0}}
    for mut in ({"other_moves": {"mine": {"iron-ore": 8.0}}}, {"placed": 3.0}, {"cleared": {"trees": 2.0, "rocks": 1.0}}, {"real_moves": {"iron-plate": 1.0}}):
        _write(tmp_path / "bad.jsonl", [a, {**a, "t": 200.0, **mut}])
        with pytest.raises(ValueError, match="falls"):
            load_counters(tmp_path / "bad.jsonl", ITEMS)
    _write(tmp_path / "ok.jsonl", [a, {**a, "t": 200.0, "placed": 5.0}])
    assert len(load_counters(tmp_path / "ok.jsonl", ITEMS)) == 2


def test_unlisted_moves_obey_the_scope_rule_like_listed_ones_and_the_other_keys_are_tied_to_their_abstractions():
    declared = [s for s in VIRTUAL_SCOPE_ALL if s != "steam"]
    rec = _counters(10.0, {}, declared)
    rec["moved"]["steam"] = {"inserted": {"steam": 3.0}, "removed": {}}  # steam declared real, the daemon moves it
    rec["path"]["steam"] = {"consumed": 0.0, "daemon_inserted": 3.0, "produced": 0.0, "daemon_removed": 0.0}
    assert any("scope 'steam'" in p for p in audit_scopes([rec]))
    base = _counters(10.0, {})
    assert audit_abstractions([base]) == []
    for key, abst in (("mine", "hand_mining_bookkeeping"), ("pickup", "free_drill_moves"), ("ore_moved", "free_drill_moves"),
                      ("drill_moved", "free_drill_moves")):
        real = {**base, "virtual_scope": [s for s in VIRTUAL_SCOPE_ALL if s != abst], "other_moves": {key: {"iron-ore": 5.0}}}
        assert any(key in p and abst in p and "declared real" in p for p in audit_abstractions([real])), key
        assert audit_abstractions([{**real, "virtual_scope": list(VIRTUAL_SCOPE_ALL)}]) == []  # declared: fine
        assert audit_abstractions([{**real, "other_moves": {key: {"iron-ore": 0.0}}}]) == []  # a zero count is not a move
    cheat = {**base, "other_moves": {"cheat": {"iron-plate": 1.0}}}  # every class declared, and it still fails
    assert any("cheat in a real game" in p for p in audit_abstractions([cheat]))
    cleared = {**base, "cleared": {"trees": 2.0, "rocks": 0.0}, "virtual_scope": [s for s in VIRTUAL_SCOPE_ALL if s != "free_clearing"]}
    assert any("free_clearing" in p for p in audit_abstractions([cleared]))
    assert audit_abstractions([{**cleared, "virtual_scope": list(VIRTUAL_SCOPE_ALL)}]) == []


def test_the_default_minimum_does_not_require_depot_hauling_so_a_mislabelled_feed_is_caught():
    for sp in spec_variants().values():
        assert ("depot_hauling" in min_virtual_scope(sp)) == (sp.logistics is not None)  # only the variant has depots
    default = spec_variants()["55897a13be6c"]
    declared = list(min_virtual_scope(default))
    assert "depot_hauling" not in declared
    feed = _counters(10.0, {"depot_hauling": (50, 0)}, declared)  # an ingredient feed relabelled as depot_hauling
    assert any("scope 'depot_hauling', which is declared real" in p for p in audit_scopes([feed]))


def test_classes_a_variant_cannot_have_are_audited_as_real_whatever_the_game_declares(tmp_path):
    from factorio_rl.trace import audit_counters, cannot_occur
    v = spec_variants()
    default, defence, inserters = v["55897a13be6c"], v["b6eec2a0d3cf"], v["cf2b31eaa26b"]
    assert cannot_occur(default) == {"depot_hauling", "port_selection", "oracle_skill_stub", "ammunition", "repairs", "battery_planner", "pole_healing"}
    assert cannot_occur(defence) == {"depot_hauling", "port_selection", "oracle_skill_stub"}
    assert cannot_occur(inserters) == {"ammunition", "repairs", "battery_planner", "pole_healing"}
    assert cannot_occur(v["5603e85e514b"]) == set() and cannot_occur(v["41ddec34a675"]) == set()  # inserters + defence: everything can occur
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.6)
    # the reviewer's hole: an ingredient feed relabelled as depot_hauling, in a default game that DECLARES depot_hauling
    feed = _honest(tr, MacroSpec(), VIRTUAL_SCOPE_ALL, {"depot_hauling": (50, 0)})
    assert audit_scopes(feed) == []  # the plain scope rule is blind to it
    assert any("depot_hauling" in p and "cannot have" in p for p in audit_counters(MacroSpec(), tr, feed))
    clean = _honest(tr, MacroSpec(), VIRTUAL_SCOPE_ALL, {"ingredients": (50, 0)})
    assert audit_counters(MacroSpec(), tr, clean) == []
    # a declaration alone is not an error, and a move in a scope the variant can have but the game declares real is still the old finding
    undeclared = _honest(tr, MacroSpec(), [s for s in VIRTUAL_SCOPE_ALL if s != "ingredients"], {"ingredients": (5, 0)})
    assert any("declared real" in p for p in audit_counters(MacroSpec(), tr, undeclared))
    # the same through the audit script, in a defence-less game that declares ammunition and moves magazines
    ammo = _honest(tr, MacroSpec(), VIRTUAL_SCOPE_ALL, {"ammunition": (3, 0)})
    assert any("ammunition" in p and "cannot have" in p for p in audit_counters(MacroSpec(), tr, ammo))


def test_real_moves_are_bounded_by_the_items_through_flow_and_a_depot_served_cell_passes(tmp_path):
    """The bound is the item's own through-flow (+10 %, +100).  A depot-served cell's depot fill and inserter swing are the same items under the
    path definition, so honest ``real_moves`` can equal the through-flow although the daemon moved all of it: that case PASSES (an earlier
    version failed it, and failed any honest inserter count in exactly the cell the executor builds); the evaluation clips the real share."""
    spec = MacroSpec()
    tr, path = _short_trace(tmp_path, spec, hours=0.6)
    good = _honest(tr, spec)
    last = good[-1]["path"]["iron-plate"]
    thru = last["consumed"] + last["produced"]
    assert thru > 300  # a through-flow worth bounding
    thru_of = lambda r: r["path"]["iron-plate"]["consumed"] + r["path"]["iron-plate"]["produced"]
    ok = [{**r, "real_moves": {"iron-plate": 0.4 * thru_of(r)}} for r in good]
    assert audit_coverage(spec, tr, ok) == []
    full = [{**r, "real_moves": {"iron-plate": thru_of(r)}} for r in good]
    assert audit_coverage(spec, tr, full) == []
    # the depot-served cell: the daemon moved the whole through-flow AND the inserters swung all of it
    depot = _honest(tr, spec, moved={"depot_hauling": (int(thru) // 2, int(thru) // 2)})
    for r in depot:
        p = r["path"]["iron-plate"]
        p["consumed"], p["produced"] = thru_of(r) / 2, thru_of(r) / 2
        p["daemon_inserted"], p["daemon_removed"] = thru_of(r) / 2, thru_of(r) / 2
        r["moved"]["depot_hauling"] = {"inserted": {"iron-plate": thru_of(r) / 2}, "removed": {"iron-plate": thru_of(r) / 2}}
        r["real_moves"] = {"iron-plate": thru_of(r)}
    assert not any("real_moves" in p for p in audit_coverage(spec, tr, depot))
    ten_x = [{**r, "real_moves": {"iron-plate": 10.0 * thru_of(r) + 1000.0}} for r in good]
    assert any("real_moves" in p and "exceeds the item's through-flow" in p for p in audit_coverage(spec, tr, ten_x))


def test_the_daemon_cannot_remove_more_than_the_game_produced_plus_what_it_put_in(tmp_path):
    spec = MacroSpec()
    tr, path = _short_trace(tmp_path, spec, hours=0.6)
    good = _honest(tr, spec, moved={"products": (0, 3)})
    assert audit_coverage(spec, tr, good) == []
    bad = [{**r, "path": {**r["path"], "iron-plate": {**r["path"]["iron-plate"], "daemon_removed": 1e7}},
            "moved": {**r["moved"], "products": {"inserted": {}, "removed": {"iron-plate": 1e7}}}} for r in good]
    assert any("the daemon removed" in p for p in audit_coverage(spec, tr, bad))
    refilled = [{**r, "path": {**r["path"], "iron-plate": {**r["path"]["iron-plate"], "daemon_removed": 1e7, "daemon_inserted": 1e7}}} for r in good]
    assert not any("the daemon removed" in p for p in audit_coverage(spec, tr, refilled))  # fuel put in and taken back out is allowed


def test_the_exit_status_ranks_refused_over_findings_over_unaudited(tmp_path):
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    _, unaudited = _short_trace(tmp_path, spec, hours=0.3, name="a.jsonl")
    _, finding = _short_trace(tmp_path, spec, hours=0.3, name="b.jsonl")
    _write(sidecar_path(finding, ".counters.jsonl"), [_counters(10.0, {})])
    _, refused = _short_trace(tmp_path, spec, hours=0.3, name="c.jsonl")
    sidecar_path(refused, ".counters.jsonl").write_text("not json\n")
    assert _audit_main(unaudited) == 3
    assert _audit_main(unaudited, finding) == 1
    assert _audit_main(finding, unaudited) == 1
    assert _audit_main(unaudited, refused, finding) == 2


def test_the_minimum_virtual_scope_per_variant_is_enforced(tmp_path, capsys):
    v = spec_variants()
    for fp, sp in v.items():
        m = min_virtual_scope(sp)
        assert set(m) <= set(VIRTUAL_SCOPE_ALL) and len(set(m)) == len(m)
        assert ("ammunition" in m) == sp.defence and ("battery_planner" in m) == sp.defence  # turrets only with defence
        if sp.logistics is None:
            assert set(FLOW_SCOPES) - {"ammunition", "repairs", "depot_hauling"} <= set(m)  # the default MDP: every flow is the daemon's (no depot)
        else:
            assert {"depot_hauling", "fuel", "free_clearing", "character_indestructible", "planner_site_choice"} <= set(m)
            assert not {"ingredients", "products", "drill_output", "flat_build_time", "inventory_bonus"} & set(m)  # the stage makes these real
        assert audit_virtual_scope(sp, list(VIRTUAL_SCOPE_ALL)) == []
    sp = v["cf2b31eaa26b"]
    problems = audit_virtual_scope(sp, [s for s in VIRTUAL_SCOPE_ALL if s not in ("character_indestructible", "fuel")])
    assert problems and "character_indestructible" in problems[0] and "fuel" in problems[0]
    # a trace that claims more realism than its variant has fails the audit even when the daemon moved nothing
    tr, path = _short_trace(tmp_path, MacroSpec(sp.gd, logistics="inserters"), hours=0.3)
    _write(sidecar_path(path, ".counters.jsonl"), [_counters(1.0, {}, ["ingredients"])])  # (also fails the coverage: one report at 1 s)
    assert _audit_main(path) == 1
    assert "claims realism the variant does not have" in capsys.readouterr().out
    assert {"planner_site_choice", "port_selection", "oracle_skill_stub", "stockpile_hub", "character_only_courier"} <= set(ABSTRACTIONS)


# ---------------------------------------------------------------------------------------------- owner review fixes (2026-12-02)
def test_an_empty_counters_file_is_unaudited_in_the_default_variant_too(tmp_path, capsys):
    """One verdict for an empty file in audit_trace.py and in logi_eval.load_game (tests/test_logi_eval.py): UNAUDITED, exit 3."""
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.3)
    sidecar_path(path, ".counters.jsonl").write_text("\n")
    assert _audit_main(path) == 3
    out = capsys.readouterr().out
    assert "UNAUDITED" in out and "empty" in out
    sidecar_path(path, ".counters.jsonl").unlink()
    assert _audit_main(path) == 0  # no file at all: nothing to audit in the default variant


def test_a_counters_file_that_is_not_text_is_refused_not_a_crash(tmp_path, capsys):
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.3)
    sidecar_path(path, ".counters.jsonl").write_bytes(b"\xff\xfe\x00{not utf-8")
    assert _audit_main(path) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_hand_built_machines_put_their_intermediates_in_the_statistics_and_an_honest_trace_still_passes():
    """Hundreds of gears and circuits that hand-built drills put into the game's statistics are not the cells' production: the lower bound
    must take them out (review item 4).  The numbers are counted by hand: one drill = 5 gears, 3 circuits, 10 cables."""
    spec = MacroSpec()
    steps = []
    for k in range(1, 101):
        produced = {"electric-mining-drill": float(k), "iron-gear-wheel": 5.0 * k, "electronic-circuit": 3.0 * k, "copper-cable": 10.0 * k}
        steps.append({"i": k, "action": "craft(electric-mining-drill)", "valid": True, "reward": 0.0, "terms": {},
                      "after": {"t": 6.0 * k, "produced": produced, "techs": [], "stock": {}}})
    tr = Trace(spec.fingerprint, "sim", {}, {"t": 0.0, "produced": {}, "techs": [], "stock": {}}, steps)
    honest = [_counters(300.0, {}), _counters(600.0, {})]  # the cells made nothing: only the character crafted
    assert audit_coverage(spec, tr, honest) == []
    steps[-1]["after"]["produced"]["iron-gear-wheel"] += 2000.0  # a gear assembler's 2000 gears that the cells do not report: a finding
    assert any("iron-gear-wheel" in p and "leave to the machines" in p for p in audit_coverage(spec, tr, honest))


def test_spec_variants_are_cached_per_game_data_not_globally():
    import copy
    base = spec_variants()
    gd2 = copy.copy(base["55897a13be6c"].gd)  # another GameData object (same content)
    other = spec_variants(gd2)
    assert other is not base and set(other) == set(base)
    assert all(sp.gd is gd2 for sp in other.values()) and spec_variants(gd2) is other  # built once per object
    assert spec_variants() is base and all(sp.gd is not gd2 for sp in base.values())  # and the default call is not taken over by it


def test_the_variant_axes_are_one_table_that_drives_the_variants_and_their_names(monkeypatch):
    import copy
    import inspect

    import factorio_rl.trace as T

    flags = {a.flag for a in T.VARIANT_AXES}
    ctor = set(inspect.signature(MacroSpec.__init__).parameters) - {"self", "gd", "goal_tech", "optional_techs", "_unlanded"}
    ctor -= set(T.JOB_SETTING_FLAGS)  # recorded in the header, not enumerated (slice N)
    assert not flags & set(T.JOB_SETTING_FLAGS)
    # a flag added to MacroSpec (a mask-only one included) without a row of the table would make every trace of it unreadable
    assert flags == ctor, f"MacroSpec flags {sorted(ctor - flags)} are missing from trace.VARIANT_AXES (or the table has extra rows {sorted(flags - ctor)})"
    assert describe_variant(spec_variants()["41ddec34a675"]) == "logistics-inserters+defence+research-switch"
    monkeypatch.setattr(T, "VARIANT_AXES", tuple(a for a in T.VARIANT_AXES if a.flag != "research_switch"))
    fewer = T.spec_variants(copy.copy(spec_variants()["55897a13be6c"].gd))
    assert len(fewer) == 96 and not any(sp.research_switch for sp in fewer.values())  # the table, and nothing else, decides


# ---------------------------------------------------------------------------------------------- slice P of wave 2 (docs/SCRIPTED_EXECUTOR.md section 8)
from factorio_rl.trace import (ACCEPTED_RULE_CLASSES, DECIDER_CLASSES, EXECUTOR_PIECES, EXECUTOR_STEPS, HOUSEKEEPING_TYPES, JOBS_FORMAT_3,  # noqa: E402
                               PHYSICS_CLASSES, check_pieces, executor_info, run_settings, scope_groups, terminal_is_stale)


class _GrowingBackend(FakeBackend):
    """The game's production statistic keeps growing: iron plates at 5 per second of game time."""

    def raw(self):
        raw = super().raw()
        raw.produced[:, self.codec.spec.item_index["iron-plate"]] = self.t * 5.0
        return raw


def test_the_terminal_snapshot_is_the_final_state_taken_before_the_reset_not_the_step_before():
    """A real 1.5 h game showed crude oil 981.5 at t=5387 AND t=5447 while the pumpjack made 764 more in the last WAIT_LONG: the terminal ``after`` was
    the previous snapshot with only ``t`` patched, and the audit called honest counters an overproduction."""
    codec = MacroCodec(MacroSpec())
    spec = codec.spec

    def policy(raw, mask, obs):
        a = torch.full((raw.batch,), spec.A_WAIT_LONG)
        return torch.where(mask[:, spec.A_LAUNCH], torch.full_like(a, spec.A_LAUNCH), a)

    env = MacroVecEnv(_GrowingBackend(codec, 1), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    calls = []
    hook = lambda ids, episodes: calls.append(len(episodes))  # a hook the caller installed (play.py's picture of the factory) must still run, once
    env.on_episode_end = hook
    tr = record_episode(env, policy, backend_name="fake")
    prev, last = tr.steps[-2]["after"], tr.steps[-1]["after"]
    assert (prev["t"], last["t"]) == (120.0, 121.0)
    assert prev["produced"]["iron-plate"] == 600.0 and last["produced"]["iron-plate"] == 605.0  # the old recorder gave 600.0 here
    assert tr.steps[-1]["final"] is True and not terminal_is_stale(tr)
    assert calls == [1] and env.on_episode_end is hook  # called once, and the caller's hook is back after the episode


def test_a_trace_is_stale_at_the_end_exactly_when_the_episode_ended_without_a_final_snapshot():
    step = lambda **kw: {"i": 0, "action": "wait", "valid": True, "reward": 0.0, "terms": {}, "after": {"t": 1.0}, **kw}
    mk = lambda steps, ep: Trace("fp", "real", {}, {}, steps, ep)
    assert terminal_is_stale(mk([step(), step()], {"launched": True}))  # the old recorder: summary set, last step not marked
    assert not terminal_is_stale(mk([step(), step(final=True)], {"launched": True}))
    assert not terminal_is_stale(mk([step(), step()], None))  # cut by the step cap: the last snapshot is a real one
    assert not terminal_is_stale(mk([step()], {"launched": True}))  # one step: nothing to repeat


def test_counters_are_not_compared_with_a_stale_terminal_snapshot_but_earlier_dishonesty_is_still_caught(tmp_path):
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    tr, path = _short_trace(tmp_path, spec, hours=0.6)
    assert tr.steps[-1]["final"] is True
    before = tr.steps[-2]["after"]["produced"].get("coal", 0.0)  # (an item with no recipe: the plates of a recipe would imply the ore they cost)
    tr.steps[-1]["after"]["produced"]["coal"] = before + 0.15 * (before + 100.0)  # the last decision made more than 10 % (a long wait; since the fourth review A5 the blind report is bounded by what the machines' rates allow, so not tenfold)
    good = _honest(tr, spec)  # honest counters of the REAL game, final report included
    assert audit_coverage(spec, tr, good) == []
    # the trace as the old recorder wrote it: the terminal snapshot repeats the step before it
    old = Trace(tr.spec_fingerprint, tr.backend, tr.meta, tr.start, [dict(s) for s in tr.steps], tr.episode)
    old.steps[-1] = {k: v for k, v in tr.steps[-1].items() if k != "final"}
    old.steps[-1]["after"] = {**tr.steps[-2]["after"], "t": tr.steps[-1]["after"]["t"]}
    assert terminal_is_stale(old)
    assert audit_coverage(spec, old, good) == []  # the honest counters of the last decision are not called an overproduction (they were, before the fix)
    inflated = [{**r, "path": {it: {**d, "produced": d["produced"] * 3 + 500.0} for it, d in r["path"].items()}} for r in good]
    assert any("exceeds the game's production" in p for p in audit_coverage(spec, old, inflated))  # a report in the known part of the game still is
    short = [r for r in good if r["t"] <= tr.steps[-2]["after"]["t"] - 700.0]
    assert any("do not cover the game" in p for p in audit_coverage(spec, old, short))  # coverage of the game still follows its true end


def test_the_27_classes_are_split_in_three_groups_without_overlap():
    allc = PHYSICS_CLASSES + DECIDER_CLASSES + ACCEPTED_RULE_CLASSES
    assert sorted(allc) == sorted(VIRTUAL_SCOPE_ALL) and len(set(allc)) == 27
    assert (len(PHYSICS_CLASSES), len(DECIDER_CLASSES), len(ACCEPTED_RULE_CLASSES)) == (21, 5, 1)
    assert set(FLOW_SCOPES) <= set(PHYSICS_CLASSES) and ACCEPTED_RULE_CLASSES == ("character_only_courier",)
    g = scope_groups(["fuel", "port_selection", "character_only_courier", "stock_caps"])
    assert g == {"physics": ["fuel", "stock_caps"], "deciders": ["port_selection"], "accepted_rule": ["character_only_courier"]}


_S = lambda *names: set(names)
_R2 = _S("depot_hauling", "fuel", "boiler_water", "steam", "lab_packs", "silo_parts", "hand_mining_bookkeeping", "stock_caps", "pole_lattice_wiring",
         "planner_site_choice", "port_selection", "stockpile_hub", "character_only_courier")
_R3 = _S("fuel", "boiler_water", "steam", "ingredients", "products", "drill_output", "flat_build_time", "hand_mining_bookkeeping", "stock_caps",
         "pole_lattice_wiring", "planner_site_choice", "port_selection", "character_only_courier")
_R4 = _S("hand_mining_bookkeeping", "stock_caps", "planner_site_choice", "port_selection", "character_only_courier")
_R5 = _S("stock_caps", "planner_site_choice", "port_selection", "character_only_courier")
_R6 = _S("planner_site_choice", "port_selection", "stock_caps")
_DEF = _S("ammunition", "repairs", "battery_planner", "pole_healing")
STEP_MIN = {  # docs/SCRIPTED_EXECUTOR.md section 7.2 as implemented: without defence, and what defence adds
    "R2": (_R2, _DEF), "R3": (_R3, _DEF), "R4": (_R4, _S("repairs", "battery_planner")), "R5": (_R5, _S("repairs", "battery_planner")),
    "R6": (_R6, _S("battery_planner")),
}


def test_the_minimum_virtual_scope_follows_the_executor_step():
    v = spec_variants()
    ins = [s for s in v.values() if s.logistics == "inserters"]
    assert len(ins) == 64
    for sp in ins:
        for step, (base, extra) in STEP_MIN.items():
            got = min_virtual_scope(sp, step)
            assert set(got) == base | (extra if sp.defence else set()) and len(set(got)) == len(got), (step, describe_variant(sp))
        # R1 is today's rule and the unset step is today's rule: every existing trace audits as before
        assert min_virtual_scope(sp, "R1") == min_virtual_scope(sp) == min_virtual_scope(sp, None)
        for hi, lo in (("R3", "R4"), ("R4", "R5"), ("R5", "R6")):  # from R4 on each step needs no more than the one before it
            assert set(min_virtual_scope(sp, lo)) <= set(min_virtual_scope(sp, hi))
    for sp in v.values():
        if sp.logistics is None:
            assert min_virtual_scope(sp, "R0") == min_virtual_scope(sp)
    sizes = [len(min_virtual_scope(v[fp])) for fp in ("55897a13be6c", "b6eec2a0d3cf", "cf2b31eaa26b", "5603e85e514b")]
    assert sizes == [20, 24, 16, 20]  # section 6 of docs/LOGI_EVAL.md, unchanged


class _CapsOff:
    """The spec with a caps-off setting that is on (spec.py has none yet): everything else is read from the real spec."""
    caps_off = True

    def __init__(self, sp):
        self._sp = sp

    def __getattr__(self, name):
        return getattr(self._sp, name)


def test_the_skill_stub_is_required_at_every_step_while_the_settings_say_no_skill_checkpoint():
    v = spec_variants()
    for fp in ("cf2b31eaa26b", "5603e85e514b"):
        for step in ("R1", "R2", "R3", "R4", "R5", "R6"):
            assert "oracle_skill_stub" in min_virtual_scope(v[fp], step, skill_checkpoint="none"), (fp, step)
            assert "oracle_skill_stub" not in min_virtual_scope(v[fp], step) and "oracle_skill_stub" not in min_virtual_scope(v[fp], step, skill_checkpoint="x.pt")


def test_caps_off_and_no_repairs_relax_exactly_what_the_design_says():
    sp = spec_variants()["5603e85e514b"]  # inserters + defence
    capped = _CapsOff(sp)  # caps_off comes from the spec, never from an operator flag
    assert "stock_caps" in min_virtual_scope(sp, "R4") and "stock_caps" not in min_virtual_scope(capped, "R4")
    assert "stock_caps" in min_virtual_scope(sp, "R5") and "stock_caps" not in min_virtual_scope(capped, "R5")
    assert "stock_caps" in min_virtual_scope(sp, "R6") and "stock_caps" not in min_virtual_scope(capped, "R6")  # R6 keeps the caps unless the spec turns them off
    assert "stock_caps" not in min_virtual_scope(capped, "R6", caps_off=True)  # the flag agrees with the spec: accepted
    for step in ("R4", "R5", "R6"):
        with pytest.raises(ValueError, match="caps_off"):
            min_virtual_scope(sp, step, caps_off=True)  # the flag alone cannot relax the audit while the spec has no caps-off setting
    assert "repairs" in min_virtual_scope(sp, "R5") and "repairs" not in min_virtual_scope(sp, "R5", no_repairs=True)
    assert "repairs" in min_virtual_scope(sp, "R4", no_repairs=True)  # the relaxation is R5's only
    assert "stock_caps" in min_virtual_scope(capped, "R3")  # and R4's, R5's and R6's only
    assert "repairs" not in min_virtual_scope(spec_variants()["cf2b31eaa26b"], "R5")  # no enemies: no repairs class


def test_a_step_that_does_not_fit_the_spec_or_does_not_exist_is_an_error():
    v = spec_variants()
    for sp, step in ((v["55897a13be6c"], "R1"), (v["55897a13be6c"], "R3"), (v["cf2b31eaa26b"], "R0"), (v["cf2b31eaa26b"], "R7")):
        with pytest.raises(ValueError, match="step"):
            min_virtual_scope(sp, step)
    assert EXECUTOR_STEPS == ("R0", "R1", "R2", "R3", "R4", "R5", "R6")

def test_an_honest_later_step_game_passes_its_own_minimum_and_fails_the_old_one_through_the_audit(tmp_path, capsys):
    sp = spec_variants()["cf2b31eaa26b"]
    tr, path = _short_trace(tmp_path, sp, hours=0.6)
    declared = list(min_virtual_scope(sp, "R3"))
    assert set(min_virtual_scope(sp)) - set(declared)  # R3 declares fewer classes than the stage 1 rule asks: the old audit would fail it
    _write(sidecar_path(path, ".counters.jsonl"), _honest(tr, sp, virtual_scope=declared))
    assert _audit_main(path) == 1 and "claims realism the variant does not have" in capsys.readouterr().out  # no step recorded: the rule keyed on the spec
    lp = sidecar_path(path, ".logi.json")
    lp.write_text(json.dumps({"executor_step": "R3", "pieces": {p: "scripted" for p in EXECUTOR_PIECES}}))
    assert _audit_main(path) == 0
    assert "executor step: R3" in capsys.readouterr().out
    lp.write_text(json.dumps({"executor_step": "R4"}))  # a later step needs no more
    assert _audit_main(path) == 0
    capsys.readouterr()
    _write(sidecar_path(path, ".counters.jsonl"), _honest(tr, sp, virtual_scope=[c for c in declared if c != "steam"]))
    lp.write_text(json.dumps({"executor_step": "R3"}))  # declares less than R3's minimum
    assert _audit_main(path) == 1
    out = capsys.readouterr().out
    assert "executor step R3" in out and "steam" in out
    lp.write_text(json.dumps({"executor_step": "R9"}))  # an unknown step is refused, not guessed
    assert _audit_main(path) == 2
    assert "R9" in capsys.readouterr().err
    # a step that does not fit the spec is refused too
    tr0, path0 = _short_trace(tmp_path, MacroSpec(), hours=0.3, name="d.jsonl")
    _write(sidecar_path(path0, ".counters.jsonl"), _honest(tr0, MacroSpec()))
    sidecar_path(path0, ".logi.json").write_text(json.dumps({"executor_step": "R5"}))
    assert _audit_main(path0) == 2
    assert "needs a logistics variant" in capsys.readouterr().out


def test_the_executor_step_and_piece_table_are_read_from_the_settings_over_the_trace_meta(tmp_path):
    tr, path = _short_trace(tmp_path, MacroSpec(), hours=0.3)
    assert run_settings(path, tr) == {"executor_step": None, "pieces": None, "caps_off": False, "no_repairs": False, "skill_checkpoint": None}  # nothing recorded: the old rule
    tr.meta.update({"executor_step": "R2", "caps_off": True})
    assert run_settings(path, tr)["executor_step"] == "R2" and run_settings(path, tr)["caps_off"] is True
    sidecar_path(path, ".logi.json").write_text(json.dumps({"executor_step": "R3", "pieces": {"cells": "scripted", "trips": "learned:ab12"}}))
    got = run_settings(path, tr)
    assert got["executor_step"] == "R3" and got["pieces"] == {"cells": "scripted", "trips": "learned:ab12"} and got["caps_off"] is True
    for bad, why in (({"pieces": {"belts": "scripted"}}, "unknown pieces"), ({"pieces": {"cells": "learned:"}}, "expected"), ({"pieces": {"cells": "script"}}, "expected"),
                     ({"pieces": ["cells"]}, "must map"), ({"executor_step": "r3"}, "not one of")):
        with pytest.raises(ValueError, match=why):
            executor_info(bad)
    assert len(EXECUTOR_PIECES) == 9 and check_pieces({}) == {}


def test_job_records_of_format_3_carry_the_job_type(tmp_path):
    p = tmp_path / "j.jobs.jsonl"
    names = MacroSpec().kind_index
    _write(p, [_job(), _job(format=JOBS_FORMAT_3, job_type="haul"), _job(format=JOBS_FORMAT_3, job_type="build")])
    jobs = load_jobs(p, ITEMS, names)  # /2 without a type stays valid; /3 with one is accepted
    assert [j.get("job_type") for j in jobs] == [None, "haul", "build"] and set(HOUSEKEEPING_TYPES) == {"haul", "refuel", "rebuild"}
    for rec, why in ((_job(format=JOBS_FORMAT_3), "job_type"), (_job(format=JOBS_FORMAT_3, job_type="mine"), "job_type"), (_job(format="logi-job/4"), "format")):
        _write(p, [rec])
        with pytest.raises(ValueError, match=why):
            load_jobs(p, ITEMS, names)


# ---------------------------------------------------------------------------------------------- the job settings of slice N in a trace header
def test_a_trace_of_a_job_setting_is_rebuilt_from_its_header_and_checked(tmp_path):
    from factorio_rl.trace import JOB_SETTING_FLAGS, spec_flags, spec_for_trace

    assert set(JOB_SETTING_FLAGS) == {"remove", "bill", "builder_jobs", "cliffs", "caps_off", "landfill"}
    fill = MacroSpec(landfill=True, defence=True)  # issue 36: recorded in the header like the others
    assert fill.fingerprint not in spec_variants() and spec_flags(fill) == {"defence": True, "landfill": True}
    assert spec_for_fingerprint(fill.fingerprint, flags=spec_flags(fill)).landfill and "landfill" in describe_variant(fill)
    belts = MacroSpec(logistics="belts", defence=True)
    assert spec_for_fingerprint(belts.fingerprint).logistics == "belts" and belts.fingerprint in spec_variants()  # belts joined the logistics axis
    sp = MacroSpec(logistics="belts", remove=True, builder_jobs=True, force_research=True)
    assert sp.fingerprint not in spec_variants() and spec_flags(sp) == {"logistics": "belts", "force_research": True, "remove": True, "builder_jobs": True}
    assert spec_flags(MacroSpec()) == {} and spec_flags(belts) == {"logistics": "belts", "defence": True}
    with pytest.raises(UnknownFingerprint):  # not in the product table and no flags: refused
        spec_for_fingerprint(sp.fingerprint)
    again = spec_for_fingerprint(sp.fingerprint, flags=spec_flags(sp))
    assert again.fingerprint == sp.fingerprint and again.remove and again.builder_jobs and not again.bill
    assert "remove" in describe_variant(again) and "builder-jobs" in describe_variant(again)
    with pytest.raises(UnknownFingerprint, match="refused"):  # flags that do not give the fingerprint
        spec_for_fingerprint(sp.fingerprint, flags={**spec_flags(sp), "bill": True})
    with pytest.raises(UnknownFingerprint, match="does not know"):
        spec_for_fingerprint(sp.fingerprint, flags={"warp_drive": True})
    tr, path = _short_trace(tmp_path, sp, hours=0.1)  # recorded: the header carries the flags
    assert tr.meta["spec_flags"] == spec_flags(sp)
    assert spec_for_trace(Trace.load(path)).fingerprint == sp.fingerprint
    plain, _ = _short_trace(tmp_path, MacroSpec(), hours=0.1, name="p.jsonl")
    assert "spec_flags" not in plain.meta  # a trace of every other spec is what it was

# ---------------------------------------------------------------------------------------------- the scripts read a job-setting trace through spec_for_trace
def _script(name):
    sp = importlib.util.spec_from_file_location(name + "_t", Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name + "_t"] = mod
    sp.loader.exec_module(mod)
    return mod


def _eval_dry(tmp_path, *paths):
    le = _script("logi_eval")
    old = sys.argv
    sys.argv = ["logi_eval.py", "--dry", *map(str, paths), "--out", str(tmp_path / "o.json")]
    try:
        return le.main()
    finally:
        sys.argv = old


@pytest.mark.parametrize("kw", [dict(remove=True, builder_jobs=True), dict(logistics="inserters", builder_jobs=True, bill=True),
                                dict(craft_ticks=90)])  # 90 is outside the table (30, 120): found only by its header flags
def test_the_audit_tools_recognise_a_trace_of_a_job_setting_and_refuse_wrong_flags(tmp_path, capsys, kw):
    sp = MacroSpec(**kw)
    tr, path = _short_trace(tmp_path, sp, hours=0.1)
    assert tr.meta["spec_flags"] and tr.spec_fingerprint == sp.fingerprint
    assert _audit_main(path) in (0, 3)  # 3: UNAUDITED, a logistics trace without counters (the existing rule)
    assert "REFUSED" not in capsys.readouterr().err
    assert _eval_dry(tmp_path, path) == 0
    out = capsys.readouterr()
    assert "REFUSED" not in out.out + out.err and describe_variant(sp) in out.out
    lc = _script("logi_compare")
    assert lc.load_for_compare(path)["spec_flags"] == tr.meta["spec_flags"]
    # flags that do not reproduce the fingerprint (also the flags of a spec that IS in the table): REFUSED, exit status 2
    for bad in ({**tr.meta["spec_flags"], "cliffs": True}, {}, {"defence": True}):
        tr.meta["spec_flags"] = bad
        tr.save(path)
        if bad:
            assert _audit_main(path) == 2 and "REFUSED" in capsys.readouterr().err
            assert _eval_dry(tmp_path, path) == 2
            with pytest.raises(UnknownFingerprint):
                lc.load_for_compare(path)
        else:  # no flags recorded: the fingerprint is not in the table of variants; a timing outside the table is found by its fingerprint alone (slice P3)
            assert _audit_main(path) == (0 if kw == dict(craft_ticks=90) else 2)


def test_logi_compare_requires_the_two_sets_to_share_spec_flags():
    lc = _script("logi_compare")
    import inspect

    assert '"spec_flags"' in inspect.getsource(lc)  # the floor compares it with the fingerprint, step and settings


def test_craft_ticks_is_a_row_of_the_table_and_round_trips_through_the_header():
    """master's MacroSpec(craft_ticks=N): 30 (the default) and 120 are rows of VARIANT_AXES, so its traces are found by fingerprint,
    named, and rebuilt from the header flags."""
    from factorio_rl.spec import DUR_BUILD, DUR_CRAFT, MacroSpec
    from factorio_rl.trace import spec_flags, spec_for_fingerprint
    v = spec_variants()
    base = MacroSpec()
    slow = MacroSpec(base.gd, craft_ticks=DUR_BUILD)
    assert DUR_BUILD == 120 and slow.fingerprint in v and v[slow.fingerprint].craft_ticks == 120 and v[base.fingerprint].craft_ticks == DUR_CRAFT
    assert spec_flags(base) == {} and spec_flags(slow) == {"craft_ticks": 120}
    assert describe_variant(slow) == "craft-ticks-120" and describe_variant(base) == "default"
    assert spec_for_fingerprint(slow.fingerprint, base.gd, spec_flags(slow)).fingerprint == slow.fingerprint
    both = MacroSpec(base.gd, force_research=True, force_launch=True, craft_ticks=DUR_BUILD, builder_jobs=True)
    assert spec_for_fingerprint(both.fingerprint, base.gd, spec_flags(both) | {"builder_jobs": True}).fingerprint == both.fingerprint

