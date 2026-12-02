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
    assert back.actions == tr.actions and back.episode == tr.episode and back.meta == {"seed": 1}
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
from factorio_rl.trace import (COUNTERS_FORMAT, FLOW_SCOPES, JOBS_FORMAT, VIRTUAL_SCOPE_ALL, UnknownFingerprint, audit_scopes,  # noqa: E402
                               describe_variant, load_counters, load_jobs, sidecar_path, snapshot, spec_for_fingerprint,
                               spec_variants)

# docs/MACRO_SPEC.md section 10 pins them: the four default fingerprints and the four of "inserters"
KNOWN = {
    ("default", False, False): "55897a13be6c", ("default", False, True): "bd71220efd8c",
    ("default", True, False): "b6eec2a0d3cf", ("default", True, True): "e87ffc8938e4",
    ("inserters", False, False): "cf2b31eaa26b", ("inserters", False, True): "9b1b2196068d",
    ("inserters", True, False): "5603e85e514b", ("inserters", True, True): "41ddec34a675",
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

    codec = MacroCodec(spec)
    env = MacroVecEnv(FactorySim(spec, 1, "cpu", None, seed=0), codec, EnvConfig(max_game_seconds=hours * 3600.0, max_steps=10**6))
    strat = ScriptedStrategist(spec)
    tr = record_episode(env, lambda raw, mask, obs: strat.act(raw, mask), backend_name="sim", meta={"policy": "scripted", "seed": 0, "max_hours": hours})
    path = tmp_path / name
    tr.save(path)
    return tr, path


def test_every_variant_has_its_fingerprint_and_is_found_by_it():
    variants = spec_variants()
    assert len(variants) == 8 and set(variants) == set(KNOWN.values())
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


def test_audit_picks_the_spec_by_fingerprint_among_all_variants(tmp_path, capsys):
    """Before slice G a trace of any other variant was audited under the first default spec."""
    for stage, defence, switch in [(None, True, False), ("inserters", False, False), ("inserters", True, False)]:
        spec = MacroSpec(spec_variants()["55897a13be6c"].gd, defence=defence, logistics=stage)
        tr, path = _short_trace(tmp_path, spec, hours=0.3, name=f"{stage}_{defence}.jsonl")
        assert tr.spec_fingerprint == spec.fingerprint
        assert _audit_main(path) == 0
        out = capsys.readouterr().out
        assert path.name in out and "items owned or placed beyond start + produced: none" in out
        if stage:
            assert "no .counters.jsonl, so the daemon's scopes were not audited" in out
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


def _counters(t, scope_moved, virtual_scope=VIRTUAL_SCOPE_ALL, path=None):
    return {"format": COUNTERS_FORMAT, "t": t, "virtual_scope": list(virtual_scope),
            "moved": {s: {"inserted": {"iron-plate": n}, "removed": {}} for s, n in scope_moved.items()},
            "path": path or {"iron-plate": {"consumed": 100.0, "daemon_inserted": 90.0, "produced": 110.0, "daemon_removed": 100.0}}}


def _write(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def test_counters_and_jobs_are_parsed_and_malformed_records_are_refused(tmp_path):
    good = [_counters(100.0, {"ingredients": 5}), _counters(200.0, {"ingredients": 9})]
    _write(tmp_path / "c.jsonl", good)
    assert [r["t"] for r in load_counters(tmp_path / "c.jsonl")] == [100.0, 200.0]
    for bad, why in [
        ({**good[0], "format": "x"}, "format"),
        ({**good[0], "virtual_scope": ["no_such_class"]}, "unknown classes"),
        ({**good[0], "moved": {"no_such_scope": {"inserted": {}, "removed": {}}}}, "not a flow scope"),
        ({**good[0], "path": {"iron-plate": {"consumed": 1.0}}}, "expected consumed"),
        ({**good[0], "path": {"iron-plate": {"consumed": -1.0, "daemon_inserted": 0, "produced": 0, "daemon_removed": 0}}}, "negative"),
    ]:
        _write(tmp_path / "bad.jsonl", [bad])
        with pytest.raises(ValueError, match=why):
            load_counters(tmp_path / "bad.jsonl")
    falling = _counters(300.0, {}, path={"iron-plate": {"consumed": 1.0, "daemon_inserted": 1.0, "produced": 1.0, "daemon_removed": 1.0}})
    _write(tmp_path / "bad.jsonl", [good[0], falling])
    with pytest.raises(ValueError, match="falls"):
        load_counters(tmp_path / "bad.jsonl")
    job = {"format": JOBS_FORMAT, "job": 1, "kind": "stone-furnace:iron-plate", "t_start": 0.0, "t_end": 40.0, "ticks": 2400, "placements": 9,
           "removed": 0, "invalid": 1, "items_spent": {"inserter": 2}, "status": "connected", "eta": 0.9}
    _write(tmp_path / "j.jsonl", [job])
    assert load_jobs(tmp_path / "j.jsonl")[0]["status"] == "connected"
    for bad, why in [({**job, "status": "ok"}, "status"), ({k: v for k, v in job.items() if k != "eta"}, "missing"), ({**job, "eta": 7}, "eta")]:
        _write(tmp_path / "j.jsonl", [bad])
        with pytest.raises(ValueError, match=why):
            load_jobs(tmp_path / "j.jsonl")
    assert sidecar_path("runs/play/x.jsonl", ".counters.jsonl").name == "x.counters.jsonl"


def test_the_audit_fails_on_a_seeded_trace_where_the_daemon_moves_items_in_a_real_scope(tmp_path, capsys):
    spec = MacroSpec(MacroSpec().gd, logistics="inserters")
    tr, path = _short_trace(tmp_path, spec, hours=0.3)
    declared_virtual = [s for s in VIRTUAL_SCOPE_ALL if s != "ingredients"]  # ingredient feeding is declared REAL ...
    _write(sidecar_path(path, ".counters.jsonl"), [_counters(100.0, {"fuel": 4}, declared_virtual)])
    assert _audit_main(path) == 0  # ... and the daemon did not touch it: clean
    assert "no item moved in a real scope" in capsys.readouterr().out
    _write(sidecar_path(path, ".counters.jsonl"), [_counters(100.0, {"fuel": 4}, declared_virtual), _counters(200.0, {"fuel": 4, "ingredients": 7}, declared_virtual)])
    assert audit_scopes(load_counters(sidecar_path(path, ".counters.jsonl")))  # ... and now it moved 7 ingredient items
    assert _audit_main(path) == 1
    assert "scope 'ingredients', which is declared real" in capsys.readouterr().out
    assert set(FLOW_SCOPES) < set(VIRTUAL_SCOPE_ALL)
