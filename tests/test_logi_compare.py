"""The replacement test of docs/LEARNED_LOGISTICS.md section 3.7.1 (scripts/logi_compare.py), on synthetic job logs: nothing produces learned-piece games yet."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from factorio_rl.spec import MacroSpec
from factorio_rl.trace import JOBS_FORMAT_3

_spec = importlib.util.spec_from_file_location("logi_compare", Path(__file__).resolve().parent.parent / "scripts" / "logi_compare.py")
lc = importlib.util.module_from_spec(_spec)
sys.modules["logi_compare"] = lc
_spec.loader.exec_module(lc)

KINDS = ("stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel")
MAPS = tuple(range(100, 900, 100))
SCRIPTED = {p: "scripted" for p in ("cells", "short_belts", "long_connect", "poles", "fuel_feed", "site_choice", "trips", "clearing", "turret_placement")}
LEARNED = {**SCRIPTED, "site_choice": "learned:ab12cd"}


def _game(name, map_, rng, *, p_ok=0.85, ticks=2400.0, spent=4, walk=300, hk=3, pieces=None, eta=(0.90, 0.92), idle=0.10, vshare=0.60, audit="audited",
          jobs_per_game=15, typed=True, policy="scripted", enemies="on"):
    jobs = []
    for i in range(jobs_per_game):
        ok = rng.random() < p_ok
        j = {"format": JOBS_FORMAT_3, "job": i, "kind": KINDS[i % 2], "t_start": 0.0, "t_end": 1.0, "ticks": float(ticks * (1 + 0.05 * rng.standard_normal()) * (1.3 if i % 2 else 1.0)),
             "status": "connected" if ok else "failed", "job_eta": float(rng.uniform(0.85, 1.0)) if ok else 0.3,
             "items_spent": {"inserter": spent}, "walk_ticks": walk}
        if typed:
            j["job_type"] = "build"
        jobs.append(j)
    if typed:
        jobs += [{**jobs[0], "job": 100 + i, "job_type": "haul" if i % 2 else "refuel", "ticks": 500.0, "walk_ticks": 200, "status": "connected", "job_eta": 0.9} for i in range(hk)]
    return {"name": name, "map": map_, "enemies": enemies, "policy": policy, "pieces": dict(pieces or SCRIPTED), "jobs": jobs, "game_ticks": 3.6e5,
            "factory_eta": {"w600": eta[0], "w3600": eta[1]}, "idle": {"no_ingredients": idle, "output_full": 0.02}, "virtual_share": vshare, "audit": audit}


def _sets(script_kw=None, learned_kw=None, maps=MAPS, games=2, seed=0):
    rng = np.random.default_rng(seed)
    s = [_game(f"s{m}_{g}", m, rng, **(script_kw or {})) for m in maps for g in range(games)]
    rng = np.random.default_rng(seed + 1)
    l = [_game(f"l{m}_{g}", m, rng, **{"pieces": LEARNED, **(learned_kw or {})}) for m in maps for g in range(games)]
    return s, l


RULE = lc.Rule(boots=400)  # the same rule with fewer replicates (the tests run in seconds); every other number is the rule's


def test_the_rules_numbers_are_parameters_with_the_designed_defaults():
    r = lc.Rule()
    assert (r.min_jobs, r.min_maps, r.min_games, r.margin, r.cost_margin, r.eta_floor, r.conf) == (200, 8, 2, 0.02, 0.20, 0.1, 0.95)
    s, l = _sets(maps=MAPS[:4])
    assert lc.compare_sets(s, l, "site_choice", RULE)["verdict"] == "no verdict"  # 4 maps
    assert lc.compare_sets(s, l, "site_choice", lc.Rule(boots=200, min_maps=4, min_jobs=100))["verdict"] != "no verdict"  # the floor is the parameter's
    assert lc.wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-3) and lc.wilson(0, 0) is None


def test_a_clearly_better_learned_piece_wins_and_says_why():
    s, l = _sets({"p_ok": 0.80, "ticks": 2400.0}, {"p_ok": 0.97, "ticks": 2000.0})
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "win", res["reasons"]
    assert any("reliability difference" in x for x in res["reasons"]) and any("ticks difference" in x for x in res["reasons"])
    assert res["reliability"]["diff"] > 0.1 and res["reliability"]["diff_ci"][0] > 0
    assert res["cost"]["diff_ticks"] < 0 and res["cost"]["diff_ci"][1] < 0 and res["cost"]["pairs"] == 16  # 8 maps x 2 job kinds
    assert all(g["ok"] for g in res["guards"])
    assert res["rests_on"]["script"]["games"] == 16 and res["rests_on"]["script"]["jobs"] == 16 * 15 and res["rests_on"]["script"]["maps"] == [str(m) for m in MAPS]
    text = lc.format_compare(res)
    assert "VERDICT: WIN" in text and "16 games on 8 maps" in text and "240 jobs" in text and "Wilson" in text


def test_an_executor_that_is_merely_as_good_is_not_a_win_and_at_240_jobs_the_margin_is_close_to_a_superiority_test():
    # the rule's own remark (3.7.1 rule 7): at 200 jobs the margin 0.02 is close to a superiority test when the script's reliability is near 1.  At 0.85 an
    # EQUAL learned piece fails non-inferiority, because its Wilson lower bound is a few points under its own point estimate
    s, l = _sets({"p_ok": 0.85}, {"p_ok": 0.85}, seed=3)
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "no win" and "reliability: the learned Wilson lower bound" in " ".join(res["reasons"])
    # at reliability 1 the same 240 jobs are non-inferior (Wilson lower bound 0.984 >= 1 - 0.02) and superior on nothing: a candidate, which replaces nothing
    s, l = _sets({"p_ok": 1.0}, {"p_ok": 1.0}, seed=3)
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "no win" and "superior on none" in res["reasons"][0] and "candidate" in res["reasons"][0]
    assert res["reliability"]["diff"] == 0.0 and res["reliability"]["diff_ci"][0] <= 0.0 <= res["reliability"]["diff_ci"][1]


def test_a_worse_learned_piece_does_not_win_and_the_reason_names_the_failed_conditions():
    s, l = _sets({"p_ok": 0.90, "ticks": 2400.0}, {"p_ok": 0.70, "ticks": 3300.0})
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "no win"
    joined = " ".join(res["reasons"])
    assert "reliability: the learned Wilson lower bound" in joined and "cost: the upper bound of the paired ticks difference" in joined
    assert "share of failed jobs" in joined  # the guard fails with it


def test_under_the_floor_there_is_no_verdict_whatever_the_numbers_say():
    s, l = _sets({"p_ok": 0.7}, {"p_ok": 0.99}, maps=MAPS[:2], games=1)  # 2 maps, 1 game each, 30 jobs: a huge difference on far too little
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "no verdict"
    text = " | ".join(res["reasons"])
    assert "not enough jobs: 30 jobs for the script executor" in text and "not enough maps: 2" in text and "not enough games" in text
    assert "The figures below rest on too little for a verdict" in lc.format_compare(res)
    s, l = _sets()
    l[0]["enemies"] = "off"
    assert any("enemies are not 'on'" in x for x in lc.compare_sets(s, l, "site_choice", RULE)["reasons"])
    l[0]["enemies"], l[1]["policy"] = "on", "learned-strategist"
    assert any("strategist is not fixed" in x for x in lc.compare_sets(s, l, "site_choice", RULE)["reasons"])
    s, l = _sets()
    l[3]["map"] = 999  # the sets are not on the same maps
    assert any("not on the same maps" in x for x in lc.compare_sets(s, l, "site_choice", RULE)["reasons"])

def test_the_piece_table_must_differ_in_exactly_the_piece_under_test():
    s, l = _sets({"p_ok": 0.8}, {"p_ok": 0.97})
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] == "no verdict"  # 'trips' is scripted in both: nothing was replaced
    both = [{**g, "pieces": {**LEARNED, "trips": "learned:ee"}} for g in l]
    assert any("more than one piece" in x for x in lc.compare_sets(s, both, "site_choice", RULE)["reasons"])  # two rows moved: not attributable
    unrec = [{**g, "pieces": None} for g in l]
    assert any("piece table is not recorded" in x for x in lc.compare_sets(s, unrec, "site_choice", RULE)["reasons"])
    mixed = [dict(g) for g in l]
    mixed[0]["pieces"] = {**LEARNED, "site_choice": "learned:other"}
    assert any("do not share one piece table" in x for x in lc.compare_sets(s, mixed, "site_choice", RULE)["reasons"])


def test_each_guard_can_stop_a_win_that_the_primary_measures_would_give():
    better = {"p_ok": 0.97, "ticks": 2000.0}
    s, _ = _sets({"p_ok": 0.80})
    cases = {
        "items_spent per job": {"spent": 9},
        "courier busy share": {"walk": 900, "hk": 40},
        "housekeeping ticks": {"hk": 40},
        "factory_eta, 10 min windows": {"eta": (0.5, 0.92)},
        "factory_eta, 1 h windows": {"eta": (0.90, 0.5)},
        "idle by cause: no_ingredients": {"idle": 0.4},
        "virtual share": {"vshare": 0.9},
        "audit": {"audit": "failed"},
    }
    for name, kw in cases.items():
        _, l = _sets({"p_ok": 0.80}, {**better, **kw})
        res = lc.compare_sets(s, l, "site_choice", RULE)
        assert res["verdict"] == "no win" and any(name in x for x in res["reasons"]), (name, res["reasons"])
    _, ok = _sets({"p_ok": 0.80}, better)
    assert lc.compare_sets(s, ok, "site_choice", RULE)["verdict"] == "win"  # the control: without the guard breach the same games win
    # a guard that cannot be measured blocks the win: a /2 job log has no job types, so the courier's figures do not exist
    s2, l2 = _sets({"p_ok": 0.80, "typed": False}, {**better, "typed": False})
    res = lc.compare_sets(s2, l2, "site_choice", RULE)
    assert res["verdict"] == "no win" and any("'courier busy share' not measured" in x for x in res["reasons"])


def test_the_bootstrap_is_seeded_and_the_interval_is_over_games():
    s, l = _sets({"p_ok": 0.80}, {"p_ok": 0.90}, seed=5)
    a, b = lc.compare_sets(s, l, "site_choice", RULE), lc.compare_sets(s, l, "site_choice", RULE)
    assert a["reliability"]["diff_ci"] == b["reliability"]["diff_ci"] and a["cost"]["diff_ci"] == b["cost"]["diff_ci"]
    c = lc.compare_sets(s, l, "site_choice", lc.Rule(boots=400, seed=7))
    assert c["reliability"]["diff_ci"] != a["reliability"]["diff_ci"]
    # the bootstrap draws maps and then games: even ONE game per map (no game-level spread inside a map) gives an interval, from the variation between maps
    s1, l1 = _sets({"p_ok": 0.80, "jobs_per_game": 30}, {"p_ok": 0.90, "jobs_per_game": 30}, games=1, seed=5)
    r1 = lc.reliability_difference(s1, l1, RULE)
    assert r1["script_jobs"] == 240 and r1["diff_ci"][1] - r1["diff_ci"][0] > 0.02


def test_paired_cost_uses_the_median_per_map_and_job_kind_and_leaves_out_unpaired_cells():
    def g(name, m, kind_ticks):
        jobs = [{"kind": k, "ticks": t, "status": "connected", "job_eta": 0.9, "items_spent": {}, "walk_ticks": 0, "job_type": "build"} for k, ts in kind_ticks.items() for t in ts]
        return {"name": name, "map": m, "jobs": jobs}
    s = [g("s1", 1, {"a": [100, 100, 900], "b": [50]}), g("s2", 2, {"a": [200, 200, 200]})]
    l = [g("l1", 1, {"a": [80, 80, 80], "c": [10]}), g("l2", 2, {"a": [250, 250, 250]})]
    got = lc._paired(lc._blocks(s, l), lc.Rule())
    # pairs: (map 1, a): 80 - 100 = -20 (the median ignores the 900); (map 2, a): 250 - 200 = +50; b and c are built by one executor only
    assert got[0] == pytest.approx(15.0) and got[1] == pytest.approx(150.0) and got[2] == 2 and got[3] == 2


def test_load_for_compare_reads_a_trace_with_its_job_log_and_run_settings(tmp_path):
    from test_logi_eval import _game as sim_game
    tr = sim_game(MacroSpec(), 0.3)
    p = tmp_path / "g.jsonl"
    tr.save(p)
    (tmp_path / "g.logi.json").write_text(json.dumps({"exit": 0, "enemies": True, "executor_step": "R3", "pieces": LEARNED}))
    job = {"format": JOBS_FORMAT_3, "job": 1, "kind": "stone-furnace:iron-plate", "t_start": 0.0, "t_end": 40.0, "ticks": 2400, "placements": 9, "removed": 0, "invalid": 0,
           "items_spent": {"inserter": 2}, "status": "connected", "job_eta": 0.9, "anchor": [1, 2], "anchor_dist": 3.0, "store_dist": 4.0, "machines_at_start": 3,
           "walk_ticks": 600, "walk_tiles": 9.0, "trips": 1, "clearing": {"trees": 0, "rocks": 0}, "skill_hash": "oracle", "window": 14, "level": 4,
           "fail_reason": None, "flow": 0.8, "ideal": 0.9, "job_type": "build"}
    (tmp_path / "g.jobs.jsonl").write_text(json.dumps(job) + "\n")
    g = lc.load_for_compare(p)
    assert g["enemies"] == "on" and g["pieces"] == LEARNED and g["policy"] == "scripted" and len(g["jobs"]) == 1 and g["jobs"][0]["job_type"] == "build"
    assert g["game_ticks"] == pytest.approx(tr.steps[-1]["after"]["t"] * 60.0) and g["audit"] == "not applicable"
    assert g["factory_eta"] is None or set(g["factory_eta"]) == {"w600", "w3600"}


def test_the_script_refuses_an_unreadable_set_and_gives_exit_codes_by_verdict(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", "--piece", "site_choice", "--script", str(tmp_path / "none.jsonl"), "--learned", str(tmp_path / "none2.jsonl")])
    assert lc.main() == 2 and "REFUSED" in capsys.readouterr().err
    s, l = _sets({"p_ok": 0.8}, {"p_ok": 0.97})
    monkeypatch.setattr(lc, "load_for_compare", lambda p: (s if Path(p).parent.name == "script" else l)[int(Path(p).stem)])
    out = tmp_path / "res.json"
    args = ["--piece", "site_choice", "--script", *[str(tmp_path / "script" / f"{i}.jsonl") for i in range(16)],
            "--learned", *[str(tmp_path / "learned" / f"{i}.jsonl") for i in range(16)], "--boots", "300", "--json", str(out)]
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", *args])
    assert lc.main() == 0 and "VERDICT: WIN" in capsys.readouterr().out and json.loads(out.read_text())["verdict"] == "win"
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", *args, "--min-maps", "9"])
    assert lc.main() == 3  # no verdict