"""The replacement test of docs/LEARNED_LOGISTICS.md section 3.7.1 (scripts/logi_compare.py), on synthetic job logs: nothing produces learned-piece games yet."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from factorio_rl.spec import MacroSpec
from factorio_rl.trace import AUDIT_REVISION, JOBS_FORMAT_3

_spec = importlib.util.spec_from_file_location("logi_compare", Path(__file__).resolve().parent.parent / "scripts" / "logi_compare.py")
lc = importlib.util.module_from_spec(_spec)
sys.modules["logi_compare"] = lc
_spec.loader.exec_module(lc)

KINDS = ("stone-furnace:iron-plate", "assembling-machine-1:iron-gear-wheel")
MAPS = tuple(range(100, 900, 100))
SCRIPTED = {p: "scripted" for p in ("cells", "short_belts", "long_connect", "poles", "fuel_feed", "site_choice", "trips", "clearing", "turret_placement")}
LEARNED = {**SCRIPTED, "trips": "learned:ab12cd"}  # `trips` has a job-level reliability; `site_choice` and `long_connect` (rule 5) do not
MILESTONES = {"first_lab_running": 1.0, "red_10_per_min": 1.5, "launch": 9.0}


def _game(name, map_, rng, *, p_ok=0.85, ticks=2400.0, spent=4, walk=300, hk=3, pieces=None, eta=(0.90, 0.92), idle=0.10, vshare=0.60, audit="audited",
          jobs_per_game=15, typed=True, policy="scripted", enemies="on", job_eta=(0.85, 1.0), kinds=(0, 1), poisson=False, entities=3.0, survival=8.0,
          milestones=None, refused=5, fingerprint="55897a13be6c", step="R3"):
    jobs = []
    for i in range(jobs_per_game):
        ok = rng.random() < p_ok
        j = {"format": JOBS_FORMAT_3, "job": i, "kind": KINDS[kinds[i % len(kinds)]], "t_start": 0.0, "t_end": 1.0,
             "ticks": float(ticks * (1 + 0.05 * rng.standard_normal()) * (1.3 if kinds[i % len(kinds)] else 1.0)),
             "status": "connected" if ok else "failed", "job_eta": float(rng.uniform(*job_eta)) if ok else 0.3,
             "items_spent": {"inserter": int(rng.poisson(spent)) if poisson else spent}, "walk_ticks": walk}
        if typed:
            j["job_type"] = "build"
        jobs.append(j)
    if typed:
        jobs += [{**jobs[0], "job": 100 + i, "job_type": ("haul", "refuel", "rebuild")[i % 3], "ticks": 500.0, "walk_ticks": 200, "status": "connected", "job_eta": 0.9}
                 for i in range(hk)]
    return {"name": name, "map": map_, "enemies": enemies, "policy": policy, "pieces": dict(pieces or SCRIPTED), "jobs": jobs, "game_ticks": 3.6e5,
            "factory_eta": {"w600": eta[0], "w3600": eta[1]}, "idle": {"no_ingredients": idle, "output_full": 0.02}, "virtual_share": vshare, "audit": audit, "rules_version": 2, "audit_revision": AUDIT_REVISION,
            "fingerprint": fingerprint, "executor_step": step, "caps_off": False, "no_repairs": False, "entities_per_pack": entities, "survival_h": survival,
            "milestones": dict(milestones or MILESTONES), "builds_refused": {"builds": 100, "refused": refused}}


def _sets(script_kw=None, learned_kw=None, maps=MAPS, games=2, seed=0, piece="trips"):
    rng = np.random.default_rng(seed)
    s = [_game(f"s{m}_{g}", m, rng, **(script_kw or {})) for m in maps for g in range(games)]
    rng = np.random.default_rng(seed + 1)
    l = [_game(f"l{m}_{g}", m, rng, **{"pieces": {**SCRIPTED, piece: "learned:ab12cd"}, **(learned_kw or {})}) for m in maps for g in range(games)]
    return s, l


RULE = lc.Rule(boots=400, min_jobs=200)  # the same rule with fewer replicates (the tests run in seconds) and the floor of 200 jobs these small games meet; the rule's own floor is 800 (the ledger decision of 2026-12-03: ``test_a7_the_floor_is_800_jobs``)


def test_the_rules_numbers_are_parameters_with_the_designed_defaults():
    r = lc.Rule()
    assert (r.min_jobs, r.min_maps, r.min_games, r.margin, r.wilson_margin, r.cost_margin, r.eta_floor, r.conf) == (800, 8, 2, 0.05, 0.02, 0.20, 0.1, 0.95)
    assert (r.spent_tol, r.failed_tol, r.job_eta_floor, r.spread_k) == (1.05, 0.02, 0.05, 1.0)
    s, l = _sets(maps=MAPS[:4])
    assert lc.compare_sets(s, l, "trips", RULE)["verdict"] == "no verdict"  # 4 maps
    assert lc.compare_sets(s, l, "trips", lc.Rule(boots=200, min_maps=4, min_jobs=100))["verdict"] != "no verdict"  # the floor is the parameter's
    assert lc.wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-3) and lc.wilson(0, 0) is None


def test_a_clearly_better_learned_piece_wins_and_says_why():
    s, l = _sets({"p_ok": 0.80, "ticks": 2400.0}, {"p_ok": 0.97, "ticks": 2000.0})
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "win", res["reasons"]
    assert any("reliability difference" in x for x in res["reasons"]) and any("ticks difference" in x for x in res["reasons"])
    assert res["reliability"]["diff"] > 0.1 and res["reliability"]["diff_ci"][0] > 0
    assert res["cost"]["diff_ticks"] < 0 and res["cost"]["diff_ci"][1] < 0 and res["cost"]["pairs"] == 16  # 8 maps x 2 job kinds
    assert all(g["ok"] for g in res["guards"])
    assert res["rests_on"]["script"]["games"] == 16 and res["rests_on"]["script"]["jobs"] == 16 * 15 and res["rests_on"]["script"]["maps"] == [str(m) for m in MAPS]
    text = lc.format_compare(res)
    assert "VERDICT: WIN" in text and "16 games on 8 maps" in text and "240 jobs" in text and "Wilson" in text


def test_an_executor_that_is_merely_as_good_is_not_a_win_it_is_a_candidate_at_best():
    s, l = _sets({"p_ok": 0.85}, {"p_ok": 0.85}, seed=3)
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and res["reliability"]["diff_ci"][0] < 0 < res["reliability"]["diff_ci"][1]
    assert "wilson_form_ok" in res["reliability"] and "secondary, the earlier form" in lc.format_compare(res)  # the old form is still printed
    s, l = _sets({"p_ok": 1.0}, {"p_ok": 1.0}, seed=3)
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and "superior on none" in res["reasons"][0] and "candidate" in res["reasons"][0]
    assert res["reliability"]["noninferior"] and res["reliability"]["diff"] == 0.0


def test_a_worse_learned_piece_does_not_win_and_the_reason_names_the_failed_conditions():
    s, l = _sets({"p_ok": 0.90, "ticks": 2400.0}, {"p_ok": 0.70, "ticks": 3300.0})
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and not res["reliability"]["noninferior"]
    joined = " ".join(res["reasons"])
    assert "reliability: the lower bound of the difference" in joined and "cost: the upper bound of the paired ticks difference" in joined
    assert "share of failed jobs" in joined  # the guard fails with it


def test_under_the_floor_there_is_no_verdict_whatever_the_numbers_say():
    s, l = _sets({"p_ok": 0.7}, {"p_ok": 0.99}, maps=MAPS[:2], games=1)  # 2 maps, 1 game each, 30 jobs: a huge difference on far too little
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no verdict"
    text = " | ".join(res["reasons"])
    assert "not enough jobs: 30 jobs for the script executor" in text and "not enough maps: 2" in text and "not enough games" in text
    assert "The figures below rest on too little for a verdict" in lc.format_compare(res)
    s, l = _sets()
    l[0]["enemies"] = "off"
    assert any("enemies are not 'on'" in x for x in lc.compare_sets(s, l, "trips", RULE)["reasons"])
    l[0]["enemies"], l[1]["policy"] = "on", "learned-strategist"
    assert any("strategist is not fixed" in x for x in lc.compare_sets(s, l, "trips", RULE)["reasons"])
    s, l = _sets()
    l[3]["map"] = 999  # the sets are not on the same maps
    assert any("not on the same maps" in x for x in lc.compare_sets(s, l, "trips", RULE)["reasons"])

def test_the_piece_table_must_differ_in_exactly_the_piece_under_test():
    s, l = _sets({"p_ok": 0.8}, {"p_ok": 0.97})
    assert lc.compare_sets(s, l, "clearing", RULE)["verdict"] == "no verdict"  # 'clearing' is scripted in both: nothing was replaced
    both = [{**g, "pieces": {**LEARNED, "clearing": "learned:ee"}} for g in l]
    assert any("more than one piece" in x for x in lc.compare_sets(s, both, "trips", RULE)["reasons"])  # two rows moved: not attributable
    unrec = [{**g, "pieces": None} for g in l]
    assert any("piece table is not recorded" in x for x in lc.compare_sets(s, unrec, "trips", RULE)["reasons"])
    mixed = [dict(g) for g in l]
    mixed[0]["pieces"] = {**LEARNED, "trips": "learned:other"}
    assert any("do not share one piece table" in x for x in lc.compare_sets(s, mixed, "trips", RULE)["reasons"])
    # both sets must be the same game: spec, executor step, caps and repairs settings
    for field, val in (("fingerprint", "cf2b31eaa26b"), ("spec_flags", {"remove": True}), ("executor_step", "R4"), ("caps_off", True), ("no_repairs", True)):
        other = [{**g, field: val} for g in l]
        res = lc.compare_sets(s, other, "trips", RULE)
        assert res["verdict"] == "no verdict" and any(f"do not share {field}" in x for x in res["reasons"]), field
    # the audit rule sets: a set with a version 1 game (no consumption statistic), or two sets of different versions, gives no verdict
    for vs, vl in ((1, 1), (1, 2), (2, 1)):
        res = lc.compare_sets([{**g, "rules_version": vs} for g in s], [{**g, "rules_version": vl} for g in l], "trips", RULE)
        assert res["verdict"] == "no verdict" and any("audit rule sets" in x for x in res["reasons"]), (vs, vl)


def test_each_guard_can_stop_a_win_that_the_primary_measures_would_give():
    better = {"p_ok": 0.97, "ticks": 2000.0}
    s, _ = _sets({"p_ok": 0.80})
    cases = {
        "items_spent per job": {"spent": 9},
        "builder busy share": {"hk": 40},
        "housekeeping ticks": {"hk": 40},
        "mean job_eta of connected jobs": {"job_eta": (0.80, 0.84)},
        "share of refused builds": {"refused": 30},
        "entities per pack": {"entities": 9.0},
        "factory_eta, 10 min windows": {"eta": (0.5, 0.92)},
        "factory_eta, 1 h windows": {"eta": (0.90, 0.5)},
        "idle by cause: no_ingredients": {"idle": 0.4},
        "survival hours": {"survival": 2.0},
        "hours to launch": {"milestones": {**MILESTONES, "launch": 15.0}},
        "hours to first_lab_running": {"milestones": {**MILESTONES, "first_lab_running": None}},  # reached less often
        "virtual share": {"vshare": 0.9},
        "audit": {"audit": "failed"},
    }
    for name, kw in cases.items():
        _, l = _sets({"p_ok": 0.80}, {**better, **kw})
        res = lc.compare_sets(s, l, "trips", RULE)
        assert res["verdict"] == "no win" and any(name in x for x in res["reasons"]), (name, res["reasons"])
    _, ok = _sets({"p_ok": 0.80}, better)
    assert lc.compare_sets(s, ok, "trips", RULE)["verdict"] == "win"  # the control: without the guard breach the same games win
    # a guard that cannot be measured blocks the win: a /2 job log has no job types, so the housekeeping ticks do not exist
    s2, l2 = _sets({"p_ok": 0.80, "typed": False}, {**better, "typed": False})
    res = lc.compare_sets(s2, l2, "trips", RULE)
    assert res["verdict"] == "no win" and any("'housekeeping ticks per game' not measured" in x for x in res["reasons"])
    s3, l3 = _sets({"p_ok": 0.80}, better)
    for g in s3 + l3:
        g["builds_refused"] = None  # the executor has not written `refused` yet
    assert any("'share of refused builds' not measured" in x for x in lc.compare_sets(s3, l3, "trips", RULE)["reasons"])


def test_a_learned_piece_that_never_logs_the_hard_kind_is_not_a_win():
    """The reviewer's set A: it got WIN with 8 of 16 (map, kind) cells left out.  A cell the script has and the learned set lacks is a failure."""
    s, l = _sets({"p_ok": 0.80, "ticks": 2400.0}, {"p_ok": 0.97, "ticks": 2000.0, "kinds": (0,)})  # the learned games log only the easy kind
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and res["cost"]["cells_missing_learned"] == 8 and res["cost"]["script_cells"] == 16 and res["cost"]["pairs"] == 8
    assert any("8 of 16 (map, job kind) cells the script has" in x for x in res["reasons"])
    assert "8 of the script's 16 cells missing in the learned set" in lc.format_compare(res)


def test_weaker_cells_with_a_little_less_eta_are_not_a_win_the_job_eta_guard_sees_them():
    """The reviewer's set B: job_eta 0.81 against ~0.93 (still counted reliable above 0.8) and factory_eta 0.09 lower (inside the 0.1 floor) got WIN."""
    s, l = _sets({"p_ok": 0.80, "ticks": 2400.0}, {"p_ok": 0.97, "ticks": 2000.0, "job_eta": (0.805, 0.815), "eta": (0.81, 0.83)})
    res = lc.compare_sets(s, l, "trips", RULE)
    assert res["verdict"] == "no win" and any("mean job_eta of connected jobs" in x for x in res["reasons"])
    assert all(g["ok"] for g in res["guards"] if g["name"].startswith("factory_eta"))  # the factory_eta floor alone let it through


def test_poisson_noise_in_items_spent_does_not_block_a_clearly_better_piece():
    """A strict 'not higher' guard blocked a clearly better piece in 13 of 20 seeds on noise alone; the tolerance is 1.05 of the script's."""
    wins = strict = 0
    for seed in range(10):
        s, l = _sets({"p_ok": 0.80, "poisson": True}, {"p_ok": 0.97, "ticks": 2000.0, "poisson": True}, seed=seed)
        res = lc.compare_sets(s, l, "trips", RULE)
        row = next(g for g in res["guards"] if g["name"] == "items_spent per job")
        strict += row["learned"] <= row["script"]
        wins += res["verdict"] == "win"
        assert res["verdict"] == "win" or any("items_spent per job" in x for x in res["reasons"]) is (row["learned"] > 1.05 * row["script"]), seed
    assert wins >= 7 and strict <= 6  # strict would have passed at most 6 of 10 (about half, by noise); the tolerance passes 7 or more


def test_a_rule_5_piece_is_judged_by_the_guards_and_entities_per_pack_not_job_reliability():
    s, l = _sets({"p_ok": 0.85}, {"p_ok": 0.85, "entities": 2.0}, seed=2, piece="site_choice")
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "win" and res["rule5"] and "entities per pack" in res["reasons"][0] and "Rule 5" in lc.format_compare(res)
    s, l = _sets({"p_ok": 0.85}, {"p_ok": 0.85}, seed=2, piece="site_choice")
    res = lc.compare_sets(s, l, "site_choice", RULE)
    assert res["verdict"] == "no win" and "candidate" in res["reasons"][0] and "rule 5" in res["reasons"][0]
    # the job-level conditions are not used: a piece with a poor reliability difference fails on the guard (failed jobs), not on 'reliability:'
    s, l = _sets({"p_ok": 0.85}, {"p_ok": 0.60, "entities": 2.0}, seed=2, piece="site_choice")
    joined = " ".join(lc.compare_sets(s, l, "site_choice", RULE)["reasons"])
    assert "reliability: the lower bound" not in joined and "share of failed jobs" in joined


def test_the_bootstrap_is_seeded_and_the_interval_is_over_games():
    s, l = _sets({"p_ok": 0.80}, {"p_ok": 0.90}, seed=5)
    a, b = lc.compare_sets(s, l, "trips", RULE), lc.compare_sets(s, l, "trips", RULE)
    assert a["reliability"]["diff_ci"] == b["reliability"]["diff_ci"] and a["cost"]["diff_ci"] == b["cost"]["diff_ci"]
    c = lc.compare_sets(s, l, "trips", lc.Rule(boots=400, seed=7))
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
    # pairs: (map 1, a): 80 - 100 = -20 (the median ignores the 900); (map 2, a): 250 - 200 = +50; c only by the learned executor, b only by the script
    assert got[0] == pytest.approx(15.0) and got[1] == pytest.approx(150.0) and got[2] == 2
    assert got[3] == 1 and got[4] == 1  # c: only the learned executor built it (left out); b: only the script did (MISSING, which fails the test)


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
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", "--piece", "trips", "--script", str(tmp_path / "none.jsonl"), "--learned", str(tmp_path / "none2.jsonl")])
    assert lc.main() == 2 and "REFUSED" in capsys.readouterr().err
    s, l = _sets({"p_ok": 0.8}, {"p_ok": 0.97})
    monkeypatch.setattr(lc, "load_for_compare", lambda p: (s if Path(p).parent.name == "script" else l)[int(Path(p).stem)])
    out = tmp_path / "res.json"
    args = ["--piece", "trips", "--script", *[str(tmp_path / "script" / f"{i}.jsonl") for i in range(16)],
            "--learned", *[str(tmp_path / "learned" / f"{i}.jsonl") for i in range(16)], "--boots", "300", "--min-jobs", "200", "--json", str(out)]
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", *args])
    assert lc.main() == 0 and "VERDICT: WIN" in capsys.readouterr().out and json.loads(out.read_text())["verdict"] == "win"
    monkeypatch.setattr(sys, "argv", ["logi_compare.py", *args, "--min-maps", "9"])
    assert lc.main() == 3  # no verdict

def test_a5_the_virtual_share_guard_is_a_non_inferiority_check_with_the_spread_between_seeds():
    """Fifth review A5 and its review (fix 6): the guard compared with script + residual (0.25) and could not fail on shares of 0.85 to 0.98; its tolerance is now the honest spread
    between seeds of games of the length (0.01 for 8 h games: measured, ``VIRTUAL_SPREAD_FLOOR``), so a learned share higher by more than that fails.  It is NOT a forgery check (a forger
    lowers the learned share): a LOWER learned share passes and is never support."""
    better = {"p_ok": 0.97, "ticks": 2000.0}
    for sv, bad, good in ((0.85, 0.89, 0.855), (0.90, 0.99, 0.905), (0.98, 0.995, 0.985)):
        s, _ = _sets({"p_ok": 0.80, "vshare": sv})
        for g in s:
            g["game_hours"] = 8.0
        rows = {}
        for label, v in (("bad", bad), ("good", good)):
            _, l = _sets({"p_ok": 0.80, "vshare": sv}, {**better, "vshare": v})
            for g in l:
                g["game_hours"] = 8.0
            res = lc.compare_sets(s, l, "trips", RULE)
            row = next(r for r in res["guards"] if r["name"] == "virtual share")
            rows[label] = (row, res)
        assert rows["good"][0]["ok"] is True and rows["good"][1]["verdict"] == "win", (sv, rows["good"][1]["reasons"])
        assert rows["good"][0]["limit"] == pytest.approx(sv + 0.01) and "no evidence either way" in rows["good"][0]["note"]
        assert rows["bad"][0]["ok"] is False and rows["bad"][0]["limit"] < 1.0, (sv, rows["bad"][0])
        assert rows["bad"][1]["verdict"] == "no win"
    assert lc.virtual_spread([{"game_hours": 1.0}], [0.9, 0.9], 1.0) == 0.05 and lc.virtual_spread([{"game_hours": 8.0}], [0.9], 1.0) == 0.01  # the length class
    assert lc.virtual_spread([{"game_hours": 8.0}], [0.80, 0.90, 1.00], 1.0) > 0.05  # the script's own spread, when it is wider than the floor
