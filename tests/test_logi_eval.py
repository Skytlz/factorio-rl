"""scripts/logi_eval.py on synthetic records and short simulator games (pure: no Factorio, no FactorioInstance)."""
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl import flow
from factorio_rl.baselines.scripted import ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim.factory_sim import FactorySim
from factorio_rl.spec import MacroCodec, MacroSpec
from factorio_rl.trace import COUNTERS_FORMAT, JOBS_FORMAT, VIRTUAL_SCOPE_ALL, Trace, record_episode

from test_macro_vec import FakeBackend

_spec = importlib.util.spec_from_file_location("logi_eval", Path(__file__).resolve().parent.parent / "scripts" / "logi_eval.py")
le = importlib.util.module_from_spec(_spec)
sys.modules["logi_eval"] = le
_spec.loader.exec_module(le)

SPEC = MacroSpec()
le.research_rate, le.rocket_part_rate = flow.research_rate, flow.rocket_part_rate  # (the script imports them from the shared module)


def _game(spec, hours, seed=0, defence_free=True):
    codec = MacroCodec(spec)
    env = MacroVecEnv(FactorySim(spec, 1, "cpu", None, seed=seed), codec, EnvConfig(max_game_seconds=hours * 3600.0, max_steps=10**6))
    strat = ScriptedStrategist(spec)
    return record_episode(env, lambda raw, mask, obs: strat.act(raw, mask), backend_name="sim", meta={"policy": "scripted", "seed": seed, "max_hours": hours})


@pytest.fixture(scope="module")
def game():
    return _game(SPEC, 2.0)


def test_the_numbers_of_design_7_2_come_out_of_a_trace(game):
    """hours to launch and machines are what scripts/eval_real.py tabulates from the same trace (DESIGN.md section 7.2)."""
    res = le.evaluate_trace(game, SPEC, with_eta=False)
    end, last_full = game.steps[-1]["after"], game.steps[-2]["after"]
    assert res["header"]["game_hours"] == round(end["t"] / 3600.0, 3)
    assert res["marks"]["end"]["machines"] == int(sum(last_full["machines"].values()))
    assert res["marks"]["end"]["techs"] == len(end["techs"]) and res["header"]["decisions"] == len(game.steps)
    assert res["header"]["ended_by"].startswith("hour cap (2 h)") and res["launch_rate"] == {"launched": 0, "games": 1}
    assert res["header"]["point_result"] == "one game; not a rate"


def test_hours_to_launch_from_a_launch():
    codec = MacroCodec(SPEC)

    def policy(raw, mask, obs):
        a = torch.full((raw.batch,), SPEC.A_WAIT_LONG)
        return torch.where(mask[:, SPEC.A_LAUNCH], torch.full_like(a, SPEC.A_LAUNCH), a)

    env = MacroVecEnv(FakeBackend(codec, 1), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    tr = record_episode(env, policy, backend_name="fake", meta={"seed": 1})
    res = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert res["milestones_h"]["launch"] == round(121.0 / 3600.0, 3) and res["header"]["ended_by"] == "launch"
    assert res["marks"]["14h"]["launched"] is True and res["marks"]["14h"]["reached"] is False  # launched by the mark, which the game never reached
    assert res["marks"]["end"]["launched"] is True


def test_milestones_are_ordered_and_read_from_the_trace(game):
    ms = le.evaluate_trace(game, SPEC, with_eta=False)["milestones_h"]
    assert ms["first_lab_running"] is not None and ms["red_10_per_min"] is not None
    assert ms["first_lab_running"] <= ms["red_10_per_min"]
    assert ms["launch"] is None and ms["first_rocket_part"] is None  # nothing launched in 2 game hours
    assert ms["red_60_per_min"] is None or ms["red_60_per_min"] >= ms["red_10_per_min"]


def test_what_cannot_be_measured_today_says_so_and_is_never_a_zero(game):
    res = le.evaluate_trace(game, SPEC, with_eta=False)
    assert res["virtual_share"] == "not measured" and res["virtual_share_at_marks"] == "not measured"
    assert res["skill_reliability"]["value"] == "not measured"
    assert res["idle_machines"]["by_cause"] == "not measured" and res["footprint"]["base_extent"] == "not measured"
    assert res["losses"]["rebuilt"] == "not measured" and res["factory_eta"] == "not measured" and res["mix_eta"] == "not measured"
    assert res["header"]["virtual_scope"] == list(VIRTUAL_SCOPE_ALL) and "assumed" in res["header"]["virtual_scope_source"]
    text = le.format_results([{**res, "trace": "x.jsonl"}])
    assert "not measured" in text and "NOT an unassisted win" in text and "ONE game" in text


def test_the_flow_model_is_the_machine_counts_with_perfect_logistics():
    k = SPEC.kind_index
    n = np.zeros(SPEC.n_kinds)
    n[k["electric-mining-drill:iron-ore"]] = 3
    n[k["stone-furnace:iron-plate"]] = 100  # plenty of furnaces: the ore is the limit
    ore = 3 * float(SPEC.kind_rate[k["electric-mining-drill:iron-ore"]]) * float(SPEC.kind_out[k["electric-mining-drill:iron-ore"], SPEC.item_index["iron-ore"]])
    plate_per_ore = float(SPEC.kind_out[k["stone-furnace:iron-plate"], SPEC.item_index["iron-plate"]] / SPEC.kind_in[k["stone-furnace:iron-plate"], SPEC.item_index["iron-ore"]])
    got = le.ideal_rates(SPEC, n, ["iron-plate", "automation-science-pack"])
    assert got["iron-plate"] == pytest.approx(ore * plate_per_ore, rel=1e-6)
    assert got["automation-science-pack"] == 0.0  # no assembler for it: nothing
    n[k["stone-furnace:iron-plate"]] = 1  # now the furnace is the limit
    furnace = float(SPEC.kind_rate[k["stone-furnace:iron-plate"]] * SPEC.kind_out[k["stone-furnace:iron-plate"], SPEC.item_index["iron-plate"]])
    assert le.ideal_rates(SPEC, n, ["iron-plate"])["iron-plate"] == pytest.approx(min(furnace, ore * plate_per_ore), rel=1e-6)


def test_factory_eta_is_measured_not_one(game):
    res = le.evaluate_trace(game, SPEC)
    for w in ("w600", "w3600"):
        r = res["factory_eta"][w]["research"]
        assert r["eta"] is not None and 0.0 < r["eta"] < 1.5 and r["eta"] != 1.0 and r["windows"] > 0  # measured over windows, not a constant
        assert r["measured"] > 0 and r["ideal"] > 0
    assert res["factory_eta"]["w600"]["window_s"] == 600.0 and res["factory_eta"]["w3600"]["window_s"] == 3600.0
    assert res["factory_eta"]["w600"]["research"]["windows"] > res["factory_eta"]["w3600"]["research"]["windows"]
    mix = res["mix_eta"]  # the first figure of the slice, kept under its own name
    assert mix["overall"] is not None and set(mix["per_pack"]) == set(SPEC.science_packs) and "NOT a logistics figure" in mix["basis"]
    text = le.format_results([{**res, "trace": "x.jsonl"}])
    assert "f_eta 10min" in text and "mix_eta" in text and "caps 2 h / " in text and SPEC.fingerprint in text


def test_the_joint_reference_is_the_labs_limit_or_the_supply_of_packs():
    k = SPEC.kind_index
    t = SPEC.techs.index("automation-2") if "automation-2" in SPEC.techs else SPEC.techs.index("logistic-science-pack")
    ppu, ut = SPEC.tech_packs[t], float(SPEC.tech_time[t])
    n = np.zeros(SPEC.n_kinds)
    n[SPEC.lab_kinds[0]] = 10
    free_packs = {p: 1e6 for p in SPEC.science_packs}
    assert le.research_rate(SPEC, n, ppu, ut, free_packs) == pytest.approx(10 * float(SPEC.lab_speed[0]) / ut)  # labs bind
    assert le.research_rate(SPEC, n, ppu, ut, None) == 0.0  # no packs from anywhere
    half = {p: 0.5 * 10 / ut * float(ppu[SPEC.item_index[p]]) for p in SPEC.science_packs}  # supply for half the labs' appetite
    assert le.research_rate(SPEC, n, ppu, ut, half) == pytest.approx(0.5 * 10 / ut)
    assert le.rocket_part_rate(SPEC, n, None) == 0.0  # no silo


def test_the_labs_research_speed_bonus_raises_the_reference_the_way_the_simulator_does():
    t = SPEC.techs.index("automation-2") if "automation-2" in SPEC.techs else SPEC.techs.index("logistic-science-pack")
    ppu, ut = SPEC.tech_packs[t], float(SPEC.tech_time[t])
    n = np.zeros(SPEC.n_kinds)
    n[SPEC.lab_kinds[0]] = 10
    free_packs = {p: 1e6 for p in SPEC.science_packs}
    base = flow.research_rate(SPEC, n, ppu, ut, free_packs)
    assert flow.research_rate(SPEC, n, ppu, ut, free_packs, lab_bonus=0.2) == pytest.approx(1.2 * base)  # labs * (1 + bonus), as FactorySim
    scarce = {p: 0.5 * 10 / ut * float(ppu[SPEC.item_index[p]]) for p in SPEC.science_packs}
    assert flow.research_rate(SPEC, n, ppu, ut, scarce, lab_bonus=0.2) == pytest.approx(0.5 * 10 / ut)  # the packs bind: the bonus changes nothing
    bonus_techs = [SPEC.techs[i] for i in np.nonzero(SPEC.tech_lab_speed > 0)[0]]
    assert len(bonus_techs) >= 2  # the game data has research-speed technologies
    assert flow.lab_bonus_of(SPEC, []) == 0.0 and flow.lab_bonus_of(SPEC, ["no-such-tech"]) == 0.0
    assert flow.lab_bonus_of(SPEC, bonus_techs[:2]) == pytest.approx(sum(float(SPEC.tech_lab_speed[SPEC.techs.index(b)]) for b in bonus_techs[:2]))
    assert flow.lab_bonus_of(SPEC, bonus_techs[:2]) > flow.lab_bonus_of(SPEC, bonus_techs[:1]) > 0  # additive over the finished ones


def test_factory_eta_gives_the_reference_the_bonus_of_the_finished_technologies(game, monkeypatch):
    seen = []
    real = flow.research_rate
    monkeypatch.setattr(le, "research_rate", lambda *a, **kw: (seen.append(kw.get("lab_bonus")), real(*a, **kw))[1])
    bonus_tech = [SPEC.techs[i] for i in np.nonzero(SPEC.tech_lab_speed > 0)[0]][0]
    le.evaluate_trace(game, SPEC)
    assert seen and min(seen) == 0.0 and max(seen) > 0.0  # the scripted game researches lab-speed technologies: the bonus grows with them
    import copy
    tr = copy.deepcopy(game)
    for s in [tr.start] + [x["after"] for x in tr.steps]:
        s["techs"] = sorted(set(s["techs"]) | {bonus_tech})
    seen.clear()
    le.evaluate_trace(tr, SPEC)
    assert seen and all(b >= flow.lab_bonus_of(SPEC, [bonus_tech]) - 1e-9 > 0 for b in seen)  # that technology is finished in every window


def test_hand_crafts_enter_the_free_supply_net_of_their_ingredients():
    plate, gear = "iron-plate", "iron-gear-wheel"
    a0 = {"stock": {plate: 100.0, gear: 10.0}}
    a1 = {"stock": {plate: 100.0, gear: 10.0}}  # unchanged stock
    craft = {"action": f"craft({gear})", "valid": True}
    assert le.free_supply(SPEC, [], a0, a1, 600.0)[gear] == 0.0
    one = le.free_supply(SPEC, [craft] * 5, a0, a1, 600.0)
    assert one[gear] == pytest.approx(5 * 1.0 / 600.0)  # five gears the machines did not make
    assert one[plate] == 0.0  # and the ten plates they cost are NOT supply (they were counted as drawdown before the fix: +10/600)
    drawn = {"stock": {plate: 40.0, gear: 10.0}}  # 60 plates left the stock ...
    assert le.free_supply(SPEC, [craft] * 5, a0, drawn, 600.0)[plate] == pytest.approx((60.0 - 10.0) / 600.0)  # ... 10 of them into the crafts
    assert le.free_supply(SPEC, [{**craft, "valid": False}], a0, a1, 600.0)[gear] == 0.0  # an invalid action made nothing


def test_windows_where_the_ideal_is_zero_are_counted_and_printed_not_dropped_silently(game, monkeypatch):
    monkeypatch.setattr(le, "research_rate", lambda *a, **kw: 0.0)
    res = le.evaluate_trace(game, SPEC)
    rs = res["factory_eta"]["w600"]["research"]
    assert rs["dropped_ideal0"] > 0 and rs["windows"] == 0
    assert f"{rs['dropped_ideal0']} dropped: ideal 0" in le.format_results([{**res, "trace": "x.jsonl"}])


def test_the_table_header_says_whether_the_counters_were_audited(game, tmp_path):
    spec = MacroSpec(SPEC.gd, logistics="inserters")
    tr = _game(spec, 0.5)
    res = le.evaluate_trace(tr, spec, with_eta=False)  # no counters under a logistics variant
    assert res["header"]["audit"]["status"] == "unaudited"
    assert "AUDIT UNAUDITED" in le.format_results([{**res, "trace": "t.jsonl"}])
    plain = le.evaluate_trace(game, SPEC, with_eta=False)
    assert plain["header"]["audit"]["status"] == "not applicable"
    bad = le.evaluate_trace(game, SPEC, with_eta=False, counters=[{"format": COUNTERS_FORMAT, "t": 5.0, "virtual_scope": list(VIRTUAL_SCOPE_ALL), "moved": {},
                                                                   "path": {}, "entities": {"lost": {}, "rebuilt": {}}, "other_moves": {}, "placed": 0.0,
                                                                   "cleared": {"trees": 0.0, "rocks": 0.0}}])
    assert bad["header"]["audit"]["status"] == "failed" and "do not cover the game" in " ".join(bad["header"]["audit"]["problems"])
    text = le.format_results([{**plain, "trace": "a"}, {**bad, "trace": "b"}, {**res, "trace": "c"}])
    assert text.count("== variant") == 3  # the audit status is part of the grouping key: an unaudited result never sits in an audited block
    assert "AUDIT FAILED" in text and "AUDIT NOT APPLICABLE" in text


def test_the_wall_limit_kills_the_whole_process_tree_and_nothing_else(tmp_path):
    import subprocess
    code = ("import subprocess, sys, time\n"
            "child = ('import sys, time, pathlib\\n'\n"
            "         'p = pathlib.Path(sys.argv[1])\\n'\n"
            "         'while True:\\n    p.write_text(str(time.time()))\\n    time.sleep(0.1)')\n"
            "subprocess.Popen([sys.executable, '-c', child, sys.argv[1]])\n"
            "time.sleep(600)\n")
    mine, grandchild, other = tmp_path / "mine.txt", tmp_path / "grand.txt", tmp_path / "other.txt"
    unrelated_code = ("import sys, time, pathlib\n"
                      "p = pathlib.Path(sys.argv[1])\n"
                      "while True:\n    p.write_text(str(time.time()))\n    time.sleep(0.1)\n")
    new_session = {"start_new_session": True} if os.name != "nt" else {}
    unrelated = subprocess.Popen([sys.executable, "-c", unrelated_code, str(other)])
    parent = subprocess.Popen([sys.executable, "-c", code, str(grandchild)], **new_session)
    try:
        for _ in range(100):
            if grandchild.exists() and other.exists():
                break
            time.sleep(0.1)
        assert grandchild.exists() and other.exists()
        method = le.kill_tree(parent)
        assert parent.poll() is not None and ("taskkill" in method or "killpg" in method)
        time.sleep(0.6)
        g1, o1 = grandchild.read_text(), other.read_text()
        time.sleep(0.6)
        assert grandchild.read_text() == g1  # the grandchild (the "factorio.exe") stopped with its parent
        assert other.read_text() != o1  # a process we did not start went on
        assert le.kill_tree(parent) == "already exited"
    finally:
        unrelated.kill()
        parent.kill()
        unrelated.wait()
        parent.wait()


def test_the_simplex_agrees_with_vertex_enumeration():
    """max c.x, M x <= b, 0 <= x <= u: the optimum is at a vertex, so try every choice of n tight constraints."""
    import itertools
    rng = np.random.default_rng(7)
    for case in range(40):
        n, m = int(rng.integers(2, 5)), int(rng.integers(1, 5))
        M = rng.integers(-3, 4, (m, n)).astype(float)
        b = rng.integers(0, 4, m).astype(float) * (rng.random(m) > 0.4)  # many zeros: degenerate cases
        u = rng.integers(1, 5, n).astype(float)
        c = rng.integers(-2, 4, n).astype(float)
        val, x = flow.lp_max(c, M, b, u)
        rows = np.vstack([M, np.eye(n), -np.eye(n)])
        rhs = np.r_[b, u, np.zeros(n)]
        best = -np.inf
        for pick in itertools.combinations(range(len(rows)), n):
            A = rows[list(pick)]
            if abs(np.linalg.det(A)) < 1e-9:
                continue
            v = np.linalg.solve(A, rhs[list(pick)])
            if (rows @ v <= rhs + 1e-7).all():
                best = max(best, float(c @ v))
        assert val == pytest.approx(best, abs=1e-7), (case, val, best)
        assert (M @ x <= b + 1e-7).all() and (x >= -1e-9).all() and (x <= u + 1e-9).all() and float(c @ x) == pytest.approx(val, abs=1e-7)


def test_virtual_share_counts_both_ends_of_a_path_and_depot_chests():
    plate = {"consumed": 100.0, "daemon_inserted": 100.0, "produced": 100.0, "daemon_removed": 0.0}  # daemon feeds, an inserter empties
    gear = {"consumed": 50.0, "daemon_inserted": 0.0, "produced": 50.0, "daemon_removed": 0.0}  # fully real
    over = {"consumed": 10.0, "daemon_inserted": 30.0, "produced": 0.0, "daemon_removed": 0.0}  # depot filled ahead of use
    rec = {"format": COUNTERS_FORMAT, "t": 3600.0, "virtual_scope": ["ingredients"], "moved": {}, "path": {"iron-plate": plate, "iron-gear-wheel": gear, "copper-plate": over}}
    vs = le.virtual_share(SPEC, [rec])
    assert vs["items"]["iron-plate"]["virtual"] == 0.5  # consumer side fully virtual, producer side fully real: NOT scored as 1 or 0
    assert vs["items"]["iron-plate"]["inserted_share"] == 1.0 and vs["items"]["iron-plate"]["removed_share"] == 0.0
    assert vs["items"]["iron-gear-wheel"]["unattributed"] == 1.0 and vs["items"]["iron-gear-wheel"]["real"] is None  # nothing moved by the daemon: NOT "real"
    assert vs["items"]["copper-plate"]["virtual"] == 1.0 and vs["over"] == ["copper-plate"]  # capped at 1, and flagged
    v = lambda i: float(SPEC.item_value[SPEC.item_index[i]])
    w = {"iron-plate": 200 * v("iron-plate"), "iron-gear-wheel": 100 * v("iron-gear-wheel"), "copper-plate": 10 * v("copper-plate")}
    # per item the through-flow is consumed + produced, and the daemon part min(T, inserted + removed): plate 100/200, gear 0/100, copper 10/10
    assert vs["virtual"] == pytest.approx((0.5 * w["iron-plate"] + 0.0 + 1.0 * w["copper-plate"]) / sum(w.values()))
    assert vs["real"] is None and vs["real_evidence"] == "not measured"
    assert le.virtual_share(SPEC, [rec], t_max=10.0)["value"] is None  # no report before the mark


def test_a_default_game_cannot_print_a_nonzero_real_share(game):
    """Everything is teleported in a default game: what the daemon did not move is hand work and bookkeeping, never "real"."""
    from factorio_rl.flow import hand_flows
    hp, hc = hand_flows(SPEC, game.steps)
    assert hp, "the scripted game hand crafts or mines"
    it = max(hp, key=hp.get)
    thru = 3.0 * hp[it]
    rec = {"format": COUNTERS_FORMAT, "t": game.steps[-1]["after"]["t"], "virtual_scope": list(VIRTUAL_SCOPE_ALL),
           "path": {it: {"consumed": 0.0, "daemon_inserted": 0.0, "produced": thru, "daemon_removed": 0.0}}}
    vs = le.virtual_share(SPEC, [rec], tr=game)
    row = vs["items"][it]
    hand = min(thru, hp[it] + hc.get(it, 0.0)) / thru
    assert row["virtual"] == 0.0 and row["hand"] == pytest.approx(hand) and row["unattributed"] == pytest.approx(1.0 - hand) and row["real"] is None
    assert vs["real"] is None and vs["hand"] == pytest.approx(hand)
    # the daemon moves all the rest: nothing is left unattributed, and still nothing is called real
    rest = thru - min(thru, hp[it] + hc.get(it, 0.0))
    rec["path"][it].update({"daemon_inserted": rest, "daemon_removed": 0.0})
    vs = le.virtual_share(SPEC, [rec], tr=game)
    assert vs["unattributed"] == pytest.approx(0.0, abs=1e-9) and vs["real"] is None and vs["virtual"] + vs["hand"] == pytest.approx(1.0)
    # positive evidence: real_moves of the counters
    rec["path"][it].update({"daemon_inserted": 0.0})
    rec["real_moves"] = {it: 0.25 * thru}
    vs = le.virtual_share(SPEC, [rec], tr=game)
    assert vs["items"][it]["real"] == pytest.approx(0.25) and vs["real"] == pytest.approx(0.25) and vs["real_evidence"] == "real_moves of the counters"
    assert vs["items"][it]["unattributed"] == pytest.approx(1.0 - hand - 0.25) or hand + 0.25 > 1.0
    res = le.evaluate_trace(game, SPEC, with_eta=False, counters=[{**rec, "other_moves": {}, "placed": 0.0, "cleared": {"trees": 0.0, "rocks": 0.0},
                                                                   "moved": {}, "entities": {"lost": {}, "rebuilt": {}}}])
    text = le.format_results([{**res, "trace": "x"}])
    assert "never called real" in text and "unattributed" in text


def test_a_depot_served_item_reads_daemon_one_and_real_zero_even_with_endpoint_inserter_moves_counted(game):
    """The daemon fills the depot chest and empties the output chest; the inserters make the endpoint moves of the same items: real_moves = the
    through-flow (consumed 400 + produced 400 = 800; never more), and the table still says daemon 1, real 0, so inserter moves from a daemon-filled
    chest are not read as real logistics."""
    it = "iron-plate"
    rec = {"format": COUNTERS_FORMAT, "t": 3600.0, "virtual_scope": ["depot_hauling"],
           "path": {it: {"consumed": 400.0, "daemon_inserted": 400.0, "produced": 400.0, "daemon_removed": 400.0}},
           "real_moves": {it: 800.0}}
    vs = le.virtual_share(SPEC, [rec])
    assert vs["items"][it]["virtual"] == 1.0 and vs["items"][it]["real"] == 0.0 and vs["items"][it]["unattributed"] == 0.0
    assert vs["virtual"] == 1.0 and vs["real"] == 0.0 and vs["real_evidence"] == "real_moves of the counters"
    half = {**rec, "path": {it: {**rec["path"][it], "daemon_inserted": 400.0, "daemon_removed": 0.0}}}  # the daemon moved half: the swings may be real
    vs = le.virtual_share(SPEC, [half])
    assert vs["items"][it]["virtual"] == 0.5 and vs["items"][it]["real"] == pytest.approx(0.5)


def test_enemies_are_read_never_inferred():
    import copy
    base = _game(SPEC, 0.3)
    tr = copy.deepcopy(base)
    tr.backend = "real"
    for s in [tr.start] + [x["after"] for x in tr.steps]:
        s["evolution"], s["kills"] = 0.4, 3.0  # evolution rises with time alone: it proves nothing
    res = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert res["header"]["enemies"] == "unknown" and "not recorded" in res["header"]["enemies_source"]
    assert le.evaluate_trace(tr, SPEC, settings={"enemies": True}, with_eta=False)["header"]["enemies"] == "on"
    tr.meta["enemies"] = False
    r2 = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert r2["header"]["enemies"] == "off" and r2["header"]["enemies_source"] == "trace meta"
    assert le.evaluate_trace(tr, SPEC, settings={"enemies": True}, with_eta=False)["header"]["enemies"] == "on"  # the run's settings file wins


def test_the_logistics_feature_text_follows_the_trace_and_refused_builds_are_not_measured_until_recorded():
    spec = MacroSpec(SPEC.gd, logistics="inserters")
    tr = _game(spec, 0.4)
    res = le.evaluate_trace(tr, spec, with_eta=False)
    assert "no logistics block" in res["header"]["logistics_features"] and "read zero" not in le.format_results([{**res, "trace": "t"}])
    assert res["builds_refused"] == "not measured" and "builds refused, by reason: not measured" in le.format_results([{**res, "trace": "t"}])
    k = "stone-furnace:iron-plate"
    for s in tr.steps:
        s["after"]["logistics"] = {"idle_cause": {k: {"output-full": 0.5}}}
    assert "logistics block in" in le.evaluate_trace(tr, spec, with_eta=False)["header"]["logistics_features"]
    builds = [s for s in tr.steps if s["action"].startswith("build(")]
    assert len(builds) >= 3
    for s in builds:
        s["refused"] = None  # the executor writes the key on every build step: null = accepted
    builds[0]["refused"], builds[1]["refused"], builds[2]["refused"] = "builder busy", "bill short", "builder busy"
    res = le.evaluate_trace(tr, spec, with_eta=False)
    assert res["builds_refused"] == {"builds": len(builds), "refused": 3, "by_reason": {"builder busy": 2, "bill short": 1}}
    text = le.format_results([{**res, "trace": "t"}])
    assert f"3/{len(builds)}" in text and "'builder busy': 2" in text
    for s in builds:
        s["refused"] = None
    assert le.evaluate_trace(tr, spec, with_eta=False)["builds_refused"]["refused"] == 0  # recorded and zero: a measurement
    del builds[-1]["refused"]  # the key on some BUILD steps but not all: the rest would silently count as accepted
    res = le.evaluate_trace(tr, spec, with_eta=False)
    assert res["builds_refused"] == "not measured" and res["warnings"] and "BUILD steps" in res["warnings"][0]
    text = le.format_results([{**res, "trace": "t.jsonl"}])
    assert "WARNING [t.jsonl]" in text and f"on {len(builds) - 1} of {len(builds)} BUILD steps" in text


def test_skill_reliability_from_job_logs():
    job = lambda **kw: {"format": JOBS_FORMAT, "job": 0, "kind": "k", "t_start": 0, "t_end": 1, "ticks": 600, "placements": 10, "removed": 1, "invalid": 0,
                        "items_spent": {}, "status": "connected", "job_eta": 0.9, **kw}
    sk = le.skill_reliability([job(), job(job_eta=0.5), job(status="failed", job_eta=None), job(placements=20, invalid=2)])
    assert sk["jobs"] == 4 and sk["reliable_share"] == 0.5 and sk["no_job_eta"] == 1 and sk["mean_placements"] == 12.5
    assert sk["mean_invalid"] == 0.5 and sk["mean_game_s_per_job"] == 10.0 and sk["by_status"] == {"connected": 3, "failed": 1}
    assert le.skill_reliability([])["value"] is None


def test_counters_in_the_record_format_make_the_virtual_share_a_measurement(game, tmp_path):
    path = tmp_path / "g.jsonl"
    game.save(path)
    rec = {"format": COUNTERS_FORMAT, "t": 5000.0, "virtual_scope": ["ingredients", "products"], "other_moves": {}, "placed": 0.0, "cleared": {"trees": 0.0, "rocks": 0.0},
           "moved": {"ingredients": {"inserted": {"iron-plate": 5.0}, "removed": {}}, "products": {"inserted": {}, "removed": {"iron-plate": 5.0}}},
           "path": {"iron-plate": {"consumed": 10.0, "daemon_inserted": 5.0, "produced": 10.0, "daemon_removed": 5.0}},
           "entities": {"lost": {"machines": 3}, "rebuilt": {"machines": 2}}}
    (tmp_path / "g.counters.jsonl").write_text(json.dumps(rec) + "\n")
    (tmp_path / "g.logi.json").write_text(json.dumps({"enemies": False, "max_hours": 2.0, "max_steps": 9000}))
    res = le.load_game(path)
    assert res["virtual_share"]["virtual"] == 0.5 and res["header"]["virtual_scope"] == ["ingredients", "products"]
    assert res["header"]["virtual_scope_source"] == "executor counters" and res["header"]["enemies"] == "off"
    text = le.format_results([res])
    assert "virtual_scope 2/27" in text and "0.50" in text and res["losses"]["rebuilt"] == {"machines": 2}
    assert res["header"]["audit"]["status"] == "failed"  # one report at t = 5000 s of a 2 h game: the counters do not cover it
    assert "AUDIT FAILED" in text


def test_ended_by_names_the_limit_that_ended_the_game():
    def tr(n, t, launched=False, stalled=False, meta=None):
        after = {"t": t, "launched": launched}
        return Trace("x", "real", meta or {}, {}, [{"after": after}] * n, {"stalled": stalled})
    assert le.ended_by(tr(10, 100.0, launched=True), {}) == "launch"
    assert le.ended_by(tr(10, 20 * 3600.0), {"max_hours": 20}) == "hour cap (20 h)"
    assert le.ended_by(tr(9000, 3600.0), {"max_hours": 20, "max_steps": 9000}) == "decision cap (9000)"
    assert le.ended_by(tr(20000, 3600.0), {"max_hours": 20}).startswith("decision cap (20000, assumed")
    assert le.ended_by(tr(10, 3600.0, stalled=True), {"max_hours": 20}) == "stall"
    assert le.ended_by(tr(10, 3600.0), {}).startswith("other")


def test_survival_and_losses_follow_the_working_labs_and_drills():
    tr = _game(SPEC, 1.0)
    res = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert res["survival"]["censored_at_end"] is True and res["survival"]["hours"] == res["header"]["game_hours"]
    # a trace whose last snapshots have nothing working
    kinds = [k for k in tr.steps[-2]["after"]["working"]]
    end_t = tr.steps[-1]["after"]["t"]
    for s in tr.steps[:-1]:
        if s["after"]["t"] >= end_t - 300:  # dead for 5 minutes: too short to count
            s["after"]["working"] = {k: 0.0 for k in kinds}
    assert le.evaluate_trace(tr, SPEC, with_eta=False)["survival"]["censored_at_end"] is True
    for s in tr.steps[:-1]:
        if s["after"]["t"] >= end_t - 1500:  # dead for 25 minutes
            s["after"]["working"] = {k: 0.0 for k in kinds}
    res = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert res["survival"]["censored_at_end"] is False and res["survival"]["hours"] < res["header"]["game_hours"] - 0.2
    assert res["losses"]["machines_lost"] == 0.0 and res["losses"]["per_game_hour"] == 0.0


def test_the_logistics_block_of_a_trace_reaches_the_table(tmp_path):
    spec = MacroSpec(SPEC.gd, logistics="inserters")
    tr = _game(spec, 0.5)
    k = "stone-furnace:iron-plate"
    for s in tr.steps:
        s["after"]["logistics"] = {"idle_cause": {k: {"output-full": 0.5}}, "base_extent": [40.0, 30.0], "link_tiles": 3.0}
    res = le.evaluate_trace(tr, spec, with_eta=False)
    by = res["idle_machines"]["by_cause"]  # time-weighted over the game, share of ALL machines
    assert set(by) == {"no-ingredients", "output-full", "no-power", "no-fuel"} and 0.0 < by["output-full"] <= 0.5 and by["no-power"] == 0.0
    assert res["footprint"]["base_extent"] == pytest.approx([40.0, 30.0]) and res["footprint"]["link_tiles_per_machine"] == pytest.approx(3.0)
    assert res["header"]["variant"] == "logistics-inserters" and "logistics=inserters" in le.format_results([{**res, "trace": "t.jsonl"}])


def test_dry_mode_builds_the_table_from_traces_without_a_game(game, tmp_path, capsys):
    path = tmp_path / "g.jsonl"
    game.save(path)
    old = sys.argv
    sys.argv = ["logi_eval.py", "--dry", str(path), "--out", str(tmp_path / "o.json")]
    try:
        assert le.main() == 0
    finally:
        sys.argv = old
    out = capsys.readouterr().out
    assert "variant default" in out and "ONE game" in out and "json:" in out
    data = json.loads((tmp_path / "o.json").read_text())
    assert data["results"][0]["header"]["policy"] == "scripted"


def test_the_game_lock_is_exclusive_waits_and_takes_a_stale_one(tmp_path):
    lock = tmp_path / ".factorio_game.lock"
    info = le.acquire_lock(lock, "test", poll_s=0.01)
    assert lock.exists() and "test" in lock.read_text() and info["stale_taken"] is False
    threading.Timer(0.3, le.release_lock, args=(lock,)).start()
    t0 = time.time()
    info = le.acquire_lock(lock, "second", poll_s=0.05, log=lambda *_: None)  # waits for the first to let go
    assert time.time() - t0 >= 0.25 and "second" in lock.read_text() and info["stale_taken"] is False
    old = time.time() - 46 * 60
    os.utime(lock, (old, old))
    info = le.acquire_lock(lock, "third", poll_s=0.05, log=lambda *_: None)
    assert info["stale_taken"] is True and "third" in lock.read_text()
    le.release_lock(lock)
    le.release_lock(lock)  # releasing twice is harmless
    assert not lock.exists()


def test_the_fixed_set_is_the_documented_one():
    assert le.STANDARD_SEEDS == (100, 200, 300, 400, 500, 600, 700, 800)
    assert le.CAP_HOURS == 20.0 and le.MARK_HOURS == 14.0 and le.DECISION_CAPS == (9000, 20000)


def test_the_printed_rows_carry_caps_and_fingerprint_and_milestones_say_not_reached(game):
    res = le.evaluate_trace(game, SPEC, settings={"max_hours": 2.0, "max_steps": 9000, "enemies": False}, with_eta=False)
    other = json.loads(json.dumps(res))
    other["header"]["virtual_scope"] = other["header"]["virtual_scope"][:-1]  # another declared scope: another group
    other["header"]["caps"]["decisions"] = 20000
    text = le.format_results([{**res, "trace": "a.jsonl"}, {**other, "trace": "b.jsonl"}])
    assert text.count("== variant default") == 2
    assert "caps 2 h / 9000 decisions" in text and "caps 2 h / 20000 decisions" in text and SPEC.fingerprint in text
    assert "launch not reached" in text and "launch -" not in text  # a milestone never reached says so


def test_a_refused_trace_is_shown_and_makes_the_exit_status_2(game, tmp_path, capsys):
    good, bad = tmp_path / "g.jsonl", tmp_path / "b.jsonl"
    game.save(good)
    bogus = Trace.load(good)
    bogus.spec_fingerprint = "feedfeedfeed"
    bogus.save(bad)
    (tmp_path / "g.counters.jsonl").write_text("garbage\n")  # a malformed sidecar is refused too, not a traceback
    other = tmp_path / "h.jsonl"
    game.save(other)
    old = sys.argv
    sys.argv = ["logi_eval.py", "--dry", str(good), str(bad), str(other), "--out", str(tmp_path / "o.json")]
    try:
        assert le.main() == 2
    finally:
        sys.argv = old
    out = capsys.readouterr()
    assert "REFUSED (not in the table" in out.out and "b.jsonl" in out.out and "g.jsonl" in out.out and "h.jsonl" in out.out and "feedfeedfeed" in out.err


def test_the_lock_is_kept_fresh_while_a_game_runs(tmp_path):
    lock = tmp_path / ".factorio_game.lock"
    with le.LockKeeper(lock, "test", refresh_s=0.05, log=lambda *_: None):
        old = time.time() - 40 * 60
        os.utime(lock, (old, old))
        time.sleep(0.4)
        assert time.time() - lock.stat().st_mtime < 5  # touched by the refresher: nobody will call it stale
    assert not lock.exists() and le.WALL_LIMIT_MIN < le.LOCK_STALE_MIN
