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


def test_the_mask_only_flags_are_in_the_header_and_in_the_command_of_run_mode():
    """A checkpoint trained with the owner's recipe (docs/PPO.md section 12) is evaluated in run mode by passing its flags on to play.py,
    and a game of it reports them in its header."""
    import argparse

    spec = MacroSpec(SPEC.gd, force_research=True, force_launch=True)
    res = le.evaluate_trace(_game(spec, 0.3), spec, with_eta=False)
    h = res["header"]
    assert (h["force_research"], h["force_launch"], h["craft_cap"]) == (True, True, False) and h["variant"] == "force-research+force-launch"
    assert res["header"]["fingerprint"] == spec.fingerprint == "ef959eda916d"
    base = dict(policy="scripted", max_hours=1.0, max_steps=9000, logistics=None, no_render=True)
    plain = le.play_cmd(argparse.Namespace(**base), 1, False, "n", 10)
    assert not any(x in plain for x in ("--force-research", "--force-launch", "--craft-cap"))
    cmd = le.play_cmd(argparse.Namespace(**base, force_research=True, force_launch=True, craft_cap=True), 1, True, "n", 10)
    assert {"--force-research", "--force-launch", "--craft-cap", "--defence"} <= set(cmd)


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
    # the grandchild is the "factorio server": on POSIX FactorioInstance.start puts it in its OWN session (start_new_session=True), so
    # a killpg of play.py's session cannot reach it (review of 2026-12-02, bug 1); the stand-in must do the same or the test proves nothing
    code = ("import os, subprocess, sys, time\n"
            "child = ('import sys, time, pathlib\\n'\n"
            "         'import os\\n'\n"
            "         'p = pathlib.Path(sys.argv[1])\\n'\n"
            "         'q = p.with_name(p.name + \".tmp\")\\n'\n"
            "         'while True:\\n    try:\\n        q.write_text(str(time.time()))\\n        os.replace(q, p)\\n    except OSError:\\n        pass\\n    time.sleep(0.1)')\n"
            "kw = {} if os.name == 'nt' else {'start_new_session': True}\n"
            "subprocess.Popen([sys.executable, '-c', child, sys.argv[1]], **kw)\n"
            "time.sleep(600)\n")
    mine, grandchild, other = tmp_path / "mine.txt", tmp_path / "grand.txt", tmp_path / "other.txt"
    # the stand-ins rewrite their file ATOMICALLY (a temp file, then os.replace): write_text empties the file first, and a read inside that gap
    # ('' != '') made this test fail under load
    unrelated_code = ("import os, sys, time, pathlib\n"
                      "p = pathlib.Path(sys.argv[1])\n"
                      "q = p.with_name(p.name + '.tmp')\n"
                      "while True:\n    try:\n        q.write_text(str(time.time()))\n        os.replace(q, p)\n    except OSError:\n        pass\n    time.sleep(0.1)\n")

    def read(p):  # the stand-in may be replacing the file at this very moment (Windows refuses a replace over an open file, a reader a moment later)
        for _ in range(20):
            try:
                return p.read_text()
            except OSError:
                time.sleep(0.05)
        return p.read_text()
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
        if os.name != "nt":
            assert "SIGTERM" in method  # play.py gets the chance to close its instance first
        time.sleep(0.6)
        g1, o1 = read(grandchild), read(other)
        time.sleep(0.6)
        assert read(grandchild) == g1  # the grandchild (the "factorio.exe") stopped with its parent
        assert read(other) != o1  # a process we did not start went on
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


# ---------------------------------------------------------------------------------------------- owner review fixes (2026-12-02)
def test_the_descendants_of_play_py_are_found_through_the_process_table_whatever_their_session():
    """POSIX kill_tree snapshots the tree below play.py with ``ps`` BEFORE it signals anything: the server is in another session, so only
    the parent links reach it.  Parsed here from a canned table, so the walk is checked on any platform (the kill itself is POSIX only)."""
    table = """
        1     0     1
      100     1   100
      200   100   200
      210   200   200
      300   210   300
      400     1   400
      500   100   100
    """
    assert le._posix_descendants(200, table) == {210: 200, 300: 300}  # grandchild in a session of its own, child in play.py's group
    assert le._posix_descendants(100, table) == {200: 200, 210: 200, 300: 300, 500: 100}
    assert 400 not in le._posix_descendants(100, table) and le._posix_descendants(999, table) == {}


def _flat_game(path, spec, counters_text=None):
    tr = _game(spec, 0.3)
    tr.save(path)
    if counters_text is not None:
        (path.with_name(path.stem + ".counters.jsonl")).write_text(counters_text)
    return tr


@pytest.mark.parametrize("stage", [None, "inserters"])
def test_an_empty_counters_file_is_unaudited_not_refused_in_every_variant(tmp_path, stage):
    """audit_trace.py gave an empty file exit 3 (unaudited); load_game raised and the run was REFUSED.  One verdict: UNAUDITED."""
    spec = MacroSpec(SPEC.gd, logistics=stage)
    path = tmp_path / "t.jsonl"
    _flat_game(path, spec, counters_text="  \n")
    res = le.load_game(path)
    assert res["header"]["audit"]["status"] == "unaudited"
    assert "empty" in " ".join(res["header"]["audit"]["problems"])
    assert "AUDIT UNAUDITED" in le.format_results([res])
    other = tmp_path / "u.jsonl"
    _flat_game(other, spec)  # no file at all: only a logistics variant is unaudited
    assert le.load_game(other)["header"]["audit"]["status"] == ("unaudited" if stage else "not applicable")


def test_units_follow_tech_progress_in_a_research_switch_trace():
    spec = MacroSpec(SPEC.gd, research_switch=True)
    tech_i = {t: i for i, t in enumerate(spec.techs)}
    a, b, c = [t for t in spec.techs if float(spec.tech_cost[tech_i[t]]) > 0][:3]  # (the first technologies of the closure are free)
    done_cost = float(spec.tech_cost[tech_i[a]])
    snap = {"techs": [a], "research": c, "research_frac": 0.5, "tech_progress": {c: 0.5, b: 0.25}}
    want = done_cost + 0.5 * float(spec.tech_cost[tech_i[c]]) + 0.25 * float(spec.tech_cost[tech_i[b]])
    assert le._units(spec, snap, tech_i) == pytest.approx(want)  # the interrupted technology b counts with the progress it was left with
    snap["tech_progress"][a] = 1.0  # a finished technology is never counted twice
    assert le._units(spec, snap, tech_i) == pytest.approx(want)
    plain = {"techs": [a], "research": c, "research_frac": 0.5}  # no tech_progress key: the old rule
    assert le._units(SPEC, plain, tech_i) == pytest.approx(done_cost + 0.5 * float(spec.tech_cost[tech_i[c]]))


def test_the_logistics_choices_and_the_lock_location_are_documented_in_the_options(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(le, "LOGISTICS_SELECTABLE", ("inserters", "later-stage"))
    path = tmp_path / "t.jsonl"
    _flat_game(path, SPEC)
    monkeypatch.setattr(sys, "argv", ["logi_eval.py", "--dry", "--logistics", "later-stage", "--out", str(tmp_path / "o.json"), str(path)])
    assert le.main() == 0  # the choices come from LOGISTICS_SELECTABLE, not a literal ("inserters",)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["logi_eval.py", "--help"])
    with pytest.raises(SystemExit):
        le.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "outside the repository" in text and ".factorio_game.lock" in text and "share" in text


def _cell_env(monkeypatch, tmp_path, games):
    """run_set against stand-ins for play.py: ``games[seed]`` is the python source of what that cell's game does (NAME and OUT are
    replaced by the cell's name and the trace directory).  Only the audit call is faked; taskkill / kill_tree run for real."""
    import subprocess
    monkeypatch.setattr(le, "ROOT", tmp_path)
    monkeypatch.setattr(le, "git_commit", lambda: "abc1234")
    monkeypatch.setattr(le, "play_cmd", lambda a, seed, enemies, name, instance:
                        [sys.executable, "-c", games[seed].replace("NAME", name).replace("OUT", str(tmp_path / "runs" / "play").replace("\\", "/"))])
    real_run = subprocess.run

    class Done:
        returncode, stdout, stderr = 0, "audited\n", ""

    monkeypatch.setattr(le.subprocess, "run", lambda cmd, *a, **k: Done() if "audit_trace.py" in " ".join(map(str, cmd)) else real_run(cmd, *a, **k))


def test_run_set_never_scores_a_stale_trace_and_names_every_missing_cell(tmp_path, monkeypatch, capsys):
    import argparse
    write = "import pathlib; pathlib.Path('OUT/NAME.jsonl').write_text('{}\\n')"
    games = {1: "import sys; sys.exit(1)",                    # crashes: no new trace
             2: write,                                         # a good game
             3: "import time; time.sleep(60)",                 # hits the wall limit
             4: "pass"}                                        # exits 0 but wrote nothing
    _cell_env(monkeypatch, tmp_path, games)
    out = tmp_path / "runs" / "play"
    out.mkdir(parents=True)
    for seed in (1, 3):  # leftovers of an earlier run with the same tag: a trace and its sidecars
        for suffix in (".jsonl", ".logi.json", ".audit.txt", ".counters.jsonl"):
            (out / f"logi_t_off_s{seed}{suffix}").write_text("stale")
    a = argparse.Namespace(policy="scripted", seeds=[1, 2, 3, 4], enemies="off", max_hours=1.0, max_steps=9000, logistics=None, instance=10,
                           tag="t", no_render=True, skill_checkpoint=None, wall_limit_min=0.03, lock_file="")
    missing: list = []
    paths = le.run_set(a, missing)
    assert [p.name for p in paths] == ["logi_t_off_s2.jsonl"]  # only the game that exited 0 is scored
    assert not [f for f in out.glob("logi_t_off_s[13].*") if f.suffix != ".log"]  # the stale trace and its sidecars are gone
    assert json.loads((out / "logi_t_off_s2.logi.json").read_text())["exit"] == 0
    text = capsys.readouterr().out
    for seed, why in ((1, "exit 1"), (3, "wall limit"), (4, "no trace")):
        assert f"missing cell: logi_t_off_s{seed}" in text and why in text
    assert [m.split(":")[0] for m in missing] == ["logi_t_off_s1", "logi_t_off_s3", "logi_t_off_s4"]
    assert "missing cell: logi_t_off_s2" not in text


# ---------------------------------------------------------------------------------------------- hand crafts and their intermediates
def _planner_net(spec, recipe):
    """The planner's own account of one hand craft started with every raw item in stock and no intermediate: (gain - consume)."""
    codec = MacroCodec(spec)
    raw = torch.tensor([[1e6 if spec.item_hand[i] < 0 else 0.0 for i in range(spec.n_items)]])
    ok, consume, gain, _ = codec.craft_execute(raw, torch.ones(1, spec.n_techs, dtype=torch.bool), torch.tensor([spec.hand.index(recipe)]))
    return gain[0] - consume[0]


def test_a_hand_craft_counts_the_intermediates_the_planner_crafts_for_it():
    """docs/MACRO_SPEC.md section 7: the game's statistics count the intermediate crafts.  hand_flows takes them from MacroCodec's planner."""
    spec = SPEC
    prod, ing = flow.hand_flows(spec, [{"action": "craft(electric-mining-drill)", "valid": True}])
    assert prod["electric-mining-drill"] == 1.0
    assert prod["iron-gear-wheel"] == 5.0 and prod["electronic-circuit"] == 3.0  # the drill's 5 gears and 3 circuits, crafted by hand
    assert prod["copper-cable"] == 10.0 and ing["copper-cable"] == 9.0           # 9 cables needed, 5 crafts of 2: the surplus one returns
    assert ing["iron-gear-wheel"] == 5.0 and ing["electronic-circuit"] == 3.0 and ing["iron-plate"] == 10.0 + 10.0 + 3.0
    assert flow.hand_and_mined(spec, [{"action": "craft(electric-mining-drill)", "valid": True}])["iron-gear-wheel"] == 5.0
    assert flow.hand_flows(spec, [{"action": "craft(electric-mining-drill)", "valid": False}]) == ({}, {})
    # the same as the planner, for every hand recipe: net flows equal gain - consume
    for recipe in spec.hand:
        p, i = flow.hand_flows(spec, [{"action": f"craft({recipe})", "valid": True}])
        net = _planner_net(spec, recipe)
        for k, item in enumerate(spec.items):
            assert p.get(item, 0.0) - i.get(item, 0.0) == pytest.approx(float(net[k]), abs=1e-4), (recipe, item)


def test_free_supply_uses_the_stock_the_craft_was_queued_on():
    """The trace carries the stock before every decision: intermediates that came out of it are not supply (review of fe9aee1, fix 1)."""
    drill = {"action": "craft(electric-mining-drill)", "valid": True}
    before = {"iron-gear-wheel": 5.0, "electronic-circuit": 3.0, "iron-plate": 10.0}
    a0 = {"stock": dict(before)}
    a1 = {"stock": {"electric-mining-drill": 1.0}}  # the drill took all of it; nothing was crafted
    f = flow.free_supply(SPEC, [drill], a0, a1, 600.0, [before])
    assert f["iron-gear-wheel"] == 0.0 and f["electronic-circuit"] == 0.0 and f["copper-cable"] == 0.0 and f["iron-plate"] == 0.0
    assert f["electric-mining-drill"] == 0.0  # the drill is in the stock, which rose by one, and the craft made it: the two cancel
    # the stock-free count crafts the intermediates and so sees a surplus cable that no craft made
    assert flow.free_supply(SPEC, [drill], a0, a1, 600.0)["copper-cable"] > 0.0
    # half in stock: gears in stock, circuits crafted from plates and copper (the surplus cable is the only thing left over)
    half = {"iron-gear-wheel": 5.0, "iron-plate": 13.0, "copper-plate": 5.0}
    net = flow.hand_net(SPEC, [drill], [half])
    assert net["iron-gear-wheel"] == -5.0 and net["iron-plate"] == -13.0 and net["copper-plate"] == -5.0
    assert net["copper-cable"] == 1.0 and net["electric-mining-drill"] == 1.0 and net.get("electronic-circuit", 0.0) == 0.0
    # exact against the planner for every recipe on a partly stocked inventory
    for recipe in SPEC.hand[:40]:
        stock = {it: (3.0 if k % 3 == 0 else 0.0) + 50.0 * (SPEC.item_hand[k] < 0) for k, it in enumerate(SPEC.items)}
        got = flow.hand_net(SPEC, [{"action": f"craft({recipe})", "valid": True}], [stock])
        codec = MacroCodec(SPEC)
        st = torch.tensor([[float(stock[it]) for it in SPEC.items]], dtype=torch.float32)
        _, consume, gain, _ = codec.craft_execute(st, torch.ones(1, SPEC.n_techs, dtype=torch.bool), torch.tensor([SPEC.hand.index(recipe)]))
        for k, it in enumerate(SPEC.items):
            assert got.get(it, 0.0) == pytest.approx(float(gain[0, k] - consume[0, k]), abs=1e-4), (recipe, it)


def test_dry_mode_flags_a_trace_without_run_settings_or_with_a_bad_exit(game, tmp_path, capsys):
    plain = tmp_path / "a.jsonl"
    game.save(plain)
    assert "no a.logi.json" in " ".join(le.load_game(plain)["warnings"])
    bad = tmp_path / "b.jsonl"
    game.save(bad)
    (tmp_path / "b.logi.json").write_text(json.dumps({"exit": "wall limit", "enemies": False}))
    assert any("wall limit" in w for w in le.load_game(bad)["warnings"])
    good = tmp_path / "c.jsonl"
    game.save(good)
    (tmp_path / "c.logi.json").write_text(json.dumps({"exit": 0, "enemies": False}))
    assert not any("logi.json" in w for w in le.load_game(good)["warnings"])
    assert "WARNING [a.jsonl]: no a.logi.json" in le.format_results([le.load_game(plain)])


def test_free_supply_does_not_count_intermediates_a_hand_craft_made_and_used():
    drill = {"action": "craft(electric-mining-drill)", "valid": True}
    a0 = {"stock": {"iron-plate": 100.0}}
    a1 = {"stock": {"iron-plate": 100.0 - 23.0}}  # the 23 plates the drill cost, all of them through gears and circuits
    f = flow.free_supply(SPEC, [drill], a0, a1, 600.0)
    assert f["iron-gear-wheel"] == 0.0 and f["electronic-circuit"] == 0.0 and f["iron-plate"] == 0.0  # none of it is supply for the machines
    assert f["electric-mining-drill"] == pytest.approx(1.0 / 600.0)


# ---------------------------------------------------------------------------------------------- slice P of wave 2: the header of a scripted-executor game
PIECES = {"cells": "scripted", "short_belts": "scripted", "long_connect": "scripted", "poles": "scripted", "fuel_feed": "scripted",
          "site_choice": "scripted", "trips": "scripted", "clearing": "scripted", "turret_placement": "learned:ab12cd"}


def test_a_scripted_executor_game_prints_the_three_groups_and_the_piece_table_and_is_never_called_unassisted(game):
    plain = le.evaluate_trace(game, SPEC, with_eta=False)
    old = le.format_results([{**plain, "trace": "old.jsonl"}])
    assert "NOT an unassisted win" in old and "piece table" not in old and "virtual_scope in groups" not in old  # an old trace prints what it printed
    res = le.evaluate_trace(game, SPEC, with_eta=False, settings={"executor_step": "R3", "pieces": PIECES})
    h = res["header"]
    assert h["executor_step"] == "R3" and h["pieces"] == PIECES and h["scope_groups"]["accepted_rule"] == ["character_only_courier"]
    assert [len(h["scope_groups"][k]) for k in ("physics", "deciders", "accepted_rule")] == [21, 5, 1]  # no counters: all 27 assumed, split 21 + 5 + 1
    text = le.format_results([{**res, "trace": "x.jsonl"}])
    assert "scripted executor, step R3 with learned pieces ['turret_placement']" in text
    assert ("piece table: cells scripted, short_belts scripted, long_connect scripted, poles scripted, fuel_feed scripted, site_choice scripted, "
            "trips scripted, clearing scripted, turret_placement learned:ab12cd") in text
    assert "physics classes (the game would do it differently) 21 of 21" in text and "scripted deciders (a script chooses, the game runs it) 5 of 5" in text
    assert "the accepted rule (the character is the courier) 1 of 1: character_only_courier" in text
    assert "unassisted" not in text  # a game run by scripts is labelled as such
    # a step without its piece table is not a result
    nopieces = le.evaluate_trace(game, SPEC, with_eta=False, settings={"executor_step": "R2"})
    assert "PIECE TABLE NOT RECORDED" in le.format_results([{**nopieces, "trace": "y.jsonl"}])
    # games with different piece tables are in different blocks
    other = le.evaluate_trace(game, SPEC, with_eta=False, settings={"executor_step": "R3", "pieces": {**PIECES, "turret_placement": "scripted"}})
    assert le.format_results([{**res, "trace": "a"}, {**other, "trace": "b"}]).count("== variant") == 2
    with pytest.raises(ValueError, match="unknown pieces"):
        le.evaluate_trace(game, SPEC, with_eta=False, settings={"pieces": {"belts": "scripted"}})


def test_the_audit_status_of_a_game_follows_its_executor_step(tmp_path):
    from test_trace import _honest, _write as write_lines
    sp = MacroSpec(SPEC.gd, logistics="inserters")
    tr = _game(sp, 0.6)
    path = tmp_path / "s.jsonl"
    tr.save(path)
    from factorio_rl.trace import min_virtual_scope
    declared = list(min_virtual_scope(sp, "R3"))
    write_lines(tmp_path / "s.counters.jsonl", _honest(tr, sp, virtual_scope=declared))
    r = le.load_game(path)
    assert r["header"]["audit"]["status"] == "failed" and "claims realism" in " ".join(r["header"]["audit"]["problems"])  # no step: the stage 1 rule
    assert r["header"]["step_note"] == le.STEP_NOT_RECORDED and "step not recorded, audited under the R1 rule" in le.format_results([r])  # counters but no step: said, not silent
    (tmp_path / "s.logi.json").write_text(json.dumps({"executor_step": "R3", "pieces": PIECES, "exit": 0, "enemies": False}))
    r = le.load_game(path)
    assert r["header"]["audit"]["status"] == "audited" and r["header"]["executor_step"] == "R3"
    assert r["header"]["scope_groups"]["deciders"] == ["planner_site_choice", "port_selection", "pole_lattice_wiring"]  # R3's declaration, grouped
    assert "AUDIT AUDITED" in le.format_results([r]) and "virtual_scope in groups" in le.format_results([r])
    assert r["header"]["step_note"] is None and "step not recorded" not in le.format_results([r])
    (tmp_path / "s.logi.json").write_text(json.dumps({"executor_step": "R3", "pieces": PIECES, "no_repairs": True}))
    r = le.load_game(path)
    text = le.format_results([r])
    assert r["header"]["no_repairs"] is True and "no repairs (operator label)" in text and "caps off" not in text  # printed whenever used; caps_off is the spec's, off here
    assert le.executor_label({"executor_step": "R5", "pieces": None, "no_repairs": False}, True).count("caps off") == 1


def test_run_mode_labels_the_games_with_the_declared_step_and_pieces():
    import argparse
    ns = lambda **kw: argparse.Namespace(**{"executor_step": None, "piece": [], "caps_off": False, "no_repairs": False, **kw})
    assert le.executor_settings(ns()) == {}  # nothing declared, nothing written: a default run is what it was
    got = le.executor_settings(ns(executor_step="R4", piece=["cells=scripted", "trips=learned:ff00"]))
    assert got == {"executor_step": "R4", "pieces": {"cells": "scripted", "trips": "learned:ff00"}}
    with pytest.raises(ValueError, match="unknown pieces"):
        le.executor_settings(ns(piece=["roads=scripted"]))
    with pytest.raises(ValueError, match="expected"):
        le.executor_settings(ns(piece=["cells=learned"]))

@pytest.mark.skipif(os.name == "nt", reason="POSIX: an orphan is re-parented, so the parent link cannot prove it ours (Windows keeps the link)")
def test_a_server_that_outlives_play_py_is_found_by_the_instance_lock_and_only_when_nobody_owns_the_directory(monkeypatch, tmp_path):
    """Issue 26.  ``play.py`` dies and leaves its server: on POSIX the server's parent is no longer ``play.py`` by the time the search runs, so the
    parent rule finds nothing.  With the lock of the instance directory in hand (nobody owns it) the server of this game's window is stopped;
    a server on a directory that a live process owns, one of another checkout, and one from before the game are left alone.  Real processes."""
    import shutil
    import signal
    import subprocess

    from factorio_rl import instance as _instance, paths as _paths

    inst = tmp_path / "main" / ".instances"
    monkeypatch.setattr(_paths, "INSTANCES_DIR", inst)
    exe = tmp_path / "bin" / "factorio"
    exe.parent.mkdir()
    shutil.copy(os.path.realpath("/bin/sh"), exe)  # a "server": this very file is its executable image, and it waits on a pipe nobody writes to
    monkeypatch.setattr(_paths, "factorio_binary", lambda home=None: exe)
    for i in (94, 95):
        (inst / f"inst{i}").mkdir(parents=True)
    other = tmp_path / "other" / ".instances" / "inst94"
    other.mkdir(parents=True)

    def server_args(wd, tag):
        fifo = tmp_path / f"{tag}.fifo"
        os.mkfifo(fifo)
        return [str(exe), "-c", 'exec 3<>"$3"; read x <&3', "--start-server", f"{wd}/saves/s.zip", "-c", str(fifo), "-c", f"{wd}/config.ini"]

    # a stand-in for play.py: takes the lock of its instance as FactorioInstance does, starts the server in a session of its own, says its pid, dies
    code = ("import fcntl, json, subprocess, sys, time\n"
            "args, lock, out = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
            "f = open(lock, 'w'); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "p = subprocess.Popen(args, start_new_session=True)\n"
            "open(out, 'w').write(str(p.pid)); time.sleep(0.3); sys.exit(1)\n")

    def play(wd, tag):
        out = tmp_path / f"{tag}.pid"
        proc = subprocess.Popen([sys.executable, "-c", code, json.dumps(server_args(wd, tag)), str(wd / ".pylock"), str(out)], start_new_session=True)
        assert proc.wait(timeout=30) == 1
        return proc, int(out.read_text())

    def alive(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def gone(pid):
        for _ in range(50):
            if not alive(pid):
                return True
            time.sleep(0.1)
        return False

    started = []
    try:
        before, old = play(inst / "inst94", "old")  # a server of an earlier game on the same directory
        started.append(old)
        time.sleep(2.2)
        t0 = time.time()
        proc, ours = play(inst / "inst94", "ours")
        _, owned = play(inst / "inst95", "owned")
        _, foreign = play(other, "foreign")
        started += [ours, owned, foreign]
        assert all(alive(p) for p in started)
        assert int(Path(f"/proc/{ours}/stat").read_text().rsplit(")", 1)[1].split()[1]) != proc.pid  # re-parented: the parent rule cannot see it
        assert le.server_pids(94, proc.pid, t0) == [] and le.server_pids(94, proc.pid, t0, orphans=True) == [ours]
        # a live owner of inst95 (another run): nothing there is touched
        keeper = open(inst / "inst95" / ".pylock", "a")
        _instance._lock_file(keeper)
        try:
            assert le.kill_leftover_servers(95, proc.pid, t0) == [] and alive(owned)
        finally:
            _instance._unlock_file(keeper)
            keeper.close()
        method = le.kill_tree(proc, instance_id=94, since=t0)
        assert method.startswith("already exited") and f"pid {ours}" in method and "leftover" in method
        assert gone(ours) and alive(old) and alive(owned) and alive(foreign)
        assert le.kill_tree(proc, instance_id=94, since=t0) == "already exited"  # nothing left of this game
        # the process table cannot be read: said in the result, not raised out of the caller's finally
        monkeypatch.setattr(le, "_process_table", lambda: (_ for _ in ()).throw(subprocess.TimeoutExpired("ps", 20)))
        assert "failed (TimeoutExpired" in le.kill_tree(proc, instance_id=94, since=t0)
    finally:
        for pid in started:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
