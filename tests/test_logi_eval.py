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
    assert res["losses"]["rebuilt"] == "not measured" and res["eta"] == "not measured"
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


def test_eta_is_measured_not_one(game):
    res = le.evaluate_trace(game, SPEC)
    eta = res["eta"]
    assert eta["overall"] is not None and 0.0 < eta["overall"] < 1.5  # a ratio of measured to ideal, not a constant
    assert eta["overall"] != 1.0 and eta["windows"] and set(eta["per_pack"]) == set(SPEC.science_packs)


def test_virtual_share_counts_both_ends_of_a_path_and_depot_chests():
    plate = {"consumed": 100.0, "daemon_inserted": 100.0, "produced": 100.0, "daemon_removed": 0.0}  # daemon feeds, an inserter empties
    gear = {"consumed": 50.0, "daemon_inserted": 0.0, "produced": 50.0, "daemon_removed": 0.0}  # fully real
    over = {"consumed": 10.0, "daemon_inserted": 30.0, "produced": 0.0, "daemon_removed": 0.0}  # depot filled ahead of use
    rec = {"format": COUNTERS_FORMAT, "t": 3600.0, "virtual_scope": ["ingredients"], "moved": {}, "path": {"iron-plate": plate, "iron-gear-wheel": gear, "copper-plate": over}}
    vs = le.virtual_share(SPEC, [rec])
    assert vs["items"]["iron-plate"]["virtual"] == 0.5  # consumer side fully virtual, producer side fully real: NOT scored as 1 or 0
    assert vs["items"]["iron-plate"]["inserted_share"] == 1.0 and vs["items"]["iron-plate"]["removed_share"] == 0.0
    assert vs["items"]["iron-gear-wheel"]["real"] == 1.0
    assert vs["items"]["copper-plate"]["virtual"] == 1.0 and vs["over"] == ["copper-plate"]  # capped at 1, and flagged
    v = lambda i: float(SPEC.item_value[SPEC.item_index[i]])
    w = {"iron-plate": 200 * v("iron-plate"), "iron-gear-wheel": 100 * v("iron-gear-wheel"), "copper-plate": 10 * v("copper-plate")}
    assert vs["virtual"] == pytest.approx((0.5 * w["iron-plate"] + 0.0 + 1.0 * w["copper-plate"]) / sum(w.values()))
    assert le.virtual_share(SPEC, [rec], t_max=10.0)["value"] is None  # no report before the mark


def test_skill_reliability_from_job_logs():
    job = lambda **kw: {"format": JOBS_FORMAT, "job": 0, "kind": "k", "t_start": 0, "t_end": 1, "ticks": 600, "placements": 10, "removed": 1, "invalid": 0,
                        "items_spent": {}, "status": "connected", "eta": 0.9, **kw}
    sk = le.skill_reliability([job(), job(eta=0.5), job(status="failed", eta=None), job(placements=20, invalid=2)])
    assert sk["jobs"] == 4 and sk["reliable_share"] == 0.5 and sk["no_eta"] == 1 and sk["mean_placements"] == 12.5
    assert sk["mean_invalid"] == 0.5 and sk["mean_game_s_per_job"] == 10.0 and sk["by_status"] == {"connected": 3, "failed": 1}
    assert le.skill_reliability([])["value"] is None


def test_counters_in_the_record_format_make_the_virtual_share_a_measurement(game, tmp_path):
    path = tmp_path / "g.jsonl"
    game.save(path)
    rec = {"format": COUNTERS_FORMAT, "t": 5000.0, "virtual_scope": ["ingredients", "products"], "moved": {},
           "path": {"iron-plate": {"consumed": 10.0, "daemon_inserted": 5.0, "produced": 10.0, "daemon_removed": 5.0}}}
    (tmp_path / "g.counters.jsonl").write_text(json.dumps(rec) + "\n")
    (tmp_path / "g.logi.json").write_text(json.dumps({"enemies": False, "max_hours": 2.0, "max_steps": 9000}))
    res = le.load_game(path)
    assert res["virtual_share"]["virtual"] == 0.5 and res["header"]["virtual_scope"] == ["ingredients", "products"]
    assert res["header"]["virtual_scope_source"] == "executor counters" and res["header"]["enemies"] == "off"
    text = le.format_results([res])
    assert "virtual_scope 2/22" in text and "0.50" in text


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
    for s in tr.steps[-6:-1]:
        s["after"]["working"] = {k: 0.0 for k in kinds}
    res = le.evaluate_trace(tr, SPEC, with_eta=False)
    assert res["survival"]["censored_at_end"] is False and res["survival"]["hours"] < res["header"]["game_hours"]
    assert res["losses"]["machines_lost"] == 0.0 and res["losses"]["per_game_hour"] == 0.0


def test_the_logistics_block_of_a_trace_reaches_the_table(tmp_path):
    spec = MacroSpec(SPEC.gd, logistics="inserters")
    tr = _game(spec, 0.5)
    k = "stone-furnace:iron-plate"
    for s in tr.steps:
        s["after"]["logistics"] = {"idle_cause": {k: {"output-full": 0.5}}, "base_extent": [40.0, 30.0], "link_tiles": 3.0}
    res = le.evaluate_trace(tr, spec, with_eta=False)
    assert res["idle_machines"]["by_cause"] == {k: {"output-full": 0.5}} and res["footprint"]["base_extent"] == [40.0, 30.0]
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
