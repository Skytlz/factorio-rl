"""The mod's log of a REAL-BUILDER game, format 4 (confirmation review of issue 40, fix 1): every job the real builder runs has a job_start, a job (with the hash of the record) and a
job_skill line, and the whole job log is witnessed.  The real builder starts its jobs in macro_builder.lua, which calls ``skill.log_start`` when the job begins (fix-executor-walks; before it
wrote none and macro_skill.lua's ``finish`` wrote the start with the end, marked ``late``).  Game test: hold the game lock (``.factorio_game.lock`` beside the repository), instance 23:  ``pytest tests/test_job_log_game.py -m factorio -s``."""
from __future__ import annotations

import types

import pytest

import factorio_rl.trace as T
from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.exec_builder import BuilderConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

SEED = 1234
KIND = "stone-furnace:iron-plate"
POWER_ITEMS = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 40, "coal": 400}
CELL_ITEMS = {"stone-furnace": 1, "inserter": 2, "wooden-chest": 2, "iron-ore": 400}
POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]


def test_a_real_builder_game_logs_the_start_the_end_and_the_skill_of_every_job_and_is_witnessed():
    spec = MacroSpec(logistics="inserters")
    be = RealBackend(spec, 1, instance_ids=[23], seed=SEED,
                     cfg=RealConfig(reseed=False, measure_logistics=True, builder=BuilderConfig(), record_log=True))
    try:
        be.reset()
        be.cheat(0, techs=POWER_TECHS, items=POWER_ITEMS)
        for kind in ("offshore-pump", "boiler", "steam-engine"):
            be.do(0, "build", kind)
        be.cheat(0, items=CELL_ITEMS)
        be.do(0, "build", KIND)
        for _ in range(120):
            if be.job_records[0]:
                break
            be.do(0, "wait_long")
        be.do(0, "wait")  # one more poll: the skill line is written when the job is taken
        jobs = be.job_records[0]
        assert jobs and jobs[0].get("executor") == "e3", "the real builder ran the job"
        recs, problems = T.parse_modlog(be._read_modlog(0))
        assert not problems and recs[0]["v"] == T.MODLOG_FORMAT == 10 and all(isinstance(r.get("rc"), str) and r["rc"].count("|") >= 26 for r in recs if r.get("k") == "job")
        for j in jobs:
            kinds = [r["k"] for r in recs if r.get("job") == j["job"]]
            assert kinds.count("job_start") == 1 and kinds.count("job") == 1 and kinds.count("job_skill") == 1, (j["job"], kinds)
            assert kinds.index("job_start") < kinds.index("job")
            start = [r for r in recs if r.get("job") == j["job"] and r["k"] == "job_start"][0]
            assert not start.get("late"), (j["job"], start)   # written when the job began (builder.begin calls skill.log_start), not at its end
        assert T.modlog_jobs_problems(recs, jobs, spec) == []
        tr = types.SimpleNamespace(backend="real")
        ok, why = T.jobs_witness(tr, jobs, be._read_modlog(0), spec)
        assert ok, why
    finally:
        be.close()
