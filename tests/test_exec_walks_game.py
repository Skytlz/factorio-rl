"""Walks, reach and placing in the game (slice fix-executor-walks, docs/EXECUTOR.md 15.8): forest jobs of the real builder, planted by ``scripts/measure_jobs.py``.

Game tests: hold the game lock (``.factorio_game.lock`` beside the repository), instance 94; ``pytest tests/test_exec_walks_game.py -m factorio``.  Every job of the
games below must connect with no unstick mine, no reactive mining, no adjust walk (the game's ``can_reach_entity`` or ``can_place_entity`` never refused a stop of
the plan), no side step the planner did not plan, no plan refused by ``validate_plan``, and its accounted ticks must add up to its ``builder_ticks``.  They fail on
the code before the slice: seed 5 at 0.40 job 9 (1 unstick, 1 adjust, 604 ticks for 406 planned) and seed 31 at 0.40 (a side step and an adjust in job 7)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.factorio

_P = Path(__file__).resolve().parents[1] / "scripts" / "measure_jobs.py"


def _run(seed: int, density: float, jobs: int = 10) -> list:
    spec = importlib.util.spec_from_file_location("measure_jobs", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run(seed=seed, jobs=jobs, density=density, instance=94)


def _clean(lines: list) -> None:
    assert lines
    for ln in lines:
        r = ln["record"] or {}
        where = (ln["seed"], ln["density"], ln["job"])
        assert ln["plan"].get("ok") is True, (where, ln["plan"].get("why"))          # no plan refused by validate_plan, none built flat
        assert r.get("status") == "connected", (where, r.get("status"), r.get("fail_reason"))
        assert not r.get("unstuck") and not r.get("reactive") and not r.get("adjust_steps") and not r.get("side_steps"), (
            where, r.get("unstuck"), r.get("reactive"), r.get("adjust_steps"), r.get("side_steps"))
        assert sum(r["actual"].values()) == r["builder_ticks"], where


def test_seed_5_forest_040_job_9_walks_where_it_planned():
    """The seed-5 case of the seventh review: the plan's mine stop lay 0.05 inside reach, the game refused it and the adjust walk went through an inserter."""
    lines = _run(5, 0.40)
    _clean(lines)
    r = lines[9]["record"]
    assert r["builder_ticks"] <= r["planned"]["ticks"] * 1.25, (r["builder_ticks"], r["planned"]["ticks"])


def test_seed_31_forests_walk_where_they_planned():
    """Side steps and an adjust walk in the old code, and (at 0.40, job 9) a plan that stood inside the box of the chest it placed."""
    _clean(_run(31, 0.40) + _run(31, 0.50))
