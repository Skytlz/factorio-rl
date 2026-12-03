"""Every job that any test plans with ``solvers.trips`` is checked by ``trips.validate_plan``: reach at every stop, walkable ground at every parked point,
a reach and a target recorded on every step that needs one (issue 12)."""
import sys

import pytest


@pytest.fixture(autouse=True)
def _every_planned_job_is_valid(monkeypatch):
    trips = sys.modules.get("factorio_rl.solvers.trips")
    if trips is None:                    # the test file never imported the planner: nothing can be planned
        yield
        return
    run = trips._Planner.run

    def checked(self):
        plan = run(self)
        errs = trips.validate_plan(plan)
        assert not errs, errs
        return plan
    monkeypatch.setattr(trips._Planner, "run", checked)
    yield
