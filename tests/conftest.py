"""Every job that any test plans with ``solvers.trips`` is checked by ``trips.validate_plan``: reach at every stop, walkable ground at every parked point,
a reach and a target recorded on every step that needs one (issue 12)."""
import pytest


@pytest.fixture(autouse=True)
def _every_planned_job_is_valid(monkeypatch):
    from factorio_rl.solvers import trips   # imported here, so a test that imports it in its own body is covered too
    run = trips._Planner.run

    def checked(self):
        plan = run(self)
        errs = trips.validate_plan(plan)
        assert not errs, errs
        return plan
    monkeypatch.setattr(trips._Planner, "run", checked)
    yield
