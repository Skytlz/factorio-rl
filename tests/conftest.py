"""Every job that any test plans with ``solvers.trips`` is checked by the independent ``validate.validate_plan`` (issues 12 and 21).

The check lives in ``plan_job`` itself, switched on by the environment variable ``trips.VALIDATE_ENV`` for the whole session, so no fixture scope, no
monkeypatch and no broad ``except`` in a test can bypass it: a refused plan raises ``PlanInvalid`` AND is recorded in ``trips.VALIDATION['failures']``,
which fails the session at the end even if a test swallowed the exception.  The terminal summary reports how much was validated."""
import os

os.environ.setdefault("FACTORIO_RL_VALIDATE_PLANS", "1")      # before any solver module is used; trips.VALIDATE_ENV names this variable


def pytest_sessionfinish(session, exitstatus):
    from factorio_rl.solvers import trips
    if trips.VALIDATION["failures"] and session.exitstatus == 0:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter):
    from factorio_rl.solvers import trips
    v = trips.VALIDATION
    terminalreporter.write_line(f"validate_plan on every planned job: {v['plans']} plans, {v['on_grid']} on a grid, {v['mine_on_grid']} mine and "
                                f"{v['throw_on_grid']} throw steps on a grid, {len(v['failures'])} failures swallowed or not")
    if v["failures"]:
        terminalreporter.write_line(f"validate_plan FAILURES: {v['failures'][:3]}", red=True)