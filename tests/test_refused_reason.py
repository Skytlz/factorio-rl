"""The trace's ``refused`` key of a BUILD step (docs/LOGI_EVAL.md 5.4: null when the BUILD was accepted, else the reason) carries every reason the
executor refused a BUILD for: the "blocked: ..." refusals and the executor's fail() reasons, a BUILD the mask allowed that the executor could not carry
out (issue 64's no-op BUILDs: "needs N electric poles" after the job went flat).  ``RealBackend._step_one`` with a stub game: no install, no instance."""
import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData

KIND = "stone-furnace:iron-plate"


@pytest.fixture(scope="module")
def spec():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    from factorio_rl.spec import MacroSpec
    return MacroSpec(GameData.load())


class StubGame:
    """Answers ``macro_step`` with ``answer``; nothing else is called with the observation read stubbed."""
    idle_speed = 0

    def __init__(self):
        self.answer: dict = {"ok": True}

    def call(self, op, **kw):
        assert op == "macro_step", op
        return self.answer


def stub_backend(spec, game):
    from factorio_rl.envs.real_backend import RealBackend, RealConfig
    be = object.__new__(RealBackend)
    be.spec, be.cfg, be.instances, be._builder = spec, RealConfig(), [game], None
    be.last_refused, be.last_reject = [None], [None]
    be.rejected_actions, be.blocked_actions, be.busy_refusals = [0], [0], [0]
    be._obs, be.env_ticks, be.env_step_seconds, be._ups = [{"tick": 0}], [0], [0.0], [60.0]
    be._read_obs = lambda i, ticks: {"tick": be._obs[i]["tick"] + ticks}
    return be


def test_every_refusal_of_a_build_has_its_reason_and_an_accepted_step_clears_it(spec):
    game = StubGame()
    be = stub_backend(spec, game)
    build = spec.encode_action("build", KIND)
    why = f"build {KIND}: needs 2 electric poles"  # the executor's fail() after the job went flat (issue 64)
    game.answer = {"ok": False, "err": why}
    be._step_one(0, build)
    assert be.last_refused[0] == why and be.rejected_actions[0] == 1 and be.last_reject[0] == f"build({KIND}): {why}"
    assert be.busy_refusals[0] == 0 and be.blocked_actions[0] == 0  # counted as a rejection, not as a block
    game.answer = {"ok": True}
    be._step_one(0, build)
    assert be.last_refused[0] is None and be.rejected_actions[0] == 1  # accepted: null, the counter keeps the earlier one
    busy = "blocked: builder_busy: the builder is busy with job 3"
    game.answer = {"ok": False, "err": busy}
    be._step_one(0, build)
    assert be.last_refused[0] == busy and be.busy_refusals[0] == 1 and be.rejected_actions[0] == 1  # unchanged: a block is not a rejection
    enemies = f"blocked: build {KIND}: enemy units on the site"
    game.answer = {"ok": False, "err": enemies}
    be._step_one(0, build)
    assert be.last_refused[0] == enemies and be.blocked_actions[0] == 1 and be.last_reject[0] == f"build({KIND}): {why}"
    game.answer = {"ok": True}
    be._step_one(0, spec.A_WAIT)
    assert be.last_refused[0] is None
