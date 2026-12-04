"""The mod's log against what runs outside the executor's protocol, in a real game (docs/LOGI_EVAL.md 5.6, "what runs outside the protocol").

Game tests: hold the game lock (``.factorio_game.lock`` beside the repository), instance id 30.  Every test drives a short recorded game (``RealConfig.record_log``)
and reads the mod's own log of it:

* ``macro_test_kill_cell`` is a test-only op: without ``test_ops`` at reset (``RealConfig.test_ops``, which scripts/play.py never sets) the mod refuses it;
* a state-changing op outside the protocol (``macro_cheat``, ``macro_test_kill_cell``, ``macro_profile``) writes a line of kind ``op`` before it acts, and the audit
  refuses the game; the protocol's own calls (steps, evidence, the audit's ``macro_ground_ore``) write nothing but their own lines;
* a console command other than the bridge's ``/rl`` (RCON ``/sc``, ``/c``) writes a line of kind ``console``.

Tests that use ``macro_cheat`` elsewhere (tests/test_real_macro.py, test_exec_builder_game.py, test_issue15_mod.py) never read a log: their backends are made without
``record_log``, so the mod keeps none and there is nothing to refuse.  They are unaffected."""
from __future__ import annotations

import types

import pytest

import factorio_rl.trace as T
from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.instance import BridgeError
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio

SEED = 1234


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


def _game(spec, **cfg):
    be = RealBackend(spec, 1, instance_ids=[30], seed=SEED, cfg=RealConfig(reseed=False, record_log=True, **cfg))
    be.reset()
    return be


def _wait(be, spec, n=2):
    verb, arg = spec.decode_action(spec.A_WAIT)
    for _ in range(n):
        be.do(0, verb, arg)
    be.raw()


def _log(be):
    recs, problems = T.parse_modlog(be._read_modlog(0))
    assert not problems, problems
    return recs


def _audit_text(spec, be):
    """``audit_modlog`` of the game's log against a trace of no decisions (the op and console findings come before the comparison with decisions)."""
    tr = types.SimpleNamespace(steps=[], start={"t": 0.0})
    return T.audit_modlog(spec, tr, be._read_modlog(0))


def test_the_kill_op_refuses_without_the_test_flag_and_play_py_never_sets_it(spec):
    be = _game(spec)
    try:
        assert RealConfig().test_ops is False
        _wait(be, spec)
        with pytest.raises(BridgeError, match="test-only op"):
            be.instances[0].call("macro_test_kill_cell")
        kinds = [r["k"] for r in _log(be)]
        assert "op" not in kinds  # a refused op changed nothing: nothing to log
        assert "test_ops" not in open("scripts/play.py", encoding="utf-8").read()
    finally:
        be.close()


def test_the_kill_op_works_with_the_flag_and_the_log_names_it(spec):
    be = _game(spec, test_ops=True)
    try:
        _wait(be, spec)
        be.instances[0].call("macro_test_kill_cell")  # no cell stands in a bare game: it answers kind None, but it was asked to act and says so
        ops = [r for r in _log(be) if r["k"] == "op"]
        assert [r["op"] for r in ops] == ["macro_test_kill_cell"]
        probs = _audit_text(spec, be)
        assert any("macro_test_kill_cell" in p and f"tick {ops[0]['tick']}" in p for p in probs), probs
    finally:
        be.close()


def test_a_cheat_and_a_profile_run_are_logged_and_refused_by_the_audit(spec):
    be = _game(spec)
    try:
        _wait(be, spec)
        be.cheat(0, items={"coal": 5})
        be.instances[0].command('/rl {"op":"macro_profile","n":1}')  # it prints the profiler string before its reply: not `call`
        ops = [r for r in _log(be) if r["k"] == "op"]
        assert [r["op"] for r in ops] == ["macro_cheat", "macro_profile"] and ops[0]["items"] == {"coal": 5}
        probs = _audit_text(spec, be)
        assert any("macro_cheat" in p for p in probs) and any("macro_profile" in p for p in probs), probs
    finally:
        be.close()


def test_a_console_command_is_logged_the_bridges_own_calls_and_the_audits_reads_are_not(spec):
    be = _game(spec)
    try:
        inst = be.instances[0]
        _wait(be, spec, 3)  # steps, evidence, observations: the protocol, all through /rl
        ground = inst.call("macro_ground_ore", mark=True)  # the audit's own read (scripts/play.py): a mod op, no console command
        assert ground["chunks"] > 0 and set(("iron-ore", "copper-ore", "coal", "stone")) <= set(ground)
        assert [r for r in _log(be) if r["k"] in ("console", "op")] == []
        inst.lua("rcon.print(game.tick)")  # a /sc: anything at all could run in it
        con = [r for r in _log(be) if r["k"] == "console"]
        assert len(con) == 1 and con[0]["command"] == "sc" and "game.tick" in con[0]["parameters"], con
        probs = _audit_text(spec, be)
        assert any("/sc" in p for p in probs), probs
    finally:
        be.close()


def test_a_cheat_in_a_game_that_keeps_no_log_works_as_before_and_leaves_nothing_to_refuse(spec):
    """How the game tests that use ``macro_cheat`` stay unaffected: their backend has no ``record_log``, so the mod keeps no log, writes no line and the op does what it did."""
    be = RealBackend(spec, 1, instance_ids=[30], seed=SEED, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        before = float(be.raw().stock[0, spec.item_index["coal"]])
        be.cheat(0, items={"coal": 7})
        assert float(be.raw().stock[0, spec.item_index["coal"]]) == before + 7
        assert be._read_modlog(0) is None
    finally:
        be.close()
