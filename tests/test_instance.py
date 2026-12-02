"""Smoke tests for the launcher + bridge (need a local Factorio install)."""
import pytest

from factorio_rl.instance import FactorioInstance, map_gen_settings

pytestmark = pytest.mark.factorio


@pytest.fixture(scope="module")
def inst():
    with FactorioInstance(instance_id=90) as i:
        save = i.create_map("smoke", seed=1234, map_gen_settings=map_gen_settings())
        i.start(save)
        yield i


def test_instance_directory_has_one_owner(inst):
    from factorio_rl.instance import FactorioError
    with pytest.raises(FactorioError, match="already in use"):
        FactorioInstance(instance_id=90)


def test_bridge_ping(inst):
    assert inst.call("ping", echo=[1, "a"]) == {"pong": True, "tick": inst.tick(), "echo": [1, "a"]}
    info = inst.call("info")
    assert info["tick_paused"] is True
    assert "factorio_rl_bridge" in info["mods"] and "space-age" not in info["mods"]


def test_exact_tick_stepping(inst):
    t0 = inst.tick()
    inst.run_ticks(600)
    assert inst.tick() == t0 + 600
    inst.run_ticks(1)
    assert inst.tick() == t0 + 601


def test_unknown_op_is_reported(inst):
    from factorio_rl.instance import BridgeError
    with pytest.raises(BridgeError):
        inst.call("definitely_not_an_op")


def test_large_payload_roundtrip(inst):
    out = inst.lua("rcon.print(string.rep('x', 300000))")
    assert len(out.rstrip("\n")) == 300000
