"""Smoke tests for the launcher + bridge (need a local Factorio install)."""
import os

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


@pytest.mark.parametrize("mod", ["factorio_rl_bridge", "factorio_rl_micro"])
def test_a_new_map_stands_paused_at_tick_zero_at_every_start(mod):
    """The mod pauses the map when it is created, so the tick an episode starts at does not depend on how long the
    server took to accept its first command (it used to: 2 to 4 ticks on one machine).  Both mods use the same
    instance id in turn: the launcher removes the mod links an earlier use left behind (both define /rl)."""
    with FactorioInstance(instance_id=93, mods=(mod,)) as i:
        if os.name == "nt":  # a symlink, a junction or a marked copy
            assert sorted(p.name for p in i.mods_dir.iterdir() if p.is_dir()) == [mod]
        else:
            assert sorted(p.name for p in i.mods_dir.iterdir() if p.is_symlink()) == [mod]
        for _ in range(3):
            i.start(i.create_map("tick0", seed=1234, map_gen_settings=map_gen_settings()))
            info = i.call("info") if mod == "factorio_rl_bridge" else None
            assert i.tick() == 0 and i.lua("rcon.print(game.tick_paused)").strip() == "true"
            assert info is None or (info["tick"] == 0 and info["tick_paused"] is True)
            i.run_ticks(7)
            assert i.tick() == 7 and i.lua("rcon.print(game.tick_paused)").strip() == "true"
            i.stop()


def test_start_unpaused_lets_the_game_run():
    import time

    with FactorioInstance(instance_id=93) as i:
        i.start(i.create_map("running", seed=1234, map_gen_settings=map_gen_settings()), paused=False)
        assert i.lua("rcon.print(game.tick_paused)").strip() == "false"
        time.sleep(0.2)
        assert i.tick() > 0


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
