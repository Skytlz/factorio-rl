"""The simulator's crude-oil wells (``SimConfig(oil_depletion=True)``) must lose yield as the wells of the running game do.

``scripts/oil_wells_measure.py`` makes a fresh map with five wells of known yield, each with a pumpjack powered by an electric energy
interface, takes the oil out every 20 s so that the pumpjacks never stall, and plays the same wells in the simulator; here for three
hours (the script's default is ten wells for 16 hours).  The law the simulator implements (docs/SIM.md section 6): every second of
work takes infinite_depletion_amount x min(yield, 1) / normal of yield, down to max(minimum, starting amount x minimum / normal) /
normal.  The fifth well starts at 33 % but was 150 % when the game made it (``initial_amount``), so its floor is 30 %, not 20 %.
"""
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.factorio

WELLS = [(600000, None), (330000, None), (150000, None), (66000, None), (100000, 450000)]  # (amount, initial_amount)
SNAP, SNAPS = 108000, 6  # ticks between snapshots (30 min), snapshots (3 h)


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "oil_wells_measure.py"
    spec = importlib.util.spec_from_file_location("oil_wells_measure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def measured():
    m = _script()
    return m.measure_game(WELLS, SNAPS, SNAP, instance_id=95), m.simulate(WELLS, SNAPS, SNAP)


def test_the_simulated_wells_lose_yield_as_the_game_wells_do(measured):
    from factorio_rl.gamedata.model import GameData

    game, sim = measured
    normal = GameData.load().resources["crude-oil"].normal
    setup, snaps = game["setup"], game["snaps"]
    assert setup["mprod"] == 0 and all(n == setup["eei"] for n in setup["nets"])  # every pumpjack powered, no mining productivity
    assert all(s == setup["working"] for s in snaps[-1]["status"])  # none stalled: they worked the whole time
    t0 = snaps[0]["tick"]
    for k, snap in enumerate(snaps):
        assert sim["t"][k] * 60 == pytest.approx(snap["tick"] - t0, abs=1200)  # the same game time (within one drain)
        game_y = [a / normal for a in snap["amount"]]
        assert sim["yield"][k] == pytest.approx(game_y, abs=5e-3), f"after {(snap['tick'] - t0) / 216000:.1f} h"
    # the floors: 20 % for the well that started at 22 %, 30 % for the one the game made at 150 %
    assert [snaps[-1]["amount"][i] / normal for i in (3, 4)] == pytest.approx([0.2, 0.3])
    assert sim["yield"][-1][3:5] == pytest.approx([0.2, 0.3])
    # and the oil: what the game's pumpjacks gave is what the simulated ones gave
    assert sim["produced"][-1] == pytest.approx(sum(snaps[-1]["produced"]), rel=0.01)
