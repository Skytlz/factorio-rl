"""GameData.blocks_character against the game's own collision masks (Factorio 2.1.25): for every entity prototype the game and GameData both know,
``prototypes.entity[n].collision_mask.layers.player`` must equal what GameData says, so that ``NO_PLAYER_BY_DEFAULT`` cannot drift silently with a new game version.
Instance 97 (the allowed range is 90 to 97); run under the game lock (``.factorio_game.lock``)."""
import pytest

from factorio_rl.gamedata import model
from factorio_rl.gamedata.model import GameData
from test_probes_real import SEED, _start

pytestmark = pytest.mark.factorio


@pytest.fixture(scope="module")
def game():
    yield from _start(97, SEED, "probe_mask_gamedata")


def _mismatches(rows, gd):
    return [(n, typ, bool(player), gd.blocks_character(n)) for n, typ, player in rows
            if (n in gd.collision_boxes or n in gd.entity_types) and bool(player) != gd.blocks_character(n)]


def test_blocks_character_agrees_with_the_games_collision_masks(game):
    r = game.J("""
        local t = {}
        for n, p in pairs(prototypes.entity) do
          local m = p.collision_mask
          t[#t + 1] = {n, p.type, (m and m.layers and m.layers.player) and true or false}
        end
        R.rows = t""")
    rows, gd = r["rows"], GameData.load()
    assert len(rows) > 300 and sum(1 for n, _, _ in rows if n in gd.collision_boxes) > 250
    assert _mismatches(rows, gd) == []
    # the test can fail: flip the default of one type and it does (belts are walked over; chests are not)
    for typ, name in (("transport-belt", "transport-belt"), ("container", "wooden-chest")):
        flipped = set(model.NO_PLAYER_BY_DEFAULT) ^ {typ}
        old = model.NO_PLAYER_BY_DEFAULT
        model.NO_PLAYER_BY_DEFAULT = frozenset(flipped)
        try:
            assert any(m[0] == name for m in _mismatches(rows, gd)), typ
        finally:
            model.NO_PLAYER_BY_DEFAULT = old
