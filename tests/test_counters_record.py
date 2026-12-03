"""The executor's counters line (logi-counters/3) built from what the mod sends: no game needed (docs/EXECUTOR.md section 14.1)."""
import json

import pytest

from factorio_rl.envs.real_backend import RealBackend
from factorio_rl.spec import MacroSpec
from factorio_rl.trace import COUNTERS_FORMAT, FLOW_SCOPES, OTHER_MOVES, load_counters


def _bare_backend(spec: MacroSpec) -> RealBackend:
    be = object.__new__(RealBackend)  # its record builders only need the spec
    be.spec = spec
    return be


def test_the_counters_record_follows_logi_counters_3_and_survives_a_round_trip(tmp_path):
    spec = MacroSpec()
    be = _bare_backend(spec)
    # what the mod sends: Lua's empty tables arrive as []; steam is a name of the game data, not an item of the spec
    res = {"t": 600.0, "virtual_scope": ["ingredients", "products"],
           "moved": {"ingredients": {"inserted": {"iron-ore": 10}, "removed": []},
                     "products": {"inserted": [], "removed": {"iron-plate": 8.0}},
                     "steam": {"inserted": {"steam": 4.5}, "removed": {"steam": 5.0}}},
           "produced": {"iron-plate": 8, "iron-ore": 12}, "consumed": {"iron-ore": 9}, "lost": [], "rebuilt": {"poles": 2},
           "other": {"pickup": [], "mine": {"wood": 4}, "cheat": [], "drill_moved": {"burner-mining-drill": 1}, "ore_moved": {"iron-ore": 7}}, "placed": 3,
           "cleared": {"trees": 1, "rocks": 0}}
    rec = be._counters_record(res, None)
    assert rec["format"] == COUNTERS_FORMAT == "logi-counters/3" and set(rec["moved"]) == set(FLOW_SCOPES)
    assert "moved_unlisted" not in rec and "real_moves" not in rec
    assert rec["moved"]["steam"] == {"inserted": {"steam": 4.5}, "removed": {"steam": 5.0}}
    assert rec["path"]["steam"] == {"consumed": 0.0, "daemon_inserted": 4.5, "produced": 0.0, "daemon_removed": 5.0}
    assert rec["path"]["iron-ore"] == {"consumed": 9.0, "daemon_inserted": 10.0, "produced": 12.0, "daemon_removed": 0.0}
    assert set(rec["other_moves"]) == set(OTHER_MOVES) and rec["other_moves"]["mine"] == {"wood": 4.0}
    assert rec["other_moves"]["drill_moved"] == {"burner-mining-drill": 1.0} and rec["other_moves"]["cheat"] == {}
    assert rec["other_moves"]["ore_moved"] == {"iron-ore": 7.0}
    assert rec["entities"]["rebuilt"]["poles"] == 2.0 and rec["entities"]["lost"]["machines"] == 0.0
    with_cells = be._counters_record({**res, "real": {"iron-ore": 9, "iron-plate": 8.0}}, None)  # sent only once a cell has stood
    assert with_cells["real_moves"] == {"iron-ore": 9.0, "iron-plate": 8.0}
    assert "real_moves" not in be._counters_record({**res, "real": []}, None)
    later = be._counters_record({**res, "t": 1200.0, "virtual_scope": ["products", "ingredients"]}, rec["virtual_scope"])
    p = tmp_path / "x.counters.jsonl"
    p.write_text(json.dumps(rec) + "\n" + json.dumps(later) + "\n", encoding="utf-8")
    assert len(load_counters(p, spec.gd.items)) == 2  # the names are the game data's (steam is one)
    with pytest.raises(Exception, match="virtual_scope changed"):
        be._counters_record({**res, "virtual_scope": ["ingredients"]}, rec["virtual_scope"])
    with pytest.raises(Exception, match="not in the game data"):
        be._counters_record({**res, "moved": {"ingredients": {"inserted": {"no-such-item": 1}, "removed": []}}}, None)
