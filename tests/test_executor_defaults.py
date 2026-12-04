"""The executor's default settings that the docs and the scripts state (mod/factorio_rl_bridge/scripts/macro.lua, DEFAULT_CFG).

Pure: reads the Lua source; no game is started.  The behaviour of the settings in the real game is tested in
tests/test_real_macro.py (`test_the_oil_search_widens_until_min_wells_are_known`).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MACRO_LUA = ROOT / "mod" / "factorio_rl_bridge" / "scripts" / "macro.lua"


def _default_cfg() -> dict:
    src = MACRO_LUA.read_text(encoding="utf-8")
    start = src.index("local DEFAULT_CFG = {")
    block = src[start:src.index("\n}", start)]  # up to the table's closing brace
    return {k: int(re.search(rf"^\s{{2}}{k}\s*=\s*(\d+)", block, re.M).group(1)) for k in ("min_wells", "max_wells")}


def test_min_wells_default_is_eight():
    """Three (the old default) leaves about one real map in five with too few wells for the trained policies (docs/PPO.md
    section 13); eight finds 13 - 24 wells on those maps.  The simulator samples its own well count and is not tied to it."""
    cfg = _default_cfg()
    assert cfg["min_wells"] == 8
    assert cfg["min_wells"] <= cfg["max_wells"]  # the survey keeps at most max_wells wells: min_wells above it could never be met


def test_the_docs_and_scripts_name_the_same_default():
    """No text states the old default as the current one."""
    for rel in ("scripts/play.py", "scripts/eval_real.py", "scripts/pole_survey.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert re.search(r"its default, 8|the executor's own, 8", text), rel
    assert "(8 by default;" in (ROOT / "docs" / "MACRO_SPEC.md").read_text(encoding="utf-8")
    assert "`min_wells` (8 by default)" in (ROOT / "docs" / "EXECUTOR.md").read_text(encoding="utf-8")
