"""Filesystem locations: the Factorio install, the bridge mod, per-instance write dirs."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOD_ROOT = PROJECT_ROOT / "mod"
MOD_NAME = "factorio_rl_bridge"
INSTANCES_DIR = Path(os.environ.get("FACTORIO_RL_INSTANCES", PROJECT_ROOT / ".instances"))
RUNS_DIR = PROJECT_ROOT / "runs"
GAMEDATA_CACHE = PROJECT_ROOT / "factorio_rl" / "gamedata" / "cache"

_CANDIDATES = (
    "~/.local/share/Steam/steamapps/common/Factorio",
    "~/.steam/steam/steamapps/common/Factorio",
    "~/factorio",
    "/opt/factorio",
)


def factorio_home() -> Path:
    """Root of the Factorio install (contains bin/ and data/). Override with $FACTORIO_HOME."""
    env = os.environ.get("FACTORIO_HOME")
    cands = [env] if env else []
    cands += list(_CANDIDATES)
    for c in cands:
        p = Path(c).expanduser()
        if (p / "data" / "base" / "info.json").exists():
            return p.resolve()
    raise FileNotFoundError(
        "Factorio install not found. Set FACTORIO_HOME to the directory that contains bin/ and data/."
    )


def factorio_binary(home: Path | None = None) -> Path:
    home = home or factorio_home()
    for rel in ("bin/x64_/factorio", "bin/x64/factorio"):
        p = home / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"no factorio binary under {home}/bin")


def api_docs_dir(home: Path | None = None) -> Path:
    """Offline copy of https://lua-api.factorio.com/latest/ shipped with the game (doc-html)."""
    return (home or factorio_home()) / "doc-html"
