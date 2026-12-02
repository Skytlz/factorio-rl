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
_WINDOWS_CANDIDATES = (
    r"C:\Program Files (x86)\Steam\steamapps\common\Factorio",
    r"C:\Program Files\Steam\steamapps\common\Factorio",
    r"C:\Program Files\Factorio",
    r"C:\Factorio",
    "~/factorio",
    "~/Factorio",
    "~/AppData/Local/Programs/Factorio",
)


def _windows_steam_candidates() -> list[str]:
    """Factorio dirs inside every Steam library (registry SteamPath + libraryfolders.vdf)."""
    out: list[str] = []
    try:
        import re
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            steam = Path(winreg.QueryValueEx(k, "SteamPath")[0])
        libs = [steam]
        vdf = steam / "steamapps" / "libraryfolders.vdf"
        if vdf.exists():
            libs += [Path(m.replace("\\\\", "\\")) for m in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(encoding="utf-8", errors="replace"))]
        out = [str(lib / "steamapps" / "common" / "Factorio") for lib in libs]
    except Exception:  # no Steam, or not Windows
        pass
    return out


def factorio_home() -> Path:
    """Root of the Factorio install (contains bin/ and data/). Override with $FACTORIO_HOME."""
    env = os.environ.get("FACTORIO_HOME")
    cands = [env] if env else []
    if os.name == "nt":
        cands += list(_WINDOWS_CANDIDATES) + _windows_steam_candidates()
    else:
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
    exe = ".exe" if os.name == "nt" else ""
    for rel in (f"bin/x64_/factorio{exe}", f"bin/x64/factorio{exe}"):
        p = home / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"no factorio binary under {home}/bin")


def api_docs_dir(home: Path | None = None) -> Path:
    """Offline copy of https://lua-api.factorio.com/latest/ shipped with the game (doc-html)."""
    return (home or factorio_home()) / "doc-html"
