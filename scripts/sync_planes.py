#!/usr/bin/env python3
"""Keep the plane encoder of the micro mod and its copy in the bridge mod identical.

``mod/factorio_rl_micro/scripts/planes.lua`` is the master; ``mod/factorio_rl_bridge/scripts/planes.lua``
is generated from it (byte for byte).  Edit the master only.

    python scripts/sync_planes.py            # write the copy
    python scripts/sync_planes.py --check    # exit 1 if the copy differs (tests/test_micro.py does the same)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MASTER = ROOT / "mod" / "factorio_rl_micro" / "scripts" / "planes.lua"
COPY = ROOT / "mod" / "factorio_rl_bridge" / "scripts" / "planes.lua"


def digest(path: Path) -> str:
    """SHA-256 of the file with line endings normalised (a checkout may convert them)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="only compare; exit 1 when the copy differs or is missing")
    p.add_argument("--master", type=Path, default=MASTER)
    p.add_argument("--copy", type=Path, default=COPY)
    args = p.parse_args(argv)
    same = args.copy.exists() and digest(args.master) == digest(args.copy)
    if args.check:
        print(f"planes.lua copy {'matches' if same else 'DIFFERS from'} the master ({digest(args.master)[:12]})")
        return 0 if same else 1
    if not same:
        args.copy.parent.mkdir(parents=True, exist_ok=True)
        args.copy.write_bytes(args.master.read_bytes())
        print(f"wrote {args.copy}")
    else:
        print("copy already identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
