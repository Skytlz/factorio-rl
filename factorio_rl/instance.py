"""Launch and control isolated headless Factorio servers.

Every ``FactorioInstance`` owns a private write-data directory (config, saves, mods,
logs) under ``.instances/instNN`` so that it never touches the user's own
``~/.factorio`` and so that many instances can run in parallel (Factorio takes a lock
on its write directory).  The game is driven through RCON bound to 127.0.0.1.

Stepping model
--------------
The bridge mod keeps the simulation frozen (``game.tick_paused = true``, from the creation of the
map on, so that a new map is started at tick 0 and not a few wall-clock-dependent ticks later).  The Python
side applies an action with an RCON command, then asks the engine to advance exactly
``n`` ticks (``game.ticks_to_run = n``) and polls until they are done.  This gives a
fully synchronous, deterministic MDP step at the engine's maximum speed (about 11k
ticks/s on an empty map on a Ryzen 7800X3D), independent of wall-clock timing.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from . import paths
from .rcon import RconClient, RconError

# DLC mods bundled with the game; the prototype targets the base game ("launch a rocket").
_BUNDLED_OPTIONAL_MODS = ("elevated-rails", "quality", "space-age", "recycler")

SERVER_SETTINGS = {
    "name": "factorio-rl",
    "description": "local RL training instance",
    "tags": [],
    "max_players": 0,
    "visibility": {"public": False, "lan": False},
    "username": "",
    "password": "",
    "token": "",
    "game_password": "",
    "require_user_verification": False,
    "max_upload_in_kilobytes_per_second": 0,
    "max_upload_slots": 5,
    "minimum_latency_in_ticks": 0,
    "max_heartbeats_per_second": 60,
    "ignore_player_limit_for_returning_players": False,
    "allow_commands": "true",
    "autosave_interval": 0,
    "autosave_slots": 1,
    "afk_autokick_interval": 0,
    "auto_pause": False,
    "auto_pause_when_players_connect": False,
    "only_admins_can_pause_the_game": True,
    "autosave_only_on_server": True,
    "non_blocking_saving": False,
    "minimum_segment_size": 25,
    "minimum_segment_size_peer_count": 20,
    "maximum_segment_size": 100,
    "maximum_segment_size_peer_count": 10,
}


class FactorioError(RuntimeError):
    pass


class BridgeError(FactorioError):
    """The bridge mod reported an error for an ``/rl`` call."""


def _lock_file(f) -> None:
    """Take an exclusive non-blocking lock on ``f``; raise OSError if another process holds it."""
    if os.name == "nt":
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)  # one byte at offset 0 (may lie past EOF)
    else:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(f) -> None:
    if os.name == "nt":
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:  # not locked by us (the lock attempt had failed)
            pass
    else:
        fcntl.flock(f, fcntl.LOCK_UN)


def _is_junction(p: Path) -> bool:
    if hasattr(os.path, "isjunction"):  # Python 3.12+
        return os.path.isjunction(p)
    try:  # 3.11: a reparse point that is not a symlink
        return bool(os.lstat(p).st_file_attributes & 0x400) and not p.is_symlink()
    except (OSError, AttributeError):  # (no st_file_attributes off Windows)
        return False


def _remove_mod_link(link: Path) -> None:
    """Remove what an earlier use of the instance directory left as a mod: a symlink, a directory junction (rmdir keeps its
    target) or the marked copy of ``_link_mod_windows``.  Anything else (a real directory, a file) is not ours and stays."""
    if link.is_symlink():
        link.unlink()
    elif _is_junction(link):
        os.rmdir(link)
    elif (link / ".factorio_rl_copy").exists():
        shutil.rmtree(link)


def _link_mod_windows(link: Path, src: Path) -> None:
    """Make ``link`` show ``src``: a symlink if permitted, else a directory junction (no admin
    rights needed), else a copy (marked, and refreshed on every call)."""
    marker = link / ".factorio_rl_copy"
    if link.is_symlink() or _is_junction(link):
        if os.path.realpath(link) == os.path.realpath(src):
            return
        link.unlink() if link.is_symlink() else os.rmdir(link)  # rmdir on a junction keeps the target
    elif link.exists():
        if not marker.exists():
            raise FactorioError(f"refusing to replace real directory {link}")
        shutil.rmtree(link)
    try:
        link.symlink_to(src, target_is_directory=True)
        return
    except OSError:  # WinError 1314: symlinks need admin rights or developer mode
        pass
    res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(src)], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL)
    if res.returncode == 0 and _is_junction(link):
        return
    shutil.copytree(src, link)
    marker.write_text("copy of " + str(src), encoding="utf-8")


def _port_free(port: int, kind: int) -> bool:
    with socket.socket(socket.AF_INET, kind) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class FactorioInstance:
    """One headless Factorio server with a private write directory.

    Parameters
    ----------
    instance_id : small integer; selects the write dir (``instNN``) and the ports
        (game UDP ``base_game_port + id``, RCON TCP ``base_rcon_port + id``).
    mods : names of directories under ``mod/`` to enable (default: the bridge mod).
    """

    def __init__(
        self,
        instance_id: int = 0,
        *,
        mods: tuple[str, ...] = (paths.MOD_NAME,),
        root: Path | None = None,
        base_game_port: int = 34300,
        base_rcon_port: int = 27300,
        password: str = "factorio-rl",
        factorio_home: Path | None = None,
        game_speed: float = 100000.0,
        idle_speed: float | None = 1000.0,
        update_threads: int | None = 1,
    ):
        self.id = int(instance_id)
        self.home = factorio_home or paths.factorio_home()
        self.binary = paths.factorio_binary(self.home)
        self.root = Path(root or paths.INSTANCES_DIR)
        self.write_dir = self.root / f"inst{self.id:02d}"
        self.saves_dir = self.write_dir / "saves"
        self.mods_dir = self.write_dir / "mods"
        self.script_output = self.write_dir / "script-output"
        self.config_path = self.write_dir / "config.ini"
        self.settings_path = self.write_dir / "server-settings.json"
        self.game_port = base_game_port + self.id
        self.rcon_port = base_rcon_port + self.id
        self.password = password
        self.mods = tuple(mods)
        self.game_speed = game_speed
        # A tick-paused server still spins its main loop 60 x game.speed times per second (a full
        # core at speed 100 000).  The speed is therefore raised only while ticks are running and
        # dropped to ``idle_speed`` in between (None: keep ``game_speed`` all the time).
        self.idle_speed = idle_speed
        # Factorio's multithreaded entity update only pays off on large factories; on the small
        # maps of RL episodes its thread pool is pure overhead (measured: see docs/EXECUTOR.md and
        # docs/MICRO.md).  None leaves the game's default.
        self.update_threads = update_threads
        self.proc: subprocess.Popen | None = None
        self.rcon: RconClient | None = None
        self._lockfile = None
        self._ups_estimate = 20000.0
        self.prepare()

    # ------------------------------------------------------------------ setup
    def prepare(self) -> None:
        for d in (self.write_dir, self.saves_dir, self.mods_dir):
            d.mkdir(parents=True, exist_ok=True)
        # One Python owner per instance directory.
        # (Windows: append mode, because opening for write truncates, which a lock held by another
        # process forbids; the file is empty either way.)
        self._lockfile = open(self.write_dir / ".pylock", "a" if os.name == "nt" else "w")
        try:
            _lock_file(self._lockfile)
        except OSError as e:
            raise FactorioError(f"instance {self.id} is already in use by another process") from e
        self.config_path.write_text(
            "[path]\n"
            f"read-data={self.home / 'data'}\n"
            f"write-data={self.write_dir}\n"
            "[other]\n"
            "check-updates=false\n"
            "autosave-interval=0\n"
            "enable-crash-log-uploading=false\n"
            + (f"update-runner-threads-count={int(self.update_threads)}\n" if self.update_threads else ""),
            encoding="utf-8",
        )
        self.settings_path.write_text(json.dumps(SERVER_SETTINGS, indent=1), encoding="utf-8")
        mod_list = [{"name": "base", "enabled": True}]
        mod_list += [{"name": m, "enabled": False} for m in _BUNDLED_OPTIONAL_MODS]
        # Mod links of an earlier owner of this instance id with other mods: the game enables every mod it finds in
        # the directory, listed or not, so a stale link would load a mod nobody asked for (two of ours define /rl).
        for old in self.mods_dir.iterdir():
            if old.name not in self.mods:
                _remove_mod_link(old)
        for m in self.mods:
            src = paths.MOD_ROOT / m
            if not (src / "info.json").exists():
                raise FactorioError(f"mod directory not found: {src}")
            link = self.mods_dir / m
            if os.name == "nt":
                _link_mod_windows(link, src)
            else:
                if link.is_symlink() or link.exists():
                    if not (link.is_symlink() and os.readlink(link) == str(src)):
                        if link.is_symlink() or link.is_file():
                            link.unlink()
                        else:
                            raise FactorioError(f"refusing to replace real directory {link}")
                if not link.exists():
                    link.symlink_to(src, target_is_directory=True)
            mod_list.append({"name": m, "enabled": True})
        (self.mods_dir / "mod-list.json").write_text(json.dumps({"mods": mod_list}, indent=1), encoding="utf-8")

    def _base_args(self) -> list[str]:
        return [str(self.binary), "-c", str(self.config_path), "--mod-directory", str(self.mods_dir)]

    def _run_tool(self, args: list[str], timeout: float = 300.0) -> str:
        res = subprocess.run(
            self._base_args() + args, capture_output=True, text=True, timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            raise FactorioError(f"factorio {' '.join(args)} failed ({res.returncode}):\n{res.stdout[-3000:]}\n{res.stderr[-2000:]}")
        return res.stdout

    # ------------------------------------------------------------------ maps
    def create_map(
        self,
        name: str = "episode",
        *,
        seed: int | None = None,
        map_gen_settings: dict | None = None,
        map_settings: dict | None = None,
    ) -> Path:
        """Generate a fresh freeplay save. Returns the path of the .zip."""
        assert not self.is_running(), "stop the server before creating a map in this instance"
        save = self.saves_dir / f"{name}.zip"
        if save.exists():
            save.unlink()
        args = ["--create", str(save)]
        if map_gen_settings is not None:
            p = self.write_dir / "map-gen-settings.json"
            p.write_text(json.dumps(map_gen_settings), encoding="utf-8")
            args += ["--map-gen-settings", str(p)]
        if map_settings is not None:
            p = self.write_dir / "map-settings.json"
            p.write_text(json.dumps(map_settings), encoding="utf-8")
            args += ["--map-settings", str(p)]
        if seed is not None:
            args += ["--map-gen-seed", str(int(seed))]
        self._run_tool(args)
        if not save.exists():
            raise FactorioError(f"map was not created: {save}\n{self.log_tail()}")
        return save

    def dump_data(self) -> Path:
        """Run ``--dump-data`` (data.raw as JSON) and return the path of the dump."""
        assert not self.is_running()
        self._run_tool(["--dump-data"])
        out = self.script_output / "data-raw-dump.json"
        if not out.exists():
            raise FactorioError("data-raw-dump.json was not produced")
        return out

    # ------------------------------------------------------------------ server lifecycle
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, save: Path | str, *, timeout: float = 120.0, paused: bool = True) -> "FactorioInstance":
        """Start the server on ``save`` and connect RCON.  Leaves the game tick-paused by default.

        A map created with one of this project's mods is paused from its creation (the mod's ``on_init``), so the
        server stands at the tick the save was written at - tick 0 for a new map - whatever the wall clock does
        between the start of the process and the first command.  ``paused=False`` lets it run."""
        if self.is_running():
            raise FactorioError("server already running")
        save = Path(save)
        if not save.exists():
            raise FactorioError(f"save not found: {save}")
        for port, kind, what in ((self.game_port, socket.SOCK_DGRAM, "game"), (self.rcon_port, socket.SOCK_STREAM, "rcon")):
            if not _port_free(port, kind):
                raise FactorioError(f"{what} port {port} is busy (instance id {self.id} in use?)")
        args = self._base_args() + [
            "--start-server", str(save),
            "--server-settings", str(self.settings_path),
            "--bind", "127.0.0.1",
            "--port", str(self.game_port),
            "--rcon-bind", f"127.0.0.1:{self.rcon_port}",
            "--rcon-password", self.password,
        ]
        out = open(self.write_dir / "server.out", "w")
        # Own session (POSIX) / own process group (Windows) so that the whole server can be signalled.
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.proc = subprocess.Popen(
            args, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            **group,
        )
        out.close()
        deadline = time.time() + timeout
        last_err: Exception | None = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise FactorioError(f"server exited during startup (code {self.proc.returncode}):\n{self.log_tail(60)}")
            try:
                self.rcon = RconClient("127.0.0.1", self.rcon_port, self.password)
                break
            except (OSError, RconError) as e:
                last_err = e
                time.sleep(0.05)
        else:
            self.stop()
            raise FactorioError(f"RCON did not come up within {timeout}s: {last_err}\n{self.log_tail(60)}")
        # The first Lua console command of a save only prints an "achievements will be
        # disabled" warning and is not executed; send a throw-away one.
        self.rcon.lua("local _ = 0")
        self.rcon.lua(f"game.speed = {self.idle_speed if self.idle_speed else self.game_speed}")
        # explicit either way: a map of this project's mods arrives paused, one made without them (mods=()) running
        self.rcon.lua(f"game.tick_paused = {'true' if paused else 'false'}")
        return self

    def stop(self, *, save: bool = False, timeout: float = 30.0) -> None:
        """Stop the server. ``save=False`` kills it outright (episodes are throw-away)."""
        if os.name == "nt" and save and self.rcon is not None and self.is_running():
            self._save_windows(timeout)
        if self.rcon is not None:
            self.rcon.close()
            self.rcon = None
        if self.proc is None:
            return
        if self.proc.poll() is None:
            if os.name == "nt":
                self._stop_windows(save, timeout)
            else:
                try:
                    if save:
                        os.killpg(self.proc.pid, signal.SIGINT)
                        self.proc.wait(timeout=timeout)
                    else:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                        self.proc.wait(timeout=10)
                except (subprocess.TimeoutExpired, ProcessLookupError):
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.proc.wait(timeout=10)
        self.proc = None

    def _save_windows(self, timeout: float) -> None:
        """Windows has no SIGINT: Factorio does not handle CTRL_BREAK (it dies with 0xC000013A
        without saving), so ``stop(save=True)`` has the server save through its own console
        command and waits for the log line that says the save is complete."""
        def finished() -> int:
            p = self.write_dir / "factorio-current.log"
            return p.read_text(encoding="utf-8", errors="replace").count("Saving finished") if p.exists() else 0

        before = finished()
        try:
            self.rcon.command("/server-save", timeout=timeout)
        except (OSError, RconError):
            return
        deadline = time.time() + timeout
        while finished() <= before and time.time() < deadline:
            time.sleep(0.05)

    def _stop_windows(self, save: bool, timeout: float) -> None:
        """Windows counterpart of the killpg branch: ``proc.kill()`` (TerminateProcess; the server has no
        child processes, and the Popen handle pins the PID). A requested save has already been
        done by ``_save_windows``."""
        proc = self.proc
        proc.kill()
        proc.wait(timeout=10)

    def close(self) -> None:
        self.stop()
        if self._lockfile is not None:
            try:
                _unlock_file(self._lockfile)
                self._lockfile.close()
            finally:
                self._lockfile = None

    def __enter__(self) -> "FactorioInstance":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # best effort: never leave orphan servers behind
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ talking to the game
    def command(self, cmd: str, timeout: float | None = None) -> str:
        if self.rcon is None:
            raise FactorioError("server not started")
        try:
            return self.rcon.command(cmd, timeout=timeout)
        except (OSError, RconError) as e:
            raise FactorioError(f"RCON failure: {e}\n{self.log_tail(40)}") from e

    def lua(self, code: str, timeout: float | None = None) -> str:
        """Execute Lua via ``/sc``; return what it passed to ``rcon.print``."""
        return self.command("/sc " + code, timeout=timeout)

    def call(self, op: str, timeout: float | None = None, **payload: Any) -> Any:
        """Call the bridge mod: ``/rl {"op": op, ...}`` -> decoded JSON ``result``.

        The mod always answers ``{"ok": true, "result": ...}`` or
        ``{"ok": false, "error": "..."}``.
        """
        payload["op"] = op
        raw = self.command("/rl " + json.dumps(payload, separators=(",", ":")), timeout=timeout)
        if not raw:
            raise BridgeError(f"empty reply for op={op!r} (is the bridge mod loaded?)\n{self.log_tail(30)}")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as e:
            raise BridgeError(f"bad JSON from bridge for op={op!r}: {raw[:500]!r}") from e
        if not msg.get("ok"):
            raise BridgeError(f"bridge error for op={op!r}: {msg.get('error')}")
        return msg.get("result")

    def tick(self) -> int:
        return int(self.lua("rcon.print(game.tick)"))

    def run_ticks(self, n: int, timeout: float = 600.0) -> None:
        """Advance the (tick-paused) game by exactly ``n`` ticks and block until done.

        The engine runs the ticks on its own; we poll ``game.ticks_to_run``.  Each poll tells
        how fast this particular run is going, so the next sleep covers most of what is left:
        a handful of polls per call whatever the speed (a map can do 1 000 or 100 000 ticks/s).
        """
        n = int(n)
        if n <= 0:
            return
        t0 = time.perf_counter()
        if self.idle_speed:
            self.lua(f"game.speed = {self.game_speed}; game.ticks_to_run = {n}")
        else:
            self.lua(f"game.ticks_to_run = {n}")
        # first look early: at most a fifth of the time the previous run's speed predicts
        time.sleep(min(0.2 * n / self._ups_estimate, 0.02))
        while True:
            left = int(self.lua("rcon.print(game.ticks_to_run)"))
            if left <= 0:
                break
            elapsed = time.perf_counter() - t0
            if elapsed > timeout:
                raise FactorioError(f"run_ticks({n}) timed out with {left} ticks left")
            done = n - left
            # the first poll can land before the engine has really started; never trust a rate
            # far below what the previous run achieved (a too-short sleep only costs a poll)
            rate = max(done / elapsed if done > 0 else 0.0, 0.5 * self._ups_estimate)
            time.sleep(min(max(0.9 * left / rate, 0.0001), 0.5))
        dt = time.perf_counter() - t0
        if self.idle_speed:
            self.lua(f"game.speed = {self.idle_speed}")
        if n >= 60 and dt > 0:
            self._ups_estimate = 0.5 * self._ups_estimate + 0.5 * (n / dt)

    @property
    def ups_estimate(self) -> float:
        return self._ups_estimate

    def log_tail(self, lines: int = 30) -> str:
        p = self.write_dir / "factorio-current.log"
        if not p.exists():
            return "(no log)"
        return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


# ---------------------------------------------------------------------- map presets
def map_gen_settings(
    *,
    resource_richness: float = 1.0,
    resource_size: float = 1.0,
    resource_frequency: float = 1.0,
    enemies: bool = False,
    cliffs: bool = False,
    water: float = 1.0,
    trees: float = 1.0,
    starting_area: float = 1.0,
    seed: int | None = None,
) -> dict:
    """Map-generation settings for ``--create`` (see data/map-gen-settings.example.json).

    Defaults are the vanilla freeplay generator with enemies and cliffs switched off:
    the prototype does not model combat (see DESIGN.md, "Scope").
    """
    res = {"frequency": resource_frequency, "size": resource_size, "richness": resource_richness}
    return {
        "width": 0,
        "height": 0,
        "starting_area": starting_area,
        "peaceful_mode": not enemies,
        "autoplace_controls": {
            "coal": dict(res),
            "stone": dict(res),
            "copper-ore": dict(res),
            "iron-ore": dict(res),
            "uranium-ore": dict(res),
            "crude-oil": dict(res),
            "water": {"frequency": 1, "size": water},
            "trees": {"frequency": 1, "size": trees},
            "enemy-base": {"frequency": 1 if enemies else 0, "size": 1 if enemies else 0},
        },
        "cliff_settings": {
            "name": "cliff",
            "cliff_elevation_0": 10,
            "cliff_elevation_interval": 40,
            "richness": 1 if cliffs else 0,
        },
        "property_expression_names": {},
        "starting_points": [{"x": 0, "y": 0}],
        "seed": seed,
    }
