"""Minimal Source-RCON client for the Factorio headless server (stdlib only).

Factorio answers every command with exactly one SERVERDATA_RESPONSE_VALUE packet whose
body is everything the command passed to ``rcon.print`` (it does not fragment at 4096
bytes the way Source engines do), so a length-prefixed read is sufficient.
"""
from __future__ import annotations

import socket
import struct
import threading

SERVERDATA_AUTH = 3
SERVERDATA_EXECCOMMAND = 2
_QUICKACK = getattr(socket, "TCP_QUICKACK", None)  # Linux only


class RconError(RuntimeError):
    pass


class RconClient:
    def __init__(self, host: str, port: int, password: str, timeout: float = 30.0):
        self.host, self.port, self.password, self.timeout = host, port, password, timeout
        self._sock: socket.socket | None = None
        self._id = 0
        self._lock = threading.Lock()
        self.connect()

    # -- wire protocol -------------------------------------------------------------
    def connect(self) -> None:
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout)
        self._sock = s
        self._send(SERVERDATA_AUTH, self.password)
        rid, _typ, _body = self._recv()
        if rid == -1:
            self.close()
            raise RconError("RCON authentication failed")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _send(self, typ: int, body: str) -> int:
        self._id = (self._id % 0x7FFFFFF0) + 1
        payload = struct.pack("<ii", self._id, typ) + body.encode("utf-8") + b"\x00\x00"
        assert self._sock is not None
        self._sock.sendall(struct.pack("<i", len(payload)) + payload)
        return self._id

    def _recvn(self, n: int) -> bytes:
        assert self._sock is not None
        chunks, got = [], 0
        while got < n:
            # Factorio writes replies larger than ~4 kB in several pieces; with Nagle on its side
            # and delayed ACKs on ours the last piece would wait ~40 ms for our ACK timer.  Linux
            # clears TCP_QUICKACK by itself, so re-arm it before every recv (measured by the micro
            # environment: 41 ms -> 0.1 ms per large reply).
            if _QUICKACK is not None:
                self._sock.setsockopt(socket.IPPROTO_TCP, _QUICKACK, 1)
            c = self._sock.recv(min(n - got, 1 << 20))
            if not c:
                raise RconError("RCON connection closed by server")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def _recv(self) -> tuple[int, int, str]:
        (length,) = struct.unpack("<i", self._recvn(4))
        data = self._recvn(length)
        rid, typ = struct.unpack("<ii", data[:8])
        return rid, typ, data[8:-2].decode("utf-8", "replace")

    # -- public API ----------------------------------------------------------------
    def command(self, cmd: str, timeout: float | None = None) -> str:
        """Run one console command and return whatever it printed to RCON."""
        with self._lock:
            assert self._sock is not None, "RCON not connected"
            if timeout is not None:
                self._sock.settimeout(timeout)
            try:
                want = self._send(SERVERDATA_EXECCOMMAND, cmd)
                while True:
                    rid, _typ, body = self._recv()
                    if rid == want:
                        return body
            finally:
                if timeout is not None and self._sock is not None:
                    self._sock.settimeout(self.timeout)

    def lua(self, code: str, timeout: float | None = None) -> str:
        """Run Lua in the scenario context (``/sc``). Use ``rcon.print(x)`` to return a value."""
        return self.command("/sc " + code, timeout=timeout)

    def __enter__(self) -> "RconClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
