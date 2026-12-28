"""Talks to the iPhone app in `phone/`, which sits between this program and the drone.

Both ends hold the same key, which the iPhone reads once from a QR code: without it nobody else on
the network can steer the drone or make up what it sees. A message is a letter, the length of the
rest in four bytes, and the rest. The app finds this program on the local network and comes back by
itself after the connection broke.
"""

import asyncio
import base64
import json
import logging
import math
import os
import pathlib
import re
import secrets
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
import types
import typing
from collections import deque
from contextlib import suppress
from dataclasses import asdict, fields

import cv2
import numpy as np

from brickgauge.drone import Answer, Order, State, Velocity

LONGEST = 64 * 1024 * 1024  # bytes; the app sends nothing longer
SILENCE = 3.0  # seconds; the app speaks ten times a second, so by then it is gone
_QUIET = 1.0  # seconds after which an iPhone gives way to one that has just connected
_PHOTO = re.compile(r"\w[\w-]*\.jpe?g", re.ASCII | re.IGNORECASE)

log = logging.getLogger(__name__)


class NoKey(Exception):
    """The file with the key cannot be used."""


def key() -> bytes:
    """The key shared with the iPhone. The first call on a computer makes it."""
    path = _key_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        new = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        text = path.read_text(errors="replace").strip()
        if not re.fullmatch(r"[\w-]{43}", text, re.ASCII):
            raise NoKey(f"{path} is damaged. Delete it and pair the iPhone again") from None
        return base64.urlsafe_b64decode(text + "=")
    with os.fdopen(new, "w") as file:
        made = secrets.token_bytes(32)
        file.write(_text(made))
    return made


def code(key: bytes) -> str:
    """The QR code that pairs an iPhone, to be printed in a terminal of any colours."""
    drawn = cv2.QRCodeEncoder_create().encode(f"brickgauge://pair?key={_text(key)}") == 0
    rows, columns = np.flatnonzero(drawn.any(1)), np.flatnonzero(drawn.any(0))
    dark = np.pad(drawn[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1], 4)
    dark = np.pad(dark, ((0, len(dark) % 2), (0, 0)))  # a character shows two rows
    lines = [
        "".join(
            " \u2580\u2584\u2588"[above + 2 * below] for above, below in zip(*pair, strict=True)
        )
        for pair in dark.astype(int).reshape(-1, 2, dark.shape[1])
    ]
    return "\n".join(f"\x1b[38;5;16;48;5;231m{line}\x1b[0m" for line in lines)


def brief(thing) -> str:
    """The fields that are not what they are by default."""
    told = {
        f.name: getattr(thing, f.name) for f in fields(thing) if getattr(thing, f.name) != f.default
    }
    return " ".join(f"{name}={_short(value)}" for name, value in told.items())


def _short(value) -> str:
    if isinstance(value, tuple):
        return ",".join(map(_short, value))
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def settings() -> pathlib.Path:
    """The folder for what this Mac remembers."""
    return pathlib.Path.home() / ".config" / "brickgauge"


def _key_file() -> pathlib.Path:
    return settings() / "phone.key"


def _text(key: bytes) -> str:
    return base64.urlsafe_b64encode(key).decode().rstrip("=")


def _tls(key: bytes) -> ssl.SSLContext:
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = tls.maximum_version = ssl.TLSVersion.TLSv1_2
    tls.set_ciphers("PSK-AES128-GCM-SHA256")
    tls.set_psk_server_callback(lambda name: key if name == "brickgauge" else b"")
    return tls


class Phone:
    """The iPhone at the other end, or the wait for it. Photos it sends go into `folder`.

    The connection belongs to a thread of its own; everything public may be called from others.
    """

    def __init__(self, folder: pathlib.Path, port: int = 5600):
        self.folder = folder
        self.photos: dict[str, pathlib.Path] = {}  # those that arrived, by name
        self.state: State | None = None  # the newest one
        self.film: pathlib.Path | None = None  # a folder in which `frame` keeps what it gives out
        folder.mkdir(parents=True, exist_ok=True)
        new = not _key_file().exists()
        tls = _tls(key())
        if new:
            print(f"{code(key())}\nPoint the iPhone's camera at this code to pair it.")
        dual = socket.has_dualstack_ipv6()
        family = socket.AF_INET6 if dual else socket.AF_INET
        door = socket.create_server(("", port), family=family, dualstack_ipv6=dual)
        self.port = door.getsockname()[1]
        self._line: asyncio.StreamWriter | None = None
        self._heard = 0.0
        self._lock = threading.RLock()  # for the line, the orders and the answers
        self._last = 0
        self._open: dict[int, Order] = {}
        self._answers: list[Answer] = []
        self._ahead = 0.0
        self._delays: deque[float] = deque(maxlen=600)  # a minute of states
        self._video: tuple[float, bytes] | None = None
        self._filmed = threading.Condition()
        self._announcement = _announce(self.port)
        self._loop = asyncio.new_event_loop()
        self._loop.set_exception_handler(lambda _, what: log.info("trouble: %s", what["message"]))
        self._closing = asyncio.Event()
        serve = self._serve(door, tls)
        self._thread = threading.Thread(target=self._loop.run_until_complete, args=(serve,))
        self._thread.daemon = True
        self._thread.start()

    def __enter__(self) -> "Phone":
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._loop.call_soon_threadsafe(self._closing.set)
        self._thread.join()
        self._loop.close()
        if self._announcement:
            self._announcement.stdin.close()
            self._announcement.wait()

    @property
    def connected(self) -> bool:
        return self._line is not None

    @property
    def now(self) -> float:
        """The time on the iPhone's clock, as told by the state that was quickest to arrive."""
        return time.monotonic() - self._ahead

    def send(self, velocity: Velocity) -> bool:
        """False when it did not go out. Nothing is kept for later: a late velocity is wrong."""
        return self._send(b"M", asdict(velocity))

    def order(self, order: Order):
        """There will be one answer in `answers`, whatever happens to the connection."""
        with self._lock:
            self._last += 1
            number = self._last
            self._open[number] = order
            if not self._send(b"O", order.more | {"id": number, "do": order.do}):
                self._answer(number, False, "The iPhone is not connected")

    def answers(self) -> list[Answer]:
        """The answers that came since the last call."""
        with self._lock:
            came, self._answers = self._answers, []
        return came

    def frame(self, wait: float = 0.0) -> tuple[float, np.ndarray] | None:
        """Time and grey picture of the newest video frame, unless it was given out before."""
        with self._filmed:
            self._filmed.wait_for(lambda: self._video is not None, wait)
            video, self._video = self._video, None
        if video is None:
            return None
        if self.film:
            (self.film / f"{video[0]:010.3f}.jpg").write_bytes(video[1])
        try:
            grey = cv2.imdecode(np.frombuffer(video[1], np.uint8), cv2.IMREAD_GRAYSCALE)
        except cv2.error:
            grey = None
        return None if grey is None else (video[0], grey)

    def _send(self, kind: bytes, said: dict) -> bool:
        body = json.dumps(said).encode()
        with self._lock:
            line = self._line
            if line:
                data = kind + struct.pack(">I", len(body)) + body
                self._loop.call_soon_threadsafe(self._write, line, data)
        return line is not None

    def _answer(self, number: int, ok: bool, why: str | None, more: dict | None = None):
        with self._lock:
            if number in self._open:
                order = self._open.pop(number)
                self._answers.append(Answer(order, ok, why, more or {}))

    # From here on in the thread of the connection

    def _write(self, line: asyncio.StreamWriter, data: bytes):
        # A velocity that has to wait behind others is late.
        waits = data[:1] == b"M" and line.transport.get_write_buffer_size()
        if line is self._line and not waits:
            line.write(data)

    async def _serve(self, door: socket.socket, tls: ssl.SSLContext):
        server = await asyncio.start_server(
            self._meet, sock=door, ssl=tls, ssl_handshake_timeout=5, ssl_shutdown_timeout=1
        )
        await self._closing.wait()
        server.close()
        server.close_clients()
        meetings = asyncio.all_tasks() - {asyncio.current_task()}
        if meetings:
            await asyncio.wait(meetings, timeout=2)

    async def _meet(self, reader: asyncio.StreamReader, line: asyncio.StreamWriter):
        """Listens to somebody who has the key, until one of the two goes away."""
        if self._line and time.monotonic() - self._heard < _QUIET:
            line.close()
            return
        if self._line:
            self._hang_up(self._line)
        self._delays.clear()
        self._line, self._heard = line, time.monotonic()
        log.info("the iPhone is connected")
        parts = _Parts()
        with suppress(OSError, TimeoutError, _TooLong):
            while line is self._line:
                data = await asyncio.wait_for(reader.read(1 << 18), SILENCE)
                if not data:
                    break
                self._heard = time.monotonic()
                for kind, body in parts.add(data):
                    self._take(kind, body)
        self._hang_up(line)

    def _hang_up(self, line: asyncio.StreamWriter):
        line.close()
        with self._lock:
            if line is not self._line:
                return
            self._line = None
            log.info("the iPhone is gone")
            for number in list(self._open):
                self._answer(number, False, "The connection to the iPhone was lost")

    def _take(self, kind: bytes, body: bytes):
        try:
            match kind:
                case b"S":
                    state = _state(_said(body))
                    self._delays.append(time.monotonic() - state.time)
                    self._ahead = min(self._delays)
                    self.state = state
                    log.debug("state %s", brief(state))
                case b"A":
                    said = _said(body)
                    self._answer(
                        said.pop("id"), said.pop("ok") is True, said.pop("why", None), said
                    )
                case b"V":
                    self._film(_as(float, struct.unpack(">d", body[:8])[0]), body[8:])
                case b"F":
                    self._keep(body)
                case b"H":
                    log.info("hello %s", _said(body))
        except Exception as reason:  # whatever was wrong with it, the next message may be fine
            log.info("skipped a message %r of %d bytes: %r", kind, len(body), reason)

    def _film(self, when: float, jpeg: bytes):
        with self._filmed:
            self._video = when, jpeg
            self._filmed.notify()

    def _keep(self, body: bytes):
        start = 2 + struct.unpack(">H", body[:2])[0]
        name = body[2:start].decode()
        with self._lock:
            asked = [n for o in self._open.values() if o.do == "fetch" for n in o.more["names"]]
        if name not in asked or not _PHOTO.fullmatch(name):
            raise ValueError(f"no photo was expected with the name {name!r}")
        path = self.folder / name
        path.write_bytes(body[start:])
        self.photos[name] = path


class _TooLong(Exception):
    """A length that cannot be true: where the next message starts is lost."""


class _Parts:
    """Puts messages together from a stream that may be cut anywhere."""

    def __init__(self):
        self._rest = bytearray()

    def add(self, data: bytes) -> list[tuple[bytes, bytes]]:
        self._rest += data
        found, start = [], 0
        while len(self._rest) - start >= 5:
            kind, length = struct.unpack_from(">cI", self._rest, start)
            if length > LONGEST:
                raise _TooLong
            end = start + 5 + length
            if len(self._rest) < end:
                break
            found.append((kind, bytes(self._rest[start + 5 : end])))
            start = end
        del self._rest[:start]
        return found


def _said(body: bytes) -> dict:
    said = json.loads(body)
    if not isinstance(said, dict):
        raise ValueError("not a JSON object")
    return said


def _state(said: dict) -> State:
    """Fields this version does not know are left out."""
    return State(**{f.name: _as(f.type, said[f.name]) for f in fields(State) if f.name in said})


def _as(kind, value):
    """`value` as what a field of that type holds, or an error."""
    if isinstance(kind, types.UnionType):
        kind, _ = typing.get_args(kind)  # the other one is None
        if value is None:
            return None
    if isinstance(kind, types.GenericAlias):
        north, east, up = (_as(float, part) for part in value)
        return north, east, up
    if kind in (int, float) and type(value) in (int, float) and math.isfinite(value):
        return kind(value)
    if type(value) is not kind or kind in (int, float):
        raise ValueError(f"{value!r} is no {kind.__name__}")
    return value


def _announce(port: int) -> subprocess.Popen | None:
    """Tells the local network that this program is here."""
    if not shutil.which("dns-sd"):
        print(
            "This computer has no dns-sd, so the iPhone cannot find it. "
            f"Type the computer's address and port {port} into the app."
        )
        return None
    # The shell waits on a pipe that closes with this program, even when it is killed.
    script = 'dns-sd -R brickgauge _brickgauge._tcp . "$0" >/dev/null 2>&1 & read -r _; kill $!'
    return subprocess.Popen(
        ["sh", "-c", script, str(port)], stdin=subprocess.PIPE, start_new_session=True
    )
