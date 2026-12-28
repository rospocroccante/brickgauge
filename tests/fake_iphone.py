"""An iPhone with a drone, as far as the Mac can tell from the other end of the connection."""

import asyncio
import io
import json
import math
import random
import socket
import ssl
import struct
import threading
import time
from contextlib import suppress
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

from brickgauge import link
from brickgauge.camera import Camera
from brickgauge.sheet import CENTRE, PAGE, PER_MM, draw_page

CLOCK = 5000.0  # how far the iPhone's clock is ahead of this computer's
LAG = 0.05  # seconds between two states; the real app takes 0.1
APART = 10.0  # seconds that pass for the camera from one photo to the next, however fast it goes
WALL = np.full((72, 128), 90, np.uint8)  # a live picture without anything in it


def sheet_view(camera: Camera) -> np.ndarray:
    """The printed sheet on a grey wall."""
    corners = np.array([[0, 0], [PAGE[0], 0], [0, PAGE[1]], PAGE], np.float32)
    seen = camera.to_photo(corners - CENTRE).astype(np.float32)
    way = cv2.getPerspectiveTransform(corners * PER_MM - 0.5, seen)
    page = cv2.copyMakeBorder(draw_page(), 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=90)
    page = cv2.GaussianBlur(page, (0, 0), 0.5 * PER_MM / camera.scale)  # as small as it will be
    way = way @ np.array([[1, 0, -200], [0, 1, -200], [0, 0, 1]])
    return cv2.warpPerspective(page, way, camera.size, borderValue=90)


def message(kind: bytes, body) -> bytes:
    body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return kind + struct.pack(">I", len(body)) + body


def video(when: float, grey: np.ndarray) -> bytes:
    return message(b"V", struct.pack(">d", when) + cv2.imencode(".jpg", grey)[1].tobytes())


def jpeg(view: np.ndarray, when: float) -> bytes:
    """A photo as the drone's camera stores it; `when` is in seconds since 1970."""
    exif, file = Image.Exif(), io.BytesIO()
    taken = datetime.fromtimestamp(when).strftime("%Y:%m:%d %H:%M:%S")
    exif.get_ifd(0x8769).update({0x9003: taken, 0xA405: 24})  # and its focal length on 35 mm film
    Image.fromarray(view).save(file, "JPEG", exif=exif)
    return file.getvalue()


def photo(name: str, content: bytes) -> bytes:
    return message(b"F", struct.pack(">H", len(name.encode())) + name.encode() + content)


def until(what, limit: float = 5.0):
    """Waits for something to come true and returns it."""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if found := what():
            return found
        time.sleep(0.002)
    raise AssertionError("waited in vain")


def free_port() -> int:
    """Asked for any port, macOS may give one that another program has on 127.0.0.1 alone."""
    for port in random.sample(range(20_000, 49_000), 100):
        with suppress(OSError), socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
            probe.close()
            socket.create_server(("", port), family=socket.AF_INET6, dualstack_ipv6=True).close()
            return port
    raise AssertionError("no free port")


LOOP = asyncio.new_event_loop()  # only its thread touches the connections
threading.Thread(target=LOOP.run_forever, daemon=True).start()


def tls(key: bytes) -> ssl.SSLContext:
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
    tls.minimum_version = tls.maximum_version = ssl.TLSVersion.TLSv1_2
    tls.set_ciphers("PSK-AES128-GCM-SHA256")
    tls.set_psk_client_callback(lambda hint: ("brickgauge", key))
    return tls


class Line:
    """A bare connection to the Mac: sends what it is told, keeps what comes."""

    def __init__(self, port: int, key: bytes | None = None):
        self.came = []  # (time, letter, what it said)
        self.closed = False
        come = asyncio.open_connection("127.0.0.1", port, ssl=tls(key or link.key()))
        reader, self.writer = asyncio.run_coroutine_threadsafe(come, LOOP).result(10)
        asyncio.run_coroutine_threadsafe(self._read(reader), LOOP)
        self.send(message(b"H", {"protocol": 1, "aircraft": "DJI Mini 2", "pretend": True}))

    def send(self, data: bytes):
        LOOP.call_soon_threadsafe(self.writer.write, data)

    def close(self):
        LOOP.call_soon_threadsafe(self.writer.close)

    def said(self, letter: str) -> list[dict]:
        return [said for _, kind, said in list(self.came) if kind == letter]

    async def _read(self, reader):
        with suppress(OSError, asyncio.IncompleteReadError):
            while True:
                kind, length = struct.unpack(">cI", await reader.readexactly(5))
                said = json.loads(await reader.readexactly(length))
                self.came.append((time.monotonic(), kind.decode(), said))
                self.take(kind.decode(), said)
        self.closed = True
        self.writer.close()

    def take(self, kind: str, said: dict):
        pass


class Iphone(Line):
    """Speaks and flies by itself: armed from the start, on the ground until told to take off."""

    def __init__(self, port: int, films: np.ndarray | None = None, view=WALL, **state):
        self.state = {
            "connected": True,
            "armed": True,
            "battery": 88,
            "height": 0.0,
            "heading": 90.0,
            "flying": False,
            "motors": False,
            "control": False,
            "rehearsal": False,
            "place": None,
            "photos_left": 100,
            "a field of the future": [1, 2],
        } | state
        self.place = [0.0, 0.0, 0.0]
        self.films, self.view = films, view  # the live picture, and what a photo shows
        self.card: dict[str, bytes] = {}
        self.frozen, self.shown = False, 0  # does the live picture stand still, and its number
        self.stuck = False  # no photo comes over the air
        self.asked = (0.0, {})
        super().__init__(port)
        threading.Thread(target=self._speak, daemon=True).start()

    def take(self, kind, said):
        if kind == "M":
            self.asked = (time.monotonic(), said)
        else:
            self.answer(said)

    def answer(self, order: dict):
        more = {}
        match order["do"]:
            case "takeoff":
                self.state |= {"flying": True, "motors": True, "control": True}
                self.place[2] = 1.2
            case "land":
                self.touch_down()
            case "release":
                self.state |= {"armed": False, "control": False, "let_go": "The Mac let go"}
            case "photo":
                before = len(self.card)
                more = {"name": f"DJI_{before + 1:04}.JPG"}
                self.card[more["name"]] = jpeg(self.view, time.time() + APART * before)
            case "fetch" if self.stuck:
                more = {"ok": False, "why": "The list of photos is empty"}
            case "fetch":
                for name in set(order["names"]) & set(self.card):
                    self.send(photo(name, self.card[name]))
            case "rehearse":
                self.state["rehearsal"] = order["on"]
        self.send(message(b"A", {"id": order["id"], "ok": True, "why": None} | more))

    def touch_down(self):
        self.state |= {"flying": False, "motors": False, "control": False, "armed": False}

    def _speak(self):
        while not self.closed:
            now = time.monotonic()
            self._move(now)
            place = list(self.place) if self.state["rehearsal"] else None
            state = self.state | {"time": now + CLOCK, "height": self.place[2], "place": place}
            self.send(message(b"S", state))
            if self.films is not None:
                self.send(video(now + CLOCK, self._noisy(self.films)))
            time.sleep(LAG)

    def _noisy(self, picture: np.ndarray) -> np.ndarray:
        """No two pictures of a real camera are the same."""
        if not self.frozen:
            self.shown += 1
        picture = picture.copy()
        picture[:8, :8] ^= np.uint8(self.shown % 64)
        return picture

    def _move(self, now):
        when, velocity = self.asked
        if self.state["control"] and now - when < 0.3:
            way = math.radians(self.state["heading"])
            forward, right = velocity["forward"] * LAG, velocity["right"] * LAG
            self.place[0] += forward * math.cos(way) - right * math.sin(way)
            self.place[1] += forward * math.sin(way) + right * math.cos(way)
            self.place[2] += velocity["up"] * LAG
            self.state["heading"] += velocity["turn"] * LAG
