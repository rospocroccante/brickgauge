import base64
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from contextlib import suppress

import cv2
import numpy as np
import pytest
from fake_iphone import CLOCK, LOOP, WALL, Iphone, Line, free_port, message, photo, until, video

from brickgauge import link
from brickgauge.drone import Order, State, Velocity


@pytest.fixture(autouse=True)
def home(tmp_path_factory, monkeypatch):
    """A home of its own with a key in it, so that the real one is left alone."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    link.key()
    return home


@pytest.fixture
def mac(tmp_path, monkeypatch):
    monkeypatch.setattr(link.shutil, "which", lambda name: None)  # nothing is announced
    with link.Phone(tmp_path / "photos", port=free_port()) as mac:
        yield mac


@pytest.fixture
def line(mac):
    line = Line(mac.port)
    until(lambda: mac.connected)
    yield line
    line.close()


def test_a_state_becomes_a_state(mac, line):
    said = {"time": 7, "battery": 88, "velocity": [1, 0.5, 0], "place": None, "let_go": "stick"}
    line.send(message(b"S", said | {"new in version 2": {"a": 1}}))
    state = until(lambda: mac.state)
    assert state == State(time=7.0, battery=88, velocity=(1.0, 0.5, 0.0), let_go="stick")


def test_messages_may_arrive_in_any_pieces(mac, line):
    grey = np.tile(np.arange(128, dtype=np.uint8), (72, 1))
    stream = message(b"S", {"time": 1.0}) + video(2.5, grey) + message(b"S", {"time": 3.0})
    for i in range(0, len(stream), 7):
        line.send(stream[i : i + 7])
    until(lambda: mac.state and mac.state.time == 3.0)
    when, frame = mac.frame()
    assert when == 2.5
    assert frame.shape == (72, 128) and frame.dtype == np.uint8
    assert np.abs(frame.astype(int) - grey).max() < 12


@pytest.mark.parametrize(
    "junk",
    [
        message(b"S", b"{not json"),
        message(b"S", b"[1, 2]"),
        message(b"S", b"[" * 100_000),
        message(b"S", b"\xff\xfe"),
        message(b"S", b""),
        message(b"S", {"battery": 5}),
        message(b"S", b'{"time": NaN}'),
        message(b"S", b'{"time": 1e999}'),
        message(b"S", b'{"time": 1' + b"0" * 400 + b"}"),
        message(b"S", {"time": 1, "battery": "full"}),
        message(b"S", {"time": 1, "flying": 1}),
        message(b"S", {"time": 1, "velocity": [1, 2]}),
        message(b"S", {"time": 1, "place": [1, 2, None]}),
        message(b"A", {"id": 99, "ok": True}),
        message(b"A", {"id": [], "ok": True}),
        message(b"A", {"ok": True}),
        message(b"V", b"1234"),
        message(b"F", b"\x00"),
        message(b"F", b"\xff\xffshort"),
        message(b"?", b"who knows"),
    ],
)
def test_a_broken_message_is_skipped(mac, line, junk):
    line.send(junk + message(b"S", {"time": 42.0}))
    until(lambda: mac.state and mac.state.time == 42.0)
    assert mac.connected and mac.answers() == []
    assert mac.now == pytest.approx(42.0, abs=1.0)  # nothing of the junk is left in the clock


def test_a_frame_that_is_no_picture_is_skipped(mac, line):
    line.send(message(b"V", bytes(8) + b"no picture"))
    assert mac.frame(1.0) is None
    line.send(video(1.0, np.zeros((72, 128), np.uint8)))
    assert mac.frame(1.0)[0] == 1.0


def test_only_the_newest_frame_is_kept(mac, line):
    for when in range(1, 40):
        line.send(video(when, np.zeros((72, 128), np.uint8)))
    line.send(message(b"S", {"time": 1.0}))
    until(lambda: mac.state)
    assert mac.frame()[0] == 39
    assert mac.frame() is None


def test_a_huge_length_ends_the_connection_and_the_iphone_may_come_back(mac, line):
    line.send(b"V\xff\xff\xff\xff")
    until(lambda: line.closed, 1.0)  # at once, not because of the silence after it
    back = Line(mac.port)
    until(lambda: mac.connected)
    back.send(message(b"S", {"time": 5.0}))
    until(lambda: mac.state)
    back.close()


def test_velocities_and_orders_arrive(mac, line):
    assert mac.send(Velocity(0.5, -0.1, 0.2, 10))
    mac.order(Order("fetch", {"names": ["DJI_0001.JPG"]}))
    until(lambda: line.said("O"))
    assert line.said("M") == [{"forward": 0.5, "right": -0.1, "up": 0.2, "turn": 10}]
    (order,) = line.said("O")
    assert order.pop("id") > 0
    assert order == {"do": "fetch", "names": ["DJI_0001.JPG"]}


def test_answers_find_their_orders(mac, line):
    land, shoot = Order("land"), Order("photo")
    mac.order(land)
    mac.order(shoot)
    until(lambda: len(line.said("O")) == 2)
    first, second = (order["id"] for order in line.said("O"))
    line.send(message(b"A", {"id": second, "ok": True, "why": None, "name": "DJI_0007.JPG"}))
    line.send(message(b"A", {"id": first, "ok": False, "why": "Not flying"}))
    answers = []
    until(lambda: answers.extend(mac.answers()) or len(answers) == 2)
    assert answers[0].order is shoot and answers[0].ok
    assert answers[0].more == {"name": "DJI_0007.JPG"}
    assert answers[1].order is land and not answers[1].ok and answers[1].why == "Not flying"


def test_an_order_without_an_iphone_fails_at_once(mac):
    assert not mac.send(Velocity())
    mac.order(Order("photo"))
    (answer,) = mac.answers()
    assert not answer.ok and "iPhone" in answer.why


def test_a_lost_connection_fails_the_open_orders(mac, line):
    mac.order(Order("photo"))
    until(lambda: line.said("O"))
    line.close()
    (answer,) = until(mac.answers)
    assert not answer.ok and not mac.connected


def test_photos_land_in_the_folder(mac, line, tmp_path):
    mac.order(Order("fetch", {"names": ["DJI_0001.JPG"]}))
    line.send(photo("DJI_0001.JPG", b"x" * 3_000_000))
    path = until(lambda: mac.photos.get("DJI_0001.JPG"))
    assert path == tmp_path / "photos" / "DJI_0001.JPG"
    assert path.read_bytes() == b"x" * 3_000_000


@pytest.mark.parametrize(
    "name",
    [
        "../../x.jpg",
        "/tmp/x.jpg",
        "..",
        "",
        "a/b.jpg",
        "a\\b.jpg",
        "x.jpg\0",
        ".x.jpg",
        "flight.json",
    ],
)
def test_a_photo_name_never_leaves_the_folder(mac, line, tmp_path, name):
    mac.order(Order("fetch", {"names": [name]}))  # the name itself came from the iPhone
    line.send(photo(name, b"bad") + message(b"S", {"time": 1.0}))
    until(lambda: mac.state)
    assert mac.photos == {}
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_photo_nobody_asked_for_is_not_written(mac, line, tmp_path):
    line.send(photo("DJI_0001.JPG", b"bad") + message(b"S", {"time": 1.0}))
    until(lambda: mac.state)
    assert mac.photos == {}


def test_one_iphone_at_a_time(mac, line):
    second = Line(mac.port)
    until(lambda: second.closed)
    line.send(message(b"S", {"time": 3.0}))
    assert until(lambda: mac.state).time == 3.0


def test_an_iphone_that_comes_back_replaces_its_silent_self(mac, line, monkeypatch):
    monkeypatch.setattr(link, "_QUIET", 0.2)
    time.sleep(0.3)
    second = Line(mac.port)
    until(lambda: line.closed)
    second.send(message(b"S", {"time": 3.0}))
    assert until(lambda: mac.state).time == 3.0 and mac.connected
    second.close()


def test_a_silent_iphone_counts_as_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(link, "SILENCE", 0.3)
    monkeypatch.setattr(link.shutil, "which", lambda name: None)
    with link.Phone(tmp_path, port=free_port()) as mac:
        line = Line(mac.port)
        until(lambda: mac.connected)
        until(lambda: not mac.connected)
        until(lambda: line.closed)


def test_the_clock_follows_the_quickest_state(mac, line):
    for delay in (0.2, 0.01, 0.3, 0.15):
        line.send(message(b"S", {"time": time.monotonic() + CLOCK - delay}))
        time.sleep(0.02)
    until(lambda: mac.state)
    time.sleep(0.05)
    assert mac.now == pytest.approx(time.monotonic() + CLOCK - 0.01, abs=0.02)


def test_an_iphone_that_stops_reading_does_not_hold_up_the_flight(mac):
    """It still speaks, so it counts as there; velocities must neither block nor pile up."""
    line = Line(mac.port)
    until(lambda: mac.connected)
    LOOP.call_soon_threadsafe(line.writer.transport.pause_reading)
    longest = 0.0
    for i in range(60_000):  # about 5 MB, more than the sockets hold
        if i % 1000 == 0:
            line.send(message(b"S", {"time": 1.0}))
            time.sleep(0.01)
        start = time.monotonic()
        mac.send(Velocity(0.123456, 0.123456, 0.123456, 0.123456))
        longest = max(longest, time.monotonic() - start)
    assert mac.connected and longest < 0.1
    assert mac._line.transport.get_write_buffer_size() < 1 << 20
    line.close()


def test_a_wrong_key_is_refused(mac, line):
    with pytest.raises(OSError):
        Line(mac.port, key=bytes(32))
    line.send(message(b"S", {"time": 3.0}))
    assert until(lambda: mac.state).time == 3.0


def test_nothing_is_believed_without_tls(mac):
    with socket.create_connection(("127.0.0.1", mac.port), 5) as plain:
        plain.sendall(message(b"S", {"time": 3.0}))
        with suppress(ConnectionError):
            while plain.recv(100):  # until the Mac closes; at most the alert of TLS comes
                pass
    assert mac.state is None and not mac.connected


def test_strangers_neither_push_the_iphone_out_nor_delay_it(mac):
    strangers = [socket.create_connection(("127.0.0.1", mac.port), 5) for _ in range(20)]
    for stranger in strangers[:10]:
        stranger.sendall(b"\x16\x03\x01\xff\xffrubbish")  # looks like TLS at first
    start = time.monotonic()
    phone = Iphone(mac.port)
    until(lambda: mac.state)
    assert time.monotonic() - start < 1.0  # the strangers have 5 seconds
    strangers += [socket.create_connection(("127.0.0.1", mac.port), 5) for _ in range(20)]
    seen = set()
    for _ in range(50):
        mac.send(Velocity())
        seen.add(mac.state.time)
        time.sleep(0.02)
    assert not phone.closed and len(seen) > 10
    assert np.diff([when for when, kind, _ in phone.came if kind == "M"]).max() < 0.15
    phone.close()
    for stranger in strangers:
        stranger.close()


def test_the_key_is_made_once_and_only_for_this_person(home, monkeypatch):
    file = home / ".config" / "brickgauge" / "phone.key"
    assert file.stat().st_mode & 0o777 == 0o600
    assert file.parent.stat().st_mode & 0o777 == 0o700
    assert len(file.read_text()) == 43
    assert len(link.key()) == 32 and link.key() == link.key()
    file.unlink()
    modes = []
    fdopen = os.fdopen
    monkeypatch.setattr(
        link.os,
        "fdopen",
        lambda fd, *more: modes.append(os.fstat(fd).st_mode & 0o777) or fdopen(fd, *more),
    )
    assert len(link.key()) == 32
    assert modes == [0o600]  # before a byte was written


def test_a_damaged_key_is_not_shown(home):
    file = home / ".config" / "brickgauge" / "phone.key"
    file.write_text("half-a-secret")
    with pytest.raises(link.NoKey) as trouble:
        link.key()
    assert "half-a-secret" not in str(trouble.value) and "pair" in str(trouble.value)


def test_the_code_can_be_read_from_the_terminal():
    # Fixed keys: OpenCV cannot read every code, whoever drew it.
    for key in (bytes(range(32)), bytes(range(224, 256)), bytes(32)):
        picture = photographed(link.code(key))
        text, *_ = cv2.QRCodeDetector().detectAndDecode(picture)
        assert text == "brickgauge://pair?key=" + base64.urlsafe_b64encode(key).decode()[:43]


def photographed(code: str, module: int = 6) -> np.ndarray:
    """The text on a dark terminal: 16 is black there and 231 white, in any theme."""
    rows = []
    for line in code.split("\n"):
        assert line.startswith("\x1b[38;5;16;48;5;231m") and line.endswith("\x1b[0m")
        line = line.removeprefix("\x1b[38;5;16;48;5;231m").removesuffix("\x1b[0m")
        rows.append([c not in "\u2580\u2588" for c in line])
        rows.append([c not in "\u2584\u2588" for c in line])
    white = np.array(rows)
    assert white[:4].all() and white[-4:].all() and white[:, :4].all() and white[:, -4:].all()
    picture = np.kron(white, np.ones((module, module))).astype(np.uint8) * 255
    return np.pad(picture, 60)


def test_the_first_time_the_code_is_shown(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(link.shutil, "which", lambda name: None)
    (home / ".config" / "brickgauge" / "phone.key").unlink()
    with link.Phone(tmp_path, port=free_port()):
        assert link.code(link.key()) in capsys.readouterr().out
    with link.Phone(tmp_path, port=free_port()):
        assert "\u2588" not in capsys.readouterr().out


def test_the_key_is_not_in_the_log(mac, caplog):
    caplog.set_level("DEBUG")
    with pytest.raises(OSError):
        Line(mac.port, key=bytes(32))
    line = Line(mac.port)
    until(lambda: mac.connected)
    line.close()
    until(lambda: not mac.connected)
    text = base64.urlsafe_b64encode(link.key()).decode()[:43]
    assert "connected" in caplog.text
    assert text not in caplog.text and repr(link.key()) not in caplog.text


def test_without_dns_sd_the_person_is_told(mac, capsys):
    with link.Phone(mac.folder, port=free_port()):
        assert "address" in capsys.readouterr().out


def test_the_announcement_ends_even_when_the_program_is_killed(tmp_path):
    fake = tmp_path / "dns-sd"
    fake.write_text(f'#!/bin/sh\necho "$$ $*" > {tmp_path}/started\nexec sleep 60\n')
    fake.chmod(0o755)
    program = textwrap.dedent("""
        import pathlib, sys, time
        from brickgauge import link
        phone = link.Phone(pathlib.Path(sys.argv[1]), port=0)
        time.sleep(60)
    """)
    path = f"{tmp_path}{os.pathsep}{os.environ['PATH']}"
    child = subprocess.Popen(
        [sys.executable, "-c", program, str(tmp_path / "photos")], env=os.environ | {"PATH": path}
    )
    started = tmp_path / "started"
    number, *words = until(lambda: started.exists() and started.read_text().split(), 10)
    assert words[:1] == ["-R"] and "_brickgauge._tcp" in words
    child.send_signal(signal.SIGKILL)
    child.wait()

    def gone():
        try:
            os.kill(int(number), 0)
        except ProcessLookupError:
            return True

    until(gone)


def test_the_fake_iphone_flies(mac):
    phone = Iphone(mac.port, WALL, rehearsal=True)
    mac_state = until(lambda: mac.state)
    assert not mac_state.flying and mac_state.place == (0.0, 0.0, 0.0)
    mac.order(Order("takeoff"))
    until(lambda: mac.state.flying)
    assert mac.frame(1.0)[1].shape == (72, 128)
    phone.close()
