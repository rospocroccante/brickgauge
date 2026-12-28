"""Runs a flight: joins the iPhone, the tracker and the pilot, and keeps the pace.

The iPhone's app stops the drone when no velocity came for 0.3 seconds and gives it back to the
person after 3. So the pilot is asked 20 times a second whatever happens, and the tracker works in
a thread of its own.
"""

import logging
import math
import pathlib
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise

import numpy as np

from brickgauge import rehearsal, shots
from brickgauge.drone import Answer, Fix, Order, State, Velocity, looks
from brickgauge.link import NoKey, Phone, brief
from brickgauge.nudge import Nudge, forget, obeyed
from brickgauge.pilot import Area, Pilot
from brickgauge.sheet import ACROSS
from brickgauge.terminal import Terminal, awake, logging_to
from brickgauge.track import Tracker, crosses_in

PERIOD = 0.05  # seconds between two velocities
PATIENCE = 60.0  # seconds to wait for the next photo, or for an iPhone that is gone
LISTING = 960.0  # seconds to the first photo: the app allows 900 for reading a full card
BLACK, STEADY = 20.0, 1.0  # seconds to wait for the live picture, and for it to keep its size
LOG, FILM = "flight.log", "video"
SIMULATED = "The simulator in the drone is running. Switch the drone off and on"
LATENCY = 0.2  # seconds from the lens to the iPhone's decoder, as DJI states it for the Mini 2

log = logging.getLogger(__name__)


class CannotFly(Exception):
    """There was no flight, or no photo came of it."""


def fly(
    area: Area,
    folder: pathlib.Path,
    distance: float = 2000.0,
    across: float = ACROSS,
    port: int = 5600,
    rehearse: bool = False,
):
    """Photographs the area. The folder then has the photos and what `shots` wrote about them."""
    if (folder / shots.RECORD).exists():
        raise CannotFly(f"{folder} already holds a flight. Choose another folder")
    if not rehearse and not obeyed():
        raise CannotFly('No nudge went well in 12 hours: see "In the open" in phone/README.md')
    pilot, terminal = Pilot(area, distance), Terminal()
    with _phone(folder, port) as phone:
        try:
            size = _begin(phone, terminal)
            if rehearse:
                eyes = _rehearse(phone, across, terminal)
            elif phone.state.rehearsal:
                raise CannotFly(SIMULATED)
            else:
                eyes = Eyes(phone, Tracker(across, _focal(size)), pilot)
            _film(phone)
            with eyes:
                _steer(phone, pilot, eyes, terminal, across)
            _fetch(phone, [shot.name for shot in pilot.shots if shot.name], terminal)
            if rehearse:
                _end_rehearsal(phone, terminal)
        except BaseException as reason:  # Ctrl-C too
            log.info("stopped by %r", reason, exc_info=not isinstance(reason, CannotFly))
            _give_back(phone, terminal)
            raise
        finally:
            if pilot.disobeyed:
                forget()
        if not pilot.shots:
            raise CannotFly(pilot.failed or "No photo was taken")
        _copy(folder, len(pilot.shots), terminal)
        photos = shots.recall(folder)
        if len(photos) < len(pilot.shots):
            missing = len(pilot.shots) - len(photos)
            terminal.say(f"{missing} of {len(pilot.shots)} photos are missing")
        if rehearse:
            _learn(folder, [file for file, _ in photos], across, pilot.failed, terminal)


def nudge(folder: pathlib.Path, port: int = 5600):
    """A few short moves in the open, to see whether the drone goes where it is asked."""
    pilot, terminal = Nudge(), Terminal()
    with _phone(folder, port) as phone:
        try:
            _begin(phone, terminal)
            if phone.state.rehearsal:
                raise CannotFly(SIMULATED)
            _film(phone)
            _steer(phone, pilot, Blind(phone), terminal, ACROSS)
        except BaseException as reason:  # Ctrl-C too
            log.info("stopped by %r", reason, exc_info=not isinstance(reason, CannotFly))
            _give_back(phone, terminal)
            raise
        finally:
            if pilot.disobeyed:
                forget()
        for went in pilot.went:
            terminal.say(went)
        pilot.remember()
        if pilot.failed:
            raise CannotFly(pilot.failed)


def carry(folder: pathlib.Path, across: float = ACROSS, port: int = 5600):
    """Shows where the drone is while a person carries it along the wall. Nothing flies."""
    terminal = Terminal()
    times, found = [], []  # of the pictures since the first that was placed, and of those placed
    with _phone(folder, port) as phone:
        tracker = Tracker(across, _focal(_begin(phone, terminal)))
        _film(phone)
        terminal.say("Start in front of the sheet, 3 m away, and carry the drone along the wall")
        try:
            while phone.connected:
                if not (video := phone.frame(0.5)):
                    continue
                when, frame = video
                fix = tracker.see(frame, when)
                terminal.show(_place(fix), "Ctrl-C ends it")
                if fix:
                    log.debug("fix %s", _brief_fix(fix))
                    found.append(when)
                if found:
                    times.append(when)
        except KeyboardInterrupt:
            pass
        if not found:
            raise CannotFly(
                "The wall was never found: was the whole sheet in the picture, and upright?"
            )
        gap = max(later - when for when, later in pairwise([*found, times[-1]]))
        terminal.say(
            f"Placed {100 * len(found) / len(times):.0f} % of {len(times)} pictures, "
            f"never lost for more than {gap:.1f} s"
        )


def _place(fix: Fix | None) -> str:
    if not fix:
        return "lost"
    x, y, away = (value / 1000 for value in (fix.camera.x, fix.camera.y, fix.camera.distance))
    side, height = "right" if x > 0 else "left", "below" if y > 0 else "above"
    return f"{abs(x):.2f} m {side}, {abs(y):.2f} m {height} the sheet, {away:.2f} m from the wall"


@contextmanager
def _phone(folder: pathlib.Path, port: int) -> Iterator[Phone]:
    folder.mkdir(parents=True, exist_ok=True)
    with logging_to(folder / LOG), awake():
        try:
            phone = Phone(folder, port)
        except (OSError, NoKey) as reason:
            raise CannotFly(f"Cannot wait for the iPhone on port {port}: {reason}") from None
        with phone:
            yield phone


def _begin(phone: Phone, terminal: Terminal) -> tuple[int, int]:
    """Waits for the iPhone and the drone; says how large its live picture is."""
    _wait(terminal, "Open Brickgauge on the iPhone", lambda: phone.state)
    _wait(terminal, "Switch the drone on", lambda: phone.connected and phone.state.connected)
    terminal.show("Getting the camera ready")
    answer = _ask(phone, Order("prepare"), 35.0)
    if not answer.ok:
        raise CannotFly(f"The camera is not ready: {answer.why}")
    return _size(phone)


def _focal(size: tuple[int, int]) -> float:
    focal = rehearsal.known(size)
    if focal is None:
        what = "x".join(map(str, size))
        raise CannotFly(f"No rehearsal yet with a live picture of {what}: fly --rehearse first")
    return focal


def _rehearse(phone: Phone, across: float, terminal: Terminal) -> rehearsal.Rehearsal:
    """Starts the simulator inside the drone, once the sheet is in sight."""

    def sheet_seen() -> bool:
        video = phone.frame(0.1)
        return video is not None and crosses_in(video[1], across) is not None

    _wait(terminal, "Turn the camera to the printed sheet, 2 m away", sheet_seen)
    terminal.show("Confirm on the iPhone that the propellers are off")
    answer = _ask(phone, Order("rehearse", {"on": True}), math.inf)
    if not answer.ok:
        raise CannotFly(f"No rehearsal: {answer.why}")
    _wait(terminal, "Starting the simulator", lambda: phone.state.place)
    return rehearsal.Rehearsal(phone)


def _film(phone: Phone):
    """From now on the live picture is kept, to find out later what went wrong."""
    film = phone.folder / FILM
    film.mkdir(exist_ok=True)
    phone.film = film


def _size(phone: Phone) -> tuple[int, int]:
    """The size of the live picture, once it stays the same."""
    size, since, begun = None, 0.0, time.monotonic()
    while not size or time.monotonic() - since < STEADY:
        if time.monotonic() - begun > BLACK:
            raise CannotFly("There is no steady live picture from the drone")
        video = phone.frame(0.1)
        if video and video[1].shape[::-1] != size:
            size, since = video[1].shape[::-1], time.monotonic()
    return size


def _steer(phone: Phone, pilot: Pilot, eyes, terminal: Terminal, across: float):
    """Asks the pilot 20 times a second until it is done."""
    due, distance, saved = time.monotonic(), None, 0
    while not pilot.done:
        state = phone.state
        answers, fix, now = phone.answers(), eyes.fix(state), phone.now
        with eyes.lock:
            velocity, orders = pilot.step(now, state, fix, answers)
        sent = phone.send(velocity)
        for order in orders:
            phone.order(order)
        for answer in answers:
            log.debug("%.3f answer %s", now, answer)
        if fix:
            distance = fix.camera.distance
            log.debug("%.3f fix %s", now, _brief_fix(fix))
        log.debug("%.3f %s %s", now, "velocity" if sent else "velocity not sent", brief(velocity))
        for order in orders:
            log.debug("%.3f %s", now, order)
        if len(pilot.shots) > saved:
            saved = len(pilot.shots)
            since = time.time() - now  # 1970, on the clock of the iPhone
            taken = [replace(shot, time=shot.time + since) for shot in pilot.shots]
            shots.save(phone.folder, taken, across)
        terminal.show(
            pilot.says if phone.connected else "The iPhone is gone, waiting for it",
            f"battery {state.battery or '?'} %",
            f"{state.height:.1f} m up",
            f"{distance / 1000:.1f} m from the wall, {saved} photos" if distance else "",
        )
        due = max(due + PERIOD, time.monotonic())
        time.sleep(max(due - time.monotonic(), 0))
    terminal.say(pilot.failed or pilot.says)


def _fetch(phone: Phone, names: list[str], terminal: Terminal):
    """Photos over the air. The Mini 2 often fails at that; its cable does not."""
    before = shots.on_cards()

    def joined() -> bool:
        return shots.on_cards() not in ([], before)

    what = f"{len(names)} photos follow when the drone is down and the iPhone connected"
    if names and _landed(phone, terminal, what, joined):
        terminal.show(f"Fetching {len(names)} photos. Quicker: join the drone to this Mac")
        answer = _ask(phone, Order("fetch", {"names": names}), LISTING, joined)
        if not answer.ok:
            log.info("not over the air: %s", answer.why)


def _copy(folder: pathlib.Path, count: int, terminal: Terminal):
    """Waits for the drone's cable, or its card, for photos that did not come over the air."""
    seen: list[pathlib.Path] = []
    while len(shots.recall(folder)) < count:
        cards = shots.on_cards()
        if cards != seen:
            seen = cards
            try:
                if shots.bring(folder, cards):
                    return  # what is not there now never will be
                if cards:
                    terminal.say("The photos of this flight are not on this card")
            except OSError as reason:
                terminal.say(f"The copying broke off: {reason}")
                seen = []
        terminal.show(
            "Join the drone to this Mac with its cable, or put its card in, to copy the photos. "
            f"Later: brickgauge measure {folder}"
        )
        time.sleep(0.5)


def _learn(folder: pathlib.Path, photos, across: float, failed: str | None, terminal: Terminal):
    """What the rehearsal shows; without trouble the flights may begin."""
    frames = sorted((folder / FILM).glob("*.jpg"))
    try:
        lens = rehearsal.compare(photos, frames, across)
    except rehearsal.CannotCompare as reason:
        raise CannotFly(f"Rehearse again. {reason}") from None
    wide, high = lens.size
    terminal.say(f"Live picture: {wide} x {high}, {100 * lens.share:.0f} % as wide as a photo")
    terminal.say(f"From the lens to the sheet: {lens.distance / 1000:.2f} m. Is that right?")
    if failed:
        raise CannotFly(f"The rehearsal ended early: {failed}")
    rehearsal.remember(lens)
    terminal.say("The rehearsal went well")


def _end_rehearsal(phone: Phone, terminal: Terminal):
    if _landed(phone, terminal, "Land the drone with the sticks"):
        answer = _ask(phone, Order("rehearse", {"on": False}), 10.0)
        if not answer.ok:
            terminal.say(f"The simulator was not stopped: {answer.why}")
    terminal.say("Switch the drone off and on before a real flight")


def _landed(phone: Phone, terminal: Terminal, what: str, enough=lambda: False) -> bool:
    """Waits for the person to land, but not for an iPhone that stays away."""
    seen = time.monotonic()
    while not (phone.connected and _down(phone.state)):
        if enough():
            return False
        terminal.show(what)
        if phone.connected:
            seen = time.monotonic()
        elif time.monotonic() - seen > PATIENCE:
            terminal.say("The iPhone did not come back")
            return False
        time.sleep(PERIOD)
    return True


def _give_back(phone: Phone, terminal: Terminal):
    """Stops the drone where it is and lets the person fly."""
    flying = phone.state and not _down(phone.state)
    phone.send(Velocity())
    answer = _ask(phone, Order("release"), 1.0)
    free = answer.ok and _until(lambda: not phone.state.control, 1.0)
    if not flying:
        terminal.say("Stopped")
    elif free:
        terminal.say("Stopped: the drone hovers and the sticks work")
    else:
        terminal.say(
            "Stopped, but the iPhone did not confirm it. The app lets go by itself within "
            "3 seconds; if the sticks do not work then, press STOP on the iPhone"
        )


def _down(state: State) -> bool:
    return not (state.flying or state.motors)


def _ask(phone: Phone, order: Order, patience: float, enough=lambda: False) -> Answer:
    """The answer to an order. After a photo the next has `PATIENCE`."""
    log.debug("%.3f %s", phone.now, order)
    phone.order(order)
    photos, since = len(phone.photos), time.monotonic()
    while time.monotonic() - since < patience and not enough():
        for answer in phone.answers():
            log.debug("%.3f answer %s", phone.now, answer)
            if answer.order is order:
                return answer
        if len(phone.photos) > photos:
            photos, since, patience = len(phone.photos), time.monotonic(), PATIENCE
        time.sleep(PERIOD)
    return Answer(order, False, "The iPhone does not answer")


def _until(true: Callable[[], object], patience: float) -> bool:
    end = time.monotonic() + patience
    while not true():
        if time.monotonic() > end:
            return False
        time.sleep(PERIOD)
    return True


def _wait(terminal: Terminal, what: str, true: Callable[[], object]):
    """Asks the person for something and waits for it as long as it takes."""
    if not true():
        terminal.show(what)
        _until(true, math.inf)


class Eyes:
    """Looks for the drone in the video, in a thread of its own, always in the newest frame."""

    def __init__(self, phone: Phone, tracker: Tracker, pilot: Pilot):
        self.lock = threading.Lock()  # the pilot moves on while this asks where the drone is
        self._phone, self._tracker, self._pilot = phone, tracker, pilot
        self._found: deque[Fix] = deque(maxlen=1)
        self._trouble: Exception | None = None
        self._last: np.ndarray | None = None
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._look, daemon=True)

    def __enter__(self) -> "Eyes":
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._closing.set()

    def fix(self, state: State) -> Fix | None:
        """What was found since the last call."""
        if self._trouble:
            raise self._trouble
        return self._found.pop() if self._found else None

    def _look(self):
        try:
            while not self._closing.is_set():
                if video := self._phone.frame(0.1):
                    when, frame = video[0] - LATENCY, video[1]
                    if self._last is not None and np.array_equal(frame, self._last):
                        continue  # a camera always has some noise: this picture stands still
                    self._last = frame
                    with self.lock:
                        guess = self._pilot.motion.where(when)
                    if fix := self._tracker.see(frame, when, guess):
                        self._found.append(fix)
        except Exception as trouble:  # for the main thread, which stops the drone
            self._trouble = trouble


class Blind:
    """Stands in for `Eyes` where there is nothing to look for."""

    def __init__(self, phone: Phone):
        self.lock = threading.Lock()  # as `Eyes` has one
        self._phone = phone

    def fix(self, state: State) -> None:
        self._phone.frame()  # only to keep it


def _brief_fix(fix: Fix) -> str:
    camera, (right, below) = fix.camera, looks(fix.camera)
    return (
        f"time={fix.time:.3f} x={camera.x:.0f} y={camera.y:.0f} distance={camera.distance:.0f} "
        f"right={right:.1f} below={below:.1f} sheet={fix.sheet} sure={fix.sure:.2f}"
    )
