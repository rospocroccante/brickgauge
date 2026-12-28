"""A flight on the ground: the simulator inside the drone flies, with the propellers off.

The drone stands still with the printed sheet in view. This shows whether it does as it is told, and
how much of a photo the live picture shows. Without that nobody knows how far away the wall is.
"""

import json
import math
import pathlib
import threading
from dataclasses import dataclass, replace

import cv2
import numpy as np

from brickgauge import photo
from brickgauge.camera import Camera, from_sheet
from brickgauge.drone import Fix, State, looks
from brickgauge.link import Phone, settings
from brickgauge.sheet import ACROSS, CROSSES, find_crosses
from brickgauge.track import crosses_in

VIDEO = Camera((1280, 720), 2773.5 * 1280 / 4000)  # as wide as the photos, but 16:9
# Where a rehearsal pretends that the drone was put down: millimetres from the wall and below
# the centre of the sheet, facing it.
AWAY, BELOW = 2500.0, 1500.0
_FRAMES = 12  # of the live picture are compared with the photos


class CannotCompare(Exception):
    """The live picture and the photos do not show the same."""


class Rehearsal:
    """Stands in for `fly.Eyes`: the video does not show what the simulator does, but it tells."""

    def __init__(self, phone: Phone):
        self.lock = threading.Lock()  # as `Eyes` has one
        self._phone = phone
        self._start: State | None = None
        self._last: State | None = None
        self._flown = False

    def __enter__(self) -> "Rehearsal":
        return self

    def __exit__(self, *_):
        pass

    def fix(self, state: State) -> Fix | None:
        self._phone.frame()  # only to keep it
        if state is self._last or state.place is None:
            return None
        self._last = state
        self._flown = self._flown or state.flying or state.motors
        if not self._start or not self._flown:
            self._start = state
        camera = seen_from(state, self._start)
        if camera.distance < 300 or abs(looks(camera)[0]) > 60:
            return None
        crosses = camera.to_photo(CROSSES)
        sheet = bool(((crosses > 0) & (crosses < camera.size)).all())
        return Fix(state.time, camera, sheet, 1.0)


def seen_from(state: State, start: State) -> Camera:
    """The camera of a drone that was put down at `start`, facing the sheet."""
    north, east, up = 1000 * (np.array(state.place) - start.place)
    way = math.radians(start.heading)
    ahead = north * math.cos(way) + east * math.sin(way)
    aside = east * math.cos(way) - north * math.sin(way)
    yaw, pitch = math.radians(state.heading - start.heading), math.radians(-state.gimbal)
    turn = cv2.Rodrigues(np.array([pitch, 0, 0]))[0] @ cv2.Rodrigues(np.array([0, -yaw, 0]))[0]
    return replace(
        VIDEO,
        turn=tuple(cv2.Rodrigues(turn)[0].ravel().tolist()),
        x=float(aside),
        y=float(BELOW - up),
        distance=float(AWAY - ahead),
    )


@dataclass(frozen=True)
class Lens:
    """What the live picture shows from where the drone stands."""

    size: tuple[int, int]
    focal: float  # in widths of the picture
    share: float  # of the width of a photo
    distance: float  # millimetres from the lens to the wall


def compare(photos: list[pathlib.Path], frames: list[pathlib.Path], across: float = ACROSS) -> Lens:
    """The lens of the live picture, from the sheet as it and the photos show it."""
    seen, cameras = [], []
    for file in photos:
        picture, focal, _ = photo.load(file)
        crosses = find_crosses(photo.to_linear(picture))
        if crosses is not None:
            size = picture.shape[1::-1]
            seen.append(_from_middle(crosses, size))
            cameras.append(from_sheet(crosses, size, focal, across))
    if not seen:
        raise CannotCompare("The printed sheet is not in the photos")
    live, sizes = [], set()
    for file in frames[:: max(1, len(frames) // _FRAMES)]:
        frame = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        crosses = None if frame is None else crosses_in(frame, across)
        if crosses is not None:
            sizes.add(frame.shape[::-1])
            live.append(_from_middle(crosses, frame.shape[::-1]))
    if not live:
        raise CannotCompare("The printed sheet is not in the live picture")
    if len(sizes) > 1:
        raise CannotCompare("The live picture changed its size")
    still = max(np.ptp(np.array(places), axis=0).max() for places in (seen, live))
    if still > 0.004:  # of the width
        raise CannotCompare("The drone was moved")
    one, other = (np.median(places, axis=0) for places in (seen, live))
    one, other = one - one.mean(axis=0), other - other.mean(axis=0)
    larger = float((one * other).sum() / (one * one).sum())
    if np.abs(other - larger * one).max() > 0.002:
        raise CannotCompare("The live picture does not show the same as the photos")
    camera = cameras[0]
    distance = float(np.median([c.distance for c in cameras]))
    return Lens(sizes.pop(), larger * camera.focal / camera.size[0], 1 / larger, distance)


def _from_middle(pixels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Places in a picture, in widths from its middle."""
    return (pixels - (np.array(size) - 1) / 2) / size[0]


def remember(lens: Lens):
    """Keeps for the flights what a rehearsal found."""
    known = _known() | {_name(lens.size): round(lens.focal, 4)}
    (settings() / "video.json").write_text(json.dumps(known, indent=1) + "\n")


def known(size: tuple[int, int]) -> float | None:
    """The focal length of a live picture of this size, in widths; None before a rehearsal."""
    return _known().get(_name(size))


def _known() -> dict[str, float]:
    file = settings() / "video.json"
    return json.loads(file.read_text()) if file.exists() else {}


def _name(size: tuple[int, int]) -> str:
    return "x".join(map(str, size))
