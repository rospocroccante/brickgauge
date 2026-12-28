"""Finds from the drone's live video where the drone is in front of the wall.

The first fix needs the printed sheet. From there on the program keeps some of the frames, ties
them together where they overlap, and so gets a map of the wall. Every new frame is placed on it.

Courses and bricks repeat, so a frame fits almost as well one course too high. A place counts only
if the whole view fits there clearly better than anywhere around. A frame without such a place
gets no fix: the drone waits rather than flies on a wrong one.
"""

from dataclasses import dataclass, replace
from functools import cache

import cv2
import numpy as np

from brickgauge.camera import Camera
from brickgauge.drone import Fix, looks
from brickgauge.sheet import (
    ACROSS,
    AROUND,
    CENTRE,
    CROSSES,
    PER_MM,
    draw_page,
    middle_of_cross,
)

FOCAL = 2773.5 / 4000  # in frame widths: the camera of the DJI Mini 2
STEP = 6.0  # millimetres to a pixel where the courses are measured
COURSE = 42.0, 115.0  # millimetres from one course to the next, at least and at most
POINTS = 160  # of a kept frame, that are looked for in others
CELL = 8.0  # millimetres to a pixel of the map
SHARED = 0.3  # of a view that has to lie on the map
DOUBT = 0.6  # at most; see _Match. True places reach 0.51, and slips start at 0.82
CELLS = 6, 10  # rows and columns of the view, in which courses are looked at
FIRM = np.radians([0.15, 0.1, 0.05])  # at best, how well courses tell the tilt, yaw and roll
LOOSE = 1.0  # radians: nothing is known about an angle
GIMBAL = np.radians(0.7)  # by which it holds the camera off level
PRINTED = 0.4  # millimetres by which the crosses may be off
AWAY = 1.0, 0.96, 1.04, 0.92, 1.08, 0.88, 1.12  # shares of the expected distance, see _further
LENS = 3  # frames from which the bend of the lens is learnt
LENSES = 0.04  # the bend that a lens may well have
BENT = 0.01  # more than this, and the frame is looked at again without it
MISFIT = 0.7  # pixels by which the crosses may be off a sheet that is flat
ASKEW = np.radians(12)  # by which the sheet may hang: from 17 on the photos cannot be measured
_WINDOW = {"winSize": (21, 21), "maxLevel": 2}
_READING = cv2.aruco.DetectorParameters()
_READING.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
_READING.perspectiveRemovePixelPerCell = 8  # a cell of the code is told by its middle,
_READING.perspectiveRemoveIgnoredMarginPerCell = 0.3  # which bright paper reaches last
_READING.errorCorrectionRate = 1.0  # five cells of 36 may be wrong: the crosses decide in the end
_READER = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11), _READING
)
TILTS = np.radians(np.arange(-4, 4.1, 0.5))  # that are tried for the camera looking up or down


def _even(frame: np.ndarray) -> np.ndarray:
    """The frame with the same light and contrast everywhere; 128 is the usual tone."""
    small = cv2.resize(frame, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    around = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 5)
    size = frame.shape[::-1]
    tone = frame - cv2.resize(around, size, interpolation=cv2.INTER_LINEAR)
    strength = cv2.resize(np.abs(tone), small.shape[::-1], interpolation=cv2.INTER_AREA)
    strength = cv2.resize(cv2.GaussianBlur(strength, (0, 0), 8), size)
    return np.clip(tone / (strength + 1) * 32 + 128, 0, 255).astype(np.uint8)


def _flat(even: np.ndarray, camera: Camera, box, step: float) -> np.ndarray:
    """The part of the wall in `box` (left, right, top, bottom) from straight ahead."""
    left, right, top, bottom = box
    size = round((right - left) / step), round((bottom - top) / step)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * (np.array(size) - 1.0)
    there = camera.to_photo((corners + 0.5) * step + [left, top])
    back = cv2.getPerspectiveTransform(corners.astype(np.float32), there.astype(np.float32))
    return cv2.warpPerspective(even, back, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _rotation(camera: Camera) -> np.ndarray:
    return cv2.Rodrigues(np.array(camera.turn, float))[0]


def _turned(camera: Camera, *angles: float) -> Camera:
    """Turned about the axes of the wall, in radians."""
    turn = _rotation(camera) @ cv2.Rodrigues(np.array(angles, float))[0]
    return replace(camera, turn=tuple(cv2.Rodrigues(turn)[0].ravel()))


# How the camera stands: courses are level and equally high.


def _fan(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much the courses climb per millimetre in cells of the view; weight; height of cells."""
    apart, cell = 16, 26
    soft = cv2.GaussianBlur(cv2.blur(flat, (8, 1)), (1, 5), 0.8)
    one, two = soft[:, :-apart], soft[:, apart:]
    down = np.gradient(one, axis=0), np.gradient(two, axis=0)
    rows, columns = one.shape[0] // cell, one.shape[1] // cell

    def total(values):
        values = values[: rows * cell, : columns * cell]
        return values.reshape(rows, cell, columns, cell).sum(axis=(1, 3)).ravel()

    weight = np.maximum(total(down[0] * down[1]), 0)
    climb = -total((down[0] + down[1]) / 2 * (two - one)) / apart / (weight + 1e-3)
    high = np.repeat((np.arange(rows) + 0.5) * cell - flat.shape[0] / 2, columns) * STEP
    return climb, weight, high


def _tones(flat: np.ndarray) -> np.ndarray:
    """The view and its level edges: between them they show the courses of any wall."""
    edges = np.abs(np.gradient(flat, axis=0))
    both = np.stack([flat - flat.mean(), edges - edges.mean()])
    return np.clip(both / (both.std(axis=(1, 2), keepdims=True) + 1e-3), -2, 2)


def _middles(count: int) -> np.ndarray:
    """Places of the pixels of the flat view, from its middle, in millimetres."""
    return (np.arange(count) - (count - 1) / 2) * STEP


def _fit(columns: list, values: np.ndarray, weight: np.ndarray, usual: float) -> np.ndarray:
    """Least squares in which values further off than `usual` count for less."""
    a = np.stack(np.broadcast_arrays(*columns), axis=-1).reshape(len(values), -1)
    found = np.zeros(a.shape[1])
    for _ in range(6):
        trust = weight / (1 + ((values - a @ found) / usual) ** 2)
        found = np.linalg.lstsq((a * trust[:, None]).T @ a, a.T @ (trust * values), rcond=None)[0]
    return found


def _phases(seen: np.ndarray, wave: float, middle: np.ndarray) -> tuple[np.ndarray, ...]:
    """How far the courses lie off their usual place in cells of the view, millimetres.

    Also how strongly they show there, and the middles of the cells.
    """
    rows, columns = CELLS
    tall, broad = seen.shape[1] // rows, seen.shape[2] // columns
    turns = np.exp(-2j * np.pi * wave * _middles(seen.shape[1]))
    parts = (seen * turns[:, None])[:, : tall * rows, : broad * columns]
    parts = parts.reshape(2, rows, tall, columns, broad).sum(axis=(2, 4))
    parts = (parts * parts.sum(axis=(1, 2)).conj()[:, None, None]).sum(axis=0)
    cy = np.repeat(_middles(rows) * tall, columns)
    cx = np.tile(_middles(columns) * broad, rows)
    off = -np.angle(parts).ravel() / (2 * np.pi * wave)
    return off, np.abs(parts).ravel(), cx + middle[0], cy + middle[1]


def _ahead(even: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """The wall in the middle of the view, and where its middle lies seen from the camera's foot."""
    wide = 0.6 * camera.distance * even.shape[1] / camera.focal / 1.44
    high = 0.46 * camera.distance * even.shape[0] / camera.focal
    x, y = camera.to_wall((np.array([camera.size]) - 1) / 2)[0]
    seen = _flat(even, camera, (x - wide, x + wide, y - high, y + high), STEP)
    return seen.astype(np.float32) - 128, np.array([x - camera.x, y - camera.y])


def _fit_cells(shape: list, off: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fits the cells of a view, and says how far each number can be trusted.

    That is seen by leaving out one row of cells after the other, then the columns: it tells
    irregular courses, a bush, or a wall that ends in the view.
    """
    weight = np.minimum(weight, np.median(weight))
    shape = np.array([np.broadcast_to(line, off.shape) for line in shape])
    rows, columns = np.indices(CELLS).reshape(2, -1)
    loose = np.zeros(len(shape))
    found = _fit(shape, off, weight, 4.0)
    for part in (rows, columns // 2):
        count = part.max() + 1
        others = [
            _fit(shape[:, part != i], off[part != i], weight[part != i], 4.0) for i in range(count)
        ]
        spread = ((np.array(others) - found) ** 2).sum(axis=0) * (count - 1) / count
        loose = np.maximum(loose, np.sqrt(spread))
    return found, 1.5 * loose


def _bow(even: np.ndarray, camera: Camera, course: float) -> tuple[float, float]:
    """The bend of the lens, by which straight courses look bowed, and how far to trust that."""
    far = camera.distance
    seen, middle = _ahead(even, camera)
    off, weight, cx, cy = _phases(_tones(seen), 1 / course, middle)
    wall = np.column_stack([cx + camera.x, cy + camera.y])
    small = 0.001
    bowed = camera.to_wall(replace(camera, bend=small).to_photo(wall))[:, 1] - wall[:, 1]
    shape = [1.0, cy, -(cy**2) / far, cx * cy / far, cx, bowed / small]
    found, loose = _fit_cells(shape, off, weight)
    return float(found[5]), float(loose[5])


def _straight(frame: np.ndarray, focal: float, bend: float) -> np.ndarray:
    """The frame as a lens without bend would take it."""
    if bend == 0:
        return frame
    size = frame.shape[::-1]
    middle = (np.array(size) - 1) / 2
    lens = np.array([[focal, 0, middle[0]], [0, focal, middle[1]], [0, 0, 1]])
    ways = cv2.initUndistortRectifyMap(lens, (bend, 0, 0, 0), None, lens, size, cv2.CV_16SC2)
    return cv2.remap(frame, *ways, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _level(even: np.ndarray, camera: Camera, course=COURSE) -> tuple[Camera, float, np.ndarray]:
    """The camera turned until the courses are level and equal, and the height of a course.

    Also how far to trust the tilt, yaw and roll, in radians: no two walls are equally regular.
    The height of a course is looked for between the two of `course`.
    """
    given, far = camera, camera.distance
    high = 0.46 * far * even.shape[0] / camera.focal
    for _ in range(3):
        seen, middle = _ahead(even, camera)
        climb, weight, y = _fan(seen)
        yaw, roll = _fit([(y + middle[1]) / far, 1.0], climb, weight, 0.01)
        camera = _turned(camera, 0, yaw, roll)

    seen, middle = _ahead(even, camera)
    seen = _tones(seen)
    y = _middles(seen.shape[1]) + middle[1]
    waves = np.arange(1 / course[1], 1 / course[0], 1 / (12 * high))
    turns = np.exp(-2j * np.pi * waves[:, None, None] * (y + TILTS[:, None] * y**2 / far))
    row = seen.mean(axis=2).T
    power = sum((np.abs(part @ row) ** 2).sum(axis=2) for part in (turns, turns**2))
    wave, tilt = np.unravel_index(power.argmax(), power.shape)
    wave = waves[wave]
    camera = _turned(camera, TILTS[tilt], 0, 0)

    for _ in range(2):
        seen, middle = _ahead(even, camera)
        off, weight, cx, cy = _phases(_tones(seen), wave, middle)
        shape = [1.0, cy, -(cy**2) / far, cx * cy / far, cx]
        found = _fit(shape, off, np.minimum(weight, np.median(weight)), 4.0)
        if np.abs(found[2:]).max() > np.radians(3):  # slanted lines across several courses
            return given, 1 / wave, np.full(3, LOOSE)
        camera = _turned(camera, *found[2:])
        wave /= 1 + found[1]
    loose = _fit_cells(shape, off, weight)[1][2:]
    return camera, 1 / wave, np.minimum(np.hypot(loose, FIRM), LOOSE)


def _held(camera: Camera, loose: np.ndarray) -> tuple[Camera, np.ndarray]:
    """What courses say about the turn of the camera, and what is known of the gimbal: together."""
    right, _, ahead = _rotation(camera)
    ways = np.array([[ahead[2], -ahead[0]], [right[2], -right[0]]])
    tilt, roll = np.linalg.solve(ways, [-ahead[1], -right[1]])  # turned by these it hangs level
    share = loose**2 / (loose**2 + GIMBAL**2)
    camera = _turned(camera, tilt * share[0], 0, roll * share[2])
    return camera, loose * np.sqrt(1 - share * [1, 0, 1])


# The printed sheet.


def _code(grey: np.ndarray) -> np.ndarray | None:
    """The four corners of the black code on the sheet, in pixels.

    On a dark wall the camera makes the paper so bright that it eats into the black, which is
    why the black is made wider first.
    """
    for larger, wider in ((1, 3), (2, 3)):
        tried = cv2.resize(grey, None, fx=larger, fy=larger, interpolation=cv2.INTER_CUBIC)
        tried = cv2.erode(tried, np.ones((wider, wider), np.uint8))
        corners, names, _ = _READER.detectMarkers(tried)
        if names is not None and 0 in names:
            corners = corners[list(names.ravel()).index(0)][0].astype(float)
            return (corners + 0.5) / larger - 0.5
    return None


def _stand(camera: Camera, pixels: np.ndarray, printed: np.ndarray) -> tuple[Camera, float, float]:
    """The camera put where it sees `printed` at `pixels`, without turning it.

    Also the angle at which the sheet hangs, and the largest misfit in pixels.
    """
    ways = _rays(camera, pixels) @ _rotation(camera)
    seen = (ways[:, 0] + 1j * ways[:, 1]) / ways[:, 2]
    there = printed[:, 0] + 1j * printed[:, 1]
    a = np.stack([there, np.ones(4)], axis=-1)
    (turn, move), *_ = np.linalg.lstsq(a, seen, rcond=None)
    far = 1 / np.abs(turn)
    misfit = np.abs(a @ [turn, move] - seen).max() * camera.focal
    camera = replace(
        camera, x=float(-move.real * far), y=float(-move.imag * far), distance=float(far)
    )
    return camera, float(np.angle(turn)), float(misfit)


def _poses(printed: np.ndarray, pixels: np.ndarray, camera: Camera) -> list[tuple[float, Camera]]:
    """The two places from which `printed` looks like this, each after its misfit in pixels.

    A small sheet looks nearly the same from the left and from the right.
    """
    x, y = (np.array(camera.size) - 1) / 2
    lens = np.array([[camera.focal, 0, x], [0, camera.focal, y], [0, 0, 1]])
    solid = np.column_stack([printed, np.zeros(len(printed))]).astype(float)
    ways = cv2.solvePnPGeneric(solid, pixels, lens, None, flags=cv2.SOLVEPNP_IPPE)
    poses = []
    for turn, move in zip(ways[1], ways[2], strict=True):
        eye = -cv2.Rodrigues(turn)[0].T @ move.ravel()
        pose = replace(camera, turn=tuple(turn.ravel()), x=eye[0], y=eye[1], distance=-eye[2])
        misfit = np.linalg.norm(pose.to_photo(printed) - pixels, axis=1).max()
        poses.append((float(misfit), pose))
    return sorted(poses, key=lambda pose: pose[0])


def crosses_in(
    frame: np.ndarray, across: float = ACROSS, focal: float = FOCAL
) -> np.ndarray | None:
    """The four crosses of the printed sheet in a frame, in pixels, from up to 30 degrees aside."""
    seen = _code(frame)
    if seen is None:
        return None
    crosses, code = CROSSES * across / ACROSS, _printed_code(across)
    camera = Camera(frame.shape[::-1], focal * frame.shape[1])
    tries = []
    for _, pose in _poses(code, seen, camera):
        for _ in range(2):  # the code says roughly where the crosses are, and they say it well
            found = [middle_of_cross(frame, pose.to_photo(at + AROUND)) for at in crosses]
            if any(cross is None for cross in found):
                break
            misfit, pose = _poses(crosses, np.array(found), camera)[0]
        else:
            tries.append((misfit, np.array(found)))
    misfit, found = min(tries, key=lambda one: one[0], default=(np.inf, None))
    return found if misfit < MISFIT else None


@cache
def _printed_code(across: float) -> np.ndarray:
    """The corners of the code on the sheet, from the middle of its crosses, millimetres."""
    corners = (_code(draw_page()) + 0.5) / PER_MM - CENTRE
    return (corners * across / ACROSS).astype(np.float32)


class _Sheet:
    """The printed sheet, with its real size."""

    def __init__(self, across: float):
        self.crosses = CROSSES * across / ACROSS
        self._code = _printed_code(across)

    def find(self, frame: np.ndarray, camera: Camera, near=False) -> tuple | None:
        """The crosses in pixels, and where a camera that is turned like this one stands.

        `near`: the place of the camera is known as well, so the sheet has to be where it says.
        """
        corner = np.zeros(2, int)
        part = frame
        if near:
            around = camera.to_photo(np.array([[-250.0, -250.0], [250.0, 250.0]]))
            corner, last = np.clip(around, 0, frame.shape[::-1]).astype(int)
            part = frame[corner[1] : last[1], corner[0] : last[0]]
            if min(part.shape) < 180 * camera.scale:
                return None
        code = _code(part)
        if code is None:
            return None
        code += corner
        rough, angle, misfit = _stand(camera, code, self._code)
        if misfit > 2:
            return None
        spin = _spin(angle).T
        crosses = [
            middle_of_cross(frame, rough.to_photo((at + AROUND) @ spin)) for at in self.crosses
        ]
        if any(cross is None for cross in crosses):
            return None
        crosses = np.array(crosses)
        camera, _, misfit = _stand(camera, crosses, self.crosses)
        return (crosses, camera) if misfit < 0.8 else None


def _spin(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


# The map: kept frames and what ties them together.


def _rays(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """Directions in which the camera sees these pixels."""
    flat = (np.asarray(pixels, float) - (np.array(camera.size) - 1) / 2) / camera.focal
    return np.concatenate([flat, np.ones((len(flat), 1))], axis=1)


def _spots(cameras: list[Camera], rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where rays (camera x point x 3) meet the wall, and how that moves with the camera.

    The six numbers of a camera: turns about the axes of the wall, x, y, log of the distance.
    """
    ways = rays @ np.stack([_rotation(c) for c in cameras])
    p, q = ways[..., 0] / ways[..., 2], ways[..., 1] / ways[..., 2]
    x, y, far = (
        np.array([getattr(c, n) for c in cameras])[:, None] for n in ("x", "y", "distance")
    )
    one, none = np.ones_like(p), np.zeros_like(p)
    slope = np.stack(
        [
            np.stack([-far * p * q, far * (1 + p**2), -far * q, one, none, far * p], axis=-1),
            np.stack([-far * (1 + q**2), far * p * q, far * p, none, one, far * q], axis=-1),
        ],
        axis=-2,
    )
    return np.stack([x + far * p, y + far * q], axis=-1), slope


def _moved(camera: Camera, change: np.ndarray) -> Camera:
    turn = _rotation(camera) @ cv2.Rodrigues(-change[:3])[0]
    return replace(
        camera,
        turn=tuple(cv2.Rodrigues(turn)[0].ravel()),
        x=float(camera.x + change[3]),
        y=float(camera.y + change[4]),
        distance=float(camera.distance * np.exp(change[5])),
    )


@dataclass(eq=False)
class _View:
    """A frame that is kept."""

    camera: Camera
    even: np.ndarray
    points: np.ndarray  # pixels that can be found again
    level: np.ndarray  # its rotation, by its courses and the gimbal
    loose: np.ndarray  # how far to trust that
    crosses: np.ndarray | None

    def apart(self, camera: Camera) -> float:
        """How far another camera is from this one; from 1 on it deserves a view of its own."""
        size = np.array(camera.size) * camera.distance / camera.focal
        off = np.array([camera.x - self.camera.x, camera.y - self.camera.y]) / size
        nearer = np.log(camera.distance / self.camera.distance)
        return float(np.linalg.norm([off[0] / 0.14, off[1] / 0.2, nearer / 0.08]))


def _follow(view: _View, even: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """The points of a view in another frame, whose camera is nearly known; and which count."""
    start = camera.to_photo(view.camera.to_wall(view.points)).astype(np.float32)
    points = view.points.astype(np.float32)
    flow = cv2.OPTFLOW_USE_INITIAL_FLOW
    found, ok, _ = cv2.calcOpticalFlowPyrLK(
        view.even, even, points, start.copy(), None, **_WINDOW, flags=flow
    )
    edge = np.array(camera.size) - 12
    ok = ok.ravel().astype(bool) & (found > 12).all(axis=1) & (found < edge).all(axis=1)
    near = np.linalg.norm(found - start, axis=1) < 12  # further off it is another joint
    return found.astype(float), ok & near


def _place(camera: Camera, pixels: np.ndarray, wall: np.ndarray) -> tuple[Camera, float, float]:
    """The camera that sees these points of the wall; share of points that fit; their misfit."""
    rays = _rays(camera, pixels)[None]
    for _ in range(6):
        spots, slope = _spots([camera], rays)
        off = wall - spots[0]
        miss = np.linalg.norm(off, axis=1)
        usual = max(1.5 * np.median(miss), 1.0)
        trust = 1 / (1 + (miss / usual) ** 2) ** 2
        a = slope[0].reshape(-1, 6)
        weighed = a * np.repeat(trust, 2)[:, None]
        change = np.linalg.solve(weighed.T @ a + np.eye(6) * 1e-6, weighed.T @ off.ravel())
        camera = _moved(camera, change)
    miss = np.linalg.norm(wall - _spots([camera], rays)[0][0], axis=1)
    fits = miss < 5
    return camera, float(fits.mean()), float(np.median(miss))


@dataclass(frozen=True)
class _Match:
    """Where a view fits on the map."""

    off: np.ndarray  # millimetres from where it was thought to be
    score: float  # 1 is a perfect likeness
    next: float  # score of the next best place

    @property
    def doubt(self) -> float:
        """How different the view looks here, against how different it looks elsewhere."""
        return (1 - self.score) / max(1 - self.next, 1e-6)


def _agree(view: "_View", sheet: _Sheet) -> tuple[Camera, float]:
    """The camera by which the crosses, the courses and the gimbal agree best, and how badly."""
    alone = _Map(sheet)
    alone.views = [view]
    for _ in range(5):
        alone._settle()
    turned = cv2.Rodrigues(view.level.T @ _rotation(view.camera))[0].ravel() / view.loose
    off = view.camera.to_wall(view.crosses) - sheet.crosses @ _spin(alone._angle).T
    return view.camera, float((turned**2).sum() + (off**2).sum() / PRINTED**2)


class _Map:
    """The wall as seen so far, x and y from the centre of the printed sheet."""

    def __init__(self, sheet: _Sheet):
        self.views: list[_View] = []
        self.ties: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        self.picture = np.zeros((1, 1), np.float32)
        self.known = np.zeros((1, 1), np.float32)
        self.corner = np.zeros(2)
        self._sheet = sheet
        self._angle = 0.0

    def nearest(self, camera: Camera) -> _View:
        return min(self.views, key=lambda view: view.apart(camera))

    def add(self, view: _View) -> None:
        """Keeps a frame, ties it to its neighbours and moves all of them into agreement."""
        near = sorted(self.views, key=lambda other: other.apart(view.camera))[:5]
        for other in near:
            if other.apart(view.camera) > 4:
                continue
            found, ok = _follow(other, view.even, view.camera)
            if ok.sum() > 30:
                here, there = _rays(other.camera, other.points), _rays(view.camera, found)
                self.ties.append((self.views.index(other), len(self.views), here, there, ok))
        self.views.append(view)
        for _ in range(3):
            self._settle()
        self._draw()

    def _settle(self) -> None:
        count = 6 * len(self.views) + 1  # the last number is the angle of the sheet
        square, pull = np.eye(count) * 1e-9, np.zeros(count)
        cameras = [view.camera for view in self.views]
        if self.ties:
            ones, others, here, there, ok = (
                np.array(part) for part in zip(*self.ties, strict=True)
            )
            at, slope = _spots([cameras[i] for i in ones], here)
            to, slant = _spots([cameras[i] for i in others], there)
            # In pixels, not millimetres: otherwise a smaller wall would always fit better.
            far = np.array([c.distance for c in cameras])
            scale = (cameras[0].focal / np.sqrt(far[ones] * far[others]))[:, None, None]
            off = (to - at) * scale
            miss = np.linalg.norm(off, axis=-1)
            trust = ok / (1 + (miss / 0.8) ** 2) ** 2 / 0.6**2
            a = np.concatenate([slope, -slant], axis=-1) * scale[..., None]
            a[..., [5, 11]] += off[..., None] / 2
            weighed = a * trust[..., None, None]
            blocks = np.einsum("tpki,tpkj->tij", weighed, a)
            pulls = np.einsum("tpki,tpk->ti", weighed, off)
            for i, j, block, part in zip(ones, others, blocks, pulls, strict=True):
                where = np.r_[6 * i : 6 * i + 6, 6 * j : 6 * j + 6]
                square[np.ix_(where, where)] += block
                pull[where] += part
        for i, view in enumerate(self.views):
            turned = cv2.Rodrigues(view.level.T @ _rotation(view.camera))[0].ravel()
            here = np.arange(6 * i, 6 * i + 3)
            # Where the wall ends within the view its courses may be far wrong.
            trust = 1 / (1 + (turned / (2 * view.loose)) ** 2) ** 2 / view.loose**2
            square[here, here] += trust
            pull[here] += trust * turned
            if view.crosses is not None:
                spots, slope = _spots([view.camera], _rays(view.camera, view.crosses)[None])
                printed = self._sheet.crosses @ _spin(self._angle).T
                sideways = np.stack([printed[:, 1], -printed[:, 0]], axis=-1)
                a = np.concatenate([slope[0], sideways[..., None]], axis=-1).reshape(-1, 7)
                where = np.r_[6 * i : 6 * i + 6, count - 1]
                square[np.ix_(where, where)] += a.T @ a / PRINTED**2
                pull[where] += a.T @ (printed - spots[0]).ravel() / PRINTED**2
        change = np.linalg.solve(square, pull)
        for i, view in enumerate(self.views):
            view.camera = _moved(view.camera, change[6 * i : 6 * i + 6])
        self._angle += change[-1]

    def _draw(self) -> None:
        """Lays all views on one picture of the wall."""
        boxes = [_inside(view.camera) for view in self.views]
        low = np.floor(np.array([[b[0], b[2]] for b in boxes]).min(axis=0) / CELL) * CELL
        size = np.ceil((np.array([[b[1], b[3]] for b in boxes]).max(axis=0) - low) / CELL)
        total, known = (np.zeros(size.astype(int)[::-1] + 1, np.float32) for _ in range(2))
        for view, box in zip(self.views, boxes, strict=True):
            left, top = (np.ceil((np.array([box[0], box[2]]) - low) / CELL)).astype(int)
            wide, high = ((np.array([box[1] - box[0], box[3] - box[2]])) / CELL).astype(int) - 1
            x, y = low + np.array([left, top]) * CELL
            box = x, x + wide * CELL, y, y + high * CELL
            total[top : top + high, left : left + wide] += _cells(view.even, view.camera, box)
            known[top : top + high, left : left + wide] += 1
        self.picture = total / np.maximum(known, 1)
        self.known = np.minimum(known, 1)
        self.corner = low

    def where(self, even: np.ndarray, camera: Camera, reach: float) -> _Match:
        """The place up to `reach` millimetres from the camera's where the whole view fits best."""
        left, right, top, bottom = _inside(camera)
        wide, high = int((right - left) / CELL), int((bottom - top) / CELL)
        if min(wide, high) < 60:  # a wild guess at the camera
            return _Match(np.zeros(2), -1.0, 1.0)
        box = left, left + wide * CELL, top, top + high * CELL
        view = _cells(even, camera, box)
        more = int(np.ceil(reach / CELL))
        # The view does not lie on the cells of the map, so the map is what moves.
        size = wide + 2 * more, high + 2 * more
        begin = (np.array([left, top]) - self.corner) / CELL - more
        shift = np.array([[1, 0, begin[0]], [0, 1, begin[1]]])
        way = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        wall, known = (
            cv2.warpAffine(p, shift, size, flags=way) for p in (self.picture, self.known)
        )
        both = cv2.matchTemplate(wall, view, cv2.TM_CCORR)
        ours = cv2.matchTemplate(known, view**2, cv2.TM_CCORR)
        theirs = _sums(wall**2, wide, high)
        shared = _sums(known, wide, high) / (wide * high)
        score = np.where(shared > SHARED, both / np.sqrt(np.maximum(ours * theirs, 1)), -1)
        _, best, _, at = cv2.minMaxLoc(score)
        rest = score.copy()
        cv2.circle(rest, at, 3, -1, -1)
        off = (np.array(at) - more) * CELL
        return _Match(off, best, float(rest.max()))


def _cells(even: np.ndarray, camera: Camera, box) -> np.ndarray:
    """A part of the wall in cells of the map; each covers some pixels, whose noise it evens out."""
    return _flat(cv2.blur(even, (3, 3)), camera, box, CELL).astype(np.float32) - 128


def _sums(values: np.ndarray, wide: int, high: int) -> np.ndarray:
    """The sum of each part of that size."""
    total = cv2.integral(values)
    return total[high:, wide:] - total[:-high, wide:] - total[high:, :-wide] + total[:-high, :-wide]


def _inside(camera: Camera) -> tuple[float, float, float, float]:
    """The largest upright rectangle of the wall that lies within the view."""
    w, h = np.array(camera.size) - 1.0
    a, b, c, d = camera.to_wall(np.array([[8, 8], [w - 8, 8], [w - 8, h - 8], [8, h - 8]]))
    return max(a[0], d[0]), min(b[0], c[0]), max(a[1], b[1]), min(c[1], d[1])


class Tracker:
    """Finds the camera from one frame after the other."""

    def __init__(self, across: float = ACROSS, focal: float = FOCAL):
        self._sheet = _Sheet(across)
        self._map = _Map(self._sheet)
        self._across, self._focal = across, focal
        self._bend = 0.0  # of the lens
        self._bends: list[float] = []
        self._course = 0.0  # height of a course with its joint, millimetres
        self._last: Fix | None = None
        self._sensed: Camera | None = None  # the guess that came with the last fix
        self._speed = np.zeros(3)
        self._lost = 0  # frames without a place since the last fix
        self.match: _Match | None = None

    def see(self, frame: np.ndarray, time: float, guess: Camera | None = None) -> Fix | None:
        """Where the camera was when it took this frame; None when that is not certain."""
        frame = _straight(frame, self._focal * frame.shape[1], self._bend)
        even = _even(frame)
        if len(self._bends) < LENS:
            self._learn(frame, even)
            return None
        if self._last is None:
            fix = self._begin(frame, even, time)
        else:
            fix = self._go_on(frame, even, time, guess)
        if fix is None:
            return None
        if self._last and time > self._last.time:
            now, before = fix.camera, self._last.camera
            moved = [now.x - before.x, now.y - before.y, now.distance - before.distance]
            self._speed = np.clip(np.array(moved) / (time - self._last.time), -700, 700)
        self._last, self._sensed = fix, guess
        self._lost = 0
        return replace(fix, camera=replace(fix.camera, bend=self._bend))

    def _learn(self, frame: np.ndarray, even: np.ndarray) -> None:
        """The bend of the lens, from some frames of the wall around the sheet."""
        first = self._first(frame, even)
        if first is None:
            return
        view, course = first
        rest, loose = _bow(even, view.camera, course)
        bend = (self._bend + rest) * LENSES**2 / (LENSES**2 + loose**2)
        if abs(bend - self._bend) > BENT:  # too bent to be measured well: look again
            self._bends = []
            self._bend = float(np.clip(bend, -0.1, 0.1))
            return
        self._bends.append(bend)
        if len(self._bends) == LENS:
            self._bend = float(np.median(self._bends))

    def _first(self, frame: np.ndarray, even: np.ndarray) -> tuple[_View, float] | None:
        """The view of the sheet, placed by it and the courses around it, and their height.

        A small sheet looks nearly the same from the left and from the right. The gimbal and the
        courses tell which it is; None when they do not.
        """
        size = frame.shape[::-1]
        crosses = crosses_in(frame, self._across, self._focal)
        if crosses is None:
            return None
        flat, ways = Camera(size, self._focal * size[0]), []
        for _, pose in _poses(self._sheet.crosses, crosses, flat):
            aside = _turned(flat, 0, -np.radians(looks(pose)[0]), 0)
            rough, askew, _ = _stand(aside, crosses, self._sheet.crosses)
            if abs(askew) > ASKEW:
                return None
            level, course, loose = _level(even, rough)
            level, loose = _held(level, loose)
            view = self._view(even, rough, crosses, _rotation(level), loose)
            camera, cost = _agree(view, self._sheet)
            ways.append((cost, course * camera.distance / rough.distance, view))
        (best, course, view), (other, _, twin) = sorted(ways, key=lambda way: way[0])
        apart = cv2.Rodrigues(_rotation(view.camera).T @ _rotation(twin.camera))[0]
        if best > 40 or (other - best < 4 and np.linalg.norm(apart) > np.radians(1)):
            return None
        return view, course

    def _begin(self, frame: np.ndarray, even: np.ndarray, time: float) -> Fix | None:
        """The first fix, from the printed sheet and the level courses around it."""
        first = self._first(frame, even)
        if first is None:
            return None
        view, self._course = first
        self._map.add(view)
        return Fix(time, view.camera, sheet=True, sure=1.0)

    def _go_on(self, frame, even, time: float, guess: Camera | None) -> Fix | None:
        """A fix on the map, first from where the camera should be by now, then from further off."""
        waited = max(time - self._last.time, 0)
        reach = min(250 + 500 * waited, 800 if guess and waited < 5 else 3000)
        expected = self._expected(frame.shape[::-1], waited, guess)
        if guess:  # a guess that was put right since then jumps
            reach += float(np.hypot(guess.x - expected.x, guess.y - expected.y))
        camera, match = self._settled(even, expected, reach)
        if match is None:
            camera = self._further(even, expected)
            off = self._map.where(even, camera, reach).off
            camera = replace(camera, x=float(camera.x + off[0]), y=float(camera.y + off[1]))
            camera, match = self._settled(even, camera, reach)
            if match is None:
                return None
        found = self._sheet.find(frame, camera, near=True)
        if self._map.nearest(camera).apart(camera) > 1:
            near = 0.95 * self._course, 1.05 * self._course
            level, _, loose = _level(even, camera, near)
            level, loose = _held(level, loose)
            view = self._view(even, camera, found and found[0], _rotation(level), loose)
            self._map.add(view)
            camera = self._map.views[-1].camera
        return Fix(time, camera, sheet=found is not None, sure=float(1 - match.doubt))

    def _further(self, even: np.ndarray, expected: Camera) -> Camera:
        """Another camera to look for the lost place with: every frame tries another distance.

        The view fits the map only at the right size, to some 2 %. The courses tell the size on a
        regular wall, but now and then they mislead, so only every other frame believes them.
        """
        turn = self._lost
        self._lost += 1
        if turn == 0:
            return expected
        camera, course, loose = _level(even, expected, (0.8 * self._course, 1.25 * self._course))
        by_courses = turn % 2 and loose[0] < 2 * GIMBAL
        away = self._course / course if by_courses else AWAY[turn % len(AWAY)]
        return replace(_held(camera, loose)[0], distance=expected.distance * away)

    def _expected(self, size, waited: float, guess: Camera | None) -> Camera:
        """Where the camera should be: moved since the last fix as the sensors say it did."""
        last = replace(self._last.camera, size=size, focal=self._focal * size[0])
        if guess and not self._sensed:
            return replace(guess, size=size, focal=last.focal, bend=0.0)
        if guess:
            was = self._sensed
            turn = _rotation(last) @ _rotation(was).T @ _rotation(guess)
            return replace(
                last,
                turn=tuple(cv2.Rodrigues(turn)[0].ravel()),
                x=last.x + guess.x - was.x,
                y=last.y + guess.y - was.y,
                distance=last.distance + guess.distance - was.distance,
            )
        x, y, away = self._speed * min(waited, 0.3)
        return replace(last, x=last.x + x, y=last.y + y, distance=last.distance + away)

    def _settled(self, even, camera: Camera, reach: float) -> tuple[Camera, _Match | None]:
        """The camera placed on the nearest kept frame, if the whole view then agrees.

        The view must fit worse everywhere else the camera could be, or it slipped by some courses.
        """
        view = self._map.nearest(camera)
        found, ok = _follow(view, even, camera)
        if ok.sum() < 40:
            return camera, None
        wall = view.camera.to_wall(view.points[ok])
        camera, fits, _ = _place(camera, found[ok], wall)
        self.match = match = self._map.where(even, camera, reach)
        good = fits > 0.6 and match.doubt < DOUBT and np.abs(match.off).max() <= CELL
        return camera, match if good else None

    def _view(self, even, camera: Camera, crosses, level, loose) -> _View:
        points = cv2.goodFeaturesToTrack(even, POINTS, 0.01, 40).reshape(-1, 2).astype(float)
        return _View(camera, even, np.resize(points, (POINTS, 2)), level, loose, crosses)
