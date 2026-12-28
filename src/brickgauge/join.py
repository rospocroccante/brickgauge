"""Finds where each of several overlapping photos of one wall was taken from.

The photos that show the printed sheet come first. The others follow through what they share with
them. Then all cameras are moved together until everything seen in two photos falls on one spot of
the wall. No wall is quite flat: where it stands out, two photos see it in different places, and
that tells by how much.
"""

import logging
import pathlib
from collections import defaultdict
from concurrent.futures import Executor
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from brickgauge import layout, photo
from brickgauge.camera import Camera, from_sheet, place
from brickgauge.sheet import ACROSS, CROSSES, find_crosses

STEP = 2.0  # millimetres of wall for each pixel of the views that are compared, or more from afar
SLANT = 1.5  # times its distance: a photo sees the wall further aside than this too slanted
MIDDLE = 1500.0  # millimetres around the middle of a photo in which its courses are levelled
LOST = 500.0  # millimetres by which the guesses of two photos may differ
ASTRAY = 200.0  # millimetres by which a first guess from neighbours may be off
SHARED = 0.12  # two photos are compared when they share this much of the smaller one
FEWEST = 40  # points two photos must agree on
GRID = 20  # places across a photo at which the relief is told
REACH = 15  # pixels around a point that are followed with it
AROUND = 11  # neighbours that a point is compared with
PLANES = 3  # the wall, the ground before it and what stands far behind it
APART = 3.0  # pixels by which the points of two photos may miss each other in the end

log = logging.getLogger(__name__)


class CannotJoin(Exception):
    """The photos do not make one wall."""


@dataclass(frozen=True)
class RealCamera(Camera):
    """A camera with a wide lens, for which only the wall counts that it sees not too slanted."""

    rim: float = 0.0  # what the lens bends back towards the corners of the photo

    def to_photo(self, points) -> np.ndarray:
        turn = cv2.Rodrigues(np.array(self.turn, float))[0]
        rays = (np.asarray(points, float) - [self.x, self.y]) @ turn[:, :2].T
        rays = rays + self.distance * turn[:, 2]
        flat = rays[..., :2] / rays[..., 2:]
        return flat * self._bent(flat) * self.focal + self._middle

    def to_wall(self, pixels) -> np.ndarray:
        turn = cv2.Rodrigues(np.array(self.turn, float))[0]
        flat = seen = (np.asarray(pixels, float) - self._middle) / self.focal
        for _ in range(12):
            last, flat = flat, seen / self._bent(flat)
            if np.abs(flat - last).max() < 1e-9:
                break
        rays = flat @ turn[:2] + turn[2]
        return self.distance * rays[..., :2] / rays[..., 2:] + [self.x, self.y]

    def _bent(self, flat: np.ndarray) -> np.ndarray:
        """How much further out the lens shows a thing. Far outside the photo nobody knows."""
        corner = (self._middle**2).sum() / self.focal**2
        far = np.minimum((flat**2).sum(-1, keepdims=True), 1.5 * corner)
        return 1 + self.bend * far + self.rim * far**2

    def bounds(self) -> tuple[float, float, float, float]:
        left, right, top, bottom = super().bounds()
        far = SLANT * self.distance
        return (
            max(left, self.x - far),
            min(right, self.x + far),
            max(top, self.y - far),
            min(bottom, self.y + far),
        )


@dataclass(frozen=True)
class Relief:
    """How far the wall stands out from a flat one, in millimetres, on a grid of places."""

    left: float
    top: float
    out: np.ndarray
    step: float = 300.0

    @classmethod
    def flat(cls, cameras: list[Camera]) -> "Relief":
        """Zero all over what the cameras see, with GRID places from side to side of a photo."""
        step = np.median([max(c.size) / c.scale for c in cameras]) / GRID
        boxes = np.array([c.bounds() for c in cameras])
        left, top = boxes[:, [0, 2]].min(axis=0)
        right, bottom = boxes[:, [1, 3]].max(axis=0)
        size = np.ceil(np.array([bottom - top, right - left]) / step).astype(int) + 1
        return cls(left, top, np.zeros(size), step)

    def shares(self, wall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The four grid places around each point and how much each counts."""
        rows, columns = self.out.shape
        x = np.clip((wall[..., 0] - self.left) / self.step, 0, columns - 1.001)
        y = np.clip((wall[..., 1] - self.top) / self.step, 0, rows - 1.001)
        i, j = np.floor(y).astype(int), np.floor(x).astype(int)
        u, v = x - j, y - i
        first = i * columns + j
        places = np.stack([first, first + 1, first + columns, first + columns + 1], axis=-1)
        return places, np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], axis=-1)

    def at(self, wall: np.ndarray) -> np.ndarray:
        places, shares = self.shares(wall)
        return (self.out.ravel()[places] * shares).sum(axis=-1)

    def real(self, camera: Camera, seen: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Where on the wall a thing is that a flat wall would show at `seen`."""
        out = self.at(seen) if out is None else out
        return seen - (seen - [camera.x, camera.y]) * out[..., None] / camera.distance

    def seen(self, camera: Camera, real: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """The other way round."""
        out = self.at(real) if out is None else out
        return real + (real - [camera.x, camera.y]) * out[..., None] / (
            camera.distance - out[..., None]
        )


@dataclass(frozen=True)
class Joined:
    """The photos that make the wall, with the camera of each. x runs along the courses, y down."""

    files: list[pathlib.Path]
    cameras: list[Camera]
    relief: Relief
    page: layout.Page


@dataclass(frozen=True)
class Tie:
    """Points seen in two photos, in pixels."""

    one: int
    other: int
    here: np.ndarray
    there: np.ndarray


@dataclass(frozen=True)
class Found:
    """What a photo shows by itself."""

    size: tuple[int, int]
    focal: float
    stated: bool  # the file says how long the lens is
    crosses: np.ndarray | None
    spots: np.ndarray  # places that look like no other, in pixels
    marks: np.ndarray  # what they look like


def join(
    files: list[pathlib.Path],
    pool: Executor,
    across: float = ACROSS,
    guesses: list[Camera] | None = None,
) -> Joined:
    """The camera of each photo, from the centre of the sheet.

    Photos are found by what they show. Guesses of their places, which the drone gives, rule out
    likenesses that cannot be. A photo that fits nowhere is left out, with a warning.
    """
    found = list(pool.map(_look_over, files))
    sheets = {i: f.crosses for i, f in enumerate(found) if f.crosses is not None}
    if not sheets:
        raise CannotJoin("The printed sheet is in none of the photos.")
    printed = CROSSES * across / ACROSS
    focal_error = 0.02 if all(f.stated for f in found) else 0.2
    alike = _likenesses(found, guesses, pool)
    cameras = _chain(found, sheets, alike, across)
    _check_rest(files, cameras, alike)

    def settled(cameras, ties, most, steps):
        cameras, relief = _agreed(cameras, ties, sheets, printed, focal_error, most, steps)
        _check_rest(files, cameras, alike)
        return cameras, relief

    cameras, _ = settled(cameras, _rough_ties(cameras, alike), 4 * APART, steps=False)
    # The sheet may hang askew: from here on the courses are level instead.
    some = list(cameras)[:: len(cameras) // 6 + 1]
    lean = np.radians(
        np.median(list(pool.map(_lean, [files[i] for i in some], [cameras[i] for i in some])))
    )
    cameras = {i: layout.turned(c, np.degrees(lean)) for i, c in cameras.items()}
    printed = printed @ [[np.cos(lean), -np.sin(lean)], [np.sin(lean), np.cos(lean)]]
    page = layout.Page.on(printed, across)
    cameras, relief = settled(cameras, _ties(files, cameras, page, pool), APART, steps=True)
    for i, file in enumerate(files):
        if i not in cameras:
            log.warning("%s was left out: it does not fit the other photos.", file.name)
    order = sorted(cameras)
    return Joined([files[i] for i in order], [cameras[i] for i in order], relief, page)


def _check_rest(files: list[pathlib.Path], cameras: dict[int, Camera], pairs) -> None:
    """One photo that fits nowhere is no part of the wall. Some that fit each other are a gap."""
    lost = [i for i in range(len(files)) if i not in cameras]
    together = {i for pair in pairs for i in pair if set(pair) <= set(lost)}
    if together or 2 * len(lost) > len(files):
        names = ", ".join(files[i].name for i in sorted(together or lost))
        raise CannotJoin(
            f"The photos do not hang together. No overlap with the others was found for {names}."
        )


def _look_over(file: pathlib.Path) -> Found:
    picture, focal, stated = photo.load(file)
    crosses = find_crosses(photo.to_linear(picture))
    size = picture.shape[1::-1]
    shrink = min(1.0, 2000 / max(size))
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    grey = cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    grey = _evened(grey, np.ones(grey.shape, bool), 30)  # or else grass and trees get all the marks
    spots, marks = cv2.SIFT_create(6000, contrastThreshold=0.01).detectAndCompute(grey, None)
    at = np.array([s.pt for s in spots]).reshape(-1, 2)
    marks = np.zeros((0, 128), np.float32) if marks is None else marks
    return Found(size, focal, stated, crosses, (at + 0.5) / shrink - 0.5, marks)


def _likenesses(found: list[Found], guesses: list[Camera] | None, pool: Executor) -> dict:
    """For each two photos the planes they may share, the widest first."""
    pairs = [(i, j) for i in range(len(found)) for j in range(i + 1, len(found))]
    if guesses:
        pairs = _pairs(dict(enumerate(guesses)), LOST)
    cameras = [guesses and (guesses[i], guesses[j]) for i, j in pairs]
    planes = pool.map(_alike, [found[i] for i, _ in pairs], [found[j] for _, j in pairs], cameras)
    return {pair: some for pair, some in zip(pairs, planes, strict=True) if some}


def _alike(one: Found, other: Found, guesses: tuple[Camera, Camera] | None) -> list:
    """Places that look the same in two photos, for each plane that they fit."""
    if min(len(one.marks), len(other.marks)) < FEWEST:
        return []
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(one.marks, other.marks, k=2)
    good = [a for a, b in matches if a.distance < 0.8 * b.distance]
    here = one.spots[[m.queryIdx for m in good]]
    there = other.spots[[m.trainIdx for m in good]]
    if guesses:
        off = guesses[0].to_wall(here) - guesses[1].to_wall(there)
        near = np.linalg.norm(off, axis=1) < LOST
        here, there = here[near], there[near]
    planes = []
    while len(here) >= FEWEST and len(planes) < PLANES:
        _, fits = cv2.findHomography(here, there, cv2.USAC_MAGSAC, 4.0, maxIters=5000)
        if fits is None or fits.sum() < FEWEST:
            break
        fits = fits.ravel().astype(bool)
        some = np.flatnonzero(fits)
        some = some[:: len(some) // 300 + 1]
        planes.append((here[some], there[some]))
        here, there = here[~fits], there[~fits]
    return sorted(planes, key=lambda p: -_breadth(p[0], one.size))


def _breadth(points: np.ndarray, size: tuple[int, int]) -> int:
    """How many of the 192 squares of a photo have points. Trees may have many in a corner."""
    return len(np.unique(points // (max(size) / 16), axis=0))


def _chain(found: list[Found], sheets: dict, alike: dict, across: float) -> dict[int, Camera]:
    """First guess: from the photos with the sheet to those that share the most with them."""
    focal = float(np.median([f.focal / max(f.size) for f in found]))
    cameras = {
        i: from_sheet(crosses, found[i].size, focal * max(found[i].size), across)
        for i, crosses in sheets.items()
    }
    links = defaultdict(dict)  # for each photo, the planes it shares with each other photo
    for (i, j), planes in alike.items():
        links[j][i] = [(here, there, _breadth(here, found[i].size)) for here, there in planes]
        links[i][j] = [(there, here, _breadth(there, found[j].size)) for here, there in planes]
    unclear = set()  # photos that the cameras known so far do not place
    while True:
        shared = {
            j: sum(planes[0][2] for i, planes in to.items() if i in cameras)
            for j, to in links.items()
            if j not in cameras and j not in unclear
        }
        if not any(shared.values()):
            return cameras
        j = max(shared, key=shared.get)
        near = [(cameras[i], planes) for i, planes in links[j].items() if i in cameras]
        camera = _placed(near, found[j].size, focal * max(found[j].size))
        if camera:
            cameras[j] = camera
            unclear.clear()
        else:
            unclear.add(j)


def _placed(near: list, size: tuple[int, int], focal: float) -> Camera | None:
    """The camera that the most of its neighbours agree on.

    What stands far behind the wall looks alike too, but puts the camera elsewhere each time.
    """

    def agreement(camera):
        return sum(
            max(
                (breadth for *plane, breadth in planes if _apart(plane, one, camera) < ASTRAY),
                default=0,
            )
            for one, planes in near
        )

    tries = []
    for one, planes in near:
        for here, there, _ in planes:
            try:
                tries.append(place(one.to_wall(here), there, size, focal))
            except cv2.error:  # no camera sees these points so
                continue
    best = max(tries, key=agreement, default=None)
    return best if best and agreement(best) else None


def _apart(plane, one: Camera, other: Camera) -> float:
    """By how many millimetres two photos disagree about where on the wall these points are."""
    off = one.to_wall(plane[0]) - other.to_wall(plane[1])
    return float(np.median(np.linalg.norm(off, axis=1)))


def _rough_ties(cameras: dict[int, Camera], alike: dict) -> list[Tie]:
    """Of the planes that two photos share, the one that is the wall."""
    ties = []
    for (i, j), planes in alike.items():
        if i in cameras and j in cameras:
            off = [_apart(p, cameras[i], cameras[j]) for p in planes]
            if min(off) < ASTRAY:
                ties.append(Tie(i, j, *planes[int(np.argmin(off))]))
    return ties


def _ties(files, cameras: dict[int, Camera], page: layout.Page, pool: Executor) -> list[Tie]:
    """Everything that two photos share, finely."""
    pairs = _pairs(cameras)
    used = sorted({i for pair in pairs for i in pair})
    step = max(STEP, 1 / np.median([c.scale for c in cameras.values()]))
    views = pool.map(
        _flat, [files[i] for i in used], [cameras[i] for i in used], [step] * len(used)
    )
    views = dict(zip(used, views, strict=True))
    two_views = [[views[i], views[j]] for i, j in pairs]
    two_cameras = [[cameras[i], cameras[j]] for i, j in pairs]
    return [t for t in pool.map(_tie, pairs, two_views, two_cameras, [page] * len(pairs)) if t]


def _agreed(cameras, ties, sheets, printed, focal_error, most, steps) -> tuple[dict, Relief]:
    """Settles the photos that hang together with the sheet, without ties that contradict others.

    Bricks repeat, so two photos may fit each other one course off.
    """
    while True:
        # Another sheet elsewhere starts a wall of its own: the one with most photos is meant.
        here = max((_hanging_together(ties, i) for i in sheets if i in cameras), key=len)
        cameras = {i: c for i, c in cameras.items() if i in here}
        ties = [t for t in ties if t.one in here]
        shown = {i: sheets[i] for i in cameras if i in sheets}
        settled, relief = settle(cameras, ties, shown, printed, focal_error, steps)
        off = [_off(t, settled, relief) for t in ties]
        if max(off, default=0.0) < most:
            return settled, relief
        ties.pop(int(np.argmax(off)))


def _hanging_together(ties: list[Tie], start: int) -> set[int]:
    here = {start}
    for _ in ties:
        for t in ties:
            if t.one in here or t.other in here:
                here |= {t.one, t.other}
    return here


def _off(tie: Tie, cameras: dict[int, Camera], relief: Relief) -> float:
    """By how many pixels the two photos miss each other, for a photo 4000 pixels wide."""
    one, other = cameras[tie.one], cameras[tie.other]
    out = relief.at(one.to_wall(tie.here))
    off = _carried(tie.here, one, other, relief, out) - tie.there
    return float(np.median(np.linalg.norm(off, axis=1))) * 4000 / max(other.size)


@dataclass(frozen=True)
class View:
    """The wall straight on, `step` millimetres a pixel, with even light. 0 where unseen."""

    left: float
    top: float
    step: float
    grey: np.ndarray


def _flat(file: pathlib.Path, camera: Camera, step: float) -> View:
    picture, _, _ = photo.load(file)
    shrink = min(1.0, 1.3 / step / camera.scale)
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey = cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    small = replace(camera, size=grey.shape[1::-1], focal=camera.focal * shrink)
    left, right, top, bottom = small.bounds()
    x, y = np.arange(left, right, step), np.arange(top, bottom, step)
    strips = np.array_split(y, len(y) // 400 + 1)  # to save memory
    seen = np.concatenate([small.look(grey, x[None], strip[:, None]) for strip in strips])
    return View(left, top, step, _evened(seen, np.isfinite(seen), 60 / step))


def _evened(grey: np.ndarray, here: np.ndarray, width: float) -> np.ndarray:
    """The same light and contrast everywhere, over some `width` in pixels. 0 where not `here`."""

    def around(values):
        return cv2.GaussianBlur(values, (0, 0), width) / share

    share = 1.0
    share = np.maximum(around(here.astype(np.float32)), 1e-3)
    grey = np.where(here, grey, 0).astype(np.float32)
    grey -= around(grey)
    grey /= np.sqrt(around(np.where(here, grey, 0) ** 2)) + 1
    return np.where(here, np.clip(128 + 40 * grey, 1, 255), 0).astype(np.uint8)


def _pairs(cameras: dict[int, Camera], lost: float = 0.0) -> list[tuple[int, int]]:
    """Photos that show a good part of the same wall, or may do if they are `lost` by so much."""
    boxes = {i: c.bounds() for i, c in cameras.items()}
    pairs = []
    for i in boxes:
        for j in boxes:
            if j <= i:
                continue
            (l0, r0, t0, b0), (l1, r1, t1, b1) = boxes[i], boxes[j]
            wide = min(r0, r1) - max(l0, l1) + lost
            high = min(b0, b1) - max(t0, t1) + lost
            smaller = min((r0 - l0) * (b0 - t0), (r1 - l1) * (b1 - t1))
            if wide > 0 and high > 0 and wide * high > SHARED * smaller:
                pairs.append((i, j))
    return pairs


def _tie(pair, views: list[View], cameras: list[Camera], page: layout.Page) -> Tie | None:
    """Points of the wall seen in both photos, to a small part of a pixel.

    The sheet is not the wall: two walls may carry the same one.
    """
    a, b = views
    apart = np.round(np.array([b.left - a.left, b.top - a.top]) / a.step).astype(int)
    low = np.maximum(0, apart)
    high = np.minimum(a.grey.shape[::-1], apart + b.grey.shape[::-1])
    if (high - low < 60).any():
        return None
    here = a.grey[low[1] : high[1], low[0] : high[0]]
    there = b.grey[low[1] - apart[1] : high[1] - apart[1], low[0] - apart[0] : high[0] - apart[0]]
    both = cv2.erode(((here > 0) & (there > 0)).astype(np.uint8), np.ones((25, 25)))
    points = cv2.goodFeaturesToTrack(here, 1500, 0.01, 12, mask=both)
    if points is None or len(points) < FEWEST:
        return None
    window = {"winSize": (2 * REACH + 1, 2 * REACH + 1), "maxLevel": 3}
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(here, there, points, None, **window)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(there, here, moved, None, **window)
    points, moved, back = points[:, 0], moved[:, 0], back[:, 0]
    good = (ok & ok_back).ravel().astype(bool) & (np.linalg.norm(back - points, axis=1) < 0.4)
    good &= ~page.hides((points + low) * a.step + [a.left, a.top], REACH * a.step)
    points, moved = points[good], moved[good]
    keep = np.flatnonzero(_with_others(points, moved - points))
    if len(keep) < FEWEST:
        return None
    keep = keep[:: len(keep) // 300 + 1]
    return Tie(
        *pair,
        cameras[0].to_photo((points[keep] + low) * a.step + [a.left, a.top]),
        cameras[1].to_photo((moved[keep] + low - apart) * b.step + [b.left, b.top]),
    )


def _with_others(points: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Which points moved like most of those around them. A deep panel moves apart, but as one."""
    if len(points) <= AROUND:
        return np.zeros(len(points), bool)
    _, near = cKDTree(points).query(points, AROUND + 1)
    usual = np.median(moves[near[:, 1:]], axis=1)
    return np.linalg.norm(moves - usual, axis=1) < 2.0


ROUNDS = 28
EASY = 10.0  # times more that a wall may be uneven at first; 1 in the last STRICT rounds
STRICT = 12
UNEVEN = 0.02  # how much a wall leans where it does not step
ROUGH = 3.0  # millimetres by which single bricks stand out from the wall around them
ALONE = 20  # points of a pair of photos that go wrong each in its own way
RAISE = 0.01
NUDGE = np.array([1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6])


def _moved(camera: Camera, change: np.ndarray) -> Camera:
    """Turned, shifted, further away, with a longer lens that bends more."""
    return replace(
        camera,
        turn=tuple(np.add(camera.turn, change[:3])),
        x=camera.x + change[3],
        y=camera.y + change[4],
        distance=camera.distance * np.exp(change[5]),
        focal=camera.focal * np.exp(change[6]),
        bend=camera.bend + change[7],
        rim=camera.rim + change[8],
    )


class _Equations:
    """Least squares for six numbers of each camera, three of their lens and the relief."""

    def __init__(self, cameras: list[int], relief: Relief):
        self.start = {i: 6 * n for n, i in enumerate(cameras)}
        self.lens = [6 * len(cameras) + k for k in range(3)]
        self.relief = 6 * len(cameras) + 3  # where its numbers start
        self.size = self.relief + relief.out.size
        self.rows = []

    def of(self, camera: int) -> list[int]:
        return [self.start[camera] + k for k in range(6)]

    def add(self, off: np.ndarray, slopes: np.ndarray, numbers: np.ndarray, weight) -> None:
        """How far things are `off`, what each of some numbers does to that, and its weight."""
        many = np.full(off.size, slopes.shape[-1])
        weight = np.broadcast_to(weight, off.shape)
        self.rows.append([v.ravel() for v in (off, weight, many, slopes, numbers)])

    def add_seen(self, off, slopes, raised, numbers, relief, wall, weight) -> None:
        """Points of the wall in a photo: some numbers move them, and so does the relief there."""
        places, shares = relief.shares(wall)
        slopes = np.concatenate([slopes, raised * shares[:, None]], axis=-1)
        numbers = np.concatenate([np.tile(numbers, (len(wall), 1)), places + self.relief], axis=1)
        self.add(off, slopes, np.repeat(numbers, 2, axis=0), weight)

    def hold(self, value: float, place: int, error: float) -> None:
        """Keeps one number near zero."""
        self.add(np.array([value]), np.ones((1, 1)), np.array([place]), 1 / error**2)

    def level(self, relief: Relief, easy: float, steps: bool) -> None:
        """A wall is as deep as next to it, or it steps, and a high step is no worse than a low.

        An edge runs on: where the places beside do not step along, a step is a mistake.
        """
        number = self.relief + np.arange(relief.out.size).reshape(relief.out.shape)
        small = (UNEVEN * relief.step * easy) ** 2
        for out, places in ((relief.out, number), (relief.out.T, number.T)):
            step = np.diff(out, axis=0)
            edge = steps * median_filter(np.abs(step), (1, 3), mode="mirror")
            pairs = np.stack([places[:-1], places[1:]], axis=-1).reshape(-1, 2)
            slopes = np.tile([-1.0, 1.0], (len(pairs), 1))
            self.add(step.ravel(), slopes, pairs, (small / (small + edge**2) ** 2).ravel())

    def solve(self) -> np.ndarray:
        off, weight, many, slopes, numbers = map(np.concatenate, zip(*self.rows, strict=True))
        ends, shape = np.r_[0, np.cumsum(many)], (len(off), self.size)
        rows = csr_matrix((slopes, numbers, ends), shape)
        weighed = csr_matrix((slopes * weight.repeat(many), numbers, ends), shape)
        held = 1e-6 * identity(self.size)  # for places that nothing tells about
        square = (weighed.T @ rows + held).tocsc()
        return spsolve(square, -(weighed.T @ off), permc_spec="MMD_AT_PLUS_A")


def _carried(pixels, one: Camera, other: Camera, relief: Relief, out: np.ndarray) -> np.ndarray:
    """Where the second camera sees what the first one sees at `pixels`."""
    real = relief.real(one, one.to_wall(pixels), out)
    return other.to_photo(relief.seen(other, real, out))


def _weight(off: np.ndarray) -> np.ndarray:
    """Beyond half a pixel a point pulls no harder, so wrong points do little."""
    return 1 / 0.5 / np.maximum(np.abs(off), 0.5)


def settle(
    cameras: dict[int, Camera],
    ties: list[Tie],
    sheets: dict[int, np.ndarray],
    printed: np.ndarray,
    focal_error: float,
    steps: bool = True,
) -> tuple[dict[int, RealCamera], Relief]:
    """Moves all cameras together until what two photos share falls on one spot of the wall.

    A wall may step, at a panel or a pilaster. But what steps can also swallow a mistake, so
    without good guesses of the cameras it had better not.
    """
    cameras = {i: RealCamera(**vars(c)) for i, c in cameras.items()}
    first = next(iter(cameras))
    focal = cameras[first].focal
    relief = Relief.flat(list(cameras.values()))
    for k in range(ROUNDS):
        easy = max(1.0, EASY ** (1 - k / (ROUNDS - STRICT))) if steps else 1.0
        sums = _Equations(list(cameras), relief)
        sums.hold(np.log(cameras[first].focal / focal), sums.lens[0], focal_error)
        sums.hold(cameras[first].bend, sums.lens[1], 0.05)
        sums.hold(cameras[first].rim, sums.lens[2], 0.05)
        sums.level(relief, easy, steps)
        near = {
            i: [_moved(c, NUDGE * (np.arange(9) == k)) for k in range(9)]
            for i, c in cameras.items()
        }
        for tie in ties:
            _add_tie(sums, tie, cameras, near, relief, easy)
        for i, crosses in sheets.items():
            _add_sheet(sums, i, crosses, cameras[i], near[i], relief, printed)
        change = sums.solve()
        lens = change[sums.lens]
        cameras = {i: _moved(c, np.r_[change[sums.of(i)], lens]) for i, c in cameras.items()}
        out = relief.out + change[sums.relief :].reshape(relief.out.shape)
        relief = replace(relief, out=out)
        moved = np.abs(change[: sums.relief]) / np.r_[np.tile(NUDGE[:6], len(cameras)), NUDGE[6:]]
        if easy == 1.0 and moved.max() < 50:  # a twentieth of a millimetre
            break
    return cameras, relief


def _add_tie(sums: _Equations, tie: Tie, cameras, near, relief: Relief, easy: float) -> None:
    """What stands out is seen aside, but only along one line.

    Off along that line by a little is a rough brick, by a lot another surface: that lets go. A
    pair that is off as a whole, perhaps by a course, counts less than those that agree.
    """
    i, j = tie.one, tie.other
    wall = cameras[i].to_wall(tie.here)
    out = relief.at(wall)

    def carried(one: Camera, other: Camera, out=out) -> np.ndarray:
        return _carried(tie.here, one, other, relief, out)

    seen = carried(cameras[i], cameras[j])
    moved = [carried(near[i][k], cameras[j]) for k in range(6)]
    moved += [carried(cameras[i], near[j][k]) for k in range(6)]
    moved += [carried(near[i][k], near[j][k]) for k in (6, 7, 8)]
    slopes = np.stack([m - seen for m in moved], axis=-1) / [*NUDGE[:6], *NUDGE]
    raised = (carried(cameras[i], cameras[j], out + RAISE) - seen) / RAISE
    aside = np.linalg.norm(raised, axis=1) + 1e-9
    along = raised / aside[:, None]
    turn = np.stack([along, along[:, ::-1] * [-1, 1]], axis=1)
    off = (turn @ (seen - tie.there)[..., None])[..., 0]
    rough = 0.25 + (aside * ROUGH) ** 2 + (off[:, 0] / 2 / easy) ** 2
    whole = max(1.0, len(out) / ALONE) * max(1.0, np.median(np.linalg.norm(off, axis=1)))
    weight = np.stack([1 / rough, _weight(off[:, 1])], axis=1) / whole
    numbers = [*sums.of(i), *sums.of(j), *sums.lens]
    sums.add_seen(off, turn @ slopes, turn @ raised[..., None], numbers, relief, wall, weight)


def _add_sheet(sums: _Equations, i: int, crosses, camera, near, relief: Relief, printed) -> None:
    """The sheet lies on the face of the wall, and its crosses are where the photo shows them."""
    out = relief.at(printed)

    def shown(camera: Camera, out=out) -> np.ndarray:
        return camera.to_photo(relief.seen(camera, printed, out))

    seen = shown(camera)
    slopes = np.stack([shown(c) - seen for c in near], axis=-1) / NUDGE
    raised = (shown(camera, out + RAISE) - seen) / RAISE
    off = seen - crosses
    weight = _weight(np.linalg.norm(off, axis=1))[:, None]
    numbers = [*sums.of(i), *sums.lens]
    sums.add_seen(off, slopes, raised[..., None], numbers, relief, printed, weight)
    places, shares = relief.shares(printed)
    sums.add(out, shares, places + sums.relief, 1.0)


def _lean(file: pathlib.Path, camera: Camera) -> float:
    """Angle of the courses around the middle of one photo, degrees."""
    light = photo.to_linear(photo.load(file)[0])
    size = np.array(camera.size)
    middle = (size - 1) / 2
    here = camera.to_wall(middle)
    ends = camera.to_photo(here + MIDDLE * np.array([[-1, 0], [1, 0], [0, -1], [0, 1]]))
    far = np.abs(ends - middle).max(axis=1).reshape(2, 2).mean(axis=1)
    off = np.maximum(0, middle - far).astype(int)
    light = light[off[1] : size[1] - off[1], off[0] : size[0] - off[0]]
    camera = replace(camera, size=light.shape[1::-1])
    rough = layout.tilt(layout.straighten(camera, light, None), here)
    beds, _ = layout.find_beds(layout.straighten(layout.turned(camera, rough), light, None))
    if not beds:
        return rough
    slopes = [np.polyfit(b[:, 0], b[:, 1], 1)[0] for b in beds]
    return rough + float(np.degrees(np.arctan(np.median(slopes))))
