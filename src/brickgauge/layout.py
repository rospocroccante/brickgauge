"""Finds roughly where the joints are: first the courses, then the bricks along each course.

Everything here works on a straight-on picture of the wall, one pixel per millimetre. The exact
edges are measured later, on the photo itself.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from brickgauge import photo
from brickgauge.camera import Camera
from brickgauge.sheet import ACROSS, CENTRE, PAGE
from brickgauge.wall import THICKEST

STRIP, HOP = 120, 60  # width and spacing of the strips in which courses are found
GRID = 8  # millimetres
CLASSES = 32, 40, 40  # of lightness, green to red and blue to yellow
UNSEEN = 32 * 40 * 40
ROWS = 24  # heights at which a course is searched for vertical joints
EDGE = 6  # millimetres from the middle of a horizontal joint to the bricks
WIDTHS = np.array([5, 9, 13, 17, 21])  # millimetres a vertical joint may be wide
WIDEST = 22  # millimetres from the middle of a joint to its side, at most
SHORTEST, LONGEST = 40, 600  # millimetres from one vertical joint to the next
SURE = 0.9  # how probable a brick has to be
SQUARE = 600  # millimetres of wall, to tell which way the courses run


@dataclass(frozen=True)
class Page:
    """The part of the wall hidden by the printed sheet."""

    centre: np.ndarray
    across: np.ndarray  # one millimetre to the right on the sheet
    grow: float

    @classmethod
    def seen_by(cls, camera: Camera, crosses: np.ndarray, across: float) -> "Page":
        return cls.on(camera.to_wall(crosses), across)

    @classmethod
    def on(cls, wall: np.ndarray, across: float) -> "Page":
        """From the places of its four crosses on the wall."""
        right = wall[1] - wall[0] + wall[2] - wall[3]
        return cls(wall.mean(axis=0), right / np.linalg.norm(right), across / ACROSS)

    def hides(self, points: np.ndarray, margin: float = 6.0) -> np.ndarray:
        away = points - self.centre
        u = away @ self.across / self.grow + CENTRE[0]
        v = away @ [-self.across[1], self.across[0]] / self.grow + CENTRE[1]
        return (u > -margin) & (u < PAGE[0] + margin) & (v > -margin) & (v < PAGE[1] + margin)


@dataclass(frozen=True)
class Plan:
    """The wall seen straight on, one pixel per millimetre."""

    colour: np.ndarray  # Lab
    seen: np.ndarray  # False outside the photo and under the sheet
    x: np.ndarray
    y: np.ndarray


def straighten(camera: Camera, light: np.ndarray, page: Page | None) -> Plan:
    left, right, top, bottom = camera.bounds()
    x, y = np.arange(np.ceil(left), right), np.arange(np.ceil(top), bottom)
    shrink = min(1.0, 1.3 / camera.scale)
    if shrink < 1:
        light = cv2.resize(light, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        camera = replace(camera, size=light.shape[1::-1], focal=camera.focal * shrink)
    straight = cv2.remap(
        light,
        _places(camera, x, y),
        None,
        cv2.INTER_CUBIC,
        None,
        cv2.BORDER_CONSTANT,
        (np.nan,) * 3,
    )
    seen = np.isfinite(straight).all(axis=2)
    if page:
        seen &= ~page.hides(np.stack(np.meshgrid(x, y), -1))
    colour = photo.encode(np.where(seen[..., None], straight, 0)).astype(np.float32)
    return Plan(cv2.cvtColor(colour, cv2.COLOR_RGB2LAB), seen, x, y)


def _places(camera: Camera, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Where each millimetre of the wall is in the photo, from one place in every GRID."""
    across, down = (
        v[0] + GRID * np.arange(-1, len(v) // GRID + 2) + (GRID - 1) / 2 for v in (x, y)
    )
    coarse = camera.to_photo(np.stack(np.meshgrid(across, down), -1)).astype(np.float32)
    fine = cv2.resize(coarse, None, fx=GRID, fy=GRID, interpolation=cv2.INTER_LINEAR)
    return fine[GRID : GRID + len(y), GRID : GRID + len(x)]


def _strips(plan: Plan, width: int, hop: int):
    """Mean colour down the wall in upright strips: height x strips x 3."""
    seen = plan.seen.astype(np.float32)
    share = cv2.blur(seen, (width, 1), borderType=cv2.BORDER_CONSTANT)
    mean = cv2.blur(plan.colour * seen[..., None], (width, 1), borderType=cv2.BORDER_CONSTANT)
    at = np.arange(width // 2, max(len(plan.x) - width // 2, width // 2 + 1), hop)
    share, mean = share[:, at], mean[:, at] / np.maximum(share[:, at, None], 1e-3)
    known = share > 0.7
    usual = np.array(
        [
            np.median(mean[known[:, i], i], 0) if known[:, i].any() else [0, 0, 0]
            for i in range(len(at))
        ]
    )
    return np.where(known[..., None], mean, usual[None]).astype(np.float32), known, plan.x[at]


def _thin_lines(profile: np.ndarray) -> np.ndarray:
    """Response to level lines thinner than a brick, lighter or darker than both neighbours."""
    smooth = gaussian_filter1d(profile, 1.5, axis=0).astype(np.float32)
    kernel = np.ones((THICKEST, 1), np.uint8)
    light = smooth - cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel)
    dark = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel) - smooth
    return np.maximum(light, dark).sum(axis=2)


def tilt(plan: Plan, around: tuple[float, float]) -> float:
    """Angle of the courses in degrees: the one that makes the level lines sharpest."""
    profile, known, x = _strips(plan, 40, 40)
    near = np.abs(x - around[0]) < 500
    rows = np.abs(plan.y - around[1]) < 500
    profile, known, x = profile[rows][:, near], known[rows][:, near], x[near] - around[0]

    def sharpness(angle):
        shift = np.round(np.tan(np.radians(angle)) * x).astype(int)
        rolled = [
            np.roll(profile[:, i], -s, 0) * np.roll(known[:, i], -s)[:, None]
            for i, s in enumerate(shift)
        ]
        count = np.sum([np.roll(known[:, i], -s) for i, s in enumerate(shift)], 0)
        mean = np.sum(rolled, 0) / np.maximum(count, 1)[:, None]
        return (_thin_lines(mean[:, None])[count > len(x) * 0.4] ** 2).mean()

    angles = np.arange(-10, 10.1, 0.25)
    return float(angles[np.argmax([sharpness(a) for a in angles])])


def sideways(plan: Plan) -> bool:
    """Whether the courses run up the wall, as they do when the sheet lies on its side.

    Every square of wall has a say, for a window or a cornice has lines of its own.
    """
    says = []
    high, wide = (min(SQUARE, size) for size in plan.seen.shape)
    for top in range(0, plan.seen.shape[0] - high + 1, SQUARE // 2):
        for left in range(0, plan.seen.shape[1] - wide + 1, SQUARE // 2):
            part = np.s_[top : top + high, left : left + wide]
            seen = plan.seen[part][..., None].astype(np.float32)
            if seen.mean() < 0.7:
                continue
            strength = []
            for axis in (0, 1):  # upright lines, then level ones
                mean = (plan.colour[part] * seen).sum(axis) / np.maximum(seen.sum(axis), 1)
                strength.append((_thin_lines(mean[:, None]) ** 2).mean())
            says.append(strength[0] > 2 * strength[1])
    return len(says) > 0 and np.mean(says) > 0.5


def turned(camera: Camera, angle: float) -> Camera:
    """The same camera, with the axes of the wall turned by `angle` degrees."""
    spin = cv2.Rodrigues(np.array([0, 0, np.radians(angle)]))[0]
    turn = cv2.Rodrigues(cv2.Rodrigues(np.array(camera.turn, float))[0] @ spin)[0].ravel()
    x, y = spin[:2, :2].T @ [camera.x, camera.y]
    return replace(camera, turn=tuple(turn), x=x, y=y)


def rhythm(lines: np.ndarray, low: int = 40, high: int = 130) -> int:
    """Step at which the level lines repeat, or 0 if they do not."""
    lines = lines - lines.mean(axis=0)
    size = 2 * len(lines)
    power = (np.abs(np.fft.rfft(lines, size, axis=0)) ** 2).sum(axis=1)
    match = np.fft.irfft(power, size)[: high + 2]
    match = match * len(lines) / (len(lines) - np.arange(high + 2))
    peaks, _ = find_peaks(match)
    peaks = peaks[(peaks >= low) & (peaks <= high) & (match[peaks] > 0)]
    if not len(peaks):
        return 0
    return int(peaks[match[peaks] > 0.8 * match[peaks].max()][0])


def find_beds(plan: Plan) -> tuple[list[np.ndarray], float]:
    """Points along each horizontal joint, top to bottom, and the step between courses."""
    profile, known, strip_x = _strips(plan, STRIP, HOP)
    lines = _thin_lines(profile)
    lines[~(cv2.erode(known.astype(np.uint8), np.ones((9, 1))) > 0)] = 0
    pitch = rhythm(lines)
    if not pitch:
        return [], 0.0
    heights = [find_peaks(lines[:, i], distance=0.7 * pitch)[0] for i in range(lines.shape[1])]
    usual = np.median(np.concatenate([lines[h, i] for i, h in enumerate(heights)]))
    tracks: list[list[tuple[float, float]]] = []
    for i, rows in enumerate(heights):
        rows = plan.y[rows[lines[rows, i] > 0.35 * usual]]
        free = np.ones(len(rows), bool)
        for track in tracks:
            points = np.array(track[-5:])
            gap = strip_x[i] - points[-1, 0]
            if gap > 7 * HOP or not free.any():
                continue
            slope = np.polyfit(points[:, 0], points[:, 1], 1)[0] if len(points) > 3 else 0.0
            off = np.abs(rows - points[-1, 1] - slope * gap) + ~free * 1e9
            if off.min() < 0.25 * pitch:
                track.append((strip_x[i], rows[off.argmin()]))
                free[off.argmin()] = False
        tracks += [[(strip_x[i], y)] for y in rows[free]]
    beds = [np.array(t) for t in tracks if len(t) >= 4]
    return sorted(beds, key=lambda b: b[:, 1].mean()), float(pitch)


def height_at(bed: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Height of a joint along the wall, a little beyond its last points; NaN further out."""
    x = np.asarray(x, float)
    line = np.polyfit(bed[:, 0], bed[:, 1], 1)
    left, right = bed[0, 0], bed[-1, 0]
    rest = np.interp(x, bed[:, 0], bed[:, 1] - np.polyval(line, bed[:, 0]))
    inside = (x > left - STRIP / 2) & (x < right + STRIP / 2)
    return np.where(inside, np.polyval(line, x) + rest, np.nan)


@dataclass(frozen=True)
class Course:
    """A piece of a course that is seen without a gap."""

    upper: int  # index of the horizontal joint above
    lower: int
    perpends: np.ndarray  # x of the vertical joints
    sides: np.ndarray  # n x 2: x of the two sides of each, as far as the colours tell
    sure: np.ndarray  # for each one but the last: is there surely one whole brick before the next?
    bricks: float  # how many whole bricks there probably are


@dataclass(frozen=True)
class Places:
    """Where in a piece of a course there may be a vertical joint."""

    upper: int
    lower: int
    x: np.ndarray
    sides: np.ndarray  # n x 2
    like: np.ndarray  # how many times likelier such a sight is at a joint than in a brick
    start: float  # the piece that is seen
    end: float


def find_courses(plan: Plan, beds: list[np.ndarray], pitch: float) -> list[Course]:
    """The vertical joints of each course.

    On an old wall a root or a stain can look more like a joint than a real joint does. But all
    bricks of a wall have one of a few lengths. So each course is read as a whole, as the row of
    bricks that explains it best, and the lengths are learned from all courses together.
    """
    lines = np.array([height_at(bed, plan.x) for bed in beds])
    colours = _colours(plan)
    strips = {}
    for k in range(len(beds) - 1):
        for below in range(k + 1, len(beds)):  # a joint can be found in two pieces
            whole = np.abs(lines[below] - lines[k] - pitch) < 0.25 * pitch
            if whole.sum() >= 150:
                strips[k, below] = _strip(plan, colours, lines[k], lines[below], whole)

    known = _level_shares(plan, colours, lines, pitch)
    courses = _read_courses(plan, strips, _odds(*known))
    upright = _upright_shares(plan, strips, courses)
    if upright is None:
        return courses
    return _read_courses(
        plan, strips, _odds(*(np.mean(both, axis=0) for both in zip(known, upright, strict=True)))
    )


def _colours(plan: Plan) -> np.ndarray:
    """The class of colour of each pixel. The class after the last one means not seen."""
    lab = np.clip(plan.colour, [0, -60, -60], [100, 60, 60])
    bins = ((lab - [0, -60, -60]) / [100, 120, 120] * [31.99, 39.99, 39.99]).astype(int)
    return np.where(plan.seen, np.ravel_multi_index(np.moveaxis(bins, 2, 0), CLASSES), UNSEEN)


def _strip(
    plan: Plan, colours: np.ndarray, upper: np.ndarray, lower: np.ndarray, whole: np.ndarray
) -> np.ndarray:
    """The colours at some heights of a course between its horizontal joints, as if it ran level."""
    share = (np.arange(ROWS)[:, None] + 0.5) / ROWS
    height = upper + EDGE + (lower - upper - 2 * EDGE) * share - plan.y[0]
    inside = whole & (height >= 0) & (height <= len(plan.y) - 1)
    row = np.where(inside, height, 0).round().astype(int)
    return np.where(inside, colours[row, np.arange(len(plan.x))], UNSEEN)


def _shares(colours: np.ndarray) -> np.ndarray:
    """How common each class of colour is among some pixels, those not seen left out."""
    share = np.bincount(colours, minlength=UNSEEN + 1)[:UNSEEN].reshape(CLASSES).astype(float)
    return gaussian_filter(share, 1.0) / max(share.sum(), 1)


def _level_shares(plan: Plan, colours: np.ndarray, lines: np.ndarray, pitch: float) -> tuple:
    """The colours of mortar and of brick, from the horizontal joints and the middle of the courses.

    The middle of the courses is mostly brick, with a little mortar.
    """
    y = plan.y[:, None]
    mortar, brick = np.zeros(plan.seen.shape, bool), np.zeros(plan.seen.shape, bool)
    for upper, lower in zip(lines, lines[1:], strict=False):
        course = np.abs(lower - upper - pitch) < 0.25 * pitch
        mortar |= course & (np.abs(y - upper) < 2.5)
        brick |= course & (np.abs(y - (upper + lower) / 2) < 0.2 * pitch)
    of_mortar = _shares(colours[mortar])
    return of_mortar, np.maximum(_shares(colours[brick]) - 0.05 * of_mortar, 0)


def _upright_shares(plan: Plan, strips: dict, courses: list[Course]) -> tuple | None:
    """The colours of mortar and of brick, from the sure bricks and the joints beside them."""
    mortar, brick = [], []
    for course in courses:
        strip = strips[course.upper, course.lower]
        for k in np.flatnonzero(course.sure):
            left, right = course.perpends[k : k + 2]
            brick.append(strip[:, (plan.x > left + 16) & (plan.x < right - 16)].ravel())
            mortar += [strip[:, np.abs(plan.x - x) < 3].ravel() for x in (left, right)]
    if len(brick) < 5:
        return None
    return _shares(np.concatenate(mortar)), _shares(np.concatenate(brick))


def _odds(of_mortar: np.ndarray, of_brick: np.ndarray) -> np.ndarray:
    """Log odds that a colour is mortar; none for a pixel that is not seen."""
    odds = np.log((of_mortar + 1e-5) / (of_brick + 1e-5)).ravel()
    return np.append(np.clip(odds, -3, 3), np.nan)


def _read_courses(plan: Plan, strips: dict, odds: np.ndarray) -> list[Course]:
    places = [
        p for pair, strip in strips.items() for p in _places_of_joints(plan, *pair, odds[strip])
    ]
    usual = _usual_lengths(places)
    courses = []
    for p in places:
        joint, between = _chain(p, usual)
        kept = np.flatnonzero(joint > 0.5)
        sure = between[kept[:-1], kept[1:]] > SURE
        sides = p.sides[kept]
        courses.append(Course(p.upper, p.lower, p.x[kept], sides, sure, float(between.sum())))
    return courses


def _places_of_joints(plan: Plan, upper: int, lower: int, odds: np.ndarray) -> list[Places]:
    """The places that look a little like a joint, for each piece of the course that is seen."""
    seen = np.isfinite(odds).mean(axis=0) > 0.9
    edges = np.flatnonzero(np.diff(np.concatenate([[False], seen, [False]])))
    found = []
    for start, end in edges.reshape(-1, 2):
        if end - start < 60:
            continue
        steps = _steps_to_mortar(np.nan_to_num(odds[:, start:end]))
        # a wide joint counts a little more, or a bright line in it passes for the joint
        at, _ = find_peaks((steps * WIDTHS[:, None] ** 0.25).max(axis=0), distance=20)
        step = steps[:, at].max(axis=0)
        like = 12 * np.exp(np.clip(6 * (step - 0.8), -5, 6))  # each stands for about 12 mm
        sides = plan.x[start] + _sides(np.nan_to_num(odds[:, start:end]).mean(axis=0), at)
        found.append(
            Places(upper, lower, plan.x[start + at], sides, like, plan.x[start], plan.x[end - 1])
        )
    return found


def _sides(odds: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Both sides of the joint at each place: the stretch around it that gathers the most odds.

    What is only a little like mortar, such as a dirty brick, does not count for the joint.
    """
    gathered = np.concatenate([[0], np.cumsum(odds - 0.5)])
    sides = []
    for x in at:
        first = max(x - WIDEST, 0)
        left = first + np.argmin(gathered[first : x + 1])
        right = x + 1 + np.argmax(gathered[x + 1 : x + 2 + WIDEST])
        sides.append((left - 0.5, right - 0.5))
    return np.array(sides).reshape(-1, 2)


def _steps_to_mortar(odds: np.ndarray) -> np.ndarray:
    """How much more like mortar a band around each column is than the bricks on both sides.

    One row for each width of the band. A joint runs through the whole course, so the heights
    where the band looks least like mortar count twice.
    """
    mean = odds.mean(axis=0)
    ordered = np.sort(maximum_filter1d(gaussian_filter1d(odds, 1.0, axis=1), 3, axis=1), axis=0)
    band = (mean + ordered[: ROWS // 2].mean(axis=0)) / 2
    beside = uniform_filter1d(mean, 15, mode="nearest")
    x = np.arange(len(mean))
    steps = []
    for width in WIDTHS:
        away = width / 2 + 10
        sides = np.interp(x - away, x, beside) + np.interp(x + away, x, beside)
        steps.append(uniform_filter1d(band, width, mode="nearest") - sides / 2)
    return np.array(steps)


def _usual_lengths(places: list[Places]) -> np.ndarray:
    """How often the next joint follows at each distance, learned from all courses together."""
    possible = (np.arange(LONGEST) >= SHORTEST) / (LONGEST - SHORTEST)
    usual = possible
    for _ in range(4):
        often = np.zeros(LONGEST)
        for p in places:
            _, between = _chain(p, usual)
            first, second = np.nonzero(between > 1e-4)
            apart = (p.x[second] - p.x[first]).astype(int)
            np.add.at(often, apart, between[first, second])
        often = gaussian_filter1d(often, 4.0) * (possible > 0)
        usual = 0.9 * often / max(often.sum(), 1e-9) + 0.1 * possible
    return usual


def _chain(places: Places, usual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How probable each place is a joint, and each two places the ends of one and the same brick.

    All rows of bricks that could fill the piece count, each as much as it explains what is seen.
    """
    apart = np.round(places.x - places.x[:, None]).astype(int)
    follows = np.where((apart > 0) & (apart < LONGEST), usual[np.clip(apart, 0, LONGEST - 1)], 0)
    follows = follows * places.like
    longer = np.cumsum(usual[::-1])[::-1]  # the first and the last brick are cut off
    first = longer[np.clip(places.x - places.start, 0, LONGEST - 1).astype(int)] * places.like
    last = longer[np.clip(places.end - places.x, 0, LONGEST - 1).astype(int)]
    rows = np.eye(len(apart)) - follows
    before = solve_triangular(rows, first, trans="T", unit_diagonal=True)
    after = solve_triangular(rows, last, unit_diagonal=True)
    total = max(before @ last, 1e-300)
    return before * after / total, before[:, None] * follows * after / total
