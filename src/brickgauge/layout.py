"""Finds roughly where the joints are: first the courses, then the bricks along each course.

Everything here works on a straight-on picture of the wall, one pixel per millimetre. The exact
edges are measured later, on the photo itself.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

from brickgauge.camera import Camera
from brickgauge.sheet import ACROSS, CENTRE, PAGE
from brickgauge.wall import THICKEST

STRIP, HOP = 120, 60  # width and spacing of the strips in which courses are found


@dataclass(frozen=True)
class Page:
    """The part of the wall hidden by the printed sheet."""

    centre: np.ndarray
    across: np.ndarray  # one millimetre to the right on the sheet
    grow: float

    @classmethod
    def seen_by(cls, camera: Camera, crosses: np.ndarray, across: float) -> "Page":
        wall = camera.to_wall(crosses)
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
    straight = camera.look(light, x[None], y[:, None])
    seen = np.isfinite(straight).all(axis=2)
    if page:
        seen &= ~page.hides(np.stack(np.meshgrid(x, y), -1))
    straight = np.where(seen[..., None], np.clip(straight, 0, 1), 0).astype(np.float32)
    srgb = np.where(straight < 0.0031308, 12.92 * straight, 1.055 * straight ** (1 / 2.4) - 0.055)
    return Plan(cv2.cvtColor(srgb.astype(np.float32), cv2.COLOR_RGB2LAB), seen, x, y)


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


def tilt(plan: Plan, around: tuple[float, float], reach: float = 500.0) -> float:
    """Angle of the courses in degrees: the one that makes the level lines sharpest."""
    profile, known, x = _strips(plan, 40, 40)
    near = np.abs(x - around[0]) < reach
    rows = np.abs(plan.y - around[1]) < reach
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


def turned(camera: Camera, angle: float) -> Camera:
    """The same camera, with the axes of the wall turned by `angle` degrees."""
    spin = cv2.Rodrigues(np.array([0, 0, np.radians(angle)]))[0]
    turn = cv2.Rodrigues(cv2.Rodrigues(np.array(camera.turn, float))[0] @ spin)[0].ravel()
    x, y = spin[:2, :2].T @ [camera.x, camera.y]
    return replace(camera, turn=tuple(turn), x=x, y=y)


def rhythm(lines: np.ndarray, low: int = 40, high: int = 130) -> tuple[int, float]:
    """Step at which the level lines repeat, and how well they do (0 to 1)."""
    lines = lines - lines.mean(axis=0)
    size = 2 * len(lines)
    power = (np.abs(np.fft.rfft(lines, size, axis=0)) ** 2).sum(axis=1)
    match = np.fft.irfft(power, size)[: high + 2] / (power.sum() / size * 2)
    match = match * len(lines) / (len(lines) - np.arange(high + 2))
    peaks, _ = find_peaks(match)
    peaks = peaks[(peaks >= low) & (peaks <= high)]
    if not len(peaks):
        return 0, 0.0
    best = match[peaks].max()
    return int(peaks[match[peaks] > 0.8 * best][0]), float(best / match[0])


def find_beds(plan: Plan) -> tuple[list[np.ndarray], float]:
    """Points along each horizontal joint, top to bottom, and the step between courses."""
    profile, known, strip_x = _strips(plan, STRIP, HOP)
    lines = _thin_lines(profile)
    lines[~(cv2.erode(known.astype(np.uint8), np.ones((9, 1))) > 0)] = 0
    pitch, _ = rhythm(lines)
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


def mortar_odds(plan: Plan, beds: list[np.ndarray], pitch: float) -> np.ndarray:
    """Log odds that a pixel is mortar, learned from this photo.

    The middle of the horizontal joints is mortar and the middle of the courses is mostly brick.
    """
    y = plan.y[:, None]
    lines = np.array([height_at(bed, plan.x) for bed in beds])
    mortar, brick = np.zeros(plan.seen.shape, bool), np.zeros(plan.seen.shape, bool)
    for upper, lower in zip(lines, lines[1:], strict=False):
        course = np.abs(lower - upper - pitch) < 0.25 * pitch
        mortar |= course & (np.abs(y - upper) < 2.5)
        brick |= course & (np.abs(y - (upper + lower) / 2) < 0.2 * pitch)
    lab = np.clip(plan.colour, [0, -60, -60], [100, 60, 60])
    bins = ((lab - [0, -60, -60]) / [100, 120, 120] * [31.99, 39.99, 39.99]).astype(int)
    code = np.ravel_multi_index(np.moveaxis(bins, 2, 0), (32, 40, 40))

    def spread(mask):
        count = np.bincount(code[mask & plan.seen], minlength=32 * 40 * 40).reshape(32, 40, 40)
        count = gaussian_filter(count.astype(float), 1.0)
        return count / max(count.sum(), 1)

    of_mortar, of_brick = spread(mortar), spread(brick)
    of_brick = np.maximum(of_brick - 0.05 * of_mortar, 0)
    odds = np.log((of_mortar + 1e-5) / (of_brick + 1e-5)).ravel()[code]
    return np.where(plan.seen, np.clip(odds, -3, 3), np.nan)


@dataclass(frozen=True)
class Course:
    upper: int  # index of the horizontal joint above
    lower: int
    perpends: np.ndarray  # x of the vertical joints
    broken: np.ndarray  # for each one but the last: is the course hidden before the next?
    strength: np.ndarray  # of each one: how much more like mortar than like brick


def find_courses(plan: Plan, beds: list[np.ndarray], pitch: float) -> list[Course]:
    """The vertical joints of each course: narrow upright bands of mortar."""
    odds = mortar_odds(plan, beds, pitch)
    total = np.vstack([np.zeros(len(plan.x)), np.nancumsum(odds, axis=0)])
    count = np.vstack([np.zeros(len(plan.x)), np.cumsum(np.isfinite(odds), axis=0)])
    column = np.arange(len(plan.x))
    lines = np.array([height_at(bed, plan.x) for bed in beds])
    courses = []
    for k in range(len(beds) - 1):
        for below in range(k + 1, len(beds)):  # a joint can be found in two pieces
            step = lines[below] - lines[k]
            whole = np.abs(step - pitch) < 0.25 * pitch
            if whole.sum() < 150:
                continue
            first = np.where(whole, lines[k] - plan.y[0] + 10, 0).round().astype(int)
            last = np.where(whole, lines[below] - plan.y[0] - 10, 0).round().astype(int)
            first, last = np.clip([first, last], 0, len(plan.y))
            number = count[last, column] - count[first, column]
            whole &= number > 0.9 * np.maximum(last - first, 1)
            mean = np.where(
                whole, (total[last, column] - total[first, column]) / np.maximum(number, 1), -3
            )
            mean = gaussian_filter1d(mean, 1.0).astype(np.float32)
            narrow = mean - cv2.morphologyEx(mean[None], cv2.MORPH_OPEN, np.ones((1, THICKEST)))[0]
            peaks, shape = find_peaks(narrow, height=0.8, distance=35, width=3, rel_height=0.5)
            middle = (shape["left_ips"] + shape["right_ips"]) / 2
            hidden = np.cumsum(~whole)[peaks]
            perpends = np.interp(middle, column, plan.x)
            courses.append(Course(k, below, perpends, np.diff(hidden) > 0, shape["peak_heights"]))
    return courses
