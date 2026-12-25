"""From a photo to a measured wall."""

from dataclasses import dataclass, replace

import numpy as np

from brickgauge import edges, layout
from brickgauge.camera import Camera, from_sheet, refine
from brickgauge.sheet import ACROSS, find_crosses
from brickgauge.wall import Brick, Joint, joints_between, straight_line

REACH = 22.0  # millimetres looked at on each side of a joint
PLACES = 111  # samples across a joint, one every 0.4 mm
RUN = 8.0  # length of joint averaged into one profile
SHORT_RUN = 4.0  # the same for the vertical joints, which are much shorter
CORNER = 7.0  # the rounded corners of a brick are left out
CLEAR = 1.5  # colour step an edge needs, in units of the leftover noise
EVEN = 1.5  # millimetres: sides as straight as this only occur at a real joint
CERTAIN = 1.5  # a joint this much like mortar is real even when its sides are ragged
RAGGED = 4.0  # millimetres by which the points of one side may differ at most
LEAN = 0.01  # radians; few bricks lean more than this from their course


class CannotMeasure(Exception):
    """The photo does not show what the program needs."""


@dataclass(frozen=True)
class Measured:
    bricks: list[Brick]
    joints: list[Joint]
    camera: Camera
    left_out: int  # bricks seen, but with an edge that was not clear


@dataclass(frozen=True)
class Edges:
    """Edge points in photo pixels. `at` tells which joint they belong to."""

    at: np.ndarray
    along: np.ndarray  # position along the joint, millimetres
    first: np.ndarray  # n x 2: upper or left edge
    last: np.ndarray
    good: np.ndarray  # n x 2


def measure(
    light: np.ndarray, focal: float, focal_error: float = 0.2, across: float = ACROSS
) -> Measured:
    """Measures the wall in a photo in linear light, with the printed sheet on the wall."""
    size = light.shape[1::-1]
    crosses = find_crosses(light)
    if crosses is None:
        raise CannotMeasure("The printed sheet is not in the photo.")
    camera = from_sheet(crosses, size, focal, across)
    page = layout.Page.seen_by(camera, crosses, across)
    camera = layout.turned(camera, layout.tilt(layout.straighten(camera, light, page), (0, 0)))
    for _ in range(3):
        page = layout.Page.seen_by(camera, crosses, across)
        plan = layout.straighten(camera, light, page)
        beds, step = layout.find_beds(plan)
        if len(beds) < 4:
            raise CannotMeasure("Fewer than four courses are visible.")
        rough, camera = (
            camera,
            refine(camera, [camera.to_photo(b) for b in beds], [], crosses, across, focal_error),
        )
    beds = [camera.to_wall(rough.to_photo(b)) for b in beds]
    page = layout.Page.seen_by(camera, crosses, across)
    courses = layout.find_courses(layout.straighten(camera, light, page), beds, step)
    level = _bed_edges(camera, light, page, beds, courses)
    upright = _perpend_edges(camera, light, page, beds, courses)
    camera = refine(
        camera,
        _groups(level),
        _groups(upright),
        crosses,
        across,
        focal_error,
        level_error=4.0,  # the points along one brick are all off together
    )
    bricks = _bricks(camera, courses, level, upright)
    seen = sum(int((~course.broken).sum()) for course in courses)
    return Measured(bricks, joints_between(bricks), camera, seen - len(bricks))


def _profiles(camera, light, page, x, y, across):
    """Mean colour across a joint. x and y are n x run points along it; `across` is 0 or 1."""
    t = np.linspace(-REACH, REACH, PLACES)
    steps = np.zeros((len(t), 2))
    steps[:, across] = t
    seen = camera.look(
        light,
        (x[:, None, :] + steps[None, :, None, 0]).reshape(len(x), -1),
        (y[:, None, :] + steps[None, :, None, 1]).reshape(len(x), -1),
    ).reshape(len(x), len(t), x.shape[1], 3)
    middle = np.stack([x.mean(axis=1), y.mean(axis=1)], -1)
    hidden = page.hides(middle[:, None] + steps[None, ::8], RUN).any(axis=1)
    profiles = seen.mean(axis=2)
    usable = np.isfinite(profiles).all(axis=(1, 2)) & ~hidden
    return profiles, usable, t


def _fit(camera, light, page, x, y, across, at):
    profiles, usable, _ = _profiles(camera, light, page, x, y, across)
    x, y, at, profiles = x[usable], y[usable], at[usable], profiles[usable]
    if len(x) < 20:
        raise CannotMeasure("Too few joints are visible.")
    found = edges.fit(profiles, REACH, edges.choose(profiles, REACH))
    middle = np.stack([x.mean(axis=1), y.mean(axis=1)], -1)
    ends = []
    for offset in (found.first, found.last):
        moved = middle.copy()
        moved[:, across] += offset
        ends.append(camera.to_photo(moved))
    good = (found.clear > CLEAR) & (found.error < 0.6)
    good &= (np.abs(np.stack([found.first, found.last], -1)) < REACH - 5) & (
        found.last - found.first > 1.0
    )[:, None]
    return Edges(at, middle[:, 1 - across], *ends, good)


def _bed_edges(camera, light, page, beds, courses) -> Edges:
    """Edge points along the horizontal joints, away from the vertical ones."""
    runs, at = [], []
    offsets = (np.arange(16) + 0.5) / 16 * RUN - RUN / 2
    for k, bed in enumerate(beds):
        x = np.arange(np.ceil(bed[0, 0] - 50), bed[-1, 0] + 50, RUN)
        for course in courses:
            if k in (course.upper, course.lower) and len(course.perpends):
                x = x[np.abs(x[:, None] - course.perpends).min(axis=1) > 10 + CORNER]
        runs.append(x)
        at.append(np.full(len(x), k))
    x, at = np.concatenate(runs)[:, None] + offsets, np.concatenate(at)
    y = np.empty_like(x)
    for k, bed in enumerate(beds):
        y[at == k] = layout.height_at(bed, x[at == k])
    known = np.isfinite(y).all(axis=1)
    return _fit(camera, light, page, x[known], y[known], 1, at[known])


def _perpend_edges(camera, light, page, beds, courses) -> Edges:
    """Edge points along the vertical joints, away from the horizontal ones."""
    xs, ys, at = [], [], []
    number = 0
    for course in courses:
        for x in course.perpends:
            top = layout.height_at(beds[course.upper], x) + 6 + CORNER
            bottom = layout.height_at(beds[course.lower], x) - 6 - CORNER
            count = max(int((bottom - top) / SHORT_RUN), 1)
            middle = (top + bottom) / 2 + (np.arange(count) - (count - 1) / 2) * SHORT_RUN
            ys.append(middle[:, None] + ((np.arange(8) + 0.5) / 8 - 0.5) * SHORT_RUN)
            xs.append(np.full((count, 8), x))
            at.append(np.full(count, number))
            number += 1
    return _fit(camera, light, page, np.concatenate(xs), np.concatenate(ys), 0, np.concatenate(at))


def _groups(found: Edges) -> list[np.ndarray]:
    """The points of each edge of each joint, for straightening the view."""
    groups = []
    for side, points in enumerate((found.first, found.last)):
        for k in np.unique(found.at):
            some = points[(found.at == k) & found.good[:, side]]
            if len(some) >= 3:
                groups.append(some)
    return groups


def _bricks(camera, courses, level: Edges, upright: Edges) -> list[Brick]:
    """Puts a rectangle through the edge points around each brick.

    A brick is left out when one of its sides was not seen well, or when the printed sheet hides
    a part of the course where there could be one more joint.
    """
    bottoms, tops = camera.to_wall(level.first), camera.to_wall(level.last)
    rights, lefts = camera.to_wall(upright.first), camera.to_wall(upright.last)
    bricks, number = [], 0
    for course in courses:
        joints = range(number, number + len(course.perpends))
        number += len(course.perpends)
        ends = [_across(rights, upright, k, 0) for k in joints]
        starts = [_across(lefts, upright, k, 1) for k in joints]
        real = [
            strength > CERTAIN or max(end[1], start[1]) < EVEN
            for strength, end, start in zip(course.strength, ends, starts, strict=True)
        ]
        above = tops[(level.at == course.upper) & level.good[:, 1]]
        below = bottoms[(level.at == course.lower) & level.good[:, 0]]
        if min(len(above), len(below)) < 3:
            continue
        slope = (straight_line(*above.T)[1] + straight_line(*below.T)[1]) / 2
        for i, broken in enumerate(course.broken):
            (x0, left_spread, left), (x1, right_spread, right) = starts[i], ends[i + 1]
            if broken or not (real[i] and real[i + 1]) or max(left_spread, right_spread) > RAGGED:
                continue
            sides = _long_sides(above, below, x0 + CORNER, x1 - CORNER, slope)
            if sides is None:
                continue
            top, bottom, lean, above_error, below_error = sides
            bricks.append(
                Brick(
                    0,
                    0,
                    (x0 + x1) / 2,
                    float((top + bottom) / 2),
                    float((x1 - x0) * np.cos(lean)),
                    float((bottom - top) * np.cos(lean)),
                    float(np.degrees(lean)),
                    (float(above_error), right, float(below_error), left),
                )
            )
    return _numbered(_plausible(bricks))


def _across(points, found: Edges, k: int, side: int) -> tuple[float, float, float]:
    """Where one side of a vertical joint is, how uneven it is, and the standard error."""
    here = found.at == k
    x = points[here & found.good[:, side], 0]
    if len(x) < max(3, here.sum() / 2):
        return 0.0, np.inf, np.inf
    off = np.abs(x - np.median(x))
    spread = 1.4826 * float(np.median(off))
    x = x[off <= 3 * spread + 0.1]
    return float(x.mean()), spread, float(spread / np.sqrt(len(x)))


def _long_sides(above, below, start, end, slope) -> tuple[float, ...] | None:
    """Heights of the upper and lower side at the middle of a brick, its lean, and the errors.

    Both sides lean alike. When the points say little, the lean stays near that of the course.
    """
    above, below = (p[(p[:, 0] > start) & (p[:, 0] < end)] for p in (above, below))
    if min(len(above), len(below)) < max(3, (end - start) / RUN * 0.3):
        return None
    x, y = np.concatenate([above, below]).T
    is_above = np.arange(len(x)) < len(above)
    terms = np.column_stack([is_above, ~is_above, x - (start + end) / 2]).astype(float)
    found = np.array([np.median(above[:, 1]), np.median(below[:, 1]), slope])
    for _ in range(12):
        off = y - terms @ found
        spread = max(1.4826 * np.median(np.abs(off)), 0.05)
        weight = np.clip(1 - (off / (4.5 * spread)) ** 2, 0, None) ** 2  # wild points count less
        if min(weight[is_above].sum(), weight[~is_above].sum()) < 1:
            return None
        square, right = (terms.T * weight) @ terms, (terms.T * weight) @ y
        square[2, 2] += (spread / LEAN) ** 2
        right[2] += (spread / LEAN) ** 2 * slope
        found = np.linalg.solve(square, right)
    errors = spread * np.sqrt(np.diag(np.linalg.inv(square)))
    return *found[:2], np.arctan(found[2]), *errors[:2]


def _plausible(bricks: list[Brick]) -> list[Brick]:
    """Drops rectangles that cannot be a brick of this wall."""
    if not bricks:
        raise CannotMeasure("No brick could be measured on all four sides.")
    height = np.median([b.height for b in bricks])
    length = np.percentile([b.width for b in bricks], 90)
    return [
        b for b in bricks if abs(b.height - height) < 0.2 * height and 35 < b.width < 1.15 * length
    ]


def _numbered(bricks: list[Brick]) -> list[Brick]:
    """Counts the courses from the top and the bricks of each course from the left."""
    bricks = sorted(bricks, key=lambda b: b.y)
    step = np.diff([b.y for b in bricks], prepend=bricks[0].y) > bricks[0].height / 2
    count: dict[int, int] = {}
    numbered = []
    for course, brick in sorted(
        zip(np.cumsum(step) + 1, bricks, strict=True), key=lambda c: (c[0], c[1].x)
    ):
        count[course] = count.get(course, 0) + 1
        numbered.append(replace(brick, course=int(course), number=count[course]))
    return numbered
