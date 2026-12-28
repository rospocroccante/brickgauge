"""From a photo to a measured wall."""

from dataclasses import dataclass

import numpy as np

from brickgauge import edges, layout
from brickgauge.camera import Camera, from_sheet, refine
from brickgauge.sheet import ACROSS, find_crosses
from brickgauge.wall import THICKEST, Brick, Joint, counted, joints_between, straight_line

REACH = 22.0  # millimetres looked at on each side of a joint
PLACES = 111  # samples across a joint, one every 0.4 mm
RUN = 8.0  # length of joint averaged into one profile
SHORT_RUN = 4.0  # the same for the vertical joints, which are much shorter
CORNER = 7.0  # the rounded corners of a brick are left out
CLEAR = 1.5  # colour step an edge needs, in units of the leftover noise
RAGGED = 4.0  # millimetres by which the points of one side may differ at most
NEAR = 4.0  # millimetres between points that can be on the same edge
ENOUGH = 0.4  # part of the points that must agree on an edge
FAR = 12.0  # millimetres from where the colours change; an edge further away is something else
COARSE = 1.5  # millimetres of wall that a pixel may cover
SLANT = 25.0  # degrees from the side; from further round the vertical joints come out wrong
SHAPE = 0.3  # pixels by which a side of all joints can be off: no blur has quite the assumed shape
TOGETHER = 1.3  # neighbouring points of a side are off together, so they count for less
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
    shared: np.ndarray  # n x 2: error that all points have in common, millimetres


def measure(
    light: np.ndarray, focal: float, focal_error: float = 0.2, across: float = ACROSS
) -> Measured:
    """Measures the wall in a photo in linear light, with the printed sheet on the wall."""
    size = light.shape[1::-1]
    crosses = find_crosses(light)
    if crosses is None:
        raise CannotMeasure("The printed sheet is not in the photo.")
    camera = _near_enough(from_sheet(crosses, size, focal, across))
    page = layout.Page.seen_by(camera, crosses, across)
    camera = layout.turned(camera, layout.tilt(layout.straighten(camera, light, page), (0, 0)))
    for _ in range(2):
        page = layout.Page.seen_by(camera, crosses, across)
        beds, step = _beds(layout.straighten(camera, light, page))
        rough, camera = (
            camera,
            refine(camera, [camera.to_photo(b) for b in beds], [], crosses, across, focal_error),
        )
    beds = [camera.to_wall(rough.to_photo(b)) for b in beds]
    page = layout.Page.seen_by(camera, crosses, across)
    courses = layout.find_courses(layout.straighten(camera, light, page), beds, step)
    level, upright = _all_edges(camera, light, page, beds, courses)
    camera = refine(
        camera,
        _groups(level),
        _groups(upright),
        crosses,
        across,
        focal_error,
        level_error=4.0,  # the points along one brick are all off together
    )
    return _measured(_in_front(camera), courses, level, upright)


def measure_from(light: np.ndarray, camera: Camera, page: layout.Page) -> Measured:
    """The same for a photo whose camera is known already, thanks to the photos around it."""
    plan = layout.straighten(_near_enough(_in_front(camera)), light, page)
    beds, step = _beds(plan)
    courses = layout.find_courses(plan, beds, step)
    return _measured(camera, courses, *_all_edges(camera, light, page, beds, courses))


def _near_enough(camera: Camera) -> Camera:
    if camera.scale * COARSE < 1:
        raise CannotMeasure(
            f"One pixel of the photo covers {1 / camera.scale:.1f} mm of the wall, "
            f"and {COARSE:g} mm is the most. Go nearer."
        )
    return camera


def _in_front(camera: Camera) -> Camera:
    if camera.slant > SLANT:
        raise CannotMeasure(
            f"The photo looks at the wall {camera.slant:.0f} degrees from the side, "
            f"and {SLANT:g} is the most. Stand in front of it."
        )
    return camera


def _beds(plan: layout.Plan) -> tuple[list[np.ndarray], float]:
    if layout.sideways(plan):
        raise CannotMeasure("The sheet lies on its side. Hold it upright.")
    beds, step = layout.find_beds(plan)
    if len(beds) < 4:
        raise CannotMeasure("Fewer than four courses are visible.")
    return beds, step


def _measured(camera, courses, level: Edges, upright: Edges) -> Measured:
    bricks = _bricks(camera, courses, level, upright)
    seen = round(sum(course.bricks for course in courses))
    return Measured(bricks, joints_between(bricks), camera, max(seen - len(bricks), 0))


def _all_edges(camera, light, page, beds, courses) -> tuple[Edges, Edges]:
    """Edge points of the horizontal joints and of the vertical ones."""
    upright = _read(camera, light, page, *_along_perpends(beds, courses), 0)
    level = _read(camera, light, page, *_along_beds(beds, courses), 1)
    seen, looks = edges.choose((upright[2], level[2]), REACH, 1 / camera.scale)
    upright, level = (
        _edges(camera, *read, across, edges.fit(seen[across], REACH, *looks[across]))
        for across, read in enumerate((upright, level))
    )
    return level, upright


def _read(camera, light, page, x, y, at, across) -> tuple[np.ndarray, np.ndarray, edges.Seen]:
    """Mean colour across the joints, where nothing hides them: middles, joint numbers, profiles.

    x and y are n x run points along the joints; `across` is 0 or 1.
    """
    steps = np.zeros((PLACES, 2))
    steps[:, across] = np.linspace(-REACH, REACH, PLACES)
    seen = camera.look(
        light,
        (x[:, None, :] + steps[None, :, None, 0]).reshape(len(x), -1),
        (y[:, None, :] + steps[None, :, None, 1]).reshape(len(x), -1),
    ).reshape(len(x), PLACES, x.shape[1], 3)
    middle = np.stack([x.mean(axis=1), y.mean(axis=1)], -1)
    hidden = page.hides(middle[:, None] + steps[None, ::8], RUN).any(axis=1)
    profiles = seen.mean(axis=2)
    usable = np.isfinite(profiles).all(axis=(1, 2)) & ~hidden
    if usable.sum() < 20:
        raise CannotMeasure("Too few joints are visible.")
    middle = middle[usable]
    aside = (middle - [camera.x, camera.y])[:, across] / camera.distance
    return middle, at[usable], edges.Seen(profiles[usable], aside)


def _edges(camera, middle, at, _, across, found: edges.Fit) -> Edges:
    ends = []
    for offset in (found.first, found.last):
        moved = middle.copy()
        moved[:, across] += offset
        ends.append(camera.to_photo(moved))
    good = (found.clear > CLEAR) & (found.error < 0.6)
    good &= (np.abs(np.stack([found.first, found.last], -1)) < REACH - 5) & (
        found.last - found.first > 1.0
    )[:, None]
    shared = np.hypot(found.shared, SHAPE / camera.scale)
    return Edges(at, middle[:, 1 - across], *ends, good, shared)


def _along_beds(beds, courses) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of points along the horizontal joints, away from the vertical ones."""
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
    return x[known], y[known], at[known]


def _along_perpends(beds, courses) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of points along the vertical joints, away from the horizontal ones."""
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
    if not xs:
        raise CannotMeasure("No vertical joints are visible.")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(at)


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
        ends = [
            _across(rights, upright, k, 0, x)
            for k, x in zip(joints, course.sides[:, 0], strict=True)
        ]
        starts = [
            _across(lefts, upright, k, 1, x)
            for k, x in zip(joints, course.sides[:, 1], strict=True)
        ]
        is_above = (level.at == course.upper) & level.good[:, 1]
        is_below = (level.at == course.lower) & level.good[:, 0]
        above, below = tops[is_above], bottoms[is_below]
        if min(len(above), len(below)) < 3:
            continue
        shared = np.median(level.shared[is_above, 1]), np.median(level.shared[is_below, 0])
        slope = (straight_line(*above.T)[1] + straight_line(*below.T)[1]) / 2
        for i in np.flatnonzero(course.sure):
            (x0, left), (x1, right) = starts[i], ends[i + 1]
            if max(left, right) == np.inf:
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
                    (_both(above_error, shared[0]), right, _both(below_error, shared[1]), left),
                )
            )
    return counted(_apart(_plausible(bricks)))


def _across(points, found: Edges, k: int, side: int, rough: float) -> tuple[float, float]:
    """Where one side of a vertical joint is, and the standard error: infinite when not clear.

    On a broken or dirty brick the points jump from edge to edge. The edge on which most of them
    agree counts, and the further it is from `rough`, where the colours change, the less.
    """
    here = found.at == k
    good = here & found.good[:, side]
    x = points[good, 0]
    if len(x) < 3:
        return 0.0, np.inf
    agree = np.abs(x[:, None] - x) < NEAR
    best = np.argmax(agree.sum(axis=1) * np.exp(-0.5 * ((x - rough) / NEAR) ** 2))
    if agree[best].sum() < max(3, ENOUGH * here.sum()) or abs(x[best] - rough) > FAR:
        return 0.0, np.inf
    x = x[agree[best]]
    off = np.abs(x - np.median(x))
    spread = 1.4826 * float(np.median(off))
    if spread > RAGGED:
        return 0.0, np.inf
    x = x[off <= 3 * spread + 0.1]
    shared = np.median(found.shared[good, side])
    return float(x.mean()), _both(spread / np.sqrt(len(x)), shared)


def _both(error: float, shared: float) -> float:
    """Error of a side: from the points along it, and from the look they have in common."""
    return float(np.hypot(TOGETHER * error, shared))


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


def _apart(bricks: list[Brick]) -> list[Brick]:
    """Without the less certain of two bricks in the same place: a joint can be found twice."""
    kept: list[Brick] = []
    for b in sorted(bricks, key=lambda b: max(b.errors)):
        if not any(
            abs(b.x - k.x) < (b.width + k.width) / 2 - THICKEST / 2
            and abs(b.y - k.y) < (b.height + k.height) / 2 - THICKEST / 2
            for k in kept
        ):
            kept.append(b)
    return kept


def _plausible(bricks: list[Brick]) -> list[Brick]:
    """Drops rectangles that cannot be a brick of this wall."""
    if not bricks:
        raise CannotMeasure("No brick could be measured on all four sides.")
    height = np.median([b.height for b in bricks])
    length = np.percentile([b.width for b in bricks], 90)
    return [
        b for b in bricks if abs(b.height - height) < 0.2 * height and 35 < b.width < 1.15 * length
    ]
