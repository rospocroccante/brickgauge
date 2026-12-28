"""The measured wall: bricks as rectangles, joints as the gaps between them, and what is off."""

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import Delaunay

NEAR = 1200.0  # millimetres of a course on each side of a brick that tell where it should be
SLIGHT = 0.05  # points that count for less than this do not count as points
THICKEST = 31  # millimetres; anything thinner than this can be a joint
COMMON = 0.15  # millimetres by which the joints of a photo can be off together: light, dirt, wear


@dataclass(frozen=True)
class Brick:
    course: int  # counted from the top of the photo, starting at 1
    number: int  # counted from the left, starting at 1
    x: float  # centre, millimetres
    y: float
    width: float
    height: float
    angle: float  # degrees, positive when the right end is lower
    errors: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # top, right, bottom, left

    def corners(self) -> np.ndarray:
        c, s = np.cos(np.radians(self.angle)), np.sin(np.radians(self.angle))
        half = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [self.width / 2, self.height / 2]
        return half @ [[c, s], [-s, c]] + [self.x, self.y]

    @property
    def drop(self) -> float:
        """How much lower the right end is than the left end, millimetres."""
        return float(self.width * np.sin(np.radians(self.angle)))


@dataclass(frozen=True)
class Joint:
    kind: str  # "bed" for a horizontal joint, "perpend" for a vertical one
    first: Brick  # the brick above, or on the left
    second: Brick
    width: float
    error: float  # standard error of the width
    outline: np.ndarray = field(repr=False)  # four corners on the wall

    @property
    def margin(self) -> float:
        """The real width is this close to the measured one in about 95 joints of 100."""
        return 2 * self.error


@dataclass(frozen=True)
class Fault:
    brick: Brick
    what: str
    amount: float  # millimetres


def counted(bricks: list[Brick]) -> list[Brick]:
    """The same bricks with their numbers: courses from the top, bricks from the left.

    A course may rise or sink by more than its height over a long wall, and some courses have no
    brick here. So each brick is counted from a neighbour, and the count goes from brick to brick
    by the steps that leave the least doubt.
    """
    places = np.array([[b.x, b.y] for b in bricks])
    length, height = np.median([[b.width, b.height] for b in bricks], axis=0)
    one, other = _neighbours(places * [height / length, 1])
    along, down = np.abs(places[other] - places[one]).T
    next_course = (along < length) & (down > 0.7 * height) & (down < 1.7 * height)
    step = np.median(down[next_course]) if next_course.any() else 1.2 * height
    steps = down / step
    doubt = np.abs(steps - np.round(steps)) + 0.1 * (steps + along / length)
    tree = minimum_spanning_tree(coo_matrix((doubt, (one, other)), shape=(len(bricks),) * 2))
    order, before = breadth_first_order(tree, 0, directed=False)
    course = np.zeros(len(bricks), int)
    for k in order[1:]:
        course[k] = course[before[k]] + round((places[k, 1] - places[before[k], 1]) / step)
    course += 1 - course.min()
    number, count = np.zeros(len(bricks), int), defaultdict(int)
    for k in np.argsort(places[:, 0]):
        count[course[k]] += 1
        number[k] = count[course[k]]
    pairs = zip(bricks, course.tolist(), number.tolist(), strict=True)
    return [replace(brick, course=c, number=n) for brick, c, n in pairs]


def _neighbours(places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of places with none between them, enough to get from each place to all others."""
    far = 1e6 * np.array([[-1, -1], [2, -1], [-1, 2]])  # with these, places on one line will do
    corners = Delaunay(np.vstack([places, far])).simplices
    sides = np.sort(np.vstack([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [0, 2]]]), axis=1)
    return tuple(np.unique(sides[sides[:, 1] < len(places)], axis=0).T)


def joints_between(bricks: list[Brick]) -> list[Joint]:
    """Every gap between neighbours. The width is the average along the shared side."""
    courses: dict[int, list[Brick]] = {}
    for brick in sorted(bricks, key=lambda b: (b.course, b.x)):
        courses.setdefault(brick.course, []).append(brick)
    joints = []
    for number, row in courses.items():
        for a, b in zip(row, row[1:], strict=False):
            ca, cb = a.corners(), b.corners()
            width = float((cb[[0, 3], 0] - ca[[1, 2], 0]).mean())
            if width < THICKEST:  # otherwise there is a brick in between that was not measured
                outline = np.array([ca[1], cb[0], cb[3], ca[2]])
                error = _joint_error(a.errors[1], b.errors[3])
                joints.append(Joint("perpend", a, b, width, error, outline))
        for a in row:
            for b in courses.get(number + 1, []):
                left = max(a.x - a.width / 2, b.x - b.width / 2)
                right = min(a.x + a.width / 2, b.x + b.width / 2)
                if right - left < 30:
                    continue
                under, over = a.corners()[[3, 2]], b.corners()[[0, 1]]
                at = np.array([left, right])
                y0 = np.interp(at, under[:, 0], under[:, 1])
                y1 = np.interp(at, over[:, 0], over[:, 1])
                width = float((y1 - y0).mean())
                if width < THICKEST:
                    outline = np.array(
                        [[left, y0[0]], [right, y0[1]], [right, y1[1]], [left, y1[0]]]
                    )
                    error = _joint_error(a.errors[2], b.errors[0])
                    joints.append(Joint("bed", a, b, width, error, outline))
    return joints


def _joint_error(one: float, other: float) -> float:
    return float(np.hypot(COMMON, np.hypot(one, other)))


def usual(joints: list[Joint], kind: str) -> float:
    widths = [j.width for j in joints if j.kind == kind]
    return float(np.median(widths)) if widths else float("nan")


def out_of_line(bricks: list[Brick]) -> dict[Brick, tuple[float, float]]:
    """How far each brick sits below the line through its course near by (negative: above),
    and how much lower than that line its right end hangs.

    A long course rises and falls slowly, which is no fault: near bricks count for more.
    """
    courses = defaultdict(list)
    for b in bricks:
        courses[b.course].append(b)
    offsets = {}
    for row in courses.values():
        if len(row) < 4:
            continue
        x, y = np.array([[b.x, b.y] for b in row]).T
        for b in row:
            share = np.clip(1 - ((x - b.x) / NEAR) ** 2, 0, None) ** 2
            if (share > SLIGHT).sum() < 4:
                share = None
            height, slope, _ = straight_line(x - b.x, y, share)
            offsets[b] = b.y - height, b.drop - slope * b.width
    return offsets


def find_faults(bricks: list[Brick], limit: float) -> list[Fault]:
    """Bricks that sit off the line of their course, or lean, by more than the limit."""
    faults = []
    for b, (low, lean) in out_of_line(bricks).items():
        if abs(low) > limit:
            faults.append(Fault(b, "too low" if low > 0 else "too high", abs(low)))
        if abs(lean) > limit:
            faults.append(Fault(b, "right end low" if lean > 0 else "left end low", abs(lean)))
    return sorted(faults, key=lambda f: -f.amount)


def straight_line(
    x: np.ndarray, y: np.ndarray, share: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Line through points with some wild ones: height at x = 0, slope, standard error.

    `share` says how much each point counts, from 0 to 1.
    """
    share = np.ones(len(x)) if share is None else share
    weight, height, slope, spread = share, 0.0, 0.0, 0.0
    for _ in range(12):
        total = weight.sum()
        mx, my = (weight * x).sum() / total, (weight * y).sum() / total
        square = (weight * (x - mx) ** 2).sum()
        slope = (weight * (x - mx) * (y - my)).sum() / square if square > 0 else 0.0
        height = my - slope * mx
        rest = y - height - slope * x
        spread = max(1.4826 * np.median(np.abs(rest[share > SLIGHT])), 0.05)
        weight = share * (np.clip(1 - (rest / (4.5 * spread)) ** 2, 0, None) ** 2 + 1e-9)
    return float(height), float(slope), float(spread / np.sqrt(max((weight > 0.1).sum(), 1)))
