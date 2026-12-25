"""The measured wall: bricks as rectangles, joints as the gaps between them, and what is off."""

from dataclasses import dataclass, field

import numpy as np

THICKEST = 31  # millimetres; anything thinner than this can be a joint
COMMON = 0.4  # millimetres by which the joints of a photo can be off together: light, dirt, wear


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
    """Neighbouring points of a side are off together, so they count for less: hence the 2.

    Both numbers were set on drawn walls, by comparing the stated error with the real one.
    """
    return float(np.hypot(COMMON, 2 * np.hypot(one, other)))


def usual(joints: list[Joint], kind: str) -> float:
    widths = [j.width for j in joints if j.kind == kind]
    return float(np.median(widths)) if widths else float("nan")


def out_of_line(bricks: list[Brick]) -> dict[Brick, tuple[float, float]]:
    """How far each brick sits below the straight line through its course (negative: above),
    and how much lower than that line its right end hangs."""
    offsets = {}
    for number in {b.course for b in bricks}:
        row = [b for b in bricks if b.course == number]
        if len(row) < 4:
            continue
        x, y = np.array([[b.x, b.y] for b in row]).T
        middle, slope, _ = straight_line(x, y)
        for b in row:
            low = b.y - middle - slope * (b.x - x.mean())
            offsets[b] = float(low), float(b.drop - slope * b.width)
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


def straight_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Line through points with some wild ones: height at the mean x, slope, standard error."""
    x = x - x.mean()
    weight = np.ones(len(x))
    middle, slope, spread = float(np.median(y)), 0.0, 0.0
    for _ in range(12):
        total = weight.sum()
        mx, my = (weight * x).sum() / total, (weight * y).sum() / total
        square = (weight * (x - mx) ** 2).sum()
        slope = (weight * (x - mx) * (y - my)).sum() / square if square > 0 else 0.0
        middle = my - slope * mx
        rest = y - middle - slope * x
        spread = max(1.4826 * np.median(np.abs(rest)), 0.05)
        weight = np.clip(1 - (rest / (4.5 * spread)) ** 2, 0, None) ** 2 + 1e-9
    return float(middle), float(slope), float(spread / np.sqrt(max((weight > 0.1).sum(), 1)))
