"""Draws up a brick wall whose every size and position is known, in millimetres.

x runs to the right and y runs down. A brick is a rectangle that can be turned a little.
"""

from dataclasses import dataclass, field

import numpy as np

BONDS = ("stretcher", "cross", "flemish", "random")
ROUGH = 48  # points of roughness along each side of a brick
GRAIN = 7.0  # millimetres over which the unevenness of a side changes


@dataclass(frozen=True)
class Spec:
    """What the bricklayer was asked for, and how far off the work is."""

    length: float = 210.0
    height: float = 50.0
    bond: str = "stretcher"
    bed: float = 12.0  # thickness of the horizontal joints
    perpend: float = 10.0  # width of the vertical joints
    size_error: float = 1.0  # standard deviation of the brick length
    place_error: float = 0.8  # standard deviation of the position, both ways
    turn_error: float = 0.12  # standard deviation of the tilt, degrees
    wave: float = 0.8  # slow rise and fall of a course
    roughness: float = 0.4  # standard deviation of the edges of a brick
    faults: int = 4  # bricks laid clearly wrong


@dataclass
class DrawnWall:
    boxes: np.ndarray  # n x 5: centre x, centre y, width, height, angle in degrees
    course: np.ndarray  # n: course number from the top
    rough: np.ndarray  # n x 4 x ROUGH: top, bottom, left, right; positive is outwards
    faulty: np.ndarray  # n: True for the bricks laid clearly wrong
    spec: Spec
    ends: tuple = (-np.inf, np.inf, -np.inf, np.inf)  # left, right, top, bottom of the wall
    waves: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # see `bulge`


def row(spec: Spec, number: int, x0: float, x1: float, rng) -> list[tuple[float, float]]:
    """Nominal (left, length) of the bricks of one course."""
    long, joint = spec.length, spec.perpend
    short = (long - joint) / 2
    pitch = long + joint
    if spec.bond == "stretcher":
        pattern, shift = [long], (number % 2) * pitch / 2
    elif spec.bond == "cross":
        header_course = number % 2
        pattern = [short] if header_course else [long]
        shift = pitch / 4 if header_course else (number // 2 % 2) * pitch / 2
    elif spec.bond == "flemish":
        pattern, shift = [long, short], (number % 2) * (pitch * 0.75)
    else:
        pattern, shift = None, rng.uniform(0, pitch)
    bricks, x, i = [], x0 - 2 * pitch - x0 % (pitch * 1.5) + shift, 0
    while x < x1:
        size = pattern[i % len(pattern)] if pattern else (short if rng.random() < 0.3 else long)
        if x + size > x0:
            bricks.append((x, size))
        x += size + joint
        i += 1
    return bricks


def draw_up(spec: Spec, x0: float, x1: float, y0: float, y1: float, rng) -> DrawnWall:
    """A wall that covers the given rectangle."""
    boxes, course = [], []
    pitch = spec.height + spec.bed
    for number, top in enumerate(np.arange(y0 - pitch, y1 + pitch, pitch)):
        phase, waves = rng.uniform(0, 2 * np.pi), rng.uniform(0.7, 1.6)
        for left, size in row(spec, number, x0, x1, rng):
            x = left + size / 2
            rise = spec.wave * np.sin(2 * np.pi * waves * x / (x1 - x0) + phase)
            boxes.append(
                (
                    x + rng.normal(0, spec.place_error),
                    top + spec.height / 2 + rise + rng.normal(0, spec.place_error),
                    size + rng.normal(0, spec.size_error),
                    spec.height + rng.normal(0, spec.size_error * 0.4),
                    rng.normal(0, spec.turn_error),
                )
            )
            course.append(number)
    boxes, course = np.array(boxes), np.array(course)
    faulty = np.zeros(len(boxes), bool)
    middle = (np.abs(boxes[:, 0] - (x0 + x1) / 2) < (x1 - x0) * 0.3) & (
        np.abs(boxes[:, 1] - (y0 + y1) / 2) < (y1 - y0) * 0.3
    )
    for n in rng.choice(np.flatnonzero(middle), min(spec.faults, middle.sum()), replace=False):
        sign = rng.choice([-1, 1])
        match rng.integers(3):
            case 0:
                boxes[n, 1] += sign * rng.uniform(4, min(7, spec.bed * 0.5))
            case 1:
                boxes[n, 0] += sign * rng.uniform(4, min(7, spec.perpend * 0.6))
            case 2:
                boxes[n, 4] += sign * rng.uniform(1.0, 1.6)
        faulty[n] = True
    return DrawnWall(boxes, course, rough_edges(boxes, spec.roughness, rng), faulty, spec)


def rough_edges(boxes, amount, rng, corner=8.0) -> np.ndarray:
    """Uneven sides whose straight-line fit is exactly the side of the rectangle, and some chips."""
    length = boxes[:, [2, 2, 3, 3]]
    at = np.linspace(-0.5, 0.5, ROUGH) * length[..., None]  # n x 4 x ROUGH, millimetres
    bends = rng.normal(0, 1 / GRAIN, (len(boxes), 4, 1, 24))
    starts = rng.uniform(0, 2 * np.pi, bends.shape)
    rough = amount * np.sqrt(2 / 24) * np.cos(bends * at[..., None] + starts).sum(axis=3)
    used = np.abs(at) < length[..., None] / 2 - corner
    for n, side in np.ndindex(len(boxes), 4):
        here = used[n, side]
        line = np.polynomial.Polynomial.fit(at[n, side][here], rough[n, side][here], 1)
        rough[n, side] -= line(at[n, side])
    chipped = rng.random((len(boxes), 4)) < 0.08 * amount
    middle = rng.uniform(-0.5, 0.5, chipped.shape) * length
    depth, width = rng.uniform(2, 6, chipped.shape), rng.uniform(3, 7, chipped.shape)
    chip = depth[..., None] * np.exp(-0.5 * ((at - middle[..., None]) / width[..., None]) ** 2)
    return rough - np.where(chipped[..., None], chip, 0)


def bulge(amount: float, rng, shortest: float = 1500, longest: float = 5000) -> np.ndarray:
    """A wall that is not quite flat: waves of height, x and y pace, start; millimetres."""
    length, way = rng.uniform(shortest, longest, 4), rng.uniform(0, np.pi, 4)
    pace = 2 * np.pi / length
    start = rng.uniform(0, 2 * np.pi, 4)
    height = np.full(4, amount * np.sqrt(2 / 4))
    return np.column_stack([height, pace * np.cos(way), pace * np.sin(way), start])
