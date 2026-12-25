"""Sets the measured wall against the drawing it was photographed from."""

import numpy as np

from brickgauge.wall import Brick, joints_between
from sim.wall import DrawnWall


def drawn_bricks(wall: DrawnWall) -> list[Brick]:
    bricks = []
    for course in np.unique(wall.course):
        row = wall.boxes[wall.course == course]
        for number, box in enumerate(row[np.argsort(row[:, 0])]):
            bricks.append(Brick(int(course), number, *map(float, box)))
    return bricks


def lay_over(a: np.ndarray, b: np.ndarray):
    """Turn and shift that lay points a over points b, and the scale that would fit best."""
    keep = np.ones(len(a), bool)
    for _ in range(4):
        u, v = a - a[keep].mean(axis=0), b - b[keep].mean(axis=0)
        p, stretch, q = np.linalg.svd(v[keep].T @ u[keep])
        turn = p @ np.diag([1, np.linalg.det(p @ q)]) @ q
        off = np.linalg.norm(u @ turn.T - v, axis=1)
        keep = off < 3 * np.median(off) + 1
    shift = b[keep].mean(axis=0) - turn @ a[keep].mean(axis=0)
    return turn, shift, float(stretch.sum() / (u[keep] ** 2).sum())


def compare(bricks: list[Brick], wall: DrawnWall, sheet: tuple[float, float, float]) -> dict:
    """Pairs bricks and joints and lists the differences, measured minus drawn."""
    truth = drawn_bricks(wall)
    places = np.array([[b.x, b.y] for b in truth])
    found = np.array([[b.x, b.y] for b in bricks])
    moved = found + sheet[:2]
    pairs = []
    for limit in (60, 25, 12):  # the measured wall has its own origin and may be turned a little
        gap = np.linalg.norm(moved[:, None] - places[None], axis=2)
        near = gap.argmin(axis=1)
        pairs = [
            (i, j) for i, j in enumerate(near) if gap[i, j] < limit and gap[:, j].argmin() == i
        ]
        turn, shift, grow = lay_over(found[[i for i, _ in pairs]], places[[j for _, j in pairs]])
        moved = found @ turn.T + shift
    match = {bricks[i]: truth[j] for i, j in pairs}
    drawn = {(j.first, j.second): j for j in joints_between(truth)}
    bed, perpend, ghosts = [], [], 0
    for joint in joints_between(bricks):
        key = (match.get(joint.first), match.get(joint.second))
        if key not in drawn:
            ghosts += 1
            continue
        row = (joint.width, drawn[key].width, joint.error)
        (bed if joint.kind == "bed" else perpend).append(row)
    angle = np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))
    size = np.array(
        [
            [a.width - b.width, a.height - b.height, a.angle + angle - b.angle]
            for a, b in match.items()
        ]
    )
    return {
        "bed": np.array(bed).reshape(-1, 3),
        "perpend": np.array(perpend).reshape(-1, 3),
        "place": moved[[i for i, _ in pairs]] - places[[j for _, j in pairs]],
        "size": size,
        "scale": grow,
        "ghost_bricks": len(bricks) - len(pairs),
        "ghost_joints": ghosts,
        "match": match,
    }
