"""A whole wall, measured from the photos that cover it.

Every joint is measured in each photo that shows it, and the results are put together.
"""

import logging
import multiprocessing
import os
import pathlib
from collections import defaultdict
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from brickgauge import photo
from brickgauge.blend import blend, canvas
from brickgauge.camera import Camera
from brickgauge.join import Relief, join
from brickgauge.layout import Page
from brickgauge.measure import CannotMeasure, Measured, measure_from
from brickgauge.sheet import ACROSS
from brickgauge.wall import THICKEST, Brick, counted, joints_between

# The processes of a pool read these when they start, which is after this import. macOS keeps
# large blocks that were freed, some 3 GB in each process. OpenBLAS, the maths library on Linux,
# starts a thread for every processor in each process, and they spend their time waiting.
os.environ.setdefault("MallocLargeCache", "0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

log = logging.getLogger(__name__)

SAME = 20.0  # millimetres; bricks this close in two photos are one
WINDOW = 3  # bricks
MARGIN = 200.0  # millimetres of what is around the wall that its picture shows


def workers(count: int) -> ProcessPoolExecutor:
    """Processes that start afresh. A copy of this one, which has threads, could hang on Linux."""
    afresh = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(count, afresh, initializer=cv2.setNumThreads, initargs=(2,))


def measure_whole(
    files: list[pathlib.Path],
    pool: Executor,
    across: float = ACROSS,
    guesses: list[Camera] | None = None,
) -> tuple[Measured, np.ndarray]:
    """The wall, with the camera of the picture that comes with it."""
    joined = join(files, pool, across, guesses)
    files, cameras, relief = joined.files, joined.cameras, joined.relief
    looks = list(pool.map(_measure, files, cameras, [joined.page] * len(files)))
    parts = [look for look in looks if isinstance(look, Measured)]
    if not parts:
        raise looks[0]
    for file, look in zip(files, looks, strict=True):
        if isinstance(look, CannotMeasure):
            log.warning("%s is in the picture but was not measured. %s", file.name, look)
    corners = np.concatenate([b.corners() for part in parts for b in part.bricks])
    wall = (*(corners.min(axis=0) - MARGIN), *(corners.max(axis=0) + MARGIN))
    whole = canvas(cameras, wall)
    picture = blend(files, cameras, relief, whole, pool)
    return gather(parts, relief, whole), picture


def _measure(file: pathlib.Path, camera: Camera, page: Page) -> Measured | CannotMeasure:
    try:
        return measure_from(photo.to_linear(photo.load(file)[0]), camera, page)
    except CannotMeasure as reason:
        return reason


def gather(parts: list[Measured], relief: Relief, camera: Camera) -> Measured:
    """Makes one brick of the same brick in several photos, and the same of joints."""
    seen = []  # photo, brick, with place and size put right for the relief of the wall
    shares = {}  # real size for each millimetre seen: what stands out is nearer and looks larger
    for k, part in enumerate(parts):
        flat = np.array([[b.x, b.y] for b in part.bricks])
        places = relief.real(part.camera, flat).tolist()
        real = (1 - relief.at(flat) / part.camera.distance).tolist()
        for b, (x, y), share in zip(part.bricks, places, real, strict=True):
            seen.append((k, replace(b, width=b.width * share, height=b.height * share), x, y))
            shares[k, b.course, b.number] = share
    names = _same(np.array([s[2:] for s in seen]))
    looks = defaultdict(list)
    for name, one in zip(names, seen, strict=True):
        looks[name].append(one)
    bricks = _apart({name: _one_brick(some) for name, some in looks.items()}, looks)
    bricks = dict(zip(bricks, counted(list(bricks.values())), strict=True))
    name_of = {(k, b.course, b.number): n for n, (k, b, _, _) in zip(names, seen, strict=True)}
    widths = defaultdict(list)
    for k, part in enumerate(parts):
        for j in part.joints:
            pair = tuple(name_of[k, b.course, b.number] for b in (j.first, j.second))
            share = shares[k, j.first.course, j.first.number]
            widths[pair].append((j.width * share, j.error * share))
    names_by_place = {(b.course, b.number): n for n, b in bricks.items()}
    joints = []
    for joint in joints_between(list(bricks.values())):
        pair = tuple(names_by_place[b.course, b.number] for b in (joint.first, joint.second))
        if pair in widths:
            width, error = _mean(np.array(widths[pair]))
            joints.append(replace(joint, width=width, error=error))
    bricks = sorted(bricks.values(), key=lambda b: (b.course, b.x))
    return Measured(bricks, joints, camera, _missing(bricks))


def _missing(bricks: list[Brick]) -> int:
    """Bricks that no photo measured, from the gaps they leave in their course.

    A gap wider than WINDOW bricks is taken for a window or a door.
    """
    courses = defaultdict(list)
    for b in bricks:
        courses[b.course].append(b)
    joint = np.median([0.0] + [j.width for j in joints_between(bricks) if j.kind == "perpend"])
    usual = np.median([b.width for b in bricks]) + joint
    missing = 0
    for row in courses.values():
        for a, b in pairwise(sorted(row, key=lambda b: b.x)):
            gap = (b.x - b.width / 2) - (a.x + a.width / 2) - joint
            if THICKEST < gap < WINDOW * usual:
                missing += max(1, round(gap / usual))
    return missing


def _mean(values: np.ndarray) -> tuple[float, float]:
    """Mean of (value, error) rows, the better ones counting for more.

    The error stays that of one photo: light and dirt mislead all photos of a joint alike.
    """
    value, error = values.T
    weight = 1 / error**2 / (1 / error**2).sum()
    return float(weight @ value), float(weight @ error)


def _same(places: np.ndarray) -> np.ndarray:
    """A name for each brick, the same for those at the same place."""
    pairs = cKDTree(places).query_pairs(SAME, output_type="ndarray")
    near = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(places),) * 2)
    return connected_components(near, directed=False)[1]


def _apart(bricks: dict[int, Brick], looks: dict[int, list]) -> dict[int, Brick]:
    """Without bricks that lie on another one: a photo may see a joint where there is none.

    What most photos show stays.
    """
    names = sorted(bricks, key=lambda n: (-len(looks[n]), max(bricks[n].errors)))
    places = np.array([[bricks[n].x, bricks[n].y] for n in names])
    sizes = np.array([[bricks[n].width, bricks[n].height] for n in names])
    one, other = cKDTree(places).query_pairs(sizes[:, 0].max(), output_type="ndarray").T
    room = (sizes[one] + sizes[other]) / 2 - SAME
    over = (np.abs(places[one] - places[other]) < room).all(axis=1)
    gone = set()
    for better, worse in sorted(zip(one[over].tolist(), other[over].tolist(), strict=True)):
        if better not in gone:
            gone.add(worse)
    return {n: bricks[n] for i, n in enumerate(names) if i not in gone}


def _one_brick(looks: list) -> Brick:
    """The mean of what several photos say of one brick, the better ones counting for more."""
    weight = np.array([1 / (0.1 + max(b.errors)) ** 2 for _, b, _, _ in looks])
    weight /= weight.sum()

    def mean(values):
        return float(weight @ np.array(list(values)))

    return Brick(
        0,
        0,
        mean(x for _, _, x, _ in looks),
        mean(y for _, _, _, y in looks),
        mean(b.width for _, b, _, _ in looks),
        mean(b.height for _, b, _, _ in looks),
        mean(b.angle for _, b, _, _ in looks),
        tuple(mean(b.errors[side] for _, b, _, _ in looks) for side in range(4)),
    )
