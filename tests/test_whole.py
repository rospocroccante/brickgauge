"""The bricks and joints of several photos, put together."""

import pathlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from brickgauge import whole as whole_module
from brickgauge.camera import Camera
from brickgauge.join import Relief
from brickgauge.measure import CannotMeasure, Measured
from brickgauge.wall import Brick, joints_between
from brickgauge.whole import gather, measure_whole
from sim.compare import compare
from tests.whole_wall import ENDS, SHEET, photos, pool

FLAT = Relief(-3000.0, -3000.0, np.zeros((21, 21)))
CAMERA = Camera((4000, 3000), 2773.5, distance=2000.0)


def seen(courses: range, columns: range, without=(), noise=0.0, seed=0) -> Measured:
    """Bricks of 210 x 50 with joints of 10, as one photo has them: courses counted from 1."""
    rng = np.random.default_rng(seed)
    bricks = [
        Brick(
            course - courses[0] + 1,
            number + 1,
            220.0 * column + rng.normal(0, noise),
            60.0 * course + rng.normal(0, noise),
            210.0,
            50.0,
            0.0,
            (0.2, 0.2, 0.2, 0.2),
        )
        for course in courses
        for number, column in enumerate(columns)
        if (course, column) not in without
    ]
    return Measured(bricks, joints_between(bricks), CAMERA, 0)


def test_bricks_of_several_photos_are_counted_once():
    parts = [
        seen(range(0, 8), range(0, 6), noise=0.5),
        seen(range(3, 12), range(3, 9), noise=0.5, seed=1),
    ]
    wall = gather(parts, FLAT, CAMERA)
    assert len(wall.bricks) == 8 * 6 + 9 * 6 - 5 * 3
    assert {b.course for b in wall.bricks} == set(range(1, 13))
    for b in wall.bricks:
        assert b.course == round(b.y / 60) + 1


def test_a_photo_that_misses_a_course_does_not_shift_those_below():
    parts = [seen(range(0, 9), range(0, 6)), seen(range(1, 9), range(4, 9))]
    fewer = [replace(b, course=b.course - (b.course > 4)) for b in parts[1].bricks if b.course != 4]
    parts[1] = replace(parts[1], bricks=fewer, joints=joints_between(fewer))
    for b in gather(parts, FLAT, CAMERA).bricks:
        assert b.course == round(b.y / 60) + 1


def test_the_better_measurement_counts_for_more():
    good, poor = seen(range(5), range(4)), seen(range(5), range(4))
    good = replace(good, joints=[replace(j, width=10.0, error=0.1) for j in good.joints])
    poor = replace(poor, joints=[replace(j, width=12.0, error=1.0) for j in poor.joints])
    widths = [j.width for j in gather([good, poor], FLAT, CAMERA).joints]
    assert np.allclose(widths, 10, atol=0.1)


def test_most_photos_decide_whether_a_brick_is_one_or_two():
    whole = seen(range(5), range(4))
    brick = next(b for b in whole.bricks if (b.course, b.number) == (3, 2))
    halves = [
        replace(brick, x=brick.x - 55, width=100.0),
        replace(brick, x=brick.x + 55, width=100.0, number=9),
    ]
    bricks = [b for b in whole.bricks if b != brick] + halves
    divided = replace(whole, bricks=bricks, joints=joints_between(bricks))
    assert len(gather([divided, whole, whole], FLAT, CAMERA).bricks) == 20
    assert len(gather([whole, divided, divided], FLAT, CAMERA).bricks) == 21


def test_photos_on_both_sides_of_a_window_keep_their_bricks():
    parts = [seen(range(0, 9), range(0, 5)), seen(range(2, 11), range(9, 14))]
    wall = gather(parts, FLAT, CAMERA)
    assert len(wall.bricks) == 90
    for b in wall.bricks:
        assert b.course == round(b.y / 60) + 1


def test_bricks_that_no_photo_measured_are_counted():
    missing = {(4, 3), (4, 4), (6, 2)}
    parts = [seen(range(0, 9), range(0, 7), missing), seen(range(2, 9), range(2, 9), missing)]
    assert gather(parts, FLAT, CAMERA).left_out == 3


def test_what_stands_out_is_nearer_and_not_larger():
    out = replace(FLAT, out=np.full((21, 21), 100.0))  # the camera is at 2000
    flat, nearer = (gather([seen(range(5), range(4))], r, CAMERA) for r in (FLAT, out))
    for name in ("bricks", "joints"):
        seen_so, real = ([one.width for one in getattr(w, name)] for w in (flat, nearer))
        assert real == pytest.approx(0.95 * np.array(seen_so))


def test_a_photo_that_was_not_measured_is_named(monkeypatch, caplog):
    looks = {"a.jpg": seen(range(5), range(4)), "b.jpg": CannotMeasure("Go nearer.")}
    files = [pathlib.Path(name) for name in looks]
    joined = SimpleNamespace(files=files, cameras=[CAMERA] * 2, relief=FLAT, page=None)
    monkeypatch.setattr(whole_module, "join", lambda *_: joined)
    monkeypatch.setattr(whole_module, "_measure", lambda file, *_: looks[file.name])
    monkeypatch.setattr(whole_module, "blend", lambda *_: None)
    wall, _ = measure_whole(files, ThreadPoolExecutor(1))
    assert len(wall.bricks) == 20
    assert "b.jpg is in the picture but was not measured. Go nearer." in caplog.text


def test_photos_from_too_far_away_say_so(monkeypatch):
    far = replace(CAMERA, distance=5000.0)
    joined = SimpleNamespace(files=[None], cameras=[far], relief=FLAT, page=None)
    monkeypatch.setattr(whole_module, "join", lambda *_: joined)
    monkeypatch.setattr(
        whole_module.photo, "load", lambda _: (np.zeros((30, 40, 3), "uint8"), None)
    )
    with pytest.raises(CannotMeasure, match="Go nearer"):
        measure_whole([None], ThreadPoolExecutor(1))


RIGHT = 700.0  # what the four photos on the left show of the drawn wall


@pytest.fixture(scope="module")
def whole():
    places = photos().places
    left = [f for f, p in zip(photos().files, places, strict=True) if p.x < 400]
    assert len(left) == 4
    return measure_whole(left, pool())


def test_a_wall_from_its_photos(whole):
    wall, picture = whole
    drawn = photos().painted.wall
    result = compare(wall.bricks, drawn, SHEET, wall.joints)
    b = drawn.boxes
    inside = (
        (b[:, 0] - b[:, 2] / 2 > ENDS[0])
        & (b[:, 0] + b[:, 2] / 2 < RIGHT)
        & (b[:, 1] - b[:, 3] / 2 > ENDS[2])
        & (b[:, 1] + b[:, 3] / 2 < ENDS[3])
    )
    assert len(wall.bricks) > 0.8 * inside.sum()
    assert result["ghost_bricks"] <= 2
    joints = np.concatenate([result["bed"], result["perpend"]])
    off = np.abs(joints[:, 0] - joints[:, 1])
    assert np.median(off) < 0.8
    assert np.mean(off < 2 * joints[:, 2]) > 0.9
    # The picture ends a little beyond the bricks, and has the measured ones where they are.
    x, y = wall.camera.to_photo(np.array([[b.x, b.y] for b in wall.bricks])).T
    assert x.min() > 0 and y.min() > 0
    assert x.max() < picture.shape[1] and y.max() < picture.shape[0]
