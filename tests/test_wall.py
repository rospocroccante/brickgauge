from dataclasses import replace

import numpy as np
import pytest

from brickgauge.wall import Brick, counted, find_faults, joints_between, straight_line


def courses(bed=12.0, perpend=10.0, rows=3, length=210.0, height=50.0) -> list[Brick]:
    return [
        Brick(
            row + 1,
            n + 1,
            n * (length + perpend) + (row % 2) * (length + perpend) / 2,
            row * (height + bed),
            length,
            height,
            0.0,
        )
        for row in range(rows)
        for n in range(6)
    ]


def changed(bricks, at, **new):
    return [replace(b, **new) if (b.course, b.number) == at else b for b in bricks]


def without_numbers(bricks: list[Brick]) -> list[Brick]:
    return [replace(b, course=0, number=0) for b in bricks]


def test_bricks_are_counted_from_the_top_and_from_the_left():
    order = np.random.default_rng(0).permutation(18)
    bricks = [courses()[k] for k in order]
    assert counted(without_numbers(bricks)) == bricks


def test_a_course_that_was_not_measured_is_counted():
    bricks = [b for b in courses(rows=6) if b.course not in (3, 4)]
    assert counted(without_numbers(bricks)) == bricks


def test_a_course_that_sinks_by_more_than_its_height_keeps_its_number():
    bricks = [
        replace(b, x=b.x + 1320 * k, y=b.y + 0.008 * (b.x + 1320 * k), number=b.number + 6 * k)
        for k in range(9)
        for b in courses()
    ]
    first_ends = max(b.y for b in bricks if b.course == 1)
    assert first_ends > min(b.y for b in bricks if b.course == 2) + 20
    assert counted(without_numbers(bricks)) == bricks


def test_a_band_as_high_as_two_courses_and_a_half_does_not_split_the_count():
    rng = np.random.default_rng(0)
    bricks = [
        replace(b, y=b.y + 1.5 * 62 * (b.course > 3) + rng.normal(0, 3)) for b in courses(rows=6)
    ]
    pairs = {(b.course, c.course) for b, c in zip(bricks, counted(bricks), strict=True)}
    assert len(pairs) == 6  # each course has one number, whichever it is
    assert len({c for _, c in pairs}) == 6


def test_one_brick_or_one_course_can_be_counted():
    row = courses(rows=1)
    assert counted(without_numbers(row[:1])) == row[:1]
    assert counted(without_numbers(row[:2])) == row[:2]
    assert counted(without_numbers(row)) == row


def test_joints_are_the_gaps_between_the_bricks():
    joints = joints_between(courses())
    assert [j.width for j in joints if j.kind == "bed"] == pytest.approx([12.0] * 22)
    assert [j.width for j in joints if j.kind == "perpend"] == pytest.approx([10.0] * 15)


def test_no_joint_is_reported_across_a_brick_that_was_not_measured():
    bricks = [b for b in courses() if (b.course, b.number) != (2, 3)]
    widths = [j.width for j in joints_between(bricks)]
    assert max(widths) == pytest.approx(12.0)


def test_a_brick_that_hangs_low_is_a_fault_and_its_neighbours_are_not():
    bricks = changed(courses(), (2, 3), y=62.0 + 5)
    (fault,) = find_faults(bricks, 3.0)
    assert (fault.brick.course, fault.brick.number) == (2, 3)
    assert fault.what == "too low"
    assert fault.amount == pytest.approx(5, abs=0.1)


def test_a_leaning_brick_is_a_fault():
    bricks = changed(courses(), (2, 4), angle=-1.5)
    (fault,) = find_faults(bricks, 3.0)
    assert fault.what == "left end low"
    assert fault.amount == pytest.approx(210 * np.sin(np.radians(1.5)), abs=0.1)


def test_a_course_that_climbs_is_not_full_of_faults():
    slope = np.radians(1.5)
    bricks = [
        Brick(b.course, b.number, b.x, b.y + np.tan(slope) * b.x, b.width, b.height, 1.5)
        for b in courses()
    ]
    assert find_faults(bricks, 3.0) == []


def test_a_long_course_that_rises_and_falls_hides_no_fault():
    """5 mm up and down over 4 m is how walls are; 5 mm from one brick to the next is not."""
    bricks = [
        Brick(1, n, 220.0 * n, 5 * np.sin(2 * np.pi * 220 * n / 4000), 210.0, 50.0, 0.0)
        for n in range(1, 37)
    ]
    assert find_faults(bricks, 3.0) == []
    low = replace(bricks[17], y=bricks[17].y + 5)
    (fault,) = find_faults([*bricks[:17], low, *bricks[18:]], 3.0)
    assert fault.brick == low


def test_a_wild_point_does_not_move_the_line():
    x = np.arange(20.0)
    y = 3 + 0.5 * x
    y[4] += 40
    height, slope, error = straight_line(x, y)
    assert height == pytest.approx(3, abs=0.01)
    assert slope == pytest.approx(0.5, abs=0.001)
    assert error < 0.05
