import numpy as np
import pytest

from brickgauge.wall import Brick, find_faults, joints_between, straight_line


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
    from dataclasses import replace

    return [replace(b, **new) if (b.course, b.number) == at else b for b in bricks]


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


def test_a_wild_point_does_not_move_the_line():
    x = np.arange(20.0)
    y = 3 + 0.5 * x
    y[4] += 40
    middle, slope, error = straight_line(x, y)
    assert middle == pytest.approx(3 + 0.5 * x.mean(), abs=0.01)
    assert slope == pytest.approx(0.5, abs=0.001)
    assert error < 0.05
