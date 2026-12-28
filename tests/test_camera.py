import numpy as np
import pytest

from brickgauge.camera import Camera, from_sheet, refine
from brickgauge.sheet import ACROSS, CROSSES

SLANTED = Camera((4000, 3000), 3000, (-0.1, 0.2, 0.03), 40.0, -60.0, 1300.0, 0.008)


def test_the_way_to_the_photo_and_back():
    points = np.random.default_rng(1).uniform(-700, 700, (500, 2))
    assert SLANTED.to_wall(SLANTED.to_photo(points)) == pytest.approx(points, abs=1e-6)


def test_the_sheet_alone_tells_where_the_camera_is():
    straight = Camera((4000, 3000), 3000, (-0.1, 0.2, 0.03), 40.0, -60.0, 1300.0)
    seen = from_sheet(straight.to_photo(CROSSES).astype(np.float32), straight.size, 3000)
    assert seen.distance == pytest.approx(1300, abs=2)
    assert seen.turn == pytest.approx(straight.turn, abs=2e-3)


def test_a_wall_with_very_many_joints_can_be_looked_at():
    photo = np.tile(np.arange(400, dtype=np.float32)[None, :, None], (300, 1, 3))
    camera = Camera((400, 300), 400, distance=400.0)
    x = np.linspace(-150, 150, 70000)[:, None]
    seen = camera.look(photo, x, np.zeros((70000, 16)))
    assert seen.shape == (70000, 16, 3)
    assert seen[:, 5, 0] == pytest.approx(x[:, 0] + 199.5, abs=0.06)


def test_a_sheet_printed_too_small_is_put_right_by_its_real_size():
    crosses = SLANTED.to_photo(CROSSES * 0.97).astype(np.float32)
    seen = from_sheet(crosses, SLANTED.size, SLANTED.focal, across=ACROSS * 0.97)
    assert seen.distance == pytest.approx(SLANTED.distance, rel=0.01)


def test_the_courses_correct_a_wrong_focal_length_and_a_lens_that_bends():
    x = np.linspace(-700, 700, 40)
    level = [SLANTED.to_photo(np.c_[x, 0 * x + y]) for y in range(-500, 501, 62)]
    upright = [
        SLANTED.to_photo(np.c_[np.full(6, at), np.linspace(y + 6, y + 56, 6)])
        for i, y in enumerate(range(-500, 440, 62))
        for at in np.arange(-650, 650, 220) + 110 * (i % 2)
    ]
    crosses = SLANTED.to_photo(CROSSES).astype(np.float32)
    guess = from_sheet(crosses, SLANTED.size, SLANTED.focal * 1.04)
    camera = refine(guess, level, upright, crosses, ACROSS, focal_error=0.2)
    places = np.array([[-600.0, -400], [600, -400], [600, 400], [-600, 400]])
    seen = camera.to_wall(SLANTED.to_photo(places))
    sides = np.linalg.norm(seen - np.roll(seen, 1, axis=0), axis=1)
    assert sides == pytest.approx([800, 1200, 800, 1200], rel=1e-3)
