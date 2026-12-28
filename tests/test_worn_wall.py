"""Drawn walls with what old walls have: pale streaks and broken corners."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter

from brickgauge import layout, measure
from brickgauge.camera import Camera
from brickgauge.wall import Brick

BRICK, MORTAR = np.array([0.30, 0.11, 0.07]), np.array([0.42, 0.40, 0.36])
LENGTH, HEIGHT, JOINT = 210, 60, 12
ROWS, COLUMNS = 9, 6
SIZE, SCALE = (1800, 900), 1.4  # pixels, and pixels per millimetre
CAMERA = Camera(SIZE, focal=2000.0, distance=2000.0 / SCALE)
NO_PAGE = layout.Page(np.array([1e6, 1e6]), np.array([1.0, 0.0]), 1.0)


def bricks() -> np.ndarray:
    """Left end and top of every brick, in millimetres."""
    return np.array(
        [
            (
                (n + row % 2 / 2 - COLUMNS / 2) * (LENGTH + JOINT),
                (row - ROWS / 2) * (HEIGHT + JOINT),
            )
            for row in range(ROWS)
            for n in range(-1, COLUMNS)
        ]
    )


def photo(wear, every: int) -> np.ndarray:
    """The wall in linear light, with wear on one brick in `every`."""
    rng = np.random.default_rng(4)
    places = np.stack(np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1])), axis=-1)
    x, y = np.moveaxis(CAMERA.to_wall(places.reshape(-1, 2)).reshape(places.shape), -1, 0)
    light = np.ones((*x.shape, 1)) * MORTAR
    for left, top in bricks():
        inside = (x > left) & (x < left + LENGTH) & (y > top) & (y < top + HEIGHT)
        light[inside] = BRICK * rng.uniform(0.85, 1.15)
    for left, top in bricks()[::every]:
        wear(light, x - left, y - top)
    light *= 1 + 0.6 * gaussian_filter(rng.normal(size=x.shape), 1.5)[..., None]
    return gaussian_filter(light, (0.8, 0.8, 0)) + rng.normal(0, 0.006, light.shape)


def streaks(light, x, y):
    """Two narrow pale streaks over part of the height."""
    for k in range(2):
        here = (np.abs(x - 60 - 45 * k) < 3) & (y > 6 * k) & (y < 6 * k + 0.6 * HEIGHT)
        light[here] = 0.6 * MORTAR + 0.4 * BRICK


def broken_corner(light, x, y):
    """The lower half of the left end is missing, 5 to 19 mm deep."""
    deep = 5 + 14 * ((np.floor(y / 5) * 0.37) % 1)
    light[(x > -1) & (x < deep) & (y > 0.45 * HEIGHT) & (y < HEIGHT)] = MORTAR


def compared(light: np.ndarray) -> tuple[float, int]:
    """Share of the bricks in view that were measured, and how many measured ones do not exist."""
    drawn = bricks()
    found = measure.measure_from(light.astype(np.float32), CAMERA, NO_PAGE).bricks
    ends = np.array([(b.x - b.width / 2, b.x + b.width / 2, b.y - b.height / 2) for b in found])
    there = np.column_stack([drawn[:, 0], drawn[:, 0] + LENGTH, drawn[:, 1]])
    same = (np.abs(ends[:, None] - there) < 3).all(axis=2)
    right, bottom = np.array(SIZE) / SCALE / 2
    in_view = (np.abs(drawn[:, 0] + LENGTH / 2) < right - 130) & (
        np.abs(drawn[:, 1] + 30) < bottom - 60
    )
    return same.any(axis=0)[in_view].mean(), int((~same.any(axis=1)).sum())


def test_a_pale_streak_is_not_a_joint():
    share, ghosts = compared(photo(streaks, every=2))
    assert share > 0.95
    assert ghosts == 0


def test_a_broken_corner_does_not_hide_the_brick():
    share, ghosts = compared(photo(broken_corner, every=1))
    assert share > 0.95
    assert ghosts == 0


def test_a_slow_change_of_light_is_no_rhythm():
    y = np.arange(600.0)[:, None]
    assert layout.rhythm(np.sin(y / 27) + 0.3 * np.sin(y / 4)) == 0


def test_a_brick_found_twice_counts_once():
    sure = Brick(0, 0, 0.0, 0.0, 210.0, 60.0, 0.0, (0.2, 0.2, 0.2, 0.2))
    unsure = replace(sure, x=12.0, width=230.0, errors=(0.2, 1.0, 0.2, 0.2))
    beside = replace(sure, x=222.0)
    assert measure._apart([unsure, sure, beside]) == [sure, beside]
