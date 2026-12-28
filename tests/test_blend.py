"""One picture from several: painted flat walls, so that the right picture is known."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image

from brickgauge.blend import blend, canvas
from brickgauge.camera import Camera
from brickgauge.join import Relief
from brickgauge.photo import encode
from tests.whole_wall import pool

SIZE = (900, 675)
PLACES = [(-450, -150), (0, -160), (450, -150), (-440, 150), (10, 140), (450, 160)]


def painted(bricks=(0.30, 0.11, 0.07)) -> np.ndarray:
    """A wall of 2400 x 1600 mm in linear light, one pixel per millimetre, from its middle."""
    rng = np.random.default_rng(3)
    wall = np.full((1600, 2400, 3), (0.45, 0.42, 0.36), np.float32)
    for row, top in enumerate(range(0, 1600, 75)):
        for left in range(-110 * (row % 2), 2400, 220):
            colour = np.array(bricks) * rng.normal(1, 0.15)
            wall[top : top + 63, max(left, 0) : left + 210] = colour
    return cv2.GaussianBlur(wall, (0, 0), 1.2)


def shoot(wall, folder, k: int, light=(1.0, 1.0, 1.0), blur=0.0, place=None) -> tuple:
    x, y = place or PLACES[k]
    turn = tuple(np.radians(np.random.default_rng(k).normal(0, 1.0, 3)))
    camera = Camera(SIZE, 620.0, turn, x, y, 900.0)
    across, down = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    at = camera.to_wall(np.stack([across, down], axis=-1).reshape(-1, 2).astype(float))
    at = (at + [1199.5, 799.5]).reshape(SIZE[1], SIZE[0], 2).astype(np.float32)
    seen = cv2.remap(wall, at[..., 0], at[..., 1], cv2.INTER_LINEAR)
    away = np.hypot(across - SIZE[0] / 2, down - SIZE[1] / 2) / (SIZE[0] / 2)
    seen = seen * np.array(light) * (1 - 0.15 * away**2)[..., None]
    if blur:
        seen = cv2.GaussianBlur(seen, (0, 0), blur)
    picture = np.clip(encode(seen) * 255 + 0.5, 0, 255).astype(np.uint8)
    path = folder / f"{k}.png"
    Image.fromarray(picture).save(path)
    return path, camera


def shown(photos) -> tuple[np.ndarray, Camera]:
    files, cameras = map(list, zip(*photos, strict=True))
    whole = canvas(cameras)
    return blend(files, cameras, Relief.flat(cameras), whole, pool()), whole


def against(wall, picture, whole) -> np.ndarray:
    """What the picture makes of the wall: the ratio of light, away from the borders."""
    across, down = np.meshgrid(np.arange(-800, 800, 4.0), np.arange(-400, 400, 4.0))
    at = whole.to_photo(np.stack([across, down], axis=-1).reshape(-1, 2)).astype(np.float32)
    got = cv2.remap(picture, at.reshape(*across.shape, 2), None, cv2.INTER_LINEAR) / 255
    real = encode(wall)[(down + 799.5).astype(int), (across + 1199.5).astype(int)]
    return got - real


@pytest.fixture(scope="module")
def wall():
    return painted()


def test_changes_of_light_between_photos_leave_no_seam(wall, tmp_path):
    lights = [
        (1, 1, 1),
        (1.4, 1.3, 1.2),
        (0.7, 0.75, 0.8),
        (1.2, 1.2, 1.3),
        (0.8, 0.8, 0.7),
        (1, 1, 1),
    ]
    picture, whole = shown([shoot(wall, tmp_path, k, light) for k, light in enumerate(lights)])
    off = against(wall, picture, whole)
    broad = cv2.blur(off, (41, 41))[20:-20, 20:-20]
    # One shade over the whole wall may remain: nothing tells what the light really was.
    y, x = np.mgrid[-1 : 1 : broad.shape[0] * 1j, -1 : 1 : broad.shape[1] * 1j]
    terms = np.stack([np.ones_like(x), x, y], axis=-1).reshape(-1, 3)
    left = broad.reshape(-1, 3)
    left = left - terms @ np.linalg.lstsq(terms, left, rcond=None)[0]
    assert np.abs(left).max() < 0.03
    assert np.median(np.abs(off - np.median(off, axis=(0, 1)))) < 0.03


def test_pale_mortar_burnt_out_in_one_photo_is_not_grey(tmp_path):
    wall = painted(bricks=(0.14, 0.08, 0.06))
    lights = [(1.0, 1.0, 1.0)] * 5 + [(3.5, 3.5, 3.5)]  # bricks reach a half
    picture, whole = shown([shoot(wall, tmp_path, k, light) for k, light in enumerate(lights)])

    def mortar(x):  # around a place that one photo alone shows
        at = whole.to_photo(np.array([[x, 430.0]]))[0].astype(int)
        part = picture[at[1] - 50 : at[1] + 50, at[0] - 110 : at[0] + 110].reshape(-1, 3)
        return np.percentile(part, 95, axis=0)

    assert np.abs(mortar(850.0) - mortar(-850.0)).max() < 10


def test_bricks_burnt_out_in_their_red_alone_do_not_glow(tmp_path):
    wall = painted(bricks=(0.36, 0.11, 0.07))
    lights = [(1.0, 1.0, 1.0)] * 5 + [(3.4, 3.4, 3.4)]
    picture, whole = shown([shoot(wall, tmp_path, k, light) for k, light in enumerate(lights)])

    def reddest(x):  # around a place that one photo alone shows
        at = whole.to_photo(np.array([[x, 430.0]]))[0].astype(int)
        part = picture[at[1] - 50 : at[1] + 50, at[0] - 110 : at[0] + 110].astype(float)
        return np.percentile(part[..., 0] - part[..., 1], 95)

    assert reddest(850.0) < reddest(-850.0) + 3


def test_a_sharp_photo_goes_before_a_blurred_one(wall, tmp_path):
    photos = [shoot(wall, tmp_path, k, blur=4.0 if k == 4 else 0.0) for k in range(6)]
    picture, whole = shown(photos)
    sharp, _ = shown([p for k, p in enumerate(photos) if k != 4])
    x, y = np.round(whole.to_photo(np.array([[0.0, 100.0]]))[0]).astype(int)

    def detail(one):
        grey = one[y - 100 : y + 100, x - 100 : x + 100].mean(axis=2)
        return np.abs(np.diff(grey, axis=0)).mean()

    assert detail(picture) > 0.8 * detail(sharp)


def test_white_where_no_photo_looks(wall, tmp_path):
    picture, whole = shown([shoot(wall, tmp_path, k) for k in (0, 5)])
    x, y = np.round(whole.to_photo(np.array([[1050.0, -450.0]]))[0]).astype(int)
    assert (picture[y, x] == 255).all()


def test_the_picture_shows_the_wall_and_stays_within_its_limit(monkeypatch):
    cameras = [Camera(SIZE, 620.0, x=x, distance=900.0) for x in (0.0, 5000.0)]
    whole = canvas(cameras, wall=(-300, -200, 5300, 200))
    left, right, top, bottom = whole.bounds()
    assert (left, top, right, bottom) == pytest.approx((-300, -200, 5300, 200), abs=70)
    monkeypatch.setattr("brickgauge.blend.LARGEST", 1e6)
    small = canvas([replace(c) for c in cameras])
    assert np.prod(small.size) < 1.15e6


def test_the_picture_is_no_finer_than_the_photos():
    cameras = [Camera(SIZE, 620.0, x=x, distance=4000.0) for x in (0.0, 900.0)]
    assert canvas(cameras).scale == pytest.approx(620 / 4000)


def test_a_photo_that_gives_much_is_laid_in_pieces(wall, tmp_path, monkeypatch):
    photos = [shoot(wall, tmp_path, k) for k in range(6)]
    picture, _ = shown(photos)
    monkeypatch.setattr("brickgauge.blend.PIECE", 3)
    pieces, _ = shown(photos)
    assert np.abs(picture.astype(int) - pieces).max() <= 2


def test_what_stands_before_the_wall_is_cut_and_not_smudged(wall, tmp_path):
    walls = []
    for down in (0, 90):  # a gutter with a pale roof above it: each photo sees it elsewhere
        walls.append(wall.copy())
        walls[-1][: 560 + down] = 0.8
        walls[-1][560 + down : 680 + down] = 0.02
    picture, whole = shown([shoot(walls[k % 2], tmp_path, k) for k in range(6)])
    off = [np.abs(against(w, picture, whole)).max(axis=2) for w in walls]
    neither = (np.minimum(*off) > 0.2)[:80]  # down to the lower end of the lower gutter
    neither = cv2.erode(neither.astype(np.uint8), np.ones((3, 3)))  # but for the drawn edges
    assert neither.mean() < 0.001


def test_plants_before_the_wall_do_not_colour_it(wall, tmp_path):
    photos = []
    for k, x in enumerate(np.linspace(-550, 550, 8)):
        seen = wall.copy()
        for plant in range(-1500, 1800, 700):  # half as far away, so it moves on the wall
            left = max(0, int(1200 + 2 * plant - x))
            seen[900:1500, left : left + 500] = (0.05, 0.16, 0.02)
        photos.append(shoot(seen, tmp_path, k, place=(x, 0.0)))
    off = against(wall, *shown(photos))[:80]
    ends = [np.median(off[:, part], axis=(0, 1)) for part in (np.s_[:60], np.s_[-60:])]
    assert np.abs(ends[0] - ends[1]).max() < 0.02


def test_a_burnt_out_sky_turns_neither_yellow_nor_green(wall, tmp_path):
    photos = []
    for k, light in enumerate([(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (0.7, 0.7, 0.7)]):
        seen = wall.copy()
        seen[:600] = (0.7, 1.1, 3.0)
        for tree in range(0, 2400, 500):  # far behind, so each photo sees it elsewhere
            seen[:600, tree + 120 * k : tree + 120 * k + 150] = (0.10, 0.16, 0.03)
        photos.append(shoot(seen, tmp_path, k, light))
    picture, whole = shown(photos)
    x, y = np.round(whole.to_photo(np.array([[[-900.0, -550.0], [900.0, -250.0]]])[0])).T
    sky = picture[int(y[0]) : int(y[1]), int(x[0]) : int(x[1])].astype(int)
    sky = sky[sky.min(axis=2) > 150]
    assert np.percentile(sky[:, :2].max(axis=1) - sky[:, 2], 95) < 10
