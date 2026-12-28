"""The cameras of several photos, and how far the wall stands out."""

import tracemalloc
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image

from brickgauge.camera import Camera
from brickgauge.join import (
    CannotJoin,
    Tie,
    View,
    _agreed,
    _flat,
    _lean,
    _look_over,
    _tie,
    join,
    settle,
)
from brickgauge.layout import Page, turned
from brickgauge.photo import to_linear
from brickgauge.sheet import CROSSES, find_crosses
from sim import photo, survey, video
from tests.whole_wall import SHEET, SMALL, photos, pool, save

HUNG = Page.on(CROSSES - CROSSES.mean(axis=0), 150.0)
PLACES = np.stack(np.meshgrid(np.linspace(60, 1139, 9), np.linspace(60, 839, 7)), -1)


def errors(files, joined) -> np.ndarray:
    """By how many millimetres points of the wall are misplaced, in all photos of `files`."""
    drawn = photos()
    off = []
    for file, camera in zip(joined.files, joined.cameras, strict=True):
        k = files.index(file)
        pixels = PLACES.reshape(-1, 2)
        real = drawn.real(k, pixels)
        inside = np.abs(real + SHEET[:2] - [0, -100]).max(axis=1) < 2000
        found = joined.relief.real(camera, camera.to_wall(pixels))
        off.append(np.linalg.norm(found - real, axis=1)[inside])
    return np.concatenate(off)


def patched(k: int, folder, colour=(140, 90, 70)):
    """Photo `k` with the sheet painted over."""
    picture = np.asarray(Image.open(photos().files[k])).copy()
    crosses = find_crosses(to_linear(picture))
    if crosses is None:
        return photos().files[k]
    middle = crosses.mean(axis=0)
    cover = np.round(middle + (crosses - middle) * 1.8).astype(np.int32)
    return save(cv2.fillPoly(picture, [cover], colour), folder / f"covered{k}.jpg")


def blotches() -> np.ndarray:
    """A picture of no wall at all."""
    noise = np.random.default_rng(0).integers(0, 255, (150, 200, 3), np.uint8)
    return cv2.resize(noise, SMALL.size, interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def whole():
    return join(photos().files, pool())


def test_points_of_the_wall_are_placed_to_a_millimetre_or_two(whole):
    assert len(whole.files) == len(photos().files)
    off = errors(photos().files, whole)
    assert np.median(off) < 1.5
    assert np.percentile(off, 95) < 4


def test_the_relief_follows_the_wall(whole):
    x, y = np.meshgrid(np.linspace(-1500, 1500, 11), np.linspace(-800, 600, 7))
    places = np.stack([x.ravel(), y.ravel()], axis=-1)
    drawn = photos().out(places)
    found = whole.relief.at(places - SHEET[:2])
    assert np.corrcoef(drawn, found)[0, 1] > 0.7


def test_any_order_one_sheet_and_a_photo_of_something_else(tmp_path, caplog):
    covered = [patched(k, tmp_path) for k in range(6)]
    showing = [k for k in range(6) if covered[k] != photos().files[k]]
    assert len(showing) > 1
    covered[showing[0]] = photos().files[showing[0]]
    other = save(blotches(), tmp_path / "other.jpg")
    joined = join([covered[3], covered[0], other, *(covered[k] for k in (5, 2, 4, 1))], pool())
    assert len(joined.files) == 6 and other not in joined.files
    assert "other.jpg" in caplog.text
    assert np.median(errors(covered, joined)) < 2


def test_guesses_may_be_wrong_by_150_mm():
    rng = np.random.default_rng(0)
    guesses = [
        Camera(
            SMALL.size,
            SMALL.focal,
            x=p.x - SHEET[0] + rng.choice([-150, 150]),
            y=p.y - SHEET[1] + rng.choice([-150, 150]),
            distance=p.distance,
        )
        for p in photos().places
    ]
    assert np.median(errors(photos().files, join(photos().files, pool(), guesses=guesses))) < 1.5


def test_another_wall_with_a_sheet_of_its_own_is_left_out(tmp_path):
    seen = [np.asarray(Image.open(f)) for f in photos().files]
    picture, crosses = next((p, c) for p in seen if (c := find_crosses(to_linear(p))) is not None)
    margin = np.ptp(crosses[:, 0]) * 0.4
    left, top = (crosses.min(axis=0) - margin).astype(int)
    right, bottom = (crosses.max(axis=0) + margin).astype(int)
    other = blotches()
    other[top:bottom, left:right] = picture[top:bottom, left:right]
    other = save(other, tmp_path / "other.jpg")
    assert other not in join([other, *photos().files], pool()).files


def test_a_gap_between_the_photos_is_refused(tmp_path):
    files = []
    for k, place in enumerate(photos().places):
        picture = np.asarray(Image.open(photos().files[k])).copy()
        # The left photos end just right of the sheet, the right ones begin well after it.
        edge = round(SMALL.size[0] * (0.78 if place.x < 0 else 0.25))
        picture[:, slice(edge, None) if place.x < 0 else slice(edge)] = 128
        if abs(place.x) > 400:
            files.append(save(picture, tmp_path / f"{k}.jpg"))
    assert len(files) == 4
    with pytest.raises(CannotJoin, match="do not hang together"):
        join(files, pool())


def test_no_sheet_no_wall(tmp_path):
    files = [patched(k, tmp_path) for k in range(6)]
    with pytest.raises(CannotJoin, match="sheet"):
        join(files, pool())


def test_two_photos_that_fit_one_course_off_are_not_believed():
    cameras = {k: Camera((1200, 900), 832.0, x=600.0 * k, distance=1500.0) for k in range(3)}
    spots = np.stack(np.meshgrid(np.linspace(100, 400, 8), np.linspace(-500, 500, 8)), -1)

    def tie(i, j, wrong=0.0):
        seen = spots.reshape(-1, 2) + [300.0 * (i + j - 1), 0]
        return Tie(i, j, cameras[i].to_photo(seen), cameras[j].to_photo(seen + [0, wrong]))

    printed = CROSSES - CROSSES.mean(axis=0)
    ties = [tie(0, 1), tie(1, 2), tie(0, 2, wrong=62.0)]
    sheets = {0: cameras[0].to_photo(printed)}
    settled, _ = _agreed(cameras, ties, sheets, printed, 0.02, 3.0, steps=False)
    assert settled[2].x == pytest.approx(1200, abs=1)
    assert settled[2].y == pytest.approx(0, abs=1)


def test_grass_does_not_take_all_the_marks(tmp_path):
    rng = np.random.default_rng(0)
    grass, wall = (rng.integers(0, 255, (600, 400), np.uint8) for _ in range(2))
    wall = (120 + (wall - 127.0) * 0.3).astype(np.uint8)
    both = cv2.resize(np.hstack([grass, wall]), (1600, 1200), interpolation=cv2.INTER_CUBIC)
    spots = _look_over(save(np.dstack([both] * 3), tmp_path / "x.jpg")).spots
    assert np.mean(spots[:, 0] > 800) > 0.25


def taken(place: survey.Place, folder) -> tuple:
    """A photo of the drawn wall from any place, and its camera."""
    shot, at = survey.aim(SMALL, place)
    seen = photo.photograph(photos().painted, shot, np.random.default_rng(0), at)
    camera = video.camera(place, SMALL.size, SMALL.focal / SMALL.size[0])
    return save(seen, folder / "taken.jpg"), camera


def test_a_photo_counts_only_where_it_is_not_too_slanted(tmp_path):
    file, camera = taken(survey.Place(-1500.0, 0.0, 1300.0, yaw=-42.0), tmp_path)
    joined = join([*photos().files[:3], file], pool())
    found = joined.cameras[-1]
    assert [found.x, found.y] == pytest.approx([camera.x - SHEET[0], camera.y], abs=10)
    left, right, top, bottom = found.bounds()
    assert right - left < 3000
    assert bottom - top < 4000


def test_a_photo_from_far_away_does_not_fill_the_memory(tmp_path):
    file, camera = taken(survey.Place(-3500.0, 0.0, 5000.0, yaw=-30.0), tmp_path)
    tracemalloc.start()
    lean = _lean(file, turned(camera, -3.0))
    _flat(file, camera, 3.0)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert lean == pytest.approx(3.0, abs=0.2)
    assert most < 0.8e9


def stepped(wall: np.ndarray) -> np.ndarray:
    """How far a wall stands out that has panels set back 80 mm, as wide as the brick between."""
    return np.where(np.abs(wall[..., 0] % 1600 - 800) < 400, -80.0, 0.0)


def flat(wall: np.ndarray) -> np.ndarray:
    return np.zeros(len(wall))


def seen_by(camera, wall: np.ndarray, out: np.ndarray, rim: float) -> np.ndarray:
    """Where a camera shows places that stand out, through a lens that `rim` bends back outside."""
    pixels = camera.to_photo(wall + (wall - [camera.x, camera.y]) * out[:, None] / 1500)
    off = (pixels - (np.array(camera.size) - 1) / 2) / camera.focal
    return pixels + camera.focal * off * rim * (off**2).sum(axis=1, keepdims=True) ** 2


def row(bend=0.0) -> dict[int, Camera]:
    """Four cameras side by side in front of a wall, each turned a little."""
    return {
        k: Camera((1200, 900), 832.0, (0, 0.03 * (-1) ** k, 0), 800 * k, 40 * k, 1500, bend)
        for k in range(4)
    }


def inside(pixels: np.ndarray) -> np.ndarray:
    return ((pixels > 0) & (pixels < [1199, 899])).all(axis=1)


def spots(cameras, out_of, rng, rim=0.0) -> list[Tie]:
    """What each two photos of a wall share, with the sizes of real mistakes."""
    ties = []
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
        middle = (cameras[i].x + cameras[j].x) / 2
        wall = rng.uniform([middle - 900, -800], [middle + 900, 900], (900, 2))
        out = out_of(wall) + rng.normal(0, 3, 900)
        here, there = (seen_by(cameras[k], wall, out, rim) for k in (i, j))
        both = np.flatnonzero(inside(here) & inside(there))[:300]
        ties.append(
            Tie(i, j, *(s[both] + rng.normal(0, 0.3, (len(both), 2)) for s in (here, there)))
        )
    return ties


def misplaced(cameras, wall, out_of, rng, rim=0.0) -> np.ndarray:
    """By how much places of the wall are misplaced after the cameras are settled from a guess."""
    printed = CROSSES - CROSSES.mean(axis=0)
    sheets = {0: seen_by(cameras[0], printed, np.zeros(4), rim)}
    guesses = {k: replace(c, bend=0.0) for k, c in cameras.items()}
    settled, relief = settle(guesses, spots(cameras, out_of, rng, rim), sheets, printed, 0.02)
    pixels = {k: seen_by(c, wall, np.zeros(len(wall)), rim) for k, c in cameras.items()}
    twice = sum(inside(p).astype(int) for p in pixels.values()) > 1  # one photo tells no depth
    off = []
    for k, camera in settled.items():
        found = relief.real(camera, camera.to_wall(pixels[k]))
        off.append((found - wall)[inside(pixels[k]) & twice])
    return np.linalg.norm(np.concatenate(off), axis=1)


PLACED = np.stack(np.meshgrid(np.linspace(-1000, 3400, 60), np.linspace(-700, 800, 11)), -1)
PLACED = PLACED.reshape(-1, 2)


def test_panels_set_back_do_not_bend_the_cameras():
    front = stepped(PLACED) == 0
    front &= stepped(PLACED + [250, 0]) == stepped(PLACED - [250, 0])
    off = misplaced(row(), PLACED[front], stepped, np.random.default_rng(0))
    assert np.percentile(off, 90) < 3


def test_wrong_points_in_a_bare_place_do_not_bend_the_wall():
    rng = np.random.default_rng(1)
    cameras, printed = row(), CROSSES - CROSSES.mean(axis=0)
    ties = []
    for tie in spots(cameras, flat, rng):
        there = np.abs(cameras[tie.one].to_wall(tie.here) - [1200, 100]).max(axis=1) < 300
        few = np.flatnonzero(there)[:3]
        tie.there[few, 0] += rng.normal(0, 60, len(few))
        kept = ~there
        kept[few] = True
        ties.append(replace(tie, here=tie.here[kept], there=tie.there[kept]))
    sheets = {0: cameras[0].to_photo(printed)}
    _, relief = settle(cameras, ties, sheets, printed, 0.02)
    assert np.abs(relief.at(PLACED)).max() < 10


def test_a_real_wide_lens_bends_twice():
    off = misplaced(row(-0.11), PLACED, flat, np.random.default_rng(0), rim=0.08)
    assert np.percentile(off, 90) < 3


def test_two_photos_of_a_wall_with_panels_are_tied():
    rng = np.random.default_rng(0)
    marks = cv2.GaussianBlur(rng.normal(0, 1, (900, 1600)).astype(np.float32), (0, 0), 3)
    grey = np.clip(128 + 400 * marks, 1, 255).astype(np.uint8)
    down, across = np.mgrid[:900, :1600].astype(np.float32)
    back = 14.0 * ((across // 200) % 2) + 8.0 * (down // 300)  # pixels
    views = [View(0.0, 0.0, 2.0, g) for g in (grey, cv2.remap(grey, across + back, down, 1))]
    cameras = [Camera((1600, 900), 1000.0, x=1600.0, y=900.0, distance=2000.0)] * 2
    tie = _tie((0, 1), views, cameras, HUNG)
    moved = (tie.here - tie.there)[:, 0]
    assert len({round(m / 6) for m in moved}) > 3
