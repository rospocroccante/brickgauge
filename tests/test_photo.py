import numpy as np
import pytest
from PIL import Image

from brickgauge import photo

FULL_FRAME = np.hypot(36, 24)


def save(path, width, height, film=None, turned=None):
    exif = Image.Exif()
    if film:
        exif.get_ifd(0x8769)[41989] = film
    if turned:
        exif[0x0112] = turned
    Image.new("RGB", (width, height), (120, 90, 60)).save(path, exif=exif)


@pytest.mark.parametrize("name", ["wall.jpg", "wall.heic"])
def test_the_focal_length_comes_from_the_file(tmp_path, name):
    save(tmp_path / name, 1600, 1200, film=24)
    picture, focal, stated = photo.load(tmp_path / name)
    assert picture.shape == (1200, 1600, 3)
    assert focal == pytest.approx(24 * 2000 / FULL_FRAME)
    assert stated


def test_a_file_without_focal_length_says_so(tmp_path):
    save(tmp_path / "wall.png", 1600, 1200)
    _, focal, stated = photo.load(tmp_path / "wall.png")
    assert focal == pytest.approx(photo.USUAL_FOCAL * 2000 / FULL_FRAME)
    assert not stated


def test_a_result_is_not_taken_for_a_photo(tmp_path):
    save(tmp_path / "wall.jpg", 160, 120, film=26)
    photo.save_result(Image.open(tmp_path / "wall.jpg"), tmp_path / "wall-marked.jpg")
    assert not photo.is_result(tmp_path / "wall.jpg")
    assert photo.is_result(tmp_path / "wall-marked.jpg")


def test_a_photo_taken_upright_is_turned(tmp_path):
    save(tmp_path / "wall.jpg", 1600, 1200, film=26, turned=6)
    picture, _, _ = photo.load(tmp_path / "wall.jpg")
    assert picture.shape == (1600, 1200, 3)


def test_a_very_large_photo_is_made_smaller_and_keeps_its_view(tmp_path):
    save(tmp_path / "wall.jpg", 9000, 6000, film=26)
    picture, focal, _ = photo.load(tmp_path / "wall.jpg")
    assert picture.shape == (3000, 4500, 3)
    assert focal == pytest.approx(26 * np.hypot(4500, 3000) / FULL_FRAME)
