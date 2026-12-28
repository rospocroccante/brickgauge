"""From a drawn wall to the files the user gets."""

import csv
from dataclasses import replace

import numpy as np
import pytest
from fake_iphone import sheet_view
from PIL import Image

from brickgauge import cli
from brickgauge.camera import Camera
from brickgauge.measure import CannotMeasure, measure
from brickgauge.photo import to_linear
from brickgauge.sheet import CENTRE, CROSSES, PER_MM, draw_page, find_crosses, save_page
from sim import photo, wall
from sim.compare import compare

SHEET = (30.0, -20.0, 1.5)
SHOT = photo.Shot(size=(2880, 2160), focal=2163.0, width=1500.0, yaw=9, pitch=-6, k1=0.006)


def photographed(shot=SHOT, sheet=SHEET):
    """A wall and its photo."""
    rng = np.random.default_rng(5)
    left, right, top, bottom = photo.footprint(shot, 0, 0)
    spec = wall.Spec(faults=0)
    laid = wall.draw_up(spec, left - 60, right + 60, top - 60, bottom + 60, rng)
    middle = np.hypot(laid.boxes[:, 0] + 250, laid.boxes[:, 1] - 150).argmin()
    laid.boxes[middle, 1] += 6  # one brick laid 6 mm too low
    placed = photo.Placed(*sheet, draw_page(), PER_MM, CENTRE)
    return laid, photo.photograph(photo.paint(laid, photo.Look(), placed, rng), shot, rng)


@pytest.fixture(scope="module")
def drawn():
    return photographed()


def stored(picture, path):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 26
    Image.fromarray(picture).save(path, quality=92, exif=exif)
    return path


@pytest.fixture(scope="module")
def file(drawn, tmp_path_factory):
    return stored(drawn[1], tmp_path_factory.mktemp("photo") / "wall.jpg")


def test_the_crosses_are_found_to_a_small_part_of_a_pixel(drawn):
    turn = np.radians(SHEET[2])
    on_wall = CROSSES @ [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]
    on_wall = on_wall + SHEET[:2]
    rays = np.c_[on_wall, np.ones(4)] @ np.linalg.inv(photo.pose(SHOT, 0, 0)).T
    flat = rays[:, :2] / rays[:, 2:]
    flat = flat * (1 + SHOT.k1 * (flat**2).sum(axis=1, keepdims=True))
    expected = flat * SHOT.focal + (np.array(SHOT.size) - 1) / 2
    assert find_crosses(to_linear(drawn[1])) == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("scale", [2.0, 0.8, 0.5])  # pixels to a millimetre
def test_no_cross_is_taken_for_another_corner(scale):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        turn = tuple(rng.uniform(-0.25, 0.25, 2)) + (rng.uniform(-0.1, 0.1),)
        camera = Camera((900, 1000), 900.0, turn, distance=900 / scale)
        x, y = -camera.to_wall([450, 500])
        camera = replace(camera, x=x, y=y)
        light = np.repeat((sheet_view(camera) / 255.0)[..., None] ** 2, 3, axis=2)
        light = np.clip(light + rng.normal(0, 0.02, light.shape), 0, 1)
        assert find_crosses(light) == pytest.approx(camera.to_photo(CROSSES), abs=0.25)


def test_a_sheet_cut_off_by_the_edge_of_the_photo_does_not_count(drawn):
    light = to_linear(drawn[1])
    left = find_crosses(light)[:, 0].min()
    per_mm = SHOT.size[0] / SHOT.width
    for margin in (30, 15, 5):
        found = find_crosses(light[:, int(left - margin * per_mm) :])
        assert (found is None) == (margin < 20)


def test_the_joints_are_right_to_a_millimetre(drawn):
    found = measure(to_linear(drawn[1]), SHOT.focal, 0.03)
    seen = compare(found.bricks, drawn[0], SHEET)
    assert seen["ghost_bricks"] == 0
    assert len(found.bricks) >= 80
    joints = np.concatenate([seen["bed"], seen["perpend"]])
    off = np.abs(joints[:, 0] - joints[:, 1])
    assert np.percentile(off, 95) < 1.2
    assert np.mean(off < 2 * joints[:, 2]) > 0.9  # the stated uncertainty holds


def test_a_photo_from_too_far_away_is_refused(drawn):
    small = drawn[1][::4, ::4]
    with pytest.raises(CannotMeasure, match="Go nearer"):
        measure(to_linear(small), SHOT.focal / 4, 0.03)


@pytest.mark.parametrize(
    "shot, sheet, why",
    [
        (replace(SHOT, yaw=33), SHEET, "3. degrees from the side"),
        (SHOT, (30.0, -20.0, 91.5), "sheet lies on its side"),
    ],
)
def test_a_photo_that_would_mislead_is_refused(shot, sheet, why):
    with pytest.raises(CannotMeasure, match=why):
        measure(to_linear(photographed(shot, sheet)[1]), shot.focal, 0.03)


@pytest.mark.parametrize("lower", [0, 50, 70])  # no whole brick, too few joints, none at all
def test_planks_are_not_bricks(lower):
    camera = Camera((1600, 1200), 1200.0, distance=1200.0)
    light = np.repeat((sheet_view(camera) / 255.0)[..., None] ** 2, 3, axis=2)
    dark = (np.arange(1200) - lower) % 90 < 10
    light[dark, :600] = light[dark, 1000:] = 0.01
    with pytest.raises(CannotMeasure):
        measure(light, 1200.0)


def test_a_cropped_photo_is_noticed(drawn, tmp_path, capsys):
    part = stored(drawn[1][:, : int(0.7 * SHOT.size[0])], tmp_path / "part.jpg")
    assert cli.main(["measure", str(part)]) == 0
    assert "Was it cropped?" in capsys.readouterr().out


def test_the_command_finds_the_low_brick(file, tmp_path, capsys):
    assert cli.main(["measure", str(file), "--out", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "\n1 of " in said
    assert "mm too low" in said and "cropped" not in said
    with open(tmp_path / "wall-joints.csv", newline="") as table:
        rows = list(csv.DictReader(table))
    assert {row["kind"] for row in rows} == {"bed", "perpend"}
    assert 9 < np.median([float(r["width_mm"]) for r in rows if r["kind"] == "perpend"]) < 11
    squarely = np.cos(np.radians(SHOT.yaw)) * np.cos(np.radians(SHOT.pitch))
    width = 1.6 * SHOT.width * squarely  # 1.6 pixels to a millimetre
    assert Image.open(tmp_path / "wall-marked.jpg").width == pytest.approx(width, rel=0.01)


def test_a_photo_without_the_sheet_is_refused(tmp_path, capsys):
    grey = Image.fromarray(np.full((600, 800, 3), 128, np.uint8))
    grey.save(tmp_path / "grey.jpg")
    assert cli.main(["measure", str(tmp_path / "grey.jpg")]) == 1
    assert "sheet is not in the photo" in capsys.readouterr().err


def test_a_file_that_is_not_a_photo_is_refused(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("not a photo")
    assert cli.main(["measure", str(tmp_path / "notes.txt")]) == 2
    assert "Cannot read" in capsys.readouterr().err


def test_the_printed_page_is_a4(tmp_path):
    save_page(tmp_path / "sheet.pdf")
    save_page(tmp_path / "sheet.png")
    page = Image.open(tmp_path / "sheet.png")
    inches = np.divide(page.size, page.info["dpi"])
    assert inches * 25.4 == pytest.approx([210, 297], abs=0.2)
    text = (tmp_path / "sheet.pdf").read_bytes()
    box = text.split(b"/MediaBox")[1].split(b"]")[0].strip(b" [").split()
    assert [float(v) for v in box[2:]] == pytest.approx([210 / 25.4 * 72, 297 / 25.4 * 72], abs=0.5)
