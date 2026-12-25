"""From a drawn wall to the files the user gets."""

import csv

import numpy as np
import pytest
from PIL import Image

from brickgauge import cli
from brickgauge.measure import measure
from brickgauge.photo import to_linear
from brickgauge.sheet import CENTRE, CROSSES, PER_MM, draw_page, find_crosses, save_page
from sim import photo, wall
from sim.compare import compare

SHEET = (30.0, -20.0, 1.5)
SHOT = photo.Shot(size=(2880, 2160), focal=2163.0, width=1500.0, yaw=9, pitch=-6, k1=0.006)


@pytest.fixture(scope="module")
def drawn():
    rng = np.random.default_rng(5)
    left, right, top, bottom = photo.footprint(SHOT, 0, 0)
    spec = wall.Spec(faults=0)
    laid = wall.draw_up(spec, left - 60, right + 60, top - 60, bottom + 60, rng)
    middle = np.hypot(laid.boxes[:, 0] + 250, laid.boxes[:, 1] - 150).argmin()
    laid.boxes[middle, 1] += 6  # one brick laid 6 mm too low
    placed = photo.Placed(*SHEET, draw_page(), PER_MM, CENTRE)
    return laid, photo.photograph(laid, SHOT, photo.Look(), placed, rng)


@pytest.fixture(scope="module")
def file(drawn, tmp_path_factory):
    path = tmp_path_factory.mktemp("photo") / "wall.jpg"
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 26
    Image.fromarray(drawn[1]).save(path, quality=92, exif=exif)
    return path


def test_the_crosses_are_found_to_a_small_part_of_a_pixel(drawn):
    turn = np.radians(SHEET[2])
    on_wall = CROSSES @ [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]
    on_wall = on_wall + SHEET[:2]
    rays = np.c_[on_wall, np.ones(4)] @ np.linalg.inv(photo.pose(SHOT, 0, 0)).T
    flat = rays[:, :2] / rays[:, 2:]
    flat = flat * (1 + SHOT.k1 * (flat**2).sum(axis=1, keepdims=True))
    expected = flat * SHOT.focal + (np.array(SHOT.size) - 1) / 2
    assert find_crosses(to_linear(drawn[1])) == pytest.approx(expected, abs=0.3)


def test_the_joints_are_right_to_a_millimetre(drawn):
    found = measure(to_linear(drawn[1]), SHOT.focal, 0.03)
    seen = compare(found.bricks, drawn[0], SHEET)
    assert seen["ghost_bricks"] == 0
    assert len(found.bricks) >= 80
    joints = np.concatenate([seen["bed"], seen["perpend"]])
    off = np.abs(joints[:, 0] - joints[:, 1])
    assert np.percentile(off, 95) < 1.2
    assert np.mean(off < 2 * joints[:, 2]) > 0.9  # the stated uncertainty holds


def test_the_command_finds_the_low_brick(file, tmp_path, capsys):
    assert cli.main(["measure", str(file), "--out", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "\n1 of " in said
    assert "mm too low" in said
    with open(tmp_path / "wall-joints.csv", newline="") as table:
        rows = list(csv.DictReader(table))
    assert {row["kind"] for row in rows} == {"bed", "perpend"}
    assert 9 < np.median([float(r["width_mm"]) for r in rows if r["kind"] == "perpend"]) < 11
    assert Image.open(tmp_path / "wall-marked.jpg").width == 2400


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
    text = (tmp_path / "sheet.pdf").read_bytes()
    box = text.split(b"/MediaBox")[1].split(b"]")[0].strip(b" [").split()
    assert [float(v) for v in box[2:]] == pytest.approx([210 / 25.4 * 72, 297 / 25.4 * 72], abs=0.5)
