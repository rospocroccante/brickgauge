"""What the command line does with several photos and with a drone."""

import numpy as np
import pytest
from fake_iphone import WALL, jpeg
from PIL import Image

from brickgauge import cli, shots
from brickgauge.camera import Camera
from brickgauge.drone import Shot
from brickgauge.fly import CannotFly
from brickgauge.measure import Measured
from brickgauge.pilot import Area
from brickgauge.wall import joints_between
from sim.compare import drawn_bricks
from sim.wall import Spec, draw_up

GUESSES = [Camera((4000, 3000), 2773.5, x=x, distance=2000.0) for x in (-500.0, 700.0)]
SHOTS = [Shot(1.8e9, GUESSES[0], "DJI_0002.JPG"), Shot(1.8e9 + 8, GUESSES[1], None)]


@pytest.fixture
def photos(tmp_path):
    files = [tmp_path / name for name in ("DJI_0002.JPG", "DJI_0001.JPG")]
    for file, shot in zip(files, SHOTS, strict=True):
        file.write_bytes(jpeg(WALL, shot.time))
    return files


@pytest.fixture
def asked(monkeypatch):
    """Stands in for the measuring; holds the photos and guesses it was given."""
    asked = []

    def measure_whole(files, pool, across, guesses):
        asked.append((files, guesses, across))
        rng = np.random.default_rng(0)
        bricks = drawn_bricks(draw_up(Spec(), -900, 900, -600, 600, rng))
        camera = Camera((2000, 1400), 1000.0)
        wall = Measured(bricks, joints_between(bricks), camera, 0)
        return wall, np.full((1400, 2000, 3), 128, np.uint8)

    monkeypatch.setattr(cli, "measure_whole", measure_whole)
    return asked


def test_a_folder_of_photos_is_one_wall(photos, asked, tmp_path, capsys):
    Image.new("RGB", (40, 30)).save(tmp_path / "._DJI_0001.JPG", "JPEG")
    (tmp_path / "notes.txt").write_text("not a photo")
    assert cli.main(["measure", str(tmp_path)]) == 0
    assert asked == [(sorted(photos), None, 150.0)]
    made = tmp_path / "wall"
    assert {file.name for file in made.iterdir()} == {
        "wall.jpg",
        "wall-marked.jpg",
        "wall-joints.csv",
    }
    said = capsys.readouterr().out
    assert "bricks and" in said and str(made / "wall.jpg") in said
    for _ in range(2):
        assert cli.main(["measure", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert asked[0] == asked[1] == asked[2]  # the results are not taken for photos
    assert cli.main(["measure", str(made / "wall.jpg")]) == 1
    assert "only results" in capsys.readouterr().err


def test_the_photos_of_a_flight_keep_their_guesses_and_their_sheet(photos, asked, tmp_path):
    shots.save(tmp_path, SHOTS, 148.5)
    assert cli.main(["measure", str(tmp_path)]) == 0
    assert cli.main(["measure", str(tmp_path), "--across", "149"]) == 0
    assert asked == [(photos, GUESSES, 148.5), (photos, GUESSES, 149.0)]


def test_photos_that_are_still_in_the_drone_are_copied_later(asked, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(shots, "VOLUMES", tmp_path / "volumes")
    flight, card = tmp_path / "flight", tmp_path / "volumes" / "Untitled" / "DCIM" / "100MEDIA"
    flight.mkdir()
    shots.save(flight, SHOTS, 150.0)
    assert cli.main(["measure", str(flight)]) == 1
    assert "still in the drone" in capsys.readouterr().err
    card.mkdir(parents=True)
    for number, shot in enumerate(SHOTS):
        (card / f"DJI_{number:04}.JPG").write_bytes(jpeg(WALL, shot.time))
    assert cli.main(["measure", str(flight)]) == 0
    files = [flight / "DJI_0000.JPG", flight / "DJI_0001.JPG"]
    assert asked == [(files, GUESSES, 150.0)] and files[0].exists()


def test_a_flight_ends_with_a_measured_wall(photos, asked, tmp_path, monkeypatch):
    def fly(area, folder, distance, across, rehearse):
        assert (area, folder, distance) == (Area(3000, 2000, 1500, 1000), tmp_path, 2500)
        assert not rehearse
        shots.save(folder, SHOTS, across)

    monkeypatch.setattr(cli, "fly", fly)
    sides = ["--left", "3", "--up", "1.5", "--distance", "2.5"]
    assert cli.main(["fly", str(tmp_path), *sides]) == 0
    assert asked == [(photos, GUESSES, 150.0)]
    assert (tmp_path / "wall" / "wall-marked.jpg").exists()


def test_a_rehearsal_measures_nothing(asked, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "fly", lambda *_, rehearse: None)
    assert cli.main(["fly", str(tmp_path), "--rehearse"]) == 0
    assert not asked


def test_a_carried_drone_leaves_its_pictures(tmp_path, monkeypatch, capsys):
    carried = []
    monkeypatch.setattr(cli, "carry", lambda *asked: carried.append(asked))
    assert cli.main(["carry", str(tmp_path), "--across", "149"]) == 0
    assert carried == [(tmp_path, 149)] and str(tmp_path) in capsys.readouterr().out


def test_a_nudge_says_that_the_drone_obeys(tmp_path, monkeypatch, capsys):
    nudged = []
    monkeypatch.setattr(cli, "nudge", nudged.append)
    assert cli.main(["nudge", str(tmp_path)]) == 0
    assert nudged == [tmp_path] and "goes where it is asked" in capsys.readouterr().out


def test_a_flight_that_fails_says_why(tmp_path, monkeypatch, capsys):
    def fly(*_, **__):
        raise CannotFly("You moved a stick")

    monkeypatch.setattr(cli, "fly", fly)
    assert cli.main(["fly", str(tmp_path)]) == 1
    assert "Cannot fly. You moved a stick" in capsys.readouterr().err


@pytest.mark.parametrize("wrong", [["--distance", "1"], ["--up", "9"], ["--left", "far"]])
def test_places_that_the_drone_cannot_reach_are_refused(wrong):
    with pytest.raises(SystemExit) as end:
        cli.main(["fly", *wrong])
    assert end.value.code == 2


@pytest.mark.parametrize("wrong", [["--limit", "0"], ["--across", "15"]])
def test_sizes_that_make_no_sense_are_refused(wrong):
    with pytest.raises(SystemExit) as end:
        cli.main(["measure", "wall.jpg", *wrong])
    assert end.value.code == 2


def test_pairing_shows_a_code(monkeypatch, capsys):
    monkeypatch.setattr(cli, "key", lambda: bytes(32))
    assert cli.main(["pair"]) == 0
    said = capsys.readouterr().out
    assert "\u2588" in said and "AAAA" not in said  # the key itself is not written out
