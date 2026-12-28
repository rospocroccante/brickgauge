from dataclasses import replace

import cv2
import numpy as np
import pytest
from fake_iphone import jpeg, sheet_view

from brickgauge import rehearsal
from brickgauge.camera import Camera
from brickgauge.drone import State, looks
from brickgauge.sheet import CROSSES
from brickgauge.track import crosses_in

FOCAL = 2773.5 / 4000
AT = {"turn": (0.05, -0.08, 0.01), "x": 150.0, "y": -120.0, "distance": 2000.0}


def pictures(folder, size, focal, count=3, **where):
    files = []
    for number in range(count):
        grey = sheet_view(Camera(size, focal * size[0], **(AT | where)))
        files.append(folder / f"{size[0]}-{number}.jpg")
        files[-1].write_bytes(jpeg(grey, 1_800_000_000.0))
    return files


@pytest.mark.parametrize("size", [(1280, 720), (960, 720)])
@pytest.mark.parametrize("share", [1.0, 0.85])
def test_the_lens_of_the_live_picture_is_found(tmp_path, size, share):
    photos = pictures(tmp_path, (4000, 3000), FOCAL, 1)
    lens = rehearsal.compare(photos, pictures(tmp_path, size, FOCAL / share))
    assert lens.size == size
    assert lens.focal == pytest.approx(FOCAL / share, rel=0.01)
    assert lens.share == pytest.approx(share, rel=0.01)
    assert lens.distance == pytest.approx(2000, rel=0.01)


def test_a_sheet_that_was_printed_smaller_is_nearer(tmp_path):
    photos = pictures(tmp_path, (4000, 3000), FOCAL, 1)
    lens = rehearsal.compare(photos, pictures(tmp_path, (1280, 720), FOCAL), 135.0)
    assert lens.distance == pytest.approx(1800, rel=0.01)


@pytest.mark.parametrize(
    ("moved", "why"),
    [
        (dict(x=500.0), None),  # both see it from there
        (dict(x=5000.0), "not in the live picture"),
        (dict(turn=(0.05, -0.08, 0.1)), "does not show the same"),
    ],
)
def test_pictures_that_cannot_be_compared(tmp_path, moved, why):
    photos = pictures(tmp_path, (4000, 3000), FOCAL, 1, **(moved if why is None else {}))
    frames = pictures(tmp_path, (1280, 720), FOCAL, **moved)
    if why is None:
        assert rehearsal.compare(photos, frames).share == pytest.approx(1, rel=0.01)
        return
    with pytest.raises(rehearsal.CannotCompare, match=why):
        rehearsal.compare(photos, frames)


def test_a_drone_that_was_moved_is_noticed(tmp_path):
    (tmp_path / "later").mkdir()
    photos = pictures(tmp_path, (4000, 3000), FOCAL, 1)
    frames = pictures(tmp_path, (1280, 720), FOCAL)
    frames += pictures(tmp_path / "later", (1280, 720), FOCAL, x=250.0)
    with pytest.raises(rehearsal.CannotCompare, match="moved"):
        rehearsal.compare(photos, frames)


def test_photos_without_the_sheet(tmp_path):
    frames = pictures(tmp_path, (1280, 720), FOCAL)
    with pytest.raises(rehearsal.CannotCompare, match="not in the photos"):
        rehearsal.compare([], frames)


def test_each_size_of_picture_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    rehearsal.settings().mkdir(parents=True)
    assert rehearsal.known((960, 720)) is None
    rehearsal.remember(rehearsal.Lens((960, 720), 0.7123, 1.0, 2000.0))
    rehearsal.remember(rehearsal.Lens((1280, 720), 0.6934, 1.0, 2000.0))
    assert rehearsal.known((960, 720)) == 0.7123 and rehearsal.known((1280, 720)) == 0.6934


def test_where_a_rehearsal_sees_the_drone():
    start = State(0.0, heading=90.0, place=(5.0, 5.0, 0.0))  # the wall is in the east
    state = State(1.0, heading=100.0, gimbal=-20.0, place=(4.7, 5.5, 1.2))
    camera = rehearsal.seen_from(state, start)
    assert (camera.x, camera.y, camera.distance) == pytest.approx((300.0, 300.0, 2000.0))
    assert looks(camera) == pytest.approx((10.0, 20.0), abs=0.7)
    ahead = camera.to_wall((np.array(camera.size) - 1) / 2)
    assert ahead[0] > camera.x and ahead[1] > camera.y


class Phone:
    def frame(self, wait=0.0):
        return None


def test_a_rehearsal_tells_whether_the_sheet_is_in_sight():
    eyes = rehearsal.Rehearsal(Phone())
    eyes.fix(State(0.0, place=(0.0, 0.0, 0.0)))
    beside = State(1.0, flying=True, motors=True, place=(0.0, 3.0, 1.5))
    before = replace(beside, time=2.0, place=(0.0, 0.0, 1.5))
    assert not eyes.fix(beside).sheet and eyes.fix(before).sheet


def test_the_view_in_these_tests_is_drawn_where_it_should_be():
    camera = Camera((1280, 720), FOCAL * 1280, **AT)
    crosses = crosses_in(sheet_view(camera))
    assert crosses == pytest.approx(camera.to_photo(CROSSES), abs=0.5)
    assert cv2.countNonZero(sheet_view(camera)) > 0
