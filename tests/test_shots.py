import time
from dataclasses import replace

import numpy as np
import pytest
from fake_iphone import WALL, jpeg

from brickgauge import shots
from brickgauge.camera import Camera
from brickgauge.drone import Shot

NOW = 1_800_000_000.0
PAUSES = [0.0, 9.3, 15.1, 27.8, 33.0, 46.2]


def taken(pauses=PAUSES, names=None) -> list[Shot]:
    cameras = [Camera((4000, 3000), 2773.5, x=np.float64(i), distance=2000.0) for i in range(99)]
    names = names or [None] * len(pauses)
    return [
        Shot(NOW + pause, camera, name)
        for pause, camera, name in zip(pauses, cameras, names, strict=False)
    ]


def store(folder, photos: dict[str, float]):
    """Photos on a card, by name and time."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, when in photos.items():
        (folder / name).write_bytes(jpeg(WALL, when))
    return sorted(folder.iterdir())


def names(found) -> dict[int, str]:
    return {number: file.name for number, file in found.items()}


@pytest.mark.parametrize("ahead", [0.0, 2.6, -3600.0, -200_000_000.0])
def test_photos_are_known_by_the_pauses_between_them(tmp_path, ahead):
    others = {f"DJI_{i:04}.JPG": NOW + ahead - 86400 * i for i in range(1, 9)}
    ours = {f"DJI_{i + 20:04}.JPG": NOW + ahead + 0.4 + p for i, p in enumerate(PAUSES)}
    found = shots.belonging(taken(), store(tmp_path, others | ours))
    assert names(found) == dict(enumerate(ours))


def test_a_photo_that_is_missing_leaves_the_others_in_place(tmp_path):
    ours = {f"DJI_{i:04}.JPG": NOW + 0.4 + p for i, p in enumerate(PAUSES) if i != 2}
    found = shots.belonging(taken(), store(tmp_path, ours))
    assert names(found) == {i: f"DJI_{i:04}.JPG" for i in (0, 1, 3, 4, 5)}


def test_a_series_that_fits_everything_does_not_win(tmp_path):
    series = {f"DJI_{i + 100:04}.JPG": NOW - 5000 + 2 * i for i in range(40)}
    ours = {f"DJI_{i:04}.JPG": NOW - 30 + p for i, p in enumerate(PAUSES) if i != 2}
    found = shots.belonging(taken(), store(tmp_path, series | ours))
    assert names(found) == {i: f"DJI_{i:04}.JPG" for i in (0, 1, 3, 4, 5)}


def test_names_decide_when_the_clock_is_wrong_too(tmp_path):
    series = {f"DJI_{i + 100:04}.JPG": NOW - 5000 + 2 * i for i in range(40)}
    ours = {f"DJI_{i:04}.JPG": NOW - 90_000 + p for i, p in enumerate(PAUSES) if i != 2}
    told = ["DJI_0000.JPG", None, "DJI_0002.JPG", "DJI_0003.JPG", None, "DJI_0777.JPG"]
    found = shots.belonging(taken(names=told), store(tmp_path, series | ours))
    assert names(found) == {i: f"DJI_{i:04}.JPG" for i in (0, 1, 3, 4, 5)}


def test_other_photos_are_not_taken_for_those_of_the_flight(tmp_path):
    files = store(tmp_path, {f"DJI_{i:04}.JPG": NOW - 5000 * i for i in range(1, 9)})
    assert shots.belonging(taken(), files) == {}
    assert shots.belonging(taken(), []) == {} and shots.belonging([], files) == {}


def test_a_file_without_a_time_is_passed_over(tmp_path):
    files = store(tmp_path, {"DJI_0001.JPG": NOW + 1})
    (tmp_path / "DJI_0002.JPG").write_bytes(b"no picture")
    (tmp_path / "DJI_0003.JPG").write_bytes(jpeg(WALL, NOW).replace(b"2027:", b"abcd:"))
    files = sorted(tmp_path.iterdir())
    assert names(shots.belonging(taken([0.0]), files)) == {0: "DJI_0001.JPG"}


def test_a_full_card_is_searched_quickly(tmp_path):
    rng = np.random.default_rng(3)
    times = NOW - np.cumsum(rng.uniform(5, 40000, 2000))
    content = {f"DJI_{i:04}.JPG": when for i, when in enumerate(times)}
    pauses = np.cumsum(rng.uniform(5, 15, 24)).tolist()
    ours = {f"DJI_{i + 2100:04}.JPG": NOW + 0.4 + p for i, p in enumerate(pauses)}
    files = store(tmp_path, content | ours)
    start = time.perf_counter()
    assert len(shots.belonging(taken(pauses), files)) == 24
    assert time.perf_counter() - start < 3


def test_what_was_written_down_is_read_again(tmp_path):
    before = taken(names=["DJI_0001.JPG", None])[:2]
    shots.save(tmp_path, before, 148.5)
    assert shots.load(tmp_path) == (before, 148.5)


def test_photos_are_brought_from_a_card(tmp_path, monkeypatch):
    flight, volumes = tmp_path / "flight", tmp_path / "volumes"
    flight.mkdir()
    shots.save(flight, taken(), 150.0)
    monkeypatch.setattr(shots, "VOLUMES", volumes)
    assert shots.on_cards() == [] and shots.recall(flight) == []
    ours = {f"DJI_{i:04}.JPG": NOW + 0.4 + p for i, p in enumerate(PAUSES)}
    card = volumes / "Untitled" / "DCIM" / "100MEDIA"
    store(card, ours | {"DJI_0050.JPG": NOW - 9999, "._DJI_0001.JPG": NOW, "DJI_0051.MP4": NOW})
    assert "._DJI_0001.JPG" not in names(dict(enumerate(shots.on_cards()))).values()
    assert shots.bring(flight, shots.on_cards()) == 6
    photos = shots.recall(flight)
    assert [file.name for file, _ in photos] == list(ours)
    assert [camera.x for _, camera in photos] == [0, 1, 2, 3, 4, 5]
    assert len(list(card.iterdir())) == 9  # nothing on the card has changed


def test_a_copy_that_breaks_off_leaves_nothing_behind(tmp_path, monkeypatch):
    shots.save(tmp_path, taken([0.0]), 150.0)
    files = store(tmp_path / "card", {"DJI_0001.JPG": NOW})

    def pulled_out(source, target):
        target.write_bytes(b"half")
        raise OSError("Device not configured")

    monkeypatch.setattr(shots.shutil, "copyfile", pulled_out)
    with pytest.raises(OSError):
        shots.bring(tmp_path, files)
    assert sorted(file.name for file in tmp_path.iterdir()) == ["card", "flight.json"]


def test_a_flight_that_is_measured_twice_does_not_take_its_results_for_photos(tmp_path):
    shots.save(tmp_path, taken([0.0]), 150.0)
    store(tmp_path, {"DJI_0001.JPG": NOW})
    (tmp_path / "wall.jpg").write_bytes(jpeg(WALL, NOW).replace(b"2027:", b"abcd:"))
    assert [file.name for file, _ in shots.recall(tmp_path)] == ["DJI_0001.JPG"]
    assert replace(taken([0.0])[0]) == shots.load(tmp_path)[0][0]
