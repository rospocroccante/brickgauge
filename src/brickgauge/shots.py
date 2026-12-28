"""The photos of a flight: the list of what was taken, and which files they are.

The camera may tell wrong names, and its clock may be wrong. But the pauses between the photos are
known, and hardly any others were taken with the same pauses. So the names and the clock only
count where the pauses leave a doubt, as they do beside a series of photos.
"""

import json
import pathlib
import shutil
from dataclasses import asdict
from datetime import datetime

import numpy as np
from PIL import Image

from brickgauge.camera import Camera
from brickgauge.drone import Shot

RECORD = "flight.json"
VOLUMES = pathlib.Path("/Volumes")
_LATE = 1.5  # seconds by which a pause may differ: files tell the time in whole seconds
_RIGHT = 60.0  # seconds by which a clock that was set may be wrong
_EXIF, _TAKEN = 0x8769, 0x9003


def save(folder: pathlib.Path, shots: list[Shot], across: float):
    """Writes down the photos of a flight. Times are in seconds since 1970 here."""
    photos = [
        {
            "time": datetime.fromtimestamp(shot.time).isoformat(timespec="milliseconds"),
            "name": shot.name,
            "camera": asdict(shot.camera),
        }
        for shot in shots
    ]
    record = {"across": across, "photos": photos}
    text = json.dumps(record, indent=1, default=lambda value: value.tolist())  # from numpy
    (folder / RECORD).write_text(text + "\n")


def load(folder: pathlib.Path) -> tuple[list[Shot], float]:
    """The photos that were taken, and the measured size of the printed sheet."""
    record = json.loads((folder / RECORD).read_text())
    shots = []
    for photo in record["photos"]:
        camera = photo["camera"]
        camera = Camera(**camera | {k: tuple(camera[k]) for k in ("size", "turn")})
        shots.append(Shot(datetime.fromisoformat(photo["time"]).timestamp(), camera, photo["name"]))
    return shots, record["across"]


def recall(folder: pathlib.Path) -> list[tuple[pathlib.Path, Camera]]:
    """The photos of a flight that are in its folder, with a guess of where each was taken."""
    shots, _ = load(folder)
    files = [f for f in folder.iterdir() if f.suffix.lower() == ".jpg" and f.name[0] != "."]
    return [(file, shots[number].camera) for number, file in belonging(shots, files).items()]


def on_cards() -> list[pathlib.Path]:
    """All photos on the drones and cards that are joined to this Mac."""
    return sorted(f for f in VOLUMES.glob("*/DCIM/*/*.JPG") if f.name[0] != ".")


def bring(folder: pathlib.Path, files: list[pathlib.Path]) -> int:
    """Copies the photos of the flight in `folder` that are among `files`; says how many are."""
    found = belonging(load(folder)[0], files).values()
    for file in found:
        half = folder / f"{file.name}.part"  # one that breaks off leaves nothing behind
        try:
            shutil.copyfile(file, half)
            half.replace(folder / file.name)
        finally:
            half.unlink(missing_ok=True)
    return len(found)


def belonging(shots: list[Shot], files: list[pathlib.Path]) -> dict[int, pathlib.Path]:
    """Which of the files is which shot, by the number of the shot."""
    dated = sorted((when, file) for file in files if (when := _when(file)))
    if not dated or not shots:
        return {}
    asked = np.array([shot.time for shot in shots])
    has = np.array([when for when, _ in dated])
    between = (has[1:] + has[:-1]) / 2

    def fitting(ahead: float) -> dict[int, int]:
        """The nearest file for each shot, if the camera's clock is that much ahead."""
        near = np.searchsorted(between, asked + ahead)
        off = np.abs(has[near] - asked - ahead)
        found: dict[int, int] = {}
        for shot in np.argsort(off):
            if off[shot] <= _LATE and near[shot] not in found.values():
                found[int(shot)] = int(near[shot])
        return found

    def worth(ahead: float) -> tuple[float, float]:
        found = fitting(ahead)
        named = sum(dated[file][1].name == shots[shot].name for shot, file in found.items())
        right = len(shots) / 2 if abs(ahead) <= _RIGHT else 0
        return len(found) + named + right, -abs(ahead)

    found = fitting(max(np.unique(np.subtract.outer(has, asked).round()), key=worth))
    if 2 * len(found) < len(shots):  # so few are there by chance
        return {}
    return {shot: dated[file][1] for shot, file in sorted(found.items())}


def _when(file: pathlib.Path) -> float | None:
    """When a photo was taken, on the camera's clock."""
    try:
        with Image.open(file) as image:
            taken = image.getexif().get_ifd(_EXIF).get(_TAKEN)
        return datetime.strptime(taken.strip("\0 "), "%Y:%m:%d %H:%M:%S").timestamp()
    except (OSError, ValueError, AttributeError):
        return None
