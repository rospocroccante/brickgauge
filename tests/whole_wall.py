"""Six small photos of one drawn wall, shared by the tests of a whole wall."""

import pathlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from PIL import Image

from sim import photo, survey, wall

SMALL = replace(survey.MINI2, size=(1600, 1200), focal=1109.4)
ENDS = (-1700.0, 1700.0, -1000.0, 800.0)
SHEET = (-500.0, 0.0, 1.0)


@dataclass(frozen=True)
class Photos:
    files: list[pathlib.Path]
    places: list[survey.Place]
    painted: photo.Painted

    def real(self, k: int, pixels: np.ndarray) -> np.ndarray:
        """The points of the wall that pixels of photo `k` show, from the centre of the sheet."""
        shot, at = survey.aim(SMALL, self.places[k])
        flat = (pixels - (np.array(shot.size) - 1) / 2) / shot.focal
        rays = np.c_[flat, np.ones(len(flat))] @ photo.pose(shot, *at).T
        eye = np.array([self.places[k].x, self.places[k].y])
        far = rays[:, :2] / rays[:, 2:]
        real = far
        for _ in range(3):  # where the wall stands out the ray meets it earlier
            real = far - (far - eye) * self.out(real)[:, None] / self.places[k].distance
        return real - SHEET[:2]

    def out(self, wall_points: np.ndarray) -> np.ndarray:
        x, y = wall_points.T
        return sum(h * np.sin(a * x + b * y + c) for h, a, b, c in self.painted.wall.waves)


def save(picture: np.ndarray, path: pathlib.Path) -> pathlib.Path:
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 24
    Image.fromarray(picture).save(path, quality=95, exif=exif)
    return path


@cache
def photos(seed: int = 1) -> Photos:
    rng = np.random.default_rng(seed)
    folder = pathlib.Path(tempfile.mkdtemp(prefix="wall"))
    look = photo.Look(bricks=((150, 78, 58), (112, 74, 58), (172, 110, 80)))
    painted = survey.finite_wall(wall.Spec(faults=0), look, ENDS, SHEET, 3.0, rng)
    places = [survey.shaken(p, rng) for p in survey.grid(ENDS, 1500.0, SMALL)]
    files = []
    for k, place in enumerate(places):
        shot, at = survey.aim(SMALL, place)
        files.append(save(photo.photograph(painted, shot, rng, at), folder / f"{k}.jpg"))
    return Photos(files, places, painted)


@cache
def pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(3)
