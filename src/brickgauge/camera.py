"""A camera in front of a flat wall: photo pixels to millimetres on the wall, and back.

On the wall x runs to the right and y runs down, both in millimetres.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from brickgauge.sheet import ACROSS, CROSSES

_MOST_ROWS = 32000  # OpenCV samples at most 32766 rows at a time


@dataclass(frozen=True)
class Camera:
    size: tuple[int, int]  # width and height of the photo in pixels
    focal: float  # pixels
    turn: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rotation vector, wall to camera
    x: float = 0.0  # where the camera stands in front of the wall
    y: float = 0.0
    distance: float = 1000.0
    bend: float = 0.0  # radial distortion of the lens

    @property
    def scale(self) -> float:
        """Pixels per millimetre on the wall straight ahead."""
        return self.focal / self.distance

    @property
    def slant(self) -> float:
        """Degrees by which the camera looks at the wall from the side."""
        turn = cv2.Rodrigues(np.array(self.turn, float))[0]
        return float(np.degrees(np.arccos(turn[2, 2])))

    def to_photo(self, points) -> np.ndarray:
        points = np.asarray(points, float)
        turn = cv2.Rodrigues(np.array(self.turn, float))[0]
        rays = (points - [self.x, self.y]) @ turn[:, :2].T + self.distance * turn[:, 2]
        flat = rays[..., :2] / rays[..., 2:]
        flat = flat * (1 + self.bend * (flat**2).sum(-1, keepdims=True))
        return flat * self.focal + self._middle

    def to_wall(self, pixels) -> np.ndarray:
        seen = (np.asarray(pixels, float) - self._middle) / self.focal
        flat = seen
        for _ in range(8):
            flat = seen / (1 + self.bend * (flat**2).sum(-1, keepdims=True))
        turn = cv2.Rodrigues(np.array(self.turn, float))[0]
        rays = flat @ turn[:2] + turn[2]
        return self.distance * rays[..., :2] / rays[..., 2:] + [self.x, self.y]

    @property
    def _middle(self):
        return (np.array(self.size) - 1) / 2

    def bounds(self) -> tuple[float, float, float, float]:
        """Left, right, top and bottom of the wall in the photo."""
        s = np.linspace(0, 1, 40)
        edge = np.concatenate(
            [np.c_[s, 0 * s], np.c_[s, 0 * s + 1], np.c_[0 * s, s], np.c_[0 * s + 1, s]]
        )
        wall = self.to_wall(edge * (np.array(self.size) - 1))
        reach = 3 * self.size[0] / self.scale  # a very slanted view would never end
        wall = np.clip(wall, [self.x - reach, self.y - reach], [self.x + reach, self.y + reach])
        return wall[:, 0].min(), wall[:, 0].max(), wall[:, 1].min(), wall[:, 1].max()

    def look(self, photo: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Colour of the photo at points of the wall; NaN outside the photo."""
        at = self.to_photo(np.stack(np.broadcast_arrays(x, y), -1)).astype(np.float32)
        blank = (np.nan,) * 4
        parts = [
            cv2.remap(photo, *cv2.split(part), cv2.INTER_CUBIC, None, cv2.BORDER_CONSTANT, blank)
            for part in np.array_split(at, len(at) // _MOST_ROWS + 1)
        ]
        return np.concatenate(parts)


def place(wall: np.ndarray, pixels: np.ndarray, size, focal: float) -> Camera:
    """First guess of where a camera stood, from pixels whose place on the wall is known."""
    start = Camera(tuple(size), focal)
    solid = np.column_stack([wall, np.zeros(len(wall))])
    lens = np.array([[focal, 0, start._middle[0]], [0, focal, start._middle[1]], [0, 0, 1]])
    _, turn, move = cv2.solvePnP(solid, pixels, lens, None, flags=cv2.SOLVEPNP_IPPE)
    eye = -cv2.Rodrigues(turn)[0].T @ move.ravel()
    return replace(
        start, turn=tuple(turn.ravel()), x=float(eye[0]), y=float(eye[1]), distance=float(-eye[2])
    )


def from_sheet(crosses: np.ndarray, size, focal: float, across: float = ACROSS) -> Camera:
    """First guess from the printed sheet alone; the wall takes the axes of the sheet."""
    return place(CROSSES * across / ACROSS, crosses, size, focal)


def refine(
    camera: Camera,
    level: list[np.ndarray],
    upright: list[np.ndarray],
    crosses: np.ndarray,
    across: float,
    focal_error: float,
    level_error: float = 1.0,
) -> Camera:
    """Turns the camera until the courses run level and the sides of the bricks upright.

    `level` and `upright` are groups of photo points, each group on one line, with the usual
    distance from that line in millimetres. The size comes from the printed sheet. The courses are
    taken to be parallel on average, so a wall that fans out will look straight.
    """
    points = np.concatenate(level + upright)
    group = np.repeat(np.arange(len(level) + len(upright)), [len(g) for g in level + upright])
    count = np.bincount(group)
    is_level = group < len(level)
    error = np.where(is_level, level_error, 0.7)[:, None] * camera.scale
    printed = CROSSES * across / ACROSS

    def build(p) -> Camera:
        return replace(
            camera,
            turn=tuple(p[:3]),
            focal=camera.focal * np.exp(p[3]),
            bend=p[4] / 100,
            x=p[5],
            y=p[6],
            distance=camera.distance * np.exp(p[7]),
        )

    def misfit(p):
        cam = build(p)
        wall = cam.to_wall(points)
        mean = [np.bincount(group, wall[:, i]) / count for i in (0, 1)]
        line = np.where(is_level[:, None], [[1, 0]], [[0, 1]]) * wall
        line = line + np.where(is_level, mean[1][group], mean[0][group])[:, None] * np.where(
            is_level[:, None], [[0, 1]], [[1, 0]]
        )
        off = (cam.to_photo(line) - points) / error  # in the photo, so shrinking gains nothing
        off = np.sign(off) * np.sqrt(2 * (np.sqrt(1 + off**2) - 1))
        c, s = np.cos(p[8]), np.sin(p[8])  # the sheet may hang at an angle
        sheet = (cam.to_photo(printed @ [[c, s], [-s, c]]) - crosses) / 0.15
        return np.concatenate([off.ravel(), [p[3] / focal_error, p[4] / 0.5], sheet.ravel()])

    start = [*camera.turn, 0, camera.bend * 100, camera.x, camera.y, 0, 0]
    return build(least_squares(misfit, start, x_scale="jac").x)
