"""Films a drawn wall the way the drone sends it: small grey frames with all their faults.

The wall is drawn once from straight ahead, and each frame is that picture seen from another
place. So a frame takes milliseconds, but the depth of the joints does not move as it would.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from brickgauge.camera import Camera
from sim import photo, survey

FOCAL = 2773.5 / 4000  # in frame widths
STEP = 2.0  # millimetres to a pixel of the wall seen from straight ahead
AROUND = 1200.0  # millimetres of what lies around the wall
_QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 60]
_FLAT: dict[int, tuple] = {}


@dataclass(frozen=True)
class Moment:
    """One frame of a flight: when, from where, and what was wrong with it."""

    time: float
    place: survey.Place
    smear: tuple[float, float] = (0.0, 0.0)  # pixels by which it moves while it is taken
    gain: float = 1.0  # of its brightness


def camera(place: survey.Place, size=(1280, 720), focal: float = FOCAL, bend=0.0) -> Camera:
    """The camera that stands exactly in a place, its focal length in frame widths."""
    shot = photo.Shot(yaw=place.yaw, pitch=place.pitch, roll=place.roll)
    turn = cv2.Rodrigues(photo.stand(shot, 0, 0)[0])[0].ravel()
    return Camera(size, focal * size[0], tuple(turn), place.x, place.y, place.distance, bend)


def flat(painted: photo.Painted) -> tuple[np.ndarray, float, float]:
    """The light of the whole wall from straight ahead, and where its left top corner is."""
    if id(painted) not in _FLAT:
        left, right, top, bottom = np.add(painted.wall.ends, np.array([-1, 1, -1, 1]) * AROUND)
        size = int((right - left) / STEP), int((bottom - top) / STEP)
        far = photo.Shot(size, 1e7, size[0] * STEP, blur=0.3, noise=0, sharpen=0, contrast=0)
        far = replace(far, falloff=0)
        middle = ((left + right) / 2, (top + bottom) / 2)
        seen = photo.photograph(painted, far, np.random.default_rng(0), middle)
        light = photo.linear(cv2.cvtColor(seen, cv2.COLOR_RGB2GRAY)).astype(np.float32)
        x0, x1, y0, y1 = np.subtract(painted.wall.ends, [left, left, top, top]) / STEP
        bricks = np.median(light[int(y0) : int(y1), int(x0) : int(x1)])
        _lay_sheet(light, painted.placed, (left, top), bricks / np.median(painted.paint))
        _FLAT.clear()  # one wall at a time: the picture is large
        _FLAT[id(painted)] = painted, (light, left, top)
    return _FLAT[id(painted)][1]


def _lay_sheet(light: np.ndarray, placed: photo.Placed, corner, lit: float) -> None:
    """Puts the printed sheet on the wall as bright as it is, often too bright for the camera."""
    fine = int(placed.per_mm * STEP)
    high, wide = (n // fine for n in placed.page.shape)
    page = placed.page[: high * fine, : wide * fine].reshape(high, fine, wide, fine)
    page = (0.03 + 0.82 * photo.linear(page).mean(axis=(1, 3))) * lit
    c, s = np.cos(np.radians(placed.angle)), np.sin(np.radians(placed.angle))
    turn = np.array([[c, -s], [s, c]])
    move = np.array([placed.x, placed.y]) - turn @ np.array(placed.centre) - corner
    way = np.column_stack([turn, move / STEP + turn @ [0.5, 0.5] - 0.5])
    size = light.shape[::-1]
    share = cv2.warpAffine(np.ones(page.shape, np.float32), way, size)
    light *= 1 - share
    light += cv2.warpAffine(page.astype(np.float32), way, size)


def frame(
    painted, place, rng, size=(1280, 720), smear=(0.0, 0.0), gain=1.0, focal=FOCAL, bend=0.0
) -> np.ndarray:
    """What the phone sends from that place: grey, 8 bits, width x height as in `size`."""
    wall, left, top = flat(painted)
    light = _bent(wall, (left, top), camera(place, size, focal, bend))
    if any(smear):
        light = cv2.filter2D(light, -1, photo.streak(*smear).astype(np.float32))
    light = cv2.GaussianBlur(light, (0, 0), 0.9)
    seen = gain * 255 * _encode(light) + rng.standard_normal(light.shape, np.float32) * 3
    jpeg = cv2.imencode(".jpg", np.clip(seen, 0, 255).astype(np.uint8), _QUALITY)[1]
    return cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)


def _bent(wall: np.ndarray, corner, seen: Camera) -> np.ndarray:
    """The wall through a lens; its bend changes so slowly that every 16th pixel will do."""
    (width, height), every = seen.size, 16
    x, y = np.meshgrid(np.arange(0, width + 1, every), np.arange(0, height + 1, every))
    there = (seen.to_wall(np.stack([x, y], axis=-1).reshape(-1, 2)) - corner) / STEP - 0.5
    coarse = there.reshape(*x.shape, 2).astype(np.float32)
    # Pixel p of the frame lies p / every steps into the coarse grid.
    grow = np.array([[1 / every, 0, 0], [0, 1 / every, 0]])
    way = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    fine = cv2.warpAffine(coarse, grow, seen.size, flags=way, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(wall, fine, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _encode(light: np.ndarray) -> np.ndarray:
    """Like `photo.encode`, quicker, and more than 1 stays more than 1."""
    return 1.055 * cv2.pow(np.maximum(light, 0.0031308), 1 / 2.4) - 0.055


def _wander(count: int, slow: float, rng) -> np.ndarray:
    """A random number that changes slowly, over `slow` frames, with a spread of one."""
    ends = rng.standard_normal(int(count / slow) + 4)
    at = np.arange(count) / slow
    return np.interp(at, np.arange(len(ends)), ends) if count else np.zeros(0)


def fly(stops, rng, speed=0.4, rate=15.0, size=(1280, 720), gaps=0.004) -> list[Moment]:
    """A flight along `stops` (x, y, distance) with drift, tilts, lost frames and light that jumps.

    `gaps` is the chance at each frame that the picture stays away for up to a second.
    """
    stops = np.asarray(stops, float)
    lengths = np.linalg.norm(np.diff(stops, axis=0), axis=1)
    times = np.concatenate([[0], np.cumsum(lengths / (1000 * speed) + 1.0)])
    count = int(times[-1] * rate) + 1
    time = np.arange(count) / rate
    begin = np.searchsorted(times, time, "right") - 1
    begin = np.clip(begin, 0, len(lengths) - 1)
    share = (time - times[begin]) / np.maximum(lengths[begin] / (1000 * speed), 1e-9)
    at = stops[begin] + np.clip(share, 0, 1)[:, None] * (stops[begin + 1] - stops[begin])
    at += np.stack([_wander(count, 2 * rate, rng) * s for s in (50, 40, 50)], axis=-1)
    yaw, pitch, roll = (_wander(count, 1.5 * rate, rng) * s for s in (1.5, 0.5, 0.5))
    places = [survey.Place(*map(float, p)) for p in zip(*at.T, yaw, pitch, roll, strict=True)]

    moments, wait, gain = [], 0.0, 1.0
    for i, place in enumerate(places):
        if rng.random() < 0.01:
            gain = rng.uniform(0.65, 1.3)  # the camera adapts to the light
        if rng.random() < gaps:
            wait = time[i] + rng.uniform(0.2, 1.0)
        if time[i] < wait:
            continue
        move = (at[i] - at[max(i - 1, 0)])[:2] * rate / 60  # open for a sixtieth of a second
        smear = tuple(move * FOCAL * size[0] / place.distance)
        moments.append(Moment(float(time[i]), place, smear, gain))
    return moments


def sensed(moments: list[Moment], rng, off=150.0, turned=3.0) -> list[survey.Place]:
    """Where the drone's motion sensors say it was: wrong by up to `off` mm, `turned` degrees."""
    count = len(moments)
    errors = [np.clip(_wander(count, 60, rng) / 2, -1, 1) for _ in range(6)]
    errors[:3] = np.array(errors[:3]) * off / np.sqrt(3)
    errors[3:] = np.array(errors[3:]) * [[turned], [turned / 2], [turned / 2]]
    return [
        replace(
            m.place,
            x=m.place.x + e[0],
            y=m.place.y + e[1],
            distance=m.place.distance + e[2],
            yaw=m.place.yaw + e[3],
            pitch=m.place.pitch + e[4],
            roll=m.place.roll + e[5],
        )
        for m, e in zip(moments, np.array(errors).T, strict=True)
    ]
