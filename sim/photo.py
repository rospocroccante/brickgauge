"""Photographs a drawn wall: perspective, lens, light, shadows in the joints, blur, noise, JPEG.

Nothing here is shared with the measuring program except the printed sheet.
"""

from dataclasses import dataclass

import cv2
import numba as nb
import numpy as np

from sim.wall import ROUGH, DrawnWall

TILE = 1024  # side of the noise tiles, half a millimetre per step
CELL = 12.0  # side of the cells used to look bricks up, in millimetres


@dataclass(frozen=True)
class Shot:
    """Where the camera stands and what it does to the picture."""

    size: tuple[int, int] = (4032, 3024)
    focal: float = 3028.0  # 26 mm equivalent at 12 megapixels
    width: float = 1900.0  # millimetres of wall across the picture
    yaw: float = 0.0  # degrees
    pitch: float = 0.0
    roll: float = 0.0
    k1: float = 0.0
    k2: float = 0.0
    blur: float = 1.0  # pixels
    noise: float = 0.01
    sharpen: float = 0.4
    contrast: float = 0.15
    falloff: float = 0.15  # darker corners and a slope of light across the wall
    quality: int = 92


@dataclass(frozen=True)
class Look:
    bricks: tuple = ((150, 78, 58),)  # sRGB
    spread: float = 0.12  # how much the bricks differ from each other
    texture: float = 0.10
    mortar: tuple = (172, 168, 160)
    recess: float = 2.0  # how deep the mortar sits behind the bricks, millimetres
    sun: float = 0.0  # share of the light that comes from one direction
    sun_x: float = 0.3  # sideways travel of that light per millimetre of depth
    sun_y: float = -0.8
    hollow: float = 0.4  # how much darker a deep joint gets at its edges
    corner: float = 2.0  # radius of the brick corners
    smear: float = 2.0  # mortar left on the edges of the bricks


@dataclass(frozen=True)
class Placed:
    """The printed sheet on the wall: centre of its crosses, tilt, picture of the page."""

    x: float
    y: float
    angle: float
    page: np.ndarray  # grey, 0 to 255
    per_mm: float
    centre: tuple[float, float]  # middle of the crosses on the page, millimetres


def linear(srgb):
    c = np.asarray(srgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def encode(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def pose(shot: Shot, x: float, y: float) -> np.ndarray:
    """Matrix from undistorted camera directions to points of the wall, looking at (x, y)."""
    yaw, pitch, roll = np.radians([shot.yaw, shot.pitch, shot.roll])
    turn = (
        cv2.Rodrigues(np.array([0, 0, roll]))[0]
        @ cv2.Rodrigues(np.array([pitch, 0, 0]))[0]
        @ cv2.Rodrigues(np.array([0, yaw, 0]))[0]
    )
    distance = shot.width * shot.focal / shot.size[0]
    eye = np.array([x, y, 0]) - turn.T @ np.array([0, 0, distance])
    wall_to_camera = np.column_stack([turn[:, 0], turn[:, 1], -turn @ eye])
    return np.linalg.inv(wall_to_camera)


def footprint(shot: Shot, x: float, y: float) -> tuple[float, float, float, float]:
    """Rectangle of wall that the photo can see."""
    w, h = shot.size
    s = np.linspace(0, 1, 30)
    edge = np.concatenate(
        [np.c_[s, s * 0], np.c_[s, s * 0 + 1], np.c_[s * 0, s], np.c_[s * 0 + 1, s]]
    )
    rays = (edge * [w, h] - [w / 2, h / 2]) / shot.focal * 1.03
    p = np.c_[rays, np.ones(len(rays))] @ pose(shot, x, y).T
    p = p[:, :2] / p[:, 2:]
    return p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()


def noise_tile(rng, slope: float, smallest: float = 1.0) -> np.ndarray:
    """Noise that repeats, mean 0 and standard deviation 1; a steeper slope is blotchier."""
    f = np.hypot(np.fft.fftfreq(TILE)[:, None], np.fft.fftfreq(TILE)[None])
    f[0, 0] = 1
    shape = f**-slope * np.exp(-((f * smallest) ** 2) * 4)
    shape[0, 0] = 0
    tile = np.fft.ifft2(np.fft.fft2(rng.normal(size=(TILE, TILE))) * shape).real
    return (tile / tile.std()).astype(np.float32)


def lookup(wall: DrawnWall):
    """For each cell of the wall, the bricks that may touch it."""
    x, y, w, h = wall.boxes[:, :4].T
    origin = np.array([(x - w).min(), (y - h).min()]) - 5 * CELL
    end = np.array([(x + w).max(), (y + h).max()]) + 5 * CELL
    nx, ny = np.ceil((end - origin) / CELL).astype(int)
    grid = np.full((ny, nx, 6), -1, np.int32)
    used = np.zeros((ny, nx), int)
    pad = 16.0
    for n in range(len(x)):
        i0, i1 = (
            (np.array([y[n] - h[n] / 2 - pad, y[n] + h[n] / 2 + pad]) - origin[1]) / CELL
        ).astype(int)
        j0, j1 = (
            (np.array([x[n] - w[n] / 2 - pad, x[n] + w[n] / 2 + pad]) - origin[0]) / CELL
        ).astype(int)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if used[i, j] < 6:
                    grid[i, j, used[i, j]] = n
                    used[i, j] += 1
    return grid, origin


@nb.njit(inline="always")
def _side(rough, position):
    p = min(max((position + 1) * 0.5 * (ROUGH - 1), 0.0), ROUGH - 1.001)
    k = int(p)
    return rough[k] + (rough[k + 1] - rough[k]) * (p - k)


@nb.njit(inline="always")
def _hit(x, y, grid, origin, box, rough, radius):
    """Nearest brick, how deep inside it the point is, and which side is nearest."""
    i, j = int((y - origin[1]) / CELL), int((x - origin[0]) / CELL)
    best, who, side = -1e9, -1, 0
    if i < 0 or j < 0 or i >= grid.shape[0] or j >= grid.shape[1]:
        return who, best, side
    for k in range(6):
        n = grid[i, j, k]
        if n < 0:
            break
        dx, dy = x - box[n, 0], y - box[n, 1]
        u, v = box[n, 4] * dx + box[n, 5] * dy, -box[n, 5] * dx + box[n, 4] * dy
        w, h = box[n, 2], box[n, 3]
        top = v + h + _side(rough[n, 0], u / w)
        bottom = h - v + _side(rough[n, 1], u / w)
        left = u + w + _side(rough[n, 2], v / h)
        right = w - u + _side(rough[n, 3], v / h)
        p, q = min(left, right), min(top, bottom)
        if p < radius and q < radius:
            d = radius - np.sqrt((radius - p) ** 2 + (radius - q) ** 2)
        else:
            d = min(p, q)
        if d > best:
            best, who = d, n
            side = (2 if left < right else 3) if p < q else (0 if top < bottom else 1)
    return who, best, side


@nb.njit(parallel=True, cache=True)
def _trace(
    out, matrix, lens, grid, origin, box, rough, paint, shift, tiles, look, mortar, sheet, page
):
    height, width = out.shape[:2]
    focal, k1, k2 = lens
    texture, recess, sun, sun_x, sun_y, hollow, radius, smear = look
    mask = TILE - 1
    for i in nb.prange(height):
        for j in range(width):
            total = np.zeros(3)
            for a in range(2):
                for b in range(2):
                    xd = (j + (b - 0.5) / 2 - (width - 1) / 2) / focal
                    yd = (i + (a - 0.5) / 2 - (height - 1) / 2) / focal
                    u, v = xd, yd
                    for _ in range(6):
                        r2 = u * u + v * v
                        s = 1 + r2 * (k1 + r2 * k2)
                        u, v = xd / s, yd / s
                    z = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
                    x = (matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]) / z
                    y = (matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]) / z

                    dx, dy = x - sheet[0], y - sheet[1]
                    px = (sheet[2] * dx + sheet[3] * dy + sheet[4]) * sheet[6]
                    py = (-sheet[3] * dx + sheet[2] * dy + sheet[5]) * sheet[6]
                    if 0 <= px < page.shape[1] and 0 <= py < page.shape[0]:
                        total += page[int(py), int(px)]
                        continue

                    n, d, side = _hit(x, y, grid, origin, box, rough, radius)
                    tx, ty = int(x * 2), int(y * 2)
                    if d > 0:
                        stain = tiles[2, ty & mask, tx & mask] - 1.3
                        if stain > 0 and d < smear * stain:
                            total += mortar * (0.95 + 0.05 * tiles[1, ty & mask, tx & mask])
                            continue
                        ax, ay = (tx + shift[n, 0]) & mask, (ty + shift[n, 1]) & mask
                        shade = 1 + texture * (0.7 * tiles[0, ay, ax] + 0.7 * tiles[1, ay, ax])
                        if tiles[1, ay, ax] > 2.4:
                            shade *= 0.55
                        if d < radius:
                            slope = (-sun_y, sun_y, -sun_x, sun_x)[side]
                            shade *= 1 + (1 - d / radius) * (0.45 * sun * slope - 0.06)
                        total += paint[n] * max(shade, 0.05)
                    else:
                        lit = 1.0
                        if recess > 0:
                            for step in range(1, 5):
                                f = recess * step / 4
                                if (
                                    _hit(
                                        x + sun_x * f,
                                        y + sun_y * f,
                                        grid,
                                        origin,
                                        box,
                                        rough,
                                        radius,
                                    )[1]
                                    > 0
                                ):
                                    lit = 0.0
                                    break
                        dim = 1 - hollow * min(recess / 3, 1.5) * np.exp(d / (0.9 * recess + 0.1))
                        grain = (
                            1
                            + 0.10 * tiles[1, ty & mask, tx & mask]
                            + 0.05 * tiles[0, ty & mask, tx & mask]
                        )
                        total += mortar * grain * ((1 - sun) * dim + sun * lit)
            out[i, j] = total / 4


def photograph(wall: DrawnWall, shot: Shot, look: Look, placed: Placed, rng) -> np.ndarray:
    """An 8-bit sRGB photo, height x width x 3."""
    n = len(wall.boxes)
    grid, origin = lookup(wall)
    turn = np.radians(wall.boxes[:, 4])
    box = np.column_stack([wall.boxes[:, :2], wall.boxes[:, 2:4] / 2, np.cos(turn), np.sin(turn)])
    base = linear(look.bricks)[rng.integers(len(look.bricks), size=n)]
    paint = base * np.exp(
        rng.normal(0, look.spread, (n, 1)) + rng.normal(0, look.spread / 4, (n, 3))
    )
    tiles = np.stack([noise_tile(rng, 1.2), noise_tile(rng, 0.3, 2.0), noise_tile(rng, 0.8, 22.0)])
    tilt = np.radians(placed.angle)
    sheet = np.array(
        [placed.x, placed.y, np.cos(tilt), np.sin(tilt), *placed.centre, placed.per_mm]
    )
    out = np.empty((shot.size[1], shot.size[0], 3), np.float32)
    _trace(
        out,
        pose(shot, 0, 0),
        np.array([shot.focal, shot.k1, shot.k2]),
        grid,
        origin,
        box,
        wall.rough,
        paint,
        rng.integers(TILE, size=(n, 2)),
        tiles,
        np.array(
            [
                look.texture,
                look.recess,
                look.sun,
                look.sun_x,
                look.sun_y,
                look.hollow,
                look.corner,
                look.smear,
            ]
        ),
        linear(look.mortar),
        sheet,
        0.03 + 0.82 * linear(placed.page),
    )
    return develop(out, shot, rng)


def develop(light: np.ndarray, shot: Shot, rng) -> np.ndarray:
    """What a phone does between the light and the file."""
    h, w = light.shape[:2]
    y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j].astype(np.float32)
    way = rng.uniform(0, 2 * np.pi)
    fall = 1 + shot.falloff * (0.6 * (np.cos(way) * x + np.sin(way) * y) - 0.4 * (x**2 + y**2))
    light = cv2.GaussianBlur(light * fall[..., None], (0, 0), shot.blur)
    light *= 0.42 / np.percentile(light[::8, ::8], 85)
    grain = rng.standard_normal(light.shape, np.float32)
    light += grain * shot.noise * np.sqrt(np.maximum(light, 0) * 0.5 + 0.02)
    tone = encode(light).astype(np.float32)
    tone -= shot.contrast * np.sin(2 * np.pi * tone) / (2 * np.pi)
    tone += shot.sharpen * (tone - cv2.GaussianBlur(tone, (0, 0), 1.2))
    return (np.clip(tone, 0, 1) * 255 + 0.5).astype(np.uint8)
