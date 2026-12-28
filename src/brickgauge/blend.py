"""One picture of the whole wall, straight on, from the photos that cover it.

Every photo is laid flat on the wall and its light is matched to that of its neighbours. Each part
of the wall comes from the photo that saw it most squarely, unless that one is blurred or burnt out
and another is not. Where photos meet, broad shades pass
into each other over a wide strip and fine detail over a narrow one, so that no line shows.
"""

import pathlib
from collections.abc import Iterator
from concurrent.futures import Executor
from dataclasses import dataclass
from itertools import batched

import cv2
import numpy as np

from brickgauge import photo
from brickgauge.camera import Camera
from brickgauge.join import Relief

LEVELS = 6
CELL = 2**LEVELS  # pixels; photos are laid on a grid of this step, and light is compared on it
FINE = 4  # pixels; who owns what is decided on a grid of this step
LARGEST = 120e6  # pixels of the picture of the wall
ALIKE = 0.15  # photos whose detail differs by less, as a logarithm, are equally sharp
BURNT = 0.95  # light from which on a photo may show less than there was
PALE = 0.35  # light in all three colours from which on a burnt spot is mortar, not brick
PIECE = 48  # cells on a side: what a photo gives is laid in pieces no larger, a gigabyte each
AT_ONCE = 4  # pieces laid at the same time: each hands over some 100 MB
SMUDGE = 0.1  # by how much blending may change the light of a photo, 0 to 1


@dataclass(frozen=True)
class Look:
    """What one photo shows of the wall, cell by cell."""

    left: int  # of the window it covers in the picture of the wall, in cells
    top: int
    light: np.ndarray  # log of the usual light of each cell; NaN where burnt out or not all seen
    detail: np.ndarray  # log of how much fine detail each cell shows; NaN where not all is seen
    burnt: np.ndarray  # share of each cell that is burnt out
    square: np.ndarray  # how far from square on each cell was seen
    across: np.ndarray  # place of each cell in the photo, -1 to 1 along its longer side
    seen: np.ndarray  # is it in the photo? In steps of FINE pixels
    colour: np.ndarray  # linear light, in steps of FINE pixels


def canvas(cameras: list[Camera], wall: tuple | None = None) -> Camera:
    """The camera of the picture of the wall: straight on, one pixel a millimetre.

    It is no finer than the photos. It shows all that they show, or no more than `wall`: left,
    top, right and bottom.
    """
    boxes = np.array([c.bounds() for c in cameras])
    left, top = boxes[:, [0, 2]].min(axis=0)
    right, bottom = boxes[:, [1, 3]].max(axis=0)
    if wall:
        left, top = np.maximum([left, top], wall[:2])
        right, bottom = np.minimum([right, bottom], wall[2:])
    largest = np.sqrt(LARGEST / ((right - left) * (bottom - top)))
    scale = min(1.0, max(c.scale for c in cameras), largest)
    width, height = (
        int(np.ceil(side * scale / CELL)) * CELL for side in (right - left, bottom - top)
    )
    middle = ((left + right) / 2, (top + bottom) / 2)
    return Camera((width, height), 1000 * scale, x=middle[0], y=middle[1], distance=1000.0)


def blend(
    files: list[pathlib.Path], cameras: list[Camera], relief: Relief, whole: Camera, pool: Executor
) -> np.ndarray:
    """The picture that `whole`, made by `canvas`, sees. White where no photo shows the wall."""
    number = len(files)
    looks = list(pool.map(_look, files, cameras, [relief] * number, [whole] * number))
    light = _even_light(looks)
    white = _behind_white(looks, light)
    width, height = whole.size
    owner = _owners(looks, (height // FINE, width // FINE))
    sums = [np.zeros((height >> k, width >> k, 3), np.float32) for k in range(LEVELS + 1)]
    shares = [np.zeros(s.shape[:2], np.float32) for s in sums]
    cut = np.full((height, width, 3), 255, np.uint8)  # the same without blending
    jobs = [
        (file, camera, relief, whole, corner, mine, looks[k], light[k], white[k])
        for k, (file, camera) in enumerate(zip(files, cameras, strict=True))
        for corner, mine in _pieces(owner == k)
    ]
    for some in batched(jobs, AT_ONCE, strict=False):
        for job, given in zip(some, pool.map(_layers, *zip(*some, strict=True)), strict=True):
            (left, top), mine = job[4:6]
            picture, layers = given
            for level, (detail, share) in enumerate(layers):
                rows, columns = share.shape
                y, x = (top * CELL) >> level, (left * CELL) >> level
                sums[level][y : y + rows, x : x + columns] += detail
                shares[level][y : y + rows, x : x + columns] += share
            part = cut[top * CELL :, left * CELL :][: len(picture), : picture.shape[1]]
            np.copyto(part, picture, where=_finer(mine)[..., None])
    out = _stacked(sums, shares)
    _unsmudged(out, cut)
    out[~_finer(owner >= 0)] = 255
    return out


def _unsmudged(blended: np.ndarray, cut: np.ndarray) -> None:
    """Takes back what blending changed by much.

    Light may pass from photo to photo. But where two show different things, as of a gutter before
    the wall, one would smear into the other, and a cut is better.
    """
    for top in range(0, len(cut), 1024):  # few rows at a time, to save memory
        rows = np.s_[top : top + 1024]
        change = blended[rows].astype(np.float32) - cut[rows]
        change /= 1 + (np.abs(change).max(axis=2, keepdims=True) / 255 / SMUDGE) ** 4
        blended[rows] = np.round(cut[rows] + change)


def _finer(cells: np.ndarray) -> np.ndarray:
    """In pixels what is given in steps of FINE pixels."""
    return cells.repeat(FINE, axis=0).repeat(FINE, axis=1)


def _stacked(sums: list[np.ndarray], shares: list[np.ndarray]) -> np.ndarray:
    """The picture whose layers, from fine to broad, add up to `sums`. Uses them up."""
    out = None
    while sums:
        layer, share = sums.pop(), shares.pop()
        layer /= np.maximum(share, 1e-3)[..., None]
        if out is not None:
            layer += _doubled(out)
        out = layer
    out *= 255
    out += 0.5
    return np.clip(out, 0, 255, out=out).astype(np.uint8)


def _pieces(mine: np.ndarray) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
    """What one photo gives, piece by piece: left and top in cells, and the part around it.

    Each has room for the broadest layer to fade out. The layers of all pieces add up.
    """
    step = CELL // FINE
    rows, columns = (side // step for side in mine.shape)
    given = mine.reshape(rows, step, columns, step).any(axis=(1, 3))
    if not given.any():
        return
    down, along = (np.flatnonzero(given.any(axis=k)) for k in (1, 0))
    for top in range(down[0], down[-1] + 1, PIECE):
        for left in range(along[0], along[-1] + 1, PIECE):
            bottom, right = min(top + PIECE, down[-1] + 1), min(left + PIECE, along[-1] + 1)
            corner = max(0, left - 2), max(0, top - 2)
            part = np.zeros_like(
                mine[corner[1] * step : (bottom + 2) * step, corner[0] * step : (right + 2) * step]
            )
            here = np.s_[top * step : bottom * step, left * step : right * step]
            y, x = (top - corner[1]) * step, (left - corner[0]) * step
            part[y : y + (bottom - top) * step, x : x + (right - left) * step] = mine[here]
            if part.any():
                yield corner, part


def _doubled(picture: np.ndarray) -> np.ndarray:
    return cv2.pyrUp(picture, dstsize=(picture.shape[1] * 2, picture.shape[0] * 2))


def _between(size: int, step: int, middles: bool) -> np.ndarray:
    """Turns values given every `step` pixels, or in the middle of each step, into one a pixel."""
    at = (np.arange(size) + 0.5) / step - 0.5 if middles else np.arange(size) / step
    last = size // step - 1 if middles else size // step
    at = np.clip(at, 0, last)
    low = np.minimum(np.floor(at).astype(int), max(last - 1, 0))
    out = np.zeros((size, last + 1), np.float32)
    out[np.arange(size), low] = 1 - (at - low)
    out[np.arange(size), np.minimum(low + 1, last)] += at - low
    return out


def _enlarged(cells: np.ndarray, times: int) -> np.ndarray:
    """A value for each of `times` x `times` places in a cell, from one for each cell."""
    down, along = (_between(n * times, times, True) for n in cells.shape[:2])
    return np.einsum("ri,ijc,kj->rkc", down, cells.astype(np.float32), along, optimize=True)


def _places(
    camera: Camera, relief: Relief, whole: Camera, corner, size, step: int
) -> tuple[np.ndarray, np.ndarray]:
    """Where in the photo to find the middle of every `step` pixels of a window of the picture."""
    known = 16 * step  # the way from wall to photo is worked out here only: it is smooth
    (x0, y0), (width, height) = corner, size
    grid = np.meshgrid(np.arange(x0, x0 + width + 1, known), np.arange(y0, y0 + height + 1, known))
    grid = np.stack(grid, axis=-1) + (step - 1) / 2
    at = camera.to_photo(relief.seen(camera, whole.to_wall(grid)))
    down, along = _between(height // step, 16, False), _between(width // step, 16, False)
    x, y = (down @ at[..., k].astype(np.float32) @ along.T for k in (0, 1))
    return x, y


def _look(file: pathlib.Path, camera: Camera, relief: Relief, whole: Camera) -> Look:
    picture, _, _ = photo.load(file)
    wide, high = camera.size
    left, right, top, bottom = camera.bounds()
    corners = whole.to_photo(np.array([[left, top], [right, bottom]])) / CELL
    cells = np.array(whole.size) // CELL  # at least one of them, even for a photo of none
    x0, y0 = np.clip(np.floor(corners[0]).astype(int), 0, cells - 1)
    x1, y1 = np.clip(np.ceil(corners[1]).astype(int), [x0 + 1, y0 + 1], cells)
    corner, size = (x0 * CELL, y0 * CELL), ((x1 - x0) * CELL, (y1 - y0) * CELL)
    x, y = _places(camera, relief, whole, corner, size, FINE)
    seen = (x > 1) & (y > 1) & (x < wide - 2) & (y < high - 2)

    linear = photo.to_linear(picture)
    small = cv2.resize(linear, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA)
    x, y = ((v + 0.5) / FINE - 0.5 for v in (x, y))
    colour = cv2.remap(small, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grey = photo.encode(linear.mean(axis=2)).astype(np.float32)
    detail = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 1.5))
    detail = cv2.resize(detail, small.shape[1::-1], interpolation=cv2.INTER_AREA)
    detail = cv2.remap(detail, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def mean(values):
        return cv2.resize(
            values.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA
        )

    # The middle value, as pale mortar may be burnt out where the bricks are not.
    light = colour.reshape(y1 - y0, CELL // FINE, x1 - x0, CELL // FINE, 3)
    light = np.median(light.swapaxes(1, 2).reshape(y1 - y0, x1 - x0, -1, 3), axis=2)
    light = np.where(light < BURNT, np.log(np.maximum(light, 1e-4)), np.nan)
    detail = np.log(np.maximum(mean(detail), 1e-6))
    whole_cell = mean(seen) > 0.999
    light[~whole_cell], detail[~whole_cell] = np.nan, np.nan
    burnt = mean(colour.max(axis=2) > BURNT)
    middles = np.stack([mean(x), mean(y)], axis=-1) * FINE
    across = (middles - (np.array(camera.size) - 1) / 2) / (max(camera.size) / 2)
    columns, rows = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    wall = whole.to_wall(np.stack([columns, rows], axis=-1) * CELL + CELL / 2 - 0.5)
    square = np.linalg.norm(wall - [camera.x, camera.y], axis=-1) / camera.distance
    colour = colour.astype(np.float16)
    return Look(int(x0), int(y0), light, detail, burnt, square, across, seen, colour)


def _layers(file, camera, relief, whole, corner, mine, look: Look, light, white) -> tuple:
    """One photo laid on the wall, and its layers from fine to broad, each with its share."""
    picture, _, _ = photo.load(file)
    share = mine.astype(np.float32)
    rows, columns = (side * FINE for side in share.shape)
    share = cv2.resize(share, (columns, rows), interpolation=cv2.INTER_LINEAR)
    left, top = corner
    x, y = _places(camera, relief, whole, (left * CELL, top * CELL), (columns, rows), 1)
    colour = cv2.remap(picture, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    cells = _part(light, look, left, top, rows // CELL, columns // CELL)
    linear = photo.to_linear(colour)
    real = linear * np.exp(-_enlarged(cells, CELL))
    burnt = np.clip((linear - 0.9) / 0.08, 0, 1)
    # Where all three colours are burnt out there is no colour left to even.
    real += burnt.min(axis=2, keepdims=True) * (real.max(axis=2, keepdims=True) - real)
    # What is burnt out was at least as light as it looks. A brick may be so in its red alone:
    # that says nothing about how red it is, so only what is pale is put right.
    if white is None:  # it stays as it was photographed
        white, burnt = linear, burnt.max(axis=2, keepdims=True)
    pale = np.clip((linear.min(axis=2, keepdims=True) - PALE) / 0.15, 0, 1)
    real += pale * burnt * np.maximum(white - real, 0)
    picture = photo.encode(real).astype(np.float32)
    laid = np.round(picture * 255).astype(np.uint8)
    layers = []
    for level in range(LEVELS + 1):
        smaller = cv2.pyrDown(picture) if level < LEVELS else None
        detail = picture if smaller is None else picture - _doubled(smaller)
        layers.append(((detail * share[..., None]).astype(np.float16), share.astype(np.float16)))
        if smaller is not None:
            picture, share = smaller, cv2.pyrDown(share)
    return laid, layers


def _part(cells, look: Look, left: int, top: int, rows: int, columns: int) -> np.ndarray:
    """The cells of a window; those outside the photo are like the nearest one in it."""
    down = np.clip(np.arange(top, top + rows) - look.top, 0, len(cells) - 1)
    along = np.clip(np.arange(left, left + columns) - look.left, 0, cells.shape[1] - 1)
    return cells[np.ix_(down, along)]


def _even_light(looks: list[Look]) -> list[np.ndarray]:
    """How much brighter each photo is than the wall, per cell and colour, as a logarithm.

    Phones and drones set each photo's brightness anew, corners are darker, and daylight changes.
    Where two photos show the same cell the wall is the same, so the rest is the photos' doing.
    """
    known = [
        np.concatenate(
            [np.ones((*look.square.shape, 1)), look.across, _round(look.across)], axis=-1
        )
        for look in looks
    ]
    size = 3 * len(looks) + 2  # brightness and slope of each photo; one darkening of the corners
    rows, sides = [np.zeros((0, size))], [np.zeros((0, 3))]
    for i, j, here, there in _meetings(looks):
        side = looks[i].light[here] - looks[j].light[there]
        both = np.isfinite(side).any(axis=-1)
        row = np.zeros((both.sum(), size))
        row[:, 3 * i : 3 * i + 3] = known[i][here][both][:, :3]
        row[:, 3 * j : 3 * j + 3] = -known[j][there][both][:, :3]
        row[:, -2:] = known[i][here][both][:, 3:] - known[j][there][both][:, 3:]
        rows.append(row)
        sides.append(side[both])
    rows, sides = np.concatenate(rows), np.concatenate(sides)
    # A shade over the whole wall cannot be told from photos that all slope the same way. The slopes
    # are held harder than the brightness, or else a chance trend in brightness makes such a shade.
    # Colour changes from photo to photo, but hardly across one: a tint would grow along the wall.
    bright = _fitted(rows, sides.mean(axis=1), [5, 0.1, 0.1] * len(looks) + [0.5] * 2)
    own = [0.5, 0.02, 0.02] * len(looks) + [0.05] * 2
    out = [bright + _fitted(rows, side - rows @ bright, own) for side in sides.T]
    return [
        k @ np.stack([np.r_[o[3 * i : 3 * i + 3], o[-2:]] for o in out], axis=-1)
        for i, k in enumerate(known)
    ]


def _fitted(rows: np.ndarray, sides: np.ndarray, usual: list[float]) -> np.ndarray:
    """What makes the sides, no larger than usual. Sides that are far off count for little."""
    keep = np.diag(1 / np.array(usual) ** 2)
    rows, sides = rows[np.isfinite(sides)], sides[np.isfinite(sides)]
    out = np.zeros(len(usual))
    for _ in range(8):
        off = np.abs(sides - rows @ out) / 0.03
        weight = 1 / np.maximum(off, 1.0) ** 2 / 0.03**2
        out = np.linalg.solve(rows.T @ (rows * weight[:, None]) + keep, rows.T @ (sides * weight))
    return out


def _behind_white(looks: list[Look], light: list[np.ndarray]) -> list[np.ndarray | None]:
    """The colour of the wall where a photo is burnt out, as other photos tell. None if they do not.

    Pale mortar burns out before the bricks do, and would look grey next to a darker photo. Sky is
    burnt out in the other photos too, or there is a tree.
    """
    told, spoilt = [[np.zeros((0, 3))] for _ in looks], [0] * len(looks)
    step = CELL // FINE
    for i, j, here, there in _meetings(looks):
        for one, other, ours, theirs in ((i, j, here, there), (j, i, there, here)):
            mine, its = (
                looks[k].colour[tuple(slice(p.start * step, p.stop * step) for p in part)]
                for k, part in ((one, ours), (other, theirs))
            )
            burnt = (mine.min(axis=2) > PALE) & (mine.max(axis=2) > 0.98)
            pale = (its.max(axis=2) < 0.9) & (its.min(axis=2) > 0.5 * its.max(axis=2))
            y, x = np.nonzero(burnt & pale)
            told[one].append(its[y, x] * np.exp(-light[other][theirs][y // step, x // step]))
            spoilt[one] += burnt.sum()
    told = [np.concatenate(some) for some in told]
    return [
        np.median(some, axis=0).astype(np.float32) if len(some) > max(100, many / 4) else None
        for some, many in zip(told, spoilt, strict=True)
    ]


def _round(across: np.ndarray) -> np.ndarray:
    square = (across**2).sum(axis=-1, keepdims=True)
    return np.concatenate([square, square**2], axis=-1)


def _meetings(looks: list[Look]):
    """Every two photos that show the same cells, with those cells in each."""
    for i, one in enumerate(looks):
        for j in range(i + 1, len(looks)):
            here, there = _shared(one, looks[j])
            if here is not None:
                yield i, j, here, there


def _blurred(looks: list[Look]) -> np.ndarray:
    """How much less fine detail each photo shows than the others do of the same wall, as a log."""
    square, pull = np.eye(len(looks)) * 1e-3, np.zeros(len(looks))
    for i, j, here, there in _meetings(looks):
        less = looks[j].detail[there] - looks[i].detail[here]
        less = less[np.isfinite(less)]
        if len(less) < 10:
            continue
        square[[i, j], [i, j]] += 1
        square[[i, j], [j, i]] -= 1
        pull[[i, j]] += np.median(less) * np.array([1, -1])
    out = np.linalg.solve(square, pull)
    return np.maximum(out - np.median(out) - ALIKE, 0)


def _shared(one: Look, other: Look) -> tuple:
    """The cells that both windows cover, as a slice of each."""
    a, b = (np.array([look.top, look.left]) for look in (one, other))
    low = np.maximum(a, b)
    high = np.minimum(a + one.square.shape, b + other.square.shape)
    if (high <= low).any():
        return None, None
    return tuple(
        np.s_[low[0] - c[0] : high[0] - c[0], low[1] - c[1] : high[1] - c[1]] for c in (a, b)
    )


def _owners(looks: list[Look], size: tuple[int, int]) -> np.ndarray:
    """The photo that each part is taken from: the one that saw it best. -1 for none."""
    step = CELL // FINE
    best = np.full(size, np.inf, np.float32)
    owner = np.full(size, -1, np.int16)
    for k, (look, blurred) in enumerate(zip(looks, _blurred(looks), strict=True)):
        rows, columns = look.seen.shape
        y, x = look.top * step, look.left * step
        window = np.s_[y : y + rows, x : x + columns]
        # Smoothed, so that single burnt spots do not break the wall into patches.
        burnt = cv2.GaussianBlur(look.burnt, (0, 0), 4.0)
        square = _enlarged((look.square + burnt)[..., None], step)[..., 0] + 2 * blurred
        better = look.seen & (square < best[window])
        best[window][better] = square[better]
        owner[window][better] = k
    return owner
