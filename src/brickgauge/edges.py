"""Finds both edges of a joint in colour profiles that run straight across it.

A profile is explained as what a camera sees of brick, mortar, brick. The mortar lies deeper than
the bricks, and that does three things. It gets darker towards the bricks. In the sun one brick
throws a shadow on it. And seen at an angle, the side of a brick shows, which looks like brick but
is no part of its face. How deep, how dark and how sunny is the same for all joints of a photo, so
that is decided once, on many joints. Then every joint is adjusted until it fits.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import ndtr

from brickgauge.photo import encode

FEW, MANY = 60, 150  # joints of each direction that decide on what they have in common: first, then
BRICK = 15  # places at each end of a profile that are surely brick
FAVOUR = 5.0  # the hue counts at most this much more than the brightness
STEP, STRONGEST = 0.7, 4  # strengths tried for the camera's sharpening: 0 to 4 steps
ALIKE = 0.4  # millimetres of a brick's side seen: closer than this is the same in the trials
HALO = 1.2  # pixels: how far sharpening reaches
TRUST = 7.0  # neighbouring joints err together: one in so many counts
DEPTHS = 1.0, 3.0  # millimetres, to start from
SLANTS = (-0.7, 0.0, 0.7), (-0.5, -1.2)  # the same; the sun is above, so its light goes down
DARKER = 0.12  # how much darker an ordinary joint gets at its edges, for each millimetre of depth
SUNNY = np.array([0.5, 0.7, 0.7])  # share and slants of an ordinary sun
USUAL = 3.0  # millimetres: the mortar seldom sits much deeper than this
LESS_SKY = 0.08  # share of the light that the worn edge of a brick loses
WORN = 0.5  # average slope of that edge

# Limits of what joints have in common: both blurs, depth, hollow, sun, both slants, corner. A
# joint is always darker at its edges, and the sun always shines down.
_LOW = np.array([np.log(0.3), np.log(0.3), np.log(0.05), 0.1, 0.0, -1.8, -1.8, 0.3])
_HIGH = np.array([np.log(4.0), np.log(4.0), np.log(8.0), 0.8, 0.9, 1.8, -0.25, 3.0])
_PLACE = np.array([[0, 2, 3, 4, 5, 7], [1, 2, 3, 4, 6, 7]])  # of each direction in that order
_SUN = [4, 5, 6]


@dataclass(frozen=True)
class Look:
    """What all joints of a photo that run the same way have in common."""

    blur: float  # millimetres
    depth: float  # millimetres from the face of the bricks to the mortar
    hollow: float  # how much darker the mortar is where it meets a brick
    sun: float  # share of the light that comes from the sun
    slant: (
        float  # how far the way to the sun moves for each millimetre of depth; < 0: over the first
    )
    corner: float  # millimetres of worn edge


@dataclass(frozen=True)
class Seen:
    """Profiles across the joints of one direction: n x places x 3."""

    profiles: np.ndarray
    aside: np.ndarray  # n: how far the line of sight moves for each millimetre of depth


@dataclass(frozen=True)
class Fit:
    first: np.ndarray  # position of the first edge, millimetres from the middle of the profile
    last: np.ndarray
    error: np.ndarray  # n x 2: standard error of each edge
    shared: np.ndarray  # n x 2: what an error in the look adds, the same way in all joints
    clear: np.ndarray  # n x 2: colour step at each edge, in units of the leftover noise


def choose(
    seen: tuple[Seen, Seen], reach: float, pixel: float
) -> tuple[tuple[Seen, Seen], list[tuple[Look, np.ndarray]]]:
    """The joints as they were before the camera sharpened them, and the look behind them.

    `seen` holds the vertical joints, left to right, and the horizontal ones, top to bottom.
    `pixel` is the size of a pixel on the wall. Each look comes with its covariance.
    """
    places = _places(seen[0], reach)
    few = tuple(_some(s, FEW) for s in seen)
    common, strength = _sharpening(few, places, pixel)
    seen = tuple(_softened(s, _halo(places, pixel, strength)) for s in seen)
    mixes = _hues(seen)
    seen = tuple(replace(s, profiles=s.profiles @ mixes) for s in seen)
    many = [_some(s, MANY) for s in seen]
    tried = [_try_all(many[way], places, _look(common, way)) for way in (0, 1)]
    cuts, left = zip(*tried, strict=True)
    _, common, _, doubt = _settle(many, places, common, cuts, [np.median(x) for x in left])
    doubt += _strange(common)
    return seen, [(_look(common, way), doubt[np.ix_(_PLACE[way], _PLACE[way])]) for way in (0, 1)]


def _sharpening(few: tuple[Seen, Seen], places: np.ndarray, pixel: float) -> tuple:
    """The look and the strength of the sharpening that together explain the photo best.

    A sharpened photo has a bright rim on the bricks, which passes for sunlight on their edges.
    The misfit can rise a little before it falls, so the search starts from two strengths far
    apart and then moves to the neighbours of the better one.
    """
    tried = {k: _resharpened(few, places, pixel, k * STEP) for k in (0, 2)}
    best = None
    while best != (best := min(tried, key=lambda k: tried[k][0])):
        for k in (best - 1, best + 1):
            if 0 <= k <= STRONGEST and k not in tried:
                tried[k] = _resharpened(few, places, pixel, k * STEP)
    here, common = tried[best]
    if best in (0, STRONGEST):
        return common, best * STEP
    before, after = tried[best - 1][0], tried[best + 1][0]
    return common, STEP * (best + (before - after) / (before - 2 * here + after + 1e-9) / 2)


def _resharpened(
    few: tuple[Seen, Seen], places: np.ndarray, pixel: float, strength: float
) -> tuple:
    """How badly the best look explains the photo, if it was sharpened this much, and that look.

    Undoing the sharpening smooths the photo, and any smooth photo is easy to explain. So the
    joints explained are sharpened again and compared with the photo as it was taken.
    """
    halo = _halo(places, pixel, strength)
    soft = [_softened(s, halo) for s in few]
    mixes = _hues(soft)
    soft = [replace(s, profiles=s.profiles @ mixes) for s in soft]
    common, cuts = _first_look(soft, places)
    misfit = 0.0
    for way in (0, 1):
        shares = _shares(places, cuts[way], soft[way].aside, _look(common, way))
        light = (soft[way].profiles - _explained(shares, soft[way].profiles)) @ np.linalg.inv(mixes)
        off = np.clip(halo @ encode(light), 0, 1) - encode(few[way].profiles)
        misfit += np.log((off**2).sum((1, 2)) + 1e-12).sum()
    return misfit, common


def _strange(common: np.ndarray) -> np.ndarray:
    """More doubt about a look with a number on its limit: the way back to an ordinary wall.

    There the number stands in for something else, so the edges may be as far off as that way
    moves them, however well the look explains the photo.
    """
    ordinary = np.r_[DARKER * np.exp(common[2]), np.sign(common[_SUN]) * SUNNY]
    here = common[3:7]
    on_limit = (here <= _LOW[3:7] + 0.02) | (here >= _HIGH[3:7] - 0.02)
    if common[4] == 0:
        on_limit[1:] = False  # no sun, so its place does not matter
    back = np.zeros(len(common))
    back[3:7] = np.where(on_limit, here - ordinary, 0)
    return np.outer(back, back)


def _halo(places: np.ndarray, pixel: float, strength: float) -> np.ndarray:
    """What sharpening does to a profile: it adds the difference from a blurred copy."""
    blurred = np.exp(-0.5 * ((places[:, None] - places) / (HALO * pixel)) ** 2)
    blurred /= blurred.sum(1, keepdims=True)
    return np.eye(len(places)) * (1 + strength) - strength * blurred


def _softened(seen: Seen, halo: np.ndarray) -> Seen:
    """The joints before sharpening, which a camera does on the tones of the file, not on light."""
    tone = np.maximum(np.linalg.solve(halo, encode(seen.profiles)), 0)
    light = np.where(tone <= 0.04045, tone / 12.92, ((tone + 0.055) / 1.055) ** 2.4)
    return replace(seen, profiles=light.astype(np.float32))


def _hues(seen: tuple[Seen, Seen]) -> np.ndarray:
    """Three mixes of the colours, in which bricks are about equally blotchy.

    Blotches change the brightness of a brick much more than its hue. Pale bricks and light
    mortar are equally bright, so there the hue has to tell where the mortar begins.
    """
    blotches = []
    for s in seen:
        for brick in np.split(s.profiles, [BRICK, -BRICK], axis=1)[::2]:
            off = brick - brick.mean(1, keepdims=True)
            blotches.append(np.einsum("npc,npd->ncd", off, off) / (BRICK - 1))
    strength, mixes = np.linalg.eigh(np.median(np.concatenate(blotches), axis=0))
    strength = np.sqrt(np.maximum(strength, 0) / strength[-1])
    return mixes / np.maximum(strength, 1 / FAVOUR)


def _first_look(few: tuple[Seen, Seen], places: np.ndarray) -> tuple[np.ndarray, list]:
    """The look of both directions that explains a few joints best, and their edges."""
    tried = {}
    for depth in DEPTHS:
        for way, slants in enumerate(SLANTS):
            tried[way, depth, None] = _try_all(few[way], places, Look(0.6, depth, 0.3, 0, 0, 1.5))
            for slant in slants:
                look = Look(0.6, depth, 0.3, 0.5, slant, 1.5)
                tried[way, depth, slant] = _try_all(few[way], places, look)
    usual = [min(np.median(t[1]) for key, t in tried.items() if key[0] == way) for way in (0, 1)]

    starts = []
    for depth in DEPTHS:
        for slants in [(None, None), *product(*SLANTS)]:
            cuts, left = zip(*(tried[way, depth, slants[way]] for way in (0, 1)), strict=True)
            misfit = sum(np.log(1 + left[way] / usual[way]).sum() for way in (0, 1))
            sun = (0, 0, 0) if slants[0] is None else (0.5, *slants)
            common = np.array([*np.log([0.6, 0.6, depth]), 0.3, *sun, 1.5])
            starts.append((misfit, len(starts), common, cuts))
    ends = [_settle(few, places, *start[2:], usual) for start in sorted(starts)[:4]]
    _, common, cuts, _ = min(ends, key=lambda end: end[0])
    return common, cuts


def fit(seen: Seen, reach: float, look: Look, doubt: np.ndarray) -> Fit:
    """Both edges of each joint. `doubt` is the covariance of the look."""
    places = _places(seen, reach)
    parts = []
    for start in range(0, len(seen.aside), 256):
        part = Seen(seen.profiles[start : start + 256], seen.aside[start : start + 256])
        parts.append(_fit(part, places, look, doubt))
    return Fit(*(np.concatenate(columns) for columns in zip(*parts, strict=True)))


def _fit(seen: Seen, places: np.ndarray, look: Look, doubt: np.ndarray) -> tuple:
    cuts, _ = _try_all(seen, places, look)
    for _ in range(3):
        rest, slopes, _ = _slopes(seen, places, cuts, look)
        cuts = _moved(cuts, _solve(slopes, rest))
    rest, slopes, colours = _slopes(seen, places, cuts, look, looks=True)
    edge, common = slopes[..., :2], slopes[..., 2:]
    noise = np.sqrt((rest**2).sum((1, 2)) / (rest[0].size - 11))
    square = np.einsum("nick,nicl->nkl", edge, edge) + 1e-12 * np.eye(2)
    error = noise[:, None] * np.sqrt(np.diagonal(np.linalg.inv(square), axis1=1, axis2=2))
    pull = np.linalg.solve(square, np.einsum("nick,nicl->nkl", edge, common))
    shared = np.sqrt(np.einsum("nkl,lm,nkm->nk", pull, doubt, pull))
    step = np.linalg.norm(colours[:, 2:] - colours[:, :2], axis=2)
    return cuts[:, 0], cuts[:, 1], error, shared, step / noise[:, None] / np.sqrt(3)


def _places(seen: Seen, reach: float) -> np.ndarray:
    return np.linspace(-reach, reach, seen.profiles.shape[1])


def _some(seen: Seen, number: int) -> Seen:
    step = max(len(seen.aside) // number, 1)
    return Seen(seen.profiles[::step].astype(float), seen.aside[::step])


def _look(common: np.ndarray, way: int) -> Look:
    blur, depth, *others = common[_PLACE[way]]
    return Look(np.exp(blur), np.exp(depth), *others)


def _shares(places: np.ndarray, cuts: np.ndarray, aside: np.ndarray, look: Look) -> np.ndarray:
    """How much of the first brick, the last brick and the mortar each place shows."""
    first, last, aside = cuts[:, :1], cuts[:, 1:], aside[:, None]
    deep, sky = look.depth, 1 - look.sun

    def past(edge: np.ndarray) -> np.ndarray:
        return ndtr((places - edge) / look.blur)

    left = first + np.maximum(-aside, 0) * deep  # between the face and this shows the side
    right = np.maximum(last - np.maximum(aside, 0) * deep, left)
    past_first, past_last, past_left, past_right = map(past, (first, last, left, right))

    met = places + aside * deep  # where the line of sight meets the mortar
    near = np.exp(-np.maximum(met - first, 0) / (deep + 0.1))
    near = np.minimum(near + np.exp(-np.maximum(last - met, 0) / (deep + 0.1)), 1)
    if look.slant < 0:
        lit = past(np.clip(first - (aside + look.slant) * deep, left, right)) - past_right
    else:
        lit = past_left - past(np.clip(last - (aside + look.slant) * deep, left, right))
    mortar = sky * (1 - look.hollow * near) * (past_left - past_right) + look.sun * lit

    side = np.abs(aside) * deep + 1e-6
    bricks = []
    for face, flank, inward, sunny in (
        (1 - past_first, past_first - past_left, places - first, look.slant),
        (past_last, past_right - past_last, last - places, -look.slant),
    ):
        worn = np.clip(1 + inward / look.corner, 0, 1)
        dim = 1 - look.hollow * np.clip(inward / side, 0, 1)
        bricks.append(
            face * (1 + (WORN * look.sun * sunny - LESS_SKY) * worn)
            + flank * (sky * dim + look.sun * max(sunny, 0))
        )
    return np.stack([*bricks, mortar], -1)


def _explained(shares: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """What is left of `colours` after the best mix of the shares."""
    basis = np.linalg.qr(shares)[0]
    return colours - basis @ (np.swapaxes(basis, 1, 2) @ colours)


def _try_all(seen: Seen, places: np.ndarray, look: Look) -> tuple[np.ndarray, np.ndarray]:
    """The edges of the best plausible joint, n x 2, and the squared error it leaves."""
    best, left = np.empty((len(seen.aside), 2)), (seen.profiles**2).sum((1, 2))
    alike = np.round(seen.aside * look.depth / ALIKE)
    for k in np.unique(alike):
        some = np.flatnonzero(alike == k)
        cuts, flat = _catalogue(len(places), places[-1], float(k * ALIKE / look.depth), look)
        found = np.moveaxis(seen.profiles[some], 1, 0).reshape(len(places), -1).astype(np.float32)
        found = ((flat @ found).reshape(len(cuts), 3, len(some), 3) ** 2).sum((1, 3))
        best[some] = cuts[found.argmax(0)]
        left[some] -= found.max(0)
    return best, np.maximum(left, 1e-12)


@lru_cache(maxsize=100)
def _catalogue(size: int, reach: float, aside: float, look: Look) -> tuple[np.ndarray, np.ndarray]:
    """Every joint worth trying, as edges and as an orthogonal basis for what they show."""
    first, last = np.meshgrid(np.arange(-14, 5.0), np.arange(-4, 15.0), indexing="ij")
    cuts = np.column_stack([first.ravel(), last.ravel()])
    cuts = cuts[(cuts[:, 1] - cuts[:, 0] >= 3) & (cuts[:, 1] - cuts[:, 0] <= 24)]
    shares = _shares(np.linspace(-reach, reach, size), cuts, np.full(len(cuts), aside), look)
    basis = np.linalg.qr(shares)[0].astype(np.float32)
    return cuts, np.moveaxis(basis, 2, 1).reshape(-1, size)


def _slopes(
    seen: Seen, places: np.ndarray, cuts: np.ndarray, look: Look, looks: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the joints leave unexplained, how that falls with each unknown, and the colours."""
    shares = _shares(places, cuts, seen.aside, look)
    basis = np.linalg.qr(shares)[0]
    across = np.swapaxes(shares, 1, 2)
    colours = np.linalg.solve(across @ shares + 1e-9 * np.eye(3), across @ seen.profiles)
    changes = []
    for move in ((0.02, 0), (0, 0.02)):
        changes.append((_shares(places, cuts + move, seen.aside, look) - shares) / 0.02)
    if looks:
        for name in ("blur", "depth", "hollow", "sun", "slant", "corner"):
            size = getattr(look, name) if name in ("blur", "depth") else 1.0  # their logarithm
            other = replace(look, **{name: getattr(look, name) + 0.01 * size})
            changes.append((_shares(places, cuts, seen.aside, other) - shares) / 0.01)
    slopes = [change @ colours for change in changes]
    slopes = [slope - basis @ (np.swapaxes(basis, 1, 2) @ slope) for slope in slopes]
    rest = seen.profiles - basis @ (np.swapaxes(basis, 1, 2) @ seen.profiles)
    return rest, np.stack(slopes, -1), colours


def _moved(cuts: np.ndarray, step: np.ndarray) -> np.ndarray:
    cuts = cuts + np.clip(step, -0.7, 0.7)
    cuts[:, 1] = np.maximum(cuts[:, 1], cuts[:, 0] + 1)
    return cuts


def _trend(seen: Seen, cuts: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights that turn joint widths into their trend with the angle of view, and its variance."""
    angle = np.abs(seen.aside) - np.abs(seen.aside).mean()
    width = cuts[:, 1] - cuts[:, 0]
    weight = np.ones(len(width))
    for _ in range(4):
        pull = weight * (angle - (weight * angle).sum() / weight.sum())
        off = width - (pull @ width) / (pull @ angle) * angle
        off = off - np.median(off)
        spread = 1.4826 * np.median(np.abs(off)) + 0.1
        weight = np.clip(1 - (off / (4.5 * spread)) ** 2, 0, None) ** 2
    pull = pull / (pull @ angle)
    return pull, (pull @ pull) * spread**2


def _settle(
    seen: list[Seen], places: np.ndarray, common: np.ndarray, cuts: list, usual: list
) -> tuple[float, np.ndarray, list, np.ndarray]:
    """Adjusts edges and look together. Returns the misfit, the look, the edges, the covariance.

    Two things help to tell the depth. Joints at the edge of the photo, where the view is most
    slanted, are as wide as the others. And no wall has very deep mortar.
    """
    fixed = common[4] == 0  # no sun, so nothing to learn about it
    cuts = list(cuts)
    for _ in range(3):
        for way in (0, 1):
            rest, slopes, _ = _slopes(seen[way], places, cuts[way], _look(common, way))
            cuts[way] = _moved(cuts[way], _solve(slopes, rest))
    trends = [_trend(seen[way], cuts[way]) for way in (0, 1)]

    def misfit(common: np.ndarray, cuts: list) -> float:
        total = np.exp(2 * common[2]) / USUAL**2 / TRUST
        for way, (pull, variance) in enumerate(trends):
            shares = _shares(places, cuts[way], seen[way].aside, _look(common, way))
            left = (_explained(shares, seen[way].profiles) ** 2).sum((1, 2))
            total += np.log(1 + left / usual[way]).sum()
            total += (pull @ (cuts[way][:, 1] - cuts[way][:, 0])) ** 2 / variance / TRUST
        return total

    now, caution = misfit(common, cuts), 0.01
    for _ in range(25):
        square, slope, follow = np.zeros((8, 8)), np.zeros(8), []
        depth = np.exp(2 * common[2]) / USUAL**2 / TRUST
        square[2, 2], slope[2] = 2 * depth, -depth
        for way, (pull, variance) in enumerate(trends):
            here = np.ix_(_PLACE[way], _PLACE[way])
            rest, slopes, _ = _slopes(seen[way], places, cuts[way], _look(common, way), looks=True)
            weight = 1 / (usual[way] + (rest**2).sum((1, 2)))
            both = np.einsum("nick,nicl->nkl", slopes, slopes, optimize=True)
            down = np.einsum("nick,nic->nk", slopes, rest, optimize=True)
            edge = both[:, :2, :2]
            edge = edge + (1e-9 * np.trace(edge, axis1=1, axis2=2)[:, None, None] + 1e-15) * np.eye(
                2
            )
            drag = np.linalg.solve(edge, both[:, :2, 2:])  # how the edges follow the look
            step = np.linalg.solve(edge, down[:, :2, None])[..., 0]
            square[here] += np.einsum("n,nkl->kl", weight, both[:, 2:, 2:] - both[:, 2:, :2] @ drag)
            slope[_PLACE[way]] += weight @ (
                down[:, 2:] - np.einsum("nek,ne->nk", drag, down[:, :2])
            )
            wider = -pull @ (drag[:, 1] - drag[:, 0])
            trend = pull @ (cuts[way][:, 1] - cuts[way][:, 0] + step[:, 1] - step[:, 0])
            square[here] += np.outer(wider, wider) / variance / TRUST
            slope[_PLACE[way]] -= wider * trend / variance / TRUST
            follow.append((drag, step))
        for _ in range(6):
            free = ~((common <= _LOW + 1e-9) & (slope < 0) | (common >= _HIGH - 1e-9) & (slope > 0))
            free[_SUN] &= not fixed
            some = square[np.ix_(free, free)]
            move = np.zeros(8)
            damp = caution * (np.diag(some) + 1e-6 * len(cuts[0]))
            move[free] = np.linalg.solve(some + np.diag(damp), slope[free])
            new = np.clip(common + np.clip(move, -0.4, 0.4), _LOW, _HIGH)
            if fixed:
                new[_SUN] = common[_SUN]
            move = new - common
            moved = [
                _moved(cuts[way], step - drag @ move[_PLACE[way]])
                for way, (drag, step) in enumerate(follow)
            ]
            then = misfit(new, moved)
            if then < now:
                break
            caution = caution * 5 + 1e-4
        else:
            break
        gain, now, common, cuts, caution = now - then, then, new, moved, caution / 5
        if gain < 1e-3 * len(cuts[0]):
            break
    if fixed:
        square[_SUN] = square[:, _SUN] = 0
    return now, common, cuts, np.linalg.pinv(square, hermitian=True)


def _solve(slopes: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """The step of the unknowns that takes away most of what is left."""
    square = np.einsum("nick,nicl->nkl", slopes, slopes)
    down = np.einsum("nick,nic->nk", slopes, rest)
    return np.linalg.solve(square + 1e-12 * np.eye(square.shape[1]), down[..., None])[..., 0]
