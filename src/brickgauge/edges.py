"""Finds both edges of a joint in colour profiles that run straight across it.

A profile is explained as flat bands of colour seen through a blur: brick, joint, brick. The edges
are where the bands meet. All plausible joints are tried first, then the best one is adjusted
until it fits.

A joint in the shade gets darker towards its edges. In the sun it has one more band instead, the
shadow of the brick beside it. Both are the same for all the joints of a photo that run the same
way, so that is decided once, on many joints together.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

BLUR = 0.8  # millimetres: the lens, the rounded edge of a brick and its roughness together
HOLLOW = 4.0  # millimetres over which a joint in the shade gets darker towards its edges
SHADES = ("shade", "first", "last")  # in the sun: the edge that throws a shadow into the joint
_WIDTHS = (1.5, 2.5, 4.0, 6.0)  # shadows tried, millimetres


@dataclass(frozen=True)
class Fit:
    first: np.ndarray  # position of the first edge, millimetres from the middle of the profile
    last: np.ndarray
    error: np.ndarray  # n x 2: standard error of each edge
    clear: np.ndarray  # n x 2: colour step at each edge, in units of the leftover noise


def choose(profiles: np.ndarray, reach: float) -> str:
    """The shade that explains the joints of this photo best.

    Without a shadow both sides explain the photo equally well and neither gains much.
    """
    some = profiles[:: max(1, len(profiles) // 300)]
    left = {s: np.log(_try_all(some, reach, s)[1] + 1e-12) for s in SHADES}
    side = "first" if np.mean(left["first"] < left["last"]) > 0.5 else "last"
    return side if np.median(left["shade"] - left[side]) > 0.2 else "shade"


def fit(profiles: np.ndarray, reach: float, shade: str) -> Fit:
    t = np.linspace(-reach, reach, profiles.shape[1])
    cuts, error, clear = _adjust(profiles, t, _try_all(profiles, reach, shade)[0], shade)
    return Fit(cuts[:, 0], cuts[:, -1], error[:, [0, -1]], clear[:, [0, -1]])


def _bands(t: np.ndarray, cuts: np.ndarray, shade: str):
    """Share of each band at each place: n x places x bands, and the rise at each cut."""
    z = (t[None, :, None] - cuts[:, None, :]) / BLUR
    step = ndtr(z)
    ones = np.ones_like(step[..., :1])
    share = np.concatenate([ones, step], axis=2) - np.concatenate([step, 0 * ones], axis=2)
    if shade == "shade":
        near = np.exp(-np.abs(t[None, :, None] - cuts[:, None, :]) / HOLLOW)
        dark = (step[..., :1] - step[..., -1:]) * near.sum(axis=2, keepdims=True)
        share = np.concatenate([share, dark], axis=2)
    return share, np.exp(-0.5 * z**2) / (BLUR * np.sqrt(2 * np.pi))


@lru_cache
def _catalogue(size: int, reach: float, shade: str):
    """Every joint worth trying, as cuts and as an orthogonal basis for its bands."""
    first, last = np.meshgrid(np.arange(-14, 5.0), np.arange(-4, 15.0), indexing="ij")
    cuts = np.column_stack([first.ravel(), last.ravel()])
    cuts = cuts[(cuts[:, 1] - cuts[:, 0] >= 3) & (cuts[:, 1] - cuts[:, 0] <= 24)]
    if shade != "shade":
        width = np.repeat(_WIDTHS, len(cuts))
        cuts = np.tile(cuts, (len(_WIDTHS), 1))
        middle = cuts[:, 0] + width if shade == "first" else cuts[:, 1] - width
        cuts = np.column_stack([cuts[:, 0], middle, cuts[:, 1]])
        cuts = cuts[(np.diff(cuts, axis=1) >= 1.4).all(axis=1)]
    basis = np.linalg.qr(_bands(np.linspace(-reach, reach, size), cuts, shade)[0])[0]
    return cuts, np.moveaxis(basis, 2, 1).astype(np.float32)


def _try_all(profiles: np.ndarray, reach: float, shade: str):
    """Best joint of the catalogue for each profile and the squared colour error it leaves."""
    cuts, basis = _catalogue(profiles.shape[1], reach, shade)
    centred = (profiles - profiles.mean(axis=1, keepdims=True)).astype(np.float32)
    total = (centred**2).sum(axis=(1, 2))
    best, left = np.empty(len(profiles), int), np.empty(len(profiles))
    flat = basis.reshape(-1, basis.shape[2])
    for start in range(0, len(profiles), 256):
        some = centred[start : start + 256]
        found = flat @ np.moveaxis(some, 1, 0).reshape(some.shape[1], -1)
        found = (found.reshape(len(cuts), -1, len(some), 3) ** 2).sum(axis=(1, 3))
        best[start : start + 256] = found.argmax(axis=0)
        left[start : start + 256] = total[start : start + 256] - found.max(axis=0)
    return cuts[best], np.maximum(left, 0)


def _adjust(profiles, t, cuts, shade: str, rounds=5):
    """Moves the cuts to the exact best fit (Gauss-Newton with the colours solved each time)."""
    cuts = cuts.copy()
    n, size, _ = profiles.shape
    for turn in range(rounds + 1):
        share, rise = _bands(t, cuts, shade)
        basis, upper = np.linalg.qr(share)
        weights = np.swapaxes(basis, 1, 2) @ profiles
        colours = np.linalg.solve(upper + 1e-9 * np.eye(upper.shape[-1]), weights)
        rest = profiles - basis @ weights
        jump = np.diff(colours[:, : cuts.shape[1] + 1], axis=1)  # n x cuts x 3
        if shade == "shade":  # at its edges the joint has its darker colour
            jump[:, 0] += colours[:, -1]
            jump[:, -1] -= colours[:, -1]
        slope = -(rise[..., None] * jump[:, None])  # n x places x cuts x 3
        flat = slope.reshape(n, size, -1)
        slope = (flat - basis @ (np.swapaxes(basis, 1, 2) @ flat)).reshape(slope.shape)
        square = np.einsum("nikc,nilc->nkl", slope, slope) + 1e-12 * np.eye(cuts.shape[1])
        if turn == rounds:
            break
        pull = np.einsum("nikc,nic->nk", slope, rest)
        cuts += np.clip(np.linalg.solve(square, pull[..., None])[..., 0], -0.7, 0.7)
        cuts[:, 1:] = np.maximum(cuts[:, 1:], cuts[:, :-1] + 0.5)
    noise = np.sqrt((rest**2).sum(axis=(1, 2)) / (3 * size - 3 * share.shape[2]))
    error = noise[:, None] * np.sqrt(np.diagonal(np.linalg.inv(square), axis1=1, axis2=2))
    clear = np.linalg.norm(jump, axis=2) / noise[:, None] / np.sqrt(3)
    return cuts, error, clear
