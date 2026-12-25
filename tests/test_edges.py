import numpy as np
import pytest
from scipy.special import ndtr

from brickgauge import edges

REACH = 22.0
BRICK, JOINT, SHADOW = np.array([[0.30, 0.10, 0.06], [0.42, 0.40, 0.36], [0.05, 0.05, 0.05]])


def profiles(first, last, shadow=0.0, noise=0.01, count=300, seed=1):
    """Brick, joint, brick seen through a blur, with a shadow under the first brick."""
    t = np.linspace(-REACH, REACH, 111)
    rng = np.random.default_rng(seed)
    colour = np.tile(BRICK, (len(t), 1))
    for at, step in ((first, SHADOW - BRICK), (first + shadow, JOINT - SHADOW)):
        colour = colour + ndtr((t - at) / 0.6)[:, None] * step
    colour = colour + ndtr((t - last) / 0.6)[:, None] * (BRICK - JOINT)
    return (colour + rng.normal(0, noise, (count, *colour.shape))).astype(np.float32)


def test_edges_of_a_joint_in_the_shade():
    seen = profiles(-5.3, 6.1)
    found = edges.fit(seen, REACH, edges.choose(seen, REACH))
    assert np.median(found.first) == pytest.approx(-5.3, abs=0.15)
    assert np.median(found.last) == pytest.approx(6.1, abs=0.15)
    assert (found.clear > 1.5).all()


def test_a_shadow_counts_as_joint_and_not_as_brick():
    seen = profiles(-5.3, 6.1, shadow=4.0)
    shade = edges.choose(seen, REACH)
    assert shade == "first"
    found = edges.fit(seen, REACH, shade)
    assert np.median(found.first) == pytest.approx(-5.3, abs=0.15)
    assert np.median(found.last) == pytest.approx(6.1, abs=0.15)


def test_the_stated_error_grows_with_the_noise():
    quiet, loud = (
        edges.fit(profiles(-5, 5, noise=noise), REACH, "shade").error for noise in (0.005, 0.04)
    )
    assert np.median(loud) > 3 * np.median(quiet)
