import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from brickgauge import edges
from brickgauge.photo import encode

REACH = 22.0
PIXEL = 0.7  # millimetres on the wall
BRICK, JOINT, SHADOW = np.array([[0.30, 0.10, 0.06], [0.42, 0.40, 0.36], [0.05, 0.05, 0.05]])


def profiles(first, last, shadow=0.0, noise=0.01, count=300, seed=1, deep=0.0):
    """Joints seen through a blur from one side of the photo to the other.

    With `deep` mortar the side of a brick shows. The first brick can throw a shadow on the
    mortar, and then its own side is as dark.
    """
    t = np.linspace(-REACH, REACH, 111)
    rng = np.random.default_rng(seed)
    aside = np.linspace(-0.4, 0.4, count)
    left = first + np.maximum(-aside, 0) * (0 if shadow else deep)
    lit = np.maximum(first + shadow - aside * deep, left) if shadow else left
    right = last - np.maximum(aside, 0) * deep
    colour = np.tile(BRICK, (count, len(t), 1))
    for at, step in (
        (left, SHADOW - BRICK),
        (lit, JOINT - SHADOW),
        (right, BRICK - JOINT),
    ):
        colour = colour + ndtr((t - at[:, None]) / 0.6)[..., None] * step
    return edges.Seen(colour + rng.normal(0, noise, colour.shape), aside)


def found_in(upright, level):
    seen, looks = edges.choose((upright, level), REACH, PIXEL)
    return [edges.fit(s, REACH, *look) for s, look in zip(seen, looks, strict=True)]


def test_edges_of_a_joint_in_the_shade():
    for found in found_in(profiles(-5.3, 6.1), profiles(-4.0, 5.0, seed=2)):
        assert (found.clear > 1.5).all()
    found, _ = found_in(profiles(-5.3, 6.1), profiles(-4.0, 5.0, seed=2))
    assert np.median(found.first) == pytest.approx(-5.3, abs=0.15)
    assert np.median(found.last) == pytest.approx(6.1, abs=0.15)


def test_a_shadow_counts_as_joint_and_not_as_brick():
    seen = profiles(-5.3, 6.1, shadow=4.0, deep=4.0)
    for found in found_in(seen, seen):  # these bricks are sharper than the program expects
        assert np.median(found.first) == pytest.approx(-5.3, abs=0.5)
        assert np.median(found.last) == pytest.approx(6.1, abs=0.5)


def test_the_side_of_a_brick_does_not_count_as_its_face():
    for found in found_in(profiles(-5.3, 6.1, deep=4.0), profiles(-5.3, 6.1, deep=4.0, seed=2)):
        for part in (slice(0, 40), slice(-40, None)):  # where the side is 1.4 to 1.6 mm wide
            assert np.median(found.first[part]) == pytest.approx(-5.3, abs=0.3)
            assert np.median(found.last[part]) == pytest.approx(6.1, abs=0.3)


def test_blotches_do_not_hide_mortar_of_another_hue():
    """Pale bricks and light mortar are as bright as each other, and each brick has its blotches."""
    pale, light = np.array([0.43, 0.38, 0.30]), np.array([0.39, 0.37, 0.33])
    t = np.linspace(-REACH, REACH, 111)
    joint = ndtr((t + 5.3) / 0.6) - ndtr((t - 6.1) / 0.6)
    rng = np.random.default_rng(3)
    blotches = 0.1 * gaussian_filter1d(rng.normal(size=(300, 111)), 5, axis=1) * np.sqrt(18)
    colour = (pale + joint[:, None] * (light - pale)) * (1 + blotches[..., None])
    seen = edges.Seen(colour + rng.normal(0, 0.001, colour.shape), np.linspace(-0.4, 0.4, 300))
    for found in found_in(seen, seen):
        assert np.percentile(np.abs(found.first + 5.3), 90) < 1
        assert np.percentile(np.abs(found.last - 6.1), 90) < 1


def test_the_rim_that_sharpening_adds_is_not_sunlight():
    """Pale bricks, dark mortar: a camera that sharpens draws a bright rim on the bricks."""
    t = np.linspace(-REACH, REACH, 111)
    pale, dark = np.array([0.45, 0.38, 0.28]), np.array([0.06, 0.06, 0.06])
    joint = ndtr((t + 5.3) / 0.8) - ndtr((t - 6.1) / 0.8)
    light = pale + joint[:, None] * (dark - pale)
    light = light + np.random.default_rng(4).normal(0, 0.004, (300, 111, 3))
    tone = encode(light)
    tone += 2 * (tone - gaussian_filter1d(tone, 1.2 * PIXEL / (t[1] - t[0]), axis=1))
    sharp = np.where(tone <= 0.04045, tone / 12.92, (np.maximum(tone, 0) / 1.055 + 0.052) ** 2.4)
    seen = edges.Seen(np.clip(sharp, 0, 1), np.linspace(-0.4, 0.4, 300))
    for found in found_in(seen, seen):
        assert np.median(found.first) == pytest.approx(-5.3, abs=0.15)
        assert np.median(found.last) == pytest.approx(6.1, abs=0.15)


def test_the_stated_error_grows_with_the_noise():
    quiet, loud = (
        found_in(profiles(-5, 5, noise=n), profiles(-5, 5, noise=n))[0].error for n in (0.005, 0.04)
    )
    assert np.median(loud) > 3 * np.median(quiet)


def test_an_unsure_depth_makes_edges_unsure_where_the_view_is_slanted():
    look = edges.Look(blur=0.6, depth=2.0, hollow=0.2, sun=0.0, slant=0.0, corner=1.5)
    found = edges.fit(profiles(-5.3, 6.1, deep=2.0), REACH, look, np.diag([0, 0.1, 0, 0, 0, 0]))
    assert found.shared[:20, 0].mean() > 2 * found.shared[140:160, 0].mean()


def test_a_look_on_a_limit_is_not_sure():
    ordinary = np.array([-0.5, -0.5, 1.0, 0.3, 0.5, 1.0, -1.0, 1.5])
    for place, limit in ((3, 0.1), (3, 0.8), (4, 0.9), (5, 1.8), (6, -0.25)):
        strange = ordinary.copy()
        strange[place] = limit
        doubt = edges._strange(strange)
        assert doubt[place, place] > 0.2**2
        assert np.count_nonzero(doubt) == 1
    assert not edges._strange(ordinary).any()
