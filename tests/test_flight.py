"""A whole flight, from the take-off to the measured wall. Only the wall and the drone are drawn."""

from argparse import Namespace

import numpy as np
import pytest

from brickgauge.whole import workers
from sim import campaign, flight
from sim.drone import Trouble


def test_a_wall_is_flown_joined_and_measured(tmp_path):
    given = Namespace(wide=2.4, high=1.6, distance=2.0, wind=0.05, seed=None, out=tmp_path)
    with workers(2) as pool:
        result = flight.run(3040, given, pool)
    assert result["ended"] == "done"
    assert result["photos"] == 2 and result["skipped"] == 0
    assert result["wrong_fixes"] == 0
    assert result["nearest"] > 1.5
    assert result["ghosts"] == 0
    assert result["bricks"] > 0.8 * result["in_view"]
    joints = campaign.joints([result], "bed", "perpend")
    off = np.abs(joints[:, 0] - joints[:, 1])
    assert np.median(off) < 0.5
    assert np.mean(off < 2 * joints[:, 2]) > 0.9
    assert (tmp_path / "3040" / "wall.jpg").exists()


@pytest.mark.parametrize("slide", [(0, 0, -0.4), (0.3, 0, 0)])
def test_a_slide_that_the_drone_does_not_measure_is_seen_in_the_video(slide):
    pilot, drone, film = flight.fly(3021, 4.8, 2.7, 3021, 0.05, 2.0, Trouble(slide=(112, slide)))
    assert "own speeds" in pilot.failed and drone.nearest > 1.3 and len(film.errors()) > 100
