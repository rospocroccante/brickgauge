"""The first flight in the open, by a drone that does what it is asked and by some that do not."""

from types import SimpleNamespace

import numpy as np
import pytest

from brickgauge.nudge import MOVES, Nudge
from sim import drone
from sim.drone import Drone, Trouble, fly

BLIND = SimpleNamespace(look=lambda drone: None)


class Flight:
    def __init__(self, seed=0, wind=0.05, battery=90.0, **trouble):
        self.drone = Drone(seed, wind, battery=battery, trouble=Trouble(**trouble))
        self.pilot, self.orders, self.places = Nudge(), [], []
        fly(self.pilot, self.drone, BLIND, limit=200, watch=self._note)

    def _note(self, velocity, orders):
        self.orders += [order.do for order in orders]
        at = self.drone.place(self.drone.now)
        self.places.append([at.x / 1000, at.y / 1000, at.distance / 1000])

    def strayed(self) -> float:
        """Metres along the ground from the take-off to the furthest place."""
        away = np.array(self.places) - self.places[0]
        return np.linalg.norm(away[:, [0, 2]], axis=1).max()


def test_a_drone_that_obeys_makes_all_the_moves():
    flight = Flight()
    assert flight.pilot.done and flight.pilot.failed is None
    assert flight.orders == ["prepare", "takeoff", "land"]
    assert len(flight.pilot.went) == len(MOVES) + 1
    assert flight.pilot.went[0].startswith("To the right: asked 1.6 m, went 1.")
    assert flight.pilot.went[-1] in [f"After a stop it goes on for {s} s" for s in (0.4, 0.5, 0.6)]
    assert flight.strayed() < 2.5


@pytest.mark.parametrize("lag, fails", [(0.6, False), (1.4, True)])
def test_a_drone_that_answers_too_late_does_not_fly_at_a_wall(lag, fails, monkeypatch):
    monkeypatch.setattr(drone, "_LAG", lag)
    pilot = Flight(wind=0.02).pilot
    assert pilot.disobeyed is fails and ("too late" in (pilot.failed or "")) is fails


def test_a_little_wind_is_no_reason_to_end_it():
    for seed in range(20):
        flight = Flight(seed)
        assert flight.pilot.failed is None, (seed, flight.pilot.went)


@pytest.mark.parametrize("axis", ["right", "forward", "up", "turn"])
def test_a_move_the_wrong_way_ends_it_at_once(axis):
    flight = Flight(makes={axis: -1})
    assert "the drone goes another way" in flight.pilot.failed
    assert flight.orders[-1] == "land" and flight.strayed() < 2.5


@pytest.mark.parametrize("times, what", [(0, "not go far enough"), (2, "goes too far")])
def test_a_drone_that_goes_too_far_or_not_at_all_ends_it(times, what):
    flight = Flight(wind=0.01, makes={"right": times})
    assert what in flight.pilot.failed and flight.orders[-1] == "land"
    assert flight.strayed() < 3.3


def test_a_drone_that_is_blown_away_ends_it():
    flight = Flight(gust=(110, 150, 0.6))
    assert "from where it started" in flight.pilot.failed and flight.orders[-1] == "land"
    assert flight.strayed() < 8


def test_a_stick_ends_it():
    flight = Flight(lets_go=112)
    assert flight.pilot.failed == "You moved a stick" and flight.orders[-1] == "takeoff"


def test_a_low_battery_ends_it():
    flight = Flight(battery=30, drain=0.5)
    assert "per cent" in flight.pilot.failed and flight.orders[-1] == "land"
