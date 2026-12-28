"""A second account of a flight, from the speeds that the drone itself measures.

A picture can stand still and a scale can be wrong. The fixes alone do not show it, these speeds do.
"""

from bisect import bisect_right
from collections import deque

import numpy as np

MEMORY = 10.0  # seconds that are looked back
OFF, MORE = 300.0, 120.0  # millimetres that fixes may leave the speeds by, and more each second


class Path:
    """Where speeds alone lead to, for the last few seconds."""

    def __init__(self, axes: int = 3):
        self._axes = axes
        self._legs: deque[tuple[float, np.ndarray, np.ndarray]] = deque()  # time, place, speed

    def goes(self, time: float, speed: np.ndarray) -> None:
        """From this time on the speed is this."""
        self._legs.append((time, self.at(time), speed))
        while len(self._legs) > 1 and self._legs[1][0] < time - MEMORY - 1:
            self._legs.popleft()

    def at(self, time: float) -> np.ndarray:
        if not self._legs:
            return np.zeros(self._axes)
        before = bisect_right(self._legs, time, key=lambda leg: leg[0]) - 1
        since, place, speed = self._legs[max(before, 0)]
        return place + speed * (time - since)

    def way(self, start: float, end: float) -> np.ndarray:
        return self.at(end) - self.at(start)


class Witness:
    """Holds the fixes against the speeds, in millimetres along x, y and distance."""

    def __init__(self):
        self.path = Path()
        self.against = False  # they do not agree; this stays
        self._gaps: deque[tuple[float, np.ndarray]] = deque()

    def seen(self, time: float, spot: np.ndarray) -> None:
        """A fix that is believed says that the drone was here."""
        gap = spot - self.path.at(time)
        self._gaps.append((time, gap))
        while self._gaps[0][0] < time - MEMORY:
            self._gaps.popleft()
        off = np.abs([before - gap for _, before in self._gaps]).max(axis=1)
        ago = np.array([time - when for when, _ in self._gaps])
        self.against |= bool((off > OFF + MORE * ago).any())
