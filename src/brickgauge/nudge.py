"""The first flight of a real drone under this program: short moves in the open, and down again.

There is no wall and no sheet. It shows what a rehearsal cannot: whether the drone goes where it is
asked, and how far it goes on when it is asked to stop.
"""

import pathlib
import time

import numpy as np

from brickgauge.drone import Answer, Fix, Order, State, Velocity
from brickgauge.link import settings
from brickgauge.pilot import Area, Pilot, wrap
from brickgauge.witness import Path

MOVES = [
    ("To the right", Velocity(right=0.4), 4.0),
    ("To the left", Velocity(right=-0.4), 4.0),
    ("Forward", Velocity(forward=0.4), 4.0),
    ("Back", Velocity(forward=-0.4), 4.0),
    ("Up", Velocity(up=0.3), 2.0),
    ("Down", Velocity(up=-0.3), 2.0),
    ("Clockwise", Velocity(turn=15.0), 3.0),
    ("Anticlockwise", Velocity(turn=-15.0), 3.0),
]
REST = 2.0  # seconds before the first move and after each
WRONG = 0.25  # of a move, the other way, that ends the flight at once
FAIR = 0.3, 1.7  # of what was asked: a little wind makes a move shorter or longer
FAR = 5.0  # metres along the ground from where it started that end the flight
LATE = 0.9  # seconds that it may go on after a stop; a flight along a wall expects half a second
LASTS = 12 * 3600  # seconds for which a nudge that went well allows flights at a wall


class Nudge(Pilot):
    """Makes the moves one by one and holds each against the speeds that the drone measures."""

    def __init__(self):
        super().__init__(Area(0, 0, 0, 0))
        self.went: list[str] = []  # what there is to say about each move
        self._moves = list(MOVES)
        self._on: list[float] = []  # seconds that it went on along the ground after each stop
        self._path = Path(4)  # metres to the right, up and forward, and degrees clockwise
        self._turned: tuple[float, float] | None = None  # when, and the heading then

    def step(
        self, now: float, state: State, fix: Fix | None, answers: list[Answer]
    ) -> tuple[Velocity, list[Order]]:
        if self._turned is None or state.time > self._turned[0]:
            self._path.goes(state.time, self._speed(state))
            self._turned = state.time, state.heading
        return super().step(now, state, None, answers)

    def _speed(self, state: State) -> np.ndarray:
        north, east, up = state.velocity
        c, s = np.cos(np.radians(state.heading)), np.sin(np.radians(state.heading))
        since, heading = self._turned or (state.time - 1, state.heading)
        turn = wrap(state.heading - heading) / (state.time - since)
        return np.array([east * c - north * s, up, north * c + east * s, turn])

    def _at_the_wall(self) -> Velocity:
        """There is no wall here."""
        if self._weak():
            self.failed = f"The battery is at {self._state.battery} per cent"
            return self._go_down()
        right, _, forward, _ = self._path.at(self._now)
        if np.hypot(right, forward) > FAR:
            return self._go_astray(f"The drone is {FAR:.0f} m from where it started")
        return self._work()

    def _prove(self) -> Velocity:
        self.says = "Hovering"
        if self._now - self._aloft >= REST:
            self._leg()
            self._next(self._move)
        return Velocity()

    def _move(self) -> Velocity:
        self.says, velocity, seconds = self._moves[0]
        since, asked = self._now - self._since, _amounts(velocity) * seconds
        went = self._share(asked, self._since)
        if went < -WRONG or went > FAIR[1]:
            way = "another way" if went < 0 else "too far"
            return self._go_astray(f"{self.says}: the drone goes {way}")
        if since < seconds:
            return velocity
        if since < seconds + REST:
            return Velocity()
        on = self._share(asked, self._since + seconds)
        size, unit = np.abs(asked).max(), "degrees" if velocity.turn else "m"
        self.went.append(
            f"{self.says}: asked {size:.3g} {unit}, went {size * went:.2g}, "
            f"of that {size * on:.2g} after the stop"
        )
        if went < FAIR[0]:
            return self._go_astray(f"{self.says}: the drone does not go far enough")
        if velocity.right or velocity.forward:
            self._on.append(on * seconds)
        self._moves.pop(0)
        self._leg()
        if self._moves:
            return Velocity()
        late = np.mean(self._on)  # there and back again, which leaves out a steady wind
        self.went.append(f"After a stop it goes on for {late:.1f} s")
        if late > LATE:
            return self._go_astray(f"The drone answers too late: {LATE} s is the most")
        return self._go_down()

    def _go_astray(self, how: str) -> Velocity:
        self.failed, self.disobeyed = how, True
        return self._go_down()

    def remember(self) -> None:
        """Allows flights at a wall if all went well."""
        if not self.failed:
            _record().write_text("\n".join(self.went) + "\n")

    def _share(self, asked: np.ndarray, start: float) -> float:
        """How much of what was asked the drone has done since then."""
        return float(self._path.way(start, self._now) @ asked / (asked @ asked))


def _amounts(velocity: Velocity) -> np.ndarray:
    return np.array([velocity.right, velocity.up, velocity.forward, velocity.turn])


def obeyed() -> bool:
    """Whether the drone went where it was asked, the last time that this was seen, and lately."""
    record = _record()
    return record.exists() and 0 <= time.time() - record.stat().st_mtime < LASTS


def forget() -> None:
    """Allows no flight at a wall until the next nudge that goes well."""
    _record().unlink(missing_ok=True)


def _record() -> pathlib.Path:
    return settings() / "nudge.txt"
