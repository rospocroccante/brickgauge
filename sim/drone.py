"""A pretend DJI Mini 2 with the iPhone app in front of it, in virtual time.

`Drone` keeps the truth and gives states and answers. `Tracker` makes fixes from the truth, with
errors; anything else with a `look(drone)` can stand in for it, a real tracker on drawn frames too.
"""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from brickgauge.camera import Camera
from brickgauge.drone import Answer, Fix, Order, State, Velocity
from brickgauge.pilot import Pilot
from brickgauge.sheet import CROSSES
from sim.survey import Place

VIDEO = Camera((960, 720), 2773.5 * 960 / 4000)  # DJI may also send 1280 x 720, which is easier
PHOTO = Camera((4000, 3000), 2773.5)

_TICK = 0.025  # seconds
_DELAY, _LAG = 0.1, 0.4
_HOVER = 1.2  # metres after the take-off
_LEVEL, _BACK, _VERTICAL, _TURN = 0.6, 1.0, 0.5, 30.0  # the limits in `Guard.swift`, a second


@dataclass(frozen=True)
class Trouble:
    """What goes wrong, in seconds of virtual time. Nothing does unless it is asked for."""

    gust: tuple[float, float, float] | None = None  # from, to, metres a second towards the wall
    slide: tuple[float, tuple[float, float, float]] | None = None  # from when, metres a second to
    # the right, up and away from the wall, which the drone does not measure
    lets_go: float = np.inf
    silent: tuple[float, float] = (np.inf, np.inf)  # from, to: no states
    no_control: float = np.inf
    refused: dict = field(default_factory=dict)  # order: which of them fail, counted from 1
    makes: dict = field(default_factory=dict)  # axis: times what it is asked, -1 is the wrong way
    nameless: bool = False  # the camera does not tell what it calls a photo
    drain: float = 100 / 1800  # per cent of the battery a second


class Drone:
    def __init__(
        self,
        seed: int = 0,
        wind: float = 0.05,  # metres a second that the drone does not make up for
        distance: float = 2.4,  # metres in front of the wall at the take-off
        aside: float = 0.2,  # metres to the right of the sheet
        sheet: float = 1.4,  # height of its centre in metres
        battery: float = 90.0,
        trouble: Trouble | None = None,
    ):
        self.now = 100.0
        self.trouble = trouble or Trouble()
        self.photos: dict[str, Camera] = {}  # where each photo was really taken
        self.speeds: dict[str, float] = {}  # and how fast the drone was then, metres a second
        self.taken: dict[str, float] = {}  # and when
        self.nearest = np.inf  # to the wall, metres, in the air
        self.lowest, self.highest = np.inf, 0.0  # while it flies by itself
        self.aloft = 0.0  # seconds in the air
        self._rng = np.random.default_rng(seed)
        self._wind, self._sheet, self._battery = wind, sheet, battery
        self._place = [aside, 0.0, distance]  # right, up, away from the wall
        self._speed = [0.0, 0.0, 0.0]
        self._push = [0.0, 0.0, 0.0]
        self._yaw, self._spin = float(self._rng.normal(0, 3)), 0.0
        self._north = float(self._rng.uniform(0, 360))  # heading that is square to the wall
        self._gimbal = [float(v) for v in self._rng.normal(0, 0.4, 2)]  # pitch and roll
        self._compass = self._barometer = 0.0
        self._velocities: deque[tuple[float, Velocity]] = deque([(-np.inf, Velocity())])
        self._armed = self._motors = self._flying = False
        self._let_go: str | None = None
        self._order: tuple[Order, float, bool] | None = None  # what, until when, whether it works
        self._landing: Order | None = None
        self._shutter: tuple[str, float] | None = None
        self._count: dict[str, int] = {}
        self._answers: list[Answer] = []
        self._path: list[tuple[float, ...]] = []
        self._state = State(self.now)
        self._note()

    # What the Mac sees and says

    @property
    def state(self) -> State:
        return self._state

    def answers(self) -> list[Answer]:
        """Those since the last call."""
        new, self._answers = self._answers, []
        return new

    def tell(self, velocity: Velocity, orders: list[Order]) -> None:
        velocity = _capped(velocity)
        made = {axis: times * getattr(velocity, axis) for axis, times in self.trouble.makes.items()}
        self._velocities.append((self.now + _DELAY, replace(velocity, **made)))
        for order in orders:
            self._begin(order)

    def camera(self, time: float, kind: Camera = VIDEO) -> Camera:
        """Where the camera truly was."""
        at = self.place(time)
        turn = _about(2, at.roll) @ _about(0, at.pitch) @ _about(1, at.yaw)
        turn = tuple(float(v) for v in cv2.Rodrigues(turn)[0].ravel())
        return replace(kind, turn=turn, x=at.x, y=at.y, distance=at.distance)

    def place(self, time: float) -> Place:
        """The same for `sim.survey`, which draws what the camera sees."""
        after = min(max(bisect_left(self._path, (time,)), 1), len(self._path) - 1)
        one, two = np.array(self._path[after - 1]), np.array(self._path[after])
        part = np.clip((time - one[0]) / (two[0] - one[0]), 0, 1)
        _, right, up, away, yaw = (float(v) for v in one + part * (two - one))
        x, y = 1000 * right, 1000 * (self._sheet - up)
        return Place(x, y, 1000 * away, -yaw, *self._gimbal)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / _TICK)):
            self._tick()

    # The iPhone app

    def _begin(self, order: Order) -> None:
        do = order.do
        self._count[do] = count = self._count.get(do, 0) + 1
        works = count not in self.trouble.refused.get(do, ())
        if do == "release":
            self._give_back("The Mac let go")
        elif do == "land":
            if works and self._armed and self._flying:
                self._landing = order
            else:
                self._answers.append(Answer(order, False, "The aircraft refused to land"))
        elif self._order:
            self._answers.append(Answer(order, False, "Busy with the order before this one"))
        elif do == "takeoff" and (not self._armed or self._flying):
            self._answers.append(Answer(order, False, "Not armed or already flying"))
        else:
            takes = {"prepare": 0.5, "takeoff": 3.5, "photo": self._rng.uniform(1, 2)}
            if do == "takeoff":
                self._motors = works
            if do == "photo" and works:
                name = f"DJI_{len(self.photos) + 1:04}.JPG"
                self._shutter = name, self.now + self._rng.uniform(0.2, 0.5)
            self._order = order, self.now + takes[do], works

    def _finish(self) -> None:
        (order, _, works), self._order = self._order, None
        more = {}
        if works and order.do == "photo":
            more = {"name": None if self.trouble.nameless else list(self.photos)[-1]}
        self._answers.append(Answer(order, works, None if works else "It did not work", more))

    def _give_back(self, why: str) -> None:
        if self._armed:
            self._armed, self._let_go, self._landing = False, why, None

    # The aircraft

    @property
    def _control(self) -> bool:
        taking_off = self._order and self._order[0].do == "takeoff"
        held = self.now < self.trouble.no_control
        return self._armed and self._flying and not self._landing and not taking_off and held

    def _tick(self) -> None:
        self.now += _TICK
        now, trouble = self.now, self.trouble
        if not self._armed and self._let_go is None and not self._count and now >= 101:
            self._armed = True
        if now >= trouble.lets_go:
            self._give_back("You moved a stick")
        if self._order and now >= self._order[1]:
            self._finish()
        self._move()
        self._note()
        if self._shutter and now >= self._shutter[1]:
            name, self._shutter = self._shutter[0], None
            self.photos[name] = self.camera(now, PHOTO)
            self.speeds[name] = float(np.linalg.norm(self._speed))
            self.taken[name] = now
        silent = trouble.silent[0] <= now < trouble.silent[1]
        if round((now - 100) / _TICK) % 4 == 0 and not silent:  # ten times a second
            self._state = self._say()

    def _move(self) -> None:
        drift = self._rng.normal(size=6) * np.sqrt(_TICK)
        fade = _TICK / 6  # the wind changes in about six seconds
        for i, share in enumerate((1.0, 0.4, 1.0)):  # less of it goes up and down
            self._push[i] += float(drift[i]) * self._wind * share * 0.58 - self._push[i] * fade
        self._compass += float(drift[3]) * 0.15 - self._compass * _TICK / 60
        self._barometer += float(drift[4]) * 0.01 - self._barometer * _TICK / 60
        if not self._motors:
            return
        self._battery = max(self._battery - self.trouble.drain * _TICK, 0)
        self._spin += float(drift[5]) * 0.5
        velocity = self._heard() if self._control else Velocity()
        a = np.radians(self._yaw)
        c, s = float(np.cos(a)), float(np.sin(a))
        goal = [
            velocity.right * c + velocity.forward * s,
            velocity.up,
            velocity.right * s - velocity.forward * c,
        ]
        if self._landing:
            goal[1] = -0.4
        elif self._order and self._order[0].do == "takeoff":
            goal[1] = min(2 * (_HOVER - self._place[1]), 0.6)
            self._flying = self._flying or self._place[1] > 0.1
        # By itself the drone holds its place better than under velocities; how much is a guess.
        share = (1.0 if self._control else 0.3) * self._flying
        push = [share * p for p in self._push]
        gust = self.trouble.gust
        if gust and gust[0] <= self.now < gust[1]:
            push[2] -= gust[2]
        part = _TICK / _LAG
        for i in range(3):
            self._speed[i] += (goal[i] + push[i] - self._speed[i]) * part
            self._place[i] += (self._speed[i] + self._slides(i)) * _TICK
        self._spin += (velocity.turn - self._spin) * part
        self._yaw += self._spin * _TICK
        if self._flying:
            self.aloft += _TICK
            self.nearest = min(self.nearest, self._place[2])
        if self._control:
            self.lowest = min(self.lowest, self._place[1])
            self.highest = max(self.highest, self._place[1])
        if self._landing and self._place[1] <= 0:
            self._answers.append(Answer(self._landing, True))
            self._landing, self._speed, self._place[1] = None, [0.0, 0.0, 0.0], 0.0
            self._armed = self._motors = self._flying = False
            self._let_go = None

    def _slides(self, axis: int) -> float:
        slide = self.trouble.slide
        return slide[1][axis] if slide and self._flying and self.now >= slide[0] else 0.0

    def _heard(self) -> Velocity:
        while len(self._velocities) > 1 and self._velocities[1][0] <= self.now:
            self._velocities.popleft()
        since, velocity = self._velocities[0]
        return velocity if self.now - since < 0.3 else Velocity()

    def _note(self) -> None:
        self._path.append((self.now, *self._place, self._yaw))

    def _say(self) -> State:
        right, up, away = self._speed
        a = np.radians(self._north)
        north = -away * np.cos(a) - right * np.sin(a)
        east = -away * np.sin(a) + right * np.cos(a)
        seen = np.array([north, east, up]) + self._rng.normal(0, 0.02, 3)
        busy = bool(self._order and self._order[0].do == "photo")
        return State(
            time=self.now,
            connected=True,
            armed=self._armed,
            control=self._control,
            motors=self._motors,
            flying=self._flying,
            height=round(self._place[1] + self._barometer, 1),
            heading=round((self._north + self._yaw + self._compass) % 360, 1),
            velocity=tuple(round(float(v), 1) for v in seen),
            battery=int(self._battery),
            low_battery=self._battery < 20,
            satellites=14,
            gps=4,
            vision=True,
            photos_left=1200 - len(self.photos),
            camera_busy=busy,
            mode="Joystick" if self._control else "P-GPS",
            let_go=self._let_go,
        )


def _capped(asked: Velocity) -> Velocity:
    """What the app lets through: it goes faster only straight back, away from the wall."""
    level = np.hypot(asked.forward, asked.right)
    limit = _BACK if asked.forward < 0 and not asked.right else _LEVEL
    share = min(limit / level, 1) if level else 1
    return Velocity(
        asked.forward * share,
        asked.right * share,
        float(np.clip(asked.up, -_VERTICAL, _VERTICAL)),
        float(np.clip(asked.turn, -_TURN, _TURN)),
    )


def _about(axis: int, degrees: float) -> np.ndarray:
    turn = np.zeros(3)
    turn[axis] = np.radians(degrees)
    return cv2.Rodrigues(turn)[0]


class Tracker:
    """Fixes as a tracker would make them of the video: late, a little wrong, sometimes missing."""

    def __init__(
        self,
        seed: int = 0,
        late: float = 0.25,
        error: float = 8.0,  # millimetres; the distance is half as good again
        blind: tuple[float, float] | None = None,  # from, to
        slip: tuple[float, float, tuple[float, float, float]] | None = None,  # from, to, by
        rate: float = 15.0,  # a second, at most
    ):
        self._rng = np.random.default_rng(seed + 1000)
        self._pause = 1 / rate
        self._late, self._error, self._blind, self._slip = late, error, blind, slip
        self._next = 0.0

    def look(self, drone: Drone) -> Fix | None:
        time = drone.now - self._late
        if time < self._next or time < 100:
            return None
        self._next = time + self._pause
        if self._blind and self._blind[0] <= time < self._blind[1]:
            return None
        camera = drone.camera(time)
        corners = camera.to_photo(CROSSES)
        sheet = bool(((corners > 0) & (corners < camera.size)).all())
        off = self._rng.normal(0, self._error, 3) * [1, 1, 1.5]
        if self._slip and self._slip[0] <= time < self._slip[1]:
            off, sheet = off + self._slip[2], False
        turn = np.array(camera.turn) + self._rng.normal(0, np.radians(0.2), 3)
        camera = replace(
            camera,
            turn=tuple(float(v) for v in turn),
            x=camera.x + float(off[0]),
            y=camera.y + float(off[1]),
            distance=camera.distance + float(off[2]),
        )
        return Fix(time, camera, sheet, 0.9)


def fly(pilot: Pilot, drone: Drone, tracker, limit: float = 1500.0, watch=None) -> Pilot:
    """A whole flight, 20 steps a second. `watch` is called after each step."""
    end = drone.now + limit
    while not pilot.done and drone.now < end:
        drone.run(0.05)
        velocity, orders = pilot.step(drone.now, drone.state, tracker.look(drone), drone.answers())
        drone.tell(velocity, orders)
        if watch:
            watch(velocity, orders)
    return pilot
