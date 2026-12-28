"""What the drone does next: from the hand-over until it is down again.

Nothing here has a clock or a connection. `Pilot.step` is told what is known and answers with a
velocity and orders. All times are on the iPhone's clock.
"""

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from brickgauge.camera import Camera
from brickgauge.drone import Answer, Fix, Order, Shot, State, Velocity, looks
from brickgauge.witness import Witness

PHOTO = Camera((4000, 3000), 2773.5)  # DJI Mini 2, 4:3
STEP = 0.45  # of the view from one photo to the next; the rest is shared
MARGIN = 0.1  # of the view that the outer photos reach past the area

NEAREST, BACK_AGAIN = 1500.0, 1600.0  # millimetres; the limit is 1400 and stopping takes some
LANDING, CLEAR = 2000.0, 3000.0  # nobody steers while it lands; after trouble it lands further off
LOWEST, HIGHEST = 1.0, 8.9  # metres above the ground; the limits are 0.9 and 9
SIDEWAYS, UPRIGHT, TURN = 0.4, 0.3, 15.0  # metres and degrees a second
RETREAT, HURRY = 0.5, 1.0  # metres a second, away from a wall that is too near; against a push
BATTERY = 25  # per cent
OLD, GONE = 0.5, 3.0  # seconds without news of the drone: wait, then end the flight
BLIND, LOST = 0.5, 8.0  # seconds without a view of the wall: wait, then land

CLOSE, SQUARE, SLOW, STILL = 80.0, 2.0, 50.0, 0.5  # millimetres, degrees, mm a second, seconds
GRIP = 7.0  # seconds after the take-off in which the drone starts to follow
SHUTTER = 0.3  # seconds from the order to the photo, about

_DELAY, _LAG = 0.1, 0.4  # seconds until the drone hears a velocity, and to follow it
_GAIN = 1.4  # a second
_TRIES = 3
_STRAY = np.array([1000.0, 1000.0, 2000.0])  # millimetres outside the area that end the flight
_AWAY = 30.0  # degrees from square to the wall that end it too
_LONGEST = 60.0, 15.0  # seconds for a flight, and more for each photo
_LEAVES, _ENOUGH = 8.0, 1500.0  # seconds, or millimetres by its own speeds, that it backs away;
#                               twice as far while it sees that the wall is still near
_STUCK = 6.0  # seconds that it may take to get clear of a wall that is too near
_WRONG = 300.0  # millimetres that it may come nearer all the same
_PROOF, _TRIAL = 100.0, 2.5  # millimetres that each first order must move it, within these seconds
_SOON = 1800.0  # a wall that seems nearer than this does not wait for a sure view of it
_LOOK = 1.0  # seconds in front of the sheet after that
_WINDY, _SPELL = 400.0, 5.0  # mm a second of push that is too much, over about these seconds


@dataclass(frozen=True)
class Area:
    """The part of the wall to photograph, millimetres from the centre of the sheet."""

    left: float
    right: float
    up: float
    down: float


def grid(area: Area, distance: float, ground: float) -> list[list[tuple[float, float, float]]]:
    """Rows of places that cover the area, from the lowest up. `ground` is the ground's y."""
    wide, high = (side * distance / PHOTO.focal for side in PHOTO.size)

    def spread(low, up, view, least=-np.inf, most=np.inf):
        inside = (0.5 - MARGIN) * view
        ends = (low + inside, up - inside) if up - low > 2 * inside else ((low + up) / 2,) * 2
        low, up = np.clip(ends, least, most)
        return np.linspace(low, up, int(np.ceil((up - low) / (STEP * view))) + 1)

    spare = 0.1  # metres, so that the limits do not hold the drone off a place
    limits = ground - 1000 * (HIGHEST - spare), ground - 1000 * (LOWEST + spare)
    rows = spread(-area.up, area.down, high, *limits)[::-1]
    across = spread(-area.left, area.right, wide)
    return [[(float(x), float(y), distance) for x in across] for y in rows]


def shortest(rows: list[list], start) -> list:
    """The places in rows to and fro, from the corner that makes the way there and back short."""

    def takes(way):
        way = np.array([start, *way, start])
        return np.max(np.abs(np.diff(way, axis=0)) / [SIDEWAYS, UPRIGHT, UPRIGHT], axis=1).sum()

    ways = [
        [place for i, row in enumerate(rows[::turn]) for place in row[:: side * (-1) ** i]]
        for turn in (1, -1)
        for side in (1, -1)
    ]
    return min(ways, key=takes)


class Motion:
    """Where the drone is between two looks at the wall.

    A Kalman filter for x, y and distance, each with the speed that the drone measures, the push of
    the wind, and a slide. Beside a wall the satellites wander, the drone wanders with them, and
    its own speeds say nothing: only the picture shows it. The filter stands at the last fix; what
    was asked and measured since is gone through again on each call.
    """

    _JUMP = np.array([45.0, 35.0, 45.0])  # millimetres a fix may be off; a course is 62
    _DRIFT = 80.0  # and more for each second without one
    _TWIST = 6.0  # degrees
    _FIX, _SPEED = 12.0, 70.0  # errors of a fix and of a measured speed
    _GUST, _WIND, _SLIDE = 100.0, 70.0, 40.0  # change of the speed, wind and slide in one second

    def __init__(self):
        self.fix: Fix | None = None  # the last one believed
        self.doubted: Fix | None = None  # a later one that is not believed yet
        self.witness = Witness()
        self._states: deque[State] = deque()
        self._asked: deque[tuple[float, Velocity]] = deque()
        self._at = np.zeros((4, 3))  # place, speed, wind and slide; x, y and distance
        self._spread = np.diag([self._FIX, 200.0, 50.0, 50.0]) ** 2
        self._facing = 0.0  # the compass heading that is square to the wall
        self._looked = 0.0
        self._doubts: list[tuple[float, np.ndarray]] = []  # when, and how far off
        self._carried: dict[float, tuple[np.ndarray, np.ndarray]] = {}  # since the last news

    def said(self, state: State) -> None:
        if not self._states or state.time > self._states[-1].time:
            self._states.append(state)
            self._carried.clear()
            if self.fix:
                self.witness.path.goes(state.time, self._measured(state))

    def asked(self, now: float, velocity: Velocity) -> None:
        self._asked.append((now, velocity))
        self._carried.clear()

    def seen(self, fix: Fix) -> None:
        camera = fix.camera
        spot, yaw = np.array([camera.x, camera.y, camera.distance]), looks(camera)[0]
        if not np.isfinite([*spot, yaw]).all() or not self._states:
            return
        if self.fix is None:
            if fix.sheet:
                self._at[0] = spot
                self._believe(fix, yaw, 1.0)
                self.said(self._states.pop())  # its speed can be told only now
            return
        if fix.time <= self._looked:
            return
        at, spread = self._carry(fix.time)
        off = spot - at[0]
        gap, self._looked = fix.time - self._looked, fix.time
        jump = self._JUMP + self._DRIFT * max(gap - 0.1, 0)
        if (np.abs(off) > jump).any() or abs(wrap(yaw - self.yaw(fix.time))) > self._TWIST:
            self._doubt(fix, off)
            if not self._insists():
                return
            since, before = self._doubts[0]
            slides = (off - before) / (fix.time - since)
            self._at, self._spread = at + np.array([off, 0 * off, 0 * off, slides]), spread
            self._believe(fix, yaw, 1.0)
            self.witness.seen(fix.time, spot)
            return
        gain = spread[:, 0] / (spread[0, 0] + self._FIX**2)
        self._at = at + np.outer(gain, off)
        self._spread = spread - np.outer(gain, spread[0])
        self._believe(fix, yaw, 0.05)
        self.witness.seen(fix.time, spot)

    def _doubt(self, fix: Fix, off: np.ndarray) -> None:
        if self.doubted:
            time, before = self._doubts[-1]
            together = 40 + 600 * (fix.time - time)  # a slide goes further in a longer gap
        if self.doubted is None or np.abs(off - before).max() > together:
            self._doubts = []  # it does not go with the one before
        self._doubts.append((fix.time, off))
        self.doubted = fix

    def _insists(self) -> bool:
        """Whether fixes that go together have been off for so long that they must be right.

        Without the sheet a fix may have slipped by a course or a brick, and then the next ones
        are off by the same. Off by more and more means that the drone slides.
        """
        (since, first), (time, last) = self._doubts[0], self._doubts[-1]
        slides = np.abs(last - first).max() > 60
        long = time - since >= (0.4 if self.doubted.sheet or slides else 2.0)
        return long and len(self._doubts) > 2

    def _believe(self, fix: Fix, yaw: float, share: float) -> None:
        facing = self._state(fix.time).heading - yaw
        self._facing += share * wrap(facing - self._facing)
        self.fix, self.doubted, self._looked = fix, None, fix.time
        self._carried.clear()
        while len(self._states) > 1 and self._states[1].time < fix.time:
            self._states.popleft()
        while len(self._asked) > 1 and self._asked[1][0] + _DELAY <= fix.time:
            self._asked.popleft()

    def where(self, time: float) -> Camera | None:
        """The camera at a time, also a little after the last fix."""
        if self.fix is None or time - self.fix.time > LOST:
            return None
        x, y, distance = self._carry(time)[0][0]
        turned = np.radians(self.yaw(time) - looks(self.fix.camera)[0])
        c, s = np.cos(turned), np.sin(turned)
        turn = _matrix(self.fix.camera.turn) @ [[c, 0, -s], [0, 1, 0], [s, 0, c]]
        return replace(
            self.fix.camera, turn=_vector(turn), x=float(x), y=float(y), distance=float(distance)
        )

    def going(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Speed now, the spot where it would stop if zero were asked now, and what moves it on."""
        at = self._carry(now)[0]
        soon = self._carry(now + _DELAY)[0]
        return at[1] + at[3], soon[0] + soon[1] * _LAG, soon[2] + soon[3]

    def yaw(self, time: float) -> float:
        """Degrees to the right of square to the wall."""
        return wrap(self._state(time).heading - self._facing)

    def _state(self, time: float) -> State:
        return min(self._states, key=lambda state: abs(state.time - time))

    def _carry(self, end: float) -> tuple[np.ndarray, np.ndarray]:
        """The filter brought from the last fix to a later time."""
        if end not in self._carried:
            self._carried[end] = self._carry_on(end)
        return self._carried[end]

    def _carry_on(self, end: float) -> tuple[np.ndarray, np.ndarray]:
        at, spread, time = self._at, self._spread, self.fix.time
        goal = np.zeros(3)
        events = [(when + _DELAY, velocity) for when, velocity in self._asked]
        events += [(state.time, state) for state in self._states if state.time > time]
        for when, what in sorted(events, key=lambda event: event[0]):
            if when > end:
                break
            if when > time:
                at, spread = self._glide(at, spread, goal, when - time)
                time = when
            if isinstance(what, Velocity):
                goal = _on_wall(what, self.yaw(when))
            else:
                gain = spread[:, 1] / (spread[1, 1] + self._SPEED**2)
                at = at + gain[:, None] * (self._measured(what) - at[1])
                spread = spread - gain[:, None] * spread[1]
        return self._glide(at, spread, goal, end - time)

    def _glide(self, at, spread, goal, time):
        """The speed goes to what is asked plus the wind, with a lag. The slide adds to it."""
        part = 1 - np.exp(-time / _LAG)
        late = _LAG * part
        move = np.eye(4)
        move[0, 1:] = late, time - late, time
        move[1, 1:3] = 1 - part, part
        at = move @ at
        at[0] += (time - late) * goal
        at[1] += part * goal
        spread = move @ spread @ move.T
        spread[1, 1] += self._GUST**2 * abs(time)
        spread[2, 2] += self._WIND**2 * abs(time)
        spread[3, 3] += self._SLIDE**2 * abs(time)
        return at, spread

    def _measured(self, state: State) -> np.ndarray:
        north, east, up = state.velocity
        c, s = np.cos(np.radians(self._facing)), np.sin(np.radians(self._facing))
        return 1000 * np.array([east * c - north * s, -up, -north * c - east * s])


class Pilot:
    """Flies along the wall, photographs it and lands.

    `step` passes everything on to `motion`; the caller only asks it `where`.
    """

    def __init__(self, area: Area, distance: float = 2000.0):
        if distance < BACK_AGAIN + 100:
            raise ValueError(f"The drone has to stay {BACK_AGAIN + 100:.0f} mm from the wall")
        self.area, self.distance = area, distance
        self.motion = Motion()
        self.shots: list[Shot] = []
        self.skipped: list[tuple[float, float, float]] = []  # places without a photo
        self.says = ""
        self.done = False
        self.failed: str | None = None
        self.disobeyed = False  # the drone did not go where it was told
        self._phase = self._wait
        self._todo: list[tuple[float, float, float]] = []
        self._home = np.zeros(3)
        self._way = Velocity()  # an order that shows whether the drone obeys
        self._trial: tuple[float, float] | None = None  # when, and the drone's speed until then
        self._right, self._wrong = 0, 0  # answers to such orders: right ones in a row, wrong ones
        self._from = np.zeros(3)  # where that ended
        self._now, self._state = 0.0, State(0.0)
        self._orders: list[Order] = []
        self._pending: Order | None = None
        self._answer: Answer | None = None
        self._asked = 0.0
        self._tries = 0
        self._row = 0  # places skipped one after the other
        self._since = 0.0  # when this leg began
        self._aloft = 0.0  # when the take-off was over
        self._until = np.inf  # when it has to go home
        self._bounds: tuple[np.ndarray, np.ndarray] | None = None  # that it must not leave
        self._held = False  # the drone has followed since then
        self._sight = 0.0  # when the wall was last seen
        self._near: float | None = None
        self._still: float | None = None
        self._backing: float | None = None  # since when it backs off, too near to the wall
        self._leaves: float | None = None  # when it began to back away for good
        self._shot: Camera | None = None
        self._proven = False  # the drone does what it is told
        self._pushed = np.zeros(3)  # by the wind of late, squared
        self._felt = 0.0  # when that was last told

    def step(
        self, now: float, state: State, fix: Fix | None, answers: list[Answer]
    ) -> tuple[Velocity, list[Order]]:
        self._now, self._state, self._orders = now, state, []
        self.motion.said(state)
        if fix:
            self.motion.seen(fix)
            if self.motion.fix is fix:
                self._sight = max(self._sight, min(now, fix.time + 0.5))
        for answer in answers:
            if answer.order is self._pending:
                self._answer = answer
        velocity = Velocity() if self.done else self._phase()
        if not self.done and self._phase == self._fly and not self._stale():
            low, high = LOWEST - state.height, HIGHEST - state.height
            up = np.clip(np.clip(velocity.up, low, high), -UPRIGHT, UPRIGHT)
            velocity = replace(velocity, up=float(up))
        self.motion.asked(now, velocity)
        return velocity, self._orders

    # On the ground

    def _wait(self) -> Velocity:
        state = self._state
        self.says = "Hold the start button on the iPhone"
        if not (state.armed and state.connected) or self._stale():
            return Velocity()
        if state.flying:
            return self._stop("The drone is already in the air: land it first")
        if self._weak():
            return self._stop(f"The battery is at {state.battery} per cent: charge it first")
        self._order("prepare")
        self._phase = self._prepare
        return Velocity()

    def _prepare(self) -> Velocity:
        self.says = "Getting the camera ready"
        if self._handed_back():
            return self._stop(self._state.let_go or "The drone was handed back")
        answer = self._answered(40)
        if answer and not answer.ok:
            return self._stop(f"The camera is not ready: {answer.why}")
        if answer and not self._stale():
            self._order("takeoff")
            self._phase = self._take_off
        return Velocity()

    def _take_off(self) -> Velocity:
        self.says = "Taking off"
        if self._handed_back():
            return self._stop(self._state.let_go or "The drone was handed back")
        answer = self._answered(30)
        if answer and answer.ok:
            self._aloft = self._felt = self._now
            self._until = self._now + _LONGEST[0]
            self._next(self._prove)
        elif answer:
            self.failed = f"The take-off failed: {answer.why}"
            if self._state.flying:
                self._go_down()
            else:
                self._stop(self.failed)
        return Velocity()

    # In the air

    def _next(self, work) -> None:
        self._work, self._phase = work, self._fly

    def _fly(self) -> Velocity:
        """The safety rules, the most important first; then the work."""
        state, now = self._state, self._now
        if state.let_go or self._stale(GONE) or not state.connected:
            return self._stop(state.let_go or "The drone does not answer")
        if self._stale():
            self.says = "Waiting for the iPhone"
            self._still = self._trial = None
            return Velocity()
        self._held |= state.control and state.time >= self._aloft
        if state.armed and not self._held and now - self._aloft < GRIP:
            return Velocity()  # the app asks for control when the take-off is over
        if not (state.armed and state.control):
            return self._stop(
                "The app is landing the drone: leave the sticks alone"
                if state.landing
                else "The drone does not follow: take the remote controller"
            )
        return self._at_the_wall()

    def _at_the_wall(self) -> Velocity:
        """The rules of a flight along a wall, then the work."""
        state, now = self._state, self._now
        self._feel_the_wind()
        if self._leaves is None and (why := self._astray()):
            self.failed, self._leaves = self.failed or why, now
        if self._comes_nearer():
            return self._disobeys()
        if self._leaves is not None:
            return self._leave()
        if self._proven and self._too_near():
            self.says = "Too near to the wall: backing off"
            self._trial = None
            if now - self._backing > _STUCK:
                self.failed = "The drone does not get away from the wall"
                return self._go_down()
            return self._retreat()
        if (self._weak() or now > self._until) and not self.failed:
            self.failed = "The flight takes too long"
            if self._weak():
                self.failed = f"The battery is at {state.battery} per cent"
            started = self._work == self._shoot  # the photo of this place is being taken
            self.skipped += self._todo[started:]
            self._todo = self._todo[:started]
        unseen = now - self._sight > BLIND or self.motion.fix is None
        if unseen and not self._trial and (self._proven or self._nearest() > _SOON):
            self.says = "Looking for the wall"
            self._still = None
            return Velocity()
        return self._work()

    def _astray(self) -> str | None:
        """Why the drone must not go on, if it is not where it should be or seems to be."""
        if self._now - max(self._sight, self._aloft) > LOST:
            return "The wall was out of sight for 8 seconds"
        if not self._proven:
            return None  # the first move ends soon, and only then can it back away
        if self.motion.witness.against:
            return "The wall and the drone's own speeds do not agree"
        if self._pushed.max() > _WINDY**2:
            return "The drone does not go where it is told: there may be too much wind"
        here = self.motion.where(self._now)
        if here is None or self._bounds is None:
            return None
        low, high = self._bounds
        spot = np.array([here.x, here.y, here.distance])
        if (spot < low).any() or (spot > high).any():
            return "The drone left the area"
        if abs(self.motion.yaw(self._now)) > _AWAY:
            return "The drone turned away from the wall"
        return None

    def _leave(self) -> Velocity:
        """Away from the wall first: nobody steers while the drone lands. Blind it only lands."""
        self.says = "Backing away from the wall"
        now, doubted = self._now, self.motion.doubted
        unseen = now - max(self._sight, min(doubted.time + 0.5, now) if doubted else 0)
        went = self.motion.witness.path.way(self._leaves, now)[2]
        far = went > (_ENOUGH if unseen > BLIND else 2 * _ENOUGH) or self._nearest() > CLEAR
        if far or unseen > 4 * BLIND or now - self._leaves > _LEAVES:
            return self._go_down()
        return replace(self._retreat(), up=-UPRIGHT)

    def _retreat(self, speed: float = RETREAT) -> Velocity:
        """Away from the wall: faster near to it, and when something pushes the drone towards it."""
        push = self.motion.going(self._now)[2][2]
        near = max(NEAREST - self._nearest(), 0) if self._proven else 0
        return Velocity(forward=-float(np.clip(speed + (near - push) / 1000, speed, HURRY)))

    def _comes_nearer(self) -> bool:
        """Told to back away it does the opposite, and what pushed it before does not explain it."""
        since = self._backing or self._leaves
        if since is None:
            return False
        path = self.motion.witness.path
        speed = path.way(since - 0.3, since)[2] / 0.3
        return path.way(since, self._now)[2] < min(speed * (self._now - since) - _WRONG, 0)

    def _disobeys(self) -> Velocity:
        self.failed = "The drone does not back away from the wall when told"
        self.disobeyed = True
        return self._go_down()

    def _feel_the_wind(self) -> None:
        if self.motion.fix is not None:
            share = min((self._now - self._felt) / _SPELL, 1)
            self._pushed += share * (self.motion.going(self._now)[2] ** 2 - self._pushed)
        self._felt = self._now

    def _too_near(self) -> bool:
        near = self._nearest() < (BACK_AGAIN if self._backing else NEAREST)
        self._backing = (self._backing or self._now) if near else None
        return near

    def _nearest(self) -> float:
        """Millimetres to the wall by whatever says least, also a fix that is not believed yet."""
        here, doubted = self.motion.where(self._now), self.motion.doubted
        least = min(here.distance, self.motion.going(self._now)[1][2]) if here else np.inf
        if doubted and self._now - doubted.time < 1:
            least = min(least, doubted.camera.distance)
        return least

    def _prove(self) -> Velocity:
        """Backs off, stops and backs off again before anything else, to see that the drone obeys.

        Only what changes with the order counts: wind pushes before it, and goes on without it. A
        gust that begins or ends just then hides an answer or looks like one. So the first answer
        lets the drone back away if it must, but two more in a row have to be right.
        """
        self.says = "Trying the way back from the wall"
        if self.failed:
            return self._go_down()
        if not self._trial:
            self._right, self._wrong = -1, 0
            return self._try(self._retreat(UPRIGHT))
        since, speed = self._trial
        time, back = self._now - since, self._way.forward < 0
        moved = self.motion.witness.path.way(since, self._now)[2] - speed * time
        if (moved if back else -moved) > _PROOF:
            self._right, self._proven = self._right + 1, self._proven or back
        elif abs(moved) > _PROOF or time > _TRIAL:
            self._right, self._wrong = 0, self._wrong + 1
        else:
            return self._way
        if self._wrong == 2:
            return self._disobeys()
        if self._right == 2:
            self._trial, self._from = None, self._spot()
            self._leg()
            self._next(self._look)
            return self._way
        return self._try(Velocity() if back else self._retreat(UPRIGHT))

    def _try(self, velocity: Velocity) -> Velocity:
        speed = self.motion.witness.path.way(self._now - 0.3, self._now)[2] / 0.3
        self._way, self._trial = velocity, (self._now, speed)
        return velocity

    def _look(self) -> Velocity:
        """Hovers in front of the sheet until it is sure where the wall and the ground are."""
        self.says = "Looking at the sheet"
        if self._now - self._since < _LOOK:
            return self._steer(self._from)
        x, y, distance = self._spot()
        self._home = np.array([x, y, max(distance, LANDING)])
        ground = y + 1000 * self._state.height
        if not self.failed:
            self._todo = shortest(grid(self.area, self.distance, ground), self._home)
        self._total = len(self._todo)
        places = np.array([self._home, *self._todo])
        self._bounds = places.min(axis=0) - _STRAY, places.max(axis=0) + _STRAY
        self._bounds[0][2] = -np.inf  # the wall has rules of its own
        self._until = self._now + _LONGEST[0] + _LONGEST[1] * self._total
        self._leg()
        self._next(self._photograph)
        return Velocity()

    def _leg(self) -> None:
        self._since, self._near, self._still, self._tries = self._now, None, None, 0

    def _photograph(self) -> Velocity:
        if not self._todo:
            self._leg()
            self._next(self._return)
            return Velocity()
        self.says = f"Photo {self._total - len(self._todo) + 1} of {self._total}"
        spot = np.array(self._todo[0])
        if self._holds(spot):
            self._order("photo")
            self._shot = None
            self._next(self._shoot)
        elif self._now - self._since > 30 + np.abs(spot - self._home).max() / 250:
            self._skip("The drone cannot hold still")
            return Velocity()
        return self._steer(spot)

    def _holds(self, spot: np.ndarray) -> bool:
        """Whether the drone has been still at its place for long enough."""
        here, now = self.motion.where(self._now), self._now
        off = float(np.linalg.norm(spot - [here.x, here.y, here.distance]))
        speed = float(np.linalg.norm(self.motion.going(now)[0]))
        if self._near is None and off < 250:
            self._near = now
        waited = now - self._near if self._near else 0
        more = min(1 + max(waited - 6, 0) / 6, 2.5)  # rather a poor photo than none
        turned = abs(self.motion.yaw(now))
        moves = off > CLOSE * more or turned > SQUARE * more or speed > SLOW * more
        if self.motion.doubted or moves:
            self._still = None
            return False
        self._still = self._still or now
        return now - self._still >= STILL

    def _shoot(self) -> Velocity:
        if self._shot is None and self._now - self._asked >= SHUTTER:
            here = self.motion.where(self._now)
            self._shot = replace(here, size=PHOTO.size, focal=PHOTO.focal, bend=0.0)
        answer = self._answered(15)
        if answer is None:
            return self._steer(np.array(self._todo[0]))
        self._next(self._photograph)
        if answer.ok and self._shot:
            time, name = self._asked + SHUTTER, answer.more.get("name")
            self.shots.append(Shot(time, self._shot, name))
            self._row = 0
            self._todo = self._todo[1:]
            self._leg()
        else:
            self._tries, self._still = self._tries + 1, None
            if self._tries == _TRIES or self.failed:
                self._skip(f"The camera takes no photos: {answer.why}")
        return Velocity()

    def _skip(self, why: str) -> None:
        self.skipped.append(self._todo[0])
        self._todo = self._todo[1:]
        self._row += 1
        if self._row == 3:  # it will not work at the others either
            self.failed = why
            self.skipped += self._todo
            self._todo = []
        self._leg()

    def _return(self) -> Velocity:
        self.says = "Flying back to the sheet"
        speed, stop, _ = self.motion.going(self._now)
        there = np.linalg.norm(stop - self._home) < 150 and np.linalg.norm(speed) < 150
        if there or self._now - self._since > 90:
            return self._go_down()
        return self._steer(self._home)

    def _steer(self, spot: np.ndarray) -> Velocity:
        _, stop, wind = self.motion.going(self._now)
        right, down, away = (_GAIN * (spot - stop) - wind) / 1000
        yaw = np.radians(self.motion.yaw(self._now))
        c, s = np.cos(yaw), np.sin(yaw)
        forward, right = -away * c + right * s, right * c + away * s
        return Velocity(
            float(np.clip(forward, -UPRIGHT, UPRIGHT)),
            float(np.clip(right, -SIDEWAYS, SIDEWAYS)),
            float(np.clip(-down, -UPRIGHT, UPRIGHT)),
            float(np.clip(-1.5 * np.degrees(yaw), -TURN, TURN)),
        )

    # Down again

    def _go_down(self) -> Velocity:
        self._tries = 0
        self._order("land")
        self._phase = self._land
        return Velocity()

    def _land(self) -> Velocity:
        """The iPhone app lands the drone by itself; it needs neither fixes nor velocities."""
        self.says = "Landing"
        if self._state.let_go:
            return self._stop(self._state.let_go)
        answer = self._answered(65)
        if answer and answer.ok:
            photos = f", with {len(self.shots)} photos" if self.shots else ""
            self.says, self.done = "Down again" + photos, True
        elif answer:
            self._tries += 1
            if self._tries == _TRIES:
                return self._stop(f"The drone does not land, land it by hand: {answer.why}")
            self._order("land")
        return Velocity()

    def _stop(self, why: str) -> Velocity:
        """Ends here and now. In the air the person has the drone, or gets it with this."""
        self.failed = self.failed or why
        self.says, self.done = why, True
        state = self._state
        # If only `control` is gone, the app itself is landing the drone and must not be stopped.
        hovers = self._stale() or not state.connected or self._phase == self._land
        if state.armed and (hovers or not state.flying):
            self._order("release")
        return Velocity()

    # Small questions

    def _spot(self) -> np.ndarray:
        here = self.motion.where(self._now)
        return np.array([here.x, here.y, here.distance])

    def _stale(self, limit: float = OLD) -> bool:
        return self._now - self._state.time > limit

    def _handed_back(self) -> bool:
        return bool(self._state.let_go) or not self._state.armed

    def _weak(self) -> bool:
        return self._state.low_battery or 0 < self._state.battery <= BATTERY

    def _order(self, do: str, **more) -> None:
        self._pending, self._answer, self._asked = Order(do, more), None, self._now
        self._orders.append(self._pending)

    def _answered(self, limit: float) -> Answer | None:
        """The answer to the last order; no answer for `limit` seconds counts as a no."""
        if self._answer is None and self._now - self._asked > limit:
            return Answer(self._pending, False, "no answer")
        return self._answer


def wrap(degrees: float) -> float:
    """The same angle between -180 and 180."""
    return (degrees + 180) % 360 - 180


def _on_wall(velocity: Velocity, yaw: float) -> np.ndarray:
    """A velocity of the drone in millimetres a second along x, y and distance."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    forward, right = velocity.forward, velocity.right
    return 1000 * np.array([right * c + forward * s, -velocity.up, right * s - forward * c])


def _matrix(turn) -> np.ndarray:
    return cv2.Rodrigues(np.array(turn, float))[0]


def _vector(turn: np.ndarray) -> tuple[float, float, float]:
    x, y, z = cv2.Rodrigues(turn)[0].ravel()
    return float(x), float(y), float(z)
