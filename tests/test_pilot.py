from dataclasses import replace

import cv2
import numpy as np
import pytest

from brickgauge.camera import Camera
from brickgauge.drone import Answer, Fix, Order, State, Velocity, looks
from brickgauge.pilot import GRIP, HURRY, PHOTO, RETREAT, Area, Motion, Pilot, grid, shortest
from sim import photo
from sim.drone import Drone, Tracker, Trouble, fly
from sim.survey import MINI2, aim

WALL = Area(1600, 2400, 1700, 1400)  # 4 x 3.1 m, nine photos
SMALL = Area(800, 1200, 800, 1400)  # two photos


class Log:
    """A flight, and what was asked at each step of it."""

    def __init__(self, area=WALL, seed=0, wind=0.05, trouble=None, tracker=None, **start):
        self.drone = Drone(seed, wind, trouble=trouble, **start)
        self.pilot = Pilot(area)
        self.steps: list[tuple[State, Velocity, list[str]]] = []
        self.alarm = np.inf  # when the pilot gave up
        self.wanted = []
        fly(self.pilot, self.drone, tracker or Tracker(seed), watch=self._note)

    def _note(self, velocity, orders):
        self.steps.append((self.drone.state, velocity, [order.do for order in orders]))
        if self.pilot.failed:
            self.alarm = min(self.alarm, self.drone.now)
        if "photo" in self.orders(-1):
            self.wanted.append(self.pilot._todo[0])

    def orders(self, first=0):
        return [do for _, _, orders in self.steps[first:] for do in orders]

    def off(self):
        """Millimetres from the wanted place to the true one, for each photo."""
        true = [self.drone.photos[shot.name] for shot in self.pilot.shots]
        return [
            _apart(t, Camera(t.size, t.focal, (0, 0, 0), *w))
            for t, w in zip(true, self.wanted, strict=True)
        ]


def _apart(one, two):
    return np.linalg.norm([one.x - two.x, one.y - two.y, one.distance - two.distance])


# The plan


@pytest.mark.parametrize("size", [(2000, 2000), (3000, 2500), (6000, 3000), (8000, 4000)])
def test_the_photos_cover_the_area_and_share_half(size):
    wide, high = size
    area = Area(wide / 2, wide / 2, high - 1300, 1300)
    rows = grid(area, 2000, ground=1400)
    view = np.array(PHOTO.size) * 2000 / PHOTO.focal
    x, y = [p[0] for p in rows[0]], [row[0][1] for row in rows]
    assert np.all(np.diff(x) <= view[0] / 2) and np.all(-np.diff(y) <= view[1] / 2)
    assert x[0] - view[0] / 2 <= -area.left and x[-1] + view[0] / 2 >= area.right
    assert y[0] + view[1] / 2 >= area.down and y[-1] - view[1] / 2 <= -area.up


def test_no_place_is_too_low_or_too_high():
    rows = grid(Area(1000, 1000, 12000, 3000), 2000, ground=1400)
    heights = [(1400 - row[0][1]) / 1000 for row in rows]
    assert min(heights) >= 0.9 and max(heights) <= 9.0
    assert len(set(heights)) == len(heights)


def test_the_way_has_no_needless_climbs():
    rows = grid(Area(4000, 4000, 2600, 1400), 2000, ground=1400)
    heights = [y for _, y, _ in shortest(rows, (0, 200, 2000))]
    assert len(heights) == 24
    assert np.all(np.diff(heights) <= 0) or np.all(np.diff(heights) >= 0)


def test_a_place_too_near_to_the_wall_is_refused_before_the_flight():
    with pytest.raises(ValueError):
        Pilot(WALL, distance=1500)


# Whole flights


@pytest.mark.parametrize(
    "area, photos, seconds",
    [
        (SMALL, 2, 30),
        (Area(1200, 1800, 1100, 1400), 4, 50),
        (WALL, 9, 90),
        (Area(3200, 4800, 2600, 1400), 24, 230),
    ],
)
@pytest.mark.parametrize("wind", [0.0, 0.1])
def test_the_whole_wall_is_photographed(area, photos, seconds, wind):
    log = Log(area, seed=photos, wind=wind)
    pilot, drone = log.pilot, log.drone
    assert pilot.done and pilot.failed is None and not pilot.skipped
    assert len(pilot.shots) == photos
    assert max(log.off()) < 150
    assert max(_apart(drone.photos[shot.name], shot.camera) for shot in pilot.shots) < 60
    assert max(abs(looks(drone.photos[shot.name])[0]) for shot in pilot.shots) < 2.5
    assert max(abs(drone.taken[shot.name] - shot.time) for shot in pilot.shots) < 0.4
    assert drone.nearest > 1.7 and drone.aloft < seconds
    orders = log.orders()
    assert orders[:2] == ["prepare", "takeoff"] and orders[-2:] == ["photo", "land"]


def test_velocities_stay_within_the_limits_and_heights_too():
    log = Log(Area(1000, 1000, 9000, 1400), wind=0.1)
    asked = np.array([[v.forward, -v.forward, abs(v.right), abs(v.up)] for _, v, _ in log.steps])
    assert np.all(asked.max(axis=0) <= [0.3, HURRY, 0.4, 0.3])
    assert log.drone.lowest > 0.9 and log.drone.highest < 9.0


def test_the_same_flight_twice_gives_the_same():
    assert Log(SMALL, seed=5).pilot.shots == Log(SMALL, seed=5).pilot.shots


def test_nothing_is_asked_before_the_person_hands_over():
    pilot = Pilot(WALL)
    old = State(1.0, connected=True, let_go="You pressed STOP", battery=80)
    assert pilot.step(1.0, old, None, []) == (Velocity(), [])
    assert not pilot.done


# Motion


def _state(time, forward=0.0, **more):
    ready = dict(connected=True, armed=True, control=True, motors=True, flying=True)
    ready |= dict(height=1.2, heading=350.0, battery=80)
    north, east = forward * np.cos(np.radians(350)), forward * np.sin(np.radians(350))
    return State(time, **{**ready, "velocity": (north, east, 0.0), **more})


def _fix(time, x=0.0, y=0.0, distance=2000.0, sheet=True, yaw=0.0):
    turn = (0.0, -np.radians(yaw), 0.0)
    return Fix(time, Camera((1280, 720), 887.5, turn, x, y, distance), sheet, 1.0)


def test_an_old_fix_is_brought_up_to_the_present():
    motion = Motion()
    for i in range(80):
        now = i * 0.05
        motion.said(_state(now, velocity=(0.1, 0.4, 0.0) if now > 0.6 else (0.0, 0.0, 0.0)))
        motion.asked(now, Velocity(right=0.4))
        if now >= 0.25:
            motion.seen(_fix(now - 0.25, x=_went(now - 0.25)))
    assert motion.where(now).x == pytest.approx(_went(now), abs=15)
    assert motion.where(now).distance == pytest.approx(2000, abs=15)


def _went(time):
    time = max(time - 0.1, 0)
    return 400 * (time - 0.4 * (1 - np.exp(-time / 0.4)))


def test_the_guess_turns_with_the_compass():
    motion = Motion()
    motion.said(_state(0.0))
    motion.seen(_fix(0.0, yaw=1.0))
    motion.said(_state(0.2, heading=355.0))
    assert looks(motion.where(0.2)) == pytest.approx((6.0, 0.0), abs=1e-6)


def test_the_pretend_camera_stands_where_the_drawn_one_does():
    drone = Drone(seed=3)
    drone.run(1)
    place = replace(drone.place(100.5), yaw=5.0)
    drone.place = lambda time: place
    turn = photo.stand(aim(MINI2, place)[0], 0, 0)[0]
    camera = drone.camera(100.5)
    assert cv2.Rodrigues(np.array(camera.turn))[0] == pytest.approx(turn, abs=1e-6)
    assert looks(camera)[0] == pytest.approx(-5.0, abs=0.1)


# Fixes that cannot be true


def _hovering(motion, until):
    """Two seconds or so of standing still."""
    for i in range(round(until * 20)):
        now = i * 0.05
        motion.said(_state(now))
        motion.asked(now, Velocity())
        motion.seen(_fix(now, sheet=now < 1))


@pytest.mark.parametrize("off", [dict(y=62.0), dict(x=220.0), dict(distance=2300.0)])
def test_a_fix_that_jumps_is_not_believed_at_once(off):
    motion = Motion()
    _hovering(motion, 2)
    for i in range(10):
        time = 2 + i * 0.05
        motion.said(_state(time))
        motion.seen(_fix(time, sheet=False, **off))
        assert motion.doubted
    here = motion.where(2.5)
    assert (here.x, here.y, here.distance) == pytest.approx((0, 0, 2000), abs=5)


def test_the_printed_sheet_is_believed_after_less_than_half_a_second():
    motion = Motion()
    _hovering(motion, 2)
    for i in range(10):
        motion.said(_state(2 + i * 0.05))
        motion.seen(_fix(2 + i * 0.05, y=62.0))
    assert motion.where(2.5).y == pytest.approx(62, abs=5)


def test_a_wrong_distance_without_the_sheet_does_not_send_the_drone_to_the_wall():
    log = Log(tracker=Tracker(1, slip=(120, 126, (0, 0, 900))), seed=1)
    assert log.drone.nearest > 1.7 and log.pilot.done


def test_fixes_off_by_a_course_or_a_brick_for_a_while_do_not_end_the_flight():
    for seed, slip in enumerate([(0, 62, 0), (220, 0, 0), (0, 0, -900)]):
        log = Log(tracker=Tracker(seed, slip=(120, 121, slip)), seed=seed)
        assert log.pilot.failed is None and len(log.pilot.shots) == 9
        assert max(_apart(log.drone.photos[s.name], s.camera) for s in log.pilot.shots) < 60


# Safety in the air


def _taken_off(time=1.0):
    """A pilot whose drone has reached its first height at `time`."""
    pilot = Pilot(WALL)
    _, (prepare,) = pilot.step(0.0, _state(0.0, flying=False, control=False), None, [])
    _, (takeoff,) = pilot.step(0.05, _state(0.05, flying=False), None, [Answer(prepare, True)])
    pilot.step(time, _state(time), None, [Answer(takeoff, True)])
    return pilot


def _aloft(distance=2000.0):
    """A pilot that backed off a little, to about `distance`, and is on its way at 3 seconds."""
    pilot, velocity, away = _taken_off(0.4), Velocity(), distance - 300
    for i in range(1, 53):
        now, forward = 0.4 + i * 0.05, velocity.forward
        away -= 50 * forward
        fix, state = _fix(now - 0.02, distance=away), _state(now, forward)
        velocity, orders = pilot.step(now, state, fix, [])
    assert not pilot.done and velocity != Velocity() and not orders
    assert pilot.says.startswith("Photo 1 of")
    return pilot


def test_too_near_to_the_wall_it_backs_off_before_anything_else():
    pilot = _aloft(distance=1750.0)
    for i in range(20):
        now = 3.05 + i * 0.05
        state = _state(now, battery=80 if i < 15 else 20)
        velocity, orders = pilot.step(now, state, _fix(now, distance=1450.0), [])
    assert -HURRY <= velocity.forward <= -RETREAT and not orders
    assert velocity == Velocity(forward=velocity.forward)


def test_a_fix_too_near_to_the_wall_stops_the_approach_even_before_it_is_believed():
    pilot = _aloft(distance=2800.0)
    velocity, _ = pilot.step(3.05, _state(3.05), _fix(3.03, distance=2800.0), [])
    assert velocity.forward > 0.1
    velocity, _ = pilot.step(3.1, _state(3.1), _fix(3.08, distance=1300.0), [])
    assert pilot.motion.doubted and velocity.forward < 0


@pytest.mark.parametrize("seed", range(12))
def test_a_gust_does_not_bring_it_nearer_than_the_limit(seed):
    log = Log(trouble=Trouble(gust=(118, 121, 0.4)), seed=seed)
    assert log.drone.nearest > 1.4 and log.pilot.failed is None


@pytest.mark.parametrize("rate", [15, 5, 3])
@pytest.mark.parametrize("speed", [0.15, 0.25, 0.3, 0.4, 0.5])
def test_a_slide_that_the_drone_does_not_measure_does_not_end_at_the_wall(speed, rate):
    log = Log(tracker=Tracker(1, rate=rate), trouble=Trouble(slide=(112, (0, 0, -speed))))
    assert log.orders()[-1] == "land" and log.drone.nearest > 1.1


@pytest.mark.parametrize("start", np.arange(102.5, 105, 0.5))
def test_a_slide_that_begins_in_the_climb_does_not_end_at_the_wall(start):
    log = Log(trouble=Trouble(slide=(start, (0, 0, -0.5))))
    assert log.orders()[-1] == "land" and log.drone.nearest > 0.8


@pytest.mark.parametrize("slide", [(0.1, 0, 0), (-0.07, 0, 0.07), (0, 0, -0.1)])
def test_a_slow_slide_costs_no_photo(slide):
    log = Log(trouble=Trouble(slide=(112, slide)))
    assert log.pilot.failed is None and len(log.pilot.shots) == 9
    assert log.drone.nearest > 1.7 and max(log.off()) < 150


@pytest.mark.parametrize("start", np.arange(104, 107, 0.5))
def test_a_push_at_the_first_move_does_not_make_it_land_at_the_wall(start):
    log = Log(trouble=Trouble(gust=(start, start + 4, 0.6)))
    assert log.drone.nearest > 1.1
    log = Log(trouble=Trouble(slide=(start, (0, 0, -0.3))))
    assert log.drone.nearest > 1.5 and log.pilot.failed


def test_a_short_push_in_the_climb_does_not_end_the_flight():
    log = Log(trouble=Trouble(gust=(103.8, 104.8, 0.8)))
    assert log.pilot.failed is None and len(log.pilot.shots) == 9


def test_a_strong_gust_does_not_make_it_land_beside_the_wall():
    log = Log(trouble=Trouble(gust=(118, 121, 1.0)))
    landing = next(state for state, _, orders in log.steps if "land" in orders)
    assert log.drone.nearest > 0.3 and log.drone.place(landing.time).distance > 1900


def test_without_a_fix_it_hovers_and_then_lands_where_it_is():
    pilot, asked = _aloft(), {}
    for i in range(1, 200):
        now = 3 + i * 0.05
        velocity, orders = pilot.step(now, _state(now), None, [])
        asked[round(now - 3, 2)] = velocity, [order.do for order in orders]
    assert asked[0.4][0] != Velocity()
    assert all(velocity == Velocity() for after, (velocity, _) in asked.items() if after > 0.5)
    landing = [after for after, (_, orders) in asked.items() if orders == ["land"]]
    assert landing == [pytest.approx(8, abs=0.1)]
    assert "out of sight" in pilot.failed


def test_a_short_loss_of_sight_only_costs_time():
    log = Log(tracker=Tracker(0, blind=(120, 125)))
    assert log.pilot.failed is None and len(log.pilot.shots) == 9


@pytest.mark.parametrize(
    "state, release",
    [
        (dict(control=False), False),
        (dict(armed=False, control=False, let_go="You moved a stick"), False),
        (dict(connected=False), True),
        (dict(late=3.1), True),
    ],
)
def test_it_never_flies_on_without_the_drone_in_hand(state, release):
    pilot = _aloft()
    state = dict(state)
    now = 3.05 + state.pop("late", 0)
    velocity, orders = pilot.step(now, _state(3.05, **state), _fix(now), [])
    assert velocity == Velocity() and pilot.done and pilot.failed
    assert orders == ([Order("release")] if release else [])
    assert pilot.step(now + 0.05, _state(now + 0.05), _fix(now + 0.05), []) == (Velocity(), [])


@pytest.mark.parametrize("listens", [5.0, np.inf])
def test_after_the_take_off_it_waits_a_moment_for_the_drone_to_follow(listens):
    pilot, velocity, away = _taken_off(), Velocity(), 2000.0
    for now in np.arange(1.05, 1.0 + GRIP + 0.5, 0.05):
        away -= 50 * velocity.forward
        fix, state = _fix(now, distance=away), _state(now, velocity.forward, control=now >= listens)
        velocity, orders = pilot.step(now, state, fix, [])
        if now < min(listens, GRIP):
            assert (velocity, orders, pilot.done) == (Velocity(), [], False)
    assert (velocity == Velocity()) == pilot.done == (listens == np.inf)


def test_a_short_silence_of_the_iphone_only_costs_time():
    pilot = _aloft()
    for late in (0.6, 1.5, 2.9):  # low as it was, it must not climb on old news
        old = _state(3.05, height=0.8)
        assert pilot.step(3.05 + late, old, None, []) == (Velocity(), [])
    assert not pilot.done
    log = Log(trouble=Trouble(silent=(120, 122)), tracker=Tracker(0, blind=(120, 122)))
    assert log.pilot.failed is None and len(log.pilot.shots) == 9


def test_the_person_can_take_the_drone_at_any_time():
    log = Log(trouble=Trouble(lets_go=125))
    assert log.pilot.failed == "You moved a stick"
    assert log.steps[-1][0].time <= 125.2


def test_a_low_battery_brings_it_back():
    log = Log(trouble=Trouble(drain=1.2), battery=60.0)
    pilot = log.pilot
    assert "25 per cent" in pilot.failed and pilot.done
    assert 0 < len(pilot.shots) < 9 and len(pilot.shots) + len(pilot.skipped) == 9
    after = next(i for i, (state, _, _) in enumerate(log.steps) if 0 < state.battery <= 25)
    assert log.orders(after) == ["land"]
    assert abs(log.drone.camera(log.drone.now).x - 200) < 400  # where it took off


@pytest.mark.parametrize("weak", [dict(battery=25), dict(low_battery=True)])
def test_a_low_battery_is_seen_before_the_take_off(weak):
    pilot = Pilot(WALL)
    _, orders = pilot.step(1.0, _state(1.0, flying=False, control=False, **weak), None, [])
    assert pilot.done and "battery" in pilot.failed and orders == [Order("release")]


def test_near_the_ground_it_climbs_even_without_a_fix():
    pilot = _aloft()
    for i in range(1, 20):
        velocity, _ = pilot.step(3 + i * 0.05, _state(3 + i * 0.05, height=0.8), None, [])
    assert velocity == Velocity(up=pytest.approx(0.2))


# Orders that fail


def test_a_photo_is_tried_three_times_and_then_the_place_is_skipped():
    log = Log(trouble=Trouble(refused={"photo": (2, 3)}))
    assert len(log.pilot.shots) == 9 and log.orders().count("photo") == 11
    log = Log(trouble=Trouble(refused={"photo": (2, 3, 4)}))
    assert len(log.pilot.shots) == 8 and len(log.pilot.skipped) == 1
    assert log.orders().count("photo") == 11 and log.pilot.failed is None


def test_a_camera_that_takes_no_photos_ends_the_flight_after_three_places():
    log = Log(trouble=Trouble(refused={"photo": range(1, 100)}))
    assert "no photos" in log.pilot.failed and log.orders().count("photo") == 9
    assert log.orders()[-1] == "land"


def test_a_take_off_that_fails_ends_the_flight():
    log = Log(trouble=Trouble(refused={"takeoff": (1,)}))
    assert "take-off" in log.pilot.failed and log.orders() == ["prepare", "takeoff", "release"]


def test_a_landing_that_is_refused_is_asked_again():
    assert Log(SMALL, trouble=Trouble(refused={"land": (1, 2)})).pilot.failed is None
    log = Log(SMALL, trouble=Trouble(refused={"land": (1, 2, 3)}))
    assert "by hand" in log.pilot.failed and log.orders()[-1] == "release"


def test_a_photo_counts_even_if_the_camera_does_not_tell_its_name():
    log = Log(SMALL, trouble=Trouble(nameless=True))
    assert [shot.name for shot in log.pilot.shots] == [None, None]
    assert log.pilot.failed is None and log.orders().count("photo") == 2


# When the fixes or the drone cannot be trusted


class Wrong(Tracker):
    """A tracker whose fixes are changed from a time on; `change` gets the fix and the first one."""

    def __init__(self, seed, start, change):
        super().__init__(seed)
        self._start, self._change, self._first = start, change, None

    def look(self, drone):
        fix = super().look(drone)
        if fix is None or fix.time < self._start:
            return fix
        self._first = self._first or fix
        return replace(self._change(fix, self._first), time=fix.time)


def _strayed(log, start):
    """Metres from where the drone was at a time to where it was furthest until the alarm."""
    then = log.drone.place(start)
    times = [state.time for state, _, _ in log.steps if start < state.time <= log.alarm]
    path = [log.drone.place(time) for time in times]
    return max(_apart(place, then) for place in path) / 1000


@pytest.mark.parametrize("seed, start", list(enumerate(np.arange(106, 130, 2.0))))
def test_no_view_of_the_wall_ends_the_flight(seed, start):
    log = Log(tracker=Tracker(seed, blind=(start, np.inf)), seed=seed)
    assert "out of sight" in log.pilot.failed and log.orders()[-1] == "land"
    assert _strayed(log, start) < 1 and log.drone.nearest > 1.3


@pytest.mark.parametrize("seed, start", list(enumerate(np.arange(106, 130, 2.0))))
def test_a_picture_that_stands_nearly_still_ends_the_flight(seed, start):
    rng = np.random.default_rng(seed)

    def shaken(_, first):
        c = first.camera
        return replace(first, camera=replace(c, x=c.x + rng.normal(0, 3), y=c.y + rng.normal(0, 3)))

    log = Log(tracker=Wrong(seed, start, shaken), seed=seed)
    assert "own speeds" in log.pilot.failed and log.orders()[-1] == "land"
    assert _strayed(log, start) < 1.4 and log.drone.nearest > 0.6


def test_a_wall_that_seems_near_wherever_it_flies_does_not_send_it_far():
    def near(fix, _):
        return replace(fix, camera=replace(fix.camera, distance=1200 + fix.time))

    log = Log(tracker=Wrong(1, 112, near))
    assert log.pilot.failed and log.orders()[-1] == "land"
    assert max(place.distance for place in map(log.drone.place, np.arange(112, 140))) < 6000


@pytest.mark.parametrize("scale", [0.6, 1.6])
def test_a_wrong_scale_ends_the_flight(scale):
    def wrong(fix, _):
        c = fix.camera
        return replace(
            fix, camera=replace(c, x=c.x * scale, y=c.y * scale, distance=c.distance * scale)
        )

    log = Log(Area(3200, 4800, 1600, 1400), tracker=Wrong(1, 0, wrong), distance=2.4)
    assert "own speeds" in log.pilot.failed and log.drone.nearest > 1.2


@pytest.mark.parametrize("axis", ["right", "up", "turn", "forward"])
@pytest.mark.parametrize("distance", [1.6, 1.8, 2.6])
def test_an_axis_the_wrong_way_round_ends_the_flight(axis, distance):
    log = Log(trouble=Trouble(makes={axis: -1}), distance=distance)
    assert log.pilot.failed and log.orders()[-1] == "land"
    assert _strayed(log, 105) < 3.5 and log.drone.nearest > distance - 0.6


@pytest.mark.parametrize("push, nearest", [(0.4, 0.4), (-0.4, 1.8)])
@pytest.mark.parametrize("start", np.arange(104, 107, 0.5))
def test_a_push_does_not_hide_that_forward_is_the_wrong_way_round(start, push, nearest):
    trouble = Trouble(makes={"forward": -1}, gust=(start, start + 2, push))
    log = Log(trouble=trouble)
    assert "does not back away" in log.pilot.failed and log.orders()[-1] == "land"
    assert log.drone.nearest > nearest and len(log.pilot.shots) == 0 and log.pilot.disobeyed


@pytest.mark.parametrize("distance", [1.5, 1.8, 2.0])
def test_a_gust_that_looks_like_the_right_answer_does_not_bring_it_to_the_wall(distance):
    makes = {"forward": -1}
    calm = Log(trouble=Trouble(makes=makes), distance=distance)
    first = next(state.time for state, velocity, _ in calm.steps if velocity.forward)
    for late in np.arange(-0.1, 0.45, 0.05):
        gust = first + late, first + late + 1, -0.4
        log = Log(trouble=Trouble(makes=makes, gust=gust), distance=distance)
        assert "does not back away" in log.pilot.failed and log.drone.nearest > 0.3


@pytest.mark.parametrize("push", [0, -0.3])
def test_a_drone_that_does_not_move_when_told_lands(push):
    log = Log(trouble=Trouble(makes={"forward": 0}, gust=(105, 108, push)))
    assert "does not back away" in log.pilot.failed and log.drone.nearest > 1.9


def test_too_much_wind_ends_the_flight_before_it_brings_the_drone_to_the_wall():
    for seed in range(8):
        log = Log(seed=seed, wind=0.3)
        assert log.pilot.failed and log.drone.nearest > 0.8


@pytest.mark.parametrize("wind", [0.05, 0.1])
def test_wind_and_gusts_do_not_raise_a_false_alarm(wind):
    for seed in range(8):
        push = 0.4 if seed % 2 else -0.4
        log = Log(seed=seed, wind=wind, trouble=Trouble(gust=(115 + seed, 118 + seed, push)))
        assert log.pilot.failed is None


def test_a_flight_does_not_go_on_for_ever():
    def restless(fix, _):
        c = fix.camera
        return replace(fix, camera=replace(c, x=c.x + 90 * np.sin(2 * fix.time)))

    log = Log(tracker=Wrong(1, 106, restless))
    assert log.pilot.done and log.drone.aloft < 260


def test_an_answer_to_an_older_order_does_not_count():
    pilot = Pilot(WALL)
    _, (prepare,) = pilot.step(0.0, _state(0.0, flying=False, control=False), None, [])
    pilot.step(0.1, _state(0.1, flying=False), None, [Answer(replace(prepare), True)])
    assert pilot.says == "Getting the camera ready"
    _, orders = pilot.step(0.2, _state(0.2, flying=False), None, [Answer(prepare, True)])
    assert [order.do for order in orders] == ["takeoff"]


def test_nobody_is_told_to_stop_a_landing_of_the_app():
    pilot = _aloft()
    velocity, orders = pilot.step(3.05, _state(3.05, control=False, landing=True), None, [])
    assert (velocity, orders, pilot.done) == (Velocity(), [], True)
    assert "leave the sticks alone" in pilot.says
