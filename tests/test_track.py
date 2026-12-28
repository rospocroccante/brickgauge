"""The tracker against drawn video: every fix right, and none where there is no certainty."""

from copy import deepcopy
from dataclasses import replace

import cv2
import numpy as np
import pytest
from fake_iphone import sheet_view

from brickgauge import track
from brickgauge.camera import Camera
from brickgauge.drone import looks
from brickgauge.sheet import CROSSES
from brickgauge.track import Tracker
from sim import campaign, photo, survey, video, wall

SIZE = (960, 720)
WRONG = 40.0  # millimetres; a slip by one course is more


@pytest.fixture(scope="module", autouse=True)
def _two_threads():
    before = cv2.getNumThreads()
    cv2.setNumThreads(2)
    yield
    cv2.setNumThreads(before)


def _painted(seed: int, bond: str = "stretcher", askew: float = 1.0) -> photo.Painted:
    rng = np.random.default_rng(seed)
    spec, look = wall.Spec(bond=bond), photo.Look(spread=0.08)
    return survey.finite_wall(spec, look, (-2000, 2000, -1000, 1000), (0.0, 0.0, askew), 2.0, rng)


@pytest.fixture(scope="module")
def painted() -> photo.Painted:
    return _painted(5)


def _off(fix, place: survey.Place) -> float:
    true = video.camera(place, SIZE)
    apart = [getattr(fix.camera, axis) - getattr(true, axis) for axis in ("x", "y", "distance")]
    return float(np.linalg.norm(apart))


@pytest.fixture(scope="module")
def flown(painted):
    """A tracker that flew to the left and back to the right, and how far off each fix was."""
    rng = np.random.default_rng(1)
    stops = [(0, 0, 2000), (60, 0, 2000), (-900, -200, 2000), (900, 200, 2000)]
    tracker, off, moments = Tracker(), [], video.fly(stops, rng, rate=6.0, size=SIZE)
    for moment in moments:
        frame = video.frame(painted, moment.place, rng, SIZE, moment.smear, moment.gain)
        fix = tracker.see(frame, moment.time)
        off.append(np.nan if fix is None else _off(fix, moment.place))
    return tracker, np.array(off), moments[-1]


def test_every_fix_of_a_flight_is_right(flown):
    _, off, _ = flown
    assert np.isfinite(off).mean() > 0.9
    assert np.nanmax(off) < 25


def test_the_fix_has_the_size_and_lens_of_the_frame(painted):
    rng = np.random.default_rng(2)
    tracker = Tracker()
    frames = (video.frame(painted, survey.Place(60, 40, 2000), rng, SIZE) for _ in range(10))
    fix = next(fix for i, frame in enumerate(frames) if (fix := tracker.see(frame, i / 10)))
    assert fix.sheet
    assert fix.camera.size == SIZE
    assert fix.camera.focal == pytest.approx(2773.5 / 4000 * 960)


@pytest.mark.parametrize("distance, gains", [(3000, (0.6, 1.0)), (2000, (1.1, 1.3))])
def test_the_sheet_is_read_from_far_away_and_where_the_paper_glares(painted, distance, gains):
    rng = np.random.default_rng(10)
    for gain in np.linspace(*gains, 8):
        place = survey.Place(*rng.uniform(-300, 300, 2), distance, rng.uniform(-8, 8))
        found = track.crosses_in(video.frame(painted, place, rng, SIZE, gain=gain))
        assert found is not None
        assert found == pytest.approx(video.camera(place, SIZE).to_photo(CROSSES), abs=1)


def test_no_first_fix_without_the_sheet(painted):
    rng = np.random.default_rng(3)
    tracker = Tracker()
    for i in range(5):
        frame = video.frame(painted, survey.Place(1500, 0, 1500), rng, SIZE)
        assert tracker.see(frame, i / 10) is None


@pytest.mark.parametrize(
    "askew, seen", [(-10, True), (10, True), (16, False), (90, False), (180, False)]
)
def test_a_first_fix_only_from_a_sheet_that_hangs_upright(askew, seen):
    rng = np.random.default_rng(3)
    painted, tracker, place = _painted(5, askew=askew), Tracker(), survey.Place(60, 40, 2000)
    fixes = [tracker.see(video.frame(painted, place, rng, SIZE), i / 10) for i in range(6)]
    assert any(fixes) == seen
    assert all(_off(fix, place) < 25 for fix in fixes if fix)


def test_no_fix_from_what_is_not_this_wall(flown):
    tracker, _, last = flown
    tracker = deepcopy(tracker)
    rng = np.random.default_rng(4)
    noise = rng.integers(0, 256, SIZE[::-1], dtype=np.uint8)
    other = video.frame(_painted(6, "random"), survey.Place(700, 200, 2000), rng, SIZE)
    for i, frame in enumerate((np.zeros_like(noise), noise, other)):
        assert tracker.see(frame, last.time + 0.1 * (i + 1)) is None


def _hover(painted, tracker, start: float, astray) -> list[float]:
    """How far off the fixes are of a drone that hovers, with a guess that far astray."""
    rng = np.random.default_rng(5)
    place = survey.Place(-500, 60, 2000)
    true = video.camera(place, SIZE)
    guess = replace(true, x=true.x + astray[0], y=true.y + astray[1])
    frames = (video.frame(painted, place, rng, SIZE) for _ in range(4))
    fixes = [tracker.see(frame, start + i / 10, guess) for i, frame in enumerate(frames)]
    return [_off(fix, place) for fix in fixes if fix]


# Among them whole courses of 62 mm and whole bricks of 220 mm.
@pytest.mark.parametrize("astray", [(300, 0), (0, 310), (0, -434), (440, 0), (-350, 350)])
def test_found_again_after_seconds_with_a_guess_far_off(painted, flown, astray):
    tracker, _, last = flown
    off = _hover(painted, deepcopy(tracker), last.time + 5, astray)
    assert off
    assert max(off) < WRONG


def test_a_guess_that_is_put_right_does_not_lose_the_wall(painted, flown):
    tracker, _, last = flown
    tracker = deepcopy(tracker)
    assert _hover(painted, tracker, last.time + 5, (-350, 350))
    assert len(_hover(painted, tracker, last.time + 5.5, (0, 0))) == 4


def _view_off(camera, true) -> float:
    """How far apart the middles of two views are on the wall; a tilt hardly changes that."""
    middle = (np.array([camera.size]) - 1) / 2
    return float(np.linalg.norm(camera.to_wall(middle) - true.to_wall(middle)))


def test_the_first_fix_is_right_where_the_wall_ends_in_the_view():
    spec, look = (part for part in campaign.case(3005) if isinstance(part, wall.Spec | photo.Look))
    ends = (-1700, 1700, -800, 1300)
    rng = np.random.default_rng(0)
    painted = survey.finite_wall(spec, look, ends, (0.0, 0.0, 0.1), 2.0, rng)
    size, foot, view = (1280, 720), [], []
    for low in (170, 300, 450):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            tracker = Tracker()
            for i in range(9):
                yaw, pitch = rng.normal(0, 1), rng.normal(0, 0.4)
                place = survey.Place(20 * i - 80, low + 10 * i, 2300, yaw, pitch)
                fix = tracker.see(video.frame(painted, place, rng, size), i / 10)
                if fix:
                    true = video.camera(place, size)
                    foot.append(np.hypot(fix.camera.x - true.x, fix.camera.y - true.y))
                    view.append(_view_off(fix.camera, true))
    assert len(foot) > 40
    assert max(foot) < 25
    assert max(view) < 5


@pytest.fixture(scope="module")
def crooked():
    """An old wall with crooked courses, and a tracker that flew along it."""
    spec = wall.Spec(size_error=12, place_error=10, turn_error=3, wave=15, roughness=4)
    rng = np.random.default_rng(3)
    look = photo.Look(spread=0.2, texture=0.25)
    ends = (-2000, 2000, -1000, 1000)
    painted = survey.finite_wall(spec, look, ends, (0.0, 0.0, 0.5), 4.0, rng)
    tracker, off = Tracker(), []
    stops = [(0, 0, 2000), (60, 0, 2000), (-900, -200, 2000), (900, 200, 2000)]
    moments = video.fly(stops, rng, rate=6.0, size=SIZE)
    for moment in moments:
        frame = video.frame(painted, moment.place, rng, SIZE, moment.smear, moment.gain)
        if fix := tracker.see(frame, moment.time):
            off.append(_view_off(fix.camera, video.camera(moment.place, SIZE)))
    return painted, tracker, moments, off


def test_an_old_wall_with_crooked_courses_is_followed_all_the_same(crooked):
    _, _, moments, off = crooked
    assert len(off) > 0.85 * len(moments)
    assert max(off) < 20


def test_an_old_wall_is_found_again_though_its_courses_do_not_tell_the_size(crooked):
    painted, flown, moments, _ = crooked
    rng = np.random.default_rng(8)
    for x, y, distance in ((-600, -200, 2200), (500, 100, 1900), (0, -150, 2300)):
        tracker, found = deepcopy(flown), []
        place = survey.Place(x, y, distance)
        true = video.camera(place, SIZE)
        guess = replace(true, x=x + 350, y=y - 200, distance=distance + 200)
        for i in range(10):
            frame = video.frame(painted, place, rng, SIZE)
            found.append(tracker.see(frame, moments[-1].time + 5 + i / 10, guess))
        found = [fix for fix in found if fix]
        assert len(found) > 4
        assert max(_view_off(fix.camera, true) for fix in found) < 25


@pytest.mark.parametrize("yaw", [-15, 15])
def test_the_first_fix_from_aside(painted, yaw):
    """A sheet looks nearly the same from the left and from the right."""
    rng = np.random.default_rng(6)
    place = survey.Place(np.sign(yaw) * 400, 100, 2000, yaw, 0.4)
    tracker, true = Tracker(), video.camera(place, SIZE)
    fixes = [tracker.see(video.frame(painted, place, rng, SIZE), i / 10) for i in range(8)]
    fixes = [fix for fix in fixes if fix]
    assert fixes
    for fix in fixes:
        assert _off(fix, place) < 25
        assert looks(fix.camera) == pytest.approx(looks(true), abs=1)


@pytest.mark.parametrize("size", [(1280, 720), (960, 720)])
@pytest.mark.parametrize("yaw", [-30, -8, 0, 30])
def test_the_crosses_are_found_from_aside(size, yaw):
    focal = track.FOCAL * size[0]
    camera = Camera(size, focal, (0.05, np.radians(yaw), 0.02), distance=2000.0)
    aim = camera.to_wall(np.array([[0.3 * size[0], 0.6 * size[1]]]))[0]
    camera = replace(camera, x=-aim[0], y=-aim[1])
    found = track.crosses_in(sheet_view(camera).astype(np.uint8))
    assert found == pytest.approx(camera.to_photo(CROSSES), abs=0.5)


@pytest.mark.parametrize("bend", [-0.03, 0.03])
def test_a_lens_that_bends_is_learnt(painted, bend):
    """Nobody tells the tracker of it; unnoticed it costs 40 to 90 mm at the ends of a wall."""
    rng = np.random.default_rng(1)
    stops = [(0, 0, 2000), (60, 0, 2000), (-1100, -300, 2000), (1100, 300, 2000)]
    tracker, off = Tracker(), []
    for moment in video.fly(stops, rng, rate=5.0, size=SIZE):
        frame = video.frame(painted, moment.place, rng, SIZE, moment.smear, bend=bend)
        fix = tracker.see(frame, moment.time)
        if fix:
            off.append(_off(fix, moment.place))
            assert fix.camera.bend == pytest.approx(bend, abs=0.005)
    assert len(off) > 30
    assert max(off) < 20


def test_a_wrong_focal_length_only_scales_the_distance(painted):
    rng = np.random.default_rng(1)
    tracker, fixes = Tracker(focal=1.04 * video.FOCAL), []
    for moment in video.fly([(0, 0, 2000), (-900, 200, 2000)], rng, rate=6.0, size=SIZE):
        fix = tracker.see(video.frame(painted, moment.place, rng, SIZE), moment.time)
        if fix:
            fixes.append((fix.camera, moment.place))
    assert fixes
    for camera, place in fixes:
        assert np.hypot(camera.x - place.x, camera.y - place.y) < 25
        assert camera.distance / place.distance == pytest.approx(1.04, abs=0.01)
