import json
import os
import pathlib
import re
import signal
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from fake_iphone import APART, WALL, Iphone, free_port, message, photo, sheet_view, until

from brickgauge import fly, link, nudge, rehearsal, shots
from brickgauge.camera import Camera
from brickgauge.drone import Fix, Order, Shot, Velocity

AREA = fly.Area(500, 500, 500, 500)
FOCAL = 2773.5 / 4000


class Tracker:
    """Says that every frame shows the sheet from two metres."""

    takes = 0.0

    def __init__(self, across, focal):
        assert focal == FOCAL

    def see(self, frame, when, guess=None):
        time.sleep(self.takes)
        return Fix(when, Camera((1280, 720), 887.5, distance=2000.0), True, 1.0)


DISOBEYED = "Forward: the drone goes another way"


class Pilot:
    """Takes off, moves for a while, takes two photos, lands."""

    flies = 0.5  # seconds
    broken = False
    wrong = None  # why it failed, in the end

    def __init__(self, area, distance):
        self.motion = SimpleNamespace(where=lambda time: None)
        self.shots, self.says, self.done, self.failed = [], "Waiting", False, None
        self.disobeyed = self.wrong == DISOBEYED
        self.fixes, self.steps, self.answers = [], [], []
        self.plan = [Order("takeoff"), None, Order("photo"), Order("photo"), Order("land")]
        self.open = None
        Pilot.last = self

    def step(self, now, state, fix, answers):
        self.steps.append((now, state))
        self.fixes += [fix] * (fix is not None)
        self.answers += answers
        for answer in answers:
            if answer.order is self.open:
                self.open = None
                if not answer.ok:
                    self.failed, self.done = answer.why, True
                elif "name" in answer.more:
                    camera = Camera((4000, 3000), 2773.5, x=np.float64(12.5), distance=2000.0)
                    when = now + APART * len(self.shots)
                    self.shots.append(Shot(when, camera, answer.more["name"]))
        if self.broken and state.flying:
            raise ZeroDivisionError("the pilot is broken")
        orders = []
        if self.done or self.open:
            pass
        elif not self.plan:
            self.done, self.says, self.failed = True, "Done", self.wrong
        elif self.plan[0]:
            self.open = self.plan.pop(0)
            orders = [self.open]
            self.since = now
        elif now - self.since > self.flies:
            self.plan.pop(0)
        self.says = "Flying" if state.flying else self.says
        return Velocity(forward=0.1), orders


@pytest.fixture
def run(tmp_path, tmp_path_factory, monkeypatch):
    """Runs a flight against a fake iPhone; `run.phone` is the one that came first."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    link.key()
    monkeypatch.setattr(link.shutil, "which", lambda name: None)
    monkeypatch.setattr(fly, "Tracker", Tracker)
    monkeypatch.setattr(fly, "Pilot", Pilot)
    monkeypatch.setattr(Tracker, "takes", 0.0)
    monkeypatch.setattr(Pilot, "flies", 0.05)
    monkeypatch.setattr(Pilot, "broken", False)
    monkeypatch.setattr(shots, "VOLUMES", tmp_path_factory.mktemp("volumes"))
    monkeypatch.setattr(fly, "STEADY", 0.1)
    (link.settings() / "video.json").write_text(json.dumps({"128x72": FOCAL}))
    (link.settings() / "nudge.txt").touch()
    macs = []

    class Phone(link.Phone):
        def __init__(self, folder, port):
            super().__init__(folder, free_port())
            macs.append(self)

    monkeypatch.setattr(fly, "Phone", Phone)

    def run(
        meanwhile=lambda: None,
        films=WALL,
        view=WALL,
        stuck=False,
        state=(),
        order=fly.fly,
        frozen=False,
        **options,
    ):
        def come():
            run.phone = Iphone(until(lambda: macs)[0].port, films, view, **dict(state))
            run.phone.stuck, run.phone.frozen = stuck, frozen
            meanwhile()

        helper = threading.Thread(target=come, daemon=True)
        helper.start()
        try:
            order(*[AREA] * (order is fly.fly), tmp_path / "flight", **options)
        finally:
            helper.join(5)
        return shots.recall(tmp_path / "flight") if order is fly.fly else None

    run.folder, run.macs = tmp_path / "flight", macs
    return run


def join_card(photos: dict[str, bytes], name="Untitled"):
    """The drone's cable, or its card, in this Mac."""
    folder = shots.VOLUMES / f".{name}" / "DCIM" / "100MEDIA"
    folder.mkdir(parents=True)
    for file, content in photos.items():
        (folder / file).write_bytes(content)
    (shots.VOLUMES / f".{name}").rename(shots.VOLUMES / name)


def gaps(phone) -> np.ndarray:
    return np.diff([when for when, kind, _ in phone.came if kind == "M"])


def test_a_flight_brings_the_photos_home(run, capsys):
    photos = run()
    assert [path.name for path, _ in photos] == ["DJI_0001.JPG", "DJI_0002.JPG"]
    assert photos[0][0].read_bytes() == run.phone.card["DJI_0001.JPG"]
    assert photos[0][1] == Camera((4000, 3000), 2773.5, x=12.5, distance=2000.0)
    assert shots.load(run.folder)[1] == fly.ACROSS
    assert len(list((run.folder / "video").glob("*.jpg"))) >= 2  # for the time after the flight
    log = (run.folder / "flight.log").read_text()
    for word in ("state ", "Order(do='takeoff'", "answer ", "fix ", "velocity "):
        assert word in log
    assert "Flying" in capsys.readouterr().out


def test_velocities_keep_their_pace_while_the_tracker_works(run, monkeypatch):
    monkeypatch.setattr(Tracker, "takes", 0.4)
    monkeypatch.setattr(Pilot, "flies", 1.3)
    run()
    assert len(gaps(run.phone)) > 20
    assert gaps(run.phone).max() < 0.2


def test_the_tracker_gets_the_newest_frame(run, monkeypatch):
    monkeypatch.setattr(Tracker, "takes", 0.25)
    monkeypatch.setattr(Pilot, "flies", 1.3)
    run()
    times = np.array([fix.time for fix in Pilot.last.fixes])
    assert len(times) >= 4
    assert np.diff(times).min() > 0.2  # a queue would hand over frames 0.05 s apart


def test_a_picture_that_stands_still_shows_nothing_new(run, monkeypatch):
    monkeypatch.setattr(Pilot, "flies", 0.5)
    run(frozen=True)
    assert len(Pilot.last.fixes) <= 1


def test_now_is_on_the_clock_of_the_iphone(run):
    run()
    late = [now - state.time for now, state in Pilot.last.steps]
    assert min(late) > -0.01 and np.median(late) < 0.1


def test_a_lost_connection_is_taken_up_again(run, monkeypatch):
    monkeypatch.setattr(Pilot, "flies", 1.0)
    second = []

    def meanwhile():
        until(lambda: run.phone.state["flying"])
        time.sleep(0.3)
        state = run.phone.state
        run.phone.close()
        until(lambda: not run.macs[0].connected)
        time.sleep(0.3)
        second.append(Iphone(run.macs[0].port, WALL, **state))
        second[0].card = run.phone.card

    photos = run(meanwhile)
    assert len(photos) == 2
    assert len(second[0].said("M")) > 5


def test_photos_are_fetched_after_the_person_took_over(run, monkeypatch):
    monkeypatch.setattr(Pilot, "flies", 0.05)

    def meanwhile():
        until(lambda: len(Pilot.last.shots) == 1)
        Pilot.last.failed, Pilot.last.done = "You moved a stick", True
        time.sleep(0.4)
        assert not any(order["do"] == "fetch" for order in run.phone.said("O"))
        run.phone.touch_down()

    assert len(run(meanwhile)) >= 1


def test_photos_come_with_the_cable_when_the_air_fails(run, capsys):
    def meanwhile():
        until(lambda: fetches(run.phone))
        time.sleep(0.8)
        join_card(run.phone.card)

    photos = run(meanwhile, stuck=True)
    assert [path.read_bytes() for path, _ in photos] == list(run.phone.card.values())
    assert "Join the drone to this Mac" in capsys.readouterr().out


def test_a_cable_ends_the_wait_for_photos_over_the_air(run, monkeypatch):
    slow_card(monkeypatch, 30.0, 30.0)

    def meanwhile():
        until(lambda: fetches(run.phone))
        join_card(run.phone.card)

    start = time.monotonic()
    assert len(run(meanwhile)) == 2
    assert time.monotonic() - start < 5.0


def test_a_photo_that_is_not_on_the_card_is_reported(run, capsys):
    def meanwhile():
        until(lambda: fetches(run.phone))
        join_card(dict(list(run.phone.card.items())[:1]))

    assert len(run(meanwhile, stuck=True)) == 1
    assert "1 of 2 photos are missing" in capsys.readouterr().out


def test_the_card_of_another_drone_is_not_taken_for_this_one(run, capsys):
    def meanwhile():
        until(lambda: fetches(run.phone))
        join_card({"notes.txt": b"nothing", "DJI_0001.JPG": b"no photo"}, "Other")
        until(lambda: "not on this card" in (run.folder / "flight.log").read_text())
        join_card(run.phone.card)

    assert len(run(meanwhile, stuck=True)) == 2


def test_a_flight_without_photos_is_an_error(run):
    def meanwhile():
        until(lambda: run.phone.state["flying"])
        Pilot.last.failed, Pilot.last.done = "You moved a stick", True

    with pytest.raises(fly.CannotFly, match="stick"):
        run(meanwhile)


def given_back(phone) -> bool:
    """Whether the last velocity was zero and a release followed."""
    kinds = [(kind, said) for _, kind, said in phone.came]
    release = next(i for i, (_, said) in enumerate(kinds) if said.get("do") == "release")
    zero = {"forward": 0.0, "right": 0.0, "up": 0.0, "turn": 0.0}
    return kinds[release - 1] == ("M", zero) and all(kind == "O" for kind, _ in kinds[release:])


def test_ctrl_c_gives_the_drone_back(run, monkeypatch, capsys):
    monkeypatch.setattr(Pilot, "flies", 20)
    signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell may have switched it off

    def meanwhile():
        until(lambda: run.phone.state["flying"] and Pilot.last.fixes)
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        run(meanwhile)
    assert given_back(run.phone)
    assert "the drone hovers and the sticks work" in capsys.readouterr().out


def test_an_error_gives_the_drone_back(run, monkeypatch, capsys):
    monkeypatch.setattr(Pilot, "broken", True)
    with pytest.raises(ZeroDivisionError):
        run()
    assert given_back(run.phone)
    assert "the sticks work" in capsys.readouterr().out
    assert "the pilot is broken" in (run.folder / "flight.log").read_text()


def test_an_error_in_the_tracker_gives_the_drone_back(run, monkeypatch):
    monkeypatch.setattr(Pilot, "flies", 5)
    monkeypatch.setattr(Tracker, "see", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run()
    assert given_back(run.phone)


def test_no_promise_without_an_answer(run, monkeypatch, capsys):
    monkeypatch.setattr(Pilot, "broken", True)
    monkeypatch.setattr(Iphone, "answer", answer_all_but("release"))
    with pytest.raises(ZeroDivisionError):
        run()
    out = capsys.readouterr().out
    assert "did not confirm" in out and "hovers" not in out


def answer_all_but(what):
    answer = Iphone.answer
    return lambda phone, order: None if order["do"] == what else answer(phone, order)


def view(size, focal=FOCAL):
    return sheet_view(Camera(size, focal * size[0], x=100.0, y=-80.0, distance=1500.0))


def test_a_rehearsal_starts_and_stops_the_simulator_and_learns_the_lens(run, capsys):
    photos = run(films=view((640, 480), 0.75), view=view((2000, 1500)), rehearse=True)
    orders = [(order["do"], order.get("on")) for order in run.phone.said("O")]
    assert orders[:2] == [("prepare", None), ("rehearse", True)]
    assert orders[-1] == ("rehearse", False) and len(photos) == 2
    first, last = Pilot.last.fixes[0].camera, Pilot.last.fixes[-1].camera
    assert (first.x, first.y) == pytest.approx((0, rehearsal.BELOW))
    assert first.distance == pytest.approx(rehearsal.AWAY)
    assert last.distance < first.distance
    assert rehearsal.known((640, 480)) == pytest.approx(0.75, rel=0.01)
    out = capsys.readouterr().out
    assert re.search("640 x 480, 9[23] % as wide", out)
    assert "1.50 m" in out and "went well" in out


def test_a_rehearsal_waits_until_the_sheet_is_in_sight(run, capsys):
    def meanwhile():
        until(lambda: run.phone.said("O"))
        time.sleep(0.6)
        assert [order["do"] for order in run.phone.said("O")] == ["prepare"]
        run.phone.films = view((640, 480))

    empty = np.full((480, 640), 90, np.uint8)
    run(meanwhile, films=empty, view=view((2000, 1500)), rehearse=True)
    assert "Turn the camera to the printed sheet" in capsys.readouterr().out


def test_a_rehearsal_whose_photos_show_no_sheet_teaches_nothing(run):
    with pytest.raises(fly.CannotFly, match="not in the photos"):
        run(films=view((640, 480)), rehearse=True)
    assert rehearsal.known((640, 480)) is None


def test_no_flight_before_a_rehearsal(run):
    with pytest.raises(fly.CannotFly, match="No rehearsal yet .* 160x90"):
        run(films=np.full((90, 160), 90, np.uint8))
    assert "takeoff" not in [order["do"] for order in run.phone.said("O")]


def test_no_flight_without_a_live_picture(run, monkeypatch):
    monkeypatch.setattr(fly, "BLACK", 0.5)
    with pytest.raises(fly.CannotFly, match="no steady live picture"):
        run(films=None)


def test_no_flight_while_the_simulator_runs(run):
    with pytest.raises(fly.CannotFly, match="simulator"):
        run(state={"rehearsal": True})
    assert "takeoff" not in [order["do"] for order in run.phone.said("O")]


def test_a_folder_holds_one_flight(run):
    photos = run()
    with pytest.raises(fly.CannotFly, match="another folder"):
        fly.fly(AREA, run.folder)
    assert shots.recall(run.folder) == photos


def test_a_port_in_use_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(link.shutil, "which", lambda name: None)
    monkeypatch.setattr(fly, "Tracker", Tracker)
    monkeypatch.setattr(fly, "Pilot", Pilot)
    monkeypatch.setattr(fly, "obeyed", lambda: True)
    with link.Phone(tmp_path, 0) as mac, pytest.raises(fly.CannotFly, match=str(mac.port)):
        fly.fly(AREA, tmp_path / "flight", port=mac.port)


def slow_card(monkeypatch, *pauses):
    """Photos leave the iPhone after these pauses, the answer after the last one."""
    answer = Iphone.answer

    def slowly(phone, order):
        if order["do"] != "fetch":
            return answer(phone, order)

        def read():
            for pause, name in zip(pauses, order["names"], strict=False):
                time.sleep(pause)
                phone.send(photo(name, phone.card[name]))
            time.sleep(pauses[-1])
            phone.send(message(b"A", {"id": order["id"], "ok": True, "why": None}))

        threading.Thread(target=read, daemon=True).start()

    monkeypatch.setattr(Iphone, "answer", slowly)


def fetches(phone) -> int:
    return sum(order["do"] == "fetch" for order in phone.said("O"))


def test_the_first_photo_may_take_longer_than_the_next(run, monkeypatch):
    monkeypatch.setattr(fly, "PATIENCE", 0.3)
    monkeypatch.setattr(fly, "LISTING", 3.0)
    slow_card(monkeypatch, 0.6, 0.1, 0.1)
    assert len(run()) == 2 and fetches(run.phone) == 1


def test_patience_starts_anew_with_each_photo(run, monkeypatch):
    monkeypatch.setattr(fly, "PATIENCE", 0.45)
    monkeypatch.setattr(fly, "LISTING", 0.45)
    slow_card(monkeypatch, 0.25, 0.25, 0.25)
    assert len(run()) == 2 and fetches(run.phone) == 1


def test_an_iphone_that_goes_away_leaves_the_cable(run, monkeypatch):
    slow_card(monkeypatch, 30.0, 30.0)

    def meanwhile():
        until(lambda: fetches(run.phone))
        run.phone.close()
        time.sleep(0.5)
        join_card(run.phone.card)

    start = time.monotonic()
    assert len(run(meanwhile)) == 2
    assert time.monotonic() - start < 5.0


def test_why_the_iphone_let_go_is_in_the_log_even_after_the_flight(run, monkeypatch):
    slow_card(monkeypatch, 0.1, 0.1, 0.1)

    def meanwhile():
        until(lambda: fetches(run.phone))
        run.phone.state["let_go"] = "You moved a stick"

    run(meanwhile)
    assert "let_go=You moved a stick" in (run.folder / "flight.log").read_text()


class Nudge(Pilot):
    """Lands after a few moves."""

    def __init__(self):
        super().__init__(None, None)
        self.plan = [Order("takeoff"), None, Order("land")]
        self.went = ["To the right: asked 1.6 m, went 1.5"]

    remember = fly.Nudge.remember


def test_a_nudge_needs_no_sheet_and_no_rehearsal(run, monkeypatch, capsys):
    monkeypatch.setattr(fly, "Nudge", Nudge)
    monkeypatch.setattr(Nudge, "flies", 0.3)
    (link.settings() / "video.json").unlink()
    run(order=fly.nudge)
    assert "To the right: asked 1.6 m, went 1.5" in capsys.readouterr().out
    assert [order["do"] for order in run.phone.said("O")] == ["prepare", "takeoff", "land"]
    assert not Pilot.last.fixes and film(run)


def test_a_nudge_that_goes_wrong_is_an_error(run, monkeypatch):
    monkeypatch.setattr(fly, "Nudge", Nudge)
    monkeypatch.setattr(Nudge, "broken", True)
    with pytest.raises(ZeroDivisionError):
        run(order=fly.nudge)
    assert run.phone.said("O")[-1]["do"] == "release"


def test_flights_at_a_wall_need_a_nudge_that_went_well(run, monkeypatch):
    monkeypatch.setattr(fly, "Nudge", Nudge)
    stick = "You moved a stick"
    for wrong, allowed in ((None, True), (stick, True), (DISOBEYED, False), (stick, False)):
        monkeypatch.setattr(Nudge, "wrong", wrong)
        with pytest.raises(fly.CannotFly, match=wrong) if wrong else nullcontext():
            run(order=fly.nudge)
        run.macs.clear()
        assert nudge.obeyed() is allowed
    with pytest.raises(fly.CannotFly, match="No nudge went well"):
        fly.fly(AREA, run.folder)


@pytest.mark.parametrize(
    "wrong, allowed", [("The flight takes too long", True), (DISOBEYED, False)]
)
def test_a_drone_that_disobeys_at_a_wall_needs_a_new_nudge(wrong, allowed, run, monkeypatch):
    monkeypatch.setattr(Pilot, "wrong", wrong)
    run()
    assert nudge.obeyed() is allowed


def test_a_nudge_counts_for_half_a_day(run, monkeypatch):
    monkeypatch.setattr(fly, "Nudge", Nudge)
    run(order=fly.nudge)
    for hours, counts in ((0, True), (11, True), (13, False), (-1, False)):
        when = time.time() - 3600 * hours
        os.utime(link.settings() / "nudge.txt", (when, when))
        assert nudge.obeyed() is counts


def test_no_nudge_while_the_simulator_runs(run):
    with pytest.raises(fly.CannotFly, match="simulator"):
        run(order=fly.nudge, state={"rehearsal": True})


def film(run) -> list[pathlib.Path]:
    return list((run.folder / "video").glob("*.jpg"))


def test_a_drone_carried_by_hand_says_where_it_is(run, capsys):
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def meanwhile():
        until(lambda: len(film(run)) > 5)
        os.kill(os.getpid(), signal.SIGINT)

    run(meanwhile, order=fly.carry)
    out = capsys.readouterr().out
    assert "0.00 m left, 0.00 m above the sheet, 2.00 m from the wall" in out
    assert "Placed 100 % of" in out
    assert [order["do"] for order in run.phone.said("O")] == ["prepare"]
    assert not run.phone.said("M")  # nothing flies


def test_a_carried_drone_that_gets_lost_is_reported(run, monkeypatch, capsys):
    times, see = [], Tracker.see

    def lost_at_times(self, frame, when):
        times.append(when)
        return None if len(times) in (1, 2, 6, 7, 8) else see(self, frame, when)

    monkeypatch.setattr(Tracker, "see", lost_at_times)
    run(lambda: until(lambda: len(times) > 10) and run.phone.close(), order=fly.carry)
    count, gap = len(times) - 2, times[8] - times[4]
    out = capsys.readouterr().out
    assert f"Placed {100 * (count - 3) / count:.0f} % of {count} pictures" in out
    assert f"never lost for more than {gap:.1f} s" in out


def test_a_carried_drone_that_never_sees_the_wall_is_an_error(run, monkeypatch):
    monkeypatch.setattr(Tracker, "see", lambda *_: None)
    with pytest.raises(fly.CannotFly, match="never found"):
        run(lambda: until(lambda: len(film(run)) > 2) and run.phone.close(), order=fly.carry)


def test_nothing_is_written_outside_the_folder(run, tmp_path):
    run()
    assert [p.name for p in pathlib.Path(tmp_path).iterdir()] == ["flight"]
