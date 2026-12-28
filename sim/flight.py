"""Whole flights along drawn walls: filmed, flown, photographed, joined and measured.

    python -m sim.flight 3000 3004 --wide 4.8 --high 2.7 --out out/flights

Only the drone, its camera and the wall are drawn. Tracker, pilot, joining and measuring are the
real ones. Millimetres from the centre of the sheet, as everywhere. The numbers are those of the
walls in `sim.campaign`, seen in other light. 3200 to 3211 were kept for the table in the README.
"""

import argparse
import csv
import json
import os
import pathlib
import time
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image

from brickgauge import report
from brickgauge.camera import Camera
from brickgauge.join import CannotJoin
from brickgauge.measure import CannotMeasure
from brickgauge.pilot import Area, Pilot
from brickgauge.track import Tracker
from brickgauge.whole import measure_whole, workers
from sim import campaign, drone, photo, survey, video
from sim.compare import drawn_bricks

SHEET = 1.3  # metres from the ground to the centre of the sheet
LATE = 0.25  # seconds from the shutter to the fix
RATE = 12.0  # frames a second that the tracker gets to see
WRONG = 40.0  # millimetres; a fix further off could have slipped by a course


@dataclass
class Film:
    """What the pretend drone sees, given to the real tracker."""

    painted: photo.Painted
    pilot: Pilot
    rng: np.random.Generator
    tracker: Tracker = field(default_factory=Tracker)
    seen: list = field(default_factory=list)  # time, fix or None, true camera
    took: list = field(default_factory=list)  # seconds of work for each frame
    _next: float = 0.0
    _gain: float = 1.0

    def look(self, flying: drone.Drone):
        when = flying.now - LATE
        if when < max(self._next, 100.1):
            return None
        self._next = when + 1 / RATE
        if self.rng.random() < 0.01:
            self._gain = self.rng.uniform(0.65, 1.3)  # the camera adapts to the light
        frame = video.frame(
            self.painted,
            flying.place(when),
            self.rng,
            drone.VIDEO.size,
            smear(flying, when, 1 / 60, drone.VIDEO.focal),
            self._gain,
        )
        start = time.perf_counter()
        fix = self.tracker.see(frame, when, self.pilot.motion.where(when))
        self.took.append(time.perf_counter() - start)
        self.seen.append((when, fix, flying.camera(when)))
        return fix

    def errors(self) -> np.ndarray:
        """Millimetres between each fix and the truth: along the wall, up and down, away from it."""
        return np.array(
            [
                [fix.camera.x - true.x, fix.camera.y - true.y, fix.camera.distance - true.distance]
                for _, fix, true in self.seen
                if fix
            ]
        ).reshape(-1, 3)


def smear(flying: drone.Drone, when: float, shutter: float, focal: float) -> tuple[float, float]:
    """Pixels by which the picture moves while the shutter is open."""
    one, two = flying.place(when - shutter / 2), flying.place(when + shutter / 2)
    return (two.x - one.x) * focal / one.distance, (two.y - one.y) * focal / one.distance


def site(number: int, wide: float, high: float):
    """The drawn wall of that number, its ends in millimetres and the turn of its sheet."""
    _, spec, _, look, (_, _, turned), names = campaign.case(number)
    ends = (-400 * wide, 600 * wide, 1000 * (SHEET - high), 1000 * SHEET)
    rng = np.random.default_rng(number + 10**6)
    painted = survey.finite_wall(replace(spec, faults=10), look, ends, (0, 0, turned), 3.0, rng)
    return painted, ends, turned, names | {"bond": spec.bond}


def take(job) -> None:
    """One photo from the place where the drone really was."""
    number, wide, high, place, moved, count, file = job
    rng = np.random.default_rng([number, count])
    shot, at = survey.aim(replace(survey.MINI2, k1=0.004, smear=moved), place)
    picture = photo.photograph(site(number, wide, high)[0], shot, rng, at)
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 24  # focal length on 35 mm film
    Image.fromarray(picture).save(file, quality=shot.quality, exif=exif)


def fly(
    number: int,
    wide: float,
    high: float,
    seed: int,
    wind: float,
    distance: float,
    trouble: drone.Trouble | None = None,
):
    painted, ends, _, _ = site(number, wide, high)
    left, right, top, bottom = ends
    pilot = Pilot(Area(-left, right, -top, bottom), 1000 * distance)
    flying = drone.Drone(seed, wind, sheet=SHEET, trouble=trouble)
    film = Film(painted, pilot, np.random.default_rng(seed))
    drone.fly(pilot, flying, film)
    return pilot, flying, film


def told(pilot: Pilot, flying: drone.Drone, film: Film) -> dict:
    """What there is to say about a flight."""
    off = np.linalg.norm(film.errors()[:, :2], axis=1)
    off = off if len(off) else np.array([np.nan])
    blind = np.mean([fix is None for when, fix, _ in film.seen if when > film.seen[0][0] + 5])
    guess = [_apart(flying.photos[shot.name], shot.camera) for shot in pilot.shots]
    return {
        "ended": pilot.failed or "done",
        "photos": len(pilot.shots),
        "skipped": len(pilot.skipped),
        "aloft": flying.aloft,
        "nearest": float(flying.nearest),
        "fixes": len(film.errors()),
        "fix": float(np.median(off)),
        "worst_fix": float(off.max()),
        "wrong_fixes": int(np.sum(off > WRONG)),
        "blind": float(100 * blind),
        "work": float(1000 * np.median(film.took)),
        "guess": float(max(guess, default=np.nan)),
    }


def _apart(one: Camera, two: Camera) -> float:
    return float(np.linalg.norm([one.x - two.x, one.y - two.y, one.distance - two.distance]))


def run(number: int, given, pool: Executor) -> dict:
    """One flight and the wall measured from its photos, against the drawn one."""
    shape = number, given.wide, given.high
    painted, ends, turned, names = site(*shape)
    seed = number if given.seed is None else given.seed
    pilot, flying, film = fly(*shape, seed, given.wind, given.distance)
    result = {"number": number, **names, **told(pilot, flying, film)}
    print(line(result), flush=True)
    folder = given.out / str(number)
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / shot.name for shot in pilot.shots]
    jobs = []
    for count, shot in enumerate(pilot.shots):
        when = flying.taken[shot.name]
        moved = smear(flying, when, 1 / 120, survey.MINI2.focal)
        jobs.append((*shape, flying.place(when), moved, count, files[count]))
    list(pool.map(take, jobs))
    start = time.perf_counter()
    try:
        found, picture = measure_whole(files, pool, guesses=[shot.camera for shot in pilot.shots])
    except (CannotJoin, CannotMeasure) as reason:
        print(reason, flush=True)
        return result | {"failed": str(reason)}
    result["seconds"] = time.perf_counter() - start
    Image.fromarray(picture).save(folder / "wall.jpg", quality=92)
    report.mark(picture, found, campaign.LIMIT).save(folder / "marked.jpg", quality=92)
    sheet = (0, 0, turned)
    drawn = drawn_bricks(painted.wall)
    whole = 0.8 * np.median([brick.height for brick in drawn])
    view = [  # without the slivers that the ends of the wall leave of a brick
        brick
        for brick in drawn
        if brick.width > 35 and brick.height > whole and not campaign.hidden(brick, sheet)
    ]
    return result | campaign.against(found, painted.wall, view, sheet)


def line(r: dict) -> str:
    return (
        f"{r['number']:5} {r['ended']}: {r['photos']} photos, {r['skipped']} places skipped, "
        f"{r['aloft']:.0f} s in the air, never nearer than {r['nearest']:.2f} m; "
        f"{r['fixes']} fixes, half within {r['fix']:.0f} mm, worst {r['worst_fix']:.0f}, "
        f"{r['wrong_fixes']} wrong, {r['blind']:.0f} % of the frames without one, "
        f"{r['work']:.0f} ms each; guess for the photos within {r['guess']:.0f} mm"
    )


def save_flights(results: list[dict], path: pathlib.Path) -> None:
    """One line for each flight."""
    about = ["number", "bond", "colour", "mortar", "photos", "aloft", "nearest", "worst_fix"]
    names = ["wall", "bond", "bricks", "mortar", "photos", "seconds", "nearest_m", "worst_fix_mm"]
    names += ["bricks_in_view", "bricks_measured", "joints"]
    names += ["half_within_mm", "95_percent_within_mm", "over_1_mm_percent"]
    with open(path, "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(names)
        for r in results:
            row = [f"{r[k]:.2f}" if isinstance(r[k], float) else r[k] for k in about]
            off = np.abs(campaign.errors([r], "bed", "perpend"))
            if len(off):
                row += [r["in_view"], r["bricks"], len(off), f"{np.median(off):.2f}"]
                row += [f"{np.percentile(off, 95):.2f}", f"{100 * np.mean(off > 1):.0f}"]
            rows.writerow(row)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("first", type=int)
    ask.add_argument("last", type=int, nargs="?", help="not included; without it one flight")
    ask.add_argument("--wide", type=float, default=4.8, help="metres")
    ask.add_argument("--high", type=float, default=2.7, help="metres")
    ask.add_argument("--distance", type=float, default=2.0, help="metres from the wall")
    ask.add_argument("--seed", type=int, help="of the drone's faults; else the wall's number")
    ask.add_argument("--wind", type=float, default=0.05)
    ask.add_argument("--jobs", type=int, default=3)
    ask.add_argument("--out", type=pathlib.Path, default=pathlib.Path("out/flights"))
    given = ask.parse_args()
    for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "2"
    cv2.setNumThreads(2)
    given.out.mkdir(parents=True, exist_ok=True)
    results = []
    with workers(given.jobs) as pool:
        for number in range(given.first, given.last or given.first + 1):
            results.append(run(number, given, pool))
            print(campaign.summary(results[-1:]), flush=True)
    if len(results) > 1:
        print("\n" + campaign.summary(results))
    (given.out / "results.json").write_text(json.dumps(results))
    save_flights(results, given.out / "flights.csv")


if __name__ == "__main__":
    main()
