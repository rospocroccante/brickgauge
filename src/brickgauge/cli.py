"""The command line: print the sheet, measure photos of a wall, fly a drone along it."""

import argparse
import pathlib
import sys
import time

import numpy as np
from PIL import Image

from brickgauge import photo, report, shots
from brickgauge.fly import CannotFly, carry, fly, nudge
from brickgauge.join import CannotJoin
from brickgauge.link import NoKey, code, key
from brickgauge.measure import CannotMeasure, measure
from brickgauge.pilot import Area
from brickgauge.sheet import ACROSS, save_page
from brickgauge.whole import measure_whole, workers

_PHOTOS = {".jpg", ".jpeg", ".png", ".heic"}
_AT_A_TIME = 4  # photos; each needs about 2 GB
_CROPPED = 0.1  # share by which the focal length may miss the one in the file


def main(arguments: list[str] | None = None) -> int:
    given = _arguments().parse_args(arguments)
    try:
        given.order(given)
    except OSError as reason:
        print(f"Cannot read or write a file: {reason}", file=sys.stderr)
        return 2
    except (CannotMeasure, CannotJoin) as reason:
        print(f"Cannot measure this wall. {reason}", file=sys.stderr)
        return 1
    except (CannotFly, NoKey) as reason:
        print(f"Cannot fly. {reason}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def _arguments() -> argparse.ArgumentParser:
    ask = argparse.ArgumentParser(
        prog="brickgauge", description="Measures the joints of a brick wall from photos."
    )
    orders = ask.add_subparsers(required=True)

    sheet = orders.add_parser("sheet", help="write the page to print and hold on the wall")
    sheet.add_argument("file", nargs="?", type=pathlib.Path, default="brickgauge-sheet.pdf")
    sheet.set_defaults(order=_sheet)

    look = orders.add_parser("measure", help="measure the wall in one photo or in several")
    look.add_argument(
        "photos",
        nargs="+",
        type=pathlib.Path,
        metavar="PHOTO",
        help="photos of one wall that overlap, or a folder of them",
    )
    look.add_argument(
        "--out",
        type=pathlib.Path,
        metavar="FOLDER",
        help="where to write the marked picture and the table (beside the photos)",
    )
    look.set_defaults(order=_measure)

    pair = orders.add_parser("pair", help="let your iPhone take velocities from this computer")
    pair.set_defaults(order=_pair)

    air = orders.add_parser("fly", help="photograph a wall with a DJI Mini 2 and measure it")
    air.add_argument(
        "folder",
        nargs="?",
        type=pathlib.Path,
        default=time.strftime("flight-%Y-%m-%d-%H%M"),
        help="where the photos go (a new one named after the time)",
    )
    for side, usual, most, where in (
        ("left", 2.0, 20, "to the left of"),
        ("right", 2.0, 20, "to the right of"),
        ("up", 1.0, 8, "above"),
        ("down", 1.0, 8, "below"),
    ):
        air.add_argument(
            f"--{side}",
            type=_between(0, most),
            default=usual,
            metavar="M",
            help=f"metres of wall to photograph {where} the centre of the sheet ({usual:g})",
        )
    air.add_argument(
        "--distance",
        type=_between(1.7, 3),
        default=2.0,
        metavar="M",
        help="metres between the drone and the wall (2)",
    )
    air.add_argument(
        "--rehearse",
        action="store_true",
        help="fly in the simulator inside the drone, on the ground with the propellers off",
    )
    air.set_defaults(order=_fly, out=None)

    out = orders.add_parser("nudge", help="a few short moves of the drone in the open")
    out.add_argument(
        "folder",
        nargs="?",
        type=pathlib.Path,
        default=time.strftime("nudge-%Y-%m-%d-%H%M"),
        help="where the log goes (a new one named after the time)",
    )
    out.set_defaults(order=_nudge)

    walk = orders.add_parser("carry", help="see where the drone is while you carry it by hand")
    walk.add_argument(
        "folder",
        nargs="?",
        type=pathlib.Path,
        default=time.strftime("carry-%Y-%m-%d-%H%M"),
        help="where the live pictures go (a new one named after the time)",
    )
    walk.set_defaults(order=_carry)

    for order in (look, air, walk):
        order.add_argument(
            "--across",
            type=_between(50, 1000),
            default=ACROSS,
            metavar="MM",
            help="distance between the top crosses of the printed sheet (150)",
        )
    for order in (look, air):
        order.add_argument(
            "--limit",
            type=_between(0.1, 50),
            default=3.0,
            metavar="MM",
            help="mark what is off by more than this (3)",
        )
    return ask


def _between(least: float, most: float):
    def number(text: str) -> float:
        value = float(text)
        if not least <= value <= most:
            raise argparse.ArgumentTypeError(f"{text} is not between {least:g} and {most:g}")
        return value

    return number


def _sheet(given):
    save_page(given.file)
    print(f"Wrote {given.file}. Print it at 100 %.")


def _measure(given):
    first = given.photos[0]
    if len(given.photos) == 1 and (first / shots.RECORD).exists():
        return _flown(first, given)
    found = [file for given_one in given.photos for file in _files(given_one)]
    files = [file for file in found if not photo.is_result(file)]
    if len(files) > 1:
        return _whole(files, None, given)
    if not files:
        only = ", only results of this program" if found else ""
        raise CannotMeasure(f"There are no photos in {first}{only}.")

    picture, focal, stated = photo.load(files[0])
    wall = measure(photo.to_linear(picture), focal, 0.03 if stated else 0.2, given.across)
    _write(picture, wall, given.out or files[0].parent, files[0].stem, given.limit)
    if not stated:
        print("\nThe file does not state its focal length. Use the original photo if you can.")
    elif abs(np.log(wall.camera.focal / focal)) > _CROPPED:
        print("\nThe photo does not fit the focal length in its file. Was it cropped? The whole")
        print("photo gives a better measurement.")


def _files(place: pathlib.Path) -> list[pathlib.Path]:
    if not place.is_dir():
        return [place]
    found = (f for f in place.iterdir() if f.suffix.lower() in _PHOTOS and f.name[0] != ".")
    return sorted(found)


def _flown(folder: pathlib.Path, given):
    """The photos of a flight, each with a guess of where it was taken."""
    asked, across = shots.load(folder)
    photos = shots.recall(folder)
    if len(photos) < len(asked) and shots.bring(folder, shots.on_cards()):
        photos = shots.recall(folder)
    if not photos:
        raise CannotMeasure(
            "The photos of this flight are still in the drone. "
            "Join it to this computer with its cable and try again."
        )
    if given.across == ACROSS:
        given.across = across
    files, guesses = zip(*photos, strict=True)
    _whole(list(files), list(guesses), given)


def _whole(files, guesses, given):
    """Several photos of one wall. The results go into a folder of their own."""
    print(f"Measuring {len(files)} photos")
    jobs = min(len(files), _AT_A_TIME)
    with workers(jobs) as pool:
        wall, picture = measure_whole(files, pool, given.across, guesses)
    folder = given.out or files[0].parent / "wall"
    folder.mkdir(parents=True, exist_ok=True)
    photo.save_result(Image.fromarray(picture), folder / "wall.jpg")
    print()
    _write(picture, wall, folder, "wall", given.limit)
    print(folder / "wall.jpg")


def _write(picture, wall, folder: pathlib.Path, name: str, limit: float):
    folder.mkdir(parents=True, exist_ok=True)
    marked, table = folder / f"{name}-marked.jpg", folder / f"{name}-joints.csv"
    photo.save_result(report.mark(picture, wall, limit), marked)
    report.save_table(wall, table)
    print(report.summary(wall, limit))
    print(f"\n{marked}\n{table}")


def _pair(given):
    print(code(key()))
    print("Point the camera of the iPhone at this code and open the link.")
    print("Show it to nobody else: it lets a phone and this computer fly the drone together.")


def _carry(given):
    carry(given.folder, given.across)
    print(f"{given.folder} holds the pictures and the log.")


def _nudge(given):
    nudge(given.folder)
    print(f"The drone goes where it is asked. {given.folder} holds the log.")


def _fly(given):
    area = Area(*(1000 * metres for metres in (given.left, given.right, given.up, given.down)))
    fly(area, given.folder, 1000 * given.distance, given.across, rehearse=given.rehearse)
    if given.rehearse:
        print(f"The rehearsal is over. {given.folder} holds its log.")
    else:
        _flown(given.folder, given)


if __name__ == "__main__":
    sys.exit(main())
