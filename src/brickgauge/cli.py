"""brickgauge sheet, brickgauge measure photo.jpg"""

import argparse
import pathlib
import sys

from brickgauge import photo, report
from brickgauge.measure import CannotMeasure, measure
from brickgauge.sheet import ACROSS, save_page


def main(arguments: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(
        prog="brickgauge", description="Measures the joints of a brick wall from one photo."
    )
    orders = ask.add_subparsers(dest="order", required=True)
    sheet = orders.add_parser("sheet", help="write the page to print and hold on the wall")
    sheet.add_argument("file", nargs="?", type=pathlib.Path, default="brickgauge-sheet.pdf")
    look = orders.add_parser("measure", help="measure the wall in a photo")
    look.add_argument("photo", type=pathlib.Path)
    look.add_argument(
        "--across",
        type=float,
        default=ACROSS,
        metavar="MM",
        help="distance between the top crosses of the printed sheet (150)",
    )
    look.add_argument(
        "--limit",
        type=float,
        default=3.0,
        metavar="MM",
        help="mark what is off by more than this (3)",
    )
    look.add_argument(
        "--out",
        type=pathlib.Path,
        metavar="FOLDER",
        help="where to write the marked photo and the table (beside the photo)",
    )
    given = ask.parse_args(arguments)

    if given.order == "sheet":
        save_page(given.file)
        print(f"Wrote {given.file}. Print it at 100 %.")
        return 0
    try:
        picture, focal, stated = photo.load(given.photo)
    except OSError as reason:
        print(f"Cannot read {given.photo}: {reason}", file=sys.stderr)
        return 2
    try:
        wall = measure(photo.to_linear(picture), focal, 0.03 if stated else 0.2, given.across)
    except CannotMeasure as reason:
        print(f"Cannot measure this photo. {reason}", file=sys.stderr)
        return 1
    folder = given.out or given.photo.parent
    folder.mkdir(parents=True, exist_ok=True)
    marked = folder / f"{given.photo.stem}-marked.jpg"
    table = folder / f"{given.photo.stem}-joints.csv"
    report.mark(picture, wall, given.limit).save(marked, quality=92)
    report.save_table(wall, table)
    print(report.summary(wall, given.limit))
    if not stated:
        print("\nThe file does not state its focal length. Use the original photo if you can.")
    print(f"\n{marked}\n{table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
