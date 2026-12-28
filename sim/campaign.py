"""Draws many different walls, measures them from their photos and counts the errors.

    python -m sim.campaign 1200 1300 --jobs 4 --out out/campaign

Each number is a different wall: bond, colours, joints, light, camera and phone all change.
Numbers 1200 to 1299 were kept for the table in the README. The others may have been used to build
and tune the program.
"""

import argparse
import csv
import json
import os
import pathlib
import time

import numpy as np

from brickgauge.measure import CannotMeasure, Measured, measure
from brickgauge.photo import to_linear
from brickgauge.sheet import CENTRE, PER_MM, draw_page
from brickgauge.wall import Brick, find_faults, out_of_line
from brickgauge.whole import workers
from sim import photo, wall
from sim.compare import compare, drawn_bricks

LIMIT = 3.0  # millimetres, as in the program

BRICKS = {
    "red": ((150, 78, 58),),
    "brown": ((112, 74, 58),),
    "yellow": ((192, 164, 112),),
    "black": ((72, 66, 66),),
    "pale": ((186, 176, 160),),
    "mixed": ((150, 78, 58), (96, 62, 52), (176, 120, 84)),
    "dark mix": ((112, 74, 58), (72, 66, 66), (134, 84, 66)),
}
MORTARS = {
    "light": (178, 174, 166),
    "grey": (126, 123, 118),
    "dark": (74, 73, 74),
    "sand": (186, 170, 140),
}

ALIKE = {("black", "dark"), ("pale", "light"), ("pale", "sand"), ("yellow", "sand")}


def case(number: int):
    """Everything about one wall and its photo, decided by its number."""
    rng = np.random.default_rng(number)
    pick = lambda low, high: float(rng.uniform(low, high))  # noqa: E731
    bricks, mortar = rng.choice(list(BRICKS)), rng.choice(list(MORTARS))
    height = float(rng.choice([50, 50, 65]))
    bed, perpend = pick(8, 14), pick(7, 13)
    spec = wall.Spec(
        height=height,
        bond=str(rng.choice(wall.BONDS)),
        bed=bed,
        perpend=perpend,
        size_error=pick(0.3, 2.0),
        place_error=pick(0.3, 1.2),
        turn_error=pick(0.05, 0.25),
        wave=pick(0, 1.5),
        roughness=pick(0.1, 1.6),
    )
    shot = photo.Shot(
        focal=3028 * pick(0.92, 1.04),
        width=pick(1300, 2200),
        yaw=pick(-18, 18),
        pitch=pick(-12, 12),
        roll=pick(-4, 4),
        k1=pick(-0.01, 0.01),
        k2=pick(-0.005, 0.005),
        blur=pick(0.6, 1.6),
        noise=pick(0.004, 0.02),
        sharpen=pick(0, 0.8),
        contrast=pick(0, 0.3),
        falloff=pick(0, 0.3),
        quality=int(pick(80, 97)),
    )
    sunny = rng.random() < 0.4
    look = photo.Look(
        bricks=BRICKS[bricks],
        spread=pick(0.04, 0.2),
        texture=pick(0.04, 0.16),
        mortar=MORTARS[mortar],
        recess=pick(0, 5),
        sun=pick(0.3, 0.75) if sunny else 0.0,
        sun_x=pick(-0.9, 0.9),
        sun_y=pick(-1.4, -0.3),
        hollow=pick(0.2, 0.6),
        corner=pick(1, 3.5),
        smear=pick(0, 3),
    )
    sheet = (pick(-150, 150), pick(-100, 100), pick(-4, 4))
    names = {"colour": str(bricks), "mortar": str(mortar), "light": "sun" if sunny else "shade"}
    return rng, spec, shot, look, sheet, names


def take(number: int):
    """The drawn wall, its photo as a phone would store it, and the case."""
    import cv2

    rng, spec, shot, look, sheet, names = case(number)
    left, right, top, bottom = photo.footprint(shot, 0, 0)
    drawn = wall.draw_up(spec, left - 60, right + 60, top - 60, bottom + 60, rng)
    placed = photo.Placed(*sheet, draw_page(), PER_MM, CENTRE)
    picture = photo.photograph(photo.paint(drawn, look, placed, rng), shot, rng)
    jpeg = cv2.imencode(".jpg", picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, shot.quality])[1]
    picture = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]
    known = shot.focal * (1 + rng.normal(0, 0.01))  # phones round the focal length they report
    return drawn, picture, known, (spec, shot, look, sheet, names)


def run(number: int) -> dict:
    drawn, picture, focal, (spec, shot, look, sheet, names) = take(number)
    result = {
        "number": number,
        **names,
        "bond": spec.bond,
        "bed_size": spec.bed,
        "perpend_size": spec.perpend,
        "recess": look.recess,
        "blur": shot.blur,
        "per_mm": shot.size[0] / shot.width,
        "slant": float(np.hypot(shot.yaw, shot.pitch)),
        "smear": look.smear,
        "sun": look.sun,
    }
    start = time.perf_counter()
    try:
        light = to_linear(picture)
        found = measure(light, focal, 0.03)
    except CannotMeasure as reason:
        return result | {"failed": str(reason)}
    result["seconds"] = time.perf_counter() - start
    return result | against(found, drawn, whole_bricks(drawn, shot, sheet), sheet)


def against(found: Measured, drawn: wall.DrawnWall, view: list[Brick], sheet) -> dict:
    """What there is to count once the measured wall lies over the drawn one.

    `view` holds the bricks that there were to measure.
    """
    seen = compare(found.bricks, drawn, sheet, found.joints)
    truth = out_of_line(view)
    off = {fault.brick for fault in find_faults(view, LIMIT)}
    marked = {seen["match"].get(fault.brick) for fault in find_faults(found.bricks, LIMIT)}
    return {
        "bricks": len(found.bricks),
        "scale": seen["scale"],
        "ghosts": seen["ghost_bricks"],
        "ghost_joints": seen["ghost_joints"],
        "in_view": len(view),
        "off": len(off),
        "off_marked": len(off & marked),
        "marked_wrongly": [max(map(abs, truth.get(b, (0, 0)))) for b in marked - off],
        "bed": seen["bed"].round(3).tolist(),
        "perpend": seen["perpend"].round(3).tolist(),
        "place": np.linalg.norm(seen["place"], axis=1).round(3).tolist(),
        "angle": seen["size"][:, 2].round(4).tolist(),
        "size": seen["size"][:, :2].round(3).tolist(),
    }


def whole_bricks(drawn, shot, sheet) -> list[Brick]:
    """The bricks that are entirely in the photo and clear of the sheet."""
    to_camera = np.linalg.inv(photo.pose(shot, 0, 0))
    whole = []
    for brick in drawn_bricks(drawn):
        p = np.c_[brick.corners(), np.ones(4)] @ to_camera.T
        p = p[:, :2] / p[:, 2:]
        p = p * (1 + shot.k1 * (p**2).sum(1, keepdims=True)) * shot.focal
        if (np.abs(p) < np.array(shot.size) / 2 - 25).all() and not hidden(brick, sheet):
            whole.append(brick)
    return whole


def hidden(brick: Brick, sheet) -> bool:
    """Does the printed sheet cover a part of this brick?"""
    corners, turn = brick.corners(), np.radians(sheet[2])
    away = np.concatenate([corners, corners.mean(0)[None]]) - sheet[:2]
    u = away @ [np.cos(turn), np.sin(turn)] + CENTRE[0]
    v = away @ [-np.sin(turn), np.cos(turn)] + CENTRE[1]
    return u.min() < 210 and u.max() > 0 and v.min() < 297 and v.max() > 0


def errors(results: list[dict], *kinds: str) -> np.ndarray:
    seen = joints(results, *kinds)
    return seen[:, 0] - seen[:, 1]


def joints(results: list[dict], *kinds: str) -> np.ndarray:
    """Measured width, real width and stated error of every joint."""
    rows = [np.array(r[kind]).reshape(-1, 3) for r in results for kind in kinds if kind in r]
    return np.concatenate(rows) if rows else np.zeros((0, 3))


def summary(results: list[dict]) -> str:
    done = [r for r in results if "failed" not in r]
    lines = [f"{len(results)} walls, {len(done)} measured"]
    if not done:
        return lines[0]
    seen = joints(done, "bed", "perpend")
    inside = np.mean(np.abs(seen[:, 0] - seen[:, 1]) < 2 * seen[:, 2])
    each = [joints([r], kind) for r in done for kind in ("bed", "perpend")]
    usual = [abs(np.median(w[:, 0]) - np.median(w[:, 1])) for w in each if len(w)]
    wrongly = [off for r in done for off in r["marked_wrongly"]]
    lines += [
        f"joints within the stated uncertainty: {inside:.1%}",
        f"usual width of the joints of a wall: 95 % within {np.percentile(usual, 95):.2f} mm",
        f"bricks measured that do not exist: {sum(r['ghosts'] for r in done)}",
        f"bricks out of line by more than {LIMIT:g} mm: {sum(r['off'] for r in done)} in view, "
        f"{sum(r['off_marked'] for r in done)} marked, {len(wrongly)} marked wrongly, of which "
        f"{sum(off > LIMIT - 1 for off in wrongly)} were {LIMIT - 1:g} mm off or more",
        "",
        table(done),
    ]
    return "\n".join(lines)


def table(results: list[dict]) -> str:
    """Errors of the joints by the light and by how alike brick and mortar are."""
    rows = {"All": results}
    for light in ("shade", "sun"):
        for name, alike in (("colours differ", False), ("colours alike", True)):
            rows[f"In the {light}, {name}"] = [
                r
                for r in results
                if r["light"] == light and ((r["colour"], r["mortar"]) in ALIKE) == alike
            ]
    lines = [
        "| Photo | Walls | Joints | Half within, mm | 95 % within, mm "
        "| Over 1 mm off, % | Bricks measured, % |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, some in rows.items():
        off = np.abs(errors(some, "bed", "perpend"))
        if len(off):
            found = sum(r["bricks"] - r["ghosts"] for r in some) / sum(r["in_view"] for r in some)
            lines.append(
                f"| {name} | {len(some)} | {len(off)} | {np.median(off):.2f} "
                f"| {np.percentile(off, 95):.2f} | {100 * np.mean(off > 1):.1f} "
                f"| {100 * found:.1f} |"
            )
    return "\n".join(lines)


def save_walls(results: list[dict], path) -> None:
    """One line for each wall."""
    with open(path, "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(
            [
                "wall",
                "bond",
                "bricks",
                "mortar",
                "light",
                "bricks_in_view",
                "bricks_measured",
                "joints",
                "half_within_mm",
                "95_percent_within_mm",
                "over_1_mm_percent",
            ]
        )
        for r in results:
            about = [r["number"], r["bond"], r["colour"], r["mortar"], r["light"]]
            off = np.abs(errors([r], "bed", "perpend"))
            if len(off):
                about += [r["in_view"], r["bricks"], len(off), f"{np.median(off):.2f}"]
                about += [f"{np.percentile(off, 95):.2f}", f"{100 * np.mean(off > 1):.0f}"]
            rows.writerow(about)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("first", type=int)
    ask.add_argument("last", type=int, help="not included")
    ask.add_argument("--jobs", type=int, default=4)
    ask.add_argument("--out", type=pathlib.Path)
    options = ask.parse_args()
    threads = str(max((os.cpu_count() or 4) // options.jobs, 1))
    for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = threads
    results = []
    with workers(options.jobs) as pool:
        for r in pool.map(run, range(options.first, options.last)):
            results.append(r)
            print(line(r), flush=True)
    print("\n" + summary(results))
    if options.out:
        options.out.mkdir(parents=True, exist_ok=True)
        (options.out / "results.json").write_text(json.dumps(results))
        save_walls(results, options.out / "walls.csv")


def line(r: dict) -> str:
    about = f"{r['number']:5} {r['bond']:9} {r['colour']:8} {r['mortar']:5} {r['light']:5}"
    if "failed" in r:
        return f"{about}  {r['failed']}"
    bed, perpend = errors([r], "bed"), errors([r], "perpend")
    return (
        f"{about} {r['bricks']:4}/{r['in_view']:<4} ghosts {r['ghosts']:2}  "
        f"bed {bed.mean():+.2f} sd {bed.std():.2f} max {np.abs(bed).max():.1f}  "
        f"perpend {perpend.mean():+.2f} sd {perpend.std():.2f} max {np.abs(perpend).max():.1f}  "
        f"place {np.median(r['place']):.1f}  scale {r['scale']:.4f}  {r['seconds']:.0f} s"
    )


if __name__ == "__main__":
    main()
