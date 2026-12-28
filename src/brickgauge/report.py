"""What the user gets: a marked photo, a table of every joint and a short summary."""

import csv

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from brickgauge.measure import Measured
from brickgauge.wall import find_faults, out_of_line, usual

NARROW, NORMAL, WIDE = np.array([[36, 92, 190], [240, 238, 230], [205, 52, 30]], float)
_FAULT = (250, 200, 0)
_FINEST = 1.6  # pixels to a millimetre of wall in the marked picture, at most
_KINDS = {"bed": "horizontal joints", "perpend": "vertical joints"}


def odd_joints(wall: Measured, limit: float) -> list:
    """Joints that differ from the usual one of their kind by more than the limit, worst first."""
    normal = {kind: usual(wall.joints, kind) for kind in _KINDS}
    odd = [(j, j.width - normal[j.kind]) for j in wall.joints]
    return sorted((o for o in odd if abs(o[1]) > limit), key=lambda o: -abs(o[1]))


def summary(wall: Measured, limit: float) -> str:
    lines = [
        f"{len(wall.bricks)} bricks and {len(wall.joints)} joints measured, "
        f"{wall.left_out} bricks left out (a side was unclear or out of view)"
    ]
    if wall.left_out > len(wall.bricks) / 2:
        lines.append(
            "That is a lot. Brick and mortar may be too alike, or the photo dark or blurred."
        )
    lines.append("")
    for kind, name in _KINDS.items():
        widths = [j.width for j in wall.joints if j.kind == kind]
        if widths:
            low, middle, high = np.percentile(widths, [10, 50, 90])
            lines.append(
                f"{name:18} usually {middle:4.1f} mm, 8 of 10 from {low:.1f} to {high:.1f}"
            )
    if wall.joints:
        margin = np.median([j.margin for j in wall.joints])
        lines += [f"{'':18} typical uncertainty of one joint: {margin:.1f} mm either way", ""]
    odd = odd_joints(wall, limit)
    lines.append(f"{len(odd)} joints differ from the usual one by more than {limit:g} mm")
    for joint, off in odd[:10]:
        a, b = joint.first, joint.second
        where = (
            f"course {a.course}, bricks {a.number} and {b.number}"
            if joint.kind == "perpend"
            else f"between brick {a.number} of course {a.course} and {b.number} of {b.course}"
        )
        side = "wider" if off > 0 else "narrower"
        lines.append(
            f"  {where}: {joint.width:.1f} mm (+/- {joint.margin:.1f}), {abs(off):.1f} {side}"
        )
    faults = find_faults(wall.bricks, limit)
    checked = len(out_of_line(wall.bricks))
    lines += [
        "",
        f"{len({f.brick for f in faults})} of {checked} bricks are out of line with their course "
        f"by more than {limit:g} mm",
    ]
    for fault in faults[:10]:
        lines.append(
            f"  course {fault.brick.course}, brick {fault.brick.number}: "
            f"{fault.amount:.1f} mm {fault.what}"
        )
    return "\n".join(lines)


def save_table(wall: Measured, path) -> None:
    """Every joint. x and y are millimetres on the wall from the centre of the sheet."""
    with open(path, "w", newline="") as file:
        table = csv.writer(file)
        table.writerow(
            [
                "kind",
                "course",
                "brick",
                "next_course",
                "next_brick",
                "x_mm",
                "y_mm",
                "width_mm",
                "uncertainty_mm",
            ]
        )
        for j in wall.joints:
            x, y = j.outline.mean(axis=0)
            table.writerow(
                [
                    j.kind,
                    j.first.course,
                    j.first.number,
                    j.second.course,
                    j.second.number,
                    round(x),
                    round(y),
                    f"{j.width:.1f}",
                    f"{j.margin:.1f}",
                ]
            )


def mark(picture: np.ndarray, wall: Measured, limit: float) -> Image.Image:
    """The photo with its joints coloured by how far they are from the usual width."""
    shrink = min(1.0, _FINEST / wall.camera.scale)
    small = cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    marked = (0.7 * small + 0.3 * 255).astype(np.uint8)

    def spots(points):  # sixteenths of a pixel, for smooth edges
        at = (wall.camera.to_photo(points) + 0.5) * shrink - 0.5
        return (at * 16).round().astype(np.int32)

    normal = {kind: usual(wall.joints, kind) for kind in _KINDS}
    for j in wall.joints:
        colour = _colour((j.width - normal[j.kind]) / limit)
        cv2.fillPoly(marked, [spots(j.outline)], colour, cv2.LINE_AA, 4)
    faults = find_faults(wall.bricks, limit)
    for fault in faults:
        around = [spots(fault.brick.corners())]
        cv2.polylines(marked, around, True, (0, 0, 0), 7, cv2.LINE_AA, 4)
        cv2.polylines(marked, around, True, _FAULT, 4, cv2.LINE_AA, 4)
    legend = np.asarray(_legend(marked.shape[1], normal, limit, bool(faults)))
    image = Image.fromarray(np.vstack([marked, legend]))
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    for joint, _ in odd_joints(wall, limit):
        x, y = spots(joint.outline).mean(axis=0) / 16
        _label(pen, (x, y), f"{joint.width:.1f}", font)
    for fault in faults:
        x, y = spots(fault.brick.corners()).mean(axis=0) / 16
        _label(pen, (x, y), f"{fault.amount:.1f} {fault.what}", font)
    return image


def _colour(share: float) -> tuple[int, int, int]:
    """Full colour at the limit, pale around the usual width."""
    share = float(np.clip(share, -1, 1))
    end = WIDE if share > 0 else NARROW
    return tuple(int(c) for c in NORMAL + (end - NORMAL) * abs(share) ** 1.3)


def _label(pen, at, text, font) -> None:
    box = pen.textbbox(at, text, font, anchor="mm")
    pen.rectangle([box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4], fill=(20, 20, 20))
    pen.text(at, text, (255, 255, 255), font, anchor="mm")


def _legend(width: int, normal: dict, limit: float, faults: bool) -> Image.Image:
    """What the colours mean, in letters that grow with the picture."""
    grow = max(1.0, width / 2400)
    image = Image.new("RGB", (width, round(110 * grow)), "white")
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24 * grow)

    def put(x, y, text, anchor):
        pen.text((x * grow, y * grow), text, (20, 20, 20), font, anchor=anchor)

    def box(x0, y0, x1, y1, colour, line):
        at = [x0 * grow, y0 * grow, x1 * grow, y1 * grow]
        pen.rectangle(at, outline=colour, width=round(line * grow))

    for x in range(round(360 * grow)):
        colour = _colour(x / (180 * grow) - 1)
        pen.line([40 * grow + x, 20 * grow, 40 * grow + x, 48 * grow], colour)
    box(40, 20, 400, 48, (120, 120, 120), 1)
    for x, text in ((40, f"-{limit:g} mm"), (220, "usual"), (400, f"+{limit:g} mm")):
        put(x, 70, text, "mm")
    usually = [f"{_KINDS[k]}: usually {w:.1f} mm" for k, w in normal.items() if w == w]
    put(490, 34, "   ".join(usually), "lm")
    if faults:
        box(490, 60, 534, 80, _FAULT, 5)
        put(550, 70, "brick out of line", "lm")
    return image
