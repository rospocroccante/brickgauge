"""The printed A4 sheet that gives the photo its scale.

A square code says which way up the sheet is. Four crosses, where two black squares meet corner
to corner, are what is measured: blur and glare move the edges of black shapes, but by symmetry
they leave the meeting point where it is.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE = (210.0, 297.0)  # millimetres
ACROSS, DOWN = 150.0, 230.0  # distance between the crosses
CENTRE = (105.0, 150.0)  # middle of the four crosses on the page
CROSSES = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [ACROSS / 2, DOWN / 2]
PER_MM = 10  # dots per millimetre, 254 dpi

_ARM = 15.0  # side of the black squares that make a cross
_CODE = 96.0  # side of the square code
_CODE_CENTRE = np.array([0.0, -40.0])  # from the middle of the crosses
_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)

_TEXT = """brickgauge reference sheet

1. Print at 100 %, not "fit to page".
2. Measure from the centre of one top cross to
    the centre of the other. It must be 150 mm.
    If not, pass what you read: --across 148.5
3. Hold the sheet flat on the wall, near the
    middle of the photo.
4. Photograph the wall in the shade, straight on,
    from 1 to 1.5 m."""


def draw_page() -> np.ndarray:
    """The page as a grey picture, PER_MM dots per millimetre."""
    page = Image.new("L", tuple(int(side * PER_MM) for side in PAGE), 255)
    pen = ImageDraw.Draw(page)
    for cross in CROSSES + CENTRE:
        for way in (-1, 1):
            box = np.sort([cross, cross + way * _ARM], axis=0) * PER_MM
            pen.rectangle([*box[0], *(box[1] - 1)], fill=0)
    code = cv2.aruco.generateImageMarker(_DICTIONARY, 0, int(_CODE * PER_MM))
    corner = (_CODE_CENTRE + CENTRE - _CODE / 2) * PER_MM
    page.paste(Image.fromarray(code), tuple(int(c) for c in corner))
    font = ImageFont.load_default(size=40)
    pen.multiline_text((560, 1690), _TEXT, 0, font, spacing=18)
    return np.asarray(page)


def save_page(path) -> None:
    Image.fromarray(draw_page()).save(path, resolution=PER_MM * 25.4)


def find_crosses(light: np.ndarray) -> np.ndarray | None:
    """The four crosses in photo pixels, clockwise from the top left, or None."""
    grey = light.mean(axis=2)
    seen = np.sqrt(np.clip(grey / np.percentile(grey[::8, ::8], 99.5), 0, 1))
    seen = (seen * 255).astype(np.uint8)
    corners, ids, _ = cv2.aruco.ArucoDetector(_DICTIONARY).detectMarkers(seen)
    if ids is None or 0 not in ids:
        return None
    corners = corners[list(ids.ravel()).index(0)][0]
    printed = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * _CODE / 2 + _CODE_CENTRE
    to_photo = cv2.getPerspectiveTransform(printed.astype(np.float32), corners)
    points = cv2.perspectiveTransform(CROSSES[None].astype(np.float32), to_photo)[0]
    per_mm = np.linalg.norm(corners[1] - corners[0]) / _CODE
    edge = np.array(light.shape[1::-1]) - 1
    if (points < 12 * per_mm).any() or (points > edge - 12 * per_mm).any():
        return None
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.002)
    for reach in (9.0, 5.0):
        window = max(int(reach * per_mm), 4)
        points = cv2.cornerSubPix(seen, points, (window, window), (-1, -1), stop)
    return points.astype(float)
