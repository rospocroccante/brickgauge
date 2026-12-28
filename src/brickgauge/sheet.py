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
_CODE = 120.0  # side of the square code: a drone reads it 3 m away
_CODE_CENTRE = np.array([0.0, -22.0])  # from the middle of the crosses
_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)

_TEXT = """brickgauge reference sheet

1. Print at 100 %, not "fit to page".
2. Measure from the centre of one top cross to the centre of
    the other. It must be 150 mm. If not, pass what you read:
    --across 148.5
3. Hold the sheet flat and upright on the wall, near the
    middle of the photo.
4. Photograph the wall in the shade, straight on, from 1 to 1.5 m."""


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
    font = ImageFont.load_default(size=36)
    pen.multiline_text((450, 1990), _TEXT, 0, font, spacing=14)
    return np.asarray(page)


def save_page(path) -> None:
    Image.fromarray(draw_page()).save(path, resolution=PER_MM * 25.4, dpi=(PER_MM * 25.4,) * 2)


def find_crosses(light: np.ndarray) -> np.ndarray | None:
    """The four crosses in photo pixels, clockwise from the top left, or None."""
    grey = light.mean(axis=2)
    seen = np.sqrt(np.clip(grey / np.percentile(grey[::8, ::8], 99.5), 0, 1))
    seen = (seen * 255).astype(np.uint8)
    corners, ids, _ = cv2.aruco.ArucoDetector(_DICTIONARY).detectMarkers(seen)
    if ids is None or 0 not in ids:
        return None
    places = corners[list(ids.ravel()).index(0)][0]
    printed = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * _CODE / 2 + _CODE_CENTRE
    for _ in range(2):  # the code says roughly where the crosses are, and they say it well
        to_photo = cv2.getPerspectiveTransform(np.float32(printed), np.float32(places))
        around = cv2.perspectiveTransform(np.float32(CROSSES[:, None] + AROUND), to_photo)
        found = [middle_of_cross(seen, one) for one in around]
        if any(cross is None for cross in found):
            return None
        printed, places = CROSSES, np.array(found)
    return places


def _drawn_cross(eaten: int) -> np.ndarray:
    """The two black squares of a cross and the paper around them, a millimetre to a pixel.

    Paper that is too bright for the camera has `eaten` some millimetres of each side.
    """
    cross = np.full((40, 40), 255, np.uint8)
    for square in (slice(5 + eaten, 20 - eaten), slice(20 + eaten, 35 - eaten)):
        cross[square, square] = 0
    return cv2.GaussianBlur(cross, (0, 0), 1.5)


_CROSS = _drawn_cross(0), _drawn_cross(3)
AROUND = 40.0 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])  # a cross is looked for in here


def middle_of_cross(grey: np.ndarray, around: np.ndarray) -> np.ndarray | None:
    """Where the middle of a cross is, in pixels, given where the corners of `AROUND` should be.

    Bright paper that eats into both squares does not move it.
    """
    flat = (AROUND + 39.5).astype(np.float32)  # the middle of a pixel is a whole number
    way = cv2.getPerspectiveTransform(around.astype(np.float32), flat)
    seen = cv2.warpPerspective(grey, way, (80, 80), flags=cv2.INTER_LINEAR)
    for cross in _CROSS:
        match = cv2.matchTemplate(seen, cross, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(match)
        if best > 0.7:
            break
    if best < 0.7 or not (0 < x < match.shape[1] - 1 and 0 < y < match.shape[0] - 1):
        return None
    back = np.linalg.inv(way)
    whole = np.float32([[[x - 1, y - 1], [x + 40, y - 1], [x + 40, y + 40], [x - 1, y + 40]]])
    whole = cv2.perspectiveTransform(whole, back)
    if (whole < 0).any() or (whole > np.array(grey.shape[::-1]) - 1).any():
        return None  # the edge of the photo cuts a part off
    lines = match[y, x - 1 : x + 2], match[y - 1 : y + 2, x]
    top = [(a - c) / (2 * (a - 2 * b + c)) for a, b, c in lines]
    middle = np.float32([[[x + top[0] + 19.5, y + top[1] + 19.5]]])
    return cv2.perspectiveTransform(middle, back)[0, 0].astype(float)
