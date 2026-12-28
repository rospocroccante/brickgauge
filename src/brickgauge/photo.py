"""Reads a photo from a phone: its pixels, linear in light, and its focal length."""

import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # iPhones save HEIC

USUAL_FOCAL = 26.0  # main camera of most phones, as millimetres on 35 mm film
_LARGEST = 4500  # pixels; more only makes everything slower
_EXIF, _FOCAL_35MM = 0x8769, 41989
_SOFTWARE = 0x0131

_step = np.arange(256) / 255
LINEAR = np.where(_step <= 0.04045, _step / 12.92, ((_step + 0.055) / 1.055) ** 2.4)


def load(path) -> tuple[np.ndarray, float, bool]:
    """The photo as 8-bit RGB, its focal length in pixels, and whether the file states it."""
    with Image.open(path) as image:
        film = image.getexif().get_ifd(_EXIF).get(_FOCAL_35MM)
        picture = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    shrink = _LARGEST / max(picture.shape)
    if shrink < 1:
        picture = cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    diagonal = np.hypot(*picture.shape[:2])
    film_diagonal = np.hypot(36, 24)
    return picture, float((film or USUAL_FOCAL) * diagonal / film_diagonal), bool(film)


def to_linear(picture: np.ndarray) -> np.ndarray:
    return LINEAR.astype(np.float32)[picture]


def encode(light: np.ndarray) -> np.ndarray:
    """Linear light as a file holds it, both from 0 to 1."""
    light = np.clip(light, 0, 1)
    return np.where(light < 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)


def save_result(picture: Image.Image, path) -> None:
    """Writes a picture that says in its file that it is no photo."""
    exif = Image.Exif()
    exif[_SOFTWARE] = "brickgauge"
    picture.save(path, quality=92, exif=exif)


def is_result(path) -> bool:
    with Image.open(path) as image:
        return image.getexif().get(_SOFTWARE) == "brickgauge"
