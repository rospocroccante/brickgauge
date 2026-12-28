"""Photographs a whole drawn wall from several places, the way the drone does."""

from dataclasses import dataclass, replace

import numpy as np

from brickgauge.sheet import CENTRE, PER_MM, draw_page
from sim import photo, wall

# DJI Mini 2: 24 mm equivalent, 4000 x 3000 pixels. Blur, grain and sharpening match 52 photos that
# a real one took at ISO 100.
MINI2 = photo.Shot(size=(4000, 3000), focal=2773.5, blur=0.8, noise=0.015, sharpen=2.0, quality=96)


@dataclass(frozen=True)
class Place:
    """Where the camera is: millimetres on the wall and in front of it, and degrees."""

    x: float
    y: float
    distance: float = 2000.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


def aim(shot: photo.Shot, place: Place) -> tuple[photo.Shot, tuple[float, float]]:
    """The same camera put in that place, and the point of the wall it looks at."""
    shot = replace(shot, yaw=place.yaw, pitch=place.pitch, roll=place.roll)
    ahead = photo.stand(shot, 0, 0)[0][2]
    away = place.distance / ahead[2]
    shot = replace(shot, width=away * shot.size[0] / shot.focal)
    return shot, (place.x + ahead[0] * away, place.y + ahead[1] * away)


def finite_wall(spec: wall.Spec, look: photo.Look, ends, sheet, bulge: float, rng):
    """A painted wall with ends, not quite flat. y = 0 is the height of the sheet."""
    left, right, top, bottom = ends
    drawn = wall.draw_up(spec, left - 60, right + 60, top - 60, bottom + 60, rng)
    drawn.ends, drawn.waves = ends, wall.bulge(bulge, rng)
    return photo.paint(drawn, look, photo.Placed(*sheet, draw_page(), PER_MM, CENTRE), rng)


def grid(ends, distance: float, shot: photo.Shot = MINI2, share: float = 0.45) -> list[Place]:
    """Places in rows from the bottom up, each a share of the view away from the last."""
    left, right, top, bottom = ends
    wide = distance * shot.size[0] / shot.focal
    high = distance * shot.size[1] / shot.focal

    def spread(low, up, view):
        span = max(up - low - 0.8 * view, 0)
        number = int(np.ceil(span / (share * view))) + 1
        return np.linspace((low + up - span) / 2, (low + up + span) / 2, number)

    rows = spread(top, bottom, high)[::-1]
    return [
        Place(float(x), float(y), distance)
        for i, y in enumerate(rows)
        for x in spread(left, right, wide)[:: -1 if i % 2 else 1]
    ]


def shaken(place: Place, rng, gimbal: float = 0.4) -> Place:
    """Where a hovering drone really is when it is asked to be at a place."""
    return Place(
        place.x + rng.normal(0, 60),
        place.y + rng.normal(0, 50),
        place.distance + rng.normal(0, 60),
        rng.normal(0, 1.2),
        rng.normal(0, gimbal),
        rng.normal(0, gimbal),
    )
