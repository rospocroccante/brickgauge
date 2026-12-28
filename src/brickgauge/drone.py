"""What the parts of the flight program tell each other.

The iPhone app in `phone/` sits between this program and the drone. It sends states, video frames,
answers and photos, and takes velocities and orders.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from brickgauge.camera import Camera


@dataclass(frozen=True)
class State:
    """What the iPhone says of the drone, ten times a second."""

    time: float  # seconds on the iPhone's clock, the clock of everything below
    connected: bool = False
    armed: bool = False  # the person with the remote controller has handed over
    control: bool = False  # the drone follows velocities
    motors: bool = False
    flying: bool = False
    landing: bool = False  # the app lands the drone, whoever asked for it
    height: float = 0.0  # metres above the place of take-off
    heading: float = 0.0  # degrees clockwise from north
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # north, east and up, metres a second
    gimbal: float = 0.0  # degrees; negative looks down
    battery: int = 0  # per cent; 0 is also "unknown"
    low_battery: bool = False
    satellites: int = 0
    gps: int = 0  # 0 to 5
    vision: bool = False  # the sensors below see the ground
    photos_left: int = -1  # -1 is "unknown"
    camera_busy: bool = False
    mode: str = ""
    rehearsal: bool = False  # the simulator inside the drone is running
    place: tuple[float, float, float] | None = None  # only in a rehearsal: north, east, up
    let_go: str | None = None  # why the app last gave the drone back to the person
    notice: str | None = None


@dataclass(frozen=True)
class Fix:
    """Where the drone's camera was when a video frame was taken."""

    time: float
    camera: Camera  # x to the right and y down from the centre of the printed sheet, millimetres
    sheet: bool  # the printed sheet was seen in this frame
    sure: float  # 0 to 1


@dataclass(frozen=True)
class Velocity:
    """What the drone is asked to do, in its own frame: metres and degrees a second."""

    forward: float = 0.0
    right: float = 0.0
    up: float = 0.0
    turn: float = 0.0  # clockwise seen from above


@dataclass(frozen=True)
class Shot:
    """A photo that was taken."""

    time: float
    camera: Camera  # about where from
    name: str | None = None  # what the camera called it, if it said so; it can be wrong


@dataclass(frozen=True)
class Order:
    """prepare, takeoff, land, photo, fetch (names), rehearse (on) or release."""

    do: str
    more: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Answer:
    order: Order
    ok: bool
    why: str | None = None
    more: dict = field(default_factory=dict)  # a photo's "name", for example


def looks(camera: Camera) -> tuple[float, float]:
    """Degrees by which a camera points to the right of square to the wall, and below it."""
    x, y, z = cv2.Rodrigues(np.array(camera.turn, float))[0][2]
    return float(np.degrees(np.arctan2(x, z))), float(np.degrees(np.arctan2(y, z)))
