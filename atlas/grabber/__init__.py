"""Screen capture behind one interface, with a backend chosen from the environment.

    grabber = create_grabber()          # picks mss / portal / grim / ... (see choose_backend)
    shots = grabber.grab()              # one MonitorShot per monitor, physical pixels

Coordinates: `MonitorShot.geometry` is the monitor rectangle in *logical* (Qt) desktop coordinates,
`MonitorShot.image` has physical pixels, `scale` = physical / logical (devicePixelRatio).
"""

from __future__ import annotations

from .base import (
    CaptureError,
    MonitorShot,
    PermissionDenied,
    ScreenGrabber,
    image_to_logical,
    logical_to_image,
)
from .select import choose_backend, create_grabber, session_type

__all__ = [
    "CaptureError",
    "MonitorShot",
    "PermissionDenied",
    "ScreenGrabber",
    "choose_backend",
    "create_grabber",
    "image_to_logical",
    "logical_to_image",
    "session_type",
]
