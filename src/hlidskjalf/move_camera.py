## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math

## local
from hlidskjalf.scene_types import OrbitCamera

##
## === GLOBAL PARAMS
##

## dragging across the full height of the window turns the scene half way around
RADIANS_PER_HEIGHT: float = math.pi
ZOOM_PER_NOTCH: float = 0.9

##
## === CAMERA MOVES
##


def rotate_camera(
    camera: OrbitCamera,
    *,
    drag_right: float,
    drag_down: float,
) -> OrbitCamera:
    """
    Move the camera so that the near side of the scene follows the mouse; stop when looking straight up or down.

    Drags are fractions of the window height, so they feel the same in a window of any size.
    """
    elevation = camera.elevation + drag_down * RADIANS_PER_HEIGHT
    return dataclasses.replace(
        camera,
        azimuth=camera.azimuth - drag_right * RADIANS_PER_HEIGHT,
        elevation=min(max(elevation, -0.5 * math.pi), 0.5 * math.pi),
    )


def zoom_camera(
    camera: OrbitCamera,
    *,
    num_notches: float,
) -> OrbitCamera:
    """Move the camera closer for positive notches of the mouse wheel, and away for negative ones."""
    return dataclasses.replace(
        camera,
        distance=camera.distance * ZOOM_PER_NOTCH**num_notches,
    )


def coarsen_camera(
    camera: OrbitCamera,
    *,
    pixel_divisor: int,
) -> OrbitCamera:
    """Keep the view, but use fewer and larger pixels."""
    return dataclasses.replace(
        camera,
        num_pixels_x=max(camera.num_pixels_x // pixel_divisor, 1),
        num_pixels_z=max(camera.num_pixels_z // pixel_divisor, 1),
    )


## } MODULE
