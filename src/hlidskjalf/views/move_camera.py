## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import OrbitalCamera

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
    orbital_camera: OrbitalCamera,
    *,
    drag_right: float,
    drag_down: float,
) -> OrbitalCamera:
    """
    Move the camera so that the near side of the scene follows the mouse; stop when looking straight up or down.

    Drags are fractions of the window height, so they feel the same in a window of any size.
    """
    elevation = orbital_camera.elevation + drag_down * RADIANS_PER_HEIGHT
    return dataclasses.replace(
        orbital_camera,
        azimuth=orbital_camera.azimuth - drag_right * RADIANS_PER_HEIGHT,
        elevation=min(max(elevation, -0.5 * math.pi), 0.5 * math.pi),
    )


def pan_camera(
    orbital_camera: OrbitalCamera,
    *,
    drag_right: float,
    drag_down: float,
) -> OrbitalCamera:
    """
    Slide the camera and its target sideways, so that whatever is as far away as the target stays under the mouse.

    Drags are fractions of the window height, as in `rotate_camera`.
    """
    right, _, up = create_camera_rays.compute_camera_axes(orbital_camera)
    ## how much of the scene fits in the height of the window, at the distance of the target
    view_height = 2.0 * orbital_camera.distance * math.tan(0.5 * orbital_camera.field_of_view)
    shift = view_height * (drag_down * up - drag_right * right)
    return dataclasses.replace(
        orbital_camera,
        target=(
            orbital_camera.target[0] + float(shift[0]),
            orbital_camera.target[1] + float(shift[1]),
            orbital_camera.target[2] + float(shift[2]),
        ),
    )


def zoom_camera(
    orbital_camera: OrbitalCamera,
    *,
    num_notches: float,
) -> OrbitalCamera:
    """Move the camera closer for positive notches of the mouse wheel, and away for negative ones."""
    return dataclasses.replace(orbital_camera, distance=orbital_camera.distance * ZOOM_PER_NOTCH**num_notches)


def reshape_camera(
    orbital_camera: OrbitalCamera,
    *,
    window_size: tuple[int, int],
    num_pixels: int,
) -> OrbitalCamera:
    """
    Give the picture the shape of a window, `window_size` being its width and height, with about `num_pixels` pixels in total.

    The height of the view stays the same, so a wider window shows more of the scene at the sides.
    """
    window_width, window_height = window_size
    num_pixels_z = max(round(math.sqrt(num_pixels * window_height / window_width)), 1)
    return dataclasses.replace(
        orbital_camera,
        num_pixels_x=max(round(num_pixels_z * window_width / window_height), 1),
        num_pixels_z=num_pixels_z,
    )


def create_orbit_cameras(
    orbital_camera: OrbitalCamera,
    *,
    num_frames: int,
) -> list[OrbitalCamera]:
    """Spread cameras evenly over one full circle around the target, starting from the given one."""
    validate_types.ensure_finite_int(
        param=num_frames,
        param_name="num_frames",
        require_positive=True,
        allow_zero=False,
    )
    return [
        dataclasses.replace(
            orbital_camera,
            azimuth=orbital_camera.azimuth + 2.0 * math.pi * _frame_index / num_frames,
        ) for _frame_index in range(num_frames)
    ]


def coarsen_camera(
    orbital_camera: OrbitalCamera,
    *,
    pixel_divisor: int,
) -> OrbitalCamera:
    """Keep the view, but use fewer and larger pixels."""
    return dataclasses.replace(
        orbital_camera,
        num_pixels_x=max(orbital_camera.num_pixels_x // pixel_divisor, 1),
        num_pixels_z=max(orbital_camera.num_pixels_z // pixel_divisor, 1),
    )


## } MODULE
