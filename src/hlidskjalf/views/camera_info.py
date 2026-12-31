## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## third-party
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from hlidskjalf.views import draw_panels

##
## === TEXT
##


def _format_length(
    *,
    length: float,
    num_decimals: int,
) -> str:
    ## adding zero turns -0.0 into 0.0
    rounded_length = round(length, num_decimals) + 0.0
    if 0 <= num_decimals <= 6:
        return f"{rounded_length:.{num_decimals}f}"
    else:
        return f"{rounded_length:.10g}"


def format_camera(
    orbital_camera: OrbitalCamera,
) -> dict[str, str]:
    """
    Write the view as the arguments of `OrbitalCamera`, by name, so that it can be typed or pasted back in.

    Angles are in radians. Lengths are rounded to about a thousandth of the distance from the target, whatever their unit is.
    """
    num_decimals = 3 - math.floor(math.log10(orbital_camera.distance))
    target_x, target_y, target_z = (
        _format_length(
            length=_length,
            num_decimals=num_decimals,
        ) for _length in orbital_camera.target
    )
    return {
        "target": f"({target_x}, {target_y}, {target_z})",
        "distance": _format_length(
            length=orbital_camera.distance,
            num_decimals=num_decimals,
        ),
        "azimuth": f"{orbital_camera.azimuth:.3f}",
        "elevation": f"{orbital_camera.elevation:.3f}",
        "field_of_view": f"{orbital_camera.field_of_view:.3f}",
    }


def format_camera_lines(
    orbital_camera: OrbitalCamera,
) -> str:
    """Write the view as indented lines, ready to paste into a call of `OrbitalCamera`."""
    return "\n".join(f"    {_name}={_value}," for _name, _value in format_camera(orbital_camera).items())


##
## === PANEL
##


def draw_camera_panel(
    orbital_camera: OrbitalCamera,
) -> NDArray[numpy.uint8]:
    """Draw the view as text on a small panel, sized for the camera's pictures; shape (num_rows, num_cols, 4), with the opacity last."""
    return draw_panels.draw_text_panel(
        format_camera(orbital_camera),
        num_pixels_x=orbital_camera.num_pixels_x,
        num_pixels_z=orbital_camera.num_pixels_z,
    )


def add_camera_info(
    picture: FloatArray,
    *,
    orbital_camera: OrbitalCamera,
) -> FloatArray:
    """Return a copy of the picture with the view written in its top left corner; whatever does not fit is cut off."""
    panel = draw_camera_panel(orbital_camera)[:picture.shape[0], :picture.shape[1]] / 255.0
    num_rows, num_cols, _ = panel.shape
    opacities = panel[:, :, 3:]
    labelled_picture = numpy.clip(picture, 0.0, 1.0)
    corner = labelled_picture[:num_rows, :num_cols]
    labelled_picture[:num_rows, :num_cols] = opacities * panel[:, :, :3] + (1.0 - opacities) * corner
    return labelled_picture


## } MODULE
