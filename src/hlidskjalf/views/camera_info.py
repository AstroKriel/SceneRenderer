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
from hlidskjalf.views import draw_text_boxes
from hlidskjalf.views.draw_text_boxes import DEFAULT_TEXT_BOX_STYLE, TextBoxStyle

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
## === TEXT BOX
##


def draw_camera_box(
    orbital_camera: OrbitalCamera,
    *,
    text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
) -> NDArray[numpy.uint8]:
    """Draw the view as text in a small box, for the camera's pictures; shape (num_rows, num_cols, 4), with the opacity last."""
    return draw_text_boxes.draw_text_box(
        format_camera(orbital_camera),
        num_pixels_x=orbital_camera.num_pixels_x,
        num_pixels_z=orbital_camera.num_pixels_z,
        text_box_style=text_box_style,
    )


def add_camera_info(
    picture: FloatArray,
    *,
    orbital_camera: OrbitalCamera,
    text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
) -> FloatArray:
    """Return a copy of the picture with the view written in one corner; whatever does not fit is cut off."""
    text_box = draw_camera_box(orbital_camera, text_box_style=text_box_style)
    num_pixels_z, num_pixels_x, _ = picture.shape
    left_index, top_index = draw_text_boxes.compute_box_position(
        text_box,
        num_pixels_x=num_pixels_x,
        num_pixels_z=num_pixels_z,
        corner=text_box_style.corner,
    )
    labelled_picture = numpy.clip(picture, 0.0, 1.0)
    covered_part = labelled_picture[top_index:, left_index:][:text_box.shape[0], :text_box.shape[1]]
    visible_box = text_box[:covered_part.shape[0], :covered_part.shape[1]] / 255.0
    opacities = visible_box[:, :, 3:]
    covered_part[:] = opacities * visible_box[:, :, :3] + (1.0 - opacities) * covered_part
    return labelled_picture


## } MODULE
