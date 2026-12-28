## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## third-party
import numpy
from matplotlib import font_manager
from numpy.typing import NDArray
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)

## local
from hlidskjalf.scene_types import FloatArray, OrbitCamera

##
## === GLOBAL PARAMS
##

## black on a pale panel can be read on any backdrop
TEXT_COLOR: tuple[int, int, int, int] = (0, 0, 0, 255)
PANEL_COLOR: tuple[int, int, int, int] = (255, 255, 255, 190)
## the text shrinks with the picture, down to the smallest size that can be read
MIN_FONT_SIZE: float = 8.0
FONT_SIZES_PER_WIDTH: float = 60.0
FONT_SIZES_PER_HEIGHT: float = 45.0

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
    camera: OrbitCamera,
) -> dict[str, str]:
    """
    Write the view as the arguments of `OrbitCamera`, by name, so that it can be typed or pasted back in.

    Angles are in radians. Lengths are rounded to about a thousandth of the distance from the target, whatever their unit is.
    """
    num_decimals = 3 - math.floor(math.log10(camera.distance))
    target_x, target_y, target_z = (
        _format_length(
            length=_length,
            num_decimals=num_decimals,
        ) for _length in camera.target
    )
    return {
        "target": f"({target_x}, {target_y}, {target_z})",
        "distance": _format_length(
            length=camera.distance,
            num_decimals=num_decimals,
        ),
        "azimuth": f"{camera.azimuth:.3f}",
        "elevation": f"{camera.elevation:.3f}",
        "field_of_view": f"{camera.field_of_view:.3f}",
    }


def format_camera_lines(
    camera: OrbitCamera,
) -> str:
    """Write the view as indented lines, ready to paste into a call of `OrbitCamera`."""
    return "\n".join(f"    {_name}={_value}," for _name, _value in format_camera(camera).items())


##
## === PANEL
##


def draw_camera_panel(
    camera: OrbitCamera,
) -> NDArray[numpy.uint8]:
    """Draw the view as text on a small panel, sized for the camera's pictures; shape (num_rows, num_cols, 4), with the opacity last."""
    values = format_camera(camera)
    name_width = max(len(_name) for _name in values)
    text = "\n".join(f"{_name:<{name_width}} = {_value}" for _name, _value in values.items())
    font_size = max(
        MIN_FONT_SIZE,
        min(
            camera.num_pixels_x / FONT_SIZES_PER_WIDTH,
            camera.num_pixels_z / FONT_SIZES_PER_HEIGHT,
        ),
    )
    ## matplotlib brings this font along, so the text looks the same on every computer
    font = ImageFont.truetype(
        font_manager.findfont("DejaVu Sans Mono"),
        size=font_size,
    )
    margin = 0.6 * font_size
    _, _, text_right, text_bottom = ImageDraw.Draw(Image.new("RGBA", (1, 1))).multiline_textbbox(
        (margin, margin),
        text,
        font=font,
    )
    panel = Image.new(
        mode="RGBA",
        size=(math.ceil(text_right + margin), math.ceil(text_bottom + margin)),
        color=PANEL_COLOR,
    )
    ImageDraw.Draw(panel).multiline_text(
        (margin, margin),
        text,
        font=font,
        fill=TEXT_COLOR,
    )
    return numpy.asarray(panel)


def add_camera_info(
    picture: FloatArray,
    *,
    camera: OrbitCamera,
) -> FloatArray:
    """Return a copy of the picture with the view written in its top left corner; whatever does not fit is cut off."""
    panel = draw_camera_panel(camera)[:picture.shape[0], :picture.shape[1]] / 255.0
    num_rows, num_cols, _ = panel.shape
    opacities = panel[:, :, 3:]
    labelled_picture = numpy.clip(picture, 0.0, 1.0)
    corner = labelled_picture[:num_rows, :num_cols]
    labelled_picture[:num_rows, :num_cols] = opacities * panel[:, :, :3] + (1.0 - opacities) * corner
    return labelled_picture


## } MODULE
