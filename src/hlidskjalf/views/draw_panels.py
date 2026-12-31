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
## === PANEL
##


def draw_text_panel(
    values: dict[str, str],
    *,
    num_pixels_x: int,
    num_pixels_z: int,
) -> NDArray[numpy.uint8]:
    """Draw each name and its value on a line of a small panel, sized for pictures of the given size; shape (num_rows, num_cols, 4), with the opacity last."""
    name_width = max(len(_name) for _name in values)
    text = "\n".join(f"{_name:<{name_width}} = {_value}" for _name, _value in values.items())
    font_size = max(
        MIN_FONT_SIZE,
        min(
            num_pixels_x / FONT_SIZES_PER_WIDTH,
            num_pixels_z / FONT_SIZES_PER_HEIGHT,
        ),
    )
    ## matplotlib brings this font along, so the text looks the same on every computer
    font = ImageFont.truetype(
        font_manager.findfont("DejaVu Sans Mono"),
        size=font_size,
    )
    margin = 0.6 * font_size
    _, _, text_right, text_bottom = ImageDraw.Draw(
        Image.new(
            "RGBA",
            (1, 1),
        ),
    ).multiline_textbbox(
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


## } MODULE
