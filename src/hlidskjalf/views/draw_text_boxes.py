## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

## third-party
import numpy

from matplotlib import colors as mpl_colors
from matplotlib import font_manager
from numpy.typing import NDArray
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)

## personal (remote)
from heimdall import validate_enums, validate_types

##
## === TYPE ALIASES
##

## any opaque colour that matplotlib knows: a name, a hex code, or red, green, and blue between 0 and 1
ColorType: TypeAlias = str | tuple[float, float, float]

##
## === DATA TYPES
##


class Corners(str, Enum):
    """Corners of a picture; named as in `saga`."""

    TopLeft = "upper left"
    TopRight = "upper right"
    BottomLeft = "lower left"
    BottomRight = "lower right"


@dataclass(frozen=True)
class TextBoxStyle:
    """
    Where text is written on a picture, and what it looks like; the settings are named as in `saga`.

    Fields
    ---
    - `corner`:
        A `Corners` member or its value. Several boxes in one corner are stacked.

    - `text_size_px`:
        Positive, in pixels of the window or of the saved picture; `None` lets the text grow and shrink with it.

    - `text_color`, `box_color`:
        A name, a hex code, or red, green, and blue between 0 and 1.

    - `box_alpha`:
        How opaque the box behind the text is: 0 leaves it out, and 1 hides what is behind it.
    """

    corner: str | Corners = Corners.TopLeft
    text_size_px: float | None = None
    text_color: ColorType = "black"
    box_color: ColorType = "white"
    box_alpha: float = 0.75

    def __post_init__(
        self,
    ) -> None:
        validate_enums.ensure_valid_member(
            member=self.corner,
            valid_enums=Corners,
            param_name="corner",
        )
        validate_types.ensure_finite_scalar(
            param=self.text_size_px,
            param_name="text_size_px",
            allow_none=True,
            require_positive=True,
            allow_zero=False,
        )
        for param_name, color in (("text_color", self.text_color), ("box_color", self.box_color)):
            _ensure_color_is_known(
                color=color,
                param_name=param_name,
            )
        validate_types.ensure_in_bounds(
            param=self.box_alpha,
            param_name="box_alpha",
            min_value=0.0,
            max_value=1.0,
        )


def _ensure_color_is_known(
    *,
    color: ColorType,
    param_name: str,
) -> None:
    color_is_known = mpl_colors.is_color_like(color)
    if not color_is_known:
        raise ValueError(
            f"`{param_name}` must be the name of a colour, a hex code, or red, green, and blue between 0 and 1; got {color!r}.",
        )


##
## === GLOBAL PARAMS
##

## black on a pale box can be read on any backdrop
DEFAULT_TEXT_BOX_STYLE: TextBoxStyle = TextBoxStyle()
## unless its size is set, the text shrinks with the picture, down to the smallest size that can be read
MIN_TEXT_SIZE_PX: float = 8.0
TEXT_SIZES_PER_WIDTH: float = 60.0
TEXT_SIZES_PER_HEIGHT: float = 45.0

##
## === TEXT BOX
##


def _convert_color(
    *,
    color: ColorType,
    alpha: float,
) -> tuple[int, int, int, int]:
    red, green, blue = (round(255.0 * _channel_value) for _channel_value in mpl_colors.to_rgb(color))
    return red, green, blue, round(255.0 * alpha)


def draw_text_box(
    values: dict[str, str],
    *,
    num_pixels_x: int,
    num_pixels_z: int,
    text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
) -> NDArray[numpy.uint8]:
    """Draw each name and its value on a line of a small box, for pictures of the given size; shape (num_rows, num_cols, 4), with the opacity last."""
    name_width = max(len(_name) for _name in values)
    text = "\n".join(f"{_name:<{name_width}} = {_value}" for _name, _value in values.items())
    if text_box_style.text_size_px is None:
        text_size_px = max(
            MIN_TEXT_SIZE_PX,
            min(num_pixels_x / TEXT_SIZES_PER_WIDTH, num_pixels_z / TEXT_SIZES_PER_HEIGHT),
        )
    else:
        text_size_px = text_box_style.text_size_px
    ## matplotlib brings this font along, so the text looks the same on every computer
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), size=text_size_px)
    margin = 0.6 * text_size_px
    _, _, text_right, text_bottom = ImageDraw.Draw(
        Image.new("RGBA", (1, 1)),
    ).multiline_textbbox((margin, margin), text, font=font)
    text_box = Image.new(
        mode="RGBA",
        size=(math.ceil(text_right + margin), math.ceil(text_bottom + margin)),
        color=_convert_color(
            color=text_box_style.box_color,
            alpha=text_box_style.box_alpha,
        ),
    )
    ImageDraw.Draw(text_box).multiline_text(
        (margin, margin),
        text,
        font=font,
        fill=_convert_color(
            color=text_box_style.text_color,
            alpha=1.0,
        ),
    )
    return numpy.asarray(text_box)


def compute_box_position(
    text_box: NDArray[numpy.uint8],
    *,
    num_pixels_x: int,
    num_pixels_z: int,
    corner: str | Corners,
    num_rows_taken: int = 0,
) -> tuple[int, int]:
    """
    Compute the column and the row of the picture where the top left corner of the box goes.

    `num_rows_taken` is the height of the boxes that are already in this corner. A box that is too large for the picture starts at its left or top edge, so that the start of the text can be read.
    """
    num_rows, num_cols, _ = text_box.shape
    resolved_corner = validate_enums.as_valid_member(
        member=corner,
        valid_enums=Corners,
        param_name="corner",
    )
    if resolved_corner in (Corners.TopLeft, Corners.BottomLeft):
        left_index = 0
    else:
        left_index = max(num_pixels_x - num_cols, 0)
    if resolved_corner in (Corners.TopLeft, Corners.TopRight):
        top_index = num_rows_taken
    else:
        top_index = max(num_pixels_z - num_rows - num_rows_taken, 0)
    return left_index, top_index


## } MODULE
