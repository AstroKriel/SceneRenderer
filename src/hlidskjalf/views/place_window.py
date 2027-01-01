## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf.scene_types import OrbitalCamera

##
## === DATA TYPES
##


@dataclass(frozen=True)
class WindowPlacement:
    """
    How large the window is when it opens, and where; both are relative to the screen, so that they suit every computer.

    Fields
    ---
    - `screen_fraction`:
        Above 0 and at most 1. The window is as large as fits in this part of the screen's width and of its height, in the shape of the camera's pictures.

    - `center`:
        Where the middle of the window is, as parts of the screen's width and height from the top left corner, each between 0 and 1. The window is always moved fully onto the screen, so `(0.0, 0.0)` is the top left corner and `(1.0, 1.0)` the bottom right one.
    """

    screen_fraction: float = 0.5
    center: tuple[float, float] = (0.5, 0.5)

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_in_bounds(
            param=self.screen_fraction,
            param_name="screen_fraction",
            min_value=0.0,
            max_value=1.0,
            include_min=False,
        )
        validate_types.ensure_tuple_of_numbers(
            param=self.center,
            param_name="center",
            seq_length=2,
        )
        for axis_index, center_fraction in enumerate(self.center):
            validate_types.ensure_in_bounds(
                param=center_fraction,
                param_name=f"center[{axis_index}]",
                min_value=0.0,
                max_value=1.0,
            )


##
## === GLOBAL PARAMS
##

DEFAULT_WINDOW_PLACEMENT: WindowPlacement = WindowPlacement()

##
## === SIZE AND POSITION
##


def compute_window_size(
    window_placement: WindowPlacement,
    *,
    orbital_camera: OrbitalCamera,
    screen_size: tuple[int, int],
) -> tuple[int, int]:
    """Compute the width and height of the window, in pixels."""
    screen_width, screen_height = screen_size
    scale = window_placement.screen_fraction * min(
        screen_width / orbital_camera.num_pixels_x,
        screen_height / orbital_camera.num_pixels_z,
    )
    return (
        max(round(scale * orbital_camera.num_pixels_x), 1),
        max(round(scale * orbital_camera.num_pixels_z), 1),
    )


def compute_window_position(
    window_placement: WindowPlacement,
    *,
    window_size: tuple[int, int],
    screen_size: tuple[int, int],
) -> tuple[int, int]:
    """Compute how far the top left corner of the window is from that of the screen, to the right and down, in pixels."""
    left, top = (
        min(
            max(round(_center_fraction * _screen_length - 0.5 * _window_length), 0),
            _screen_length - _window_length,
        ) for _center_fraction, _screen_length, _window_length in
        zip(window_placement.center, screen_size, window_size, strict=True)
    )
    return left, top


## } MODULE
