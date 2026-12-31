## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import compute_intersections, validate_colors
from hlidskjalf.scene_types import Box, FloatArray

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Wireframe:
    """
    Solid lines along the twelve edges of a box; each is a thin square bar, so it looks thinner further away.

    Fields
    ---
    - `line_width`:
        Positive, in the same length unit as the box.

    - `color`:
        Red, green, and blue between 0 and 1.
    """

    line_width: float
    color: tuple[float, float, float]

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.line_width,
            param_name="line_width",
            require_positive=True,
            allow_zero=False,
        )
        validate_colors.ensure_color(
            color=self.color,
            param_name="color",
        )


##
## === EDGES
##


def compute_edge_bounds(
    box: Box,
    *,
    line_width: float,
) -> tuple[FloatArray, FloatArray]:
    """
    Compute the lower and upper corners of a bar around each edge of the box; both have shape (12, 3).

    The bars stick out of the box by half of `line_width`, and overlap at its corners.
    """
    box_corners = numpy.array([box.lower_corner, box.upper_corner])
    lower_corners: list[FloatArray] = []
    upper_corners: list[FloatArray] = []
    for along_axis in range(3):
        for first_side in range(2):
            for second_side in range(2):
                ## an edge spans the box along one axis, and sits on one side of it along the other two
                lower_sides = numpy.insert([first_side, second_side], along_axis, 0)
                upper_sides = numpy.insert([first_side, second_side], along_axis, 1)
                lower_corners.append(box_corners[lower_sides, range(3)] - 0.5 * line_width)
                upper_corners.append(box_corners[upper_sides, range(3)] + 0.5 * line_width)
    return numpy.array(lower_corners), numpy.array(upper_corners)


##
## === COMPILED LOOPS
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _find_first_hits(
    ray_origin: NDArray[Any],
    ray_directions: NDArray[Any],
    lower_corners: NDArray[Any],
    upper_corners: NDArray[Any],
) -> NDArray[Any]:
    num_rays = ray_directions.shape[0]
    hit_distances = numpy.full(num_rays, numpy.inf)
    for ray_index in numba.prange(num_rays):
        for bar_index in range(lower_corners.shape[0]):
            enter_distance = 0.0
            exit_distance = numpy.inf
            for axis_index in range(3):
                ## as in `compute_box_interval`: a tiny slope puts the crossings of a parallel ray far away
                slope = ray_directions[ray_index, axis_index]
                ray_is_parallel = abs(slope) < compute_intersections.MIN_SLOPE
                if ray_is_parallel:
                    slope = compute_intersections.MIN_SLOPE
                distance_to_lower = (lower_corners[bar_index, axis_index] - ray_origin[axis_index]) / slope
                distance_to_upper = (upper_corners[bar_index, axis_index] - ray_origin[axis_index]) / slope
                enter_distance = max(enter_distance, min(distance_to_lower, distance_to_upper))
                exit_distance = min(exit_distance, max(distance_to_lower, distance_to_upper))
            if exit_distance > enter_distance:
                hit_distances[ray_index] = min(hit_distances[ray_index], enter_distance)
    return hit_distances


##
## === RAYS AND EDGES
##


def compute_wireframe_distances(
    *,
    ray_origin: FloatArray,
    ray_directions: FloatArray,
    box: Box,
    line_width: float,
) -> FloatArray:
    """Compute the distance at which each ray first meets an edge of the box; infinite for a ray that meets none."""
    lower_corners, upper_corners = compute_edge_bounds(
        box,
        line_width=line_width,
    )
    return _find_first_hits(
        ray_origin=ray_origin,
        ray_directions=ray_directions,
        lower_corners=lower_corners,
        upper_corners=upper_corners,
    )


## } MODULE
