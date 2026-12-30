## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from hlidskjalf.scene_types import (
    Ball,
    Box,
    FloatArray,
)

##
## === GLOBAL PARAMS
##

MIN_SLOPE: float = 1e-12

##
## === RAY AND BALL
##


def compute_ball_interval(
    *,
    ray_origin: FloatArray,
    ray_directions: FloatArray,
    ball: Ball,
) -> tuple[FloatArray, FloatArray]:
    """
    Compute the distances at which each ray enters and leaves the ball.

    A ray that misses returns the same value for both, so its path length is zero. A ray that starts inside the ball enters at distance zero, and a ball behind the origin counts as a miss.

    Parameters
    ---
    - `ray_origin`:
        Shape (3,); shared by every ray.

    - `ray_directions`:
        Shape (num_rays, 3); unit vectors.
    """
    offset_from_center = ray_origin - numpy.array(ball.center)
    ## |offset + s * direction|^2 = radius^2 is a quadratic in s: s^2 + 2 * half_linear_term * s + constant_term = 0
    half_linear_term = ray_directions @ offset_from_center
    constant_term = offset_from_center @ offset_from_center - ball.radius**2
    ## a negative discriminant means the ray misses; clamping it to zero gives an empty interval
    half_chords = numpy.sqrt(
        numpy.maximum(
            half_linear_term**2 - constant_term,
            0.0,
        ),
    )
    enter_distances = numpy.maximum(-half_linear_term - half_chords, 0.0)
    exit_distances = numpy.maximum(-half_linear_term + half_chords, 0.0)
    return enter_distances, exit_distances


##
## === RAY AND BOX
##


def compute_box_interval(
    *,
    ray_origin: FloatArray,
    ray_directions: FloatArray,
    box: Box,
) -> tuple[FloatArray, FloatArray]:
    """
    Compute the distances at which each ray enters and leaves the box.

    Misses, and rays that start inside, are treated as in `compute_ball_interval`.
    """
    num_rays = ray_directions.shape[0]
    enter_distances = numpy.zeros(num_rays)
    exit_distances = numpy.full(num_rays, numpy.inf)
    ## the ray is inside the box while it is between all three pairs of faces
    for axis_index in range(3):
        offsets_to_lower = box.lower_corner[axis_index] - ray_origin[axis_index]
        offsets_to_upper = box.upper_corner[axis_index] - ray_origin[axis_index]
        ## a ray along a pair of faces never crosses them; a tiny slope puts the crossings far away
        slopes = ray_directions[:, axis_index]
        safe_slopes = numpy.where(numpy.abs(slopes) < MIN_SLOPE, MIN_SLOPE, slopes)
        distances_to_lower = offsets_to_lower / safe_slopes
        distances_to_upper = offsets_to_upper / safe_slopes
        enter_distances = numpy.maximum(
            enter_distances,
            numpy.minimum(distances_to_lower, distances_to_upper),
        )
        exit_distances = numpy.minimum(
            exit_distances,
            numpy.maximum(distances_to_lower, distances_to_upper),
        )
    exit_distances = numpy.maximum(exit_distances, enter_distances)
    return enter_distances, exit_distances


## } MODULE
