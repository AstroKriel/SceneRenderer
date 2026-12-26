## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from hlidskjalf.scene_types import Ball, FloatArray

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
    ## |offset + s * direction|^2 = radius^2 is a quadratic in s: s^2 + 2 * half_b * s + c = 0
    half_b = ray_directions @ offset_from_center
    c = offset_from_center @ offset_from_center - ball.radius**2
    ## a negative discriminant means the ray misses; clamping it to zero gives an empty interval
    half_chords = numpy.sqrt(
        numpy.maximum(
            half_b**2 - c,
            0.0,
        ),
    )
    enter_distances = numpy.maximum(-half_b - half_chords, 0.0)
    exit_distances = numpy.maximum(-half_b + half_chords, 0.0)
    return enter_distances, exit_distances


## } MODULE
