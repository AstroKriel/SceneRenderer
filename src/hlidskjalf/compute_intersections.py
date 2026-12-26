## { MODULE

##
## === DEPENDENCIES
##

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
    raise NotImplementedError("step 1: `compute_ball_interval` is yours to write.")


## } MODULE
