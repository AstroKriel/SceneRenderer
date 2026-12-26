## { MODULE

##
## === DEPENDENCIES
##

## local
from hlidskjalf.scene_types import ExtinctionFn, FloatArray

##
## === LIGHT ALONG A RAY
##


def compute_optical_depth(
    *,
    ray_origin: FloatArray,
    ray_directions: FloatArray,
    enter_distances: FloatArray,
    exit_distances: FloatArray,
    extinction_fn: ExtinctionFn,
    num_steps: int,
) -> FloatArray:
    """
    Compute the optical depth of each ray by marching with the midpoint rule.

    Parameters
    ---
    - `enter_distances`, `exit_distances`:
        Shape (num_rays,); each ray splits its own interval into `num_steps` equal steps.

    - `extinction_fn`:
        Takes positions of shape (num_rays, 3), and returns the extinction at each, of shape (num_rays,), in inverse length.
    """
    raise NotImplementedError("step 2: `compute_optical_depth` is yours to write.")


def compute_transmittance(
    optical_depth: FloatArray,
) -> FloatArray:
    """Compute the fraction of light that survives a given optical depth."""
    raise NotImplementedError("step 3: `compute_transmittance` is yours to write.")


## } MODULE
