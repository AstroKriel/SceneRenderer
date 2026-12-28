## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal (remote)
from heimdall import validate_types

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
    validate_types.ensure_finite_int(
        param=num_steps,
        param_name="num_steps",
        require_positive=True,
        allow_zero=False,
    )
    step_sizes = (exit_distances - enter_distances) / num_steps
    optical_depth = numpy.zeros_like(step_sizes)
    for step_index in range(num_steps):
        distances = enter_distances + (step_index + 0.5) * step_sizes
        positions = ray_origin + distances[:, numpy.newaxis] * ray_directions
        optical_depth += extinction_fn(positions) * step_sizes
    return optical_depth


def compute_transmittance(
    optical_depth: FloatArray,
) -> FloatArray:
    """Compute the fraction of light that survives a given optical depth."""
    return numpy.exp(-optical_depth)


## } MODULE
