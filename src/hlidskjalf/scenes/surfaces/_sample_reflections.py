## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf import vector_operators
from hlidskjalf.vector_operators import Vector

##
## === RANDOM TILTS
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def draw_random_numbers(
    ray_seeds: NDArray[numpy.int64],
    num_reflections: int,
) -> NDArray[numpy.float64]:
    """Draw the two numbers between 0 and 1 that each reflection of each ray needs; they depend only on the seed of the ray, and the shape is (num_rays, num_reflections, 2)."""
    num_rays = ray_seeds.shape[0]
    random_numbers = numpy.empty((num_rays, num_reflections, 2))
    ## seeding takes long, and is wasted without reflections
    if num_reflections == 0:
        return random_numbers
    for ray_index in numba.prange(num_rays):
        numpy.random.seed(ray_seeds[ray_index])
        for reflection_index in range(num_reflections):
            random_numbers[ray_index, reflection_index, 0] = numpy.random.random()
            random_numbers[ray_index, reflection_index, 1] = numpy.random.random()
    return random_numbers


@numba.njit(error_model="numpy")
def _tilt_direction(
    direction: Vector,
    exponent: float,
    random_pair: tuple[float, float],
) -> Vector:
    """Turn a direction by a random angle, towards a random side; angles come up as often as `cos(angle)^exponent` says."""
    cos_angle = random_pair[0]**(1.0 / (exponent + 1.0))
    sin_angle = numpy.sqrt(1.0 - cos_angle**2)
    side_angle = 2.0 * numpy.pi * random_pair[1]
    side_a = sin_angle * numpy.cos(side_angle)
    side_b = sin_angle * numpy.sin(side_angle)
    x, y, z = direction
    ## two unit vectors at right angles to the direction, and to each other (Duff et al., 2017)
    z_sign = 1.0
    if z < 0.0:
        z_sign = -1.0
    shared_a = -1.0 / (z_sign + z)
    shared_b = x * y * shared_a
    return (
        cos_angle * x + side_a * (1.0 + z_sign * x * x * shared_a) + side_b * shared_b,
        cos_angle * y + side_a * z_sign * shared_b + side_b * (z_sign + y * y * shared_a),
        cos_angle * z - side_a * z_sign * x - side_b * y,
    )


##
## === REFLECTIONS
##


@numba.njit(error_model="numpy")
def sample_reflected_direction(
    ray_direction: Vector,
    normal: Vector,
    exponent: float,
    random_pair: tuple[float, float],
) -> Vector:
    """
    Reflect a ray off a surface that may be rough; an infinite `exponent` is a perfect mirror, which ignores `random_pair`.

    The spread is the shape of a Phong highlight, so averaging many samples blurs the reflection by as much as the highlight.
    """
    mirrored_direction = vector_operators.mirror_direction(ray_direction, normal)
    surface_is_mirror = numpy.isinf(exponent)
    if surface_is_mirror:
        return mirrored_direction
    else:
        reflected_direction = _tilt_direction(mirrored_direction, exponent, random_pair)
        cos_normal_angle = vector_operators.compute_dot_product(reflected_direction, normal)
        ## a wide tilt can point into the surface; flip it back out
        if cos_normal_angle < 0.0:
            reflected_direction = vector_operators.mirror_direction(reflected_direction, normal)
        return reflected_direction


## } MODULE
