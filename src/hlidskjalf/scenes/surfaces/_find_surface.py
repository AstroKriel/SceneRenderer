## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from typing import Any, TypeAlias

## third-party
import numba
import numpy

## local
from hlidskjalf import vector_operators
from hlidskjalf.vector_operators import Vector

##
## === TYPE ALIASES
##

## takes x, y, z and any further parameters, and returns the signed distance to the surface, negative inside; compiled with `numba`
SignedDistanceFn: TypeAlias = Callable[..., float]

##
## === GLOBAL PARAMS
##

MAX_SURFACE_STEPS: int = 300

##
## === BOUNDS
##


@numba.njit(error_model="numpy")
def compute_gap_to_ball(
    point: Vector,
    center: Vector,
    radius: float,
) -> float:
    """Compute the distance from a point to a ball, negative inside."""
    offset = vector_operators.add_scaled_vector(point, center, -1.0)
    return numpy.sqrt(
        vector_operators.compute_dot_product(
            offset,
            offset,
        ),
    ) - radius


@numba.njit(error_model="numpy")
def compute_ball_interval(
    ray_origin: Vector,
    ray_direction: Vector,
    center: Vector,
    radius: float,
) -> tuple[float, float]:
    """Compute where one ray enters and leaves a ball; the same as `compute_intersections.compute_ball_interval`, for use inside compiled loops."""
    offset = vector_operators.add_scaled_vector(ray_origin, center, -1.0)
    half_linear_term = vector_operators.compute_dot_product(ray_direction, offset)
    constant_term = vector_operators.compute_dot_product(offset, offset) - radius**2
    half_chord = numpy.sqrt(
        max(
            half_linear_term**2 - constant_term,
            0.0,
        ),
    )
    return max(-half_linear_term - half_chord, 0.0), max(-half_linear_term + half_chord, 0.0)


##
## === SURFACE
##


@numba.njit(error_model="numpy")
def find_surface(
    ray_origin: Vector,
    ray_direction: Vector,
    enter_distance: float,
    exit_distance: float,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    hit_tolerance: float,
) -> float:
    """
    Step along a ray until it reaches the surface; return the distance, or -1 for a miss.

    Each step is as long as the estimated distance, so it should not jump over the surface. A hit is judged relative to the distance travelled, which shows more detail as the camera gets closer.
    """
    distance = enter_distance
    for _ in range(MAX_SURFACE_STEPS):
        if distance >= exit_distance:
            break
        point = vector_operators.add_scaled_vector(ray_origin, ray_direction, distance)
        gap = signed_distance_fn(point[0], point[1], point[2], *signed_distance_params)
        max_hit_gap = hit_tolerance * distance
        if gap < max_hit_gap:
            return distance
        distance += gap
    return -1.0


@numba.njit(error_model="numpy")
def estimate_normal(
    point: Vector,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    offset: float,
) -> Vector:
    """Estimate which way the surface faces, from how the distance changes on either side of the point."""
    x, y, z = point
    slope_x = (
        signed_distance_fn(x + offset, y, z, *signed_distance_params) -
        signed_distance_fn(x - offset, y, z, *signed_distance_params)
    )
    slope_y = (
        signed_distance_fn(x, y + offset, z, *signed_distance_params) -
        signed_distance_fn(x, y - offset, z, *signed_distance_params)
    )
    slope_z = (
        signed_distance_fn(x, y, z + offset, *signed_distance_params) -
        signed_distance_fn(x, y, z - offset, *signed_distance_params)
    )
    slope_magn = numpy.sqrt(slope_x**2 + slope_y**2 + slope_z**2)
    if slope_magn == 0.0:
        return (0.0, 0.0, 1.0)
    else:
        return (slope_x / slope_magn, slope_y / slope_magn, slope_z / slope_magn)


## } MODULE
