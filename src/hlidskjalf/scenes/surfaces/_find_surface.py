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

## takes x, y, z and any further parameters, and returns the distance to the surface; compiled with `numba`
DistanceFn: TypeAlias = Callable[..., float]

##
## === GLOBAL PARAMS
##

MAX_SURFACE_STEPS: int = 300

##
## === SURFACE
##


@numba.njit(error_model="numpy")
def find_surface(
    ray_origin: Vector,
    ray_direction: Vector,
    enter_distance: float,
    exit_distance: float,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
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
        point = vector_operators.move_point(ray_origin, ray_direction, distance)
        gap = distance_fn(point[0], point[1], point[2], *distance_params)
        if gap < hit_tolerance * distance:
            return distance
        distance += gap
    return -1.0


@numba.njit(error_model="numpy")
def estimate_normal(
    point: Vector,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    offset: float,
) -> Vector:
    """Estimate which way the surface faces, from how the distance changes on either side of the point."""
    x, y, z = point
    slope_x = distance_fn(x + offset, y, z, *distance_params) - distance_fn(x - offset, y, z, *distance_params)
    slope_y = distance_fn(x, y + offset, z, *distance_params) - distance_fn(x, y - offset, z, *distance_params)
    slope_z = distance_fn(x, y, z + offset, *distance_params) - distance_fn(x, y, z - offset, *distance_params)
    slope_magn = numpy.sqrt(slope_x**2 + slope_y**2 + slope_z**2)
    if slope_magn == 0.0:
        return (0.0, 0.0, 1.0)
    return (slope_x / slope_magn, slope_y / slope_magn, slope_z / slope_magn)


## } MODULE
