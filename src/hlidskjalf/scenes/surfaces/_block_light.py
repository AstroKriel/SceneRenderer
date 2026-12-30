## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba

## local
from hlidskjalf import vector_operators
from hlidskjalf.scenes.surfaces import _find_surface
from hlidskjalf.scenes.surfaces._find_surface import SignedDistanceFn
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

MAX_SHADOW_STEPS: int = 64

##
## === DISTANCE FROM ANYWHERE
##


@numba.njit(error_model="numpy")
def compute_gap(
    point: Vector,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
) -> float:
    """Compute the distance to the part of a surface inside its bounding ball, from a point that may be outside the ball."""
    return max(
        signed_distance_fn(point[0], point[1], point[2], *signed_distance_params),
        _find_surface.compute_gap_to_ball(point, center, radius),
    )


##
## === LIGHT SOURCE
##


@numba.njit(error_model="numpy")
def _check_shadow_is_possible(
    point: Vector,
    light_direction: Vector,
    center: Vector,
    radius: float,
    sharpness: float,
) -> bool:
    """
    Check whether a surface could dim the light, from its bounding ball alone.

    At a distance t along the ray, light is dimmed by a gap below t / sharpness. The ball is no further than `furthest_distance` away, so this widens it by the largest gap that could matter.
    """
    if sharpness <= 1.0:
        return True
    else:
        furthest_distance = _find_surface.compute_gap_to_ball(point, center, 0.0) + radius
        wide_radius = radius + furthest_distance / (sharpness - 1.0)
        enter_distance, exit_distance = _find_surface.compute_ball_interval(
            point,
            light_direction,
            center,
            wide_radius,
        )
        return exit_distance > enter_distance


@numba.njit(error_model="numpy")
def _march_to_light(
    point: Vector,
    light_direction: Vector,
    light_distance: float,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
    sharpness: float,
    start_distance: float,
) -> float:
    enter_distance, _ = _find_surface.compute_ball_interval(point, light_direction, center, radius)
    visible_fraction = 1.0
    distance = start_distance
    for _ in range(MAX_SHADOW_STEPS):
        if distance >= light_distance:
            break
        shadow_point = vector_operators.add_scaled_vector(point, light_direction, distance)
        gap = compute_gap(shadow_point, signed_distance_fn, signed_distance_params, center, radius)
        visible_fraction = min(visible_fraction, sharpness * gap / distance)
        gap_is_closed = gap < 0.1 * start_distance
        if gap_is_closed:
            return 0.0
        ## outside the ball, `signed_distance_fn` may return too much, so stop where the ray enters
        if distance < enter_distance:
            distance = min(distance + gap, enter_distance)
        else:
            distance += gap
    return max(visible_fraction, 0.0)


@numba.njit(error_model="numpy")
def compute_visible_fraction(
    point: Vector,
    light_direction: Vector,
    light_distance: float,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
    sharpness: float,
    start_distance: float,
) -> float:
    """Compute the fraction of the light that one surface lets past; a ray that only just misses is partly in shadow."""
    shadow_is_possible = _check_shadow_is_possible(point, light_direction, center, radius, sharpness)
    if shadow_is_possible:
        return _march_to_light(
            point,
            light_direction,
            light_distance,
            signed_distance_fn,
            signed_distance_params,
            center,
            radius,
            sharpness,
            start_distance,
        )
    else:
        return 1.0


## } MODULE
