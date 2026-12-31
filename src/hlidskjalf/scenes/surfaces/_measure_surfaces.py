## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf import vector_operators
from hlidskjalf.scenes.surfaces import (
    _block_light,
    _find_surface,
    _shade_surface,
)
from hlidskjalf.scenes.surfaces._find_surface import SignedDistanceFn
from hlidskjalf.scenes.surfaces.surface_types import ColorFn, GlowFn
from hlidskjalf.vector_operators import Vector

##
## === HITS
## each loop in this file runs over many rays in parallel, for one surface at a time.
## numba compiles it once for each signed distance function, whatever else is in the scene.
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def find_nearer_hits(
    ray_indices: NDArray[numpy.int64],
    ray_origins: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    start_distances: NDArray[numpy.float64],
    surface_index: int,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
    hit_tolerance: float,
    hit_distances: NDArray[numpy.float64],
    hit_surfaces: NDArray[numpy.int64],
) -> None:
    """
    Find where rays hit a surface, and update `hit_distances` and `hit_surfaces` in place where it is nearer than what they already hold.

    Parameters
    ---
    - `ray_indices`:
        The rays to follow; the other arrays hold every ray.

    - `start_distances`:
        How far along each ray to start looking.
    """
    for list_index in numba.prange(ray_indices.shape[0]):
        ray_index = ray_indices[list_index]
        ray_origin = (ray_origins[ray_index, 0], ray_origins[ray_index, 1], ray_origins[ray_index, 2])
        ray_direction = (
            ray_directions[ray_index, 0],
            ray_directions[ray_index, 1],
            ray_directions[ray_index, 2],
        )
        enter_distance, exit_distance = _find_surface.compute_ball_interval(
            ray_origin,
            ray_direction,
            center,
            radius,
        )
        distance = _find_surface.find_surface(
            ray_origin,
            ray_direction,
            max(enter_distance, float(start_distances[ray_index])),
            min(exit_distance, float(hit_distances[ray_index])),
            signed_distance_fn,
            signed_distance_params,
            hit_tolerance,
        )
        if distance >= 0.0:
            hit_distances[ray_index] = distance
            hit_surfaces[ray_index] = surface_index


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def describe_points(
    points: NDArray[numpy.float64],
    offsets: NDArray[numpy.float64],
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    color_fn: ColorFn,
    color_params: tuple[Any, ...],
    glow_fn: GlowFn,
    glow_params: tuple[Any, ...],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.float64]]:
    """Compute which way a surface faces at points on it, and the strength of its colour and glow there; shapes (num_points, 3), (num_points, 3) and (num_points,)."""
    num_points = points.shape[0]
    normals = numpy.empty((num_points, 3))
    color_strengths = numpy.empty((num_points, 3))
    glow_strengths = numpy.empty(num_points)
    for point_index in numba.prange(num_points):
        x, y, z = points[point_index, 0], points[point_index, 1], points[point_index, 2]
        normal = _find_surface.estimate_normal(
            (x, y, z),
            signed_distance_fn,
            signed_distance_params,
            offsets[point_index],
        )
        color_strength = color_fn(x, y, z, *color_params)
        for axis_index in range(3):
            normals[point_index, axis_index] = normal[axis_index]
            color_strengths[point_index, axis_index] = color_strength[axis_index]
        glow_strengths[point_index] = glow_fn(x, y, z, *glow_params)
    return normals, color_strengths, glow_strengths


##
## === LIGHT THAT A SURFACE BLOCKS
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def cast_shadow(
    points: NDArray[numpy.float64],
    normals: NDArray[numpy.float64],
    offsets: NDArray[numpy.float64],
    light_position: Vector,
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
    sharpness: float,
    visible_fractions: NDArray[numpy.float64],
) -> None:
    """Lower `visible_fractions` in place, where a surface blocks more of the light source than what they already hold."""
    for point_index in numba.prange(points.shape[0]):
        point = (points[point_index, 0], points[point_index, 1], points[point_index, 2])
        normal = (normals[point_index, 0], normals[point_index, 1], normals[point_index, 2])
        light_direction, light_distance = _shade_surface.compute_light_direction(point, light_position)
        ## a point that faces away from the light, or is already in shadow, cannot get darker
        cos_light_angle = vector_operators.compute_dot_product(normal, light_direction)
        point_is_lit = visible_fractions[point_index] > 0.0
        if cos_light_angle > 0.0 and point_is_lit:
            visible_fraction = _block_light.compute_visible_fraction(
                point,
                light_direction,
                light_distance,
                signed_distance_fn,
                signed_distance_params,
                center,
                radius,
                sharpness,
                10.0 * offsets[point_index],
            )
            visible_fractions[point_index] = min(visible_fractions[point_index], visible_fraction)


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def narrow_gaps(
    points: NDArray[numpy.float64],
    normals: NDArray[numpy.float64],
    heights: NDArray[numpy.float64],
    signed_distance_fn: SignedDistanceFn,
    signed_distance_params: tuple[Any, ...],
    center: Vector,
    radius: float,
    gaps: NDArray[numpy.float64],
) -> None:
    """
    Lower `gaps` in place, where a surface is closer than what they already hold; shape (num_points, num_heights).

    They are measured from places straight above each point, at each of the `heights`.
    """
    for point_index in numba.prange(points.shape[0]):
        point = (points[point_index, 0], points[point_index, 1], points[point_index, 2])
        normal = (normals[point_index, 0], normals[point_index, 1], normals[point_index, 2])
        for height_index in range(heights.shape[0]):
            raised_point = vector_operators.add_scaled_vector(point, normal, heights[height_index])
            gap = _block_light.compute_gap(
                raised_point,
                signed_distance_fn,
                signed_distance_params,
                center,
                radius,
            )
            gaps[point_index, height_index] = min(gaps[point_index, height_index], gap)


## } MODULE
