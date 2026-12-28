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
from numpy.typing import NDArray

## local
from hlidskjalf import backdrop, vector_operators
from hlidskjalf.backdrop import BackdropParams
from hlidskjalf.scenes.surfaces import (
    _compute_film_colors,
    _find_surface,
    _sample_reflections,
    _shade_surface,
)
from hlidskjalf.scenes.surfaces._find_surface import DistanceFn
from hlidskjalf.scenes.surfaces._shade_surface import LightingParams, MaterialParams
from hlidskjalf.vector_operators import Vector

##
## === TYPE ALIASES
##

## these take x, y, z and any further parameters, as a `DistanceFn` does; compiled with `numba`
ColorFn: TypeAlias = Callable[..., Vector]
GlowFn: TypeAlias = Callable[..., float]

##
## === GLOBAL PARAMS
##

## how far around a point the surface can block ambient light, as a fraction of the radius of the bounding ball
MAX_OCCLUSION_FRACTION: float = 0.5

##
## === RAYS
##


@numba.njit(error_model="numpy")
def _compute_ray_color(
    ray_origin: Vector,
    ray_direction: Vector,
    enter_distance: float,
    exit_distance: float,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    color_fn: ColorFn,
    color_params: tuple[Any, ...],
    glow_fn: GlowFn,
    glow_params: tuple[Any, ...],
    bounding_radius: float,
    hit_tolerance: float,
    lighting_params: LightingParams,
    material_params: MaterialParams,
    backdrop_params: BackdropParams,
) -> Vector:
    """Follow one ray to the surface and through its reflections; one that hits nothing, or nothing more, sees the backdrop. Metals tint what they mirror."""
    ray_color = (0.0, 0.0, 0.0)
    ray_weight = (1.0, 1.0, 1.0)
    for bounce_index in range(lighting_params.max_reflections + 1):
        distance = _find_surface.find_surface(
            ray_origin,
            ray_direction,
            enter_distance,
            exit_distance,
            distance_fn,
            distance_params,
            hit_tolerance,
        )
        if distance < 0.0:
            ray_color = vector_operators.move_point(
                ray_color,
                vector_operators.multiply_vectors(
                    ray_weight,
                    backdrop.compute_backdrop_color(ray_direction, backdrop_params),
                ),
                1.0,
            )
            break
        offset = hit_tolerance * distance
        point = vector_operators.move_point(ray_origin, ray_direction, distance)
        normal = _find_surface.estimate_normal(point, distance_fn, distance_params, offset)
        mirrored_fraction = material_params.reflection
        if bounce_index == lighting_params.max_reflections:
            mirrored_fraction = 0.0
        surface_color = vector_operators.multiply_vectors(
            (material_params.color_red, material_params.color_green, material_params.color_blue),
            color_fn(point[0], point[1], point[2], *color_params),
        )
        mirror_color = vector_operators.blend_vectors(
            (1.0, 1.0, 1.0),
            surface_color,
            material_params.metalness,
        )
        if material_params.film_thickness > 0.0:
            cos_view_angle = min(abs(vector_operators.compute_dot(ray_direction, normal)), 1.0)
            film_color = _compute_film_colors.compute_film_color(
                cos_view_angle,
                material_params.film_thickness,
            )
            surface_color = vector_operators.multiply_vectors(surface_color, film_color)
            mirror_color = vector_operators.multiply_vectors(mirror_color, film_color)
        point_color = _shade_surface.shade_point(
            point,
            ray_direction,
            normal,
            distance_fn,
            distance_params,
            offset,
            MAX_OCCLUSION_FRACTION * bounding_radius,
            lighting_params,
            material_params,
            surface_color,
            mirror_color,
        )
        ## a glow needs no light source, so shadows leave it alone
        glow_color = (material_params.glow_red, material_params.glow_green, material_params.glow_blue)
        if max(glow_color) > 0.0:
            point_color = vector_operators.move_point(
                point_color,
                glow_color,
                glow_fn(point[0], point[1], point[2], *glow_params),
            )
        fog_transmittance = numpy.exp(-lighting_params.fog_density * distance)
        ray_color = vector_operators.move_point(
            ray_color,
            vector_operators.multiply_vectors(ray_weight, point_color),
            fog_transmittance * (1.0 - mirrored_fraction),
        )
        if mirrored_fraction == 0.0:
            break
        ray_weight = vector_operators.move_point(
            (0.0, 0.0, 0.0),
            vector_operators.multiply_vectors(ray_weight, mirror_color),
            fog_transmittance * mirrored_fraction,
        )
        ## start the mirrored ray just off the surface, so that it does not hit where it left
        ray_origin = vector_operators.move_point(point, normal, 2.0 * offset)
        ray_direction = _sample_reflections.sample_reflected_direction(
            ray_direction,
            normal,
            material_params.reflection_exponent,
        )
        enter_distance = 10.0 * offset
        ## the mirrored ray starts inside the bounding ball, so it has left the ball after one diameter
        exit_distance = 2.0 * bounding_radius
    return ray_color


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def compute_ray_colors(
    ray_origin: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    enter_distances: NDArray[numpy.float64],
    exit_distances: NDArray[numpy.float64],
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    color_fn: ColorFn,
    color_params: tuple[Any, ...],
    glow_fn: GlowFn,
    glow_params: tuple[Any, ...],
    bounding_radius: float,
    hit_tolerance: float,
    lighting_params: LightingParams,
    material_params: MaterialParams,
    backdrop_params: BackdropParams,
    ray_seeds: NDArray[numpy.int64],
) -> NDArray[numpy.float64]:
    """
    Compute the colour seen along each ray; rays run in parallel, and the shape is (num_rays, 3).

    Parameters
    ---
    - `color_fn`, `glow_fn`:
        How strongly each point shows the colour and the glow of the material; see `surface_scene.SurfaceScene`.

    - `ray_seeds`:
        One for each ray, so that the random tilts do not depend on which thread follows it.
    """
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    for ray_index in numba.prange(num_rays):
        numpy.random.seed(ray_seeds[ray_index])
        ray_color = _compute_ray_color(
            (ray_origin[0], ray_origin[1], ray_origin[2]),
            (ray_directions[ray_index, 0], ray_directions[ray_index, 1], ray_directions[ray_index, 2]),
            enter_distances[ray_index],
            exit_distances[ray_index],
            distance_fn,
            distance_params,
            color_fn,
            color_params,
            glow_fn,
            glow_params,
            bounding_radius,
            hit_tolerance,
            lighting_params,
            material_params,
            backdrop_params,
        )
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] = ray_color[channel_index]
    return ray_colors


## } MODULE
