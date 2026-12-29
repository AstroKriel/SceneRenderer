## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence

## third-party
import numba
import numpy
from numpy.typing import NDArray

## local
from hlidskjalf import vector_operators
from hlidskjalf.backdrop import Backdrop
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.surfaces import (
    _compute_film_colors,
    _measure_surfaces,
    _sample_reflections,
    _shade_surface,
)
from hlidskjalf.scenes.surfaces._shade_surface import LightingParams, MaterialParams
from hlidskjalf.scenes.surfaces.light_types import (
    Lighting,
    LightSource,
    LightTransmittanceFn,
)
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_types import Surface, TracedRays

##
## === GLOBAL PARAMS
##

NUM_OCCLUSION_SAMPLES: int = 5
## how far around a point surfaces can block ambient light, as a fraction of the radius of its own bounding ball,
## unless `Lighting.occlusion_distance` says otherwise
MAX_OCCLUSION_FRACTION: float = 0.5

##
## === LIGHT THAT ARRIVES
##


def _compute_openness(
    *,
    surfaces: Sequence[Surface],
    points: FloatArray,
    normals: FloatArray,
    max_occlusion_distance: float,
) -> FloatArray:
    """Compute how open the surroundings of each point are, from 0 in a crevice to 1 on open ground."""
    heights = numpy.arange(1, NUM_OCCLUSION_SAMPLES + 1) * max_occlusion_distance / NUM_OCCLUSION_SAMPLES
    ## on open ground, the nearest surface is the one below
    gaps = numpy.tile(heights, (points.shape[0], 1))
    for surface in surfaces:
        _measure_surfaces.narrow_gaps(
            points=points,
            normals=normals,
            heights=heights,
            signed_distance_fn=surface.signed_distance_fn,
            signed_distance_params=surface.signed_distance_params,
            center=surface.bounds.center,
            radius=surface.bounds.radius,
            gaps=gaps,
        )
    total_occlusion = numpy.sum((heights - gaps) / heights, axis=1)
    ## gaps inside a surface are negative, which could block more than all of the light
    return numpy.maximum(1.0 - total_occlusion / NUM_OCCLUSION_SAMPLES, 0.0)


def _get_occlusion_distance(
    *,
    surface: Surface,
    lighting: Lighting,
) -> float:
    if lighting.occlusion_distance is None:
        return MAX_OCCLUSION_FRACTION * surface.bounds.radius
    else:
        return lighting.occlusion_distance


def _compute_visible_fractions(
    *,
    surfaces: Sequence[Surface],
    points: FloatArray,
    normals: FloatArray,
    offsets: FloatArray,
    light_sources: Sequence[LightSource],
    shadow_sharpness: float,
    light_transmittance_fn: LightTransmittanceFn | None,
) -> FloatArray:
    """Compute the fraction of each light source that is not blocked, for each point that faces it; shape (num_light_sources, num_points)."""
    visible_fractions = numpy.ones((len(light_sources), points.shape[0]))
    for light_index, light_source in enumerate(light_sources):
        for surface in surfaces:
            _measure_surfaces.dim_light_source(
                points=points,
                normals=normals,
                offsets=offsets,
                light_position=light_source.compute_position(),
                signed_distance_fn=surface.signed_distance_fn,
                signed_distance_params=surface.signed_distance_params,
                center=surface.bounds.center,
                radius=surface.bounds.radius,
                sharpness=shadow_sharpness,
                visible_fractions=visible_fractions[light_index],
            )
        if light_transmittance_fn is not None:
            visible_fractions[light_index] *= light_transmittance_fn(points, light_source.compute_position())
    return visible_fractions


##
## === LIGHT THAT LEAVES
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _shade_hits(
    ray_indices: NDArray[numpy.int64],
    points: NDArray[numpy.float64],
    normals: NDArray[numpy.float64],
    offsets: NDArray[numpy.float64],
    color_strengths: NDArray[numpy.float64],
    glow_strengths: NDArray[numpy.float64],
    openness: NDArray[numpy.float64],
    visible_fractions: NDArray[numpy.float64],
    light_positions: NDArray[numpy.float64],
    light_colors: NDArray[numpy.float64],
    lighting_params: LightingParams,
    material_params: MaterialParams,
    mirrored_fraction: float,
    bounce_index: int,
    random_numbers: NDArray[numpy.float64],
    ray_origins: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    start_distances: NDArray[numpy.float64],
    hit_distances: NDArray[numpy.float64],
    ray_weights: NDArray[numpy.float64],
    ray_colors: NDArray[numpy.float64],
) -> None:
    """
    Add the light from the points that rays hit to `ray_colors`, and turn the rays into their reflections; both in place.

    The points all belong to one surface. Metals tint what they mirror.

    Parameters
    ---
    - `ray_indices`:
        The ray that hit each point; the arrays from `random_numbers` on hold every ray, and the ones before hold only these.

    - `mirrored_fraction`:
        The fraction of the brightness that comes from the reflection; 0 ends the rays here.

    - `ray_weights`:
        How much of what a ray sees reaches the camera; shape (num_rays, 3).
    """
    for point_index in numba.prange(ray_indices.shape[0]):
        ray_index = ray_indices[point_index]
        point = (points[point_index, 0], points[point_index, 1], points[point_index, 2])
        normal = (normals[point_index, 0], normals[point_index, 1], normals[point_index, 2])
        ray_direction = (
            ray_directions[ray_index, 0],
            ray_directions[ray_index, 1],
            ray_directions[ray_index, 2],
        )
        ray_weight = (ray_weights[ray_index, 0], ray_weights[ray_index, 1], ray_weights[ray_index, 2])
        surface_color = vector_operators.multiply_vectors(
            (material_params.color_red, material_params.color_green, material_params.color_blue),
            (color_strengths[point_index, 0], color_strengths[point_index, 1], color_strengths[point_index, 2]),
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
            ray_direction,
            point,
            normal,
            openness[point_index],
            light_positions,
            light_colors,
            visible_fractions[:, point_index],
            lighting_params,
            material_params,
            surface_color,
            mirror_color,
        )
        ## a glow needs no light source, so shadows leave it alone
        point_color = vector_operators.move_point(
            point_color,
            (material_params.glow_red, material_params.glow_green, material_params.glow_blue),
            glow_strengths[point_index],
        )
        fog_transmittance = numpy.exp(-lighting_params.fog_density * hit_distances[ray_index])
        added_color = vector_operators.multiply_vectors(ray_weight, point_color)
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] += (
                fog_transmittance * (1.0 - mirrored_fraction) * added_color[channel_index]
            )
        if mirrored_fraction > 0.0:
            reflected_direction = _sample_reflections.sample_reflected_direction(
                ray_direction,
                normal,
                material_params.reflection_exponent,
                (random_numbers[ray_index, bounce_index, 0], random_numbers[ray_index, bounce_index, 1]),
            )
            offset = offsets[point_index]
            ## start the mirrored ray just off the surface, so that it does not hit where it left
            reflected_origin = vector_operators.move_point(point, normal, 2.0 * offset)
            start_distances[ray_index] = 10.0 * offset
            for axis_index in range(3):
                ray_origins[ray_index, axis_index] = reflected_origin[axis_index]
                ray_directions[ray_index, axis_index] = reflected_direction[axis_index]
                ray_weights[ray_index, axis_index] *= (
                    fog_transmittance * mirrored_fraction * mirror_color[axis_index]
                )


def _get_material_params(
    material: Material,
) -> MaterialParams:
    color_red, color_green, color_blue = material.color
    glow_red, glow_green, glow_blue = material.glow_color
    return MaterialParams(
        color_red=color_red,
        color_green=color_green,
        color_blue=color_blue,
        reflection_exponent=material.reflection_exponent,
        highlight_exponent=material.highlight_exponent,
        highlight_brightness=material.highlight_brightness,
        reflection=material.reflection,
        metalness=material.metalness,
        film_thickness=material.film_thickness,
        glow_red=glow_red,
        glow_green=glow_green,
        glow_blue=glow_blue,
    )


##
## === RAYS
##


def trace_rays(
    *,
    surfaces: Sequence[Surface],
    ray_origin: FloatArray,
    ray_directions: FloatArray,
    light_sources: Sequence[LightSource],
    lighting: Lighting,
    light_transmittance_fn: LightTransmittanceFn | None,
    backdrop: Backdrop,
    hit_tolerance: float,
    ray_seeds: NDArray[numpy.int64],
) -> TracedRays:
    """
    Follow rays to the nearest surface and through their reflections; one that hits nothing, or nothing more, sees the backdrop.

    All rays take one bounce together. Each step of a bounce goes through the surfaces one at a time, so a scene can mix any signed distance functions.

    Parameters
    ---
    - `ray_seeds`:
        One for each ray, so that the random tilts do not depend on which thread follows it.
    """
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    ray_weights = numpy.ones((num_rays, 3))
    ray_origins = numpy.tile(ray_origin, (num_rays, 1))
    ## a copy, because reflections change it
    ray_directions = numpy.array(ray_directions, order="C")
    start_distances = numpy.zeros(num_rays)
    ray_indices: NDArray[numpy.int64] = numpy.arange(num_rays, dtype=numpy.int64)
    random_numbers = _sample_reflections.draw_random_numbers(ray_seeds, lighting.max_reflections)
    ## with these shapes, a scene without light sources has empty tables
    light_positions = numpy.array(
        [_light_source.compute_position() for _light_source in light_sources],
        dtype=numpy.float64,
    ).reshape((-1, 3))
    light_colors = numpy.array(
        [numpy.multiply(_light_source.brightness, _light_source.color) for _light_source in light_sources],
        dtype=numpy.float64,
    ).reshape((-1, 3))
    lighting_params = LightingParams(
        ambient=lighting.ambient,
        fog_density=lighting.fog_density,
    )
    first_hit_distances = numpy.full(num_rays, numpy.inf)
    for bounce_index in range(lighting.max_reflections + 1):
        hit_distances = numpy.full(num_rays, numpy.inf)
        hit_surfaces = numpy.full(num_rays, -1)
        for surface_index, surface in enumerate(surfaces):
            _measure_surfaces.find_nearer_hits(
                ray_indices=ray_indices,
                ray_origins=ray_origins,
                ray_directions=ray_directions,
                start_distances=start_distances,
                surface_index=surface_index,
                signed_distance_fn=surface.signed_distance_fn,
                signed_distance_params=surface.signed_distance_params,
                center=surface.bounds.center,
                radius=surface.bounds.radius,
                hit_tolerance=hit_tolerance,
                hit_distances=hit_distances,
                hit_surfaces=hit_surfaces,
            )
        if bounce_index == 0:
            first_hit_distances = hit_distances
        missed_indices = ray_indices[hit_surfaces[ray_indices] < 0]
        ray_colors[missed_indices] += (
            ray_weights[missed_indices] * backdrop.compute_colors(ray_directions[missed_indices])
        )
        reflected_indices: list[NDArray[numpy.int64]] = []
        for surface_index, surface in enumerate(surfaces):
            hit_indices = ray_indices[hit_surfaces[ray_indices] == surface_index]
            if hit_indices.size == 0:
                continue
            distances = hit_distances[hit_indices]
            points = ray_origins[hit_indices] + distances[:, numpy.newaxis] * ray_directions[hit_indices]
            offsets = hit_tolerance * distances
            normals, color_strengths, glow_strengths = _measure_surfaces.describe_points(
                points=points,
                offsets=offsets,
                signed_distance_fn=surface.signed_distance_fn,
                signed_distance_params=surface.signed_distance_params,
                color_fn=surface.color_fn,
                color_params=surface.color_params,
                glow_fn=surface.glow_fn,
                glow_params=surface.glow_params,
            )
            if bounce_index == lighting.max_reflections:
                mirrored_fraction = 0.0
            else:
                mirrored_fraction = surface.material.reflection
            if mirrored_fraction > 0.0:
                reflected_indices.append(hit_indices)
            _shade_hits(
                ray_indices=hit_indices,
                points=points,
                normals=normals,
                offsets=offsets,
                color_strengths=color_strengths,
                glow_strengths=glow_strengths,
                openness=_compute_openness(
                    surfaces=surfaces,
                    points=points,
                    normals=normals,
                    max_occlusion_distance=_get_occlusion_distance(
                        surface=surface,
                        lighting=lighting,
                    ),
                ),
                visible_fractions=_compute_visible_fractions(
                    surfaces=surfaces,
                    points=points,
                    normals=normals,
                    offsets=offsets,
                    light_sources=light_sources,
                    shadow_sharpness=lighting.shadow_sharpness,
                    light_transmittance_fn=light_transmittance_fn,
                ),
                light_positions=light_positions,
                light_colors=light_colors,
                lighting_params=lighting_params,
                material_params=_get_material_params(surface.material),
                mirrored_fraction=mirrored_fraction,
                bounce_index=bounce_index,
                random_numbers=random_numbers,
                ray_origins=ray_origins,
                ray_directions=ray_directions,
                start_distances=start_distances,
                hit_distances=hit_distances,
                ray_weights=ray_weights,
                ray_colors=ray_colors,
            )
        if len(reflected_indices) == 0:
            break
        ray_indices = numpy.concatenate(reflected_indices)
    return TracedRays(
        colors=ray_colors,
        hit_distances=first_hit_distances,
    )


## } MODULE
