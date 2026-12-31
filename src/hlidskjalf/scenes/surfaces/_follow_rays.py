## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence
from dataclasses import dataclass

## third-party
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf.backdrop import Backdrop
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.surfaces import (
    _measure_surfaces,
    _sample_reflections,
    _shade_hits,
)
from hlidskjalf.scenes.surfaces._shade_surface import LightingParams
from hlidskjalf.scenes.surfaces.light_types import (
    Lighting,
    LightSource,
    LightTransmittanceFn,
)
from hlidskjalf.scenes.surfaces.surface_types import Surface, TracedRays

##
## === GLOBAL PARAMS
##

NUM_OCCLUSION_SAMPLES: int = 5
## how far around a point surfaces can block ambient light, as a fraction of the radius of its own bounding ball,
## unless `Lighting.occlusion_distance` says otherwise
MAX_OCCLUSION_FRACTION: float = 0.5

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _FollowedRays:
    """
    Every ray, as far as it has been followed; each bounce changes the arrays in place.

    Fields
    ---
    - `start_distances`:
        Shape (num_rays,); how far along each ray to start looking.

    - `weights`:
        Shape (num_rays, 3); how much of what a ray sees reaches the camera.

    - `colors`:
        Shape (num_rays, 3); the light found so far.
    """

    origins: FloatArray
    directions: FloatArray
    start_distances: FloatArray
    weights: FloatArray
    colors: FloatArray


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
            center=surface.bounding_ball.center,
            radius=surface.bounding_ball.radius,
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
        return MAX_OCCLUSION_FRACTION * surface.bounding_ball.radius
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
            _measure_surfaces.cast_shadow(
                points=points,
                normals=normals,
                offsets=offsets,
                light_position=light_source.compute_position(),
                signed_distance_fn=surface.signed_distance_fn,
                signed_distance_params=surface.signed_distance_params,
                center=surface.bounding_ball.center,
                radius=surface.bounding_ball.radius,
                sharpness=shadow_sharpness,
                visible_fractions=visible_fractions[light_index],
            )
        if light_transmittance_fn is not None:
            visible_fractions[light_index] *= light_transmittance_fn(points, light_source.compute_position())
    return visible_fractions


##
## === RAYS
##


def _tabulate_light_sources(
    light_sources: Sequence[LightSource],
) -> tuple[FloatArray, FloatArray]:
    """List where the light sources are, and their colours multiplied by their brightness; both have shape (num_light_sources, 3)."""
    ## with these shapes, a scene without light sources has empty tables
    light_positions = numpy.array(
        [_light_source.compute_position() for _light_source in light_sources],
        dtype=numpy.float64,
    ).reshape((-1, 3))
    light_colors = numpy.array(
        [numpy.multiply(_light_source.brightness, _light_source.color) for _light_source in light_sources],
        dtype=numpy.float64,
    ).reshape((-1, 3))
    return light_positions, light_colors


def _find_nearest_hits(
    *,
    surfaces: Sequence[Surface],
    followed_rays: _FollowedRays,
    ray_indices: NDArray[numpy.int64],
    hit_tolerance: float,
) -> tuple[FloatArray, NDArray[numpy.int64]]:
    """Find how far each ray gets, and the index of the surface it hits; infinite and -1 for a miss, and for rays not in `ray_indices`."""
    num_rays = followed_rays.directions.shape[0]
    hit_distances = numpy.full(num_rays, numpy.inf)
    hit_surfaces = numpy.full(num_rays, -1)
    for surface_index, surface in enumerate(surfaces):
        _measure_surfaces.find_nearer_hits(
            ray_indices=ray_indices,
            ray_origins=followed_rays.origins,
            ray_directions=followed_rays.directions,
            start_distances=followed_rays.start_distances,
            surface_index=surface_index,
            signed_distance_fn=surface.signed_distance_fn,
            signed_distance_params=surface.signed_distance_params,
            center=surface.bounding_ball.center,
            radius=surface.bounding_ball.radius,
            hit_tolerance=hit_tolerance,
            hit_distances=hit_distances,
            hit_surfaces=hit_surfaces,
        )
    return hit_distances, hit_surfaces


def _bounce_off_surface(
    *,
    surface: Surface,
    surfaces: Sequence[Surface],
    followed_rays: _FollowedRays,
    hit_indices: NDArray[numpy.int64],
    hit_distances: FloatArray,
    light_sources: Sequence[LightSource],
    lighting: Lighting,
    light_transmittance_fn: LightTransmittanceFn | None,
    hit_tolerance: float,
    reflected_fraction: float,
    bounce_index: int,
    random_numbers: FloatArray,
) -> None:
    """Add the light from the points where rays hit `surface`, and turn those rays into their reflections; both in place."""
    distances = hit_distances[hit_indices]
    points = (
        followed_rays.origins[hit_indices] +
        distances[:, numpy.newaxis] * followed_rays.directions[hit_indices]
    )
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
    openness = _compute_openness(
        surfaces=surfaces,
        points=points,
        normals=normals,
        max_occlusion_distance=_get_occlusion_distance(
            surface=surface,
            lighting=lighting,
        ),
    )
    visible_fractions = _compute_visible_fractions(
        surfaces=surfaces,
        points=points,
        normals=normals,
        offsets=offsets,
        light_sources=light_sources,
        shadow_sharpness=lighting.shadow_sharpness,
        light_transmittance_fn=light_transmittance_fn,
    )
    light_positions, light_colors = _tabulate_light_sources(light_sources)
    _shade_hits.shade_hits(
        ray_indices=hit_indices,
        points=points,
        normals=normals,
        offsets=offsets,
        color_strengths=color_strengths,
        glow_strengths=glow_strengths,
        openness=openness,
        visible_fractions=visible_fractions,
        light_positions=light_positions,
        light_colors=light_colors,
        lighting_params=LightingParams(
            ambient_brightness=lighting.ambient_brightness,
            fog_density=lighting.fog_density,
        ),
        material_params=_shade_hits.get_material_params(surface.material),
        reflected_fraction=reflected_fraction,
        bounce_index=bounce_index,
        random_numbers=random_numbers,
        ray_origins=followed_rays.origins,
        ray_directions=followed_rays.directions,
        start_distances=followed_rays.start_distances,
        hit_distances=hit_distances,
        ray_weights=followed_rays.weights,
        ray_colors=followed_rays.colors,
    )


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
    num_rays: int = ray_directions.shape[0]
    followed_rays = _FollowedRays(
        origins=numpy.tile(ray_origin, (num_rays, 1)),
        directions=numpy.array(ray_directions, order="C"),  # a copy, because reflections change it
        start_distances=numpy.zeros(num_rays),
        weights=numpy.ones((num_rays, 3)),
        colors=numpy.zeros((num_rays, 3)),
    )
    ray_indices: NDArray[numpy.int64] = numpy.arange(num_rays, dtype=numpy.int64)
    random_numbers = _sample_reflections.draw_random_numbers(ray_seeds, lighting.max_reflections)
    first_hit_distances = numpy.full(num_rays, numpy.inf)
    for bounce_index in range(lighting.max_reflections + 1):
        hit_distances, hit_surfaces = _find_nearest_hits(
            surfaces=surfaces,
            followed_rays=followed_rays,
            ray_indices=ray_indices,
            hit_tolerance=hit_tolerance,
        )
        if bounce_index == 0:
            first_hit_distances = hit_distances
        missed_indices = ray_indices[hit_surfaces[ray_indices] < 0]
        followed_rays.colors[missed_indices] += (
            followed_rays.weights[missed_indices] *
            backdrop.compute_colors(followed_rays.directions[missed_indices])
        )
        reflected_indices: list[NDArray[numpy.int64]] = []
        for surface_index, surface in enumerate(surfaces):
            hit_indices = ray_indices[hit_surfaces[ray_indices] == surface_index]
            if hit_indices.size == 0:
                continue
            if bounce_index == lighting.max_reflections:
                reflected_fraction = 0.0
            else:
                reflected_fraction = surface.material.reflected_fraction
            if reflected_fraction > 0.0:
                reflected_indices.append(hit_indices)
            _bounce_off_surface(
                surface=surface,
                surfaces=surfaces,
                followed_rays=followed_rays,
                hit_indices=hit_indices,
                hit_distances=hit_distances,
                light_sources=light_sources,
                lighting=lighting,
                light_transmittance_fn=light_transmittance_fn,
                hit_tolerance=hit_tolerance,
                reflected_fraction=reflected_fraction,
                bounce_index=bounce_index,
                random_numbers=random_numbers,
            )
        rays_are_finished = len(reflected_indices) == 0
        if rays_are_finished:
            break
        ray_indices = numpy.concatenate(reflected_indices)
    return TracedRays(
        colors=followed_rays.colors,
        hit_distances=first_hit_distances,
    )


## } MODULE
