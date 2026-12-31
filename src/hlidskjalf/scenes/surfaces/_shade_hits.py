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
from hlidskjalf.scenes.surfaces import (
    _compute_film_colors,
    _sample_reflections,
    _shade_surface,
)
from hlidskjalf.scenes.surfaces._shade_surface import LightingParams, MaterialParams
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.vector_operators import Vector

##
## === MATERIAL
##


def get_material_params(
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
        reflected_fraction=material.reflected_fraction,
        metalness=material.metalness,
        film_thickness=material.film_thickness,
        glow_red=glow_red,
        glow_green=glow_green,
        glow_blue=glow_blue,
    )


@numba.njit(error_model="numpy")
def _compute_tints(
    ray_direction: Vector,
    normal: Vector,
    color_strength: Vector,
    material_params: MaterialParams,
) -> tuple[Vector, Vector]:
    """Compute what a surface does to the colour of the light that it scatters, and of the light that it mirrors."""
    surface_color = vector_operators.multiply_vectors(
        (material_params.color_red, material_params.color_green, material_params.color_blue),
        color_strength,
    )
    mirror_color = vector_operators.blend_vectors((1.0, 1.0, 1.0), surface_color, material_params.metalness)
    if material_params.film_thickness > 0.0:
        cos_view_angle = min(
            abs(
                vector_operators.compute_dot_product(
                    ray_direction,
                    normal,
                ),
            ),
            1.0,
        )
        film_color = _compute_film_colors.compute_film_color(cos_view_angle, material_params.film_thickness)
        surface_color = vector_operators.multiply_vectors(surface_color, film_color)
        mirror_color = vector_operators.multiply_vectors(mirror_color, film_color)
    return surface_color, mirror_color


##
## === LIGHT THAT LEAVES
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def shade_hits(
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
    reflected_fraction: float,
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

    - `reflected_fraction`:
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
        surface_color, mirror_color = _compute_tints(
            ray_direction,
            normal,
            (
                color_strengths[point_index, 0],
                color_strengths[point_index, 1],
                color_strengths[
                    point_index,
                    2,
                ],
            ),
            material_params,
        )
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
        point_color = vector_operators.add_scaled_vector(
            point_color,
            (material_params.glow_red, material_params.glow_green, material_params.glow_blue),
            glow_strengths[point_index],
        )
        fog_transmittance = numpy.exp(-lighting_params.fog_density * hit_distances[ray_index])
        added_color = vector_operators.multiply_vectors(ray_weight, point_color)
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] += (
                fog_transmittance * (1.0 - reflected_fraction) * added_color[channel_index]
            )
        if reflected_fraction > 0.0:
            reflected_direction = _sample_reflections.sample_reflected_direction(
                ray_direction,
                normal,
                material_params.reflection_exponent,
                (random_numbers[ray_index, bounce_index, 0], random_numbers[ray_index, bounce_index, 1]),
            )
            offset = offsets[point_index]
            ## start the mirrored ray just off the surface, so that it does not hit where it left
            reflected_origin = vector_operators.add_scaled_vector(point, normal, 2.0 * offset)
            start_distances[ray_index] = 10.0 * offset
            for axis_index in range(3):
                ray_origins[ray_index, axis_index] = reflected_origin[axis_index]
                ray_directions[ray_index, axis_index] = reflected_direction[axis_index]
                ray_weights[
                    ray_index,
                    axis_index,
                ] *= (fog_transmittance * reflected_fraction * mirror_color[axis_index])


## } MODULE
