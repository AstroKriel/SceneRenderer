## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import NamedTuple

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from hlidskjalf import vector_operators
from hlidskjalf.vector_operators import Vector

##
## === DATA TYPES
##


class LightingParams(NamedTuple):
    """The fields of `light_types.Lighting` that shading needs, in a form that compiled loops can read."""

    ambient_brightness: float
    fog_density: float


class MaterialParams(NamedTuple):
    """The numbers that describe a `material_types.Material`, in a form that compiled loops can read; numba cannot pass a tuple inside a tuple to a parallel loop."""

    color_red: float
    color_green: float
    color_blue: float
    reflection_exponent: float
    highlight_exponent: float
    highlight_brightness: float
    reflected_fraction: float
    metalness: float
    film_thickness: float
    glow_red: float
    glow_green: float
    glow_blue: float


##
## === LIGHT
##


@numba.njit(error_model="numpy")
def compute_light_direction(
    point: Vector,
    light_position: Vector,
) -> tuple[Vector, float]:
    """Compute the direction from a point to the light source, and the distance."""
    light_offset = vector_operators.add_scaled_vector(light_position, point, -1.0)
    light_distance = numpy.sqrt(
        vector_operators.compute_dot_product(
            light_offset,
            light_offset,
        ),
    )
    light_direction = vector_operators.add_scaled_vector((0.0, 0.0, 0.0), light_offset, 1.0 / light_distance)
    return light_direction, light_distance


@numba.njit(error_model="numpy")
def shade_point(
    ray_direction: Vector,
    point: Vector,
    normal: Vector,
    openness: float,
    light_positions: NDArray[numpy.float64],
    light_colors: NDArray[numpy.float64],
    visible_fractions: NDArray[numpy.float64],
    lighting_params: LightingParams,
    material_params: MaterialParams,
    surface_color: Vector,
    mirror_color: Vector,
) -> Vector:
    """
    Compute how a point on the surface looks; `surface_color` tints the ambient and diffuse light, and `mirror_color` the highlights (the Phong model).

    Parameters
    ---
    - `openness`:
        The fraction of the ambient light that arrives.

    - `light_positions`, `light_colors`:
        One row for each light source; the colours are already multiplied by the brightness.

    - `visible_fractions`:
        The fraction of each light source that is not blocked.
    """
    arriving_brightness = lighting_params.ambient_brightness * openness
    diffuse_light = (arriving_brightness, arriving_brightness, arriving_brightness)
    highlight_light = (0.0, 0.0, 0.0)
    mirrored_direction = vector_operators.mirror_direction(ray_direction, normal)
    for light_index in range(light_positions.shape[0]):
        light_position = (
            light_positions[light_index, 0],
            light_positions[light_index, 1],
            light_positions[light_index, 2],
        )
        light_color = (
            light_colors[light_index, 0],
            light_colors[light_index, 1],
            light_colors[light_index, 2],
        )
        light_direction, _ = compute_light_direction(point, light_position)
        cos_light_angle = vector_operators.compute_dot_product(normal, light_direction)
        ## a surface that faces away from a light gets nothing from it
        if cos_light_angle <= 0.0:
            continue
        cos_mirror_angle = max(vector_operators.compute_dot_product(mirrored_direction, light_direction), 0.0)
        diffuse_light = vector_operators.add_scaled_vector(
            diffuse_light,
            light_color,
            visible_fractions[light_index] * cos_light_angle,
        )
        highlight_light = vector_operators.add_scaled_vector(
            highlight_light,
            light_color,
            visible_fractions[light_index] * material_params.highlight_brightness *
            cos_mirror_angle**material_params.highlight_exponent,
        )
    return vector_operators.add_scaled_vector(
        vector_operators.multiply_vectors(highlight_light, mirror_color),
        vector_operators.multiply_vectors(diffuse_light, surface_color),
        1.0,
    )


## } MODULE
