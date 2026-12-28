## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import NamedTuple

## third-party
import numba
import numpy

## local
from hlidskjalf import vector_operators
from hlidskjalf.vector_operators import Vector

##
## === DATA TYPES
##


class LightingParams(NamedTuple):
    """The fields of `light_types.Lighting` that shading needs, in a form that compiled loops can read."""

    ambient: float
    diffuse: float
    fog_density: float


class MaterialParams(NamedTuple):
    """The numbers that describe a `material_types.Material`, in a form that compiled loops can read; numba cannot pass a tuple inside a tuple to a parallel loop."""

    color_red: float
    color_green: float
    color_blue: float
    reflection_exponent: float
    highlight_exponent: float
    highlight_brightness: float
    reflection: float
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
    to_light = vector_operators.move_point(light_position, point, -1.0)
    light_distance = numpy.sqrt(
        vector_operators.compute_dot(
            to_light,
            to_light,
        ),
    )
    return vector_operators.move_point((0.0, 0.0, 0.0), to_light, 1.0 / light_distance), light_distance


@numba.njit(error_model="numpy")
def shade_point(
    ray_direction: Vector,
    normal: Vector,
    light_direction: Vector,
    openness: float,
    visible_fraction: float,
    lighting_params: LightingParams,
    material_params: MaterialParams,
    surface_color: Vector,
    mirror_color: Vector,
) -> Vector:
    """
    Compute how a point on the surface looks; `surface_color` tints the ambient and diffuse light, and `mirror_color` the highlight (the Phong model).

    `openness` is the fraction of the ambient light that arrives, and `visible_fraction` the same for the light source.
    """
    tinted_brightness = lighting_params.ambient * openness
    cos_light_angle = vector_operators.compute_dot(normal, light_direction)
    ## a surface that faces away from the light only gets the ambient part
    if cos_light_angle <= 0.0:
        return vector_operators.move_point((0.0, 0.0, 0.0), surface_color, tinted_brightness)
    mirrored_direction = vector_operators.mirror_direction(ray_direction, normal)
    cos_mirror_angle = max(vector_operators.compute_dot(mirrored_direction, light_direction), 0.0)
    tinted_brightness += visible_fraction * lighting_params.diffuse * cos_light_angle
    highlight = (
        visible_fraction * material_params.highlight_brightness *
        cos_mirror_angle**material_params.highlight_exponent
    )
    return vector_operators.move_point(
        vector_operators.move_point((0.0, 0.0, 0.0), mirror_color, highlight),
        surface_color,
        tinted_brightness,
    )


## } MODULE
