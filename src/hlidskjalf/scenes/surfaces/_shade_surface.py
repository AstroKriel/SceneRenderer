## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any, NamedTuple

## third-party
import numba
import numpy

## local
from hlidskjalf import vector_operators
from hlidskjalf.scenes.surfaces._find_surface import DistanceFn
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

MAX_SHADOW_STEPS: int = 64
NUM_OCCLUSION_SAMPLES: int = 5

##
## === DATA TYPES
##


class LightingParams(NamedTuple):
    """Where the light source is, and the fields of `light_types.Lighting`, in a form that compiled loops can read; numba cannot pass a tuple inside a tuple to a parallel loop."""

    light_x: float
    light_y: float
    light_z: float
    ambient: float
    diffuse: float
    shadow_sharpness: float
    fog_density: float
    max_reflections: int


class MaterialParams(NamedTuple):
    """The numbers that describe a `material_types.Material`, in a form that compiled loops can read."""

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
def _compute_shadow(
    point: Vector,
    light_direction: Vector,
    light_distance: float,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    sharpness: float,
    start_distance: float,
) -> float:
    """Compute the fraction of the light that is not blocked; a ray that only just misses is partly in shadow."""
    visible_fraction = 1.0
    distance = start_distance
    for _ in range(MAX_SHADOW_STEPS):
        if distance >= light_distance:
            break
        shadow_point = vector_operators.move_point(point, light_direction, distance)
        gap = distance_fn(shadow_point[0], shadow_point[1], shadow_point[2], *distance_params)
        visible_fraction = min(visible_fraction, sharpness * gap / distance)
        if gap < 0.1 * start_distance:
            return 0.0
        distance += gap
    return max(visible_fraction, 0.0)


@numba.njit(error_model="numpy")
def _compute_openness(
    point: Vector,
    normal: Vector,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    max_occlusion_distance: float,
) -> float:
    """Compute how open the surroundings are, from 0 in a crevice to 1 on open ground."""
    total_occlusion = 0.0
    for sample_index in range(NUM_OCCLUSION_SAMPLES):
        height = (sample_index + 1) * max_occlusion_distance / NUM_OCCLUSION_SAMPLES
        sample_point = vector_operators.move_point(point, normal, height)
        gap = distance_fn(sample_point[0], sample_point[1], sample_point[2], *distance_params)
        total_occlusion += (height - min(gap, height)) / height
    ## gaps inside the surface are negative, which could block more than all of the light
    return max(1.0 - total_occlusion / NUM_OCCLUSION_SAMPLES, 0.0)


@numba.njit(error_model="numpy")
def shade_point(
    point: Vector,
    ray_direction: Vector,
    normal: Vector,
    distance_fn: DistanceFn,
    distance_params: tuple[Any, ...],
    offset: float,
    max_occlusion_distance: float,
    lighting_params: LightingParams,
    material_params: MaterialParams,
    surface_color: Vector,
    mirror_color: Vector,
) -> Vector:
    """Compute how a point on the surface looks; `surface_color` tints the ambient and diffuse light, and `mirror_color` the highlight (the Phong model)."""
    light_position = (lighting_params.light_x, lighting_params.light_y, lighting_params.light_z)
    to_light = vector_operators.move_point(light_position, point, -1.0)
    light_distance = numpy.sqrt(
        vector_operators.compute_dot(
            to_light,
            to_light,
        ),
    )
    light_direction = vector_operators.move_point((0.0, 0.0, 0.0), to_light, 1.0 / light_distance)
    tinted_brightness = lighting_params.ambient * _compute_openness(
        point,
        normal,
        distance_fn,
        distance_params,
        max_occlusion_distance,
    )
    cos_light_angle = vector_operators.compute_dot(normal, light_direction)
    ## a surface that faces away from the light only gets the ambient part
    if cos_light_angle <= 0.0:
        return vector_operators.move_point((0.0, 0.0, 0.0), surface_color, tinted_brightness)
    mirrored_direction = vector_operators.mirror_direction(ray_direction, normal)
    cos_mirror_angle = max(vector_operators.compute_dot(mirrored_direction, light_direction), 0.0)
    visible_fraction = _compute_shadow(
        point,
        light_direction,
        light_distance,
        distance_fn,
        distance_params,
        lighting_params.shadow_sharpness,
        10.0 * offset,
    )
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
