## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

## third-party
import numba
import numpy
from numba import extending as numba_extending

## local
from hlidskjalf import compute_intersections
from hlidskjalf.backdrop import Backdrop, create_solid_backdrop
from hlidskjalf.scene_types import Ball, FloatArray
from hlidskjalf.scenes.surfaces import _follow_rays, _shade_surface
from hlidskjalf.scenes.surfaces._find_surface import DistanceFn
from hlidskjalf.scenes.surfaces._follow_rays import ColorFn, GlowFn
from hlidskjalf.scenes.surfaces.light_types import Lighting, LightSource
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

BLACK_BACKDROP: Backdrop = create_solid_backdrop((0.0, 0.0, 0.0))

##
## === THE SAME AT EVERY POINT
##


@numba.njit(error_model="numpy")
def _get_even_color(
    _x: float,
    _y: float,
    _z: float,
) -> Vector:
    return (1.0, 1.0, 1.0)


@numba.njit(error_model="numpy")
def _get_even_glow(
    _x: float,
    _y: float,
    _z: float,
) -> float:
    return 1.0


##
## === A SURFACE
##


def _ensure_fn_is_compiled(
    fn: Callable[..., Any],
    *,
    param_name: str,
) -> None:
    fn_is_compiled = numba_extending.is_jitted(fn)
    if not fn_is_compiled:
        raise TypeError(f"`{param_name}` must be compiled; put `@numba.njit` on the line above its definition.")


@dataclass(frozen=True)
class SurfaceScene:
    """
    A surface, given by a function that says how far away it is, lit by one light source in front of a backdrop.

    Only `distance_fn` and `bounds` are needed. The functions are compiled with `@numba.njit`. Each takes `x`, `y` and `z`, followed by the entries of its own `params`, if it has any: numbers or arrays that can change without compiling again.

    The backdrop is seen behind the surface and in its reflections, but does not light it: ambient light is set in `lighting`.

    Fields
    ---
    - `distance_fn`:
        Returns the distance from a point to the surface, negative inside (a signed distance function). It may return less than the distance, but not more, or rays can jump over the surface.

    - `bounds`:
        A ball around the whole surface. Rays only look inside it, so it cuts off anything that sticks out.

    - `color_fn`:
        Returns red, green, and blue at a point on the surface, each between 0 and 1; multiplies the colour of `material`.

    - `glow_fn`:
        Returns how strongly a point on the surface glows; multiplies the glow of `material`.

    - `hit_tolerance`:
        How close a ray must get to count as a hit, as a fraction of the distance it has travelled.

    - `random_generator`:
        Tilts the mirrored rays, for a glossiness below 1. It moves on with every picture, so that no two have the same noise.
    """

    distance_fn: DistanceFn
    bounds: Ball
    material: Material = Material()
    light_source: LightSource = LightSource()
    lighting: Lighting = Lighting()
    backdrop: Backdrop = BLACK_BACKDROP
    color_fn: ColorFn = _get_even_color
    glow_fn: GlowFn = _get_even_glow
    distance_params: tuple[Any, ...] = ()
    color_params: tuple[Any, ...] = ()
    glow_params: tuple[Any, ...] = ()
    hit_tolerance: float = 5e-4
    random_generator: numpy.random.Generator = field(default_factory=lambda: numpy.random.default_rng(0))

    def __post_init__(
        self,
    ) -> None:
        for param_name, fn in (
            ("distance_fn", self.distance_fn),
            ("color_fn", self.color_fn),
            ("glow_fn", self.glow_fn),
        ):
            _ensure_fn_is_compiled(fn, param_name=param_name)
        if not self.hit_tolerance > 0.0:
            raise ValueError(f"`hit_tolerance` must be positive; got {self.hit_tolerance}.")
        if not self.light_source.distance > self.bounds.radius:
            raise ValueError(
                f"`light_source` must be outside `bounds`: its distance is {self.light_source.distance}, and the"
                f" radius of `bounds` is {self.bounds.radius}. Pass a `LightSource` with a larger `distance`.",
            )

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the colour seen along each ray, which may be brighter than 1; shape (num_rays, 3)."""
        enter_distances, exit_distances = compute_intersections.compute_ball_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            ball=self.bounds,
        )
        light_x, light_y, light_z = self.light_source.compute_position(self.bounds.center)
        color_red, color_green, color_blue = self.material.color
        glow_red, glow_green, glow_blue = self.material.glow_color
        return _follow_rays.compute_ray_colors(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances=enter_distances,
            exit_distances=exit_distances,
            distance_fn=self.distance_fn,
            distance_params=self.distance_params,
            color_fn=self.color_fn,
            color_params=self.color_params,
            glow_fn=self.glow_fn,
            glow_params=self.glow_params,
            bounding_radius=self.bounds.radius,
            hit_tolerance=self.hit_tolerance,
            lighting_params=_shade_surface.LightingParams(
                light_x=light_x,
                light_y=light_y,
                light_z=light_z,
                ambient=self.lighting.ambient,
                diffuse=self.lighting.diffuse,
                shadow_sharpness=self.lighting.shadow_sharpness,
                fog_density=self.lighting.fog_density,
                max_reflections=self.lighting.max_reflections,
            ),
            material_params=_shade_surface.MaterialParams(
                color_red=color_red,
                color_green=color_green,
                color_blue=color_blue,
                reflection_exponent=self.material.reflection_exponent,
                highlight_exponent=self.material.highlight_exponent,
                highlight_brightness=self.material.highlight_brightness,
                reflection=self.material.reflection,
                metalness=self.material.metalness,
                film_thickness=self.material.film_thickness,
                glow_red=glow_red,
                glow_green=glow_green,
                glow_blue=glow_blue,
            ),
            backdrop_params=self.backdrop.params,
            ray_seeds=self.random_generator.integers(
                low=0,
                high=2**32,
                size=ray_directions.shape[0],
            ),
        )


## } MODULE
