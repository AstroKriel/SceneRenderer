## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

## third-party
import numba

from numba import extending as numba_extending

## local
from hlidskjalf.scene_types import Ball, FloatArray
from hlidskjalf.scenes.surfaces._find_surface import SignedDistanceFn
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.vector_operators import Vector

##
## === TYPE ALIASES
##

## these take x, y, z and any further parameters, as a `SignedDistanceFn` does; compiled with `numba`
ColorFn: TypeAlias = Callable[..., Vector]
GlowFn: TypeAlias = Callable[..., float]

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
## === VALIDATION
##


def _ensure_fn_is_compiled(
    *,
    surface_fn: Callable[..., Any],
    param_name: str,
) -> None:
    surface_fn_is_compiled = numba_extending.is_jitted(surface_fn)
    if not surface_fn_is_compiled:
        raise TypeError(
            f"`{param_name}` must be compiled; put `@numba.njit` on the line above its definition.",
        )


##
## === DATA TYPES
##


@dataclass(frozen=True)
class Surface:
    """
    One object in a scene: its shape, given by a signed distance function, and what it is made of.

    Fields
    ---
    - `signed_distance_fn`:
        A signed distance function: returns the distance from a point to the surface, negative inside. Inside `bounding_ball`, it may return less than the distance, but not more, or rays can jump over the surface. To make one object out of several shapes, combine their distances: `min(a, b)` joins two of them, and `max(a, -b)` cuts the second out of the first.

    - `bounding_ball`:
        A ball around the whole surface. Rays only look inside it, so it cuts off anything that sticks out.

    - `color_fn`:
        Returns red, green, and blue at a point on the surface, each between 0 and 1; multiplies the colour of `material`.

    - `glow_fn`:
        Returns how strongly a point on the surface glows; multiplies the glow of `material`.

    - `signed_distance_params`, `color_params`, `glow_params`:
        Passed to each function after x, y, and z. A compiled function treats the values it reads from outside as fixed, so pass a number here to change it without compiling again.
    """

    signed_distance_fn: SignedDistanceFn
    bounding_ball: Ball
    material: Material = Material()
    color_fn: ColorFn = _get_even_color
    glow_fn: GlowFn = _get_even_glow
    signed_distance_params: tuple[Any, ...] = ()
    color_params: tuple[Any, ...] = ()
    glow_params: tuple[Any, ...] = ()

    def __post_init__(
        self,
    ) -> None:
        for param_name, surface_fn in (
            ("signed_distance_fn", self.signed_distance_fn),
            ("color_fn", self.color_fn),
            ("glow_fn", self.glow_fn),
        ):
            _ensure_fn_is_compiled(
                surface_fn=surface_fn,
                param_name=param_name,
            )


@dataclass(frozen=True)
class TracedRays:
    """
    What rays see, and how far away it is, so that a project can draw something else in front of the surfaces.

    Fields
    ---
    - `colors`:
        Shape (num_rays, 3); may be brighter than 1.

    - `hit_distances`:
        Shape (num_rays,); the distance to the first surface along each ray, before any reflection. Infinite where there is none, and only the backdrop is seen.
    """

    colors: FloatArray
    hit_distances: FloatArray


## } MODULE
