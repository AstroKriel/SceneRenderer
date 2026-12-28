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
from hlidskjalf.scene_types import Ball
from hlidskjalf.scenes.surfaces._find_surface import DistanceFn
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.vector_operators import Vector

##
## === TYPE ALIASES
##

## these take x, y, z and any further parameters, as a `DistanceFn` does; compiled with `numba`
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
    fn: Callable[..., Any],
    *,
    param_name: str,
) -> None:
    fn_is_compiled = numba_extending.is_jitted(fn)
    if not fn_is_compiled:
        raise TypeError(f"`{param_name}` must be compiled; put `@numba.njit` on the line above its definition.")


##
## === DATA TYPES
##


@dataclass(frozen=True)
class Surface:
    """
    One object in a scene: its shape, given by a function that says how far away it is, and what it is made of.

    Fields
    ---
    - `distance_fn`:
        Returns the distance from a point to the surface, negative inside (a signed distance function). Inside `bounds`, it may return less than the distance, but not more, or rays can jump over the surface.

    - `bounds`:
        A ball around the whole surface. Rays only look inside it, so it cuts off anything that sticks out.

    - `color_fn`:
        Returns red, green, and blue at a point on the surface, each between 0 and 1; multiplies the colour of `material`.

    - `glow_fn`:
        Returns how strongly a point on the surface glows; multiplies the glow of `material`.
    """

    distance_fn: DistanceFn
    bounds: Ball
    material: Material = Material()
    color_fn: ColorFn = _get_even_color
    glow_fn: GlowFn = _get_even_glow
    distance_params: tuple[Any, ...] = ()
    color_params: tuple[Any, ...] = ()
    glow_params: tuple[Any, ...] = ()

    def __post_init__(
        self,
    ) -> None:
        for param_name, fn in (
            ("distance_fn", self.distance_fn),
            ("color_fn", self.color_fn),
            ("glow_fn", self.glow_fn),
        ):
            _ensure_fn_is_compiled(fn, param_name=param_name)


## } MODULE
