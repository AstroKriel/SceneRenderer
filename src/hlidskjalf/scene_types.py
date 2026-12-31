## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeAlias

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import validate_types

##
## === TYPE ALIASES
##

FloatArray: TypeAlias = NDArray[numpy.float64]
ExtinctionFn: TypeAlias = Callable[[FloatArray], FloatArray]
## turns a picture of light, of any brightness, into colours between 0 and 1; shape (..., 3) in and out
DisplayFn: TypeAlias = Callable[[FloatArray], FloatArray]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Ball:
    """
    A sphere in the scene.

    Fields
    ---
    - `radius`:
        Positive, in the same length unit as `center`.
    """

    center: tuple[float, float, float]
    radius: float

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.radius,
            param_name="radius",
            require_positive=True,
            allow_zero=False,
        )


@dataclass(frozen=True)
class Box:
    """
    A box in the scene, with its sides along the axes.

    Fields
    ---
    - `upper_corner`:
        Larger than `lower_corner` along every axis.
    """

    lower_corner: tuple[float, float, float]
    upper_corner: tuple[float, float, float]

    def __post_init__(
        self,
    ) -> None:
        for lower_bound, upper_bound in zip(self.lower_corner, self.upper_corner, strict=True):
            if not lower_bound < upper_bound:
                raise ValueError(
                    f"`lower_corner` must be below `upper_corner` along every axis; got {self.lower_corner}"
                    f" and {self.upper_corner}.",
                )


@dataclass(frozen=True)
class OrbitalCamera:
    """
    A pinhole camera that looks at `target` from a point on a sphere around it, with +z up.

    At zero `azimuth` and `elevation`, the camera sits on the -y side of the target and looks along +y, with +x to the right.

    Fields
    ---
    - `distance`:
        Positive distance from the target; zooming changes this.

    - `azimuth`:
        Angle around the z axis in radians; anticlockwise when seen from above.

    - `elevation`:
        Angle above the horizontal plane in radians, between -pi/2 and pi/2.

    - `field_of_view`:
        Full vertical angle in radians, between 0 and pi.
    """

    target: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    field_of_view: float
    num_pixels_x: int
    num_pixels_z: int

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.distance,
            param_name="distance",
            require_positive=True,
            allow_zero=False,
        )
        validate_types.ensure_in_bounds(
            param=self.elevation,
            param_name="elevation",
            min_value=-0.5 * math.pi,
            max_value=0.5 * math.pi,
        )
        validate_types.ensure_in_bounds(
            param=self.field_of_view,
            param_name="field_of_view",
            min_value=0.0,
            max_value=math.pi,
            include_min=False,
            include_max=False,
        )


class Scene(Protocol):
    """
    Anything that can say what colour arrives along a ray; all that rendering and viewing need to know.

    A scene may return light of any brightness, or noise that averages to the right answer; see `DisplayFn`.
    """

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute red, green, and blue for each ray; shape (num_rays, 3)."""
        ...


## } MODULE
