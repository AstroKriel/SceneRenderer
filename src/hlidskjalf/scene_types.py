## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

## third-party
import numpy
from numpy.typing import NDArray

##
## === TYPE ALIASES
##

FloatArray: TypeAlias = NDArray[numpy.float64]
ExtinctionFn: TypeAlias = Callable[[FloatArray], FloatArray]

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
        if not self.radius > 0.0:
            raise ValueError(f"`radius` must be positive; got {self.radius}.")


@dataclass(frozen=True)
class OrbitCamera:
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
        if not self.distance > 0.0:
            raise ValueError(f"`distance` must be positive; got {self.distance}.")
        if not abs(self.elevation) <= 0.5 * math.pi:
            raise ValueError(f"`elevation` must be between -pi/2 and pi/2; got {self.elevation}.")
        if not 0.0 < self.field_of_view < math.pi:
            raise ValueError(f"`field_of_view` must be between 0 and pi; got {self.field_of_view}.")


## } MODULE
