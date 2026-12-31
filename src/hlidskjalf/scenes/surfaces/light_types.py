## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import validate_colors
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

##
## === TYPE ALIASES
##

## takes points, shape (num_points, 3), and the position of a light source; returns the fraction of its light that gets
## through to each point, shape (num_points,)
LightTransmittanceFn: TypeAlias = Callable[[FloatArray, Vector], FloatArray]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class LightSource:
    """
    One light, and where it shines from; it is fixed in space, like the backdrop, so one side of the scene is lit and the other is in shadow.

    The angles mean the same as those of `OrbitalCamera`: a viewer with the same two looks straight along the light.

    Fields
    ---
    - `azimuth`:
        Angle around the z axis, in radians; anticlockwise when seen from above, and zero on the -y side.

    - `elevation`:
        Angle above the horizontal plane, in radians.

    - `distance`:
        How far it is from `target`; it must be outside the `bounding_ball` of every surface.

    - `target`:
        The point it shines on, usually the middle of the scene.

    - `color`:
        Red, green, and blue, each between 0 and 1. A surface only sends back the colours that are in the light, so a red surface looks black in blue light.

    - `brightness`:
        How strongly it lights a surface that faces it, whatever the distance; it scales the highlights too. At 1, white light makes a white surface white. Lights add up, and pictures clip anything brighter.
    """

    azimuth: float = 0.0
    elevation: float = 1.0
    distance: float = 5.0
    target: Vector = (0.0, 0.0, 0.0)
    color: Vector = (1.0, 1.0, 1.0)
    brightness: float = 1.0

    def __post_init__(
        self,
    ) -> None:
        validate_colors.ensure_color(
            color=self.color,
            param_name="color",
        )
        validate_types.ensure_finite_scalar(
            param=self.brightness,
            param_name="brightness",
            require_positive=True,
        )

    def compute_position(
        self,
    ) -> Vector:
        horizontal_distance = self.distance * math.cos(self.elevation)
        return (
            self.target[0] + horizontal_distance * math.sin(self.azimuth),
            self.target[1] - horizontal_distance * math.cos(self.azimuth),
            self.target[2] + self.distance * math.sin(self.elevation),
        )


@dataclass(frozen=True)
class Lighting:
    """
    How light behaves in the scene, whichever light source it comes from.

    Fields
    ---
    - `ambient_brightness`:
        The brightness of the white light that arrives from all around.

    - `occlusion_distance`:
        How far away surfaces can block ambient light, in the units of the scene. `None` gives each surface half the radius of its own `bounding_ball`, which suits a compact shape, but is far too much for wide, flat ground.

    - `shadow_sharpness`:
        Larger values give shadows with harder edges.

    - `fog_density`:
        How quickly the surface fades to black with distance, in inverse length.

    - `max_reflections`:
        How many times a ray may bounce.
    """

    ambient_brightness: float = 0.5
    occlusion_distance: float | None = None
    shadow_sharpness: float = 16.0
    fog_density: float = 0.0
    max_reflections: int = 2

    def __post_init__(
        self,
    ) -> None:
        if self.occlusion_distance is not None:
            validate_types.ensure_finite_scalar(
                param=self.occlusion_distance,
                param_name="occlusion_distance",
                require_positive=True,
                allow_zero=False,
            )


## } MODULE
