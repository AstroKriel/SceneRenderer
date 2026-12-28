## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from dataclasses import dataclass

## local
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

## a light source is not a point, so even a perfect mirror shows a highlight a few degrees wide
SHARPEST_HIGHLIGHT_EXPONENT: float = 300.0
## the highlight that `specular` describes; about what a glossiness of 0.75 gives
REFERENCE_HIGHLIGHT_EXPONENT: float = 30.0

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Material:
    """
    What a surface is made of; matt and white unless told otherwise.

    Fields
    ---
    - `color`:
        The colour of the surface itself: red, green, and blue, each between 0 and 1. A scene can vary it from point to point.

    - `glossiness`:
        How smooth the surface is, from 0 (rough) to 1 (a mirror); sets the size of highlights and the blur of reflections together. Below 1, each picture is noisy, and averaging many gives the right answer.

    - `specular`:
        How bright the highlights are at a glossiness of 0.75. Smoother surfaces gather the same light into smaller, brighter highlights.

    - `reflection`:
        The fraction of the brightness that comes from the mirrored ray, between 0 and 1.

    - `metalness`:
        How strongly the surface tints its highlights and reflections, from 0 (like glazed ceramic) to 1 (like metal).

    - `film_thickness`:
        The thickness of a clear film on the surface, in nanometres; its colours shift with the viewing angle, and more often for a thicker film. `0` means no film.

    - `glow_color`:
        The light that the surface gives off by itself, which no shadow dims. May be brighter than 1. A scene can vary it from point to point.
    """

    color: Vector = (1.0, 1.0, 1.0)
    glossiness: float = 1.0
    specular: float = 0.0
    reflection: float = 0.0
    metalness: float = 0.0
    film_thickness: float = 0.0
    glow_color: Vector = (0.0, 0.0, 0.0)

    def __post_init__(
        self,
    ) -> None:
        if not (min(self.color) >= 0.0 and max(self.color) <= 1.0):
            raise ValueError(f"`color` must be between 0 and 1; got {self.color}.")
        for param_name, value in (
            ("glossiness", self.glossiness),
            ("reflection", self.reflection),
            ("metalness", self.metalness),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"`{param_name}` must be between 0 and 1; got {value}.")
        if not self.film_thickness >= 0.0:
            raise ValueError(f"`film_thickness` must not be negative; got {self.film_thickness}.")
        if not min(self.glow_color) >= 0.0:
            raise ValueError(f"`glow_color` must not be negative; got {self.glow_color}.")

    @property
    def reflection_exponent(
        self,
    ) -> float:
        """The power of the cosine that describes how far reflections spread; infinite for a mirror."""
        roughness = 1.0 - self.glossiness
        if roughness == 0.0:
            return math.inf
        else:
            return 2.0 / roughness**2

    @property
    def highlight_exponent(
        self,
    ) -> float:
        """The same for highlights, which are also spread by the size of the light source."""
        return 1.0 / (1.0 / self.reflection_exponent + 1.0 / SHARPEST_HIGHLIGHT_EXPONENT)

    @property
    def highlight_brightness(
        self,
    ) -> float:
        """The brightness at the middle of a highlight; it changes with glossiness so that the total light does not."""
        ## the light in a highlight goes as peak / (exponent + 2)
        return self.specular * (self.highlight_exponent + 2.0) / (REFERENCE_HIGHLIGHT_EXPONENT + 2.0)


## } MODULE
