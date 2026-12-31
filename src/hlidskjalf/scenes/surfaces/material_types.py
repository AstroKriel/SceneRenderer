## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass

## personal (remote)
from heimdall import validate_types

## local
from hlidskjalf import validate_colors
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

## a light source is not a point, so even a perfect mirror shows a highlight a few degrees wide
SHARPEST_HIGHLIGHT_EXPONENT: float = 300.0
## the highlight that `highlight_strength` describes; about what a glossiness of 0.75 gives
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

    - `highlight_strength`:
        How bright the highlights are at a glossiness of 0.75. Smoother surfaces gather the same light into smaller, brighter highlights.

    - `reflected_fraction`:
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
    highlight_strength: float = 0.0
    reflected_fraction: float = 0.0
    metalness: float = 0.0
    film_thickness: float = 0.0
    glow_color: Vector = (0.0, 0.0, 0.0)

    def __post_init__(
        self,
    ) -> None:
        validate_colors.ensure_color(
            color=self.color,
            param_name="color",
        )
        for param_name, param_value in (
            ("glossiness", self.glossiness),
            ("reflected_fraction", self.reflected_fraction),
            ("metalness", self.metalness),
        ):
            validate_types.ensure_in_bounds(
                param=param_value,
                param_name=param_name,
                min_value=0.0,
                max_value=1.0,
            )
        validate_types.ensure_finite_scalar(
            param=self.film_thickness,
            param_name="film_thickness",
            require_positive=True,
        )
        validate_colors.ensure_light_color(
            color=self.glow_color,
            param_name="glow_color",
        )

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
        return self.highlight_strength * (self.highlight_exponent +
                                          2.0) / (REFERENCE_HIGHLIGHT_EXPONENT + 2.0)


## } MODULE
